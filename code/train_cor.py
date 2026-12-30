#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os
import json
import time
import torch
from random import randint, random as rnd
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import render, network_gui
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state, get_expon_lr_func
import uuid
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams

# Deterministic seeding (SEED > 0) for multi-seed benchmarks: torch/np/random.
# NOTE: numpy is lazily imported further down, so seed it via its own import here.
SEED = int(os.environ.get("SEED", "0"))
if SEED > 0:
    import random as _random
    import numpy as _np
    _random.seed(SEED)
    _np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

# Clean exposure arm: learn per-TRAINING-camera exposure (absorbs brightness
# drift among training photos) while test cameras render at identity exposure.
# Unlike upstream's train_test_exp, test cameras stay OUT of the training set.
CLEAN_EXP = os.environ.get("CLEAN_EXP", "0") == "1"
# Edge-sharpness terms (proofs/EdgeSharp.lean): scale prior c*sigma^2 (the prior
# pushes along the axis sharpness requires) + edge-profile L1 on training views
# (anchored by GT — the anti-drag property). 0 disables; defaults off.
EDGE_PRIOR = float(os.environ.get("EDGE_PRIOR", "0"))
EDGE_LOSS = float(os.environ.get("EDGE_LOSS", "0"))
# Soft-EMA teacher mode (mean-teacher proper): B lerps toward A every iteration
# with decay EMA_TEACHER (e.g. 0.999). Run with SNAPSHOT_TEACHER=1 so B exists and
# the agreement terms are active from iteration 1; the hard refresh and the render
# cache are disabled in this mode (B changes every iteration).
EMA_TEACHER = float(os.environ.get("EMA_TEACHER", "0"))
# Speed flags (agreement structure unchanged; see report §5):
# FREEZE_B=3000 stops model B's updates after N iterations — B becomes a
# forward-only reference branch (no photometric loss, no optimizer, no densify).
# PSEUDO_STRIDE=2 samples the pseudo-view agreement every k-th iteration.
FREEZE_B = int(os.environ.get("FREEZE_B", "0"))
PSEUDO_STRIDE = max(1, int(os.environ.get("PSEUDO_STRIDE", "1")))
# FREEZE_GEOM (report §5, L1): freeze B's Gaussian geometry at N iterations but keep
# its exposure affines learning — the staleness bound (AgreeMath.freeze_staleness_bound)
# says the only price of freezing is affine staleness, so keep the affine live.
FREEZE_GEOM = int(os.environ.get("FREEZE_GEOM", "0"))
# AUTO_FREEZE=1: at iteration FREEZE_CHECK, freeze model B only if its learned
# exposures are near-identity (scene has no brightness drift) — measured, not
# assumed. Drift scenes keep both models running to the end.
AUTO_FREEZE = os.environ.get("AUTO_FREEZE", "0") == "1"
FREEZE_CHECK = int(os.environ.get("FREEZE_CHECK", "7000"))
AUTO_THRESH = float(os.environ.get("AUTO_THRESH", "0.10"))
# SNAPSHOT_TEACHER=N (mean-teacher probe): model B is a frozen snapshot of A,
# refreshed every N iterations. B never trains — no photo loss, no optimizer
# step, no densify — so the agreement terms run against a stale copy instead of
# an independently-trained model. First snapshot at iter N; before it, A trains
# unregularized and the agreement terms are skipped entirely. Cost drops from a
# second full training to one forward-only render per view.
SNAPSHOT_TEACHER = int(os.environ.get("SNAPSHOT_TEACHER", "0"))
# TEACHER_AFFINE_TRACK=1 (default): the train-view agreement compares both models
# under the STUDENT's current exposure affine, so the term measures scene
# disagreement only. With it off, the stale teacher's frozen affine leaks an
# exposure-mismatch term into the agreement (TeacherMath.misaligned_floor > 0:
# nonzero disagreement even at zero geometric error).
TEACHER_AFFINE_TRACK = os.environ.get("TEACHER_AFFINE_TRACK", "1") == "1"
# GATE_TEACHER=1: at GATE_CHECK, measure the student's exposure deviation from
# identity. Drift-free scenes (dev < GATE_THRESH) switch to two-model mode —
# the stale-copy signal anchors to optimization noise there (measured: fortress
# -2.86, leaves -2.31 dB vs baseline) — while drift scenes keep the teacher.
GATE_TEACHER = os.environ.get("GATE_TEACHER", "0") == "1"
GATE_CHECK = int(os.environ.get("GATE_CHECK", "3000"))
GATE_THRESH = float(os.environ.get("GATE_THRESH", "0.10"))
# C1: binocular translation self-consistency (BinocularGS). Render a virtual camera
# translated by eps along the right axis (= exact rectified stereo pair, orientation
# and FOV unchanged), warp it back to the training view by f*eps/d, and minimize the
# L1 residual against the training view's own render. Default OFF.
BINOC = os.environ.get("RAVENR_BINOC", "0") == "1"
BINOC_PROB = float(os.environ.get("RAVENR_BINOC_PROB", "0.5"))
BINOC_EPS = float(os.environ.get("RAVENR_BINOC_EPS", "0.02"))   # x scene.cameras_extent
LAMBDA_BINOC = float(os.environ.get("LAMBDA_BINOC", "0.3"))
# C1 renders the virtual camera at H/2 x W/2: one extra half-res render keeps the
# component inside the 11 min budget on the 4 GB card, and the warp is exact there.
BINOC_DOWN = int(os.environ.get("RAVENR_BINOC_DOWN", "2"))
# C3 depth bracket: weight cap, as a multiple of the SSIM weight. 0 = OFF so the
# baseline depth term is unchanged.
LAMBDA_BRACKET = float(os.environ.get("LAMBDA_BRACKET", "0"))
# RAVENR_BRACKET=1 turns the depth bracket on with the spec weight (0.1 x SSIM weight);
# unset leaves LAMBDA_BRACKET alone, which is 0, so the baseline depth term is unchanged.
if os.environ.get("RAVENR_BRACKET", "0") == "1":
    LAMBDA_BRACKET = float(os.environ.get("LAMBDA_BRACKET", "0.1"))
BRACKET_KAPPA = float(os.environ.get("BRACKET_KAPPA", "0.10"))
# C1 sign control: BINOC_SIGN=-1 warps with the opposite disparity (control arm
# for the 300-iter loss-decreases check).
BINOC_SIGN = int(os.environ.get("RAVENR_BINOC_SIGN", "1"))
# C2 / C3 model-side flags live in scene/gaussian_model.py; train_cor only reads
# them to build the carve frusta and to feed the camera index into the stats.
CARVE = os.environ.get("RAVENR_CARVE", "0") == "1"
CARVE_MARGIN = float(os.environ.get("CARVE_MARGIN", "0.10"))
VGATE = os.environ.get("RAVENR_VGATE", "0") == "1"
# iterations at which the v_count histogram is printed
VCOUNT_LOG_ITERS = {int(x) for x in os.environ.get("VCOUNT_LOG_ITERS", "2000,7000").split(",") if x.strip()}

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

try:
    from fused_ssim import fused_ssim
    FUSED_SSIM_AVAILABLE = True
except:
    FUSED_SSIM_AVAILABLE = False

try:
    from diff_gaussian_rasterization import SparseGaussianAdam
    SPARSE_ADAM_AVAILABLE = True
except:
    SPARSE_ADAM_AVAILABLE = False

def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from):

    if not SPARSE_ADAM_AVAILABLE and opt.optimizer_type == "sparse_adam":
        sys.exit(f"Trying to use sparse adam but it is not installed, please install the correct rasterizer using pip install [3dgs_accel].")

    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type)
    scene = Scene(dataset, gaussians)
    # Auto splat budget from INIT DENSITY (opt-in, MAX_GAUSSIANS=auto). Scenes differ
    # hugely: room 652 pts over 9 images = 72 pts/img (starved, needs aggressive
    # densify), leaves 2146/7 = 307 (rich, densify adds floaters). Density is
    # points per AVAILABLE IMAGE (not per train camera — the totals pool over all
    # images), so scale the budget to how thin the init is. ~3.5k splats per missing
    # point-per-image below a 200/img reference, clamped to [150k, 700k].
    _mg = os.environ.get("MAX_GAUSSIANS", "").strip().lower()
    if _mg == "auto":
        _n_init = int(gaussians.get_xyz.shape[0])
        _n_img = max(len(scene.getTestCameras()) + len(scene.getTrainCameras()), 1)
        _density = _n_init / _n_img
        _budget = int(max(150_000, min(700_000, 150_000 + 3_500 * max(0.0, 200.0 - _density))))
        gaussians.max_gaussians = _budget
        print(f"[raven-r] init {_n_init} pts / {_n_img} imgs = {_density:.0f} pts/img -> "
              f"MAX_GAUSSIANS auto = {_budget}", flush=True)
    gaussians.training_setup(opt)
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    # ---- Co-regularization: second model from the same init points ----
    gaussians_b = GaussianModel(dataset.sh_degree, opt.optimizer_type)
    scene_b = Scene(dataset, gaussians_b)
    gaussians_b.training_setup(opt)

    # ---- Pseudo views: poses interpolated between adjacent train cams ----
    LAMBDA_AGREE = float(os.environ.get("LAMBDA_AGREE", "0.5"))
    LAMBDA_PSEUDO = float(os.environ.get("LAMBDA_PSEUDO", "0.5"))

    # Teacher render cache: B's params are constant within a snapshot epoch and
    # its render is deterministic given (params, camera, fixed bg) — re-rendering
    # the same image tens of times per epoch is pure waste. Invalidated on refresh.
    teacher_render_cache = {}
    # Drift-gate state: flips to two-model mode when the scene proves drift-free.
    gate = {"two_model": False, "done": False}

    class PseudoCam:
        pass

    def _make_pseudo(ca, cb, t):
        pc = PseudoCam()
        pc.image_height = ca.image_height
        pc.image_width = ca.image_width
        pc.FoVx = ca.FoVx
        pc.FoVy = ca.FoVy
        Wa = ca.world_view_transform.T.detach().cpu().numpy()   # W2C (stored as .T)
        Wb = cb.world_view_transform.T.detach().cpu().numpy()
        Ra, ta = Wa[:3, :3], Wa[:3, 3]
        Rb, tb_ = Wb[:3, :3], Wb[:3, 3]
        Rl = (1 - t) * Ra + t * Rb
        U, _, Vt = _np.linalg.svd(Rl)
        Rl = U @ Vt
        if _np.linalg.det(Rl) < 0:
            U[:, -1] *= -1
            Rl = U @ Vt
        tl = (1 - t) * ta + t * tb_
        W2C = _np.eye(4)
        W2C[:3, :3], W2C[:3, 3] = Rl, tl
        pc.world_view_transform = torch.tensor(W2C).transpose(0, 1).cuda().float()
        from utils.graphics_utils import getProjectionMatrix
        P = getProjectionMatrix(znear=0.01, zfar=100.0,
                                fovX=pc.FoVx, fovY=pc.FoVy).transpose(0, 1).cuda().float()
        pc.full_proj_transform = (pc.world_view_transform.unsqueeze(0).bmm(
            P.unsqueeze(0))).squeeze(0)
        pc.camera_center = pc.world_view_transform.inverse()[3, :3]
        return pc

    import numpy as _np
    train_cams_all = scene.getTrainCameras()
    pseudo_cams = []
    for _i in range(len(train_cams_all) - 1):
        for _t in (1.0 / 3, 2.0 / 3):
            pseudo_cams.append(_make_pseudo(train_cams_all[_i], train_cams_all[_i + 1], _t))
    print(f"[coreg] two models ready; {len(pseudo_cams)} pseudo views; "
          f"LAMBDA_AGREE={LAMBDA_AGREE} LAMBDA_PSEUDO={LAMBDA_PSEUDO}"
          + ("; CLEAN_EXP=1 (train-cam exposure only, test identity)" if CLEAN_EXP else "")
          + (f"; FREEZE_B={FREEZE_B}" if FREEZE_B > 0 else "")
          + (f"; PSEUDO_STRIDE={PSEUDO_STRIDE}" if PSEUDO_STRIDE > 1 else "")
          + ("; AUTO_FREEZE=1 (freeze B at check if exposures near-identity)" if AUTO_FREEZE else ""))
    # Save the training-camera list (capture order) for interpolated eval exposure.
    if CLEAN_EXP:
        train_names = [c.image_name for c in train_cams_all]
        with open(os.path.join(scene.model_path, "exp_meta.json"), "w") as f:
            json.dump({"train_names": train_names}, f)
    # ---- end co-regularization setup ----

    # ---- C1 binocular camera helper ----
    def _make_binoc(cam, eps):
        """cam's pose translated `eps` along its own right axis (col 0 of R_c2w).

        Same orientation and FOV => the pair is exactly rectified stereo, which is
        what makes the 1-D disparity warp below exact. Pure translation, no new view.
        """
        objective = PseudoCam()
        objective.image_name = cam.image_name   # render() fetches the exposure affine by name
        objective.image_height, objective.image_width = cam.image_height, cam.image_width
        objective.FoVx, objective.FoVy = cam.FoVx, cam.FoVy
        objective.znear, objective.zfar = cam.znear, cam.zfar
        W2C = cam.world_view_transform.T.detach().cpu().numpy()   # 4x4, float32
        R_c2w = W2C[:3, :3].T
        t_wc = -R_c2w @ W2C[:3, 3]
        right = R_c2w[:, 0]
        objective.camera_center = torch.tensor(t_wc + eps * right).cuda().float()
        # W2C unchanged: translating the CENTRE by eps is exactly shifting the eye
        # along +right, so the view matrix only gets a -R@eps shift in its last column.
        W2C_t = W2C.copy()
        W2C_t[:3, 3] -= R_c2w.T @ (eps * right)
        objective.world_view_transform = torch.tensor(W2C_t).transpose(0, 1).cuda().float()
        objective.full_proj_transform = (objective.world_view_transform.unsqueeze(0).bmm(
            cam.projection_matrix.unsqueeze(0))).squeeze(0)
        return objective

    # ---- C2 carve frusta: one per train camera, from its own DA inverse depth ----
    if CARVE:
        cams, proj, inv = [], [], []
        for c in scene.getTrainCameras():
            if not (getattr(c, "depth_reliable", False) and c.invdepthmap is not None):
                continue
            cams.append(c)
            proj.append(c.full_proj_transform.detach().float().clone())
            inv.append(c.invdepthmap[0].float().flatten()[None, None].contiguous())
        gaussians.carve_obs = None
        if cams:
            gaussians.carve_obs = {"cams": cams, "proj": proj, "inv": inv,
                                   "margin": CARVE_MARGIN}
            print(f"[carve] {len(cams)}/{len(scene.getTrainCameras())} train cams with depth; "
                  f"CARVE_MARGIN={CARVE_MARGIN} CARVE_ABORT={os.environ.get('CARVE_ABORT', '0.55')}", flush=True)
        else:
            print("[carve] no reliable train depth? carving disabled", flush=True)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    use_sparse_adam = opt.optimizer_type == "sparse_adam" and SPARSE_ADAM_AVAILABLE 
    depth_l1_weight = get_expon_lr_func(opt.depth_l1_weight_init, opt.depth_l1_weight_final, max_steps=opt.iterations)

    viewpoint_stack = scene.getTrainCameras().copy()
    viewpoint_indices = list(range(len(viewpoint_stack)))
    ema_loss_for_log = 0.0
    auto_frozen = {"done": False, "frozen": False}
    ema_Ll1depth_for_log = 0.0
    ema_binoc = 0.0
    ema_carve = 0.0
    ema_corr = 0.0
    ema_bracket = 0.0

    t_start = time.time()
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    for iteration in range(first_iter, opt.iterations + 1):
        if network_gui.conn == None:
            network_gui.try_connect()
        while network_gui.conn != None:
            try:
                net_image_bytes = None
                custom_cam, do_training, pipe.convert_SHs_python, pipe.compute_cov3D_python, keep_alive, scaling_modifer = network_gui.receive()
                if custom_cam != None:
                    net_image = render(custom_cam, gaussians, pipe, background, scaling_modifier=scaling_modifer, use_trained_exp=dataset.train_test_exp, separate_sh=SPARSE_ADAM_AVAILABLE)["render"]
                    net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception as e:
                network_gui.conn = None

        iter_start.record()

        gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
            viewpoint_indices = list(range(len(viewpoint_stack)))
        rand_idx = randint(0, len(viewpoint_indices) - 1)
        viewpoint_cam = viewpoint_stack.pop(rand_idx)
        vind = viewpoint_indices.pop(rand_idx)

        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True

        bg = torch.rand((3), device="cuda") if opt.random_background else background

        render_pkg = render(viewpoint_cam, gaussians, pipe, bg, use_trained_exp=(dataset.train_test_exp or CLEAN_EXP), separate_sh=SPARSE_ADAM_AVAILABLE)
        image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]

        # ---- co-regularization: model B on the same train view ----
        if GATE_TEACHER and SNAPSHOT_TEACHER > 0 and not gate["two_model"] \
                and not gate["done"] and iteration >= GATE_CHECK:
            with torch.no_grad():
                dev = (gaussians._exposure - torch.eye(3, 4, device="cuda")[None]).abs().mean().item()
            gate["done"] = True
            if dev < GATE_THRESH:
                gate["two_model"] = True
                teacher_render_cache.clear()
                # B's params now carry A's densified count: its aux tensors must
                # be resized too (training_setup resets xyz_gradient_accum but
                # NOT max_radii2D — the latter is only sized in create_from_pcd).
                gaussians_b.max_radii2D = torch.zeros(gaussians_b._xyz.shape[0], device="cuda")
                gaussians_b.xyz_gradient_accum = torch.zeros((gaussians_b._xyz.shape[0], 1), device="cuda")
                gaussians_b.training_setup(opt)  # rebuild optimizer over the snapshot params
                print(f"\n[coreg] GATE: drift-free (dev {dev:.4f} < {GATE_THRESH}) -> two-model mode")
            else:
                print(f"\n[coreg] GATE: drift present (dev {dev:.4f} >= {GATE_THRESH}) -> teacher stays")
        if SNAPSHOT_TEACHER > 0 and EMA_TEACHER == 0 and not gate["two_model"] and iteration % SNAPSHOT_TEACHER == 0:
            with torch.no_grad():
                for attr in ("_xyz", "_features_dc", "_features_rest", "_scaling",
                             "_rotation", "_opacity", "_exposure"):
                    setattr(gaussians_b, attr, getattr(gaussians, attr).detach().clone())
            print(f"\n[coreg] teacher snapshot refreshed from A (iter {iteration})")
            teacher_render_cache.clear()
        full_frozen = (FREEZE_B > 0 and iteration > FREEZE_B) \
            or (SNAPSHOT_TEACHER > 0 and not gate["two_model"])
        geom_frozen = full_frozen or (FREEZE_GEOM > 0 and iteration > FREEZE_GEOM)
        if AUTO_FREEZE and SNAPSHOT_TEACHER == 0 and not auto_frozen["done"] and iteration >= FREEZE_CHECK:
            with torch.no_grad():
                dev = (gaussians_b._exposure - torch.eye(3, 4, device="cuda")[None]).abs().mean().item()
            auto_frozen["frozen"] = dev < AUTO_THRESH
            auto_frozen["done"] = True
            print(f"\n[coreg] AUTO_FREEZE {'engaged' if auto_frozen['frozen'] else 'skipped'} at iter {iteration}: "
                  f"mean exposure deviation {dev:.4f} vs threshold {AUTO_THRESH}")
        if auto_frozen["frozen"]:
            geom_frozen = True
        teacher_ready = SNAPSHOT_TEACHER == 0 or gate["two_model"] \
            or iteration >= SNAPSHOT_TEACHER
        use_cache = SNAPSHOT_TEACHER > 0 and EMA_TEACHER == 0 and not gate["two_model"] and not opt.random_background
        if teacher_ready:
            if use_cache:
                # Teacher mode: B is frozen within the epoch, so its pre-affine
                # render is a pure function of the camera — render once, reuse.
                ck = ("t", viewpoint_cam.image_name)
                if ck in teacher_render_cache:
                    image_b = teacher_render_cache[ck]
                else:
                    with torch.no_grad():
                        image_b = render(viewpoint_cam, gaussians_b, pipe, bg, use_trained_exp=False, separate_sh=SPARSE_ADAM_AVAILABLE)["render"]
                    teacher_render_cache[ck] = image_b
                if CLEAN_EXP:
                    # Affine tracking: compare under the student's CURRENT affine —
                    # the agreement then measures scene disagreement only
                    # (mismatch term exactly zero; TeacherMath.tracked_zero).
                    E_src = gaussians if TEACHER_AFFINE_TRACK else gaussians_b
                    E_b = E_src.get_exposure_from_name(viewpoint_cam.image_name)
                    image_b = torch.matmul(image_b.permute(1, 2, 0), E_b[:3, :3]).permute(2, 0, 1) + E_b[:3, 3, None, None]
            elif geom_frozen:
                # forward-only render for B (no rasterizer backward). With CLEAN_EXP the
                # exposure affine is re-applied OUTSIDE no_grad so it keeps learning —
                # freeze_staleness_bound: affine staleness is the only freezing cost.
                with torch.no_grad():
                    render_pkg_b = render(viewpoint_cam, gaussians_b, pipe, bg, use_trained_exp=False, separate_sh=SPARSE_ADAM_AVAILABLE)
                image_b = render_pkg_b["render"]
                if CLEAN_EXP:
                    E_b = gaussians_b.get_exposure_from_name(viewpoint_cam.image_name)
                    image_b = torch.matmul(image_b.permute(1, 2, 0), E_b[:3, :3]).permute(2, 0, 1) + E_b[:3, 3, None, None]
            else:
                render_pkg_b = render(viewpoint_cam, gaussians_b, pipe, bg, use_trained_exp=(dataset.train_test_exp or CLEAN_EXP), separate_sh=SPARSE_ADAM_AVAILABLE)
                image_b = render_pkg_b["render"]
        else:
            image_b = None

        if viewpoint_cam.alpha_mask is not None:
            alpha_mask = viewpoint_cam.alpha_mask.cuda()
            image *= alpha_mask

        # Loss
        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)
        if FUSED_SSIM_AVAILABLE:
            ssim_value = fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))
        else:
            ssim_value = ssim(image, gt_image)

        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)

        # edge-sharpness terms (EdgeSharp.lean): gradient-magnitude mismatch on the
        # training view (GT-anchored) + scale prior on the student's splats.
        if EDGE_LOSS > 0:
            gx_r = image[:, :, 1:] - image[:, :, :-1]
            gy_r = image[:, 1:, :] - image[:, :-1, :]
            gx_g = gt_image[:, :, 1:] - gt_image[:, :, :-1]
            gy_g = gt_image[:, 1:, :] - gt_image[:, :-1, :]
            mag_r = torch.sqrt(gx_r[:, :-1, :] ** 2 + gy_r[:, :, :-1] ** 2 + 1e-12)
            mag_g = torch.sqrt(gx_g[:, :-1, :] ** 2 + gy_g[:, :, :-1] ** 2 + 1e-12)
            loss = loss + EDGE_LOSS * (mag_r - mag_g).abs().mean()
        if EDGE_PRIOR > 0:
            loss = loss + EDGE_PRIOR * (gaussians.get_scaling ** 2).mean()

        # ---- co-regularization losses ----
        if not geom_frozen:
            Ll1_b = l1_loss(image_b, gt_image)
            if FUSED_SSIM_AVAILABLE:
                ssim_b = fused_ssim(image_b.unsqueeze(0), gt_image.unsqueeze(0))
            else:
                ssim_b = ssim(image_b, gt_image)
            loss_b = (1.0 - opt.lambda_dssim) * Ll1_b + opt.lambda_dssim * (1.0 - ssim_b)
        if teacher_ready:
            if FUSED_SSIM_AVAILABLE:
                agree_train = l1_loss(image, image_b) + opt.lambda_dssim * (1.0 - fused_ssim(image.unsqueeze(0), image_b.unsqueeze(0)))
            else:
                agree_train = l1_loss(image, image_b) + opt.lambda_dssim * (1.0 - ssim(image, image_b))
        else:
            agree_train = 0.0
        # AGREE_PROBE: disagreement at max staleness (last iter of each window) —
        # measures how far A has moved from its own snapshot since the refresh.
        if SNAPSHOT_TEACHER > 0 and teacher_ready and not gate["two_model"] \
                and (iteration + 1) % SNAPSHOT_TEACHER == 0:
            with torch.no_grad():
                probe = (image - image_b).abs().mean().item()
            print(f"\n[coreg] AGREE_PROBE iter {iteration}: mean|A-B| = {probe:.5f}")
        # pseudo view: both models must agree on unobserved interpolated pose
        if teacher_ready and (PSEUDO_STRIDE == 1 or iteration % PSEUDO_STRIDE == 0):
            pc = pseudo_cams[randint(0, len(pseudo_cams) - 1)]
            pa = render(pc, gaussians, pipe, bg, use_trained_exp=False, separate_sh=SPARSE_ADAM_AVAILABLE)["render"]
            if use_cache:
                pk = ("p", id(pc))
                if pk in teacher_render_cache:
                    pb = teacher_render_cache[pk]
                else:
                    with torch.no_grad():
                        pb = render(pc, gaussians_b, pipe, bg, use_trained_exp=False, separate_sh=SPARSE_ADAM_AVAILABLE)["render"]
                    teacher_render_cache[pk] = pb
            elif geom_frozen:
                with torch.no_grad():
                    pb = render(pc, gaussians_b, pipe, bg, use_trained_exp=False, separate_sh=SPARSE_ADAM_AVAILABLE)["render"]
            else:
                pb = render(pc, gaussians_b, pipe, bg, use_trained_exp=False, separate_sh=SPARSE_ADAM_AVAILABLE)["render"]
            if FUSED_SSIM_AVAILABLE:
                agree_pseudo = l1_loss(pa, pb) + opt.lambda_dssim * (1.0 - fused_ssim(pa.unsqueeze(0), pb.unsqueeze(0)))
            else:
                agree_pseudo = l1_loss(pa, pb) + opt.lambda_dssim * (1.0 - ssim(pa, pb))
            # Backward the pseudo term FIRST: frees the two pseudo render graphs
            # before the main backward, halving peak VRAM. Gradients accumulate
            # identically (the optimizer still steps once per iteration).
            (LAMBDA_PSEUDO * agree_pseudo).backward()
            del pa, pb, agree_pseudo

        loss = loss + (loss_b if not geom_frozen else 0.0) + LAMBDA_AGREE * agree_train

        # Depth regularization
        Ll1depth_pure = 0.0
        if depth_l1_weight(iteration) > 0 and viewpoint_cam.depth_reliable:
            invDepth = render_pkg["depth"]
            mono_invdepth = viewpoint_cam.invdepthmap.cuda()
            depth_mask = viewpoint_cam.depth_mask.cuda()

            if os.environ.get("RAVENR_PEARSON", "0") == "1":
                # FSGS eq.6: Pearson correlation between rendered and mono depth.
                # Scale/shift invariant, so a mono prior with the wrong absolute
                # scale still supervises structure — no scale/offset fit needed.
                a = (invDepth * depth_mask).flatten()
                b = (mono_invdepth * depth_mask).flatten()
                n = depth_mask.sum().clamp_min(1.0)
                a = a - a.sum() / n
                b = b - b.sum() / n
                cov = (a * b).sum() / n
                var = (a.pow(2).sum() / n).clamp_min(1e-8).sqrt() * (b.pow(2).sum() / n).clamp_min(1e-8).sqrt()
                Ll1depth_pure = 1.0 - (cov / var).clamp(-1.0, 1.0)
            else:
                Ll1depth_pure = torch.abs((invDepth  - mono_invdepth) * depth_mask).mean()
            corr_loss = float(Ll1depth_pure.detach())
            Ll1depth = depth_l1_weight(iteration) * Ll1depth_pure
            bracket_loss_val = 0.0
            if LAMBDA_BRACKET > 0:
                # C3 depth bracket, logged apart from the correlation term. Its weight is
                # capped at LAMBDA_BRACKET x the SSIM weight, so the depth term can never
                # outweigh the photometric one.
                rel = (invDepth - mono_invdepth).abs() / mono_invdepth.clamp_min(1e-6)
                bracket_loss = ((rel - BRACKET_KAPPA).clamp_min(0) * depth_mask).mean()
                bracket_loss_val = float(bracket_loss.detach())
                Ll1depth = Ll1depth + min(depth_l1_weight(iteration),
                                          LAMBDA_BRACKET * opt.lambda_dssim) * bracket_loss
            loss += Ll1depth
            Ll1depth = Ll1depth.item()
        else:
            Ll1depth = 0
            corr_loss, bracket_loss_val = 0.0, 0.0

        # ---- C3 v_count histogram (coverage of the splat population) ----
        if VGATE and iteration in VCOUNT_LOG_ITERS:
            print(f"\n[vgate] iter {iteration} splats={gaussians.get_xyz.shape[0]} "
                  f"hist={gaussians.v_count_hist()} f3={getattr(gaussians, 'last_vgate_f3', float('nan')):.4f} "
                  f"rounds={getattr(gaussians, 'vrounds', 0)}", flush=True)

        # ---- C1 binocular translation self-consistency (BinocularGS) ----
        if BINOC and rnd() < BINOC_PROB:
            eps = BINOC_EPS * scene.cameras_extent
            cam_B = _make_binoc(viewpoint_cam, eps)
            fw, fh = cam_B.image_width, cam_B.image_height
            cam_B.image_width, cam_B.image_height = max(2, fw // BINOC_DOWN), max(2, fh // BINOC_DOWN)
            pkg_B = render(cam_B, gaussians, pipe, bg, use_trained_exp=(dataset.train_test_exp or CLEAN_EXP),
                           separate_sh=SPARSE_ADAM_AVAILABLE)
            img_B, inv_d = pkg_B["render"], pkg_B["depth"]
            H, W = img_B.shape[1], img_B.shape[2]
            # Fractional pixels: B's x maps to A at x + f*eps/d (right axis is +u in
            # both, so the shift sign is fixed by geometry, not learned). f from FoVx.
            f = 0.5 * W / _np.tan(0.5 * viewpoint_cam.FoVx)
            d_safe = torch.where(inv_d > 1e-6, 1.0 / inv_d.clamp_min(1e-6), torch.full_like(inv_d, 1e6))
            u = torch.arange(W, device=inv_d.device, dtype=inv_d.dtype)[None, None, :]
            src_x = u + BINOC_SIGN * f * eps / d_safe                     # [1,H,W]
            src_y = torch.arange(H, device=inv_d.device, dtype=inv_d.dtype)[None, :, None].expand(1, H, W)
            grid = torch.stack(((src_x + 0.5) / W * 2 - 1, (src_y + 0.5) / H * 2 - 1), -1)
            warped = torch.nn.functional.grid_sample(img_B[None], grid, mode="bilinear",
                                                     padding_mode="border", align_corners=False)[0]
            valid = ((src_x >= 0) & (src_x <= W - 1)).to(warped.dtype)
            denom = valid.sum().clamp_min(1.0)
            # the virtual render is BINOC_DOWN smaller: compare at that scale
            ref = torch.nn.functional.interpolate(image[None], size=(H, W), mode="area")[0]
            binoc_loss = (warped - ref).abs().sum() / denom
            loss = loss + LAMBDA_BINOC * binoc_loss
            ema_binoc = 0.4 * float(binoc_loss.detach()) + 0.6 * ema_binoc
            del pkg_B, img_B, inv_d, d_safe, grid, warped

        loss.backward()

        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            ema_Ll1depth_for_log = 0.4 * Ll1depth + 0.6 * ema_Ll1depth_for_log
            ema_corr = 0.4 * corr_loss + 0.6 * ema_corr
            ema_bracket = 0.4 * bracket_loss_val + 0.6 * ema_bracket

            if iteration % 10 == 0:
                post = {"Loss": f"{ema_loss_for_log:.{7}f}", "Depth Loss": f"{ema_Ll1depth_for_log:.{7}f}"}
                if BINOC:
                    post["binoc_loss"] = f"{ema_binoc:.6f}"
                if CARVE:
                    post["carve_reject"] = f"{ema_carve:.5f}"
                if LAMBDA_BRACKET > 0:
                    post["corr"] = f"{ema_corr:.5f}"
                    post["bracket"] = f"{ema_bracket:.5f}"
                if VGATE:
                    post["vcount_mean"] = f"{float(gaussians.v_count.float().mean()):.3f}"
                progress_bar.set_postfix(post)
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe, background, 1., SPARSE_ADAM_AVAILABLE, None, dataset.train_test_exp), dataset.train_test_exp)
            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)

            # Densification
            if iteration < opt.densify_until_iter:
                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter, vind)
                # model B densification
                if not geom_frozen:
                    radii_b = render_pkg_b["radii"]
                    vf_b = render_pkg_b["visibility_filter"]
                    gaussians_b.max_radii2D[vf_b] = torch.max(gaussians_b.max_radii2D[vf_b], radii_b[vf_b])
                    gaussians_b.add_densification_stats(render_pkg_b["viewspace_points"], vf_b, vind)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    # release cached blocks before densification spikes VRAM (4 GB card)
                    torch.cuda.empty_cache()
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold, radii)
                    if not geom_frozen:
                        gaussians_b.densify_and_prune(opt.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold, radii_b)
                    if CARVE:
                        fr = gaussians.last_carve_reject_frac
                        ema_carve = 0.4 * fr + 0.6 * ema_carve
                        print(f"\n[carve] iter {iteration}: reject_frac={fr:.5f} "
                              f"splats={gaussians.get_xyz.shape[0]}", flush=True)

                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()
                    if not geom_frozen:
                        gaussians_b.reset_opacity()

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.exposure_optimizer.step()
                gaussians.exposure_optimizer.zero_grad(set_to_none = True)
                if not full_frozen:
                    gaussians_b.exposure_optimizer.step()
                    gaussians_b.exposure_optimizer.zero_grad(set_to_none = True)
                if use_sparse_adam:
                    visible = radii > 0
                    gaussians.optimizer.step(visible, radii.shape[0])
                    gaussians.optimizer.zero_grad(set_to_none = True)
                    if not geom_frozen:
                        visible_b = radii_b > 0
                        gaussians_b.optimizer.step(visible_b, radii_b.shape[0])
                        gaussians_b.optimizer.zero_grad(set_to_none = True)
                else:
                    gaussians.optimizer.step()
                    gaussians.optimizer.zero_grad(set_to_none = True)
                    if not geom_frozen:
                        gaussians_b.optimizer.step()
                        gaussians_b.optimizer.zero_grad(set_to_none = True)

            if EMA_TEACHER > 0 and not gate["two_model"]:
                # mean-teacher proper: B lerps toward A after every A update.
                # Densification/pruning resizes A's tensors while B keeps its old
                # structure — on any size mismatch we re-sync B's structure from A
                # (hard copy) and continue the lerp on the next stable stretch.
                with torch.no_grad():
                    for attr in ("_xyz", "_features_dc", "_features_rest", "_scaling",
                                 "_rotation", "_opacity", "_exposure"):
                        a_t = getattr(gaussians, attr)
                        b_t = getattr(gaussians_b, attr)
                        if b_t.shape != a_t.shape:
                            setattr(gaussians_b, attr, a_t.clone())
                        else:
                            setattr(gaussians_b, attr,
                                    EMA_TEACHER * b_t + (1 - EMA_TEACHER) * a_t)

            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")

def prepare_output_and_logger(args):    
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])
        
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderArgs, train_test_exp):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)

    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras' : scene.getTestCameras()}, 
                              {'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    image = torch.clamp(renderFunc(viewpoint, scene.gaussians, *renderArgs)["render"], 0.0, 1.0)
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if train_test_exp:
                        image = image[..., image.shape[-1] // 2:]
                        gt_image = gt_image[..., gt_image.shape[-1] // 2:]
                    if tb_writer and (idx < 5):
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)
                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])          
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)

        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)
        torch.cuda.empty_cache()

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument('--disable_viewer', action='store_true', default=False)
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    
    print("Optimizing " + args.model_path)
    _T0 = time.time()

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start GUI server, configure and run training
    if not args.disable_viewer:
        network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from)

    # All done
    print("\nTraining complete.")
    print(f"[timing] wall_clock={time.time() - _T0:.1f}s total (load + {args.iterations} iterations)", flush=True)

