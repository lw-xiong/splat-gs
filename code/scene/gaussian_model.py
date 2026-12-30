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

import torch
import numpy as np
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation
from torch import nn
import os
import json
from utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from utils.sh_utils import RGB2SH
from simple_knn._C import distCUDA2
from utils.graphics_utils import BasicPointCloud
from utils.general_utils import strip_symmetric, build_scaling_rotation

try:
    from diff_gaussian_rasterization import SparseGaussianAdam
except:
    pass

# C3 view-count-aware densification gating. Default OFF preserves the 18.90 baseline.
VGATE = os.environ.get("RAVENR_VGATE", "0") == "1"
# Max fraction of ONE round's admitted splats allowed to be single-view (the veiling
# population); VGATE_MIN3 is the 3-view target logged alongside it.
VGATE_MAX1 = float(os.environ.get("VGATE_MAX_V1", "0.10"))
# round = reject the whole round (self-destructive: -5.81 dB measured); entry = drop
# only the excess single-view entries. See _admission_budget.
ADMISSION_MODE = os.environ.get("VGATE_ADMISSION", "entry")
# C3 gate sigma: must stay under sqrt(2 ln n) for the live population or the gate
# admits nothing and densification deadlocks (see _gate_norm).
GATE_SD = float(os.environ.get("VGATE_SD", "2.0"))
VGATE_MAX_V1 = VGATE_MAX1
VGATE_MIN3 = float(os.environ.get("VGATE_MIN_V3", "0.80"))
_torch = torch
# C2 carve margin (bracket half-width, 10% of the fitted depth) and the abort guard.
CARVE_MARGIN = float(os.environ.get("CARVE_MARGIN", "0.10"))
CARVE_ABORT = float(os.environ.get("CARVE_ABORT", "0.55"))

def _project(xyz, P, W, H):
    """World -> (z, pixel index, inside) for an Nx3 point block and a 4x4 proj matrix."""
    hom = torch.cat((xyz, torch.ones_like(xyz[:, :1])), 1) @ P
    z = hom[:, 3].clamp_min(1e-6)
    u = (hom[:, 0] / z * 0.5 + 0.5) * W
    v = (0.5 - hom[:, 1] / z * 0.5) * H
    ins = (hom[:, 3] > 0) & (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
    return z, v.clamp(0, H - 1).long() * W + u.clamp(0, W - 1).long(), ins


class GaussianModel:
    _torch = torch

    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm
        
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = build_covariance_from_scaling_rotation

        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize


    def __init__(self, sh_degree, optimizer_type="default"):
        self.active_sh_degree = 0
        self.optimizer_type = optimizer_type
        self.max_sh_degree = sh_degree  
        self._xyz = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self.max_radii2D = torch.empty(0)
        # splat budget for densification (0 = unlimited). Env-driven so it does not
        # enter model_args/capture/restore. Foliage scenes (fern) explode to 700k+ with
        # a low fixed grad threshold; a cap keeps quality/time predictable per scene.
        import os as _os
        _mg = _os.environ.get("MAX_GAUSSIANS", "0").strip().lower()
        self.max_gaussians = 0 if _mg == "auto" else int(_mg)
        # C2 frustum free-space carving (train_cor.py fills carve_obs when enabled).
        self.carve_obs = None
        self.last_carve_reject_frac = 0.0
        # C3 view-count-aware densification gating: v_count = #distinct cameras that
        # saw the splat, grad_vis = per-camera gradient magnitude (3 train cams).
        self.v_count = torch.zeros((0,), dtype=torch.int8, device="cuda")   # sized in create_from_pcd
        self.grad_vis = torch.zeros((0, 3), device="cuda")
        self.n_cams = 3
        # train_cor.py sets the real value when MAX_GAUSSIANS=auto (needs the loaded scene)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)
        self.optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        self.setup_functions()

    def capture(self):
        return (
            self.active_sh_degree,
            self._xyz,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.denom,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
        )
    
    def restore(self, model_args, training_args):
        (self.active_sh_degree, 
        self._xyz, 
        self._features_dc, 
        self._features_rest,
        self._scaling, 
        self._rotation, 
        self._opacity,
        self.max_radii2D, 
        xyz_gradient_accum, 
        denom,
        opt_dict, 
        self.spatial_lr_scale) = model_args
        self.training_setup(training_args)
        self.xyz_gradient_accum = xyz_gradient_accum
        self.denom = denom
        self.optimizer.load_state_dict(opt_dict)

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)
    
    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)
    
    @property
    def get_xyz(self):
        return self._xyz
    
    @property
    def get_features(self):
        features_dc = self._features_dc
        features_rest = self._features_rest
        return torch.cat((features_dc, features_rest), dim=1)
    
    @property
    def get_features_dc(self):
        return self._features_dc
    
    @property
    def get_features_rest(self):
        return self._features_rest
    
    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)
    
    @property
    def get_exposure(self):
        return self._exposure

    def get_exposure_from_name(self, image_name):
        if self.pretrained_exposures is None:
            return self._exposure[self.exposure_mapping[image_name]]
        else:
            return self.pretrained_exposures[image_name]
    
    def get_covariance(self, scaling_modifier = 1):
        return self.covariance_activation(self.get_scaling, scaling_modifier, self._rotation)

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    def create_from_pcd(self, pcd : BasicPointCloud, cam_infos : int, spatial_lr_scale : float):
        self.spatial_lr_scale = spatial_lr_scale
        fused_point_cloud = torch.tensor(np.asarray(pcd.points)).float().cuda()
        fused_color = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())
        features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        features[:, :3, 0 ] = fused_color
        features[:, 3:, 1:] = 0.0

        print("Number of points at initialisation : ", fused_point_cloud.shape[0])

        dist2 = torch.clamp_min(distCUDA2(torch.from_numpy(np.asarray(pcd.points)).float().cuda()), 0.0000001)
        scales = torch.log(torch.sqrt(dist2))[...,None].repeat(1, 3)
        rots = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
        rots[:, 0] = 1

        opacities = self.inverse_opacity_activation(0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))

        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        self.v_count = torch.zeros((self.get_xyz.shape[0],), dtype=torch.int8, device="cuda")
        self.grad_vis = torch.zeros((self.get_xyz.shape[0], self.n_cams), device="cuda")
        self.exposure_mapping = {cam_info.image_name: idx for idx, cam_info in enumerate(cam_infos)}
        self.pretrained_exposures = None
        exposure = torch.eye(3, 4, device="cuda")[None].repeat(len(cam_infos), 1, 1)
        self._exposure = nn.Parameter(exposure.requires_grad_(True))

    def training_setup(self, training_args):
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

        l = [
            {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {'params': [self._features_dc], 'lr': training_args.feature_lr, "name": "f_dc"},
            {'params': [self._features_rest], 'lr': training_args.feature_lr / 20.0, "name": "f_rest"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"}
        ]

        if self.optimizer_type == "default":
            self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        elif self.optimizer_type == "sparse_adam":
            try:
                self.optimizer = SparseGaussianAdam(l, lr=0.0, eps=1e-15)
            except:
                # A special version of the rasterizer is required to enable sparse adam
                self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)

        self.exposure_optimizer = torch.optim.Adam([self._exposure])

        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)
        
        self.exposure_scheduler_args = get_expon_lr_func(training_args.exposure_lr_init, training_args.exposure_lr_final,
                                                        lr_delay_steps=training_args.exposure_lr_delay_steps,
                                                        lr_delay_mult=training_args.exposure_lr_delay_mult,
                                                        max_steps=training_args.iterations)

    def update_learning_rate(self, iteration):
        ''' Learning rate scheduling per step '''
        if self.pretrained_exposures is None:
            for param_group in self.exposure_optimizer.param_groups:
                param_group['lr'] = self.exposure_scheduler_args(iteration)

        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
                return lr

    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        # All channels except the 3 DC
        for i in range(self._features_dc.shape[1]*self._features_dc.shape[2]):
            l.append('f_dc_{}'.format(i))
        for i in range(self._features_rest.shape[1]*self._features_rest.shape[2]):
            l.append('f_rest_{}'.format(i))
        l.append('opacity')
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        return l

    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))

        xyz = self._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()

        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

    def reset_opacity(self):
        opacities_new = self.inverse_opacity_activation(torch.min(self.get_opacity, torch.ones_like(self.get_opacity)*0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]

    def load_ply(self, path, use_train_test_exp = False):
        plydata = PlyData.read(path)
        if use_train_test_exp:
            exposure_file = os.path.join(os.path.dirname(path), os.pardir, os.pardir, "exposure.json")
            if os.path.exists(exposure_file):
                with open(exposure_file, "r") as f:
                    exposures = json.load(f)
                self.pretrained_exposures = {image_name: torch.FloatTensor(exposures[image_name]).requires_grad_(False).cuda() for image_name in exposures}
                print(f"Pretrained exposures loaded.")
            else:
                print(f"No exposure to be loaded at {exposure_file}")
                self.pretrained_exposures = None

        xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])),  axis=1)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

        extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key = lambda x: int(x.split('_')[-1]))
        assert len(extra_f_names)==3*(self.max_sh_degree + 1) ** 2 - 3
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
        # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
        features_extra = features_extra.reshape((features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))

        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key = lambda x: int(x.split('_')[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key = lambda x: int(x.split('_')[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        self._xyz = nn.Parameter(torch.tensor(xyz, dtype=torch.float, device="cuda").requires_grad_(True))
        self._features_dc = nn.Parameter(torch.tensor(features_dc, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(torch.tensor(features_extra, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._opacity = nn.Parameter(torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(True))
        self._scaling = nn.Parameter(torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True))
        self._rotation = nn.Parameter(torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(True))

        self.active_sh_degree = self.max_sh_degree

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                if stored_state is not None:
                    stored_state["exp_avg"] = torch.zeros_like(tensor)
                    stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                    del self.optimizer.state[group['params'][0]]
                    group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                    self.optimizer.state[group['params'][0]] = stored_state

                    optimizable_tensors[group["name"]] = group["params"][0]
                else:
                    # Fresh optimizer (no step taken yet, e.g. a gated teacher
                    # rebuilt mid-training): no moments to zero — just swap the
                    # parameter in and register empty state.
                    group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                    self.optimizer.state[group["params"][0]] = {}
                    optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]

        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]
        self.v_count = self.v_count[valid_points_mask]
        self.grad_vis = self.grad_vis[valid_points_mask]
        self.tmp_radii = self.tmp_radii[valid_points_mask]

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:

                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(self, new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation, new_tmp_radii, new_v=0, new_gvis=None):
        n_new = new_xyz.shape[0]
        if n_new == 0:
            return  # carving rejected every candidate (round contributes nothing)
        d = {"xyz": new_xyz,
        "f_dc": new_features_dc,
        "f_rest": new_features_rest,
        "opacity": new_opacities,
        "scaling" : new_scaling,
        "rotation" : new_rotation}

        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self.tmp_radii = torch.cat((self.tmp_radii, new_tmp_radii))
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        nv = new_v if _torch.is_tensor(new_v) else _torch.zeros((n_new,), dtype=_torch.int8, device="cuda")
        self.v_count = _torch.cat((self.v_count, nv.to(_torch.int8)))
        gv = _torch.zeros((n_new, self.grad_vis.shape[1]), device="cuda") if new_gvis is None else new_gvis
        self.grad_vis = _torch.cat((self.grad_vis, gv))

    def v_count_hist(self):
        c = _torch.bincount(self.v_count.long().flatten().cpu().clamp_min(0), minlength=self.n_cams + 1)
        return {i: int(c[i]) for i in range(self.n_cams + 1)}

    def _carve_xyz(self, new_xyz):
        """C2 free-space carving of densification candidates. True = keep.

        The observed depth d at a candidate's pixel is the REAL surface, so the carve
        target is the bracket [d(1-kappa), d(1+kappa)] with kappa = CARVE_MARGIN
        (0.10) — an interval, never a point: the DA fit is biased, and on a
        scale-broken scene a point gate would teach the model that the real surface is
        empty. A candidate is carved only when it misses the forward interval of every
        camera AND sits >0.5% off the depth the renderer currently sees. If more than
        CARVE_ABORT (0.55) would be carved, the depth fit is biased: WARN and disable
        carving for the rest of the run.
        """
        obs = self.carve_obs
        keep = torch.ones(new_xyz.shape[0], dtype=torch.bool, device=new_xyz.device)
        if obs is None or new_xyz.shape[0] == 0:
            self.last_carve_reject_frac = 0.0
            return keep
        k = float(obs["margin"])
        free_all = torch.ones_like(keep)
        seen = torch.zeros_like(keep)
        dmin = torch.full_like(new_xyz[:, 0], float("inf"))   # z / nearest surface
        for c, P, inv in zip(obs["cams"], obs["proj"], obs["inv"]):
            z, a, ins = _project(new_xyz, P, c.image_width, c.image_height)
            d_obs = inv.flatten()[a].clamp_min(1e-6).reciprocal()
            free_all &= ~ins | (z < d_obs * (1 - k)) | (z > d_obs * (1 + k))
            seen |= ins
            dmin = torch.where(ins, torch.minimum(dmin, z / d_obs), dmin)
        from gaussian_renderer import cache_surface_render as _R
        if _R.get("camera") is not None and _R.get("depth") is not None:
            c = _R["camera"]
            z, a, ins = _project(new_xyz, _R["proj"], c.image_width, c.image_height)
            inv_r = _R["depth"][0].flatten()[a]
            d_r = inv_r.clamp_min(1e-6).reciprocal()
            dmin = torch.minimum(dmin, torch.where(ins & (inv_r > 1e-6), z / d_r,
                                                   torch.full_like(z, float("inf"))))
        reject = free_all & seen & (dmin < 1 - 0.005)
        frac = float(reject.float().mean())
        self.last_carve_reject_frac = frac
        if frac > CARVE_ABORT:
            print(f"\n[carve] WARNING: reject_frac={frac:.3f} > {CARVE_ABORT} — depth fit biased, "
                  f"DISABLING carving for this run", flush=True)
            self.carve_obs = None
            self.last_carve_reject_frac = 0.0
            return keep
        return ~reject

    def _gate_norm(self, grads, grad_threshold=None):
        """C3 eligibility: a COVERAGE filter applied on top of the normal gradient
        threshold — never a replacement for it.

        measured 2026-12-13: used as a replacement it admitted 3.74% where 3DGS admits
        100% (|grad| >= 0.0001 passes almost everything). Split replaces one splat
        with two, so a 4% admission rate cannot keep pace with opacity pruning: the
        population collapsed 728 -> 8 and scored 13.10 dB. The threshold must stay.

        (a) gradient: pass the caller's own threshold unchanged
        (b) coverage: reject the per-camera gradient OUTLIERS — splats whose
            visibility pattern is far from the population mean are the single-view
            veiling set. Rejecting them costs a few percent, not the whole cloud.
        """
        mag = torch.norm(grads, dim=-1)
        if grad_threshold is None:
            big = torch.ones_like(mag, dtype=torch.bool)
        else:
            big = mag >= grad_threshold
        vis = self.grad_vis
        d = torch.norm(vis - vis.mean(0, keepdim=True), dim=-1)
        cov = d <= d.mean() + GATE_SD * d.std().clamp_min(1e-12)
        keep = big & cov
        self.last_gate_frac = float(keep.float().mean())
        return keep

    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
        if self.max_gaussians > 0 and self.get_xyz.shape[0] >= self.max_gaussians:
            return  # splat budget hit: stop splitting, else foliage scenes explode to 700k+
        n_init_points = self.get_xyz.shape[0]
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        if VGATE:
            selected_pts_mask = self._gate_norm(padded_grad[:, None], grad_threshold)
        else:
            selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values > self.percent_dense*scene_extent)
        stds = self.get_scaling[selected_pts_mask].repeat(N,1)
        means =torch.zeros((stds.size(0), 3),device="cuda")
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(self._rotation[selected_pts_mask]).repeat(N,1,1)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[selected_pts_mask].repeat(N, 1)
        new_scaling = self.scaling_inverse_activation(self.get_scaling[selected_pts_mask].repeat(N,1) / (0.8*N))
        new_rotation = self._rotation[selected_pts_mask].repeat(N,1)
        new_features_dc = self._features_dc[selected_pts_mask].repeat(N,1,1)
        new_features_rest = self._features_rest[selected_pts_mask].repeat(N,1,1)
        new_opacity = self._opacity[selected_pts_mask].repeat(N,1)
        new_tmp_radii = self.tmp_radii[selected_pts_mask].repeat(N)
        new_v = self.v_count[selected_pts_mask].repeat(N)
        new_gvis = self.grad_vis[selected_pts_mask].repeat(N, 1)
        drop_parent = None
        if self.carve_obs is not None:
            # carve the CHILD positions, then drop parent and rejected children as one
            # group: deleting a child alone would leave its parent un-split (unpool)
            keep_src = self._carve_xyz(self.get_xyz[selected_pts_mask].detach())
            keep_g = keep_src.repeat(N)
            drop_parent = selected_pts_mask.new_zeros(selected_pts_mask.shape[0])
            drop_parent[selected_pts_mask] = keep_src
            new_xyz, new_features_dc, new_features_rest = new_xyz[keep_g], new_features_dc[keep_g], new_features_rest[keep_g]
            new_opacity, new_scaling, new_rotation = new_opacity[keep_g], new_scaling[keep_g], new_rotation[keep_g]
            new_tmp_radii, new_v, new_gvis = new_tmp_radii[keep_g], new_v[keep_g], new_gvis[keep_g]
            selected_pts_mask = selected_pts_mask & ~drop_parent

        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacity,
                                   new_scaling, new_rotation, new_tmp_radii, new_v, new_gvis)

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(new_xyz.shape[0], device="cuda", dtype=bool)))
        self.prune_points(prune_filter)

    def densify_and_clone(self, grads, grad_threshold, scene_extent):
        if self.max_gaussians > 0 and self.get_xyz.shape[0] >= self.max_gaussians:
            return
        # Extract points that satisfy the gradient condition
        if VGATE:
            selected_pts_mask = self._gate_norm(grads, grad_threshold)
        else:
            selected_pts_mask = torch.where(torch.norm(grads, dim=-1) >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values <= self.percent_dense*scene_extent)
        
        new_xyz = self._xyz[selected_pts_mask]
        new_features_dc = self._features_dc[selected_pts_mask]
        new_features_rest = self._features_rest[selected_pts_mask]
        new_opacities = self._opacity[selected_pts_mask]
        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]

        new_tmp_radii = self.tmp_radii[selected_pts_mask]
        new_v = self.v_count[selected_pts_mask]
        new_gvis = self.grad_vis[selected_pts_mask]

        # no carve here: a clone sits exactly on an existing splat, which the carve guard
        # (>0.5% off the rendered surface) keeps by construction
        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacities,
                                   new_scaling, new_rotation, new_tmp_radii, new_v, new_gvis)

    def unpool_by_proximity(self, t_prox=10.0, K=3, extent=None, iteration=None):
        """FSGS proximity-guided Gaussian unpooling (CVPR 2024, +1.21 dB on LLFF 3v).

        Builds a k-NN graph over Gaussian centres; where the mean distance to the K
        nearest neighbours exceeds t_prox, inserts a new Gaussian at each edge
        midpoint (scale/opacity copied from the destination, rotation zeroed, SH
        zeroed). Opposite of brute densification: it targets unobserved gaps.

        SCALE: FSGS's t_prox=10 assumes scenes normalised so the camera radius ~1.
        Our scenes span radius 5-6.4 but point extents 100-920, so a raw metric
        threshold never fires on large scenes and always fires on small ones.
        t_prox is therefore multiplied by the scene extent (scene_extent/10) here.

        Opt-in via RAVENR_UNPOOL=1; gated to the densification window only.
        """
        if os.environ.get("RAVENR_UNPOOL", "0") != "1":
            return
        if self.max_gaussians > 0 and self.get_xyz.shape[0] >= self.max_gaussians:
            return
        if extent is None or extent <= 0:
            return
        xyz = self._xyz.detach()
        n = xyz.shape[0]
        if n < K + 1:
            return
        # FSGS's t_prox=10 assumes scenes normalised so the CAMERA radius ~1. Our
        # scenes all have camera radius 5-6.4 (it cannot discriminate them), while
        # the splat cloud spans 100-920. Scale by the CURRENT splat extent so the
        # threshold means the same thing in every scene: t_eff = 10 * extent/10.
        _lo, _hi = xyz.min(0).values, xyz.max(0).values
        _splat_extent = float((_hi - _lo).norm())
        if _splat_extent <= 0:
            return
        t_eff = t_prox * (_splat_extent / (10.0 * extent))
        # Chunked kNN: a full cdist is O(n^2) memory and OOMs on 4 GB at >100k splats.
        # Budget: chunk*n*4 B <= 256 MiB, so n=250k gives chunk 256 and n=600k gives 112.
        # A fixed chunk=8192 asked for 1.74 GiB at n=250k and raised CUDA OOM mid-run.
        chunk = int(min(8192, max(64, (256 << 20) // (4 * max(n, 1)))))
        src_list, dst_list = [], []
        for i in range(0, n, chunk):
            qi = xyz[i:i + chunk]
            d = torch.cdist(qi, xyz)                       # chunk x n only
            d[torch.arange(qi.shape[0], device=d.device), torch.arange(i, min(i + chunk, n), device=d.device)] = float("inf")
            nn_d, nn_i = torch.topk(d, K, dim=1, largest=False)
            prox = nn_d.mean(dim=1)
            sel = torch.nonzero(prox > t_eff).flatten()
            if sel.numel():
                src_list.append(i + sel)
                dst_list.append(nn_i[sel, 0])
        if not src_list:
            return
        src = torch.cat(src_list); dst = torch.cat(dst_list)
        if src.numel() > 4096:                             # cap new splats per call
            keep = torch.randperm(src.numel(), device=src.device)[:4096]
            src, dst = src[keep], dst[keep]
        new_xyz = 0.5 * (xyz[src] + xyz[dst])
        new_feat_dc = self._features_dc[dst]
        new_feat_rest = torch.zeros_like(self._features_rest[dst])
        new_opacity = self._opacity[dst]
        new_scaling = self._scaling[dst]
        new_rotation = torch.zeros_like(self._rotation[dst])
        new_rotation[:, 0] = 1.0                          # identity quaternion
        new_tmp = torch.zeros(new_xyz.shape[0], device=new_xyz.device)
        if self.carve_obs is not None:                     # C2
            keep = self._carve_xyz(new_xyz)
            new_xyz, new_feat_dc, new_feat_rest = new_xyz[keep], new_feat_dc[keep], new_feat_rest[keep]
            new_opacity, new_scaling, new_rotation = new_opacity[keep], new_scaling[keep], new_rotation[keep]
            new_tmp = new_tmp[keep]
        if VGATE:
            # midpoint inherits the destination's coverage so it keeps a grad_vis row
            self.densification_postfix(new_xyz, new_feat_dc, new_feat_rest, new_opacity,
                                       new_scaling, new_rotation, new_tmp,
                                       self.v_count[dst], self.grad_vis[dst])
            return
        self.densification_postfix(new_xyz, new_feat_dc, new_feat_rest, new_opacity,
                                   new_scaling, new_rotation, new_tmp)

    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size, radii):
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0

        self.tmp_radii = radii
        self.last_carve_reject_frac = 0.0   # reset per round, so the tail is unpool's
        n_before = self.get_xyz.shape[0]
        self.densify_and_clone(grads, max_grad, extent)
        self.densify_and_split(grads, max_grad, extent)
        self.unpool_by_proximity(float(os.environ.get("RAVENR_TPROX", "10")), extent=extent)
        if VGATE:
            # new splats are appended, so "added this round" is the tail of the array
            new_mask = torch.zeros(self.get_xyz.shape[0], dtype=torch.bool, device="cuda")
            new_mask[n_before:] = True
            self._admission_budget(new_mask)

        prune_mask = (self.get_opacity < min_opacity).squeeze()
        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)
        self.prune_points(prune_mask)
        tmp_radii = self.tmp_radii
        self.tmp_radii = None

        # strict primitive cap: keep the top-opacity primitives at exactly max_gaussians
        if self.tmp_radii is None:
            self.tmp_radii = torch.zeros(self.get_xyz.shape[0], device="cuda")
        if os.environ.get("STRICT_CAP", "0") == "1" and self.max_gaussians > 0 and self.get_xyz.shape[0] > self.max_gaussians:
            op = self.get_opacity.squeeze(-1)
            keep = torch.topk(op, self.max_gaussians).indices
            drop = torch.ones(self.get_xyz.shape[0], dtype=torch.bool, device="cuda")
            drop[keep] = False
            self.prune_points(drop)
            self.tmp_radii = None
            print(f"\n[strict-cap] trimmed {int(drop.sum())} primitives -> {self.get_xyz.shape[0]}", flush=True)

        torch.cuda.empty_cache()

    def _admission_budget(self, new_mask):
        """C3 admission budget for ONE densification round.

        ADMISSION_MODE=round (old, self-destructive): reject the WHOLE round when
        single-view entries exceed VGATE_MAX_V1 of it. Measured 2026-12-13: -5.81 dB
        (727 -> 33 splats) because in a 3-view scene most admissions ARE single-view,
        so nearly every round was wiped and opacity pruning ate the rest.

        ADMISSION_MODE=entry (default): drop only the single-view entries, capped at
        VGATE_MAX_V1 of the round. A split appends N copies of one source index, so
        its pair is contiguous in the tail: dropping by SPLAT INDEX (not by group)
        removes both halves together and never orphans a split partner.

        Entries seen by >=2 cameras still carry the geometry, so the round keeps its
        multi-view growth while the 1-view veiling population stays bounded.
        """
        n_new = int(new_mask.sum())
        if n_new == 0:
            self.last_vgate_f3 = float("nan")
            return
        with torch.no_grad():
            one_mask = new_mask & (self.v_count < 2)
            one = int(one_mask.sum())
            f3 = self._vcount_f3(new_mask)
        self.last_vgate_f3 = f3
        self.vrounds = getattr(self, "vrounds", 0) + 1
        quota = max(1, int(VGATE_MAX_V1 * n_new))
        if one <= quota:
            return
        if ADMISSION_MODE == "round":
            self.prune_points(new_mask)
            print(f"\n[vgate] round rejected: {one}/{n_new} single-view > "
                  f"{VGATE_MAX_V1:.0%} quota (f3={f3:.3f})", flush=True)
            return
        # entry mode: keep up to `quota` of the single-view entries, drop the excess.
        # Rank by index only so a split pair (contiguous tail positions) stays whole.
        idx = one_mask.nonzero(as_tuple=False).flatten()
        excess = one - quota
        drop_idx = idx[:excess]                        # contiguous tail order
        drop = torch.zeros_like(new_mask)
        drop[drop_idx] = True
        self.prune_points(drop)
        print(f"\n[vgate] entry filtered: dropped {excess}/{one} single-view of "
              f"{n_new} (quota {quota}, f3={f3:.3f})", flush=True)

    def _vcount_f3(self, mask):
        idx = mask.nonzero(as_tuple=False).flatten()
        return self.v_count[idx].ge(3).float().mean() if idx.numel() else _torch.tensor(float("nan"))

    def add_densification_stats(self, viewspace_point_tensor, update_filter, cam_idx=None):
        mag = torch.norm(viewspace_point_tensor.grad[update_filter,:2], dim=-1, keepdim=True)
        self.xyz_gradient_accum[update_filter] += mag
        self.denom[update_filter] += 1
        if VGATE and cam_idx is not None:
            self.grad_vis[update_filter, cam_idx] += mag.squeeze(1)
            v = self.v_count[update_filter]
            self.v_count[update_filter] = torch.clamp(v.to(torch.int16) + 1, max=self.n_cams).to(torch.int8)
