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
from scene import Scene
import os
import json
from tqdm import tqdm
from os import makedirs
from gaussian_renderer import render
import torchvision
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel
try:
    from diff_gaussian_rasterization import SparseGaussianAdam
    SPARSE_ADAM_AVAILABLE = True
except:
    SPARSE_ADAM_AVAILABLE = False


def _attach_interpolated_exposures(model_path, views):
    """Clean exposure arm: for eval cameras, lerp the exposure affine between
    the two nearest TRAINING cameras in capture order (train-side info only)."""
    meta_p = os.path.join(model_path, "exp_meta.json")
    exp_p = os.path.join(model_path, "exposure.json")
    if not (os.path.exists(meta_p) and os.path.exists(exp_p)):
        return
    train_names = json.loads(open(meta_p).read())["train_names"]
    exposures = json.loads(open(exp_p).read())
    missing = [n for n in train_names if n not in exposures]
    if missing:
        print("[exp-lerp] missing train exposures for {}...; skipping overrides".format(missing[:2]))
        return
    all_names = sorted(set(train_names) | {v.image_name for v in views})
    train_set = set(train_names)
    n_att = 0
    for v in views:
        if v.image_name in train_set:
            continue
        i = all_names.index(v.image_name)
        left = next((j for j in range(i - 1, -1, -1) if all_names[j] in train_set), None)
        right = next((j for j in range(i + 1, len(all_names)) if all_names[j] in train_set), None)
        if left is None and right is None:
            continue
        if left is None:
            e = exposures[all_names[right]]
        elif right is None:
            e = exposures[all_names[left]]
        else:
            w = (i - left) / (right - left)
            ea, eb = exposures[all_names[left]], exposures[all_names[right]]
            e = [[ea[r][c] * (1 - w) + eb[r][c] * w for c in range(4)] for r in range(3)]
        v.exp_override = torch.tensor(e, dtype=torch.float32, device="cuda")
        n_att += 1
    print(f"[exp-lerp] interpolated eval exposure attached to {n_att} eval cameras")


def render_set(model_path, name, iteration, views, gaussians, pipeline, background, train_test_exp, separate_sh):
    render_path = os.path.join(model_path, name, "ours_{}".format(iteration), "renders")
    gts_path = os.path.join(model_path, name, "ours_{}".format(iteration), "gt")

    makedirs(render_path, exist_ok=True)
    makedirs(gts_path, exist_ok=True)

    if not train_test_exp:
        _attach_interpolated_exposures(model_path, views)

    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
        rendering = render(view, gaussians, pipeline, background, use_trained_exp=train_test_exp, separate_sh=separate_sh)["render"]
        gt = view.original_image[0:3, :, :]

        if args.train_test_exp:
            rendering = rendering[..., rendering.shape[-1] // 2:]
            gt = gt[..., gt.shape[-1] // 2:]

        torchvision.utils.save_image(rendering, os.path.join(render_path, '{0:05d}'.format(idx) + ".png"))
        torchvision.utils.save_image(gt, os.path.join(gts_path, '{0:05d}'.format(idx) + ".png"))

def render_sets(dataset : ModelParams, iteration : int, pipeline : PipelineParams, skip_train : bool, skip_test : bool, separate_sh: bool):
    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)

        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        if not skip_train:
             render_set(dataset.model_path, "train", scene.loaded_iter, scene.getTrainCameras(), gaussians, pipeline, background, dataset.train_test_exp, separate_sh)

        if not skip_test:
             render_set(dataset.model_path, "test", scene.loaded_iter, scene.getTestCameras(), gaussians, pipeline, background, dataset.train_test_exp, separate_sh)

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)
    print("Rendering " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    render_sets(model.extract(args), args.iteration, pipeline.extract(args), args.skip_train, args.skip_test, SPARSE_ADAM_AVAILABLE)