#!/usr/bin/env python3
"""Geometry/fit probe on saved models (no retraining).

For each run dir:
  - held-out depth consistency: rendered expected depth vs the calibrated mono inverse-depth
    prior (L1 within the reliable mask, and Pearson correlation), same quantities the depth
    loss used.
  - train-view PSNR (model fit on the data it optimised) and test PSNR (already in results.json).
Reads point_cloud/iteration_10000 and cameras.json through the standard Scene loader.

Usage: python geom_probe.py out.jsonl run_dir [run_dir ...]
"""
import json
import os
import sys
from argparse import ArgumentParser

import torch

GS = "/media/hdd/Autism Coding/thesis-3dgs/gs"
sys.path.insert(0, GS)
os.chdir(GS)

from arguments import ModelParams, PipelineParams, get_combined_args  # noqa: E402
from gaussian_renderer import GaussianModel, render  # noqa: E402
from scene import Scene  # noqa: E402
import render as render_mod  # noqa: E402


def psnr(a, b):
    mse = torch.mean((a - b) ** 2).clamp_min(1e-12)
    return float(10.0 * torch.log10(1.0 / mse))


def probe(run):
    parser = ArgumentParser()
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--quiet", action="store_true")
    old = sys.argv
    sys.argv = ["geom_probe.py", "--model_path", run, "--iteration", "10000", "--quiet"]
    try:
        args = get_combined_args(parser)
    finally:
        sys.argv = old
    ds = model.extract(args)
    pipe = pipeline.extract(args)
    with torch.no_grad():
        g = GaussianModel(ds.sh_degree)
        scene = Scene(ds, g, load_iteration=10000, shuffle=False)
        bg = torch.tensor([1, 1, 1] if ds.white_background else [0, 0, 0],
                          dtype=torch.float32, device="cuda")
        exp_path = os.path.join(run, "exposure.json")
        exposures = json.load(open(exp_path)) if os.path.exists(exp_path) else {}
        out = {"run": os.path.basename(run), "test": [], "train": []}
        test_views = scene.getTestCameras()
        render_mod._attach_interpolated_exposures(run, test_views)
        for v in test_views:
            pkg = render(v, g, pipe, bg, use_trained_exp=ds.train_test_exp, separate_sh=False)
            rgb = pkg["render"]
            gt = v.original_image[0:3].cuda()
            rec = {"name": v.image_name, "psnr": psnr(rgb.clamp(0, 1), gt)}
            if getattr(v, "depth_reliable", False):
                d = pkg["depth"]
                mono = v.invdepthmap.cuda()
                mask = v.depth_mask.cuda()
                n = mask.sum().clamp_min(1.0)
                rec["depth_l1"] = float((torch.abs(d - mono) * mask).sum() / n)
                # supports are in camera rays/ndc depth; compare after robust scale (mono fit is affine)
                a = d[mask > 0].flatten()
                b = mono[mask > 0].flatten()
                if a.numel() > 100:
                    a0 = a - a.mean()
                    b0 = b - b.mean()
                    denom = a0.pow(2).sum().sqrt() * b0.pow(2).sum().sqrt()
                    rec["depth_pearson"] = float((a0 * b0).sum() / denom.clamp_min(1e-8)) \
                        if denom > 0 else 0.0
            out["test"].append(rec)
        for v in scene.getTrainCameras():
            out["train"].append(None)  # placeholder; train PSNR filled below
        out["train"] = []
        for v in scene.getTrainCameras():
            if v.image_name in exposures:
                v.exp_override = torch.tensor(exposures[v.image_name], dtype=torch.float32,
                                              device="cuda")
            pkg = render(v, g, pipe, bg, use_trained_exp=False, separate_sh=False)
            rgb = pkg["render"].clamp(0, 1)
            gt = v.original_image[0:3].cuda()
            out["train"].append({"name": v.image_name, "psnr": psnr(rgb, gt)})
    return out


def summarize(out):
    t = out["test"]
    s = {"run": out["run"], "n_test": len(t),
         "test_psnr": sum(x["psnr"] for x in t) / max(1, len(t))}
    dl = [x["depth_l1"] for x in t if "depth_l1" in x]
    dp = [x["depth_pearson"] for x in t if "depth_pearson" in x]
    if dl:
        s["depth_l1_mean"] = sum(dl) / len(dl)
    if dp:
        s["depth_corr_mean"] = sum(dp) / len(dp)
    tr = out["train"]
    s["train_psnr"] = sum(x["psnr"] for x in tr) / max(1, len(tr)) if tr else None
    return s


def main():
    out_path = sys.argv[1]
    runs = sys.argv[2:]
    mode = "a" if os.path.exists(out_path) else "w"
    with open(out_path, mode) as f:
        for run in runs:
            try:
                s = summarize(probe(run))
                f.write(json.dumps(s) + "\n")
                f.flush()
                print(json.dumps(s), flush=True)
            except Exception as e:
                print("FAIL", run, repr(e), flush=True)


if __name__ == "__main__":
    main()
