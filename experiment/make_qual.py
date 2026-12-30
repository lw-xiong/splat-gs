#!/usr/bin/env python3
"""Qualitative 3-view panel: fortress (loses) vs orchids (gains), B150 vs B650, seed 1.

Rows: held-out render, |error| map vs reference (x4), rendered expected depth, training-view render.
Picks the held-out view with the largest |PSNR(B650)-PSNR(B150)| from per_view.json (view index map
is identical for both arms; saved name list printed). Writes results/fig_paper_qual.png.
"""
import json
import os
import sys
from argparse import ArgumentParser

import numpy as np
import torch
from PIL import Image, ImageDraw

GS = "/media/hdd/Autism Coding/thesis-3dgs/gs"
ARC = "/media/hdd/Autism Coding/thesis-3dgs/runs_archive"
OUT = "/media/hdd/Autism Coding/thesis-3dgs/results/fig_paper_qual.png"
sys.path.insert(0, GS)
os.chdir(GS)
from arguments import ModelParams, PipelineParams, get_combined_args  # noqa: E402
from gaussian_renderer import GaussianModel, render  # noqa: E402
from scene import Scene  # noqa: E402
import render as render_mod  # noqa: E402


def load_args(run):
    parser = ArgumentParser()
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--quiet", action="store_true")
    old = sys.argv
    sys.argv = ["make_qual.py", "--model_path", run, "--iteration", "10000", "--quiet"]
    try:
        args = get_combined_args(parser)
    finally:
        sys.argv = old
    return model.extract(args), pipeline.extract(args)


def to_hwc(t):
    a = t.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    return (a * 255).astype(np.uint8)


def depth_rgb(d):
    a = d.detach().cpu().float().squeeze().numpy()
    lo, hi = np.percentile(a, 2), np.percentile(a, 98)
    x = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
    # simple blue-cyan-yellow-red ramp (no matplotlib in the training venv)
    stops = np.array([[0.0, 0.0, 0.35], [0.0, 0.55, 0.85], [0.2, 0.85, 0.5], [0.95, 0.85, 0.1], [0.7, 0.05, 0.05]])
    pos = x * (len(stops) - 1)
    i0 = np.floor(pos).astype(int); i1 = np.minimum(i0 + 1, len(stops) - 1); f = (pos - i0)[..., None]
    cm = stops[i0] * (1 - f) + stops[i1] * f
    return (cm * 255).astype(np.uint8)


def pick_view(scene):
    pa = json.load(open(f"{ARC}/_c_{scene}_3v_capauto_s1/per_view.json"))["ours_10000"]["PSNR"]
    pb = json.load(open(f"{ARC}/_c_{scene}_3v_cap650000_s1/per_view.json"))["ours_10000"]["PSNR"]
    names = sorted(set(pa) & set(pb))
    best = max(names, key=lambda n: abs(pb[n] - pa[n]))
    return names, best


def render_run(run, view_idx, train_idx=0):
    ds, pipe = load_args(run)
    with torch.no_grad():
        g = GaussianModel(ds.sh_degree)
        scene = Scene(ds, g, load_iteration=10000, shuffle=False)
        bg = torch.tensor([1, 1, 1] if ds.white_background else [0, 0, 0], dtype=torch.float32, device="cuda")
        tests = scene.getTestCameras()
        render_mod._attach_interpolated_exposures(run, tests)
        v = tests[view_idx]
        pkg = render(v, g, pipe, bg, use_trained_exp=ds.train_test_exp, separate_sh=False)
        rgb_t = pkg["render"].clamp(0, 1)
        depth_t = pkg["depth"].clone()
        gt_t = v.original_image[0:3].cuda()
        err = (rgb_t - gt_t).abs().mean(dim=0, keepdim=True)
        tr = scene.getTrainCameras()[train_idx]
        exposures = json.load(open(os.path.join(run, "exposure.json"))) if os.path.exists(os.path.join(run, "exposure.json")) else {}
        if tr.image_name in exposures:
            tr.exp_override = torch.tensor(exposures[tr.image_name], dtype=torch.float32, device="cuda")
        pkg_tr = render(tr, g, pipe, bg, use_trained_exp=False, separate_sh=False)
        train_rgb = pkg_tr["render"].clamp(0, 1)
    return to_hwc(rgb_t), to_hwc(gt_t), err.cpu(), depth_t, to_hwc(train_rgb)


def main():
    imgs = {}
    picked = {}
    for sc in ("fortress", "orchids"):
        names, best = pick_view(sc)
        idx = names.index(best)
        picked[sc] = best
        for cap in ("capauto", "cap650000"):
            run = f"{ARC}/_c_{sc}_3v_{cap}_s1"
            rgb, gt, err, dep, tr = render_run(run, idx)
            e = np.clip(err.squeeze().numpy() * 4.0, 0, 1)
            e = (e * 255).astype(np.uint8)
            e3 = np.stack([e, e, e], -1)
            imgs[(sc, cap)] = (rgb, e3, depth_rgb(dep), tr)
    H, W = imgs[("fortress", "capauto")][0].shape[:2]
    CW = W + 8
    canvas = Image.new("RGB", (CW * 4, (H + 26) * 4 + 4), "white")
    dr = ImageDraw.Draw(canvas)
    cols = [("fortress", "capauto", "fortress B150"), ("fortress", "cap650000", "fortress B650"),
            ("orchids", "capauto", "orchids B150"), ("orchids", "cap650000", "orchids B650")]
    rows = ["held-out render", "abs error (x4)", "rendered expected depth", "training-view render"]
    for ci, (sc, cap, lab) in enumerate(cols):
        rgb, e3, dep, tr = imgs[(sc, cap)]
        x = ci * CW
        dr.rectangle([x, 0, x + W, canvas.height], fill="white")
        dr.text((x + 4, 4), f"{lab}  (test idx {picked[sc]})", fill="black")
        for ri, im in enumerate((rgb, e3, dep, tr)):
            y = 22 + ri * (H + 24)
            canvas.paste(Image.fromarray(im), (x + 4, y + 20))
            dr.text((x + 6, y + 4), rows[ri], fill="black")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    canvas.save(OUT)
    print("wrote", OUT, canvas.size, "picked", picked)


if __name__ == "__main__":
    main()
