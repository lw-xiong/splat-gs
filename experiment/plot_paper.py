#!/usr/bin/env python3
"""Paper figures from results.json (single source of truth for every plotted number)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = "/media/hdd/Autism Coding/thesis-3dgs/results"
SCENES = ["room", "fern", "fortress", "leaves", "horns", "orchids", "trex", "flower"]
COL = {"on": "#3a6ea5", "off": "#c98b2e", "van": "#5b8a72"}


def main():
    r = json.load(open(f"{OUT}/results.json"))
    d = r["deltas"]
    views = ["3", "6", "9"]
    scenes = SCENES
    x = np.arange(len(scenes))
    w = 0.26

    fig, ax = plt.subplots(figsize=(7.4, 3.3), dpi=170)
    for i, v in enumerate(views):
        if v not in d:
            continue
        vals = [d[v][s]["mean"] if s in d[v] else np.nan for s in scenes]
        ax.bar(x + (i - 1) * w, vals, width=w, label=f"{v} views",
               color=["#9db8d2", "#5b8fc7", "#2c5d8f"][i], edgecolor="black", linewidth=0.35)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(scenes, rotation=18, ha="right", fontsize=8)
    ax.set_ylabel("Δ PSNR, B650 − B150 (dB)", fontsize=8)
    ax.set_title("Effect of raising the budget threshold 150k → 650k, by view count", fontsize=9)
    ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="lower left")
    ax.tick_params(labelsize=7.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_paper_delta.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.4, 3.3), dpi=170)
    van = r["vanilla"]["3"]
    keys = [("plain 3DGS", "vanilla", "#5b8a72"), ("+ exposure", "vanilla_exp", "#7d6b9e"),
            ("B150", "ours_on", COL["on"]), ("B650", "ours_off", COL["off"])]
    w4 = 0.2
    for i, (k, fld, col) in enumerate(keys):
        vals = [van[s].get(fld) if van[s].get(fld) is not None else np.nan for s in scenes]
        ax.bar(x + (i - 1.5) * w4, vals, width=w4, label=k, color=col, edgecolor="black", linewidth=0.35)
    ax.set_xticks(x); ax.set_xticklabels(scenes, rotation=18, ha="right", fontsize=8)
    ax.set_ylabel("Test PSNR (dB)", fontsize=8)
    ax.set_title("3-view LLFF: plain 3DGS, exposure-corrected 3DGS and two budget thresholds", fontsize=9)
    ax.legend(frameon=False, fontsize=7.5, ncol=4)
    ax.tick_params(labelsize=7.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_paper_vanilla.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.4, 3.2), dpi=170)
    vs = ["3", "6", "9"]
    lines = [("plain 3DGS", "vanilla", "#5b8a72", "o"), ("+ exposure", "vanilla_exp", "#7d6b9e", "^"),
             ("B150", "ours_on", COL["on"], "s"), ("B650", "ours_off", COL["off"], "D")]
    for k, fld, col, mk in lines:
        ys = []
        for v in vs:
            per = r["vanilla"].get(v, {})
            rows = [per[s] for s in scenes if s in per and per[s].get("vanilla_exp") is not None]
            if not rows:
                ys.append(np.nan); continue
            vals = [e.get(fld) for e in rows if e.get(fld) is not None]
            ys.append(np.mean(vals) if vals else np.nan)
        ax.plot([3, 6, 9], ys, marker=mk, lw=1.4, label=k, color=col)
    ax.set_xticks([3, 6, 9]); ax.set_xlabel("training views", fontsize=8)
    ax.set_ylabel("mean test PSNR (dB)", fontsize=8)
    ax.set_title("Mean PSNR vs view count (scenes with both vanilla arms)", fontsize=9)
    ax.legend(frameon=False, fontsize=7.5); ax.tick_params(labelsize=7.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_paper_vanviews.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 3.0), dpi=170)
    on_m = [np.mean([d[v][s]["on"] for s in scenes]) for v in views]
    off_m = [np.mean([d[v][s]["off"] for s in scenes]) for v in views]
    ax.plot([3, 6, 9], on_m, "o-", color=COL["on"], label="B150")
    ax.plot([3, 6, 9], off_m, "s-", color=COL["off"], label="B650")
    ax.set_xticks([3, 6, 9]); ax.set_xlabel("training views", fontsize=8)
    ax.set_ylabel("mean test PSNR (dB)", fontsize=8)
    ax.set_title("8-scene mean PSNR vs view count", fontsize=9)
    ax.legend(frameon=False, fontsize=7.5); ax.tick_params(labelsize=7.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_paper_mean.png"); plt.close(fig)
    print("wrote fig_paper_delta.png fig_paper_vanilla.png fig_paper_vanviews.png fig_paper_mean.png")


if __name__ == "__main__":
    main()
