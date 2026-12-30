#!/usr/bin/env python3
"""Refresh the release/ bundle from the live thesis-3dgs tree (revision 4)."""
import json
import os
import shutil
import subprocess

THE = "/media/hdd/Autism Coding/thesis-3dgs"
REL = f"{THE}/release"
RUNS = f"{THE}/runs"
ARC = f"{THE}/runs_archive"
EXP = f"{THE}/experiment"


def cp(src, dst):
    if os.path.exists(src):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.isdir(src):
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)


def main():
    # paper
    cp(f"{THE}/paper/paper.pdf", f"{REL}/paper/paper.pdf")
    cp(f"{THE}/paper/paper.html", f"{REL}/paper/paper.html")
    cp(f"{THE}/paper/BRIEF.md", f"{REL}/paper/BRIEF.md")
    # results
    os.makedirs(f"{REL}/results", exist_ok=True)
    for f in ["results.json", "results.md", "cells.csv"]:
        cp(f"{THE}/results/{f}", f"{REL}/results/{f}")
    for f in os.listdir(f"{THE}/results"):
        if f.startswith("fig_paper_") and f.endswith(".png"):
            cp(f"{THE}/results/{f}", f"{REL}/results/{f}")
    # experiment scripts, ledgers, cell lists
    os.makedirs(f"{REL}/experiment", exist_ok=True)
    for f in os.listdir(EXP):
        if f.endswith((".py", ".jsonl", ".json", ".txt", ".sh")):
            cp(f"{EXP}/{f}", f"{REL}/experiment/{f}")
    # code: copy modified runtime files and write diff against previous release snapshot
    diff_lines = []
    for relf in ["train.py", "scene/gaussian_model.py", "gaussian_renderer/__init__.py",
                 "train_cor.py", "render.py", "metrics.py", "scene/__init__.py"]:
        old = f"{REL}/code/{relf}"
        new = f"{THE}/gs/{relf}"
        if os.path.exists(new):
            if os.path.exists(old):
                d = subprocess.run(["diff", "-u", old, new], capture_output=True, text=True).stdout
                if d:
                    diff_lines.append(d)
            cp(new, f"{REL}/code/{relf}")
    os.makedirs(f"{REL}/patches", exist_ok=True)
    if diff_lines:
        open(f"{REL}/patches/revision4.diff", "w").write("".join(diff_lines))
    cp(f"{THE}/gs/scene/gaussian_model.py", f"{REL}/code/scene/gaussian_model.py")
    cp(f"{THE}/gs/train.py", f"{REL}/code/train.py")
    # configs per cell
    cfgd = f"{REL}/configs"
    if os.path.exists(cfgd):
        shutil.rmtree(cfgd)
    os.makedirs(cfgd)
    ledgers = {
        "campaign.jsonl": ["_c_{sc}_{v}v_cap{cap}_s{sd}"],
        "vanilla.jsonl": ["_v_{sc}_{v}v_s{sd}"],
        "vanilla_exp.jsonl": ["_ve_{sc}_{v}v_s{sd}"],
        "strict.jsonl": ["_cS_{sc}_{v}v_cap{cap}_s{sd}"],
    }
    n = 0
    for fn, pats in ledgers.items():
        p = f"{EXP}/{fn}"
        if not os.path.exists(p):
            continue
        for l in open(p):
            try:
                r = json.loads(l)
            except Exception:
                continue
            if r.get("status") != "ok":
                continue
            cap = r.get("cap", "")
            pat = pats[0].format(sc=r["scene"], v=r["views"], sd=r["seed"], cap=cap)
            for base in (RUNS, ARC):
                d = f"{base}/{pat}/cfg_args"
                if os.path.exists(d):
                    shutil.copy2(d, f"{cfgd}/{r['tag']}.cfg_args")
                    n += 1
                    break
    for l in open(f"{EXP}/ablation.jsonl"):
        try:
            r = json.loads(l)
        except Exception:
            continue
        if r.get("status") != "ok":
            continue
        pat = f"_c_ab_{r['arm']}_{r['scene']}_{r['views']}v_cap{r['cap']}_s{r['seed']}"
        for base in (RUNS, ARC):
            d = f"{base}/{pat}/cfg_args"
            if os.path.exists(d):
                shutil.copy2(d, f"{cfgd}/{r['tag']}.cfg_args")
                n += 1
                break
    # rebuilt leaves COLMAP model
    lcol = f"{REL}/colmap/leaves_rebuilt"
    os.makedirs(lcol, exist_ok=True)
    src = "/media/hdd/thes-data/data/llff/leaves_3vppC/sparse/0"
    for f in ["cameras.bin", "images.bin", "points3D.bin", "points3D.ply", "depth_params.json", "test.txt"]:
        cp(f"{src}/{f}", f"{lcol}/{f}")
    # upstream baselines unchanged: keep previous repo-commits/patches
    print("release refreshed: configs", n)


if __name__ == "__main__":
    main()
