#!/usr/bin/env python3
"""Rebuild the ledger from the surviving run directories.

The scratch directory holding the original ledger was deleted mid-run. Every cell still has
its run dir under thes2/runs with results.json, per-view files and step logs, so the ledger is
reconstructed from those — no numbers are invented; anything without a results.json is skipped.
"""
import glob
import json
import os
import re

RUNS = "/media/hdd/Autism Coding/thesis-3dgs/runs"
OUT = "/media/hdd/Autism Coding/thesis-3dgs/experiment"
SCENES = ["room", "fern", "fortress", "leaves", "horns", "orchids", "trex", "flower"]


def read_res(d):
    p = os.path.join(d, "results.json")
    if not os.path.exists(p):
        return None
    try:
        r = json.load(open(p))
    except Exception:
        return None
    k = sorted(r)[-1]
    return r[k]


def auto_cap(sc, v, seed):
    p = f"{RUNS}/_c_{sc}_{v}v_capauto_s{seed}.step0.log"
    if not os.path.exists(p):
        return None
    m = re.search(r"MAX_GAUSSIANS auto = (\d+)", open(p, errors="ignore").read())
    return int(m.group(1)) if m else None


def main():
    os.makedirs(OUT, exist_ok=True)
    camp, van = [], []
    for d in sorted(glob.glob(f"{RUNS}/_c_*")):
        if not os.path.isdir(d):
            continue
        b = os.path.basename(d)
        m = re.match(r"_c_(\w+)_(3|6|9)v_cap(auto|650000)_s(\d+)$", b)
        if not m:
            continue
        sc, v, cap, sd = m.group(1), int(m.group(2)), m.group(3), int(m.group(4))
        if sc not in SCENES:
            continue
        res = read_res(d)
        if res is None:
            continue
        camp.append({"tag": f"{sc}_{v}vC_s{sd}_cap{cap}", "scene": sc, "views": v, "seed": sd,
                     "cap": cap, "psnr": res["PSNR"], "ssim": res["SSIM"],
                     "lpips": res["LPIPS"], "status": "ok"})
    for d in sorted(glob.glob(f"{RUNS}/_v_*")):
        if not os.path.isdir(d):
            continue
        m = re.match(r"_v_(\w+)_(3|6|9)v_s(\d+)$", os.path.basename(d))
        if not m:
            continue
        sc, v, sd = m.group(1), int(m.group(2)), int(m.group(3))
        res = read_res(d)
        if res is None:
            continue
        van.append({"tag": f"{sc}_{v}v_vanilla_s{sd}", "scene": sc, "views": v, "seed": sd,
                    "psnr": res["PSNR"], "ssim": res["SSIM"], "lpips": res["LPIPS"],
                    "status": "ok"})

    with open(f"{OUT}/campaign.jsonl", "w") as f:
        for r in camp:
            f.write(json.dumps(r) + "\n")
    with open(f"{OUT}/vanilla.jsonl", "w") as f:
        for r in van:
            f.write(json.dumps(r) + "\n")
    print(f"recovered {len(camp)} campaign cells, {len(van)} vanilla cells -> {OUT}")
    from collections import Counter
    print("by views:", dict(Counter(r["views"] for r in camp)))
    print("3v seeds:", dict(Counter((r["scene"], r["seed"]) for r in camp if r["views"] == 3)))


if __name__ == "__main__":
    main()
