#!/usr/bin/env python3
"""Strict primitive-count cap arm: identical to the main pipeline cells but the cap is
hard (train_cor + STRICT_CAP=1 trims to top-opacity primitives at exactly MAX_GAUSSIANS).

Each cell is (scene, views, seed, cap). cap="auto" uses the density-derived heuristic under test;
cap="650000" removes it. Everything else is held fixed across cells, so a difference between two
cells is attributable to the cap.

Usage:
  python run_campaign.py cells.json [--force]
Results append to campaign.jsonl; re-running skips cells already in the ledger.
"""
import json
import os
import subprocess
import sys
import time

THE = "/media/hdd/Autism Coding/thesis-3dgs"
PY = f"{THE}/.venv/bin/python"
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = "/media/hdd/thes-data/data/llff"
RUNS = f"{THE}/runs"
LEDGER = f"{HERE}/strict.jsonl"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def gpu_busy():
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid",
                              "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        return bool(out)
    except Exception:
        return False


def done_tags():
    tags = set()
    if os.path.exists(LEDGER):
        for line in open(LEDGER):
            try:
                r = json.loads(line)
                if r.get("status") == "ok":
                    tags.add(r["tag"])
            except Exception:
                pass
    return tags


def run_cell(cell):
    sc, v, seed, cap = cell["scene"], cell["views"], cell["seed"], cell["cap"]
    tag = f"{sc}_{v}vS_s{seed}_cap{cap}"
    ds = f"{DATA}/{sc}_{v}vpp{cell.get('set', 'C')}"
    out = f"{RUNS}/_cS_{sc}_{v}v_cap{cap}_s{seed}"
    if not os.path.isdir(ds):
        log(f"{tag} MISSING dataset {ds}")
        return None
    while gpu_busy():
        time.sleep(30)

    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.update(PATH="/opt/cuda/bin:" + env.get("PATH", ""), CUDA_HOME="/opt/cuda",
               PYTORCH_ALLOC_CONF="expandable_segments:True",
               RAVENR_BRACKET="1", LAMBDA_BRACKET="0.1", BRACKET_KAPPA="0.05",
               MAX_GAUSSIANS=str(cap), CLEAN_EXP="1", SNAPSHOT_TEACHER="500",
               LAMBDA_AGREE="0.5", LAMBDA_PSEUDO="0", SEED=str(seed), STRICT_CAP="1")
    steps = [
        [PY, "train_cor.py", "-s", ds, "-m", out, "--eval", "--resolution", "8",
         "--depths", "depths",
         "--depth_l1_weight_init", "1.0", "--depth_l1_weight_final", "0.01",
         "--iterations", "10000", "--densify_until_iter", "7000",
         "--densify_grad_threshold", "0.0001",
         "--test_iterations", "7000", "--save_iterations", "10000", "--disable_viewer"],
        [PY, "render.py", "-m", out, "--eval", "--skip_train"],
        [PY, "metrics.py", "-m", out],
    ]
    t0 = time.time()
    for i, cmd in enumerate(steps):
        with open(f"{out}.step{i}.log", "w") as lf:
            rc = subprocess.run(cmd, cwd=f"{THE}/gs", env=env, stdout=lf,
                                stderr=subprocess.STDOUT).returncode
        if rc != 0:
            log(f"{tag} FAILED step{i} rc={rc}")
            rec = {"tag": tag, "scene": sc, "views": v, "seed": seed, "cap": cap,
                   "status": f"failed_step{i}", "seconds": int(time.time() - t0)}
            open(LEDGER, "a").write(json.dumps(rec) + "\n")
            return rec
    d = json.load(open(f"{out}/results.json"))
    k = sorted(d)[-1]
    rec = {"tag": tag, "scene": sc, "views": v, "seed": seed, "cap": cap,
           "psnr": d[k]["PSNR"], "ssim": d[k]["SSIM"], "lpips": d[k]["LPIPS"],
           "status": "ok", "seconds": int(time.time() - t0)}
    open(LEDGER, "a").write(json.dumps(rec) + "\n")
    log(f"{tag} DONE {rec['seconds']}s  {rec['psnr']:.3f} / {rec['ssim']:.4f} / {rec['lpips']:.4f}")
    return rec


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    force = "--force" in sys.argv
    cells = json.load(open(args[0]))
    have = done_tags()
    todo = [c for c in cells if force or
            f"{c['scene']}_{c['views']}vS_s{c['seed']}_cap{c['cap']}" not in have]
    log(f"{len(cells)} cells requested, {len(cells)-len(todo)} already done, {len(todo)} to run")
    for c in todo:
        run_cell(c)

    rows = [json.loads(l) for l in open(LEDGER)] if os.path.exists(LEDGER) else []
    latest = {}
    for r in rows:
        latest[r["tag"]] = r
    ok = [r for r in latest.values() if r.get("status") == "ok"]
    log(f"--- ledger: {len(ok)} ok, {len(rows)-len(ok)} failed ---")


if __name__ == "__main__":
    main()
