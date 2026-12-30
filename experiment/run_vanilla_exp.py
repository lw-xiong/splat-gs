#!/usr/bin/env python3
"""Vanilla 3DGS baseline on the protocol-correct conventional splits.

Plain single-model trainer gs/train.py WITH the pipeline's CLEAN_EXP per-camera exposure
correction (train cameras learn a 3x4 affine; eval cameras interpolate nearest train affines;
exp_meta.json written; same code path as the main arm). Same splits, iterations, densification window, resolution and seed as the reported
cells, so any delta is attributable to the method rather than the schedule.
Using train_cor with flags zeroed is NOT vanilla: its model-B photometric loss is added
unconditionally and LAMBDA_AGREE/PSEUDO/BINOC default to non-zero.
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
LEDGER = f"{HERE}/vanilla_exp.jsonl"
SCENES = ["room", "fern", "fortress", "leaves", "horns", "orchids", "trex", "flower"]


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main():
    cells = json.load(open(sys.argv[1])) if len(sys.argv) > 1 and not sys.argv[1].startswith("--") \
        else [{"scene": s, "views": 3, "seed": 1} for s in SCENES]
    force = "--force" in sys.argv
    done = set()
    if os.path.exists(LEDGER) and not force:
        for line in open(LEDGER):
            try:
                r = json.loads(line)
                if r.get("status") == "ok":
                    done.add(r["tag"])
            except Exception:
                pass
    for c in cells:
        sc, v, seed = c["scene"], c["views"], c["seed"]
        tag = f"{sc}_{v}v_vanillaexp_s{seed}"
        if tag in done:
            log(f"{tag} SKIP (done)")
            continue
        ds = f"{DATA}/{sc}_{v}vpp{c.get('set', 'C')}"
        out = f"{RUNS}/_ve_{sc}_{v}v_s{seed}"
        if not os.path.isdir(ds):
            log(f"{tag} FAILED: no split {ds}")
            continue
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env.pop("RAVENR_BRACKET", None)
        env.pop("MAX_GAUSSIANS", None)
        env.update(PATH="/opt/cuda/bin:" + env.get("PATH", ""), CUDA_HOME="/opt/cuda",
                   PYTORCH_ALLOC_CONF="expandable_segments:True", SEED=str(seed),
                   CLEAN_EXP="1")
        steps = [
            [PY, "train.py", "-s", ds, "-m", out, "--eval", "--resolution", "8",
             "--iterations", "10000", "--densify_until_iter", "7000",
             "--densify_grad_threshold", "0.0001",
             "--test_iterations", "7000", "--save_iterations", "10000", "--disable_viewer"],
            [PY, "render.py", "-m", out, "--eval", "--skip_train"],
            [PY, "metrics.py", "-m", out],
        ]
        t0 = time.time()
        ok = True
        for i, cmd in enumerate(steps):
            with open(f"{out}.step{i}.log", "w") as lf:
                rc = subprocess.run(cmd, cwd=f"{THE}/gs", env=env, stdout=lf,
                                    stderr=subprocess.STDOUT).returncode
            if rc != 0:
                log(f"{tag} FAILED step{i} rc={rc}")
                ok = False
                break
        if not ok:
            open(LEDGER, "a").write(json.dumps(
                {"tag": tag, "status": "failed", "seconds": int(time.time() - t0)}) + "\n")
            continue
        res = json.load(open(f"{out}/results.json"))
        k = sorted(res)[-1]
        rec = {"tag": tag, "scene": sc, "views": v, "seed": seed,
               "psnr": res[k]["PSNR"], "ssim": res[k]["SSIM"], "lpips": res[k]["LPIPS"],
               "status": "ok", "seconds": int(time.time() - t0)}
        open(LEDGER, "a").write(json.dumps(rec) + "\n")
        log(f"{tag} DONE {rec['seconds']}s  {rec['psnr']:.3f} / {rec['ssim']:.4f} / {rec['lpips']:.4f}")


if __name__ == "__main__":
    main()
