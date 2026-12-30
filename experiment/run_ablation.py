#!/usr/bin/env python3
"""Component ablations on top of the paper pipeline.

arm = "nodepth" : depth L1 weight 0 (init and final), bracket off. Everything else as main.
arm = "nocor"   : SNAPSHOT_TEACHER=0 and LAMBDA_AGREE=0 (no second model / no agreement loss).
                  Depth prior and exposure unchanged.
Same splits (proto C), seeds, iterations, resolution as the main cells. Paired with the main
cells of the same (scene, views, seed, cap).
Usage: python run_ablation.py cells_abl.json [--force]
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
LEDGER = f"{HERE}/ablation.jsonl"


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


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


def main():
    cells = json.load(open([a for a in sys.argv[1:] if not a.startswith("--")][0]))
    have = done_tags()
    todo = [c for c in cells if c["tag"] not in have]
    log(f"{len(cells)} requested, {len(cells)-len(todo)} done, {len(todo)} to run")
    for sc, v, seed, cap, arm in [(c["scene"], c["views"], c["seed"], c["cap"], c["arm"]) for c in todo]:
        ds = f"{DATA}/{sc}_{v}vppC"
        tag = f"{sc}_{v}v_ab{arm}_s{seed}_cap{cap}"
        out = f"{RUNS}/_c_ab_{arm}_{sc}_{v}v_cap{cap}_s{seed}"
        if not os.path.isdir(ds):
            log(f"{tag} MISSING {ds}")
            continue
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env.update(PATH="/opt/cuda/bin:" + env.get("PATH", ""), CUDA_HOME="/opt/cuda",
                   PYTORCH_ALLOC_CONF="expandable_segments:True",
                   MAX_GAUSSIANS=str(cap), CLEAN_EXP="1", SEED=str(seed),
                   LAMBDA_PSEUDO="0", BRACKET_KAPPA="0.05")
        depth_args = ["--depth_l1_weight_init", "1.0", "--depth_l1_weight_final", "0.01",
                      "--depths", "depths"]
        if arm == "nodepth":
            depth_args = ["--depth_l1_weight_init", "0.0", "--depth_l1_weight_final", "0.0"]
            env["RAVENR_BRACKET"] = "0"
            env["LAMBDA_AGREE"] = "0.5"
            env["SNAPSHOT_TEACHER"] = "500"
        elif arm == "nocor":
            env["RAVENR_BRACKET"] = "1"
            env["LAMBDA_BRACKET"] = "0.1"
            env["LAMBDA_AGREE"] = "0"
            env["SNAPSHOT_TEACHER"] = "0"
        else:
            log(f"unknown arm {arm}")
            continue
        steps = [
            [PY, "train_cor.py", "-s", ds, "-m", out, "--eval", "--resolution", "8"]
            + depth_args
            + ["--iterations", "10000", "--densify_until_iter", "7000",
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
                open(LEDGER, "a").write(json.dumps(
                    {"tag": tag, "status": f"failed_step{i}", "seconds": int(time.time() - t0)}) + "\n")
                ok = False
                break
        if not ok:
            continue
        res = json.load(open(f"{out}/results.json"))
        k = sorted(res)[-1]
        rec = {"tag": tag, "scene": sc, "views": v, "seed": seed, "cap": cap, "arm": arm,
               "psnr": res[k]["PSNR"], "ssim": res[k]["SSIM"], "lpips": res[k]["LPIPS"],
               "status": "ok", "seconds": int(time.time() - t0)}
        open(LEDGER, "a").write(json.dumps(rec) + "\n")
        log(f"{tag} DONE {rec['seconds']}s  {rec['psnr']:.3f} / {rec['ssim']:.4f} / {rec['lpips']:.4f}")


if __name__ == "__main__":
    main()
