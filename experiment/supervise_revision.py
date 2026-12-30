#!/usr/bin/env python3
"""Supervise the remaining ablation queue, restart on stall/death, then rebuild paper+PDF.

Checks every 60 s:
  * ok count in ablation.jsonl (unique ok tags) vs cells_abl.json (96)
  * a run_ablation.py process is alive; if not and ok < 96 -> relaunch (skips done via ledger)
  * stall: no new ledger line for > 20 min with an ablation process alive -> if GPU is idle
    (< 400 MiB used, < 5 % util) kill the stale python steps and relaunch
Log appended to supervise.log; exits 0 after final rebuild (writes SUPERVISE_DONE).
"""
import json
import os
import re
import signal
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
THE = "/media/hdd/Autism Coding/thesis-3dgs"
PY = f"{THE}/.venv/bin/python"
CELLS = f"{HERE}/cells_abl.json"
LEDGER = f"{HERE}/ablation.jsonl"
LOG = f"{HERE}/supervise.log"
DONE = f"{HERE}/SUPERVISE_DONE"


def log(m):
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {m}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def ok_tags():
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


def pids(pattern):
    out = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True).stdout.split()
    return [int(x) for x in out if x.isdigit() and int(x) != os.getpid()]


def gpu_state():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20).stdout.strip().splitlines()[0]
        mem, util = [int(x.strip()) for x in out.split(",")]
        return mem, util
    except Exception:
        return -1, -1


def launch():
    f = open(f"{HERE}/chain_revision.out", "a")
    subprocess.Popen(["bash", "-c", f"cd {json.dumps(HERE)} && {PY} run_ablation.py cells_abl.json"],
                     stdout=f, stderr=subprocess.STDOUT, start_new_session=True)


def kill_ablation():
    for pat in ("run_ablation.py", "_c_ab_", "train_cor.py"):
        for pid in pids(pat):
            try:
                os.kill(pid, signal.SIGTERM)
                log(f"killed {pid} ({pat})")
            except ProcessLookupError:
                pass
    time.sleep(5)
    for pat in ("run_ablation.py", "_c_ab_", "train_cor.py"):
        for pid in pids(pat):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def finalize():
    log("all ablation cells ok -> rebuilding results, figures, paper, PDF")
    cmds = [
        (f"cd {json.dumps(HERE)} && env -u PYTHONPATH {PY} make_results.py", "make_results"),
        (f"cd {json.dumps(HERE)} && .plotvenv/bin/python plot_paper.py", "plot_paper"),
        (f"cd {json.dumps(HERE)} && env -u PYTHONPATH {PY} build_paper.py", "build_paper"),
        (f'cd "/media/hdd/Autism Coding/thesis-3dgs/paper" && ~/.cache/ms-playwright/chromium_headless_shell-1255/'
         f'chrome-headless-shell-linux64/chrome-headless-shell --headless --no-sandbox --disable-gpu '
         f'--no-pdf-header-footer --print-to-pdf="$PWD/paper.pdf" "file://$PWD/paper.html"', "pdf"),
    ]
    for cmd, name in cmds:
        r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=600)
        tail = (r.stdout.strip().splitlines() or [""])[-1][:200]
        log(f"{name}: rc={r.returncode} {tail}")
        if r.returncode != 0:
            log(f"{name}: stderr {r.stderr[-500:]}")
            return False
    return True


def main():
    cells = json.load(open(CELLS))
    want = {c["tag"] for c in cells}
    total = len(want)
    log(f"supervisor start: {total} ablation cells requested")
    last_ok, last_check, last_action = 0, 0.0, time.time()
    if not pids("run_ablation.py"):
        launch()
    last_action = time.time()
    while True:
        now = time.time()
        ok = len(ok_tags() & want)
        if ok >= total:
            for _ in range(30):
                if not pids("run_ablation.py") and not pids("_c_ab_"):
                    break
                time.sleep(10)
            if finalize():
                open(DONE, "w").write(time.strftime("%c"))
                log(f"SUPERVISE_DONE ok={ok}/{total}")
                return 0
            time.sleep(60)
            continue
        running = bool(pids("run_ablation.py"))
        if not running:
            if now - last_action > 90:
                log(f"ok {ok}/{total}; no run_ablation process -> relaunch")
                launch()
                last_action = now
        else:
            mtime = os.path.getmtime(LEDGER) if os.path.exists(LEDGER) else 0
            # fresh (re)start gets 30 min grace so the first cell may finish (max cell ~21 min)
            idle_for = now - max(mtime, last_action)
            if idle_for > 1800:
                mem, util = gpu_state()
                if mem >= 0 and mem < 400 and util < 5:
                    log(f"STALL: ok {ok}/{total}, no ledger line {idle_for/60:.0f} min, gpu {mem} MiB {util}% -> restart")
                    kill_ablation()
                    time.sleep(3)
                    launch()
                    last_action = now
                    last_ok = ok
                    continue
                elif idle_for > 3600 and mem < 0:
                    log(f"STALL(no nvidia-smi): ok {ok}/{total}, idle {idle_for/60:.0f} min -> restart")
                    kill_ablation(); launch(); last_action = now; continue
        if now - last_check >= 600 or ok != last_ok:
            mem, util = gpu_state()
            last_tag = ""
            if os.path.exists(LEDGER):
                for line in open(LEDGER):
                    try:
                        r = json.loads(line)
                        if r.get("status") == "ok":
                            last_tag = r.get("tag", "")
                    except Exception:
                        pass
            log(f"ok {ok}/{total}  last={last_tag}  gpu={mem}MiB/{util}%  running={running}")
            last_check, last_ok = now, ok
        time.sleep(60)


if __name__ == "__main__":
    raise SystemExit(main())
