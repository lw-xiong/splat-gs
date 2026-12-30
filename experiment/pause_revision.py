#!/usr/bin/env python3
"""Pause all thesis-3dgs training/supervision at today's pause time (default 12:45).

Order matters: stop supervisor first (else it relaunches), then runner, then trainer/eval.
Leaves ledgers intact; resume with: python3 supervise_revision.py (same dir).
Writes PAUSED.txt and exits when GPU is idle.
"""
import json
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PAUSE_AT = "12:45:00"


def now_hms():
    return time.strftime("%H:%M:%S")


def pids(pattern):
    out = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True).stdout.split()
    own = {os.getpid(), os.getppid()}
    return [int(x) for x in out if x.isdigit() and int(x) not in own]


def kill_pattern(pattern, sig):
    for p in pids(pattern):
        try:
            os.kill(p, sig)
            log(f"  sent {signal.Signals(sig).name} to {p} ({pattern})")
        except ProcessLookupError:
            pass


def log(m):
    line = f"[{now_hms()}] {m}"
    print(line, flush=True)


def main():
    target = PAUSE_AT
    if len(sys.argv) > 1:
        target = sys.argv[1]
    while time.strftime("%H:%M:%S") < target:
        time.sleep(2)
    log(f"pause time {target} reached -> stopping supervisor and GPU jobs")
    # 1. supervisor & waiter chains first
    for pat in ("supervise_revision.py", "chain_revision.sh", "finish_revision.sh"):
        kill_pattern(pat, signal.SIGTERM)
    time.sleep(3)
    for pat in ("supervise_revision.py", "chain_revision.sh"):
        kill_pattern(pat, signal.SIGKILL)
    # 2. runners
    for pat in ("run_ablation.py", "run_vanilla.py", "run_campaign.py"):
        kill_pattern(pat, signal.SIGTERM)
    time.sleep(2)
    kill_pattern("run_ablation.py", signal.SIGKILL)
    # 3. trainer / eval under the thes2 venv only
    for pat in (r"thes2/\.venv/bin/python .*train_cor\.py", r"thes2/\.venv/bin/python .*train\.py",
                r"thes2/\.venv/bin/python .*render\.py", r"thes2/\.venv/bin/python .*metrics\.py"):
        kill_pattern(pat, signal.SIGTERM)
    time.sleep(5)
    for pat in (r"thes2/\.venv/bin/python .*train_cor\.py", r"thes2/\.venv/bin/python .*train\.py",
                r"thes2/\.venv/bin/python .*render\.py", r"thes2/\.venv/bin/python .*metrics\.py"):
        kill_pattern(pat, signal.SIGKILL)
    time.sleep(3)
    # 4. status record
    ok = 0
    last = ""
    if os.path.exists(f"{HERE}/ablation.jsonl"):
        for line in open(f"{HERE}/ablation.jsonl"):
            try:
                r = json.loads(line)
                if r.get("status") == "ok":
                    ok += 1
                    last = r.get("tag", "")
            except Exception:
                pass
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    left = subprocess.run(["pgrep", "-af", "thes2/.venv/bin/python"], capture_output=True,
                          text=True).stdout.strip()
    rec = {"paused_at": time.strftime("%c"), "ablation_ok": ok, "ablation_total": 96,
           "last_ok": last, "gpu": gpu, "leftover_thes2_procs": left or "none"}
    open(f"{HERE}/PAUSED.txt", "w").write(json.dumps(rec, indent=1) + "\n")
    subprocess.run(["sync"])
    log(f"paused: {json.dumps(rec)}")
    log("resume: cd " + json.dumps(HERE) + " && python3 supervise_revision.py")


if __name__ == "__main__":
    main()
