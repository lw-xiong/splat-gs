#!/usr/bin/env python3
import json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
gp = set()
if os.path.exists(f"{HERE}/geom_probe.jsonl"):
    gp = {json.loads(l)["run"] for l in open(f"{HERE}/geom_probe.jsonl") if l.strip()}
dirs = [l.strip() for l in open(f"{HERE}/probe_missing.txt") if l.strip()]
todo = [d for d in dirs if os.path.basename(d) not in gp]
print("probe todo", len(todo), flush=True)
if todo:
    r = subprocess.run([sys.executable, f"{HERE}/geom_probe.py", f"{HERE}/geom_probe.jsonl", *todo])
    print("geom_probe rc", r.returncode, flush=True)
