#!/bin/bash
# Revision queue: vanilla 6v+9v (3 seeds), then 3-view component ablations (nodepth, nocor).
set -u
PY=/home/lwx/.ciel/cache/scratch/thes2/.venv/bin/python
cd "/media/hdd/Autism Coding/thesis-3dgs/experiment" || exit 1
$PY run_vanilla.py cells_vanilla_69.json
$PY run_ablation.py cells_abl.json
echo "[revision] ALL DONE $(date +%T)"
