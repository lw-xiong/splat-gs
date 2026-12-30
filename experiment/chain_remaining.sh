#!/bin/bash
# Finish the seed grid after the scratch ledger loss: 3v remainders, 6/9v seeds 2-3, vanilla seeds 2-3.
set -u
PY=/home/lwx/.ciel/cache/scratch/thes2/.venv/bin/python
HERE="/media/hdd/Autism Coding/thesis-3dgs/experiment"
cd "$HERE" || exit 1
$PY run_campaign.py cells_3v_extra.json
$PY run_campaign.py cells_678_seeds.json
$PY run_vanilla.py cells_vanilla_seeds23.json
echo "[remaining] ALL DONE $(date +%T)"
