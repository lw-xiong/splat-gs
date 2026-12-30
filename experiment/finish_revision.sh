#!/bin/bash
# Wait for chain_revision.sh to finish, then rebuild results, figures, paper and PDF.
set -u
cd "/media/hdd/Autism Coding/thesis-3dgs/experiment" || exit 1
PY=/home/lwx/.ciel/cache/scratch/thes2/.venv/bin/python
while pgrep -f "bash chain_revision.sh" >/dev/null; do sleep 120; done
env -u PYTHONPATH "$PY" make_results.py > finish_rebuild.log 2>&1
.plotvenv/bin/python plot_paper.py >> finish_rebuild.log 2>&1
env -u PYTHONPATH "$PY" build_paper.py >> finish_rebuild.log 2>&1
~/.cache/ms-playwright/chromium_headless_shell-1255/chrome-headless-shell-linux64/chrome-headless-shell --headless --no-sandbox --disable-gpu --no-pdf-header-footer --print-to-pdf="/media/hdd/Autism Coding/thesis-3dgs/paper/paper.pdf" "file:///media/hdd/Autism Coding/thesis-3dgs/paper/paper.html" >> finish_rebuild.log 2>&1
date +%T > REVISION_REBUILD_DONE
