#!/bin/bash
# Rebuild the thes2 training venv on the HDD (the old scratch .venv vanished).
# Torch/torchvision cu130 per skill sparse-view-gs-cuda13-setup; extensions built against /opt/cuda 13.5.
set -eu
VENV="/media/hdd/Autism Coding/thesis-3dgs/env/venv"
GS="/home/lwx/.ciel/cache/scratch/thes2/gs"
unset PYTHONPATH
mkdir -p "$(dirname "$VENV")"
rm -rf "$VENV"
uv venv --python 3.12 "$VENV"
uvpip() { uv pip install --python "$VENV/bin/python" "$@"; }
uvpip --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match torch==2.9.1 torchvision==0.24.1
uvpip plyfile tqdm pillow opencv-python joblib lpips scipy setuptools wheel
cd "$GS"
export CUDA_HOME=/opt/cuda TORCH_CUDA_ARCH_LIST=7.5
uvpip --no-build-isolation \
  submodules/simple-knn submodules/diff-gaussian-rasterization submodules/fused-ssim
echo "BUILD_VENV_OK"
env -u PYTHONPATH "$VENV/bin/python" -c "import torch, diff_gaussian_rasterization, simple_knn, fused_ssim, lpips, plyfile, PIL, joblib; print('IMPORTS_OK', torch.__version__, torch.cuda.is_available())"
