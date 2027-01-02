"""Shared setup for the CodSpeed benchmarks.

The benchmarks cover the CPU stages of a training cell that can run without a
GPU: reading the COLMAP scene and computing the held-out metrics. They import
the modules from `code/` directly.
"""
import shutil
import sys
import types
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
CODE = REPO / "code"
LEAVES = REPO / "colmap" / "leaves_rebuilt"

sys.path.insert(0, str(CODE))

# `scene.gaussian_model` imports the CUDA extension `simple_knn` at module
# level. Scene loading never calls it, so a stub lets the loaders import on a
# machine without CUDA.
if "simple_knn" not in sys.modules:
    try:
        import simple_knn._C  # noqa: F401
    except ImportError:
        def _no_cuda(*_args, **_kwargs):
            raise RuntimeError("simple_knn is not built: CUDA is required")

        _pkg = types.ModuleType("simple_knn")
        _ext = types.ModuleType("simple_knn._C")
        _ext.distCUDA2 = _no_cuda
        _pkg._C = _ext
        sys.modules["simple_knn"] = _pkg
        sys.modules["simple_knn._C"] = _ext

# One thread keeps CPU torch results stable across machines.
torch.set_num_threads(1)


@pytest.fixture(scope="session")
def leaves_model():
    """Directory of the shipped 3-view leaves COLMAP model."""
    return LEAVES


@pytest.fixture
def leaves_scene(tmp_path):
    """A scene folder laid out like the LLFF datasets: `<scene>/sparse/0/...`."""
    sparse = tmp_path / "leaves_3vppC" / "sparse" / "0"
    shutil.copytree(LEAVES, sparse)
    return sparse.parent.parent
