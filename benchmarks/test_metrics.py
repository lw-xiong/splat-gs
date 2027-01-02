"""Held-out metrics: SSIM and PSNR as `code/metrics.py` computes them per view.

Images are 504x378, the size of every render and reference in the study
(1/8 of the 4032x3024 LLFF captures). The pixel values do not change the
amount of work, so seeded random images stand in for renders.
"""
import pytest
import torch

from utils.image_utils import psnr
from utils.loss_utils import ssim

HEIGHT, WIDTH = 378, 504


@pytest.fixture(scope="module")
def render_and_gt():
    gen = torch.Generator().manual_seed(0)
    gt = torch.rand((1, 3, HEIGHT, WIDTH), generator=gen)
    noise = 0.05 * torch.randn((1, 3, HEIGHT, WIDTH), generator=gen)
    render = (gt + noise).clamp(0.0, 1.0)
    return render, gt


@pytest.mark.benchmark
def test_ssim(benchmark, render_and_gt):
    render, gt = render_and_gt
    value = benchmark(ssim, render, gt)
    assert 0.0 < float(value) < 1.0


@pytest.mark.benchmark
def test_psnr(benchmark, render_and_gt):
    render, gt = render_and_gt
    value = benchmark(psnr, render, gt)
    assert float(value.mean()) > 20.0

