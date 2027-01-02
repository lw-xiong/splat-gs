<div align="center">

<img src="docs/assets/banner.png" width="100%" alt="SPLAT-GS banner: splat budget vs sparse views, a paired empirical study in sparse-view 3D Gaussian Splatting, with a held-out orchids render">

</div>

https://github.com/user-attachments/assets/f3980cf7-9b6b-4eab-8a56-79537b24b9f6

<div align="center">

**Splat budget vs sparse views — what one densification threshold changes in sparse-view 3D Gaussian Splatting.**

[![Version](https://img.shields.io/badge/version-v1.0.0-4c8dff?style=flat-square)](https://github.com/lw-xiong/splat-gs/releases)
[![Paper](https://img.shields.io/badge/paper-revision%205%20%C2%B7%2021%20Dec%202026-4c8dff?style=flat-square)](paper/paper.pdf)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25794725.svg)](https://doi.org/10.5281/zenodo.25794725)
[![License](https://img.shields.io/badge/license-MIT%20%2B%20Inria%20fork-2b2b2b?style=flat-square)](LICENSE)
[![CI](https://github.com/lw-xiong/splat-gs/actions/workflows/ci.yml/badge.svg)](https://github.com/lw-xiong/splat-gs/actions/workflows/ci.yml)
[![CodSpeed](https://img.shields.io/endpoint?url=https://codspeed.io/badge.json)](https://app.codspeed.io/lw-xiong/splat-gs?utm_source=badge)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab?style=flat-square)](docs/REPRODUCING.md)

[Paper](paper/paper.pdf) · [Site](site/index.html) · [Reproducing](docs/REPRODUCING.md) · [Results](results/results.md) · [Changelog](CHANGELOG.md)

</div>

**SPLAT-GS** is the codebase and reproducibility bundle for *A Paired Study of Densification Thresholds in Sparse-View 3D Gaussian Splatting* — an empirical study of one knob. Densification stops once the Gaussian count reaches a budget $B$, set to 150k or 650k, inside a fixed depth-coupled, co-regularised 3DGS pipeline. Everything else stays the same, and 144 paired cells on the eight LLFF scenes at 3, 6 and 9 training views measure what changing $B$ does.

No new optimiser. No state-of-the-art claim. One knob, measured honestly.

## What happens when you raise the budget

![8-scene mean held-out PSNR against training-view count for B150 and B650](results/fig_paper_mean.png)

Mean held-out PSNR, scene means over three seeds (paper revision 5, 21 December 2026):

| views | B150 | B650 | Δ (sd across scenes) | 95% CI | scenes improved |
|---:|---:|---:|---:|---:|---:|
| 3 | 17.66 | 18.14 | +0.48 (1.27) | ±1.06 | 7/8 |
| 6 | 20.03 | 21.38 | +1.35 (1.22) | ±1.02 | 7/8 |
| 9 | 20.39 | 22.89 | +2.50 (1.20) | ±1.00 | 8/8 |

The gain widens with views. At 9 views every scene improves.

## The exception that matters

The mean hides **fortress**, the one scene that goes the other way: −2.42 ± 0.24 dB at 3 views and −1.35 ± 1.01 dB at 6 views, reversing only at 9 views with +0.65 ± 0.05 dB. SSIM and LPIPS still improve slightly on fortress at 3 views while PSNR falls — a perceptual dissociation the paper reports rather than explains. Capacity-driven memorisation and geometry drift are offered as a hypothesis, not a demonstrated mechanism.

## Two controls that change the reading

- **Strict cap.** Trimming every cell to the threshold after each densification round (3 views, 48 cells) moves mean PSNR by −0.16 dB for B150 and −0.01 dB for B650, and only 1 of 24 B650 cells reaches 650k. So the intervention is a densification-threshold gate, not a 650k-primitive capacity cap.
- **Exposure-corrected 3DGS.** Exposure correction alone — learned per-camera affine, no other component — lifts plain 3DGS by +1.14 / +2.01 / +1.54 dB at 3 / 6 / 9 views (17.36 / 22.51 / 24.10 vs 16.22 / 20.50 / 22.56). Much of the pipeline's apparent lead over plain 3DGS was exposure: against this control it is +0.30 / +0.78 dB at 3 views, −1.50 / −0.12 dB at 6 and −2.71 / −0.12 dB at 9 (B150 / B650).

Component ablations at 3 views (96 cells) keep the paired effect at +0.19 dB without the depth prior and +0.22 dB without co-regularisation, versus +0.48 dB for the full pipeline; the remaining lead over the exposure-corrected control is consistent with the depth prior. One factor at a time, so the interaction is not identified.

## Reading the repository

- **The paper** — [`paper/paper.pdf`](paper/paper.pdf) (15 pp), a self-contained [`paper.html`](paper/paper.html), and [`BRIEF.md`](paper/BRIEF.md) for what changed in revision 5.
- **The evidence** — [`results/results.json`](results/results.json) is the single source of truth for every number, with [`cells.csv`](results/cells.csv), [`results.md`](results/results.md) and five figures beside it; the raw ledgers live in [`experiment/`](experiment/) (144 budget cells, 72 vanilla, 66 exposure-corrected, 48 strict-cap, 96 ablation, 144 geometry-probe).
- **The code** — [`code/`](code/) is the fork of `graphdeco-inria/gaussian-splatting` that trained every cell: `train_cor.py`, the budget gate (`MAX_GAUSSIANS`, `STRICT_CAP`), exposure affines (`CLEAN_EXP`), `render.py`, `metrics.py`, plus the CUDA rasterizer and `simple-knn` sources.
- **The trail** — [`configs/`](configs/) holds one `cfg_args` per cell, [`colmap/`](colmap/) the rebuilt 3-view leaves model, [`splits/`](splits/) the train/test membership, [`patches/`](patches/) the commit list and diffs, [`docs/REPRODUCING.md`](docs/REPRODUCING.md) the environment, commands and budget semantics.

## Check it

```sh
python3 scripts/check_results.py
```

No GPU, dataset or venv needed. The script recomputes the 3/6/9-view means, the fortress deltas and the strict-cap deltas from `results/results.json`, then checks `cells.csv`, the six ledgers, `paper/` and this README agree. CI runs the same check on every push.

A full rerun needs one 4 GB NVIDIA GPU and a Python 3.12 venv; see [`docs/REPRODUCING.md`](docs/REPRODUCING.md). The official LLFF scenes are not redistributed.

## What this is not

- Not a method paper: no new optimiser and no state-of-the-art claim. Against the exposure-corrected 3DGS control the pipeline leads only at 3 views.
- Exploratory scope: 8 scenes from one dataset, 3 seeds, one 4 GB GTX 1650 Ti.
- Prepared COLMAP models include held-out cameras (standard all-image LLFF-style SfM), so absolute PSNR is not leakage-free; the paired comparison shares the same model.
- Leaves 6/9-view cells use the original point cloud, and only 3-view leaves uses the rebuilt model. Strict cap and ablations cover 3 views only.
- Plain-vanilla arms are missing leaves at 6/9 views (OOM on 4 GB); FSGS, CoR-GS and DNGaussian were not run (VRAM).

## FAQ

**Is SPLAT-GS a new 3DGS method?** No. It is the codebase for an empirical paired study of an existing threshold knob (`MAX_GAUSSIANS`) in a fixed pipeline.

**Does B650 beat the state of the art?** No such claim. The paper measures what raising the budget does, against plain and exposure-corrected 3DGS.

**Why does fortress get worse at 3 and 6 views?** A reproducible exception the paper reports explicitly; the mechanism is a hypothesis and the limits section says so.

**Can I verify anything without a GPU?** Yes — `python3 scripts/check_results.py` needs only Python 3.12 and the checked-in bundle.

## Credits

Built on [graphdeco-inria/gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting) by Kerbl et al. (Inria / MPII) and evaluated on the LLFF scenes of Mildenhall et al. Peer sparse-view methods referenced in the paper (FSGS, CoR-GS, DNGaussian) were not run here.

## Cite

```bibtex
@misc{kristanto2026splatbudget,
  title  = {A Paired Study of Densification Thresholds in Sparse-View 3D Gaussian Splatting},
  author = {Kristanto, Alexander Davin},
  year   = {2026},
  note   = {SPLAT-GS, paper revision 5, 21 December 2026},
  url    = {https://github.com/lw-xiong/splat-gs}
}
```

Metadata for citation managers is in [`CITATION.cff`](CITATION.cff).

## License

MIT for this repository's scripts, docs, results and paper ([`LICENSE`](LICENSE)). `code/` is a fork of graphdeco-inria/gaussian-splatting and stays under the Inria / MPII non-commercial research license ([`code/LICENSE-gaussian-splatting.md`](code/LICENSE-gaussian-splatting.md)); submodule sources carry their own licenses.
