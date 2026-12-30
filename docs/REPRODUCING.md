# Reproducing the study

Reproducibility bundle for the manuscript `paper/paper.pdf` (16 pp, revision 5, 21 December 2026): a paired study of the densification budget threshold (B150 vs B650) in a depth-coupled, co-regularised 3DGS pipeline on the eight LLFF scenes at 3, 6 and 9 training views, three seeds per cell, with plain-3DGS, exposure-corrected 3DGS and strict-cap controls, 3-view component ablations, and an offline geometry probe of the saved models.

## Contents

| path | what |
|---|---|
| `code/` | Training code: fork of `graphdeco-inria/gaussian-splatting` (see `patches/repo-commits.txt`) with the depth-coupled/co-regularised trainer (`train_cor.py`), budget threshold (`MAX_GAUSSIANS` + `STRICT_CAP`), exposure handling (`CLEAN_EXP` in `train.py` and the pipeline), evaluation (`render.py`, `metrics.py`), plus submodule sources (no build artefacts) and `patches/repo-working-tree.diff` + `patches/revision4.diff` for uncommitted changes. Upstream license: `code/LICENSE-gaussian-splatting.md`. |
| `experiment/` | `run_campaign.py` (budget cells), `run_vanilla.py` (plain 3DGS), `run_vanilla_exp.py` (exposure-corrected 3DGS control), `run_strict.py` (3-view strict-cap arm), `run_ablation.py` (component ablations), `make_results.py`, `plot_paper.py`, `build_paper.py`, `make_qual.py` (Figure 5), `geom_probe.py` + `run_probe_missing.py`, `build_env.sh`, `supervise_revision.py`, `pause_revision.py`, `refresh_release.py`; cell lists `cells_*.json`; ledgers `campaign.jsonl` (144 cells), `vanilla.jsonl` (72 rows: 66 ok + 6 OOM), `vanilla_exp.jsonl` (66), `strict.jsonl` (51 rows: 48 latest-ok + 3 superseded retries), `ablation.jsonl` (96), `geom_probe.jsonl` (144 cells, 3 seeds). |
| `results/` | `results.json` (single source of truth for every number in the paper), `results.md`, `cells.csv` (per-cell main results), five figures `fig_paper_delta.png`, `fig_paper_mean.png`, `fig_paper_vanilla.png`, `fig_paper_vanviews.png`, `fig_paper_qual.png`. |
| `configs/` | One `cfg_args` per run cell, named `<ledger tag>.cfg_args` (main, vanilla, vanilla_exp, strict, ablation). |
| `colmap/leaves_rebuilt/` | Rebuilt 3-view leaves COLMAP model (`cameras.bin`, `images.bin`, `points3D.bin`, `points3D.ply`, `depth_params.json`, `test.txt`). |
| `splits/` | `split_index.json`: per dataset (`<scene>_<k>vppC`) the image list with train/test membership; training-view subsets across k are NOT nested (paper §4.1). |
| `paper/` | `paper.pdf`, `paper.html` (self-contained; regenerate with `build_paper.py`), `BRIEF.md`. |
| `patches/` | Repo diff, commit list, submodule hashes, revision-4 changes. |

## Environment

- One NVIDIA GPU, 4096 MiB VRAM (GTX 1650 Ti), 14 GB RAM, CachyOS, CUDA toolkit (the original machine used `/opt/cuda`).
- Python 3.12 venv; PyTorch + `diff-gaussian-rasterization` / `simple-knn` / `fused-ssim` built for your CUDA. `plot_paper.py` needs matplotlib + numpy.
- Datasets: official LLFF scenes held out and re-indexed as `<scene>_<k>vppC` directories (images, `sparse/0` COLMAP model, `sparse/0/test.txt`, `depths/` monocular inverse-depth PNGs, `sparse/0/depth_params.json` fitted per view). The dataset is not redistributed. Leaves 3-view cells use the rebuilt COLMAP model (`colmap/leaves_rebuilt/`); leaves 6/9-view cells use the original cloud. All prepared COLMAP models include held-out cameras (standard all-image LLFF-style SfM); see paper §4.1/§6 for the leakage limitation.

## Reproduce

From `experiment/` with the venv Python:

```text
python run_campaign.py cells_678_seeds.json      # budget cells (B150 = cap "auto", B650 = cap "650000")
python run_vanilla.py cells_vanilla_69.json      # plain 3DGS baseline
python run_vanilla_exp.py cells_vanilla_exp.json # exposure-corrected 3DGS control (CLEAN_EXP=1)
python run_strict.py cells_strict_3v.json        # 3-view strict cap (STRICT_CAP=1)
python run_ablation.py cells_abl.json            # component ablations at 3 views
python make_results.py                           # -> ../results/results.json + results.md + cells.csv
python plot_paper.py                             # -> ../results/fig_paper_{delta,mean,vanilla,vanviews}.png
python build_paper.py                            # -> ../paper/paper.html  (then print to PDF)
```

`make_results.py` reads the original workspace via absolute paths: `RUNS` / `ARC` for final splat counts (`runs/_c_*` -> `point_cloud/iteration_10000/point_cloud.ply`), the `_c_*_s*.step0.log` cap lines, and `SPLITS`. Those run outputs are not part of this bundle; the committed `results/results.json` and `results/cells.csv` are the frozen revision 5 outputs, and `python3 scripts/check_results.py` verifies them and the paper numbers without rerunning anything.

Environment used by the budget and ablation arms: `SEED=s`, `MAX_GAUSSIANS=150000|650000`, `CLEAN_EXP=1`, `RAVENR_BRACKET=1 LAMBDA_BRACKET=0.1 BRACKET_KAPPA=0.05`, `SNAPSHOT_TEACHER=500 LAMBDA_AGREE=0.5 LAMBDA_PSEUDO=0`; main loops 10,000 iterations, densify until 7,000 (grad threshold 1e-4), `--resolution 8`, depth L1 weight 1.0 → 0.01. Ablations: `nodepth` sets depth weights to 0 and bracket off; `nocor` sets `SNAPSHOT_TEACHER=0 LAMBDA_AGREE=0` (depth prior kept). Plain 3DGS runs `code/train.py` unmodified; the exposure-corrected control runs `code/train.py` with `CLEAN_EXP=1` (learned per-camera 3×4 affine, interpolated for held-out cameras; no other component).

Budget semantics: densification stops once the primitive count reaches the threshold; a step that starts below may overshoot it and no pruning to the threshold is applied in the gate arms (B150 final counts 148,330–169,168; B650 212,413–682,053; only 17/72 B650 cells reach 650k). The strict-cap arm (`STRICT_CAP=1`, 3 views) trims after each densification round to the top-opacity threshold number: B150 finals 147,071–150,000, B650 finals 217,783–650,000 (one cell ends at 650k). Density input (Table 1a): initial COLMAP points / training images, 366 (leaves, 9v) to 13,858 (fortress, 3v) pts/img; all above the 200 pts/img knee, so the rule returns the 150k floor everywhere.

## Seeds and metrics

Seeds 1–3 per cell seed Python, NumPy and Torch RNGs. Metrics on held-out views (`metrics.py`): PSNR; SSIM (`utils/loss_utils.ssim`, 11×11 Gaussian window, σ = 1.5); LPIPS (`lpipsPyTorch`, default AlexNet backbone, linear v0.1). Renders/references are 504×378 (1/8 of 4032×3024 captures). Per-view values are in `per_view.json`, means in `results.json`.

## Notes

- All workspace paths in the draft are replaced by this bundle's relative layout.
- The paper is an anonymous submission as of revision 5; a public repository URL can be added on acceptance.
