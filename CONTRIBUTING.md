# Contributing to SPLAT-GS

This is a research repository for one frozen study (paper revision 5). The paper, `results/results.json`, `results/cells.csv` and the ledgers are the record; corrections that change a number are a new paper revision, not a silent edit.

## What is welcome

- A reproducible discrepancy: a cell whose values differ when re-run, with the exact command and config.
- A fix to `scripts/check_results.py` or the CI workflow.
- A docs fix that makes `docs/REPRODUCING.md` more accurate.

## Ground rules

- Never hand-edit a number in `README.md`, `results/` or `paper/`. Numbers regenerate from `experiment/*.jsonl` via `experiment/make_results.py`; if a number must change, change the ledger-derived output and the paper revision together.
- Do not commit datasets, run outputs (`runs/`, `runs_archive/`), checkpoints or `.venv/`.
- Keep `results/results.json` the single source of truth; `results/cells.csv` and `README.md` must agree with it.

## Development setup

```sh
git clone git@github.com:lw-xiong/splat-gs.git
cd splat-gs
python3 scripts/check_results.py
```

The check needs only Python 3.12+ and the standard library. A full rerun needs one 4 GB NVIDIA GPU and the environment in [`docs/REPRODUCING.md`](docs/REPRODUCING.md).

## Before you push

```sh
python -m py_compile scripts/check_results.py experiment/*.py code/train.py code/train_cor.py
python3 scripts/check_results.py
```

CI runs the same two commands.

## Benchmarks

`benchmarks/` holds CPU benchmarks for the stages of a run that need no GPU: COLMAP scene loading on the shipped `colmap/leaves_rebuilt/` model, and the SSIM/PSNR evaluation at the study's 504×378 resolution. The CUDA rasterizer and the training loop are not covered. [CodSpeed](https://codspeed.io) runs them on every pull request and on `main` (`.github/workflows/codspeed.yml`) and reports changes on the pull request.

```sh
pip install -r benchmarks/requirements.txt   # CPU-only PyTorch
pytest benchmarks/ --codspeed
```

## Commits and pull requests

1. Branch from `main`: `fix/<slug>`, `docs/<slug>` or `feat/<slug>`.
2. Use conventional commit subjects: `feat:`, `fix:`, `docs:`, `test:`, `chore:`.
3. One logical change per commit; explain what was measured or verified in the body.
4. Open a pull request; CI must pass.

## Versioning and releases

Semantic versioning `vX.Y.Z`: `X` = a new paper revision or a breaking layout change, `Y` = new experiments, analyses or checks, `Z` = fixes to scripts, docs or metadata. A release updates `CHANGELOG.md`, `CITATION.cff` and the version badge in `README.md`, commits `chore: release vX.Y.Z`, and tags `vX.Y.Z` on that commit; `git tag -a vX.Y.Z -m "..." && git push origin vX.Y.Z`. CHANGELOG entries follow Keep a Changelog and are written at release time, not per commit.

## License

By contributing you agree your changes are licensed under the MIT license, except under `code/`, which follows the Inria / MPII license in `code/LICENSE-gaussian-splatting.md`.
