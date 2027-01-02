# AGENTS.md — SPLAT-GS

Orientation for agents working in this repository.

## What this is

Research codebase and reproducibility bundle for paper revision 5 of *A Paired Study of Densification Thresholds in Sparse-View 3D Gaussian Splatting* (SPLAT-GS). It is an empirical paired study, not a method release: no state-of-the-art claim, no new optimiser.

## Layout

- `paper/` — manuscript (`paper.pdf`, `paper.html`, `BRIEF.md`; revision 5, 21 December 2026).
- `results/` — `results.json` is the single source of truth for every number; `cells.csv`, `results.md`, figures.
- `experiment/` — run scripts, cell lists, JSONL ledgers (`campaign.jsonl`, `vanilla.jsonl`, `vanilla_exp.jsonl`, `strict.jsonl`, `ablation.jsonl`, `geom_probe.jsonl`), `make_results.py`, `plot_paper.py`, `build_paper.py`.
- `code/` — fork of graphdeco-inria/gaussian-splatting (`train_cor.py`, `train.py`, budget gate `MAX_GAUSSIANS` / `STRICT_CAP`, exposure affines `CLEAN_EXP`). Upstream license in `code/LICENSE-gaussian-splatting.md`.
- `configs/`, `colmap/`, `splits/`, `patches/` — per-cell args, rebuilt 3-view leaves COLMAP model, split index, provenance diffs.
- `scripts/check_results.py` — recomputes headline numbers from `results.json` and checks ledgers, `paper/` and `README.md` agree. CI runs it.
- `scripts/hero_banner.py`, `scripts/hero_film.py` — render `docs/assets/banner.png` and `docs/assets/hero-film.mp4` (Pillow + NumPy, ffmpeg for the film). The README embeds the film through a `github.com/user-attachments/assets/` URL — re-upload after regenerating it.
- `benchmarks/` — CodSpeed CPU benchmarks (COLMAP scene loading, SSIM/PSNR); `pytest benchmarks/ --codspeed` after `pip install -r benchmarks/requirements.txt`. `.github/workflows/codspeed.yml` runs them.
- `site/` — landing page (`index.html`, `assets/`), deployed by `.github/workflows/pages.yml` on manual dispatch only (Pages is public even from a private repo; keep it off while the paper is an anonymous submission).
- `llms.txt` — LLM-facing summary mirroring the README claims.

## Rules

- Verify with `python3 scripts/check_results.py` before claiming any change is done.
- Never hand-edit a number in `README.md`, `results/` or `paper/`; regenerate from the ledgers via `experiment/make_results.py` (needs the original workspace run outputs, not shipped here).
- Do not commit `runs/`, `runs_archive/`, datasets, checkpoints, `.venv/`, `__pycache__/`.
- `experiment/make_results.py` hardcodes absolute workspace paths; adapt paths before rerunning on another machine.
- Commit identity: `Alexander Davin Kristanto <lwx.src@gmail.com>`; conventional commit subjects; no co-author trailers.
