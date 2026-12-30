# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.0] - 2026-12-30

### Added

- Paper revision 5 (21 December 2026): `paper/paper.pdf` (15 pp), self-contained `paper/paper.html`, `paper/BRIEF.md`.
- Reproducibility bundle: `code/` (fork of graphdeco-inria/gaussian-splatting with `train_cor.py`, `MAX_GAUSSIANS`, `STRICT_CAP`, `CLEAN_EXP`), `experiment/` run scripts, cell lists and ledgers, `configs/`, `colmap/leaves_rebuilt/`, `splits/`, `results/` (`results.json`, `cells.csv`, `results.md`, five figures), `patches/`.
- `scripts/check_results.py`: recomputes the 3/6/9-view headline means, fortress deltas and strict-cap deltas from `results.json`, checks `cells.csv`, the ledgers, `paper/` and `README.md` agree.
- CI workflow `.github/workflows/ci.yml`: compile-check plus `scripts/check_results.py` on push and pull request.
- README banner (`docs/assets/banner.png`, rendered by `scripts/hero_banner.py`) and 20-second hero film (`docs/assets/hero-film.mp4`, rendered by `scripts/hero_film.py`, uploaded as inline video).
- Landing page under `site/` (GitHub Pages, manual-dispatch workflow `pages.yml`) with figures, FAQ and JSON-LD; `llms.txt` for LLM answers.
- `.gitattributes`: `*.html`, `paper/*.pdf` and vendored glm docs excluded from language stats, so the language bar shows Python, CUDA and C++.
### Changed

- README rewritten as a narrative with the results figure, controls and limits; FAQ no longer points at the earlier method repo.

- Paper revision 5 regenerated from `experiment/build_paper.py` (now repo-relative paths): fixed doubled signs in the Conclusion, added in-text figure citations, page numbers, and a non-wrapping Appendix C table (15 pp).
- Repository docs: `README.md`, `docs/REPRODUCING.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `SUPPORT.md`, `CITATION.cff`, `AGENTS.md`, issue templates and pull request template.
