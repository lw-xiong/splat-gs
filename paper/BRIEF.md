# Brief — Splat-budget study, revision 5 (21 December 2026)

Manuscript: `paper/paper.pdf` / `paper/paper.html`. Ledgers: `experiment/`.
All numbers regenerate from `results/results.json`.
Data status: 144 budget cells (72 B150 + 72 B650), 66/72 plain vanilla cells (6 leaves 6/9v OOM),
66/66 exposure-corrected vanilla cells, 48/48 strict-cap cells (3-view), 96/96 ablation cells,
geometry probe on all 144 budget cells (3 seeds).

## What changed in revision 4 (reviewer 3, Weak Reject)

1. **Exposure-corrected vanilla control added** (`train.py` with `CLEAN_EXP=1`, same exposure code path as
   the pipeline; plain vanilla retained). This is the reviewer's Major 1 and it is empirically large:
   | views | plain vanilla | + exposure | B150 | B650 | B150 vs exp | B650 vs exp |
   |---|---|---|---|---|---|---|
   | 3 | 16.22 | 17.36 | 17.66 | 18.14 | +0.30 (4/8 scenes) | +0.78 (6/8) |
   | 6 | 20.50 | 22.51 | 21.01 | 22.39 | −1.50 (1/7) | −0.12 (2/7) |
   | 9 | 22.56 | 24.10 | 21.39 | 23.98 | −2.71 (0/7) | −0.12 (3/7) |
   Exposure correction alone gives +1.14/+2.01/+1.54 dB to plain 3DGS. The paper now claims the paired
   threshold result, not superiority over 3DGS. Leaves absent from 6/9v vanilla means (OOM).
2. **Strict primitive-count cap arm** (`STRICT_CAP=1`; trims to top-opacity threshold number after each
   densification round). 3-view, 48/48 cells. B150: 17.66 → 17.50 Δ −0.16 dB (final counts 147,071–150,000;
   fortress B150 −0.85 dB). B650: 18.14 → 18.13 Δ −0.01 dB (217,783–650,000; 1/24 ends at 650k). Major 2:
   the intervention is a densification-threshold gate, not a capacity cap. Strict cap run at 3 views only.
3. **Mechanism downgraded to hypothesis**; qualitative figure added (fortress + orchids: held-out render,
   abs error, rendered depth, training-view render; Figure 5). Train PSNR claim corrected: at 3 views B650
   reaches 27.3–49.8 dB (leaves lowest) vs 16.0–34.5 dB for B150; "40–50 dB everywhere" was wrong. Full
   per-seed geometry probe (all 144 budget cells) in Appendix E.
4. **Budget census + density table**: per-cell final counts for all 144 main cells (Table B1, star = B650
   reached 650k) and 48 strict-cap cells (Table B2); density points/image and formula inputs Table 1a
   (range 366 leaves 9v – 13,858 fortress 3v pts/img; all above 200 → 150k floor everywhere).
5. **Protocol details**: training-view selection described and non-nested subsets stated; LPIPS
   (AlexNet 0.1) / SSIM (11×11, σ1.5) / rendering at 504×378 (resolution 8) documented; statistical scope
   paragraph (exploratory, 8 scenes, 3 seeds); interaction caveat and per-seed ablation table (D1);
   related work FSGS/CoR-GS/DNGaussian differences expanded; leaves old-cloud sensitivity noted as seed-1 only.

## Unchanged core results (paired B150 → B650, held-out PSNR, 3-seed scene means)

| views | B150 | B650 | Δ (sd_scenes) | 95% CI | scenes + | sign p |
|---|---:|---:|---:|---:|---:|---:|
| 3 | 17.66 | 18.14 | +0.48 (1.27) | ±1.06 | 7/8 | 0.070 |
| 6 | 20.03 | 21.38 | +1.35 (1.22) | ±1.02 | 7/8 | 0.070 |
| 9 | 20.39 | 22.89 | +2.50 (1.20) | ±1.00 | 8/8 | 0.008 |

Fortress: −2.42 ± 0.24 (3v; seeds −2.53, −2.14, −2.59), −1.35 ± 1.01 (6v; −0.19, −1.82, −2.04),
+0.65 ± 0.05 (9v; +0.60, +0.64, +0.70). SSIM/LPIPS Δ means: 3v +0.052/−0.056; 6v +0.053/−0.073;
9v +0.073/−0.092. Fortress 3v: PSNR down but SSIM +0.028, LPIPS −0.027 (perceptual dissociation).

Ablations (3v, 96/96): full 17.66/18.14 (+0.48); nodepth 17.20/17.39 (+0.19, fortress −1.71);
nocor 17.86/18.09 (+0.22, fortress −2.35). Against exposure-corrected vanilla (17.36): full +0.30/+0.78,
nocor +0.50/+0.72, nodepth −0.16/+0.03 → remaining lead consistent with depth prior; interaction not
identified (one-factor-at-a-time; no 2×2 factorial).

## Limits still standing

8 scenes one dataset, 3 seeds → exploratory; strict cap at 3 views only; ablations 3 views only;
leaves rebuilt cloud with old-cloud comparison seed-1 only; no FSGS/CoR-GS/DNGaussian due to 4 GB VRAM;
vanilla arms missing leaves at 6/9v (OOM).

## Revision 5 — Option A honesty corrections

- Reframed as an empirical paired study, not a new method: title, abstract, intro "Scope and non-claims",
  draft banner and conclusion say no new optimiser/method and no state-of-the-art claim.
- COLMAP protocol disclosed (§4.1, §6): prepared sparse models include held-out cameras; rebuilt 3-view
  leaves model has 2,667 of 3,723 points observed by held-out cameras; held-out images never train targets
  or exposure but SfM points can affect init and training-view depth calibration. Paired B150/B650 shares
  the model; absolute scores are not leakage-free. No train-only COLMAP rebuilds were run.
- Leaves corrected (§4.3, §6): only 3-view leaves use rebuilt cloud (3,723 pts); 6/9-view leaves use
  original cloud (3,294 pts). Mixed cloud stated as limitation; no retraining.
- Not done: strict-cap 6/9 views, nested splits, extra seeds, stronger baselines, GT-geometry eval,
  2×2 ablations.

## Artifacts

`paper/paper.pdf` (16 pp), `paper/paper.html`, `release/` (code, configs, colmap/leaves_rebuilt, results,
experiment, splits, paper, patches), `results/results.json` + `cells.csv` + `fig_paper_*.png`.
