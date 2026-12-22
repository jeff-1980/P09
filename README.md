# Reproducibility Package — FeederBW v1.1 Decision-Oriented Meter Placement & Reverse-Flow Screening (`v40.0`, Canonical `30F` for SEGAN)

**Manuscript:** *Decision-Oriented Meter Placement and Reverse-Flow Screening in High-Photovoltaic Low-Voltage Networks Under Fixed Budgets*  
**Target Journal:** *Sustainable Energy, Grids and Networks* (SEGAN, Elsevier)  
**Authors:** Yi Wang (College of Engineering, Lishui University; ORCID: 0009-0003-3433-4981), Yongqing Tang (School of Physics, Mechanics and Electronics, Longyan University)  
**Date:** December 22, 2026  
**Frozen Release Tag:** `v40.0` (`https://github.com/jeff-1980/P09/releases/tag/v40.0`)

---

## Release `v40.0` Canonical Scope & Final Audit Closures (`AUD-01`–`AUD-12`)

Release `v40.0` is the final SEGAN submission freeze closing all 12 items from the independent three-reviewer mock peer review and 48-budget code/data recomputation audit, backed by **47 MD5-verified deterministic CSV tables** (`38` in `results_v34/` + `4` Exp A/B ablations in `results_v36/` + `4` Exp C/D/E diagnostics in `results_v39/` + `1` post-hoc 48-budget crossover scan in `results_v40/`):
- **Scorer vs. calibration scope (`AUD-01`, Table S25):** Scopes registry independence strictly to post-warmup feeder-local OLS *scoring* (no DER capacity or household scaling in scorer), while explicitly disclosing that weekly negative-buffer updates and ACI feedback still require household-normalized Ep.A event labels (or equivalent external feedback).
- **Budget & shortlist composition (`AUD-02`, Table S24 Panel C):** Replaces any general `50%` coverage cutoff with observed budget behavior and a post-hoc $K=1$–$48$ diagnostic (`results_v40/v40_posthoc_highpv49_k1_48.csv`): on High-PV 49, 25/75 outperforms capacity at $K=8$–$24$ and post-hoc $K=25, 26$ ($51.0$–$53.1\%$, $-10$ FA days via Fdr 150 vs. Fdr 26) before admitting Fdr 104 at $K=27$ ($+8$ d, $K=28$ $+9$ d); decomposes $K=20$ cluster weak dominance (`94.15% = 19.40%` exact ties `+ 74.75%` $\ge 1$ strict improvement; `62.30%` strictly better on all 3); reports Res194 $K=40$ (`20.6%`, `23.5%` sub-80%) and Mod-PV $K=20$ counterexamples.
- **Inference, endpoint & window alignment (`AUD-03`–`AUD-07`, `AUD-09`–`AUD-11`):** Per-model Res194 unadjusted $P_{\text{FA}}$ (`0.0004–0.0043` PV+HU; `0.0006–0.0139` Full-env.) plus 39-row single-family Holm sensitivity; Table S26 explicitly framed as Ep.A intersected with reverse-minute shares (`rev_frac >= 0.25 / 0.50`, complete 60-min retention `97.81% / 92.52%`, not consecutive duration); Swapped Year-1 Saturday start (`352 / 338 d` post-warmup windows); historical hourly screening replay conditional on timely forecasts; explicit separation of non-event FA feeder-days (`-24.4%` to `-32.5%`) vs. total FP hours (`-4.5%` to `-5.7%`); zero-pilot PV/HU Stage-1 coverage (`57.57%`) & $\mathrm{S_0}$ week 0–1 cold-start FPR (`9.86%`); full 109-point Table S8B grid (`108/109`, `106/109`, `104/109`); exact $K=20$ P99 reduction (`4.5%`, `-3.04 kW`).

### 1. Clean-Checkout Verification vs. Post-Compile Strict Gate (`AUD-08`)
- **Clean git-tag checkout (verifies all 47 MD5-checked CSVs, TeX/BibTeX/Highlights, rendered PDFs, Abstract `<=250` words, single-page Table S13; skips absent `.log` files cleanly):**
```bash
python scripts/verify_all_v40.py
```
- **After local LaTeX compilation (enforces `0` Float too large and `0` Overfull `\hbox` > 12 pt on all 3 logs):**
```bash
python scripts/32_build_v40_submission.py
python scripts/verify_all_v40.py --require-logs
```

### 2. Portable Deterministic Empirical Pipeline (`panel_joined.parquet` -> 47 Verified CSVs)
All empirical scripts resolve the repository root automatically (override via `P09_DATA_DIR=/path/to/data` if data lives outside the checkout) and execute deterministically (`seed=42`, LightGBM `deterministic=True`, `force_row_wise=True`, `num_threads=4`):
```bash
python scripts/00_build_panel_from_zenodo.py
python scripts/17_run_v34_canonical.py
python scripts/18_run_v34_confirmations_and_exp4.py
python scripts/25_run_v36_targeted_ablations.py
python scripts/30_run_v39_targeted_diagnostics.py
python scripts/33_independent_audit_k1_48_v40.py --data . --repo .
```

### 3. `v40` Manuscript Artifacts
- **Main Manuscript & Cover Letter:** `main_v40_segan.{tex,pdf}`, `Cover_Letter_SEGAN_v40.{tex,pdf}`, `Highlights_SEGAN_v40.txt`
- **Supplementary Information:** `Supplementary_Information_v40_SEGAN.{tex,pdf}` (Notes 1–5 & Tables S1A–S26 including single-page Table S13 and expanded Tables S8B, S19B, S24–S26)
- **Generated LaTeX Tables & Macros:** `generated_tables_v40/`
- **Figures (`figures_v40/`):** `fig1_v40_pipeline_overview` through `fig6_v40_unified_exp4_staleness` (600-DPI `.pdf`/`.png` + vector `.svg` for Fig. 1)
- **Submission Bundle:** `P09_SEGAN_v40_submission.zip` (49 files, attached to GitHub Release `v40.0`)
- **Environment Lock:** `requirements_lock.txt` (`python==3.14.6`, `lightgbm==4.6.0`, `numpy==2.5.1`, `pandas==3.0.3`, `scipy==1.18.0`, `scikit-learn==1.9.0`, `matplotlib==3.11.2`; full freeze in `results_v34/requirements_lock_v34.txt`)

---

## Historical Provenance (`v39.0`–`v30.0` Archives)

Historical `v21`–`v39` manuscripts, scripts, notebooks, `results_v33/`, `results_v34/`, `results_v36/`, `results_v39/`, `tables/results*` archives, `generated_tables_v13`–`v39`, `figures_v21`–`v39`, and `verify_all_v23`–`v39.py` remain preserved intact in this repository with zero deletions for full audit lineage.

---

## License

Code and scripts in this reproducibility package are released under the OSI-approved MIT License (`LICENSE`). Underlying FeederBW v1.1 data are licensed CC-BY-4.0 (`10.5281/zenodo.19550073`, v1.0 `10.5281/zenodo.17831177`, total archive download 7.96 GiB).
