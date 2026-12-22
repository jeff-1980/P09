# Reproducibility Package — FeederBW v1.1 Decision-Oriented Meter Placement & Reverse-Flow Screening (`v39.0`, Canonical `30F` for SEGAN)

**Manuscript:** *Decision-Oriented Meter Placement and Reverse-Flow Screening in High-Photovoltaic Low-Voltage Networks Under Fixed Budgets*  
**Target Journal:** *Sustainable Energy, Grids and Networks* (SEGAN, Elsevier)  
**Authors:** Yi Wang (College of Engineering, Lishui University; ORCID: 0009-0003-3433-4981), Yongqing Tang (School of Physics, Mechanics and Electronics, Longyan University)  
**Date:** December 22, 2026  
**Frozen Release Tag:** `v39.0` (`https://github.com/jeff-1980/P09/releases/tag/v39.0`)

---

## Release `v39.0` Canonical Scope & End-to-End Deterministic Suite

Release `v39.0` preserves all `v38.0` code-vs-text audit closures and upgrades the manuscript with a constructive, stage-dependent decision framework (*"where model complexity pays off"*) backed by **46 MD5-verified deterministic CSV tables** (`38` in `results_v34/` + `4` Exp A/B ablations in `results_v36/` + `4` Exp C/D/E targeted diagnostics in `results_v39/`):
- **Decision-oriented framing & 6-stage DSO matrix (Main Table 6):** Maps where physics-informed parsimony suffices (Stage-1 placement) versus where nonlinear residual trees and local adaptation deliver measurable operational value (post-installation cold-start coverage, `24.4–32.5%` Year-2 fixed-list false-alarm reduction, zero-registry steady-state screening, and calibrated risk parity).
- **Explicit statistical distinctions:** Separates superiority testing from TOST ($\pm 2.0$\,pp) equivalence testing (High-PV 43 substations inconclusive vs. Res194 $K=80$ formally equivalent at $P_{\text{TOST}}<0.001$, $K=40$ $P_{\text{TOST}}=0.021$, $K=20$ $P_{\text{TOST}}=0.215$), and separates Holm-supported mean FA-day reductions (`-8.65 d/yr`, $P_{\text{Holm}}=0.015$, all `5/33` re-rank survivors) from directionally large but multiplicity-uncertain capture gains (`+8.29 pp`, $P_{\text{Holm}}=0.097$).
- **Exp C (`Table S24`, `results_v39/v39_expC_*.csv`):** Isolates the exact failure-boundary mechanism for `T0_Weighted_25f_75p99` vs. `Rule_PV_kW`—budget coverage ratio ($K/N \lesssim 50\%$) and predicted-frequency zero-censoring (`2.0%` on High-PV 49 vs. `35.5%` on Mod-PV Disj-31), with feeder-level rank crossovers (Feeders 153, 97, 137).
- **Exp D (`Table S25`, `results_v39/v39_expD_pure_local_ols_control.csv`):** Pure feeder-local OLS without week-0 `S0` fallback, `tau_init`, or `N_HU` normalization (`Local_OLS_PureLocal_ZeroReg`) preserves identical feeder-mean AUROC (`0.980` Year 2 / `0.981` Year 1) and alerts with or without `N_HU` scaling, cleanly separating cold-start weeks (`w < 2`) from zero-registry steady-state screening (`w >= 2` and `w >= 4`).
- **Exp E (`Table S26`, `results_v39/v39_expE_timescale_sensitivity.csv`):** Brackets 1-minute intra-hour excursions (`Ep.A`, `61,397 h`) against sustained reverse-minute shares ($\ge 15$\,min `97.8%` retained; $\ge 30$\,min `92.5%` retained) and 60-minute hourly means (`P_mean/HU <= -0.5, -1.0`; transparently noting non-reconstruction of 15-min rolling block averages), confirming all Stage-1 and Stage-2 findings across all five timescales (`0 h` nighttime FP).

### 1. Single-Command Verification & Submission Packaging (`verify_all_v39.py`)
```bash
python scripts/verify_all_v39.py
```
Verifies all **46 canonical CSV tables** (`38` in `results_v34/` + `4` in `results_v36/` + `4` in `results_v39/`) against their MD5 manifests, enforces the SEGAN `<= 250`-word rendered PDF Abstract gate (`234` words), checks upgraded title/6-stage matrix/Exp C–E wiring & two-author/AI disclosure consistency, enforces BibTeX closure (`references_v39.bib`, `references_si_v39.bib`), enforces `0` `"Float too large"` warnings, `0` `"Overfull \hbox"` > 12 pt, single-page SI Table S13, and `0` out-of-bounds clipped text blocks across every rendered page of Main (28 pp.), SI (40 pp.), and Cover Letter (2 pp.), and packages `P09_SEGAN_v39_submission.zip` (49 files, attached to GitHub Release `v39.0`).

### 2. Four-Script Deterministic Empirical Pipeline (`panel_joined.parquet` -> 46 Verified CSVs)
After constructing `panel_joined.parquet` via `scripts/00_build_panel_from_zenodo.py` (Zenodo FeederBW v1.1 `10.5281/zenodo.19550073` & v1.0 `10.5281/zenodo.17831177`), the full canonical empirical suite runs deterministically in four commands (`seed=42`, LightGBM `deterministic=True`, `force_row_wise=True`, `num_threads=4`):
```bash
python scripts/17_run_v34_canonical.py
python scripts/18_run_v34_confirmations_and_exp4.py
python scripts/25_run_v36_targeted_ablations.py
python scripts/30_run_v39_targeted_diagnostics.py
```

### 3. Tables, 600-DPI Vector/Raster Figures & `v39` Manuscript Artifacts
```bash
python scripts/27_generate_v37_figures.py
python scripts/31_build_v39_submission.py
python scripts/verify_all_v39.py
```
- **Main Manuscript & Cover Letter:** `main_v39_segan.{tex,pdf}` (28 pp.), `Cover_Letter_SEGAN_v39.{tex,pdf}` (2 pp.), `Highlights_SEGAN_v39.txt`
- **Supplementary Information:** `Supplementary_Information_v39_SEGAN.{tex,pdf}` (40 pp., Notes 1–5 & Tables S1A–S26 including single-page Table S13 and new Tables S24–S26)
- **Generated LaTeX Tables & Macros:** `generated_tables_v39/` (`table2`–`table5`, `table_s8`–`table_s26`, `v39_scalars.tex`)
- **Figures (`figures_v39/`):** `fig1_v39_pipeline_overview` through `fig6_v39_unified_exp4_staleness` (600-DPI `.pdf`/`.png` + vector `.svg` for Fig. 1)
- **Environment Lock:** `requirements_lock.txt` (`python==3.14.6`, `lightgbm==4.6.0`, `numpy==2.5.1`, `pandas==3.0.3`, `scipy==1.18.0`, `scikit-learn==1.9.0`, `matplotlib==3.11.2`; full freeze in `results_v34/requirements_lock_v34.txt`)

---

## Historical Provenance (`v38.0`, `v37.0`, `v35.0`, `v34.0`, `v33.0` & `v30.0` Archives)

Historical `v21`–`v38` manuscripts, scripts, notebooks, `results_v33/`, `results_v34/`, `results_v36/`, `tables/results*` archives, `generated_tables_v13`–`v38`, `figures_v21`–`v38`, and `verify_all_v23`–`v38.py` remain preserved intact in this repository with zero deletions for full audit lineage.

---

## License

Code and scripts in this reproducibility package are released under the OSI-approved MIT License (`LICENSE`). Underlying FeederBW v1.1 data are licensed CC-BY-4.0 (`10.5281/zenodo.19550073`, v1.0 `10.5281/zenodo.17831177`, total archive download 7.96 GiB).
