# Reproducibility Package — FeederBW v1.1 Multi-Objective Feeder Reverse-Flow Screening (`v38.0`, Canonical `30F` for SEGAN)

**Manuscript:** *Quantifying Reverse-Flow Frequency, Feeder-Head Export, and False-Alarm Trade-Offs Under Fixed Meter Budgets in High-Photovoltaic Low-Voltage Grids*  
**Target Journal:** *Sustainable Energy, Grids and Networks* (SEGAN, Elsevier)  
**Authors:** Yi Wang (College of Engineering, Lishui University; ORCID: 0009-0003-3433-4981), Yongqing Tang (School of Physics, Mechanics and Electronics, Longyan University)  
**Date:** December 21, 2026  
**Frozen Release Tag:** `v38.0` (`https://github.com/jeff-1980/P09/releases/tag/v38.0`)

---

## Release `v38.0` Canonical Scope & End-to-End Deterministic Suite

Release `v38.0` is the final code-audited SEGAN submission freeze. It preserves all **42 MD5-verified canonical CSV files** (`38` in `results_v34/` + `4` Exp A/B ablations in `results_v36/`) and aligns every methodological description strictly with the public implementation (`00_build_panel_from_zenodo.py` and `17_run_v34_canonical.py`):
- **1-minute `P_min` definition**: explicitly aligned with `p_min_kw = min(active_power_kW)` per retained UTC hour (not a 15-minute averaged minimum), with corresponding excursion-sensitivity boundary in Limitations.
- **Feeder-local OLS initialization**: explicitly discloses week-0 `S0` fallback scores/`tau_init` and `N_HU(T0)` normalization (`DER-capacity-free` post-initialization).
- **`hp_per_hu` formula**: aligned in SI Note 1 to `(C_HP + C_SH) / max(N_HU, 1)` (combined electric heating capacity).
- **Decision-ranking, Pareto, causality & typography**: highlights the 25F prediction-vs-placement-vs-P99 counterexample, pairs weak (`82.3–94.2%`) with strict (`28.1–73.6%`) three-metric dominance, softens PV-registry causality phrasing (`Table S17`), clarifies separate Table S13 Holm families (`m=33` primary + `m=11` HD-P90), and fits Table S13 + footnote cleanly on one page (`37` SI pages).

### 1. Single-Command Verification, Code-vs-Text Gate & Submission Packaging (`verify_all_v38.py`)
```bash
python scripts/verify_all_v38.py
```
Verifies all **42 canonical CSV tables** (`38` in `results_v34/` + `4` in `results_v36/`) against their MD5 manifests, checks exact Table S8B counts (`67/72` overlapping-support points: `67/67` higher rolling-quantile pooled capture `+0.29–4.35 pp`, `66/67` lower ACI cross-feeder FPR SD, `64/67` lower ACI max FPR), enforces the SEGAN `<= 250`-word rendered PDF Abstract gate (`245` words), enforces code-vs-text consistency gates (`1-minute P_min`, OLS week-0 init disclosure, `hp_per_hu`, separate S13 Holm families, single-page Table S13), checks two-author metadata & named Generative AI disclosure, enforces BibTeX closure (`references_v38.bib`, `references_si_v38.bib`), enforces `0` `"Float too large"` warnings, `0` `"Overfull \hbox"` > 12 pt, and `0` out-of-bounds clipped text blocks across every rendered page of Main (26 pp.), SI (37 pp.), and Cover Letter (2 pp.), and packages `P09_SEGAN_v38_submission.zip` (46 files, attached to GitHub Release `v38.0`).

### 2. Three-Script Deterministic Empirical Pipeline (`panel_joined.parquet` -> 42 Verified CSVs)
After constructing `panel_joined.parquet` via `scripts/00_build_panel_from_zenodo.py` (Zenodo FeederBW v1.1 `10.5281/zenodo.19550073` & v1.0 `10.5281/zenodo.17831177`), the full canonical empirical suite runs deterministically in three commands (`seed=42`, LightGBM `deterministic=True`, `force_row_wise=True`, `num_threads=4`):
```bash
python scripts/17_run_v34_canonical.py
python scripts/18_run_v34_confirmations_and_exp4.py
python scripts/25_run_v36_targeted_ablations.py
```

### 3. Tables, 600-DPI Vector/Raster Figures & `v38` Manuscript Artifacts
```bash
python scripts/27_generate_v37_figures.py
python scripts/29_build_v38_submission.py
python scripts/verify_all_v38.py
```
- **Main Manuscript & Cover Letter:** `main_v38_segan.{tex,pdf}` (26 pp.), `Cover_Letter_SEGAN_v38.{tex,pdf}` (2 pp.), `Highlights_SEGAN_v38.txt`
- **Supplementary Information:** `Supplementary_Information_v38_SEGAN.{tex,pdf}` (37 pp., Notes 1–5 & Tables S1A–S23 including Table S8B and single-page Table S13)
- **Generated LaTeX Tables & Macros:** `generated_tables_v38/` (`table2`–`table5`, `table_s8`–`table_s23`, `v38_scalars.tex`)
- **Figures (`figures_v38/`):** `fig1_v38_pipeline_overview` through `fig6_v38_unified_exp4_staleness` (600-DPI `.pdf`/`.png` + vector `.svg` for Fig. 1)
- **Environment Lock:** `requirements_lock.txt` (`python==3.14.6`, `lightgbm==4.6.0`, `numpy==2.5.1`, `pandas==3.0.3`, `scipy==1.18.0`, `scikit-learn==1.9.0`, `matplotlib==3.11.2`; full freeze in `results_v34/requirements_lock_v34.txt`)

---

## Historical Provenance (`v37.0`, `v35.0`, `v34.0`, `v33.0` & `v30.0` Archives)

Historical `v21`–`v37` manuscripts, scripts, notebooks, `results_v33/`, `results_v34/`, `results_v36/`, `tables/results*` archives, `generated_tables_v13`–`v37`, `figures_v21`–`v37`, and `verify_all_v23`–`v37.py` remain preserved intact in this repository with zero deletions for full audit lineage.

---

## License

Code and scripts in this reproducibility package are released under the OSI-approved MIT License (`LICENSE`). Underlying FeederBW v1.1 data are licensed CC-BY-4.0 (`10.5281/zenodo.19550073`, v1.0 `10.5281/zenodo.17831177`, total archive download 7.96 GiB).
