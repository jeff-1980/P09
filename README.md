# Reproducibility Package — FeederBW v1.1 Multi-Objective Feeder Reverse-Flow Screening (`v34.0`, Canonical `30F` for SEGAN)

**Manuscript:** *Quantifying Reverse-Flow Frequency, Feeder-Head Export, and False-Alarm Trade-Offs Under Fixed Meter Budgets in High-Photovoltaic Low-Voltage Grids*  
**Target Journal:** *Sustainable Energy, Grids and Networks* (SEGAN, Elsevier)  
**Author:** Yi Wang (College of Engineering, Lishui University; ORCID: 0009-0003-3433-4981)  
**Date:** December 16, 2026  
**Frozen Release Tag:** `v34.0` (`https://github.com/jeff-1980/P09/releases/tag/v34.0`)

---

## Release `v34.0` Canonical Scope & End-to-End Deterministic Suite

Release `v34.0` provides a complete, deterministic (`seed=42`, LightGBM `deterministic=True`, `force_row_wise=True`, `num_threads=4`), locally verified 30-feature (`30F`, excluding undocumented BDEW commercial columns `g0`–`g6`) execution and verification suite aligned with SEGAN peer-review standards:

### 1. Single-Command Verification, Full-Page PDF Visual/Clipping Gate & Submission Packaging (`verify_all_v34.py`)
```bash
python scripts/verify_all_v34.py
```
Verifies all **38 canonical CSV tables** in `results_v34/` (and mirrored in `tables/results_v34/`) against `results_v34/v34_manifest_md5.csv`, checks hard scientific assertions (uniform physical daylight gating `night_fp_hrs == 0` across **all** Main and Swapped-Year Stage-2 scorers, strictly out-of-sample 5-fold LSO OOF placebo DiD across 51 controls in Experiment 4, non-censored Year-1 weight pre-lock CV regimes & without-replacement 80% deduplicated substation subsampling, and direct same-scorer Stage-1 roster contrasts in `Res194`), verifies 100% programmatic `\input` wiring of all 21 table fragments + 97 scalar macros in `generated_tables_v34/`, enforces full BibTeX citation closure and verified URLs (`references_v34.bib`, `references_si_v34.bib`), enforces `0` `"Float too large"` warnings, `0` `"Overfull \hbox"` > 12 pt, and `0` out-of-bounds clipped text blocks across every rendered page of Main, SI, and Cover Letter (`qa_v34_pages/`), and packages `P09_SEGAN_v34_submission.zip` (45 files, attached to GitHub Release `v34.0`).

### 2. Two-Script Deterministic Pipeline (`panel_joined.parquet` -> 38 Verified CSVs)
After constructing `panel_joined.parquet` via `scripts/00_build_panel_from_zenodo.py` (Zenodo FeederBW v1.1 `10.5281/zenodo.19550073` & v1.0 `10.5281/zenodo.17831177`), the full `v34.0` empirical suite runs deterministically in two commands:
```bash
python scripts/17_run_v34_canonical.py
python scripts/18_run_v34_confirmations_and_exp4.py
```
- `17_run_v34_canonical.py`: Dual Space+Time LSO (`Plain_LR`, `Additive_LR_24F`, `S0_PV_HU`, `S0_PV_Bat_HU`, `Direct_30F`, `PV_Add_30F`, `Full_Env_30F`) plus Ridge vs. OLS vs. `StandardScaler`+Ridge audit (`< 0.0002 kW` difference), daylight-gated primary $K=20$ 15-pipeline ACI replay (`0 h` night FP), non-NWP and local baselines (`Climatology_HoDxMo`, astronomical clear-sky 24-h persistence, NWP-scaled 24-h persistence, causal feeder-local OLS, 1-h lag bound), ex-post pooled vs. per-feeder $0.60\%$ static FPR, Year-1 5-fold LSO weight audit (censored raw Low-PV vs. non-censored Low-PV Q90 solar tail & Year-1 `Res194` OOF) plus full Year-2 $w_f \in [0,1]$ sweep, cross-budget $K=8$–$28$ & Moderate-PV 48 / Disjoint-Substation 31 with both cluster bootstrap and without-replacement 80% deduplicated substation subsampling, shared-stream $B=10{,}000$ 3-scope Holm+TOST+HD-P90 tables, 18-substation clustered sign test, 20-seed stability, Stage-1 ablations, block-length & 15–25% GHI noise stress tests, and Stage-1 $I_{\max}$ / reverse-$I_{\max}$ / $S$ / $P_{\text{mean}}$ & 50-substation cancellation/masking audit.
- `18_run_v34_confirmations_and_exp4.py`: `Res194` 5-fold LSO ($K=20, 40, 60, 80, 100$ under both `S0_PV_HU` and `PV_Add_30F` Stage-2 scorers + direct same-scorer Stage-1 TOST + sub-80% dominance), daylight-gated swapped-year (`Year 2 -> Year 1`, `night_fp_hrs == 0` across all 9 Stage-2 scorers) independent confirmation, canonical `30F` Table S8 `WeeklyBatch_ACI` vs. `RollingQuantile` across all three scorers (`S0_PV_HU`, `PV_Add_30F`, `Full_Env_30F`), canonical `30F` Experiment 4 PV-step staleness counterfactual (Holm $m=7$, Shapley, 0–365 d delay, $\pm 15\%$ PV noise, strictly out-of-sample 5-fold LSO OOF 30-day pre-step placebo DiD vs. 51 controls across 37 substations), DST/weekly time-alignment audit, and $N=194/200$ Spearman audit.

### 3. Tables, 600-DPI Vector/Raster Figures & Manuscript Artifacts
```bash
python scripts/19_generate_verified_tables_v34.py
python scripts/20_generate_fig1_pipeline_v34.py
python scripts/21_generate_figures_v34.py
```
- **Main Manuscript & Cover Letter:** `main_v34_segan.{tex,pdf}`, `Cover_Letter_SEGAN_v34.{tex,pdf}`, `Highlights_SEGAN_v34.txt`
- **Supplementary Information:** `Supplementary_Information_v34_SEGAN.{tex,pdf}` (Notes 1–5 & multi-page `longtable` Tables S1A–S23 with zero page clipping)
- **Generated LaTeX Tables & Macros:** `generated_tables_v34/` (`table2`–`table5`, `table_s8`–`table_s23`, `v34_scalars.tex`)
- **Figures (`figures_v34/`):** `fig1_v34_pipeline_overview` through `fig6_v34_unified_exp4_staleness` (`.pdf` + 600-DPI `.png`)
- **Environment Lock:** `requirements_lock.txt` (`python==3.14.6`, `lightgbm==4.6.0`, `numpy==2.5.1`, `pandas==3.0.3`, `scipy==1.18.0`, `scikit-learn==1.9.0`, `matplotlib==3.11.2`; full freeze in `results_v34/requirements_lock_v34.txt`)

---

## Historical Provenance (`v33.0` & `v30.0` Archives)

Historical `v21`–`v33` manuscripts, scripts, notebooks, `results_v33/`, `tables/results*` archives, `generated_tables_v13`–`v33`, `figures_v21`–`v33`, and `verify_all_v23`–`v33.py` remain preserved intact in this repository with zero deletions for full audit lineage (`https://github.com/jeff-1980/P09/releases/tag/v33.0`, `https://github.com/jeff-1980/P09/releases/tag/v30.0`).

---

## License

Code and scripts in this reproducibility package are released under the OSI-approved MIT License (`LICENSE`). Underlying FeederBW v1.1 data are licensed CC-BY-4.0 (`10.5281/zenodo.19550073`, v1.0 `10.5281/zenodo.17831177`, total archive download 7.96 GiB).
