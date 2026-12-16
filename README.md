# Reproducibility Package — FeederBW v1.1 Multi-Objective Feeder Reverse-Flow Screening (`v33.0`, Canonical `30F` for SEGAN)

**Manuscript:** *Quantifying Reverse-Flow Frequency, Feeder-Head Export, and False-Alarm Trade-Offs Under Fixed Meter Budgets in High-Photovoltaic Low-Voltage Grids*  
**Target Journal:** *Sustainable Energy, Grids and Networks* (SEGAN, Elsevier)  
**Author:** Yi Wang (College of Engineering, Lishui University; ORCID: 0009-0003-3433-4981)  
**Date:** December 16, 2026  
**Frozen Release Tag:** `v33.0` (`https://github.com/jeff-1980/P09/releases/tag/v33.0`)

---

## Release `v33.0` Canonical Scope & End-to-End Deterministic Suite

Release `v33.0` provides a complete, deterministic (`seed=42`, LightGBM `deterministic=True`, `force_row_wise=True`, `num_threads=4`), locally verified 30-feature (`30F`, excluding zeroed BDEW commercial columns `g0`–`g6`) execution and verification suite aligned with SEGAN peer-review standards:

### 1. Single-Command Verification & Submission Packaging (`verify_all_v33.py`)
```bash
python scripts/verify_all_v33.py
```
Verifies all **36 canonical CSV tables** in `results_v33/` (and mirrored in `tables/results_v33/`) against `results_v33/v33_manifest_md5.csv`, checks hard scientific assertions (`Climatology_HoDxMo` daylight masking `night_fp_hrs=0` & `AUROC=0.951`, 24-feature `Additive_LR_24F` dual-LSO isolation, Exp-4 sample consistency `n=23` / `21` substations / `37,164` high-irradiance hours), verifies 100% programmatic `\input` wiring of all 21 table fragments + 39 scalar macros in `generated_tables_v33/`, enforces full BibTeX citation closure (`references_v33.bib`, `references_si_v33.bib`), checks LaTeX PDFs for zero unresolved `??` references and zero banned claims/leaked tags, and packages `P09_SEGAN_v33_submission.zip` (45 files, attached to GitHub Release `v33.0`).

### 2. Two-Script Deterministic Pipeline (`panel_joined.parquet` -> 36 Verified CSVs)
After constructing `panel_joined.parquet` via `scripts/00_build_panel_from_zenodo.py` (Zenodo FeederBW v1.1 `10.5281/zenodo.19550073` & v1.0 `10.5281/zenodo.17831177`), the full `v33.0` empirical suite runs deterministically in two commands:
```bash
python scripts/17_run_v33_canonical.py
python scripts/18_run_v33_confirmations_and_exp4.py
```
- `17_run_v33_canonical.py`: Dual Space+Time LSO (`Plain_LR`, `Additive_LR_24F`, `S0_PV_HU`, `S0_PV_Bat_HU`, `Direct_30F`, `PV_Add_30F`, `Full_Env_30F`), primary $K=20$ 15-pipeline ACI replay, non-NWP baselines (`Climatology_HoDxMo` daylight-masked, astronomical clear-sky 24-h persistence, NWP-scaled 24-h persistence, causal feeder-local OLS, 1-h lag bound), ex-post pooled vs. per-feeder $0.60\%$ static FPR, Year-1 5-fold LSO pre-locking of $T_0$ weighted ($w_f=0.25, w_{\mathrm{P99}}=0.75$) and $0/100$ net-P99 ablation, cross-budget $K=8$–$28$ & Moderate-PV 48 / Disjoint-Substation 31, shared-stream $B=10{,}000$ 3-scope Holm+TOST+HD-P90 tables, 20-seed stability, Stage-1 ablations, block-length & 15–25% GHI noise stress tests, and Stage-1 $I_{\max}$ / $S$ / $P_{\text{mean}}$ & 50-substation aggregation audit.
- `18_run_v33_confirmations_and_exp4.py`: `Res194` 5-fold LSO ($K=20, 40, 60, 80, 100$ + per-fold + TOST), swapped-year (`Year 2 -> Year 1`) independent confirmation, canonical `30F` Table S8 `WeeklyBatch_ACI` vs. `RollingQuantile`, canonical `30F` Experiment 4 PV-step staleness counterfactual (Holm $m=7$, Shapley, 0–365 d delay, $\pm 15\%$ PV noise, 30-day pre-step placebo DiD vs. 51 controls), DST/weekly time-alignment audit, and $N=194$ Spearman audit.

### 3. Tables, 600-DPI Vector/Raster Figures & Manuscript Artifacts
```bash
python scripts/19_generate_verified_tables_v33.py
python scripts/20_generate_fig1_pipeline_v33.py
python scripts/21_generate_figures_v33.py
```
- **Main Manuscript & Cover Letter:** `main_v33_segan.{tex,pdf}` (22 pages), `Cover_Letter_SEGAN_v33.{tex,pdf}` (2 pages), `Highlights_SEGAN_v33.txt`
- **Supplementary Information:** `Supplementary_Information_v33_SEGAN.{tex,pdf}` (25 pages, Notes 1–5 & Tables S1A–S23)
- **Generated LaTeX Tables & Macros:** `generated_tables_v33/` (`table2`–`table5`, `table_s8`–`table_s23`, `v33_scalars.tex`)
- **Figures (`figures_v33/`):** `fig1_v33_pipeline_overview` through `fig6_v33_unified_exp4_staleness` (`.pdf` + 600-DPI `.png`)
- **Environment Lock:** `requirements_lock.txt` (`python==3.14.6`, `lightgbm==4.6.0`, `numpy==2.5.1`, `pandas==3.0.3`, `scipy==1.18.0`, `scikit-learn==1.9.0`, `matplotlib==3.11.2`; full freeze in `results_v33/requirements_lock_v33.txt`)

---

## Historical Provenance (`v30.0` Primary `30F` Archive)

Historical `v21`–`v30` manuscripts, notebooks, `tables/results*` archives, `generated_tables_v13`–`v18`, `figures_v21`–`v25`, and `verify_all_v23`–`v30.py` remain preserved intact in this repository for full audit lineage (`https://github.com/jeff-1980/P09/releases/tag/v30.0`).

---

## License

Code and scripts in this reproducibility package are released under the OSI-approved MIT License (`LICENSE`). Underlying FeederBW v1.1 data are licensed CC-BY-4.0 (`10.5281/zenodo.19550073`, v1.0 `10.5281/zenodo.17831177`, total archive download 7.96 GiB).
