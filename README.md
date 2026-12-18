# Reproducibility Package — FeederBW v1.1 Multi-Objective Feeder Reverse-Flow Screening (`v37.0`, Canonical `30F` for SEGAN)

**Manuscript:** *Quantifying Reverse-Flow Frequency, Feeder-Head Export, and False-Alarm Trade-Offs Under Fixed Meter Budgets in High-Photovoltaic Low-Voltage Grids*  
**Target Journal:** *Sustainable Energy, Grids and Networks* (SEGAN, Elsevier)  
**Authors:** Yi Wang (College of Engineering, Lishui University; ORCID: 0009-0003-3433-4981), Yongqing Tang (School of Physics, Mechanics and Electronics, Longyan University)  
**Date:** December 18, 2026  
**Frozen Release Tag:** `v37.0` (`https://github.com/jeff-1980/P09/releases/tag/v37.0`)

---

## Release `v37.0` Canonical Scope & End-to-End Deterministic Suite

Release `v37.0` is the final SEGAN submission freeze. It consolidates the canonical 30-feature (`30F`, excluding undocumented BDEW commercial columns `g0`–`g6`) execution suite (`38` CSVs in `results_v34/`) plus the targeted single-term bilinear interaction isolation (Exp A: `4F`, `25F`, Ridge/OLS/StandardScaler invariance) and dense matched-realized-FPR / matched-FA-days ACI vs. rolling-quantile frontier audit (Exp B: `67` overlapping-support operating points in Table S8B, `4` CSVs in `results_v36/`), totaling **42 MD5-verified canonical CSV files**.

### 1. Single-Command Verification, Abstract <=250 Word Gate & Submission Packaging (`verify_all_v37.py`)
```bash
python scripts/verify_all_v37.py
```
Verifies all **42 canonical CSV tables** (`38` in `results_v34/` + `4` in `results_v36/`) against their MD5 manifests, checks exact Table S8B counts (`67/72` overlapping-support points: `67/67` higher rolling-quantile pooled capture `+0.29–4.35 pp`, `66/67` lower ACI cross-feeder FPR SD, `64/67` lower ACI max FPR), enforces the SEGAN `<= 250`-word rendered PDF Abstract gate (`245` words), checks two-author metadata & named Generative AI disclosure, verifies 100% programmatic `\input` wiring of all generated tables and scalar macros in `generated_tables_v37/`, enforces BibTeX closure (`references_v37.bib`, `references_si_v37.bib`), enforces `0` `"Float too large"` warnings, `0` `"Overfull \hbox"` > 12 pt, and `0` out-of-bounds clipped text blocks across every rendered page of Main (26 pp.), SI (38 pp.), and Cover Letter (2 pp.), and packages `P09_SEGAN_v37_submission.zip` (46 files, attached to GitHub Release `v37.0`).

### 2. Three-Script Deterministic Empirical Pipeline (`panel_joined.parquet` -> 42 Verified CSVs)
After constructing `panel_joined.parquet` via `scripts/00_build_panel_from_zenodo.py` (Zenodo FeederBW v1.1 `10.5281/zenodo.19550073` & v1.0 `10.5281/zenodo.17831177`), the full canonical empirical suite runs deterministically in three commands (`seed=42`, LightGBM `deterministic=True`, `force_row_wise=True`, `num_threads=4`):
```bash
python scripts/17_run_v34_canonical.py
python scripts/18_run_v34_confirmations_and_exp4.py
python scripts/25_run_v36_targeted_ablations.py
```
- `17_run_v34_canonical.py`: Dual Space+Time LSO (`Plain_LR`, `Additive_LR_24F`, `S0_PV_HU`, `S0_PV_Bat_HU`, `Direct_30F`, `PV_Add_30F`, `Full_Env_30F`), daylight-gated primary $K=20$ 15-pipeline ACI replay (`0 h` night FP), non-NWP and local baselines with explicit weekly-batch vs. edge/daily telemetry regimes, cross-budget $K=8$–$28$ & Moderate-PV 48 / Disjoint-Substation 31 with both cluster bootstrap and without-replacement 80% deduplicated substation subsampling, shared-stream $B=10{,}000$ 3-scope Holm+TOST+HD-P90 tables, 20-seed stability, Stage-1 ablations, block-length & synthetic 15–25% GHI noise stress tests, and Stage-1 $I_{\max}$ / $S$ / $P_{\text{mean}}$ & 50-substation cancellation/masking audit.
- `18_run_v34_confirmations_and_exp4.py`: `Res194` 5-fold LSO ($K=20, 40, 60, 80, 100$ under both `S0_PV_HU` and `PV_Add_30F` Stage-2 scorers + direct same-scorer Stage-1 TOST + sub-80% dominance), daylight-gated swapped-year (`Year 2 -> Year 1`) temporal-reversal robustness check, canonical `30F` Table S8 `WeeklyBatch_ACI` vs. `RollingQuantile`, and canonical `30F` Experiment 4 PV-step staleness counterfactual (Holm $m=7$, Shapley, 0–365 d delay, $\pm 15\%$ PV noise, out-of-sample 5-fold LSO pre-step placebo DiD).
- `25_run_v36_targeted_ablations.py`: Exp A single-term bilinear isolation (`3F+PVxGHI` [4F] and `24F+PVxGHI` [25F] across Dual-LSO High-PV 49 and Res194 5-fold LSO + Ridge/OLS/`StandardScaler` invariance + Stage-1 placement) and Exp B dense 18-level $\alpha_{\text{nom}} \in [0.001, 0.025]$ matched-FPR / matched-FA-days frontier comparing `WeeklyBatch_ACI` vs. `RollingQuantile_NoACI` across Year-2 High-PV 49 and Swapped Year-1 (`Table S8B`).

### 3. Tables, 600-DPI Vector/Raster Figures & `v37` Manuscript Artifacts
```bash
python scripts/27_generate_v37_figures.py
python scripts/28_build_v37_submission.py
python scripts/verify_all_v37.py
```
- **Main Manuscript & Cover Letter:** `main_v37_segan.{tex,pdf}`, `Cover_Letter_SEGAN_v37.{tex,pdf}`, `Highlights_SEGAN_v37.txt`
- **Supplementary Information:** `Supplementary_Information_v37_SEGAN.{tex,pdf}` (Notes 1–5 & multi-page `longtable` Tables S1A–S23 including Table S8B with zero page clipping)
- **Generated LaTeX Tables & Macros:** `generated_tables_v37/` (`table2`–`table5`, `table_s8`–`table_s23`, `v37_scalars.tex`)
- **Figures (`figures_v37/`):** `fig1_v37_pipeline_overview` (180 mm vector `.svg`/`.pdf` + 600-DPI `.png` updated with 25F 91.7% / S0 95.2%) through `fig6_v37_unified_exp4_staleness` (`.pdf` + 600-DPI `.png`, including updated `fig3_v37_model_transfer_and_mechanism` panel `a`)
- **Environment Lock:** `requirements_lock.txt` (`python==3.14.6`, `lightgbm==4.6.0`, `numpy==2.5.1`, `pandas==3.0.3`, `scipy==1.18.0`, `scikit-learn==1.9.0`, `matplotlib==3.11.2`; full freeze in `results_v34/requirements_lock_v34.txt`)

---

## Historical Provenance (`v35.0`, `v34.0`, `v33.0` & `v30.0` Archives)

Historical `v21`–`v35` manuscripts, scripts, notebooks, `results_v33/`, `results_v34/`, `tables/results*` archives, `generated_tables_v13`–`v35`, `figures_v21`–`v35`, and `verify_all_v23`–`v35.py` remain preserved intact in this repository with zero deletions for full audit lineage.

---

## License

Code and scripts in this reproducibility package are released under the OSI-approved MIT License (`LICENSE`). Underlying FeederBW v1.1 data are licensed CC-BY-4.0 (`10.5281/zenodo.19550073`, v1.0 `10.5281/zenodo.17831177`, total archive download 7.96 GiB).
