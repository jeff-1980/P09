# Reproducibility Package — FeederBW v1.1 Multi-Objective Feeder Reverse-Flow Screening (`v30.0`, Primary `30F`)

**Manuscript:** *Quantifying Reverse-Flow Frequency, Extreme-Export, and False-Alarm Trade-Offs Under Fixed Meter Budgets in High-Photovoltaic Low-Voltage Grids*  
**Target Journal:** *Communications Engineering*  
**Author:** Yi Wang (College of Engineering, Lishui University; ORCID: 0009-0003-3433-4981)  
**Date:** December 10, 2026  
**Frozen Release Tag:** `v30.0` (`https://github.com/jeff-1980/P09/releases/tag/v30.0`)

---

## Verification Scope (Zero Colab or Machine-Specific Paths)

We explicitly distinguish what was verified in this release (**Level A CSV-to-artifact parity** and **Level B post-panel-build Round-13 Main Table 2 parity**) from panel-to-Round-14 recomputation and full raw-archive reconstruction (**Level C**):

### Single-Command Cold Verification (Recommended — ~15 seconds)
Run the bundled end-to-end verifier to check all 53 CSV provenance paths, zero hardcoded paths, AST syntax on all 15 notebooks, Level-A SHA-256 parity on all 11 LaTeX table fragments (including programmatically recomputed Table S13 Holm–Bonferroni P-values, Main Table 3 strict post-metering persistence, split Tables S15A–S15B including 75% capacity reservation, and Table S16) and 5 600-DPI PNGs (`matplotlib==3.11.2`, sans-serif font stack `Arial`/`Helvetica`/`DejaVu Sans`) in an isolated temporary directory, and primary `30F` + Round-14 CSV integrity (this script verifies CSV-to-artifact reconstruction and does not re-execute Round-14 from `panel_joined.parquet` or rebuild the panel from raw Zenodo archives):
```bash
python scripts/verify_all_v30.py
```

### Level A — Locally Verified Clean-Directory CSV-to-Artifact Parity (~10 seconds)
Verified in an empty output directory to reproduce byte-exact SHA-256 hashes on all 11 LaTeX table fragments (**Main Tables 2, 3; Supp. Tables S2, S8, S11A/B, S12, S13, S15A, S15B, S16**) and all 5 600 DPI PNG figures (rendered with `matplotlib==3.11.2`, `Arial`/`Helvetica`/`DejaVu Sans`; PDFs are pixel-identical while PDF metadata timestamps vary by build time), with Fig. 3b reading from `tables/results_r14/` and Fig. 4e reading strictly from `tables/results_r13/r13_30f_four_cell_matrix.csv`:

```bash
python scripts/14_generate_verified_tables_v18.py
python scripts/15_generate_figures_v25.py
```

### Level B — Post-Panel-Build Round-13 Table 3 Recomputation Verified Within Floating-Point Tolerance (~45 seconds on pre-built `panel_joined.parquet`)
`scripts/00_build_panel_from_zenodo.py` is provided to download and MD5-verify the pinned Zenodo v1.1 1-minute archives (`10.5281/zenodo.19550073`) and construct `panel_joined.parquet` (not re-executed from raw 1-minute archives in this verification pass). On the pre-built `panel_joined.parquet`, independent execution of `notebooks/P09_Round13_30F_Primary_Closure.ipynb` (`--scope table3_30f_only`, ~45 s) was verified against all bundled primary `30F` outputs in `tables/results_r13/r13_30f_cold_run_verification.csv`:
- `results_r13/r13_30f_primary_summary.csv` (12 rows): `max |Delta| = 0.0` (`PASS_EXACT_ZERO`)
- `results_r13/r13_30f_paired_bootstrap_cis.csv` (33 rows): `max |Delta| = 0.0` (`PASS_EXACT_ZERO`)
- `results_r13/r13_30f_fixed_s0_expost_matched_fpr.csv` (6 rows): `max |Delta| = 0.0` (`PASS_EXACT_ZERO`)
- `results_r13/r13_30f_four_cell_matrix.csv` (6 rows): `max |Delta| = 3.55e-15` IEEE-754 float64 rounding (`PASS_WITHIN_FP64_TOL`)
- `results_r13/r13_30f_top20_shortlists.csv` (180 rows = 9 shortlists x 20 unique feeders): exported and rank-verified (`PASS_EXPORTED_9x20`)

```bash
python scripts/00_build_panel_from_zenodo.py --data-dir ./p09_local_work
python scripts/01_run_upstream_notebooks.py --data-dir ./p09_local_work --scope table3_30f_only
```

### Level C — Full Historical + `37F` Sensitivity Pipeline Regeneration (Rounds 1–13)
All 15 notebooks pass Python AST syntax validation; full end-to-end retraining from raw 1-minute archives was not re-run in this pass:
```bash
python scripts/01_run_upstream_notebooks.py --data-dir ./p09_local_work --scope full_r2_r13
```

---

## Complete Figure-by-Figure and Table-by-Table Provenance Matrix (100% Path-Verified)

Every CSV path listed below is verified to exist under `tables/` and matches the exact inputs of `scripts/15_generate_figures_v25.py`, `scripts/14_generate_verified_tables_v18.py`, `main_v30.tex`, and `Supplementary_Information_v30.tex`.

| Manuscript Item | Feature Scope | Verified Source CSV(s) under `tables/` | Generating Notebook(s) | Downstream Script |
|---|---|---|---|---|
| **Fig. 1** (Fleet DER heterogeneity, substation sharing, and active-power proxy boundaries) | Fleet / telemetry audit | `results/audit_der_steps.csv`, `results/audit_feeder_profiles.csv`, `results_r2/r2_telemetry_physics_diagnostics.csv`, `results_r3/r3_icon_d2_alignment_diag.csv`, `results_r3/r3_substation_audit.csv` | `P09_FeederBW_Audit.ipynb`, `P09_Round2_Audit.ipynb`, `P09_Round3_CommEng.ipynb` | `15_generate_figures_v25.py` |
| **Fig. 2** (Equal-feature decomposition under dual space-and-time isolation and co-substation control) | `37F` continuous regression | `results_r3/r3_p2a_per_feeder_errors.csv`, `results_r4/r4_cosub_3way_control.csv`, `results_r4/r4_equal_feature_3arm.csv`, `results_r4/r4_support_audit.csv`, `results_r7/r7_dual_spacetime_rmse.csv`, `results_r8/r8_exp4_and_p2b_paired_cis.csv` | `P09_Round3_CommEng.ipynb`, `P09_Round4_CommEng_Final.ipynb`, `P09_Round7_CommEng_Final.ipynb`, `P09_Round8_CommEng_Final.ipynb` | `15_generate_figures_v25.py` |
| **Fig. 3** (Panels a–b: Primary `30F` two-objective trade-off & same-scorer cross-budget trade-offs; Panels c–d: `37F` endpoints & cutoffs) | Panels a–b: **`30F` primary**; c–d: `37F` sens. | `results_r13/r13_30f_primary_summary.csv`, `results_r14/r14_30f_cross_budget_same_scorer.csv`, `results_r14/r14_30f_modpv48_cross_budget.csv`, `results_r8/r8_cutoff_cohort_sensitivity.csv`, `results_r9/r9_multi_endpoint_e2e_stage1_stage2.csv`, `results_r10/r10_hybrid_and_baseline_summary.csv`, `results_r10/r10_hybrid_budget_ratio_and_cohort_repro.csv` | `P09_Round13_30F_Primary_Closure.ipynb`, `16_run_round14_30f_decision_boundary.py`, `P09_Round8_CommEng_Final.ipynb`, `P09_Round9_CommEng_Final.ipynb`, `P09_Round10_CommEng_Final.ipynb` | `15_generate_figures_v25.py` |
| **Fig. 4** (Panels b–e: Primary `30F` FA attribution, 3-scope CIs, 4-cell matrix; Panels a,f: `37F` calibration & valid-hour timing) | Panels b–e: **`30F` primary**; a,f: `37F` sens. | `results_r13/r13_30f_primary_summary.csv`, `results_r13/r13_30f_paired_bootstrap_cis.csv`, `results_r13/r13_30f_fixed_s0_expost_matched_fpr.csv`, `results_r13/r13_30f_four_cell_matrix.csv`, `results_r8/r8_shortlist_x_scorer_cross.csv`, `results_r9/r9_dispatch_lag_and_block_audit.csv`, `results_r10/r10_aci_vs_rq_matched_fpr_audit.csv`, `results_r10/r10_fa_attribution_matched_fpr.csv`, `results_r10/r10_fa_p90_and_hybrid_paired_inference.csv` | `P09_Round13_30F_Primary_Closure.ipynb`, `P09_Round8_CommEng_Final.ipynb`, `P09_Round9_CommEng_Final.ipynb`, `P09_Round10_CommEng_Final.ipynb` | `15_generate_figures_v25.py` |
| **Fig. 5** (Unified registry-step staleness counterfactual and paired state-specific sensitivity) | Exp. 4 registry-step audit | `results_r6/r6_exp4_unified_shapley.csv`, `results_r6/r6_exp4_unified_staleness.csv`, `results_r8/r8_exp4_and_p2b_paired_cis.csv` | `P09_Round6_CommEng_Final.ipynb`, `P09_Round8_CommEng_Final.ipynb` | `15_generate_figures_v25.py` |
| **Table 1** (Continuous active-power prediction under dual space+time isolation and full two-year LSO decomposition) | `37F` continuous regression | `results_r7/r7_dual_spacetime_rmse.csv`, `results_r4/r4_equal_feature_3arm.csv`, `results_r4/r4_equal_feature_paired.csv` | `P09_Round4_CommEng_Final.ipynb`, `P09_Round7_CommEng_Final.ipynb` | Manuscript LaTeX |
| **Table 2** (Primary `30F` chronological Stage-1 to Stage-2 replay, four-cell matrix, and key unadjusted 3-scope CIs) | **`30F` primary** | `results_r13/r13_30f_primary_summary.csv`, `results_r13/r13_30f_paired_bootstrap_cis.csv`, `results_r13/r13_30f_top20_shortlists.csv` | `P09_Round13_30F_Primary_Closure.ipynb` | `14_generate_verified_tables_v18.py` |
| **Table 3** (Stage-2 operating-point diagnostics: strictly post-metering persistence baselines & ex-post pooled matched-FPR tail/volume) | **`30F` primary** | `results_r14/r14_30f_persistence_baselines.csv`, `results_r13/r13_30f_fixed_s0_expost_matched_fpr.csv` | `16_run_round14_30f_decision_boundary.py`, `P09_Round13_30F_Primary_Closure.ipynb` | `14_generate_verified_tables_v18.py` |
| **Table 4** (Conditional strategy comparison for fixed-meter allocation and Stage-2 scoring) | Tagged **`30F` primary** & `37F` sens. | `results_r13/r13_30f_primary_summary.csv`, `results_r13/r13_30f_paired_bootstrap_cis.csv`, `results_r14/r14_30f_cross_budget_same_scorer.csv`, `results_r14/r14_30f_modpv48_cross_budget.csv`, `results_r9/r9_multi_endpoint_e2e_stage1_stage2.csv`, `results_r10/r10_hybrid_and_baseline_summary.csv`, `results_r10/r10_hybrid_budget_ratio_and_cohort_repro.csv` | `P09_Round13_30F_Primary_Closure.ipynb`, `16_run_round14_30f_decision_boundary.py`, `P09_Round9_CommEng_Final.ipynb`, `P09_Round10_CommEng_Final.ipynb` | Manuscript LaTeX |
| **Table S1A** (Pinned archive MD5 manifest, CPU runtime lock, cold-run parity, and provenance summary) | Archive & runtime audit | `results/audit_md5_manifest.csv`, `results_r3/r3_v1_1_manifest.csv`, `results_r9/r9_cold_run_verification_t3_s8_s9.csv`, `results_r13/r13_30f_cold_run_verification.csv` | `P09_FeederBW_Audit.ipynb`, `P09_Round3_CommEng.ipynb`, `P09_Round9_CommEng_Final.ipynb`, `P09_Round13_30F_Primary_Closure.ipynb` | Manuscript LaTeX |
| **Table S1B** (Fleet asset heterogeneity, substation topology, and telemetry coverage) | Fleet manifest | `results/audit_fleet_summary.csv`, `results/audit_feeder_profiles.csv`, `results_r3/r3_substation_audit.csv`, `results_r7/r7_panel_hour_coverage_audit.csv` | `P09_FeederBW_Audit.ipynb`, `P09_Round3_CommEng.ipynb`, `P09_Round7_CommEng_Final.ipynb` | Manuscript LaTeX |
| **Table S2** (LSO, same-feeder control, cutoff-stratification, and disjoint Moderate-PV cohort split manifest) | Cohort split manifest | `results_r11/r11_table_s2_exact_splits.csv`, `results_r3/r3_split_audit.csv` | `P09_Round3_CommEng.ipynb`, `P09_Round11_Audit_Closure.ipynb` | `14_generate_verified_tables_v18.py` |
| **Table S3** (Full-24h active-power regression ablation on `Res194`) | `37F` regression ablation | `results_r3/r3_lso_regression_ablation.csv` | `P09_Round3_CommEng.ipynb` | Manuscript LaTeX |
| **Table S4** (Paired equal-37F $\Delta$RMSE tests, High-HP Peak-P95 CIs, and three-way co-substation control) | `37F` paired inference | `results_r4/r4_equal_feature_paired.csv`, `results_r4/r4_cosub_3way_control.csv`, `results_r8/r8_exp4_and_p2b_paired_cis.csv` | `P09_Round4_CommEng_Final.ipynb`, `P09_Round8_CommEng_Final.ipynb` | Manuscript LaTeX |
| **Table S5** (Term-by-term thermal ablation and cold-weather marginal slope audit) | `37F` thermal ablation | `results_r3/r3_thermal_ablation.csv` | `P09_Round3_CommEng.ipynb` | Manuscript LaTeX |
| **Table S6** (Retrospective full-24h equal-supervision reverse-flow detection and negative-tail shift summary) | `37F` retrospective audit | `results_r3/r3_equal_supervision_reverse_stress.csv`, `results_r5/r5_prelocked_neg_shift.csv` | `P09_Round3_CommEng.ipynb`, `P09_Round5_CommEng_Final.ipynb` | Manuscript LaTeX |
| **Table S7** (Stage-1 paired bootstrap CIs, budget/reserve-ratio grid, cutoff-date sensitivity, and out-of-cohort reproducibility) | `37F` Stage-1 sensitivity | `results_r10/r10_hybrid_budget_ratio_and_cohort_repro.csv`, `results_r8/r8_cutoff_cohort_sensitivity.csv`, `results_r6/r6_pure_causal_paired_ci.csv` | `P09_Round6_CommEng_Final.ipynb`, `P09_Round8_CommEng_Final.ipynb`, `P09_Round10_CommEng_Final.ipynb` | Manuscript LaTeX |
| **Table S8** (Forward Year-1 LSO and matched-realized-FPR calibration audit of `WeeklyBatch_ACI` vs `RollingQuantile`) | `37F` calibration audit | `results_r10/r10_aci_vs_rq_matched_fpr_audit.csv` | `P09_Round10_CommEng_Final.ipynb` | `14_generate_verified_tables_v18.py` |
| **Table S9** (Three-scope paired bootstrap inference for capture, mean FA days, and P90 FA days, including same-scorer and simple-hybrid controls) | `37F` E2E sensitivity | `results_r10/r10_fa_p90_and_hybrid_paired_inference.csv`, `results_r10/r10_hybrid_and_baseline_summary.csv`, `results_r8/r8_shortlist_x_scorer_cross.csv`, `results_r9/r9_symmetric_4cell_attribution_and_extra_cis.csv` | `P09_Round8_CommEng_Final.ipynb`, `P09_Round9_CommEng_Final.ipynb`, `P09_Round10_CommEng_Final.ipynb` | Manuscript LaTeX |
| **Table S10** (Side-by-side fixed vs retargeted Stage-1/Stage-2 multi-endpoint propagation and Exp. 4 sensitivity) | `37F` multi-endpoint | `results_r9/r9_multi_endpoint_e2e_stage1_stage2.csv`, `results_r6/r6_exp4_unified_shapley.csv` | `P09_Round6_CommEng_Final.ipynb`, `P09_Round9_CommEng_Final.ipynb` | Manuscript LaTeX |
| **Table S11** (Primary `30F` per-feeder false-alarm audit on fixed `S0_PV_HU` Top-20 shortlist and Feeder 38 weekly state-machine trace) | **`30F` primary** + trace | `results_r12/r12_no_g0g6_fixed_s0_per_feeder_fa.csv`, `results_r11/r11_weekly_state_machine_trace.csv` | `P09_Round11_Audit_Closure.ipynb`, `P09_Round12_NoG0G6_Closure.ipynb` | `14_generate_verified_tables_v18.py` |
| **Table S12** (Feature-visibility sensitivity comparing primary `30F` against `37F` including `g0`–`g6`) | **`30F`** vs `37F` | `results_r12/r12_no_g0g6_e2e_audit.csv`, `results_r13/r13_30f_primary_summary.csv` | `P09_Round12_NoG0G6_Closure.ipynb`, `P09_Round13_30F_Primary_Closure.ipynb` | `14_generate_verified_tables_v18.py` |
| **Table S13** (Complete 33-row primary `30F` paired 3-scope CIs with programmatically verified Holm–Bonferroni `P_Holm`) | **`30F` primary** | `results_r13/r13_30f_paired_bootstrap_cis.csv` | `P09_Round13_30F_Primary_Closure.ipynb` | `14_generate_verified_tables_v18.py` |
| **Tables S15A–S15B** (Primary `30F` same-scorer cross-budget trade-offs on High-PV 49 and Moderate-PV 48 + same-scorer bootstrap CIs) | **`30F` primary** | `results_r14/r14_30f_cross_budget_same_scorer.csv`, `results_r14/r14_30f_same_scorer_bootstrap_cis.csv`, `results_r14/r14_30f_modpv48_cross_budget.csv` | `16_run_round14_30f_decision_boundary.py` | `14_generate_verified_tables_v18.py` |
| **Table S16** (Valid-day coverage threshold sensitivity on fixed `S0_PV_HU` Top-20 shortlist) | **`30F` primary** | `results_r14/r14_30f_valid_day_sensitivity.csv` | `16_run_round14_30f_decision_boundary.py` | `14_generate_verified_tables_v18.py` |
| **Table S17** (Unified sensitivity across recorded PV-registry step updates, state-specific paired contrasts, and simulated delay) | Exp. 4 registry-step audit | `results_r6/r6_exp4_unified_shapley.csv`, `results_r6/r6_exp4_unified_staleness.csv`, `results_r7/r7_exp4_unified_placebo_ci.csv`, `results_r8/r8_exp4_and_p2b_paired_cis.csv` | `P09_Round6_CommEng_Final.ipynb`, `P09_Round7_CommEng_Final.ipynb`, `P09_Round8_CommEng_Final.ipynb` | Manuscript LaTeX |


## License

Code and scripts in this reproducibility package are released under the OSI-approved MIT License (`LICENSE`). Underlying FeederBW v1.1 data are licensed CC-BY-4.0 (`10.5281/zenodo.19550073`, v1.0 `10.5281/zenodo.17831177`, total archive download 7.96 GiB).
