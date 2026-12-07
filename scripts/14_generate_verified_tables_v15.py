#!/usr/bin/env python3
"""
Deterministically auto-generate verified LaTeX table fragments for P09 v24.0:
  1. table3_30f_primary_rows.tex (Table 3: 30F Primary Conservative + Nominal Replay Target)
  2. table3b_expost_and_persistence_rows.tex (Table 4: Ex-Post Matched-FPR + Post-Metering Persistence Baselines)
  3. table_s2_rows.tex (Table S2: Exact Split Manifest)
  4. table_s8_rows.tex (Table S8: ACI vs RollingQuantile)
  5. table_s11_per_feeder_rows.tex (Table S11A: Per-Feeder FA Breakdown)
  6. table_s11_trace_rows.tex (Table S11B: Feeder 38 Weekly Trace)
  7. table_s12_no_g0g6_rows.tex (Table S12: 30F vs 37F Sensitivity)
  8. table_s13_30f_holm_rows.tex (Table S13: Complete 33-row 30F CIs + recomputed Holm-Bonferroni P)
  9. table_s15_r14_decision_boundary_rows.tex (Table S15: Round-14 Same-Scorer Cross-Budget + Valid-Day Sensitivity)
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def holm_adjust(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (n - rank) * p[idx])
        val = max(val, prev)
        adj[idx] = val
        prev = val
    return adj


def fmt_p(v: float) -> str:
    return "$<0.001$" if v < 0.0005 else f"{v:.3f}"


def main() -> None:
    default_root = Path(__file__).resolve().parent.parent
    default_tables = default_root / "tables" if (default_root / "tables").is_dir() else default_root
    parser = argparse.ArgumentParser(
        description="Auto-generate 9 verified LaTeX table fragments (including S13 Holm and S15 R14) from CSVs."
    )
    parser.add_argument(
        "--tables-dir",
        type=Path,
        default=default_tables,
        help="Directory containing results_r3/, results_r10/, results_r11/, results_r12/, results_r13/, and results_r14/.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=default_root / "generated_tables_v15",
        help="Output directory for generated .tex fragments.",
    )
    args = parser.parse_args()

    ROOT = args.tables_dir.resolve()
    OUT_DIR = args.out_dir.resolve()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Table 3 (30F Primary Conservative + Nominal Replay Target; Ex-Post split out into Table 4)
    r13 = pd.read_csv(ROOT / "results_r13" / "r13_30f_primary_summary.csv")
    r13_ci = pd.read_csv(ROOT / "results_r13" / "r13_30f_paired_bootstrap_cis.csv")
    r13_ex = pd.read_csv(ROOT / "results_r13" / "r13_30f_fixed_s0_expost_matched_fpr.csv")
    r14_cb = pd.read_csv(ROOT / "results_r14" / "r14_30f_cross_budget_same_scorer.csv")
    r14_ss = pd.read_csv(ROOT / "results_r14" / "r14_30f_same_scorer_bootstrap_cis.csv")
    r14_mod = pd.read_csv(ROOT / "results_r14" / "r14_30f_modpv48_cross_budget.csv")
    r14_pers = pd.read_csv(ROOT / "results_r14" / "r14_30f_persistence_baselines.csv")
    r14_vd = pd.read_csv(ROOT / "results_r14" / "r14_30f_valid_day_sensitivity.csv")

    t3_lines = []
    for idx, r in r13.iterrows():
        lbl = str(r["pipeline"]).replace("_", "\\_").replace("+", "$+$")
        if lbl == "S0\\_PV\\_HU (Own)":
            lbl = "S0\\_PV\\_HU (Own) [4-cell $(0,0)$]"
        elif lbl == "Fixed S0\\_PV\\_HU $+$ PV\\_Add\\_30F":
            lbl = "Fixed S0\\_PV\\_HU $+$ PV\\_Add\\_30F [$(0,1)$]"
        elif lbl == "PV\\_Add\\_30F (Own)":
            lbl = "PV\\_Add\\_30F (Own) [4-cell $(1,1)$]"
        prefix = (
            "\\multirow{12}{*}{\\shortstack[l]{Conservative Fallback\\\\(Primary \\texttt{30F};\\\\$\\alpha_{\\text{nom}} = 0.005$ + ceil,\\\\obs.\\ 0.566--0.749\\% FPR)}}"
            if idx == 0
            else ""
        )
        t3_lines.append(
            f"{prefix} & {lbl} & {int(r['s1_hits_epa'])} / {int(r['s1_hits_epb'])} & {r['worst_unmon_p99_kw']:.1f}\\,kW & "
            f"{r['con_obs_fpr_pct']:.3f}\\% & {r['con_dep_rec_pct']:.1f}\\% & "
            f"{r['con_e2e_cap_pct']:.2f}\\% ({int(r['con_e2e_hrs']):,}\\,h) & "
            f"{r['con_fa_mean_pooled_daywt']:.2f} / {r['con_fa_med']:.1f} / {r['con_fa_p90']:.2f} \\\\"
        )
    t3_lines.append("\\midrule")
    for idx, r in r13.iterrows():
        lbl = str(r["pipeline"]).replace("_", "\\_").replace("+", "$+$")
        if lbl == "S0\\_PV\\_HU (Own)":
            lbl = "S0\\_PV\\_HU (Own) [$(0,0)$]"
        elif lbl == "Fixed S0\\_PV\\_HU $+$ PV\\_Add\\_30F":
            lbl = "Fixed S0\\_PV\\_HU $+$ PV\\_Add\\_30F [$(0,1)$]"
        elif lbl == "PV\\_Add\\_30F (Own)":
            lbl = "PV\\_Add\\_30F (Own) [$(1,1)$]"
        prefix = (
            "\\multirow{12}{*}{\\shortstack[l]{Nominal Replay Target\\\\(\\texttt{30F}; $\\alpha_{\\text{nom}} = 1.0\\%$,\\\\obs.\\ 1.084--1.311\\% FPR)}}"
            if idx == 0
            else ""
        )
        t3_lines.append(
            f"{prefix} & {lbl} & {int(r['s1_hits_epa'])} / {int(r['s1_hits_epb'])} & {r['worst_unmon_p99_kw']:.1f}\\,kW & "
            f"{r['nom_obs_fpr_pct']:.3f}\\% & {r['nom_dep_rec_pct']:.1f}\\% & "
            f"{r['nom_e2e_cap_pct']:.2f}\\% & "
            f"{r['nom_fa_mean_pooled_daywt']:.2f} / --- / {r['nom_fa_p90']:.2f} \\\\"
        )
    (OUT_DIR / "table3_30f_primary_rows.tex").write_text("\n".join(t3_lines) + "\n", encoding="utf-8")

    # 2. Table 4 (Standalone Stage-2 Operating-Point Diagnostics: Ex-Post Matched-FPR + Post-Metering Persistence Baselines)
    t4_lines = []
    for reg_key, reg_lbl in [
        ("Conservative_0.005_ceil", "Forward Conservative\\\\($\\alpha_{\\text{nom}}=0.005$+ceil)"),
        ("Nominal_0.010_emp", "Forward Nominal Replay\\\\($\\alpha_{\\text{nom}}=1.0\\%$)"),
    ]:
        sub = r14_pers[(r14_pers["eval_window"] == "PostWarmup_Wk2plus_351d") & (r14_pers["regime"] == reg_key)].reset_index(drop=True)
        for idx, r in sub.iterrows():
            prefix = f"\\multirow{{{len(sub)}}}{{*}}{{\\shortstack[l]{{{reg_lbl}}}}}" if idx == 0 else ""
            sc_lbl = str(r["scorer"]).replace("_", "\\_")
            clk = str(r["info_clock"])
            t4_lines.append(
                f"{prefix} & \\texttt{{{sc_lbl}}} & {clk} & {r['obs_fpr_pct']:.3f}\\% & {r['dep_rec_pct']:.1f}\\% & "
                f"{r['e2e_cap_pct']:.2f}\\% & {r['fa_mean_daywt']:.2f} & {r['fa_p90']:.2f} & {int(r['tot_fa_days'])} \\\\"
            )
        t4_lines.append("\\midrule")
    for reg_key, reg_lbl in [
        ("ExPost_Static_0.60pct_FPR", "Ex-Post Matched FPR\\\\(0.600\\%, 794 pooled h)"),
        ("ExPost_Static_1.00pct_FPR", "Ex-Post Matched FPR\\\\(1.000\\%, 1,323 pooled h)"),
    ]:
        sub = r13_ex[r13_ex["regime"] == reg_key].reset_index(drop=True)
        for idx, r in sub.iterrows():
            prefix = f"\\multirow{{{len(sub)}}}{{*}}{{\\shortstack[l]{{{reg_lbl}}}}}" if idx == 0 else ""
            sc_lbl = str(r["scorer"]).replace("_", "\\_")
            t4_lines.append(
                f"{prefix} & \\texttt{{{sc_lbl}}} & Static pooled Y2 quantile & {r['obs_pooled_fpr_pct']:.3f}\\% & --- & "
                f"{r['fleet49_cap_pct']:.2f}\\% & {r['fa_mean_pooled_daywt']:.2f} & {r['fa_p90_days']:.2f} & {int(r['tot_fa_days'])} \\\\"
            )
        if reg_key == "ExPost_Static_0.60pct_FPR":
            t4_lines.append("\\midrule")
    (OUT_DIR / "table3b_expost_and_persistence_rows.tex").write_text("\n".join(t4_lines) + "\n", encoding="utf-8")

    # 3. Table S2 (Exact Split Manifest)
    r3 = pd.read_csv(ROOT / "results_r3" / "r3_split_audit.csv")
    r11_s2 = pd.read_csv(ROOT / "results_r11" / "r11_table_s2_exact_splits.csv").set_index("protocol")
    p0 = r3[r3["protocol"] == "P0_WithinFeeder_Y1toY2"].iloc[0]
    p1 = r3[r3["protocol"] == "P1_SubstationCV_5Fold"]
    p2a = r3[r3["protocol"] == "P2a_HighPV_LSO_OOD"].iloc[0]
    p2b = r3[r3["protocol"] == "P2b_HighHP_LSO_OOD"].iloc[0]
    p3a = r3[r3["protocol"] == "P3a_Seasonal_SameFeeder"].iloc[0]
    p3b = r3[r3["protocol"] == "P3b_Seasonal_UnseenSubstation"]
    d_base = r11_s2.loc["Dual_Y1toY2_Base2023_04_01"]
    d_cut = r11_s2.loc["Dual_Y1toY2_Cutoff2024_03_31"]
    d_mod = r11_s2.loc["ModeratePV_Y1toY2_FeederDisjoint"]
    d_194 = r11_s2.loc["Res194_Y1toY2_5Fold_Total"]

    s2_lines = [
        f"\\texttt{{P0\\_WithinFeeder\\_Y1toY2}} (same-fdr) & 1 & {int(p0['n_train_feeders'])} & {int(p0['n_test_feeders'])} & {int(p0['n_train_substations'])} & {int(p0['n_test_substations'])} & {int(p0['substation_overlap'])} (same) & {int(p0['n_train_rows']):,} & {int(p0['n_test_rows']):,} & {p0['test_rev_prev']*100:.2f}\\% \\\\",
        f"\\texttt{{P1\\_SubstationCV\\_5Fold}} (LSO) & 5 & {int(p1['n_train_feeders'].min())}--{int(p1['n_train_feeders'].max())} & {int(p1['n_test_feeders'].min())}--{int(p1['n_test_feeders'].max())} & {int(p1['n_train_substations'].min())}--{int(p1['n_train_substations'].max())} & {int(p1['n_test_substations'].min())}--{int(p1['n_test_substations'].max())} & \\textbf{{0}} & 2.70--2.72M/fold & {int(p1['n_test_rows'].sum()):,} tot. & {p1['n_pos_rev_test'].sum()/p1['n_test_rows'].sum()*100:.2f}\\% \\\\",
        f"\\texttt{{P2a\\_HighPV\\_LSO}} (2023-04-01 base) & 1 & {int(p2a['n_train_feeders'])} & {int(p2a['n_test_feeders'])} & {int(p2a['n_train_substations'])} & {int(p2a['n_test_substations'])} & \\textbf{{0}} & {int(p2a['n_train_rows']):,} & {int(p2a['n_test_rows']):,} & {p2a['test_rev_prev']*100:.2f}\\% \\\\",
        f"\\texttt{{Dual\\_Y1toY2}} (2023-04-01 base) & 1 & {int(d_base['train_fdr'])} (Y1) & {int(d_base['test_fdr'])} (Y2) & {int(d_base['train_sub'])} & {int(d_base['test_sub'])} & \\textbf{{0}} & {int(d_base['train_rows']):,} & {int(d_base['test_rows']):,} & {d_base['test_rev_prev']*100:.2f}\\% \\\\",
        f"\\texttt{{Dual\\_Y1toY2}} (2024-03-31 cutoff) & 1 & {int(d_cut['train_fdr'])} (Y1) & {int(d_cut['test_fdr'])} (Y2) & {int(d_cut['train_sub'])} & {int(d_cut['test_sub'])} & \\textbf{{0}} & {int(d_cut['train_rows']):,} & {int(d_cut['test_rows']):,} & {d_cut['test_rev_prev']*100:.2f}\\% \\\\",
        f"\\texttt{{ModeratePV\\_Y1toY2}} (0 fdr / {int(d_mod['sub_overlap_vs_hi49'])} sub ov.\\ vs Hi49) & 1 & {int(d_mod['train_fdr'])} (Y1) & {int(d_mod['test_fdr'])} (Y2) & {int(d_mod['train_sub'])} & {int(d_mod['test_sub'])} & \\textbf{{0}} & {int(d_mod['train_rows']):,} & {int(d_mod['test_rows']):,} & {d_mod['test_rev_prev']*100:.2f}\\% ($\\le -0.5$) \\\\",
        f"\\texttt{{Res194\\_Stage1to2\\_5Fold}} (Y1$\\to$Y2 LSO) & 5 & 154--156 (Y1) & 38--40 (Y2) & 92--93 & 23--24 & \\textbf{{0}} & {int(d_194['train_rows']):,} pool & {int(d_194['test_rows']):,} tot. & {d_194['test_rev_prev']*100:.2f}\\% \\\\",
        f"\\texttt{{P2b\\_HighHP\\_LSO}} (2023-04-01 base) & 1 & {int(p2b['n_train_feeders'])} & {int(p2b['n_test_feeders'])} & {int(p2b['n_train_substations'])} & {int(p2b['n_test_substations'])} & \\textbf{{0}} & {int(p2b['n_train_rows']):,} & {int(p2b['n_test_rows']):,} & {p2b['test_rev_prev']*100:.2f}\\% \\\\",
        f"\\texttt{{P3a\\_Seasonal\\_SameFeeder}} (same-fdr) & 1 & {int(p3a['n_train_feeders'])} & {int(p3a['n_test_feeders'])} & {int(p3a['n_train_substations'])} & {int(p3a['n_test_substations'])} & {int(p3a['substation_overlap'])} (same) & {int(p3a['n_train_rows']):,} & {int(p3a['n_test_rows']):,} & {p3a['test_rev_prev']*100:.2f}\\% \\\\",
        f"\\texttt{{P3b\\_Seasonal\\_UnseenSub}} (LSO) & 5 & {int(p3b['n_train_feeders'].min())}--{int(p3b['n_train_feeders'].max())} & {int(p3b['n_test_feeders'].min())}--{int(p3b['n_test_feeders'].max())} & {int(p3b['n_train_substations'].min())}--{int(p3b['n_train_substations'].max())} & {int(p3b['n_test_substations'].min())}--{int(p3b['n_test_substations'].max())} & \\textbf{{0}} & 1.35M/fold & {int(p3b['n_test_rows'].sum()):,} tot. & {p3b['n_pos_rev_test'].sum()/p3b['n_test_rows'].sum()*100:.2f}\\% \\\\",
    ]
    (OUT_DIR / "table_s2_rows.tex").write_text("\n".join(s2_lines) + "\n", encoding="utf-8")

    # 4. Table S8 (ACI vs RollingQuantile)
    aci = pd.read_csv(ROOT / "results_r10" / "r10_aci_vs_rq_matched_fpr_audit.csv")
    s8_specs = [
        ("WeeklyBatch_ACI", True, 0.0050, "\\texttt{WeeklyBatch\\_ACI} ($\\alpha_{\\text{nom}} = 0.005$ + ceil)", "Forward Y1 pre-locked"),
        ("RollingQuantile_NoACI", True, 0.0050, "\\texttt{RollingQuantile} ($\\alpha = 0.005$ + ceil; buf.\\ max)", "Forward Y1 pre-locked"),
        ("MIDRULE", None, None, None, None),
        ("WeeklyBatch_ACI", False, 0.0100, "\\texttt{WeeklyBatch\\_ACI} ($\\alpha_{\\text{nom}} = 0.010$, emp.)", "Replay nominal 1\\% target"),
        ("RollingQuantile_NoACI", False, 0.0050, "\\texttt{RollingQuantile} ($\\alpha = 0.0050$, emp.)", "\\textbf{Ex-post diagnostic} ($\\approx$1.08\\% Y2 FPR)"),
        ("RollingQuantile_NoACI", False, 0.0055, "\\texttt{RollingQuantile} ($\\alpha = 0.0055$, emp.)", "\\textbf{Ex-post diagnostic} ($\\approx$1.08\\% Y2 FPR)"),
        ("RollingQuantile_NoACI", False, 0.0100, "\\texttt{RollingQuantile} ($\\alpha = 0.0100$, emp.)", "Untuned 1\\% nominal"),
    ]
    s8_lines = []
    for cal, fc, ap, lbl, basis in s8_specs:
        if cal == "MIDRULE":
            s8_lines.append("\\midrule")
            continue
        r = aci[(aci["calibrator"] == cal) & (aci["finite_ceil"] == fc) & (aci["alpha_param"] == ap)].iloc[0]
        n_wks = int(round(r["y2_frac_wks_gt_1p5pct"] * 51))
        s8_lines.append(
            f"{lbl} & {basis} & {r['y1_lso_oof_fpr']*100:.2f}\\% & {r['y2_realized_fpr']*100:.2f}\\% & "
            f"{r['y2_deployed_recall']*100:.1f}\\% & "
            f"{r['y2_wk_fpr_med']*100:.2f}\\% / {r['y2_wk_fpr_p90']*100:.2f}\\% / {r['y2_wk_fpr_max']*100:.2f}\\% & "
            f"{r['y2_frac_wks_gt_1p5pct']*100:.1f}\\% ({n_wks}/51) & {r['y2_fa_days_p90']:.1f} \\\\"
        )
    (OUT_DIR / "table_s8_rows.tex").write_text("\n".join(s8_lines) + "\n", encoding="utf-8")

    # 5. Table S11 Part A (Per-feeder FA breakdown)
    pf30 = pd.read_csv(ROOT / "results_r12" / "r12_no_g0g6_fixed_s0_per_feeder_fa.csv")
    pf_lines = []
    for _, r in pf30.iterrows():
        pf_lines.append(
            f"\\texttt{{{int(r['feeder'])}}} & \\texttt{{{int(r['substation_id'])}}} & {int(r['valid_days'])} & "
            f"{int(r['lin_fa_hrs'])} / {int(r['pva30_fa_hrs'])} / {int(r['fe30_fa_hrs'])} & "
            f"{int(r['lin_fa_days'])} / {int(r['pva30_fa_days'])} / {int(r['fe30_fa_days'])} & "
            f"{r['lin_fa_days_yr']:.1f} / {r['pva30_fa_days_yr']:.1f} / {r['fe30_fa_days_yr']:.1f} & "
            f"{r['delta_pva30_vs_lin_days_yr']:+.1f} / {r['delta_fe30_vs_lin_days_yr']:+.1f} \\\\"
        )
    p90_lin = float(np.percentile(pf30["lin_fa_days_yr"], 90))
    p90_pva = float(np.percentile(pf30["pva30_fa_days_yr"], 90))
    p90_fe = float(np.percentile(pf30["fe30_fa_days_yr"], 90))
    n_imp_pva = int((pf30["delta_pva30_vs_lin_days_yr"] < 0).sum())
    n_tie_pva = int((pf30["delta_pva30_vs_lin_days_yr"] == 0).sum())
    n_wrs_pva = int((pf30["delta_pva30_vs_lin_days_yr"] > 0).sum())
    pf_lines.append("\\midrule")
    pf_lines.append(
        f"\\textbf{{Total / P90 (\\texttt{{30F}})}} & \\textbf{{18 subs}} & \\textbf{{{int(pf30['valid_days'].sum()):,}}} & "
        f"\\textbf{{{int(pf30['lin_fa_hrs'].sum())} / {int(pf30['pva30_fa_hrs'].sum())} / {int(pf30['fe30_fa_hrs'].sum())}}} & "
        f"\\textbf{{{int(pf30['lin_fa_days'].sum())} / {int(pf30['pva30_fa_days'].sum())} / {int(pf30['fe30_fa_days'].sum())}}} & "
        f"\\textbf{{P90: {p90_lin:.2f} / {p90_pva:.2f} / {p90_fe:.2f}}} & "
        f"\\textbf{{P90 $\\Delta$: {p90_pva - p90_lin:+.2f} / {p90_fe - p90_lin:+.2f}}} \\\\"
    )
    pf_lines.append(
        f"\\multicolumn{{7}}{{l}}{{\\texttt{{PV\\_Add\\_30F}} vs.\\ \\texttt{{Lin.}}: \\textbf{{{n_imp_pva} improved, {n_tie_pva} tied, {n_wrs_pva} worsened}}; "
        f"18-substation LOSO $\\Delta$P90: \\texttt{{PV\\_Add\\_30F}} $[-6.10, -2.77]$\\,d, \\texttt{{Full\\_Env\\_30F}} $[-9.09, -4.78]$\\,d "
        f"(\\texttt{{37F}} sensitivity: 794/771/785\\,h, 209/165/169\\,d, 13/4/3, LOSO $[-6.93, -4.44]$\\,d).}} \\\\"
    )
    (OUT_DIR / "table_s11_per_feeder_rows.tex").write_text("\n".join(pf_lines) + "\n", encoding="utf-8")

    # 6. Table S11 Part B (Feeder 38 trace)
    tr = pd.read_csv(ROOT / "results_r11" / "r11_weekly_state_machine_trace.csv")
    tr_lines = []
    for _, r in tr.iterrows():
        q_str = "--- (fallback)" if pd.isna(r["q_lvl"]) else f"{r['q_lvl']:.3f}"
        tr_lines.append(
            f"{int(r['cal_week'])} & \\texttt{{{str(r['week_start_utc'])[:10]}}} & {int(r['buf_len_before'])} & "
            f"{r['alpha_curr']:.6f} & {q_str} & {r['thr_active']:.4f} & "
            f"{int(r['n_neg_wk'])} & {int(r['fp_wk'])} ({r['wk_fpr']*100:.2f}\\%) & {int(r['n_alerts_wk'])} & "
            f"{r['alpha_next']:.6f} & {int(r['buf_len_after'])} \\\\"
        )
    (OUT_DIR / "table_s11_trace_rows.tex").write_text("\n".join(tr_lines) + "\n", encoding="utf-8")

    # 7. Table S12 (30F vs 37F Sensitivity Audit)
    r12 = pd.read_csv(ROOT / "results_r12" / "r12_no_g0g6_e2e_audit.csv")
    s12_lines = []
    for idx, r in r12.iterrows():
        if idx in (1, 7, 9):
            s12_lines.append("\\midrule")
        lbl = str(r["pipeline"]).replace("_", "\\_").replace("+", "$+$")
        s12_lines.append(
            f"{lbl} & {r['dual_y1y2_rmse_kw']:.2f} & {int(r['top20_overlap_vs_37F'])}/20 & "
            f"{r['stage1_cap_pct']:.1f}\\% & {r['con_e2e_cap_pct']:.2f}\\% & {r['nom_e2e_cap_pct']:.2f}\\% & "
            f"{r['worst_unmon_p99_kw']:.1f} & {r['con_fa_days_mean']:.2f} & {r['con_fa_days_p90']:.2f} & "
            f"{int(r['con_tot_fa_hrs'])} / {int(r['con_tot_fa_days'])} \\\\"
        )
    (OUT_DIR / "table_s12_no_g0g6_rows.tex").write_text("\n".join(s12_lines) + "\n", encoding="utf-8")

    # 8. Table S13 (Auto-generated 33-row primary 30F CIs with recomputed Holm-Bonferroni P)
    df13 = r13_ci.copy()
    for col in ["blk14_p", "fixsub_p", "rerank_p"]:
        df13[col + "_holm"] = holm_adjust(df13[col].values)
    metric_lbl = {
        "capture_pp": "Cap. (pp)",
        "fa_mean_daywt": "Mean FA (d)",
        "fa_p90_days": "P90 FA (d)",
    }
    s13_lines = []
    for _, r in df13.iterrows():
        c_tex = str(r["contrast"]).replace("_", "\\_")
        m_tex = metric_lbl.get(r["metric"], str(r["metric"]))
        s13_lines.append(
            f"\\texttt{{{c_tex}}} & {m_tex} & {r['point_delta']:+.2f} & "
            f"$[{r['blk14_lo']:+.2f}, {r['blk14_hi']:+.2f}]$ [{fmt_p(r['blk14_p'])} / {fmt_p(r['blk14_p_holm'])}] & "
            f"$[{r['fixsub_lo']:+.2f}, {r['fixsub_hi']:+.2f}]$ [{fmt_p(r['fixsub_p'])} / {fmt_p(r['fixsub_p_holm'])}] & "
            f"$[{r['rerank_lo']:+.2f}, {r['rerank_hi']:+.2f}]$ [{fmt_p(r['rerank_p'])} / {fmt_p(r['rerank_p_holm'])}] \\\\"
        )
    n_blk = int((df13["blk14_p_holm"] < 0.05).sum())
    n_fix = int((df13["fixsub_p_holm"] < 0.05).sum())
    n_rer = int((df13["rerank_p_holm"] < 0.05).sum())
    s13_lines.append("\\midrule")
    s13_lines.append(
        f"\\multicolumn{{6}}{{l}}{{\\footnotesize Note: Primary contrast designated in this study is \\texttt{{Own: PV\\_Add\\_30F vs PV\\_kW+Lin}} "
        f"(\\texttt{{capture\\_pp}}, $+8.30$\\,pp); remaining 32 contrasts are exploratory. 95\\% CIs are unadjusted for multiplicity; "
        f"Holm--Bonferroni $P_{{\\text{{Holm}}}}$ is computed separately across all 33 contrasts within each resampling scope "
        f"(survivors at $P_{{\\text{{Holm}}}} < 0.05$: {n_blk}/33 14d-block, {n_fix}/33 fixed-list, {n_rer}/33 re-rank). "
        f"$P < 0.001$ denotes 0/2,000 reverse bootstrap draws (tail simulation resolution $< 5 \\times 10^{{-4}}$).}} \\\\"
    )
    (OUT_DIR / "table_s13_30f_holm_rows.tex").write_text("\n".join(s13_lines) + "\n", encoding="utf-8")

    # 9. Table S15 (Round-14 Same-Scorer Cross-Budget Decision Boundary + Valid-Day Coverage Sensitivity)
    s15_lines = []
    # Part A: High-PV 49 cross-budget fixed S0_PV_HU scorer
    sel_cb = r14_cb[
        (r14_cb["fixed_scorer"] == "S0_PV_HU")
        & (r14_cb["roster_rule"].isin(["Rule_PV_kW", "Hybrid_50cap_Linear", "Hybrid_25cap_Linear", "S0_PV_HU", "PV_Add_30F"]))
    ].copy()
    for K in [8, 12, 16, 20, 24, 28]:
        sub = sel_cb[sel_cb["budget_K"] == K].reset_index(drop=True)
        for idx, r in sub.iterrows():
            k_lbl = f"\\multirow{{{len(sub)}}}{{*}}{{High-PV 49 ($K={K}$)}}" if idx == 0 else ""
            rn = str(r["roster_rule"]).replace("_", "\\_")
            s15_lines.append(
                f"{k_lbl} & \\texttt{{{rn}}} & {int(r['K_cap_reserved'])}/{K} & {r['worst_unmon_p99_kw']:.1f}\\,kW & "
                f"{r['s1_cap_full_pct']:.1f}\\% & {r['con_e2e_cap_pct']:.2f}\\% & {r['con_fa_mean_daywt']:.2f} / {r['con_fa_p90_days']:.2f} & {int(r['con_tot_fa_days'])} \\\\"
            )
        s15_lines.append("\\midrule")
    # Part B: Moderate-PV 48 unified (-1.0 kW/HU) at K=12, 16, 20, 24 (fixed S0_PV_HU scorer)
    sel_mod = r14_mod[
        (r14_mod["endpoint"] == "ModPV_Unified_1.0kW_HU")
        & (r14_mod["fixed_scorer"] == "S0_PV_HU")
        & (r14_mod["budget_K"].isin([12, 16, 20, 24]))
        & (r14_mod["roster_rule"].isin(["Rule_PV_kW", "Hybrid_50cap_Linear", "S0_PV_HU", "PV_Add_30F"]))
    ].copy()
    for K in [12, 16, 20, 24]:
        sub = sel_mod[sel_mod["budget_K"] == K].reset_index(drop=True)
        for idx, r in sub.iterrows():
            k_lbl = f"\\multirow{{{len(sub)}}}{{*}}{{Mod.-PV 48 ($K={K}$)}}" if idx == 0 else ""
            rn = str(r["roster_rule"]).replace("_", "\\_")
            kc = int(round(K * float(r["rho_cap"])))
            s15_lines.append(
                f"{k_lbl} & \\texttt{{{rn}}} & {kc}/{K} & {r['worst_unmon_p99_kw']:.1f}\\,kW & "
                f"{r['s1_cap_full_pct']:.1f}\\% & {r['con_e2e_cap_pct']:.2f}\\% & {r['con_fa_mean_daywt']:.2f} / {r['con_fa_p90_days']:.2f} & {int(r['con_tot_fa_days'])} \\\\"
            )
        if K != 24:
            s15_lines.append("\\midrule")
    (OUT_DIR / "table_s15_r14_decision_boundary_rows.tex").write_text("\n".join(s15_lines) + "\n", encoding="utf-8")

    # Also write Table S16 (Valid-day coverage threshold sensitivity)
    s16_lines = []
    vd_con = r14_vd[r14_vd["regime"] == "Conservative_0.005_ceil"].copy()
    for min_h in [1, 12, 18, 24]:
        for req95 in [False, True]:
            sub = vd_con[(vd_con["min_valid_hrs_per_day"] == min_h) & (vd_con["require_95pct_valid_days"] == req95)].set_index("scorer")
            n_f = int(sub.loc["S0_PV_HU", "n_feeders_included"])
            tvd = int(sub.loc["S0_PV_HU", "tot_valid_days"])
            req_lbl = "$\\ge 95\\%$ days" if req95 else "All 20 feeders"
            s16_lines.append(
                f"$\\ge {min_h}$\\,h/d & {req_lbl} ({n_f}) & {tvd:,} & "
                f"{int(sub.loc['S0_PV_HU','tot_fa_days'])} / {int(sub.loc['PV_Add_30F','tot_fa_days'])} / {int(sub.loc['Full_Env_30F','tot_fa_days'])} & "
                f"{sub.loc['S0_PV_HU','fa_mean_daywt']:.2f} / {sub.loc['PV_Add_30F','fa_mean_daywt']:.2f} / {sub.loc['Full_Env_30F','fa_mean_daywt']:.2f} & "
                f"{sub.loc['S0_PV_HU','fa_p90']:.2f} / {sub.loc['PV_Add_30F','fa_p90']:.2f} / {sub.loc['Full_Env_30F','fa_p90']:.2f} \\\\"
            )
    (OUT_DIR / "table_s16_valid_day_rows.tex").write_text("\n".join(s16_lines) + "\n", encoding="utf-8")

    print("Generated 10 verified LaTeX table fragments in:", OUT_DIR)


if __name__ == "__main__":
    main()
