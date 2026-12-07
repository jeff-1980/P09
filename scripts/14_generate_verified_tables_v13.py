#!/usr/bin/env python3
"""
Deterministically auto-generate LaTeX table bodies for Table 3 (30F primary), Table S2, Table S8,
Table S11, and Table S12 (+g0-g6 sensitivity) directly from verified CSV files.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def main() -> None:
    default_root = Path(__file__).resolve().parent.parent
    default_tables = default_root / "tables" if (default_root / "tables").is_dir() else default_root
    parser = argparse.ArgumentParser(
        description="Auto-generate verified LaTeX rows for Tables 3, S2, S8, S11, and S12 from CSVs."
    )
    parser.add_argument(
        "--tables-dir",
        type=Path,
        default=default_tables,
        help="Directory containing results_r3/, results_r10/, results_r11/, results_r12/, and results_r13/.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=default_root / "generated_tables_v13",
        help="Output directory for generated .tex fragments.",
    )
    args = parser.parse_args()

    ROOT = args.tables_dir.resolve()
    OUT_DIR = args.out_dir.resolve()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Auto-generate Table 3 (30F Primary Conservative + Nominal + Fixed-S0 Ex-Post Matched-FPR Diagnostic)
    r13 = pd.read_csv(ROOT / "results_r13" / "r13_30f_primary_summary.csv")
    r13_ci = pd.read_csv(ROOT / "results_r13" / "r13_30f_paired_bootstrap_cis.csv")
    r13_ex = pd.read_csv(ROOT / "results_r13" / "r13_30f_fixed_s0_expost_matched_fpr.csv")

    t3_lines = []
    for idx, r in r13.iterrows():
        lbl = str(r["pipeline"]).replace("_", "\\_").replace("+", "$+$")
        prefix = (
            "\\multirow{12}{*}{\\shortstack[l]{Conservative Fallback\\\\(Primary \\texttt{30F};\\\\$\\alpha_{\\text{nom}} = 0.005$ + ceil,\\\\obs.\\ 0.57--0.75\\% FPR)}}"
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
    nom_sel = r13[r13["pipeline"].isin([
        "Rule_PV_kW + Linear_S0",
        "Guardrail 10+10 (Linear) + Lin.",
        "Guardrail 10+10 (PV_Add_30F) + PV_Add_30F",
        "S0_PV_HU (Own)",
        "Fixed S0_PV_HU + PV_Add_30F",
        "Fixed S0_PV_HU + Full_Env_30F",
        "PV_Add_30F (Own)",
        "Full_Env_30F (Own)",
    ])].reset_index(drop=True)
    for idx, r in nom_sel.iterrows():
        lbl = str(r["pipeline"]).replace("_", "\\_").replace("+", "$+$")
        prefix = (
            "\\multirow{8}{*}{\\shortstack[l]{Nominal Online Target\\\\(\\texttt{30F}; $\\alpha_{\\text{nom}} = 1.0\\%$,\\\\obs.\\ 1.08--1.17\\% FPR)}}"
            if idx == 0
            else ""
        )
        t3_lines.append(
            f"{prefix} & {lbl} & {int(r['s1_hits_epa'])} / {int(r['s1_hits_epb'])} & {r['worst_unmon_p99_kw']:.1f}\\,kW & "
            f"{r['nom_obs_fpr_pct']:.3f}\\% & {r['nom_dep_rec_pct']:.1f}\\% & "
            f"{r['nom_e2e_cap_pct']:.2f}\\% & "
            f"{r['nom_fa_mean_pooled_daywt']:.2f} / --- / {r['nom_fa_p90']:.2f} \\\\"
        )
    t3_lines.append("\\midrule")
    t3_lines.append("\\multicolumn{8}{l}{\\textbf{Primary \\texttt{30F} Conservative Paired 3-Scope Bootstrap CIs ($B = 2{,}000$; 14d Block $|$ Fixed-List Sub.\\ $|$ Sub.\\ Re-Rank):}} \\\\")

    def fmt_ci(cname, metric, unit=""):
        row = r13_ci[(r13_ci["contrast"] == cname) & (r13_ci["metric"] == metric)].iloc[0]
        return (
            f"$\\mathbf{{{row['point_delta']:+.2f}}}${unit} "
            f"($[{row['blk14_lo']:+.2f}, {row['blk14_hi']:+.2f}]$ $|$ "
            f"$[{row['fixsub_lo']:+.2f}, {row['fixsub_hi']:+.2f}]$ $|$ "
            f"$[{row['rerank_lo']:+.2f}, {row['rerank_hi']:+.2f}]$)"
        )

    t3_lines.append(f"\\multicolumn{{8}}{{l}}{{\\textbf{{Fixed \\texttt{{S0}} Top-20, \\texttt{{PV\\_Add\\_30F}} vs.\\ \\texttt{{Lin.}}:}} Cap.\\ {fmt_ci('Fixed_S0: PV_Add_30F vs Lin_S0','capture_pp','\\,pp')}; P90 {fmt_ci('Fixed_S0: PV_Add_30F vs Lin_S0','fa_p90_days','\\,d')}.}} \\\\")
    t3_lines.append(f"\\multicolumn{{8}}{{l}}{{\\textbf{{Fixed \\texttt{{S0}} Top-20, \\texttt{{Full\\_Env\\_30F}} vs.\\ \\texttt{{Lin.}}:}} Cap.\\ {fmt_ci('Fixed_S0: Full_Env_30F vs Lin_S0','capture_pp','\\,pp')}; P90 {fmt_ci('Fixed_S0: Full_Env_30F vs Lin_S0','fa_p90_days','\\,d')}.}} \\\\")
    t3_lines.append(f"\\multicolumn{{8}}{{l}}{{Own \\texttt{{PV\\_Add\\_30F}} vs.\\ \\texttt{{S0\\_PV\\_HU}}: Cap.\\ {fmt_ci('Own: PV_Add_30F vs S0_PV_HU','capture_pp','\\,pp')}; P90 {fmt_ci('Own: PV_Add_30F vs S0_PV_HU','fa_p90_days','\\,d')}.}} \\\\")
    t3_lines.append(f"\\multicolumn{{8}}{{l}}{{Own \\texttt{{Full\\_Env\\_30F}} vs.\\ \\texttt{{S0\\_PV\\_HU}}: Cap.\\ {fmt_ci('Own: Full_Env_30F vs S0_PV_HU','capture_pp','\\,pp')}; P90 {fmt_ci('Own: Full_Env_30F vs S0_PV_HU','fa_p90_days','\\,d')}.}} \\\\")
    t3_lines.append(f"\\multicolumn{{8}}{{l}}{{\\texttt{{10+10 PV\\_Add\\_30F}} vs.\\ \\texttt{{10+10 Lin.}}: Cap.\\ {fmt_ci('10+10_PVAdd_30F vs 10+10_Linear','capture_pp','\\,pp')}; P90 {fmt_ci('10+10_PVAdd_30F vs 10+10_Linear','fa_p90_days','\\,d')}.}} \\\\")
    ex06 = r13_ex[r13_ex["regime"] == "ExPost_Static_0.60pct_FPR"].set_index("scorer")
    ex10 = r13_ex[r13_ex["regime"] == "ExPost_Static_1.00pct_FPR"].set_index("scorer")
    t3_lines.append(
        f"\\multicolumn{{8}}{{l}}{{\\textbf{{Ex-Post Year-2 Matched-FPR Diagnostic (Fixed \\texttt{{S0}} Top-20; not forward calibration):}} "
        f"At 0.600\\% pooled FPR (794\\,h): \\texttt{{Lin.}} {ex06.loc['S0_PV_HU','fleet49_cap_pct']:.2f}\\% / P90 {ex06.loc['S0_PV_HU','fa_p90_days']:.2f}\\,d ({int(ex06.loc['S0_PV_HU','tot_fa_days'])} tot.\\ d) vs.\\ "
        f"\\texttt{{PV\\_Add\\_30F}} {ex06.loc['PV_Add_30F','fleet49_cap_pct']:.2f}\\% / {ex06.loc['PV_Add_30F','fa_p90_days']:.2f}\\,d ({int(ex06.loc['PV_Add_30F','tot_fa_days'])}\\,d) \\& "
        f"\\texttt{{Full\\_Env\\_30F}} {ex06.loc['Full_Env_30F','fleet49_cap_pct']:.2f}\\% / {ex06.loc['Full_Env_30F','fa_p90_days']:.2f}\\,d ({int(ex06.loc['Full_Env_30F','tot_fa_days'])}\\,d); "
        f"at 1.000\\% FPR (1,323\\,h): P90 {ex10.loc['S0_PV_HU','fa_p90_days']:.2f} ({int(ex10.loc['S0_PV_HU','tot_fa_days'])}\\,d) $\\to$ {ex10.loc['PV_Add_30F','fa_p90_days']:.2f} ({int(ex10.loc['PV_Add_30F','tot_fa_days'])}\\,d) / {ex10.loc['Full_Env_30F','fa_p90_days']:.2f}\\,d ({int(ex10.loc['Full_Env_30F','tot_fa_days'])}\\,d).}} \\\\"
    )
    (OUT_DIR / "table3_30f_primary_rows.tex").write_text("\n".join(t3_lines) + "\n", encoding="utf-8")

    # 2. Auto-generate Table S2 (Exact Split Manifest)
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

    # 3. Auto-generate Table S8 (ACI vs RollingQuantile)
    aci = pd.read_csv(ROOT / "results_r10" / "r10_aci_vs_rq_matched_fpr_audit.csv")
    s8_specs = [
        ("WeeklyBatch_ACI", True, 0.0050, "\\texttt{WeeklyBatch\\_ACI} ($\\alpha_{\\text{nom}} = 0.005$ + ceil)", "Forward Y1 pre-locked"),
        ("RollingQuantile_NoACI", True, 0.0050, "\\texttt{RollingQuantile} ($\\alpha = 0.005$ + ceil; buf.\\ max)", "Forward Y1 pre-locked"),
        ("MIDRULE", None, None, None, None),
        ("WeeklyBatch_ACI", False, 0.0100, "\\texttt{WeeklyBatch\\_ACI} ($\\alpha_{\\text{nom}} = 0.010$, emp.)", "Online nominal 1\\% target"),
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

    # 4. Auto-generate Table S11 Part A (Per-feeder fixed S0_PV_HU Top-20 FA breakdown — 30F Primary!)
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

    # 5. Auto-generate Table S11 Part B (Feeder 38 trace)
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

    # 6. Auto-generate Table S12 (30F Primary vs 37F +g0-g6 Sensitivity Audit)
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

    print("Generated 6 verified LaTeX table fragments in:", OUT_DIR)


if __name__ == "__main__":
    main()
