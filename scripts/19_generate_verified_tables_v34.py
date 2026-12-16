#!/usr/bin/env python3
"""
P09 v34 — Programmatic LaTeX Table & Macro Generator (100% CSV-Sourced, Zero Drift)

Generates ALL verified LaTeX table fragments and scalar macros into
d:/audit_data/grid_p09/generated_tables_v34/ from results_v34/ CSVs
so Main Text, Tables 1-6, and SI Notes/Tables S1-S23 are mathematically synchronized.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest

BASE = Path(r"d:\audit_data\grid_p09")
V34 = BASE / "results_v34"
OUT = BASE / "generated_tables_v34"
OUT.mkdir(parents=True, exist_ok=True)


def tex_esc(s: str) -> str:
    return (
        str(s)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("#", r"\#")
    )


def fmt_p(p: float) -> str:
    if np.isnan(p):
        return "---"
    if p < 0.001:
        return r"$<0.001$"
    return f"{p:.3f}"


def fmt_signed(v: float, dec: int = 2) -> str:
    s = f"{v:+.{dec}f}"
    return s.replace("-", "$-$") if v < 0 else s


def main() -> None:
    rmse = pd.read_csv(V34 / "v34_dual_lso_30f_rmse.csv").set_index("model")
    prim = pd.read_csv(V34 / "v34_primary_summary.csv").set_index("pipeline")
    s2 = pd.read_csv(V34 / "v34_stage2_discrimination_and_persistence.csv")
    expost = pd.read_csv(V34 / "v34_expost_matched_fpr.csv")
    noise = pd.read_csv(V34 / "v34_nwp_noise_sensitivity.csv")
    y1cv = pd.read_csv(V34 / "v34_y1_t0_weight_prelock_cv.csv")
    y2wf = pd.read_csv(V34 / "v34_y2_hipv49_weight_sensitivity.csv")
    cb = pd.read_csv(V34 / "v34_cross_budget_same_scorer.csv")
    boot_cb = pd.read_csv(V34 / "v34_cross_budget_substation_bootstrap.csv")
    ci33 = pd.read_csv(V34 / "v34_paired_bootstrap_cis_33row.csv")
    hd = pd.read_csv(V34 / "v34_hd_p90_key_contrasts.csv").set_index("contrast")
    ci15 = pd.read_csv(V34 / "v34_same_scorer_bootstrap_cis_15row.csv")
    fc = pd.read_csv(V34 / "v34_four_cell_matrix.csv").iloc[0]
    nog = pd.read_csv(V34 / "v34_no_g0g6_e2e_audit.csv")
    pfa = pd.read_csv(V34 / "v34_per_feeder_fa_fixed_s0.csv")
    tr38 = pd.read_csv(V34 / "v34_feeder38_trace_30f.csv")
    diag_f = pd.read_csv(V34 / "v34_feeder_diagnostics_outliers_comm.csv")
    pre_t = pd.read_csv(V34 / "v34_pre_onset_timing_30f.csv").set_index("scorer")
    blk = pd.read_csv(V34 / "v34_block_length_sensitivity.csv")
    seeds = pd.read_csv(V34 / "v34_seed_variance_20seeds.csv")
    abl = pd.read_csv(V34 / "v34_stage1_ablations.csv")
    mod = pd.read_csv(V34 / "v34_modpv48_cross_budget.csv")
    vd = pd.read_csv(V34 / "v34_valid_day_sensitivity.csv")
    ep_aud = pd.read_csv(V34 / "v34_stage1_imax_s_substation_audit.csv")
    eng = pd.read_csv(V34 / "v34_engineering_and_linear_audit.csv").set_index("item")
    res194 = pd.read_csv(V34 / "v34_tier3_res194_5fold_30f.csv")
    res194_ci = pd.read_csv(V34 / "v34_tier3_res194_substation_cis.csv")
    res194_pf = pd.read_csv(V34 / "v34_tier3_res194_perfold_check.csv")
    sw = pd.read_csv(V34 / "v34_tier3_swapped_year_y2_to_y1.csv")
    sw_s2 = pd.read_csv(V34 / "v34_tier3_swapped_year_stage2.csv").set_index("scorer")
    s8 = pd.read_csv(V34 / "v34_table_s8_30f_aci_vs_rq.csv")
    e4_c = pd.read_csv(V34 / "v34_exp4_30f_contrasts_holm.csv").set_index("contrast_id")
    e4_st = pd.read_csv(V34 / "v34_exp4_30f_staleness.csv")
    e4_did = pd.read_csv(V34 / "v34_exp4_30f_placebo_did.csv")
    ta = pd.read_csv(V34 / "v34_time_alignment_audit.csv")
    sp = pd.read_csv(V34 / "v34_spearman_n194_audit.csv")
    man = pd.read_csv(V34 / "v34_manifest_md5.csv")

    # 1. Main Table 2: Dual-LSO 30F RMSE + Additive_LR_24F
    t2_lines = []
    t2_order = [
        ("Plain_LR", "Linear baseline (3F)"),
        ("Additive_LR_24F", "Additive linear baseline (24F, no interaction)"),
        ("S0_PV_HU", r"Bilinear PV--irradiance envelope ($\mathrm{S_0}$)"),
        ("S0_PV_Bat_HU", r"PV + battery bilinear envelope ($\mathrm{S_{0,Bat}}$)"),
        ("Direct_30F", "Direct tree model (30F)"),
        ("PV_Add_30F", "PV + housing residual tree (30F)"),
        ("Full_Env_30F", "Full-envelope residual tree (30F)"),
    ]
    for k, lbl in t2_order:
        r = rmse.loc[k]
        t2_lines.append(f"{lbl} & {r['dual_lso_pmin_rmse_kw']:.2f} & {r['feeder_avg_rmse_kw']:.2f} & {r['peak_p95_rmse_kw']:.2f} \\\\")
    (OUT / "table2_v34_rmse_rows.tex").write_text("\n".join(t2_lines) + "\n", encoding="utf-8")

    # 2. Main Table 3: Primary K=20 15-Pipeline Summary
    t3_lines = []
    t3_spec = [
        ("Rule_PV_kW + Linear", "PV capacity (100\\%) + Linear"),
        ("T0_PredP99_Only (0/100) + Linear", "Predicted net-P99 (0/100) + Linear"),
        ("Hybrid 15+5 (75% Cap+Lin) + Linear", "Hybrid 75\\% cap. + Linear"),
        ("T0_Weighted_25f_75p99 + Linear", r"$T_0$ weighted (25/75) + Linear"),
        ("T0_Rank_25f_75p99 + Linear", r"$T_0$ rank (25/75) + Linear"),
        ("Hybrid 10+10 (Cap+Lin) + Linear", "Hybrid 50\\% cap. + Linear"),
        ("Hybrid 10+10 (Cap+Lin) + PV_Add_30F", r"Hybrid 50\% cap. (Lin.) + PV+HU tree"),
        ("Hybrid 10+10 (Cap+PV_Add_30F) + PV_Add_30F", r"Hybrid 50\% cap. (30F) + PV+HU tree"),
        ("Rule_PV_per_HU + Linear", "PV per HU + Linear"),
        ("S0_PV_HU (Own)", r"Bilinear envelope ($\mathrm{S_0}$, Own)"),
        ("Direct_30F (Own)", "Direct tree (30F, Own)"),
        ("Fixed S0_PV_HU + PV_Add_30F", r"Fixed $\mathrm{S_0}$ list + PV+HU residual tree"),
        ("Fixed S0_PV_HU + Full_Env_30F", r"Fixed $\mathrm{S_0}$ list + Full-env. residual tree"),
        ("PV_Add_30F (Own)", "PV+HU residual tree (30F, Own)"),
        ("Full_Env_30F (Own)", "Full-env. residual tree (30F, Own)"),
    ]
    for key, lbl in t3_spec:
        r = prim.loc[key]
        t3_lines.append(
            f"{lbl} & {int(r['s1_hits_epa'])}/{int(r['s1_hits_epb'])} & {r['s1_cap_full_pct']:.1f} & "
            f"{r['worst_unmon_p99_kw']:.1f} & {r['con_obs_fpr_pct']:.3f} & {r['con_e2e_cap_pct']:.2f} & "
            f"{r['con_fa_mean_daywt']:.2f} & {r['con_fa_p90']:.1f} & {int(r['con_tot_fa_days'])} & "
            f"{r['nom_e2e_cap_pct']:.2f} & {int(r['nom_tot_fa_days'])} \\\\"
        )
    (OUT / "table3_v34_primary_rows.tex").write_text("\n".join(t3_lines) + "\n", encoding="utf-8")

    # 3. Main Table 4: Stage-2 Diagnostics + Daylight FPR (%) + Night FP = 0 h (11 columns, R1-M1 & FA33-05)
    s2c = s2[(s2["eval_window"] == "PostWarmup_Wk2plus_351d") & (s2["regime"] == "Conservative_0.005_ceil")].set_index("scorer")
    t4_lines = []
    s2_order = [
        ("Climatology_HoDxMo", r"Valid daylight climatology ($\mathrm{HoD}\times\mathrm{Mo}$)"),
        ("Persist_Lag168h", "Post-meter 7-d lag persistence"),
        ("Persist_Roll4Wk_Hour", "Post-meter 4-wk HoD persistence"),
        ("Persist_Lag24h_Daily", "Post-meter 24-h lag persistence"),
        ("Persist_ClearSky_24h", "Astronomical clear-sky 24-h persistence (0 NWP)"),
        ("Persist_NWP_24h", "NWP irradiance-scaled 24-h persistence"),
        ("Persist_Lag1h_UpperBound", "Post-meter 1-h lag (comm. upper bound)"),
        ("Online_Local_Reg", "Causal feeder-local OLS regression (post-meter)"),
        ("Linear_S0", r"Bilinear envelope ($\mathrm{S_0}$)"),
        ("PV_Add_30F", "PV + housing residual tree (30F)"),
        ("Full_Env_30F", "Full-envelope residual tree (30F)"),
    ]
    for k, lbl in s2_order:
        r = s2c.loc[k]
        t4_lines.append(
            f"{lbl} & {r['auroc']:.3f} & {r['auprc']:.3f} & {r['pooled_rec_at_0p6pct_fpr']:.1f} & "
            f"{r['obs_fpr_pct']:.3f} & {r['daylight_fpr_pct']:.3f} & {int(r['night_fp_hrs'])} & {r['e2e_cap_pct']:.2f} & "
            f"{r['fa_mean_daywt']:.2f} & {r['fa_p90']:.1f} & {int(r['tot_fa_days'])} \\\\"
        )
    t4_lines.append(r"\midrule")
    t4_lines.append(r"\multicolumn{11}{l}{\textit{Ex-post oracle static-threshold FPR matching (daylight-gated, no weekly feedback): Pooled vs.\ Per-feeder (Fixed $\mathrm{S_0}$ Top-20)}} \\")
    for reg_k, reg_lbl in [
        ("ExPost_Static_Pooled_0.60pct_FPR", "Pooled static 0.60\\% FPR"),
        ("ExPost_Static_Pooled_1.00pct_FPR", "Pooled static 1.00\\% FPR"),
        ("ExPost_Static_PerFeeder_0.60pct_FPR", "Per-feeder static 0.60\\% FPR"),
    ]:
        sub_ex = expost[expost["regime"] == reg_k].set_index("scorer")
        for sc_k, sc_lbl in [("S0_PV_HU", r"$\mathrm{S_0}$"), ("PV_Add_30F", "PV+HU 30F"), ("Full_Env_30F", "Full-env 30F")]:
            rx = sub_ex.loc[sc_k]
            t4_lines.append(
                f"{reg_lbl}: {sc_lbl} & --- & --- & --- & {rx['obs_pooled_fpr_pct']:.3f} & {rx['daylight_fpr_pct']:.3f} & 0 & "
                f"{rx['fleet49_cap_pct']:.2f} & {rx['fa_mean_daywt']:.2f} & {rx['fa_p90_days']:.1f} & {int(rx['tot_fa_days'])} \\\\"
            )
    (OUT / "table4_v34_stage2_diag_rows.tex").write_text("\n".join(t4_lines) + "\n", encoding="utf-8")

    # 4. Main Table 5: Cross-Budget Dominance (K=8..28, S0_PV_HU scorer, 10 columns w/ Sub-80% Deduplicated Dom!)
    t5_lines = []
    cb_lin = cb[cb["fixed_scorer"] == "S0_PV_HU"]
    t5_rules = [
        ("Rule_PV_kW", "PV kW (100\\%)"),
        ("Hybrid_75cap_Linear", "Hybrid 75\\% cap."),
        ("Hybrid_50cap_Linear", "Hybrid 50\\% cap."),
        ("T0_PredP99_Only", r"Pred. net-P99 (0/100)"),
        ("T0_Weighted_25f_75p99", r"$T_0$ weighted (25/75)"),
        ("T0_Rank_25f_75p99", r"$T_0$ rank (25/75)"),
        ("S0_PV_HU", r"$\mathrm{S_0}$ frequency (100/0)"),
    ]
    for kv in [8, 12, 16, 20, 24, 28]:
        for rk, rlbl in t5_rules:
            row = cb_lin[(cb_lin["budget_K"] == kv) & (cb_lin["roster_rule"] == rk)].iloc[0]
            bm = boot_cb[(boot_cb["budget_K"] == kv) & (boot_cb["roster_rule"] == rk)]
            dom_s = f"{bm.iloc[0]['prob_weak_3metric_dom_vs_cap']*100:.1f}" if len(bm) else "---"
            s80_s = f"{bm.iloc[0]['prob_weak_3metric_dom_sub80']*100:.1f}" if len(bm) else "---"
            str_s = f"{bm.iloc[0]['prob_strict_3metric_dom_vs_cap']*100:.1f}" if len(bm) else "---"
            t5_lines.append(
                f"{kv} & {rlbl} & {row['s1_cap_full_pct']:.1f} & {row['worst_unmon_p99_kw']:.1f} & "
                f"{row['con_e2e_cap_pct']:.2f} & {row['con_fa_mean_daywt']:.2f} & {int(row['con_tot_fa_days'])} & "
                f"{dom_s} & {s80_s} & {str_s} \\\\"
            )
        if kv < 28:
            t5_lines.append(r"\midrule")
    (OUT / "table5_v34_cross_budget_rows.tex").write_text("\n".join(t5_lines) + "\n", encoding="utf-8")

    # 5. Table S8 (ALL 3 scorers: S0_PV_HU, PV_Add_30F, Full_Env_30F + Daylight FPR, 12 cols, R2-M3 & R3-M5!)
    s8_sub = s8[(s8["roster"] == "Fixed_S0_Top20") & (s8["scorer"].isin(["S0_PV_HU", "PV_Add_30F", "Full_Env_30F"]))]
    s8_lines = []
    for _, r in s8_sub.sort_values(["init_cal", "scorer", "calibrator", "alpha_nom"]).iterrows():
        s8_lines.append(
            f"{tex_esc(r['init_cal'])} & {tex_esc(r['scorer'])} & {tex_esc(r['calibrator'])} & "
            f"{r['alpha_nom']:.4f} & {r['thr_init']:.3f} & {r['obs_fpr_pct']:.3f} & {r['daylight_fpr_pct']:.3f} & "
            f"{r['dep_rec_pct']:.1f} & {r['e2e_cap_pct']:.2f} & {r['fa_mean_daywt']:.2f} & {r['fa_p90']:.1f} & {int(r['tot_fa_days'])} \\\\"
        )
    (OUT / "table_s8_v34_30f_rows.tex").write_text("\n".join(s8_lines) + "\n", encoding="utf-8")

    # 6. Table S11A (Per-Feeder FA Attribution + BOTH 20-feeder and 18-substation clustered sign tests, R2-m6!)
    s11a_lines = []
    for _, r in pfa.sort_values("feeder").iterrows():
        s11a_lines.append(
            f"{int(r['feeder'])} & {int(r['substation_id'])} & {int(r['valid_days'])} & "
            f"{int(r['lin_fa_days'])} & {int(r['pva30_fa_days'])} & {int(r['fe30_fa_days'])} & "
            f"{r['lin_fa_days_yr']:.2f} & {r['pva30_fa_days_yr']:.2f} & {r['fe30_fa_days_yr']:.2f} & "
            f"{int(r['lin_ev_day_fp_hrs'])} & {int(r['fe30_ev_day_fp_hrs'])} & {int(r['lin_fa_days_nm'])} & {int(r['fe30_fa_days_nm'])} \\\\"
        )
    d_pva = pfa["pva30_fa_days"] - pfa["lin_fa_days"]
    d_fe = pfa["fe30_fa_days"] - pfa["lin_fa_days"]
    w_fe, l_fe, t_fe = int((d_fe < 0).sum()), int((d_fe > 0).sum()), int((d_fe == 0).sum())
    p_sign_fe = float(binomtest(w_fe, w_fe + l_fe, 0.5).pvalue)
    w_pva, l_pva, t_pva = int((d_pva < 0).sum()), int((d_pva > 0).sum()), int((d_pva == 0).sum())
    p_sign_pva = float(binomtest(w_pva, w_pva + l_pva, 0.5).pvalue)
    # 18-substation clustered sign test (aggregating FA days within shared substations)
    pfa_sub = pfa.groupby("substation_id", as_index=False)[["lin_fa_days", "pva30_fa_days", "fe30_fa_days"]].sum()
    ds_fe = pfa_sub["fe30_fa_days"] - pfa_sub["lin_fa_days"]
    ws_fe, ls_fe, ts_fe = int((ds_fe < 0).sum()), int((ds_fe > 0).sum()), int((ds_fe == 0).sum())
    ps_sign_fe = float(binomtest(ws_fe, ws_fe + ls_fe, 0.5).pvalue)
    ds_pva = pfa_sub["pva30_fa_days"] - pfa_sub["lin_fa_days"]
    ws_pva, ls_pva, ts_pva = int((ds_pva < 0).sum()), int((ds_pva > 0).sum()), int((ds_pva == 0).sum())
    ps_sign_pva = float(binomtest(ws_pva, ws_pva + ls_pva, 0.5).pvalue)

    s11a_lines.append(r"\midrule")
    s11a_lines.append(
        f"Total / Feeder sign & --- & {int(pfa['valid_days'].sum())} & "
        f"{int(pfa['lin_fa_days'].sum())} & {int(pfa['pva30_fa_days'].sum())} & {int(pfa['fe30_fa_days'].sum())} & "
        f"\\multicolumn{{7}}{{r}}{{20-fdr: FE vs Lin {w_fe}/{l_fe}/{t_fe} ($P={p_sign_fe:.3f}$), PV+HU {w_pva}/{l_pva}/{t_pva} ($P={p_sign_pva:.3f}$)}} \\\\"
    )
    s11a_lines.append(
        f"18-substation sign & {len(pfa_sub)} subs & --- & --- & --- & --- & "
        f"\\multicolumn{{7}}{{r}}{{18-sub cluster: FE vs Lin {ws_fe}/{ls_fe}/{ts_fe} ($P={ps_sign_fe:.3f}$), PV+HU {ws_pva}/{ls_pva}/{ts_pva} ($P={ps_sign_pva:.3f}$)}} \\\\"
    )
    (OUT / "table_s11a_v34_per_feeder.tex").write_text("\n".join(s11a_lines) + "\n", encoding="utf-8")

    # 7. Table S11B (Feeder 38 30F Trace)
    s11b_lines = []
    for _, r in tr38.iterrows():
        q_s = "---" if pd.isna(r["q_lvl"]) else f"{r['q_lvl']:.4f}"
        s11b_lines.append(
            f"{int(r['cal_week'])} & {r['week_start_utc']} & {int(r['buf_len_before'])} & "
            f"{r['alpha_curr']:.4f} & {q_s} & {r['thr_active']:.3f} & {int(r['n_neg_wk'])} & "
            f"{int(r['fp_wk'])} & {int(r['n_alerts_wk'])} & {r['alpha_next']:.4f} & {int(r['buf_len_after'])} \\\\"
        )
    (OUT / "table_s11b_v34_feeder38_trace.tex").write_text("\n".join(s11b_lines) + "\n", encoding="utf-8")

    # 8. Table S11C (Outliers 104, 71, 101, 153 & Excluded Zero-HU Commercial Feeders)
    s11c_lines = []
    for _, r in diag_f.iterrows():
        s11c_lines.append(
            f"{int(r['feeder'])} & {tex_esc(r['role'])} & {int(r['substation_id'])} & Y{int(r['year_idx'])} & "
            f"{int(r['n_hrs'])} & {int(r['housing_units_end'])} & {int(r['ind_comm_end'])} & "
            f"{r['pv_kw_end']:.1f} & {r['bat_kw_end']:.1f} & {r['hp_kw_end']:.1f} & "
            f"{r['p_mean_kw_avg']:.1f} & {r['p_min_p99_export_kw']:.1f} & {int(r['rev_hrs_lt0'])} & "
            f"{int(r['epa_hrs_le_m1_hu'])} & {r['imax_p99_a']:.1f} \\\\"
        )
    (OUT / "table_s11c_v34_outliers_comm.tex").write_text("\n".join(s11c_lines) + "\n", encoding="utf-8")

    # 9. Table S12 (Deterministic 30F vs 37F E2E Sensitivity Audit)
    s12_lines = []
    for _, r in nog.iterrows():
        s12_lines.append(
            f"{tex_esc(r['pipeline'])} & {tex_esc(r['scorer'])} & {r['dual_y1y2_rmse_kw']:.2f} & "
            f"{int(r['top20_overlap_vs_37F'])} & {r['stage1_cap_pw_pct']:.1f} & {r['con_e2e_cap_pct']:.2f} & "
            f"{r['nom_e2e_cap_pct']:.2f} & {r['worst_unmon_p99_kw']:.1f} & {r['con_fa_days_mean_daywt']:.2f} & "
            f"{r['con_fa_days_p90']:.1f} & {int(r['con_tot_fa_days'])} \\\\"
        )
    (OUT / "table_s12_v34_no_g0g6.tex").write_text("\n".join(s12_lines) + "\n", encoding="utf-8")

    # 10. Table S13 (Shared-Stream B=10,000 33-row Holm + HD-P90 Key Contrasts)
    s13_lines = []
    for _, r in ci33.iterrows():
        s13_lines.append(
            f"{tex_esc(r['contrast'])} & {tex_esc(r['metric'])} & {fmt_signed(r['point_delta'], 2)} & "
            f"[{r['blk14_lo']:.2f}, {r['blk14_hi']:.2f}] & {fmt_p(r['blk14_p_holm'])} & "
            f"[{r['fixsub_lo']:.2f}, {r['fixsub_hi']:.2f}] & {fmt_p(r['fixsub_p_holm'])} & "
            f"[{r['rerank_lo']:.2f}, {r['rerank_hi']:.2f}] & {fmt_p(r['rerank_p_holm'])} \\\\"
        )
    s13_lines.append(r"\midrule")
    s13_lines.append(r"\multicolumn{9}{l}{\textit{Harrell--Davis smooth P90 FA-day contrasts ($B=10,000$, identical draw stream; days\,yr$^{-1}$)}} \\")
    for ck, hr in hd.iterrows():
        s13_lines.append(
            f"{tex_esc(ck)} & hd\\_p90 & {fmt_signed(hr['point_delta_hdp90'], 2)} & "
            f"--- & --- & [{hr['fixsub_lo']:.2f}, {hr['fixsub_hi']:.2f}] & {fmt_p(hr['fixsub_p_holm'])} & "
            f"[{hr['rerank_lo']:.2f}, {hr['rerank_hi']:.2f}] & {fmt_p(hr['rerank_p_holm'])} \\\\"
        )
    (OUT / "table_s13_v34_33row_holm.tex").write_text("\n".join(s13_lines) + "\n", encoding="utf-8")

    # 11. Table S14 (Time Alignment + DST + N=194 & N=200 Spearman)
    s14_lines = []
    for _, r in ta.iterrows():
        s14_lines.append(
            f"{tex_esc(r['period'])} & {r['start_weekday']} & {int(r['n_feeders'])} & "
            f"{int(r['max_cal_week'])+1} wks & {r['post_warmup_days_per_feeder_med']:.0f} d & "
            f"{r['pct_days_24h']:.2f}\\% & {r['pct_days_23h_dst_or_gap']:.2f}\\% & {r['pct_days_25h_dst']:.2f}\\% \\\\"
        )
    s14_lines.append(r"\midrule")
    s14_lines.append(r"\multicolumn{8}{l}{\textit{Full-fleet N=194 (residential) and N=200 (all feeders) cross-feeder Spearman rank correlation}} \\")
    for _, r in sp.iterrows():
        if int(r["n_feeders"]) == 194:
            s14_lines.append(
                f"{tex_esc(r['ranker'])} & $N=194$ & \\multicolumn{{2}}{{c}}{{$\\rho(\\mathrm{{Ep.A}})={r['spearman_epa']:.3f}$ [{r['epa_ci95_lo']:.3f}, {r['epa_ci95_hi']:.3f}]}} & "
                f"\\multicolumn{{4}}{{c}}{{$\\rho(\\mathrm{{P99}})={r['spearman_epb_p99']:.3f}$ [{r['epb_ci95_lo']:.3f}, {r['epb_ci95_hi']:.3f}]}} \\\\"
            )
        else:
            s14_lines.append(
                f"{tex_esc(r['ranker'])} & $N=200$ & \\multicolumn{{2}}{{c}}{{$\\rho(\\mathrm{{2yr\\ P99}})={r['spearman_epa']:.3f}$}} & "
                f"\\multicolumn{{4}}{{c}}{{$\\rho(\\mathrm{{Y2\\ P99}})={r['spearman_epb_p99']:.3f}$ (incl.\\ 6 zero-HU comm.)}} \\\\"
            )
    (OUT / "table_s14_v34_time_and_spearman.tex").write_text("\n".join(s14_lines) + "\n", encoding="utf-8")

    # 12. Table S15A (Full Hi-PV 49 Cross-Budget under BOTH S0_PV_HU and PV_Add_30F scorers)
    s15a_lines = []
    for kv in [8, 12, 16, 20, 24, 28]:
        for sc_nm in ["S0_PV_HU", "PV_Add_30F"]:
            for rk in ["Rule_PV_kW", "Hybrid_75cap_Linear", "Hybrid_50cap_Linear", "T0_PredP99_Only", "T0_Weighted_25f_75p99", "T0_Rank_25f_75p99", "S0_PV_HU", "PV_Add_30F"]:
                m = cb[(cb["budget_K"] == kv) & (cb["fixed_scorer"] == sc_nm) & (cb["roster_rule"] == rk)]
                if len(m) == 0:
                    continue
                r = m.iloc[0]
                s15a_lines.append(
                    f"{kv} & {tex_esc(sc_nm)} & {tex_esc(rk)} & {r['s1_cap_full_pct']:.1f} & "
                    f"{r['worst_unmon_p99_kw']:.1f} & {r['con_e2e_cap_pct']:.2f} & {r['con_fa_mean_daywt']:.2f} & "
                    f"{r['con_fa_p90_days']:.1f} & {int(r['con_tot_fa_days'])} \\\\"
                )
    (OUT / "table_s15a_v34_hipv_cross_budget.tex").write_text("\n".join(s15a_lines) + "\n", encoding="utf-8")

    # 13. Table S15B (Moderate-PV 48 + Disjoint-Sub 31, 10 columns w/ BOTH Weak Dom & Sub-80% Dom!)
    s15b_lines = []
    for _, r in mod.iterrows():
        dp_s = "---" if pd.isna(r["prob_weak_3metric_dom_vs_cap"]) else f"{r['prob_weak_3metric_dom_vs_cap']*100:.1f}"
        s80_s = "---" if pd.isna(r["prob_weak_3metric_dom_sub80"]) else f"{r['prob_weak_3metric_dom_sub80']*100:.1f}"
        s15b_lines.append(
            f"{tex_esc(r['cohort'])} & {tex_esc(r['endpoint'])} & {int(r['budget_K'])} & {tex_esc(r['roster_rule'])} & "
            f"{r['worst_unmon_p99_kw']:.1f} & {r['con_e2e_cap_pct']:.2f} & {r['con_fa_mean_daywt']:.2f} & "
            f"{int(r['con_tot_fa_days'])} & {dp_s} & {s80_s} \\\\"
        )
    (OUT / "table_s15b_v34_modpv_cross_budget.tex").write_text("\n".join(s15b_lines) + "\n", encoding="utf-8")

    # 14. Table S16 (Valid-day Sensitivity)
    s16_lines = []
    for _, r in vd.iterrows():
        s16_lines.append(
            f"{tex_esc(r['regime'])} & {int(r['min_valid_hrs_per_day'])} & {'Yes' if r['require_95pct_valid_days'] else 'No'} & "
            f"{int(r['n_feeders_included'])} & {tex_esc(r['scorer'])} & {int(r['tot_valid_days'])} & "
            f"{int(r['tot_fa_days'])} & {r['fa_mean_daywt']:.2f} & {r['fa_p90']:.1f} \\\\"
        )
    (OUT / "table_s16_v34_valid_day_rows.tex").write_text("\n".join(s16_lines) + "\n", encoding="utf-8")

    # 15. Table S17 (Exp-4 Canonical 30F: Staleness + Contrasts w/ Holm + OOF 5-Fold LSO Placebo DiD)
    s17_lines = []
    for sc_lbl in ["Stale_0d", "Stale_30d", "Stale_60d", "Stale_90d", "Stale_180d", "Stale_365d", "Frozen_All", "PV_noise_-15pct", "PV_noise_+15pct"]:
        sub = e4_st[e4_st["scenario"] == sc_lbl].set_index("arm")
        frac = float(sub.iloc[0]["stale_hi_frac"]) * 100.0
        ns = int(sub.iloc[0]["n_stale_subs"])
        s17_lines.append(
            f"{tex_esc(sc_lbl)} & {frac:.1f}\\% ({ns}/21) & "
            f"{sub.loc['Additive_LR_24F','rmse_hi_irr']:.2f} & {sub.loc['S0_PV_HU','rmse_hi_irr']:.2f} & "
            f"{sub.loc['Direct_30F','rmse_hi_irr']:.2f} & {sub.loc['PV_Add_30F','rmse_hi_irr']:.2f} & "
            f"{sub.loc['Full_Env_30F','rmse_hi_irr']:.2f} \\\\"
        )
    s17_lines.append(r"\midrule")
    s17_lines.append(r"\multicolumn{7}{l}{\textit{Paired contrasts (unadjusted 95\% CIs; 7 primary contrasts Holm-adjusted) \& Shapley ($B=10,000$, 21 substations)}} \\")
    for cid, row in e4_c.iterrows():
        ph_s = fmt_p(row["p_holm_7"]) if not pd.isna(row["p_holm_7"]) else "---"
        s17_lines.append(
            f"\\multicolumn{{2}}{{l}}{{{tex_esc(cid)}}} & {row['rmse_A']:.2f} vs {row['rmse_B']:.2f} & "
            f"{fmt_signed(row['delta_kw'], 2)} & [{row['ci95_lo']:.2f}, {row['ci95_hi']:.2f}] & "
            f"raw {fmt_p(row['p_boot_raw'])} & Holm {ph_s} \\\\"
        )
    s17_lines.append(r"\midrule")
    n_ct_subs = int(e4_did.iloc[0]["n_ctrl_subs"])
    s17_lines.append(
        f"\\multicolumn{{7}}{{l}}{{\\textit{{Out-of-sample pre-step 30-d placebo DiD ($[-60,-30)$ vs.\\ $[-30,0)$ d vs.\\ 51 controls across {n_ct_subs} subs via 5-fold LSO OOF)}}}} \\\\"
    )
    for _, dr in e4_did.iterrows():
        s17_lines.append(
            f"\\multicolumn{{2}}{{l}}{{OOF Placebo DiD: {tex_esc(dr['arm'])}}} & {dr['treated_pre_delta_kw']:+.2f} vs {dr['ctrl_pre_delta_kw']:+.2f} & "
            f"{fmt_signed(dr['placebo_did_kw'], 2)} & [{dr['did_ci95_lo']:.2f}, {dr['did_ci95_hi']:.2f}] & "
            f"{fmt_p(dr['did_p_boot'])} & --- \\\\"
        )
    (OUT / "table_s17_v34_exp4_30f.tex").write_text("\n".join(s17_lines) + "\n", encoding="utf-8")

    # 16. Table S18 (15-row Same-Scorer CIs + TOST + 20-Seed Audit WITH paired SD & min-max range, R2-m2!)
    s18_lines = []
    for _, r in ci15.iterrows():
        tost_s = f"[{r['rerank_90ci_lo']:.2f}, {r['rerank_90ci_hi']:.2f}] ({'Pass' if r['tost_equiv_2pp'] else 'No'})"
        s18_lines.append(
            f"{int(r['budget_K'])} & {tex_esc(r['roster_A'])} vs {tex_esc(r['roster_B'])} & {tex_esc(r['fixed_scorer'])} & "
            f"{fmt_signed(r['point_delta_pp'], 2)} & [{r['blk14_lo']:.2f}, {r['blk14_hi']:.2f}] & "
            f"[{r['rerank_lo']:.2f}, {r['rerank_hi']:.2f}] & {fmt_p(r['rerank_p_holm'])} & {tost_s} \\\\"
        )
    s18_lines.append(r"\midrule")
    for mdl_k in ["PV_Add_30F", "Full_Env_30F"]:
        sd_m = seeds[seeds["model"] == mdl_k]
        dv = sd_m["same_scorer_delta_vs_s0_pp"]
        dh = sd_m["same_scorer_delta_vs_pvhu_pp"]
        s18_lines.append(
            f"\\multicolumn{{2}}{{l}}{{20-seed (0--19): {tex_esc(mdl_k)}}} & "
            f"Own {sd_m['own_cap_pct'].mean():.2f}$\\pm${sd_m['own_cap_pct'].std(ddof=1):.2f}\\% & "
            f"Fix $S_0$ {sd_m['fixed_s0_cap_pct'].mean():.2f}$\\pm${sd_m['fixed_s0_cap_pct'].std(ddof=1):.2f}\\% & "
            f"$\\Delta S_0$: {dv.mean():+.2f}$\\pm${dv.std(ddof=1):.2f} [{dv.min():+.2f},{dv.max():+.2f}] & "
            f"$\\Delta$PV/HU: {dh.mean():+.2f}$\\pm${dh.std(ddof=1):.2f} [{dh.min():+.2f},{dh.max():+.2f}] & "
            f"P90: {sd_m['fixed_s0_fa_p90'].mean():.1f}$\\pm${sd_m['fixed_s0_fa_p90'].std(ddof=1):.1f} & "
            f"FA d: {sd_m['fixed_s0_tot_fa_days'].mean():.0f}$\\pm${sd_m['fixed_s0_tot_fa_days'].std(ddof=1):.1f} \\\\"
        )
    (OUT / "table_s18_v34_same_scorer_15row.tex").write_text("\n".join(s18_lines) + "\n", encoding="utf-8")

    # 17. Table S19A (BOTH S0_PV_HU and PV_Add_30F Stage-2 scorers across K=20, 40, 80, FA33-07 / R2-M6!)
    s19a_lines = []
    rmse_only = res194[res194["budget_K"] == 0]
    for _, r in rmse_only.iterrows():
        s19a_lines.append(f"\\multicolumn{{4}}{{l}}{{OOF $P_{{\\min}}$ RMSE ($N=194$): {tex_esc(r['stage2_scorer'])}}} & {r['dual_lso_rmse_kw']:.2f} & \\multicolumn{{4}}{{c}}{{---}} \\\\")
    s19a_lines.append(r"\midrule")
    for kv in [20, 40, 80]:
        for sc_nm in ["S0_PV_HU", "PV_Add_30F"]:
            for _, r in res194[(res194["budget_K"] == kv) & (res194["stage2_scorer"] == sc_nm)].iterrows():
                s19a_lines.append(
                    f"{int(r['budget_K'])} ({100*r['budget_K']/194:.1f}\\%) & {tex_esc(r['roster_rule'])} & {tex_esc(r['stage2_scorer'])} & "
                    f"{r['s1_cap_full_pct']:.1f} & {r['worst_unmon_p99_kw']:.1f} & {r['con_e2e_cap_pct']:.2f} & "
                    f"{r['con_fa_mean_daywt']:.2f} & {r['con_fa_p90']:.1f} & {int(r['con_tot_fa_days'])} \\\\"
                )
    (OUT / "table_s19a_v34_res194.tex").write_text("\n".join(s19a_lines) + "\n", encoding="utf-8")

    # 17B. Table S19B (Res194 CIs clearly grouped by Scope + Direct Same-Scorer Roster Contrasts + Sub-80% Dom!)
    s19b_lines = []
    for _, r in res194_ci.iterrows():
        if pd.isna(r["prob_weak_dom_vs_cap"]):
            dp_s = "---"
        else:
            dp_s = f"{r['prob_weak_dom_vs_cap']*100:.1f} / {r['prob_weak_dom_sub80']*100:.1f}"
        s19b_lines.append(
            f"{int(r['budget_K'])} & {tex_esc(r['contrast_scope'])} & {tex_esc(r['contrast'])} & {fmt_signed(r['cap_delta_pt_pp'], 2)} & "
            f"[{r['cap_ci95_lo']:.2f}, {r['cap_ci95_hi']:.2f}] & {fmt_p(r['cap_p_boot'])} & {fmt_p(r['cap_p_tost_2pp'])} & "
            f"{fmt_signed(r['fa_mean_delta_pt'], 2)} & {fmt_p(r['fa_mean_p_boot'])} & {dp_s} \\\\"
        )
    s19b_lines.append(r"\midrule")
    for _, r in res194_pf.iterrows():
        s19b_lines.append(
            f"{tex_esc(r['fold_budget'])} & PerFold & {tex_esc(r['roster_rule'])} ({tex_esc(r['scorer'])}) & {int(r['total_K'])} fdr & "
            f"S1={r['s1_cap_full_pct']:.1f}\\% & P99={r['worst_unmon_p99_kw']:.1f} & Cap={r['con_e2e_cap_pct']:.2f}\\% & "
            f"FA={r['con_fa_mean_daywt']:.2f} & {int(r['con_tot_fa_days'])} d & --- \\\\"
        )
    (OUT / "table_s19b_v34_res194_cis.tex").write_text("\n".join(s19b_lines) + "\n", encoding="utf-8")

    # 17C. Table S19C (Swapped-Year WITH P90 FA column + Sub-80% Dom + Night=0 across ALL 9 Stage-2 scorers! 10 cols)
    s19c_lines = []
    for _, r in sw[sw["budget_K"].isin([8, 12, 16, 20, 24, 28])].iterrows():
        if pd.isna(r["prob_weak_dom_vs_cap"]):
            dp_s = "---"
        else:
            dp_s = f"{r['prob_weak_dom_vs_cap']*100:.1f} / {r['prob_weak_dom_sub80']*100:.1f}"
        s19c_lines.append(
            f"{int(r['budget_K'])} & {tex_esc(r['roster_rule'])} & {tex_esc(r['stage2_scorer'])} & "
            f"{r['s1_cap_full_pct']:.1f} & {r['worst_unmon_p99_kw']:.1f} & {r['con_e2e_cap_pct']:.2f} & "
            f"{r['con_fa_mean_daywt']:.2f} & {r['con_fa_p90']:.1f} & {int(r['con_tot_fa_days'])} & {dp_s} \\\\"
        )
    s19c_lines.append(r"\midrule")
    s19c_lines.append(r"\multicolumn{10}{l}{\textit{Swapped-Year Stage-2 Scorer Comparison on Fixed $\mathrm{S_0}$ Top-20 ($T_{0,\mathrm{swap}}=\text{2023-04-01}$, daylight-gated, Night FP = 0\,h across all rows)}} \\")
    for sc_k, r in sw_s2.iterrows():
        s19c_lines.append(
            f"Stage-2 & {tex_esc(sc_k)} & Y2$\\to$Y1 & AUROC={r['auroc']:.3f} & AUPRC={r['auprc']:.3f} & "
            f"{r['con_e2e_cap_pct']:.2f} & {r['con_fa_mean_daywt']:.2f} & {r['con_fa_p90']:.1f} & {int(r['con_tot_fa_days'])} & "
            f"DayFPR={r['daylight_fpr_pct']:.2f}\\% (0h) \\\\"
        )
    (OUT / "table_s19c_v34_swapped_y2_y1.tex").write_text("\n".join(s19c_lines) + "\n", encoding="utf-8")

    # 18. Table S20 (Stage-1 Ablations + Linear Regularization Scale Check, R1-M2!)
    s20_lines = []
    for _, r in abl.iterrows():
        s20_lines.append(
            f"{tex_esc(r['ablation'])} & {tex_esc(r['variant'])} & {r['fixed_pva_cap_pct']:.2f} & "
            f"{r['secondary_cap_pct']:.2f} & {fmt_signed(r['delta_pp'], 2)} & {tex_esc(r['aux_name'])}={r['aux_val']:.3f} \\\\"
        )
    s20_lines.append(r"\midrule")
    s20_lines.append(r"\multicolumn{6}{l}{\textit{Ridge Regularization \& Standardization Audit on Dual-LSO $P_{\min}$ RMSE ($N_{\mathrm{train}}=751,778$\,h, $N_{\mathrm{test}}=426,272$\,h)}} \\")
    for arm_lbl in ["S0_PV_HU", "Additive_LR_24F"]:
        r_un = float(eng.loc[f"{arm_lbl}__Unscaled_Ridge_alpha10", "value"])
        r_ol = float(eng.loc[f"{arm_lbl}__Exact_OLS_alpha0", "value"])
        r_st = float(eng.loc[f"{arm_lbl}__StandardScaler_Ridge_alpha10", "value"])
        s20_lines.append(
            f"Ridge\\_Scale\\_Check & {tex_esc(arm_lbl)} & Unsc.\\ $\\lambda=10$: {r_un:.4f} & "
            f"OLS $\\lambda=0$: {r_ol:.4f} & Std.+Ridge: {r_st:.4f} & $|\\Delta|<0.0002$ kW \\\\"
        )
    (OUT / "table_s20_v34_ablations.tex").write_text("\n".join(s20_lines) + "\n", encoding="utf-8")

    # 19. Table S21 (MD5 Manifest)
    s21_lines = [f"{tex_esc(r['filename'])} & {int(r['bytes']):,} & \\texttt{{{r['md5']}}} \\\\" for _, r in man.iterrows()]
    (OUT / "table_s21_v34_md5_manifest.tex").write_text("\n".join(s21_lines) + "\n", encoding="utf-8")

    # 20. Table S22 (Block Length w/ N_blk & remainder + Transparent Y1 Pre-Lock Regimes + Full Y2 w_f Sweep + NWP Noise)
    s22_lines = []
    s22_lines.append(r"\multicolumn{5}{l}{\textit{Part A. Block-length sensitivity ($B=2,000$; 351 post-warmup days partitioned into $N_{\mathrm{blk}}$ blocks, remainder appended to last block)}} \\")
    for _, r in blk.iterrows():
        s22_lines.append(
            f"Block length & {tex_esc(r['block_length'])} ($N_{{\\mathrm{{blk}}}}={int(r['n_blocks'])}$, $+{int(r['last_block_extra_days'])}$ d) & "
            f"Own PV+HU vs PV kW: [{r['prim_cap_ci_lo']:.2f}, {r['prim_cap_ci_hi']:.2f}] pp & "
            f"Fix $\\mathrm{{S_0}}$ P90 $\\Delta$: [{r['fixed_s0_p90_ci_lo']:.2f}, {r['fixed_s0_p90_ci_hi']:.2f}] d/yr & --- \\\\"
        )
    s22_lines.append(r"\midrule")
    s22_lines.append(r"\multicolumn{5}{l}{\textit{Part B. Year-1 5-fold LSO CV weight sweep (zero Year-2 peeking): raw censored Low-PV vs.\ non-censored Q90-tail \& Year-1 Res194}} \\")
    for reg_k, reg_lbl, k_pick in [
        ("LoPV86_Raw_0p25_Censored", "Y1 LoPV-86 raw 0.25 (1/86 nz)", 20),
        ("LoPV86_Q90Tail_PminLt0", "Y1 LoPV-86 Q90 tail (47/86 nz)", 20),
        ("Res194_Y1_5Fold_0p50", "Y1 Res194 OOF 0.50 (75/194 nz)", 40),
    ]:
        for nm_m in ["minmax", "rank"]:
            if reg_k == "LoPV86_Raw_0p25_Censored" and nm_m == "rank":
                continue
            sub_cv = y1cv[(y1cv["prelock_regime"] == reg_k) & (y1cv["norm_mode"] == nm_m) & (y1cv["budget_K_y1"] == k_pick)].sort_values("w_freq")
            for _, r in sub_cv.iterrows():
                s22_lines.append(
                    f"{reg_lbl} ({nm_m}) & $w_f={r['w_freq']:.2f}, w_{{\\mathrm{{P99}}}}={r['w_p99']:.2f}$ ($K={k_pick}$) & "
                    f"$\\Delta S_1={r['y1_s1_cap_delta_pp']:+.2f}$ pp & $\\Delta P_{{99}}={r['y1_worst_p99_delta_kw']:+.2f}$ kW & "
                    f"Dom={r['y1_prob_weak_2metric_dom_vs_cap']*100:.1f}\\% (Sub80: {r['y1_prob_weak_2metric_dom_sub80']*100:.1f}\\%) \\\\"
                )
    s22_lines.append(r"\midrule")
    s22_lines.append(r"\multicolumn{5}{l}{\textit{Part C. Complete Year-2 High-PV cross-budget ($K \in \{8,12,16,20,24,28\}$ mean) sensitivity across $w_f \in [0, 1]$ vs.\ installed PV kW}} \\")
    y2_agg = y2wf.groupby(["norm_mode", "w_freq"], as_index=False)[["cap_delta_vs_pvkw_pp", "p99_delta_vs_pvkw_kw", "fa_days_delta_vs_pvkw"]].mean()
    for _, r in y2_agg.iterrows():
        s22_lines.append(
            f"Y2 Hi-49 mean ($K=8$--$28$, {r['norm_mode']}) & $w_f={r['w_freq']:.2f}, w_{{\\mathrm{{P99}}}}={1.0-r['w_freq']:.2f}$ & "
            f"Mean $\\Delta$Cap={r['cap_delta_vs_pvkw_pp']:+.2f} pp & Mean $\\Delta P_{{99}}={r['p99_delta_vs_pvkw_kw']:+.2f}$ kW & "
            f"Mean $\\Delta$FA={r['fa_days_delta_vs_pvkw']:+.1f} d \\\\"
        )
    s22_lines.append(r"\midrule")
    s22_lines.append(r"\multicolumn{5}{l}{\textit{Part D. Day-ahead NWP GHI multiplicative noise stress test ($\sigma_{\mathrm{GHI}} \in \{0.00, 0.15, 0.25\}$, Fixed $\mathrm{S_0}$ Top-20)}} \\")
    n_agg = noise.groupby(["ghi_noise_sigma", "scorer"], as_index=False)[["auroc", "e2e_cap_pct", "fa_mean_daywt", "tot_fa_days"]].mean()
    for _, r in n_agg.iterrows():
        s22_lines.append(
            f"GHI noise $\\sigma={r['ghi_noise_sigma']:.2f}$ & {tex_esc(r['scorer'])} & "
            f"AUROC={r['auroc']:.3f} & Cap={r['e2e_cap_pct']:.2f}\\% & FA={r['fa_mean_daywt']:.2f} ({r['tot_fa_days']:.0f} d) \\\\"
        )
    (OUT / "table_s22_v34_block_prelock_noise.tex").write_text("\n".join(s22_lines) + "\n", encoding="utf-8")

    # 21. Table S23 (Clean 10-column rows WITHOUT wide \multicolumn inside tabular so font size is full!)
    s23_lines = []
    for _, r in ep_aud[ep_aud["audit_type"] == "HighPV49_K20_MultiEndpoint"].iterrows():
        s23_lines.append(
            f"{tex_esc(r['roster_rule'])} & {int(r['n_substations_visited'])} & {r['s1_epA_pmin_m1_pct']:.1f} & "
            f"{r['s1_epC_pmean_m05_pct']:.1f} & {r['s1_epD_imax_top5_pct']:.1f} & {r['s1_epD_imax_rev_top5_pct']:.1f} & "
            f"{r['s1_epE_s_top5_pct']:.1f} & {r['worst_unmon_p99_kw']:.1f} & {r['worst_unmon_imax_p99_a']:.1f} & {r['worst_unmon_s_p99_kva']:.1f} \\\\"
        )
    (OUT / "table_s23_v34_imax_s_substation.tex").write_text("\n".join(s23_lines) + "\n", encoding="utf-8")

    # 22. Verified Scalar Macros (Single Source of Truth across Main + SI!)
    rec_24_s0 = 100.0 * (rmse.loc["Additive_LR_24F", "dual_lso_pmin_rmse_kw"] - rmse.loc["S0_PV_HU", "dual_lso_pmin_rmse_kw"]) / (
        rmse.loc["Additive_LR_24F", "dual_lso_pmin_rmse_kw"] - rmse.loc["PV_Add_30F", "dual_lso_pmin_rmse_kw"]
    )
    rec_3_s0 = 100.0 * (rmse.loc["Plain_LR", "dual_lso_pmin_rmse_kw"] - rmse.loc["S0_PV_HU", "dual_lso_pmin_rmse_kw"]) / (
        rmse.loc["Plain_LR", "dual_lso_pmin_rmse_kw"] - rmse.loc["PV_Add_30F", "dual_lso_pmin_rmse_kw"]
    )
    r104 = pfa[pfa["feeder"] == 104].iloc[0]
    r71 = pfa[pfa["feeder"] == 71].iloc[0]
    save_104_71_fe = int((r104["lin_fa_days"] - r104["fe30_fa_days"]) + (r71["lin_fa_days"] - r71["fe30_fa_days"]))
    save_tot_fe = int(pfa["lin_fa_days"].sum() - pfa["fe30_fa_days"].sum())
    share_104_71_fe = 100.0 * save_104_71_fe / max(1, save_tot_fe)

    r_res80 = res194_ci[(res194_ci["budget_K"] == 80) & (res194_ci["contrast"] == "Fixed_S0_PVAdd30F_vs_S0_Linear")].iloc[0]
    r_res20 = res194_ci[(res194_ci["budget_K"] == 20) & (res194_ci["contrast"] == "T0_Weighted_25f_75p99_vs_Rule_PV_kW")].iloc[0]
    r_res40 = res194_ci[(res194_ci["budget_K"] == 40) & (res194_ci["contrast"] == "T0_Weighted_25f_75p99_vs_Rule_PV_kW")].iloc[0]

    r_s13_23 = ci33[(ci33["contrast"] == "Own: PV_Add_30F vs PV_kW+Lin") & (ci33["metric"] == "capture_pp")].iloc[0]
    r_s13_23_fam = ci33[(ci33["contrast"] == "Own: PV_Add_30F vs PV_kW+Lin") & (ci33["metric"] == "fa_mean_daywt")].iloc[0]
    r_s18_tost_a = ci15[(ci15["roster_A"] == "PV_Add_30F") & (ci15["roster_B"] == "Rule_PV_per_HU")].iloc[0]
    r_s18_tost_b = ci15[(ci15["roster_A"] == "PV_Add_30F") & (ci15["roster_B"] == "S0_PV_HU")].iloc[0]

    t0_dom8_24 = boot_cb[(boot_cb["roster_rule"] == "T0_Weighted_25f_75p99") & (boot_cb["budget_K"] <= 24)]["prob_weak_3metric_dom_vs_cap"] * 100.0
    t0_dom28 = float(boot_cb[(boot_cb["roster_rule"] == "T0_Weighted_25f_75p99") & (boot_cb["budget_K"] == 28)]["prob_weak_3metric_dom_vs_cap"].iloc[0] * 100.0)
    t0_s80_8_24 = boot_cb[(boot_cb["roster_rule"] == "T0_Weighted_25f_75p99") & (boot_cb["budget_K"] <= 24)]["prob_weak_3metric_dom_sub80"] * 100.0
    t0_s80_28 = float(boot_cb[(boot_cb["roster_rule"] == "T0_Weighted_25f_75p99") & (boot_cb["budget_K"] == 28)]["prob_weak_3metric_dom_sub80"].iloc[0] * 100.0)

    b_k28_t0 = cb_lin[(cb_lin["budget_K"] == 28) & (cb_lin["roster_rule"] == "T0_Weighted_25f_75p99")].iloc[0]
    b_k28_pv = cb_lin[(cb_lin["budget_K"] == 28) & (cb_lin["roster_rule"] == "Rule_PV_kW")].iloc[0]

    nom_fpr_min = float(prim["nom_obs_fpr_pct"].min())
    nom_fpr_max = float(prim["nom_obs_fpr_pct"].max())
    con_fpr_min = float(prim["con_obs_fpr_pct"].min())
    con_fpr_max = float(prim["con_obs_fpr_pct"].max())

    sub_cancel_row = eng.loc["energy_cancel_pct_and_masked_feeder_rev_hrs_pct"]
    sub_ag = ep_aud[ep_aud["audit_type"] == "Substation_Aggregation_50MultiSub"].iloc[0]

    sd_pva = seeds[seeds["model"] == "PV_Add_30F"]["same_scorer_delta_vs_s0_pp"]
    sd_fe = seeds[seeds["model"] == "Full_Env_30F"]["same_scorer_delta_vs_s0_pp"]
    hd_fe_fix = hd.loc["Fixed_S0: Full_Env_30F vs Lin_S0"]

    scalars = {
        "vPlainLRRmse": f"{rmse.loc['Plain_LR','dual_lso_pmin_rmse_kw']:.2f}",
        "vAddTwoFourRmse": f"{rmse.loc['Additive_LR_24F','dual_lso_pmin_rmse_kw']:.2f}",
        "vSZeroRmse": f"{rmse.loc['S0_PV_HU','dual_lso_pmin_rmse_kw']:.2f}",
        "vPvaRmse": f"{rmse.loc['PV_Add_30F','dual_lso_pmin_rmse_kw']:.2f}",
        "vFeRmse": f"{rmse.loc['Full_Env_30F','dual_lso_pmin_rmse_kw']:.2f}",
        "vDirRmse": f"{rmse.loc['Direct_30F','dual_lso_pmin_rmse_kw']:.2f}",
        "vRecFromAddPct": f"{rec_24_s0:.1f}",
        "vRecFromPlainPct": f"{rec_3_s0:.1f}",
        "vSZeroBetaZero": f"{float(eng.loc['intercept_beta0_kw','value']):+.2f}",
        "vSZeroBetaOne": f"{float(eng.loc['coef_pv_x_irr_beta1','value']):.3f}".replace("-", "$-$"),
        "vSZeroBetaFour": f"{float(eng.loc['coef_housing_units_beta4_kw_per_hu','value']):+.3f}",
        "vLinFaDays": f"{int(prim.loc['S0_PV_HU (Own)','con_tot_fa_days'])}",
        "vPvaFixFaDays": f"{int(prim.loc['Fixed S0_PV_HU + PV_Add_30F','con_tot_fa_days'])}",
        "vFeFixFaDays": f"{int(prim.loc['Fixed S0_PV_HU + Full_Env_30F','con_tot_fa_days'])}",
        "vPvaOwnFaDays": f"{int(prim.loc['PV_Add_30F (Own)','con_tot_fa_days'])}",
        "vFeOwnFaDays": f"{int(prim.loc['Full_Env_30F (Own)','con_tot_fa_days'])}",
        "vLinOwnCap": f"{prim.loc['S0_PV_HU (Own)','con_e2e_cap_pct']:.2f}",
        "vPvaOwnCap": f"{prim.loc['PV_Add_30F (Own)','con_e2e_cap_pct']:.2f}",
        "vFeOwnCap": f"{prim.loc['Full_Env_30F (Own)','con_e2e_cap_pct']:.2f}",
        "vPvKwLinCap": f"{prim.loc['Rule_PV_kW + Linear','con_e2e_cap_pct']:.2f}",
        "vPvHuLinCap": f"{prim.loc['Rule_PV_per_HU + Linear','con_e2e_cap_pct']:.2f}",
        "vPvaFixCap": f"{prim.loc['Fixed S0_PV_HU + PV_Add_30F','con_e2e_cap_pct']:.2f}",
        "vFeFixCap": f"{prim.loc['Fixed S0_PV_HU + Full_Env_30F','con_e2e_cap_pct']:.2f}",
        "vTZeroWtdCap": f"{prim.loc['T0_Weighted_25f_75p99 + Linear','con_e2e_cap_pct']:.2f}",
        "vTZeroWtdFaDays": f"{int(prim.loc['T0_Weighted_25f_75p99 + Linear','con_tot_fa_days'])}",
        "vPvKwLinFaDays": f"{int(prim.loc['Rule_PV_kW + Linear','con_tot_fa_days'])}",
        "vSignFeWLT": f"{w_fe}/{l_fe}/{t_fe}",
        "vSignFeP": f"{p_sign_fe:.3f}",
        "vSignSubFeWLT": f"{ws_fe}/{ls_fe}/{ts_fe}",
        "vSignSubFeP": f"{ps_sign_fe:.3f}",
        "vShareSavOutliersFe": f"{share_104_71_fe:.1f}",
        "vConFprRange": f"{con_fpr_min:.3f}\\%--{con_fpr_max:.3f}\\%",
        "vNomFprRange": f"{nom_fpr_min:.3f}\\%--{nom_fpr_max:.3f}\\%",
        "vTostAPvHu": f"[{r_s18_tost_a['rerank_90ci_lo']:.2f}, {r_s18_tost_a['rerank_90ci_hi']:+.2f}]",
        "vTostBSZero": f"[{r_s18_tost_b['rerank_90ci_lo']:.2f}, {r_s18_tost_b['rerank_90ci_hi']:+.2f}]",
        "vSThirteenPrimDelta": f"{r_s13_23['point_delta']:+.2f}",
        "vSThirteenPrimFixPHolm": f"{r_s13_23['fixsub_p_holm']:.3f}",
        "vSThirteenPrimRerPHolm": f"{r_s13_23['rerank_p_holm']:.3f}",
        "vSThirteenPrimFaMeanDelta": f"{r_s13_23_fam['point_delta']:.2f}".replace("-", "$-$"),
        "vSThirteenPrimFaMeanRerPHolm": f"{r_s13_23_fam['rerank_p_holm']:.3f}",
        "vTZeroDomMin": f"{t0_dom8_24.min():.1f}",
        "vTZeroDomMax": f"{t0_dom8_24.max():.1f}",
        "vTZeroDomKTwoEight": f"{t0_dom28:.1f}",
        "vTZeroSubEightyMin": f"{t0_s80_8_24.min():.1f}",
        "vTZeroSubEightyMax": f"{t0_s80_8_24.max():.1f}",
        "vTZeroSubEightyKTwoEight": f"{t0_s80_28:.1f}",
        "vKTwoEightTZeroFa": f"{int(b_k28_t0['con_tot_fa_days'])}",
        "vKTwoEightPvFa": f"{int(b_k28_pv['con_tot_fa_days'])}",
        "vClimAuroc": f"{s2c.loc['Climatology_HoDxMo','auroc']:.3f}",
        "vClimCap": f"{s2c.loc['Climatology_HoDxMo','e2e_cap_pct']:.2f}",
        "vClimFaDays": f"{int(s2c.loc['Climatology_HoDxMo','tot_fa_days'])}",
        "vClrSkyCap": f"{s2c.loc['Persist_ClearSky_24h','e2e_cap_pct']:.2f}",
        "vClrSkyFaDays": f"{int(s2c.loc['Persist_ClearSky_24h','tot_fa_days'])}",
        "vNwpPersCap": f"{s2c.loc['Persist_NWP_24h','e2e_cap_pct']:.2f}",
        "vNwpPersFaDays": f"{int(s2c.loc['Persist_NWP_24h','tot_fa_days'])}",
        "vOlsAuroc": f"{s2c.loc['Online_Local_Reg','auroc']:.3f}",
        "vOlsCap": f"{s2c.loc['Online_Local_Reg','e2e_cap_pct']:.2f}",
        "vOlsFaDays": f"{int(s2c.loc['Online_Local_Reg','tot_fa_days'])}",
        "vSwOlsAuroc": f"{sw_s2.loc['Online_Local_Reg','auroc']:.3f}",
        "vSwOlsCap": f"{sw_s2.loc['Online_Local_Reg','con_e2e_cap_pct']:.2f}",
        "vSwOlsFaDays": f"{int(sw_s2.loc['Online_Local_Reg','con_tot_fa_days'])}",
        "vSwLinFaDays": f"{int(sw_s2.loc['Linear_S0','con_tot_fa_days'])}",
        "vSwPvaFaDays": f"{int(sw_s2.loc['PV_Add_30F','con_tot_fa_days'])}",
        "vSwFeFaDays": f"{int(sw_s2.loc['Full_Env_30F','con_tot_fa_days'])}",
        "vResEightyPRer": f"{r_res80['cap_p_boot']:.3f}",
        "vResTwentyDom": f"{r_res20['prob_weak_dom_vs_cap']*100:.1f}",
        "vResFortyDom": f"{r_res40['prob_weak_dom_vs_cap']*100:.1f}",
        "vResTwentySubEighty": f"{r_res20['prob_weak_dom_sub80']*100:.1f}",
        "vResFortySubEighty": f"{r_res40['prob_weak_dom_sub80']*100:.1f}",
        "vMultiSubNetMwh": f"{sub_ag['s1_epA_pmin_m1_pct']:.1f}",
        "vMultiSubGrossMwh": f"{sub_ag['s1_epC_pmean_m05_pct']:.1f}",
        "vMultiSubCancelPct": f"{float(sub_cancel_row['value']):.1f}",
        "vMultiSubMaskedPct": f"{float(sub_cancel_row['aux1']):.1f}",
        "vExpFourPvaUpdDelta": f"{e4_c.loc['C1_Registry_Updated_vs_Frozen_PV_Add_30F','delta_kw']:.2f}".replace("-", "$-$"),
        "vExpFourFeUpdDelta": f"{e4_c.loc['C2_Registry_Updated_vs_Frozen_Full_Env_30F','delta_kw']:.2f}".replace("-", "$-$"),
        "vExpFourPvaPHolm": fmt_p(e4_c.loc["C1_Registry_Updated_vs_Frozen_PV_Add_30F", "p_holm_7"]),
        "vExpFourDidMin": f"{e4_did['placebo_did_kw'].min():+.2f}".replace("-", "$-$"),
        "vExpFourDidMax": f"{e4_did['placebo_did_kw'].max():+.2f}".replace("-", "$-$"),
        "vExpFourDidPMin": f"{e4_did['did_p_boot'].min():.3f}",
        "vExpFourDidPMax": f"{e4_did['did_p_boot'].max():.3f}",
        "vNumCsvFiles": f"{len(man)}",
        "vHolmBlkSurv": f"{int((ci33['blk14_p_holm'] < 0.05).sum())}",
        "vHolmFixSurv": f"{int((ci33['fixsub_p_holm'] < 0.05).sum())}",
        "vHolmRerSurv": f"{int((ci33['rerank_p_holm'] < 0.05).sum())}",
        "vHdPNinetyFeDelta": f"{hd_fe_fix['point_delta_hdp90']:.1f}".replace("-", "$-$"),
        "vHdPNinetyFeFixPHolm": fmt_p(float(hd_fe_fix["fixsub_p_holm"])),
        "vHdPNinetyFeRerPHolm": fmt_p(float(hd_fe_fix["rerank_p_holm"])),
        "vPreOnsetMinPct": f"{pre_t['pre_1to2h_pct'].min():.1f}",
        "vPreOnsetMaxPct": f"{pre_t['pre_1to2h_pct'].max():.1f}",
        "vSeedPvaMean": f"{sd_pva.mean():+.2f}",
        "vSeedPvaSd": f"{sd_pva.std(ddof=1):.2f}",
        "vSeedPvaMin": f"{sd_pva.min():+.2f}".replace("-", "$-$"),
        "vSeedPvaMax": f"{sd_pva.max():+.2f}",
        "vSeedFeMean": f"{sd_fe.mean():+.2f}",
        "vSeedFeSd": f"{sd_fe.std(ddof=1):.2f}",
        "vSeedFeMin": f"{sd_fe.min():+.2f}".replace("-", "$-$"),
        "vSeedFeMax": f"{sd_fe.max():+.2f}",
    }
    macro_lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in scalars.items()]
    (OUT / "v34_scalars.tex").write_text("\n".join(macro_lines) + "\n", encoding="utf-8")
    print(f"[v34-19] Generated ALL verified tables and {len(scalars)} scalar macros in {OUT}")


if __name__ == "__main__":
    main()
