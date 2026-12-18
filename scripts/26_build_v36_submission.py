#!/usr/bin/env python3
r"""
P09 v36 — Non-Destructive Build of SEGAN Final Submission Suite (Closing All Independent Review Items):
  1. Integrates Exp A (`24F + PVxGHI` [25F] and `3F + PVxGHI` [4F] single-term interaction isolation
     on Dual-LSO High-PV 49 and Res194 5-fold LSO + regularization invariance + Stage-1 placement).
  2. Integrates Exp B (matched realized-FPR & matched-FA-days comparison of WeeklyBatch_ACI vs
     RollingQuantile_NoACI across Year-2 High-PV 49 and Swapped Year-1, plus per-feeder FPR dispersion).
  3. Applies all 7 mandatory textual, statistical, methodological, and table fixes:
     - Abstract/Discussion/Conclusion/Highlights/Cover Letter: distinguish observed <1 pp proximity
       from formal TOST equivalence (not established on 43 Hi-PV substations; supported at K=80 Res194).
     - Table 6: fix mixed Stage-2 scorer range (28.90--29.55% -> 29.55--29.58% under fixed PV+HU 30F).
     - Weighting 25/75: reposition as a representative severity-prioritised operating policy; cleanly
       separate Low-PV training estimation, retrospective Year-1 Res194 OOF diagnostic, and operator choice.
     - Communication availability: separate central weekly-batch compatible scorers from 24-h/1-h edge/
       daily-telemetry scorers in Table 1, Table 4, and Section 2.3; bound day-ahead NWP stress test & cold-start.
     - Reposition ACI as one operational calibration option alongside rolling quantiles with explicit
       pooled-capture vs per-feeder risk-equalization trade-off (Table S8B).
     - Reposition Swapped-Year as a temporal-reversal robustness check rather than independent external validation.
     - Fix exact errors: §3.5 Holm upper bound (0.015 -> 0.018), Table 2 Peak-P95 footnote (pooled test split),
       SI Note 3 14-day block arithmetic (24x14 + 15 = 351 d), §2.3 336-negative-hour FIFO buffer wording,
       and §3.3 Additive_LR_24F dual-scorer clarity (21.24% fixed PV+HU vs 10.28% own scorer).
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
V34_RES = BASE / "results_v34"
V36_RES = BASE / "results_v36"
TBL35 = BASE / "generated_tables_v35"
TBL36 = BASE / "generated_tables_v36"
FIG35 = BASE / "figures_v35"
FIG36 = BASE / "figures_v36"


def tex_esc(s: str) -> str:
    return (
        str(s)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("#", r"\#")
    )


def build_tables_v36() -> None:
    TBL36.mkdir(parents=True, exist_ok=True)
    expA = pd.read_csv(V36_RES / "v36_expA_bilinear_interaction_ablation.csv")
    expA_inv = pd.read_csv(V36_RES / "v36_expA_regularization_invariance.csv")
    expB_m = pd.read_csv(V36_RES / "v36_expB_aci_vs_rq_matched_summary.csv")
    man34 = pd.read_csv(V34_RES / "v34_manifest_md5.csv")
    man36 = pd.read_csv(V36_RES / "v36_manifest_md5.csv")

    # Copy all v35 tables first, renaming _v35_ -> _v36_
    for fp in sorted(TBL35.glob("*.tex")):
        new_name = fp.name.replace("_v35_", "_v36_").replace("v35_scalars.tex", "v36_scalars.tex")
        txt = fp.read_text(encoding="utf-8")
        (TBL36 / new_name).write_text(txt, encoding="utf-8")

    # ------------------------------------------------------------------
    # 1. Update v36_scalars.tex with verified Exp A / Exp B & exact macros
    # ------------------------------------------------------------------
    d_hi = expA[expA["split"] == "Dual_LSO_HighPV49"].set_index("model")
    d_194 = expA[expA["split"] == "Res194_5Fold_LSO"].set_index("model")

    rmse_add24 = float(d_hi.loc["Additive_LR_24F", "dual_lso_pmin_rmse_kw"])
    rmse_add25 = float(d_hi.loc["Additive_LR_24F_plus_PVxGHI", "dual_lso_pmin_rmse_kw"])
    rmse_pl3 = float(d_hi.loc["Plain_LR_3F", "dual_lso_pmin_rmse_kw"])
    rmse_pl4 = float(d_hi.loc["Plain_LR_3F_plus_PVxGHI", "dual_lso_pmin_rmse_kw"])
    rmse_s0 = float(d_hi.loc["S0_PV_HU_2F", "dual_lso_pmin_rmse_kw"])
    rmse_pva = float(d_hi.loc["PV_Add_30F", "dual_lso_pmin_rmse_kw"])

    rec_add25_pct = 100.0 * (rmse_add24 - rmse_add25) / (rmse_add24 - rmse_pva)
    rec_pl4_pct = 100.0 * (rmse_pl3 - rmse_pl4) / (rmse_pl3 - rmse_pva)
    res194_add25 = float(d_194.loc["Additive_LR_24F_plus_PVxGHI", "dual_lso_pmin_rmse_kw"])
    res194_pl4 = float(d_194.loc["Plain_LR_3F_plus_PVxGHI", "dual_lso_pmin_rmse_kw"])

    # Exact PV/HU capture under fixed PV_Add_30F scorer (from v34_same_scorer_bootstrap_cis_15row.csv: 30.4702 - 0.89 = 29.58)
    s1_15 = pd.read_csv(V34_RES / "v34_same_scorer_bootstrap_cis_15row.csv")
    r_pvhu_gap = float(
        s1_15.loc[
            (s1_15["roster_A"] == "PV_Add_30F") & (s1_15["roster_B"] == "Rule_PV_per_HU"),
            "point_delta_pp",
        ].iloc[0]
    )
    prim = pd.read_csv(V34_RES / "v34_primary_summary.csv").set_index("pipeline")
    pva_own_cap = float(prim.loc["PV_Add_30F (Own)", "con_e2e_cap_pct"])
    pvhu_pva_cap = pva_own_cap - r_pvhu_gap  # 29.58%

    # Exact Table S13 fixed-list substation Holm P for Own: PV_Add_30F vs PV_kW+Lin fa_mean_daywt
    ci33 = pd.read_csv(V34_RES / "v34_paired_bootstrap_cis_33row.csv")
    row_famean = ci33[(ci33["contrast"] == "Own: PV_Add_30F vs PV_kW+Lin") & (ci33["metric"] == "fa_mean_daywt")].iloc[0]
    p_holm_fix_famean = float(row_famean["fixsub_p_holm"])

    sc_txt = (TBL36 / "v36_scalars.tex").read_text(encoding="utf-8")
    sc_txt = sc_txt.replace(r"\newcommand{\vNumCsvFiles}{38}", f"\\newcommand{{\\vNumCsvFiles}}{{{len(man34) + len(man36)}}}")
    extra_scalars = [
        f"\\newcommand{{\\vPlainFourRmse}}{{{rmse_pl4:.2f}}}",
        f"\\newcommand{{\\vAddTwoFiveRmse}}{{{rmse_add25:.2f}}}",
        f"\\newcommand{{\\vRecAddTwoFivePct}}{{{rec_add25_pct:.1f}}}",
        f"\\newcommand{{\\vRecPlainFourPct}}{{{rec_pl4_pct:.1f}}}",
        f"\\newcommand{{\\vResAddTwoFiveRmse}}{{{res194_add25:.2f}}}",
        f"\\newcommand{{\\vResPlainFourRmse}}{{{res194_pl4:.2f}}}",
        f"\\newcommand{{\\vPvHuPvaCap}}{{{pvhu_pva_cap:.2f}}}",
        f"\\newcommand{{\\vSThirteenPrimFaMeanFixPHolm}}{{{p_holm_fix_famean:.3f}}}",
        f"\\newcommand{{\\vNumCsvVThreeFour}}{{{len(man34)}}}",
        f"\\newcommand{{\\vNumCsvVThreeSix}}{{{len(man36)}}}",
    ]
    sc_txt = sc_txt.rstrip() + "\n" + "\n".join(extra_scalars) + "\n"
    (TBL36 / "v36_scalars.tex").write_text(sc_txt, encoding="utf-8")

    # ------------------------------------------------------------------
    # 2. Main Table 2 (`table2_v36_rmse_rows.tex`): add 4F & 25F single-term rows
    # ------------------------------------------------------------------
    v34_rmse = pd.read_csv(V34_RES / "v34_dual_lso_30f_rmse.csv").set_index("model")
    t2_lines = []
    t2_rows_spec = [
        ("Linear baseline (3F)", d_hi.loc["Plain_LR_3F"]),
        (r"Linear baseline $+ C_{\mathrm{PV}}\cdot I_{\mathrm{GHI}}$ (4F)", d_hi.loc["Plain_LR_3F_plus_PVxGHI"]),
        ("Additive linear baseline (24F, no interaction)", d_hi.loc["Additive_LR_24F"]),
        (r"Additive linear $+ C_{\mathrm{PV}}\cdot I_{\mathrm{GHI}}$ (25F)", d_hi.loc["Additive_LR_24F_plus_PVxGHI"]),
        (r"Bilinear PV--irradiance envelope ($\mathrm{S_0}$, 2F)", d_hi.loc["S0_PV_HU_2F"]),
        (r"PV + battery bilinear envelope ($\mathrm{S_{0,Bat}}$, 4F)", v34_rmse.loc["S0_PV_Bat_HU"]),
        ("Direct tree model (30F)", d_hi.loc["Direct_30F"]),
        ("PV + housing residual tree (30F)", d_hi.loc["PV_Add_30F"]),
        ("Full-envelope residual tree (30F)", d_hi.loc["Full_Env_30F"]),
    ]
    for lbl, r in t2_rows_spec:
        t2_lines.append(
            f"{lbl} & {float(r['dual_lso_pmin_rmse_kw']):.2f} & {float(r['feeder_avg_rmse_kw']):.2f} & {float(r['peak_p95_rmse_kw']):.2f} \\\\"
        )
    (TBL36 / "table2_v36_rmse_rows.tex").write_text("\n".join(t2_lines) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # 3. Main Table 4 (`table4_v36_stage2_diag_rows.tex`): add Comm. availability column
    # ------------------------------------------------------------------
    old_t4 = (TBL35 / "table4_v35_stage2_diag_rows.tex").read_text(encoding="utf-8").splitlines()
    comm_map = {
        "Valid daylight climatology": "Weekly",
        "Post-meter 7-d lag": "Weekly",
        "Post-meter 4-wk HoD": "Weekly",
        "Post-meter 24-h lag": "Edge/Daily",
        "Astronomical clear-sky 24-h": "Edge/Daily",
        "NWP irradiance-scaled 24-h": "Edge/Daily",
        "Post-meter 1-h lag": "Edge/1-h",
        "Causal feeder-local OLS": "Weekly",
        "Bilinear envelope": "Weekly",
        "PV + housing residual tree": "Weekly",
        "Full-envelope residual tree": "Weekly",
        "Pooled static": "Oracle",
        "Per-feeder static": "Oracle",
    }
    new_t4 = []
    for ln in old_t4:
        if ln.startswith(r"\midrule"):
            new_t4.append(ln)
            continue
        if r"\multicolumn{11}" in ln:
            new_t4.append(ln.replace(r"\multicolumn{11}", r"\multicolumn{12}"))
            continue
        tag = None
        for k, v in comm_map.items():
            if ln.startswith(k):
                tag = v
                break
        assert tag is not None, f"Unmapped Table 4 row: {ln}"
        parts = ln.split(" & ", 1)
        new_t4.append(f"{parts[0]} & {tag} & {parts[1]}")
    (TBL36 / "table4_v36_stage2_diag_rows.tex").write_text("\n".join(new_t4) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # 4. New SI Table S8B (`table_s8b_v36_aci_vs_rq_matched.tex`): Matched FPR & FA days
    # ------------------------------------------------------------------
    s8b_lines = []
    for cohort_lbl, cohort_title in [
        ("Y2_HighPV49_FixedS0", r"Year-2 High-PV 49 (Fixed $\mathrm{S_0}$ Top-20, 351\,d post-warmup)"),
        ("Y1_Swap_HighPV49_FixedS0", r"Swapped Year-1 High-PV 49 (Fixed $\mathrm{S_0}$ Top-20, temporal-reversal check)"),
    ]:
        s8b_lines.append(rf"\multicolumn{{11}}{{l}}{{\textit{{{cohort_title}}}}} \\")
        sub = expB_m[expB_m["cohort"] == cohort_lbl]
        for scorer in ["S0_PV_HU", "PV_Add_30F", "Full_Env_30F"]:
            for match_axis, axis_lbl, targets in [
                ("Matched_24h_FPR_pct", "24h FPR", [0.60, 1.00, 1.50]),
                ("Matched_Tot_FA_Days", "Tot. FA", [200.0, 250.0, 300.0]),
            ]:
                for q_mode in ["Emp", "Ceil"]:
                    for t in targets:
                        r = sub[
                            (sub["scorer"] == scorer)
                            & (sub["match_axis"] == match_axis)
                            & (sub["quantile_rule"] == q_mode)
                            & (np.isclose(sub["target_val"], t))
                        ].iloc[0]
                        if pd.isna(r["aci_cap_pct"]) or pd.isna(r["rq_cap_pct"]):
                            continue
                        t_str = f"{t:.2f}\\%" if axis_lbl == "24h FPR" else f"{int(t)}\\,d"
                        d_pp = float(r["delta_cap_aci_minus_rq_pp"])
                        d_str = f"{d_pp:+.2f}".replace("-", "$-$")
                        dsd_val = float(r["aci_feeder_fpr_sd_pct"] - r["rq_feeder_fpr_sd_pct"])
                        dsd_str = f"{dsd_val:+.3f}".replace("-", "$-$")
                        s8b_lines.append(
                            f"{tex_esc(scorer)} & {axis_lbl} {t_str} & {q_mode} & "
                            f"{r['aci_cap_pct']:.2f} & {r['rq_cap_pct']:.2f} & {d_str} & "
                            f"{r['aci_tot_fa_days']:.1f} & {r['rq_tot_fa_days']:.1f} & "
                            f"{r['aci_feeder_fpr_sd_pct']:.3f} / {r['rq_feeder_fpr_sd_pct']:.3f} & "
                            f"{r['aci_feeder_fpr_max_pct']:.2f} / {r['rq_feeder_fpr_max_pct']:.2f} & "
                            f"{dsd_str} \\\\"
                        )
        if cohort_lbl == "Y2_HighPV49_FixedS0":
            s8b_lines.append(r"\midrule")
    (TBL36 / "table_s8b_v36_aci_vs_rq_matched.tex").write_text("\n".join(s8b_lines) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # 5. Update SI Table S19A (`table_s19a_v36_res194.tex`): insert 4F & 25F OOF RMSE
    # ------------------------------------------------------------------
    s19a_lines = (TBL35 / "table_s19a_v35_res194.tex").read_text(encoding="utf-8").splitlines()
    new_s19a = []
    for ln in s19a_lines:
        new_s19a.append(ln)
        if "Plain\\_LR" in ln:
            new_s19a.append(
                rf"\multicolumn{{4}}{{l}}{{OOF $P_{{\min}}$ RMSE ($N=194$): Plain\_LR\_3F + PVxGHI (4F)}} & {res194_pl4:.2f} & \multicolumn{{4}}{{c}}{{---}} \\"
            )
        elif "Additive\\_LR\\_24F" in ln:
            new_s19a.append(
                rf"\multicolumn{{4}}{{l}}{{OOF $P_{{\min}}$ RMSE ($N=194$): Additive\_LR\_24F + PVxGHI (25F)}} & {res194_add25:.2f} & \multicolumn{{4}}{{c}}{{---}} \\"
            )
    (TBL36 / "table_s19a_v36_res194.tex").write_text("\n".join(new_s19a) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # 6. Update SI Table S20 (`table_s20_v36_ablations.tex`): add 4F & 25F Stage-1 & Ridge checks
    # ------------------------------------------------------------------
    s20_lines = (TBL35 / "table_s20_v35_ablations.tex").read_text(encoding="utf-8").splitlines()
    new_s20 = []
    r_pl4 = d_hi.loc["Plain_LR_3F_plus_PVxGHI"]
    r_add25 = d_hi.loc["Additive_LR_24F_plus_PVxGHI"]
    for ln in s20_lines:
        new_s20.append(ln)
        if "Linear\\_and\\_Battery & Plain\\_LR\\_3F" in ln:
            d4 = pva_own_cap - float(r_pl4["fixed_pva_cap_pct"])
            new_s20.append(
                f"Linear\\_and\\_Battery & Plain\\_LR\\_3F+PVxGHI (4F) & {r_pl4['fixed_pva_cap_pct']:.2f} & {r_pl4['own_scorer_cap_pct']:.2f} & {d4:+.2f} & Worst\\_Unmon\\_P99\\_kW={r_pl4['worst_unmon_p99_kw']:.3f} \\\\"
            )
        elif "Linear\\_and\\_Battery & Additive\\_LR\\_24F" in ln:
            d25 = pva_own_cap - float(r_add25["fixed_pva_cap_pct"])
            d25_str = f"{d25:+.2f}".replace("-", "$-$")
            new_s20.append(
                f"Linear\\_and\\_Battery & Additive\\_LR\\_24F+PVxGHI (25F) & {r_add25['fixed_pva_cap_pct']:.2f} & {r_add25['own_scorer_cap_pct']:.2f} & {d25_str} & Worst\\_Unmon\\_P99\\_kW={r_add25['worst_unmon_p99_kw']:.3f} \\\\"
            )
    # Add Ridge/OLS/StandardScaler invariance rows for 4F and 25F at bottom of Table S20
    for mdl_k, lbl_k in [("Plain_LR_3F_plus_PVxGHI", "Plain\\_LR\\_3F+PVxGHI"), ("Additive_LR_24F_plus_PVxGHI", "Additive\\_LR\\_24F+PVxGHI")]:
        sub_inv = expA_inv[expA_inv["model"] == mdl_k].set_index("estimator")
        u_r = float(sub_inv.loc["Unscaled_Ridge_alpha10", "dual_lso_pmin_rmse_kw"])
        o_r = float(sub_inv.loc["Exact_OLS_alpha0", "dual_lso_pmin_rmse_kw"])
        s_r = float(sub_inv.loc["StandardScaler_Ridge_alpha10", "dual_lso_pmin_rmse_kw"])
        new_s20.append(
            f"Ridge\\_Scale\\_Check & {lbl_k} & Unsc.\\ $\\lambda=10$: {u_r:.4f} & OLS $\\lambda=0$: {o_r:.4f} & Std.+Ridge: {s_r:.4f} & $|\\Delta|<0.0001$ kW \\\\"
        )
    (TBL36 / "table_s20_v36_ablations.tex").write_text("\n".join(new_s20) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # 7. Update SI Table S21 (`table_s21_v36_md5_manifest.tex`): append 4 new results_v36 CSVs
    # ------------------------------------------------------------------
    s21_lines = (TBL35 / "table_s21_v35_md5_manifest.tex").read_text(encoding="utf-8").splitlines()
    s21_lines.append(r"\midrule")
    s21_lines.append(r"\multicolumn{3}{l}{\textit{Targeted v36 Single-Term Interaction \& Matched-FPR Calibration Ablations (\texttt{results\_v36/})}} \\")
    for _, r in man36.iterrows():
        s21_lines.append(f"\\texttt{{{tex_esc(r['filename'])}}} & {int(r['bytes']):,} & \\texttt{{{r['md5']}}} \\\\")
    (TBL36 / "table_s21_v36_md5_manifest.tex").write_text("\n".join(s21_lines) + "\n", encoding="utf-8")


def copy_figures_and_bib_v36() -> None:
    FIG36.mkdir(parents=True, exist_ok=True)
    for fp in sorted(FIG35.iterdir()):
        if fp.is_file():
            dst = FIG36 / fp.name.replace("_v35_", "_v36_")
            shutil.copy2(fp, dst)
    shutil.copy2(BASE / "references_v35.bib", BASE / "references_v36.bib")
    shutil.copy2(BASE / "references_si_v35.bib", BASE / "references_si_v36.bib")

    # Highlights (<= 85 ASCII chars each, zero undefined acronyms, zero overclaiming)
    hl_txt = "\n".join([
        "One solar-irradiance interaction closes 92% of additive linear-to-tree error gap",
        "Tree placement beats photovoltaic-density ranking by under 1 percentage point",
        "Severity-weighted ranking beats capacity ranking across 8 to 24 meters",
        "Daylight-gated rolling quantiles and conformal feedback trade capture for parity",
        "Stale photovoltaic registries drive post-upgrade feeder error shifts",
    ]) + "\n"
    for i, ln in enumerate(hl_txt.strip().splitlines(), 1):
        assert len(ln) <= 85 and ln.isascii(), f"Highlight {i} invalid ({len(ln)} chars): {ln}"
    (BASE / "Highlights_SEGAN_v36.txt").write_text(hl_txt, encoding="utf-8")


def replace_exact(txt: str, old: str, new: str, label: str) -> str:
    assert old in txt, f"[MISSING TARGET] {label}:\n{old[:240]}"
    return txt.replace(old, new, 1)


def build_main_v36() -> None:
    txt = (BASE / "main_v35_segan.tex").read_text(encoding="utf-8")

    # Versioned paths & refs v35 -> v36
    txt = txt.replace("generated_tables_v35/v35_scalars", "generated_tables_v36/v36_scalars")
    txt = txt.replace("generated_tables_v35/", "generated_tables_v36/")
    txt = txt.replace("_v35_", "_v36_")
    txt = txt.replace("figures_v35/", "figures_v36/")
    txt = txt.replace(r"\bibliography{references_v35}", r"\bibliography{references_v36}")
    txt = txt.replace("Supplementary_Information_v35_SEGAN.pdf", "Supplementary_Information_v36_SEGAN.pdf")
    txt = txt.replace(r"Supplementary\_Information\_v35\_SEGAN.pdf", r"Supplementary\_Information\_v36\_SEGAN.pdf")
    txt = txt.replace(r"verify\_all\_v35.py", r"verify\_all\_v36.py")
    txt = txt.replace(r"release \texttt{v35.0}", r"release \texttt{v36.0}")

    # 1. Abstract: Major 1 (TOST vs point proximity), Exp A (91.7% single-term vs 95.2% parsimonious),
    #    Major 2 (representative 25/75 policy), Major 3 (synthetic GHI stress test & weekly comm),
    #    Major 4 (ACI vs rolling quantile), Swapped-year temporal-reversal check.
    old_abs = r"""Distribution system operators managing rooftop photovoltaic (PV) growth must prioritise staged feeder-head metering under fixed budgets and configure operational alerts after installation. We conduct a deterministic leave-substation-out audit across 200 German low-voltage feeders (121 substations, two years; 194 residential circuits), decoupling meter-free Stage-1 placement from prospective Stage-2 weekly telemetry upload and daylight-gated Adaptive Conformal Inference (ACI) screening across high-PV extrapolation, overlapping-support five-fold cross-validation, and swapped-year confirmation. On continuous unseen-substation root-mean-square error (RMSE), expanding an additive linear baseline from 3 to 24 weather, calendar, and distributed energy resource (DER) features leaves error nearly unchanged (\vPlainLRRmse\ vs.\ \vAddTwoFourRmse\,kW), whereas adding one bilinear PV--global horizontal irradiance (GHI) term ($C_{\mathrm{PV}}\cdot I_{\mathrm{GHI}}$) captures \vRecFromAddPct\% of the reduction to 30-feature residual gradient-boosted trees (\vPvaRmse\,kW). Under a fixed Stage-2 scorer, simple PV-density and bilinear rules match residual-tree placement within $<1$ percentage point (pp) under extrapolation and $0.1$\,pp in-support despite trees winning on in-support RMSE. Across 8--24 meters, a severity-weighted composite ranker ($w_f=0.25, w_{\mathrm{P99}}=0.75$) weakly Pareto-dominates installed-PV ranking in \vTZeroDomMin--\vTZeroDomMax\% of substation cluster-bootstrap draws (\vTZeroSubEightyMin--\vTZeroSubEightyMax\% under deduplicated 80\% substation subsampling), before tapering at $K=28$ (\vTZeroDomKTwoEight\% / \vTZeroSubEightyKTwoEight\%) and reversing on a disjoint Moderate-PV subgroup. In daylight-gated weekly screening ($0$\,h nighttime false positives; 1--3\,h numerical weather forecasts stress-tested under 15--25\% GHI noise), weather-conditioned models maintain 0.56--0.60\% pooled false-positive rates (FPRs) and outperform daylight climatology, astronomical clear-sky persistence, and irradiance-scaled 24-h persistence; while post-meter feeder-local ordinary least squares (OLS) matches bilinear $\mathrm{S_0}$ after warmup, cross-feeder models enable cold-start screening and residual trees cut Year-2 false-alarm (FA) days (with year-to-year and stale-registry boundaries quantified)."""

    new_abs = r"""Distribution system operators managing rooftop photovoltaic (PV) growth must prioritise staged feeder-head metering under fixed budgets and configure operational alerts after installation. We conduct a deterministic leave-substation-out audit across 200 German low-voltage feeders (121 substations, two years; 194 residential circuits), decoupling meter-free Stage-1 placement from prospective Stage-2 weekly-batch telemetry screening across high-PV extrapolation, overlapping-support five-fold cross-validation, and a swapped-year temporal-reversal check. On continuous unseen-substation root-mean-square error (RMSE), expanding an additive linear baseline from 3 to 24 weather, calendar, and distributed energy resource (DER) features leaves error nearly unchanged (\vPlainLRRmse\ vs.\ \vAddTwoFourRmse\,kW). Adding only the bilinear PV--global horizontal irradiance (GHI) term ($C_{\mathrm{PV}}\cdot I_{\mathrm{GHI}}$) to the 24-feature model reduces RMSE to \vAddTwoFiveRmse\,kW (\vRecAddTwoFivePct\% of the reduction to 30-feature residual gradient-boosted trees, \vPvaRmse\,kW), while pruning the remaining weak covariates in the two-term bilinear model $\mathrm{S_0}$ reaches \vSZeroRmse\,kW (\vRecFromAddPct\%). Under a fixed Stage-2 scorer, the observed placement gains of residual trees over PV-density and bilinear rules were below $1$ percentage point (pp) in the high-PV extrapolation cohort ($+0.89$ and $+0.92$\,pp), although formal $\pm 2.0$\,pp equivalence was not established ($n = 43$ substations); formal equivalence was supported at $K = 80$ in the overlapping-support cohort ($P_{\text{TOST}} < 0.001$) despite trees winning on in-support RMSE. Across 8--24 meters, a representative severity-prioritised policy ($w_f=0.25, w_{\mathrm{P99}}=0.75$) weakly Pareto-dominates installed-PV ranking in \vTZeroDomMin--\vTZeroDomMax\% of substation cluster-bootstrap draws (\vTZeroSubEightyMin--\vTZeroSubEightyMax\% under deduplicated 80\% substation subsampling), before tapering at $K=28$ (\vTZeroDomKTwoEight\% / \vTZeroSubEightyKTwoEight\%) and reversing on a disjoint Moderate-PV subgroup. In daylight-gated weekly screening ($0$\,h nighttime false positives; archived 1--3\,h numerical weather runs stress-tested with synthetic 15--25\% GHI noise), weather-conditioned models outperform daylight climatology and persistence baselines; matched-false-alarm comparisons show that simpler rolling quantiles yield higher pooled capture ($+0.5$--$2.2$\,pp) than weekly Adaptive Conformal Inference (ACI), whereas ACI tightens nominal false-positive tracking and cuts cross-feeder dispersion. Post-meter feeder-local ordinary least squares (OLS) matches $\mathrm{S_0}$ once telemetry accumulates, while cross-feeder models cover initial post-installation weeks and residual trees cut Year-2 false-alarm (FA) days (with year-to-year and stale-registry boundaries quantified)."""
    txt = replace_exact(txt, old_abs, new_abs, "Abstract")

    # 2. Intro: soften "day-ahead irradiance noise" and "swapped-year confirmation"
    txt = replace_exact(
        txt,
        r"Here, archived 1--3\,h numerical weather prediction (NWP) runs provide a near-nowcast upper bound that we explicitly degrade with 15--25\% day-ahead irradiance noise.",
        r"Here, archived 1--3\,h numerical weather prediction (NWP) runs provide a near-nowcast upper bound that we subject to a synthetic 15--25\% multiplicative irradiance-noise stress test (rather than archived operational day-ahead NWP issuances).",
        "Intro NWP stress test",
    )
    txt = replace_exact(
        txt,
        r"five-fold overlapping-support cross-validation, and swapped-year confirmation, testing four quantitative questions:",
        r"five-fold overlapping-support cross-validation, and a swapped-year temporal-reversal check, testing four quantitative questions:",
        "Intro swapped-year",
    )
    txt = replace_exact(
        txt,
        r"\item \textbf{Reconciling linear physics vs.\ trees:} Does the linear-to-tree error gap reflect missing additive covariates or the single bilinear $C_{\mathrm{PV}}\cdot I_{\mathrm{GHI}}$ interaction, and does continuous accuracy translate into better Stage-1 top-$K$ selection?",
        r"\item \textbf{Reconciling linear physics vs.\ trees:} How much of the linear-to-tree error gap is isolated to adding the single bilinear $C_{\mathrm{PV}}\cdot I_{\mathrm{GHI}}$ term versus variable parsimony, and does continuous accuracy translate into better Stage-1 top-$K$ selection?",
        "Intro Q1",
    )
    txt = replace_exact(
        txt,
        r"\item \textbf{Multi-objective budget allocation:} Across meter pools $K \in \{8, 12, 16, 20, 24, 28\}$, where does a severity-weighted composite ranker weakly Pareto-dominate installed PV capacity without fragile ad-hoc reserves, and at what budgets, estimators, or subgroups does dominance break down?",
        r"\item \textbf{Multi-objective budget allocation:} Across meter pools $K \in \{8, 12, 16, 20, 24, 28\}$, where does a representative severity-prioritised composite policy weakly Pareto-dominate installed PV capacity without fragile ad-hoc reserves, and at what budgets, estimators, or subgroups does dominance break down?",
        "Intro Q2",
    )
    txt = replace_exact(
        txt,
        r"\item \textbf{Score--calibrator decoupling in prospective screening:} Under uniform physical daylight gating, how do weather-conditioned models compare against daylight climatology, astronomical clear-sky \cite{haurwitz1945insolation,yang2019smart}, irradiance-scaled 24-h persistence, and causal feeder-local ordinary least squares (OLS) regression under matched false-positive control?",
        r"\item \textbf{Score--calibrator decoupling in prospective screening:} Under uniform physical daylight gating and explicit telemetry-upload constraints, how do weather-conditioned scorers and causal feeder-local ordinary least squares (OLS) compare against persistence baselines, and how do weekly ACI updates compare against simpler rolling quantiles at matched realized false-alarm budgets?",
        "Intro Q3",
    )

    # 3. Section 2.1 item 3: Swapped-year temporal-reversal robustness check
    txt = replace_exact(
        txt,
        r"\item \textbf{Swapped-year independent confirmation (Y2 Low-PV $\to$ Y1 High-PV):} Trains on Year-2 Low-PV feeders ($n = 86$) and evaluates on Year-1 High-PV candidates ($n = 49$, cutoff $T_{0,\text{swap}} = \text{1 April 2023}$).",
        r"\item \textbf{Swapped-year temporal-reversal robustness check (Y2 Low-PV $\to$ Y1 High-PV):} Trains on Year-2 Low-PV feeders ($n = 86$) and evaluates on Year-1 High-PV candidates ($n = 49$, cutoff $T_{0,\text{swap}} = \text{1 April 2023}$). Because this protocol reuses the same regional feeder fleet in reverse chronological order, it serves as a temporal-reversal robustness check rather than an independent external-DSO validation.",
        "Section 2.1 swapped-year",
    )

    # 4. Table 1: add 4F/25F ablations + explicit communication/telemetry availability in Stage-2 baselines + 25/75 framing
    txt = replace_exact(
        txt,
        r" & Additive linear baseline (24F) & Additive Ridge across all 24 non-interaction weather, calendar, and DER registry features without bilinear $C_{\text{PV}}\cdot I_{\text{GHI}}$. \\",
        r" & Linear $+ C_{\text{PV}}\cdot I_{\text{GHI}}$ (4F) & Adds only the bilinear PV--irradiance term to the 3F linear baseline (isolates single-term interaction). \\" + "\n" +
        r" & Additive linear baseline (24F) & Additive Ridge across all 24 non-interaction weather, calendar, and DER registry features without bilinear $C_{\text{PV}}\cdot I_{\text{GHI}}$. \\" + "\n" +
        r" & Additive $+ C_{\text{PV}}\cdot I_{\text{GHI}}$ (25F) & Adds only $C_{\text{PV}}\cdot I_{\text{GHI}}$ to the 24F additive linear model (isolates interaction vs.\ parsimony). \\",
        "Table 1 4F/25F",
    )
    txt = replace_exact(
        txt,
        r"placement & $T_0$ weighted composite (25/75) & Severity-weighted static composite ($w_f=0.25, w_{\mathrm{P99}}=0.75$): $w_f\tilde{F}_f(T_0)+(1-w_f)\tilde{E}_{99,f}(T_0)$ via $\mathrm{S_0}$ predictions (audited across $w_f \in [0,1]$ with rank-normalized variant). \\",
        r"placement & $T_0$ weighted composite (25/75) & Representative severity-prioritised policy ($w_f=0.25, w_{\mathrm{P99}}=0.75$): $w_f\tilde{F}_f(T_0)+(1-w_f)\tilde{E}_{99,f}(T_0)$ via $\mathrm{S_0}$ predictions (operator policy choice; audited across $w_f \in [0,1]$ with rank variant). \\",
        "Table 1 25/75",
    )
    old_t1_s2 = r"""Stage-2 & Valid daylight climatology & Non-negative empirical hour-of-day by month ($\text{HoD}\times\text{Mo}$) climatology $\max(0, -\bar{P}_{\min}/N_{\text{HU}})$ gated to $I_{\text{GHI}}>0$. \\
baselines & Post-meter lags (7-d, 4-wk, 24-h) & Strictly post-installation Year-2 target telemetry (lag 168\,h, 4-wk HoD mean, or lag 24\,h), gated to astronomical $I_{\text{clr}}>0$. \\
(Fixed $\mathrm{S_0}$ list) & Astronomical clear-sky 24-h & Solar-geometry clear-sky ratio $I_{\text{clr},t}/I_{\text{clr},t-24}$ \cite{haurwitz1945insolation,yang2019smart} scaling 24-h lag export ($I_{\text{clr}}>0$, zero NWP input). \\
 & NWP irradiance-scaled 24-h & NWP forecast ratio $\text{clip}(I_{\text{GHI},t}/I_{\text{GHI},t-24}, 0, 3)$ scaling 24-h lag export post-installation ($I_{\text{GHI}}>0$). \\
 & Causal feeder-local OLS & Per-feeder weekly-refitted causal linear model $\hat{P}_{f,t}=a_f+b_f I_{\text{GHI},t}$ ($I_{\text{GHI}}>0$, zero DER registry). \\
 & Post-meter 1-h lag bound & Causal 1-h lag telemetry $-P_{\min,t-1}/N_{\text{HU}}$ communication upper bound ($I_{\text{clr}}>0$). \\"""

    new_t1_s2 = r"""Stage-2 & Valid daylight climatology & Empirical $\text{HoD}\times\text{Mo}$ climatology $\max(0, -\bar{P}_{\min}/N_{\text{HU}})$ ($I_{\text{GHI}}>0$; \textbf{weekly-batch compatible}). \\
baselines & Post-meter 7-d / 4-wk lags & Post-installation lag 168\,h or 4-wk HoD mean ($I_{\text{clr}}>0$; \textbf{weekly-batch compatible} when aligned to Monday upload). \\
(Fixed $\mathrm{S_0}$ list) & Causal feeder-local OLS & Per-feeder weekly-refitted $\hat{P}_{f,t}=a_f+b_f I_{\text{GHI},t}$ ($I_{\text{GHI}}>0$, zero DER registry; \textbf{weekly-batch compatible}). \\
 & Post-meter 24-h lag & 24-h lagged target export ($I_{\text{clr}}>0$; \textbf{requires edge compute or daily telemetry}, infeasible under central weekly batch). \\
 & Astronomical clear-sky 24-h & Clear-sky ratio $I_{\text{clr},t}/I_{\text{clr},t-24}$ \cite{haurwitz1945insolation,yang2019smart} scaling 24-h lag ($I_{\text{clr}}>0$, zero NWP; \textbf{edge/daily telemetry}). \\
 & NWP irradiance-scaled 24-h & NWP ratio $\text{clip}(I_{\text{GHI},t}/I_{\text{GHI},t-24}, 0, 3)$ scaling 24-h lag ($I_{\text{GHI}}>0$; \textbf{edge/daily telemetry}). \\
 & Post-meter 1-h lag bound & Causal 1-h lag $-P_{\min,t-1}/N_{\text{HU}}$ upper bound ($I_{\text{clr}}>0$; \textbf{requires edge compute or hourly telemetry}). \\"""
    txt = replace_exact(txt, old_t1_s2, new_t1_s2, "Table 1 Stage-2 comm availability")

    # 5. Section 2.2: Major 2 — 25/75 policy framing & strict separation of Low-PV training vs retrospective Res194 OOF
    old_wt = r"""\textbf{Weight identifiability disclosure:} On Low-PV Year-1 circuits ($\le 0.651$\,kW\,HU$^{-1}$), raw operational cutoffs ($0.50$ or $0.25$\,kW\,HU$^{-1}$) zero-censor $F_f(T_0)$ on $85/86$ feeders, making $w_f \in [0, 0.75]$ algebraically indistinguishable from $w_f = 0$. Evaluating two non-censored Year-1 five-fold LSO CV benchmarks without Year-2 peeking—a quantile-matched Low-PV 90th-percentile solar tail ($47/86$ non-zero circuits) and Year-1 Res194 five-fold OOF CV ($75/194$ non-zero circuits)—shows that $w_f = 0.25$ captures frequency gains before worst unmonitored P99 breaks out at $w_f \ge 0.75$ (Fig.~\ref{fig:stage1_guardrail}d); we therefore lock $(w_f = 0.25, w_{\mathrm{P99}} = 0.75)$ alongside the $0/100$ pure net-P99 special case ($w_f = 0$) and tabulate full Year-2 sensitivity across $w_f \in \{0.00, 0.25, 0.50, 0.75, 1.00\}$ (Supplementary Table~S22)."""

    new_wt = r"""\textbf{Weight-selection boundary and policy interpretation:} On Low-PV Year-1 training circuits ($\le 0.651$\,kW\,HU$^{-1}$), raw operational cutoffs ($0.50$ or $0.25$\,kW\,HU$^{-1}$) zero-censor $F_f(T_0)$ on $85/86$ feeders, making $w_f \in [0, 0.75]$ algebraically indistinguishable from $w_f = 0$. We therefore distinguish three strictly separate roles: (i) \emph{meter-free Low-PV training diagnostics} (86 Low-PV circuits, zero target-feeder telemetry), where a fold-internal 90th-percentile solar-tail cutoff ($47/86$ non-zero circuits) favors pure predicted net-P99 ($w_f = 0$, $94.6\%$ dominance) over $w_f = 0.25$ ($90.7\%$); (ii) \emph{retrospective Year-1 full-fleet sensitivity} (\texttt{Res194} five-fold OOF CV, $75/194$ non-zero circuits, which includes Year-1 High-PV measurements and is therefore a retrospective cross-fleet robustness diagnostic rather than a zero-meter Stage-1 tuning step), where $w_f = 0$ preserves P99 ($94.1\%$ dominance) while $w_f = 0.25$ trades moderate P99 dispersion for $+3.9$\,pp higher frequency capture ($54.2\%$ min--max / $65.8\%$ rank dominance); and (iii) \emph{operator-specified policy weights}. Accordingly, we evaluate $(w_f = 0.25, w_{\mathrm{P99}} = 0.75)$ as a \textbf{representative severity-prioritised operating policy rather than a uniquely optimal data-driven weighting scheme}, reported alongside pure predicted net-P99 ($0/100$) and the full $w_f \in \{0.00, 0.25, 0.50, 0.75, 1.00\}$ Pareto frontier (Fig.~\ref{fig:stage1_guardrail}d, Supplementary Table~S22)."""
    txt = replace_exact(txt, old_wt, new_wt, "Section 2.2 weight boundary")

    # 6. Section 2.3: Major 3 (weekly upload vs 24-h/1-h edge comm + synthetic NWP stress test) & 336-neg-hour buffer precision
    old_s23_p1 = r"""We model \textbf{prospective operational screening} on installed feeder-head meters transmitting automated weekly telemetry batches every Monday at 00:00 UTC (weeks $w \in \{0, 1\}$ warmup; 351 post-warmup days spanning 50 full weeks plus 31 March 2025). Archived 1--3\,h DWD ICON-D2 runs serve as a near-nowcast weather upper bound; we test sensitivity to day-ahead forecast errors by injecting 15\% and 25\% multiplicative GHI noise (Supplementary Table~S22), and compare against daylight climatology, astronomical clear-sky persistence (zero NWP), NWP-scaled 24-h persistence, and causal weekly-refitted feeder-local OLS regression."""

    new_s23_p1 = r"""We model \textbf{prospective operational screening} on installed feeder-head meters transmitting automated weekly telemetry batches every Monday at 00:00 UTC (weeks $w \in \{0, 1\}$ warmup; 351 post-warmup days spanning 50 full weeks plus 31 March 2025). \textbf{Communication-availability boundary:} Under central Monday-only batch uploads, only models requiring weather forecasts or $\ge 7$-day-old meter telemetry are centrally executable without local computation---specifically cross-feeder $\mathrm{S_0}$ and residual trees, weekly-refitted feeder-local OLS, daylight climatology, and 7-day / 4-week lags. By contrast, time-causal 24-h lag persistence, astronomical clear-sky 24-h, NWP-scaled 24-h persistence, and 1-h lag baselines require either \emph{local edge execution on the feeder meter} or \emph{daily/hourly backhaul}; Table~\ref{tab:model_arms} and Table~\ref{tab:stage2_diag} label these deployment regimes explicitly. Archived 1--3\,h DWD ICON-D2 runs serve as a near-nowcast weather upper bound; we probe forecast-error sensitivity via a synthetic 15\% and 25\% multiplicative GHI noise stress test (Supplementary Table~S22), which bounds irradiance-error degradation without substituting for archived operational day-ahead NWP issuances."""
    txt = replace_exact(txt, old_s23_p1, new_s23_p1, "Section 2.3 comm availability & NWP stress test")

    txt = replace_exact(
        txt,
        r"pins Eq.~\eqref{eq:stage2_q} at the \textbf{rolling two-week buffer maximum ($q_{f,w} \equiv 1.000$)} whenever $\alpha_{f,w} < 2/337 \approx 0.005935$.",
        r"pins Eq.~\eqref{eq:stage2_q} at the \textbf{rolling 336-negative-hour buffer maximum ($q_{f,w} \equiv 1.000$)} whenever $\alpha_{f,w} < 2/337 \approx 0.005935$ (336 valid negative-class hours match 14 calendar days only during zero-event weeks, spanning slightly longer calendar windows during sunny high-event periods when positive hours are excluded from $\mathcal{B}_{f,w}$).",
        "Section 2.3 336-neg-hour buffer",
    )
    txt = replace_exact(
        txt,
        r"single-factor isolation holding the ceiling operator fixed across $\alpha_{\text{nom}} \in \{0.25\%, 0.50\%, 1.0\%, 1.5\%, 2.0\%\}$ for all three scorers ($\mathrm{S_0}$, PV+HU 30F, Full-env.\ 30F) is reported in Supplementary Table~S8.",
        r"single-factor isolation holding the ceiling operator fixed across $\alpha_{\text{nom}} \in \{0.25\%, 0.50\%, 1.0\%, 1.5\%, 2.0\%\}$ and a dense matched-realized-FPR / matched-FA-days audit comparing weekly ACI against unadjusted rolling quantiles across both years appear in Supplementary Tables~S8 and~S8B.",
        "Section 2.3 Table S8B pointer",
    )

    # 7. Section 3.2 & Table 2: integrate Exp A (4F & 25F) + fix Table 2 Peak-P95 footnote
    old_s32 = r"""Under canonical 30-feature dual space-and-time LSO (Low-PV $\to$ High-PV extrapolation, where 74.9\% of test hours exceed training PV-density support), the 3-feature linear baseline gives $\vPlainLRRmse$\,kW $P_{\min}$ RMSE. Expanding linearly to \textbf{all 24 additive non-interaction covariates} yields virtually identical error ($\vAddTwoFourRmse$\,kW, Peak-P95 $61.69$\,kW), trailing the Direct 30F tree ($\vDirRmse$\,kW) and proving that missing additive weather or calendar features do not explain poor linear transfer. Instead, introducing the single bilinear PV--irradiance interaction ($C_{\text{PV}}\cdot I_{\text{GHI}}/1000$) in $\mathrm{S_0}$ cuts $P_{\min}$ RMSE to \textbf{\vSZeroRmse\,kW} (Peak-P95 $28.63$\,kW), capturing \textbf{\vRecFromAddPct\%} of the error reduction from the 24-feature additive linear baseline to the PV+HU residual tree (\textbf{\vPvaRmse\,kW}; \vRecFromPlainPct\% relative to the 3-feature baseline). Adding battery--irradiance terms yields $11.32$\,kW overall ($28.74$\,kW Peak-P95), reflecting inverter capacity vs.\ unobserved state-of-charge saturation."""

    new_s32 = r"""Under canonical 30-feature dual space-and-time LSO (Low-PV $\to$ High-PV extrapolation, where 74.9\% of test hours exceed training PV-density support), the 3-feature linear baseline gives $\vPlainLRRmse$\,kW $P_{\min}$ RMSE. Expanding linearly to \textbf{all 24 additive non-interaction covariates} yields virtually identical error ($\vAddTwoFourRmse$\,kW, Peak-P95 $61.69$\,kW), trailing the Direct 30F tree ($\vDirRmse$\,kW) and showing that missing additive weather or calendar features do not explain poor linear transfer. To isolate the single-term interaction mechanism cleanly from variable selection, we add \emph{only} the bilinear PV--irradiance term ($C_{\text{PV}}\cdot I_{\text{GHI}}/1000$) to each additive baseline without dropping any covariates (Table~\ref{tab:eq37_ablation}): RMSE drops immediately from \vPlainLRRmse\ to \textbf{\vPlainFourRmse\,kW} on 3F $\to$ 4F (\vRecPlainFourPct\% of the gap to PV+HU 30F) and from \vAddTwoFourRmse\ to \textbf{\vAddTwoFiveRmse\,kW} on 24F $\to$ 25F (Peak-P95 $61.69 \to 29.13$\,kW, capturing \textbf{\vRecAddTwoFivePct\%} of the reduction to PV+HU 30F, \textbf{\vPvaRmse\,kW}; invariant to $<0.0001$\,kW across Ridge, OLS, and standardized Ridge in Supplementary Table~S20). Pruning the remaining 22 weakly extrapolating additive covariates in the parsimonious two-term bilinear model $\mathrm{S_0}$ removes an additional $0.31$\,kW of out-of-support linear variance, reaching \textbf{\vSZeroRmse\,kW} (Peak-P95 $28.63$\,kW, \textbf{\vRecFromAddPct\%} total recovery). Adding battery--irradiance terms yields $11.32$\,kW overall ($28.74$\,kW Peak-P95), reflecting inverter capacity vs.\ unobserved state-of-charge saturation."""
    txt = replace_exact(txt, old_s32, new_s32, "Section 3.2 Exp A isolation")

    txt = replace_exact(
        txt,
        r"nonlinear trees genuinely beat both additive linear ($12.53$\,kW 3F; $11.94$\,kW 24F) and bilinear regression ($10.00$\,kW) on in-support $P_{\min}$ RMSE: PV+HU ($8.63$\,kW) and Full-env.\ ($8.65$\,kW) residual trees as well as Direct 30F ($8.83$\,kW) all improve clearly",
        r"adding $C_{\text{PV}}\cdot I_{\text{GHI}}$ to the 24-feature additive baseline cuts in-support $P_{\min}$ RMSE from $11.94$ to \textbf{\vResAddTwoFiveRmse\,kW} (beating two-term $\mathrm{S_0}$ at $10.00$\,kW by $0.74$\,kW; 3F $\to$ 4F drops $12.53 \to \vResPlainFourRmse$\,kW), confirming that the 22 additive covariates add real in-support explanatory power once bilinear physics is present while introducing $+0.31$\,kW extrapolation variance under High-PV shift. Even so, nonlinear trees still lead on in-support RMSE: PV+HU ($8.63$\,kW), Full-env.\ ($8.65$\,kW), and Direct 30F ($8.83$\,kW) all improve over \vResAddTwoFiveRmse\,kW",
        "Section 3.2 Res194 Exp A",
    )

    old_t2_cap = r"\caption{\textbf{Continuous active-power prediction under chronological unseen-substation transfer (Year-1 Low-PV $\to$ Year-2 High-PV, $n = 49$ feeders across 43 unseen substations, 30-feature canonical matrix).} Additive linear expansion from 3 to 24 features leaves error nearly unchanged (\vPlainLRRmse $\to$ \vAddTwoFourRmse\,kW; verified within $<0.0002$\,kW under OLS and standardized Ridge in Supplementary Table~S20), whereas the single bilinear PV--irradiance interaction accounts for \vRecFromAddPct\% of the error reduction to residual tree models. Five-fold overlapping-support (Res194) and 37-feature High-HP sensitivity results appear in Supplementary Tables~S19A and~S3--S4.}"
    new_t2_cap = r"\caption{\textbf{Continuous active-power prediction under chronological unseen-substation transfer (Year-1 Low-PV $\to$ Year-2 High-PV, $n = 49$ feeders across 43 unseen substations, 30-feature canonical matrix).} Additive linear expansion from 3 to 24 features leaves error nearly unchanged (\vPlainLRRmse $\to$ \vAddTwoFourRmse\,kW). Adding only $C_{\mathrm{PV}}\cdot I_{\mathrm{GHI}}$ to the 24-feature model (25F) cuts RMSE to \vAddTwoFiveRmse\,kW (\vRecAddTwoFivePct\% of the reduction to PV+HU 30F; invariant within $<0.0001$\,kW across OLS and standardized Ridge in Supplementary Table~S20), while parsimonious two-term $\mathrm{S_0}$ removes an extra $0.31$\,kW of extrapolation variance (\vSZeroRmse\,kW, \vRecFromAddPct\%). Five-fold overlapping-support (Res194) and 37-feature High-HP sensitivity results appear in Supplementary Tables~S19A and~S3--S4.}"
    txt = replace_exact(txt, old_t2_cap, new_t2_cap, "Table 2 caption")

    txt = replace_exact(
        txt,
        r"Peak-P95 denotes RMSE across each test feeder's top 5\% magnitude hours.",
        r"Peak-P95 denotes RMSE across the test split's top 5\% magnitude hours ($|P_{\min}| \ge Q_{0.95}$), matching Supplementary Note~4.",
        "Table 2 Peak-P95 footnote fix",
    )

    # 8. Section 3.3: fix Additive_LR_24F dual-scorer clarity + 4F/25F Stage-1 restoration + 25/75 policy phrasing
    txt = replace_exact(
        txt,
        r"omitting bilinear $C_{\text{PV}}\cdot I_{\text{GHI}}$ collapses 24-feature additive linear placement to $10.28\%$ ($121.3$\,kW worst P99; $19.24\%$ for 3-feature linear regression; Supplementary Table~S20).",
        r"omitting bilinear $C_{\text{PV}}\cdot I_{\text{GHI}}$ degrades 24-feature additive linear placement to $21.24\%$ under the fixed PV+HU 30F Stage-2 scorer and collapses to $10.28\%$ under its own linear Stage-2 scorer ($121.3$\,kW worst P99; $19.28\%$ fixed / $19.24\%$ own for 3-feature linear), whereas adding only $C_{\text{PV}}\cdot I_{\text{GHI}}$ (25F) restores capture to $31.66\%$ fixed / $31.06\%$ own at $84.5$\,kW worst P99 ($29.55\%$ fixed / $29.18\%$ own for 4F; Supplementary Table~S20).",
        "Section 3.3 Additive_LR_24F dual-scorer clarity",
    )
    txt = replace_exact(
        txt,
        r"By contrast, replacing two-list merging with the \textbf{$T_0$ weighted composite (25/75)} ($w_f = 0.25, w_{\mathrm{P99}} = 0.75$, normalized inside each pool)",
        r"By contrast, replacing two-list merging with the representative \textbf{$T_0$ weighted composite policy (25/75)} ($w_f = 0.25, w_{\mathrm{P99}} = 0.75$, normalized inside each pool)",
        "Section 3.3 25/75 policy phrasing",
    )

    # 9. Section 3.4: Swapped-year temporal-reversal framing
    txt = replace_exact(
        txt,
        r"\subsection{Overlapping-support (Res194) and swapped-year confirmations}" + "\n" + r"Two independent confirmations test whether placement and Stage-2 findings hold beyond the High-PV extrapolation split (Fig.~\ref{fig:clock_attribution}f; Supplementary Tables~S19A--S19C):",
        r"\subsection{Overlapping-support (Res194) validation and swapped-year temporal-reversal check}" + "\n" + r"Two complementary within-fleet checks test whether placement and Stage-2 findings hold beyond the primary High-PV extrapolation split (Fig.~\ref{fig:clock_attribution}f; Supplementary Tables~S19A--S19C):",
        "Section 3.4 heading",
    )
    txt = replace_exact(
        txt,
        r"\item \textbf{Swapped-year independent confirmation (Train Y2 Low-PV $\to$ Test Y1 High-PV, $T_{0,\text{swap}} = 2023\text{-}04\text{-}01$):} On an untouched weather year",
        r"\item \textbf{Swapped-year temporal-reversal check (Train Y2 Low-PV $\to$ Test Y1 High-PV, $T_{0,\text{swap}} = 2023\text{-}04\text{-}01$):} Reversing training and test years across the same regional fleet on an untouched weather year",
        "Section 3.4 swapped-year item",
    )

    # 10. Section 3.5: Fix Holm P <= 0.018 + Communication availability + Exp B ACI vs Rolling Quantile matched comparison
    txt = replace_exact(
        txt,
        r"whereas cross-feeder $\mathrm{S_0}$ and residual trees provide immediate cold-start screening and PV+HU / Full-env.\ 30F cut Year-2 fixed-list FA volume to \vPvaFixFaDays\ / \vFeFixFaDays\,d (\vPvaOwnFaDays\ / \vFeOwnFaDays\,d on own shortlists) with 15--25\% GHI noise tolerance (Supplementary Table~S22).",
        r"whereas cross-feeder $\mathrm{S_0}$ and residual trees cover initial post-installation weeks before local telemetry accumulates and PV+HU / Full-env.\ 30F cut Year-2 fixed-list FA volume to \vPvaFixFaDays\ / \vFeFixFaDays\,d (\vPvaOwnFaDays\ / \vFeOwnFaDays\,d on own shortlists), degrading smoothly under synthetic 15--25\% GHI noise stress tests (Supplementary Table~S22). Notably, unlike the weekly-batch-compatible weather models and feeder-local OLS, the 24-h and 1-h lag baselines require local edge computation or daily/hourly backhaul (Table~\ref{tab:stage2_diag}).",
        "Section 3.5 item 1 cold-start & comm",
    )
    txt = replace_exact(
        txt,
        r"while cutting mean FA days by \textbf{\vSThirteenPrimFaMeanDelta\,d\,yr$^{-1}$} ($P_{\text{Holm}} \le \vSThirteenPrimFaMeanRerPHolm$ across all three scopes; all $\vHolmRerSurv/33$ re-rank Holm survivors in Supplementary Table~S13 are mean FA-day reductions).",
        r"while cutting mean FA days by \textbf{\vSThirteenPrimFaMeanDelta\,d\,yr$^{-1}$} ($P_{\text{Holm}} \le \vSThirteenPrimFaMeanFixPHolm$ across all three scopes: block $<0.001$, fixed-list $\vSThirteenPrimFaMeanFixPHolm$, re-rank $\vSThirteenPrimFaMeanRerPHolm$; all $\vHolmRerSurv/33$ re-rank Holm survivors in Supplementary Table~S13 are mean FA-day reductions).",
        "Section 3.5 Holm 0.018 fix",
    )
    old_s35_i3 = r"""\item \textbf{Finite-buffer degeneracy, ACI drift, and morning onset vs.\ NWP lead time:} Under conservative $\alpha_{\text{nom}} = 0.005$, unadjusted rolling quantiles stay pinned at $q \equiv 1.000$ all year, whereas weekly ACI updates relax $\alpha_{f,w}$ gently after fault-free winter weeks, raising spring capture at $0.57$--$0.60\%$ 24-h FPR ($1.22$--$1.29\%$ daylight FPR; Supplementary Table~S8). Relative to the morning solar onset clock, alerts fire 1--2\,h before a day's first export exceedance on only $\vPreOnsetMinPct$--$\vPreOnsetMaxPct\%$ of event feeder-days (because morning irradiance ramps cross threshold simultaneously with export), even though NWP forecasts issued day-ahead or 1--3\,h ahead flag high-risk days in advance; Stage~2 therefore supports day-ahead/weekly operational screening rather than sub-hourly closed-loop dispatch."""

    new_s35_i3 = r"""\item \textbf{Matched-budget ACI vs.\ rolling-quantile trade-off and morning onset timing:} Dense $\alpha_{\text{nom}} \in [0.1\%, 2.5\%]$ frontier sweeps isolate the separate contributions of weather scoring, rolling-quantile thresholding, and weekly ACI feedback across both Year~2 and swapped Year~1 (Supplementary Tables~S8 and~S8B). At the single nominal point $\alpha_{\text{nom}} = 0.005$ with finite-sample ceiling, unadjusted rolling quantiles remain pinned at $q \equiv 1.000$ ($113$--$195$ FA days, $28.80$--$29.31\%$ capture) whereas ACI relaxes $\alpha_{f,w}$ after fault-free winter weeks ($141$--$209$ FA days, $29.01$--$29.55\%$ capture). Crucially, when both calibrators are compared at \emph{identical realized} 24-h FPR ($0.60\%$, $1.00\%$, $1.50\%$) or \emph{identical total non-event FA days} ($200$--$300$\,d; Supplementary Table~S8B), simpler unadjusted rolling quantiles consistently achieve \textbf{higher pooled capture} than weekly ACI across all three scorers and both years (by $+0.50$--$1.19$\,pp at matched $1.00\%$ FPR and $+1.31$--$2.22$\,pp at matched $200$--$300$ FA days under empirical quantiles; $+1.13$--$1.93$\,pp and $+1.72$--$4.00$\,pp under ceiling quantiles), because ACI's winter-to-spring $\alpha$ relaxation shifts false-alarm budget into shoulder weeks. Conversely, weekly ACI provides two distinct operational benefits: tighter nominal-to-realized FPR calibration ($0.97$--$1.00\%$ realized at $\alpha_{\text{nom}}=1.0\%$ vs.\ $1.55$--$1.62\%$ overshoot for empirical rolling quantiles) and \textbf{lower cross-feeder FPR dispersion} (cutting feeder-level FPR SD by up to $55\%$, e.g.\ $0.087\%$ vs.\ $0.161\%$ on Full-env.\ 30F at matched $1.00\%$ FPR, and trimming worst-feeder max FPR by $0.15$--$0.55$\,pp across both years). Weekly ACI is therefore an explicit risk-equalization choice rather than a dominant capture maximizer. Relative to the morning solar onset clock, alerts fire 1--2\,h before a day's first export exceedance on only $\vPreOnsetMinPct$--$\vPreOnsetMaxPct\%$ of event feeder-days (morning irradiance ramps cross threshold simultaneously with export); Stage~2 therefore supports prospective multi-hour/weekly operational screening (subject to operational day-ahead NWP verification) rather than sub-hourly closed-loop dispatch."""
    txt = replace_exact(txt, old_s35_i3, new_s35_i3, "Section 3.5 item 3 Exp B ACI vs RQ")

    # 11. Table 4 header: add Comm. column (11 -> 12 cols)
    txt = replace_exact(
        txt,
        r"\resizebox{\textwidth}{!}{\begin{tabular}{@{}lrrrrrrrrrr@{}}" + "\n" + r"\toprule" + "\n" +
        r"Scorer / Threshold Regime & AUROC & AUPRC & Rec.@0.6\% & 24h FPR (\%) & Day FPR (\%) & Night (h) & Cap.\ (\%) & FA Mean & P90 (d) & Tot.\ FA (d) \\",
        r"\resizebox{\textwidth}{!}{\begin{tabular}{@{}llrrrrrrrrrr@{}}" + "\n" + r"\toprule" + "\n" +
        r"Scorer / Threshold Regime & Comm. & AUROC & AUPRC & Rec.@0.6\% & 24h FPR (\%) & Day FPR (\%) & Night (h) & Cap.\ (\%) & FA Mean & P90 (d) & Tot.\ FA (d) \\",
        "Table 4 header Comm. column",
    )
    txt = replace_exact(
        txt,
        r"All persistence and local OLS baselines accumulate Year-2 telemetry causally starting \texttt{2024-04-01 00:00 UTC} with zero Year-1 target access; strict post-4-week evaluation ($w \ge 4$, 337\,d) preserves identical ordering.",
        r"Comm.\ column separates central Monday-only weekly-batch compatible methods (\texttt{Weekly}) from lag baselines requiring local edge execution or daily/hourly backhaul (\texttt{Edge/Daily}, \texttt{Edge/1-h}) and retrospective static thresholds (\texttt{Oracle}). All persistence and local OLS baselines accumulate Year-2 telemetry causally starting \texttt{2024-04-01 00:00 UTC} with zero Year-1 target access; strict post-4-week evaluation ($w \ge 4$, 337\,d) preserves identical ordering.",
        "Table 4 footnote Comm. definition",
    )

    # 12. Table 6: fix mixed scorer range (28.90--29.55% -> 29.55--29.58%), distinguish point proximity vs TOST,
    #     reposition 25/75 policy, reposition ACI vs Rolling Quantile, swapped-year temporal reversal
    old_t6_r1 = r"""\textbf{Per-household export frequency} ($\le -1.0$\,kW\,HU$^{-1}$) & Zero-pilot PV density ($C_{\text{PV}}/N_{\text{HU}}$) or bilinear $\mathrm{S_0}$ placement & Matches residual trees within $<1$\,pp under extrapolation (\vPvHuLinCap--\vPvaFixCap\% vs.\ \vPvaOwnCap\%), within $0.1$\,pp in-support on Res194 ($P_{\text{TOST}}<0.001$ at $K=80$), and wins on swapped Year~1. & Leaves higher unmonitored feeder-head P99 ($78.9$--$89.6$\,kW on Hi-49); TOST $\pm 2$\,pp fails on 43 Hi-PV substations (\vTostAPvHu, \vTostBSZero); fitting $\mathrm{S_0}$ requires historical pilot telemetry; additive linear fails without $C_{\text{PV}}\cdot I_{\text{GHI}}$. \\"""

    new_t6_r1 = r"""\textbf{Per-household export frequency} ($\le -1.0$\,kW\,HU$^{-1}$) & Zero-pilot PV density ($C_{\text{PV}}/N_{\text{HU}}$) or bilinear $\mathrm{S_0}$ placement & Observed placement gap vs.\ residual trees is $<1$\,pp under extrapolation under the fixed PV+HU 30F scorer (\vPvaFixCap--\vPvHuPvaCap\% vs.\ \vPvaOwnCap\%, $+0.89$--$+0.92$\,pp), within $0.1$\,pp at $K=80$ on Res194 ($P_{\text{TOST}}<0.001$), and higher on swapped Year~1. & Formal $\pm 2$\,pp TOST equivalence fails on 43 Hi-PV substations (\vTostAPvHu, \vTostBSZero); leaves higher unmonitored P99 ($78.9$--$89.6$\,kW); fitting $\mathrm{S_0}$ requires pilot telemetry; additive linear fails without $C_{\text{PV}}\cdot I_{\text{GHI}}$ ($21.24\%$ fixed / $10.28\%$ own vs.\ $31.66\%$ with $+C_{\text{PV}}\cdot I_{\text{GHI}}$). \\"""
    txt = replace_exact(txt, old_t6_r1, new_t6_r1, "Table 6 row 1 fixed-scorer parity")

    old_t6_r2 = r"""\textbf{Joint frequency + feeder-head export} ($K = 8$--$24$) & $T_0$ weighted composite (25/75; or $T_0$ rank 25/75) & Weakly dominates installed PV capacity in \textbf{\vTZeroDomMin--\vTZeroDomMax\%} cluster (\textbf{\vTZeroSubEightyMin--\vTZeroSubEightyMax\%} sub-80\%) draws across $K=8$--$24$ ($K=20$: $64.7$ vs.\ $67.8$\,kW, \vTZeroWtdCap\% vs.\ \vPvKwLinCap\%, \vTZeroWtdFaDays\ vs.\ \vPvKwLinFaDays\ FA days; confirmed on Res194 $K=20$). & Tapers at $K=28$ (\vTZeroDomKTwoEight\% / \vTZeroSubEightyKTwoEight\%, FA \vKTwoEightTZeroFa\ vs.\ \vKTwoEightPvFa\,d) and Res194 $K=40$ (\vResFortyDom\% / \vResFortySubEighty\%); min--max is outlier-sensitive at swapped $K=12$ (use rank variant); reverses on Moderate-PV disjoint substations ($n=31$, $19.6$ vs.\ $33.5$\,kW; PV kW also leads raw $I_{\max}$/$S$). \\"""

    new_t6_r2 = r"""\textbf{Joint frequency + feeder-head export} ($K = 8$--$24$) & Representative $T_0$ weighted policy (25/75; or rank 25/75) & Weakly dominates installed PV capacity in \textbf{\vTZeroDomMin--\vTZeroDomMax\%} cluster (\textbf{\vTZeroSubEightyMin--\vTZeroSubEightyMax\%} sub-80\%) draws across $K=8$--$24$ ($K=20$: $64.7$ vs.\ $67.8$\,kW, \vTZeroWtdCap\% vs.\ \vPvKwLinCap\%, \vTZeroWtdFaDays\ vs.\ \vPvKwLinFaDays\ FA days; reproduced on Res194 $K=20$). & Policy choice rather than unique optimum (Table~S22); tapers at $K=28$ (\vTZeroDomKTwoEight\% / \vTZeroSubEightyKTwoEight\%) and Res194 $K=40$; min--max is outlier-sensitive at swapped $K=12$ (use rank variant); reverses on Moderate-PV disjoint substations ($n=31$, $19.6$ vs.\ $33.5$\,kW; PV kW leads raw $I_{\max}$/$S$). \\"""
    txt = replace_exact(txt, old_t6_r2, new_t6_r2, "Table 6 row 2 25/75 policy")

    old_t6_r3 = r"""\textbf{Prospective Stage-2 operational screening} & Cross-feeder $\mathrm{S_0}$ / PV+HU 30F (cold-start) or post-meter local OLS $+$ daylight-gated ACI & Daylight-gated weekly ACI ($0$\,h night FP) keeps 24-h FPR at \vConFprRange, beating daylight climatology (\vClimCap\%), clear-sky (\vClrSkyCap\%), and NWP 24-h persistence (\vNwpPersCap\%); local OLS matches $\mathrm{S_0}$ post-warmup (\vOlsCap\%, \vOlsFaDays\,d) and PV+HU 30F cuts Y2 FA days to \vPvaFixFaDays\,d. & Archived 1--3\,h ICON-D2 weather is a near-nowcast upper bound; 1--2\,h pre-onset alerts occur on only $\vPreOnsetMinPct$--$\vPreOnsetMaxPct\%$ of event days; large Y2 residual-tree FA savings shrink in swapped Year~1 (fixed list $\vSwLinFaDays \to \vSwPvaFaDays/\vSwFeFaDays$\,d; Full-env.\ 30F own-list $195$--$201$\,d vs.\ $\vSwOlsFaDays$\,d for zero-registry local OLS). \\"""

    new_t6_r3 = r"""\textbf{Prospective Stage-2 operational screening} & Cross-feeder $\mathrm{S_0}$ / PV+HU 30F (initial weeks) or post-meter local OLS $+$ daylight-gated rolling quantile / ACI & Weekly-batch-compatible weather models ($0$\,h night FP) beat climatology (\vClimCap\%) and persistence; local OLS matches $\mathrm{S_0}$ post-warmup (\vOlsCap\%, \vOlsFaDays\,d) and PV+HU 30F cuts Y2 FA days to \vPvaFixFaDays\,d. Rolling quantiles maximize pooled capture ($+0.5$--$2.2$\,pp at matched FPR/FA); ACI equalizes per-feeder FPR dispersion (Table~S8B). & Archived 1--3\,h ICON-D2 $+$ synthetic 15--25\% noise is a stress test, not archived day-ahead NWP; 24-h/1-h lags require edge/daily telemetry; 1--2\,h pre-onset alerts occur on $\vPreOnsetMinPct$--$\vPreOnsetMaxPct\%$ of event days; Y2 residual-tree FA savings shrink in swapped Year~1 ($\vSwLinFaDays \to \vSwPvaFaDays/\vSwFeFaDays$\,d). \\"""
    txt = replace_exact(txt, old_t6_r3, new_t6_r3, "Table 6 row 3 ACI vs RQ & comm")

    # 13. Discussion & Conclusion: align all claims cleanly (Exp A, Exp B, Major 1-4)
    old_disc1 = r"""First, our 3-feature and 24-feature additive linear ablations alongside five-fold overlapping-support (Res194) cross-validation reconcile this study with Treutlein et al.~\cite{treutlein2025pseudo}: additive linear regression without the bilinear $C_{\text{PV}}\cdot I_{\text{GHI}}$ interaction loses severely to GBDTs even with all 24 covariates (\vAddTwoFourRmse\ vs.\ \vDirRmse\,kW under extrapolation, invariant to feature standardization), and nonlinear trees indeed outperform bilinear $\mathrm{S_0}$ on continuous $P_{\min}$ RMSE when training and test PV support overlap ($8.63$--$8.83$ vs.\ $10.00$\,kW on Res194). Yet for \emph{fixed-budget top-$K$ placement}, zero-pilot PV density and two-term bilinear physics match residual GBDTs within $< 1$\,pp under extrapolation, within $0.1$\,pp in-support across 116 substations, and outperform residual GBDTs on the swapped weather year."""

    new_disc1 = r"""First, our single-term bilinear ablations (3F $\to$ 4F and 24F $\to$ 25F) alongside five-fold overlapping-support (Res194) cross-validation reconcile this study with Treutlein et al.~\cite{treutlein2025pseudo}: additive linear regression without $C_{\text{PV}}\cdot I_{\text{GHI}}$ loses severely to GBDTs even with all 24 covariates (\vAddTwoFourRmse\ vs.\ \vDirRmse\,kW under extrapolation, invariant to feature standardization), whereas adding that single bilinear term recovers \vRecAddTwoFivePct\% of the extrapolation gap (\vAddTwoFiveRmse\,kW) and cuts in-support Res194 error to \vResAddTwoFiveRmse\,kW (beating two-term $\mathrm{S_0}$ at $10.00$\,kW, while pruning weak covariates saves $0.31$\,kW under High-PV extrapolation). Although nonlinear trees still achieve the lowest in-support RMSE ($8.63$--$8.83$\,kW on Res194), for \emph{fixed-budget top-$K$ placement} observed residual-tree gains over zero-pilot PV density and bilinear physics stay below $1$\,pp under extrapolation ($+0.89$ and $+0.92$\,pp under a fixed Stage-2 scorer, without establishing formal $\pm 2.0$\,pp TOST equivalence on 43 substations), meet formal equivalence at $K=80$ on Res194 ($P_{\text{TOST}}<0.001$), and reverse in favor of $\mathrm{S_0}$ in the swapped-year temporal-reversal check."""
    txt = replace_exact(txt, old_disc1, new_disc1, "Discussion para 1")

    txt = replace_exact(
        txt,
        r"whereas severity-weighted scalarization ($T_0$ weighted 25/75) achieves \vTZeroDomMin--\vTZeroDomMax\% cluster (\vTZeroSubEightyMin--\vTZeroSubEightyMax\% deduplicated sub-80\%) weak Pareto dominance over installed-PV ranking across $K = 8$--$24$ on High-PV 49.",
        r"whereas a representative severity-prioritised policy ($T_0$ weighted 25/75) achieves \vTZeroDomMin--\vTZeroDomMax\% cluster (\vTZeroSubEightyMin--\vTZeroSubEightyMax\% deduplicated sub-80\%) weak Pareto dominance over installed-PV ranking across $K = 8$--$24$ on High-PV 49 (with $w_f \in [0, 1]$ serving as an explicit DSO policy knob rather than a single data-derived optimum).",
        "Discussion para 2 25/75 policy",
    )

    old_disc3 = r"""Third, uniform physical daylight gating ($0$\,h nighttime FP) and Stage-2 baseline decoupling clarify the operational role of weather forecasts versus local post-meter regression. Astronomical clear-sky 24-h persistence ($I_{\text{clr},t}/I_{\text{clr},t-24} \approx 1$, zero NWP) captures only \vClrSkyCap\% of events because clear-day buffer maxima miscalibrate cloudy transitions, and NWP irradiance-scaled 24-h persistence reaches \vNwpPersCap\%. Once post-installation telemetry accumulates, zero-registry weekly-refitted feeder-local OLS achieves top discrimination (AUROC \vOlsAuroc\ in Year~2, \vSwOlsAuroc\ in Year~1) and matches bilinear $\mathrm{S_0}$ on capture and alert volume without requiring DER registry updates; cross-feeder $\mathrm{S_0}$ and PV+HU 30F complement local OLS by providing cold-start screening during Stage~1 and initial deployment weeks and by trimming Year-2 FA days to \vPvaFixFaDays\,d (while Full-env.\ 30F exhibits year-to-year FA instability in swapped Year~1)."""

    new_disc3 = r"""Third, separating scoring models, communication constraints, and calibration rules clarifies Stage-2 deployment choices. Under central Monday-only weekly uploads, 24-h and 1-h lag baselines are infeasible without local edge compute or daily/hourly backhaul; even with edge availability, astronomical clear-sky 24-h persistence ($I_{\text{clr},t}/I_{\text{clr},t-24} \approx 1$, zero NWP) captures only \vClrSkyCap\% of events and NWP-scaled 24-h persistence reaches \vNwpPersCap\%. Among weekly-batch-compatible methods, zero-registry feeder-local OLS achieves top discrimination (AUROC \vOlsAuroc\ in Year~2, \vSwOlsAuroc\ in Year~1) and matches $\mathrm{S_0}$ once local telemetry accumulates, while cross-feeder $\mathrm{S_0}$ and PV+HU 30F cover initial post-installation weeks and trim Year-2 FA days to \vPvaFixFaDays\,d (though savings narrow in swapped Year~1). Crucially, matched-realized-FPR and matched-FA-days comparisons (Supplementary Table~S8B) show that simple rolling quantiles yield $+0.5$--$2.2$\,pp higher pooled capture than weekly ACI across both years, whereas weekly ACI is preferred specifically when operators prioritise nominal FPR tracking and cross-feeder FPR parity (cutting feeder-level FPR SD by up to $55\%$)."""
    txt = replace_exact(txt, old_disc3, new_disc3, "Discussion para 3 comm & ACI vs RQ")

    txt = replace_exact(
        txt,
        r"Third, archived 1--3\,h ICON-D2 runs omit issuance timestamps and represent a near-nowcast bound suitable for daily/weekly screening rather than sub-hourly control.",
        r"Third, archived 1--3\,h ICON-D2 runs omit issuance timestamps and represent a near-nowcast bound; although our synthetic 15--25\% GHI noise stress test probes forecast-error sensitivity, true operational day-ahead NWP forecasts remain to be validated directly.",
        "Discussion limitation 3 NWP",
    )

    old_conc = r"""Across a deterministic leave-substation-out audit of 200 German LV feeders (121 substations; 194 residential circuits) spanning high-PV extrapolation, overlapping-support five-fold cross-validation, and swapped-year confirmation, three engineering conclusions hold within single-DSO active-power bounds: (i) expanding additive linear regression from 3 to 24 covariates leaves unseen-substation error virtually unchanged (\vPlainLRRmse\ vs.\ \vAddTwoFourRmse\,kW), whereas one bilinear PV--irradiance interaction captures \vRecFromAddPct\% of the reduction to tree residuals (\vPvaRmse\,kW), and simple PV-density and bilinear rules match tree placement within $< 1$\,pp under extrapolation and $0.1$\,pp in-support; (ii) a severity-weighted static composite ranker ($25/75$) weakly Pareto-dominates installed-PV ranking in \vTZeroDomMin--\vTZeroDomMax\% of cluster-bootstrap draws (\vTZeroSubEightyMin--\vTZeroSubEightyMax\% under deduplicated 80\% subsampling) across budgets $K = 8$--$24$ before tapering at $K = 28$ and reversing on Moderate-PV disjoint substations; and (iii) under daylight-gated weekly ACI screening ($0$\,h nighttime false positives), weather-conditioned models maintain \vConFprRange\ pooled 24-h FPR and beat daylight climatology, clear-sky persistence, and NWP-scaled 24-h persistence, while post-meter local OLS provides a strong registry-free operational baseline and PV registry currency drives a \vExpFourPvaUpdDelta\,kW post-upgrade high-irradiance RMSE shift (unadjusted $P = 0.047$, Holm-adjusted $P = \vExpFourPvaPHolm$ across 21 substations)."""

    new_conc = r"""Across a deterministic leave-substation-out audit of 200 German LV feeders (121 substations; 194 residential circuits) spanning high-PV extrapolation, overlapping-support five-fold cross-validation, and a swapped-year temporal-reversal check, three engineering conclusions hold within single-DSO active-power bounds: (i) expanding additive linear regression from 3 to 24 covariates leaves unseen-substation error virtually unchanged (\vPlainLRRmse\ vs.\ \vAddTwoFourRmse\,kW), whereas adding only $C_{\mathrm{PV}}\cdot I_{\mathrm{GHI}}$ recovers \vRecAddTwoFivePct\% of the reduction to residual trees (\vAddTwoFiveRmse\ vs.\ \vPvaRmse\,kW; two-term $\mathrm{S_0}$ reaches \vSZeroRmse\,kW, \vRecFromAddPct\%), and observed tree placement gains over PV-density and bilinear rules stay below $1$\,pp under extrapolation (without formal $\pm 2.0$\,pp TOST equivalence on 43 substations; formally equivalent at $K=80$ on Res194); (ii) a representative severity-prioritised policy ($25/75$) weakly Pareto-dominates installed-PV ranking in \vTZeroDomMin--\vTZeroDomMax\% of cluster-bootstrap draws (\vTZeroSubEightyMin--\vTZeroSubEightyMax\% under deduplicated 80\% subsampling) across $K = 8$--$24$ before tapering at $K = 28$ and reversing on Moderate-PV disjoint substations; and (iii) under daylight-gated weekly screening ($0$\,h nighttime false positives), weekly-batch-compatible weather models and post-meter local OLS outperform climatology and persistence baselines, simpler rolling quantiles yield $+0.5$--$2.2$\,pp higher pooled capture than weekly ACI at matched realized false-alarm budgets whereas ACI reduces cross-feeder FPR dispersion, and PV registry currency drives a \vExpFourPvaUpdDelta\,kW post-upgrade high-irradiance RMSE shift (unadjusted $P = 0.047$, Holm-adjusted $P = \vExpFourPvaPHolm$ across 21 substations)."""
    txt = replace_exact(txt, old_conc, new_conc, "Conclusion")

    # Code availability & Appendix A: reference 25_run_v36_targeted_ablations.py and Table S8B
    txt = replace_exact(
        txt,
        r"(\texttt{17\_run\_v34\_canonical.py}, \texttt{18\_run\_v34\_confirmations\_and\_\allowbreak exp4.py})",
        r"(\texttt{17\_run\_v34\_canonical.py}, \texttt{18\_run\_v34\_confirmations\_and\_\allowbreak exp4.py}, \texttt{25\_run\_v36\_targeted\_ablations.py})",
        "Code availability scripts",
    )
    txt = replace_exact(
        txt,
        r"and Supplementary Tables~S1A--S23.",
        r"and Supplementary Tables~S1A--S23 (including Table~S8B matched-FPR/FA-days ACI vs.\ rolling-quantile audit).",
        "Appendix A Table S8B mention",
    )

    (BASE / "main_v36_segan.tex").write_text(txt, encoding="utf-8")


def build_si_v36() -> None:
    txt = (BASE / "Supplementary_Information_v35_SEGAN.tex").read_text(encoding="utf-8")

    # Versioned paths v35 -> v36
    txt = txt.replace("generated_tables_v35/v35_scalars", "generated_tables_v36/v36_scalars")
    txt = txt.replace("generated_tables_v35/", "generated_tables_v36/")
    txt = txt.replace("_v35_", "_v36_")
    txt = txt.replace(r"\bibliography{references_v35,references_si_v35}", r"\bibliography{references_v36,references_si_v36}")
    txt = txt.replace(r"verify\_all\_v35.py", r"verify\_all\_v36.py")

    # Contents line
    txt = replace_exact(
        txt,
        r"daylight-gated three-scorer ACI vs.\ RollingQuantile Table~S8,",
        r"daylight-gated three-scorer ACI vs.\ RollingQuantile Tables~S8 and~S8B (matched realized FPR/FA-days),",
        "SI Contents S8B",
    )
    txt = replace_exact(
        txt,
        r"38-CSV MD5 manifest Table~S21,",
        r"\vNumCsvFiles-CSV MD5 manifest Table~S21,",
        "SI Contents CSV count",
    )

    # Note 2: add 4F/25F models & 25/75 policy framing
    txt = replace_exact(
        txt,
        r"\texttt{Additive\_LR\_24F} fits all 24 non-interaction features (\texttt{CAL\_WEATHER} $+$ \texttt{DER\_STATIC} $+$ \texttt{EXTRA\_DSO\_COLS}, excluding \texttt{PHYS\_INTER});",
        r"\texttt{Plain\_LR\_3F+PVxGHI} (4F) adds only \texttt{pv\_x\_irr} to \texttt{Plain\_LR}; \texttt{Additive\_LR\_24F} fits all 24 non-interaction features (\texttt{CAL\_WEATHER} $+$ \texttt{DER\_STATIC} $+$ \texttt{EXTRA\_DSO\_COLS}, excluding \texttt{PHYS\_INTER}); \texttt{Additive\_LR\_24F+PVxGHI} (25F) adds only \texttt{pv\_x\_irr} to \texttt{Additive\_LR\_24F} to isolate single-term interaction physics from variable parsimony;",
        "SI Note 2 4F/25F",
    )
    txt = replace_exact(
        txt,
        r"\texttt{T0\_Weighted\_\allowbreak 25f\_75p99} combines min--max normalized $\tilde{F}_f(T_0)$ (weight $w_f=0.25$) and $\tilde{E}_{99,f}(T_0)$ ($1-w_f=0.75$) derived from Year-1 $\mathrm{S_0}$ predictions (audited across censored raw Low-PV, non-censored Low-PV Q90 solar tail, Year-1 \texttt{Res194} five-fold LSO CV, and full Year-2 $w_f \in [0,1]$ in Table~S22);",
        r"\texttt{T0\_Weighted\_\allowbreak 25f\_75p99} is a representative severity-prioritised operating policy combining min--max normalized $\tilde{F}_f(T_0)$ ($w_f=0.25$) and $\tilde{E}_{99,f}(T_0)$ ($1-w_f=0.75$) derived from Year-1 $\mathrm{S_0}$ predictions (separating meter-free Low-PV training checks, retrospective Year-1 \texttt{Res194} OOF diagnostics, and operator-chosen policy weights across $w_f \in [0,1]$ in Table~S22);",
        "SI Note 2 25/75 policy",
    )

    # Note 3: FIX 14-day block arithmetic! (24*14+1 != 351 -> 24 blocks of 14 d + 15-d final block = 25*14+1 = 351 d)
    txt = replace_exact(
        txt,
        r"In 14-day block bootstrap resampling over the 351 post-warmup days, 25 calendar blocks are formed (24 blocks of 14\,d plus 1 remainder day on block 24; 7-d uses 50 blocks $+1$\,d; 28-d uses 12 blocks $+15$\,d; Table~S22).",
        r"In 14-day block bootstrap resampling over the 351 post-warmup days, 25 calendar blocks are formed (24 blocks of 14\,d plus a 15-day final block, i.e., $25 \times 14 + 1 = 351$\,d; similarly 7-d uses 49 blocks of 7\,d plus an 8-day final block [$50 \times 7 + 1 = 351$\,d], and 28-d uses 11 blocks of 28\,d plus a 43-day final block [$12 \times 28 + 15 = 351$\,d]; Table~S22).",
        "SI Note 3 14-day block arithmetic fix",
    )

    # Table S1A script pipeline
    txt = replace_exact(
        txt,
        r"\texttt{18\_run\_v34\_confirmations\_and\_exp4.py} $\to$ \texttt{19/20/21\_generate\_*\_v34.py} $\to$ \texttt{verify\_all\_v36.py}.",
        r"\texttt{18\_run\_v34\_confirmations\_and\_exp4.py} $\to$ \texttt{25\_run\_v36\_targeted\_ablations.py} $\to$ \texttt{26\_build\_v36\_submission.py} $\to$ \texttt{verify\_all\_v36.py}.",
        "SI Table S1A pipeline",
    )

    # Insert Table S8B right after Table S8 (inside landscape)
    s8_end = r"""\csname @@input\endcsname "generated_tables_v36/table_s8_v36_30f_rows.tex"
\end{longtable}}"""
    s8b_block = s8_end + "\n\n" + r"""\clearpage
\addtocounter{table}{-1}
\renewcommand{\thetable}{S8B}
{\scriptsize
\setlength{\tabcolsep}{3.8pt}
\begin{longtable}{@{}lllrrrrrrrr@{}}
\caption{\textbf{| Matched realized-FPR and matched total-FA-days comparison of \texttt{WeeklyBatch\_ACI} vs.\ \texttt{RollingQuantile\_NoACI} across dense $\alpha_{\text{nom}} \in [0.1\%, 2.5\%]$ sweeps on Year-2 High-PV 49 and Swapped Year-1 High-PV 49 (Fixed $\mathrm{S_0}$ Top-20, daylight-gated, $0$\,h night FP)}}
\label{tab:s8b_matched_aci_rq}\\
\toprule
Scorer & Matched Axis & Rule & ACI Cap.\ (\%) & RQ Cap.\ (\%) & $\Delta$Cap.\ (pp) & ACI FA (d) & RQ FA (d) & FPR SD (ACI/RQ, \%) & Max FPR (ACI/RQ, \%) & $\Delta$SD (\%) \\
\midrule
\endfirsthead
\multicolumn{11}{l}{\footnotesize\textbf{Supplementary Table S8B (continued) |} Matched realized-FPR and matched-FA-days comparison of ACI vs.\ Rolling Quantile} \\
\toprule
Scorer & Matched Axis & Rule & ACI Cap.\ (\%) & RQ Cap.\ (\%) & $\Delta$Cap.\ (pp) & ACI FA (d) & RQ FA (d) & FPR SD (ACI/RQ, \%) & Max FPR (ACI/RQ, \%) & $\Delta$SD (\%) \\
\midrule
\endhead
\midrule
\multicolumn{11}{r}{\footnotesize\textit{Continued on next page}} \\
\endfoot
\bottomrule
\endlastfoot
\csname @@input\endcsname "generated_tables_v36/table_s8b_v36_aci_vs_rq_matched.tex"
\end{longtable}}
\noindent\footnotesize Note: Interpolated along the monotone empirical frontier generated over 18 nominal levels $\alpha_{\text{nom}} \in [0.001, 0.025]$ (\texttt{results\_v36/v36\_expB\_aci\_vs\_rq\_dense\_frontier.csv}; 20 monitored feeders on Fixed $\mathrm{S_0}$ Top-20). Across all three scorers and both years, unadjusted rolling quantiles yield higher pooled capture ($\Delta\text{Cap.} < 0$) at matched realized 24-h FPR or matched total FA days, whereas weekly ACI consistently lowers cross-feeder FPR standard deviation ($\Delta\text{SD} < 0$) and worst-feeder maximum FPR.
\renewcommand{\thetable}{S\arabic{table}}"""
    txt = replace_exact(txt, s8_end, s8b_block, "Insert Table S8B")

    # Note 5: add v36 targeted additions
    txt = replace_exact(
        txt,
        r"Release \texttt{v34.0} consolidates all experiments under one deterministic execution pipeline (LightGBM row-wise deterministic execution across four threads, seed 42, \vNumCsvFiles\ output CSVs verified by MD5 manifest)",
        r"Release \texttt{v36.0} consolidates the canonical \texttt{v34.0} pipeline (\vNumCsvVThreeFour\ CSVs in \texttt{results\_v34/}) plus targeted single-term bilinear and matched-FPR calibration ablations (\vNumCsvVThreeSix\ CSVs in \texttt{results\_v36/}; \vNumCsvFiles\ MD5-verified CSVs total; LightGBM row-wise deterministic execution across four threads, seed 42)",
        "SI Note 5 v36 consolidation",
    )

    # Table S19C caption: temporal-reversal robustness check
    txt = replace_exact(
        txt,
        r"\caption{\textbf{| Daylight-gated Swapped-Year Independent Confirmation (Train Year-2 Low-PV 86 $\to$ Test Year-1 High-PV 49,",
        r"\caption{\textbf{| Daylight-gated Swapped-Year Temporal-Reversal Robustness Check (Train Year-2 Low-PV 86 $\to$ Test Year-1 High-PV 49,",
        "SI Table S19C caption",
    )

    # Table S20 caption: add 4F & 25F
    txt = replace_exact(
        txt,
        r"linear baselines including Additive LR 24F,",
        r"linear baselines including 3F/4F and 24F/25F $+ C_{\mathrm{PV}}\cdot I_{\mathrm{GHI}}$ isolation,",
        "SI Table S20 caption",
    )

    # Table S21 caption: results_v34/ + results_v36/
    txt = replace_exact(
        txt,
        r"\caption{\textbf{| Deterministic output CSV provenance and verified MD5 checksum manifest (\vNumCsvFiles\ canonical data files in \texttt{results\_v34/})}}",
        r"\caption{\textbf{| Deterministic output CSV provenance and verified MD5 checksum manifest (\vNumCsvVThreeFour\ canonical files in \texttt{results\_v34/} $+$ \vNumCsvVThreeSix\ targeted ablation files in \texttt{results\_v36/}; \vNumCsvFiles\ total)}}",
        "SI Table S21 caption",
    )

    # Table S22 caption: synthetic NWP noise & policy sensitivity
    txt = replace_exact(
        txt,
        r"and Stage-2 day-ahead NWP GHI noise stress test ($\sigma_{\text{GHI}} \in \{0.00, 0.15, 0.25\}$)}}",
        r"and Stage-2 synthetic multiplicative GHI noise stress test ($\sigma_{\text{GHI}} \in \{0.00, 0.15, 0.25\}$)}}",
        "SI Table S22 caption",
    )

    (BASE / "Supplementary_Information_v36_SEGAN.tex").write_text(txt, encoding="utf-8")


def build_cover_letter_v36() -> None:
    txt = (BASE / "Cover_Letter_SEGAN_v35.tex").read_text(encoding="utf-8")
    txt = txt.replace("generated_tables_v35/v35_scalars", "generated_tables_v36/v36_scalars")
    txt = txt.replace("December 17, 2026", "December 18, 2026")

    txt = replace_exact(
        txt,
        r"Introducing the single bilinear PV--irradiance interaction term ($C_{\mathrm{PV}}\cdot I_{\mathrm{GHI}}$) accounts for \vRecFromAddPct\% of the reduction to 30-feature residual trees (\vAddTwoFourRmse\ $\rightarrow$ \vSZeroRmse\ $\rightarrow$ \vPvaRmse\,kW), while simple PV-density and bilinear rules match residual-tree Stage-1 placement within $<1$ percentage point under extrapolation and $0.1$ percentage point in overlapping five-fold cross-validation.",
        r"Adding only the single bilinear PV--irradiance term ($C_{\mathrm{PV}}\cdot I_{\mathrm{GHI}}$) to the 24-feature additive model lowers RMSE to \vAddTwoFiveRmse\,kW (\vRecAddTwoFivePct\% of the reduction to 30-feature residual trees, \vPvaRmse\,kW), while parsimonious two-term $\mathrm{S_0}$ removes an extra $0.31$\,kW of extrapolation variance (\vSZeroRmse\,kW, \vRecFromAddPct\%). Under a fixed Stage-2 scorer, observed residual-tree Stage-1 placement gains over PV-density and bilinear rules remain below $1$ percentage point under extrapolation ($+0.89$ and $+0.92$\,pp, though formal $\pm 2.0$\,pp equivalence is not established on 43 substations; formal equivalence is supported at $K=80$ on Res194).",
        "Cover letter item 1",
    )
    txt = replace_exact(
        txt,
        r"A severity-weighted static composite score ($w_f=0.25, w_{\mathrm{P99}}=0.75$) achieves",
        r"A representative severity-prioritised policy ($w_f=0.25, w_{\mathrm{P99}}=0.75$) achieves",
        "Cover letter item 2",
    )
    txt = replace_exact(
        txt,
        r"Under uniform physical daylight gating ($0$\,h nighttime false positives across all scorers), weekly ACI calibration maintains \vConFprRange\ pooled 24-h false-positive rates across 15 pipelines, outperforming daylight climatology (\vClimCap\%), astronomical clear-sky persistence (\vClrSkyCap\%), and irradiance-scaled 24-h persistence (\vNwpPersCap\%). While causal post-meter feeder-local ordinary least squares matches bilinear $\mathrm{S_0}$ after warmup (\vOlsCap\%, \vOlsFaDays\ vs.\ \vLinFaDays\ false-alarm days in Year~2), cross-feeder models provide cold-start screening and residual trees cut Year-2 cohort false-alarm days to \vFeFixFaDays--\vPvaFixFaDays\ on a fixed shortlist (with swapped-year sensitivity transparently reported).",
        r"Under uniform physical daylight gating ($0$\,h nighttime false positives across all scorers) and explicit separation of weekly-batch-compatible vs.\ edge/daily telemetry methods, weather-conditioned models outperform daylight climatology (\vClimCap\%) and persistence baselines. Matched-false-alarm comparisons clarify that simpler rolling quantiles achieve $+0.5$--$2.2$\,pp higher pooled capture than weekly ACI, whereas ACI tightens nominal false-positive tracking and cuts cross-feeder dispersion. Causal post-meter feeder-local ordinary least squares matches $\mathrm{S_0}$ after warmup (\vOlsCap\%, \vOlsFaDays\ vs.\ \vLinFaDays\ false-alarm days in Year~2), while cross-feeder models cover initial post-installation weeks and residual trees cut Year-2 cohort false-alarm days to \vFeFixFaDays--\vPvaFixFaDays\ on a fixed shortlist (with swapped-year temporal-reversal boundaries transparently reported).",
        "Cover letter item 3",
    )

    (BASE / "Cover_Letter_SEGAN_v36.tex").write_text(txt, encoding="utf-8")


def compile_latex(stem: str, use_bibtex: bool = True) -> None:
    pdflatex = r"C:\texlive\2026\bin\windows\pdflatex.exe"
    bibtex = r"C:\texlive\2026\bin\windows\bibtex.exe"

    subprocess.run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"], cwd=BASE, check=True, stdout=subprocess.DEVNULL)
    if use_bibtex:
        subprocess.run([bibtex, stem], cwd=BASE, check=True, stdout=subprocess.DEVNULL)
    subprocess.run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"], cwd=BASE, check=True, stdout=subprocess.DEVNULL)
    subprocess.run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"], cwd=BASE, check=True, stdout=subprocess.DEVNULL)


def main() -> None:
    print("[v36] Building tables, macros, figures, bib, highlights, and TeX sources ...")
    build_tables_v36()
    copy_figures_and_bib_v36()
    build_main_v36()
    build_si_v36()
    build_cover_letter_v36()

    print("[v36] Compiling main_v36_segan.pdf ...")
    compile_latex("main_v36_segan", use_bibtex=True)
    print("[v36] Compiling Supplementary_Information_v36_SEGAN.pdf ...")
    compile_latex("Supplementary_Information_v36_SEGAN", use_bibtex=True)
    print("[v36] Compiling Cover_Letter_SEGAN_v36.pdf ...")
    compile_latex("Cover_Letter_SEGAN_v36", use_bibtex=False)

    for pdf in ["main_v36_segan.pdf", "Supplementary_Information_v36_SEGAN.pdf", "Cover_Letter_SEGAN_v36.pdf"]:
        p = BASE / pdf
        print(f"Compiled {p.name}: {p.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
