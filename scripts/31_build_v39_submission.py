#!/usr/bin/env python3
r"""
P09 v39 Submission Freeze — Non-Destructive Build Implementing Codex Turn 5 & Turn 6 Upgrades:
  1. Positive Decision-Oriented Title & Narrative Reframe ("Where Model Complexity Pays Off"):
     "Decision-Oriented Meter Placement and Reverse-Flow Screening in High-Photovoltaic
      Low-Voltage Networks Under Fixed Budgets"
  2. Explicit Statistical Distinctions:
     - Superiority vs. equivalence (TOST +/-2.0 pp): High-PV 49 extrapolation (+0.89/+0.92 pp)
       is statistically inconclusive (neither superiority nor +/-2.0 pp equivalence established),
       contrasted with Res194 K=80 (P_TOST < 0.001), K=40 (P_TOST = 0.021), K=20 (P_TOST = 0.215).
     - Holm-supported gains (mean FA-day reductions, all 5/33 re-rank survivors, P_Holm <= 0.015)
       vs. directionally large but multiplicity-uncertain capture gain (+8.29 pp, P_Holm = 0.097).
  3. Three Targeted Deterministic Diagnostics (results_v39/, Tables S24-S26):
     - Exp C (Table S24): Budget coverage K/N (~50% threshold), cohort structural heterogeneity
       (2.0% vs. 35.5% zero-censored F_f(T0)), and exact worst-unmonitored feeder rank-crossover
       explaining High-PV K=8-24 dominance, K=28 tapering, and ModPV Disj-31 K=16 reversal.
     - Exp D (Table S25): Pure feeder-local OLS without week-0 S0 fallback, tau_init, or N_HU
       normalization (feeder-mean AUROC 0.980-0.981; cold-start blind weeks 0-1 + modest FPR uptick).
     - Exp E (Table S26): Short-duration 1-min excursion vs. sustained (>=15-min, >=30-min) and
       60-min hourly-mean reverse-flow sensitivity (all core placement & Stage-2 findings persist).
  4. Upgraded 6-Stage DSO Decision Matrix (Main Table 6) + Concrete 3-Scenario Value Quantification.
  5. Updated 46-CSV MD5 Manifest (38 v34 + 4 v36 + 4 v39), Abstract <= 250 words, Highlights <= 85 chars.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
V39_RES = BASE / "results_v39"
TBL38 = BASE / "generated_tables_v38"
TBL39 = BASE / "generated_tables_v39"
FIG38 = BASE / "figures_v38"
FIG39 = BASE / "figures_v39"

NEW_TITLE = (
    "Decision-Oriented Meter Placement and Reverse-Flow Screening "
    "in High-Photovoltaic Low-Voltage Networks Under Fixed Budgets"
)
OLD_TITLE = (
    "Quantifying Reverse-Flow Frequency, Feeder-Head Export, and False-Alarm Trade-Offs "
    "Under Fixed Meter Budgets in High-Photovoltaic Low-Voltage Grids"
)


def replace_exact(txt: str, old: str, new: str, label: str) -> str:
    assert old in txt, f"[MISSING TARGET] {label}:\n{old[:320]}"
    return txt.replace(old, new, 1)


def tex_esc(s: str) -> str:
    return s.replace("_", r"\_")


def generate_v39_tables_and_scalars() -> None:
    TBL39.mkdir(parents=True, exist_ok=True)
    for fp in sorted(TBL38.glob("*.tex")):
        new_name = fp.name.replace("_v38_", "_v39_").replace("v38_scalars.tex", "v39_scalars.tex")
        (TBL39 / new_name).write_text(fp.read_text(encoding="utf-8"), encoding="utf-8")

    # Load v39 diagnostic CSVs
    df_c_mech = pd.read_csv(V39_RES / "v39_expC_failure_boundary_mechanism.csv")
    df_c_trace = pd.read_csv(V39_RES / "v39_expC_feeder_crossover_trace.csv")
    df_d = pd.read_csv(V39_RES / "v39_expD_pure_local_ols_control.csv")
    df_e = pd.read_csv(V39_RES / "v39_expE_timescale_sensitivity.csv")
    df_man = pd.read_csv(V39_RES / "v39_manifest_md5.csv")

    # ------------------------------------------------------------------
    # Update v39_scalars.tex
    # ------------------------------------------------------------------
    sc_txt = (TBL39 / "v39_scalars.tex").read_text(encoding="utf-8")
    sc_txt = sc_txt.replace(r"\newcommand{\vNumCsvFiles}{42}", r"\newcommand{\vNumCsvFiles}{46}")
    sc_extra = [
        r"\newcommand{\vNumCsvVThreeNine}{4}",
        r"\newcommand{\vHiZeroCensPct}{2.0}",
        r"\newcommand{\vModZeroCensPct}{35.5}",
        r"\newcommand{\vPureOlsYTwoFdrAuroc}{0.980}",
        r"\newcommand{\vPureOlsYOneFdrAuroc}{0.981}",
        r"\newcommand{\vPureOlsYTwoCap}{30.15}",
        r"\newcommand{\vPureOlsYTwoFa}{218}",
        r"\newcommand{\vPureOlsYOneCap}{31.36}",
        r"\newcommand{\vPureOlsYOneFa}{183}",
    ]
    sc_txt = sc_txt.rstrip() + "\n" + "\n".join(sc_extra) + "\n"
    (TBL39 / "v39_scalars.tex").write_text(sc_txt, encoding="utf-8")

    # ------------------------------------------------------------------
    # Append v39 CSVs to table_s21_v39_md5_manifest.tex
    # ------------------------------------------------------------------
    s21_txt = (TBL39 / "table_s21_v39_md5_manifest.tex").read_text(encoding="utf-8").rstrip()
    s21_lines = [
        s21_txt,
        r"\midrule",
        r"\multicolumn{3}{l}{\textit{Targeted v39 Failure-Boundary, Pure-Local OLS \& Timescale Diagnostics (\texttt{results\_v39/})}} \\",
    ]
    for _, r in df_man.iterrows():
        s21_lines.append(
            f"\\texttt{{{tex_esc(str(r['filename']))}}} & {int(r['bytes']):,} & \\texttt{{{r['md5']}}} \\\\"
        )
    (TBL39 / "table_s21_v39_md5_manifest.tex").write_text("\n".join(s21_lines) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # Generate Table S24: Exp C (Failure-Boundary Mechanism & Feeder Crossover)
    # ------------------------------------------------------------------
    s24_lines = [
        r"\multicolumn{10}{l}{\textit{Panel A: Budget coverage $K/N$, metric-by-metric persistence (\texttt{T0\_Weighted\_25f\_75p99} minus \texttt{Rule\_PV\_kW}), and worst-unmonitored feeder identity}} \\",
    ]
    for cname, clbl in [("HighPV_49", "High-PV 49 ($N=49$)"), ("ModPV_Disjoint31", "Mod-PV Disj-31 ($N=31$)")]:
        sub = df_c_mech[df_c_mech["cohort"] == cname].sort_values("K")
        for _, r in sub.iterrows():
            wd = "---" if pd.isna(r["weak_dom_cluster_pct"]) else f"{r['weak_dom_cluster_pct']:.1f}"
            sd = "---" if pd.isna(r["weak_dom_sub80_pct"]) else f"{r['weak_dom_sub80_pct']:.1f}"
            dcap = f"{r['delta_cap_pp']:+.2f}".replace("-", "$-$")
            dp99 = f"{r['delta_p99_kw']:+.1f}".replace("-", "$-$")
            dfa = f"{int(r['delta_fa_days']):+d}".replace("-", "$-$")
            s24_lines.append(
                f"{clbl} & {int(r['K'])} & {r['coverage_K_over_N_pct']:.1f}\\% & {dcap} & {dp99} & {dfa} "
                f"& {wd} & {sd} & Fdr~{int(r['worst_unmon_feeder_pvkw'])} ({r['pvkw_worst_p99_kw']:.1f}) "
                f"& Fdr~{int(r['worst_unmon_feeder_t0wtd'])} ({r['t0wtd_worst_p99_kw']:.1f}) \\\\"
            )
        if cname == "HighPV_49":
            s24_lines.append(r"\midrule")

    s24_lines.append(r"\midrule")
    s24_lines.append(
        r"\multicolumn{10}{l}{\textit{Panel B: Cohort structural heterogeneity \& selected worst-unmonitored feeder rank crossovers}} \\"
    )
    for cname, clbl in [("HighPV_49", "High-PV 49"), ("ModPV_Disjoint31", "Mod-PV Disj-31")]:
        r0 = df_c_mech[df_c_mech["cohort"] == cname].iloc[0]
        s24_lines.append(
            f"\\multicolumn{{10}}{{l}}{{\\textbf{{{clbl}}}: PV/HU med.\\ {r0['pv_hu_median']:.2f}\\,kW/HU (CV {r0['pv_hu_cv']:.2f}), "
            f"PV kW CV {r0['pv_kw_cv']:.2f}, $\\rho(C_{{\\text{{PV}}}}, C_{{\\text{{PV}}}}/N_{{\\text{{HU}}}})={r0['spearman_pvkw_vs_pvhu']:.2f}$, "
            f"$\\rho(\\tilde{{F}}_f, \\tilde{{E}}_{{99,f}})={r0['spearman_Ff_vs_E99']:.2f}$, "
            f"zero-censored $F_f(T_0)=0$: \\textbf{{{100.0*r0['frac_zero_pred_freq']:.1f}\\%}} "
            f"({int(round(r0['frac_zero_pred_freq']*r0['N_feeders']))}/{int(r0['N_feeders'])}).}} \\\\"
        )

    sel_trace = df_c_trace[
        ((df_c_trace["cohort"] == "HighPV_49") & (df_c_trace["K"].isin([16, 20, 28])))
        | ((df_c_trace["cohort"] == "ModPV_Disjoint31") & (df_c_trace["K"].isin([8, 16])))
    ]
    s24_lines.append(r"\midrule")
    s24_lines.append(
        r"Cohort & $K$ & $K/N$ & Policy & Worst Fdr & True P99 & PV (kW) & HU & PV/HU & Rank (PV / 25--75) \\"
    )
    s24_lines.append(r"\midrule")
    for _, r in sel_trace.iterrows():
        clbl = "High-PV 49" if r["cohort"] == "HighPV_49" else "Mod-PV Disj-31"
        plbl = "PV kW" if r["policy"] == "Rule_PV_kW" else "$T_0$ wtd (25/75)"
        s24_lines.append(
            f"{clbl} & {int(r['K'])} & {r['coverage_K_over_N_pct']:.1f}\\% & {plbl} "
            f"& Fdr~{int(r['worst_unmon_feeder'])} & {r['true_p99_kw']:.1f} & {r['pv_kw_t0']:.1f} "
            f"& {int(round(r['hu_t0']))} & {r['pv_per_hu_t0']:.2f} "
            f"& \\#{int(r['rank_by_pvkw'])} / \\#{int(r['rank_by_t0wtd'])} \\\\"
        )
    (TBL39 / "table_s24_v39_failure_boundary.tex").write_text("\n".join(s24_lines) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # Generate Table S25: Exp D (Pure Feeder-Local OLS Control)
    # ------------------------------------------------------------------
    mdl_map = {
        "S0_PV_HU_CrossFeeder": r"Cross-feeder $\mathrm{S_0}$ (reference)",
        "Local_OLS_S0Init_HU": r"Local OLS (wk-0 $\mathrm{S_0}$ init + $N_{\text{HU}}$)",
        "Local_OLS_PureLocal_HU": r"Pure-local OLS (zero $\mathrm{S_0}$, + $N_{\text{HU}}$)",
        "Local_OLS_PureLocal_ZeroReg": r"Pure-local OLS (100\% zero-registry)",
    }
    dep_map = {
        "DER+HU+Pilot": "DER+HU+Pilot",
        "Week0_S0+HU": "Wk-0 S0+HU",
        "ZeroS0_HU_Only": "HU only",
        "Zero_Registry": "None (0)",
    }
    s25_lines = []
    for sp, sp_lbl in [
        ("Year2_HighPV49", "Year-2 High-PV 49 (Primary)"),
        ("Swapped_Year1_HighPV49", "Swapped Year-1 High-PV 49"),
    ]:
        for reg, reg_lbl in [
            ("Conservative_0.5pct_Ceil", r"Cons.\ ($\alpha_{\text{nom}}=0.5\%$, Ceil)"),
            ("Nominal_1.0pct_Emp", r"Nom.\ ($\alpha_{\text{nom}}=1.0\%$, Emp)"),
        ]:
            s25_lines.append(
                f"\\multicolumn{{10}}{{l}}{{\\textit{{{sp_lbl} --- {reg_lbl}}}}} \\\\"
            )
            sub = df_d[(df_d["split"] == sp) & (df_d["regime"] == reg)]
            # Show w>=2 (351d) for all 4 models, plus w>=4 (337d) for canonical & pure zero-registry
            for win, w_lbl in [("PostWarmup_w>=2_351d", "$w\\ge 2$ (351d)"), ("StrictPost4wk_w>=4_337d", "$w\\ge 4$ (337d)")]:
                wsub = sub[sub["window"] == win]
                for mkey in ["S0_PV_HU_CrossFeeder", "Local_OLS_S0Init_HU", "Local_OLS_PureLocal_HU", "Local_OLS_PureLocal_ZeroReg"]:
                    if win == "StrictPost4wk_w>=4_337d" and mkey in ("S0_PV_HU_CrossFeeder", "Local_OLS_PureLocal_HU"):
                        continue
                    r = wsub[wsub["model"] == mkey].iloc[0]
                    s25_lines.append(
                        f"{mdl_map[mkey]} & {dep_map[r['registry_dependency']]} & {w_lbl} "
                        f"& {r['pooled_auroc']:.3f} & {r['feeder_mean_auroc']:.3f} & {r['pooled_auprc']:.3f} "
                        f"& {r['fpr_24h_pct']:.3f} & {r['fpr_day_pct']:.3f} & {r['capture_pct']:.2f} & {int(r['tot_fa_days'])} \\\\"
                    )
            s25_lines.append(r"\midrule")
    if s25_lines[-1] == r"\midrule":
        s25_lines.pop()
    (TBL39 / "table_s25_v39_pure_local_ols.tex").write_text("\n".join(s25_lines) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # Generate Table S26: Exp E (1-min vs. Sustained & 60-min Timescale Sensitivity)
    # ------------------------------------------------------------------
    ep_order = [
        ("EpA_1min_Primary", r"1-min Ep.A ($P_{\min}/N_{\text{HU}}\le -1.0$)"),
        ("Sustained_15min_RevFrac25", r"Sustained $\ge 15$\,min ($\text{rev\_frac}\ge 0.25$)"),
        ("Sustained_30min_RevFrac50", r"Sustained $\ge 30$\,min ($\text{rev\_frac}\ge 0.50$)"),
        ("HourlyMean_60min_0.5", r"60-min mean ($P_{\text{mean}}/N_{\text{HU}}\le -0.5$)"),
        ("HourlyMean_60min_1.0", r"60-min mean ($P_{\text{mean}}/N_{\text{HU}}\le -1.0$)"),
    ]
    s26_lines = [
        r"\multicolumn{9}{l}{\textit{Panel A: Stage-1 placement comparison under fixed \texttt{PV\_Add\_30F} Stage-2 scorer ($K=20$, Cons.\ $\alpha=0.5\%$ Ceil, $0$\,h night FP)}} \\",
    ]
    for ep_key, ep_lbl in ep_order:
        sub = df_e[(df_e["endpoint"] == ep_key) & (df_e["section"] == "Stage1_FixedPVAdd30F")].set_index("arm")
        ev_h = int(sub.iloc[0]["event_hours_y2"])
        prev = sub.iloc[0]["prevalence_pct"]
        pvkw = sub.loc["Rule_PV_kW"]
        t0w = sub.loc["T0_Weighted_25f_75p99"]
        pvhu = sub.loc["Rule_PV_per_HU"]
        s0 = sub.loc["S0_PV_HU"]
        a25 = sub.loc["Additive_LR_25F"]
        pva = sub.loc["PV_Add_30F"]
        gap_s0 = pva["e2e_cap_pct"] - s0["e2e_cap_pct"]
        s26_lines.append(
            f"{ep_lbl} & {ev_h:,} ({prev:.1f}\\%) & {pvkw['e2e_cap_pct']:.2f} ({int(pvkw['tot_fa_days'])}) "
            f"& {t0w['e2e_cap_pct']:.2f} ({int(t0w['tot_fa_days'])}) & {pvhu['e2e_cap_pct']:.2f} "
            f"& {s0['e2e_cap_pct']:.2f} & {a25['e2e_cap_pct']:.2f} & {pva['e2e_cap_pct']:.2f} "
            f"& {gap_s0:+.2f}\\,pp \\\\"
        )

    s26_lines.append(r"\midrule")
    s26_lines.append(
        r"\multicolumn{9}{l}{\textit{Panel B: Stage-2 scorer comparison on fixed $\mathrm{S_0}$ Top-20 shortlist (Cons.\ $\alpha=0.5\%$ Ceil, $0$\,h night FP across all rows)}} \\"
    )
    s26_lines.append(
        r"Endpoint & Event Hrs (Prev.) & $\mathrm{S_0}$ Cap.\ (FA d) & PV+HU 30F Cap.\ (FA d) & Full-env.\ 30F Cap.\ (FA d) & Pure-Local OLS (FA d) & \multicolumn{2}{r}{PVA FA $\Delta$ (\%)} & FE FA $\Delta$ (\%) \\"
    )
    s26_lines.append(r"\midrule")
    for ep_key, ep_lbl in ep_order:
        sub = df_e[(df_e["endpoint"] == ep_key) & (df_e["section"] == "Stage2_FixedS0Top20")].set_index("arm")
        ev_h = int(sub.iloc[0]["event_hours_y2"])
        prev = sub.iloc[0]["prevalence_pct"]
        s0 = sub.loc["S0_PV_HU"]
        pva = sub.loc["PV_Add_30F"]
        fe = sub.loc["Full_Env_30F"]
        pl = sub.loc["Local_OLS_PureLocal_ZeroReg"]
        pva_pct = 100.0 * (pva["tot_fa_days"] - s0["tot_fa_days"]) / s0["tot_fa_days"]
        fe_pct = 100.0 * (fe["tot_fa_days"] - s0["tot_fa_days"]) / s0["tot_fa_days"]
        pva_str = f"{pva_pct:+.1f}\\%".replace("-", "$-$")
        fe_str = f"{fe_pct:+.1f}\\%".replace("-", "$-$")
        s26_lines.append(
            f"{ep_lbl} & {ev_h:,} ({prev:.1f}\\%) & {s0['e2e_cap_pct']:.2f} ({int(s0['tot_fa_days'])}) "
            f"& {pva['e2e_cap_pct']:.2f} ({int(pva['tot_fa_days'])}) & {fe['e2e_cap_pct']:.2f} ({int(fe['tot_fa_days'])}) "
            f"& {pl['e2e_cap_pct']:.2f} ({int(pl['tot_fa_days'])}) "
            f"& \\multicolumn{{2}}{{r}}{{{pva_str}}} & {fe_str} \\\\"
        )
    (TBL39 / "table_s26_v39_timescale_sens.tex").write_text("\n".join(s26_lines) + "\n", encoding="utf-8")


def sync_figs_bib_highlights_v39() -> None:
    FIG39.mkdir(parents=True, exist_ok=True)
    for fp in sorted(FIG38.iterdir()):
        if fp.is_file():
            dst = FIG39 / fp.name.replace("_v38_", "_v39_")
            shutil.copy2(fp, dst)

    shutil.copy2(BASE / "references_v38.bib", BASE / "references_v39.bib")
    shutil.copy2(BASE / "references_si_v38.bib", BASE / "references_si_v39.bib")

    # Upgraded v39 Highlights: positive decision-oriented framing, <= 85 ASCII chars, 0 undefined acronyms, 0 hype
    hl_txt = "\n".join([
        "Model value depends on decision stage, meter budget, and operational objective",
        "One solar-irradiance interaction closes 92% of additive linear-to-tree error gap",
        "Severity-weighted ranking improves joint risk below 50% feeder budget coverage",
        "Residual trees cut alert days while pure-local regression needs no registry",
        "Rolling quantiles raise capture while conformal feedback equalizes feeder risk",
    ]) + "\n"
    for i, ln in enumerate(hl_txt.strip().splitlines(), 1):
        assert len(ln) <= 85 and ln.isascii(), f"Highlight {i} invalid ({len(ln)} chars): {ln}"
    (BASE / "Highlights_SEGAN_v39.txt").write_text(hl_txt, encoding="utf-8")


def build_main_v39() -> None:
    txt = (BASE / "main_v38_segan.tex").read_text(encoding="utf-8")

    # 1. Versioned paths & refs v38 -> v39
    txt = txt.replace("generated_tables_v38/v38_scalars", "generated_tables_v39/v39_scalars")
    txt = txt.replace("generated_tables_v38/", "generated_tables_v39/")
    txt = txt.replace("_v38_", "_v39_")
    txt = txt.replace("figures_v38/", "figures_v39/")
    txt = txt.replace(r"\bibliography{references_v38}", r"\bibliography{references_v39}")
    txt = txt.replace("Supplementary_Information_v38_SEGAN.pdf", "Supplementary_Information_v39_SEGAN.pdf")
    txt = txt.replace(r"Supplementary\_Information\_v38\_SEGAN.pdf", r"Supplementary\_Information\_v39\_SEGAN.pdf")
    txt = txt.replace(r"verify\_all\_v38.py", r"verify\_all\_v39.py")
    txt = txt.replace(r"release \texttt{v38.0}", r"release \texttt{v39.0}")

    # 2. Title upgrade (Codex Turn 6)
    txt = replace_exact(txt, OLD_TITLE, NEW_TITLE, "Main title upgrade")

    # 3. Abstract rewrite (positive decision-oriented framing, Exp C/D/E, superiority vs equivalence, <= 250 words)
    old_abs = r"""\begin{abstract}
Distribution system operators managing rooftop photovoltaic (PV) growth must prioritise staged feeder-head metering under fixed budgets and configure operational alerts after installation. We present a transferable two-stage leave-substation-out framework decoupling meter-free Stage-1 placement from prospective Stage-2 weekly-batch screening across 200 German low-voltage feeders (121 substations, two years; 194 residential circuits) under high-PV extrapolation, five-fold overlapping-support validation, and a swapped-year temporal-reversal check. On unseen-substation root-mean-square error (RMSE), expanding an additive linear model from 3 to 24 covariates leaves error nearly unchanged (\vPlainLRRmse\ vs.\ \vAddTwoFourRmse\,kW). Adding only the bilinear PV--irradiance term ($C_{\mathrm{PV}}\cdot I_{\mathrm{GHI}}$) reduces RMSE to \vAddTwoFiveRmse\,kW (\vRecAddTwoFivePct\% of the gap to 30-feature residual trees, \vPvaRmse\,kW), while pruning weak covariates in two-term $\mathrm{S_0}$ reaches \vSZeroRmse\,kW (\vRecFromAddPct\%). Under a fixed Stage-2 scorer, observed tree placement gains over PV-density and bilinear rules remain below 1 percentage point (pp) under extrapolation ($+0.89$ and $+0.92$\,pp; formal $\pm 2.0$\,pp equivalence not established on 43 substations, but supported at $K=80$ in-support, $P_{\text{TOST}}<0.001$). Across 8--24 meters, a representative severity-prioritised policy ($25/75$) weakly Pareto-dominates installed-PV ranking in \vTZeroDomMin--\vTZeroDomMax\% of cluster-bootstrap draws (\vTZeroSubEightyMin--\vTZeroSubEightyMax\% deduplicated 80\% subsampling), tapering at $K=28$ and reversing on Moderate-PV disjoint substations. Under daylight-gated weekly screening ($0$\,h nighttime false positives), weather-conditioned models and feeder-local ordinary least squares outperform climatology and persistence; across 67 matched-false-alarm operating points, rolling quantiles yield higher pooled capture ($+0.29$--$4.35$\,pp) whereas weekly Adaptive Conformal Inference improves nominal false-positive tracking and cuts cross-feeder dispersion in 66/67 comparisons.
\end{abstract}"""

    new_abs = r"""\begin{abstract}
The operational value of predictive models in rooftop photovoltaic (PV) monitoring depends on the decision stage, meter budget, and engineering objective. Across 200 German low-voltage feeders (121 substations, two years; 194 residential circuits), we decouple meter-free Stage-1 placement from prospective Stage-2 weekly-batch screening under leave-substation-out extrapolation, five-fold overlapping-support validation, and swapped-year reversal. On unseen-substation error, expanding an additive linear model from 3 to 24 covariates leaves root-mean-square error (RMSE) nearly unchanged (\vPlainLRRmse\ vs.\ \vAddTwoFourRmse\,kW), whereas adding one bilinear PV--irradiance term ($C_{\mathrm{PV}}\cdot I_{\mathrm{GHI}}$) closes \vRecAddTwoFivePct\% of the gap to 30-feature residual trees (\vAddTwoFiveRmse\ vs.\ \vPvaRmse\,kW; two-term $\mathrm{S_0}$ reaches \vSZeroRmse\,kW, \vRecFromAddPct\%). For Stage-1 placement under fixed scoring, physics-informed simple rules remain competitive: tree gains stay below 1 percentage point (pp) under extrapolation ($+0.89$ and $+0.92$\,pp; statistically inconclusive for both superiority and $\pm 2.0$\,pp equivalence on 43 substations, formally equivalent at $K=80$ in-support, $P_{\text{TOST}}<0.001$). Below $50\%$ budget coverage ($K=8$--$24$), a severity-weighted policy ($25/75$) weakly Pareto-dominates PV-capacity ranking in \vTZeroDomMin--\vTZeroDomMax\% of cluster draws ($28.1$--$73.6\%$ strict), tapering above $50\%$ coverage and reversing on Moderate-PV circuits with $35.5\%$ zero-censored frequency. Post-installation, residual trees cut Year-2 fixed-list false-alarm days by $24.4$--$32.5\%$ (narrowing in Year~1), pure-local regression removes registry dependence after warmup (feeder-mean AUROC $0.980$--$0.981$), and rolling quantiles trade higher capture ($+0.29$--$4.35$\,pp) against Adaptive Conformal Inference's lower cross-feeder risk dispersion (66/67). Findings hold across 1-min to 60-min reverse-flow durations.
\end{abstract}"""
    txt = replace_exact(txt, old_abs, new_abs, "Abstract rewrite")

    # 4. Introduction: elevate positive decision-oriented framing before the 4 RQs
    txt = replace_exact(
        txt,
        r"Using two years of real-world measurements from 200 German LV feeders across 121 substations (FeederBW v1.1 \cite{treutlein2026feederbw}), we evaluate this two-stage workflow chronologically (Fig.~\ref{fig:pipeline_overview}) across a 30-feature canonical pipeline, five-fold overlapping-support cross-validation, and a swapped-year temporal-reversal check, testing four quantitative questions:",
        r"Rather than asking whether simple or complex models win across every task, we ask \emph{where model complexity pays off across decision stages, meter budgets, and engineering objectives}. Using two years of real-world measurements from 200 German LV feeders across 121 substations (FeederBW v1.1 \cite{treutlein2026feederbw}), we evaluate this two-stage workflow chronologically (Fig.~\ref{fig:pipeline_overview}) across a 30-feature canonical pipeline, five-fold overlapping-support cross-validation, a swapped-year temporal-reversal check, and targeted failure-boundary, pure-local, and timescale diagnostics, testing four quantitative questions:",
        "Intro positive thesis framing",
    )

    # 5. Results §3.3: superiority vs equivalence distinction + Scenario 1 & 2 values + Exp C mechanism
    txt = replace_exact(
        txt,
        r"Compared against objective-matched simple rankers, residual-tree placement adds only \textbf{$+0.89$\,pp} over zero-pilot PV density ($30.47\%$ vs.\ $29.58\%$; 95\% re-rank CI $[-2.38, +3.52]$\,pp, $P = 0.610$, $P_{\text{Holm}} = 1.000$; 90\% TOST CI \vTostAPvHu\,pp; Supplementary Table~S18) and \textbf{$+0.92$\,pp} over bilinear $\mathrm{S_0}$ ($30.47\%$ vs.\ \vPvaFixCap\%; 95\% CI $[-1.58, +3.62]$\,pp, $P = 0.459$; 90\% TOST CI \vTostBSZero\,pp), failing pre-declared $\pm 2.0$\,pp equivalence.",
        r"Compared against objective-matched simple rankers, residual-tree placement adds only \textbf{$+0.89$\,pp} over zero-pilot PV density ($30.47\%$ vs.\ $29.58\%$; 95\% re-rank CI $[-2.38, +3.52]$\,pp, $P = 0.610$, $P_{\text{Holm}} = 1.000$; 90\% TOST CI \vTostAPvHu\,pp; Supplementary Table~S18) and \textbf{$+0.92$\,pp} over bilinear $\mathrm{S_0}$ ($30.47\%$ vs.\ \vPvaFixCap\%; 95\% CI $[-1.58, +3.62]$\,pp, $P = 0.459$; 90\% TOST CI \vTostBSZero\,pp). Distinguishing superiority testing from equivalence testing is essential here: because 43 High-PV substations yield wide cluster-bootstrap intervals that span zero yet exceed the pre-declared $\pm 2.0$\,pp margin, these extrapolation contrasts are \emph{statistically inconclusive} (neither tree superiority nor strict $\pm 2.0$\,pp equivalence is established), while confirming that zero-pilot PV density already delivers competitive capture ($28.90$--$29.58\%$ vs.\ $22.18\%$ for PV capacity at $K = 20$, trading higher unmonitored P99 export of $78.9$--$89.6$\,kW).",
        "Section 3.3 superiority vs equivalence & Scenario 2",
    )

    txt = replace_exact(
        txt,
        r"and \textbf{\vTZeroSubEightyMin--\vTZeroSubEightyMax\%} weak dominance under without-replacement 80\% deduplicated substation subsampling across $K = 8$--$24$ ($64.7$ vs.\ $67.8$\,kW, \vTZeroWtdCap\% vs.\ \vPvKwLinCap\%, \vTZeroWtdFaDays\ vs.\ \vPvKwLinFaDays\ FA days at $K = 20$; Table~\ref{tab:cross_budget}).",
        r"and \textbf{\vTZeroSubEightyMin--\vTZeroSubEightyMax\%} weak dominance under without-replacement 80\% deduplicated substation subsampling across $K = 8$--$24$ (at $K = 20$, achieving $+12.0\%$ relative capture gain [\vPvKwLinCap\% $\to$ \vTZeroWtdCap\%], $-4.6\%$ worst unmonitored P99 [$67.8 \to 64.7$\,kW], and $-13.5\%$ fewer non-event FA days [\vPvKwLinFaDays $\to$ \vTZeroWtdFaDays\,d] with the same 20 meters; Table~\ref{tab:cross_budget}).",
        "Section 3.3 Scenario 1 concrete gains",
    )

    txt = replace_exact(
        txt,
        r"Crucially, weighted composite dominance \textbf{tapers at large budget $K = 28$} to \vTZeroDomKTwoEight\% cluster (\vTZeroSubEightyKTwoEight\% sub-80\%, FA days \vKTwoEightTZeroFa\ vs.\ \vKTwoEightPvFa), and \textbf{reverses on the Moderate-PV disjoint-substation subgroup} ($n = 31$, $K = 16$; Supplementary Table~S15B), where installed PV capacity beats $T_0$ weighted on worst unmonitored P99 ($19.6$ vs.\ $33.5$\,kW; $45.6$\,kW for unweighted $\mathrm{S_0}$) and native $-0.5$\,kW\,HU$^{-1}$ capture ($32.98\%$ vs.\ $30.41\%$; note that cluster-bootstrap duplicates inflate apparent $K=16$ weak dominance vs.\ deduplicated sub-80\% subsampling, documented in Supplementary Table~S15B).",
        r"Crucially, targeted mechanism diagnostics (Supplementary Table~S24) isolate \emph{two structural factors} governing when $T_0$ weighted (25/75) dominance holds versus fails: \textbf{budget coverage ratio ($K/N$)} and \textbf{predicted-frequency zero-censoring}. Across High-PV 49 for $K = 8$--$24$ ($K/N = 16.3$--$49.0\%$), installed PV capacity overlooks high-density, small-housing feeders whose low baseload amplifies net export—for example, leaving Feeder~153 ($81.8$\,kW PV, $10$\,HU, true P99 $73.6$\,kW, rank \#19 by PV kW vs.\ \#12 by 25/75) unmonitored at $K = 16$ and Feeder~97 ($79.5$\,kW PV, $9$\,HU, $67.8$\,kW, rank \#22 vs.\ \#13) unmonitored at $K = 20$—whereas 25/75 monitors them and leaves large-baseload circuits (Feeders~66 and~2, $67.3$ and $64.7$\,kW). Once coverage exceeds $50\%$ at $K = 28$ ($K/N = 57.1\%$), both policies saturate the export tail ($63.8$ vs.\ $62.7$\,kW, $+0.42$\,pp capture) while 25/75 adds $+9$ FA days (\vKTwoEightTZeroFa\ vs.\ \vKTwoEightPvFa), tapering dominance to \vTZeroDomKTwoEight\% cluster (\vTZeroSubEightyKTwoEight\% sub-80\%). On the Moderate-PV disjoint-substation subgroup ($n = 31$; Supplementary Tables~S15B and~S24), lower PV density (median $1.16$ vs.\ $3.16$\,kW\,HU$^{-1}$) leaves \textbf{\vModZeroCensPct\%} of circuits ($11/31$) zero-censored at $F_f(T_0) = 0$ (versus \vHiZeroCensPct\% [$1/49$] on High-PV 49): while 25/75 still outperforms PV capacity at tight coverage ($K = 4, 8$; $K/N = 12.9$--$25.8\%$, $+10.6$--$17.7$\,pp capture, $-53$ to $-72$ FA days), crossing $50\%$ coverage at $K = 16$ ($K/N = 51.6\%$) shifts Feeder~137 ($42.5$\,kW PV, $34$\,HU, true P99 $33.5$\,kW) from rank \#16 under PV kW to \#17 under 25/75, reversing worst unmonitored P99 ($19.6$ vs.\ $33.5$\,kW; $45.6$\,kW for unweighted $\mathrm{S_0}$; deduplicated sub-80\% dominance $47.2\%$ vs.\ $63.7\%$ inflated cluster bootstrap).",
        "Section 3.3 Exp C failure-boundary mechanism",
    )

    # 6. Results §3.4: Res194 K=20/40/80 superiority vs equivalence distinction + fixed-list FA savings
    txt = replace_exact(
        txt,
        r"Under the fixed PV+HU 30F Stage-2 scorer, PV+HU 30F placement matches bilinear $\mathrm{S_0}$ and PV density at $K = 80$ ($42.38\%$ vs.\ $42.40\%$ and $42.29\%$; TOST equivalence $P_{\text{TOST}} < 0.001$), trails PV density slightly at $K = 40$ ($36.14\%$ vs.\ $36.44\%$; $35.44\%$ for $\mathrm{S_0}$ under tree scoring, $36.51\%$ under $\mathrm{S_0}$ scoring), and remains statistically indistinguishable at $K = 20$ (direct same-scorer 95\% re-rank CIs span zero across all $K \in \{20, 40, 80\}$; Supplementary Table~S19B), with per-fold allocation ($K = 4, 8, 16$ per fold) reproducing the same parity.",
        r"Under the fixed PV+HU 30F Stage-2 scorer across 116 substations, superiority and equivalence tests separate cleanly by budget: PV+HU 30F placement is formally equivalent to bilinear $\mathrm{S_0}$ and PV density at $K = 80$ ($42.38\%$ vs.\ $42.40\%$ and $42.29\%$; $\Delta = -0.02$\,pp and $+0.09$\,pp, $P_{\text{TOST}} < 0.001$), passes nominal single-test $\pm 2.0$\,pp equivalence at $K = 40$ ($+0.70$\,pp vs.\ $\mathrm{S_0}$, $P_{\text{TOST}} = 0.021$; $-0.29$\,pp vs.\ PV/HU, $P_{\text{TOST}} = 0.035$), and remains statistically inconclusive at $K = 20$ ($-1.04$\,pp vs.\ $\mathrm{S_0}$, 95\% CI $[-4.00, +1.49]$, $P = 0.488$, $P_{\text{TOST}} = 0.215$; Supplementary Table~S19B), with per-fold allocation ($K = 4, 8, 16$ per fold) reproducing the same parity—whereas Stage-2 residual-tree scoring on the fixed $\mathrm{S_0}$ shortlist lowers mean FA days across all three pools ($-1.80$ to $-2.46$\,d\,yr$^{-1}$, $P_{\text{FA}} \le 0.004$).",
        "Section 3.4 Res194 TOST distinction & Stage-2 FA savings",
    )

    # 7. Results §3.5: Exp D pure-local OLS control, Holm-supported vs multiplicity-uncertain distinction, Exp E timescale sensitivity
    txt = replace_exact(
        txt,
        r"Crucially, causal feeder-local OLS fitted weekly post-installation (using $\mathrm{S_0}$ fallback scores and $\tau_{\text{init}}$ only during week-0 initialization before switching to DER-capacity-free per-feeder regression normalized by $N_{\text{HU}}$) achieves the highest threshold-free discrimination (AUROC \vOlsAuroc) and \vOlsCap\% capture at \vOlsFaDays\ FA days—matching $\mathrm{S_0}$ (\vLinOwnCap\%, \vLinFaDays\ FA days) once local telemetry accumulates—whereas cross-feeder $\mathrm{S_0}$ and residual trees cover initial post-installation weeks before local telemetry accumulates and PV+HU / Full-env.\ 30F cut Year-2 fixed-list FA volume to \vPvaFixFaDays\ / \vFeFixFaDays\,d (\vPvaOwnFaDays\ / \vFeOwnFaDays\,d on own shortlists), degrading smoothly under synthetic 15--25\% GHI noise stress tests (Supplementary Table~S22).",
        r"Crucially, causal feeder-local OLS fitted weekly post-installation (canonical week-0 $\mathrm{S_0}$-initialized version) achieves top threshold-free discrimination (AUROC \vOlsAuroc) and \vOlsCap\% capture at \vOlsFaDays\ FA days—matching $\mathrm{S_0}$ (\vLinOwnCap\%, \vLinFaDays\ FA days) once local telemetry accumulates. A dedicated pure-local control removing week-0 $\mathrm{S_0}$ fallback, $\tau_{\text{init}}$, and $N_{\text{HU}}$ scaling altogether (Supplementary Table~S25) confirms that 100\% zero-registry pure-local OLS preserves identical per-feeder discrimination (feeder-mean AUROC \vPureOlsYTwoFdrAuroc\ in Year~2 and \vPureOlsYOneFdrAuroc\ in swapped Year~1; pooled AUROC $0.976 / 0.975$) and identical operational alerts with or without $N_{\text{HU}}$ scaling (Year~2: \vPureOlsYTwoCap\% capture at \vPureOlsYTwoFa\ FA days; Year~1: \vPureOlsYOneCap\% at \vPureOlsYOneFa\,d; preserved under strict $w \ge 4$, 337\,d evaluation), at the explicit cost of abstaining during cold-start weeks 0--1 and a $+0.07$--$0.08$\,pp realized 24-h FPR uptick from shorter initial negative-buffer fill. Cross-feeder $\mathrm{S_0}$ and residual trees therefore add targeted Stage-2 value in two concrete ways: covering initial post-installation weeks before local buffers populate, and cutting Year-2 fixed-$\mathrm{S_0}$ FA burden by $24.4\%$ (\vLinFaDays $\to$ \vPvaFixFaDays\,d for PV+HU 30F) and $32.5\%$ (\vLinFaDays $\to$ \vFeFixFaDays\,d for Full-env.\ 30F; \vPvaOwnFaDays\ / \vFeOwnFaDays\,d on own shortlists; narrowed in swapped Year~1), degrading smoothly under synthetic 15--25\% GHI noise stress tests (Supplementary Table~S22).",
        "Section 3.5 Exp D pure-local OLS & Scenario 3",
    )

    txt = replace_exact(
        txt,
        r"Against installed PV capacity + linear scoring, own-list PV+HU residual tree gains \textbf{\vSThirteenPrimDelta\,pp} in capture (unadjusted 95\% CIs exclude zero across all three scopes; 14-day block $P_{\text{Holm}} < 0.001$, whereas fixed-list substation $P_{\text{Holm}} = \vSThirteenPrimFixPHolm$ and primary substation re-rank $P_{\text{Holm}} = \vSThirteenPrimRerPHolm$ do not survive 33-test Holm correction) while cutting mean FA days by \textbf{\vSThirteenPrimFaMeanDelta\,d\,yr$^{-1}$} ($P_{\text{Holm}} \le \vSThirteenPrimFaMeanFixPHolm$ across all three scopes: block $<0.001$, fixed-list $\vSThirteenPrimFaMeanFixPHolm$, re-rank $\vSThirteenPrimFaMeanRerPHolm$; all $\vHolmRerSurv/33$ re-rank Holm survivors in Supplementary Table~S13 are mean FA-day reductions).",
        r"Here multiplicity control separates \emph{Holm-supported} from \emph{directionally large but multiplicity-uncertain} gains: against installed PV capacity + linear scoring, own-list PV+HU residual tree delivers a Holm-supported mean FA-day reduction of \textbf{\vSThirteenPrimFaMeanDelta\,d\,yr$^{-1}$} ($P_{\text{Holm}} \le \vSThirteenPrimFaMeanFixPHolm$ across all three scopes: block $<0.001$, fixed-list $\vSThirteenPrimFaMeanFixPHolm$, re-rank $\vSThirteenPrimFaMeanRerPHolm$; all $\vHolmRerSurv/33$ re-rank Holm survivors in Supplementary Table~S13 are mean FA-day reductions), alongside a directionally large \textbf{\vSThirteenPrimDelta\,pp} capture gain whose unadjusted 95\% CIs exclude zero across all three scopes (14-day block $P_{\text{Holm}} < 0.001$) but whose substation-clustered re-rank contrast ($P_{\text{Holm}} = \vSThirteenPrimRerPHolm$; fixed-list $P_{\text{Holm}} = \vSThirteenPrimFixPHolm$) does not survive 33-test Holm correction.",
        "Section 3.5 Holm-supported vs multiplicity-uncertain distinction",
    )

    txt = replace_exact(
        txt,
        r"Stage~2 therefore supports prospective multi-hour/weekly operational screening (subject to operational day-ahead NWP verification) rather than sub-hourly closed-loop dispatch.",
        r"Stage~2 therefore supports prospective multi-hour/weekly operational screening (subject to operational day-ahead NWP verification) rather than sub-hourly closed-loop dispatch. Finally, to verify that our findings are not artifacts of 1-minute intra-hour excursions, Supplementary Table~S26 brackets primary Ep.A ($61{,}397$\,h) against sustained reverse-flow duration ($\ge 15$ reverse min/h: $60{,}053$\,h [$97.8\%$ retained]; $\ge 30$ reverse min/h: $56{,}803$\,h [$92.5\%$ retained]) and 60-minute hourly mean endpoints ($P_{\text{mean}}/N_{\text{HU}} \le -0.5$ and $\le -1.0$, $51{,}913$ and $32{,}094$\,h; note that the hourly aggregated panel brackets sustained reverse-minute share and 60-min means rather than reconstructing raw 15-min rolling block averages). Across all five timescales ($0$\,h night FP everywhere), Stage-1 tree gains over PV/HU and $\mathrm{S_0}$ stay $\le 1.01$\,pp ($+0.50$--$1.01$\,pp), $T_0$ weighted (25/75) consistently improves capture ($+2.49$--$3.57$\,pp) and FA days ($-18$ to $-44$\,d) over PV capacity, Stage-2 residual trees cut fixed-$\mathrm{S_0}$ FA days by $24.4$--$36.5\%$, and 100\% zero-registry pure-local OLS matches or exceeds $\mathrm{S_0}$ capture.",
        "Section 3.5 Exp E timescale sensitivity",
    )

    # 8. Upgrade Main Table 6 into 6-Stage DSO Decision Matrix ("Where Model Complexity Pays Off")
    old_tab6 = r"""\begin{table}[t]
\centering
\caption{\textbf{Conditional engineering guidance for staged LV monitoring prioritisation and prospective Stage-2 operational screening (30-feature canonical pipeline across High-PV 49, overlapping-support Res194 five-fold, and swapped-year replicates).}}
\label{tab:decision_guide}
\scriptsize
\resizebox{\textwidth}{!}{\begin{tabular}{p{2.7cm}p{3.2cm}p{5.5cm}p{4.8cm}}
\toprule
Operator Priority & Recommended Option & Replicated Evidence (Hi-49, Res194 5-Fold, Y1 Swap) & Failure Boundaries \& Caveats \\
\midrule
\textbf{Per-household export frequency} ($\le -1.0$\,kW\,HU$^{-1}$) & Zero-pilot PV density ($C_{\text{PV}}/N_{\text{HU}}$) or bilinear $\mathrm{S_0}$ placement & Observed placement gap vs.\ residual trees is $<1$\,pp under extrapolation under the fixed PV+HU 30F scorer (\vPvaFixCap--\vPvHuPvaCap\% vs.\ \vPvaOwnCap\%, $+0.89$--$+0.92$\,pp), within $0.1$\,pp at $K=80$ on Res194 ($P_{\text{TOST}}<0.001$), and higher on swapped Year~1. & Formal $\pm 2$\,pp TOST equivalence fails on 43 Hi-PV substations (\vTostAPvHu, \vTostBSZero); leaves higher unmonitored P99 ($78.9$--$89.6$\,kW); fitting $\mathrm{S_0}$ requires pilot telemetry; additive linear fails without $C_{\text{PV}}\cdot I_{\text{GHI}}$ ($21.24\%$ fixed / $10.28\%$ own vs.\ $31.66\%$ with $+C_{\text{PV}}\cdot I_{\text{GHI}}$). \\
\midrule
\textbf{Joint frequency + feeder-head export} ($K = 8$--$24$) & Representative $T_0$ weighted policy (25/75; or rank 25/75) & Weakly dominates installed PV capacity in \textbf{\vTZeroDomMin--\vTZeroDomMax\%} cluster (\textbf{\vTZeroSubEightyMin--\vTZeroSubEightyMax\%} sub-80\%) draws across $K=8$--$24$ ($K=20$: $64.7$ vs.\ $67.8$\,kW, \vTZeroWtdCap\% vs.\ \vPvKwLinCap\%, \vTZeroWtdFaDays\ vs.\ \vPvKwLinFaDays\ FA days; reproduced on Res194 $K=20$). & Policy choice rather than unique optimum (Table~S22); tapers at $K=28$ (\vTZeroDomKTwoEight\% / \vTZeroSubEightyKTwoEight\%) and Res194 $K=40$; min--max is outlier-sensitive at swapped $K=12$ (use rank variant); reverses on Moderate-PV disjoint substations ($n=31$, $19.6$ vs.\ $33.5$\,kW; PV kW leads raw $I_{\max}$/$S$). \\
\midrule
\textbf{Prospective Stage-2 operational screening} & Cross-feeder $\mathrm{S_0}$ / PV+HU 30F (initial weeks) or post-meter local OLS $+$ daylight-gated rolling quantile / ACI & Weekly-batch-compatible weather models ($0$\,h night FP) beat climatology (\vClimCap\%) and persistence; local OLS matches $\mathrm{S_0}$ post-warmup (\vOlsCap\%, \vOlsFaDays\,d) and PV+HU 30F cuts Y2 FA days to \vPvaFixFaDays\,d. Rolling quantiles achieve higher pooled capture ($+0.29$--$4.35$\,pp across 67/67 matched operating points); ACI tightens same-rule nominal FPR tracking and lowers cross-feeder FPR SD in 66/67 comparisons (Table~S8B). & Archived 1--3\,h ICON-D2 $+$ synthetic 15--25\% noise is a stress test, not archived day-ahead NWP; 24-h/1-h lags require edge/daily telemetry; 1--2\,h pre-onset alerts occur on $\vPreOnsetMinPct$--$\vPreOnsetMaxPct\%$ of event days; Y2 residual-tree FA savings shrink in swapped Year~1 ($\vSwLinFaDays \to \vSwPvaFaDays/\vSwFeFaDays$\,d). \\
\bottomrule
\end{tabular}}
\end{table}"""

    new_tab6 = r"""\begin{table}[t]
\centering
\caption{\textbf{Stage-dependent DSO decision matrix (``where model complexity pays off'') for fixed-budget LV meter placement and prospective operational screening (canonical 30F pipeline across High-PV 49, Res194 five-fold, swapped Year~1, and Tables~S24--S26).}}
\label{tab:decision_guide}
\scriptsize
\resizebox{\textwidth}{!}{\begin{tabular}{p{2.6cm}p{2.9cm}p{5.5cm}p{4.9cm}}
\toprule
Decision Stage & Recommended Option & Quantified Engineering Value & Applicability \& Failure Boundaries \\
\midrule
\textbf{1.\ Pre-placement (zero pilot telemetry)} & PV density ($C_{\text{PV}}/N_{\text{HU}}$) for frequency; PV kW for thermal/export bound & Zero-pilot PV/HU achieves $28.90$--$29.58\%$ capture vs.\ $22.18\%$ for PV kW at $K=20$ ($<1$\,pp below 30F trees under extrapolation; $P_{\text{TOST}}<0.001$ at Res194 $K=80$). & Formal $\pm 2$\,pp TOST inconclusive on 43 Hi-PV subs; PV/HU leaves higher unmonitored P99 ($78.9$--$89.6$\,kW); PV kW leads raw thermal $I_{\max}$/$S$ (Table~S23). \\
\midrule
\textbf{2.\ Fixed-budget multi-objective placement} & $T_0$ weighted (25/75) or rank (25/75) using bilinear $\mathrm{S_0}$ & At $K=20$ vs.\ PV kW: $+12.0\%$ relative capture ($22.18\to 24.85\%$), $-4.6\%$ worst P99 ($67.8\to 64.7$\,kW), $-13.5\%$ FA days ($318\to 275$\,d); \vTZeroDomMin--\vTZeroDomMax\% weak ($28.1$--$73.6\%$ strict) dominance across $K=8$--$24$ ($K/N \le 49\%$). & Requires pilot telemetry to fit $\mathrm{S_0}$; tapers above $K/N \approx 50\%$ ($K=28$, \vTZeroDomKTwoEight\%); reverses on Mod-PV Disj-31 at $K=16$ ($51.6\%$, $35.5\%$ zero-censored $F_f$; Table~S24); use rank 25/75 for outlier robustness. \\
\midrule
\textbf{3.\ Initial post-install weeks ($w < 2$)} & Cross-feeder bilinear $\mathrm{S_0}$ or PV+HU 30F & Eliminates cold-start blind period before local meter history populates (zero week-0 abstention; $0$\,h night FP under daylight gating). & Requires frozen-$T_0$ DER attributes and pilot fit; archived 1--3\,h ICON-D2 $+$ 15--25\% noise is a stress test, not archived day-ahead NWP. \\
\midrule
\textbf{4.\ Steady-state screening ($w \ge 2$)} & PV+HU / Full-env.\ 30F (FA reduction) or pure-local OLS (zero registry) & On fixed $\mathrm{S_0}$ Top-20, 30F trees cut Year-2 FA days by $24.4$--$32.5\%$ ($209\to 158/141$\,d; $P_{\text{FA}}\le 0.004$ on Res194; $24.4$--$36.5\%$ across 1-min to 60-min endpoints, Table~S26). Pure-local OLS removes registry dependence (feeder-mean AUROC \vPureOlsYTwoFdrAuroc--\vPureOlsYOneFdrAuroc, Table~S25). & Tree FA savings narrow in swapped Year~1 ($173\to 163/166$\,d); pure-local OLS abstains in $w<2$ and shows $+0.07$--$0.08$\,pp 24-h FPR uptick; 24-h/1-h lags need edge/daily backhaul; $3.8$--$3.9\%$ pre-onset lead. \\
\midrule
\textbf{5.\ Alert calibration \& cross-feeder parity} & Rolling quantile (max capture) vs.\ weekly ACI (risk parity) & Across 67 matched-FPR/FA operating points, rolling quantiles raise pooled capture $+0.29$--$4.35$\,pp (67/67), while weekly ACI tightens nominal FPR tracking and cuts cross-feeder FPR SD in 66/67 cases (up to $54.8\%$, Table~S8B). & Choice is an explicit operator trade-off between pooled detection volume and uniform per-feeder false-alarm equity; 336-h ceiling pins $q\equiv 1$ when $\alpha_w < 2/337$. \\
\midrule
\textbf{6.\ Long-term registry maintenance} & Timely PV-upgrade registry updates & Updating frozen registries is associated with \vExpFourPvaUpdDelta\,kW post-upgrade RMSE reduction ($17.93\to 13.13$\,kW; Shapley $-4.24$\,kW vs.\ $+0.04$\,kW tree architecture; 365-d lag exposes $83.6\%$ of high-irradiance hours). & Low cluster power ($n=21$ substations, raw $P=0.047$, Holm $P=\vExpFourPvaPHolm$); dynamic inverter Volt-VAr and battery SoC remain unmodeled. \\
\bottomrule
\end{tabular}}
\end{table}"""
    txt = replace_exact(txt, old_tab6, new_tab6, "Table 6 6-stage DSO decision matrix")

    # 9. Discussion: positive stage-dependent thesis, 3 scenarios, Exp C/D/E, Limitation 2 update
    txt = replace_exact(
        txt,
        r"Treating staged meter placement and post-installation operational screening as a coupled chronological system clarifies why continuous regression accuracy, top-$K$ placement quality, and rolling-threshold alert behavior diverge.",
        r"Treating staged meter placement and post-installation operational screening as a coupled chronological system establishes a constructive operational principle: \textbf{the value of predictive model complexity depends on the decision stage, monitoring budget, and engineering objective.} Rather than arguing that simple models always beat complex ones—or that accuracy is irrelevant—our results map exactly where parsimonious physics suffices and where nonlinear models or local adaptation deliver measurable gains (Table~\ref{tab:decision_guide}).",
        "Discussion opening positive thesis",
    )

    txt = replace_exact(
        txt,
        r"This counterexample directly underscores the paper's central operational conclusion: the model with the lowest continuous prediction error does not necessarily yield the preferred fixed-budget meter-placement decision across competing capture and unmonitored-tail objectives. Thus, for DSOs prioritising which unmonitored circuits to instrument, nonlinear tree complexity yields minimal placement leverage over simple PV-density or bilinear rules, whereas multi-objective scalarization and maintaining up-to-date PV registries (\vExpFourPvaUpdDelta\,kW point reduction upon update, Shapley $-4.24$\,kW vs.\ $+0.04$\,kW model architecture, though tempered by $P_{\text{Holm}} = \vExpFourPvaPHolm$ across 21 clusters; Supplementary Table~S17) govern practical performance (Table~\ref{tab:decision_guide}).",
        r"This counterexample illustrates why model choice must be tied to the decision objective: the model with the lowest continuous prediction error does not necessarily yield the preferred fixed-budget meter-placement decision across competing capture and unmonitored-tail objectives. In practice, three concrete engineering scenarios at $K = 20$ summarize where each tool pays off: (1) for \emph{joint frequency and export-tail management}, $T_0$ weighted (25/75) uses the same 20 meters as PV-capacity ranking to raise capture by $+12.0\%$ relative ($22.18\to 24.85\%$), cut worst unmonitored P99 by $4.6\%$ ($67.8\to 64.7$\,kW), and reduce FA days by $13.5\%$ ($318\to 275$\,d); (2) for \emph{capture-focused rollout without pilot telemetry}, zero-pilot PV density already reaches $28.90$--$29.58\%$ capture (with explicit unmonitored P99 trade-off of $78.9$--$89.6$\,kW); and (3) for \emph{post-installation alert-burden management}, 30F residual trees deliver targeted Stage-2 gains by cutting Year-2 fixed-$\mathrm{S_0}$ FA days by $24.4$--$32.5\%$ ($209\to 158/141$\,d; narrowed in swapped Year~1 and significant on Res194 at $P_{\text{FA}}\le 0.004$), while timely PV registry updates (\vExpFourPvaUpdDelta\,kW reduction, Shapley $-4.24$\,kW vs.\ $+0.04$\,kW architecture, $P_{\text{Holm}}=\vExpFourPvaPHolm$ across 21 clusters; Table~S17) preserve forecast fidelity over multi-year DER growth.",
        "Discussion para 1 three concrete DSO scenarios",
    )

    txt = replace_exact(
        txt,
        r"At the same time, three boundaries constrain deployment: at large pools ($K = 28$), dominance tapers to \vTZeroDomKTwoEight\% (\vTZeroSubEightyKTwoEight\% sub-80\%); under swapped-year $K = 12$, min--max normalization exhibits single-outlier sensitivity that rank normalization avoids ($63.5$ vs.\ $108.1$\,kW); and on the Moderate-PV disjoint-substation subgroup ($n = 31$, $K = 16$), installed PV capacity ranking beats $T_0$ weighted ($19.6$ vs.\ $33.5$\,kW) and leads on raw thermal $I_{\max}$ and $S$.",
        r"At the same time, our Exp~C mechanism audit (Supplementary Table~S24) turns the outer failure cases into concrete operating rules: dominance holds reliably below roughly $50\%$ budget coverage ($K/N \le 49\%$ on High-PV 49 and $K/N \le 26\%$ on Moderate-PV Disj-31) when predicted frequency is well populated ($2.0\%$ zero-censored), but tapers once $K/N > 50\%$ saturates the unmonitored tail (High-PV $K = 28$, $57.1\%$ coverage, $+9$ FA days) and reverses when $K/N > 50\%$ coincides with heavy frequency zero-censoring (Moderate-PV Disj-31 $K = 16$, $51.6\%$ coverage, $35.5\%$ zero-censored, dropping Feeder~137 from rank \#16 to \#17 and raising worst P99 from $19.6$ to $33.5$\,kW). Under swapped-year $K = 12$, rank normalization avoids min--max outlier sensitivity ($63.5$ vs.\ $108.1$\,kW), and PV capacity remains preferred whenever raw thermal $I_{\max}$ or apparent power $S$ is the sole objective.",
        "Discussion para 2 Exp C mechanism rules",
    )

    txt = replace_exact(
        txt,
        r"Among weekly-batch-compatible methods, post-initialization DER-capacity-free feeder-local OLS (initialized with week-0 $\mathrm{S_0}$ fallback/$\tau_{\text{init}}$ and normalized by $N_{\text{HU}}$) achieves top discrimination (AUROC \vOlsAuroc\ in Year~2, \vSwOlsAuroc\ in Year~1) and matches $\mathrm{S_0}$ once local telemetry accumulates, while cross-feeder $\mathrm{S_0}$ and PV+HU 30F cover initial post-installation weeks and trim Year-2 FA days to \vPvaFixFaDays\,d (though savings narrow in swapped Year~1).",
        r"Among weekly-batch-compatible methods, our pure-local OLS control (Supplementary Table~S25) cleanly separates cold-start and steady-state roles: removing week-0 $\mathrm{S_0}$ initialization and $N_{\text{HU}}$ scaling leaves feeder-mean discrimination unchanged (\vPureOlsYTwoFdrAuroc\ in Year~2, \vPureOlsYOneFdrAuroc\ in Year~1) and matches or exceeds $\mathrm{S_0}$ capture post-warmup (\vPureOlsYTwoCap\% / \vPureOlsYOneCap\%) with zero registry inputs, whereas cross-feeder $\mathrm{S_0}$ and residual trees cover initial post-installation weeks ($w < 2$) and cut Year-2 fixed-list FA burden by $24.4$--$32.5\%$ (narrowing in swapped Year~1).",
        "Discussion para 3 Exp D pure-local OLS insight",
    )

    txt = replace_exact(
        txt,
        r"moreover, because $P_{\min}$ records the minimum 1-minute active-power observation within each retained UTC hour, the Ep.A endpoint is sensitive to short-duration export excursions and should not be interpreted as sustained 15-minute reverse loading.",
        r"moreover, because $P_{\min}$ records the minimum 1-minute active-power observation within each retained UTC hour, the Ep.A endpoint is sensitive to short-duration export excursions; while Supplementary Table~S26 verifies that all placement and Stage-2 findings persist across sustained reverse-minute shares ($\ge 15$ and $\ge 30$\,min/h, retaining $92.5$--$97.8\%$ of Ep.A hours) and 60-minute hourly means, raw 15-minute rolling block averages are not reconstructed from the hourly aggregated panel.",
        "Discussion Limitation 2 Exp E honest boundary",
    )

    # 10. Conclusion: positive decision-oriented wrap-up
    old_conc = r"""\section{Conclusion}
\label{sec:conclusion}

Across a deterministic leave-substation-out audit of 200 German LV feeders (121 substations; 194 residential circuits) spanning high-PV extrapolation, overlapping-support five-fold cross-validation, and a swapped-year temporal-reversal check, three engineering conclusions hold within single-DSO active-power bounds: (i) expanding additive linear regression from 3 to 24 covariates leaves unseen-substation error virtually unchanged (\vPlainLRRmse\ vs.\ \vAddTwoFourRmse\,kW), whereas adding only $C_{\mathrm{PV}}\cdot I_{\mathrm{GHI}}$ recovers \vRecAddTwoFivePct\% of the reduction to residual trees (\vAddTwoFiveRmse\ vs.\ \vPvaRmse\,kW; two-term $\mathrm{S_0}$ reaches \vSZeroRmse\,kW, \vRecFromAddPct\%), and observed tree placement gains over PV-density and bilinear rules stay below $1$\,pp under extrapolation (without formal $\pm 2.0$\,pp TOST equivalence on 43 substations; formally equivalent at $K=80$ on Res194); (ii) a representative severity-prioritised policy ($25/75$) weakly Pareto-dominates installed-PV ranking in \vTZeroDomMin--\vTZeroDomMax\% of cluster-bootstrap draws ($28.1$--$73.6\%$ strict simultaneous dominance; \vTZeroSubEightyMin--\vTZeroSubEightyMax\% weak dominance under deduplicated 80\% subsampling) across $K = 8$--$24$ before tapering at $K = 28$ and reversing on Moderate-PV disjoint substations; and (iii) under daylight-gated weekly screening ($0$\,h nighttime false positives), weekly-batch-compatible weather models and post-meter local OLS outperform climatology and persistence baselines, simpler rolling quantiles yield $+0.29$--$4.35$\,pp higher pooled capture than weekly ACI across 67/67 matched realized false-alarm operating points whereas ACI improves same-rule nominal FPR tracking and lowers cross-feeder FPR dispersion in 66/67 comparisons, and PV registry updates are associated with a \vExpFourPvaUpdDelta\,kW post-upgrade high-irradiance RMSE reduction (unadjusted $P = 0.047$, Holm-adjusted $P = \vExpFourPvaPHolm$ across 21 substations)."""

    new_conc = r"""\section{Conclusion}
\label{sec:conclusion}

Across a deterministic leave-substation-out study of 200 German LV feeders (121 substations; 194 residential circuits) spanning high-PV extrapolation, five-fold overlapping-support validation, swapped-year reversal, and targeted mechanism, pure-local, and timescale diagnostics, the central takeaway is constructive: \textbf{predictive model value is stage-, budget-, and objective-dependent.} Within single-DSO active-power bounds, four actionable engineering conclusions emerge:
\begin{enumerate}
\item \textbf{Physics-informed parsimony suffices for Stage-1 placement:} Expanding additive linear regression from 3 to 24 covariates leaves unseen-substation error nearly unchanged (\vPlainLRRmse\ vs.\ \vAddTwoFourRmse\,kW), whereas adding a single bilinear $C_{\mathrm{PV}}\cdot I_{\mathrm{GHI}}$ interaction closes \vRecAddTwoFivePct\% of the gap to residual trees (\vAddTwoFiveRmse\ vs.\ \vPvaRmse\,kW; two-term $\mathrm{S_0}$ reaches \vSZeroRmse\,kW, \vRecFromAddPct\%). Under fixed scoring, observed tree placement gains over PV-density and bilinear rules remain below $1$\,pp under extrapolation (statistically inconclusive for both superiority and $\pm 2.0$\,pp equivalence on 43 substations; formally equivalent at $K = 80$ on Res194, $P_{\text{TOST}} < 0.001$).
\item \textbf{Multi-objective allocation has an explicit coverage boundary:} Below $50\%$ budget coverage ($K = 8$--$24$, $K/N \le 49\%$), a representative severity-weighted policy ($25/75$) simultaneously improves capture ($+12.0\%$ relative at $K=20$), worst unmonitored P99 ($-4.6\%$), and FA days ($-13.5\%$) over PV-capacity ranking (\vTZeroDomMin--\vTZeroDomMax\% weak / $28.1$--$73.6\%$ strict cluster dominance; \vTZeroSubEightyMin--\vTZeroSubEightyMax\% deduplicated sub-80\%), before tapering above $50\%$ coverage ($K = 28$) and reversing on Moderate-PV disjoint substations ($K = 16$, $51.6\%$ coverage, $35.5\%$ zero-censored frequency).
\item \textbf{Complexity and local adaptation pay off post-installation:} Under daylight-gated weekly screening ($0$\,h night FP), cross-feeder models eliminate cold-start blind weeks and residual trees cut Year-2 fixed-$\mathrm{S_0}$ FA days by $24.4$--$32.5\%$ (narrowing in swapped Year~1; Holm-supported $-8.65$\,d\,yr$^{-1}$ vs.\ PV-kW+Lin, $P_{\text{Holm}} = 0.015$, alongside a directionally large $+8.29$\,pp capture gain at $P_{\text{Holm}} = 0.097$), while 100\% zero-registry pure-local OLS achieves top per-feeder discrimination (AUROC \vPureOlsYTwoFdrAuroc--\vPureOlsYOneFdrAuroc) once local telemetry accumulates. Across 67 matched-FPR/FA operating points, rolling quantiles raise pooled capture ($+0.29$--$4.35$\,pp) whereas weekly ACI lowers cross-feeder FPR dispersion in 66/67 comparisons.
\item \textbf{Robustness across timescales and registry maintenance:} All placement and Stage-2 findings persist across 1-min excursions, sustained $\ge 15$/$\ge 30$-min reverse-flow durations, and 60-min hourly means (Table~S26), while PV registry updates are associated with a \vExpFourPvaUpdDelta\,kW post-upgrade high-irradiance RMSE reduction (raw $P = 0.047$, Holm $P = \vExpFourPvaPHolm$ across 21 substations).
\end{enumerate}"""
    txt = replace_exact(txt, old_conc, new_conc, "Conclusion rewrite")

    # 11. Code availability & Appendix A updates for v39
    txt = replace_exact(
        txt,
        r"\texttt{29\_build\_\allowbreak v38\_submission.py})",
        r"\texttt{30\_run\_v39\_\allowbreak targeted\_diagnostics.py}, \texttt{31\_build\_\allowbreak v39\_submission.py})",
        "Code availability v39 script list",
    )
    txt = replace_exact(
        txt,
        r"Supplementary Tables~S1A--S23 (including Table~S8B matched-FPR/FA-days ACI vs.\ rolling-quantile audit).",
        r"Supplementary Tables~S1A--S26 (including Table~S8B matched-FPR/FA-days ACI vs.\ rolling-quantile audit, Table~S24 budget-coverage failure-boundary mechanism, Table~S25 pure-local OLS control, and Table~S26 1-min vs.\ sustained/60-min timescale sensitivity).",
        "Appendix A Tables S1A-S26",
    )

    (BASE / "main_v39_segan.tex").write_text(txt, encoding="utf-8")


def build_si_v39() -> None:
    txt = (BASE / "Supplementary_Information_v38_SEGAN.tex").read_text(encoding="utf-8")

    # 1. Versioned paths v38 -> v39
    txt = txt.replace("generated_tables_v38/v38_scalars", "generated_tables_v39/v39_scalars")
    txt = txt.replace("generated_tables_v38/", "generated_tables_v39/")
    txt = txt.replace("_v38_", "_v39_")
    txt = txt.replace(r"\bibliography{references_v38,references_si_v38}", r"\bibliography{references_v39,references_si_v39}")
    txt = txt.replace(r"verify\_all\_v38.py", r"verify\_all\_v39.py")

    # 2. Title & Contents update
    txt = replace_exact(txt, OLD_TITLE, NEW_TITLE, "SI Title upgrade")
    txt = replace_exact(
        txt,
        r"and multi-endpoint $I_{\max}/S$/50-substation cancellation Table~S23).",
        r"multi-endpoint $I_{\max}/S$/50-substation cancellation Table~S23, budget-coverage failure-boundary mechanism Table~S24, pure-local OLS without week-0 $\mathrm{S_0}$ init Table~S25, and 1-min vs.\ sustained/60-min reverse-flow timescale sensitivity Table~S26).",
        "SI Contents update",
    )
    txt = replace_exact(
        txt,
        r"Supplementary Tables~S1A--S23",
        r"Supplementary Tables~S1A--S26",
        "SI Contents S1A-S26",
    )
    txt = replace_exact(
        txt,
        r"S22, and S23.",
        r"S22, S23, S24, S25, and S26.",
        "SI Note 1 30F scope map",
    )

    # 3. Table S1A pipeline & CSV parity
    txt = replace_exact(
        txt,
        r"\texttt{29\_build\_v38\_submission.py} $\to$ \texttt{verify\_all\_v39.py}.",
        r"\texttt{30\_run\_v39\_targeted\_diagnostics.py} $\to$ \texttt{31\_build\_v39\_submission.py} $\to$ \texttt{verify\_all\_v39.py}.",
        "SI Table S1A script pipeline",
    )
    txt = replace_exact(
        txt,
        r"Supplementary Tables~S8--S23",
        r"Supplementary Tables~S8--S26",
        "SI Table S1A S8-S26",
    )

    # 4. Note 5 release v39.0 & 46 CSVs
    txt = replace_exact(
        txt,
        r"Release \texttt{v38.0} consolidates the canonical \texttt{v34.0} pipeline (\vNumCsvVThreeFour\ CSVs in \texttt{results\_v34/}) plus targeted single-term bilinear and matched-FPR calibration ablations (\vNumCsvVThreeSix\ CSVs in \texttt{results\_v36/}; \vNumCsvFiles\ MD5-verified CSVs total;",
        r"Release \texttt{v39.0} consolidates the canonical \texttt{v34.0} pipeline (\vNumCsvVThreeFour\ CSVs in \texttt{results\_v34/}), targeted single-term bilinear and matched-FPR calibration ablations (\vNumCsvVThreeSix\ CSVs in \texttt{results\_v36/}), and targeted failure-boundary, pure-local OLS, and timescale diagnostics (\vNumCsvVThreeNine\ CSVs in \texttt{results\_v39/}; \vNumCsvFiles\ MD5-verified CSVs total;",
        "SI Note 5 release v39.0",
    )

    # 5. Table S21 caption -> 46 files
    txt = replace_exact(
        txt,
        r"(\vNumCsvVThreeFour\ canonical files in \texttt{results\_v34/} $+$ \vNumCsvVThreeSix\ targeted ablation files in \texttt{results\_v36/}; \vNumCsvFiles\ total)",
        r"(\vNumCsvVThreeFour\ files in \texttt{results\_v34/} $+$ \vNumCsvVThreeSix\ files in \texttt{results\_v36/} $+$ \vNumCsvVThreeNine\ files in \texttt{results\_v39/}; \vNumCsvFiles\ total)",
        "SI Table S21 caption",
    )

    # 6. Append Supplementary Tables S24, S25, S26 cleanly after Table S23 (inside landscape or portrait)
    new_tables_tex = r"""
\clearpage
\begin{table}[htbp]
\centering
\caption{\textbf{| Experiment~C failure-boundary mechanism: budget coverage ratio ($K/N$), cohort structural heterogeneity, metric-by-metric persistence, and worst-unmonitored feeder rank crossovers (\texttt{T0\_Weighted\_25f\_75p99} vs.\ \texttt{Rule\_PV\_kW}, fixed $\mathrm{S_0}$ Stage-2 scorer, $\alpha_{\text{nom}}=0.5\%$ Ceil)}}
\label{tab:s24_failure_boundary}
\scriptsize
\renewcommand{\arraystretch}{0.95}
\resizebox{\linewidth}{!}{\begin{tabular}{@{}lrrrrrrrrr@{}}
\toprule
Cohort & $K$ & $K/N$ & $\Delta$Cap.\ (pp) & $\Delta$P99 (kW) & $\Delta$FA (d) & Clust.\ (\%) & Sub80 (\%) & Worst Fdr (PV kW) & Worst Fdr (25/75) \\
\midrule
\csname @@input\endcsname "generated_tables_v39/table_s24_v39_failure_boundary.tex"
\bottomrule
\end{tabular}}
\par\vspace{4pt}
\begin{minipage}{\linewidth}
\footnotesize
\textbf{Mechanism summary:} On High-PV 49 (only \vHiZeroCensPct\% zero-censored $F_f(T_0)=0$), \texttt{T0\_Weighted\_25f\_75p99} outperforms \texttt{Rule\_PV\_kW} across $K/N \le 49.0\%$ ($K=8$--$24$) by monitoring small-housing, high-PV-density feeders (e.g.\ Feeders~153 and~97) that PV-capacity ranking leaves unmonitored; above $K/N = 50\%$ ($K=28$, $57.1\%$), tail saturation narrows P99/capture gains while incurring $+9$ FA days. On Moderate-PV Disjoint-31 (\vModZeroCensPct\% zero-censored $F_f(T_0)=0$), 25/75 still outperforms PV kW at tight coverage ($K=4, 8$; $K/N \le 25.8\%$), but crossing $50\%$ coverage at $K=16$ ($51.6\%$) bumps Feeder~137 ($42.5$\,kW PV, $33.5$\,kW P99) from rank \#16 to \#17, reversing worst unmonitored P99 ($19.6 \to 33.5$\,kW). Complete outputs archived in \texttt{results\_v39/v39\_expC\_failure\_boundary\_mechanism.csv} and \texttt{v39\_expC\_feeder\_crossover\_trace.csv}.
\end{minipage}
\end{table}

\clearpage
\begin{table}[htbp]
\centering
\caption{\textbf{| Experiment~D pure feeder-local OLS control without week-0 $\mathrm{S_0}$ fallback, $\tau_{\text{init}}$, or $N_{\text{HU}}$ normalization across Year-2 High-PV 49 and Swapped Year-1 High-PV 49 (Fixed $\mathrm{S_0}$ Top-20 shortlist; $0$\,h night FP across all rows)}}
\label{tab:s25_pure_local_ols}
\scriptsize
\renewcommand{\arraystretch}{0.95}
\resizebox{\linewidth}{!}{\begin{tabular}{@{}lllrrrrrrr@{}}
\toprule
Stage-2 Model Variant & Registry Dep. & Window & Pooled AUROC & Fdr-Mean AUROC & AUPRC & 24h FPR (\%) & Day FPR (\%) & Cap.\ (\%) & Tot.\ FA (d) \\
\midrule
\csname @@input\endcsname "generated_tables_v39/table_s25_v39_pure_local_ols.tex"
\bottomrule
\end{tabular}}
\par\vspace{4pt}
\begin{minipage}{\linewidth}
\footnotesize
\textbf{Cold-start vs.\ steady-state separation:} Removing week-0 $\mathrm{S_0}$ fallback and $\tau_{\text{init}}$ (pure-local OLS) requires abstaining during weeks 0--1 ($n_{\text{obs}}<48$ and local negative buffer $<48$) and enters week~2 with a shorter initial negative buffer ($168$ vs.\ $336$ hours), yielding a modest $+0.07$--$0.08$\,pp realized 24-h FPR uptick and $+8$--$13$ FA days in the conservative regime ($+0.15$--$0.19$\,pp in nominal) alongside $+1.3$--$1.5$\,pp higher capture. Because per-feeder quantile thresholds are invariant to constant per-feeder $N_{\text{HU}}$ scaling, \texttt{Local\_OLS\_PureLocal\_HU} and 100\% zero-registry \texttt{Local\_OLS\_PureLocal\_ZeroReg} produce identical feeder-mean AUROC (\vPureOlsYTwoFdrAuroc\ Year~2, \vPureOlsYOneFdrAuroc\ Year~1) and identical operational alerts across both $w\ge 2$ (351\,d) and strict $w\ge 4$ (337\,d) windows. Complete 32-row table archived in \texttt{results\_v39/v39\_expD\_pure\_local\_ols\_control.csv}.
\end{minipage}
\end{table}

\clearpage
\begin{table}[htbp]
\centering
\caption{\textbf{| Experiment~E short-duration 1-minute excursion versus sustained ($\ge 15$-min, $\ge 30$-min) and 60-minute hourly-mean reverse-flow sensitivity (Year-2 High-PV 49, $K=20$, conservative $\alpha_{\text{nom}}=0.5\%$ Ceil; $0$\,h night events and $0$\,h night FP across all rows)}}
\label{tab:s26_timescale_sens}
\scriptsize
\renewcommand{\arraystretch}{0.95}
\resizebox{\linewidth}{!}{\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
Endpoint Definition & Event Hrs (Prev.) & PV kW Cap.\ (FA) & 25/75 Cap.\ (FA) & PV/HU Cap. & $\mathrm{S_0}$ Cap. & 25F Cap. & PVA 30F Cap. & PVA$-$S0 \\
\midrule
\csname @@input\endcsname "generated_tables_v39/table_s26_v39_timescale_sens.tex"
\bottomrule
\end{tabular}}
\par\vspace{4pt}
\begin{minipage}{\linewidth}
\footnotesize
\textbf{Methodological disclosure \& invariance:} Because the hourly aggregated panel stores intra-hour 1-minute minimum $P_{\min}$, reverse-minute fraction (\texttt{rev\_frac}), and 60-minute mean $P_{\text{mean}}$ rather than reconstructed 15-minute rolling block averages, this sensitivity brackets 1-minute excursions against sustained reverse-minute duration ($\ge 15$ and $\ge 30$ reverse min/h, retaining $97.8\%$ and $92.5\%$ of primary Ep.A hours) and 60-minute hourly mean thresholds ($\le -0.5$ and $\le -1.0$\,kW\,HU$^{-1}$, with Stage-2 models re-fitted on $P_{\text{mean}}$). Across all five timescales, Stage-1 tree gains over PV/HU and $\mathrm{S_0}$ stay $\le 1.01$\,pp, $T_0$ weighted (25/75) consistently beats PV kW on capture ($+2.49$--$3.57$\,pp) and FA days ($-18$ to $-44$\,d), Stage-2 residual trees cut fixed-$\mathrm{S_0}$ FA days by $24.4$--$36.5\%$, and 100\% zero-registry pure-local OLS matches or exceeds $\mathrm{S_0}$ capture. Complete 55-row table archived in \texttt{results\_v39/v39\_expE\_timescale\_sensitivity.csv}.
\end{minipage}
\end{table}
\end{landscape}"""

    txt = replace_exact(
        txt,
        r"\end{landscape}" + "\n\n" + r"\FloatBarrier",
        new_tables_tex + "\n\n" + r"\FloatBarrier",
        "SI append Tables S24-S26",
    )

    (BASE / "Supplementary_Information_v39_SEGAN.tex").write_text(txt, encoding="utf-8")


def build_cover_letter_v39() -> None:
    txt = (BASE / "Cover_Letter_SEGAN_v38.tex").read_text(encoding="utf-8")
    txt = txt.replace("generated_tables_v38/v38_scalars", "generated_tables_v39/v39_scalars")
    txt = replace_exact(txt, OLD_TITLE, NEW_TITLE, "Cover letter title upgrade")
    txt = replace_exact(
        txt,
        r"to quantify three coupled engineering trade-offs:",
        r"to establish a constructive, stage-dependent decision framework showing where physics-informed parsimony suffices and where nonlinear models or local adaptation deliver measurable engineering value:",
        "Cover letter positive framing",
    )
    txt = replace_exact(
        txt,
        r"though formal $\pm 2.0$\,pp equivalence is not established on 43 substations; formal equivalence is supported at $K=80$ on Res194).",
        r"statistically inconclusive for both superiority and $\pm 2.0$\,pp equivalence on 43 substations, whereas formal equivalence is supported at $K=80$ on Res194, $P_{\mathrm{TOST}}<0.001$).",
        "Cover letter item 1 superiority vs equivalence",
    )
    txt = replace_exact(
        txt,
        r"before tapering at $K=28$ (\vTZeroDomKTwoEight\% cluster / \vTZeroSubEightyKTwoEight\% subsampled) and reversing on a disjoint Moderate-PV subgroup ($n=31$).",
        r"yielding $+12.0\%$ relative capture, $-4.6\%$ worst unmonitored P99, and $-13.5\%$ fewer false-alarm days at $K=20$ with the same 20 meters, before tapering above $50\%$ budget coverage ($K=28$) and reversing on Moderate-PV disjoint circuits ($K=16$, $51.6\%$ coverage, $35.5\%$ zero-censored frequency; Supplementary Table~S24).",
        "Cover letter item 2 concrete value & Exp C",
    )
    txt = replace_exact(
        txt,
        r"Causal post-meter feeder-local ordinary least squares matches $\mathrm{S_0}$ after warmup (\vOlsCap\%, \vOlsFaDays\ vs.\ \vLinFaDays\ false-alarm days in Year~2), while cross-feeder models cover initial post-installation weeks and residual trees cut Year-2 cohort false-alarm days to \vFeFixFaDays--\vPvaFixFaDays\ on a fixed shortlist (with swapped-year temporal-reversal boundaries transparently reported).",
        r"A pure-local ordinary least squares control removes all week-0 $\mathrm{S_0}$ initialization and registry dependence after warmup (feeder-mean AUROC \vPureOlsYTwoFdrAuroc--\vPureOlsYOneFdrAuroc; Supplementary Table~S25), while cross-feeder models cover initial post-installation weeks and residual trees cut Year-2 fixed-list false-alarm days by $24.4\%$--$32.5\%$ (\vLinFaDays\ to \vPvaFixFaDays--\vFeFixFaDays\,d; narrowed in swapped Year~1 and replicated across sustained $\ge 15/\ge 30$-min and 60-min reverse-flow durations in Supplementary Table~S26).",
        "Cover letter item 3 Exp D & Exp E",
    )

    (BASE / "Cover_Letter_SEGAN_v39.tex").write_text(txt, encoding="utf-8")


def compile_latex(stem: str, use_bibtex: bool = True) -> None:
    pdflatex = r"C:\texlive\2026\bin\windows\pdflatex.exe"
    bibtex = r"C:\texlive\2026\bin\windows\bibtex.exe"

    subprocess.run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"], cwd=BASE, check=True, stdout=subprocess.DEVNULL)
    if use_bibtex:
        subprocess.run([bibtex, stem], cwd=BASE, check=True, stdout=subprocess.DEVNULL)
    subprocess.run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"], cwd=BASE, check=True, stdout=subprocess.DEVNULL)
    subprocess.run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"], cwd=BASE, check=True, stdout=subprocess.DEVNULL)


def main() -> None:
    print("[v39] Generating Tables S24-S26, updating 46-CSV S21 & scalars, syncing figures/bib/highlights ...")
    generate_v39_tables_and_scalars()
    sync_figs_bib_highlights_v39()
    build_main_v39()
    build_si_v39()
    build_cover_letter_v39()

    print("[v39] Compiling main_v39_segan.pdf ...")
    compile_latex("main_v39_segan", use_bibtex=True)
    print("[v39] Compiling Supplementary_Information_v39_SEGAN.pdf ...")
    compile_latex("Supplementary_Information_v39_SEGAN", use_bibtex=True)
    print("[v39] Compiling Cover_Letter_SEGAN_v39.pdf ...")
    compile_latex("Cover_Letter_SEGAN_v39", use_bibtex=False)

    for pdf in ["main_v39_segan.pdf", "Supplementary_Information_v39_SEGAN.pdf", "Cover_Letter_SEGAN_v39.pdf"]:
        p = BASE / pdf
        print(f"Compiled {p.name}: {p.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
