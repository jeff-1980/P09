#!/usr/bin/env python3
r"""
P09 v37 Submission Freeze — Non-Destructive Build of SEGAN Final Submission Suite
(Closing All 9 Codex Turn 3 Re-Review Items: 6 P0 + 3 P1):

  [P0-1] Abstract trimmed to ~225 words (strictly <= 250 words per SEGAN Guide for Authors),
         foregrounding the transferable two-stage evaluation framework.
  [P0-2] Updated Fig. 1 & Fig. 3a (from 27_generate_v37_figures.py) + aligned captions showing
         both 25F single-term PVxGHI (91.7%) and parsimonious S0 (95.2%).
  [P0-3] Reconciled ALL Table S8B ranges across Abstract, §3.5, Table 6, Discussion, Conclusion,
         Cover Letter, and SI Table S8B footnote (+0.29--4.35 pp across 67/67 reported points;
         +0.50--1.19 pp Emp / +1.13--1.93 pp Ceil at matched 1.00% FPR; +0.52--2.25 pp Emp /
         +0.47--4.35 pp Ceil at matched 200--300 FA days).
  [P0-4] Removed absolute "consistently lowers" ACI wording; stated exact 66/67 FPR SD (sole
         exception: Y2 PV_Add_30F Emp 0.60% FPR, 0.152% vs 0.146%) and 64/67 Max-FPR counts
         (up to 0.43 pp, median 0.19 pp), why 67 of 72 cells are reported (5 empirical 0.60% /
         200-d cells lack overlapping frontier support), and noted correlated grid evaluations.
  [P0-5] Fixed §3.5 nominal FPR comparison to strictly same-quantile-rule pairs from Table S8
         at alpha_nom = 1.0%: Ceil (0.968--1.005% ACI vs 1.169--1.189% RQ) and Emp
         (1.089--1.103% ACI vs 1.546--1.616% RQ).
  [P0-6] Updated all release references to GitHub release v37.0 and verify_all_v37.py.
  [P1-1] §3.4: "zero placement advantage" -> "no statistically detectable placement advantage".
  [P1-2] Replaced "extrapolation variance" / "out-of-support linear variance" with
         "out-of-support linear error" / "out-of-support RMSE", and added Discussion analysis
         of the 25F vs S0 vs PV+HU 30F prediction-vs-placement-vs-P99 ranking reversal.
  [P1-3] Named specific LLM tools in the Elsevier Generative AI declaration.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
TBL36 = BASE / "generated_tables_v36"
TBL37 = BASE / "generated_tables_v37"


def replace_exact(txt: str, old: str, new: str, label: str) -> str:
    assert old in txt, f"[MISSING TARGET] {label}:\n{old[:260]}"
    return txt.replace(old, new, 1)


def sync_tables_bib_highlights_v37() -> None:
    TBL37.mkdir(parents=True, exist_ok=True)
    for fp in sorted(TBL36.glob("*.tex")):
        new_name = fp.name.replace("_v36_", "_v37_").replace("v36_scalars.tex", "v37_scalars.tex")
        (TBL37 / new_name).write_text(fp.read_text(encoding="utf-8"), encoding="utf-8")

    shutil.copy2(BASE / "references_v36.bib", BASE / "references_v37.bib")
    shutil.copy2(BASE / "references_si_v36.bib", BASE / "references_si_v37.bib")

    hl_txt = "\n".join([
        "One solar-irradiance interaction closes 92% of additive linear-to-tree error gap",
        "Tree placement beats photovoltaic-density ranking by under 1 percentage point",
        "Severity-weighted ranking beats capacity ranking across 8 to 24 meters",
        "Daylight-gated rolling quantiles and conformal feedback trade capture for parity",
        "Stale photovoltaic registries drive post-upgrade feeder error shifts",
    ]) + "\n"
    for i, ln in enumerate(hl_txt.strip().splitlines(), 1):
        assert len(ln) <= 85 and ln.isascii(), f"Highlight {i} invalid ({len(ln)} chars): {ln}"
    (BASE / "Highlights_SEGAN_v37.txt").write_text(hl_txt, encoding="utf-8")


def build_main_v37() -> None:
    txt = (BASE / "main_v36_segan.tex").read_text(encoding="utf-8")

    # Versioned paths & refs v36 -> v37
    txt = txt.replace("generated_tables_v36/v36_scalars", "generated_tables_v37/v37_scalars")
    txt = txt.replace("generated_tables_v36/", "generated_tables_v37/")
    txt = txt.replace("_v36_", "_v37_")
    txt = txt.replace("figures_v36/", "figures_v37/")
    txt = txt.replace(r"\bibliography{references_v36}", r"\bibliography{references_v37}")
    txt = txt.replace("Supplementary_Information_v36_SEGAN.pdf", "Supplementary_Information_v37_SEGAN.pdf")
    txt = txt.replace(r"Supplementary\_Information\_v36\_SEGAN.pdf", r"Supplementary\_Information\_v37\_SEGAN.pdf")
    txt = txt.replace(r"verify\_all\_v36.py", r"verify\_all\_v37.py")
    txt = txt.replace(r"release \texttt{v36.0}", r"release \texttt{v37.0}")

    # [P0-1] Abstract: strictly <= 250 words (~225 words), transferable two-stage framing, exact S8B numbers
    old_abs = r"""Distribution system operators managing rooftop photovoltaic (PV) growth must prioritise staged feeder-head metering under fixed budgets and configure operational alerts after installation. We conduct a deterministic leave-substation-out audit across 200 German low-voltage feeders (121 substations, two years; 194 residential circuits), decoupling meter-free Stage-1 placement from prospective Stage-2 weekly-batch telemetry screening across high-PV extrapolation, overlapping-support five-fold cross-validation, and a swapped-year temporal-reversal check. On continuous unseen-substation root-mean-square error (RMSE), expanding an additive linear baseline from 3 to 24 weather, calendar, and distributed energy resource (DER) features leaves error nearly unchanged (\vPlainLRRmse\ vs.\ \vAddTwoFourRmse\,kW). Adding only the bilinear PV--global horizontal irradiance (GHI) term ($C_{\mathrm{PV}}\cdot I_{\mathrm{GHI}}$) to the 24-feature model reduces RMSE to \vAddTwoFiveRmse\,kW (\vRecAddTwoFivePct\% of the reduction to 30-feature residual gradient-boosted trees, \vPvaRmse\,kW), while pruning the remaining weak covariates in the two-term bilinear model $\mathrm{S_0}$ reaches \vSZeroRmse\,kW (\vRecFromAddPct\%). Under a fixed Stage-2 scorer, the observed placement gains of residual trees over PV-density and bilinear rules were below $1$ percentage point (pp) in the high-PV extrapolation cohort ($+0.89$ and $+0.92$\,pp), although formal $\pm 2.0$\,pp equivalence was not established ($n = 43$ substations); formal equivalence was supported at $K = 80$ in the overlapping-support cohort ($P_{\text{TOST}} < 0.001$) despite trees winning on in-support RMSE. Across 8--24 meters, a representative severity-prioritised policy ($w_f=0.25, w_{\mathrm{P99}}=0.75$) weakly Pareto-dominates installed-PV ranking in \vTZeroDomMin--\vTZeroDomMax\% of substation cluster-bootstrap draws (\vTZeroSubEightyMin--\vTZeroSubEightyMax\% under deduplicated 80\% substation subsampling), before tapering at $K=28$ (\vTZeroDomKTwoEight\% / \vTZeroSubEightyKTwoEight\%) and reversing on a disjoint Moderate-PV subgroup. In daylight-gated weekly screening ($0$\,h nighttime false positives; archived 1--3\,h numerical weather runs stress-tested with synthetic 15--25\% GHI noise), weather-conditioned models outperform daylight climatology and persistence baselines; matched-false-alarm comparisons show that simpler rolling quantiles yield higher pooled capture ($+0.5$--$2.2$\,pp) than weekly Adaptive Conformal Inference (ACI), whereas ACI tightens nominal false-positive tracking and cuts cross-feeder dispersion. Post-meter feeder-local ordinary least squares (OLS) matches $\mathrm{S_0}$ once telemetry accumulates, while cross-feeder models cover initial post-installation weeks and residual trees cut Year-2 false-alarm (FA) days (with year-to-year and stale-registry boundaries quantified)."""

    new_abs = r"""Distribution system operators managing rooftop photovoltaic (PV) growth must prioritise staged feeder-head metering under fixed budgets and configure operational alerts after installation. We present a transferable two-stage leave-substation-out framework decoupling meter-free Stage-1 placement from prospective Stage-2 weekly-batch screening across 200 German low-voltage feeders (121 substations, two years; 194 residential circuits) under high-PV extrapolation, five-fold overlapping-support validation, and a swapped-year temporal-reversal check. On unseen-substation root-mean-square error (RMSE), expanding an additive linear model from 3 to 24 covariates leaves error nearly unchanged (\vPlainLRRmse\ vs.\ \vAddTwoFourRmse\,kW). Adding only the bilinear PV--irradiance term ($C_{\mathrm{PV}}\cdot I_{\mathrm{GHI}}$) reduces RMSE to \vAddTwoFiveRmse\,kW (\vRecAddTwoFivePct\% of the gap to 30-feature residual trees, \vPvaRmse\,kW), while pruning weak covariates in two-term $\mathrm{S_0}$ reaches \vSZeroRmse\,kW (\vRecFromAddPct\%). Under a fixed Stage-2 scorer, observed tree placement gains over PV-density and bilinear rules remain below 1 percentage point (pp) under extrapolation ($+0.89$ and $+0.92$\,pp; formal $\pm 2.0$\,pp equivalence not established on 43 substations, but supported at $K=80$ in-support, $P_{\text{TOST}}<0.001$). Across 8--24 meters, a representative severity-prioritised policy ($25/75$) weakly Pareto-dominates installed-PV ranking in \vTZeroDomMin--\vTZeroDomMax\% of cluster-bootstrap draws (\vTZeroSubEightyMin--\vTZeroSubEightyMax\% deduplicated 80\% subsampling), tapering at $K=28$ and reversing on Moderate-PV disjoint substations. Under daylight-gated weekly screening ($0$\,h nighttime false positives), weather-conditioned models and feeder-local ordinary least squares outperform climatology and persistence; across 67 matched-false-alarm operating points, rolling quantiles yield higher pooled capture ($+0.29$--$4.35$\,pp) whereas weekly Adaptive Conformal Inference improves nominal false-positive tracking and cuts cross-feeder dispersion in 66/67 comparisons."""
    txt = replace_exact(txt, old_abs, new_abs, "Abstract <= 250 words")

    # [P0-2] Fig. 1 & Fig. 3 captions aligned with updated 25F (91.7%) and S0 (95.2%) panels
    txt = replace_exact(
        txt,
        r"Out-of-substation Dual-LSO $P_{\min}$ RMSE decomposition (\vPlainLRRmse\ and \vAddTwoFourRmse\,kW additive linear vs.\ \vDirRmse\,kW direct tree, \vSZeroRmse\,kW bilinear $\mathrm{S_0}$ closing \vRecFromAddPct\% of the gap, and \vPvaRmse\,kW residual tree)",
        r"Out-of-substation Dual-LSO $P_{\min}$ RMSE decomposition (\vPlainLRRmse\ and \vAddTwoFourRmse\,kW additive linear vs.\ \vDirRmse\,kW direct tree, \vAddTwoFiveRmse\,kW single-term 24F+$C_{\mathrm{PV}}\cdot I_{\mathrm{GHI}}$ closing \vRecAddTwoFivePct\% of the gap, \vSZeroRmse\,kW two-term bilinear $\mathrm{S_0}$ closing \vRecFromAddPct\%, and \vPvaRmse\,kW residual tree)",
        "Fig. 1 caption 25F/S0",
    )
    txt = replace_exact(
        txt,
        r"Canonical 30-feature Dual-LSO $P_{\min}$ RMSE isolating the 24-feature additive linear baseline from bilinear $\mathrm{S_0}$, Direct 30F, and residual trees (\vRecFromAddPct\% error recovery driven by $C_{\text{PV}}\cdot I_{\text{GHI}}$).",
        r"Canonical 30-feature Dual-LSO $P_{\min}$ RMSE isolating the 24-feature additive linear baseline from the single-term 25-feature bilinear model (24F+$C_{\text{PV}}\cdot I_{\text{GHI}}$, \vAddTwoFiveRmse\,kW, \vRecAddTwoFivePct\% recovery), two-term bilinear $\mathrm{S_0}$ (\vSZeroRmse\,kW, \vRecFromAddPct\% recovery), Direct 30F, and residual trees.",
        "Fig. 3 caption 25F/S0",
    )

    # [P1-2] Replace "variance" with "out-of-support linear error" / "out-of-support RMSE" in §3.2 & Table 2 caption
    txt = replace_exact(
        txt,
        r"removes an additional $0.31$\,kW of out-of-support linear variance, reaching \textbf{\vSZeroRmse\,kW}",
        r"yields an additional $0.31$\,kW out-of-support RMSE reduction, reaching \textbf{\vSZeroRmse\,kW}",
        "Section 3.2 out-of-support RMSE (para 1)",
    )
    txt = replace_exact(
        txt,
        r"while introducing $+0.31$\,kW extrapolation variance under High-PV shift.",
        r"while adding $+0.31$\,kW of out-of-support linear error under High-PV shift.",
        "Section 3.2 out-of-support linear error (para 2)",
    )
    txt = replace_exact(
        txt,
        r"while parsimonious two-term $\mathrm{S_0}$ removes an extra $0.31$\,kW of extrapolation variance (\vSZeroRmse\,kW, \vRecFromAddPct\%).",
        r"while parsimonious two-term $\mathrm{S_0}$ yields an extra $0.31$\,kW out-of-support RMSE reduction (\vSZeroRmse\,kW, \vRecFromAddPct\%).",
        "Table 2 caption out-of-support RMSE",
    )

    # [P1-1] §3.4: "zero placement advantage" -> "no statistically detectable placement advantage"
    txt = replace_exact(
        txt,
        r"direct same-scorer Stage-1 roster contrasts show \textbf{zero placement advantage for trees over simple rules} across both saturated and non-saturated pools",
        r"direct same-scorer Stage-1 roster contrasts show \textbf{no statistically detectable placement advantage for trees over simple rules} across both saturated and non-saturated pools",
        "Section 3.4 no statistically detectable placement advantage",
    )

    # [P0-3, P0-4, P0-5] §3.5 item 3: reconcile all 67-row Table S8B ranges, remove absolute claims, fix same-rule nominal FPR tracking
    old_s35_matched = r"""Crucially, when both calibrators are compared at \emph{identical realized} 24-h FPR ($0.60\%$, $1.00\%$, $1.50\%$) or \emph{identical total non-event FA days} ($200$--$300$\,d; Supplementary Table~S8B), simpler unadjusted rolling quantiles consistently achieve \textbf{higher pooled capture} than weekly ACI across all three scorers and both years (by $+0.50$--$1.19$\,pp at matched $1.00\%$ FPR and $+1.31$--$2.22$\,pp at matched $200$--$300$ FA days under empirical quantiles; $+1.13$--$1.93$\,pp and $+1.72$--$4.00$\,pp under ceiling quantiles), because ACI's winter-to-spring $\alpha$ relaxation shifts false-alarm budget into shoulder weeks. Conversely, weekly ACI provides two distinct operational benefits: tighter nominal-to-realized FPR calibration ($0.97$--$1.00\%$ realized at $\alpha_{\text{nom}}=1.0\%$ vs.\ $1.55$--$1.62\%$ overshoot for empirical rolling quantiles) and \textbf{lower cross-feeder FPR dispersion} (cutting feeder-level FPR SD by up to $55\%$, e.g.\ $0.087\%$ vs.\ $0.161\%$ on Full-env.\ 30F at matched $1.00\%$ FPR, and trimming worst-feeder max FPR by $0.15$--$0.55$\,pp across both years)."""

    new_s35_matched = r"""Crucially, when both calibrators are compared at \emph{identical realized} 24-h FPR ($0.60\%$, $1.00\%$, $1.50\%$) or \emph{identical total non-event FA days} ($200$--$300$\,d; Supplementary Table~S8B), across all 67 reported (correlated) operating points with overlapping frontier support (5 of 72 empirical $0.60\%$ FPR / $200$-d combinations are omitted because empirical rolling quantiles do not reach those targets even at $\alpha_{\text{nom}}=0.001$), simpler unadjusted rolling quantiles achieve \textbf{higher pooled capture} than weekly ACI in \textbf{67/67} comparisons ($+0.29$--$4.35$\,pp overall: $+0.50$--$1.19$\,pp Emp and $+1.13$--$1.93$\,pp Ceil at matched $1.00\%$ FPR; $+0.52$--$2.25$\,pp Emp and $+0.47$--$4.35$\,pp Ceil at matched $200$--$300$ FA days across both years), because ACI's winter-to-spring $\alpha$ relaxation shifts false-alarm budget into shoulder weeks. Conversely, weekly ACI provides two distinct operational benefits: tighter same-rule nominal-to-realized FPR tracking at $\alpha_{\text{nom}}=1.0\%$ (Supplementary Table~S8: $0.968$--$1.005\%$ vs.\ $1.169$--$1.189\%$ under ceiling quantiles, and $1.089$--$1.103\%$ vs.\ $1.546$--$1.616\%$ under empirical quantiles) and \textbf{lower cross-feeder FPR dispersion}, cutting feeder-level FPR SD in \textbf{66/67} comparisons (median reduction $23.8\%$, up to $54.8\%$, e.g.\ $0.087\%$ vs.\ $0.161\%$ on Full-env.\ 30F Emp at matched $1.00\%$ FPR; sole exception: Year-2 PV+HU 30F Emp at $0.60\%$ FPR, $0.152\%$ vs.\ $0.146\%$) and lowering worst-feeder maximum FPR in \textbf{64/67} comparisons (median $0.19$\,pp, up to $0.43$\,pp; all three exceptions occur at Year-2 $0.60\%$ FPR)."""
    txt = replace_exact(txt, old_s35_matched, new_s35_matched, "Section 3.5 S8B ranges & same-rule nominal FPR")

    # [P0-3] Table 6 row 3: exact S8B range & 66/67 dispersion count
    txt = replace_exact(
        txt,
        r"Rolling quantiles maximize pooled capture ($+0.5$--$2.2$\,pp at matched FPR/FA); ACI equalizes per-feeder FPR dispersion (Table~S8B).",
        r"Rolling quantiles achieve higher pooled capture ($+0.29$--$4.35$\,pp across 67/67 matched operating points); ACI tightens same-rule nominal FPR tracking and lowers cross-feeder FPR SD in 66/67 comparisons (Table~S8B).",
        "Table 6 row 3 S8B ranges",
    )

    # [P1-2] Discussion para 1: highlight 25F vs S0 vs PV+HU 30F prediction-vs-placement-vs-P99 reversal
    txt = replace_exact(
        txt,
        r"and reverse in favor of $\mathrm{S_0}$ in the swapped-year temporal-reversal check. Thus, for DSOs prioritising which unmonitored circuits to instrument,",
        r"and reverse in favor of $\mathrm{S_0}$ in the swapped-year temporal-reversal check. Even within the linear-bilinear progression itself, continuous error, frequency capture, and unmonitored tail risk do not move monotonically together: on High-PV 49 under the fixed PV+HU 30F scorer (Supplementary Table~S20), the 25-feature model (\texttt{Additive\_LR\_24F+PVxGHI}) has higher Dual-LSO RMSE ($11.69$\,kW) than both $\mathrm{S_0}$ ($11.38$\,kW) and PV+HU 30F ($10.96$\,kW), yet attains slightly higher observed capture ($31.66\%$ vs.\ $29.55\%$ and $30.47\%$; $+1.19$\,pp over PV+HU 30F, not formally significance-tested) at the expense of higher worst unmonitored P99 export ($84.5$ vs.\ $78.9$\,kW). Thus, for DSOs prioritising which unmonitored circuits to instrument,",
        "Discussion para 1 25F ranking reversal",
    )

    # [P0-3 & P0-4] Discussion para 3: exact S8B range & 66/67 dispersion
    txt = replace_exact(
        txt,
        r"Crucially, matched-realized-FPR and matched-FA-days comparisons (Supplementary Table~S8B) show that simple rolling quantiles yield $+0.5$--$2.2$\,pp higher pooled capture than weekly ACI across both years, whereas weekly ACI is preferred specifically when operators prioritise nominal FPR tracking and cross-feeder FPR parity (cutting feeder-level FPR SD by up to $55\%$).",
        r"Crucially, matched-realized-FPR and matched-FA-days comparisons across 67 correlated operating points (Supplementary Table~S8B) show that simple rolling quantiles yield $+0.29$--$4.35$\,pp higher pooled capture than weekly ACI in 67/67 comparisons, whereas weekly ACI is preferred specifically when operators prioritise same-rule nominal FPR tracking and cross-feeder FPR parity (lowering feeder-level FPR SD in 66/67 comparisons by up to $54.8\%$ and worst-feeder max FPR in 64/67 comparisons).",
        "Discussion para 3 S8B ranges",
    )

    # [P0-3 & P0-4] Conclusion: exact S8B range & 66/67 dispersion
    txt = replace_exact(
        txt,
        r"simpler rolling quantiles yield $+0.5$--$2.2$\,pp higher pooled capture than weekly ACI at matched realized false-alarm budgets whereas ACI reduces cross-feeder FPR dispersion,",
        r"simpler rolling quantiles yield $+0.29$--$4.35$\,pp higher pooled capture than weekly ACI across 67/67 matched realized false-alarm operating points whereas ACI improves same-rule nominal FPR tracking and lowers cross-feeder FPR dispersion in 66/67 comparisons,",
        "Conclusion S8B ranges",
    )

    # [P1-3] Elsevier Generative AI declaration: name specific tools used
    txt = replace_exact(
        txt,
        r"During the preparation of this work, the authors used large language model assistants to assist with manuscript language polishing, LaTeX formatting, and scripting assistance.",
        r"During the preparation of this work, the authors used large language model assistants (Google Gemini and OpenAI Codex) to assist with manuscript language polishing, LaTeX formatting, and scripting assistance.",
        "Generative AI named tools",
    )

    # Code availability: reference v37 figure/build scripts & release v37.0 (with \allowbreak to prevent overfull hbox)
    txt = replace_exact(
        txt,
        r"(\texttt{17\_run\_v34\_canonical.py}, \texttt{18\_run\_v34\_confirmations\_and\_\allowbreak exp4.py}, \texttt{25\_run\_v36\_targeted\_ablations.py})",
        r"(\texttt{17\_run\_v34\_canonical.py}, \texttt{18\_run\_v34\_confirmations\_and\_\allowbreak exp4.py}, \texttt{25\_run\_v36\_\allowbreak targeted\_ablations.py}, \texttt{27\_generate\_\allowbreak v37\_figures.py}, \texttt{28\_build\_\allowbreak v37\_submission.py})",
        "Code availability v37 scripts",
    )

    (BASE / "main_v37_segan.tex").write_text(txt, encoding="utf-8")


def build_si_v37() -> None:
    txt = (BASE / "Supplementary_Information_v36_SEGAN.tex").read_text(encoding="utf-8")

    # Versioned paths v36 -> v37 (KEEP results_v36/ untouched because Exp A/B CSVs live in results_v36/)
    txt = txt.replace("generated_tables_v36/v36_scalars", "generated_tables_v37/v37_scalars")
    txt = txt.replace("generated_tables_v36/", "generated_tables_v37/")
    txt = txt.replace("_v36_", "_v37_")
    txt = txt.replace(r"\bibliography{references_v36,references_si_v36}", r"\bibliography{references_v37,references_si_v37}")
    txt = txt.replace(r"verify\_all\_v36.py", r"verify\_all\_v37.py")

    # Table S1A script pipeline
    txt = replace_exact(
        txt,
        r"\texttt{25\_run\_v36\_targeted\_ablations.py} $\to$ \texttt{26\_build\_v36\_submission.py} $\to$ \texttt{verify\_all\_v37.py}.",
        r"\texttt{25\_run\_v36\_targeted\_ablations.py} $\to$ \texttt{27\_generate\_v37\_figures.py} $\to$ \texttt{28\_build\_v37\_submission.py} $\to$ \texttt{verify\_all\_v37.py}.",
        "SI Table S1A pipeline",
    )

    # [P0-3 & P0-4] Table S8B footnote: remove "consistently lowers", explain 67/72, exact counts, correlated grid note
    old_s8b_note = r"""\noindent\footnotesize Note: Interpolated along the monotone empirical frontier generated over 18 nominal levels $\alpha_{\text{nom}} \in [0.001, 0.025]$ (\texttt{results\_v36/v36\_expB\_aci\_vs\_rq\_dense\_frontier.csv}; 20 monitored feeders on Fixed $\mathrm{S_0}$ Top-20). Across all three scorers and both years, unadjusted rolling quantiles yield higher pooled capture ($\Delta\text{Cap.} < 0$) at matched realized 24-h FPR or matched total FA days, whereas weekly ACI consistently lowers cross-feeder FPR standard deviation ($\Delta\text{SD} < 0$) and worst-feeder maximum FPR."""

    new_s8b_note = r"""\noindent\footnotesize Note: Interpolated along the monotone empirical frontier generated over 18 nominal levels $\alpha_{\text{nom}} \in [0.001, 0.025]$ (\texttt{results\_v36/v36\_expB\_aci\_vs\_rq\_dense\_frontier.csv}; 20 monitored feeders on Fixed $\mathrm{S_0}$ Top-20). Of 72 attempted grid combinations (2 cohorts $\times$ 3 scorers $\times$ 2 quantile rules $\times$ 6 targets), 67 have overlapping empirical frontier support and are reported; 5 empirical-rule combinations (\texttt{Y2 S0 Emp 0.60\% FPR}, \texttt{Y2 S0 Emp 200\,d FA}, and \texttt{Y1 Swap S0/PV\_Add/Full\_Env Emp 0.60\% FPR}) are omitted because \texttt{RollingQuantile\_NoACI\_Emp} never reached $\le 0.60\%$ FPR or $\le 200$\,d even at $\alpha_{\text{nom}} = 0.001$. These 67 rows represent correlated grid evaluations across shared feeders and years rather than independent statistical replicates. Unadjusted rolling quantiles achieve higher pooled capture ($\Delta\text{Cap.} < 0$) in 67/67 reported points ($+0.29$--$4.35$\,pp overall: $+0.50$--$1.19$\,pp Emp and $+1.13$--$1.93$\,pp Ceil at matched $1.00\%$ FPR; $+0.52$--$2.25$\,pp Emp and $+0.47$--$4.35$\,pp Ceil at matched $200$--$300$ FA days). Weekly ACI lowers cross-feeder FPR standard deviation ($\Delta\text{SD} < 0$) in 66/67 comparisons (median reduction $23.8\%$, up to $54.8\%$; sole exception: Year-2 \texttt{PV\_Add\_30F} Emp at $0.60\%$ FPR, $0.152\%$ vs.\ $0.146\%$) and lowers worst-feeder maximum FPR in 64/67 comparisons (median $0.19$\,pp, up to $0.43$\,pp; all three exceptions occur at Year-2 $0.60\%$ FPR)."""
    txt = replace_exact(txt, old_s8b_note, new_s8b_note, "SI Table S8B footnote")

    # Note 5: release v37.0
    txt = replace_exact(
        txt,
        r"Release \texttt{v36.0} consolidates the canonical \texttt{v34.0} pipeline",
        r"Release \texttt{v37.0} consolidates the canonical \texttt{v34.0} pipeline",
        "SI Note 5 release v37.0",
    )

    (BASE / "Supplementary_Information_v37_SEGAN.tex").write_text(txt, encoding="utf-8")


def build_cover_letter_v37() -> None:
    txt = (BASE / "Cover_Letter_SEGAN_v36.tex").read_text(encoding="utf-8")
    txt = txt.replace("generated_tables_v36/v36_scalars", "generated_tables_v37/v37_scalars")

    txt = replace_exact(
        txt,
        r"while parsimonious two-term $\mathrm{S_0}$ removes an extra $0.31$\,kW of extrapolation variance (\vSZeroRmse\,kW, \vRecFromAddPct\%).",
        r"while parsimonious two-term $\mathrm{S_0}$ yields an extra $0.31$\,kW out-of-support RMSE reduction (\vSZeroRmse\,kW, \vRecFromAddPct\%).",
        "Cover letter item 1 out-of-support RMSE",
    )
    txt = replace_exact(
        txt,
        r"Matched-false-alarm comparisons clarify that simpler rolling quantiles achieve $+0.5$--$2.2$\,pp higher pooled capture than weekly ACI, whereas ACI tightens nominal false-positive tracking and cuts cross-feeder dispersion.",
        r"Matched-false-alarm comparisons across 67 reported operating points clarify that simpler rolling quantiles achieve $+0.29$--$4.35$\,pp higher pooled capture than weekly ACI (67/67 comparisons), whereas ACI tightens same-rule nominal false-positive tracking and lowers cross-feeder dispersion in 66/67 comparisons.",
        "Cover letter item 3 S8B ranges",
    )

    (BASE / "Cover_Letter_SEGAN_v37.tex").write_text(txt, encoding="utf-8")


def compile_latex(stem: str, use_bibtex: bool = True) -> None:
    pdflatex = r"C:\texlive\2026\bin\windows\pdflatex.exe"
    bibtex = r"C:\texlive\2026\bin\windows\bibtex.exe"

    subprocess.run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"], cwd=BASE, check=True, stdout=subprocess.DEVNULL)
    if use_bibtex:
        subprocess.run([bibtex, stem], cwd=BASE, check=True, stdout=subprocess.DEVNULL)
    subprocess.run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"], cwd=BASE, check=True, stdout=subprocess.DEVNULL)
    subprocess.run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"], cwd=BASE, check=True, stdout=subprocess.DEVNULL)


def main() -> None:
    print("[v37] Building tables, bib, highlights, and TeX sources ...")
    sync_tables_bib_highlights_v37()
    build_main_v37()
    build_si_v37()
    build_cover_letter_v37()

    print("[v37] Compiling main_v37_segan.pdf ...")
    compile_latex("main_v37_segan", use_bibtex=True)
    print("[v37] Compiling Supplementary_Information_v37_SEGAN.pdf ...")
    compile_latex("Supplementary_Information_v37_SEGAN", use_bibtex=True)
    print("[v37] Compiling Cover_Letter_SEGAN_v37.pdf ...")
    compile_latex("Cover_Letter_SEGAN_v37", use_bibtex=False)

    for pdf in ["main_v37_segan.pdf", "Supplementary_Information_v37_SEGAN.pdf", "Cover_Letter_SEGAN_v37.pdf"]:
        p = BASE / pdf
        print(f"Compiled {p.name}: {p.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
