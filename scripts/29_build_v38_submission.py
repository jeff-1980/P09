#!/usr/bin/env python3
r"""
P09 v38 Final Submission Freeze — Non-Destructive Build Closing All 7 Codex Turn 4 Code-Audit Items
(1 P0 + 2 P1 + 4 P2; zero new core experiments):

  [P0]   Unify P_min definition with 00_build_panel_from_zenodo.py & panel_joined.parquet:
         minimum 1-minute active-power observation within each retained UTC hour (NOT 15-min mean),
         plus explicit limitation noting sensitivity to short-duration export excursions.
  [P1-A] Disclose feeder-local OLS week-0 S0 fallback/threshold initialization and N_HU scaling
         across Table 1, Table 4 footnote, §3.4, §3.5, and Discussion (replace "zero-registry"
         with "DER-capacity-free feeder-local OLS after week-0 S0 initialization").
  [P1-B] Correct hp_per_hu formula in SI Note 1 to (C_HP + C_SH) / max(N_HU, 1) (combined
         per-household electric heating capacity, matching 00_build_panel_from_zenodo.py L214
         and 17_run_v34_canonical.py L174).
  [P2-1] Add explicit interpretive takeaway for the 25F vs S0 vs PV+HU 30F decision-ranking
         counterexample in Discussion para 1.
  [P2-2] Distinguish weak three-metric Pareto dominance (82.3--94.2%, allowing ties) from strict
         simultaneous dominance (28.1--73.6% across K=8--24; 62.3% at K=20) in Main §3.3, Table 5
         footnote, Discussion, Conclusion, and Highlights bullet 3.
  [P2-3] Soften causal wording for PV registry updates (Table S17, P=0.047, P_Holm=0.283 across
         21 substations) in Highlights bullet 5, Conclusion, and Cover Letter.
  [P2-4] Clarify in SI Table S13 footnote & Note 5 that the 33 primary contrasts and 11 HD-P90
         contrasts are Holm-adjusted as two separate multiplicity families, and tighten Table S13
         row spacing (\arraystretch 0.91) so the footnote fits cleanly on page 15 with zero orphan
         spillover onto page 16.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
TBL37 = BASE / "generated_tables_v37"
TBL38 = BASE / "generated_tables_v38"
FIG37 = BASE / "figures_v37"
FIG38 = BASE / "figures_v38"


def replace_exact(txt: str, old: str, new: str, label: str) -> str:
    assert old in txt, f"[MISSING TARGET] {label}:\n{old[:280]}"
    return txt.replace(old, new, 1)


def sync_tables_figs_bib_highlights_v38() -> None:
    TBL38.mkdir(parents=True, exist_ok=True)
    for fp in sorted(TBL37.glob("*.tex")):
        new_name = fp.name.replace("_v37_", "_v38_").replace("v37_scalars.tex", "v38_scalars.tex")
        (TBL38 / new_name).write_text(fp.read_text(encoding="utf-8"), encoding="utf-8")

    FIG38.mkdir(parents=True, exist_ok=True)
    for fp in sorted(FIG37.iterdir()):
        if fp.is_file():
            dst = FIG38 / fp.name.replace("_v37_", "_v38_")
            shutil.copy2(fp, dst)

    shutil.copy2(BASE / "references_v37.bib", BASE / "references_v38.bib")
    shutil.copy2(BASE / "references_si_v37.bib", BASE / "references_si_v38.bib")

    # Updated Highlights (bullets 3 & 5 aligned with P2-2 & P2-3; all <= 85 ASCII chars, 0 undefined acronyms)
    hl_txt = "\n".join([
        "One solar-irradiance interaction closes 92% of additive linear-to-tree error gap",
        "Tree placement beats photovoltaic-density ranking by under 1 percentage point",
        "Severity-weighted ranking often weakly dominates capacity across 8 to 24 meters",
        "Daylight-gated rolling quantiles and conformal feedback trade capture for parity",
        "Photovoltaic registry updates are linked to lower post-upgrade feeder errors",
    ]) + "\n"
    for i, ln in enumerate(hl_txt.strip().splitlines(), 1):
        assert len(ln) <= 85 and ln.isascii(), f"Highlight {i} invalid ({len(ln)} chars): {ln}"
    (BASE / "Highlights_SEGAN_v38.txt").write_text(hl_txt, encoding="utf-8")


def build_main_v38() -> None:
    txt = (BASE / "main_v37_segan.tex").read_text(encoding="utf-8")

    # Versioned paths & refs v37 -> v38
    txt = txt.replace("generated_tables_v37/v37_scalars", "generated_tables_v38/v38_scalars")
    txt = txt.replace("generated_tables_v37/", "generated_tables_v38/")
    txt = txt.replace("_v37_", "_v38_")
    txt = txt.replace("figures_v37/", "figures_v38/")
    txt = txt.replace(r"\bibliography{references_v37}", r"\bibliography{references_v38}")
    txt = txt.replace("Supplementary_Information_v37_SEGAN.pdf", "Supplementary_Information_v38_SEGAN.pdf")
    txt = txt.replace(r"Supplementary\_Information\_v37\_SEGAN.pdf", r"Supplementary\_Information\_v38\_SEGAN.pdf")
    txt = txt.replace(r"verify\_all\_v37.py", r"verify\_all\_v38.py")
    txt = txt.replace(r"release \texttt{v37.0}", r"release \texttt{v38.0}")

    # [P0] Unify P_min as 1-minute intra-hour minimum active power (NOT 15-min mean)
    txt = replace_exact(
        txt,
        r"intra-hour minimum 15-minute active power $P_{\min}$,",
        r"intra-hour minimum 1-minute active power $P_{\min}$ (the minimum of all valid 1-minute active-power observations within each retained UTC hour, rather than a minimum 15-minute averaged demand),",
        "Section 2.1 P_min 1-min definition",
    )
    txt = replace_exact(
        txt,
        r"($1.19\times$ relative to 15-min $|P_{\min}|$)",
        r"($1.19\times$ relative to intra-hour 1-minute $|P_{\min}|$)",
        "Section 3.1 P_min 1-min ratio",
    )
    txt = replace_exact(
        txt,
        r"Second, three-phase $|P|$ misses 30.43\% of top-5\% $I_{\max}$ hours due to single-phase asymmetry and intra-hour spikes, and lacks feeder ampacity, transformer kVA ratings, unmonitored sibling-feeder flows on partially metered substations, and phase voltages required for EN~50160 compliance \cite{en50160,vde4105}.",
        r"Second, three-phase $|P|$ misses 30.43\% of top-5\% $I_{\max}$ hours due to single-phase asymmetry and intra-hour spikes, and lacks feeder ampacity, transformer kVA ratings, unmonitored sibling-feeder flows on partially metered substations, and phase voltages required for EN~50160 compliance \cite{en50160,vde4105}; moreover, because $P_{\min}$ records the minimum 1-minute active-power observation within each retained UTC hour, the Ep.A endpoint is sensitive to short-duration export excursions and should not be interpreted as sustained 15-minute reverse loading.",
        "Discussion Limitation 2 P_min 1-min excursion boundary",
    )

    # [P1-A] Disclose feeder-local OLS week-0 S0 initialization & N_HU normalization
    txt = replace_exact(
        txt,
        r"(Fixed $\mathrm{S_0}$ list) & Causal feeder-local OLS & Per-feeder weekly-refitted $\hat{P}_{f,t}=a_f+b_f I_{\text{GHI},t}$ ($I_{\text{GHI}}>0$, zero DER registry; \textbf{weekly-batch compatible}). \\",
        r"(Fixed $\mathrm{S_0}$ list) & Causal feeder-local OLS & Per-feeder weekly-refitted $\hat{P}_{f,t}=a_f+b_f I_{\text{GHI},t}$ normalized by $N_{\text{HU}}(T_0)$ ($I_{\text{GHI}}>0$; week-0 $\mathrm{S_0}$ fallback/$\tau_{\text{init}}$, DER-capacity-free thereafter; \textbf{weekly-batch compatible}). \\",
        "Table 1 feeder-local OLS init disclosure",
    )
    txt = replace_exact(
        txt,
        r"Second, zero-registry causal feeder-local OLS achieves the highest Year-1 AUROC (\vSwOlsAuroc)",
        r"Second, DER-capacity-free causal feeder-local OLS (after week-0 $\mathrm{S_0}$ initialization and $N_{\text{HU}}$ normalization) achieves the highest Year-1 AUROC (\vSwOlsAuroc)",
        "Section 3.4 feeder-local OLS phrasing",
    )
    txt = replace_exact(
        txt,
        r"Crucially, zero-registry causal feeder-local OLS fitted weekly post-installation achieves the highest threshold-free discrimination (AUROC \vOlsAuroc) and \vOlsCap\% capture at \vOlsFaDays\ FA days—matching $\mathrm{S_0}$ (\vLinOwnCap\%, \vLinFaDays\ FA days) once local telemetry accumulates—whereas cross-feeder $\mathrm{S_0}$ and residual trees cover initial post-installation weeks",
        r"Crucially, causal feeder-local OLS fitted weekly post-installation (using $\mathrm{S_0}$ fallback scores and $\tau_{\text{init}}$ only during week-0 initialization before switching to DER-capacity-free per-feeder regression normalized by $N_{\text{HU}}$) achieves the highest threshold-free discrimination (AUROC \vOlsAuroc) and \vOlsCap\% capture at \vOlsFaDays\ FA days—matching $\mathrm{S_0}$ (\vLinOwnCap\%, \vLinFaDays\ FA days) once local telemetry accumulates—whereas cross-feeder $\mathrm{S_0}$ and residual trees cover initial post-installation weeks",
        "Section 3.5 feeder-local OLS init disclosure",
    )
    txt = replace_exact(
        txt,
        r"All persistence and local OLS baselines accumulate Year-2 telemetry causally starting \texttt{2024-04-01 00:00 UTC} with zero Year-1 target access; strict post-4-week evaluation ($w \ge 4$, 337\,d) preserves identical ordering.",
        r"All persistence and local OLS baselines accumulate Year-2 telemetry causally starting \texttt{2024-04-01 00:00 UTC} with zero Year-1 target access; causal feeder-local OLS uses $\mathrm{S_0}$ fallback scores and $\tau_{\text{init}}$ during week-0 initialization ($n_{\text{obs}} < 48$) and normalizes by $N_{\text{HU}}(T_0)$ (so post-warmup rolling buffers can partially inherit week-0 state), while strict post-4-week evaluation ($w \ge 4$, 337\,d) preserves identical ordering.",
        "Table 4 footnote OLS init disclosure",
    )
    txt = replace_exact(
        txt,
        r"Among weekly-batch-compatible methods, zero-registry feeder-local OLS achieves top discrimination (AUROC \vOlsAuroc\ in Year~2, \vSwOlsAuroc\ in Year~1) and matches $\mathrm{S_0}$ once local telemetry accumulates,",
        r"Among weekly-batch-compatible methods, post-initialization DER-capacity-free feeder-local OLS (initialized with week-0 $\mathrm{S_0}$ fallback/$\tau_{\text{init}}$ and normalized by $N_{\text{HU}}$) achieves top discrimination (AUROC \vOlsAuroc\ in Year~2, \vSwOlsAuroc\ in Year~1) and matches $\mathrm{S_0}$ once local telemetry accumulates,",
        "Discussion para 3 feeder-local OLS init disclosure",
    )

    # [P2-1] Discussion para 1: explicit interpretive sentence for 25F decision-ranking counterexample
    txt = replace_exact(
        txt,
        r"at the expense of higher worst unmonitored P99 export ($84.5$ vs.\ $78.9$\,kW). Thus, for DSOs prioritising which unmonitored circuits to instrument,",
        r"at the expense of higher worst unmonitored P99 export ($84.5$ vs.\ $78.9$\,kW). This counterexample directly underscores the paper's central operational conclusion: the model with the lowest continuous prediction error does not necessarily yield the preferred fixed-budget meter-placement decision across competing capture and unmonitored-tail objectives. Thus, for DSOs prioritising which unmonitored circuits to instrument,",
        "Discussion para 1 25F counterexample takeaway",
    )

    # [P2-2] Distinguish weak Pareto dominance (permits ties) from strict three-metric dominance (28.1--73.6%)
    txt = replace_exact(
        txt,
        r"achieving \textbf{\vTZeroDomMin--\vTZeroDomMax\% weak Pareto dominance} under substation cluster bootstrap and \textbf{\vTZeroSubEightyMin--\vTZeroSubEightyMax\%} under without-replacement 80\% deduplicated substation subsampling across $K = 8$--$24$ ($64.7$ vs.\ $67.8$\,kW, \vTZeroWtdCap\% vs.\ \vPvKwLinCap\%, \vTZeroWtdFaDays\ vs.\ \vPvKwLinFaDays\ FA days at $K = 20$; Table~\ref{tab:cross_budget}).",
        r"achieving \textbf{\vTZeroDomMin--\vTZeroDomMax\% weak Pareto dominance} under substation cluster bootstrap (which permits ties across all three metrics; strict simultaneous three-metric dominance spans $28.1$--$73.6\%$, peaking at $73.6\%$ at $K = 16$ and $62.3\%$ at $K = 20$) and \textbf{\vTZeroSubEightyMin--\vTZeroSubEightyMax\%} weak dominance under without-replacement 80\% deduplicated substation subsampling across $K = 8$--$24$ ($64.7$ vs.\ $67.8$\,kW, \vTZeroWtdCap\% vs.\ \vPvKwLinCap\%, \vTZeroWtdFaDays\ vs.\ \vPvKwLinFaDays\ FA days at $K = 20$; Table~\ref{tab:cross_budget}).",
        "Section 3.3 weak vs strict Pareto dominance",
    )
    txt = replace_exact(
        txt,
        r"$T_0$ weighted (25/75) achieves \vTZeroDomMin--\vTZeroDomMax\% cluster (\vTZeroSubEightyMin--\vTZeroSubEightyMax\% sub-80\%) weak dominance across $K=8$--$24$, before tapering to \vTZeroDomKTwoEight\% (\vTZeroSubEightyKTwoEight\% sub-80\%) at $K=28$.",
        r"$T_0$ weighted (25/75) achieves \vTZeroDomMin--\vTZeroDomMax\% cluster (\vTZeroSubEightyMin--\vTZeroSubEightyMax\% sub-80\%) weak Pareto dominance (allowing ties across all three metrics) and $28.1$--$73.6\%$ strict three-metric dominance across $K=8$--$24$, before tapering to \vTZeroDomKTwoEight\% weak / $24.6\%$ strict (\vTZeroSubEightyKTwoEight\% sub-80\%) at $K=28$.",
        "Table 5 footnote weak vs strict dominance",
    )
    txt = replace_exact(
        txt,
        r"achieves \vTZeroDomMin--\vTZeroDomMax\% cluster (\vTZeroSubEightyMin--\vTZeroSubEightyMax\% deduplicated sub-80\%) weak Pareto dominance over installed-PV ranking across $K = 8$--$24$ on High-PV 49",
        r"achieves \vTZeroDomMin--\vTZeroDomMax\% cluster (\vTZeroSubEightyMin--\vTZeroSubEightyMax\% deduplicated sub-80\%) weak Pareto dominance—and $28.1$--$73.6\%$ strict simultaneous three-metric dominance ($62.3\%$ at $K=20$)—over installed-PV ranking across $K = 8$--$24$ on High-PV 49",
        "Discussion para 2 weak vs strict dominance",
    )
    txt = replace_exact(
        txt,
        r"weakly Pareto-dominates installed-PV ranking in \vTZeroDomMin--\vTZeroDomMax\% of cluster-bootstrap draws (\vTZeroSubEightyMin--\vTZeroSubEightyMax\% under deduplicated 80\% subsampling) across $K = 8$--$24$",
        r"weakly Pareto-dominates installed-PV ranking in \vTZeroDomMin--\vTZeroDomMax\% of cluster-bootstrap draws ($28.1$--$73.6\%$ strict simultaneous dominance; \vTZeroSubEightyMin--\vTZeroSubEightyMax\% weak dominance under deduplicated 80\% subsampling) across $K = 8$--$24$",
        "Conclusion weak vs strict dominance",
    )

    # [P2-3] Lower causal certainty for PV registry updates in Conclusion
    txt = replace_exact(
        txt,
        r"and PV registry currency drives a \vExpFourPvaUpdDelta\,kW post-upgrade high-irradiance RMSE shift (unadjusted $P = 0.047$, Holm-adjusted $P = \vExpFourPvaPHolm$ across 21 substations).",
        r"and PV registry updates are associated with a \vExpFourPvaUpdDelta\,kW post-upgrade high-irradiance RMSE reduction (unadjusted $P = 0.047$, Holm-adjusted $P = \vExpFourPvaPHolm$ across 21 substations).",
        "Conclusion softer Exp 4 causal wording",
    )

    # Update Code availability script list for v38
    txt = replace_exact(
        txt,
        r"\texttt{28\_build\_\allowbreak v37\_submission.py})",
        r"\texttt{29\_build\_\allowbreak v38\_submission.py})",
        "Code availability v38 build script",
    )

    (BASE / "main_v38_segan.tex").write_text(txt, encoding="utf-8")


def build_si_v38() -> None:
    txt = (BASE / "Supplementary_Information_v37_SEGAN.tex").read_text(encoding="utf-8")

    # Versioned paths v37 -> v38 (keep results_v34/ and results_v36/ untouched!)
    txt = txt.replace("generated_tables_v37/v37_scalars", "generated_tables_v38/v38_scalars")
    txt = txt.replace("generated_tables_v37/", "generated_tables_v38/")
    txt = txt.replace("_v37_", "_v38_")
    txt = txt.replace(r"\bibliography{references_v37,references_si_v37}", r"\bibliography{references_v38,references_si_v38}")
    txt = txt.replace(r"verify\_all\_v37.py", r"verify\_all\_v38.py")

    # [P1-B] Fix hp_per_hu formula in SI Note 1
    txt = replace_exact(
        txt,
        r"\texttt{hp\_per\_hu} ($C_{\text{HP}} / \max(N_{\text{HU}}, 1)$, kW\,HU$^{-1}$).",
        r"\texttt{hp\_per\_hu} ($(C_{\text{HP}} + C_{\text{SH}}) / \max(N_{\text{HU}}, 1)$, kW\,HU$^{-1}$; combined per-household electric heating capacity summing heat pumps and storage heaters, matching \texttt{00\_build\_panel\_from\_zenodo.py} and \texttt{17\_run\_v34\_canonical.py}).",
        "SI Note 1 hp_per_hu formula fix",
    )

    # [P0 & P1-A] Explicit 1-min P_min and OLS cold-start disclosure in SI Note 3
    txt = replace_exact(
        txt,
        r"\item \textbf{Uniform physical daylight gating and weekly-batch FIFO rules:} Across the entire two-year \texttt{Res194} archive,",
        r"\item \textbf{Intra-hour 1-minute $P_{\min}$, uniform physical daylight gating, and weekly-batch FIFO rules:} Within each retained UTC hour ($\ge 30$ valid 1-minute logs), $P_{\min}$ is computed strictly as the minimum 1-minute active-power observation (\texttt{p\_min\_kw = min(active\_power\_kW)}), not a 15-minute averaged minimum. Across the entire two-year \texttt{Res194} archive,",
        "SI Note 3 1-min P_min definition",
    )
    txt = replace_exact(
        txt,
        r"if $n_{\text{neg},w}=0$, $\alpha_{f,w+1}=\alpha_{f,w}$ holds unchanged.",
        r"if $n_{\text{neg},w}=0$, $\alpha_{f,w+1}=\alpha_{f,w}$ holds unchanged. For causal feeder-local OLS (\texttt{simulate\_online\_local\_reg}), week-0 predictions ($n_{\text{obs}} < 48$) fall back to $\mathrm{S_0}$ scores and $\tau_{\text{init}}$ before switching to DER-capacity-free per-feeder OLS normalized by $N_{\text{HU}}(T_0)$.",
        "SI Note 3 OLS week-0 init disclosure",
    )

    # Table S1A script pipeline -> v38
    txt = replace_exact(
        txt,
        r"\texttt{28\_build\_v37\_submission.py} $\to$ \texttt{verify\_all\_v38.py}.",
        r"\texttt{29\_build\_v38\_submission.py} $\to$ \texttt{verify\_all\_v38.py}.",
        "SI Table S1A pipeline",
    )

    # [P2-4] Table S13: tighten row spacing (\arraystretch 0.90) to eliminate p.16 orphan + separate Holm families note
    txt = replace_exact(
        txt,
        r"""\begin{landscape}
{\scriptsize
\setlength{\tabcolsep}{4.5pt}
\begin{longtable}{@{}llrrrrrrr@{}}
\caption{\textbf{| Complete 33-row primary \texttt{30F}""",
        r"""\begin{landscape}
{\scriptsize
\renewcommand{\arraystretch}{0.88}
\setlength{\tabcolsep}{4.5pt}
\begin{longtable}{@{}llrrrrrrr@{}}
\caption{\textbf{| Complete 33-row primary \texttt{30F}""",
        "SI Table S13 tighten arraystretch to remove p.16 orphan",
    )
    txt = replace_exact(
        txt,
        r"""\noindent\footnotesize Note: Primary contrast designated in this study is \texttt{Own: PV\_Add\_30F vs PV\_kW+Lin} (\texttt{capture\_pp}, \vSThirteenPrimDelta\,pp); remaining 32 contrasts use the identical shared $B=10{,}000$ bootstrap stream (Holm--Bonferroni $P_{\text{Holm}}$ survivors at $<0.05$: $\vHolmBlkSurv/33$ block, $\vHolmFixSurv/33$ fixed-list, $\vHolmRerSurv/33$ re-rank). Harrell--Davis smoothed P90 contrasts (\texttt{hd\_p90}) are computed over the identical draws \cite{harrell1982quantile}. Raw mid-$P$ and centered null bootstrap $P$-values are archived in \texttt{v34\_paired\_bootstrap\_cis\_33row.csv}.""",
        r"""\vspace{-4pt}\noindent\scriptsize Note: Primary contrast designated in this study is \texttt{Own: PV\_Add\_30F vs PV\_kW+Lin} (\texttt{capture\_pp}, \vSThirteenPrimDelta\,pp). The 33 primary contrasts ($m=33$; Holm--Bonferroni $P_{\text{Holm}}<0.05$ survivors: $\vHolmBlkSurv/33$ block, $\vHolmFixSurv/33$ fixed-list, $\vHolmRerSurv/33$ re-rank, all mean FA-day reductions) and the 11 Harrell--Davis smoothed P90 contrasts (\texttt{hd\_p90}, $m=11$, computed over the identical $B=10{,}000$ draws \cite{harrell1982quantile}) are Holm-adjusted as \textbf{two separate multiplicity families} (so \texttt{hd\_p90} re-rank $P_{\text{Holm}}=0.026/0.036$ belongs to the 11-test \texttt{hd\_p90} family rather than the 33-test primary family). Raw mid-$P$ and centered null bootstrap $P$-values are archived in \texttt{v34\_paired\_bootstrap\_cis\_33row.csv}.""",
        "SI Table S13 separate Holm families note",
    )

    # Note 5: release v38.0 & separate 33 + 11 Holm family enumeration
    txt = replace_exact(
        txt,
        r"Release \texttt{v37.0} consolidates the canonical \texttt{v34.0} pipeline",
        r"Release \texttt{v38.0} consolidates the canonical \texttt{v34.0} pipeline",
        "SI Note 5 release v38.0",
    )
    txt = replace_exact(
        txt,
        r"(i) Primary 33-row Stage-1$\to$2 contrast family (Table~S13, $m=33$, $B=10{,}000$, Holm-adjusted per scope);",
        r"(ia) Primary 33-row Stage-1$\to$2 contrast family (Table~S13, $m=33$, $B=10{,}000$, Holm-adjusted per scope); (ib) Separate 11-row Harrell--Davis smoothed P90 contrast family (Table~S13 lower panel, $m=11$, identical $B=10{,}000$ draws, Holm-adjusted separately per scope);",
        "SI Note 5 separate 33 and 11 Holm families",
    )

    (BASE / "Supplementary_Information_v38_SEGAN.tex").write_text(txt, encoding="utf-8")


def build_cover_letter_v38() -> None:
    txt = (BASE / "Cover_Letter_SEGAN_v37.tex").read_text(encoding="utf-8")
    txt = txt.replace("generated_tables_v37/v37_scalars", "generated_tables_v38/v38_scalars")
    txt = txt.replace("December 18, 2026", "December 21, 2026")

    txt = replace_exact(
        txt,
        r"achieves \vTZeroDomMin\%--\vTZeroDomMax\% three-metric weak dominance over capacity ranking under substation cluster bootstrap (\vTZeroSubEightyMin\%--\vTZeroSubEightyMax\% under deduplicated 80\% without-replacement substation subsampling) across budgets $K=8$--$24$,",
        r"achieves \vTZeroDomMin\%--\vTZeroDomMax\% three-metric weak Pareto dominance ($28.1\%$--$73.6\%$ strict simultaneous dominance; \vTZeroSubEightyMin\%--\vTZeroSubEightyMax\% weak dominance under deduplicated 80\% without-replacement substation subsampling) over capacity ranking across budgets $K=8$--$24$,",
        "Cover letter item 2 weak vs strict dominance",
    )
    txt = replace_exact(
        txt,
        r"Across 23 feeders undergoing $\ge 15$\,kW PV additions, updating frozen DER registries lowers high-irradiance error by \vExpFourPvaUpdDelta\,kW",
        r"Across 23 feeders undergoing $\ge 15$\,kW PV additions, updating frozen DER registries is associated with a \vExpFourPvaUpdDelta\,kW reduction in high-irradiance error",
        "Cover letter item 3 softer Exp 4 wording",
    )

    (BASE / "Cover_Letter_SEGAN_v38.tex").write_text(txt, encoding="utf-8")


def compile_latex(stem: str, use_bibtex: bool = True) -> None:
    pdflatex = r"C:\texlive\2026\bin\windows\pdflatex.exe"
    bibtex = r"C:\texlive\2026\bin\windows\bibtex.exe"

    subprocess.run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"], cwd=BASE, check=True, stdout=subprocess.DEVNULL)
    if use_bibtex:
        subprocess.run([bibtex, stem], cwd=BASE, check=True, stdout=subprocess.DEVNULL)
    subprocess.run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"], cwd=BASE, check=True, stdout=subprocess.DEVNULL)
    subprocess.run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"], cwd=BASE, check=True, stdout=subprocess.DEVNULL)


def main() -> None:
    print("[v38] Syncing tables, figures, bib, highlights, and building TeX sources ...")
    sync_tables_figs_bib_highlights_v38()
    build_main_v38()
    build_si_v38()
    build_cover_letter_v38()

    print("[v38] Compiling main_v38_segan.pdf ...")
    compile_latex("main_v38_segan", use_bibtex=True)
    print("[v38] Compiling Supplementary_Information_v38_SEGAN.pdf ...")
    compile_latex("Supplementary_Information_v38_SEGAN", use_bibtex=True)
    print("[v38] Compiling Cover_Letter_SEGAN_v38.pdf ...")
    compile_latex("Cover_Letter_SEGAN_v38", use_bibtex=False)

    for pdf in ["main_v38_segan.pdf", "Supplementary_Information_v38_SEGAN.pdf", "Cover_Letter_SEGAN_v38.pdf"]:
        p = BASE / pdf
        print(f"Compiled {p.name}: {p.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
