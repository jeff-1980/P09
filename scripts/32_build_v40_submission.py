#!/usr/bin/env python3
r"""
P09 v40 Final Submission Freeze — Non-Destructive Build Closing All 12 Codex Final Audit Items
(AUD-01 through AUD-12; zero new model architectures or scope expansion):

  [AUD-01] Scope zero-registry strictly to feeder-local OLS *scoring* (weekly negative buffer
           and ACI feedback still require household-normalized Ep.A labels or external feedback).
  [AUD-02] Drop universal 50% coverage boundary; report High-PV 49 observed K=8..24 vs K=28,
           decompose K=20 weak dominance (94.15% = 19.40% all-equal + 74.75% >=1 strictly better;
           62.30% strictly better on all 3), cite Res194 K=40 (20.6%, 23.5% sub-80%) & Mod-PV K=20
           counterexamples, and add post-hoc K=22..28 feeder-swap crossover panel (Fdr 150/26,
           Fdr 104/99 at K=27) to Table S24 backed by archived results_v40/v40_posthoc_highpv49_k1_48.csv.
  [AUD-03] Fix Res194 P_FA to per-model unadjusted ranges (0.0004--0.0043 PV+HU, 0.0006--0.0139
           Full-env.; 0.0004--0.0139 overall), clarify Table S19B raw P vs 39-row single-family
           Holm sensitivity, and note centered-null bootstrap P_Holm (0.066 / 0.165) on fixed-S0 FA.
  [AUD-04] Correct S26 wording strictly to Ep.A intersected with reverse-minute share >=25%/50%
           of observed minutes (not consecutive duration), reporting complete 60-min hour retention
           (97.81% / 92.52%, only 1 / 4 partial-hour rows below 15 / 30 raw min) and scoping claims
           to the Year-2 K=20 conservative comparisons listed in Table S26.
  [AUD-05] Fix Swapped-Year Saturday start & leap-year post-warmup windows (352 d / 338 d in S25),
           clarify 0.024% denominator (102/426,272 label flips vs 16,505/426,272 = 3.872% N_HU edits),
           reword prospective screening as "hourly screening replay with weekly telemetry updates,
           conditional on timely forecast availability", and clarify 3.8--3.9% denominator (4,986 days).
  [AUD-06] Pair non-event FA feeder-day savings (-24.4% to -32.5%) with total FP-hour reduction
           (-4.5% to -5.7%, 794 -> 758/749 h; in-event-day FP hours 430 -> 456/472 h); separate
           zero-pilot PV/HU Stage-1 coverage (57.57%) and post-hoc pure-local replay (30.23% / 28.74%
           full-year, 225 FA d) in Table 6 row 1; disclose S0 week 0--1 cold-start FPR (9.86%, 481/4,878 h).
  [AUD-07] Add retrospective 18-level interpolation caveat and full 109/120 grid summary
           (108/109 RQ higher capture, 106/109 ACI lower SD, 104/109 lower max FPR) to §3.5 & S8B.
  [AUD-08] Portable PATH lookup for pdflatex/bibtex + clean-clone friendly verify_all_v40.py.
  [AUD-09] Fix K=20 worst P99 relative drop from 4.6% to exact 4.5% (-3.04 kW, 67.77 -> 64.74 kW).
  [AUD-10] Clarify B=1,000 for Mod-PV in SI Note 4 and backfill Mod-PV Disj-31 K=12 (73.5 / 83.9%) in S24.
  [AUD-11] Align raw I_max parity (PV kW 57.9% zero-pilot vs Pred-P99 58.0%), soften single-phase
           attribution to "consistent with", and scope 50-substation 19.9% masking to metered circuits.
  [AUD-12] Concise <=250-word Abstract (Codex-guided) & fully calibrated Highlights.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
from pathlib import Path

import pandas as pd

CODEX_OUT = Path(r"C:\Users\ThinkPad\Documents\Codex\2026-12-22\d-audit-data-grid-p09-main\outputs")


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def replace_exact(txt: str, old: str, new: str, label: str) -> str:
    assert old in txt, f"[MISSING TARGET] {label}:\n{old[:280]}"
    return txt.replace(old, new, 1)


def sync_assets_and_tables_v40(base: Path) -> None:
    tbl39 = base / "generated_tables_v39"
    tbl40 = base / "generated_tables_v40"
    fig39 = base / "figures_v39"
    fig40 = base / "figures_v40"
    res40 = base / "results_v40"

    tbl40.mkdir(parents=True, exist_ok=True)
    fig40.mkdir(parents=True, exist_ok=True)
    res40.mkdir(parents=True, exist_ok=True)

    # 1. Archive independent 48-budget post-hoc CSV & script with MD5 manifest
    posthoc_csv = res40 / "v40_posthoc_highpv49_k1_48.csv"
    if not posthoc_csv.exists():
        shutil.copy2(CODEX_OUT / "HighPV49_K1-48.csv", posthoc_csv)
    audit_script = base / "scripts" / "33_independent_audit_k1_48_v40.py"
    if not audit_script.exists() and (CODEX_OUT / "verify_v39.py").exists():
        shutil.copy2(CODEX_OUT / "verify_v39.py", audit_script)

    man40 = pd.DataFrame([{
        "filename": posthoc_csv.name,
        "bytes": posthoc_csv.stat().st_size,
        "md5": md5_file(posthoc_csv),
    }])
    man40.to_csv(res40 / "v40_manifest_md5.csv", index=False)

    # 2. Copy tables, figures, bib
    for fp in sorted(tbl39.glob("*.tex")):
        new_name = fp.name.replace("_v39_", "_v40_").replace("v39_scalars.tex", "v40_scalars.tex")
        (tbl40 / new_name).write_text(fp.read_text(encoding="utf-8"), encoding="utf-8")

    for fp in sorted(fig39.iterdir()):
        if fp.is_file():
            shutil.copy2(fp, fig40 / fp.name.replace("_v39_", "_v40_"))

    shutil.copy2(base / "references_v39.bib", base / "references_v40.bib")
    shutil.copy2(base / "references_si_v39.bib", base / "references_si_v40.bib")

    # 3. Update v40_scalars.tex (46 -> 47 MD5-verified CSVs + v40 count)
    sc_p = tbl40 / "v40_scalars.tex"
    sc_txt = sc_p.read_text(encoding="utf-8")
    sc_txt = replace_exact(sc_txt, r"\newcommand{\vNumCsvFiles}{46}", r"\newcommand{\vNumCsvFiles}{47}", "vNumCsvFiles 46->47")
    sc_txt = sc_txt.rstrip() + "\n" + r"\newcommand{\vNumCsvVFourZero}{1}" + "\n"
    sc_p.write_text(sc_txt, encoding="utf-8")

    # 4. Update Table S21 MD5 manifest with v40_posthoc_highpv49_k1_48.csv
    s21_p = tbl40 / "table_s21_v40_md5_manifest.tex"
    s21_txt = s21_p.read_text(encoding="utf-8").rstrip()
    s21_txt += (
        "\n" + r"\midrule" + "\n"
        + r"\multicolumn{3}{l}{\textit{Post-Hoc v40 48-Budget Independent Crossover Scan (\texttt{results\_v40/})}} \\" + "\n"
        + f"\\texttt{{v40\\_posthoc\\_highpv49\\_k1\\_48.csv}} & {posthoc_csv.stat().st_size:,} & \\texttt{{{md5_file(posthoc_csv)}}} \\\\\n"
    )
    s21_p.write_text(s21_txt, encoding="utf-8")

    # 5. Update Table S24: backfill Mod-PV Disj-31 K=12 (73.5 / 83.9) [AUD-10] & add Panel C Post-Hoc K=22..28 [AUD-02]
    s24_p = tbl40 / "table_s24_v40_failure_boundary.tex"
    s24_txt = s24_p.read_text(encoding="utf-8")
    s24_txt = replace_exact(
        s24_txt,
        r"Mod-PV Disj-31 ($N=31$) & 12 & 38.7\% & +0.00 & +0.0 & $-$5 & --- & --- & Fdr~142 (37.6) & Fdr~142 (37.6) \\",
        r"Mod-PV Disj-31 ($N=31$) & 12 & 38.7\% & +0.00 & +0.0 & $-$5 & 73.5 & 83.9 & Fdr~142 (37.6) & Fdr~142 (37.6) \\",
        "Table S24 backfill Mod-PV K=12",
    )
    panel_c = (
        "\n" + r"\midrule" + "\n"
        + r"\multicolumn{10}{l}{\textit{Panel C (Post-hoc diagnostic): Intermediate High-PV 49 budgets $K=22$--$28$ (\texttt{results\_v40/v40\_posthoc\_highpv49\_k1\_48.csv})}} \\" + "\n"
        + r"High-PV 49 ($N=49$) & 22 & 44.9\% & +0.00 & +0.0 & 0 & 91.0 & 98.8 & Identical & Identical \\" + "\n"
        + r"High-PV 49 ($N=49$) & 23 & 46.9\% & +0.00 & +0.0 & 0 & 87.2 & 97.4 & Identical & Identical \\" + "\n"
        + r"High-PV 49 ($N=49$) & 25 & 51.0\% & +1.41 & $-$1.1 & $-$10 & 77.5 & 83.3 & +Fdr~26 (13\,d) & +Fdr~150 (3\,d) \\" + "\n"
        + r"High-PV 49 ($N=49$) & 26 & 53.1\% & +1.41 & $-$1.1 & $-$10 & 69.8 & 65.8 & +Fdr~26 (13\,d) & +Fdr~150 (3\,d) \\" + "\n"
        + r"High-PV 49 ($N=49$) & 27 & 55.1\% & +0.60 & $-$1.1 & +8 & 63.1 & 55.2 & +Fdr~99 (13\,d) & +Fdr~104 (31\,d) \\" + "\n"
    )
    s24_p.write_text(s24_txt.rstrip() + panel_c, encoding="utf-8")

    # 6. Update Table S25: fix "100% zero-registry" -> "no DER/HU in scorer" [AUD-01] & Swapped Y1 352d/338d [AUD-05]
    s25_p = tbl40 / "table_s25_v40_pure_local_ols.tex"
    s25_txt = s25_p.read_text(encoding="utf-8")
    s25_txt = s25_txt.replace("Pure-local OLS (100\\% zero-registry)", "Pure-local OLS (no DER/HU in scorer)")
    s25_txt = s25_txt.replace("& None (0) &", "& Labels only &")
    # Split into Year-2 and Swapped Year-1 halves so ONLY Swapped Year-1 gets 352d / 338d!
    split_tok = r"\multicolumn{10}{l}{\textit{Swapped Year-1 High-PV 49"
    assert split_tok in s25_txt, "Missing Swapped Year-1 split in Table S25"
    p_y2, p_y1 = s25_txt.split(split_tok, 1)
    p_y1 = p_y1.replace("$w\\ge 2$ (351d)", "$w\\ge 2$ (352d)").replace("$w\\ge 4$ (337d)", "$w\\ge 4$ (338d)")
    s25_p.write_text(p_y2 + split_tok + p_y1, encoding="utf-8")

    # 7. Update Table S26: rename "Sustained >= 15/30 min" -> "Ep.A & rev_frac >= 0.25/0.50" [AUD-04]
    s26_p = tbl40 / "table_s26_v40_timescale_sens.tex"
    s26_txt = s26_p.read_text(encoding="utf-8")
    s26_txt = s26_txt.replace(r"Sustained $\ge 15$\,min ($\text{rev\_frac}\ge 0.25$)", r"Ep.A $\cap$ ($\text{rev\_frac}\ge 0.25$)")
    s26_txt = s26_txt.replace(r"Sustained $\ge 30$\,min ($\text{rev\_frac}\ge 0.50$)", r"Ep.A $\cap$ ($\text{rev\_frac}\ge 0.50$)")
    s26_p.write_text(s26_txt, encoding="utf-8")

    # 8. Updated Highlights [AUD-01, AUD-02, AUD-12] (pure ASCII, <= 85 chars, 0 undefined acronyms)
    hl_txt = "\n".join([
        "Model value depends on decision stage, meter budget, and operational objective",
        "One solar-irradiance interaction closes 92% of additive linear-to-tree error gap",
        "Severity-weighted ranking outperforms capacity on observed budgets up to 24 of 49",
        "Residual trees cut non-event alert days while local models score without registry",
        "Rolling quantiles raise capture while conformal feedback equalizes feeder risk",
    ]) + "\n"
    for i, ln in enumerate(hl_txt.strip().splitlines(), 1):
        assert len(ln) <= 85 and ln.isascii(), f"Highlight {i} invalid ({len(ln)} chars): {ln}"
    (base / "Highlights_SEGAN_v40.txt").write_text(hl_txt, encoding="utf-8")


def build_main_v40(base: Path) -> None:
    txt = (base / "main_v39_segan.tex").read_text(encoding="utf-8")

    # Versioned paths & refs v39 -> v40
    txt = txt.replace("generated_tables_v39/v39_scalars", "generated_tables_v40/v40_scalars")
    txt = txt.replace("generated_tables_v39/", "generated_tables_v40/")
    txt = txt.replace("_v39_", "_v40_")
    txt = txt.replace("figures_v39/", "figures_v40/")
    txt = txt.replace(r"\bibliography{references_v39}", r"\bibliography{references_v40}")
    txt = txt.replace("Supplementary_Information_v39_SEGAN.pdf", "Supplementary_Information_v40_SEGAN.pdf")
    txt = txt.replace(r"Supplementary\_Information\_v39\_SEGAN.pdf", r"Supplementary\_Information\_v40\_SEGAN.pdf")
    txt = txt.replace(r"verify\_all\_v39.py", r"verify\_all\_v40.py")
    txt = txt.replace(r"release \texttt{v39.0}", r"release \texttt{v40.0}")

    # [AUD-01, AUD-02, AUD-04, AUD-05, AUD-06, AUD-09, AUD-12] Abstract (<= 250 words, Codex-guided, crisp)
    old_abs = r"""The operational value of predictive models in rooftop photovoltaic (PV) monitoring depends on the decision stage, meter budget, and engineering objective. Across 200 German low-voltage feeders (121 substations, two years; 194 residential circuits), we decouple meter-free Stage-1 placement from prospective Stage-2 weekly-batch screening under leave-substation-out extrapolation, five-fold overlapping-support validation, and swapped-year reversal. On unseen-substation error, expanding an additive linear model from 3 to 24 covariates leaves root-mean-square error (RMSE) nearly unchanged (\vPlainLRRmse\ vs.\ \vAddTwoFourRmse\,kW), whereas adding one bilinear PV--irradiance term ($C_{\mathrm{PV}}\cdot I_{\mathrm{GHI}}$) closes \vRecAddTwoFivePct\% of the gap to 30-feature residual trees (\vAddTwoFiveRmse\ vs.\ \vPvaRmse\,kW; two-term $\mathrm{S_0}$ reaches \vSZeroRmse\,kW, \vRecFromAddPct\%). For Stage-1 placement under fixed scoring, physics-informed simple rules remain competitive: tree gains stay below 1 percentage point (pp) under extrapolation ($+0.89$ and $+0.92$\,pp; statistically inconclusive for both superiority and $\pm 2.0$\,pp equivalence on 43 substations, formally equivalent at $K=80$ in-support, $P_{\text{TOST}}<0.001$). Below $50\%$ budget coverage ($K=8$--$24$), a severity-weighted policy ($25/75$) weakly Pareto-dominates PV-capacity ranking in \vTZeroDomMin--\vTZeroDomMax\% of cluster draws ($28.1$--$73.6\%$ strict), tapering above $50\%$ coverage and reversing on Moderate-PV circuits with $35.5\%$ zero-censored frequency. Post-installation, residual trees cut Year-2 fixed-list false-alarm days by $24.4$--$32.5\%$ (narrowing in Year~1), pure-local regression removes registry dependence after warmup (feeder-mean AUROC $0.980$--$0.981$), and rolling quantiles trade higher capture ($+0.29$--$4.35$\,pp) against Adaptive Conformal Inference's lower cross-feeder risk dispersion (66/67). Findings hold across 1-min to 60-min reverse-flow durations."""

    new_abs = r"""Distribution system operators must decide which low-voltage feeders to meter under fixed budgets and how to screen them for reverse power flow after installation. Using two years of measurements across 200 German feeders (121 substations; 194 residential circuits), we decouple meter-free Stage-1 placement from Stage-2 hourly screening replay with weekly telemetry updates (conditional on timely weather forecasts) under leave-substation-out extrapolation, five-fold overlapping-support validation, and swapped-year reversal. On 49 unseen high-photovoltaic (PV) feeders, expanding an additive linear model from 3 to 24 covariates leaves root-mean-square error (RMSE) nearly unchanged (\vPlainLRRmse\ vs.\ \vAddTwoFourRmse\,kW), whereas adding one bilinear PV--irradiance interaction ($C_{\mathrm{PV}}\cdot I_{\mathrm{GHI}}$) reduces RMSE to \vAddTwoFiveRmse\,kW, closing \vRecAddTwoFivePct\% of the gap to 30-feature residual trees (\vPvaRmse\,kW). At 20 meters under fixed scoring, tree placement improves capture by $+0.89$ percentage points (pp) over PV density and $+0.92$\,pp over two-term $\mathrm{S_0}$ (establishing neither superiority nor $\pm 2.0$\,pp equivalence on 43 substations; formally equivalent at $K=80$ in-support, $P_{\text{TOST}}<0.001$). A severity-weighted policy ($25/75$) improves $K=20$ capture ($22.18\%$ to $24.85\%$), lowers worst unmonitored 99th-percentile export ($67.8$ to $64.7$\,kW, $-4.5\%$), and trims non-event false-alarm feeder-days ($318$ to $275$\,d) versus PV-capacity ranking, with performance varying across budgets and candidate pools. Post-installation on a fixed shortlist, residual trees cut Year-2 non-event false-alarm feeder-days by $24.4$--$32.5\%$ (narrowing in Year~1), feeder-local regression scores without DER-capacity inputs after warmup (while calibration still uses event labels), and rolling quantiles trade higher capture against Adaptive Conformal Inference's lower cross-feeder dispersion."""
    txt = replace_exact(txt, old_abs, new_abs, "Abstract v40 <= 250 words")

    # [AUD-05] Intro & §2.1 & §2.3: conditional-forecast historical replay & Swapped-Year Saturday/352d & 0.024% denominator
    txt = replace_exact(
        txt,
        r"\emph{Stage~2 (prospective operational screening)}, where automated weekly telemetry uploads calibrate non-exchangeable rolling thresholds.",
        r"\emph{Stage~2 (hourly screening replay with weekly telemetry updates)}, where automated weekly telemetry uploads calibrate non-exchangeable rolling thresholds conditional on timely weather forecast availability.",
        "Intro Stage-2 historical replay wording",
    )
    txt = replace_exact(
        txt,
        r"and weekly clock indices align Saturday 1 April 2023 against Monday 1 April 2024 consistently across both years (Supplementary Table~S14).",
        r"and weekly clock indices step in 7-day increments from each year's start (Saturday 1 April 2023 in swapped Year~1, with first telemetry upload on 8 April 2023 and 352 post-warmup calendar days from 15 April 2023 to 31 March 2024 including leap day 29 February 2024, versus Monday 1 April 2024 and 351 post-warmup days in Year~2; Supplementary Table~S14).",
        "Section 2.1 Swapped-Year Saturday & 352d",
    )
    txt = replace_exact(
        txt,
        r"We model \textbf{prospective operational screening} on installed feeder-head meters transmitting automated weekly telemetry batches every Monday at 00:00 UTC (weeks $w \in \{0, 1\}$ warmup; 351 post-warmup days spanning 50 full weeks plus 31 March 2025).",
        r"We evaluate an \textbf{hourly screening replay with weekly telemetry updates} on installed feeder-head meters transmitting automated weekly telemetry batches every Monday at 00:00 UTC in Year~2 (weeks $w \in \{0, 1\}$ warmup; 351 post-warmup calendar days spanning 15 April 2024 to 31 March 2025, ending at 21:00 UTC on 31 March 2025; Saturday-indexed 352 post-warmup days in swapped Year~1), conditional on timely weather forecast availability for each scored hour.",
        "Section 2.3 hourly screening replay",
    )
    txt = replace_exact(
        txt,
        r"(3/49 feeders changed $N_{\text{HU}}$, 0.024\% of rows).",
        r"(3/49 feeders changed $N_{\text{HU}}$ during Year~2, affecting $16{,}505/426{,}272 = 3.872\%$ of rows and altering the binary Ep.A label on $102/426{,}272 = 0.024\%$ of rows).",
        "Section 2.3 0.024% denominator",
    )

    # [AUD-11] Section 3.1: softer single-phase attribution
    txt = replace_exact(
        txt,
        r"confirming that single-phase PV/load asymmetry and intra-hour spikes rather than reactive flow dominate the $I_{\max}$ gap.",
        r"consistent with single-phase PV/load asymmetry and intra-hour spikes playing a larger role than hourly-mean reactive flow (though synchronized 1-minute per-phase active/reactive decomposition is not available in the hourly panel).",
        "Section 3.1 I_max attribution softened",
    )

    # [AUD-06] Section 3.3: separate zero-pilot PV/HU Stage-1 coverage from Stage-2 scorer
    txt = replace_exact(
        txt,
        r"while confirming that zero-pilot PV density already delivers competitive capture ($28.90$--$29.58\%$ vs.\ $22.18\%$ for PV capacity at $K = 20$, trading higher unmonitored P99 export of $78.9$--$89.6$\,kW).",
        r"while confirming that zero-pilot PV density already covers $57.57\%$ of Year-2 Stage-1 event hours ($28.90$--$29.58\%$ end-to-end when paired with pilot-fitted $\mathrm{S_0}$ or tree Stage-2 scorers vs.\ $22.18\%$ for PV capacity at $K = 20$, trading higher unmonitored P99 export of $78.9$--$89.6$\,kW).",
        "Section 3.3 zero-pilot Stage-1 vs Stage-2 separation",
    )

    # [AUD-02, AUD-09, AUD-11] Section 3.3 multi-objective paragraph: exact 4.5% (-3.04 kW), K=20 full-tie decomposition, drop universal 50% boundary, add K=25..27 feeder-swap insight, fix I_max parity & 50-substation masking
    old_s33_p2 = r"""By contrast, replacing two-list merging with the representative \textbf{$T_0$ weighted composite policy (25/75)} ($w_f = 0.25, w_{\mathrm{P99}} = 0.75$, normalized inside each pool) outperforms installed PV capacity simultaneously on worst unmonitored P99, reverse-flow capture, and non-event FA days across $K = 12$--$24$ (tying P99 while winning on capture and FA days at $K = 8$), achieving \textbf{\vTZeroDomMin--\vTZeroDomMax\% weak Pareto dominance} under substation cluster bootstrap (which permits ties across all three metrics; strict simultaneous three-metric dominance spans $28.1$--$73.6\%$, peaking at $73.6\%$ at $K = 16$ and $62.3\%$ at $K = 20$) and \textbf{\vTZeroSubEightyMin--\vTZeroSubEightyMax\%} weak dominance under without-replacement 80\% deduplicated substation subsampling across $K = 8$--$24$ (at $K = 20$, achieving $+12.0\%$ relative capture gain [\vPvKwLinCap\% $\to$ \vTZeroWtdCap\%], $-4.6\%$ worst unmonitored P99 [$67.8 \to 64.7$\,kW], and $-13.5\%$ fewer non-event FA days [\vPvKwLinFaDays $\to$ \vTZeroWtdFaDays\,d] with the same 20 meters; Table~\ref{tab:cross_budget}). Pure $0/100$ predicted net-P99 ($w_f = 0$) ties capacity-ranking selections on capture roughly half the time (lower strict dominance), while increasing $w_f$ to $0.50$--$0.75$ steadily trades worst-P99 safety for higher frequency capture (Supplementary Table~S22). Crucially, targeted mechanism diagnostics (Supplementary Table~S24) isolate \emph{two structural factors} governing when $T_0$ weighted (25/75) dominance holds versus fails: \textbf{budget coverage ratio ($K/N$)} and \textbf{predicted-frequency zero-censoring}. Across High-PV 49 for $K = 8$--$24$ ($K/N = 16.3$--$49.0\%$), installed PV capacity overlooks high-density, small-housing feeders whose low baseload amplifies net export—for example, leaving Feeder~153 ($81.8$\,kW PV, $10$\,HU, true P99 $73.6$\,kW, rank \#19 by PV kW vs.\ \#12 by 25/75) unmonitored at $K = 16$ and Feeder~97 ($79.5$\,kW PV, $9$\,HU, $67.8$\,kW, rank \#22 vs.\ \#13) unmonitored at $K = 20$—whereas 25/75 monitors them and leaves large-baseload circuits (Feeders~66 and~2, $67.3$ and $64.7$\,kW). Once coverage exceeds $50\%$ at $K = 28$ ($K/N = 57.1\%$), both policies saturate the export tail ($63.8$ vs.\ $62.7$\,kW, $+0.42$\,pp capture) while 25/75 adds $+9$ FA days (\vKTwoEightTZeroFa\ vs.\ \vKTwoEightPvFa), tapering dominance to \vTZeroDomKTwoEight\% cluster (\vTZeroSubEightyKTwoEight\% sub-80\%). On the Moderate-PV disjoint-substation subgroup ($n = 31$; Supplementary Tables~S15B and~S24), lower PV density (median $1.16$ vs.\ $3.16$\,kW\,HU$^{-1}$) leaves \textbf{\vModZeroCensPct\%} of circuits ($11/31$) zero-censored at $F_f(T_0) = 0$ (versus \vHiZeroCensPct\% [$1/49$] on High-PV 49): while 25/75 still outperforms PV capacity at tight coverage ($K = 4, 8$; $K/N = 12.9$--$25.8\%$, $+10.6$--$17.7$\,pp capture, $-53$ to $-72$ FA days), crossing $50\%$ coverage at $K = 16$ ($K/N = 51.6\%$) shifts Feeder~137 ($42.5$\,kW PV, $34$\,HU, true P99 $33.5$\,kW) from rank \#16 under PV kW to \#17 under 25/75, reversing worst unmonitored P99 ($19.6$ vs.\ $33.5$\,kW; $45.6$\,kW for unweighted $\mathrm{S_0}$; deduplicated sub-80\% dominance $47.2\%$ vs.\ $63.7\%$ inflated cluster bootstrap). Direct Stage-1 audits across $I_{\max}$, apparent power $S$, and 60-min $P_{\text{mean}}$ (Fig.~\ref{fig:stage1_guardrail}c, Supplementary Table~S23) show that installed PV capacity leads on raw thermal top-5\% $I_{\max}$ ($57.9\%$ vs.\ $51.1\%$ for $T_0$ weighted) and $S$ ($62.3\%$ vs.\ $57.0\%$), whereas $T_0$ weighted balances $P_{\min}$ ($50.9\%$) with reverse-export $I_{\max}$ ($84.4\%$); the $200.9$\,A unmonitored $I_{\max}$ P99 across solar-export rankers is pinned by winter heating import on Feeder~45 ($89.8\%$ Nov--Feb, $0.0\%$ reverse flow), and retargeting a 30F tree directly to raw $I_{\max}$ drops reverse-flow capture to $35.7\%$. Across the 50 multi-feeder substations (129 metered circuits), net hourly reverse-export energy (\vMultiSubNetMwh\,MWh) is \vMultiSubCancelPct\% below the gross feeder-head sum (\vMultiSubGrossMwh\,MWh) and \vMultiSubMaskedPct\% of feeder-reverse hours ($P_{\text{mean}}<0$) are masked by net-positive co-located busbar load—a partial-busbar lower bound wherever unmonitored sibling feeders coexist."""

    new_s33_p2 = r"""By contrast, replacing two-list merging with the representative \textbf{$T_0$ weighted composite policy (25/75)} ($w_f = 0.25, w_{\mathrm{P99}} = 0.75$, normalized inside each pool) outperforms installed PV capacity simultaneously on worst unmonitored P99, reverse-flow capture, and non-event FA days across the observed primary grid $K = 12, 16, 20, 24$ (tying P99 while winning on capture and FA days at $K = 8$), achieving \textbf{\vTZeroDomMin--\vTZeroDomMax\% weak Pareto dominance} under substation cluster bootstrap and \textbf{\vTZeroSubEightyMin--\vTZeroSubEightyMax\%} under without-replacement 80\% deduplicated substation subsampling across $K = 8$--$24$ (at $K = 20$, achieving $+12.0\%$ relative capture gain [\vPvKwLinCap\% $\to$ \vTZeroWtdCap\%], $-4.5\%$ worst unmonitored P99 [$67.77 \to 64.74$\,kW, $-3.04$\,kW], and $-13.5\%$ fewer non-event FA days [\vPvKwLinFaDays $\to$ \vTZeroWtdFaDays\,d] with the same 20 meters; Table~\ref{tab:cross_budget}). Because weak Pareto dominance counts three-metric ties, we also report its exact decomposition: at $K = 20$, the $94.15\%$ cluster weak-dominance rate comprises $19.40\%$ exact three-metric ties, \textbf{$74.75\%$} draws with at least one strict improvement and no degradation, and \textbf{$62.30\%$} strict simultaneous three-metric improvements ($28.1$--$73.6\%$ across $K = 8$--$24$; individual 95\% cluster CIs at $K = 20$ span $[0, +8.11]$\,pp, $[-9.80, 0]$\,kW, and $[-111, +9]$\,d, so individual-metric significance is not claimed on all three simultaneously). Pure $0/100$ predicted net-P99 ($w_f = 0$) ties capacity-ranking selections on capture roughly half the time (lower strict dominance), while increasing $w_f$ to $0.50$--$0.75$ steadily trades worst-P99 safety for higher frequency capture (Supplementary Table~S22). Crucially, mechanism diagnostics and a post-hoc intermediate-budget scan across $K = 1$--$48$ (Supplementary Table~S24, \texttt{results\_v40/v40\_posthoc\_highpv49\_k1\_48.csv}) clarify why the trade-off depends on \emph{shortlist composition and cohort structure} rather than a fixed general coverage cutoff: across High-PV 49 for $K = 8$--$24$, PV capacity leaves high-density, small-housing feeders unmonitored (e.g.\ Feeder~153 [$81.8$\,kW PV, $10$\,HU, $73.6$\,kW P99] at $K = 16$ and Feeder~97 [$79.5$\,kW, $9$\,HU, $67.8$\,kW] at $K = 20$). In the post-hoc scan, $K = 22, 23$ select identical rosters ($0$ swap), $K = 25, 26$ ($51.0$--$53.1\%$ coverage) still beat PV capacity on all three metrics ($+1.41$\,pp, $-1.08$\,kW, $-10$ FA days by admitting Feeder~150 [$3$\,d] over Feeder~26 [$13$\,d]), and the FA reversal occurs specifically at $K = 27$ ($55.1\%$) when 25/75 admits heavy-FA Feeder~104 ($31$\,d) while PV capacity admits Feeder~99 ($13$\,d), shifting $\Delta$FA from $-10$ to $+8$\,d ($+9$\,d at $K = 28$, \vTZeroDomKTwoEight\% cluster / \vTZeroSubEightyKTwoEight\% sub-80\%). On the Moderate-PV disjoint-substation subgroup ($n = 31$; Supplementary Tables~S15B and~S24), lower PV density (median $1.16$ vs.\ $3.16$\,kW\,HU$^{-1}$) leaves \textbf{\vModZeroCensPct\%} of circuits ($11/31$) zero-censored at $F_f(T_0) = 0$ (vs.\ \vHiZeroCensPct\% [$1/49$] on High-PV 49): 25/75 outperforms PV capacity at $K = 4, 8$ ($+10.6$--$17.7$\,pp, $-53$ to $-72$\,d), reverses at $K = 16$ ($51.6\%$) by bumping Feeder~137 ($42.5$\,kW PV, $33.5$\,kW P99) from rank \#16 to \#17 ($19.6$ vs.\ $33.5$\,kW; $47.2\%$ sub-80\% vs.\ $63.7\%$ cluster), and then edges ahead slightly on all three metrics again at $K = 20$ ($64.5\%$). Direct Stage-1 audits across $I_{\max}$, apparent power $S$, and 60-min $P_{\text{mean}}$ (Fig.~\ref{fig:stage1_guardrail}c, Supplementary Table~S23) show that installed PV capacity ($57.9\%$, zero pilot telemetry) and predicted net-P99 ($58.0\%$) perform similarly on raw thermal top-5\% $I_{\max}$ (both ahead of $T_0$ weighted at $51.1\%$, with PV capacity leading on $S$ at $62.3\%$ vs.\ $57.0\%$), whereas $T_0$ weighted balances $P_{\min}$ ($50.9\%$) with reverse-export $I_{\max}$ ($84.4\%$); the $200.9$\,A unmonitored $I_{\max}$ P99 across solar-export rankers is pinned by winter heating import on Feeder~45 ($89.8\%$ Nov--Feb, $0.0\%$ reverse flow), and retargeting a 30F tree directly to raw $I_{\max}$ drops reverse-flow capture to $35.7\%$. Across the 50 multi-feeder substations ($129$ metered circuits), net hourly reverse-export energy (\vMultiSubNetMwh\,MWh) is \vMultiSubCancelPct\% below the gross metered feeder-head sum (\vMultiSubGrossMwh\,MWh) and \vMultiSubMaskedPct\% of metered feeder-reverse hours ($P_{\text{mean}}<0$) occur while the metered busbar sum remains net-positive ($P_{\text{sub,mean}} \ge 0$)—an observed aggregation result across the 129 metered circuits (whose direction on partially metered substations could shift if unmonitored sibling feeders export or import simultaneously)."""
    txt = replace_exact(txt, old_s33_p2, new_s33_p2, "Section 3.3 AUD-02/09/11")

    # [AUD-03] Section 3.4: fix Res194 P_FA <= 0.004 -> exact per-model unadjusted ranges & note S19B raw P vs 39-row Holm
    txt = replace_exact(
        txt,
        r"whereas Stage-2 residual-tree scoring on the fixed $\mathrm{S_0}$ shortlist lowers mean FA days across all three pools ($-1.80$ to $-2.46$\,d\,yr$^{-1}$, $P_{\text{FA}} \le 0.004$). Meanwhile, $T_0$ weighted (25/75) beats installed PV capacity on capture and FA days at non-saturated $K = 20$ ($+6.86$\,pp, $P = 0.009$, $-107$ FA days, \vResTwentyDom\% cluster / \vResTwentySubEighty\% sub-80\% weak dominance) and $K = 40$ ($+7.64$\,pp, $P = 0.003$, $-200$ FA days; worst-P99 trade-off yields \vResFortyDom\% cluster / \vResFortySubEighty\% sub-80\% three-metric dominance), as well as $K = 80$ ($+0.36$\,pp, $P = 0.029$, TOST pass; Supplementary Table~S19B).",
        r"whereas Stage-2 residual-tree scoring on the fixed $\mathrm{S_0}$ shortlist lowers mean FA days across all three pools ($-1.80$ to $-2.46$\,d\,yr$^{-1}$; unadjusted $P_{\text{FA}} = 0.0004$--$0.0043$ for PV+HU 30F and $0.0006$--$0.0139$ for Full-env.\ 30F, i.e.\ $0.0004$--$0.0139$ overall; Supplementary Table~S19B). Meanwhile, $T_0$ weighted (25/75) beats installed PV capacity on capture and FA days at non-saturated $K = 20$ ($+6.86$\,pp, raw $P = 0.009$, $-107$ FA days, \vResTwentyDom\% cluster / \vResTwentySubEighty\% sub-80\% weak dominance) and $K = 40$ ($+7.64$\,pp, raw $P = 0.003$, $-200$ FA days; however, worst unmonitored P99 rises from $63.8$ to $67.8$\,kW at only $20.6\%$ coverage, dropping deduplicated sub-80\% three-metric weak dominance to \vResFortySubEighty\% vs.\ \vResFortyDom\% cluster), as well as $K = 80$ ($+0.36$\,pp, raw $P = 0.029$, TOST pass; note that Table~S19B reports unadjusted raw $P$ values alongside single-test TOST, and a conservative post-hoc single-family 39-row Holm adjustment lifts 25/75 capture $P$ to $0.2325 / 0.1024 / 0.6446$ and $K=40$ tree FA $P$ to $0.1075 / 0.2714$; Supplementary Table~S19B and Note~5).",
        "Section 3.4 Res194 P_FA & raw/Holm sensitivity",
    )

    # [AUD-01, AUD-05, AUD-06] Section 3.5 item 1: pure-local OLS scoring-only zero-registry + non-event FA days vs total FP hours + S0 cold-start FPR
    old_s35_ols = r"""A dedicated pure-local control removing week-0 $\mathrm{S_0}$ fallback, $\tau_{\text{init}}$, and $N_{\text{HU}}$ scaling altogether (Supplementary Table~S25) confirms that 100\% zero-registry pure-local OLS preserves identical per-feeder discrimination (feeder-mean AUROC \vPureOlsYTwoFdrAuroc\ in Year~2 and \vPureOlsYOneFdrAuroc\ in swapped Year~1; pooled AUROC $0.976 / 0.975$) and identical operational alerts with or without $N_{\text{HU}}$ scaling (Year~2: \vPureOlsYTwoCap\% capture at \vPureOlsYTwoFa\ FA days; Year~1: \vPureOlsYOneCap\% at \vPureOlsYOneFa\,d; preserved under strict $w \ge 4$, 337\,d evaluation), at the explicit cost of abstaining during cold-start weeks 0--1 and a $+0.07$--$0.08$\,pp realized 24-h FPR uptick from shorter initial negative-buffer fill. Cross-feeder $\mathrm{S_0}$ and residual trees therefore add targeted Stage-2 value in two concrete ways: covering initial post-installation weeks before local buffers populate, and cutting Year-2 fixed-$\mathrm{S_0}$ FA burden by $24.4\%$ (\vLinFaDays $\to$ \vPvaFixFaDays\,d for PV+HU 30F) and $32.5\%$ (\vLinFaDays $\to$ \vFeFixFaDays\,d for Full-env.\ 30F; \vPvaOwnFaDays\ / \vFeOwnFaDays\,d on own shortlists; narrowed in swapped Year~1), degrading smoothly under synthetic 15--25\% GHI noise stress tests (Supplementary Table~S22)."""

    new_s35_ols = r"""A dedicated pure-local control removing week-0 $\mathrm{S_0}$ fallback, $\tau_{\text{init}}$, and $N_{\text{HU}}$ scaling from the \emph{scorer} (Supplementary Table~S25) confirms that after warmup, feeder-local OLS requires no DER-capacity inputs or household scaling for scoring—preserving identical per-feeder discrimination (feeder-mean AUROC \vPureOlsYTwoFdrAuroc\ in Year~2 and \vPureOlsYOneFdrAuroc\ in swapped Year~1; pooled AUROC $0.976 / 0.975$) and identical operational alerts with or without $N_{\text{HU}}$ scaling (Year~2: \vPureOlsYTwoCap\% capture at \vPureOlsYTwoFa\ FA days over 351\,d; swapped Year~1: \vPureOlsYOneCap\% at \vPureOlsYOneFa\,d over 352\,d; preserved under strict $w \ge 4$, 337 / 338\,d evaluation)—at the explicit cost of abstaining during cold-start weeks 0--1 and a $+0.07$--$0.08$\,pp realized 24-h FPR uptick from shorter initial negative-buffer fill. Importantly, weekly negative-buffer updates and ACI feedback still require household-normalized Ep.A event labels (or equivalent external feedback), so this control establishes registry-free \emph{scoring} rather than fully label-free calibration. Cross-feeder $\mathrm{S_0}$ and residual trees add targeted Stage-2 value in two concrete ways: enabling week-0--1 scoring immediately after installation (though $\mathrm{S_0}$ incurs a $9.86\%$ cold-start 24-h FPR [$481/4{,}878$ negative hours, while capturing $1{,}588/1{,}816$ monitored event hours] before post-warmup settling to $0.600\%$), and cutting Year-2 fixed-$\mathrm{S_0}$ \emph{non-event FA feeder-days} by $24.4\%$ (\vLinFaDays $\to$ \vPvaFixFaDays\,d for PV+HU 30F) and $32.5\%$ (\vLinFaDays $\to$ \vFeFixFaDays\,d for Full-env.\ 30F; \vPvaOwnFaDays\ / \vFeOwnFaDays\,d on own shortlists; narrowed in swapped Year~1), degrading smoothly under synthetic 15--25\% GHI noise stress tests (Supplementary Table~S22). Separating operational burden definitions is essential: on fixed $\mathrm{S_0}$ Top-20, total false-positive \emph{hours} decline only modestly by $4.5\%$--$5.7\%$ ($794 \to 758$ and $749$\,h, because false-positive hours occurring inside event days rise from $430$ to $456$ and $472$\,h), showing that tree residuals specifically suppress nuisance alerts on otherwise event-free days rather than reducing total alert hours by a third."""
    txt = replace_exact(txt, old_s35_ols, new_s35_ols, "Section 3.5 item 1 AUD-01/05/06")

    # [AUD-03] Section 3.5 item 2: note centered-null bootstrap P_Holm on fixed-S0 mean FA days
    txt = replace_exact(
        txt,
        r"trimming cohort FA days from \vLinFaDays\ to \vFeFixFaDays\ (Feeders~104 and~71 account for \vShareSavOutliersFe\% of savings) and reducing HD-P90 FA tails by \vHdPNinetyFeDelta\,d\,yr$^{-1}$ (fixed-list $P_{\text{Holm}}$ \vHdPNinetyFeFixPHolm, re-rank $P_{\text{Holm}} = \vHdPNinetyFeRerPHolm$; Supplementary Table~S13).",
        r"trimming cohort non-event FA days from \vLinFaDays\ to \vFeFixFaDays\ (Feeders~104 and~71 account for \vShareSavOutliersFe\% of savings) and reducing HD-P90 FA tails by \vHdPNinetyFeDelta\,d\,yr$^{-1}$ (fixed-list $P_{\text{Holm}}$ \vHdPNinetyFeFixPHolm, re-rank $P_{\text{Holm}} = \vHdPNinetyFeRerPHolm$; note that archived centered-null bootstrap re-rank $P_{\text{Holm}}$ for fixed-$\mathrm{S_0}$ mean FA-day reductions are $0.066$ for PV+HU and $0.165$ for Full-env., supporting conditional empirical framing; Supplementary Table~S13).",
        "Section 3.5 item 2 centered-null P_Holm",
    )

    # [AUD-04, AUD-05, AUD-07] Section 3.5 item 3: retrospective 18-level interpolation & 108/109 full grid + 4,986 days + S26 share criteria (not consecutive duration)
    txt = replace_exact(
        txt,
        r"across all 67 reported (correlated) operating points with overlapping frontier support (5 of 72 empirical $0.60\%$ FPR / $200$-d combinations are omitted because empirical rolling quantiles do not reach those targets even at $\alpha_{\text{nom}}=0.001$),",
        r"across all 67 reported (correlated, retrospectively interpolated across 18 discrete $\alpha_{\text{nom}}$ levels rather than directly selectable single-parameter setpoints) operating points with overlapping frontier support (5 of 72 empirical $0.60\%$ FPR / $200$-d combinations lack overlapping support; on the expanded 109-point overlapping grid out of 120 attempted including $0.8\%/2.0\%$ FPR and $150/350$\,d, rolling quantiles achieve higher capture in $108/109$ cases while ACI lowers FPR SD in $106/109$ and max FPR in $104/109$),",
        "Section 3.5 item 3 S8B interpolation & 108/109",
    )
    txt = replace_exact(
        txt,
        r"Relative to the morning solar onset clock, alerts fire 1--2\,h before a day's first export exceedance on only $\vPreOnsetMinPct$--$\vPreOnsetMaxPct\%$ of event feeder-days (morning irradiance ramps cross threshold simultaneously with export); Stage~2 therefore supports prospective multi-hour/weekly operational screening (subject to operational day-ahead NWP verification) rather than sub-hourly closed-loop dispatch. Finally, to verify that our findings are not artifacts of 1-minute intra-hour excursions, Supplementary Table~S26 brackets primary Ep.A ($61{,}397$\,h) against sustained reverse-flow duration ($\ge 15$ reverse min/h: $60{,}053$\,h [$97.8\%$ retained]; $\ge 30$ reverse min/h: $56{,}803$\,h [$92.5\%$ retained]) and 60-minute hourly mean endpoints ($P_{\text{mean}}/N_{\text{HU}} \le -0.5$ and $\le -1.0$, $51{,}913$ and $32{,}094$\,h; note that the hourly aggregated panel brackets sustained reverse-minute share and 60-min means rather than reconstructing raw 15-min rolling block averages). Across all five timescales ($0$\,h night FP everywhere), Stage-1 tree gains over PV/HU and $\mathrm{S_0}$ stay $\le 1.01$\,pp ($+0.50$--$1.01$\,pp), $T_0$ weighted (25/75) consistently improves capture ($+2.49$--$3.57$\,pp) and FA days ($-18$ to $-44$\,d) over PV capacity, Stage-2 residual trees cut fixed-$\mathrm{S_0}$ FA days by $24.4$--$36.5\%$, and 100\% zero-registry pure-local OLS matches or exceeds $\mathrm{S_0}$ capture.",
        r"Relative to the morning solar onset clock, alerts fire 1--2 target hours before a day's first export exceedance on only $\vPreOnsetMinPct$--$\vPreOnsetMaxPct\%$ of the $4{,}986$ event feeder-days (morning irradiance ramps cross threshold simultaneously with export); Stage~2 therefore represents an hourly screening replay with weekly telemetry updates (conditional on timely forecast availability) rather than verified real-time advance dispatch. Finally, Supplementary Table~S26 tests endpoint robustness on the listed Year-2 $K = 20$ conservative comparisons by intersecting primary Ep.A ($61{,}397$\,h) with observed reverse-minute shares $\text{rev\_frac} \ge 0.25$ ($60{,}053$\,h; $59{,}944/61{,}288 = 97.81\%$ on complete 60-minute hours, with $1$ partial-hour row below 15 raw minutes) and $\text{rev\_frac} \ge 0.50$ ($56{,}803$\,h; $56{,}706/61{,}288 = 92.52\%$ on complete 60-minute hours, $4$ partial-hour rows below 30 raw minutes) alongside 60-minute hourly means ($P_{\text{mean}}/N_{\text{HU}} \le -0.5$ and $\le -1.0$, $51{,}913$ and $32{,}094$\,h). These share criteria do not require consecutive minutes or sustained exceedance of $-1.0$\,kW\,HU$^{-1}$, nor do they reconstruct raw 15-minute rolling block averages. Across all five Year-2 $K = 20$ endpoints ($0$\,h night FP everywhere), Stage-1 tree gains over PV/HU and $\mathrm{S_0}$ stay $\le 1.01$\,pp ($+0.50$--$1.01$\,pp), $T_0$ weighted (25/75) improves capture ($+2.49$--$3.57$\,pp) and non-event FA days ($-18$ to $-44$\,d) over PV capacity, Stage-2 residual trees cut fixed-$\mathrm{S_0}$ non-event FA days by $24.4$--$36.5\%$, and pure-local OLS (scoring without DER/HU inputs, with weekly Ep.A label feedback) matches or exceeds $\mathrm{S_0}$ capture.",
        "Section 3.5 item 3 AUD-04/05",
    )

    # [AUD-02] Table 5 footnote: add K=20 exact full-tie decomposition (19.40% ties, 74.75% >=1 strictly better)
    txt = replace_exact(
        txt,
        r"$T_0$ weighted (25/75) achieves \vTZeroDomMin--\vTZeroDomMax\% cluster (\vTZeroSubEightyMin--\vTZeroSubEightyMax\% sub-80\%) weak Pareto dominance (allowing ties across all three metrics) and $28.1$--$73.6\%$ strict three-metric dominance across $K=8$--$24$, before tapering to \vTZeroDomKTwoEight\% weak / $24.6\%$ strict (\vTZeroSubEightyKTwoEight\% sub-80\%) at $K=28$.",
        r"$T_0$ weighted (25/75) achieves \vTZeroDomMin--\vTZeroDomMax\% cluster (\vTZeroSubEightyMin--\vTZeroSubEightyMax\% sub-80\%) weak Pareto dominance (allowing three-metric ties; at $K=20$, $94.15\% = 19.40\%$ exact ties $+ 74.75\%$ with $\ge 1$ strict improvement and no degradation) and $28.1$--$73.6\%$ strict simultaneous three-metric dominance across $K=8$--$24$, before tapering to \vTZeroDomKTwoEight\% weak / $24.6\%$ strict (\vTZeroSubEightyKTwoEight\% sub-80\%) at $K=28$.",
        "Table 5 footnote full-tie decomposition",
    )

    # [AUD-01, AUD-02, AUD-03, AUD-04, AUD-05, AUD-06, AUD-09, AUD-11] Table 6: complete surgical overhaul
    old_t6 = r"""\caption{\textbf{Stage-dependent DSO decision matrix (``where model complexity pays off'') for fixed-budget LV meter placement and prospective operational screening (canonical 30F pipeline across High-PV 49, Res194 five-fold, swapped Year~1, and Tables~S24--S26).}}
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
\end{tabular}}"""

    new_t6 = r"""\caption{\textbf{Stage-dependent DSO decision matrix (``where model complexity pays off'') for fixed-budget LV meter placement and hourly screening replay with weekly telemetry updates (canonical 30F pipeline across High-PV 49, Res194 five-fold, swapped Year~1, and Tables~S24--S26).}}
\label{tab:decision_guide}
\scriptsize
\resizebox{\textwidth}{!}{\begin{tabular}{p{2.6cm}p{2.9cm}p{5.5cm}p{4.9cm}}
\toprule
Decision Stage & Recommended Option & Quantified Engineering Value & Applicability \& Failure Boundaries \\
\midrule
\textbf{1.\ Pre-placement (zero pilot telemetry)} & PV density ($C_{\text{PV}}/N_{\text{HU}}$) for frequency; PV kW for export/apparent-power bound & Zero-pilot PV/HU covers $57.57\%$ of Year-2 Stage-1 event hours at $K=20$ (yielding $28.90$--$29.58\%$ end-to-end with pilot-fitted $\mathrm{S_0}$/tree scorers, or $30.23\%$ post-warmup / $28.74\%$ full-year [$225$ FA\,d] with post-hoc pure-local OLS scoring + Ep.A feedback); $<1$\,pp below 30F trees ($P_{\text{TOST}}<0.001$ at Res194 $K=80$). & Formal $\pm 2$\,pp TOST inconclusive on 43 Hi-PV subs; PV/HU leaves higher unmonitored P99 ($78.9$--$89.6$\,kW); on raw $I_{\max}$, PV kW ($57.9\%$, zero pilot) matches Pred-P99 ($58.0\%$) and leads $S$ ($62.3\%$, Table~S23). \\
\midrule
\textbf{2.\ Fixed-budget multi-objective placement} & $T_0$ weighted (25/75) or rank (25/75) using bilinear $\mathrm{S_0}$ & At $K=20$ vs.\ PV kW: $+12.0\%$ relative capture ($22.18\to 24.85\%$), $-4.5\%$ worst P99 ($67.77\to 64.74$\,kW, $-3.04$\,kW), $-13.5\%$ non-event FA days ($318\to 275$\,d); \vTZeroDomMin--\vTZeroDomMax\% weak ($74.75\%$ $\ge 1$ better at $K=20$, $28.1$--$73.6\%$ strict) across observed $K=8$--$24$. & Requires pilot telemetry to fit $\mathrm{S_0}$; advantage is roster- and cohort-dependent (not a fixed $50\%$ rule): High-PV post-hoc scan still wins at $K=25, 26$ ($51.0$--$53.1\%$) before Fdr~104 enters at $K=27$ ($+8$\,d, $K=28$ $+9$\,d); Res194 $K=40$ ($20.6\%$) drops to $23.5\%$ sub-80\%; Mod-PV reverses at $K=16$ ($35.5\%$ zero-censored) then slightly recovers at $K=20$ (Table~S24). \\
\midrule
\textbf{3.\ Initial post-install weeks ($w < 2$)} & Cross-feeder bilinear $\mathrm{S_0}$ or PV+HU 30F & Enables scoring from week~0 before local meter history populates ($0$\,h night FP; on fixed Top-20, $\mathrm{S_0}$ captures $1{,}588/1{,}816$ monitored event hours in $w<2$). & Cold-start FPR is elevated ($9.86\%$, $481/4{,}878$ negative hours for $\mathrm{S_0}$ in $w<2$ before settling to $0.600\%$); requires frozen-$T_0$ DER attributes and pilot fit; assumes timely forecast arrival. \\
\midrule
\textbf{4.\ Steady-state screening ($w \ge 2$)} & PV+HU / Full-env.\ 30F (FA-day reduction) or pure-local OLS (DER-free scorer) & On fixed $\mathrm{S_0}$ Top-20, 30F trees cut Year-2 non-event FA days by $24.4$--$32.5\%$ ($209\to 158/141$\,d; total FP hours drop $4.5$--$5.7\%$, $794\to 758/749$\,h; Res194 raw $P_{\text{FA}}=0.0004$--$0.0139$; $24.4$--$36.5\%$ across Table~S26 share/60-min endpoints). Pure-local OLS scores without DER/HU inputs (feeder-mean AUROC \vPureOlsYTwoFdrAuroc--\vPureOlsYOneFdrAuroc, Table~S25). & Weekly calibration still needs Ep.A event labels (or external feedback); tree FA savings narrow in swapped Year~1 ($173\to 163/166$\,d); pure-local OLS abstains in $w<2$ ($+0.07$--$0.08$\,pp FPR uptick); 24-h/1-h lags need edge/daily backhaul; $3.8$--$3.9\%$ alert rate 1--2\,h pre-onset across $4{,}986$ event days. \\
\midrule
\textbf{5.\ Alert calibration \& cross-feeder parity} & Rolling quantile (max capture) vs.\ weekly ACI (risk parity) & Across 67 retrospectively interpolated matched-FPR/FA points, rolling quantiles raise pooled capture $+0.29$--$4.35$\,pp ($67/67$; $108/109$ full grid), while weekly ACI tightens nominal FPR tracking and cuts cross-feeder FPR SD in $66/67$ cases ($106/109$ full grid, up to $54.8\%$, Table~S8B). & Correlated retrospective interpolation across 18 discrete $\alpha_{\text{nom}}$ levels (field budget attainment requires verification); 336-h ceiling pins $q\equiv 1$ when $\alpha_w < 2/337$. \\
\midrule
\textbf{6.\ Long-term registry maintenance} & Timely PV-upgrade registry updates & Updating frozen registries is associated with \vExpFourPvaUpdDelta\,kW post-upgrade RMSE reduction ($17.93\to 13.13$\,kW; Shapley $-4.24$\,kW vs.\ $+0.04$\,kW tree architecture; 365-d lag exposes $83.6\%$ of high-irradiance hours). & Low cluster power ($n=21$ substations, raw $P=0.047$, Holm $P=\vExpFourPvaPHolm$); dynamic inverter Volt-VAr and battery SoC remain unmodeled. \\
\bottomrule
\end{tabular}}"""
    txt = replace_exact(txt, old_t6, new_t6, "Table 6 full v40 overhaul")

    # [AUD-01, AUD-02, AUD-03, AUD-04, AUD-05, AUD-06, AUD-09, AUD-11] Discussion updates
    txt = replace_exact(
        txt,
        r"(1) for \emph{joint frequency and export-tail management}, $T_0$ weighted (25/75) uses the same 20 meters as PV-capacity ranking to raise capture by $+12.0\%$ relative ($22.18\to 24.85\%$), cut worst unmonitored P99 by $4.6\%$ ($67.8\to 64.7$\,kW), and reduce FA days by $13.5\%$ ($318\to 275$\,d); (2) for \emph{capture-focused rollout without pilot telemetry}, zero-pilot PV density already reaches $28.90$--$29.58\%$ capture (with explicit unmonitored P99 trade-off of $78.9$--$89.6$\,kW); and (3) for \emph{post-installation alert-burden management}, 30F residual trees deliver targeted Stage-2 gains by cutting Year-2 fixed-$\mathrm{S_0}$ FA days by $24.4$--$32.5\%$ ($209\to 158/141$\,d; narrowed in swapped Year~1 and significant on Res194 at $P_{\text{FA}}\le 0.004$),",
        r"(1) for \emph{joint frequency and export-tail management}, $T_0$ weighted (25/75) uses the same 20 meters as PV-capacity ranking to raise capture by $+12.0\%$ relative ($22.18\to 24.85\%$), cut worst unmonitored P99 by $4.5\%$ ($67.77\to 64.74$\,kW, $-3.04$\,kW), and reduce non-event FA days by $13.5\%$ ($318\to 275$\,d); (2) for \emph{capture-focused rollout without pilot telemetry}, zero-pilot PV density covers $57.57\%$ of Year-2 Stage-1 event hours ($28.90$--$29.58\%$ end-to-end with pilot-fitted Stage-2 scorers, or $30.23\%$ post-warmup / $28.74\%$ full-year [$225$ FA\,d] with post-hoc pure-local OLS scoring + Ep.A feedback, trading higher unmonitored P99 of $78.9$--$89.6$\,kW); and (3) for \emph{post-installation alert-burden management}, 30F residual trees deliver targeted Stage-2 gains by cutting Year-2 fixed-$\mathrm{S_0}$ non-event FA feeder-days by $24.4$--$32.5\%$ ($209\to 158/141$\,d, while total FP hours decline $4.5$--$5.7\%$; narrowed in swapped Year~1 and with Res194 unadjusted $P_{\text{FA}}=0.0004$--$0.0139$ across both tree scorers),",
        "Discussion para 1 AUD-03/06/09",
    )

    old_disc2_mech = r"""At the same time, our Exp~C mechanism audit (Supplementary Table~S24) turns the outer failure cases into concrete operating rules: dominance holds reliably below roughly $50\%$ budget coverage ($K/N \le 49\%$ on High-PV 49 and $K/N \le 26\%$ on Moderate-PV Disj-31) when predicted frequency is well populated ($2.0\%$ zero-censored), but tapers once $K/N > 50\%$ saturates the unmonitored tail (High-PV $K = 28$, $57.1\%$ coverage, $+9$ FA days) and reverses when $K/N > 50\%$ coincides with heavy frequency zero-censoring (Moderate-PV Disj-31 $K = 16$, $51.6\%$ coverage, $35.5\%$ zero-censored, dropping Feeder~137 from rank \#16 to \#17 and raising worst P99 from $19.6$ to $33.5$\,kW). Under swapped-year $K = 12$, rank normalization avoids min--max outlier sensitivity ($63.5$ vs.\ $108.1$\,kW), and PV capacity remains preferred whenever raw thermal $I_{\max}$ or apparent power $S$ is the sole objective."""

    new_disc2_mech = r"""At the same time, our Exp~C mechanism audit and post-hoc intermediate-budget scan (Supplementary Table~S24) show that performance depends on \emph{specific shortlist transitions and candidate-pool structure} rather than a general $50\%$ coverage cutoff: on High-PV 49, 25/75 is no worse than PV capacity across observed $K = 8$--$24$ and even across post-hoc $K = 25, 26$ ($51.0$--$53.1\%$ coverage, $-10$ FA days), before admitting heavy-FA Feeder~104 at $K = 27$ ($+8$\,d; $+9$\,d at $K = 28$); conversely, on Res194 at only $20.6\%$ coverage ($K = 40$), worst P99 already rises from $63.8$ to $67.8$\,kW ($23.5\%$ sub-80\% dominance), while on Moderate-PV Disj-31 ($35.5\%$ zero-censored $F_f$), 25/75 reverses at $K = 16$ ($51.6\%$, dropping Feeder~137 from rank \#16 to \#17, $19.6 \to 33.5$\,kW) yet slightly edges ahead again at $K = 20$ ($64.5\%$). Under swapped-year $K = 12$, rank normalization avoids min--max outlier sensitivity ($63.5$ vs.\ $108.1$\,kW), and PV capacity ($57.9\%$, zero pilot telemetry) matches predicted net-P99 ($58.0\%$) on raw $I_{\max}$ while leading on apparent power $S$ ($62.3\%$)."""
    txt = replace_exact(txt, old_disc2_mech, new_disc2_mech, "Discussion para 2 AUD-02/11")

    txt = replace_exact(
        txt,
        r"removing week-0 $\mathrm{S_0}$ initialization and $N_{\text{HU}}$ scaling leaves feeder-mean discrimination unchanged (\vPureOlsYTwoFdrAuroc\ in Year~2, \vPureOlsYOneFdrAuroc\ in Year~1) and matches or exceeds $\mathrm{S_0}$ capture post-warmup (\vPureOlsYTwoCap\% / \vPureOlsYOneCap\%) with zero registry inputs, whereas cross-feeder $\mathrm{S_0}$ and residual trees cover initial post-installation weeks ($w < 2$) and cut Year-2 fixed-list FA burden by $24.4$--$32.5\%$ (narrowing in swapped Year~1).",
        r"removing week-0 $\mathrm{S_0}$ initialization and $N_{\text{HU}}$ scaling from the scorer leaves feeder-mean discrimination unchanged (\vPureOlsYTwoFdrAuroc\ in Year~2, \vPureOlsYOneFdrAuroc\ in Year~1) and matches or exceeds $\mathrm{S_0}$ capture post-warmup (\vPureOlsYTwoCap\% / \vPureOlsYOneCap\%) without DER-capacity inputs for scoring (while weekly calibration still requires Ep.A event labels or external feedback), whereas cross-feeder $\mathrm{S_0}$ and residual trees enable week-0--1 scoring (with elevated $9.86\%$ cold-start FPR for $\mathrm{S_0}$) and cut Year-2 fixed-list non-event FA feeder-days by $24.4$--$32.5\%$ (total FP hours $-4.5$--$5.7\%$; narrowing in swapped Year~1).",
        "Discussion para 3 AUD-01/06",
    )

    txt = replace_exact(
        txt,
        r"while Supplementary Table~S26 verifies that all placement and Stage-2 findings persist across sustained reverse-minute shares ($\ge 15$ and $\ge 30$\,min/h, retaining $92.5$--$97.8\%$ of Ep.A hours) and 60-minute hourly means, raw 15-minute rolling block averages are not reconstructed from the hourly aggregated panel.",
        r"while Supplementary Table~S26 verifies that the listed Year-2 $K = 20$ conservative comparisons are directionally consistent when Ep.A is intersected with observed reverse-minute shares ($\ge 25\%$ and $\ge 50\%$ of valid minutes, retaining $92.52$--$97.81\%$ on complete 60-minute hours) and under 60-minute hourly means, those share criteria do not establish consecutive reverse minutes or sustained threshold exceedance, and raw 15-minute rolling block averages are not reconstructed from the hourly aggregated panel.",
        "Discussion Limitation 2 AUD-04",
    )

    # [AUD-01, AUD-02, AUD-04, AUD-05, AUD-06, AUD-09] Conclusion items 2, 3, 4
    old_conc_234 = r"""\item \textbf{Multi-objective allocation has an explicit coverage boundary:} Below $50\%$ budget coverage ($K = 8$--$24$, $K/N \le 49\%$), a representative severity-weighted policy ($25/75$) simultaneously improves capture ($+12.0\%$ relative at $K=20$), worst unmonitored P99 ($-4.6\%$), and FA days ($-13.5\%$) over PV-capacity ranking (\vTZeroDomMin--\vTZeroDomMax\% weak / $28.1$--$73.6\%$ strict cluster dominance; \vTZeroSubEightyMin--\vTZeroSubEightyMax\% deduplicated sub-80\%), before tapering above $50\%$ coverage ($K = 28$) and reversing on Moderate-PV disjoint substations ($K = 16$, $51.6\%$ coverage, $35.5\%$ zero-censored frequency).
\item \textbf{Complexity and local adaptation pay off post-installation:} Under daylight-gated weekly screening ($0$\,h night FP), cross-feeder models eliminate cold-start blind weeks and residual trees cut Year-2 fixed-$\mathrm{S_0}$ FA days by $24.4$--$32.5\%$ (narrowing in swapped Year~1; Holm-supported $-8.65$\,d\,yr$^{-1}$ vs.\ PV-kW+Lin, $P_{\text{Holm}} = 0.015$, alongside a directionally large $+8.29$\,pp capture gain at $P_{\text{Holm}} = 0.097$), while 100\% zero-registry pure-local OLS achieves top per-feeder discrimination (AUROC \vPureOlsYTwoFdrAuroc--\vPureOlsYOneFdrAuroc) once local telemetry accumulates. Across 67 matched-FPR/FA operating points, rolling quantiles raise pooled capture ($+0.29$--$4.35$\,pp) whereas weekly ACI lowers cross-feeder FPR dispersion in 66/67 comparisons.
\item \textbf{Robustness across timescales and registry maintenance:} All placement and Stage-2 findings persist across 1-min excursions, sustained $\ge 15$/$\ge 30$-min reverse-flow durations, and 60-min hourly means (Table~S26), while PV registry updates are associated with a \vExpFourPvaUpdDelta\,kW post-upgrade high-irradiance RMSE reduction (raw $P = 0.047$, Holm $P = \vExpFourPvaPHolm$ across 21 substations)."""

    new_conc_234 = r"""\item \textbf{Multi-objective allocation depends on budget and shortlist composition:} On High-PV 49, a representative severity-weighted policy ($25/75$) improves capture ($+12.0\%$ relative at $K=20$), worst unmonitored P99 ($-4.5\%$, $-3.04$\,kW), and non-event FA feeder-days ($-13.5\%$) over PV-capacity ranking across observed $K = 8$--$24$ (\vTZeroDomMin--\vTZeroDomMax\% weak, with $74.75\%$ $\ge 1$ strict improvement at $K=20$ and $28.1$--$73.6\%$ strict simultaneous dominance; \vTZeroSubEightyMin--\vTZeroSubEightyMax\% deduplicated sub-80\%), while post-hoc scans show gains persisting through $K=25, 26$ before specific feeder swaps reverse FA days at $K=27, 28$ (and cross-cohort behavior varies on Res194 $K=40$ and Moderate-PV Disj-31).
\item \textbf{Complexity and local adaptation play distinct post-installation roles:} Under daylight-gated hourly screening replay with weekly telemetry updates ($0$\,h night FP, conditional on timely forecasts), cross-feeder models enable week-0--1 scoring (with elevated cold-start FPR) and residual trees cut Year-2 fixed-$\mathrm{S_0}$ non-event FA feeder-days by $24.4$--$32.5\%$ (total FP hours $-4.5$--$5.7\%$; narrowing in swapped Year~1; Holm-supported $-8.65$\,d\,yr$^{-1}$ vs.\ PV-kW+Lin, $P_{\text{Holm}} = 0.015$, alongside $+8.29$\,pp capture at $P_{\text{Holm}} = 0.097$), while pure-local OLS scores without DER-capacity or household-scaling inputs after warmup (feeder-mean AUROC \vPureOlsYTwoFdrAuroc--\vPureOlsYOneFdrAuroc; weekly calibration still requires Ep.A event labels or external feedback). Across 67 retrospectively interpolated matched-FPR/FA points ($108/109$ full grid), rolling quantiles raise pooled capture ($+0.29$--$4.35$\,pp) whereas weekly ACI lowers cross-feeder FPR dispersion in $66/67$ comparisons ($106/109$ full grid).
\item \textbf{Endpoint sensitivity and registry maintenance:} Main Year-2 $K = 20$ conservative comparisons are directionally consistent when Ep.A is intersected with observed reverse-minute shares ($\ge 25\% / \ge 50\%$, not requiring consecutive minutes) and under 60-minute hourly means (Table~S26), while PV registry updates are associated with a \vExpFourPvaUpdDelta\,kW post-upgrade high-irradiance RMSE reduction (raw $P = 0.047$, Holm $P = \vExpFourPvaPHolm$ across 21 substations)."""
    txt = replace_exact(txt, old_conc_234, new_conc_234, "Conclusion items 2-4 AUD-01..09")

    # Code availability & Appendix A
    txt = replace_exact(
        txt,
        r"\texttt{31\_build\_\allowbreak v39\_submission.py})",
        r"\texttt{32\_build\_\allowbreak v40\_submission.py}, \texttt{33\_independent\_\allowbreak audit\_k1\_48\_v40.py})",
        "Code availability v40 scripts",
    )
    txt = replace_exact(
        txt,
        r"Table~S24 budget-coverage failure-boundary mechanism, Table~S25 pure-local OLS control, and Table~S26 1-min vs.\ sustained/60-min timescale sensitivity).",
        r"Table~S24 shortlist/budget failure-boundary mechanism with post-hoc $K=22$--$28$ crossover trace, Table~S25 pure-local OLS scorer control, and Table~S26 reverse-minute-share and 60-min endpoint sensitivity).",
        "Appendix A v40 descriptions",
    )

    (base / "main_v40_segan.tex").write_text(txt, encoding="utf-8")


def build_si_v40(base: Path) -> None:
    txt = (base / "Supplementary_Information_v39_SEGAN.tex").read_text(encoding="utf-8")

    # Versioned paths v39 -> v40 (keep results_v34/, results_v36/, results_v39/ untouched!)
    txt = txt.replace("generated_tables_v39/v39_scalars", "generated_tables_v40/v40_scalars")
    txt = txt.replace("generated_tables_v39/", "generated_tables_v40/")
    txt = txt.replace("_v39_", "_v40_")
    txt = txt.replace(r"\bibliography{references_v39,references_si_v39}", r"\bibliography{references_v40,references_si_v40}")
    txt = txt.replace(r"verify\_all\_v39.py", r"verify\_all\_v40.py")

    # [AUD-10] Note 4: clarify B=2,000 High-PV / Swapped Y1 vs B=1,000 Mod-PV
    txt = replace_exact(
        txt,
        r"Across multi-objective dominance grids (Main Table~5, Tables~S15B, S19B, S19C, S22), we pair with-replacement cluster bootstrap against without-replacement 80\% deduplicated substation subsampling ($B=2{,}000$), eliminating duplicate-substation slot consumption inside Top-$K_b$.",
        r"Across multi-objective dominance grids (Main Table~5, Tables~S15B, S19B, S19C, S22), we pair with-replacement cluster bootstrap against without-replacement 80\% deduplicated substation subsampling ($B=2{,}000$ for High-PV 49, Res194, and swapped Year~1; $B=1{,}000$ for Moderate-PV 48 and Mod-PV Disjoint-31 in \texttt{17\_run\_v34\_canonical.py}), eliminating duplicate-substation slot consumption inside Top-$K_b$.",
        "SI Note 4 B=1,000 Mod-PV clarification",
    )

    # Table S1A script pipeline -> v40
    txt = replace_exact(
        txt,
        r"\texttt{31\_build\_v39\_submission.py} $\to$ \texttt{verify\_all\_v40.py}.",
        r"\texttt{32\_build\_v40\_submission.py} (+ \texttt{33\_independent\_audit\_k1\_48\_v40.py}) $\to$ \texttt{verify\_all\_v40.py}.",
        "SI Table S1A pipeline",
    )

    # [AUD-07] Table S8B footnote: add retrospective interpolation & 108/109 full grid summary
    txt = replace_exact(
        txt,
        r"These 67 rows represent correlated grid evaluations across shared feeders and years rather than independent statistical replicates.",
        r"These 67 rows represent correlated, retrospectively interpolated evaluations across 18 discrete $\alpha_{\text{nom}}$ levels (not directly selectable single-parameter field setpoints) spanning six primary operational targets ($0.60\%/1.00\%/1.50\%$ FPR; $200/250/300$\,d FA). Across the full 120-combination grid in \texttt{v36\_expB\_aci\_vs\_rq\_matched\_summary.csv} (which additionally includes $0.8\%/2.0\%$ FPR and $150/350$\,d, yielding 109 overlapping-support points), rolling quantiles achieve higher pooled capture in $108/109$ points (sole exception: Swapped Year-1 \texttt{S0} Emp at $0.8\%$ FPR, ACI $+0.113$\,pp), while weekly ACI lowers cross-feeder FPR SD in $106/109$ and max FPR in $104/109$.",
        "SI Table S8B full 109-point context",
    )

    # [AUD-03] Note 5: release v40.0 + Res194 S19B raw P vs 39-row Holm sensitivity
    txt = replace_exact(
        txt,
        r"Release \texttt{v39.0} consolidates the canonical \texttt{v34.0} pipeline (\vNumCsvVThreeFour\ CSVs in \texttt{results\_v34/}), targeted single-term bilinear and matched-FPR calibration ablations (\vNumCsvVThreeSix\ CSVs in \texttt{results\_v36/}), and targeted failure-boundary, pure-local OLS, and timescale diagnostics (\vNumCsvVThreeNine\ CSVs in \texttt{results\_v39/}; \vNumCsvFiles\ MD5-verified CSVs total;",
        r"Release \texttt{v40.0} consolidates the canonical \texttt{v34.0} pipeline (\vNumCsvVThreeFour\ CSVs in \texttt{results\_v34/}), targeted single-term bilinear and matched-FPR calibration ablations (\vNumCsvVThreeSix\ CSVs in \texttt{results\_v36/}), targeted failure-boundary, pure-local OLS, and endpoint diagnostics (\vNumCsvVThreeNine\ CSVs in \texttt{results\_v39/}), and the post-hoc 48-budget independent crossover scan (\vNumCsvVFourZero\ CSV in \texttt{results\_v40/}; \vNumCsvFiles\ MD5-verified CSVs total;",
        "SI Note 5 release v40.0",
    )
    txt = replace_exact(
        txt,
        r"(iii) Overlapping-support \texttt{Res194} five-fold family across direct same-scorer and multi-objective contrasts (Table~S19B, $K \in \{20, 40, 80\}$, $B=10{,}000$, plus TOST $\pm 2.0$\,pp);",
        r"(iii) Overlapping-support \texttt{Res194} five-fold contrasts (Table~S19B, $K \in \{20, 40, 80\}$, $B=10{,}000$), where Table~S19B reports unadjusted (raw) bootstrap $P$ and single-test $\pm 2.0$\,pp TOST $P_{\text{TOST}}$; under a conservative post-hoc single-family 39-row Holm adjustment across all tabulated capture contrasts, 25/75 vs.\ PV kW $P$ shifts from $0.0093/0.0032/0.0293$ to $0.2325/0.1024/0.6446$ (and across all 39 mean-FA contrasts, $K=40$ residual-tree $P_{\text{FA}}$ shifts to $0.1075/0.2714$);",
        "SI Note 5 S19B raw vs 39-row Holm",
    )

    # [AUD-03] Table S19B footnote right after \end{longtable}}
    txt = replace_exact(
        txt,
        r"""\csname @@input\endcsname "generated_tables_v40/table_s19b_v40_res194_cis.tex"
\end{longtable}}""",
        r"""\csname @@input\endcsname "generated_tables_v40/table_s19b_v40_res194_cis.tex"
\end{longtable}}
\noindent\footnotesize Note: All $P$ and $P_{\text{FA}}$ values in Table~S19B are unadjusted (raw) two-sided substation-re-rank bootstrap mid-$P$ values paired with single-test $\pm 2.0$\,pp TOST $P_{\text{TOST}}$ (exact unrounded fixed-$\mathrm{S_0}$ $P_{\text{FA}}$ spans $0.0004$--$0.0043$ for \texttt{PV\_Add\_30F} and $0.0006$--$0.0139$ for \texttt{Full\_Env\_30F}). Under a conservative post-hoc single-family 39-row Holm sensitivity adjustment, 25/75 vs.\ PV kW capture $P$ shifts to $0.2325 / 0.1024 / 0.6446$ ($K=20/40/80$) and $K=40$ tree $P_{\text{FA}}$ shifts to $0.1075 / 0.2714$ (Supplementary Note~5).""",
        "SI Table S19B raw vs Holm footnote",
    )

    # Table S21 caption: include results_v40/
    txt = replace_exact(
        txt,
        r"\caption{\textbf{| Deterministic output CSV provenance and verified MD5 checksum manifest (\vNumCsvVThreeFour\ files in \texttt{results\_v34/} $+$ \vNumCsvVThreeSix\ files in \texttt{results\_v36/} $+$ \vNumCsvVThreeNine\ files in \texttt{results\_v39/}; \vNumCsvFiles\ total)}}",
        r"\caption{\textbf{| Deterministic output CSV provenance and verified MD5 checksum manifest (\vNumCsvVThreeFour\ in \texttt{results\_v34/} $+$ \vNumCsvVThreeSix\ in \texttt{results\_v36/} $+$ \vNumCsvVThreeNine\ in \texttt{results\_v39/} $+$ \vNumCsvVFourZero\ post-hoc in \texttt{results\_v40/}; \vNumCsvFiles\ total)}}",
        "SI Table S21 caption v40",
    )

    # [AUD-11] Table S23 note: remove "partial-busbar lower bound"
    txt = replace_exact(
        txt,
        r"($P_{\text{sub,mean}} \ge 0$; a partial-busbar lower bound wherever unmonitored sibling circuits coexist).",
        r"($P_{\text{sub,mean}} \ge 0$; an observed aggregation result across the 129 metered circuits, which could either rise or fall on partially metered substations depending on unmonitored sibling-feeder export/import).",
        "SI Table S23 metered-circuit scope",
    )

    # [AUD-02, AUD-10] Table S24 note: drop universal 50% boundary & explain Post-Hoc Panel C K=22..28 & B=1,000 Mod-PV
    old_s24_note = r"""\textbf{Mechanism summary:} On High-PV 49 (only \vHiZeroCensPct\% zero-censored $F_f(T_0)=0$), \texttt{T0\_Weighted\_25f\_75p99} outperforms \texttt{Rule\_PV\_kW} across $K/N \le 49.0\%$ ($K=8$--$24$) by monitoring small-housing, high-PV-density feeders (e.g.\ Feeders~153 and~97) that PV-capacity ranking leaves unmonitored; above $K/N = 50\%$ ($K=28$, $57.1\%$), tail saturation narrows P99/capture gains while incurring $+9$ FA days. On Moderate-PV Disjoint-31 (\vModZeroCensPct\% zero-censored $F_f(T_0)=0$), 25/75 still outperforms PV kW at tight coverage ($K=4, 8$; $K/N \le 25.8\%$), but crossing $50\%$ coverage at $K=16$ ($51.6\%$) bumps Feeder~137 ($42.5$\,kW PV, $33.5$\,kW P99) from rank \#16 to \#17, reversing worst unmonitored P99 ($19.6 \to 33.5$\,kW). Complete outputs archived in \texttt{results\_v39/v39\_expC\_failure\_boundary\_mechanism.csv} and \texttt{v39\_expC\_feeder\_crossover\_trace.csv}."""

    new_s24_note = r"""\textbf{Mechanism summary:} Shortlist composition and cohort structure—rather than a fixed $50\%$ coverage cutoff—govern when \texttt{T0\_Weighted\_25f\_75p99} outperforms \texttt{Rule\_PV\_kW}. On High-PV 49 (\vHiZeroCensPct\% zero-censored $F_f(T_0)=0$; $B=2{,}000$), 25/75 wins across primary $K=8$--$24$ by monitoring small-housing, high-PV-density feeders (Feeders~153 and~97); in the post-hoc intermediate scan (Panel~C, \texttt{results\_v40/v40\_posthoc\_highpv49\_k1\_48.csv}), $K=22, 23$ select identical rosters, $K=25, 26$ ($51.0$--$53.1\%$) still beat PV kW on all three metrics ($-10$ FA days by admitting Fdr~150 [$3$\,d] over Fdr~26 [$13$\,d]), and the FA reversal occurs at $K=27$ ($55.1\%$) when 25/75 admits Fdr~104 ($31$\,d) while PV kW admits Fdr~99 ($13$\,d, $\Delta\text{FA}: -10 \to +8$\,d; $+9$\,d at $K=28$). On Moderate-PV Disjoint-31 (\vModZeroCensPct\% zero-censored; $B=1{,}000$ per Table~S15B), 25/75 wins at $K=4, 8, 12$, reverses at $K=16$ ($51.6\%$) by bumping Feeder~137 ($33.5$\,kW P99) from rank \#16 to \#17, and slightly edges ahead again at $K=20$ ($64.5\%$). Complete outputs archived in \texttt{results\_v39/} and \texttt{results\_v40/}."""
    txt = replace_exact(txt, old_s24_note, new_s24_note, "SI Table S24 note AUD-02/10")

    # [AUD-01, AUD-05] Table S25 caption & note: scope to scorer inputs + Swapped Y1 Saturday 352d/338d
    txt = replace_exact(
        txt,
        r"\textbf{Cold-start vs.\ steady-state separation:} Removing week-0 $\mathrm{S_0}$ fallback and $\tau_{\text{init}}$ (pure-local OLS) requires abstaining during weeks 0--1 ($n_{\text{obs}}<48$ and local negative buffer $<48$) and enters week~2 with a shorter initial negative buffer ($168$ vs.\ $336$ hours), yielding a modest $+0.07$--$0.08$\,pp realized 24-h FPR uptick and $+8$--$13$ FA days in the conservative regime ($+0.15$--$0.19$\,pp in nominal) alongside $+1.3$--$1.5$\,pp higher capture. Because per-feeder quantile thresholds are invariant to constant per-feeder $N_{\text{HU}}$ scaling, \texttt{Local\_OLS\_PureLocal\_HU} and 100\% zero-registry \texttt{Local\_OLS\_PureLocal\_ZeroReg} produce identical feeder-mean AUROC (\vPureOlsYTwoFdrAuroc\ Year~2, \vPureOlsYOneFdrAuroc\ Year~1) and identical operational alerts across both $w\ge 2$ (351\,d) and strict $w\ge 4$ (337\,d) windows. Complete 32-row table archived in \texttt{results\_v39/v39\_expD\_pure\_local\_ols\_control.csv}.",
        r"\textbf{Cold-start, scorer inputs, and weekly feedback boundary:} Removing week-0 $\mathrm{S_0}$ fallback and $\tau_{\text{init}}$ from the scorer requires abstaining during weeks 0--1 ($n_{\text{obs}}<48$ and local negative buffer $<48$) and enters week~2 with a shorter initial negative buffer ($168$ vs.\ $336$ hours), yielding a $+0.07$--$0.08$\,pp realized 24-h FPR uptick and $+8$--$13$ FA days in the conservative regime ($+0.15$--$0.19$\,pp nominal) alongside $+1.3$--$1.5$\,pp higher capture. Because per-feeder quantile thresholds are invariant to constant per-feeder $N_{\text{HU}}$ scaling, omitting $N_{\text{HU}}$ from the scorer (\texttt{Local\_OLS\_PureLocal\_ZeroReg}) yields identical feeder-mean AUROC (\vPureOlsYTwoFdrAuroc\ Year~2, \vPureOlsYOneFdrAuroc\ Year~1) and identical operational alerts across $w\ge 2$ (351\,d in Year~2 from Monday 15 April 2024; 352\,d in swapped Year~1 from Saturday 15 April 2023 including leap day 29 February 2024) and $w\ge 4$ (337\,d / 338\,d). \emph{Important scope boundary:} Weekly negative-buffer updates and ACI feedback still read household-normalized Ep.A event labels (or equivalent external feedback), and the shortlisted Top-20 feeders come from pilot-fitted $\mathrm{S_0}$; thus this experiment verifies registry-free \emph{scoring} after warmup, not fully label-free calibration. Complete 32-row table archived in \texttt{results\_v39/v39\_expD\_pure\_local\_ols\_control.csv}.",
        "SI Table S25 note AUD-01/05",
    )

    # [AUD-04, AUD-01] Table S26 caption & note: Ep.A intersected with rev_frac >= 0.25/0.50 (NOT consecutive duration)
    txt = replace_exact(
        txt,
        r"\caption{\textbf{| Experiment~E short-duration 1-minute excursion versus sustained ($\ge 15$-min, $\ge 30$-min) and 60-minute hourly-mean reverse-flow sensitivity (Year-2 High-PV 49, $K=20$, conservative $\alpha_{\text{nom}}=0.5\%$ Ceil; $0$\,h night events and $0$\,h night FP across all rows)}}",
        r"\caption{\textbf{| Experiment~E endpoint sensitivity: 1-minute Ep.A versus Ep.A intersected with observed reverse-minute shares ($\text{rev\_frac}\ge 0.25, 0.50$) and 60-minute hourly-mean reverse-flow endpoints (Year-2 High-PV 49, $K=20$, conservative $\alpha_{\text{nom}}=0.5\%$ Ceil; $0$\,h night events and $0$\,h night FP across all rows)}}",
        "SI Table S26 caption AUD-04",
    )
    old_s26_note = r"""\textbf{Methodological disclosure \& invariance:} Because the hourly aggregated panel stores intra-hour 1-minute minimum $P_{\min}$, reverse-minute fraction (\texttt{rev\_frac}), and 60-minute mean $P_{\text{mean}}$ rather than reconstructed 15-minute rolling block averages, this sensitivity brackets 1-minute excursions against sustained reverse-minute duration ($\ge 15$ and $\ge 30$ reverse min/h, retaining $97.8\%$ and $92.5\%$ of primary Ep.A hours) and 60-minute hourly mean thresholds ($\le -0.5$ and $\le -1.0$\,kW\,HU$^{-1}$, with Stage-2 models re-fitted on $P_{\text{mean}}$). Across all five timescales, Stage-1 tree gains over PV/HU and $\mathrm{S_0}$ stay $\le 1.01$\,pp, $T_0$ weighted (25/75) consistently beats PV kW on capture ($+2.49$--$3.57$\,pp) and FA days ($-18$ to $-44$\,d), Stage-2 residual trees cut fixed-$\mathrm{S_0}$ FA days by $24.4$--$36.5\%$, and 100\% zero-registry pure-local OLS matches or exceeds $\mathrm{S_0}$ capture. Complete 55-row table archived in \texttt{results\_v39/v39\_expE\_timescale\_sensitivity.csv}."""

    new_s26_note = r"""\textbf{Methodological disclosure \& exact boolean definitions:} Within each retained UTC hour ($\ge 30$ valid 1-minute logs), \texttt{rev\_frac} is the fraction of observed minutes with $P_{f,\tau}<0$. Rows~2 and~3 intersect primary Ep.A ($P_{\min}/N_{\text{HU}}\le -1.0$) with $\text{rev\_frac}\ge 0.25$ ($60{,}053$\,h; $59{,}944/61{,}288 = 97.81\%$ on complete 60-minute hours, with $1$ partial-hour row below 15 raw reverse minutes) and $\text{rev\_frac}\ge 0.50$ ($56{,}803$\,h; $56{,}706/61{,}288 = 92.52\%$ on complete 60-minute hours, $4$ partial-hour rows below 30 raw reverse minutes); these share criteria do \emph{not} require consecutive minutes or sustained exceedance of $-1.0$\,kW\,HU$^{-1}$, nor do they reconstruct 15-minute rolling block averages. Rows~4 and~5 test 60-minute hourly-mean endpoints ($P_{\text{mean}}/N_{\text{HU}} \le -0.5$ and $\le -1.0$\,kW\,HU$^{-1}$, with Stage-2 models re-fitted on $P_{\text{mean}}$). Across all five listed Year-2 $K=20$ conservative endpoints, Stage-1 tree gains over PV/HU and $\mathrm{S_0}$ stay $\le 1.01$\,pp, $T_0$ weighted (25/75) improves capture ($+2.49$--$3.57$\,pp) and non-event FA days ($-18$ to $-44$\,d) over PV kW, Stage-2 residual trees cut fixed-$\mathrm{S_0}$ non-event FA days by $24.4$--$36.5\%$, and pure-local OLS (scoring without DER/HU inputs, with weekly label feedback) matches or exceeds $\mathrm{S_0}$ capture. Complete 55-row table archived in \texttt{results\_v39/v39\_expE\_timescale\_sensitivity.csv}."""
    txt = replace_exact(txt, old_s26_note, new_s26_note, "SI Table S26 note AUD-04/01")

    (base / "Supplementary_Information_v40_SEGAN.tex").write_text(txt, encoding="utf-8")


def build_cover_letter_v40(base: Path) -> None:
    txt = (base / "Cover_Letter_SEGAN_v39.tex").read_text(encoding="utf-8")
    txt = txt.replace("generated_tables_v39/v39_scalars", "generated_tables_v40/v40_scalars")
    txt = txt.replace("December 21, 2026", "December 22, 2026")

    txt = replace_exact(
        txt,
        r"yielding $+12.0\%$ relative capture, $-4.6\%$ worst unmonitored P99, and $-13.5\%$ fewer false-alarm days at $K=20$ with the same 20 meters, before tapering above $50\%$ budget coverage ($K=28$) and reversing on Moderate-PV disjoint circuits ($K=16$, $51.6\%$ coverage, $35.5\%$ zero-censored frequency; Supplementary Table~S24).",
        r"yielding $+12.0\%$ relative capture, $-4.5\%$ worst unmonitored P99 ($-3.04$\,kW), and $-13.5\%$ fewer non-event false-alarm feeder-days at $K=20$ with the same 20 meters ($74.75\%$ of cluster draws with $\ge 1$ strict improvement and no degradation), while post-hoc intermediate-budget and cross-cohort diagnostics show how performance depends on specific shortlist transitions and candidate-pool structure (Supplementary Table~S24).",
        "Cover letter item 2 AUD-02/09",
    )
    txt = replace_exact(
        txt,
        r"A pure-local ordinary least squares control removes all week-0 $\mathrm{S_0}$ initialization and registry dependence after warmup (feeder-mean AUROC \vPureOlsYTwoFdrAuroc--\vPureOlsYOneFdrAuroc; Supplementary Table~S25), while cross-feeder models cover initial post-installation weeks and residual trees cut Year-2 fixed-list false-alarm days by $24.4\%$--$32.5\%$ (\vLinFaDays\ to \vPvaFixFaDays--\vFeFixFaDays\,d; narrowed in swapped Year~1 and replicated across sustained $\ge 15/\ge 30$-min and 60-min reverse-flow durations in Supplementary Table~S26).",
        r"A pure-local ordinary least squares control confirms that scoring requires no DER-capacity or household-scaling inputs after warmup (feeder-mean AUROC \vPureOlsYTwoFdrAuroc--\vPureOlsYOneFdrAuroc, while weekly calibration still uses event labels; Supplementary Table~S25), whereas cross-feeder models enable week-0--1 scoring and residual trees cut Year-2 fixed-list non-event false-alarm feeder-days by $24.4\%$--$32.5\%$ (\vLinFaDays\ to \vPvaFixFaDays--\vFeFixFaDays\,d; total false-positive hours $-4.5\%$--$5.7\%$; narrowed in swapped Year~1 and directionally consistent across reverse-minute-share and 60-minute hourly-mean endpoints in Supplementary Table~S26).",
        "Cover letter item 3 AUD-01/04/06",
    )

    (base / "Cover_Letter_SEGAN_v40.tex").write_text(txt, encoding="utf-8")


def find_tex_tool(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    fallback = Path(r"C:\texlive\2026\bin\windows") / f"{name}.exe"
    assert fallback.exists(), f"Could not find {name} on PATH or at {fallback}"
    return str(fallback)


def compile_latex(base: Path, stem: str, use_bibtex: bool = True) -> None:
    pdflatex = find_tex_tool("pdflatex")
    bibtex = find_tex_tool("bibtex")

    subprocess.run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"], cwd=base, check=True, stdout=subprocess.DEVNULL)
    if use_bibtex:
        subprocess.run([bibtex, stem], cwd=base, check=True, stdout=subprocess.DEVNULL)
    subprocess.run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"], cwd=base, check=True, stdout=subprocess.DEVNULL)
    subprocess.run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"], cwd=base, check=True, stdout=subprocess.DEVNULL)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build & compile P09 v40 SEGAN submission suite.")
    ap.add_argument("--base-dir", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--skip-compile", action="store_true")
    args = ap.parse_args()
    base = args.base_dir.resolve()

    print("[v40] Syncing tables, figures, post-hoc CSV, bib, highlights, and building TeX sources ...")
    sync_assets_and_tables_v40(base)
    build_main_v40(base)
    build_si_v40(base)
    build_cover_letter_v40(base)

    if not args.skip_compile:
        print("[v40] Compiling main_v40_segan.pdf ...")
        compile_latex(base, "main_v40_segan", use_bibtex=True)
        print("[v40] Compiling Supplementary_Information_v40_SEGAN.pdf ...")
        compile_latex(base, "Supplementary_Information_v40_SEGAN", use_bibtex=True)
        print("[v40] Compiling Cover_Letter_SEGAN_v40.pdf ...")
        compile_latex(base, "Cover_Letter_SEGAN_v40", use_bibtex=False)

        for pdf in ["main_v40_segan.pdf", "Supplementary_Information_v40_SEGAN.pdf", "Cover_Letter_SEGAN_v40.pdf"]:
            p = base / pdf
            print(f"Compiled {p.name}: {p.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
