#!/usr/bin/env python3
r"""
P09 v35 — Non-Destructive Build of SEGAN Submission Suite:
  1. Integrates Option 5 (`fig1_opt5_natcomm_paradigm_funnel`) as `figures_v35/fig1_v35_pipeline_overview.{svg,pdf,png}`
     and copies `fig2..fig6` into `figures_v35/fig*_v35_*.{pdf,png}` (zero overwrite of `figures_v34/`).
  2. Adds 2nd author:
       Yongqing Tang
       School of Physics, Mechanics and Electronics, Longyan University, Longyan, Fujian, People's Republic of China
     across `main_v35_segan.tex`, `Supplementary_Information_v35_SEGAN.tex`, and `Cover_Letter_SEGAN_v35.tex`,
     updating CRediT authorship contribution statement and pluralizing all author declarations/acknowledgements.
  3. Updates `Fig. 1` caption and cross-references to match Option 5 (`a` 4-col paradigm contrast + funnel,
     `b` two-stage closed-loop deployment, `c` Dual-LSO OOD physics recovery + Stage-2 alpha-sweep frontier).
  4. Applies clean zero-compute LaTeX macro & prose fixes (`\ensuremath{-1.017}` removing `+ +0.153`,
     `\ref{tab:decision_guide}` callout, `61,397 h` vs `61,499 h` note, `g0-g6` hourly average kWh label,
     and `70.0 / 75.5 / 76.3%` S19C rounding sync) while keeping all 38 CSVs bit-identical.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent


def copy_and_build_tables() -> None:
    src_tbl = BASE / "generated_tables_v34"
    dst_tbl = BASE / "generated_tables_v35"
    dst_tbl.mkdir(parents=True, exist_ok=True)

    for fp in sorted(src_tbl.glob("*.tex")):
        new_name = fp.name.replace("_v34_", "_v35_").replace("v34_scalars.tex", "v35_scalars.tex")
        txt = fp.read_text(encoding="utf-8")
        if new_name == "v35_scalars.tex":
            txt = txt.replace(r"\newcommand{\vSZeroBetaZero}{+6.58}", r"\newcommand{\vSZeroBetaZero}{\ensuremath{+6.58}}")
            txt = txt.replace(r"\newcommand{\vSZeroBetaOne}{$-$1.017}", r"\newcommand{\vSZeroBetaOne}{\ensuremath{-1.017}}")
            txt = txt.replace(r"\newcommand{\vSZeroBetaFour}{+0.153}", r"\newcommand{\vSZeroBetaFour}{\ensuremath{+0.153}}")
            txt = txt.replace(r"\newcommand{\vTostAPvHu}{[-1.71, +2.98]}", r"\newcommand{\vTostAPvHu}{\ensuremath{[-1.71, +2.98]}}")
            txt = txt.replace(r"\newcommand{\vTostBSZero}{[-1.13, +3.15]}", r"\newcommand{\vTostBSZero}{\ensuremath{[-1.13, +3.15]}}")
        (dst_tbl / new_name).write_text(txt, encoding="utf-8")


def copy_and_build_figures() -> None:
    src_fig = BASE / "figures_v34"
    cand_dir = BASE / "fig1_candidates_v34"
    dst_fig = BASE / "figures_v35"
    dst_fig.mkdir(parents=True, exist_ok=True)

    # Fig. 1 <- Option 5 (`fig1_opt5_natcomm_paradigm_funnel`)
    for ext in [".svg", ".pdf", ".png"]:
        shutil.copy2(cand_dir / f"fig1_opt5_natcomm_paradigm_funnel{ext}", dst_fig / f"fig1_v35_pipeline_overview{ext}")

    # Fig. 2..6 <- figures_v34
    for stem34 in [
        "fig2_v34_fleet_substation_audit",
        "fig3_v34_model_transfer_and_mechanism",
        "fig4_v34_stage1_dominance_and_endpoints",
        "fig5_v34_stage2_screening_and_confirmations",
        "fig6_v34_unified_exp4_staleness",
    ]:
        stem35 = stem34.replace("_v34_", "_v35_")
        for ext in [".pdf", ".png"]:
            shutil.copy2(src_fig / f"{stem34}{ext}", dst_fig / f"{stem35}{ext}")


def build_bib_and_highlights() -> None:
    shutil.copy2(BASE / "references_v34.bib", BASE / "references_v35.bib")
    shutil.copy2(BASE / "references_si_v34.bib", BASE / "references_si_v35.bib")

    hl_txt = "\n".join([
        "Bilinear solar interaction closes 95% of additive linear-to-tree error gap",
        "Simple photovoltaic-density rules match tree placement within 1 percentage point",
        "Severity-weighted ranking beats capacity ranking across 8 to 24 meters",
        "Daylight-gated weekly conformal screening cuts non-event false-alarm days",
        "Stale photovoltaic registries drive post-upgrade feeder error shifts",
    ]) + "\n"
    # Note: check bullet 2 length (80 chars <= 85 chars!)
    for i, ln in enumerate(hl_txt.strip().splitlines(), 1):
        assert len(ln) <= 85 and ln.isascii(), f"Highlight {i} length {len(ln)} > 85: {ln}"
    (BASE / "Highlights_SEGAN_v35.txt").write_text(hl_txt, encoding="utf-8")


def build_main_tex() -> None:
    txt = (BASE / "main_v34_segan.tex").read_text(encoding="utf-8")

    # 1. Scalars & paths v34 -> v35
    txt = txt.replace("generated_tables_v34/v34_scalars", "generated_tables_v35/v35_scalars")
    txt = txt.replace("generated_tables_v34/", "generated_tables_v35/")
    txt = txt.replace("_v34_", "_v35_")
    txt = txt.replace("figures_v34/", "figures_v35/")
    txt = txt.replace(r"\bibliography{references_v34}", r"\bibliography{references_v35}")
    txt = txt.replace("Supplementary_Information_v34_SEGAN.pdf", "Supplementary_Information_v35_SEGAN.pdf")
    txt = txt.replace(r"Supplementary\_Information\_v34\_SEGAN.pdf", r"Supplementary\_Information\_v35\_SEGAN.pdf")
    txt = txt.replace(r"verify\_all\_v34.py", r"verify\_all\_v35.py")
    txt = txt.replace(r"release \texttt{v34.0}", r"release \texttt{v35.0}")

    # 2. Frontmatter: Add 2nd author Yongqing Tang (Longyan University)
    old_author_block = """\\author[1]{Yi Wang\\corref{cor1}}
\\ead{jefflsxy@lsu.edu.cn}
\\cortext[cor1]{Corresponding author. ORCID: \\href{https://orcid.org/0009-0003-3433-4981}{0009-0003-3433-4981}.}

\\affiliation[1]{organization={College of Engineering, Lishui University},
                city={Lishui},
                postcode={323000},
                state={Zhejiang},
                country={China}}"""

    new_author_block = """\\author[1]{Yi Wang\\corref{cor1}}
\\ead{jefflsxy@lsu.edu.cn}
\\author[2]{Yongqing Tang}
\\cortext[cor1]{Corresponding author. ORCID: \\href{https://orcid.org/0009-0003-3433-4981}{0009-0003-3433-4981}.}

\\affiliation[1]{organization={College of Engineering, Lishui University},
                city={Lishui},
                postcode={323000},
                state={Zhejiang},
                country={People's Republic of China}}
\\affiliation[2]{organization={School of Physics, Mechanics and Electronics, Longyan University},
                city={Longyan},
                state={Fujian},
                country={People's Republic of China}}"""
    assert old_author_block in txt, "Could not find old_author_block in main_v34_segan.tex"
    txt = txt.replace(old_author_block, new_author_block, 1)

    # 3. Fig. 1 Caption updated to match Option 5 (`a` Paradigm funnel, `b` Closed-loop deployment, `c` OOD physics recovery + Stage-2 frontier)
    old_fig1_cap = r"""\caption{\textbf{End-to-end two-stage operational framework and headline fixed-budget findings on FeederBW v1.1.} \textbf{a} Chronological pipeline separating Stage-1 meter-free prioritisation ($T_0$ registry and training-year weather under leave-substation-out isolation across 86 Low-PV training feeders on 59 substations; budget $K \in \{8\text{--}28\}$, capacity reserves, and severity-weighted composite scoring) from Stage-2 automated weekly upload screening with physical daylight gating ($0$ nighttime false positives) and Adaptive Conformal Inference, plus multi-endpoint phase-current and apparent-power audits. \textbf{b} Cross-budget capture across $K=8$--$28$ under the fixed bilinear $\mathrm{S_0}$ scorer (bar labels denote worst unmonitored P99 export in kW), showing \vTZeroDomMin--\vTZeroDomMax\% weak three-metric dominance over installed-PV ranking for $K=8$--$24$ (\vTZeroSubEightyMin--\vTZeroSubEightyMax\% under deduplicated 80\% substation subsampling) and tapering to \vTZeroDomKTwoEight\% at $K=28$. \textbf{c} Daylight-gated Stage-2 operational capture and P90 non-event alert days at $K=20$ across astronomical clear-sky persistence, NWP-scaled 24-h persistence, causal feeder-local OLS, bilinear $\mathrm{S_0}$, and residual trees.}"""

    new_fig1_cap = r"""\caption{\textbf{Methodological paradigm contrast, two-stage leave-substation-out deployment architecture, and headline physics-recovery and operational alert frontiers on FeederBW v1.1.} \textbf{a} Paradigm evolution contrasting intra-feeder distribution system state estimation (blocked prior to metering by unobserved LV bus impedances $Z_{\text{bus}}$), co-substation machine learning ($+1.16$\,kW sibling-feeder spatial leakage and out-of-distribution tree clipping), and raw 24-h persistence or static thresholds ($4.8\%$ capture or $9.5\%$ false-positive drift with nighttime false alarms) against our two-stage leave-substation-out (LSO) framework combining bilinear physics ($\mathrm{S_0}$) with daylight-gated weekly Adaptive Conformal Inference (ACI). \textbf{b} Chronological closed-loop deployment decoupling meter-free Stage-1 Top-$K$ placement at cutoff $T_0$ ($59$ Low-PV training $\perp 43$ unseen High-PV test substations; $0.25\tilde{F}_f + 0.75\tilde{E}_{99,f}$ achieving \vTZeroSubEightyMin--\vTZeroSubEightyMax\% deduplicated Sub-80\% weak dominance for $K \le 24$) from Stage-2 weekly batch telemetry uploads under physical daylight gating ($I_{\text{GHI}}>0$, $0$\,h nighttime false positives, $336$-h ceiling quantile $q_{f,w}$) and scope/staleness boundaries. \textbf{c} Out-of-substation Dual-LSO $P_{\min}$ RMSE decomposition (\vPlainLRRmse\ and \vAddTwoFourRmse\,kW additive linear vs.\ \vDirRmse\,kW direct tree, \vSZeroRmse\,kW bilinear $\mathrm{S_0}$ closing \vRecFromAddPct\% of the gap, and \vPvaRmse\,kW residual tree) alongside the Stage-2 $\alpha_{\text{nom}} \in [0.2\%, 2.0\%]$ false-alarm frontier at $K=20$ (stars denote conservative $\alpha_{\text{nom}}=0.5\%$ ceiling operating points: \vFeFixFaDays--\vPvaFixFaDays\ vs.\ \vLinFaDays\ non-event alert days).}"""
    assert old_fig1_cap in txt, "Could not find old_fig1_cap"
    txt = txt.replace(old_fig1_cap, new_fig1_cap, 1)

    # 4. Clean zero-compute fixes (FA34-01, FA34-02, FA34-04, FA34-05)
    txt = txt.replace(
        r"$\hat{P}_{\min,f,t} = \vSZeroBetaZero\ \vSZeroBetaOne\,(C_{\text{PV},f}I_{\text{GHI},f,t}/1000) + \vSZeroBetaFour\,N_{\text{HU},f}$",
        r"$\hat{P}_{\min,f,t} = \vSZeroBetaZero\ \vSZeroBetaOne\,(C_{\text{PV},f}I_{\text{GHI},f,t}/1000)\ \vSZeroBetaFour\,N_{\text{HU},f}$",
    )
    txt = txt.replace(
        "seven commercial Bundesverband der Energie- und Wasserwirtschaft (BDEW) standard load profile columns (g0--g6)",
        "seven Bundesverband der Energie- und Wasserwirtschaft (BDEW) commercial long-term average hourly consumption columns (g0--g6)",
    )
    txt = txt.replace(
        r"During High-PV Year-2 Ep.A reverse-flow hours ($61{,}499$\,h),",
        r"During High-PV Year-2 Ep.A reverse-flow hours ($61{,}397$\,h under dynamic as-of $N_{\text{HU}}$; $61{,}499$\,h under frozen-$T_0$ $N_{\text{HU}}$),",
    )
    txt = txt.replace(
        "$70.1$--$79.4\\%$ cluster dominance",
        "$70.0$--$79.4\\%$ cluster dominance",
    ).replace(
        "$75.6\\%$ cluster / $76.8\\%$ sub-80\\% dominance",
        "$75.5\\%$ cluster / $76.8\\%$ sub-80\\% dominance",
    ).replace(
        "($76.4\\%$ and $61.7\\%$ sub-80\\%)",
        "($76.3\\%$ and $61.7\\%$ sub-80\\%)",
    )
    txt = txt.replace(
        "govern practical performance.",
        r"govern practical performance (Table~\ref{tab:decision_guide}).",
    )

    # 5. Pluralize CRediT, Competing Interest, Generative AI, and Acknowledgements
    old_end = r"""\section*{CRediT authorship contribution statement}
\textbf{Yi Wang:} Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Visualization, Writing -- original draft, Writing -- review \& editing.

\section*{Declaration of competing interest}
The author declares that he has no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

\section*{Declaration of generative AI and AI-assisted technologies in the writing process}
During the preparation of this work, the author used large language model assistants to assist with manuscript language polishing, LaTeX formatting, and scripting assistance. All empirical computations, deterministic LightGBM fits, bootstrap confidence intervals, and tables were executed and verified locally on checksum-verified FeederBW v1.1 archives. After using these tools, the author reviewed and edited the content as needed and takes full responsibility for the content of the publication."""

    new_end = r"""\section*{CRediT authorship contribution statement}
\textbf{Yi Wang:} Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Visualization, Writing -- original draft, Writing -- review \& editing, Supervision. \textbf{Yongqing Tang:} Methodology, Validation, Formal analysis, Investigation, Visualization, Writing -- review \& editing.

\section*{Declaration of competing interest}
The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

\section*{Declaration of generative AI and AI-assisted technologies in the writing process}
During the preparation of this work, the authors used large language model assistants to assist with manuscript language polishing, LaTeX formatting, and scripting assistance. All empirical computations, deterministic LightGBM fits, bootstrap confidence intervals, and tables were executed and verified locally on checksum-verified FeederBW v1.1 archives. After using these tools, the authors reviewed and edited the content as needed and take full responsibility for the content of the publication."""
    assert old_end in txt, "Could not find CRediT / Declarations block"
    txt = txt.replace(old_end, new_end, 1)

    txt = txt.replace(
        "The author thanks the FeederBW team at Karlsruhe Institute of Technology and Netze BW GmbH",
        "The authors thank the FeederBW team at Karlsruhe Institute of Technology and Netze BW GmbH",
    )

    (BASE / "main_v35_segan.tex").write_text(txt, encoding="utf-8")


def build_si_tex() -> None:
    txt = (BASE / "Supplementary_Information_v34_SEGAN.tex").read_text(encoding="utf-8")

    txt = txt.replace("generated_tables_v34/v34_scalars", "generated_tables_v35/v35_scalars")
    txt = txt.replace("generated_tables_v34/", "generated_tables_v35/")
    txt = txt.replace("_v34_", "_v35_")
    txt = txt.replace(r"\bibliography{references_v34,references_si_v34}", r"\bibliography{references_v35,references_si_v35}")
    txt = txt.replace(r"verify\_all\_v34.py", r"verify\_all\_v35.py")

    old_si_author = r"\author{Yi Wang \\ \small College of Engineering, Lishui University, Lishui 323000, Zhejiang, China}"
    new_si_author = (
        r"\author{Yi Wang$^{1,*}$ and Yongqing Tang$^{2}$\\[0.35em]" "\n"
        r"\small $^{1}$College of Engineering, Lishui University, Lishui 323000, Zhejiang, People's Republic of China\\" "\n"
        r"\small $^{2}$School of Physics, Mechanics and Electronics, Longyan University, Longyan, Fujian, People's Republic of China\\" "\n"
        r"\small $^{*}$Corresponding author: \texttt{jefflsxy@lsu.edu.cn}}"
    )
    assert old_si_author in txt, "Could not find old_si_author"
    txt = txt.replace(old_si_author, new_si_author, 1)

    txt = txt.replace(
        "(annual kWh).",
        "(long-term average hourly kWh).",
    )
    txt = txt.replace(
        r"$\hat{P}_{\min} = \vSZeroBetaZero\ \vSZeroBetaOne\,(C_{\text{PV}}I_{\text{GHI}}/1000) + \vSZeroBetaFour\,N_{\text{HU}}$",
        r"$\hat{P}_{\min} = \vSZeroBetaZero\ \vSZeroBetaOne\,(C_{\text{PV}}I_{\text{GHI}}/1000)\ \vSZeroBetaFour\,N_{\text{HU}}$",
    )
    txt = txt.replace(
        r"During High-PV Year-2 Ep.A reverse-flow hours ($61{,}499$\,h), active-to-apparent power factor $|P_{\text{mean}}|/S$ has median $0.990$ (interquartile range $0.956$--$0.998$), while $I_{\max}/I_{\text{3ph,bal}}(S)$ at $400$\,V has median $2.074$ (IQR $1.554$--$3.239$; $1.185$ relative to $|P_{\min}|$).",
        r"During High-PV Year-2 Ep.A reverse-flow hours ($61{,}397$\,h under canonical as-of $N_{\text{HU}}$; $61{,}499$\,h under frozen-$T_0$ $N_{\text{HU}}$), active-to-apparent power factor $|P_{\text{mean}}|/S$ has median $0.990$ (interquartile range $0.956$--$0.998$), while $I_{\max}/I_{\text{3ph,bal}}(S)$ at $400$\,V has median $2.072$ (IQR $1.553$--$3.236$; $1.185$ relative to $|P_{\min}|$).",
    )

    (BASE / "Supplementary_Information_v35_SEGAN.tex").write_text(txt, encoding="utf-8")


def build_cover_letter_tex() -> None:
    txt = (BASE / "Cover_Letter_SEGAN_v34.tex").read_text(encoding="utf-8")
    txt = txt.replace("generated_tables_v34/v34_scalars", "generated_tables_v35/v35_scalars")
    txt = txt.replace("Lishui, Zhejiang 323000, China", "Lishui, Zhejiang 323000, People's Republic of China")
    txt = txt.replace("December 16, 2026", "December 17, 2026")
    txt = txt.replace(
        "This manuscript has not been published previously and is not under consideration elsewhere. I declare no competing financial or personal interests. Thank you for your time and consideration.",
        "Both authors (Yi Wang, Lishui University; Yongqing Tang, School of Physics, Mechanics and Electronics, Longyan University, Longyan, Fujian, People's Republic of China) have read and approved the final manuscript and its submission to \\textit{Sustainable Energy, Grids and Networks}. This manuscript has not been published previously and is not under consideration elsewhere. The authors declare no competing financial or personal interests. Thank you for your time and consideration.",
    )
    txt = txt.replace(
        "\\textbf{Yi Wang}",
        "\\textbf{Yi Wang} (Corresponding author, on behalf of all authors)",
        1,
    )
    # Wait: the first \textbf{Yi Wang} is at the top letterhead! Let's fix that cleanly:
    txt = (BASE / "Cover_Letter_SEGAN_v34.tex").read_text(encoding="utf-8")
    txt = txt.replace("generated_tables_v34/v34_scalars", "generated_tables_v35/v35_scalars")
    txt = txt.replace("Lishui, Zhejiang 323000, China", "Lishui, Zhejiang 323000, People's Republic of China")
    txt = txt.replace("December 16, 2026", "December 17, 2026")
    txt = txt.replace(
        "This manuscript has not been published previously and is not under consideration elsewhere. I declare no competing financial or personal interests. Thank you for your time and consideration.",
        "Both authors (Yi Wang, College of Engineering, Lishui University; Yongqing Tang, School of Physics, Mechanics and Electronics, Longyan University, Longyan, Fujian, People's Republic of China) have read and approved the final manuscript and its submission to \\textit{Sustainable Energy, Grids and Networks}. This manuscript has not been published previously and is not under consideration elsewhere. The authors declare no competing financial or personal interests. Thank you for your time and consideration.",
    )
    txt = txt.replace(
        "\\noindent Sincerely,\\\\\n\\textbf{Yi Wang}",
        "\\noindent Sincerely,\\\\\n\\textbf{Yi Wang}\\\\\nCorresponding author (on behalf of Yi Wang and Yongqing Tang)",
    )
    (BASE / "Cover_Letter_SEGAN_v35.tex").write_text(txt, encoding="utf-8")


def compile_latex(stem: str, use_bibtex: bool = True) -> None:
    pdflatex = r"C:\texlive\2026\bin\windows\pdflatex.exe"
    bibtex = r"C:\texlive\2026\bin\windows\bibtex.exe"

    subprocess.run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"], cwd=BASE, check=True, stdout=subprocess.DEVNULL)
    if use_bibtex:
        subprocess.run([bibtex, stem], cwd=BASE, check=True, stdout=subprocess.DEVNULL)
    subprocess.run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"], cwd=BASE, check=True, stdout=subprocess.DEVNULL)
    subprocess.run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"], cwd=BASE, check=True, stdout=subprocess.DEVNULL)


def main() -> None:
    copy_and_build_tables()
    copy_and_build_figures()
    build_bib_and_highlights()
    build_main_tex()
    build_si_tex()
    build_cover_letter_tex()

    print("Compiling main_v35_segan.pdf ...")
    compile_latex("main_v35_segan", use_bibtex=True)
    print("Compiling Supplementary_Information_v35_SEGAN.pdf ...")
    compile_latex("Supplementary_Information_v35_SEGAN", use_bibtex=True)
    print("Compiling Cover_Letter_SEGAN_v35.pdf ...")
    compile_latex("Cover_Letter_SEGAN_v35", use_bibtex=False)

    for pdf in ["main_v35_segan.pdf", "Supplementary_Information_v35_SEGAN.pdf", "Cover_Letter_SEGAN_v35.pdf"]:
        p = BASE / pdf
        print(f"Compiled {p.name}: {p.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
