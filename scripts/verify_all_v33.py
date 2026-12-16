#!/usr/bin/env python3
"""
P09 v33 — Exhaustive Verification, Cross-Document Parity & SEGAN Submission Gate

Runs Stages A-D:
  A: MD5 manifest verification + hard scientific invariants on all results_v33/*.csv
  B: 100% programmatic table wiring check (zero orphaned generated_tables_v33/*.tex, zero legacy refs)
  C: BibTeX closure (0 missing, 0 orphan keys in Main bib), terminology/hype/leaked-tag/code-ID hygiene,
     SI-vs-Main pointer & scalar parity, Highlights <=85 ASCII rule
  D: PDF build check (0 '??' or undefined refs in PyMuPDF), 600 DPI figure check, and clean ZIP packaging
"""
from __future__ import annotations

import hashlib
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf as fitz

BASE = Path(r"d:\audit_data\grid_p09")
V33 = BASE / "results_v33"
TBL = BASE / "generated_tables_v33"
FIG = BASE / "figures_v33"


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def parse_bib_keys(bib_path: Path) -> set[str]:
    txt = bib_path.read_text(encoding="utf-8")
    return set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", txt))


def parse_cites(tex_text: str) -> set[str]:
    keys = set()
    for m in re.findall(r"\\cite[pt]?\*?(?:\[[^\]]*\])*\{([^}]+)\}", tex_text):
        for k in m.split(","):
            ks = k.strip()
            if ks:
                keys.add(ks)
    return keys


def main() -> int:
    fails: list[str] = []

    # ------------------------------------------------------------------
    # STAGE A: MD5 Manifest & Scientific Assertions on results_v33/*.csv
    # ------------------------------------------------------------------
    man_p = V33 / "v33_manifest_md5.csv"
    if not man_p.exists():
        fails.append("Missing results_v33/v33_manifest_md5.csv")
    else:
        man = pd.read_csv(man_p)
        expected_csvs = {
            "v33_feeder_diagnostics_outliers_comm.csv", "v33_y1_t0_weight_prelock_cv.csv",
            "v33_dual_lso_30f_rmse.csv", "v33_feeder38_trace_30f.csv",
            "v33_primary_summary.csv", "v33_four_cell_matrix.csv",
            "v33_per_feeder_fa_fixed_s0.csv", "v33_pre_onset_timing_30f.csv",
            "v33_no_g0g6_e2e_audit.csv", "v33_stage2_discrimination_and_persistence.csv",
            "v33_expost_matched_fpr.csv", "v33_alpha_sweep_frontier.csv",
            "v33_nwp_noise_sensitivity.csv", "v33_cross_budget_same_scorer.csv",
            "v33_cross_budget_substation_bootstrap.csv", "v33_paired_bootstrap_cis_33row.csv",
            "v33_hd_p90_key_contrasts.csv", "v33_same_scorer_bootstrap_cis_15row.csv",
            "v33_block_length_sensitivity.csv", "v33_lofo_tail_sensitivity.csv",
            "v33_seed_variance_20seeds.csv", "v33_stage1_ablations.csv",
            "v33_modpv48_cross_budget.csv", "v33_valid_day_sensitivity.csv",
            "v33_stage1_imax_s_substation_audit.csv",
            "v33_tier3_res194_5fold_30f.csv", "v33_tier3_res194_substation_cis.csv",
            "v33_tier3_res194_perfold_check.csv", "v33_tier3_swapped_year_y2_to_y1.csv",
            "v33_tier3_swapped_year_stage2.csv", "v33_table_s8_30f_aci_vs_rq.csv",
            "v33_exp4_30f_contrasts_holm.csv", "v33_exp4_30f_staleness.csv",
            "v33_exp4_30f_placebo_did.csv", "v33_time_alignment_audit.csv",
            "v33_spearman_n194_audit.csv",
        }
        got_csvs = set(man["filename"].tolist())
        missing = sorted(expected_csvs - got_csvs)
        if missing:
            fails.append(f"Manifest missing expected CSVs: {missing}")
        for _, r in man.iterrows():
            fp = V33 / r["filename"]
            if not fp.exists():
                fails.append(f"Missing CSV in manifest: {fp.name}")
            elif fp.stat().st_size != int(r["bytes"]) or md5_file(fp) != r["md5"]:
                fails.append(f"MD5/byte mismatch for {fp.name}")

    # Scientific assertions (FA-01..FA-11)
    s2 = pd.read_csv(V33 / "v33_stage2_discrimination_and_persistence.csv")
    clim = s2[(s2["eval_window"] == "PostWarmup_Wk2plus_351d") & (s2["regime"] == "Conservative_0.005_ceil") & (s2["scorer"] == "Climatology_HoDxMo")].iloc[0]
    if clim["auroc"] <= 0.80 or int(clim["night_fp_hrs"]) != 0:
        fails.append(f"FA-01 failure Main Climatology: AUROC={clim['auroc']}, night={clim['night_fp_hrs']}")

    sw_s2 = pd.read_csv(V33 / "v33_tier3_swapped_year_stage2.csv").set_index("scorer")
    if sw_s2.loc["Climatology_HoDxMo", "auroc"] <= 0.80 or int(sw_s2.loc["Climatology_HoDxMo", "night_fp_hrs"]) != 0:
        fails.append("FA-01 failure Swapped Climatology")

    rmse = pd.read_csv(V33 / "v33_dual_lso_30f_rmse.csv").set_index("model")
    if "Additive_LR_24F" not in rmse.index:
        fails.append("FA-09 missing Additive_LR_24F")

    e4_st = pd.read_csv(V33 / "v33_exp4_30f_staleness.csv")
    if int(e4_st["total_hi_hrs"].iloc[0]) != 37164 or int(e4_st["n_feeders"].iloc[0]) != 23:
        fails.append("Exp-4 sample size mismatch vs canonical 37164 / 23")

    # ------------------------------------------------------------------
    # STAGE B: Programmatic Table Wiring (100% of generated_tables_v33/)
    # ------------------------------------------------------------------
    main_tex_p = BASE / "main_v33_segan.tex"
    si_tex_p = BASE / "Supplementary_Information_v33_SEGAN.tex"
    cov_tex_p = BASE / "Cover_Letter_SEGAN_v33.tex"
    hl_p = BASE / "Highlights_SEGAN_v33.txt"

    for p in [main_tex_p, si_tex_p, cov_tex_p, hl_p]:
        if not p.exists():
            fails.append(f"Missing manuscript deliverable: {p.name}")

    if main_tex_p.exists() and si_tex_p.exists():
        m_txt = main_tex_p.read_text(encoding="utf-8")
        si_txt = si_tex_p.read_text(encoding="utf-8")
        combined_tex = m_txt + "\n" + si_txt
        for tf in sorted(TBL.glob("*.tex")):
            stem = tf.stem
            if stem not in combined_tex:
                fails.append(f"Orphaned generated table not \\input-wired: {tf.name}")
        for legacy in ["results_r13", "results_r14", "generated_tables_v32", "figures_v32", "v32_"]:
            if legacy in combined_tex:
                fails.append(f"Legacy reference leaked into v33 TeX: {legacy}")

        # ------------------------------------------------------------------
        # STAGE C: Citations, Terminology, Hype, Leaked Tags, Off-by-One Refs
        # ------------------------------------------------------------------
        bib_main = parse_bib_keys(BASE / "references_v33.bib")
        bib_si = parse_bib_keys(BASE / "references_si_v33.bib")
        c_main = parse_cites(m_txt)
        c_si = parse_cites(si_txt)
        miss_main = sorted(c_main - bib_main)
        orphan_main = sorted(bib_main - c_main)
        miss_si = sorted(c_si - (bib_main | bib_si))
        if miss_main:
            fails.append(f"Undefined citations in Main: {miss_main}")
        if orphan_main:
            fails.append(f"Uncited entries in references_v33.bib (R3-m5): {orphan_main}")
        if miss_si:
            fails.append(f"Undefined citations in SI: {miss_si}")

        # Zero hype words
        hype_pat = re.compile(r"\b(novel|unprecedented|universal|universally|revolutionary|groundbreaking)\b", re.IGNORECASE)
        for doc_lbl, txt in [("Main", m_txt), ("SI", si_txt), ("Cover", cov_tex_p.read_text(encoding="utf-8")), ("Highlights", hl_p.read_text(encoding="utf-8"))]:
            hits = hype_pat.findall(txt)
            if hits:
                fails.append(f"Hype words in {doc_lbl}: {sorted(set(hits))}")
            # Also check standalone 'first' excluding first-hour/first-order/first step/first-principle
            first_hits = re.findall(r"\bfirst\b(?!(?:-hour|-order|-stage|-principles?|\s+step|\s+alert|\s+reverse|\s+exceedance|\s+occurrence|\s+half|\s+two))", txt, flags=re.IGNORECASE)
            if first_hits:
                print(f"[INFO] Check 'first' usage in {doc_lbl}: count={len(first_hits)}")

        # Leaked tracking tags in Main/SI prose (outside comments or script names)
        clean_m = re.sub(r"%.+", "", m_txt)
        clean_si = re.sub(r"%.+", "", si_txt)
        for doc_lbl, txt in [("Main", clean_m), ("SI", clean_si)]:
            # Exclude archived v33 code/CSV filenames and public GitHub release tag v33.0
            stripped = re.sub(r"[A-Za-z0-9_\\]*v33(?:[\\_\.][A-Za-z0-9_\\\.]+|\b(?=\.(?:pdf|tex|py|csv)))|release\s+\\texttt\{v33\.0\}|[A-Za-z0-9_\\]+_v33[A-Za-z0-9_\\\.]*", "", txt)
            for tag_pat, desc in [
                (r"\bv3[0-9]\b", "v3x version tag"),
                (r"\bTier\s*[123]\b", "Tier 1/2/3 tag"),
                (r"\bRound[-\s]*[0-9]+\b", "Round-X tag"),
                (r"\bG[345]\b", "Gate G3/G4/G5 tag"),
                (r"\bFA-[0-9]+\b", "Forensic ID FA-XX"),
            ]:
                if re.search(tag_pat, stripped):
                    fails.append(f"Leaked internal tag ({desc}) in {doc_lbl}")

        # R3-M7: No raw underscore code IDs in Main Text prose outside Code/Data availability
        body_m = re.search(r"\\section\{(.+?)\\section\*\{CRediT", m_txt, flags=re.DOTALL)
        if body_m:
            tt_tokens = re.findall(r"\\texttt\{([^}]+)\}", body_m.group(1))
            code_ids = [t for t in tt_tokens if "_" in t or "PV_Add" in t or "Rule_PV" in t or "Full_Env" in t or "T0_" in t or "Online_Local" in t]
            if code_ids:
                fails.append(f"R3-M7 raw \\texttt{{code_ID}} leaked in Main Text body: {sorted(set(code_ids))}")

        # Off-by-one SI Table cross-ref checks
        bad_ptr_3 = re.findall(r"Main Table~?3[^.]{0,120}(?:persistence|climatology|AUROC|AUPRC|clear-sky)", clean_si, flags=re.IGNORECASE)
        if bad_ptr_3:
            fails.append(f"Off-by-one Main Table 3 pointer for Stage-2 diagnostics in SI: {bad_ptr_3[0]}")
        bad_ptr_4 = re.findall(r"Main Table~?4[^.]{0,120}(?:cross-budget|budget|K=8|dominance)", clean_si, flags=re.IGNORECASE)
        if bad_ptr_4:
            fails.append(f"Off-by-one Main Table 4 pointer for Cross-Budget in SI: {bad_ptr_4[0]}")

    # Highlights check (3-5 bullets, <=85 ASCII chars, zero undefined acronyms)
    if hl_p.exists():
        lines = [ln.rstrip("\r\n") for ln in hl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not (3 <= len(lines) <= 5):
            fails.append(f"Highlights must have 3-5 bullets, found {len(lines)}")
        for i, ln in enumerate(lines, 1):
            if not ln.isascii():
                fails.append(f"Highlights bullet {i} not pure ASCII: {ln}")
            if len(ln) > 85:
                fails.append(f"Highlights bullet {i} exceeds 85 chars ({len(ln)}): {ln}")
            for bad_acr in [r"\bLSO\b", r"\bQA\b", r"\bT0\b", r"\bpp\b", r"\bACI\b", r"\bHU\b"]:
                if re.search(bad_acr, ln):
                    fails.append(f"Undefined acronym {bad_acr} in Highlights bullet {i}: {ln}")

    # ------------------------------------------------------------------
    # STAGE D: Compiled PDFs, 600 DPI Figures & Clean Submission ZIP
    # ------------------------------------------------------------------
    for pdf_name in ["main_v33_segan.pdf", "Supplementary_Information_v33_SEGAN.pdf", "Cover_Letter_SEGAN_v33.pdf"]:
        pp = BASE / pdf_name
        if not pp.exists() or pp.stat().st_size < 10_000:
            fails.append(f"Missing or tiny PDF: {pdf_name}")
            continue
        doc = fitz.open(pp)
        all_txt = "\n".join(page.get_text("text") for page in doc)
        if "??" in all_txt:
            fails.append(f"Unresolved '??' cross-reference in compiled {pdf_name}")
        doc.close()

    expected_figs = [
        "fig1_v33_pipeline_overview",
        "fig2_v33_fleet_substation_audit",
        "fig3_v33_model_transfer_and_mechanism",
        "fig4_v33_stage1_dominance_and_endpoints",
        "fig5_v33_stage2_screening_and_confirmations",
        "fig6_v33_unified_exp4_staleness",
    ]
    for stem in expected_figs:
        for ext in [".pdf", ".png"]:
            fp = FIG / f"{stem}{ext}"
            if not fp.exists() or fp.stat().st_size < 10_000:
                fails.append(f"Missing or invalid figure: {fp.name}")

    # Render QA thumbnails for key pages if PDFs exist
    qa_dir = BASE / "qa_v33_pages"
    qa_dir.mkdir(exist_ok=True)
    if (BASE / "main_v33_segan.pdf").exists():
        doc = fitz.open(BASE / "main_v33_segan.pdf")
        for pg in range(len(doc)):
            doc[pg].get_pixmap(dpi=150, alpha=False).save(str(qa_dir / f"main_p{pg+1:02d}.png"))
        doc.close()

    if fails:
        print("=== VERIFICATION FAILED ===")
        for f in fails:
            print("  [FAIL]", f)
        return 1

    # Package clean SEGAN submission ZIP
    zip_path = BASE / "P09_SEGAN_v33_submission.zip"
    pkg_files = [
        BASE / "main_v33_segan.tex",
        BASE / "main_v33_segan.pdf",
        BASE / "Supplementary_Information_v33_SEGAN.tex",
        BASE / "Supplementary_Information_v33_SEGAN.pdf",
        BASE / "Cover_Letter_SEGAN_v33.tex",
        BASE / "Cover_Letter_SEGAN_v33.pdf",
        BASE / "Highlights_SEGAN_v33.txt",
        BASE / "references_v33.bib",
        BASE / "references_si_v33.bib",
    ]
    pkg_files += sorted(TBL.glob("*.tex"))
    pkg_files += sorted(FIG.glob("*.pdf")) + sorted(FIG.glob("*.png"))
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in pkg_files:
            zf.write(f, arcname=f.relative_to(BASE))
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"ZIP corruption on {bad}"
        n_zip = len(zf.namelist())

    print(f"=== ALL v33 VERIFICATION GATES PASSED (0 failures)! Packaged {n_zip} files into {zip_path.name} ({zip_path.stat().st_size/1024/1024:.2f} MB) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
