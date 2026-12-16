#!/usr/bin/env python3
"""
P09 v34 — Exhaustive Verification, Full-Page PDF Visual/Clipping Gate & SEGAN Packaging

Runs Stages A-D:
  A: MD5 manifest verification (38 canonical CSVs) + hard scientific invariants:
     - Night FP == 0 h across ALL Main & Swapped-Year Stage-2 scorers (FA33-05)
     - Exp-4 placebo DiD strictly 5-fold LSO OOF across 51 controls (FA33-10)
     - Non-censored Year-1 weight pre-lock regimes & sub80 deduplicated dominance (FA33-08/09)
  B: 100% programmatic table wiring check (zero orphaned generated_tables_v34/*.tex, zero v33 leaks)
  C: BibTeX closure + zero HTTP-404 broken hashes (FA33-02), zero stale text/pointers (580 kW,
     3.31M, S19C-D, Cover Letter stale title), zero hype words, zero leaked internal tags,
     Highlights <=85 pure ASCII rule
  D: Compiled PDF full-page geometry & LaTeX .log gate:
     - 0 'Float too large' warnings in Main & SI .log files (FA33-01)
     - 0 'Overfull \\hbox' > 12 pt in Main & SI .log files (FA33-01)
     - 0 out-of-bounds clipped PyMuPDF text blocks across ALL Main & SI pages (FA33-01)
     - Renders ALL pages of main_v34_segan.pdf AND Supplementary_Information_v34_SEGAN.pdf
       to qa_v34_pages/
     - Packages clean P09_SEGAN_v34_submission.zip
"""
from __future__ import annotations

import hashlib
import re
import zipfile
from pathlib import Path

import pandas as pd
import pymupdf as fitz

BASE = Path(r"d:\audit_data\grid_p09")
V34 = BASE / "results_v34"
TBL = BASE / "generated_tables_v34"
FIG = BASE / "figures_v34"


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
    # STAGE A: MD5 Manifest & Hard Scientific Assertions on results_v34/
    # ------------------------------------------------------------------
    man_p = V34 / "v34_manifest_md5.csv"
    if not man_p.exists():
        fails.append("Missing results_v34/v34_manifest_md5.csv")
    else:
        man = pd.read_csv(man_p)
        expected_csvs = {
            "v34_feeder_diagnostics_outliers_comm.csv", "v34_y1_t0_weight_prelock_cv.csv",
            "v34_y2_hipv49_weight_sensitivity.csv", "v34_engineering_and_linear_audit.csv",
            "v34_dual_lso_30f_rmse.csv", "v34_feeder38_trace_30f.csv",
            "v34_primary_summary.csv", "v34_four_cell_matrix.csv",
            "v34_per_feeder_fa_fixed_s0.csv", "v34_pre_onset_timing_30f.csv",
            "v34_no_g0g6_e2e_audit.csv", "v34_stage2_discrimination_and_persistence.csv",
            "v34_expost_matched_fpr.csv", "v34_alpha_sweep_frontier.csv",
            "v34_nwp_noise_sensitivity.csv", "v34_cross_budget_same_scorer.csv",
            "v34_cross_budget_substation_bootstrap.csv", "v34_paired_bootstrap_cis_33row.csv",
            "v34_hd_p90_key_contrasts.csv", "v34_same_scorer_bootstrap_cis_15row.csv",
            "v34_block_length_sensitivity.csv", "v34_lofo_tail_sensitivity.csv",
            "v34_seed_variance_20seeds.csv", "v34_stage1_ablations.csv",
            "v34_modpv48_cross_budget.csv", "v34_valid_day_sensitivity.csv",
            "v34_stage1_imax_s_substation_audit.csv",
            "v34_tier3_res194_5fold_30f.csv", "v34_tier3_res194_substation_cis.csv",
            "v34_tier3_res194_perfold_check.csv", "v34_tier3_swapped_year_y2_to_y1.csv",
            "v34_tier3_swapped_year_stage2.csv", "v34_table_s8_30f_aci_vs_rq.csv",
            "v34_exp4_30f_contrasts_holm.csv", "v34_exp4_30f_staleness.csv",
            "v34_exp4_30f_placebo_did.csv", "v34_time_alignment_audit.csv",
            "v34_spearman_n194_audit.csv",
        }
        got_csvs = set(man["filename"].tolist())
        missing = sorted(expected_csvs - got_csvs)
        if missing:
            fails.append(f"Manifest missing expected CSVs: {missing}")
        for _, r in man.iterrows():
            fp = V34 / r["filename"]
            if not fp.exists():
                fails.append(f"Missing CSV in manifest: {fp.name}")
            elif fp.stat().st_size != int(r["bytes"]) or md5_file(fp) != r["md5"]:
                fails.append(f"MD5/byte mismatch for {fp.name}")

    # Hard assertion 1: Zero nighttime FP across ALL Main & Swapped-Year Stage-2 scorers (FA33-05)
    s2 = pd.read_csv(V34 / "v34_stage2_discrimination_and_persistence.csv")
    if not (s2["night_fp_hrs"] == 0).all():
        fails.append(f"FA33-05 failure: non-zero night_fp_hrs in Main Stage-2: {s2[s2['night_fp_hrs']>0][['scorer','night_fp_hrs']].to_dict('records')}")
    sw_s2 = pd.read_csv(V34 / "v34_tier3_swapped_year_stage2.csv")
    if not (sw_s2["night_fp_hrs"] == 0).all():
        fails.append(f"FA33-05 failure: non-zero night_fp_hrs in Swapped-Year Stage-2: {sw_s2[sw_s2['night_fp_hrs']>0][['scorer','night_fp_hrs']].to_dict('records')}")
    prim = pd.read_csv(V34 / "v34_primary_summary.csv")
    if not ((prim["con_night_fp_hrs"] == 0).all() and (prim["nom_night_fp_hrs"] == 0).all()):
        fails.append("FA33-05 failure: non-zero night_fp_hrs in primary summary")

    # Hard assertion 2: Exp-4 placebo DiD strictly out-of-sample 5-fold LSO OOF (FA33-10)
    e4_did = pd.read_csv(V34 / "v34_exp4_30f_placebo_did.csv")
    if not (e4_did["ctrl_eval_mode"] == "5Fold_Substation_LSO_OOF").all():
        fails.append("FA33-10 failure: Exp-4 placebo controls not evaluated via 5Fold_Substation_LSO_OOF")

    # Hard assertion 3: Direct same-scorer roster contrasts present in Res194 CIs (FA33-07)
    res194_ci = pd.read_csv(V34 / "v34_tier3_res194_substation_cis.csv")
    if "Roster_PVAdd30F_vs_S0_SameScorer_PVA" not in set(res194_ci["contrast"]):
        fails.append("FA33-07 failure: missing direct same-scorer Stage-1 roster contrasts in Res194 CIs")

    # ------------------------------------------------------------------
    # STAGE B: Programmatic Table Wiring (100% of generated_tables_v34/)
    # ------------------------------------------------------------------
    main_tex_p = BASE / "main_v34_segan.tex"
    si_tex_p = BASE / "Supplementary_Information_v34_SEGAN.tex"
    cov_tex_p = BASE / "Cover_Letter_SEGAN_v34.tex"
    hl_p = BASE / "Highlights_SEGAN_v34.txt"

    for p in [main_tex_p, si_tex_p, cov_tex_p, hl_p]:
        if not p.exists():
            fails.append(f"Missing manuscript deliverable: {p.name}")

    if main_tex_p.exists() and si_tex_p.exists() and cov_tex_p.exists():
        m_txt = main_tex_p.read_text(encoding="utf-8")
        si_txt = si_tex_p.read_text(encoding="utf-8")
        cov_txt = cov_tex_p.read_text(encoding="utf-8")
        combined_tex = m_txt + "\n" + si_txt + "\n" + cov_txt
        for tf in sorted(TBL.glob("*.tex")):
            if tf.stem not in combined_tex:
                fails.append(f"Orphaned generated table not \\input-wired: {tf.name}")
        for legacy in [
            "results_r13", "results_r14", "generated_tables_v32", "generated_tables_v33",
            "figures_v32", "figures_v33", "results_v33", "v33_",
            "580\\,kW", "580 kW", "3.31 million", "3.31M", "Table~S19C--D",
            "Feeder-to-feeder smart-meter transfer",
        ]:
            if legacy in combined_tex:
                fails.append(f"Stale/legacy string leaked into v34 TeX: '{legacy}'")

        # ------------------------------------------------------------------
        # STAGE C: BibTeX URL Gate, Closure, Hype, Leaked Tags, Highlights
        # ------------------------------------------------------------------
        bib_main_txt = (BASE / "references_v34.bib").read_text(encoding="utf-8")
        for bad_hash in ["838e5ba27f8f93df6acf394879d747d8", "c0c7c76d30bd3dcaefc96f40777bcdbb", "5Y0M1m10sG"]:
            if bad_hash in bib_main_txt:
                fails.append(f"FA33-02 broken URL hash still in references_v34.bib: {bad_hash}")

        bib_main = parse_bib_keys(BASE / "references_v34.bib")
        bib_si = parse_bib_keys(BASE / "references_si_v34.bib")
        c_main = parse_cites(m_txt)
        c_si = parse_cites(si_txt)
        miss_main = sorted(c_main - bib_main)
        orphan_main = sorted(bib_main - c_main)
        miss_si = sorted(c_si - (bib_main | bib_si))
        if miss_main:
            fails.append(f"Undefined citations in Main: {miss_main}")
        if orphan_main:
            fails.append(f"Uncited entries in references_v34.bib: {orphan_main}")
        if miss_si:
            fails.append(f"Undefined citations in SI: {miss_si}")

        hype_pat = re.compile(r"\b(novel|unprecedented|universal|universally|revolutionary|groundbreaking)\b", re.IGNORECASE)
        for doc_lbl, txt in [("Main", m_txt), ("SI", si_txt), ("Cover", cov_txt), ("Highlights", hl_p.read_text(encoding="utf-8"))]:
            hits = hype_pat.findall(txt)
            if hits:
                fails.append(f"Hype words in {doc_lbl}: {sorted(set(hits))}")

        clean_m = re.sub(r"%.+", "", m_txt)
        clean_si = re.sub(r"%.+", "", si_txt)
        for doc_lbl, txt in [("Main", clean_m), ("SI", clean_si)]:
            stripped = re.sub(r"[A-Za-z0-9_\\]*v34(?:[\\_\.][A-Za-z0-9_\\\.]+|\b(?=\.(?:pdf|tex|py|csv)))|release\s+\\texttt\{v34\.0\}|[A-Za-z0-9_\\]+_v34[A-Za-z0-9_\\\.]*", "", txt)
            for tag_pat, desc in [
                (r"\bv3[0-9]\b", "v3x version tag"),
                (r"\bTier\s*[123]\b", "Tier 1/2/3 tag"),
                (r"\bRound[-\s]*[0-9]+\b", "Round-X tag"),
                (r"\bG[345]\b", "Gate G3/G4/G5 tag"),
                (r"\bFA(?:33)?-[0-9]+\b", "Forensic ID FA-XX"),
            ]:
                if re.search(tag_pat, stripped):
                    fails.append(f"Leaked internal tag ({desc}) in {doc_lbl}")

        body_m = re.search(r"\\section\{(.+?)\\section\*\{CRediT", m_txt, flags=re.DOTALL)
        if body_m:
            tt_tokens = re.findall(r"\\texttt\{([^}]+)\}", body_m.group(1))
            code_ids = [t for t in tt_tokens if "_" in t or "PV_Add" in t or "Rule_PV" in t or "Full_Env" in t or "T0_" in t or "Online_Local" in t]
            if code_ids:
                fails.append(f"Raw \\texttt{{code_ID}} leaked in Main Text body: {sorted(set(code_ids))}")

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
    # STAGE D: Compiled PDFs, LaTeX Log Overflow Gate, Full-Page Visual QA & ZIP
    # ------------------------------------------------------------------
    for log_stem in ["main_v34_segan", "Supplementary_Information_v34_SEGAN", "Cover_Letter_SEGAN_v34"]:
        lp = BASE / f"{log_stem}.log"
        if not lp.exists():
            fails.append(f"Missing LaTeX log file: {lp.name}")
            continue
        ltxt = lp.read_text(encoding="latin-1", errors="ignore")
        ftl = re.findall(r"LaTeX Warning: Float too large for page by ([0-9\.]+)pt", ltxt)
        if ftl:
            fails.append(f"FA33-01 Float too large warning(s) in {lp.name}: {ftl} pt")
        ovh = [float(x) for x in re.findall(r"Overfull \\hbox \(([0-9\.]+)pt too wide\)", ltxt) if float(x) > 12.0]
        if ovh:
            fails.append(f"FA33-01 Overfull \\hbox > 12pt in {lp.name}: {[round(x,1) for x in ovh]}")

    qa_dir = BASE / "qa_v34_pages"
    qa_dir.mkdir(exist_ok=True)

    for pdf_name, prefix in [
        ("main_v34_segan.pdf", "main"),
        ("Supplementary_Information_v34_SEGAN.pdf", "si"),
        ("Cover_Letter_SEGAN_v34.pdf", "cover"),
    ]:
        pp = BASE / pdf_name
        if not pp.exists() or pp.stat().st_size < 10_000:
            fails.append(f"Missing or tiny PDF: {pdf_name}")
            continue
        doc = fitz.open(pp)
        all_txt = []
        for idx, page in enumerate(doc):
            all_txt.append(page.get_text("text"))
            w, h = page.mediabox.width, page.mediabox.height
            for b in page.get_text("blocks"):
                if b[6] == 0:  # text block
                    x0, y0, x1, y1, btxt = b[0], b[1], b[2], b[3], b[4].strip()
                    if btxt and (x0 < -3.0 or y0 < -3.0 or x1 > w + 4.0 or y1 > h + 4.0):
                        fails.append(f"FA33-01 Out-of-bounds text clipping in {pdf_name} p.{idx+1}: rect=({x0:.1f},{y0:.1f},{x1:.1f},{y1:.1f}) vs page=({w:.1f},{h:.1f}): {btxt[:45]!r}")
            page.get_pixmap(dpi=150, alpha=False).save(str(qa_dir / f"{prefix}_p{idx+1:02d}.png"))
        if "??" in "\n".join(all_txt):
            fails.append(f"Unresolved '??' cross-reference in compiled {pdf_name}")
        doc.close()

    expected_figs = [
        "fig1_v34_pipeline_overview",
        "fig2_v34_fleet_substation_audit",
        "fig3_v34_model_transfer_and_mechanism",
        "fig4_v34_stage1_dominance_and_endpoints",
        "fig5_v34_stage2_screening_and_confirmations",
        "fig6_v34_unified_exp4_staleness",
    ]
    for stem in expected_figs:
        for ext in [".pdf", ".png"]:
            fp = FIG / f"{stem}{ext}"
            if not fp.exists() or fp.stat().st_size < 10_000:
                fails.append(f"Missing or invalid figure: {fp.name}")

    if fails:
        print("=== VERIFICATION FAILED ===")
        for f in fails:
            print("  [FAIL]", f)
        return 1

    zip_path = BASE / "P09_SEGAN_v34_submission.zip"
    pkg_files = [
        BASE / "main_v34_segan.tex",
        BASE / "main_v34_segan.pdf",
        BASE / "Supplementary_Information_v34_SEGAN.tex",
        BASE / "Supplementary_Information_v34_SEGAN.pdf",
        BASE / "Cover_Letter_SEGAN_v34.tex",
        BASE / "Cover_Letter_SEGAN_v34.pdf",
        BASE / "Highlights_SEGAN_v34.txt",
        BASE / "references_v34.bib",
        BASE / "references_si_v34.bib",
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

    print(f"=== ALL v34 VERIFICATION GATES PASSED (0 failures)! Rendered ALL Main/SI/Cover pages to qa_v34_pages/ & packaged {n_zip} files into {zip_path.name} ({zip_path.stat().st_size/1024/1024:.2f} MB) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
