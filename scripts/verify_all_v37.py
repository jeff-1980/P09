#!/usr/bin/env python3
"""
P09 v37 Submission Freeze — Exhaustive Verification, Hard Abstract <=250 Word Gate,
Exp A/B Numerical Assertions, Two-Author Parity Gate, Full-Page PDF Visual/Clipping Gate
& SEGAN Submission Packaging (`P09_SEGAN_v37_submission.zip`).
"""
from __future__ import annotations

import hashlib
import re
import zipfile
from pathlib import Path

import pandas as pd
import pymupdf as fitz

BASE = Path(__file__).resolve().parent.parent
V34_RES = BASE / "results_v34"
V36_RES = BASE / "results_v36"
TBL = BASE / "generated_tables_v37"
FIG = BASE / "figures_v37"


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


def count_pdf_abstract_words(pdf_path: Path) -> tuple[int, str]:
    doc = fitz.open(pdf_path)
    p1 = doc[0].get_text("text")
    p2 = doc[1].get_text("text") if len(doc) > 1 else ""
    doc.close()
    txt = p1 + "\n" + p2
    m = re.search(r"Abstract\s*(.*?)\s*Keywords:", txt, flags=re.S)
    if not m:
        return -1, ""
    abs_txt = m.group(1)
    # Rejoin line-break hyphenations (e.g. "dis-\ntribution" -> "distribution")
    abs_clean = re.sub(r"-\s*\n\s*", "", abs_txt)
    abs_clean = re.sub(r"\s+", " ", abs_clean).strip()
    words = abs_clean.split()
    return len(words), abs_clean


def main() -> int:
    fails: list[str] = []

    # ------------------------------------------------------------------
    # STAGE A: MD5 Manifests (38 v34 CSVs + 4 v36 CSVs = 42 total) & Exp A/B Assertions
    # ------------------------------------------------------------------
    for res_dir, man_name, exp_cnt in [
        (V34_RES, "v34_manifest_md5.csv", 38),
        (V36_RES, "v36_manifest_md5.csv", 4),
    ]:
        man_p = res_dir / man_name
        if not man_p.exists():
            fails.append(f"Missing {res_dir.name}/{man_name}")
            continue
        man = pd.read_csv(man_p)
        if len(man) != exp_cnt:
            fails.append(f"Expected {exp_cnt} CSVs in {man_name}, got {len(man)}")
        for _, r in man.iterrows():
            fp = res_dir / r["filename"]
            if not fp.exists():
                fails.append(f"Missing CSV in manifest: {res_dir.name}/{fp.name}")
            elif fp.stat().st_size != int(r["bytes"]) or md5_file(fp) != r["md5"]:
                fails.append(f"MD5/byte mismatch for {res_dir.name}/{fp.name}")

    expA_inv = pd.read_csv(V36_RES / "v36_expA_regularization_invariance.csv")
    expB_g = pd.read_csv(V36_RES / "v36_expB_aci_vs_rq_dense_frontier.csv")
    expB_m = pd.read_csv(V36_RES / "v36_expB_aci_vs_rq_matched_summary.csv")

    if int(expB_g["night_fp_hrs"].sum()) != 0:
        fails.append(f"Non-zero nighttime FP hours in Exp B dense frontier: {int(expB_g['night_fp_hrs'].sum())}")
    for mdl in ["Plain_LR_3F_plus_PVxGHI", "Additive_LR_24F_plus_PVxGHI"]:
        sub = expA_inv[expA_inv["model"] == mdl]["dual_lso_pmin_rmse_kw"]
        if float(sub.max() - sub.min()) >= 0.0001:
            fails.append(f"Ridge/OLS/Std invariance exceeded 0.0001 kW on {mdl}: {float(sub.max() - sub.min()):.6f}")

    # Verify exact 67-row Table S8B counts against CSV
    s8b_all = expB_m[
        ((expB_m["match_axis"] == "Matched_24h_FPR_pct") & (expB_m["target_val"].isin([0.60, 1.00, 1.50])))
        | ((expB_m["match_axis"] == "Matched_Tot_FA_Days") & (expB_m["target_val"].isin([200.0, 250.0, 300.0])))
    ]
    s8b_rep = s8b_all.dropna(subset=["aci_cap_pct", "rq_cap_pct"])
    if len(s8b_all) != 72 or len(s8b_rep) != 67:
        fails.append(f"Unexpected Table S8B cell count: {len(s8b_rep)}/{len(s8b_all)} (expected 67/72)")
    if int((s8b_rep["rq_cap_pct"] > s8b_rep["aci_cap_pct"]).sum()) != 67:
        fails.append("Table S8B RQ higher capture count != 67/67")
    if int((s8b_rep["aci_feeder_fpr_sd_pct"] < s8b_rep["rq_feeder_fpr_sd_pct"]).sum()) != 66:
        fails.append("Table S8B ACI lower FPR SD count != 66/67")
    if int((s8b_rep["aci_feeder_fpr_max_pct"] < s8b_rep["rq_feeder_fpr_max_pct"]).sum()) != 64:
        fails.append("Table S8B ACI lower Max FPR count != 64/67")

    # ------------------------------------------------------------------
    # STAGE B: Two-Author Consistency, v37 Closure & Zero Legacy Leaks
    # ------------------------------------------------------------------
    main_tex_p = BASE / "main_v37_segan.tex"
    si_tex_p = BASE / "Supplementary_Information_v37_SEGAN.tex"
    cov_tex_p = BASE / "Cover_Letter_SEGAN_v37.tex"
    hl_p = BASE / "Highlights_SEGAN_v37.txt"

    for p in [main_tex_p, si_tex_p, cov_tex_p, hl_p]:
        if not p.exists():
            fails.append(f"Missing v37 deliverable: {p.name}")

    if main_tex_p.exists() and si_tex_p.exists() and cov_tex_p.exists():
        m_txt = main_tex_p.read_text(encoding="utf-8")
        si_txt = si_tex_p.read_text(encoding="utf-8")
        cov_txt = cov_tex_p.read_text(encoding="utf-8")
        combined_tex = m_txt + "\n" + si_txt + "\n" + cov_txt

        for doc_lbl, txt in [("Main", m_txt), ("SI", si_txt), ("Cover", cov_txt)]:
            for req in [
                "Yongqing Tang",
                "School of Physics, Mechanics and Electronics, Longyan University",
                "Longyan",
                "Fujian",
                "People's Republic of China",
            ]:
                if req not in txt:
                    fails.append(f"Missing required co-author field '{req}' in {doc_lbl}")

        for req_v37 in [
            "Google Gemini and OpenAI Codex",
            r"release \texttt{v37.0}",
            r"no statistically detectable placement advantage",
            r"$+0.29$--$4.35$",
            "66/67",
            "64/67",
            r"$0.968$--$1.005\%$",
            r"$1.169$--$1.189\%$",
            r"$1.089$--$1.103\%$",
            r"$1.546$--$1.616\%$",
        ]:
            if req_v37 not in m_txt:
                fails.append(f"Missing required v37 update in Main TeX: '{req_v37}'")

        for stale_sing in [
            "The author declares",
            "the author used",
            "the author reviewed",
            "The author thanks",
            "I declare no competing",
        ]:
            if stale_sing in combined_tex:
                fails.append(f"Singular author phrasing leaked: '{stale_sing}'")

        if r"\ref{tab:decision_guide}" not in m_txt:
            fails.append("Table 6 (tab:decision_guide) lacks \\ref callout in Main prose")

        # Verify all generated_tables_v37/*.tex are wired
        for tf in sorted(TBL.glob("*.tex")):
            if tf.stem not in combined_tex:
                fails.append(f"Orphaned generated table not \\input-wired: {tf.name}")

        # Verify zero legacy v36/v35/v34 artifact refs AND zero v36 Turn-3 bugs remain
        for forbidden in [
            "generated_tables_v34", "generated_tables_v35", "generated_tables_v36",
            "figures_v34", "figures_v35", "figures_v36",
            "references_v35", "references_si_v35", "references_v36", "references_si_v36",
            "Supplementary_Information_v35_SEGAN", "Supplementary_Information_v36_SEGAN",
            r"Supplementary\_Information\_v35\_SEGAN", r"Supplementary\_Information\_v36\_SEGAN",
            r"verify\_all\_v35.py", r"verify\_all\_v36.py",
            r"release \texttt{v35.0}", r"release \texttt{v36.0}",
            r"Release \texttt{v36.0}",
            "+ \\vSZeroBetaFour",
            "zero placement advantage",
            "extrapolation variance",
            "out-of-support linear variance",
            "consistently lowers",
            "+1.31--2.22",
            "+1.72--4.00",
            "+0.5--2.2",
            "0.15--0.55",
            "0.97--1.00\\% realized at $\\alpha_{\\text{nom}}=1.0\\%$ vs.\\ $1.55$--$1.62\\%$",
            "`24F",
        ]:
            if forbidden in combined_tex:
                fails.append(f"Forbidden/stale string leaked into v37 TeX: '{forbidden}'")

        # ------------------------------------------------------------------
        # STAGE C: BibTeX Closure, Hype Gate & Highlights Gate
        # ------------------------------------------------------------------
        bib_main = parse_bib_keys(BASE / "references_v37.bib")
        bib_si = parse_bib_keys(BASE / "references_si_v37.bib")
        c_main = parse_cites(m_txt)
        c_si = parse_cites(si_txt)
        if c_main - bib_main:
            fails.append(f"Undefined citations in Main: {sorted(c_main - bib_main)}")
        if bib_main - c_main:
            fails.append(f"Uncited entries in references_v37.bib: {sorted(bib_main - c_main)}")
        if c_si - (bib_main | bib_si):
            fails.append(f"Undefined citations in SI: {sorted(c_si - (bib_main | bib_si))}")

        hype_pat = re.compile(r"\b(novel|unprecedented|universal|universally|revolutionary|groundbreaking)\b", re.IGNORECASE)
        for doc_lbl, txt in [("Main", m_txt), ("SI", si_txt), ("Cover", cov_txt), ("Highlights", hl_p.read_text(encoding="utf-8"))]:
            hits = hype_pat.findall(txt)
            if hits:
                fails.append(f"Hype words in {doc_lbl}: {sorted(set(hits))}")

    if hl_p.exists():
        lines = [ln.rstrip("\r\n") for ln in hl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not (3 <= len(lines) <= 5):
            fails.append(f"Highlights must have 3-5 bullets, found {len(lines)}")
        for i, ln in enumerate(lines, 1):
            if not ln.isascii():
                fails.append(f"Highlights bullet {i} not pure ASCII: {ln}")
            if len(ln) > 85:
                fails.append(f"Highlights bullet {i} exceeds 85 chars ({len(ln)}): {ln}")
            for bad_acr in [r"\bLSO\b", r"\bQA\b", r"\bT0\b", r"\bpp\b", r"\bACI\b", r"\bHU\b", r"\bPV\b"]:
                if re.search(bad_acr, ln):
                    fails.append(f"Undefined acronym {bad_acr} in Highlights bullet {i}: {ln}")

    # ------------------------------------------------------------------
    # STAGE D: Compiled PDFs, Hard Abstract <=250 Word Gate, LaTeX Log Overflow & Visual QA
    # ------------------------------------------------------------------
    for log_stem in ["main_v37_segan", "Supplementary_Information_v37_SEGAN", "Cover_Letter_SEGAN_v37"]:
        lp = BASE / f"{log_stem}.log"
        if not lp.exists():
            fails.append(f"Missing log: {lp.name}")
            continue
        ltxt = lp.read_text(encoding="latin-1", errors="ignore")
        ftl = re.findall(r"LaTeX Warning: Float too large for page by ([0-9\.]+)pt", ltxt)
        if ftl:
            fails.append(f"Float too large warning(s) in {lp.name}: {ftl} pt")
        ovh = [float(x) for x in re.findall(r"Overfull \\hbox \(([0-9\.]+)pt too wide\)", ltxt) if float(x) > 12.0]
        if ovh:
            fails.append(f"Overfull \\hbox > 12pt in {lp.name}: {[round(x, 1) for x in ovh]}")

    abs_words, _ = count_pdf_abstract_words(BASE / "main_v37_segan.pdf")
    if abs_words <= 0 or abs_words > 250:
        fails.append(f"Rendered PDF Abstract word count out of SEGAN <=250 limit: {abs_words} words")

    qa_dir = BASE / "qa_v37_pages"
    qa_dir.mkdir(exist_ok=True)
    page_counts = {}
    key_pages = {}

    for pdf_name, prefix in [
        ("main_v37_segan.pdf", "main"),
        ("Supplementary_Information_v37_SEGAN.pdf", "si"),
        ("Cover_Letter_SEGAN_v37.pdf", "cover"),
    ]:
        pp = BASE / pdf_name
        if not pp.exists() or pp.stat().st_size < 10_000:
            fails.append(f"Missing or tiny PDF: {pdf_name}")
            continue
        doc = fitz.open(pp)
        page_counts[prefix] = len(doc)
        all_txt = []
        for idx, page in enumerate(doc):
            ptxt = page.get_text("text")
            all_txt.append(ptxt)
            if prefix == "main":
                if "Fig. 1." in ptxt:
                    key_pages["fig1"] = idx + 1
                if "Fig. 3." in ptxt:
                    key_pages["fig3"] = idx + 1
                if "Table 6." in ptxt:
                    key_pages["tab6"] = idx + 1
            elif prefix == "si":
                if "Table S8B" in ptxt and "s8b_first" not in key_pages:
                    key_pages["s8b_first"] = idx + 1
                if "67 have overlapping empirical frontier support" in ptxt:
                    key_pages["s8b_note"] = idx + 1
            w, h = page.mediabox.width, page.mediabox.height
            for b in page.get_text("blocks"):
                if b[6] == 0:
                    x0, y0, x1, y1, btxt = b[0], b[1], b[2], b[3], b[4].strip()
                    if btxt and (x0 < -3.0 or y0 < -3.0 or x1 > w + 4.0 or y1 > h + 4.0):
                        fails.append(
                            f"Out-of-bounds text clipping in {pdf_name} p.{idx+1}: "
                            f"rect=({x0:.1f},{y0:.1f},{x1:.1f},{y1:.1f}) vs page=({w:.1f},{h:.1f}): {btxt[:45]!r}"
                        )
            dpi = 200 if prefix in ("main", "cover") or idx < 3 else 150
            page.get_pixmap(dpi=dpi, alpha=False).save(str(qa_dir / f"{prefix}_p{idx+1:02d}.png"))
        joined = "\n".join(all_txt)
        if "??" in joined:
            fails.append(f"Unresolved '??' cross-reference in compiled {pdf_name}")
        if "+ +0.153" in joined:
            fails.append(f"Double plus '+ +0.153' rendered in {pdf_name}")
        doc.close()

    expected_figs = [
        "fig1_v37_pipeline_overview",
        "fig2_v37_fleet_substation_audit",
        "fig3_v37_model_transfer_and_mechanism",
        "fig4_v37_stage1_dominance_and_endpoints",
        "fig5_v37_stage2_screening_and_confirmations",
        "fig6_v37_unified_exp4_staleness",
    ]
    for stem in expected_figs:
        for ext in [".pdf", ".png"]:
            fp = FIG / f"{stem}{ext}"
            if not fp.exists() or fp.stat().st_size < 10_000:
                fails.append(f"Missing or invalid figure: {fp.name}")

    if fails:
        print("=== v37 VERIFICATION FAILED ===")
        for f in fails:
            print("  [FAIL]", f)
        return 1

    zip_path = BASE / "P09_SEGAN_v37_submission.zip"
    pkg_files = [
        BASE / "main_v37_segan.tex",
        BASE / "main_v37_segan.pdf",
        BASE / "Supplementary_Information_v37_SEGAN.tex",
        BASE / "Supplementary_Information_v37_SEGAN.pdf",
        BASE / "Cover_Letter_SEGAN_v37.tex",
        BASE / "Cover_Letter_SEGAN_v37.pdf",
        BASE / "Highlights_SEGAN_v37.txt",
        BASE / "references_v37.bib",
        BASE / "references_si_v37.bib",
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

    print("=== v37 VERIFICATION PASSED (0 FAILURES) ===")
    print(f"  Rendered Abstract word count: {abs_words} words (SEGAN limit <= 250)")
    print(f"  CSVs verified: 38 (results_v34) + 4 (results_v36) = 42 MD5-checked")
    print(f"  Pages: Main={page_counts['main']}p, SI={page_counts['si']}p, Cover={page_counts['cover']}p")
    print(f"  Key QA pages: {key_pages}")
    print(f"  Package: {zip_path.name} ({n_zip} files, {zip_path.stat().st_size / (1024*1024):.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
