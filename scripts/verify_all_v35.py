#!/usr/bin/env python3
"""
P09 v35 — Exhaustive Verification, Two-Author & Option-5 Fig. 1 Parity Gate,
Full-Page PDF Visual/Clipping Gate & SEGAN Submission Packaging (`P09_SEGAN_v35_submission.zip`).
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
TBL = BASE / "generated_tables_v35"
FIG = BASE / "figures_v35"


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
    # STAGE A: MD5 Manifest & Hard Scientific Assertions on Canonical CSVs
    # ------------------------------------------------------------------
    man_p = V34_RES / "v34_manifest_md5.csv"
    if not man_p.exists():
        fails.append("Missing results_v34/v34_manifest_md5.csv")
    else:
        man = pd.read_csv(man_p)
        if len(man) != 38:
            fails.append(f"Expected 38 CSVs in manifest, got {len(man)}")
        for _, r in man.iterrows():
            fp = V34_RES / r["filename"]
            if not fp.exists():
                fails.append(f"Missing CSV in manifest: {fp.name}")
            elif fp.stat().st_size != int(r["bytes"]) or md5_file(fp) != r["md5"]:
                fails.append(f"MD5/byte mismatch for {fp.name}")

    # Option 5 Fig. 1 exact byte parity check
    opt5_pdf = BASE / "fig1_candidates_v34" / "fig1_opt5_natcomm_paradigm_funnel.pdf"
    fig1_pdf = FIG / "fig1_v35_pipeline_overview.pdf"
    if not fig1_pdf.exists() or fig1_pdf.stat().st_size < 30_000:
        fails.append("Missing or invalid figures_v35/fig1_v35_pipeline_overview.pdf!")
    elif opt5_pdf.exists() and md5_file(opt5_pdf) != md5_file(fig1_pdf):
        fails.append("figures_v35/fig1_v35_pipeline_overview.pdf does NOT match Option 5 PDF!")

    # ------------------------------------------------------------------
    # STAGE B: Two-Author Consistency, Pluralized Declarations & Table Wiring
    # ------------------------------------------------------------------
    main_tex_p = BASE / "main_v35_segan.tex"
    si_tex_p = BASE / "Supplementary_Information_v35_SEGAN.tex"
    cov_tex_p = BASE / "Cover_Letter_SEGAN_v35.tex"
    hl_p = BASE / "Highlights_SEGAN_v35.txt"

    for p in [main_tex_p, si_tex_p, cov_tex_p, hl_p]:
        if not p.exists():
            fails.append(f"Missing v35 deliverable: {p.name}")

    if main_tex_p.exists() and si_tex_p.exists() and cov_tex_p.exists():
        m_txt = main_tex_p.read_text(encoding="utf-8")
        si_txt = si_tex_p.read_text(encoding="utf-8")
        cov_txt = cov_tex_p.read_text(encoding="utf-8")
        combined_tex = m_txt + "\n" + si_txt + "\n" + cov_txt

        # Verify 2nd author Yongqing Tang & Longyan University across Main, SI, Cover Letter
        for doc_lbl, txt in [("Main", m_txt), ("SI", si_txt), ("Cover", cov_txt)]:
            for req in ["Yongqing Tang", "School of Physics, Mechanics and Electronics, Longyan University", "Longyan", "Fujian", "People's Republic of China"]:
                if req not in txt:
                    fails.append(f"Missing required co-author field '{req}' in {doc_lbl}")

        # Verify zero singular single-author leftovers in Main or Cover Letter
        for stale_sing in [
            "The author declares",
            "the author used",
            "the author reviewed",
            "The author thanks",
            "I declare no competing",
        ]:
            if stale_sing in combined_tex:
                fails.append(f"Singular author phrasing leaked: '{stale_sing}'")

        # Verify Table 6 is cited in Main prose
        if r"\ref{tab:decision_guide}" not in m_txt:
            fails.append("Table 6 (tab:decision_guide) lacks \\ref callout in Main prose")

        # Verify all generated_tables_v35/*.tex are wired and zero generated_tables_v34 / figures_v34 remain
        for tf in sorted(TBL.glob("*.tex")):
            if tf.stem not in combined_tex:
                fails.append(f"Orphaned generated table not \\input-wired: {tf.name}")
        for legacy in [
            "generated_tables_v33", "generated_tables_v34",
            "figures_v33", "figures_v34",
            "references_v34", "references_si_v34",
            "Supplementary_Information_v34_SEGAN",
            r"Supplementary\_Information\_v34\_SEGAN",
            r"verify\_all\_v34.py",
            r"release \texttt{v34.0}",
            "580\\,kW", "580 kW", "3.31 million", "3.31M", "Table~S19C--D",
            "+ \\vSZeroBetaFour",
        ]:
            if legacy in combined_tex:
                fails.append(f"Stale/legacy string leaked into v35 TeX: '{legacy}'")

        # ------------------------------------------------------------------
        # STAGE C: BibTeX Closure, Hype Gate & Highlights Gate
        # ------------------------------------------------------------------
        bib_main = parse_bib_keys(BASE / "references_v35.bib")
        bib_si = parse_bib_keys(BASE / "references_si_v35.bib")
        c_main = parse_cites(m_txt)
        c_si = parse_cites(si_txt)
        if c_main - bib_main:
            fails.append(f"Undefined citations in Main: {sorted(c_main - bib_main)}")
        if bib_main - c_main:
            fails.append(f"Uncited entries in references_v35.bib: {sorted(bib_main - c_main)}")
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
            for bad_acr in [r"\bLSO\b", r"\bQA\b", r"\bT0\b", r"\bpp\b", r"\bACI\b", r"\bHU\b"]:
                if re.search(bad_acr, ln):
                    fails.append(f"Undefined acronym {bad_acr} in Highlights bullet {i}: {ln}")

    # ------------------------------------------------------------------
    # STAGE D: Compiled PDFs, LaTeX Log Overflow Gate, Full-Page Visual QA & ZIP
    # ------------------------------------------------------------------
    for log_stem in ["main_v35_segan", "Supplementary_Information_v35_SEGAN", "Cover_Letter_SEGAN_v35"]:
        lp = BASE / f"{log_stem}.log"
        if not lp.exists():
            continue
        ltxt = lp.read_text(encoding="latin-1", errors="ignore")
        ftl = re.findall(r"LaTeX Warning: Float too large for page by ([0-9\.]+)pt", ltxt)
        if ftl:
            fails.append(f"Float too large warning(s) in {lp.name}: {ftl} pt")
        ovh = [float(x) for x in re.findall(r"Overfull \\hbox \(([0-9\.]+)pt too wide\)", ltxt) if float(x) > 12.0]
        if ovh:
            fails.append(f"Overfull \\hbox > 12pt in {lp.name}: {[round(x,1) for x in ovh]}")

    qa_dir = BASE / "qa_v35_pages"
    qa_dir.mkdir(exist_ok=True)

    for pdf_name, prefix in [
        ("main_v35_segan.pdf", "main"),
        ("Supplementary_Information_v35_SEGAN.pdf", "si"),
        ("Cover_Letter_SEGAN_v35.pdf", "cover"),
    ]:
        pp = BASE / pdf_name
        if not pp.exists() or pp.stat().st_size < 10_000:
            fails.append(f"Missing or tiny PDF: {pdf_name}")
            continue
        doc = fitz.open(pp)
        all_txt = []
        for idx, page in enumerate(doc):
            ptxt = page.get_text("text")
            all_txt.append(ptxt)
            w, h = page.mediabox.width, page.mediabox.height
            for b in page.get_text("blocks"):
                if b[6] == 0:
                    x0, y0, x1, y1, btxt = b[0], b[1], b[2], b[3], b[4].strip()
                    if btxt and (x0 < -3.0 or y0 < -3.0 or x1 > w + 4.0 or y1 > h + 4.0):
                        fails.append(f"Out-of-bounds text clipping in {pdf_name} p.{idx+1}: rect=({x0:.1f},{y0:.1f},{x1:.1f},{y1:.1f}) vs page=({w:.1f},{h:.1f}): {btxt[:45]!r}")
            dpi = 220 if prefix in ("main", "cover") or idx < 3 else 150
            page.get_pixmap(dpi=dpi, alpha=False).save(str(qa_dir / f"{prefix}_p{idx+1:02d}.png"))
        joined = "\n".join(all_txt)
        if "??" in joined:
            fails.append(f"Unresolved '??' cross-reference in compiled {pdf_name}")
        if "+ +0.153" in joined:
            fails.append(f"Double plus '+ +0.153' still rendered in {pdf_name}")
        doc.close()

    expected_figs = [
        "fig1_v35_pipeline_overview",
        "fig2_v35_fleet_substation_audit",
        "fig3_v35_model_transfer_and_mechanism",
        "fig4_v35_stage1_dominance_and_endpoints",
        "fig5_v35_stage2_screening_and_confirmations",
        "fig6_v35_unified_exp4_staleness",
    ]
    for stem in expected_figs:
        for ext in [".pdf", ".png"]:
            fp = FIG / f"{stem}{ext}"
            if not fp.exists() or fp.stat().st_size < 10_000:
                fails.append(f"Missing or invalid figure: {fp.name}")

    if fails:
        print("=== v35 VERIFICATION FAILED ===")
        for f in fails:
            print("  [FAIL]", f)
        return 1

    zip_path = BASE / "P09_SEGAN_v35_submission.zip"
    pkg_files = [
        BASE / "main_v35_segan.tex",
        BASE / "main_v35_segan.pdf",
        BASE / "Supplementary_Information_v35_SEGAN.tex",
        BASE / "Supplementary_Information_v35_SEGAN.pdf",
        BASE / "Cover_Letter_SEGAN_v35.tex",
        BASE / "Cover_Letter_SEGAN_v35.pdf",
        BASE / "Highlights_SEGAN_v35.txt",
        BASE / "references_v35.bib",
        BASE / "references_si_v35.bib",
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

    print(f"=== ALL v35 VERIFICATION GATES PASSED (0 failures)! Rendered ALL Main/SI/Cover pages to qa_v35_pages/ & packaged {n_zip} files into {zip_path.name} ({zip_path.stat().st_size/1024/1024:.2f} MB) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
