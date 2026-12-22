#!/usr/bin/env python3
"""
P09 v39 Final Submission Freeze — Exhaustive Verification, 46-CSV MD5 Audit
(38 v34 + 4 v36 + 4 v39), Codex Turn 5 & Turn 6 Closure Gate (New Title, Positive
Decision-Oriented Framing, 6-Stage DSO Matrix, Superiority vs Equivalence Distinction,
Holm-Supported vs Exploratory Distinction, Exp C/D/E Tables S24-S26), Hard Abstract <=250
Word Gate, Zero S13 Orphan Gate, Full-Page Visual/Clipping Gate & Packaging (`P09_SEGAN_v39_submission.zip`).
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
V39_RES = BASE / "results_v39"
TBL = BASE / "generated_tables_v39"
FIG = BASE / "figures_v39"

EXPECTED_TITLE = (
    "Decision-Oriented Meter Placement and Reverse-Flow Screening "
    "in High-Photovoltaic Low-Voltage Networks Under Fixed Budgets"
)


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
    abs_clean = re.sub(r"-\s*\n\s*", "", m.group(1))
    abs_clean = re.sub(r"\s+", " ", abs_clean).strip()
    return len(abs_clean.split()), abs_clean


def main() -> int:
    fails: list[str] = []

    # ------------------------------------------------------------------
    # STAGE A: MD5 Manifests (38 v34 + 4 v36 + 4 v39 = 46 CSVs) & Parity Checks
    # ------------------------------------------------------------------
    for res_dir, man_name, exp_cnt in [
        (V34_RES, "v34_manifest_md5.csv", 38),
        (V36_RES, "v36_manifest_md5.csv", 4),
        (V39_RES, "v39_manifest_md5.csv", 4),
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

    # Verify Exp D & Exp E zero nighttime FP and key structural assertions
    df_d = pd.read_csv(V39_RES / "v39_expD_pure_local_ols_control.csv")
    df_e = pd.read_csv(V39_RES / "v39_expE_timescale_sensitivity.csv")
    if int(df_d["night_fp_hrs"].sum()) != 0:
        fails.append(f"Non-zero night FP in Exp D: {int(df_d['night_fp_hrs'].sum())}")
    if int(df_e["night_fp_hrs"].sum()) != 0 or int(df_e["night_event_hrs"].sum()) != 0:
        fails.append("Non-zero night events/FPs in Exp E")

    # ------------------------------------------------------------------
    # STAGE B: Title, Two-Author Consistency, v39 Content & Zero Legacy Leaks
    # ------------------------------------------------------------------
    main_tex_p = BASE / "main_v39_segan.tex"
    si_tex_p = BASE / "Supplementary_Information_v39_SEGAN.tex"
    cov_tex_p = BASE / "Cover_Letter_SEGAN_v39.tex"
    hl_p = BASE / "Highlights_SEGAN_v39.txt"

    for p in [main_tex_p, si_tex_p, cov_tex_p, hl_p]:
        if not p.exists():
            fails.append(f"Missing v39 deliverable: {p.name}")

    if main_tex_p.exists() and si_tex_p.exists() and cov_tex_p.exists():
        m_txt = main_tex_p.read_text(encoding="utf-8")
        si_txt = si_tex_p.read_text(encoding="utf-8")
        cov_txt = cov_tex_p.read_text(encoding="utf-8")
        combined_tex = m_txt + "\n" + si_txt + "\n" + cov_txt

        for doc_lbl, txt in [("Main", m_txt), ("SI", si_txt), ("Cover", cov_txt)]:
            if EXPECTED_TITLE not in txt:
                fails.append(f"Missing upgraded v39 title in {doc_lbl}")
            for req in [
                "Yongqing Tang",
                "School of Physics, Mechanics and Electronics, Longyan University",
                "Longyan",
                "Fujian",
                "People's Republic of China",
            ]:
                if req not in txt:
                    fails.append(f"Missing required co-author field '{req}' in {doc_lbl}")

        for req_main in [
            "Google Gemini and OpenAI Codex",
            r"release \texttt{v39.0}",
            "where model complexity pays off",
            "statistically inconclusive",
            "Table~S24",
            "Table~S25",
            "Table~S26",
            "1.\\ Pre-placement",
            "6.\\ Long-term registry maintenance",
            "Holm-supported",
        ]:
            if req_main not in m_txt:
                fails.append(f"Missing required v39 update in Main TeX: '{req_main}'")

        for req_si in [
            r"Release \texttt{v39.0}",
            "table_s24_v39_failure_boundary.tex",
            "table_s25_v39_pure_local_ols.tex",
            "table_s26_v39_timescale_sens.tex",
            "two separate multiplicity families",
        ]:
            if req_si not in si_txt:
                fails.append(f"Missing required v39 update in SI TeX: '{req_si}'")

        for stale_sing in [
            "The author declares",
            "the author used",
            "the author reviewed",
            "The author thanks",
            "I declare no competing",
        ]:
            if stale_sing in combined_tex:
                fails.append(f"Singular author phrasing leaked: '{stale_sing}'")

        for tf in sorted(TBL.glob("*.tex")):
            if tf.stem not in combined_tex:
                fails.append(f"Orphaned generated table not \\input-wired: {tf.name}")

        for forbidden in [
            "generated_tables_v34", "generated_tables_v35", "generated_tables_v36",
            "generated_tables_v37", "generated_tables_v38",
            "figures_v34", "figures_v35", "figures_v36", "figures_v37", "figures_v38",
            "references_v37", "references_si_v37", "references_v38", "references_si_v38",
            "Supplementary_Information_v38_SEGAN",
            r"Supplementary\_Information\_v38\_SEGAN",
            r"verify\_all\_v38.py",
            r"release \texttt{v38.0}",
            r"Release \texttt{v38.0}",
            "Quantifying Reverse-Flow Frequency, Feeder-Head Export, and False-Alarm Trade-Offs",
            "minimum 15-minute active power",
            "15-min $|P_{\\min}|$",
            r"drives a \vExpFourPvaUpdDelta",
            "zero placement advantage",
            "consistently lowers",
        ]:
            if forbidden in combined_tex:
                fails.append(f"Forbidden/stale string leaked into v39 TeX: '{forbidden}'")

        # ------------------------------------------------------------------
        # STAGE C: BibTeX Closure, Hype Gate & Highlights Gate
        # ------------------------------------------------------------------
        bib_main = parse_bib_keys(BASE / "references_v39.bib")
        bib_si = parse_bib_keys(BASE / "references_si_v39.bib")
        c_main = parse_cites(m_txt)
        c_si = parse_cites(si_txt)
        if c_main - bib_main:
            fails.append(f"Undefined citations in Main: {sorted(c_main - bib_main)}")
        if bib_main - c_main:
            fails.append(f"Uncited entries in references_v39.bib: {sorted(bib_main - c_main)}")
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
            if "drive" in ln.lower() or "beats capacity" in ln.lower():
                fails.append(f"Highlights bullet {i} retains overstrong phrasing: {ln}")
            for bad_acr in [r"\bLSO\b", r"\bQA\b", r"\bT0\b", r"\bpp\b", r"\bACI\b", r"\bHU\b", r"\bPV\b"]:
                if re.search(bad_acr, ln):
                    fails.append(f"Undefined acronym {bad_acr} in Highlights bullet {i}: {ln}")

    # ------------------------------------------------------------------
    # STAGE D: Compiled PDFs, Hard Abstract <=250 Word Gate, Zero S13 Orphan & Visual QA
    # ------------------------------------------------------------------
    for log_stem in ["main_v39_segan", "Supplementary_Information_v39_SEGAN", "Cover_Letter_SEGAN_v39"]:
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

    abs_words, abs_txt = count_pdf_abstract_words(BASE / "main_v39_segan.pdf")
    if abs_words <= 0 or abs_words > 250:
        fails.append(f"Rendered PDF Abstract word count out of SEGAN <=250 limit: {abs_words} words")

    qa_dir = BASE / "qa_v39_pages"
    qa_dir.mkdir(exist_ok=True)
    page_counts = {}
    key_pages = {}

    for pdf_name, prefix in [
        ("main_v39_segan.pdf", "main"),
        ("Supplementary_Information_v39_SEGAN.pdf", "si"),
        ("Cover_Letter_SEGAN_v39.pdf", "cover"),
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
            if prefix == "main" and "Stage-dependent DSO decision matrix" in ptxt:
                key_pages["main_tab6"] = idx + 1
            if prefix == "si":
                if "Supplementary Table S13" in ptxt and "s13_head" not in key_pages:
                    key_pages["s13_head"] = idx + 1
                if "v34_paired_bootstrap_cis_33row.csv." in ptxt:
                    key_pages["s13_note_end"] = idx + 1
                if "Supplementary Table S24" in ptxt:
                    key_pages["s24"] = idx + 1
                if "Supplementary Table S25" in ptxt:
                    key_pages["s25"] = idx + 1
                if "Supplementary Table S26" in ptxt:
                    key_pages["s26"] = idx + 1
            w, h = page.mediabox.width, page.mediabox.height
            for b in page.get_text("blocks"):
                if b[6] == 0:
                    x0, y0, x1, y1, btxt = b[0], b[1], b[2], b[3], b[4].strip()
                    if btxt and (x0 < -3.0 or y0 < -3.0 or x1 > w + 4.0 or y1 > h + 4.0):
                        fails.append(
                            f"Out-of-bounds text clipping in {pdf_name} p.{idx+1}: "
                            f"rect=({x0:.1f},{y0:.1f},{x1:.1f},{y1:.1f}) vs page=({w:.1f},{h:.1f}): {btxt[:45]!r}"
                        )
            dpi = 200 if (prefix in ("main", "cover") or idx < 3 or idx >= len(doc) - 5) else 150
            page.get_pixmap(dpi=dpi, alpha=False).save(str(qa_dir / f"{prefix}_p{idx+1:02d}.png"))
        joined = "\n".join(all_txt)
        if "??" in joined:
            fails.append(f"Unresolved '??' cross-reference in compiled {pdf_name}")
        if "+ +0.153" in joined:
            fails.append(f"Double plus '+ +0.153' rendered in {pdf_name}")
        doc.close()

    if key_pages.get("s13_head") != key_pages.get("s13_note_end"):
        fails.append(f"SI Table S13 footnote spilled onto another page: {key_pages}")
    for tk in ["s24", "s25", "s26"]:
        if tk not in key_pages:
            fails.append(f"Missing compiled SI table {tk.upper()} in PDF")

    expected_figs = [
        "fig1_v39_pipeline_overview",
        "fig2_v39_fleet_substation_audit",
        "fig3_v39_model_transfer_and_mechanism",
        "fig4_v39_stage1_dominance_and_endpoints",
        "fig5_v39_stage2_screening_and_confirmations",
        "fig6_v39_unified_exp4_staleness",
    ]
    for stem in expected_figs:
        for ext in [".pdf", ".png"]:
            fp = FIG / f"{stem}{ext}"
            if not fp.exists() or fp.stat().st_size < 10_000:
                fails.append(f"Missing or invalid figure: {fp.name}")

    if fails:
        print("=== v39 VERIFICATION FAILED ===")
        print(f"  (Rendered Abstract words: {abs_words})")
        for f in fails:
            print("  [FAIL]", f)
        return 1

    zip_path = BASE / "P09_SEGAN_v39_submission.zip"
    pkg_files = [
        BASE / "main_v39_segan.tex",
        BASE / "main_v39_segan.pdf",
        BASE / "Supplementary_Information_v39_SEGAN.tex",
        BASE / "Supplementary_Information_v39_SEGAN.pdf",
        BASE / "Cover_Letter_SEGAN_v39.tex",
        BASE / "Cover_Letter_SEGAN_v39.pdf",
        BASE / "Highlights_SEGAN_v39.txt",
        BASE / "references_v39.bib",
        BASE / "references_si_v39.bib",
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

    print("=== v39 VERIFICATION PASSED (0 FAILURES) ===")
    print(f"  Rendered Abstract word count: {abs_words} words (SEGAN limit <= 250)")
    print(f"  CSVs verified: 38 (results_v34) + 4 (results_v36) + 4 (results_v39) = 46 MD5-checked")
    print(f"  Pages: Main={page_counts['main']}p, SI={page_counts['si']}p, Cover={page_counts['cover']}p")
    print(f"  Key pages: {key_pages}")
    print(f"  Package: {zip_path.name} ({n_zip} files, {zip_path.stat().st_size / (1024*1024):.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
