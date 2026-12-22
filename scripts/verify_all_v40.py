#!/usr/bin/env python3
r"""
P09 v40 Final Submission Freeze — Clean-Clone Compatible Verifier & Packager (`P09_SEGAN_v40_submission.zip`).

Modes (closing AUD-08):
  - Default (`python scripts/verify_all_v40.py`): Verifies all 47 MD5-checked CSVs
    (38 results_v34 + 4 results_v36 + 4 results_v39 + 1 results_v40), all AUD-01..AUD-12
    scientific-scope gates, BibTeX closure, Highlights <=85 ASCII chars, Abstract <=250 words,
    compiled PDF clipping/cross-refs, and Table S13 single-page integrity. If LaTeX `.log` files
    are absent (e.g. in a clean git-tag checkout), logs are skipped with an explicit notice
    unless `--require-logs` is supplied.
  - `--require-logs`: Enforces 0 "Float too large" and 0 "Overfull \hbox > 12pt" across all 3 logs.
  - `--no-zip` / `--no-render`: Skip ZIP creation or PNG page rendering for lightweight CI checks.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import zipfile
from pathlib import Path

import pandas as pd
import pymupdf as fitz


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
    ap = argparse.ArgumentParser(description="Verify P09 v40 SEGAN submission suite.")
    ap.add_argument("--base-dir", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--require-logs", action="store_true", help="Fail if LaTeX .log files are missing (use after local compile).")
    ap.add_argument("--no-zip", action="store_true", help="Skip rewriting P09_SEGAN_v40_submission.zip.")
    ap.add_argument("--no-render", action="store_true", help="Skip rendering QA page PNGs.")
    args = ap.parse_args()

    base = args.base_dir.resolve()
    v34_res = base / "results_v34"
    v36_res = base / "results_v36"
    v39_res = base / "results_v39"
    v40_res = base / "results_v40"
    tbl = base / "generated_tables_v40"
    fig = base / "figures_v40"

    fails: list[str] = []

    # ------------------------------------------------------------------
    # STAGE A: MD5 Manifests (38 v34 + 4 v36 + 4 v39 + 1 v40 = 47 CSVs)
    # ------------------------------------------------------------------
    for res_dir, man_name, exp_cnt in [
        (v34_res, "v34_manifest_md5.csv", 38),
        (v36_res, "v36_manifest_md5.csv", 4),
        (v39_res, "v39_manifest_md5.csv", 4),
        (v40_res, "v40_manifest_md5.csv", 1),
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

    # Numerical sanity checks on key CSVs
    k48 = pd.read_csv(v40_res / "v40_posthoc_highpv49_k1_48.csv")
    if len(k48) != 48:
        fails.append(f"Expected 48 rows in v40_posthoc_highpv49_k1_48.csv, got {len(k48)}")
    r20 = k48[k48["K"] == 20].iloc[0]
    if abs(float(r20["cluster_weak_pct"]) - 94.15) > 0.05 or abs(float(r20["cluster_weak_excluding_full_ties_pct"]) - 74.75) > 0.05:
        fails.append("Unexpected K=20 weak / excl-ties values in v40_posthoc_highpv49_k1_48.csv")

    expB_m = pd.read_csv(v36_res / "v36_expB_aci_vs_rq_matched_summary.csv")
    s8b_all = expB_m[
        ((expB_m["match_axis"] == "Matched_24h_FPR_pct") & (expB_m["target_val"].isin([0.60, 1.00, 1.50])))
        | ((expB_m["match_axis"] == "Matched_Tot_FA_Days") & (expB_m["target_val"].isin([200.0, 250.0, 300.0])))
    ]
    s8b_rep = s8b_all.dropna(subset=["aci_cap_pct", "rq_cap_pct"])
    full_rep = expB_m.dropna(subset=["aci_cap_pct", "rq_cap_pct"])
    if len(s8b_rep) != 67 or len(full_rep) != 109:
        fails.append(f"Unexpected Table S8B counts: {len(s8b_rep)}/67 selected, {len(full_rep)}/109 full")
    if int((full_rep["rq_cap_pct"] > full_rep["aci_cap_pct"]).sum()) != 108:
        fails.append("Full 109-point S8B RQ higher capture count != 108/109")

    # ------------------------------------------------------------------
    # STAGE B: AUD-01..AUD-12 Closure, Two-Author Parity & Zero Stale Leaks
    # ------------------------------------------------------------------
    main_tex_p = base / "main_v40_segan.tex"
    si_tex_p = base / "Supplementary_Information_v40_SEGAN.tex"
    cov_tex_p = base / "Cover_Letter_SEGAN_v40.tex"
    hl_p = base / "Highlights_SEGAN_v40.txt"

    for p in [main_tex_p, si_tex_p, cov_tex_p, hl_p]:
        if not p.exists():
            fails.append(f"Missing v40 deliverable: {p.name}")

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

        for req_main in [
            "Google Gemini and OpenAI Codex",
            r"release \texttt{v40.0}",
            "hourly screening replay with weekly telemetry updates",
            "74.75",
            "19.40",
            "0.0004",
            "0.0139",
            "108/109",
            "9.86",
            "57.57",
            "4.5",
            "97.81",
            "92.52",
            "16{,}505/426{,}272",
            "4{,}986",
        ]:
            if req_main not in m_txt:
                fails.append(f"Missing required v40 update in Main TeX: '{req_main}'")

        for req_si in [
            r"(C_{\text{HP}} + C_{\text{SH}}) / \max(N_{\text{HU}}, 1)",
            "two separate multiplicity families",
            r"Release \texttt{v40.0}",
            "108/109",
            "0.2325",
            "352",
            r"v40\_posthoc\_highpv49\_k1\_48",
        ]:
            if req_si not in si_txt:
                fails.append(f"Missing required v40 update in SI TeX: '{req_si}'")

        for tf in sorted(tbl.glob("*.tex")):
            if tf.stem not in combined_tex:
                fails.append(f"Orphaned generated table not \\input-wired: {tf.name}")

        for forbidden in [
            "generated_tables_v38", "generated_tables_v39",
            "figures_v38", "figures_v39",
            "references_v38", "references_si_v38", "references_v39", "references_si_v39",
            "Supplementary_Information_v39_SEGAN",
            r"Supplementary\_Information\_v39\_SEGAN",
            r"verify\_all\_v39.py",
            r"release \texttt{v39.0}",
            r"Release \texttt{v39.0}",
            "100\\% zero-registry",
            "100% zero-registry",
            "removes registry dependence",
            "explicit coverage boundary",
            r"P_{\text{FA}} \le 0.004",
            r"P_{\text{FA}}\le 0.004",
            r"$-4.6\%$",
            "by $4.6\\%$",
            "partial-busbar lower bound",
            "sustained reverse-flow duration",
            "sustained $\\ge 15$",
            "minimum 15-minute active power",
            "zero-registry",
            "zero DER registry",
        ]:
            if forbidden in combined_tex:
                fails.append(f"Forbidden/stale string leaked into v40 TeX: '{forbidden}'")

        # Check table_s24/s25/s26 contents for forbidden labels
        s25_raw = (tbl / "table_s25_v40_pure_local_ols.tex").read_text(encoding="utf-8")
        if "100\\% zero-registry" in s25_raw or "None (0)" in s25_raw:
            fails.append("Stale zero-registry label remained in table_s25_v40_pure_local_ols.tex")
        if "(352d)" not in s25_raw or "(338d)" not in s25_raw:
            fails.append("Missing Swapped Year-1 352d/338d window labels in table_s25_v40_pure_local_ols.tex")

        s26_raw = (tbl / "table_s26_v40_timescale_sens.tex").read_text(encoding="utf-8")
        if "Sustained" in s26_raw:
            fails.append("Stale 'Sustained' row label remained in table_s26_v40_timescale_sens.tex")

        # ------------------------------------------------------------------
        # STAGE C: BibTeX Closure, Hype Gate & Highlights Gate
        # ------------------------------------------------------------------
        bib_main = parse_bib_keys(base / "references_v40.bib")
        bib_si = parse_bib_keys(base / "references_si_v40.bib")
        c_main = parse_cites(m_txt)
        c_si = parse_cites(si_txt)
        if c_main - bib_main:
            fails.append(f"Undefined citations in Main: {sorted(c_main - bib_main)}")
        if bib_main - c_main:
            fails.append(f"Uncited entries in references_v40.bib: {sorted(bib_main - c_main)}")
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
            if "50%" in ln or "needs no registry" in ln.lower():
                fails.append(f"Highlights bullet {i} retains AUD-01/AUD-02 overclaim: {ln}")
            for bad_acr in [r"\bLSO\b", r"\bQA\b", r"\bT0\b", r"\bpp\b", r"\bACI\b", r"\bHU\b", r"\bPV\b", r"\bDER\b"]:
                if re.search(bad_acr, ln):
                    fails.append(f"Undefined acronym {bad_acr} in Highlights bullet {i}: {ln}")

    # ------------------------------------------------------------------
    # STAGE D: Optional LaTeX Log Gate + Compiled PDFs + Abstract <=250 + Single-Page S13
    # ------------------------------------------------------------------
    log_status = []
    for log_stem in ["main_v40_segan", "Supplementary_Information_v40_SEGAN", "Cover_Letter_SEGAN_v40"]:
        lp = base / f"{log_stem}.log"
        if not lp.exists():
            if args.require_logs:
                fails.append(f"Missing log (--require-logs): {lp.name}")
            else:
                log_status.append(f"{lp.name}: skipped (not present in clean checkout)")
            continue
        ltxt = lp.read_text(encoding="latin-1", errors="ignore")
        ftl = re.findall(r"LaTeX Warning: Float too large for page by ([0-9\.]+)pt", ltxt)
        if ftl:
            fails.append(f"Float too large warning(s) in {lp.name}: {ftl} pt")
        ovh = [float(x) for x in re.findall(r"Overfull \\hbox \(([0-9\.]+)pt too wide\)", ltxt) if float(x) > 12.0]
        if ovh:
            fails.append(f"Overfull \\hbox > 12pt in {lp.name}: {[round(x, 1) for x in ovh]}")
        log_status.append(f"{lp.name}: OK")

    abs_words, _ = count_pdf_abstract_words(base / "main_v40_segan.pdf")
    if abs_words <= 0 or abs_words > 250:
        fails.append(f"Rendered PDF Abstract word count out of SEGAN <=250 limit: {abs_words} words")

    qa_dir = base / "qa_v40_pages"
    if not args.no_render:
        qa_dir.mkdir(exist_ok=True)
    page_counts = {}
    key_pages = {}

    for pdf_name, prefix in [
        ("main_v40_segan.pdf", "main"),
        ("Supplementary_Information_v40_SEGAN.pdf", "si"),
        ("Cover_Letter_SEGAN_v40.pdf", "cover"),
    ]:
        pp = base / pdf_name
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
            if not args.no_render:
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
        "fig1_v40_pipeline_overview",
        "fig2_v40_fleet_substation_audit",
        "fig3_v40_model_transfer_and_mechanism",
        "fig4_v40_stage1_dominance_and_endpoints",
        "fig5_v40_stage2_screening_and_confirmations",
        "fig6_v40_unified_exp4_staleness",
    ]
    for stem in expected_figs:
        for ext in [".pdf", ".png"]:
            fp = fig / f"{stem}{ext}"
            if not fp.exists() or fp.stat().st_size < 10_000:
                fails.append(f"Missing or invalid figure: {fp.name}")

    if fails:
        print("=== v40 VERIFICATION FAILED ===")
        for f in fails:
            print("  [FAIL]", f)
        return 1

    zip_summary = "skipped (--no-zip)"
    if not args.no_zip:
        zip_path = base / "P09_SEGAN_v40_submission.zip"
        pkg_files = [
            base / "main_v40_segan.tex",
            base / "main_v40_segan.pdf",
            base / "Supplementary_Information_v40_SEGAN.tex",
            base / "Supplementary_Information_v40_SEGAN.pdf",
            base / "Cover_Letter_SEGAN_v40.tex",
            base / "Cover_Letter_SEGAN_v40.pdf",
            base / "Highlights_SEGAN_v40.txt",
            base / "references_v40.bib",
            base / "references_si_v40.bib",
        ]
        pkg_files += sorted(tbl.glob("*.tex"))
        pkg_files += sorted(fig.glob("*.pdf")) + sorted(fig.glob("*.png"))
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for f in pkg_files:
                zf.write(f, arcname=f.relative_to(base))
        with zipfile.ZipFile(zip_path, "r") as zf:
            bad = zf.testzip()
            assert bad is None, f"ZIP corruption on {bad}"
            n_zip = len(zf.namelist())
        zip_summary = f"{zip_path.name} ({n_zip} files, {zip_path.stat().st_size / (1024*1024):.2f} MB)"

    print("=== v40 VERIFICATION PASSED (0 FAILURES) ===")
    print(f"  Rendered Abstract word count: {abs_words} words (SEGAN limit <= 250)")
    print(f"  CSVs verified: 38 (v34) + 4 (v36) + 4 (v39) + 1 (v40) = 47 MD5-checked")
    print(f"  LaTeX logs: {', '.join(log_status)}")
    print(f"  Pages: Main={page_counts['main']}p, SI={page_counts['si']}p, Cover={page_counts['cover']}p")
    print(f"  Key pages: {key_pages}")
    print(f"  Package: {zip_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
