#!/usr/bin/env python3
"""
Single-command cold verification for P09 v29.0 (https://github.com/jeff-1980/P09):
  1. Verifies all CSV provenance paths listed in README.md exist on disk.
  2. Verifies zero hardcoded Google Colab or local machine paths in scripts & notebooks.
  3. Runs AST syntax verification on all notebooks (Rounds 1-14).
  4. Rebuilds all 11 LaTeX table fragments (including Table 3, Table 4, S2, S8, S11A/B,
     S12, S13 Holm-Bonferroni, S15A/B Round-14 cross-budget trade-offs, and S16 valid-day sensitivity)
     and all 5 600-DPI v25 figures in an isolated temporary directory and asserts 100% SHA-256 parity.
  5. Independently recomputes Holm-Bonferroni adjusted P-values across all 33 rows of Table S13
     (r13_30f_paired_bootstrap_cis.csv) within each resampling scope and asserts exact survivor
     counts (10 / 11 / 3 at P_Holm < 0.05) and Round-14 CSV integrity.
"""
import ast
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def holm_adjust(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (n - rank) * p[idx])
        val = max(val, prev)
        adj[idx] = val
        prev = val
    return adj


def main():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    csv_paths = sorted(set(re.findall(r"(?:tables/)?(?:results(?:_r\d+)?)/[A-Za-z0-9_./-]+\.csv", readme)))
    missing = [p for p in csv_paths if not (ROOT / (p if p.startswith("tables/") else f"tables/{p}")).exists()]
    print(f"[1/5] README CSV provenance paths: {len(csv_paths) - len(missing)}/{len(csv_paths)} exist (missing={len(missing)})")
    assert not missing, f"Missing CSVs: {missing}"

    bad_pats = ["/content/", "google.colab", "C:\\Users\\", "D:\\audit_data\\"]
    bad_hits = []
    for fp in list((ROOT / "scripts").glob("*.py")) + list((ROOT / "notebooks").glob("*.ipynb")):
        if fp.name.startswith("verify_all_"):
            continue
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        for pat in bad_pats:
            if pat in txt:
                bad_hits.append((fp.name, pat))
    print(f"[2/5] Hardcoded Colab/machine paths: {len(bad_hits)}")
    assert not bad_hits, f"Hardcoded paths: {bad_hits}"

    nbs = sorted((ROOT / "notebooks").glob("*.ipynb"))
    for nb_p in nbs:
        nb = json.loads(nb_p.read_text(encoding="utf-8"))
        for ci, cell in enumerate(nb["cells"]):
            if cell.get("cell_type") == "code":
                src_lines = [ln for ln in "".join(cell.get("source", [])).splitlines() if not ln.lstrip().startswith(("!", "%"))]
                ast.parse("\n".join(src_lines), filename=f"{nb_p.name}:cell{ci}")
    print(f"[3/5] Notebook AST checks: {len(nbs)}/{len(nbs)} PASSED")

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        tmp_tex = td_p / "tex"
        tmp_fig = td_p / "fig"
        subprocess.run([PY, str(ROOT / "scripts" / "14_generate_verified_tables_v18.py"), "--tables-dir", str(ROOT / "tables"), "--out-dir", str(tmp_tex)], check=True)
        subprocess.run([PY, str(ROOT / "scripts" / "15_generate_figures_v25.py"), "--base-dir", str(ROOT), "--out-dir", str(tmp_fig)], check=True)

        ref_tex = sorted((ROOT / "generated_tables_v18").glob("*.tex"))
        tex_ok = sum(sha256(f) == sha256(tmp_tex / f.name) for f in ref_tex)
        ref_png = sorted((ROOT / "figures_v25").glob("*.png"))
        png_ok = sum(sha256(f) == sha256(tmp_fig / f.name) for f in ref_png)
        print(f"[4/5] Clean-dir SHA-256 parity: {tex_ok}/{len(ref_tex)} .tex tables (incl. S13, S15A/B, S16), {png_ok}/{len(ref_png)} 600-DPI PNGs")
        assert tex_ok == len(ref_tex) and len(ref_tex) == 11
        assert png_ok == len(ref_png) and len(ref_png) == 5

    df13 = pd.read_csv(ROOT / "tables" / "results_r13" / "r13_30f_paired_bootstrap_cis.csv")
    df_sum = pd.read_csv(ROOT / "tables" / "results_r13" / "r13_30f_primary_summary.csv")
    df_fc = pd.read_csv(ROOT / "tables" / "results_r13" / "r13_30f_four_cell_matrix.csv")
    df_r14_cb = pd.read_csv(ROOT / "tables" / "results_r14" / "r14_30f_cross_budget_same_scorer.csv")
    df_r14_pers = pd.read_csv(ROOT / "tables" / "results_r14" / "r14_30f_persistence_baselines.csv")
    df_r14_vd = pd.read_csv(ROOT / "tables" / "results_r14" / "r14_30f_valid_day_sensitivity.csv")

    assert len(df13) == 33 and len(df_sum) == 12 and len(df_fc) == 6
    assert len(df_r14_cb) == 182 and len(df_r14_pers) == 24 and len(df_r14_vd) == 48

    counts = tuple(int((holm_adjust(df13[c].values) < 0.05).sum()) for c in ["blk14_p", "fixsub_p", "rerank_p"])
    assert counts == (10, 11, 3), f"Unexpected Holm survivor counts: {counts}"
    print(f"[5/5] Primary 30F + Round-14 integrity & Holm recomputation (survivors={counts}): PASSED")
    print("ALL P09 v29.0 VERIFICATION CHECKS PASSED 100%!")


if __name__ == "__main__":
    main()
