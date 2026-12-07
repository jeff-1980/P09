#!/usr/bin/env python3
"""
Unified Portable CLI Runner for FeederBW v1.1 Analysis Notebooks (Rounds 2–13).

Executes the `P09_DATA_DIR`-configured notebooks sequentially in pure Python
without requiring Google Colab or a running Jupyter server, after `panel_joined.parquet`,
`results/audit_der_steps.csv`, `results/audit_feeder_profiles.csv`, and
`results_r3/feeder_metadata_v1_1.csv` have been built by `00_build_panel_from_zenodo.py`.

Usage:
    # Fast raw-telemetry-to-Table-3 30F verification (~45 s after panel build: Table 3, Top-20 shortlists, FA counts)
    python scripts/01_run_upstream_notebooks.py --data-dir ./p09_local_work --scope table3_30f_only

    # Core closure tables (Rounds 8–13: 30F primary Table 3–4, S8–S12 + 3-scope bootstrap & ex-post matched-FPR)
    python scripts/01_run_upstream_notebooks.py --data-dir ./p09_local_work --scope r8_r13

    # Complete historical + closure pipeline (Rounds 2–13: all Tables 1–5 and S1–S12)
    python scripts/01_run_upstream_notebooks.py --data-dir ./p09_local_work --scope full_r2_r13
"""

import argparse
import gc
import json
import os
import time
from pathlib import Path

ORDERED_NOTEBOOKS_FULL = [
    "P09_Round2_Audit.ipynb",
    "P09_Round3_CommEng.ipynb",
    "P09_Round3_Cell3_4_Fast.ipynb",
    "P09_Round4_CommEng_Final.ipynb",
    "P09_Round5_CommEng_Final.ipynb",
    "P09_Round6_CommEng_Final.ipynb",
    "P09_Round7_CommEng_Final.ipynb",
    "P09_Round8_CommEng_Final.ipynb",
    "P09_Round9_CommEng_Final.ipynb",
    "P09_Round10_CommEng_Final.ipynb",
    "P09_Round11_Audit_Closure.ipynb",
    "P09_Round12_NoG0G6_Closure.ipynb",
    "P09_Round13_30F_Primary_Closure.ipynb",
]

ORDERED_NOTEBOOKS_TABLE3 = [
    "P09_Round13_30F_Primary_Closure.ipynb",
]

ORDERED_NOTEBOOKS_CORE = [
    "P09_Round8_CommEng_Final.ipynb",
    "P09_Round9_CommEng_Final.ipynb",
    "P09_Round10_CommEng_Final.ipynb",
    "P09_Round11_Audit_Closure.ipynb",
    "P09_Round12_NoG0G6_Closure.ipynb",
    "P09_Round13_30F_Primary_Closure.ipynb",
]


def run_notebook(nb_path: Path, data_dir: Path) -> None:
    os.environ["P09_DATA_DIR"] = str(data_dir.resolve())
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    ns = {"__name__": "__main__"}
    t0 = time.time()
    code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    print(f"[START] {nb_path.name} ({len(code_cells)} code cells) -> P09_DATA_DIR={os.environ['P09_DATA_DIR']}", flush=True)
    for idx, cell in enumerate(code_cells, 1):
        src = "".join(cell.get("source", []))
        if not src.strip():
            continue
        t_c = time.time()
        exec(compile(src, f"{nb_path.name}::cell_{idx}", "exec"), ns)
        print(f"  [DONE] {nb_path.name} cell {idx}/{len(code_cells)} ({time.time() - t_c:.1f}s)", flush=True)
    ns.clear()
    gc.collect()
    print(f"[COMPLETED] {nb_path.name} in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute portable FeederBW v1.1 analysis notebooks locally.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory containing panel_joined.parquet and results_r3/feeder_metadata_v1_1.csv")
    parser.add_argument("--notebooks-dir", type=Path, default=Path(__file__).resolve().parent.parent / "notebooks")
    parser.add_argument("--scope", choices=["table3_30f_only", "r8_r13", "full_r2_r13"], default="table3_30f_only")
    parser.add_argument("--dry-run", action="store_true", help="Parse and compile all notebook cells without executing.")
    args = parser.parse_args()

    if args.scope == "table3_30f_only":
        nb_list = ORDERED_NOTEBOOKS_TABLE3
    elif args.scope == "r8_r13":
        nb_list = ORDERED_NOTEBOOKS_CORE
    else:
        nb_list = ORDERED_NOTEBOOKS_FULL
    nb_dir = args.notebooks_dir.resolve()

    for nb_name in nb_list:
        nb_p = nb_dir / nb_name
        if not nb_p.exists():
            raise FileNotFoundError(f"Missing notebook: {nb_p}")
        if args.dry_run:
            nb = json.loads(nb_p.read_text(encoding="utf-8"))
            n_code = 0
            for idx, c in enumerate(nb.get("cells", []), 1):
                if c.get("cell_type") == "code":
                    compile("".join(c.get("source", [])), f"{nb_name}::cell_{idx}", "exec")
                    n_code += 1
            print(f"[DRY-RUN AST OK] {nb_name}: {n_code} code cells compiled cleanly.")
        else:
            run_notebook(nb_p, args.data_dir)


if __name__ == "__main__":
    main()
