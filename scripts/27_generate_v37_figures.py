#!/usr/bin/env python3
"""
P09 v37 Submission Freeze — Generate Updated 600 DPI Figures (Fig. 1 & Fig. 3) + Sync Figs 2, 4, 5, 6.

Updates over v36 (per Codex Turn 3 re-review):
  - Fig. 1a: Update our paradigm tag from "95.2% gap · 0 h night FP" to "91.7–95.2% gap · 0 h night".
  - Fig. 1c (left): Add the single-term 24F+PVxGHI (25F, 11.7 kW) bar from Exp A alongside S0 (11.4 kW)
    and annotate both 91.7% (25F) and 95.2% (S0) gap closure.
  - Fig. 3a: Add the 24F+PVxGHI (25F, 11.7 / 29.1 kW) bar from Exp A directly into the Dual-LSO bar chart
    and replace the stale 95.2% single-term callout with the exact 91.7% (25F) vs. 95.2% (S0) decomposition.
  - Figs. 2, 4, 5, 6: Copy non-destructively from figures_v36/ to figures_v37/ with _v37_ stems.
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymupdf as fitz
from scipy.stats import spearmanr

sys.path.insert(0, r"d:\audit_data\.agents\skills\cns-paper-craft\scripts")
sys.path.insert(0, r"d:\audit_data\.agents\skills\cns-figure-layout-craft\scripts")

from cns_mpl_style import (
    CNS_BENCHMARK,
    NATURE_SLATE_CORAL,
    apply_cns_style,
    figsize_mm,
)
from fig1_pipeline_svg_template import (
    _panel_lbl,
    _pt,
    _svg_header,
    embed_matplotlib_svg,
)

BASE_DIR = Path(r"D:\audit_data\grid_p09")
R1_DIR = BASE_DIR / "results"
R2_DIR = BASE_DIR / "results_r2"
R3_DIR = BASE_DIR / "results_r3"
R4_DIR = BASE_DIR / "results_r4"
R8_DIR = BASE_DIR / "results_r8"
V34_DIR = BASE_DIR / "results_v34"
V36_DIR = BASE_DIR / "results_v36"
FIG_V36 = BASE_DIR / "figures_v36"
FIG_V37 = BASE_DIR / "figures_v37"
FIG_V37.mkdir(parents=True, exist_ok=True)

C_COBALT = CNS_BENCHMARK[0]       # #1975C3
C_CRIMSON = CNS_BENCHMARK[1]      # #BD1B41
C_EMERALD = CNS_BENCHMARK[2]      # #0DB292
C_OCHRE = CNS_BENCHMARK[3]        # #E0B009
C_RUST = CNS_BENCHMARK[4]         # #C44514
C_PLUM = CNS_BENCHMARK[5]         # #4F1B52
C_SLATE = "#475569"
C_INDIGO = NATURE_SLATE_CORAL[0]  # #34437D
C_VIOLET = "#6D5ACF"              # distinct muted indigo-violet for 25F

PAL = {
    "blue": "#1975C3",
    "teal": "#0DB292",
    "crimson": "#BD1B41",
    "gold": "#E0B009",
    "rust": "#C44514",
    "plum": "#4F1B52",
    "lilac": "#8E44AD",
    "violet": "#6D5ACF",
    "steel": "#4F65A9",
    "slate": "#5B6770",
    "dark": "#222222",
    "green": "#15803D",
}


def S(txt: str) -> str:
    return f'<tspan baseline-shift="sub" font-size="73%">{txt}</tspan>'


def sanitize_mpl_svg_for_inline(svg_path: Path, prefix: str) -> Path:
    raw = svg_path.read_text(encoding="utf-8")
    raw = re.sub(r"<style[^>]*>.*?</style>", "", raw, flags=re.S)
    ids = set(re.findall(r'\bid="([^"]+)"', raw))
    for old_id in sorted(ids, key=len, reverse=True):
        new_id = f"{prefix}_{old_id}"
        raw = raw.replace(f'id="{old_id}"', f'id="{new_id}"')
        raw = raw.replace(f"url(#{old_id})", f"url(#{new_id})")
        raw = raw.replace(f'href="#{old_id}"', f'href="#{new_id}"')
    svg_path.write_text(raw, encoding="utf-8")
    return svg_path


def render_svg_to_pdf_and_png(svg_path: Path, width_mm: float, height_mm: float, out_pdf: Path, out_png: Path) -> None:
    chrome = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    if not chrome.exists():
        chrome = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    assert chrome.exists(), "Neither Chrome nor Edge found for headless SVG->PDF rendering."

    svg_text = svg_path.read_text(encoding="utf-8")
    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  @page {{ size: {width_mm}mm {height_mm}mm; margin: 0; }}
  html, body {{ margin: 0; padding: 0; width: {width_mm}mm; height: {height_mm}mm; overflow: hidden; background: #ffffff; }}
  svg {{ display: block; width: {width_mm}mm; height: {height_mm}mm; }}
</style>
</head>
<body>{svg_text}</body>
</html>"""

    with tempfile.TemporaryDirectory() as td:
        html_p = Path(td) / "render.html"
        html_p.write_text(html, encoding="utf-8")
        subprocess.run(
            [
                str(chrome),
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--no-pdf-header-footer",
                f"--print-to-pdf={out_pdf}",
                html_p.as_uri(),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    doc = fitz.open(out_pdf)
    pix = doc[0].get_pixmap(dpi=600, alpha=False)
    pix.save(str(out_png))
    doc.close()


def _extra_defs() -> str:
    return f"""
  <defs>
    <style>
      .z-sub  {{ font-family: Arial, Helvetica, sans-serif; font-size: {_pt(6.3)}px; font-weight: 400; fill: #475569; }}
      .k-bold {{ font-family: Arial, Helvetica, sans-serif; font-size: {_pt(6.6)}px; font-weight: 700; fill: #111827; }}
      .k-blue {{ font-family: Arial, Helvetica, sans-serif; font-size: {_pt(6.4)}px; font-weight: 700; fill: #1E40AF; }}
      .k-teal {{ font-family: Arial, Helvetica, sans-serif; font-size: {_pt(6.4)}px; font-weight: 700; fill: #065F46; }}
      .k-red  {{ font-family: Arial, Helvetica, sans-serif; font-size: {_pt(6.4)}px; font-weight: 700; fill: #991B1B; }}
      .k-amb  {{ font-family: Arial, Helvetica, sans-serif; font-size: {_pt(6.4)}px; font-weight: 700; fill: #92400E; }}
      .tiny-b {{ font-family: Arial, Helvetica, sans-serif; font-size: {_pt(5.8)}px; font-weight: 700; fill: #1F2937; }}
      .tiny-r {{ font-family: Arial, Helvetica, sans-serif; font-size: {_pt(5.8)}px; font-weight: 400; fill: #374151; }}
      .wh-b   {{ font-family: Arial, Helvetica, sans-serif; font-size: {_pt(6.4)}px; font-weight: 700; fill: #FFFFFF; }}
    </style>
    <marker id="arrow-teal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="4.5" markerHeight="4.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#0F766E"/>
    </marker>
    <marker id="arrow-amber" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="4.5" markerHeight="4.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#B45309"/>
    </marker>
  </defs>"""


def _draw_transformer(cx: float, cy: float, stroke: str = "#1E3A8A") -> str:
    return (
        f'<circle cx="{cx:.2f}" cy="{cy - 1.35:.2f}" r="1.85" fill="#FFFFFF" stroke="{stroke}" stroke-width="0.45"/>'
        f'<circle cx="{cx:.2f}" cy="{cy + 1.35:.2f}" r="1.85" fill="none" stroke="{stroke}" stroke-width="0.45"/>'
    )


def build_fig1_mpl_proof(expA_dual: pd.DataFrame, v34_alpha: pd.DataFrame, v34_s2: pd.DataFrame, out_svg: Path) -> None:
    apply_cns_style(journal="nature", palette="benchmark")
    plt.rcParams.update({
        "font.size": 5.9,
        "axes.titlesize": 6.3,
        "axes.labelsize": 6.1,
        "xtick.labelsize": 5.4,
        "ytick.labelsize": 5.3,
        "legend.fontsize": 5.3,
        "svg.fonttype": "none",
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize_mm(84.0, 57.0), gridspec_kw={"width_ratios": [0.96, 1.12]})
    fig.patch.set_alpha(0.0)
    ax1.patch.set_alpha(0.0)
    ax2.patch.set_alpha(0.0)

    # --- Left subplot: Dual-LSO P_min RMSE Physics Recovery (now including 25F!) ---
    models = [
        ("Plain_LR_3F", "3F Lin.", C_SLATE),
        ("Additive_LR_24F", "24F Add.", "#64748B"),
        ("Direct_30F", "30F Tree", C_RUST),
        ("Additive_LR_24F_plus_PVxGHI", "24F+PV×GHI", C_VIOLET),
        ("S0_PV_HU_2F", r"Bilin. $S_0$", C_COBALT),
        ("PV_Add_30F", r"$S_0$+30F", C_EMERALD),
    ]
    vals = [float(expA_dual.loc[k, "dual_lso_pmin_rmse_kw"]) for k, _, _ in models]
    ylbls = [lbl for _, lbl, _ in models]
    cols = [c for _, _, c in models]
    y = np.arange(len(models))[::-1]

    ax1.barh(y, vals, height=0.58, color=cols, alpha=0.90)
    for yi, v in zip(y, vals):
        ax1.text(v + 0.45, yi, f"{v:.1f}", va="center", ha="left", fontsize=5.3, fontweight="bold", color="#111827")

    r24, r25, rs0, rpva = vals[1], vals[3], vals[4], vals[5]
    pct_25 = 100.0 * (r24 - r25) / (r24 - rpva)
    pct_s0 = 100.0 * (r24 - rs0) / (r24 - rpva)

    ax1.axvspan(rpva, r25, color=C_EMERALD, alpha=0.12, zorder=0)
    ax1.annotate(
        f"25F: {pct_25:.1f}%\n$S_0$: {pct_s0:.1f}%",
        xy=(r25 - 0.2, 1.68),
        xytext=(21.2, 0.45),
        fontsize=4.95,
        fontweight="bold",
        color=C_INDIGO,
        ha="center",
        va="center",
        arrowprops=dict(arrowstyle="->", color=C_INDIGO, lw=0.68, shrinkA=1, shrinkB=2),
    )
    ax1.set_yticks(y)
    ax1.set_yticklabels(ylbls)
    ax1.set_xlabel("Dual-LSO RMSE (kW)")
    ax1.set_title("OOD physics recovery", fontsize=6.3, fontweight="bold", pad=4)
    ax1.set_xlim(0, 27.0)

    # --- Right subplot: Continuous Stage-2 alpha-Sweep Frontier + Ceil Stars ---
    s2c = v34_s2[(v34_s2["eval_window"] == "PostWarmup_Wk2plus_351d") & (v34_s2["regime"] == "Conservative_0.005_ceil")].set_index("scorer")

    series = [
        ("Full_Env_30F", "Full-Env 30F", C_EMERALD, "-", "o"),
        ("PV_Add_30F", "PV+HU 30F", C_COBALT, "-", "s"),
        ("Linear_S0", r"Bilinear $S_0$", C_INDIGO, "--", "^"),
        ("Persist_NWP_24h", "NWP-24h", C_RUST, "-.", "D"),
    ]
    for key, lbl, col, ls, mk in series:
        sub = v34_alpha[v34_alpha["scorer"] == key].sort_values("alpha_nom")
        ax2.plot(sub["tot_fa_days"], sub["e2e_cap_pct"], color=col, ls=ls, lw=1.2, marker=mk, ms=2.6, label=lbl)
        if key in s2c.index:
            cx = float(s2c.loc[key, "tot_fa_days"])
            cy = float(s2c.loc[key, "e2e_cap_pct"])
            ax2.scatter([cx], [cy], marker="*", s=34, color=col, edgecolors="#111827", linewidths=0.4, zorder=6)

    ax2.annotate(
        "Ceil α=0.5%\n(141–158 vs 209 d)",
        xy=(149, 29.5),
        xytext=(268, 22.6),
        fontsize=5.0,
        fontweight="bold",
        color="#065F46",
        arrowprops=dict(arrowstyle="->", color="#065F46", lw=0.65, shrinkA=1, shrinkB=2),
    )
    ax2.set_xlabel("Total non-event FA days (d)")
    ax2.set_ylabel("E2E capture (%)")
    ax2.set_title("Stage-2 α-sweep (0.2–2%)", fontsize=6.3, fontweight="bold", pad=4)
    ax2.set_xlim(115, 520)
    ax2.set_ylim(15.5, 44.5)
    ax2.legend(loc="lower right", frameon=False, handlelength=1.2, labelspacing=0.22, fontsize=5.1)

    plt.tight_layout(pad=0.35, w_pad=0.55)
    fig.savefig(out_svg, format="svg", transparent=True)
    plt.close(fig)


def build_fig1_v37(m: dict, mpl_right_svg: Path, out_svg: Path) -> tuple[float, float]:
    W, H = 180.0, 126.0
    parts = [_svg_header(W, H), _extra_defs()]

    # ---------------- TOP ZONE a: 4-Column Paradigm Evolution Strip ----------------
    parts.append('<rect x="2" y="2" width="176" height="47" rx="2.5" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="0.38"/>')
    parts.append(f'<text x="4.5" y="6.6" class="panel-lbl">{_panel_lbl(0, "natcomm")}</text>')

    cols = [
        ("Intra-Feeder DSSE", "Requires Z" + S("bus") + " &amp; dense AMI", "Blocked before metering", False),
        ("Co-Substation ML", "Random feeder split", "+1.16 kW leak &amp; OOD clip", False),
        ("Lag / Static Threshold", "24-h persistence or fixed τ", "4.8% cap. or 9.5% FPR", False),
        ("Our Two-Stage LSO", "Bilinear S" + S("0") + " + Daylight ACI", "91.7–95.2% gap · 0 h night", True),
    ]
    col_w = 172.0 / 4.0
    for i, (title, sub, tag, is_ours) in enumerate(cols):
        cx = 4.0 + i * col_w
        mid = cx + col_w / 2.0
        if is_ours:
            parts.append(f'<rect x="{cx + 1.0:.2f}" y="3.8" width="{col_w - 2.0:.2f}" height="43.4" rx="2" fill="#EEF4FB" stroke="#3B82F6" stroke-width="0.45"/>')
        if i > 0:
            parts.append(f'<line x1="{cx:.2f}" y1="5.0" x2="{cx:.2f}" y2="45.5" stroke="#94A3B8" stroke-width="0.32" stroke-dasharray="1.5 1.1"/>')

        hdr_fill = ' style="fill:#1E3A8A"' if is_ours else ""
        parts.append(f'<text x="{mid:.2f}" y="9.2" text-anchor="middle" class="zone-hdr"{hdr_fill}>{title}</text>')
        parts.append(f'<text x="{mid:.2f}" y="13.4" text-anchor="middle" class="tiny-r">{sub}</text>')

        if i == 0:
            parts.append(f'<line x1="{mid-13:.1f}" y1="24.5" x2="{mid+12:.1f}" y2="24.5" stroke="#64748B" stroke-width="0.5"/>')
            parts.append(f'<line x1="{mid-4:.1f}" y1="24.5" x2="{mid+4:.1f}" y2="18.0" stroke="#64748B" stroke-width="0.42" stroke-dasharray="1.0 0.8"/>')
            parts.append(f'<line x1="{mid+2:.1f}" y1="24.5" x2="{mid+10:.1f}" y2="31.5" stroke="#64748B" stroke-width="0.42" stroke-dasharray="1.0 0.8"/>')
            for bx, by in [(mid - 13, 24.5), (mid - 4, 24.5), (mid + 4, 18.0), (mid + 10, 31.5)]:
                parts.append(f'<circle cx="{bx:.1f}" cy="{by:.1f}" r="1.7" fill="#FFFFFF" stroke="#475569" stroke-width="0.38"/>')
            parts.append(f'<text x="{mid - 6.5:.1f}" y="20.2" class="tiny-b" style="fill:#991B1B">Z' + S("bus") + '=?</text>')
            parts.append(f'<text x="{mid + 12.2:.1f}" y="32.5" class="tiny-b" style="fill:#991B1B">?</text>')
        elif i == 1:
            parts.append(_draw_transformer(mid - 8.0, 24.5, "#475569"))
            parts.append(f'<line x1="{mid-6.0:.1f}" y1="23.2" x2="{mid+9.0:.1f}" y2="19.0" stroke="#1975C3" stroke-width="0.45"/>')
            parts.append(f'<line x1="{mid-6.0:.1f}" y1="25.8" x2="{mid+9.0:.1f}" y2="30.5" stroke="#BD1B41" stroke-width="0.45"/>')
            parts.append(f'<path d="M {mid+4.0:.1f} 20.2 C {mid+8.0:.1f} 23.5, {mid+8.0:.1f} 26.5, {mid+4.0:.1f} 29.2" fill="none" stroke="#BD1B41" stroke-width="0.5" stroke-dasharray="1.0 0.7" marker-end="url(#arrow-red)"/>')
            parts.append(f'<text x="{mid+11.0:.1f}" y="20.0" class="tiny-r">Train</text>')
            parts.append(f'<text x="{mid+11.0:.1f}" y="31.5" class="tiny-r">Test</text>')
            parts.append(f'<text x="{mid+9.2:.1f}" y="25.8" class="tiny-b" style="fill:#991B1B">Leak</text>')
        elif i == 2:
            parts.append(f'<rect x="{mid-15:.1f}" y="17.2" width="8.0" height="16.0" fill="#E2E8F0"/>')
            parts.append(f'<line x1="{mid-15:.1f}" y1="24.2" x2="{mid+15:.1f}" y2="24.2" stroke="#BD1B41" stroke-width="0.45" stroke-dasharray="1.3 0.9"/>')
            parts.append(f'<path d="M {mid-14:.1f} 29.0 Q {mid-10.8:.1f} 20.8 {mid-7.2:.1f} 28.5 Q {mid-3.0:.1f} 33.2 {mid+1.8:.1f} 25.0 Q {mid+7.5:.1f} 17.8 {mid+14.0:.1f} 21.5" fill="none" stroke="#334155" stroke-width="0.55"/>')
            parts.append(f'<circle cx="{mid-10.8:.1f}" cy="23.2" r="1.15" fill="#BD1B41"/>')
            parts.append(f'<text x="{mid-11.0:.1f}" y="20.2" text-anchor="middle" class="tiny-b" style="fill:#991B1B">Night</text>')
            parts.append(f'<text x="{mid+14.5:.1f}" y="28.2" text-anchor="end" class="tiny-r" style="fill:#991B1B">Fixed τ</text>')
        else:
            parts.append(f'<rect x="{mid-17.5:.1f}" y="18.0" width="14.0" height="12.5" rx="1.4" fill="#FFFFFF" stroke="#1975C3" stroke-width="0.45"/>')
            parts.append(f'<text x="{mid-10.5:.1f}" y="23.5" text-anchor="middle" class="tiny-b" style="fill:#1E40AF">S' + S("0") + '+30F</text>')
            parts.append(f'<text x="{mid-10.5:.1f}" y="28.0" text-anchor="middle" class="tiny-r">25/75 K</text>')
            parts.append(f'<line x1="{mid-3.5:.1f}" y1="24.2" x2="{mid+2.2:.1f}" y2="24.2" stroke="#1975C3" stroke-width="0.48" marker-end="url(#arrow-blue)"/>')
            parts.append(f'<rect x="{mid+2.8:.1f}" y="18.0" width="15.0" height="12.5" rx="1.4" fill="#FFFFFF" stroke="#0DB292" stroke-width="0.45"/>')
            parts.append(f'<text x="{mid+10.3:.1f}" y="23.5" text-anchor="middle" class="tiny-b" style="fill:#065F46">Sun ACI</text>')
            parts.append(f'<text x="{mid+10.3:.1f}" y="28.0" text-anchor="middle" class="tiny-r">Ceil q' + S("f,w") + '</text>')

        pill_fill = "#DBEAFE" if is_ours else ("#FEE2E2" if i in (1, 2) else "#E2E8F0")
        pill_txt_cls = "k-blue" if is_ours else ("k-red" if i in (1, 2) else "tiny-b")
        parts.append(f'<rect x="{mid - 19.0:.2f}" y="38.2" width="38.0" height="6.2" rx="1.4" fill="{pill_fill}"/>')
        parts.append(f'<text x="{mid:.2f}" y="42.4" text-anchor="middle" class="{pill_txt_cls}">{tag}</text>')

    # ---------------- TRANSLUCENT BLUE GRADIENT FUNNEL ----------------
    parts.append('<polygon points="134.0,49.2 176.0,49.2 166.0,57.8 14.0,57.8" fill="url(#funnel-grad)"/>')

    # ---------------- BOTTOM-LEFT ZONE b: Closed-Loop Grid-to-ACI System ----------------
    parts.append('<rect x="2" y="58.5" width="86.5" height="65.5" rx="2.5" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="0.38"/>')
    parts.append(f'<text x="4.5" y="63.2" class="panel-lbl">{_panel_lbl(1, "natcomm")}</text>')
    parts.append('<text x="46.5" y="63.2" text-anchor="middle" class="zone-hdr">Two-Stage Closed-Loop Deployment</text>')

    inputs = [
        (67.2, "LSO Fleet Split", "59 Train ⊥ 43 Test subs", "#1975C3"),
        (82.2, "Frozen T" + S("0") + " + GHI", "30F (C" + S("PV") + "·I" + S("GHI") + ", excl. g0–g6)", "#0DB292"),
        (97.2, "Weekly Batch AMI", "Monday upload (336-h)", "#D97706"),
    ]
    for sy, st1, st2, scol in inputs:
        parts.append(f'<rect x="5.5" y="{sy:.1f}" width="33.5" height="11.5" rx="1.5" fill="#FFFFFF" stroke="{scol}" stroke-width="0.38"/>')
        parts.append(f'<text x="22.2" y="{sy + 4.8:.1f}" text-anchor="middle" class="tiny-b">{st1}</text>')
        parts.append(f'<text x="22.2" y="{sy + 9.0:.1f}" text-anchor="middle" class="tiny-r">{st2}</text>')

    parts.append('<line x1="39.0" y1="72.8" x2="45.8" y2="74.5" stroke="#2C3E50" stroke-width="0.42" marker-end="url(#arrow-dark)"/>')
    parts.append('<line x1="39.0" y1="87.8" x2="45.8" y2="79.5" stroke="#2C3E50" stroke-width="0.42" marker-end="url(#arrow-dark)"/>')
    parts.append('<line x1="39.0" y1="90.0" x2="45.8" y2="96.5" stroke="#2C3E50" stroke-width="0.42" marker-end="url(#arrow-dark)"/>')
    parts.append('<line x1="39.0" y1="103.0" x2="45.8" y2="101.5" stroke="#2C3E50" stroke-width="0.42" marker-end="url(#arrow-dark)"/>')

    parts.append('<rect x="46.5" y="67.2" width="39.0" height="18.2" rx="1.8" fill="#FEF6E2" stroke="#C79A3B" stroke-width="0.42"/>')
    parts.append('<text x="66.0" y="71.8" text-anchor="middle" class="k-amb">Stage-1 Placement (T' + S("0") + ')</text>')
    parts.append('<text x="66.0" y="75.8" text-anchor="middle" class="tiny-b">0.25 F̃' + S("f") + ' + 0.75 Ẽ' + S("99,f") + ' → Top-K</text>')
    parts.append('<text x="66.0" y="79.6" text-anchor="middle" class="k-teal">87.2–99.7% Sub-80% (K≤24)</text>')
    parts.append('<text x="66.0" y="83.2" text-anchor="middle" class="tiny-r">S' + S("0") + ' / PV/HU within &lt;1 pp</text>')

    parts.append('<line x1="66.0" y1="85.4" x2="66.0" y2="90.2" stroke="#1D4ED8" stroke-width="0.48" marker-end="url(#arrow-blue)"/>')

    parts.append('<rect x="46.5" y="90.8" width="39.0" height="19.2" rx="1.8" fill="#ECFDF5" stroke="#0DB292" stroke-width="0.42"/>')
    parts.append('<text x="66.0" y="95.2" text-anchor="middle" class="k-teal">Stage-2 Daylight ACI</text>')
    parts.append('<text x="66.0" y="99.1" text-anchor="middle" class="tiny-b">I' + S("GHI") + '&gt;0 · Ceil q' + S("f,w") + ' (γ=0.07)</text>')
    parts.append('<text x="66.0" y="103.0" text-anchor="middle" class="tiny-r">Local OLS matches S' + S("0") + ' (~29%)</text>')
    parts.append('<text x="66.0" y="106.8" text-anchor="middle" class="k-blue">0 h night FP · 0.57–0.60% FPR</text>')

    parts.append('<path d="M 85.5 104.5 C 88.0 104.5, 88.0 94.5, 85.5 94.5" fill="none" stroke="#0F766E" stroke-width="0.45" marker-end="url(#arrow-teal)"/>')

    parts.append('<rect x="4.5" y="112.5" width="81.5" height="9.2" rx="1.4" fill="#FFF1F2" stroke="#BD1B41" stroke-width="0.34" stroke-dasharray="1.2 0.8"/>')
    parts.append('<text x="45.2" y="116.2" text-anchor="middle" class="tiny-b" style="fill:#991B1B">Limits: Stale PV step (−4.79 kW on update, n=23) · |P| misses 30.4% top I' + S("max") + '</text>')
    parts.append(f'<text x="45.2" y="119.8" text-anchor="middle" class="tiny-r">K=28 saturation ({m["dom_28"]:.1f}%/{m["s80_28"]:.1f}%) · Y1 swap shrinks tree FA gain ({m["sw_lin"]}→{m["sw_pva"]}/{m["sw_fe"]} d)</text>')

    # ---------------- BOTTOM-RIGHT ZONE c: Quantitative Proof ----------------
    parts.append('<rect x="91.5" y="58.5" width="86.5" height="65.5" rx="2.5" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="0.38"/>')
    parts.append(f'<text x="94.0" y="63.2" class="panel-lbl">{_panel_lbl(2, "natcomm")}</text>')
    parts.append('<text x="135.5" y="63.2" text-anchor="middle" class="zone-hdr">Out-of-Substation Physics Recovery &amp; Alert Frontier</text>')
    parts.append(embed_matplotlib_svg(mpl_right_svg, 92.8, 65.2, 84.0, 57.0))

    parts.append("</svg>\n")
    out_svg.write_text("\n".join(parts), encoding="utf-8")
    return W, H


def make_fig3_v37() -> None:
    plt.rcdefaults()
    DOUBLE_COL_IN = 180.0 / 25.4
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 6.7,
        "axes.titlesize": 7.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.0,
        "xtick.labelsize": 6.1,
        "ytick.labelsize": 6.1,
        "legend.fontsize": 5.7,
        "legend.frameon": False,
        "mathtext.fontset": "stixsans",
        "axes.unicode_minus": True,
        "axes.linewidth": 0.65,
        "axes.edgecolor": "#222222",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.grid": False,
        "lines.linewidth": 1.25,
        "lines.markersize": 3.8,
        "errorbar.capsize": 1.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
    })

    expA = pd.read_csv(V36_DIR / "v36_expA_bilinear_interaction_ablation.csv")
    expA_dual = expA[expA["split"] == "Dual_LSO_HighPV49"].set_index("model")
    cosub = pd.read_csv(R4_DIR / "r4_cosub_3way_control.csv")
    supp = pd.read_csv(R4_DIR / "r4_support_audit.csv").set_index("feature")
    pf = pd.read_csv(R3_DIR / "r3_p2a_per_feeder_errors.csv")
    r8_ci = pd.read_csv(R8_DIR / "r8_exp4_and_p2b_paired_cis.csv")
    eq3 = pd.read_csv(R4_DIR / "r4_equal_feature_3arm.csv")

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 5.15))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.35, hspace=0.45)

    def panel_lbl(ax, lbl: str, x: float = -0.14, y: float = 1.05) -> None:
        ax.text(x, y, lbl, transform=ax.transAxes, fontsize=9.0, fontweight="bold", va="bottom", ha="left", color="#111111")

    # ---- Panel a: Updated with 24F+PVxGHI (25F) bar & 91.7% / 95.2% callout ----
    ax = fig.add_subplot(gs[0, 0]); panel_lbl(ax, "a")
    arms_a = [
        ("Plain_LR_3F", "Linear\n(3F)", PAL["rust"]),
        ("Additive_LR_24F", "Additive\nLR (24F)", PAL["crimson"]),
        ("Direct_30F", "Direct\ntree (30F)", PAL["slate"]),
        ("Additive_LR_24F_plus_PVxGHI", "24F+\nPV×GHI", PAL["violet"]),
        ("S0_PV_HU_2F", "Bilinear\nS0 (2F)", PAL["steel"]),
        ("Full_Env_30F", "Full-env\n30F", PAL["blue"]),
        ("PV_Add_30F", "PV+HU\n30F", PAL["teal"]),
    ]
    xa, wa = np.arange(len(arms_a)), 0.37
    ov_v = [float(expA_dual.loc[a, "dual_lso_pmin_rmse_kw"]) for a, _, _ in arms_a]
    pk_v = [float(expA_dual.loc[a, "peak_p95_rmse_kw"]) for a, _, _ in arms_a]
    cols_a = [c for _, _, c in arms_a]
    ax.bar(xa - wa / 2, ov_v, width=wa * 0.90, color=cols_a, alpha=0.92, label="Overall RMSE")
    ax.bar(xa + wa / 2, pk_v, width=wa * 0.90, color=cols_a, alpha=0.36, edgecolor=cols_a, linewidth=0.7, label="Peak-P95 RMSE")
    for xi, vo, vp in zip(xa, ov_v, pk_v):
        ax.text(xi - wa / 2, vo + 0.7, f"{vo:.1f}", ha="center", va="bottom", fontsize=4.6, fontweight="bold")
        ax.text(xi + wa / 2, vp + 0.7, f"{vp:.1f}", ha="center", va="bottom", fontsize=4.5, color="#333333")

    r24 = float(expA_dual.loc["Additive_LR_24F", "dual_lso_pmin_rmse_kw"])
    r25 = float(expA_dual.loc["Additive_LR_24F_plus_PVxGHI", "dual_lso_pmin_rmse_kw"])
    rs0 = float(expA_dual.loc["S0_PV_HU_2F", "dual_lso_pmin_rmse_kw"])
    rpva = float(expA_dual.loc["PV_Add_30F", "dual_lso_pmin_rmse_kw"])
    pct_25 = 100.0 * (r24 - r25) / (r24 - rpva)
    pct_s0 = 100.0 * (r24 - rs0) / (r24 - rpva)

    ax.annotate(
        f"PV×GHI alone (25F): {pct_25:.1f}%\nTwo-term S0 (2F): {pct_s0:.1f}%",
        xy=(3 - wa / 2, ov_v[3] + 3.0),
        xytext=(3.20, 44.5),
        fontsize=5.05,
        color="#1F2937",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#EEF4FB", edgecolor=PAL["violet"], lw=0.65),
        arrowprops=dict(arrowstyle="->", color=PAL["violet"], lw=0.85),
    )
    ax.set_xticks(xa)
    ax.set_xticklabels([lbl for _, lbl, _ in arms_a], fontsize=4.9)
    ax.set_xlim(-0.55, len(arms_a) - 0.45)
    ax.set_ylim(0, 72.0)
    ax.set_ylabel("Dual-LSO $P_{\\min}$ RMSE (kW)")
    ax.set_title("Single-term PV×GHI vs. 24F additive linear (30F)")
    ax.legend(loc="upper right", fontsize=5.3)

    # ---- Panel b: Co-substation leakage control ----
    ax = fig.add_subplot(gs[0, 1]); panel_lbl(ax, "b")
    arms_b = [
        ("Direct_Tree_37F", "Direct tree", PAL["rust"], "-o"),
        ("Full_Env_Tree_37F", "Full-env residual", PAL["blue"], "-s"),
        ("PV_Add_Tree_37F", "PV+HU residual", PAL["teal"], "-D"),
    ]
    xb = np.array([0, 1, 2])
    for arm, lbl, clr, fmt in arms_b:
        r_keep = cosub[(cosub["regime"] == "Keep_All_97_With11CoSub") & (cosub["arm"] == arm)].iloc[0]
        r_diff = cosub[(cosub["regime"].str.startswith("Drop_11_DiffSub")) & (cosub["arm"] == arm)]
        r_lso = cosub[(cosub["regime"] == "Drop_11_CoSub_LSO_86") & (cosub["arm"] == arm)].iloc[0]
        ys = [r_keep["rmse"], r_diff["rmse"].mean(), r_lso["rmse"]]
        ax.plot(xb, ys, fmt, color=clr, markersize=4.3, label=lbl)
        ax.scatter(np.full(len(r_diff), 1.0) + np.linspace(-0.04, 0.04, len(r_diff)), r_diff["rmse"].values,
                   color=clr, s=10, alpha=0.5, zorder=4)
        for xi, yi in zip(xb, ys):
            dy = (-0.32 if xi == 1 else -0.22) if arm == "PV_Add_Tree_37F" else ((0.42 if xi == 1 else 0.14) if arm == "Full_Env_Tree_37F" else 0.16)
            ax.text(xi, yi + dy, f"{yi:.2f}", ha="center", va="bottom" if dy > 0 else "top", fontsize=5.7, color=clr)
    ax.annotate("+1.16 kW LSO\ncontrast", xy=(2.0, 11.65), xytext=(1.18, 11.82),
                arrowprops=dict(arrowstyle="->", color=PAL["rust"], lw=0.9), fontsize=5.8, color=PAL["rust"])
    ax.set_xticks(xb); ax.set_xticklabels(["Keep all 97\n(11 co-sub)", "Drop 11 diff-sub\n(5 seeds, n = 86)", "Drop 11 co-sub\n(LSO, n = 86)"], fontsize=5.8)
    ax.set_xlim(-0.32, 2.35); ax.set_ylim(9.1, 12.55)
    ax.set_ylabel("High-PV test $P_{\\mathrm{mean}}$ RMSE (kW)")
    ax.set_title("Co-substation leakage control (n = 86, 37F)")
    ax.legend(loc="upper left", fontsize=5.6)

    # ---- Panel c: Per-feeder extrapolation across PV density support ----
    ax = fig.add_subplot(gs[1, 0]); panel_lbl(ax, "c")
    diff_f, ratio_f = pf["delta_A3PlusG_vs_Treutlein"].values, pf["pv_ratio_to_train_max"].values
    ax.scatter(ratio_f, diff_f, c=[PAL["teal"] if v < 0 else PAL["rust"] for v in diff_f], s=18, alpha=0.85, edgecolor="none")
    ax.axhline(0, color="#333333", linestyle="--", linewidth=0.75)
    ax.axvline(1.0, color=PAL["slate"], linestyle=":", linewidth=0.75)
    z = np.polyfit(ratio_f, diff_f, 1); xr = np.linspace(ratio_f.min(), ratio_f.max(), 50)
    ax.plot(xr, np.polyval(z, xr), color=PAL["dark"], linewidth=1.0)
    rho_ex, p_ex = spearmanr(ratio_f, diff_f); n_win = int((diff_f < 0).sum())
    rho_str = f"{rho_ex:.2f}".replace("-", "\u2212")
    ax.text(0.98, 0.96,
            f"Lower RMSE on {n_win}/49 feeders ($\\rho$ = {rho_str}, $P$ = {p_ex:.3f})\n"
            f"2-yr PV/HU > train max: {supp.loc['pv_per_hu','test_frac_gt_train_max']*100:.1f}% hrs",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.5)
    ax.set_xlabel("Test $T_0$ PV/HU / initial train cutoff (0.651 kW HU$^{-1}$)")
    ax.set_ylabel("$\\Delta$RMSE: Residual − 31F (kW)")
    ax.set_title("Per-feeder extrapolation across PV density support")

    # ---- Panel d: High-HP overall vs. Peak-P95 trade-off ----
    ax = fig.add_subplot(gs[1, 1]); panel_lbl(ax, "d")
    p2b_ov = eq3[eq3["protocol"] == "P2b_HighHP_LSO"].set_index("arm")
    arms_d = [
        ("Direct_Tree_37F", "Direct\ntree", PAL["slate"]),
        ("PV_Add_Tree_37F", "PV+HU\nresidual", PAL["teal"]),
        ("Full_Env_Tree_37F", "Full-env\nresidual", PAL["blue"]),
        ("S0_Envelope_Only", "Linear\nfull-env", PAL["steel"]),
    ]
    xd, wd = np.arange(len(arms_d)), 0.34
    ov_vals = [p2b_ov.loc[a, "rmse"] for a, _, _ in arms_d]
    pk_vals = [p2b_ov.loc[a, "peak_p95_rmse"] for a, _, _ in arms_d]
    ax.bar(xd - wd / 2, ov_vals, width=wd * 0.9, color=PAL["teal"], alpha=0.88, label="Overall RMSE")
    ax.bar(xd + wd / 2, pk_vals, width=wd * 0.9, color=PAL["plum"], alpha=0.82, label="Peak-P95 RMSE")
    for i, (vo, vp) in enumerate(zip(ov_vals, pk_vals)):
        ax.text(i - wd / 2, vo + 0.5, f"{vo:.1f}", ha="center", va="bottom", fontsize=5.7, color="#0B7A63")
        ax.text(i + wd / 2, vp + 0.5, f"{vp:.1f}", ha="center", va="bottom", fontsize=5.7, color=PAL["plum"])
    r_ov = r8_ci[(r8_ci["experiment"] == "P2b_HighHP_Overall_RMSE") & (r8_ci["contrast"] == "Full_Env_37F_vs_PV_Add_37F")].iloc[0]
    r_pk = r8_ci[(r8_ci["experiment"] == "P2b_HighHP_PeakP95_RMSE") & (r8_ci["contrast"] == "Full_Env_37F_vs_PV_Add_37F")].iloc[0]
    ov_str = f"{r_ov['delta']:+.2f}".replace("-", "\u2212")
    pk_str = f"{r_pk['delta']:+.2f}".replace("-", "\u2212")
    ax.text(0.03, 0.97,
            f"Full-env vs PV+HU ($n$ = 37 subs):\n  Overall: {ov_str} kW ($P$ < 0.001)\n  Peak-P95: {pk_str} kW ($P$ = {r_pk['p_boot']:.3f})",
            transform=ax.transAxes, va="top", ha="left", fontsize=5.5)
    ax.set_xticks(xd); ax.set_xticklabels([a[1] for a in arms_d], fontsize=5.7)
    ax.set_ylim(0, 43.0); ax.set_ylabel("High-HP LSO $P_{\\mathrm{mean}}$ RMSE (kW)")
    ax.set_title("High-HP overall vs. Peak-P95 trade-off (37F)")
    ax.legend(loc="upper right", fontsize=5.5)

    pdf_p = FIG_V37 / "fig3_v37_model_transfer_and_mechanism.pdf"
    png_p = FIG_V37 / "fig3_v37_model_transfer_and_mechanism.png"
    fig.savefig(pdf_p, format="pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_p, format="png", dpi=600, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved: {pdf_p.name} ({pdf_p.stat().st_size/1024:.1f} KB), {png_p.name} ({png_p.stat().st_size/1024:.1f} KB)")


def main() -> None:
    # 1. Copy unchanged figs 2, 4, 5, 6 from figures_v36 -> figures_v37
    for stem in [
        "fig2_v36_fleet_substation_audit",
        "fig4_v36_stage1_dominance_and_endpoints",
        "fig5_v36_stage2_screening_and_confirmations",
        "fig6_v36_unified_exp4_staleness",
    ]:
        for ext in [".pdf", ".png"]:
            src = FIG_V36 / f"{stem}{ext}"
            dst = FIG_V37 / f"{stem.replace('_v36_', '_v37_')}{ext}"
            shutil.copy2(src, dst)
    print("Copied figs 2, 4, 5, 6 to figures_v37/")

    # 2. Regenerate Fig. 1 (v37)
    expA = pd.read_csv(V36_DIR / "v36_expA_bilinear_interaction_ablation.csv")
    expA_dual = expA[expA["split"] == "Dual_LSO_HighPV49"].set_index("model")
    v34_boot = pd.read_csv(V34_DIR / "v34_cross_budget_substation_bootstrap.csv")
    v34_s2 = pd.read_csv(V34_DIR / "v34_stage2_discrimination_and_persistence.csv")
    v34_sw_s2 = pd.read_csv(V34_DIR / "v34_tier3_swapped_year_stage2.csv").set_index("scorer")
    v34_alpha = pd.read_csv(V34_DIR / "v34_alpha_sweep_frontier.csv")

    b28 = v34_boot[(v34_boot["roster_rule"] == "T0_Weighted_25f_75p99") & (v34_boot["budget_K"] == 28)].iloc[0]
    metrics = {
        "dom_28": 100.0 * float(b28["prob_weak_3metric_dom_vs_cap"]),
        "s80_28": 100.0 * float(b28["prob_weak_3metric_dom_sub80"]),
        "sw_lin": int(v34_sw_s2.loc["Linear_S0", "con_tot_fa_days"]),
        "sw_pva": int(v34_sw_s2.loc["PV_Add_30F", "con_tot_fa_days"]),
        "sw_fe": int(v34_sw_s2.loc["Full_Env_30F", "con_tot_fa_days"]),
    }

    with tempfile.TemporaryDirectory() as td:
        p1_r = Path(td) / "fig1_proof.svg"
        build_fig1_mpl_proof(expA_dual, v34_alpha, v34_s2, p1_r)
        sanitize_mpl_svg_for_inline(p1_r, "v37r")
        out_svg = FIG_V37 / "fig1_v37_pipeline_overview.svg"
        out_pdf = FIG_V37 / "fig1_v37_pipeline_overview.pdf"
        out_png = FIG_V37 / "fig1_v37_pipeline_overview.png"
        w1, h1 = build_fig1_v37(metrics, p1_r, out_svg)
        render_svg_to_pdf_and_png(out_svg, w1, h1, out_pdf, out_png)
        print(f"Saved: {out_pdf.name} ({out_pdf.stat().st_size/1024:.1f} KB), {out_png.name} ({out_png.stat().st_size/1024:.1f} KB)")

    # 3. Regenerate Fig. 3 (v37)
    make_fig3_v37()


if __name__ == "__main__":
    main()
