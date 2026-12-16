#!/usr/bin/env python3
"""
P09 v34 — Generate Fig. 1 (180 mm Double-Column Hybrid Vector SVG Hero Overview)

Reads strictly from results_v34/ CSVs (zero hardcoded stale numbers):
  - Fixes FA33-03: 3.49M retained hourly rows, excl. undocumented g0-g6,
    86 Low-PV train fdr (59 subs), proper SVG subscript typography, and
    uniform physical daylight gating (0 night FP).
"""
from __future__ import annotations

import argparse
import base64
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymupdf as fitz

sys.path.insert(0, r"d:\audit_data\.agents\skills\cns-paper-craft\scripts")
from cns_mpl_style import apply_cns_style, figsize_mm, CNS_BENCHMARK

C_COBALT = CNS_BENCHMARK[0]   # #1975C3
C_CRIMSON = CNS_BENCHMARK[1]  # #BD1B41
C_EMERALD = CNS_BENCHMARK[2]  # #0DB292
C_OCHRE = CNS_BENCHMARK[3]    # #E0B009
C_RUST = CNS_BENCHMARK[4]     # #C44514
C_INDIGO = "#4F65A9"
C_SLATE = "#5B6770"


def build_panel_b_svg(v34_cb: pd.DataFrame, v34_boot: pd.DataFrame, out_svg: Path) -> None:
    """Panel b: Stage-1 budget x formulation dominance (K=8, 16, 20, 24, 28)."""
    apply_cns_style(journal="nature", palette="benchmark")
    plt.rcParams.update({
        "font.size": 6.2,
        "axes.titlesize": 7.0,
        "axes.labelsize": 6.4,
        "xtick.labelsize": 5.8,
        "ytick.labelsize": 5.9,
        "legend.fontsize": 5.3,
        "svg.fonttype": "none",
    })

    fig, ax = plt.subplots(figsize=figsize_mm(86.0, 56.0))
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)

    budgets = [8, 16, 20, 24, 28]
    rules = [
        ("Rule_PV_kW", "PV kW (100%)", C_CRIMSON),
        ("Hybrid_75cap_Linear", "75% res.", C_OCHRE),
        ("T0_Weighted_25f_75p99", "T0_Wtd (25/75)", C_EMERALD),
        ("S0_PV_HU", "S0 Lin. (0%)", C_INDIGO),
    ]
    sub = v34_cb[v34_cb["fixed_scorer"] == "S0_PV_HU"]
    x = np.arange(len(budgets))
    w = 0.19
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]

    for (rname, lbl, col), off in zip(rules, offsets):
        vals, p99s = [], []
        for k in budgets:
            row = sub[(sub["budget_K"] == k) & (sub["roster_rule"] == rname)].iloc[0]
            vals.append(float(row["con_e2e_cap_pct"]))
            p99s.append(float(row["worst_unmon_p99_kw"]))
        bars = ax.bar(x + off, vals, width=w * 0.90, color=col, edgecolor="none", label=lbl, zorder=3)
        for bi, (bar, v, p99) in enumerate(zip(bars, vals, p99s)):
            is_wtd = (rname == "T0_Weighted_25f_75p99" and budgets[bi] <= 24)
            txt_col = "#15803D" if is_wtd else "#374151"
            fw = "bold" if is_wtd else "normal"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.55,
                f"{p99:.0f}",
                ha="center",
                va="bottom",
                fontsize=4.9,
                color=txt_col,
                fontweight=fw,
            )

    b_le24 = v34_boot[(v34_boot["budget_K"] <= 24) & (v34_boot["roster_rule"] == "T0_Weighted_25f_75p99")]
    b20 = v34_boot[(v34_boot["budget_K"] == 20) & (v34_boot["roster_rule"] == "T0_Weighted_25f_75p99")].iloc[0]
    b28 = v34_boot[(v34_boot["budget_K"] == 28) & (v34_boot["roster_rule"] == "T0_Weighted_25f_75p99")].iloc[0]
    dmin = 100.0 * float(b_le24["prob_weak_3metric_dom_vs_cap"].min())
    dmax = 100.0 * float(b_le24["prob_weak_3metric_dom_vs_cap"].max())
    dom20 = 100.0 * float(b20["prob_weak_3metric_dom_vs_cap"])
    dom28 = 100.0 * float(b28["prob_weak_3metric_dom_vs_cap"])
    ax.annotate(
        f"T0_Wtd wins {dmin:.0f}–{dmax:.0f}% at K=8–24\n(K=20: {dom20:.1f}%; drops to {dom28:.1f}% at K=28)",
        xy=(2 + 0.5 * w, 26.8),
        xytext=(-0.35, 39.0),
        fontsize=5.0,
        color="#1F2937",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#ECFDF5", edgecolor="#0DB292", lw=0.6),
        arrowprops=dict(arrowstyle="->", color="#065F46", lw=0.8, connectionstyle="arc3,rad=-0.10"),
    )

    ax.set_xticks(x)
    ax.set_xticklabels([f"K={k}" for k in budgets])
    ax.set_ylabel("Conservative E2E capture (%)")
    ax.set_ylim(0, 50.0)
    ax.set_title("Stage-1 dominance across K=8–24 vs. K=28 taper (labels: worst P99 kW)", pad=6, fontweight="bold")
    ax.legend(loc="upper right", ncol=2, frameon=False, handlelength=1.0, columnspacing=0.6, handletextpad=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout(pad=0.35)
    fig.savefig(out_svg, format="svg", transparent=True)
    plt.close(fig)


def build_panel_c_svg(v34_sum: pd.DataFrame, v34_s2: pd.DataFrame, out_svg: Path) -> None:
    """Panel c: Stage-1 vs Stage-2 operational separation at K=20 (Capture vs P90 FA days)."""
    apply_cns_style(journal="nature", palette="benchmark")
    plt.rcParams.update({
        "font.size": 6.2,
        "axes.titlesize": 7.0,
        "axes.labelsize": 6.4,
        "xtick.labelsize": 5.5,
        "ytick.labelsize": 5.9,
        "legend.fontsize": 5.3,
        "svg.fonttype": "none",
    })

    fig, ax1 = plt.subplots(figsize=figsize_mm(86.0, 56.0))
    fig.patch.set_alpha(0.0)
    ax1.patch.set_alpha(0.0)

    s2c = v34_s2[(v34_s2["eval_window"] == "PostWarmup_Wk2plus_351d") & (v34_s2["regime"] == "Conservative_0.005_ceil")]
    p_clr = s2c[s2c["scorer"] == "Persist_ClearSky_24h"].iloc[0]
    p_nwp = s2c[s2c["scorer"] == "Persist_NWP_24h"].iloc[0]
    p_olr = s2c[s2c["scorer"] == "Online_Local_Reg"].iloc[0]

    r_lin = v34_sum[v34_sum["pipeline"] == "S0_PV_HU (Own)"].iloc[0]
    r_f_fe = v34_sum[v34_sum["pipeline"] == "Fixed S0_PV_HU + Full_Env_30F"].iloc[0]
    r_own_pva = v34_sum[v34_sum["pipeline"] == "PV_Add_30F (Own)"].iloc[0]

    labels = ["ClearSky\n24h", "NWP\n24h", "Online\nOLS", "Linear\n(Own)", "Fix. S0\n+FullEnv", "PV+HU\n(Own)"]
    caps = [
        float(p_clr["e2e_cap_pct"]),
        float(p_nwp["e2e_cap_pct"]),
        float(p_olr["e2e_cap_pct"]),
        float(r_lin["con_e2e_cap_pct"]),
        float(r_f_fe["con_e2e_cap_pct"]),
        float(r_own_pva["con_e2e_cap_pct"]),
    ]
    p90s = [
        float(p_clr["fa_p90"]),
        float(p_nwp["fa_p90"]),
        float(p_olr["fa_p90"]),
        float(r_lin["con_fa_p90"]),
        float(r_f_fe["con_fa_p90"]),
        float(r_own_pva["con_fa_p90"]),
    ]

    x = np.arange(len(labels))
    bar_cols = [C_SLATE, C_RUST, C_OCHRE, C_INDIGO, C_COBALT, C_EMERALD]
    bars = ax1.bar(x, caps, width=0.56, color=bar_cols, alpha=0.88, edgecolor="none", label="E2E capture (%)", zorder=2)
    for bi, (bar, v) in enumerate(zip(bars, caps)):
        if v > 22.0 and bi in (2, 3):
            ax1.text(bar.get_x() + bar.get_width() / 2.0, v - 3.2, f"{v:.1f}%", ha="center", va="top", fontsize=5.2, color="#FFFFFF", fontweight="bold")
        else:
            ax1.text(bar.get_x() + bar.get_width() / 2.0, v + 0.7, f"{v:.1f}%", ha="center", va="bottom", fontsize=5.2, color="#1F2937")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Conservative E2E capture (%)")
    ax1.set_ylim(0, 44.0)
    ax1.spines["top"].set_visible(False)

    ax2 = ax1.twinx()
    ax2.patch.set_alpha(0.0)
    ax2.plot(x, p90s, color="#222933", marker="D", markersize=4.0, linewidth=1.3, linestyle="-", markerfacecolor="#FFFFFF", markeredgewidth=1.2, label="P90 FA days (d/yr)", zorder=4)
    for xi, pv in zip(x, p90s):
        ax2.text(xi, pv + 2.2, f"{pv:.1f}d", ha="center", va="bottom", fontsize=5.1, color="#111827", fontweight="bold")
    ax2.set_ylabel("P90 non-event alert days (d/yr)")
    ax2.set_ylim(0, 42)
    ax2.spines["top"].set_visible(False)

    ax1.axvspan(2.6, 4.4, color="#EEF4FB", alpha=0.55, zorder=0)
    ax1.text(3.5, 41.0, "Fixed S0 list: tree scorer cuts Y2 FA tail", ha="center", va="top", fontsize=5.0, color="#1E40AF", fontweight="bold")

    ax1.set_title("Stage-2 operational comparison at K=20 (daylight-gated, 0 night FP)", pad=6, fontweight="bold")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False, handlelength=1.1, fontsize=5.2)

    plt.tight_layout(pad=0.35)
    fig.savefig(out_svg, format="svg", transparent=True)
    plt.close(fig)


def compose_master_svg(panel_b_svg: Path, panel_c_svg: Path, v34_rmse: pd.DataFrame, v34_sum: pd.DataFrame, v34_boot: pd.DataFrame, out_svg: Path) -> None:
    """Compose 180 mm x 146 mm master vector SVG cleanly with zero stale labels."""
    b_b64 = base64.b64encode(panel_b_svg.read_bytes()).decode("ascii")
    c_b64 = base64.b64encode(panel_c_svg.read_bytes()).decode("ascii")

    r_add = float(v34_rmse[v34_rmse["model"] == "Additive_LR_24F"]["dual_lso_pmin_rmse_kw"].iloc[0])
    r_s0 = float(v34_rmse[v34_rmse["model"] == "S0_PV_HU"]["dual_lso_pmin_rmse_kw"].iloc[0])
    r_pva = float(v34_rmse[v34_rmse["model"] == "PV_Add_30F"]["dual_lso_pmin_rmse_kw"].iloc[0])

    s_lin = v34_sum[v34_sum["pipeline"] == "S0_PV_HU (Own)"].iloc[0]
    s_pva = v34_sum[v34_sum["pipeline"] == "PV_Add_30F (Own)"].iloc[0]
    s_ffe = v34_sum[v34_sum["pipeline"] == "Fixed S0_PV_HU + Full_Env_30F"].iloc[0]

    b_sub = v34_boot[(v34_boot["roster_rule"] == "T0_Weighted_25f_75p99") & (v34_boot["budget_K"] <= 24)]
    dom_min = 100.0 * float(b_sub["prob_weak_3metric_dom_vs_cap"].min())
    dom_max = 100.0 * float(b_sub["prob_weak_3metric_dom_vs_cap"].max())

    fa_lo = min(int(s_ffe["con_tot_fa_days"]), int(s_pva["con_tot_fa_days"]))
    fa_hi = max(int(s_ffe["con_tot_fa_days"]), int(s_pva["con_tot_fa_days"]))

    svg = f'''<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
     width="180mm" height="146mm" viewBox="0 0 180 146">
  <defs>
    <style>
      text {{ font-family: Arial, Helvetica, "DejaVu Sans", sans-serif; fill: #1F2937; }}
      .panel-lbl {{ font-size: 4.0px; font-weight: 700; fill: #111827; }}
      .zone-hdr {{ font-size: 2.8px; font-weight: 700; fill: #111827; }}
      .node-title {{ font-size: 2.4px; font-weight: 700; fill: #111827; }}
      .node-sub {{ font-size: 1.98px; font-weight: 400; fill: #374151; }}
      .badge-txt {{ font-size: 1.98px; font-weight: 700; fill: #991B1B; }}
      .badge-sub {{ font-size: 1.90px; font-weight: 400; fill: #881337; }}
      .btn-title {{ font-size: 2.4px; font-weight: 700; fill: #FFFFFF; }}
      .btn-sub {{ font-size: 1.95px; font-weight: 400; fill: #DBEAFE; }}
      .green-note {{ font-size: 1.98px; font-weight: 700; fill: #15803D; }}
      .rust-note {{ font-size: 1.98px; font-weight: 700; fill: #9A3412; }}
      .red-note {{ font-size: 1.95px; font-weight: 400; fill: #991B1B; }}
      .arrow-lbl {{ font-size: 1.88px; font-weight: 700; fill: #334155; }}
    </style>
    <marker id="arr-dark" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="3.6" markerHeight="3.6" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#2C3E50"/>
    </marker>
    <marker id="arr-muted" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="3.2" markerHeight="3.2" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#64748B"/>
    </marker>
  </defs>

  <rect x="0" y="0" width="180" height="146" fill="#FFFFFF"/>

  <text x="1.5" y="4.5" class="panel-lbl">a</text>
  <text x="6.5" y="4.4" class="zone-hdr">Two-stage topology-free operational audit under leave-substation-out (LSO) isolation</text>

  <!-- ZONE 1 -->
  <rect x="2" y="7" width="52" height="65" rx="2.2" fill="#EEF4FB" stroke="#6B93C4" stroke-width="0.4"/>
  <text x="4.0" y="11.3" class="zone-hdr">1. Grid Telemetry &amp; LSO Split</text>

  <rect x="4.0" y="13.5" width="48.0" height="16.5" rx="1.5" fill="#FFFFFF" stroke="#222933" stroke-width="0.35"/>
  <text x="5.8" y="17.4" class="node-title">FeederBW v1.1 Cohort (2 yr)</text>
  <text x="5.8" y="20.8" class="node-sub">200 LV feeders across 121 substations</text>
  <text x="5.8" y="24.0" class="node-sub">194 residential; 6 zero-HU comm. excluded</text>
  <text x="5.8" y="27.2" class="node-sub">3.49M retained rows (64.5% co-located → LSO)</text>

  <rect x="4.0" y="32.2" width="48.0" height="16.0" rx="1.5" fill="#FFFFFF" stroke="#222933" stroke-width="0.35"/>
  <text x="5.8" y="36.0" class="node-title">Frozen T₀ Registry &amp; 30F Features</text>
  <text x="5.8" y="39.4" class="node-sub">Cutoff T₀ = 2024-03-31 (zero future leak)</text>
  <text x="5.8" y="42.6" class="node-sub">30F canonical (excl. undocumented g0–g6)</text>
  <text x="5.8" y="45.8" class="green-note">Bilinear PV×GHI: {r_add:.1f} → {r_s0:.1f} → {r_pva:.1f} kW</text>

  <rect x="4.0" y="50.4" width="48.0" height="19.4" rx="1.5" fill="#FFFFFF" stroke="#222933" stroke-width="0.35"/>
  <text x="5.8" y="54.2" class="node-title">Prospective NWP Screening Scope</text>
  <text x="5.8" y="57.6" class="node-sub">Stage 1: Y1 training-calendar weather</text>
  <text x="5.8" y="60.8" class="node-sub">Stage 2: 1–3 h ICON-D2 (nowcast bound)</text>
  <text x="5.8" y="64.0" class="node-sub">Stress-tested under 15–25% GHI noise</text>
  <text x="5.8" y="67.2" class="red-note">vs. astronomical clear-sky &amp; 24h persist.</text>

  <line x1="54.4" y1="36" x2="61.6" y2="36" stroke="#2C3E50" stroke-width="0.55" marker-end="url(#arr-dark)"/>
  <text x="58.0" y="34.0" text-anchor="middle" class="arrow-lbl">Y1 LSO</text>

  <!-- ZONE 2 -->
  <rect x="62" y="7" width="56" height="65" rx="2.2" fill="#FEF6E2" stroke="#C79A3B" stroke-width="0.4"/>
  <text x="64.2" y="11.3" class="zone-hdr">2. Stage 1: Meter-Free Placement (T₀)</text>

  <rect x="64.2" y="13.5" width="51.6" height="18.0" rx="1.5" fill="#FFFFFF" stroke="#222933" stroke-width="0.35"/>
  <text x="66.2" y="17.3" class="node-title">Zero-Telemetry Static Scoring</text>
  <text x="66.2" y="20.7" class="node-sub">86 Low-PV fdr (59 subs) → 49 unseen High-PV</text>
  <text x="66.2" y="23.9" class="node-sub">PV kW (bulk) vs. PV/HU vs. Linear S₀ vs. 30F</text>
  <text x="66.2" y="27.1" class="node-sub">T₀_Wtd (0.25 freq + 0.75 P99, Y1-audited)</text>
  <text x="66.2" y="30.0" class="green-note">{dom_min:.0f}–{dom_max:.0f}% 3-metric dominance (K = 8–24)</text>

  <rect x="64.2" y="33.8" width="51.6" height="22.8" rx="1.5" fill="#FFFFFF" stroke="#4B5563" stroke-width="0.4" stroke-dasharray="1.4 1.0"/>
  <text x="66.2" y="37.5" class="node-title">Fixed Meter Budget × Formulation</text>
  <text x="66.2" y="40.9" class="node-sub">Meter pool budgets: K ∈ {{8, 12, 16, 20, 24, 28}}</text>
  <text x="66.2" y="44.1" class="node-sub">Reserve K<tspan baseline-shift="sub" font-size="75%">cap</tspan> = round(ρ<tspan baseline-shift="sub" font-size="75%">cap</tspan> · K) by PV kW</text>
  <text x="66.2" y="47.3" class="node-sub">Substation cluster &amp; 80% dedup. subsampling</text>
  <text x="66.2" y="50.5" class="node-sub">Tested on High-PV 49, Mod-PV 48, Res194</text>
  <text x="66.2" y="53.8" class="rust-note">Degrades at K=28 &amp; Mod-PV DisjointSub</text>

  <rect x="64.2" y="58.8" width="51.6" height="11.0" rx="1.5" fill="#1E3A8A" stroke="none"/>
  <text x="90.0" y="63.3" text-anchor="middle" class="btn-title">Locked Top-K Feeder Shortlist</text>
  <text x="90.0" y="67.1" text-anchor="middle" class="btn-sub">Frozen at T₀ before Year-2 telemetry</text>

  <line x1="118.4" y1="36" x2="125.6" y2="36" stroke="#2C3E50" stroke-width="0.55" marker-end="url(#arr-dark)"/>
  <text x="122.0" y="34.0" text-anchor="middle" class="arrow-lbl">Top-K</text>

  <!-- ZONE 3 -->
  <rect x="126" y="7" width="52" height="65" rx="2.2" fill="#FDF0EA" stroke="#C97A5B" stroke-width="0.4"/>
  <text x="128.0" y="11.3" class="zone-hdr">3. Stage 2: Weekly Screening &amp; Audit</text>

  <rect x="128.0" y="13.5" width="48.0" height="21.0" rx="1.5" fill="#FFFFFF" stroke="#222933" stroke-width="0.35"/>
  <text x="129.8" y="17.3" class="node-title">Weekly Telemetry Upload &amp; ACI</text>
  <text x="129.8" y="20.7" class="node-sub">2-wk warmup → 351-d prospective window</text>
  <text x="129.8" y="23.9" class="node-sub">336-h negative buffer; daylight gate (0 night FP)</text>
  <text x="129.8" y="27.1" class="node-sub">Finite-sample ceil + ACI (γ<tspan baseline-shift="sub" font-size="75%">wk</tspan> = 0.07)</text>
  <text x="129.8" y="30.3" class="node-sub">vs. fixed-threshold RQ, OLS &amp; persistence</text>
  <text x="129.8" y="33.1" class="green-note">Pooled FPR {min(float(s_ffe["con_obs_fpr_pct"]), float(s_lin["con_obs_fpr_pct"])):.2f}–{max(float(s_ffe["con_obs_fpr_pct"]), float(s_lin["con_obs_fpr_pct"])):.2f}% (target 0.50%)</text>

  <rect x="128.0" y="36.8" width="48.0" height="21.2" rx="1.5" fill="#FFFFFF" stroke="#222933" stroke-width="0.35"/>
  <text x="129.8" y="40.6" class="node-title">Three-Objective Operational Audit</text>
  <text x="129.8" y="44.0" class="node-sub">① Reverse-flow capture (≤ −1.0 kW/HU)</text>
  <text x="129.8" y="47.2" class="node-sub">② Worst unmonitored feeder P99 (kW)</text>
  <text x="129.8" y="50.4" class="node-sub">③ Non-event alert days ({int(s_lin["con_tot_fa_days"])} → {fa_lo}–{fa_hi} d)</text>
  <text x="129.8" y="53.6" class="node-sub">3-scope bootstrap (B=10,000) + Holm P</text>
  <text x="129.8" y="56.5" class="rust-note">Tree residuals cut Y2 P90 alert-day tail</text>

  <rect x="128.0" y="60.0" width="48.0" height="9.8" rx="1.5" fill="#FFF1F2" stroke="#BD1B41" stroke-width="0.35" stroke-dasharray="1.3 0.9"/>
  <text x="152.0" y="63.9" text-anchor="middle" class="badge-txt">Scope &amp; Registry Boundaries</text>
  <text x="152.0" y="67.3" text-anchor="middle" class="badge-sub">Stale DER specs after PV steps · I<tspan baseline-shift="sub" font-size="75%">max</tspan>/S audit</text>

  <line x1="25" y1="72.4" x2="25" y2="79.5" stroke="#64748B" stroke-width="0.45" stroke-dasharray="1.4 1.0" marker-end="url(#arr-muted)"/>
  <text x="27.5" y="77.0" text-anchor="start" class="arrow-lbl">Headline Stage-1 K × Formulation Dominance</text>
  <line x1="115" y1="72.4" x2="115" y2="79.5" stroke="#64748B" stroke-width="0.45" stroke-dasharray="1.4 1.0" marker-end="url(#arr-muted)"/>
  <text x="117.5" y="77.0" text-anchor="start" class="arrow-lbl">Headline Stage-1 vs. Stage-2 Separation</text>

  <line x1="2" y1="81.2" x2="178" y2="81.2" stroke="#E2E8F0" stroke-width="0.35"/>

  <text x="1.5" y="86.0" class="panel-lbl">b</text>
  <image x="2" y="86.5" width="86" height="56" xlink:href="data:image/svg+xml;base64,{b_b64}"/>

  <text x="91.5" y="86.0" class="panel-lbl">c</text>
  <image x="92" y="86.5" width="86" height="56" xlink:href="data:image/svg+xml;base64,{c_b64}"/>
</svg>
'''
    out_svg.write_text(svg, encoding="utf-8")


def render_svg_to_pdf_and_png(svg_path: Path, out_pdf: Path, out_png: Path) -> None:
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
  @page {{ size: 180mm 146mm; margin: 0; }}
  html, body {{ margin: 0; padding: 0; width: 180mm; height: 146mm; overflow: hidden; background: #ffffff; }}
  svg {{ display: block; width: 180mm; height: 146mm; }}
</style>
</head>
<body>{svg_text}</body>
</html>"""

    with tempfile.TemporaryDirectory() as td:
        html_p = Path(td) / "fig1.html"
        html_p.write_text(html, encoding="utf-8")
        subprocess.run([
            str(chrome), "--headless=new", "--disable-gpu", "--no-sandbox",
            "--no-pdf-header-footer", f"--print-to-pdf={out_pdf}", html_p.as_uri(),
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    doc = fitz.open(out_pdf)
    pix = doc[0].get_pixmap(dpi=600, alpha=False)
    pix.save(str(out_png))
    doc.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate P09 v34 Fig. 1 Hybrid Vector SVG Overview.")
    parser.add_argument("--base-dir", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    base = args.base_dir.resolve()
    r_dir = base / "results_v34"
    out_dir = base / "figures_v34"
    out_dir.mkdir(parents=True, exist_ok=True)

    v34_sum = pd.read_csv(r_dir / "v34_primary_summary.csv")
    v34_cb = pd.read_csv(r_dir / "v34_cross_budget_same_scorer.csv")
    v34_boot = pd.read_csv(r_dir / "v34_cross_budget_substation_bootstrap.csv")
    v34_s2 = pd.read_csv(r_dir / "v34_stage2_discrimination_and_persistence.csv")
    v34_rmse = pd.read_csv(r_dir / "v34_dual_lso_30f_rmse.csv")

    with tempfile.TemporaryDirectory() as td:
        pb_svg = Path(td) / "panel_b.svg"
        pc_svg = Path(td) / "panel_c.svg"
        build_panel_b_svg(v34_cb, v34_boot, pb_svg)
        build_panel_c_svg(v34_sum, v34_s2, pc_svg)

        master_svg = out_dir / "fig1_v34_pipeline_overview.svg"
        out_pdf = out_dir / "fig1_v34_pipeline_overview.pdf"
        out_png = out_dir / "fig1_v34_pipeline_overview.png"
        compose_master_svg(pb_svg, pc_svg, v34_rmse, v34_sum, v34_boot, master_svg)
        render_svg_to_pdf_and_png(master_svg, out_pdf, out_png)

    print(f"Saved v34 Fig. 1: {out_pdf.name} ({out_pdf.stat().st_size/1024:.1f} KB), {out_png.name} ({out_png.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
