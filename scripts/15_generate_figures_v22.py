#!/usr/bin/env python3
"""
P09 (FeederBW v1.1 — 200 German LV Feeders, 121 Substations, Full 24h)
Generate 5 CNS-calibrated double-column (180 mm) vector PDF + 600 DPI PNG figures
for main_v22.tex (*Communications Engineering* / Nature Sister OA style):
  - Arial / Helvetica sans-serif typography (>= 6.0 pt at 180 mm print width)
  - Open top/right spines (0.65 pt), ZERO gridlines, frameless legends
  - Lowercase bold panel labels (a, b, c, d, e, f)
  - 100% relative paths (works identically from repo root or repro_package_v22/)
"""

import argparse
import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import spearmanr

parser = argparse.ArgumentParser(description="Generate v22 CNS-styled figures from verified CSV tables.")
parser.add_argument("--base-dir", type=Path, default=Path(__file__).resolve().parent.parent)
parser.add_argument("--out-dir", type=Path, default=None)
args, _ = parser.parse_known_args()

BASE_DIR = args.base_dir.resolve()
TABLES_ROOT = (BASE_DIR / "tables") if (BASE_DIR / "tables" / "results_r10").exists() else BASE_DIR
R1_DIR = TABLES_ROOT / "results"
R2_DIR = TABLES_ROOT / "results_r2"
R3_DIR = TABLES_ROOT / "results_r3"
R4_DIR = TABLES_ROOT / "results_r4"
R5_DIR = TABLES_ROOT / "results_r5"
R6_DIR = TABLES_ROOT / "results_r6"
R7_DIR = TABLES_ROOT / "results_r7"
R8_DIR = TABLES_ROOT / "results_r8"
R9_DIR = TABLES_ROOT / "results_r9"
R10_DIR = TABLES_ROOT / "results_r10"
R13_DIR = TABLES_ROOT / "results_r13"
FIG_DIR = (args.out_dir or (BASE_DIR / "figures_v22")).resolve()
FIG_DIR.mkdir(parents=True, exist_ok=True)

DOUBLE_COL_IN = 180.0 / 25.4  # 7.087 inches exact Nature 2-column width

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 6.8,
    "axes.titlesize": 7.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.1,
    "xtick.labelsize": 6.3,
    "ytick.labelsize": 6.3,
    "legend.fontsize": 6.0,
    "legend.frameon": False,
    "mathtext.fontset": "stixsans",
    "axes.unicode_minus": True,
    "axes.linewidth": 0.65,
    "axes.edgecolor": "#222222",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "axes.grid": False,
    "lines.linewidth": 1.3,
    "lines.markersize": 4.0,
    "errorbar.capsize": 1.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 600,
})

PAL = {
    "blue": "#1975C3",      # Vivid Cobalt Blue (Full-env residual)
    "teal": "#0DB292",      # Emerald Teal (PV+HU residual)
    "crimson": "#BD1B41",   # Crimson Red (PV kW baseline)
    "gold": "#D99B00",      # Ochre Gold (PV/HU rule)
    "rust": "#C44514",      # Burnt Rust-Orange
    "plum": "#6C3483",      # Muted Plum (10+10 PV_Add hybrid)
    "lilac": "#9B59B6",     # Soft Violet (10+10 Linear simple hybrid)
    "steel": "#4F65A9",     # Medium Steel Blue (Pure linear PV+HU)
    "slate": "#566573",     # Charcoal Slate (Direct tree)
    "dark": "#222222",
}


def panel_lbl(ax, lbl, x=-0.13, y=1.05):
    ax.text(x, y, lbl, transform=ax.transAxes, fontsize=9.2, fontweight="bold",
            va="bottom", ha="left", color="#111111")


def save_fig(fig, stem):
    pdf_p = FIG_DIR / f"{stem}.pdf"
    png_p = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_p, format="pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_p, format="png", dpi=600, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved: {pdf_p.name} ({pdf_p.stat().st_size/1024:.1f} KB), {png_p.name} ({png_p.stat().st_size/1024:.1f} KB)")


def make_fig1():
    steps = pd.read_csv(R1_DIR / "audit_der_steps.csv")
    prof = pd.read_csv(R1_DIR / "audit_feeder_profiles.csv")
    sub = pd.read_csv(R3_DIR / "r3_substation_audit.csv")
    diag = pd.read_csv(R2_DIR / "r2_telemetry_physics_diagnostics.csv").set_index("metric")
    icon = pd.read_csv(R3_DIR / "r3_icon_d2_alignment_diag.csv")

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 4.9))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.34, hspace=0.42)

    # Panel a: Fleet DER Heterogeneity
    ax = fig.add_subplot(gs[0, 0]); panel_lbl(ax, "a")
    cols = [
        ("PV_systems_kW_end", "Rooftop PV", PAL["gold"]),
        ("storage_heaters_kW_end", "Storage heaters", PAL["plum"]),
        ("EV_chargers_kW_end", "EV chargers", PAL["blue"]),
        ("batteries_kW_end", "Batteries", PAL["teal"]),
        ("heat_pumps_kW_end", "Heat pumps", PAL["rust"]),
    ]
    for i, (col, lbl, clr) in enumerate(cols):
        q25, med, q75, p95 = np.percentile(steps[col].values, [25, 50, 75, 95])
        ax.barh(i, q75 - q25, left=q25, height=0.46, color=clr, alpha=0.30, edgecolor=clr, linewidth=0.9)
        ax.plot([q75, p95], [i, i], color=clr, linewidth=1.1)
        ax.plot([p95], [i], marker="|", markersize=6.5, color=clr, markeredgewidth=1.2)
        ax.scatter([med], [i], color=clr, s=22, zorder=5, edgecolor="white", linewidth=0.5)
        ax.text(p95 + 3.0, i, f"med {med:.1f} | P95 {p95:.1f}", va="center", ha="left", fontsize=5.9, color="#222222")
    ax.set_yticks(np.arange(len(cols))); ax.set_yticklabels([c[1] for c in cols]); ax.invert_yaxis()
    ax.set_xlim(0, 222); ax.set_xlabel("Installed capacity per feeder (kW)")
    ax.set_title("Fleet DER heterogeneity (n = 200 feeders)")

    # Panel b: Substation Sharing
    ax = fig.add_subplot(gs[0, 1]); panel_lbl(ax, "b")
    vc = sub["n_feeders"].value_counts().sort_index()
    xs, ys_sub = vc.index.values, vc.values
    ax.bar(xs, ys_sub, width=0.54, color=[PAL["slate"] if k == 1 else PAL["rust"] for k in xs], alpha=0.88)
    for x_i, ns, nf in zip(xs, ys_sub, xs * ys_sub):
        ax.text(x_i, ns + 1.2, f"{ns} subs\n({nf} fdr)", ha="center", va="bottom", fontsize=5.9,
                fontweight="bold" if x_i >= 2 else "normal")
    ax.set_xticks(xs); ax.set_xticklabels([f"{k} fdr" for k in xs]); ax.set_ylim(0, max(ys_sub) * 1.32)
    ax.set_ylabel("MV/LV substations (total = 121)")
    ax.set_title("Substation sharing (64.5% co-located)")
    ax.text(0.98, 0.94, "Multi-feeder subs: 50/121\nCo-located: 129/200 (64.5%)\nRetained hrs: 99.43%",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.9, color="#222222")

    # Panel c: PV Density vs Reverse Power Flow
    ax = fig.add_subplot(gs[1, 0]); panel_lbl(ax, "c")
    zero_hu = set(steps.loc[steps["housing_units_count_end"] == 0, "feeder"])
    m_z = prof["feeder"].isin(zero_hu)
    ax.scatter(prof.loc[~m_z, "pv_per_hu"], prof.loc[~m_z, "rev_frac"] * 100, s=15, alpha=0.75,
               color=PAL["blue"], edgecolor="none", label="Residential (n = 194)")
    ax.scatter(prof.loc[m_z, "pv_per_hu"], prof.loc[m_z, "rev_frac"] * 100, s=28, marker="D",
               color=PAL["crimson"], edgecolor="white", linewidth=0.4, zorder=6, label="Zero-HU commercial (n = 6)")
    rho, _ = spearmanr(prof["pv_per_hu"], prof["rev_frac"])
    ax.set_xscale("symlog", linthresh=0.5)
    ax.set_xlabel("PV density, PV / max(HU, 1) (kW HU$^{-1}$)")
    ax.set_ylabel("Reverse-flow hours, P < 0 (%)")
    ax.set_title("PV density governs reverse active power")
    ax.text(0.04, 0.96, f"Spearman $\\rho$ = +{rho:.3f} (n = 200)\n171/200 feeders exhibit P < 0",
            transform=ax.transAxes, va="top", ha="left", fontsize=5.9)
    ax.set_ylim(-1.8, 39.5)
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.80), handletextpad=0.25, fontsize=5.7)

    # Panel d: ICON-D2 Valid-Hour Alignment & Active-Power Proxy Limit
    ax = fig.add_subplot(gs[1, 1]); panel_lbl(ax, "d")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_linewidth(0.6)
    ax2.spines["right"].set_color(PAL["blue"])
    l1 = ax.plot(icon["hour_utc_int"], icon["mean_irr"], color=PAL["gold"], marker="o", markersize=2.8,
                 label="ICON-D2 valid-hr irr.")
    l2 = ax2.plot(icon["hour_utc_int"], icon["mean_p_kw"], color=PAL["blue"], marker="s", markersize=2.8,
                  label="Mean active power P")
    ax2.axhline(0, color=PAL["slate"], linestyle="--", linewidth=0.75)
    ax.set_xlim(0, 23); ax.set_xticks(range(0, 24, 4))
    ax.set_ylim(-35, 760); ax2.set_ylim(-3.5, 19.5)
    ax.set_xlabel("Valid hour of day (UTC, Jun–Aug)")
    ax.set_ylabel("Irradiance (W m$^{-2}$)", color="#9A6E00")
    ax2.set_ylabel("Fleet mean P (kW)", color=PAL["blue"])
    ax.set_title("Valid-hour alignment & phase-current limit")
    miss_i = float(diag.loc["top5_Imax_missed_by_top5_absP_frac", "value"]) * 100
    ax.text(0.03, 0.96, f"|P| misses {miss_i:.1f}% of\ntop-5% $I_{{\\max}}$ hours",
            transform=ax.transAxes, va="top", ha="left", fontsize=5.8, color="#222222")
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=5.8)

    save_fig(fig, "fig1_v22_fleet_substation_audit")


def make_fig2():
    dual = pd.read_csv(R7_DIR / "r7_dual_spacetime_rmse.csv")
    cosub = pd.read_csv(R4_DIR / "r4_cosub_3way_control.csv")
    supp = pd.read_csv(R4_DIR / "r4_support_audit.csv").set_index("feature")
    pf = pd.read_csv(R3_DIR / "r3_p2a_per_feeder_errors.csv")
    r8_ci = pd.read_csv(R8_DIR / "r8_exp4_and_p2b_paired_cis.csv")
    eq3 = pd.read_csv(R4_DIR / "r4_equal_feature_3arm.csv")

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 5.1))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.33, hspace=0.44)

    # Panel a: Dual Space+Time LSO
    ax = fig.add_subplot(gs[0, 0]); panel_lbl(ax, "a")
    tasks = [("p_mean_kw", "$P_{\\mathrm{mean}}$ (Y1 $\\to$ Y2)"), ("p_min_kw", "$P_{\\min}$ (Y1 $\\to$ Y2)")]
    arms_a = [
        ("Direct_37F", "Direct tree (37F)", PAL["slate"]),
        ("HU_Only_Add_37F", "HU-only + tree", PAL["gold"]),
        ("S0_PV_HU", "Pure linear PV+HU", PAL["steel"]),
        ("PV_Only_Add_37F", "PV-only + tree", "#66C4DD"),
        ("PV_Add_37F", "PV+HU residual", PAL["teal"]),
        ("Full_Env_37F", "Full-env residual", PAL["blue"]),
    ]
    xa, wa = np.arange(len(tasks)), 0.13
    for j, (arm, lbl, clr) in enumerate(arms_a):
        vals, lo, hi = [], [], []
        for tgt, _ in tasks:
            r = dual[(dual["target"] == tgt) & (dual["arm"] == arm)].iloc[0]
            vals.append(r["rmse"]); lo.append(r["rmse"] - r["sub_lo"]); hi.append(r["sub_hi"] - r["rmse"])
        offs = (j - (len(arms_a) - 1) / 2.0) * wa
        ax.bar(xa + offs, vals, width=wa * 0.88, color=clr, label=lbl)
        ax.errorbar(xa + offs, vals, yerr=[lo, hi], fmt="none", ecolor="#222222", elinewidth=0.7, capsize=1.6)
        for xi, v, h_err in zip(xa + offs, vals, hi):
            if arm in ("Direct_37F", "S0_PV_HU", "PV_Add_37F"):
                ax.text(xi, v + h_err + 0.25, f"{v:.1f}", ha="center", va="bottom", fontsize=5.7,
                        fontweight="bold" if arm == "PV_Add_37F" else "normal")
    ax.set_xticks(xa); ax.set_xticklabels([t[1] for t in tasks])
    ax.set_ylim(0, 26.2); ax.set_ylabel("RMSE (kW, 95% sub. CI)")
    ax.set_title("Dual space+time LSO (n = 43 unseen subs)")
    ax.legend(ncol=2, loc="upper left", fontsize=5.6, columnspacing=0.7, handlelength=1.0)

    # Panel b: 3-Way Co-Substation Subsampling Control
    ax = fig.add_subplot(gs[0, 1]); panel_lbl(ax, "b")
    arms_b = [
        ("Direct_Tree_37F", "Direct tree (37F)", PAL["rust"], "-o"),
        ("Full_Env_Tree_37F", "Full-env residual", PAL["blue"], "-s"),
        ("PV_Add_Tree_37F", "PV+HU residual", PAL["teal"], "-D"),
    ]
    xb = np.array([0, 1, 2])
    for arm, lbl, clr, fmt in arms_b:
        r_keep = cosub[(cosub["regime"] == "Keep_All_97_With11CoSub") & (cosub["arm"] == arm)].iloc[0]
        r_diff = cosub[(cosub["regime"].str.startswith("Drop_11_DiffSub")) & (cosub["arm"] == arm)]
        r_lso = cosub[(cosub["regime"] == "Drop_11_CoSub_LSO_86") & (cosub["arm"] == arm)].iloc[0]
        ys = [r_keep["rmse"], r_diff["rmse"].mean(), r_lso["rmse"]]
        ax.plot(xb, ys, fmt, color=clr, markersize=4.5, label=lbl)
        ax.scatter(np.full(len(r_diff), 1.0) + np.linspace(-0.04, 0.04, len(r_diff)), r_diff["rmse"].values,
                   color=clr, s=10, alpha=0.5, zorder=4)
        for xi, yi in zip(xb, ys):
            dy = -0.24 if arm == "PV_Add_Tree_37F" else (0.34 if arm == "Full_Env_Tree_37F" and xi == 1 else 0.14)
            ax.text(xi, yi + dy, f"{yi:.2f}", ha="center", va="bottom" if dy > 0 else "top", fontsize=5.8, color=clr)
    ax.annotate("+1.16 kW LSO\ncontrast", xy=(2.0, 11.65), xytext=(1.18, 11.82),
                arrowprops=dict(arrowstyle="->", color=PAL["rust"], lw=0.9), fontsize=5.9, color=PAL["rust"])
    ax.set_xticks(xb); ax.set_xticklabels(["Keep all 97\n(11 co-sub)", "Drop 11 diff-sub\n(5 seeds, n = 86)", "Drop 11 co-sub\n(LSO, n = 86)"], fontsize=6.0)
    ax.set_xlim(-0.32, 2.35); ax.set_ylim(9.1, 12.55)
    ax.set_ylabel("High-PV test RMSE (kW)")
    ax.set_title("Co-substation removal control (n = 86)")
    ax.legend(loc="upper left", fontsize=5.8)

    # Panel c: Extrapolation vs Support Shift
    ax = fig.add_subplot(gs[1, 0]); panel_lbl(ax, "c")
    diff_f, ratio_f = pf["delta_A3PlusG_vs_Treutlein"].values, pf["pv_ratio_to_train_max"].values
    ax.scatter(ratio_f, diff_f, c=[PAL["teal"] if v < 0 else PAL["rust"] for v in diff_f], s=18, alpha=0.85, edgecolor="none")
    ax.axhline(0, color="#333333", linestyle="--", linewidth=0.75)
    ax.axvline(1.0, color=PAL["slate"], linestyle=":", linewidth=0.75)
    z = np.polyfit(ratio_f, diff_f, 1); xr = np.linspace(ratio_f.min(), ratio_f.max(), 50)
    ax.plot(xr, np.polyval(z, xr), color=PAL["dark"], linewidth=1.0)
    rho_ex, p_ex = spearmanr(ratio_f, diff_f); n_win = int((diff_f < 0).sum())
    ax.text(0.98, 0.96,
            f"Lower RMSE on {n_win}/49 feeders ($\\rho$ = {rho_ex:.2f}, P = {p_ex:.3f})\n"
            f"2-yr PV/HU > train max: {supp.loc['pv_per_hu','test_frac_gt_train_max']*100:.1f}% hrs",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.6)
    ax.set_xlabel("Test T0 PV/HU / initial train cutoff (0.651 kW/HU)")
    ax.set_ylabel("$\\Delta$RMSE: Full-env 37F − B1 31F (kW)")
    ax.set_title("Per-feeder gain vs. PV density ratio (vs. B1 31F)")

    # Panel d: High-HP Overall vs Peak-P95 Paired Trade-off
    ax = fig.add_subplot(gs[1, 1]); panel_lbl(ax, "d")
    p2b_ov = eq3[eq3["protocol"] == "P2b_HighHP_LSO"].set_index("arm")
    arms_d = [
        ("Direct_Tree_37F", "Direct tree\n(37F)", PAL["slate"]),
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
        ax.text(i - wd / 2, vo + 0.5, f"{vo:.1f}", ha="center", va="bottom", fontsize=5.8, color="#0B7A63")
        ax.text(i + wd / 2, vp + 0.5, f"{vp:.1f}", ha="center", va="bottom", fontsize=5.8, color=PAL["plum"])
    r_ov = r8_ci[(r8_ci["experiment"] == "P2b_HighHP_Overall_RMSE") & (r8_ci["contrast"] == "Full_Env_37F_vs_PV_Add_37F")].iloc[0]
    r_pk = r8_ci[(r8_ci["experiment"] == "P2b_HighHP_PeakP95_RMSE") & (r8_ci["contrast"] == "Full_Env_37F_vs_PV_Add_37F")].iloc[0]
    ax.text(0.03, 0.97,
            f"Full-env vs PV+HU (n = 37 subs):\n"
            f"  Overall: {r_ov['delta']:+.2f} kW (P < 0.001)\n"
            f"  Peak-P95: {r_pk['delta']:+.2f} kW (P = {r_pk['p_boot']:.3f})",
            transform=ax.transAxes, va="top", ha="left", fontsize=5.7)
    ax.set_xticks(xd); ax.set_xticklabels([a[1] for a in arms_d], fontsize=6.0)
    ax.set_ylim(0, 43.0); ax.set_ylabel("High-HP LSO RMSE (kW)")
    ax.set_title("High-HP overall vs Peak-P95 trade-off")
    ax.legend(loc="upper right", fontsize=5.7)

    save_fig(fig, "fig2_v22_dual_spacetime_cosub")


def make_fig3():
    s10 = pd.read_csv(R10_DIR / "r10_hybrid_and_baseline_summary.csv")
    rep10 = pd.read_csv(R10_DIR / "r10_hybrid_budget_ratio_and_cohort_repro.csv")
    me9 = pd.read_csv(R9_DIR / "r9_multi_endpoint_e2e_stage1_stage2.csv")
    cut8 = pd.read_csv(R8_DIR / "r8_cutoff_cohort_sensitivity.csv")

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 5.5))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.34, hspace=0.48)

    # Panel a: Primary 30F Two-Objective Trade-Off at K=20 (r13_30f_primary_summary.csv)
    ax = fig.add_subplot(gs[0, 0]); panel_lbl(ax, "a")
    r13 = pd.read_csv(R13_DIR / "r13_30f_primary_summary.csv").set_index("pipeline")
    pts_a = [
        ("Rule_PV_kW + Linear_S0", "PV kW + Lin.", PAL["crimson"], "X", (5, -8), "left"),
        ("Rule_PV_kW + PV_Add_30F", "PV kW + 30F Res.", PAL["rust"], "v", (5, 3), "left"),
        ("Guardrail 10+10 (Linear) + Lin.", "10+10 Lin. (26.6%)", PAL["lilac"], "p", (-6, 8), "right"),
        ("Guardrail 10+10 (PV_Add_30F) + PV_Add_30F", "10+10 30F (25.6%)", PAL["plum"], "P", (-6, -7), "right"),
        ("S0_PV_HU (Own)", "Linear PV+HU", PAL["steel"], "d", (5, -10), "left"),
        ("Full_Env_30F (Own)", "Full-env 30F (29.6%)", PAL["blue"], "s", (6, 6), "left"),
        ("PV_Add_30F (Own)", "PV+HU 30F (30.5%)", PAL["teal"], "D", (0, 7), "center"),
        ("Rule_PV_per_HU + Linear_S0", "PV/HU (89.6 kW)", PAL["gold"], "^", (6, -3), "left"),
        ("Direct_30F (Own)", "Direct 30F\n(121.3 kW)", PAL["slate"], "o", (-6, -12), "right"),
    ]
    for p_nm, lbl, clr, mk, xyoff, ha_v in pts_a:
        x_p99 = r13.loc[p_nm, "worst_unmon_p99_kw"]
        y_con = r13.loc[p_nm, "con_e2e_cap_pct"]
        y_nom = r13.loc[p_nm, "nom_e2e_cap_pct"]
        ax.plot([x_p99, x_p99], [y_con, y_nom], color=clr, linewidth=0.85, alpha=0.45)
        ax.scatter([x_p99], [y_con], s=30, color=clr, marker=mk, zorder=6)
        ax.scatter([x_p99], [y_nom], s=18, facecolor="white", edgecolor=clr, marker=mk, linewidth=0.9, zorder=5)
        y_ref = y_nom if p_nm == "PV_Add_30F (Own)" else y_con
        ax.annotate(lbl, (x_p99, y_ref), xytext=xyoff, textcoords="offset points",
                    ha=ha_v, va="center", fontsize=5.1, color=clr, fontweight="bold" if "10+10" in lbl else "normal")
    ax.scatter([], [], s=24, color="#333333", marker="o", label="Conservative ($\\alpha$ = 0.005)")
    ax.scatter([], [], s=16, facecolor="white", edgecolor="#333333", marker="o", label="Nominal ($\\alpha$ = 1.0%)")
    ax.set_xlim(34, 132); ax.set_ylim(18.0, 43.2)
    ax.set_xlabel("Worst unmonitored feeder-head P99 export (kW)")
    ax.set_ylabel("End-to-end fleet-49 capture (%)")
    ax.set_title("Primary 30F K = 20 trade-off")
    ax.legend(loc="lower right", fontsize=5.4)

    # Panel b: Pre-Locked Budget & Disjoint Cohort Reproducibility (Item 2c)
    ax = fig.add_subplot(gs[0, 1]); panel_lbl(ax, "b")
    cohorts_b = [
        ("HighPV49_K16", "High-PV\n(K = 16)"),
        ("HighPV49_K20", "High-PV\n(K = 20)"),
        ("HighPV49_K24", "High-PV\n(K = 24)"),
        ("ModeratePV_48fdr_K20", "Mod.-PV 48\n(-0.5 kW/HU)"),
        ("Res194_5Fold_OOF_K16perFold", "Res194\n(5-fold)"),
    ]
    xb, wb = np.arange(len(cohorts_b)), 0.20

    def fetch_repro_bar(coh_k, arm_kind):
        sub_r = rep10[rep10["cohort"] == coh_k]
        if coh_k.startswith("HighPV49_"):
            if arm_kind == "PVkW":
                r = sub_r[(sub_r["rho_cap"] == 1.0) & (sub_r["family"] == "Hybrid_PVkW_plus_LinearS0_LinScorer")].iloc[0]
            elif arm_kind == "HybLin":
                r = sub_r[(sub_r["rho_cap"] == 0.5) & (sub_r["family"] == "Hybrid_PVkW_plus_LinearS0_LinScorer")].iloc[0]
            elif arm_kind == "HybRes":
                r = sub_r[(sub_r["rho_cap"] == 0.5) & (sub_r["family"] == "Hybrid_PVkW_plus_PVAdd_PVAddScorer")].iloc[0]
            else:
                r = sub_r[(sub_r["rho_cap"] == 0.0) & (sub_r["family"] == "Hybrid_PVkW_plus_PVAdd_PVAddScorer")].iloc[0]
        else:
            fmap = {
                "PVkW": "Rule_PV_kW + Linear_S0",
                "HybLin": "Hybrid_50_50_PVkW_Linear + Linear_S0",
                "HybRes": "Hybrid_50_50_PVkW_PVAdd + PV_Add",
                "PVAdd": "PV_Add_Pmin_37F (Own)",
            }
            r = sub_r[sub_r["family"] == fmap[arm_kind]].iloc[0]
        return r["e2e_hr_cap"] * 100, r["worst_unmonitored_p99_kw"]

    arm_specs_b = [
        ("PVkW", "PV kW (100% cap)", PAL["crimson"]),
        ("HybLin", "50/50 PV kW + Lin.", PAL["lilac"]),
        ("HybRes", "50/50 PV kW + Res.", PAL["plum"]),
        ("PVAdd", "PV+HU res. (0% cap)", PAL["teal"]),
    ]
    for j, (ak, lbl, clr) in enumerate(arm_specs_b):
        caps, p99s = zip(*[fetch_repro_bar(c_k, ak) for c_k, _ in cohorts_b])
        xpos = xb + (j - 1.5) * wb
        ax.bar(xpos, caps, width=wb * 0.88, color=clr, alpha=0.90, label=lbl)
        if ak == "HybRes":
            for xi, cp, p9 in zip(xpos, caps, p99s):
                ax.text(xi, cp + 0.6, f"{p9:.0f}kW", ha="center", va="bottom", fontsize=5.1, color=PAL["plum"], fontweight="bold")
    ax.text(0.02, 0.96, "50/50 Res. worst P99 (Res194: mean 34 vs 29; max 43 vs 46/68 kW)",
            transform=ax.transAxes, va="top", ha="left", fontsize=5.1, color="#222222")
    ax.set_xticks(xb); ax.set_xticklabels([c[1] for c in cohorts_b], fontsize=5.6)
    ax.set_ylim(0, 52.5); ax.set_ylabel("Conservative E2E capture (%)")
    ax.set_title("Budget & cohort checks (37F sens.)")
    ax.legend(ncol=2, loc="upper left", bbox_to_anchor=(0.0, 0.88), fontsize=5.3, columnspacing=0.6, handlelength=0.95)

    # Panel c: Side-by-Side Fixed vs Retargeted Multi-Endpoint Propagation (Item 3!)
    ax = fig.add_subplot(gs[1, 0]); panel_lbl(ax, "c")
    me_c = me9[me9["regime"] == "Conservative_Fallback_0p005"]
    ep_specs = [
        ("PerHU_Peak_PminPerHU_le_m1", "EndpointMatched_Top20", "Per-HU\npeak\n(primary)"),
        ("Complete60m_RevRec30_PmeanPerHU_le_m05", "PrimaryPerHU_Locked_Top20", "60m share\n(fixed\n$P_{\\min}$ list)"),
        ("Complete60m_RevRec30_PmeanPerHU_le_m05", "EndpointMatched_Top20", "60m share\n($P_{\\mathrm{mean}}$\nretarget)"),
        ("BulkFeeder_AbsExport_Pmin_le_m50kW", "PrimaryPerHU_Locked_Top20", "$\\leq$$-$50 kW\n(fixed\nlist)"),
        ("BulkFeeder_AbsExport_Pmin_le_m50kW", "EndpointMatched_Top20", "$\\leq$$-$50 kW\n(kW\nretarget)"),
    ]
    p_arms = [
        ("Rule_PV_kW + Linear_S0", "PV kW", PAL["crimson"]),
        ("Rule_PV_per_HU + Linear_S0", "PV/HU", PAL["gold"]),
        ("S0_PV_HU (Own Top-20)", "Linear", PAL["steel"]),
        ("PV_Add_37F (Own Top-20)", "PV+HU res.", PAL["teal"]),
        ("Guardrail_10+10 + PV_Add", "10+10 Res.", PAL["plum"]),
    ]
    xc, wc = np.arange(len(ep_specs)), 0.155
    for j, (p_nm, lbl, clr) in enumerate(p_arms):
        s1_ys, s2_ys = [], []
        for ep_k, lm_k, _ in ep_specs:
            r = me_c[(me_c["endpoint"] == ep_k) & (me_c["list_mode"] == lm_k) & (me_c["pipeline"] == p_nm)].iloc[0]
            s1_ys.append(r["s1_cap_hrs_frac"] * 100)
            s2_ys.append(r["fleet49_hr_capture"] * 100)
        xpos = xc + (j - 2.0) * wc
        ax.bar(xpos, s1_ys, width=wc * 0.88, color=clr, alpha=0.24, edgecolor=clr, linewidth=0.5)
        ax.bar(xpos, s2_ys, width=wc * 0.88, color=clr, alpha=0.92, label=lbl)
    ax.annotate("Retargeting\ndrops 28.9$\\to$27.3%", xy=(2.15, 27.3), xytext=(1.58, 39.5),
                arrowprops=dict(arrowstyle="->", color=PAL["dark"], lw=0.75), fontsize=5.1, ha="center")
    ax.text(0.02, 0.96, "Tinted: Stage-1 ceiling | Solid: Stage-2 E2E ($\\alpha$=0.005)",
            transform=ax.transAxes, va="top", ha="left", fontsize=5.1, color="#333333")
    ax.set_xticks(xc); ax.set_xticklabels([e[2] for e in ep_specs], fontsize=5.3)
    ax.set_ylim(0, 96); ax.set_ylabel("Event hours captured (%)")
    ax.set_title("Fixed vs retargeted endpoints (37F sens.)")
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0.0, 0.88), fontsize=5.2, columnspacing=0.55, handlelength=0.9)

    # Panel d: Decision-Date Stratification Sensitivity (Conservative Fallback)
    ax = fig.add_subplot(gs[1, 1]); panel_lbl(ax, "d")
    pipes_d = [
        ("Rule_PV_kW + Linear_S0", "PV kW"),
        ("Direct_Pmin_37F (Own Top-20)", "Direct"),
        ("Guardrail_PVkW10_PVAdd10 + PV_Add", "10+10\nRes."),
        ("S0_PV_HU_Pmin (Own Top-20)", "Linear\nPV+HU"),
        ("PV_Add_Pmin_37F (Own Top-20)", "PV+HU\nres."),
        ("Full_Env_Pmin_37F (Own Top-20)", "Full-env\nres."),
    ]
    c_base = cut8[cut8["cohort_scheme"] == "Base_2023_04_01_49Hi_86Lo"].set_index("pipeline")
    c_cut = cut8[cut8["cohort_scheme"] == "Cutoff_2024_03_31_49Hi_91Lo"].set_index("pipeline")
    xd, wd = np.arange(len(pipes_d)), 0.34
    yb = [c_base.loc[p, "e2e_fleet49_hr_capture"] * 100 for p, _ in pipes_d]
    yc = [c_cut.loc[p, "e2e_fleet49_hr_capture"] * 100 for p, _ in pipes_d]
    ax.bar(xd - wd / 2, yb, width=wd * 0.9, color=PAL["teal"], label="2023-04-01 split (49 Hi / 86 Lo)")
    ax.bar(xd + wd / 2, yc, width=wd * 0.9, color=PAL["steel"], label="2024-03-31 split (49 Hi / 91 Lo)")
    for i, (v1, v2) in enumerate(zip(yb, yc)):
        ax.text(i - wd / 2 - 0.03, v1 + 0.5, f"{v1:.1f}", ha="center", va="bottom", fontsize=5.2)
        ax.text(i + wd / 2 + 0.03, v2 + 0.5, f"{v2:.1f}", ha="center", va="bottom", fontsize=5.2)
    ax.set_xticks(xd); ax.set_xticklabels([p[1] for p in pipes_d], fontsize=5.8)
    ax.set_ylim(0, 39.5); ax.set_ylabel("Conservative E2E capture (%)")
    ax.set_title("Cohort cutoff sensitivity (37F sens.)")
    ax.legend(loc="upper left", fontsize=5.6)

    save_fig(fig, "fig3_v22_stage1_hybrid_endpoints")


def make_fig4():
    aci10 = pd.read_csv(R10_DIR / "r10_aci_vs_rq_matched_fpr_audit.csv")
    attr10 = pd.read_csv(R10_DIR / "r10_fa_attribution_matched_fpr.csv")
    pair10 = pd.read_csv(R10_DIR / "r10_fa_p90_and_hybrid_paired_inference.csv")
    cross8 = pd.read_csv(R8_DIR / "r8_shortlist_x_scorer_cross.csv")
    aud9 = pd.read_csv(R9_DIR / "r9_dispatch_lag_and_block_audit.csv")

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 7.5))
    gs = gridspec.GridSpec(3, 2, figure=fig, wspace=0.52, hspace=0.50)

    # Panel a: Matched-Realized-FPR Pareto Comparison of WeeklyBatch_ACI vs RollingQuantile (Item 4b!)
    ax = fig.add_subplot(gs[0, 0]); panel_lbl(ax, "a")
    rq_emp = aci10[(aci10["calibrator"] == "RollingQuantile_NoACI") & (~aci10["finite_ceil"])].sort_values("y2_realized_fpr")
    aci_emp = aci10[(aci10["calibrator"] == "WeeklyBatch_ACI") & (~aci10["finite_ceil"])].sort_values("y2_realized_fpr")
    rq_c5 = aci10[(aci10["calibrator"] == "RollingQuantile_NoACI") & (aci10["finite_ceil"]) & (aci10["alpha_param"] == 0.005)].iloc[0]
    aci_c5 = aci10[(aci10["calibrator"] == "WeeklyBatch_ACI") & (aci10["finite_ceil"]) & (aci10["alpha_param"] == 0.005)].iloc[0]
    rq_m108 = rq_emp[rq_emp["alpha_param"] == 0.0055].iloc[0]
    aci_n10 = aci_emp[aci_emp["alpha_param"] == 0.0100].iloc[0]
    rq_u10 = rq_emp[rq_emp["alpha_param"] == 0.0100].iloc[0]

    ax.plot(rq_emp["y2_realized_fpr"] * 100, rq_emp["y2_deployed_recall"] * 100, "--o", color=PAL["rust"], markersize=3.2,
            label="Rolling quantile ($\\alpha \\in [0.003, 0.012]$)")
    ax.plot(aci_emp["y2_realized_fpr"] * 100, aci_emp["y2_deployed_recall"] * 100, "-s", color=PAL["teal"], markersize=3.2,
            label="Weekly-batch ACI ($\\alpha_{\\mathrm{nom}} \\in [0.003, 0.012]$)")
    ax.scatter([rq_c5["y2_realized_fpr"]*100, aci_c5["y2_realized_fpr"]*100],
               [rq_c5["y2_deployed_recall"]*100, aci_c5["y2_deployed_recall"]*100],
               s=36, marker="D", color=PAL["blue"], zorder=6, label="Y1 pre-locked ($\\alpha$=0.005+ceil)")
    ax.annotate("Ex-post matched ~1.08% FPR:\nRQ ($\\alpha$=0.0055): 65.6% rec, 17.6% >1.5%\nACI ($\\alpha$=0.010): 63.6% rec, 21.6% >1.5%",
                xy=(aci_n10["y2_realized_fpr"]*100, aci_n10["y2_deployed_recall"]*100),
                xytext=(0.68, 45.0), arrowprops=dict(arrowstyle="->", color="#222222", lw=0.75), fontsize=4.9)
    ax.annotate("Untuned RQ ($\\alpha$=0.010):\n1.57% FPR, 70.8% rec",
                xy=(rq_u10["y2_realized_fpr"]*100, rq_u10["y2_deployed_recall"]*100),
                xytext=(1.18, 57.5), arrowprops=dict(arrowstyle="->", color=PAL["rust"], lw=0.75), fontsize=4.9, color=PAL["rust"])
    ax.set_xlim(0.42, 1.88); ax.set_ylim(43, 83)
    ax.set_xlabel("Realized Year-2 post-warmup hourly FPR (%)")
    ax.set_ylabel("Deployed hourly recall (%)")
    ax.set_title("FPR–recall: ACI vs RQ (37F sens.)")
    ax.legend(loc="upper left", fontsize=5.0, handlelength=1.25, labelspacing=0.18)

    # Panel b: Primary 30F Fixed-S0 P90 & Total Alert Days (Forward + Ex-Post Matched FPR)
    ax = fig.add_subplot(gs[0, 1]); panel_lbl(ax, "b")
    r13_sum = pd.read_csv(R13_DIR / "r13_30f_primary_summary.csv").set_index("pipeline")
    r13_ci = pd.read_csv(R13_DIR / "r13_30f_paired_bootstrap_cis.csv")
    r13_ex = pd.read_csv(R13_DIR / "r13_30f_fixed_s0_expost_matched_fpr.csv")

    ex06 = r13_ex[r13_ex["regime"] == "ExPost_Static_0.60pct_FPR"].set_index("scorer")
    ex10 = r13_ex[r13_ex["regime"] == "ExPost_Static_1.00pct_FPR"].set_index("scorer")

    grp_lbls = [
        "Forward cons.\nFixed S0\n($\\alpha$=0.005)",
        "Forward nom.\nFixed S0\n($\\alpha$=1.0%)",
        "Ex-post 0.60%\nFixed S0\n(794 FA h)",
        "Ex-post 1.00%\nFixed S0\n(1,323 FA h)",
    ]
    p90_lin = [r13_sum.loc["S0_PV_HU (Own)", "con_fa_p90"], r13_sum.loc["S0_PV_HU (Own)", "nom_fa_p90"], ex06.loc["S0_PV_HU", "fa_p90_days"], ex10.loc["S0_PV_HU", "fa_p90_days"]]
    p90_pva = [r13_sum.loc["Fixed S0_PV_HU + PV_Add_30F", "con_fa_p90"], r13_sum.loc["Fixed S0_PV_HU + PV_Add_30F", "nom_fa_p90"], ex06.loc["PV_Add_30F", "fa_p90_days"], ex10.loc["PV_Add_30F", "fa_p90_days"]]
    p90_fe  = [r13_sum.loc["Fixed S0_PV_HU + Full_Env_30F", "con_fa_p90"], r13_sum.loc["Fixed S0_PV_HU + Full_Env_30F", "nom_fa_p90"], ex06.loc["Full_Env_30F", "fa_p90_days"], ex10.loc["Full_Env_30F", "fa_p90_days"]]
    mn_lin  = [r13_sum.loc["S0_PV_HU (Own)", "con_fa_mean_pooled_daywt"], r13_sum.loc["S0_PV_HU (Own)", "nom_fa_mean_pooled_daywt"], ex06.loc["S0_PV_HU", "fa_mean_pooled_daywt"], ex10.loc["S0_PV_HU", "fa_mean_pooled_daywt"]]
    mn_pva  = [r13_sum.loc["Fixed S0_PV_HU + PV_Add_30F", "con_fa_mean_pooled_daywt"], r13_sum.loc["Fixed S0_PV_HU + PV_Add_30F", "nom_fa_mean_pooled_daywt"], ex06.loc["PV_Add_30F", "fa_mean_pooled_daywt"], ex10.loc["PV_Add_30F", "fa_mean_pooled_daywt"]]
    mn_fe   = [r13_sum.loc["Fixed S0_PV_HU + Full_Env_30F", "con_fa_mean_pooled_daywt"], r13_sum.loc["Fixed S0_PV_HU + Full_Env_30F", "nom_fa_mean_pooled_daywt"], ex06.loc["Full_Env_30F", "fa_mean_pooled_daywt"], ex10.loc["Full_Env_30F", "fa_mean_pooled_daywt"]]

    xb, wb = np.arange(len(grp_lbls)), 0.25
    for j, (p90_v, mn_v, lbl, clr) in enumerate([
        (p90_lin, mn_lin, "Linear S0 (P90)", PAL["steel"]),
        (p90_pva, mn_pva, "PV_Add 30F (P90)", PAL["teal"]),
        (p90_fe, mn_fe, "Full_Env 30F (P90)", PAL["blue"]),
    ]):
        xpos = xb + (j - 1.0) * wb
        ax.bar(xpos, p90_v, width=wb * 0.88, color=clr, alpha=0.88, label=lbl)
        ax.scatter(xpos, mn_v, s=15, marker="D", facecolor="white", edgecolor="#111111", linewidth=0.8, zorder=6,
                   label="Mean FA days" if j == 0 else None)
        for xi, v90, vm in zip(xpos, p90_v, mn_v):
            y_txt = max(v90, vm) + (1.35 if vm >= v90 - 0.8 else 0.75)
            ax.text(xi, y_txt, f"{v90:.1f}", ha="center", va="bottom", fontsize=4.8)
    ax.text(0.98, 0.72, "Ex-post 0.60% FPR:\ntot. alert d: 53$\\to$57\ncap.: 22.2$\\to$25.5–26.2%",
            transform=ax.transAxes, ha="right", va="top", fontsize=4.85, color="#222222")
    ax.set_xticks(xb); ax.set_xticklabels(grp_lbls, fontsize=5.2)
    ax.set_ylim(0, 39.5); ax.set_ylabel("False-alarm days fdr$^{-1}$ yr$^{-1}$")
    ax.set_title("Primary 30F Stage-2 P90 FA tail (Fixed S0)")
    ax.legend(ncol=2, loc="upper left", fontsize=4.8, columnspacing=0.5, handlelength=0.9)

    # Panel c: Primary 30F 3-Scope Conservative Capture CIs (r13_30f_paired_bootstrap_cis.csv)
    ax = fig.add_subplot(gs[1, 0]); panel_lbl(ax, "c")
    c_cap = r13_ci[r13_ci["metric"] == "capture_pp"].set_index("contrast")
    contrasts_c = [
        ("Own: PV_Add_30F vs PV_kW+Lin", "PV+HU 30F vs PV kW+Lin"),
        ("10+10_Linear vs PV_kW (same S0)", "10+10 Lin vs PV kW (same S0)"),
        ("10+10_PVAdd_30F vs PV_kW (same PVAdd30F)", "10+10 30F vs PV kW (same 30F)"),
        ("Own: PV_Add_30F vs PV/HU+Lin", "PV+HU 30F vs PV/HU+Lin"),
        ("Own: PV_Add_30F vs S0_PV_HU", "PV+HU 30F vs Linear S0"),
        ("Own: Full_Env_30F vs S0_PV_HU", "Full-env 30F vs Linear S0"),
        ("10+10_PVAdd_30F vs 10+10_Linear", "10+10 30F vs 10+10 Lin"),
    ]
    yc = np.arange(len(contrasts_c))
    for i, (c_k, lbl) in enumerate(contrasts_c):
        row = c_cap.loc[c_k]
        d = row["point_delta"]
        ax.errorbar(d, i - 0.21, xerr=[[d - row["blk14_lo"]], [row["blk14_hi"] - d]], fmt="o", markersize=2.8, color=PAL["teal"],
                    elinewidth=0.9, capsize=1.4, label="Sync 14-day block" if i == 0 else None)
        ax.errorbar(d, i, xerr=[[d - row["rerank_lo"]], [row["rerank_hi"] - d]], fmt="s", markersize=2.8, color=PAL["blue"],
                    elinewidth=0.9, capsize=1.4, label="Substation re-rank" if i == 0 else None)
        ax.errorbar(d, i + 0.21, xerr=[[d - row["fixsub_lo"]], [row["fixsub_hi"] - d]], fmt="^", markersize=2.8, color=PAL["slate"],
                    elinewidth=0.9, capsize=1.4, label="Fixed-list sub." if i == 0 else None)
        hi_v = max(row["blk14_hi"], row["rerank_hi"], row["fixsub_hi"])
        ax.text(hi_v + 0.35, i, f"{d:+.2f}", va="center", ha="left", fontsize=5.1)
    ax.axvline(0, color="#222222", linestyle="--", linewidth=0.8)
    ax.axvline(2.0, color=PAL["crimson"], linestyle=":", linewidth=0.75, label="+2.0 pp ref.")
    ax.set_yticks(yc); ax.set_yticklabels([c[1] for c in contrasts_c], fontsize=5.2); ax.invert_yaxis()
    ax.set_xlim(-7.2, 19.8); ax.set_xlabel("Conservative $\\Delta$ capture (pp, 30F 3-scope 95% CIs)")
    ax.set_title("Primary 30F capture CIs ($\\alpha$ = 0.005, B = 2,000)")
    ax.legend(loc="lower right", fontsize=4.9, labelspacing=0.18, handletextpad=0.3)

    # Panel d: Primary 30F 3-Scope Conservative False-Alarm P90 & Mean CIs
    ax = fig.add_subplot(gs[1, 1]); panel_lbl(ax, "d")
    fa_items = [
        ("Fixed_S0: PV_Add_30F vs Lin_S0", "fa_p90_days", "Fixed S0: PV_Add 30F (P90 $\\Delta$)"),
        ("Fixed_S0: PV_Add_30F vs Lin_S0", "fa_mean_daywt", "Fixed S0: PV_Add 30F (Mean $\\Delta$)"),
        ("Fixed_S0: Full_Env_30F vs Lin_S0", "fa_p90_days", "Fixed S0: Full_Env 30F (P90 $\\Delta$)"),
        ("Fixed_S0: Full_Env_30F vs Lin_S0", "fa_mean_daywt", "Fixed S0: Full_Env 30F (Mean $\\Delta$)"),
        ("Own: PV_Add_30F vs S0_PV_HU", "fa_p90_days", "Own PV_Add 30F vs Lin (P90 $\\Delta$)"),
        ("Own: Full_Env_30F vs S0_PV_HU", "fa_p90_days", "Own Full_Env 30F vs Lin (P90 $\\Delta$)"),
        ("10+10_PVAdd_30F vs 10+10_Linear", "fa_p90_days", "10+10 30F vs 10+10 Lin (P90 $\\Delta$)"),
    ]
    yd = np.arange(len(fa_items))
    for i, (c_k, m_k, lbl) in enumerate(fa_items):
        row = r13_ci[(r13_ci["contrast"] == c_k) & (r13_ci["metric"] == m_k)].iloc[0]
        d = row["point_delta"]
        ax.errorbar(d, i - 0.21, xerr=[[d - row["blk14_lo"]], [row["blk14_hi"] - d]], fmt="o", markersize=2.8, color=PAL["teal"],
                    elinewidth=0.9, capsize=1.4, label="Sync 14-day block" if i == 0 else None)
        ax.errorbar(d, i, xerr=[[d - row["rerank_lo"]], [row["rerank_hi"] - d]], fmt="s", markersize=2.8, color=PAL["blue"],
                    elinewidth=0.9, capsize=1.4, label="Substation re-rank" if i == 0 else None)
        ax.errorbar(d, i + 0.21, xerr=[[d - row["fixsub_lo"]], [row["fixsub_hi"] - d]], fmt="^", markersize=2.8, color=PAL["slate"],
                    elinewidth=0.9, capsize=1.4, label="Fixed-list sub." if i == 0 else None)
        hi_all = max(row["blk14_hi"], row["rerank_hi"], row["fixsub_hi"])
        ax.text(max(hi_all, 0.0) + 0.45, i, f"{d:+.2f} d", va="center", ha="left", fontsize=5.0)
    ax.axvline(0, color="#222222", linestyle="--", linewidth=0.8)
    ax.set_yticks(yd); ax.set_yticklabels([x[2] for x in fa_items], fontsize=4.9); ax.invert_yaxis()
    ax.set_xlim(-22.8, 22.5); ax.set_xlabel("Conservative $\\Delta$ FA days fdr$^{-1}$ yr$^{-1}$ (30F 95% CIs)")
    ax.set_title("Primary 30F P90 & mean FA CIs")
    ax.legend(loc="center right", fontsize=4.8, labelspacing=0.16, handletextpad=0.3)

    # Panel e: Primary 30F Complete 4-Cell Shortlist x Scorer Matrix (standalone from r13_30f_four_cell_matrix.csv!)
    ax = fig.add_subplot(gs[2, 0]); panel_lbl(ax, "e")
    fc13 = pd.read_csv(R13_DIR / "r13_30f_four_cell_matrix.csv").set_index("cell")
    combos = [
        ("PV/HU\n+ Lin.", fc13.loc["PV_HU_Lin", "con_e2e_cap_pct"], fc13.loc["PV_HU_Lin", "nom_e2e_cap_pct"], fc13.loc["PV_HU_Lin", "con_fa_p90"]),
        ("(0,0)\nLin.+Lin.", fc13.loc["0_0_Lin_Lin", "con_e2e_cap_pct"], fc13.loc["0_0_Lin_Lin", "nom_e2e_cap_pct"], fc13.loc["0_0_Lin_Lin", "con_fa_p90"]),
        ("(0,1)\nLin.+30F", fc13.loc["0_1_Lin_PVAdd30F", "con_e2e_cap_pct"], fc13.loc["0_1_Lin_PVAdd30F", "nom_e2e_cap_pct"], fc13.loc["0_1_Lin_PVAdd30F", "con_fa_p90"]),
        ("(1,0)\n30F+Lin.", fc13.loc["1_0_PVAdd30F_Lin", "con_e2e_cap_pct"], fc13.loc["1_0_PVAdd30F_Lin", "nom_e2e_cap_pct"], fc13.loc["1_0_PVAdd30F_Lin", "con_fa_p90"]),
        ("(1,1)\n30F+30F", fc13.loc["1_1_PVAdd30F_PVAdd30F", "con_e2e_cap_pct"], fc13.loc["1_1_PVAdd30F_PVAdd30F", "nom_e2e_cap_pct"], fc13.loc["1_1_PVAdd30F_PVAdd30F", "con_fa_p90"]),
        ("Full-env\n30F", fc13.loc["Full_Env_30F_Own", "con_e2e_cap_pct"], fc13.loc["Full_Env_30F_Own", "nom_e2e_cap_pct"], fc13.loc["Full_Env_30F_Own", "con_fa_p90"]),
    ]
    xe, we = np.arange(len(combos)), 0.35
    v_pre = [c[1] for c in combos]
    v_nom = [c[2] for c in combos]
    fa_pre = [c[3] for c in combos]
    ax.bar(xe - we / 2, v_pre, width=we * 0.9, color=PAL["blue"], alpha=0.92, label="Conservative ($\\alpha$ = 0.005)")
    ax.bar(xe + we / 2, v_nom, width=we * 0.9, color=PAL["teal"], alpha=0.65, label="Nominal ($\\alpha$ = 1.0%)")
    for i, (vp, vn, fa) in enumerate(zip(v_pre, v_nom, fa_pre)):
        ax.text(i - we / 2, vp + 0.4, f"{vp:.1f}", ha="center", va="bottom", fontsize=5.0, fontweight="bold", color=PAL["blue"])
        ax.text(i, vn + 0.8, f"P90:{fa:.1f}d", ha="center", va="bottom", fontsize=4.8, color="#333333")
    ax.text(0.02, 0.96, "30F Shapley: 66.8% list / 33.2% scorer | Fixed Lin. P90: 18.9$\\to$16.1d",
            transform=ax.transAxes, va="top", ha="left", fontsize=4.85, color="#222222")
    ax.set_xticks(xe); ax.set_xticklabels([c[0] for c in combos], fontsize=5.3)
    ax.set_ylim(0, 61.5); ax.set_ylabel("Fleet-49 capture (%)")
    ax.set_title("Primary 30F 4-cell shortlist $\\times$ scorer matrix")
    ax.legend(ncol=2, loc="upper left", bbox_to_anchor=(0.0, 0.86), fontsize=5.1, columnspacing=0.6, handlelength=1.0)

    # Panel f: Forecast-Valid-Hour Replay Split (Item 4a!)
    ax = fig.add_subplot(gs[2, 1]); panel_lbl(ax, "f")
    d_con = aud9[(aud9["audit_type"] == "Dispatch_Batch_Clock") & (aud9["regime"] == "Conservative_Fallback_0p005") & (aud9["clock_spec"] == "Replay_ValidHour_Mon00_0hLead_0hLag")].set_index("pipeline")
    d_nom = aud9[(aud9["audit_type"] == "Dispatch_Batch_Clock") & (aud9["regime"] == "Nominal_alpha_1pct") & (aud9["clock_spec"] == "Replay_ValidHour_Mon00_0hLead_0hLag")].set_index("pipeline")
    pipes_t = [
        ("Rule_PV_kW + Linear_S0", "PV kW"),
        ("Guardrail_10+10 + PV_Add", "10+10\nRes."),
        ("Rule_PV_per_HU + Linear_S0", "PV/HU"),
        ("S0_PV_HU_Pmin (Own)", "Linear"),
        ("PV_Add_Pmin_37F (Own)", "PV+HU"),
        ("Full_Env_Pmin_37F (Own)", "Full-env"),
    ]
    xt, wt = np.arange(len(pipes_t)), 0.21
    pre_c = [d_con.loc[p, "fleet49_pre1to2h_first_onset_day_capture"] * 100 for p, _ in pipes_t]
    pre_n = [d_nom.loc[p, "fleet49_pre1to2h_first_onset_day_capture"] * 100 for p, _ in pipes_t]
    ev_c = [d_con.loc[p, "fleet49_ev_target_hr_day_capture"] * 100 for p, _ in pipes_t]
    ev_n = [d_nom.loc[p, "fleet49_ev_target_hr_day_capture"] * 100 for p, _ in pipes_t]

    ax.bar(xt - 1.5*wt, pre_c, width=wt*0.92, color=PAL["gold"], label="1–2 target h pre-1st ($\\alpha$=0.005)")
    ax.bar(xt - 0.5*wt, pre_n, width=wt*0.92, color=PAL["gold"], alpha=0.45, edgecolor=PAL["gold"], linewidth=0.5, label="1–2 target h pre-1st ($\\alpha$=1%)")
    ax.bar(xt + 0.5*wt, ev_c, width=wt*0.92, color=PAL["blue"], label="Event target-hr ($\\alpha$=0.005)")
    ax.bar(xt + 1.5*wt, ev_n, width=wt*0.92, color=PAL["teal"], alpha=0.72, label="Event target-hr ($\\alpha$=1%)")
    for i, (pc, pn, vc, vn) in enumerate(zip(pre_c, pre_n, ev_c, ev_n)):
        ax.text(i - 1.5*wt - 0.02, pc + 0.6, f"{pc:.1f}", ha="center", va="bottom", fontsize=4.2, color="#8C6D00")
        ax.text(i - 0.5*wt + 0.01, pn + 0.6, f"{pn:.1f}", ha="center", va="bottom", fontsize=4.2, color="#8C6D00")
        ax.text(i + 0.5*wt - 0.04, vc + 0.6, f"{vc:.1f}", ha="center", va="bottom", fontsize=4.5, fontweight="bold", color=PAL["blue"])
        ax.text(i + 1.5*wt + 0.06, vn + 0.8, f"{vn:.1f}", ha="center", va="bottom", fontsize=4.5, color="#0B7A63")
    ax.text(0.02, 0.96, "3 h cross-wk lead: +0.00 pp diff | 6–72 h batch lag: 30.3–30.5% cap.",
            transform=ax.transAxes, va="top", ha="left", fontsize=5.0, color="#222222")
    ax.set_xticks(xt); ax.set_xticklabels([p[1] for p in pipes_t], fontsize=5.6)
    ax.set_ylim(0, 64.5); ax.set_ylabel("Fleet-49 reverse-export days (%)")
    ax.set_title("Valid-hour replay (37F sens.)")
    ax.legend(ncol=2, loc="upper left", bbox_to_anchor=(0.0, 0.88), fontsize=4.9, columnspacing=0.5, handlelength=0.9, labelspacing=0.18)

    save_fig(fig, "fig4_v22_operational_clock_attribution")


def make_fig5():
    sh6 = pd.read_csv(R6_DIR / "r6_exp4_unified_shapley.csv")
    st6 = pd.read_csv(R6_DIR / "r6_exp4_unified_staleness.csv")
    r8_ci = pd.read_csv(R8_DIR / "r8_exp4_and_p2b_paired_cis.csv")

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 5.0))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.56, hspace=0.45)

    # Panel a: 4-Cell Raw RMSE Across Recorded PV-Registry Step Updates
    ax = fig.add_subplot(gs[0, 0]); panel_lbl(ax, "a")
    r_eq = sh6[(sh6["pair"] == "Direct_37F_to_PV_Add_37F") & (sh6["component"] == "Total_Combined")].iloc[0]
    r_b1 = sh6[(sh6["pair"] == "B1_31F_to_Full_Env_37F") & (sh6["component"] == "Total_Combined")].iloc[0]
    arms_a = [
        ("B1\n(31F)", r_b1["rmse_M0_Frozen"], r_b1["rmse_M0_Updated"]),
        ("Direct\n(37F)", r_eq["rmse_M0_Frozen"], r_eq["rmse_M0_Updated"]),
        ("PV+HU\n(37F)", r_eq["rmse_M1_Frozen"], r_eq["rmse_M1_Updated"]),
        ("Full-env\n(37F)", r_b1["rmse_M1_Frozen"], r_b1["rmse_M1_Updated"]),
    ]
    xa, wa = np.arange(len(arms_a)), 0.34
    ax.bar(xa - wa / 2, [x[1] for x in arms_a], width=wa * 0.9, color=PAL["crimson"], alpha=0.85, label="Frozen pre-step registry")
    ax.bar(xa + wa / 2, [x[2] for x in arms_a], width=wa * 0.9, color=PAL["teal"], alpha=0.90, label="Updated registry (0 d)")
    for i, (_, fz, up) in enumerate(arms_a):
        ax.text(i - wa / 2, fz + 0.3, f"{fz:.1f}", ha="center", va="bottom", fontsize=5.4, color=PAL["crimson"])
        ax.text(i + wa / 2, up + 0.3, f"{up:.1f}", ha="center", va="bottom", fontsize=5.4, fontweight="bold", color="#0B7A63")
    ax.set_xticks(xa); ax.set_xticklabels([x[0] for x in arms_a], fontsize=5.8); ax.set_ylim(0, 25.2)
    ax.set_ylabel("High-irradiance RMSE (kW)")
    ax.set_title("Registry-step 4-cell sensitivity (n = 23)")
    ax.legend(loc="upper left", fontsize=5.4)

    # Panel b: State-Specific Contrasts & Interaction CIs
    ax = fig.add_subplot(gs[0, 1]); panel_lbl(ax, "b")
    e4_c = r8_ci[r8_ci["experiment"] == "Exp4_PVStep_23fdr_21sub"].set_index("contrast")
    r_int = sh6[(sh6["pair"] == "Direct_37F_to_PV_Add_37F") & (sh6["component"] == "Interaction_Term")].iloc[0]
    r_dif = sh6[(sh6["pair"] == "Direct_37F_to_PV_Add_37F") & (sh6["component"] == "Diff_Reg_Minus_Mod")].iloc[0]
    items_b = [
        ("PV+HU: Upd. − Frz.", e4_c.loc["Exp4_WithinPVAdd_Updated_vs_Frozen", "delta"], e4_c.loc["Exp4_WithinPVAdd_Updated_vs_Frozen", "ci_lo"], e4_c.loc["Exp4_WithinPVAdd_Updated_vs_Frozen", "ci_hi"], e4_c.loc["Exp4_WithinPVAdd_Updated_vs_Frozen", "p_boot"], PAL["teal"]),
        ("Direct: Upd. − Frz.", e4_c.loc["Exp4_WithinDirect_Updated_vs_Frozen", "delta"], e4_c.loc["Exp4_WithinDirect_Updated_vs_Frozen", "ci_lo"], e4_c.loc["Exp4_WithinDirect_Updated_vs_Frozen", "ci_hi"], e4_c.loc["Exp4_WithinDirect_Updated_vs_Frozen", "p_boot"], PAL["slate"]),
        ("Reg. × Mod. int.", r_int["delta_kw"], r_int["ci_lo"], r_int["ci_hi"], r_int["p_boot"], PAL["plum"]),
        ("Upd.: PV+HU − Dir.", e4_c.loc["Exp4_Updated0d_PVAdd_vs_Direct", "delta"], e4_c.loc["Exp4_Updated0d_PVAdd_vs_Direct", "ci_lo"], e4_c.loc["Exp4_Updated0d_PVAdd_vs_Direct", "ci_hi"], e4_c.loc["Exp4_Updated0d_PVAdd_vs_Direct", "p_boot"], PAL["blue"]),
        ("Frz.: PV+HU − Dir.", e4_c.loc["Exp4_StaleFrozen_PVAdd_vs_Direct", "delta"], e4_c.loc["Exp4_StaleFrozen_PVAdd_vs_Direct", "ci_lo"], e4_c.loc["Exp4_StaleFrozen_PVAdd_vs_Direct", "ci_hi"], e4_c.loc["Exp4_StaleFrozen_PVAdd_vs_Direct", "p_boot"], PAL["crimson"]),
        ("Shapley (Reg. − Mod.)", r_dif["delta_kw"], r_dif["ci_lo"], r_dif["ci_hi"], r_dif["p_boot"], PAL["steel"]),
    ]
    for i, (lbl, d, lo, hi, pv, clr) in enumerate(items_b):
        ax.errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt="o", markersize=3.8, color=clr, elinewidth=1.2, capsize=2.0)
        ax.text(max(hi + 0.25, 0.25), i, f"{d:+.2f} (P={pv:.3f})", va="center", ha="left", fontsize=5.3)
    ax.axvline(0, color="#333333", linestyle="--", linewidth=0.8)
    ax.set_yticks(np.arange(len(items_b))); ax.set_yticklabels([x[0] for x in items_b], fontsize=5.6); ax.invert_yaxis()
    ax.set_xlim(-9.2, 6.8); ax.set_xlabel("Paired $\\Delta$RMSE (kW, 95% sub. CI, n = 21)")
    ax.set_title("State-specific & interaction CIs")

    # Panel c: Simulated Registry Delay & Noise
    ax = fig.add_subplot(gs[1, 0]); panel_lbl(ax, "c")
    scens = ["Stale_0d", "Stale_30d", "Stale_60d", "Stale_90d", "Stale_180d", "Stale_365d", "PV_noise_-15pct", "PV_noise_15pct"]
    xlbl = ["0d", "30d", "60d", "90d", "180d", "365d", "−15%", "+15%"]
    xc = np.arange(len(scens))
    for arm, lbl, clr, ls, mk in [
        ("B1_31F", "B1 (31F)", PAL["gold"], "--", "^"),
        ("S0_Envelope_Only", "Linear full", PAL["steel"], ":", "d"),
        ("Direct_37F", "Direct (37F)", PAL["slate"], "-.", "o"),
        ("PV_Add_37F", "PV+HU (37F)", PAL["teal"], "-", "D"),
        ("Full_Env_37F", "Full-env (37F)", PAL["blue"], "-", "s"),
    ]:
        sub_l = st6[st6["arm"] == arm].set_index("scenario")
        vals = [sub_l.loc[s, "rmse_hi_irr"] for s in scens]
        ax.plot(xc[:6], vals[:6], color=clr, linestyle=ls, marker=mk, markersize=3.6, label=lbl)
        ax.plot(xc[6:], vals[6:], color=clr, linestyle="none", marker=mk, markersize=4.5)
    ax.axvline(5.5, color="#666666", linestyle=":", linewidth=0.8)
    ax.set_xticks(xc); ax.set_xticklabels(xlbl, fontsize=5.8)
    ax.set_ylim(12.2, 17.6); ax.set_ylabel("High-irradiance RMSE (kW)")
    ax.set_title("Simulated registry delay & $\\pm$15% PV noise")
    ax.legend(ncol=2, loc="upper left", fontsize=5.4, columnspacing=0.6)

    # Panel d: Stale-Hour Exposure & Pre-Step Placebo Summary
    ax = fig.add_subplot(gs[1, 1]); panel_lbl(ax, "d", x=-0.16)
    sub_exp = st6[st6["arm"] == "PV_Add_37F"].set_index("scenario")
    lags = [0, 30, 60, 90, 180, 365]; xd = np.arange(len(lags))
    frac_hrs = [sub_exp.loc[f"Stale_{lg}d", "stale_hi_frac"] * 100 for lg in lags]
    n_subs = [int(sub_exp.loc[f"Stale_{lg}d", "n_stale_subs"]) for lg in lags]
    ax.bar(xd, frac_hrs, width=0.52, color=PAL["blue"], alpha=0.82)
    for i, (fh, ns) in enumerate(zip(frac_hrs, n_subs)):
        ax.text(i, fh + 1.8, f"{fh:.1f}%\n({ns}/21)", ha="center", va="bottom", fontsize=5.4)
    ax.set_xticks(xd); ax.set_xticklabels([f"{lg} d" for lg in lags], fontsize=5.9)
    ax.set_ylim(0, 104); ax.set_xlabel("Simulated delay after snapshot date")
    ax.set_ylabel("Hours with stale PV capacity (%)")
    ax.set_title("Staleness exposure (placebo P = 0.58–0.91)")

    save_fig(fig, "fig5_v22_unified_exp4_staleness")


if __name__ == "__main__":
    make_fig1(); make_fig2(); make_fig3(); make_fig4(); make_fig5()
    print(f"ALL 5 CNS-CALIBRATED 600 DPI FIGURES GENERATED IN {FIG_DIR}!")
