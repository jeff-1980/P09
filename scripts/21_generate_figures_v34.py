#!/usr/bin/env python3
"""
P09 v34 — Generate CNS-Calibrated 600 DPI Vector PDF + PNG Figures (Figs 2-6)

Upgrades over v33 (mock_review_v33_segan.md):
  - Fig. 2c: Prints both residential n=194 (+0.890) and full-archive n=200 (+0.881) Spearman rho.
  - Fig. 4a: De-crowded scatter label offsets.
  - Fig. 4d: Plots non-censored Year-1 5-fold LSO CV weight trade-off (LoPV-86 Q90 tail &
             Res194 Y1 OOF) contrasting w_f in [0, 1] without Year-2 peeking.
  - Fig. 6b: Explicitly labels "Unadjusted 95% sub. CIs (with Holm P_H) & Shapley".
  - Fig. 6d: Reflects strictly out-of-sample 5-fold LSO OOF placebo DiD p-value range.
"""
from __future__ import annotations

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

parser = argparse.ArgumentParser(description="Generate v34 CNS-styled figures 2-6.")
parser.add_argument("--base-dir", type=Path, default=Path(__file__).resolve().parent.parent)
args, _ = parser.parse_known_args()

BASE_DIR = args.base_dir.resolve()
R1_DIR = BASE_DIR / "results"
R2_DIR = BASE_DIR / "results_r2"
R3_DIR = BASE_DIR / "results_r3"
R4_DIR = BASE_DIR / "results_r4"
R7_DIR = BASE_DIR / "results_r7"
R8_DIR = BASE_DIR / "results_r8"
V34_DIR = BASE_DIR / "results_v34"
FIG_DIR = BASE_DIR / "figures_v34"
FIG_DIR.mkdir(parents=True, exist_ok=True)

DOUBLE_COL_IN = 180.0 / 25.4  # 7.087 in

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

PAL = {
    "blue": "#1975C3",
    "teal": "#0DB292",
    "crimson": "#BD1B41",
    "gold": "#E0B009",
    "rust": "#C44514",
    "plum": "#4F1B52",
    "lilac": "#8E44AD",
    "steel": "#4F65A9",
    "slate": "#5B6770",
    "dark": "#222222",
    "green": "#15803D",
}


def panel_lbl(ax, lbl: str, x: float = -0.14, y: float = 1.05) -> None:
    ax.text(x, y, lbl, transform=ax.transAxes, fontsize=9.0, fontweight="bold", va="bottom", ha="left", color="#111111")


def save_fig(fig, stem: str) -> None:
    pdf_p = FIG_DIR / f"{stem}.pdf"
    png_p = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_p, format="pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_p, format="png", dpi=600, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved: {pdf_p.name} ({pdf_p.stat().st_size/1024:.1f} KB), {png_p.name} ({png_p.stat().st_size/1024:.1f} KB)")


def make_fig2() -> None:
    steps = pd.read_csv(R1_DIR / "audit_der_steps.csv")
    prof = pd.read_csv(R1_DIR / "audit_feeder_profiles.csv")
    sub = pd.read_csv(R3_DIR / "r3_substation_audit.csv")
    diag = pd.read_csv(R2_DIR / "r2_telemetry_physics_diagnostics.csv").set_index("metric")
    icon = pd.read_csv(R3_DIR / "r3_icon_d2_alignment_diag.csv")

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 4.9))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.34, hspace=0.42)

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
        ax.text(p95 + 3.0, i, f"med {med:.1f} | P95 {p95:.1f}", va="center", ha="left", fontsize=5.8, color="#222222")
    ax.set_yticks(np.arange(len(cols))); ax.set_yticklabels([c[1] for c in cols]); ax.invert_yaxis()
    ax.set_xlim(0, 224); ax.set_xlabel("Installed capacity per feeder (kW)")
    ax.set_title("Fleet DER heterogeneity (n = 200 feeders)")

    ax = fig.add_subplot(gs[0, 1]); panel_lbl(ax, "b")
    vc = sub["n_feeders"].value_counts().sort_index()
    xs, ys_sub = vc.index.values, vc.values
    ax.bar(xs, ys_sub, width=0.54, color=[PAL["slate"] if k == 1 else PAL["rust"] for k in xs], alpha=0.88)
    for x_i, ns, nf in zip(xs, ys_sub, xs * ys_sub):
        ax.text(x_i, ns + 1.2, f"{ns} subs\n({nf} fdr)", ha="center", va="bottom", fontsize=5.8,
                fontweight="bold" if x_i >= 2 else "normal")
    ax.set_xticks(xs); ax.set_xticklabels([f"{k} fdr" for k in xs]); ax.set_ylim(0, max(ys_sub) * 1.32)
    ax.set_ylabel("MV/LV substations (total = 121)")
    ax.set_title("Substation sharing (64.5% co-located)")
    ax.text(0.98, 0.94, "Multi-feeder subs: 50/121\nCo-located: 129/200 (64.5%)\nRetained hrs: 99.43%",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.8, color="#222222")

    ax = fig.add_subplot(gs[1, 0]); panel_lbl(ax, "c")
    zero_hu = set(steps.loc[steps["housing_units_count_end"] == 0, "feeder"])
    m_z = prof["feeder"].isin(zero_hu)
    ax.scatter(prof.loc[~m_z, "pv_per_hu"], prof.loc[~m_z, "rev_frac"] * 100, s=15, alpha=0.75,
               color=PAL["blue"], edgecolor="none", label="Residential (n = 194)")
    ax.scatter(prof.loc[m_z, "pv_per_hu"], prof.loc[m_z, "rev_frac"] * 100, s=28, marker="D",
               color=PAL["crimson"], edgecolor="white", linewidth=0.4, zorder=6, label="Zero-HU commercial (n = 6)")
    rho_194, _ = spearmanr(prof.loc[~m_z, "pv_per_hu"], prof.loc[~m_z, "rev_frac"])
    rho_200, _ = spearmanr(prof["pv_per_hu"], prof["rev_frac"])
    ax.set_xscale("symlog", linthresh=0.5)
    ax.set_xlabel("PV density, PV / max(HU, 1) (kW HU$^{-1}$)")
    ax.set_ylabel("Reverse-flow hours, P < 0 (%)")
    ax.set_title("PV density governs reverse active power")
    ax.text(0.03, 0.96,
            f"Spearman $\\rho$ = +{rho_194:.3f} (n = 194 res.)\n$\\rho$ = +{rho_200:.3f} (n = 200); 171/200 exhibit P < 0",
            transform=ax.transAxes, va="top", ha="left", fontsize=5.55)
    ax.set_ylim(-1.8, 41.5)
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.77), handletextpad=0.25, fontsize=5.5)

    ax = fig.add_subplot(gs[1, 1]); panel_lbl(ax, "d")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_linewidth(0.6)
    ax2.spines["right"].set_color(PAL["blue"])
    l1 = ax.plot(icon["hour_utc_int"], icon["mean_irr"], color=PAL["gold"], marker="o", markersize=2.7,
                 label="ICON-D2 valid-hr irr.")
    l2 = ax2.plot(icon["hour_utc_int"], icon["mean_p_kw"], color=PAL["blue"], marker="s", markersize=2.7,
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
            transform=ax.transAxes, va="top", ha="left", fontsize=5.7, color="#222222")
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=5.6)

    save_fig(fig, "fig2_v34_fleet_substation_audit")


def make_fig3() -> None:
    rmse34 = pd.read_csv(V34_DIR / "v34_dual_lso_30f_rmse.csv").set_index("model")
    cosub = pd.read_csv(R4_DIR / "r4_cosub_3way_control.csv")
    supp = pd.read_csv(R4_DIR / "r4_support_audit.csv").set_index("feature")
    pf = pd.read_csv(R3_DIR / "r3_p2a_per_feeder_errors.csv")
    r8_ci = pd.read_csv(R8_DIR / "r8_exp4_and_p2b_paired_cis.csv")
    eq3 = pd.read_csv(R4_DIR / "r4_equal_feature_3arm.csv")

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 5.15))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.35, hspace=0.45)

    ax = fig.add_subplot(gs[0, 0]); panel_lbl(ax, "a")
    arms_a = [
        ("Plain_LR", "Linear\n(3F)", PAL["rust"]),
        ("Additive_LR_24F", "Additive\nLR (24F)", PAL["crimson"]),
        ("Direct_30F", "Direct\ntree (30F)", PAL["slate"]),
        ("S0_PV_HU", "Bilinear\nS0 (2F)", PAL["steel"]),
        ("Full_Env_30F", "Full-env\n30F", PAL["blue"]),
        ("PV_Add_30F", "PV+HU\n30F", PAL["teal"]),
    ]
    xa, wa = np.arange(len(arms_a)), 0.36
    ov_v = [float(rmse34.loc[a, "dual_lso_pmin_rmse_kw"]) for a, _, _ in arms_a]
    pk_v = [float(rmse34.loc[a, "peak_p95_rmse_kw"]) for a, _, _ in arms_a]
    cols_a = [c for _, _, c in arms_a]
    ax.bar(xa - wa / 2, ov_v, width=wa * 0.90, color=cols_a, alpha=0.92, label="Overall RMSE")
    ax.bar(xa + wa / 2, pk_v, width=wa * 0.90, color=cols_a, alpha=0.36, edgecolor=cols_a, linewidth=0.7, label="Peak-P95 RMSE")
    for xi, vo, vp in zip(xa, ov_v, pk_v):
        ax.text(xi - wa / 2, vo + 0.6, f"{vo:.1f}", ha="center", va="bottom", fontsize=5.1, fontweight="bold")
        ax.text(xi + wa / 2, vp + 0.6, f"{vp:.1f}", ha="center", va="bottom", fontsize=5.0, color="#333333")
    rec_pct = 100.0 * (rmse34.loc["Additive_LR_24F", "dual_lso_pmin_rmse_kw"] - rmse34.loc["S0_PV_HU", "dual_lso_pmin_rmse_kw"]) / (
        rmse34.loc["Additive_LR_24F", "dual_lso_pmin_rmse_kw"] - rmse34.loc["PV_Add_30F", "dual_lso_pmin_rmse_kw"]
    )
    ax.annotate(f"Bilinear PV×GHI term drives {rec_pct:.1f}%\nof 24F→30F error recovery",
                xy=(3 - wa / 2, ov_v[3] + 2.5), xytext=(2.58, 42.5),
                fontsize=5.2, color="#1F2937",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#EEF4FB", edgecolor=PAL["steel"], lw=0.6),
                arrowprops=dict(arrowstyle="->", color=PAL["steel"], lw=0.8))
    ax.set_xticks(xa); ax.set_xticklabels([lbl for _, lbl, _ in arms_a], fontsize=5.4)
    ax.set_ylim(0, 72.0); ax.set_ylabel("Dual-LSO $P_{\\min}$ RMSE (kW)")
    ax.set_title("Bilinear PV×GHI vs. 24F additive linear (30F)")
    ax.legend(loc="upper right", fontsize=5.4)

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

    save_fig(fig, "fig3_v34_model_transfer_and_mechanism")


def make_fig4() -> None:
    prim = pd.read_csv(V34_DIR / "v34_primary_summary.csv").set_index("pipeline")
    cb = pd.read_csv(V34_DIR / "v34_cross_budget_same_scorer.csv")
    boot = pd.read_csv(V34_DIR / "v34_cross_budget_substation_bootstrap.csv")
    mod = pd.read_csv(V34_DIR / "v34_modpv48_cross_budget.csv")
    ep_aud = pd.read_csv(V34_DIR / "v34_stage1_imax_s_substation_audit.csv")
    y1_cv = pd.read_csv(V34_DIR / "v34_y1_t0_weight_prelock_cv.csv")

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 5.75))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.35, hspace=0.48)

    # Panel a: Primary 30F K=20 Two-Objective Trade-Off (de-crowded offsets)
    ax = fig.add_subplot(gs[0, 0]); panel_lbl(ax, "a")
    pts_a = [
        ("Rule_PV_kW + Linear", "PV kW", PAL["crimson"], "X", (6, -9), "left"),
        ("T0_PredP99_Only (0/100) + Linear", "0/100 P99", PAL["rust"], "P", (-6, -8), "right"),
        ("T0_Weighted_25f_75p99 + Linear", "T0_Wtd (25/75)", PAL["green"], "*", (-6, 1), "right"),
        ("Hybrid 10+10 (Cap+Lin) + Linear", "10+10 Lin.", PAL["lilac"], "p", (-6, 8), "right"),
        ("S0_PV_HU (Own)", "Linear S0", PAL["steel"], "d", (6, -10), "left"),
        ("Full_Env_30F (Own)", "Full-env 30F", PAL["blue"], "s", (6, -1), "left"),
        ("PV_Add_30F (Own)", "PV+HU 30F", PAL["teal"], "D", (6, 8), "left"),
        ("Rule_PV_per_HU + Linear", "PV/HU", PAL["gold"], "^", (6, -4), "left"),
        ("Direct_30F (Own)", "Direct 30F", PAL["slate"], "o", (6, -8), "left"),
    ]
    for p_nm, lbl, clr, mk, xyoff, ha_v in pts_a:
        x_p99 = float(prim.loc[p_nm, "worst_unmon_p99_kw"])
        y_con = float(prim.loc[p_nm, "con_e2e_cap_pct"])
        y_nom = float(prim.loc[p_nm, "nom_e2e_cap_pct"])
        ax.plot([x_p99, x_p99], [y_con, y_nom], color=clr, linewidth=0.85, alpha=0.45)
        ax.scatter([x_p99], [y_con], s=48 if mk == "*" else 28, color=clr, marker=mk, zorder=6)
        ax.scatter([x_p99], [y_nom], s=18, facecolor="white", edgecolor=clr, marker=mk, linewidth=0.9, zorder=5)
        ax.annotate(lbl, (x_p99, y_con), xytext=xyoff, textcoords="offset points",
                    ha=ha_v, va="center", fontsize=5.0, color=clr, fontweight="bold" if "T0_Wtd" in lbl else "normal")
    ax.scatter([], [], s=24, color="#333333", marker="o", label="Conservative ($\\alpha$ = 0.005, Ceil)")
    ax.scatter([], [], s=16, facecolor="white", edgecolor="#333333", marker="o", label="Nominal ($\\alpha$ = 1.0%, Emp)")
    ax.set_xlim(39, 136); ax.set_ylim(18.0, 43.0)
    ax.set_xlabel("Worst unmonitored feeder-head P99 export (kW)")
    ax.set_ylabel("End-to-end fleet-49 capture (%)")
    ax.set_title("Primary 30F K = 20 two-objective frontier")
    ax.legend(loc="lower right", fontsize=5.1)

    # Panel b: Cross-Budget Dominance (Hi49 K=8..28 + Mod48/Disjoint31)
    ax = fig.add_subplot(gs[0, 1]); panel_lbl(ax, "b")
    cb_lin = cb[cb["fixed_scorer"] == "S0_PV_HU"]
    mod_all = mod[(mod["cohort"] == "ModPV_All48") & (mod["endpoint"] == "ModPV_Unified_1.0kW_HU")]
    mod_dis = mod[(mod["cohort"] == "ModPV_DisjointSub") & (mod["endpoint"] == "ModPV_Unified_1.0kW_HU")]
    slots = [
        ("hi", 8, "Hi\nK=8"), ("hi", 12, "Hi\nK=12"), ("hi", 16, "Hi\nK=16"),
        ("hi", 20, "Hi\nK=20"), ("hi", 24, "Hi\nK=24"), ("hi", 28, "Hi\nK=28*"),
        ("mod48", 16, "Mod48\nK=16"), ("dis31", 16, "Disj31\nK=16*"),
    ]
    xb, wb = np.arange(len(slots)), 0.195

    def get_m(src, kv, rk):
        df_s = cb_lin if src == "hi" else (mod_all if src == "mod48" else mod_dis)
        r = df_s[(df_s["budget_K"] == kv) & (df_s["roster_rule"] == rk)].iloc[0]
        return float(r["con_e2e_cap_pct"]), float(r["worst_unmon_p99_kw"])

    rules_b = [
        ("Rule_PV_kW", "PV kW (100%)", PAL["crimson"]),
        ("Hybrid_75cap_Linear", "75% res.", PAL["gold"]),
        ("T0_Weighted_25f_75p99", "T0_Wtd (25/75)", PAL["green"]),
        ("S0_PV_HU", "S0 Lin. (0%)", PAL["steel"]),
    ]
    cap_p99s = [get_m(s, k, "Rule_PV_kW")[1] for s, k, _ in slots]
    for j, (rk, lbl, clr) in enumerate(rules_b):
        vals, p99s = zip(*[get_m(s, k, rk) for s, k, _ in slots])
        xpos = xb + (j - 1.5) * wb
        ax.bar(xpos, vals, width=wb * 0.90, color=clr, alpha=0.90, label=lbl)
        if rk == "T0_Weighted_25f_75p99":
            for i, (vx, px) in enumerate(zip(vals, p99s)):
                tag_c = PAL["green"] if px <= cap_p99s[i] + 0.1 else PAL["rust"]
                ax.text(xpos[i], vx + 0.6, f"{px:.0f}", ha="center", va="bottom", fontsize=4.8, color=tag_c, fontweight="bold")
    b_le24 = boot[(boot["budget_K"] <= 24) & (boot["roster_rule"] == "T0_Weighted_25f_75p99")]
    b28 = boot[(boot["budget_K"] == 28) & (boot["roster_rule"] == "T0_Weighted_25f_75p99")].iloc[0]
    ax.annotate(f"K=8–24: {b_le24['prob_weak_3metric_dom_vs_cap'].min()*100:.0f}–{b_le24['prob_weak_3metric_dom_vs_cap'].max()*100:.0f}% dom.\n"
                f"K=28 tapers to {b28['prob_weak_3metric_dom_vs_cap']*100:.1f}%\nDisj31: PV kW wins P99",
                xy=(5 + 0.5 * wb, 31.0), xytext=(-0.15, 40.5),
                fontsize=4.7, color="#1F2937",
                bbox=dict(boxstyle="round,pad=0.20", facecolor="#ECFDF5", edgecolor=PAL["green"], lw=0.55),
                arrowprops=dict(arrowstyle="->", color=PAL["dark"], lw=0.7))
    ax.axvline(5.5, color="#888888", linestyle=":", linewidth=0.75)
    ax.set_xticks(xb); ax.set_xticklabels([s[2] for s in slots], fontsize=4.9)
    ax.set_ylim(0, 58.0); ax.set_ylabel("Conservative E2E capture (%)")
    ax.set_title("Cross-budget dominance (K=8–24 vs. K=28 & Disj31)")
    ax.legend(ncol=2, loc="upper right", fontsize=4.7, columnspacing=0.5, handlelength=0.9)

    # Panel c: Direct Stage-1 Multi-Endpoint Audit incl. I_max & Apparent Power S
    ax = fig.add_subplot(gs[1, 0]); panel_lbl(ax, "c")
    ep_df = ep_aud[ep_aud["audit_type"] == "HighPV49_K20_MultiEndpoint"].set_index("roster_rule")
    ep_cols = [
        ("s1_epA_pmin_m1_pct", "Peak rev.\n$P_{\\min}\\leq-1$"),
        ("s1_epC_pmean_m05_pct", "60-m avg\n$P_{\\mathrm{mean}}$"),
        ("s1_epD_imax_top5_pct", "Top-5%\n$I_{\\max}$"),
        ("s1_epE_s_top5_pct", "Top-5%\napparent $S$"),
    ]
    r_show = [
        ("Rule_PV_kW", "PV kW", PAL["crimson"]),
        ("T0_Weighted_25f_75p99", "T0_Wtd (25/75)", PAL["green"]),
        ("S0_PV_HU", "Linear S0", PAL["steel"]),
        ("PV_Add_30F", "PV+HU 30F", PAL["teal"]),
        ("PV_Add_30F_ImaxTarget", "30F ($I_{\\max}$-retgt)", PAL["plum"]),
    ]
    xc, wc = np.arange(len(ep_cols)), 0.16
    for j, (rk, lbl, clr) in enumerate(r_show):
        ys = [float(ep_df.loc[rk, col]) for col, _ in ep_cols]
        xpos = xc + (j - 2.0) * wc
        ax.bar(xpos, ys, width=wc * 0.88, color=clr, alpha=0.90, label=lbl)
        for xi, yv in zip(xpos, ys):
            if rk in ("Rule_PV_kW", "T0_Weighted_25f_75p99", "PV_Add_30F_ImaxTarget"):
                ax.text(xi, yv + 0.7, f"{yv:.0f}", ha="center", va="bottom", fontsize=4.5, color=clr)
    sub_row = ep_aud[ep_aud["audit_type"] == "Substation_Aggregation_50MultiSub"].iloc[0]
    ax.text(0.98, 0.96,
            f"50 multi-feeder subs:\n{sub_row['s1_epD_imax_top5_pct']:.1f}% rev. MWh cancel;\n{sub_row['worst_unmon_imax_p99_a']:.1f}% rev. hrs masked",
            transform=ax.transAxes, ha="right", va="top", fontsize=4.8,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#FEF6E2", edgecolor="#C79A3B", lw=0.5))
    ax.set_xticks(xc); ax.set_xticklabels([l for _, l in ep_cols], fontsize=5.4)
    ax.set_ylim(0, 92.0); ax.set_ylabel("Stage-1 high-PV cohort capture (%)")
    ax.set_title("Stage-1 audit on $P_{\\min}$, $P_{\\mathrm{mean}}$, $I_{\\max}$, and $S$ (K=20)")
    ax.legend(ncol=2, loc="upper left", fontsize=4.7, columnspacing=0.5, handlelength=0.9)

    # Panel d: Non-censored Year-1 5-Fold LSO CV Weight Sweep (FA33-08 / R2-M1 fix!)
    ax = fig.add_subplot(gs[1, 1]); panel_lbl(ax, "d")
    lo_q90 = y1_cv[(y1_cv["prelock_regime"] == "LoPV86_Q90Tail_PminLt0") & (y1_cv["norm_mode"] == "minmax")].groupby("w_freq", as_index=False)[["y1_prob_weak_2metric_dom_vs_cap"]].mean()
    r194_mm = y1_cv[(y1_cv["prelock_regime"] == "Res194_Y1_5Fold_0p50") & (y1_cv["norm_mode"] == "minmax")].groupby("w_freq", as_index=False)[["y1_prob_weak_2metric_dom_vs_cap", "y1_worst_p99_delta_kw"]].mean()
    r194_rk = y1_cv[(y1_cv["prelock_regime"] == "Res194_Y1_5Fold_0p50") & (y1_cv["norm_mode"] == "rank")].groupby("w_freq", as_index=False)[["y1_prob_weak_2metric_dom_vs_cap", "y1_worst_p99_delta_kw"]].mean()

    ax.plot(lo_q90["w_freq"], lo_q90["y1_prob_weak_2metric_dom_vs_cap"] * 100, "-o", color=PAL["teal"], markersize=4.0, label="Y1 LoPV-86 Q90 tail (minmax)")
    ax.plot(r194_mm["w_freq"], r194_mm["y1_prob_weak_2metric_dom_vs_cap"] * 100, "-s", color=PAL["blue"], markersize=4.0, label="Y1 Res194 OOF (minmax)")
    ax.plot(r194_rk["w_freq"], r194_rk["y1_prob_weak_2metric_dom_vs_cap"] * 100, "--D", color=PAL["green"], markersize=3.8, label="Y1 Res194 OOF (rank)")
    ax.axvline(0.25, color=PAL["crimson"], linestyle="--", linewidth=0.9, label="Selected $w_f=0.25$")
    ax.text(0.98, 0.95,
            "Raw 0.50 cutoff is 0-censored\non Y1 LoPV; non-censored Y1 CV\nshows P99 breakout at $w_f\\geq 0.75$",
            transform=ax.transAxes, va="top", ha="right", fontsize=4.85, color="#1F2937",
            bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFF1F2", edgecolor=PAL["crimson"], lw=0.5))
    ax.set_xlim(-0.05, 1.05); ax.set_ylim(-4, 108)
    ax.set_xlabel("Year-1 frequency weight $w_f$ ($w_{\\mathrm{P99}} = 1 - w_f$)")
    ax.set_ylabel("Year-1 LSO CV 2-metric dom. vs. PV kW (%)")
    ax.set_title("Non-censored Year-1 5-fold weight audit (zero Y2 peek)")
    ax.legend(loc="lower left", fontsize=4.7, handlelength=1.1)

    save_fig(fig, "fig4_v34_stage1_dominance_and_endpoints")


def make_fig5() -> None:
    prim = pd.read_csv(V34_DIR / "v34_primary_summary.csv").set_index("pipeline")
    fro = pd.read_csv(V34_DIR / "v34_alpha_sweep_frontier.csv")
    ex = pd.read_csv(V34_DIR / "v34_expost_matched_fpr.csv")
    ci33 = pd.read_csv(V34_DIR / "v34_paired_bootstrap_cis_33row.csv")
    hd = pd.read_csv(V34_DIR / "v34_hd_p90_key_contrasts.csv").set_index("contrast")
    fc = pd.read_csv(V34_DIR / "v34_four_cell_matrix.csv").iloc[0]
    res194 = pd.read_csv(V34_DIR / "v34_tier3_res194_5fold_30f.csv")
    sw = pd.read_csv(V34_DIR / "v34_tier3_swapped_year_y2_to_y1.csv")

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 7.6))
    gs = gridspec.GridSpec(3, 2, figure=fig, wspace=0.46, hspace=0.52)

    ax = fig.add_subplot(gs[0, 0]); panel_lbl(ax, "a")
    for sc, lbl, clr, ls, mk in [
        ("Full_Env_30F", "Full-env 30F (ACI)", PAL["blue"], "-", "s"),
        ("PV_Add_30F", "PV+HU 30F (ACI)", PAL["teal"], "-", "D"),
        ("Linear_S0", "Linear S0 (ACI)", PAL["steel"], "--", "d"),
        ("Online_Local_Reg", "Causal online OLS", PAL["gold"], "-.", "^"),
        ("Persist_NWP_24h", "NWP-scaled 24h", PAL["rust"], ":", "v"),
        ("Persist_ClearSky_24h", "Clear-sky 24h (0 NWP)", PAL["slate"], ":", "o"),
    ]:
        sub = fro[fro["scorer"] == sc].sort_values("tot_fa_days")
        ax.plot(sub["tot_fa_days"], sub["e2e_cap_pct"], linestyle=ls, marker=mk, markersize=3.0, color=clr, label=lbl)
    ex_pf = ex[(ex["regime"] == "ExPost_Static_PerFeeder_0.60pct_FPR") & (ex["scorer"] == "PV_Add_30F")].iloc[0]
    ex_pl = ex[(ex["regime"] == "ExPost_Static_Pooled_0.60pct_FPR") & (ex["scorer"] == "PV_Add_30F")].iloc[0]
    ax.scatter([ex_pf["tot_fa_days"], ex_pl["tot_fa_days"]], [ex_pf["fleet49_cap_pct"], ex_pl["fleet49_cap_pct"]],
               s=34, marker="P", color=PAL["crimson"], zorder=7, label="Static 0.60% FPR (PF / Pool)")
    ax.annotate(f"Ex-post PF 0.60%\n({int(ex_pf['tot_fa_days'])}d, {ex_pf['fleet49_cap_pct']:.1f}%)",
                xy=(ex_pf["tot_fa_days"], ex_pf["fleet49_cap_pct"]), xytext=(105, 36.5),
                fontsize=4.8, color=PAL["crimson"], arrowprops=dict(arrowstyle="->", color=PAL["crimson"], lw=0.7))
    ax.text(0.98, 0.16, "Valid climatology (off-axis $\\rightarrow$):\nAUROC 0.951, 0 night FP,\n12.0% cap at 1,369 FA d",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=4.6,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#F8FAFC", edgecolor="#94A3B8", lw=0.5))
    ax.set_xlim(15, 445); ax.set_ylim(2, 51.0)
    ax.set_xlabel("Total cohort non-event alert days (d / 20 fdr-yr)")
    ax.set_ylabel("Fleet-49 E2E capture (%)")
    ax.set_title("Stage-2 Pareto frontier vs. persistence & online OLS")
    ax.legend(ncol=2, loc="upper left", fontsize=4.3, handlelength=1.0, columnspacing=0.6, labelspacing=0.18)

    ax = fig.add_subplot(gs[0, 1]); panel_lbl(ax, "b")
    ex_pl06 = ex[ex["regime"] == "ExPost_Static_Pooled_0.60pct_FPR"].set_index("scorer")
    ex_pf06 = ex[ex["regime"] == "ExPost_Static_PerFeeder_0.60pct_FPR"].set_index("scorer")
    grps = ["Forward\ncons.\n(0.5% Ceil)", "Forward\nnom.\n(1.0% Emp)", "Static\npooled\n(0.60%)", "Static\nper-fdr\n(0.60%)"]
    p90_lin = [prim.loc["S0_PV_HU (Own)", "con_fa_p90"], prim.loc["S0_PV_HU (Own)", "nom_fa_p90"], ex_pl06.loc["S0_PV_HU", "fa_p90_days"], ex_pf06.loc["S0_PV_HU", "fa_p90_days"]]
    p90_pva = [prim.loc["Fixed S0_PV_HU + PV_Add_30F", "con_fa_p90"], prim.loc["Fixed S0_PV_HU + PV_Add_30F", "nom_fa_p90"], ex_pl06.loc["PV_Add_30F", "fa_p90_days"], ex_pf06.loc["PV_Add_30F", "fa_p90_days"]]
    p90_fe  = [prim.loc["Fixed S0_PV_HU + Full_Env_30F", "con_fa_p90"], prim.loc["Fixed S0_PV_HU + Full_Env_30F", "nom_fa_p90"], ex_pl06.loc["Full_Env_30F", "fa_p90_days"], ex_pf06.loc["Full_Env_30F", "fa_p90_days"]]
    xb, wb = np.arange(4), 0.25
    for j, (yv, lbl, clr) in enumerate([(p90_lin, "Linear S0", PAL["steel"]), (p90_pva, "PV+HU 30F", PAL["teal"]), (p90_fe, "Full-env 30F", PAL["blue"])]):
        xp = xb + (j - 1.0) * wb
        ax.bar(xp, yv, width=wb * 0.88, color=clr, alpha=0.88, label=lbl)
        for xi, v in zip(xp, yv):
            ax.text(xi, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=4.8)
    ax.text(0.98, 0.78, f"HD-P90 reduction (Fixed S0):\nPV+HU: {hd.loc['Fixed_S0: PV_Add_30F vs Lin_S0','point_delta_hdp90']:.1f} d/yr\nFull-env: {hd.loc['Fixed_S0: Full_Env_30F vs Lin_S0','point_delta_hdp90']:.1f} d/yr",
            transform=ax.transAxes, ha="right", va="top", fontsize=4.8, color="#1F2937")
    ax.set_xticks(xb); ax.set_xticklabels(grps, fontsize=5.1)
    ax.set_ylim(0, 35.0); ax.set_ylabel("P90 non-event alert days fdr$^{-1}$ yr$^{-1}$")
    ax.set_title("Year-2 fixed-list P90 FA tail (Forward ACI & Static)")
    ax.legend(loc="upper right", fontsize=4.9)

    ax = fig.add_subplot(gs[1, 0]); panel_lbl(ax, "c")
    c_cap = ci33[ci33["metric"] == "capture_pp"].set_index("contrast")
    specs_c = [
        ("Own: PV_Add_30F vs PV_kW+Lin", "PV+HU 30F vs PV kW"),
        ("10+10_Linear vs PV_kW (same S0)", "10+10 Lin vs PV kW"),
        ("10+10_PVAdd_30F vs PV_kW (same PVAdd30F)", "10+10 30F vs PV kW"),
        ("Own: PV_Add_30F vs PV/HU+Lin", "PV+HU 30F vs PV/HU"),
        ("Own: PV_Add_30F vs S0_PV_HU", "PV+HU 30F vs Linear"),
        ("Fixed_S0: PV_Add_30F vs Lin_S0", "Fixed S0: 30F vs Lin"),
    ]
    yc = np.arange(len(specs_c))
    for i, (ck, lbl) in enumerate(specs_c):
        r = c_cap.loc[ck]; d = r["point_delta"]
        ax.errorbar(d, i - 0.2, xerr=[[d - r["blk14_lo"]], [r["blk14_hi"] - d]], fmt="o", markersize=2.7, color=PAL["teal"], label="14-day block" if i == 0 else None)
        ax.errorbar(d, i, xerr=[[d - r["rerank_lo"]], [r["rerank_hi"] - d]], fmt="s", markersize=2.7, color=PAL["blue"], label="Sub. re-rank" if i == 0 else None)
        ax.errorbar(d, i + 0.2, xerr=[[d - r["fixsub_lo"]], [r["fixsub_hi"] - d]], fmt="^", markersize=2.7, color=PAL["slate"], label="Fixed-list sub." if i == 0 else None)
        hi_v = max(r["blk14_hi"], r["rerank_hi"], r["fixsub_hi"])
        ax.text(hi_v + 0.35, i, f"{d:+.2f}", va="center", ha="left", fontsize=4.9)
    ax.axvline(0, color="#222222", linestyle="--", linewidth=0.8)
    ax.set_yticks(yc); ax.set_yticklabels([x[1] for x in specs_c], fontsize=5.2); ax.invert_yaxis()
    ax.set_xlim(-6.5, 18.8); ax.set_xlabel("$\\Delta$ capture (pp, unadj. 3-scope 95% CIs, B=10,000)")
    ax.set_title("Primary 30F capture confidence intervals")
    ax.legend(loc="lower right", fontsize=4.8)

    ax = fig.add_subplot(gs[1, 1]); panel_lbl(ax, "d")
    specs_d = [
        ("Own: PV_Add_30F vs PV_kW+Lin", "fa_mean_daywt", "Own PV+HU vs PV kW (Mean)"),
        ("Fixed_S0: PV_Add_30F vs Lin_S0", "fa_mean_daywt", "Fixed S0: PV+HU (Mean)"),
        ("Fixed_S0: Full_Env_30F vs Lin_S0", "fa_mean_daywt", "Fixed S0: Full-env (Mean)"),
        ("Own: PV_Add_30F vs S0_PV_HU", "fa_mean_daywt", "Own PV+HU vs Linear (Mean)"),
        ("Fixed_S0: Full_Env_30F vs Lin_S0", "fa_p90_days", "Fixed S0: Full-env (P90)"),
        ("Own: PV_Add_30F vs PV_kW+Lin", "fa_p90_days", "Own PV+HU vs PV kW (P90)"),
    ]
    yd = np.arange(len(specs_d))
    for i, (ck, mk, lbl) in enumerate(specs_d):
        r = ci33[(ci33["contrast"] == ck) & (ci33["metric"] == mk)].iloc[0]; d = r["point_delta"]
        ax.errorbar(d, i - 0.2, xerr=[[d - r["blk14_lo"]], [r["blk14_hi"] - d]], fmt="o", markersize=2.7, color=PAL["teal"], label="14-day block" if i == 0 else None)
        ax.errorbar(d, i, xerr=[[d - r["rerank_lo"]], [r["rerank_hi"] - d]], fmt="s", markersize=2.7, color=PAL["blue"], label="Sub. re-rank" if i == 0 else None)
        ax.errorbar(d, i + 0.2, xerr=[[d - r["fixsub_lo"]], [r["fixsub_hi"] - d]], fmt="^", markersize=2.7, color=PAL["slate"], label="Fixed-list sub." if i == 0 else None)
        hi_v = max(r["blk14_hi"], r["rerank_hi"], r["fixsub_hi"])
        ax.text(max(hi_v, 0.0) + 0.45, i, f"{d:+.2f} d".replace("-", "\u2212"), va="center", ha="left", fontsize=4.9)
    ax.axvline(0, color="#222222", linestyle="--", linewidth=0.8)
    ax.set_yticks(yd); ax.set_yticklabels([x[2] for x in specs_d], fontsize=5.0); ax.invert_yaxis()
    ax.set_xlim(-32.0, 12.0); ax.set_xlabel("$\\Delta$ FA days fdr$^{-1}$ yr$^{-1}$ (unadj. 95% CIs)")
    ax.set_title("Primary 30F false-alarm CIs (B=10,000)")
    ax.legend(loc="upper left", fontsize=4.7)

    ax = fig.add_subplot(gs[2, 0]); panel_lbl(ax, "e")
    combos = [
        ("(0,0)\nLin+Lin", prim.loc["S0_PV_HU (Own)", "con_e2e_cap_pct"], prim.loc["S0_PV_HU (Own)", "con_tot_fa_days"]),
        ("(0,1)\nLin+30F", fc["c01_s0_pva"], prim.loc["Fixed S0_PV_HU + PV_Add_30F", "con_tot_fa_days"]),
        ("(1,0)\n30F+Lin", fc["c10_pva_s0"], np.nan),
        ("(1,1)\n30F+30F", fc["c11_pva_pva"], prim.loc["PV_Add_30F (Own)", "con_tot_fa_days"]),
        ("Full-env\n(Own)", prim.loc["Full_Env_30F (Own)", "con_e2e_cap_pct"], prim.loc["Full_Env_30F (Own)", "con_tot_fa_days"]),
        ("T0_Wtd\n+Lin", prim.loc["T0_Weighted_25f_75p99 + Linear", "con_e2e_cap_pct"], prim.loc["T0_Weighted_25f_75p99 + Linear", "con_tot_fa_days"]),
    ]
    xe = np.arange(len(combos))
    ax.bar(xe, [c[1] for c in combos], width=0.52, color=[PAL["steel"], PAL["teal"], PAL["gold"], PAL["blue"], PAL["plum"], PAL["green"]], alpha=0.88)
    for i, (_, vp, fd) in enumerate(combos):
        txt = f"{vp:.1f}%\n({int(fd)}d)" if not np.isnan(fd) else f"{vp:.1f}%"
        ax.text(i, vp + 0.5, txt, ha="center", va="bottom", fontsize=4.9, fontweight="bold" if i == 3 else "normal")
    ax.text(0.98, 0.96, f"Shapley decomposition:\n{fc['shapley_placement_pct']:.1f}% placement / {fc['shapley_scorer_pct']:.1f}% scorer",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.1)
    ax.set_xticks(xe); ax.set_xticklabels([c[0] for c in combos], fontsize=5.1)
    ax.set_ylim(0, 44.0); ax.set_ylabel("Conservative E2E capture (%)")
    ax.set_title("Canonical 30F Stage-1 × Stage-2 decoupling")

    ax = fig.add_subplot(gs[2, 1]); panel_lbl(ax, "f")
    r194_s2 = res194[res194["stage2_scorer"] == "S0_PV_HU"]
    sw_s2 = sw[(sw["budget_K"] == 20) & (sw["stage2_scorer"] == "S0_PV_HU")]
    coh_slots = [
        ("Res194 K=20\n(10.3%)", r194_s2[r194_s2["budget_K"] == 20]),
        ("Res194 K=40\n(20.6%)", r194_s2[r194_s2["budget_K"] == 40]),
        ("Res194 K=80\n(41.2%)", r194_s2[r194_s2["budget_K"] == 80]),
        ("Swapped Y2→Y1\n(K=20)", sw_s2),
    ]
    xf, wf = np.arange(len(coh_slots)), 0.24
    for j, (rk, lbl, clr) in enumerate([("Rule_PV_kW", "PV kW", PAL["crimson"]), ("T0_Weighted_25f_75p99", "T0_Wtd (25/75)", PAL["green"]), ("S0_PV_HU", "S0 Linear", PAL["steel"])]):
        ys, p99s = [], []
        for _, df_k in coh_slots:
            row = df_k[df_k["roster_rule"] == rk].iloc[0]
            ys.append(float(row["con_e2e_cap_pct"]))
            p99s.append(float(row["worst_unmon_p99_kw"]))
        xp = xf + (j - 1.0) * wf
        ax.bar(xp, ys, width=wf * 0.88, color=clr, alpha=0.90, label=lbl)
        for xi, yv, p9 in zip(xp, ys, p99s):
            ax.text(xi, yv + 0.9, f"{p9:.0f}", ha="center", va="bottom", fontsize=4.6, color=clr)
    ax.set_xticks(xf); ax.set_xticklabels([c[0] for c in coh_slots], fontsize=5.1)
    ax.set_ylim(0, 88.0); ax.set_ylabel("Conservative E2E capture (%)")
    ax.set_title("Out-of-sample confirmations (labels: worst P99 kW)")
    ax.legend(loc="upper left", fontsize=4.9)

    save_fig(fig, "fig5_v34_stage2_screening_and_confirmations")


def make_fig6() -> None:
    c_df = pd.read_csv(V34_DIR / "v34_exp4_30f_contrasts_holm.csv").set_index("contrast_id")
    st = pd.read_csv(V34_DIR / "v34_exp4_30f_staleness.csv")
    did = pd.read_csv(V34_DIR / "v34_exp4_30f_placebo_did.csv")

    fig = plt.figure(figsize=(DOUBLE_COL_IN, 5.05))
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.54, hspace=0.45)

    ax = fig.add_subplot(gs[0, 0]); panel_lbl(ax, "a")
    arms_e4 = [("Additive_LR_24F", "Additive\n24F"), ("Direct_30F", "Direct\n30F"), ("PV_Add_30F", "PV+HU\n30F"), ("Full_Env_30F", "Full-env\n30F")]
    st_frz = st[st["scenario"] == "Frozen_All"].set_index("arm")
    st_upd = st[st["scenario"] == "Stale_0d"].set_index("arm")
    xa, wa = np.arange(len(arms_e4)), 0.34
    fz_v = [float(st_frz.loc[a, "rmse_hi_irr"]) for a, _ in arms_e4]
    up_v = [float(st_upd.loc[a, "rmse_hi_irr"]) for a, _ in arms_e4]
    ax.bar(xa - wa / 2, fz_v, width=wa * 0.9, color=PAL["crimson"], alpha=0.85, label="Frozen pre-step registry")
    ax.bar(xa + wa / 2, up_v, width=wa * 0.9, color=PAL["teal"], alpha=0.90, label="Updated registry (0 d)")
    for i, (fz, up) in enumerate(zip(fz_v, up_v)):
        ax.text(i - wa / 2, fz + 0.3, f"{fz:.1f}", ha="center", va="bottom", fontsize=5.2, color=PAL["crimson"])
        ax.text(i + wa / 2, up + 0.3, f"{up:.1f}", ha="center", va="bottom", fontsize=5.2, fontweight="bold", color="#0B7A63")
    ax.set_xticks(xa); ax.set_xticklabels([l for _, l in arms_e4], fontsize=5.6)
    ax.set_ylim(0, max(fz_v) * 1.25); ax.set_ylabel("High-irradiance RMSE (kW)")
    ax.set_title("Canonical 30F PV-step 4-cell sensitivity (n = 23)")
    ax.legend(loc="upper right", fontsize=5.2)

    # Panel b: Explicitly labeled Unadjusted 95% sub. CIs (with Holm P_H) & Shapley (FA33-04 fix!)
    ax = fig.add_subplot(gs[0, 1]); panel_lbl(ax, "b")
    items = [
        ("C1_Registry_Updated_vs_Frozen_PV_Add_30F", "PV+HU 30F: Upd − Frz", PAL["teal"]),
        ("C2_Registry_Updated_vs_Frozen_Full_Env_30F", "Full-env 30F: Upd − Frz", PAL["blue"]),
        ("C3_Model_PV_Add_30F_vs_Direct_30F_Updated", "Upd: PV+HU − Direct", PAL["slate"]),
        ("C5_Model_PV_Add_30F_vs_S0_PV_HU_Updated", "Upd: PV+HU − S0", PAL["steel"]),
        ("C6_Bilinear_S0_vs_Additive_LR_24F_Updated", "Upd: S0 − Additive 24F", PAL["gold"]),
        ("Shapley_Direct_30F_to_PV_Add_30F__Diff_Reg_Minus_Mod", "Shapley (Reg − Mod)", PAL["plum"]),
    ]
    for i, (ck, lbl, clr) in enumerate(items):
        r = c_df.loc[ck]; d = r["delta_kw"]
        ax.errorbar(d, i, xerr=[[d - r["ci95_lo"]], [r["ci95_hi"] - d]], fmt="o", markersize=3.7, color=clr, elinewidth=1.15, capsize=1.9)
        p_use = r["p_holm_7"] if not np.isnan(r["p_holm_7"]) else r["p_boot_raw"]
        p_tag = "P_H" if not np.isnan(r["p_holm_7"]) else "P"
        d_str = f"{d:+.2f}".replace("-", "\u2212")
        ax.text(max(r["ci95_hi"] + 0.25, 0.25), i, f"{d_str} (${p_tag}$={p_use:.3f})", va="center", ha="left", fontsize=5.0)
    ax.axvline(0, color="#333333", linestyle="--", linewidth=0.8)
    ax.set_yticks(np.arange(len(items))); ax.set_yticklabels([x[1] for x in items], fontsize=5.3); ax.invert_yaxis()
    ax.set_xlim(-17.2, 7.2); ax.set_xlabel("Paired $\\Delta$RMSE (kW, unadj. 95% sub. CI, n = 21)")
    ax.set_title("Unadjusted 95% sub. CIs (Holm $P_H$) & Shapley")

    ax = fig.add_subplot(gs[1, 0]); panel_lbl(ax, "c")
    scens = ["Stale_0d", "Stale_30d", "Stale_60d", "Stale_90d", "Stale_180d", "Stale_365d", "PV_noise_-15pct", "PV_noise_+15pct"]
    xlbl = ["0d", "30d", "60d", "90d", "180d", "365d", "−15%", "+15%"]
    xc = np.arange(len(scens))
    for arm, lbl, clr, ls, mk in [
        ("Additive_LR_24F", "Additive 24F", PAL["crimson"], "--", "^"),
        ("S0_PV_HU", "Linear S0", PAL["steel"], ":", "d"),
        ("Direct_30F", "Direct 30F", PAL["slate"], "-.", "o"),
        ("PV_Add_30F", "PV+HU 30F", PAL["teal"], "-", "D"),
        ("Full_Env_30F", "Full-env 30F", PAL["blue"], "-", "s"),
    ]:
        sub_l = st[st["arm"] == arm].set_index("scenario")
        vals = [float(sub_l.loc[s, "rmse_hi_irr"]) for s in scens]
        ax.plot(xc[:6], vals[:6], color=clr, linestyle=ls, marker=mk, markersize=3.5, label=lbl)
        ax.plot(xc[6:], vals[6:], color=clr, linestyle="none", marker=mk, markersize=4.3)
    ax.axvline(5.5, color="#666666", linestyle=":", linewidth=0.8)
    ax.set_xticks(xc); ax.set_xticklabels(xlbl, fontsize=5.6)
    ax.set_ylim(12.0, 26.8); ax.set_ylabel("High-irradiance RMSE (kW)")
    ax.set_title("Registry staleness delay & $\\pm$15% PV noise (30F)")
    ax.legend(ncol=2, loc="center left", bbox_to_anchor=(0.01, 0.54), fontsize=4.8, columnspacing=0.6)

    ax = fig.add_subplot(gs[1, 1]); panel_lbl(ax, "d", x=-0.16)
    sub_exp = st[st["arm"] == "PV_Add_30F"].set_index("scenario")
    lags = [0, 30, 60, 90, 180, 365]; xd = np.arange(len(lags))
    frac_hrs = [float(sub_exp.loc[f"Stale_{lg}d", "stale_hi_frac"]) * 100 for lg in lags]
    n_subs = [int(sub_exp.loc[f"Stale_{lg}d", "n_stale_subs"]) for lg in lags]
    ax.bar(xd, frac_hrs, width=0.52, color=PAL["blue"], alpha=0.82)
    for i, (fh, ns) in enumerate(zip(frac_hrs, n_subs)):
        ax.text(i, fh + 1.8, f"{fh:.1f}%\n({ns}/21)", ha="center", va="bottom", fontsize=5.2)
    p_min = float(did["did_p_boot"].min())
    p_max = float(did["did_p_boot"].max())
    ax.set_xticks(xd); ax.set_xticklabels([f"{lg} d" for lg in lags], fontsize=5.7)
    ax.set_ylim(0, 105); ax.set_xlabel("Simulated delay after PV step date")
    ax.set_ylabel("Post-step high-irr. hours stale (%)")
    ax.set_title(f"Staleness exposure (OOF placebo $P$={p_min:.2f}–{p_max:.2f})")

    save_fig(fig, "fig6_v34_unified_exp4_staleness")


if __name__ == "__main__":
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print(f"ALL v34 FIGURES 2-6 GENERATED IN {FIG_DIR}!")
