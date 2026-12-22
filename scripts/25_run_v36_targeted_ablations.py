#!/usr/bin/env python3
"""
P09 v36 — Two Targeted Low-Compute Ablation Experiments for SEGAN Submission Freeze:
  Exp A: Single-term bilinear interaction isolation (`Plain_LR_3F + pv_x_irr` [4F] and
         `Additive_LR_24F + pv_x_irr` [25F]) on BOTH Dual-LSO High-PV 49 and Res194 5-fold LSO,
         including Ridge(10) vs OLS(0) vs StandardScaler+Ridge(10) invariance and Stage-1 placement.
  Exp B: Fair matched-realized-FPR and matched-FA-days comparison of WeeklyBatch_ACI vs
         RollingQuantile_NoACI (Ceil and Emp) across a dense alpha_nom grid on Year-2 High-PV 49
         and Swapped Year-1 High-PV 49 (all 3 scorers: S0_PV_HU, PV_Add_30F, Full_Env_30F),
         plus per-feeder FPR dispersion diagnostics.

Non-destructive: writes strictly to `d:/audit_data/grid_p09/results_v36/` without modifying `results_v34/`.
"""
from __future__ import annotations

import hashlib
import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(os.environ.get("P09_DATA_DIR", str(Path(__file__).resolve().parent.parent))).resolve()
R3_DIR = BASE / "results_r3"
V34_DIR = BASE / "results_v34"
OUT_DIR = BASE / "results_v36"
OUT_DIR.mkdir(parents=True, exist_ok=True)

_spec = importlib.util.spec_from_file_location("v34_core", str(BASE / "scripts" / "17_run_v34_canonical.py"))
v34 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v34)

SEED = v34.SEED
CAL_WEATHER = v34.CAL_WEATHER
DER_STATIC = v34.DER_STATIC
PHYS_INTER = v34.PHYS_INTER
EXTRA_COLS = v34.EXTRA_COLS
S1_PV_HU = v34.S1_PV_HU
S1_PLAIN_LR = v34.S1_PLAIN_LR


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def eval_regression_metrics(df_ev: pd.DataFrame, pred_kw: np.ndarray) -> dict:
    y_true = df_ev["p_min_kw"].to_numpy(np.float64)
    err2 = (y_true - pred_kw) ** 2
    rmse_all = float(np.sqrt(np.mean(err2)))
    tmp = pd.DataFrame({
        "feeder": df_ev["feeder"].values,
        "err2": err2,
        "abs_p": np.abs(y_true),
    })
    fdr_rmse_mean = float(np.sqrt(tmp.groupby("feeder")["err2"].mean()).mean())
    p95_thr = float(np.quantile(tmp["abs_p"], 0.95))
    rmse_p95 = float(np.sqrt(tmp.loc[tmp["abs_p"] >= p95_thr, "err2"].mean()))
    return {
        "dual_lso_pmin_rmse_kw": rmse_all,
        "feeder_avg_rmse_kw": fdr_rmse_mean,
        "peak_p95_rmse_kw": rmse_p95,
    }


def interp_frontier(xs: np.ndarray, ys: np.ndarray, targets: list[float]) -> dict[float, float]:
    order = np.argsort(xs)
    x_s, y_s = xs[order], ys[order]
    # Deduplicate identical x by taking max y (best capture at identical cost)
    df_xy = pd.DataFrame({"x": x_s, "y": y_s}).groupby("x", as_index=False)["y"].max().sort_values("x")
    ux, uy = df_xy["x"].to_numpy(float), df_xy["y"].to_numpy(float)
    out = {}
    for t in targets:
        if t < ux[0] - 1e-9 or t > ux[-1] + 1e-9:
            out[t] = np.nan
        else:
            out[t] = float(np.interp(t, ux, uy))
    return out


def main() -> None:
    t0 = time.time()
    print("[v36] Loading panel_joined.parquet & feeder_metadata_v1_1.csv ...")
    meta_v11 = pd.read_csv(R3_DIR / "feeder_metadata_v1_1.csv")
    meta_v11["date"] = pd.to_datetime(meta_v11["date"], utc=True).astype("datetime64[ns, UTC]")
    meta_v11["feeder"] = meta_v11["feeder"].astype("int32")

    Y1_START_UTC = pd.Timestamp("2023-04-01 00:00:00", tz="UTC")
    T0_UTC = pd.Timestamp("2024-03-31 23:59:59", tz="UTC")
    Y2_START_UTC = pd.Timestamp("2024-04-01 00:00:00", tz="UTC")

    meta_start = meta_v11.sort_values(["feeder", "date"]).groupby("feeder", as_index=False).first()
    meta_asof_t0 = meta_v11[meta_v11["date"] <= T0_UTC].sort_values(["feeder", "date"]).groupby("feeder", as_index=False).last()
    zero_hu_t0 = set(meta_asof_t0.loc[meta_asof_t0["housing_units_count"] == 0, "feeder"].astype(int))
    feeder_sub_map = meta_start[["feeder", "substation"]].rename(columns={"substation": "substation_id"})

    m0_res = meta_start[~meta_start["feeder"].isin(zero_hu_t0)].copy()
    m0_res["pv_per_hu_start"] = m0_res["PV_systems_kW"] / m0_res["housing_units_count"].clip(lower=1.0)
    pv50_0, pv75_0 = float(m0_res["pv_per_hu_start"].quantile(0.50)), float(m0_res["pv_per_hu_start"].quantile(0.75))
    hi_pv_base49 = sorted(list(m0_res.loc[m0_res["pv_per_hu_start"] >= pv75_0, "feeder"].astype(int)))
    hi_pv_subs_base = set(m0_res.loc[m0_res["feeder"].isin(hi_pv_base49), "substation"])
    low_pv_lso86 = sorted(list(m0_res.loc[(m0_res["pv_per_hu_start"] <= pv50_0) & (~m0_res["substation"].isin(hi_pv_subs_base)), "feeder"].astype(int)))

    avail = set(pq.read_schema(BASE / "panel_joined.parquet").names)
    use_cols = [c for c in list(dict.fromkeys(EXTRA_COLS + CAL_WEATHER + DER_STATIC + PHYS_INTER)) if c in avail]
    panel = pd.read_parquet(BASE / "panel_joined.parquet", columns=use_cols)
    panel["hour_utc"] = pd.to_datetime(panel["hour_utc"], utc=True).astype("datetime64[ns, UTC]")
    panel["feeder"] = panel["feeder"].astype("int32")
    for c in panel.columns:
        if panel[c].dtype == "float64":
            panel[c] = panel[c].astype("float32")
    panel = panel.merge(feeder_sub_map, on="feeder", how="left")

    EXTRA_DSO_COLS = [c for c in ["hot_water_tanks_kW", "flow-type_heaters_kW", "public_lighting_kW", "other_consumers_kW"] if c in meta_v11.columns]
    NEW_META = [c for c in EXTRA_DSO_COLS if c not in panel.columns]
    if NEW_META:
        m_add = meta_v11[["feeder", "date"] + NEW_META].sort_values("date").copy()
        panel = pd.merge_asof(panel.sort_values("hour_utc"), m_add, left_on="hour_utc", right_on="date", by="feeder", direction="backward").drop(columns=["date"])
        for c in NEW_META:
            panel[c] = panel[c].fillna(0.0).astype("float32")

    panel["p_min_per_hu"] = (panel["p_min_kw"] / panel["housing_safe"]).astype("float32")
    panel["bat_x_irr"] = (panel["batteries_kW"] * panel["irr_wm2"] / 1000.0).astype("float32")
    panel["day_id"] = (panel["hour_utc"].astype("int64") // (86400 * 10**9)).astype("int32")
    panel["hr_epoch"] = (panel["hour_utc"].astype("int64") // (3600 * 10**9)).astype("int32")

    NON_INTER_24F = CAL_WEATHER + DER_STATIC + EXTRA_DSO_COLS
    EQUAL_30F = CAL_WEATHER + DER_STATIC + PHYS_INTER + EXTRA_DSO_COLS
    PLAIN_3F_PLUS_INTER = S1_PLAIN_LR + ["pv_x_irr"]
    ADD_24F_PLUS_INTER = NON_INTER_24F + ["pv_x_irr"]
    assert len(NON_INTER_24F) == 24 and len(EQUAL_30F) == 30
    assert len(PLAIN_3F_PLUS_INTER) == 4 and len(ADD_24F_PLUS_INTER) == 25

    df_res194 = panel[~panel["feeder"].isin(zero_hu_t0)].reset_index(drop=True)

    reg_t0 = meta_asof_t0[~meta_asof_t0["feeder"].isin(zero_hu_t0)].copy()
    reg_t0["substation_id"] = reg_t0["substation"]
    reg_t0["housing_safe"] = reg_t0["housing_units_count"].clip(lower=1.0).astype("float32")
    for c in DER_STATIC + EXTRA_DSO_COLS:
        reg_t0[c] = reg_t0[c].fillna(0.0).astype("float32")
    reg_t0 = reg_t0[["feeder", "substation_id", "housing_safe"] + DER_STATIC + EXTRA_DSO_COLS].sort_values("feeder").reset_index(drop=True)

    # =========================================================================
    # Build Dual-LSO High-PV 49 Evaluation Frame (exact parity with v34)
    # =========================================================================
    df_y1_tr = df_res194[(df_res194["year_idx"] == 0) & (df_res194["feeder"].isin(low_pv_lso86))].copy().reset_index(drop=True)
    weather_cal_y1 = df_y1_tr.groupby("hour_utc", as_index=False)[["month"] + CAL_WEATHER].mean().sort_values("hour_utc").reset_index(drop=True)
    for c in CAL_WEATHER:
        weather_cal_y1[c] = weather_cal_y1[c].astype("float32")

    sub_r = reg_t0[reg_t0["feeder"].isin(hi_pv_base49)].copy()
    sub_r["_k"] = 1
    wc = weather_cal_y1.copy()
    wc["_k"] = 1
    grid_49_y1 = v34.recompute_interactions(sub_r.merge(wc, on="_k").drop(columns=["_k"]))

    df_y2_49 = df_res194[(df_res194["year_idx"] == 1) & (df_res194["feeder"].isin(hi_pv_base49))][
        ["feeder", "substation_id", "hour_utc", "day_id", "hr_epoch", "month", "p_mean_kw", "p_min_kw", "p_min_per_hu"] + CAL_WEATHER
    ].copy()
    df_y2_49 = v34.recompute_interactions(df_y2_49.merge(reg_t0.drop(columns=["substation_id"]), on="feeder", how="left"))
    df_y2_49["cal_week"] = ((df_y2_49["hour_utc"] - Y2_START_UTC).dt.total_seconds() // (7 * 86400)).astype("int32")
    df_y2_49["post_warmup"] = df_y2_49["cal_week"] >= 2
    df_y2_49["true_rev_hr"] = (df_y2_49["p_min_per_hu"] <= -1.0).astype("int8")
    df_y2_49 = df_y2_49.sort_values(["feeder", "hr_epoch"]).reset_index(drop=True)
    pw_m = df_y2_49["post_warmup"].values
    df_pw = df_y2_49[pw_m].copy().reset_index(drop=True)

    fdr_pos_full_map = df_y2_49.groupby("feeder")["true_rev_hr"].sum().to_dict()
    total_pos_full = int(df_y2_49["true_rev_hr"].sum())
    total_pos_pw = int(df_pw["true_rev_hr"].sum())
    fdr_p99_exp = df_y2_49.groupby("feeder")["p_min_kw"].apply(lambda s: float(np.quantile(-s.to_numpy(np.float64), 0.99)))

    uniq_s = np.unique(df_y1_tr["substation_id"].values)
    cal_s = set(np.random.default_rng(SEED).choice(uniq_s, size=max(1, int(0.2 * len(uniq_s))), replace=False))
    cal_m = df_y1_tr["substation_id"].isin(cal_s).values
    df_fit_y1, df_cal_y1 = df_y1_tr[~cal_m], df_y1_tr[cal_m]
    neg_cal_y1 = df_cal_y1["p_min_per_hu"].to_numpy() > -1.0

    # =========================================================================
    # EXP A: Single-Term Bilinear Interaction Isolation (`+ pv_x_irr`)
    # =========================================================================
    print(f"[v36] Exp A: Single-term pv_x_irr ablation on Dual-LSO High-PV 49 & Res194 5-fold ({time.time()-t0:.1f}s) ...")
    y_tr_lo = df_y1_tr["p_min_kw"].to_numpy(np.float64)
    y_fit_lo = df_fit_y1["p_min_kw"].to_numpy(np.float64)

    lin_specs = [
        ("Plain_LR_3F", S1_PLAIN_LR),
        ("Plain_LR_3F_plus_PVxGHI", PLAIN_3F_PLUS_INTER),
        ("Additive_LR_24F", NON_INTER_24F),
        ("Additive_LR_24F_plus_PVxGHI", ADD_24F_PLUS_INTER),
        ("S0_PV_HU_2F", S1_PV_HU),
    ]

    # Fit canonical PV_Add_30F, Full_Env_30F, S0_PV_HU for Stage-2 & parity
    m_s0 = v34.fit_model("S0_PV_HU", df_y1_tr, EQUAL_30F, NON_INTER_24F, "p_min_kw", seed=SEED)
    m_dir = v34.fit_model("Direct_30F", df_y1_tr, EQUAL_30F, NON_INTER_24F, "p_min_kw", seed=SEED)
    m_pva = v34.fit_model("PV_Add_30F", df_y1_tr, EQUAL_30F, NON_INTER_24F, "p_min_kw", seed=SEED)
    m_fe = v34.fit_model("Full_Env_30F", df_y1_tr, EQUAL_30F, NON_INTER_24F, "p_min_kw", seed=SEED)

    # Calibration thresholds for S0, PV_Add, Full_Env
    cal_models = {}
    SCORES_Y2 = {}
    THR_INIT = {}
    SCORE_MAP = {}
    for nm, mdl in [("S0_PV_HU", m_s0), ("PV_Add_30F", m_pva), ("Full_Env_30F", m_fe)]:
        pr_y2 = v34.predict_model(mdl, df_y2_49)
        SCORES_Y2[nm] = -pr_y2 / df_y2_49["housing_safe"].to_numpy(np.float64)
        mc = v34.fit_model(nm, df_fit_y1, EQUAL_30F, NON_INTER_24F, "p_min_kw", seed=SEED)
        cal_models[nm] = mc
        sc_cal = -v34.predict_model(mc, df_cal_y1) / df_cal_y1["housing_safe"].to_numpy(np.float64)
        THR_INIT[nm] = float(np.quantile(sc_cal[neg_cal_y1], 0.99))
        pr_g = v34.predict_model(mdl, grid_49_y1)
        eh = -pr_g / grid_49_y1["housing_safe"].to_numpy(np.float64)
        SCORE_MAP[nm] = pd.DataFrame({"feeder": grid_49_y1["feeder"].values, "rf": (eh >= 0.5).astype(int)}).groupby("feeder")["rf"].sum().astype(float)

    # Fixed PV_Add_30F conservative alerts for Stage-1 comparison
    al_pva_con = v34.simulate_weekly_clock(df_y2_49, SCORES_Y2["PV_Add_30F"], THR_INIT["PV_Add_30F"], alpha_nom=0.005, use_aci=True, finite_ceil=True)
    fmet_pva_con = v34.compute_feeder_metrics_rich(df_pw, al_pva_con[pw_m], hi_pv_base49)
    sl_s0_top20 = v34.lock_topK(SCORE_MAP["S0_PV_HU"], 20)
    sl_pva_top20 = v34.lock_topK(SCORE_MAP["PV_Add_30F"], 20)
    sl_fe_top20 = v34.lock_topK(SCORE_MAP["Full_Env_30F"], 20)

    expA_rows = []
    expA_reg_inv_rows = []
    for lbl, cols in lin_specs:
        est = Ridge(alpha=10.0, random_state=SEED).fit(df_y1_tr[cols].to_numpy(np.float64), y_tr_lo)
        pr_ev = est.predict(df_y2_49[cols].to_numpy(np.float64))
        met = eval_regression_metrics(df_y2_49, pr_ev)

        # Stage-1 placement + Stage-2 own scorer
        pr_g = est.predict(grid_49_y1[cols].to_numpy(np.float64))
        eh = -pr_g / grid_49_y1["housing_safe"].to_numpy(np.float64)
        s1_sc = pd.DataFrame({"feeder": grid_49_y1["feeder"].values, "rf": (eh >= 0.5).astype(int)}).groupby("feeder")["rf"].sum().astype(float)
        sl_v = v34.lock_topK(s1_sc, 20)

        # Fixed PV+HU 30F Stage-2 scorer
        r_fix = v34.summarize_roster_rich(fmet_pva_con, sl_v, total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49)

        # Own linear Stage-2 scorer
        est_cal = Ridge(alpha=10.0, random_state=SEED).fit(df_fit_y1[cols].to_numpy(np.float64), y_fit_lo)
        sc_cal = -est_cal.predict(df_cal_y1[cols].to_numpy(np.float64)) / df_cal_y1["housing_safe"].to_numpy(np.float64)
        thr_v = float(np.quantile(sc_cal[neg_cal_y1], 0.99))
        sc_y2 = -pr_ev / df_y2_49["housing_safe"].to_numpy(np.float64)
        al_own = v34.simulate_weekly_clock(df_y2_49, sc_y2, thr_v, alpha_nom=0.005, use_aci=True, finite_ceil=True)
        fmet_own = v34.compute_feeder_metrics_rich(df_pw, al_own[pw_m], hi_pv_base49)
        r_own = v34.summarize_roster_rich(fmet_own, sl_v, total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49)

        # Extract beta_pv_x_irr if present
        beta_pvxirr = float(est.coef_[cols.index("pv_x_irr")]) if "pv_x_irr" in cols else np.nan
        expA_rows.append({
            "split": "Dual_LSO_HighPV49",
            "model": lbl,
            "n_features": len(cols),
            "dual_lso_pmin_rmse_kw": met["dual_lso_pmin_rmse_kw"],
            "feeder_avg_rmse_kw": met["feeder_avg_rmse_kw"],
            "peak_p95_rmse_kw": met["peak_p95_rmse_kw"],
            "beta_pv_x_irr": beta_pvxirr,
            "s1_full_cap_pct": r_fix["s1_cap_full_pct"],
            "worst_unmon_p99_kw": r_fix["worst_unmon_p99_kw"],
            "fixed_pva_cap_pct": r_fix["e2e_cap_pct"],
            "own_scorer_cap_pct": r_own["e2e_cap_pct"],
            "own_scorer_fa_days": r_own["tot_fa_days"],
        })

        # Regularization / scaling invariance audit
        Xtr = df_y1_tr[cols].to_numpy(np.float64)
        Xev = df_y2_49[cols].to_numpy(np.float64)
        for reg_tag, r_est in [
            ("Unscaled_Ridge_alpha10", Ridge(alpha=10.0, random_state=SEED)),
            ("Exact_OLS_alpha0", LinearRegression()),
            ("StandardScaler_Ridge_alpha10", make_pipeline(StandardScaler(), Ridge(alpha=10.0, random_state=SEED))),
        ]:
            r_est.fit(Xtr, y_tr_lo)
            pr_r = r_est.predict(Xev)
            mr = eval_regression_metrics(df_y2_49, pr_r)
            expA_reg_inv_rows.append({
                "model": lbl,
                "estimator": reg_tag,
                "dual_lso_pmin_rmse_kw": mr["dual_lso_pmin_rmse_kw"],
                "peak_p95_rmse_kw": mr["peak_p95_rmse_kw"],
            })

    # Verify exact parity with v34 Dual-LSO RMSE
    v34_rmse = pd.read_csv(V34_DIR / "v34_dual_lso_30f_rmse.csv").set_index("model")
    for k_new, k_old in [("Plain_LR_3F", "Plain_LR"), ("Additive_LR_24F", "Additive_LR_24F"), ("S0_PV_HU_2F", "S0_PV_HU")]:
        r_new = [r for r in expA_rows if r["model"] == k_new][0]["dual_lso_pmin_rmse_kw"]
        r_old = float(v34_rmse.loc[k_old, "dual_lso_pmin_rmse_kw"])
        assert abs(r_new - r_old) < 1e-9, f"Parity failure for {k_new}: {r_new} vs {r_old}"

    # Add Direct_30F and PV_Add_30F reference rows
    for nm, mdl in [("Direct_30F", m_dir), ("PV_Add_30F", m_pva), ("Full_Env_30F", m_fe)]:
        pr_ev = v34.predict_model(mdl, df_y2_49)
        met = eval_regression_metrics(df_y2_49, pr_ev)
        r_old = float(v34_rmse.loc[nm, "dual_lso_pmin_rmse_kw"])
        assert abs(met["dual_lso_pmin_rmse_kw"] - r_old) < 1e-9, f"Parity failure for {nm}"
        expA_rows.append({
            "split": "Dual_LSO_HighPV49",
            "model": nm,
            "n_features": 30,
            "dual_lso_pmin_rmse_kw": met["dual_lso_pmin_rmse_kw"],
            "feeder_avg_rmse_kw": met["feeder_avg_rmse_kw"],
            "peak_p95_rmse_kw": met["peak_p95_rmse_kw"],
            "beta_pv_x_irr": np.nan,
            "s1_full_cap_pct": np.nan,
            "worst_unmon_p99_kw": np.nan,
            "fixed_pva_cap_pct": np.nan,
            "own_scorer_cap_pct": np.nan,
            "own_scorer_fa_days": np.nan,
        })

    # Also run Exp A on Co-Primary Res194 5-fold LSO (Y1 -> Y2)
    print(f"[v36] Exp A (part 2): Res194 5-fold LSO single-term pv_x_irr ablation ({time.time()-t0:.1f}s) ...")
    gkf = GroupKFold(n_splits=5)
    df_y1_194 = df_res194[df_res194["year_idx"] == 0].copy().reset_index(drop=True)
    df_y2_194 = df_res194[df_res194["year_idx"] == 1][
        ["feeder", "substation_id", "hour_utc", "p_min_kw"] + CAL_WEATHER
    ].copy()
    df_y2_194 = v34.recompute_interactions(df_y2_194.merge(reg_t0.drop(columns=["substation_id"]), on="feeder", how="left"))
    df_y2_194 = df_y2_194.sort_values(["feeder", "hour_utc"]).reset_index(drop=True)

    oof_preds_194 = {lbl: np.empty(len(df_y2_194), dtype=np.float64) for lbl, _ in lin_specs}
    for tr_idx, va_idx in gkf.split(reg_t0, groups=reg_t0["substation_id"]):
        tr_f = set(reg_t0.iloc[tr_idx]["feeder"].astype(int))
        va_f = set(reg_t0.iloc[va_idx]["feeder"].astype(int))
        d_tr = df_y1_194[df_y1_194["feeder"].isin(tr_f)]
        va_m2 = df_y2_194["feeder"].isin(va_f).values
        d_va = df_y2_194.loc[va_m2]
        y_tr_f = d_tr["p_min_kw"].to_numpy(np.float64)
        for lbl, cols in lin_specs:
            est = Ridge(alpha=10.0, random_state=SEED).fit(d_tr[cols].to_numpy(np.float64), y_tr_f)
            oof_preds_194[lbl][va_m2] = est.predict(d_va[cols].to_numpy(np.float64))

    for lbl, cols in lin_specs:
        met194 = eval_regression_metrics(df_y2_194, oof_preds_194[lbl])
        expA_rows.append({
            "split": "Res194_5Fold_LSO",
            "model": lbl,
            "n_features": len(cols),
            "dual_lso_pmin_rmse_kw": met194["dual_lso_pmin_rmse_kw"],
            "feeder_avg_rmse_kw": met194["feeder_avg_rmse_kw"],
            "peak_p95_rmse_kw": met194["peak_p95_rmse_kw"],
            "beta_pv_x_irr": np.nan,
            "s1_full_cap_pct": np.nan,
            "worst_unmon_p99_kw": np.nan,
            "fixed_pva_cap_pct": np.nan,
            "own_scorer_cap_pct": np.nan,
            "own_scorer_fa_days": np.nan,
        })

    df_expA = pd.DataFrame(expA_rows)
    df_expA.to_csv(OUT_DIR / "v36_expA_bilinear_interaction_ablation.csv", index=False)
    pd.DataFrame(expA_reg_inv_rows).to_csv(OUT_DIR / "v36_expA_regularization_invariance.csv", index=False)
    print("\n=== EXP A RESULTS (Dual-LSO High-PV 49 & Res194 5-Fold) ===")
    print(df_expA[["split", "model", "n_features", "dual_lso_pmin_rmse_kw", "feeder_avg_rmse_kw", "peak_p95_rmse_kw", "fixed_pva_cap_pct", "own_scorer_cap_pct", "worst_unmon_p99_kw"]].to_string(index=False))

    # =========================================================================
    # EXP B: Fair Matched-FPR & Matched-FA-Days Comparison (ACI vs RollingQuantile)
    # =========================================================================
    print(f"\n[v36] Exp B: Dense alpha_nom grid ACI vs RollingQuantile (Y2 High-PV 49 + Swapped Y1) ({time.time()-t0:.1f}s) ...")

    # Build Swapped-Year (Y2 Low-PV -> Y1 High-PV) frame with exact parity to script 18
    reg_y1_swap = meta_start[~meta_start["feeder"].isin(zero_hu_t0)].copy()
    reg_y1_swap["substation_id"] = reg_y1_swap["substation"]
    reg_y1_swap["housing_safe"] = reg_y1_swap["housing_units_count"].clip(lower=1.0).astype("float32")
    for c in DER_STATIC + EXTRA_DSO_COLS:
        reg_y1_swap[c] = reg_y1_swap[c].fillna(0.0).astype("float32")
    reg_y1_swap = reg_y1_swap[["feeder", "substation_id", "housing_safe"] + DER_STATIC + EXTRA_DSO_COLS].sort_values("feeder").reset_index(drop=True)

    df_y2_tr_sw = df_res194[(df_res194["year_idx"] == 1) & (df_res194["feeder"].isin(low_pv_lso86))].copy().reset_index(drop=True)
    df_y1_49_sw = df_res194[(df_res194["year_idx"] == 0) & (df_res194["feeder"].isin(hi_pv_base49))][
        ["feeder", "substation_id", "hour_utc", "day_id", "hr_epoch", "month", "p_mean_kw", "p_min_kw", "p_min_per_hu"] + CAL_WEATHER
    ].copy()
    df_y1_49_sw = v34.recompute_interactions(df_y1_49_sw.merge(reg_y1_swap.drop(columns=["substation_id"]), on="feeder", how="left"))
    df_y1_49_sw["cal_week"] = ((df_y1_49_sw["hour_utc"] - Y1_START_UTC).dt.total_seconds() // (7 * 86400)).astype("int32")
    df_y1_49_sw["post_warmup"] = df_y1_49_sw["cal_week"] >= 2
    df_y1_49_sw["true_rev_hr"] = (df_y1_49_sw["p_min_per_hu"] <= -1.0).astype("int8")
    df_y1_49_sw = df_y1_49_sw.sort_values(["feeder", "hr_epoch"]).reset_index(drop=True)
    pw_m_sw = df_y1_49_sw["post_warmup"].values
    df_pw_sw = df_y1_49_sw[pw_m_sw].copy().reset_index(drop=True)

    wcal_y2_sw = df_y2_tr_sw.groupby("hour_utc", as_index=False)[["month"] + CAL_WEATHER].mean().sort_values("hour_utc").reset_index(drop=True)
    for c in CAL_WEATHER:
        wcal_y2_sw[c] = wcal_y2_sw[c].astype("float32")
    sub_sw = reg_y1_swap[reg_y1_swap["feeder"].isin(hi_pv_base49)].copy()
    sub_sw["_k"] = 1
    wcal_y2_sw["_k"] = 1
    grid_49_y2_sw = v34.recompute_interactions(sub_sw.merge(wcal_y2_sw, on="_k").drop(columns=["_k"]))

    uniq_s_sw = np.unique(df_y2_tr_sw["substation_id"].values)
    cal_s_sw = set(np.random.default_rng(SEED).choice(uniq_s_sw, size=max(1, int(0.2 * len(uniq_s_sw))), replace=False))
    cal_m_sw = df_y2_tr_sw["substation_id"].isin(cal_s_sw).values
    df_fit_y2_sw, df_cal_y2_sw = df_y2_tr_sw[~cal_m_sw], df_y2_tr_sw[cal_m_sw]
    neg_cal_y2_sw = df_cal_y2_sw["p_min_per_hu"].to_numpy() > -1.0

    SCORES_SW, THR_SW = {}, {}
    sl_s0_sw = None
    for nm in ["S0_PV_HU", "PV_Add_30F", "Full_Env_30F"]:
        m_sw = v34.fit_model(nm, df_y2_tr_sw, EQUAL_30F, NON_INTER_24F, "p_min_kw", seed=SEED)
        SCORES_SW[nm] = -v34.predict_model(m_sw, df_y1_49_sw) / df_y1_49_sw["housing_safe"].to_numpy(np.float64)
        mc_sw = v34.fit_model(nm, df_fit_y2_sw, EQUAL_30F, NON_INTER_24F, "p_min_kw", seed=SEED)
        sc_cal_sw = -v34.predict_model(mc_sw, df_cal_y2_sw) / df_cal_y2_sw["housing_safe"].to_numpy(np.float64)
        THR_SW[nm] = float(np.quantile(sc_cal_sw[neg_cal_y2_sw], 0.99))
        if nm == "S0_PV_HU":
            eh_sw = -v34.predict_model(m_sw, grid_49_y2_sw) / grid_49_y2_sw["housing_safe"].to_numpy(np.float64)
            s_sw = pd.DataFrame({"feeder": grid_49_y2_sw["feeder"].values, "rf": (eh_sw >= 0.5).astype(int)}).groupby("feeder")["rf"].sum().astype(float)
            sl_s0_sw = v34.lock_topK(s_sw, 20)

    fdr_pos_full_sw = df_y1_49_sw.groupby("feeder")["true_rev_hr"].sum().to_dict()
    total_pos_full_sw = int(df_y1_49_sw["true_rev_hr"].sum())
    total_pos_pw_sw = int(df_pw_sw["true_rev_hr"].sum())
    fdr_p99_sw = df_y1_49_sw.groupby("feeder")["p_min_kw"].apply(lambda s: float(np.quantile(-s.to_numpy(np.float64), 0.99)))

    ALPHA_GRID = [
        0.001, 0.002, 0.0025, 0.003, 0.0035, 0.004, 0.0045, 0.005,
        0.006, 0.007, 0.008, 0.009, 0.010, 0.012, 0.015, 0.018, 0.020, 0.025,
    ]
    CAL_SPECS = [
        ("WeeklyBatch_ACI_Ceil", True, True),
        ("WeeklyBatch_ACI_Emp", True, False),
        ("RollingQuantile_NoACI_Ceil", False, True),
        ("RollingQuantile_NoACI_Emp", False, False),
    ]

    grid_rows = []
    for cohort_lbl, df_ev_c, df_pw_c, pw_m_c, sc_dict, thr_dict, sl_c, tot_pw_c, tot_full_c, fpos_c, fp99_c in [
        ("Y2_HighPV49_FixedS0", df_y2_49, df_pw, pw_m, SCORES_Y2, THR_INIT, sl_s0_top20, total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp),
        ("Y1_Swap_HighPV49_FixedS0", df_y1_49_sw, df_pw_sw, pw_m_sw, SCORES_SW, THR_SW, sl_s0_sw, total_pos_pw_sw, total_pos_full_sw, fdr_pos_full_sw, fdr_p99_sw),
    ]:
        # Restrict strictly to the 20 monitored feeders (exact per-feeder mathematical equivalence, >3x faster)
        m_sl_ev = df_ev_c["feeder"].isin(sl_c).values
        df_ev_sl = df_ev_c.loc[m_sl_ev].reset_index(drop=True)
        pw_sl_m = df_ev_sl["post_warmup"].values
        df_pw_sl = df_ev_sl.loc[pw_sl_m].reset_index(drop=True)
        for scorer in ["S0_PV_HU", "PV_Add_30F", "Full_Env_30F"]:
            sc_sl = sc_dict[scorer][m_sl_ev]
            print(f"  [Exp B] {cohort_lbl} | {scorer} ({time.time()-t0:.1f}s) ...")
            for cal_lbl, use_aci, fin_ceil in CAL_SPECS:
                for a_nom in ALPHA_GRID:
                    al = v34.simulate_weekly_clock(
                        df_ev_sl, sc_sl, thr_dict[scorer],
                        alpha_nom=a_nom, use_aci=use_aci, finite_ceil=fin_ceil,
                    )
                    fm = v34.compute_feeder_metrics_rich(df_pw_sl, al[pw_sl_m], sl_c)
                    sr = v34.summarize_roster_rich(fm, sl_c, tot_pw_c, tot_full_c, fpos_c, fp99_c, hi_pv_base49)
                    assert sr["night_fp_hrs"] == 0, f"Night FP violation: {cohort_lbl} {scorer} {cal_lbl} {a_nom}"
                    # Per-feeder FPR dispersion across the 20 monitored feeders
                    f_fprs = np.array([100.0 * fm[f]["fp"] / max(1, fm[f]["neg"]) for f in sl_c], dtype=float)
                    f_fas = np.array([fm[f]["fa_rate"] for f in sl_c], dtype=float)
                    grid_rows.append({
                        "cohort": cohort_lbl,
                        "scorer": scorer,
                        "calibrator": cal_lbl,
                        "use_aci": int(use_aci),
                        "finite_ceil": int(fin_ceil),
                        "alpha_nom": a_nom,
                        "obs_fpr_pct": sr["obs_fpr_pct"],
                        "daylight_fpr_pct": sr["daylight_fpr_pct"],
                        "night_fp_hrs": sr["night_fp_hrs"],
                        "e2e_cap_pct": sr["e2e_cap_pct"],
                        "dep_rec_pct": sr["dep_rec_pct"],
                        "tot_fa_days": sr["tot_fa_days"],
                        "fa_mean_daywt": sr["fa_mean_daywt"],
                        "fa_p90": sr["fa_p90"],
                        "feeder_fpr_sd_pct": float(np.std(f_fprs, ddof=1)),
                        "feeder_fpr_p90_pct": float(np.percentile(f_fprs, 90)),
                        "feeder_fpr_max_pct": float(np.max(f_fprs)),
                        "feeder_fa_max": float(np.max(f_fas)),
                    })

    df_grid = pd.DataFrame(grid_rows)
    df_grid.to_csv(OUT_DIR / "v36_expB_aci_vs_rq_dense_frontier.csv", index=False)

    # Matched-FPR and Matched-FA-Days interpolation summary
    FPR_TARGETS = [0.60, 0.80, 1.00, 1.50, 2.00]
    FA_TARGETS = [150.0, 200.0, 250.0, 300.0, 350.0]
    matched_rows = []
    for cohort_lbl in ["Y2_HighPV49_FixedS0", "Y1_Swap_HighPV49_FixedS0"]:
        for scorer in ["S0_PV_HU", "PV_Add_30F", "Full_Env_30F"]:
            sub = df_grid[(df_grid["cohort"] == cohort_lbl) & (df_grid["scorer"] == scorer)]
            for match_axis, col_x, targets in [
                ("Matched_24h_FPR_pct", "obs_fpr_pct", FPR_TARGETS),
                ("Matched_Tot_FA_Days", "tot_fa_days", FA_TARGETS),
            ]:
                for q_mode, aci_lbl, rq_lbl in [
                    ("Ceil", "WeeklyBatch_ACI_Ceil", "RollingQuantile_NoACI_Ceil"),
                    ("Emp", "WeeklyBatch_ACI_Emp", "RollingQuantile_NoACI_Emp"),
                ]:
                    s_aci = sub[sub["calibrator"] == aci_lbl]
                    s_rq = sub[sub["calibrator"] == rq_lbl]
                    cap_aci = interp_frontier(s_aci[col_x].to_numpy(float), s_aci["e2e_cap_pct"].to_numpy(float), targets)
                    cap_rq = interp_frontier(s_rq[col_x].to_numpy(float), s_rq["e2e_cap_pct"].to_numpy(float), targets)
                    fa_aci = interp_frontier(s_aci[col_x].to_numpy(float), s_aci["tot_fa_days"].to_numpy(float), targets)
                    fa_rq = interp_frontier(s_rq[col_x].to_numpy(float), s_rq["tot_fa_days"].to_numpy(float), targets)
                    fmax_aci = interp_frontier(s_aci[col_x].to_numpy(float), s_aci["feeder_fpr_max_pct"].to_numpy(float), targets)
                    fmax_rq = interp_frontier(s_rq[col_x].to_numpy(float), s_rq["feeder_fpr_max_pct"].to_numpy(float), targets)
                    fsd_aci = interp_frontier(s_aci[col_x].to_numpy(float), s_aci["feeder_fpr_sd_pct"].to_numpy(float), targets)
                    fsd_rq = interp_frontier(s_rq[col_x].to_numpy(float), s_rq["feeder_fpr_sd_pct"].to_numpy(float), targets)
                    for t in targets:
                        matched_rows.append({
                            "cohort": cohort_lbl,
                            "scorer": scorer,
                            "match_axis": match_axis,
                            "target_val": t,
                            "quantile_rule": q_mode,
                            "aci_cap_pct": cap_aci[t],
                            "rq_cap_pct": cap_rq[t],
                            "delta_cap_aci_minus_rq_pp": cap_aci[t] - cap_rq[t] if np.isfinite(cap_aci[t]) and np.isfinite(cap_rq[t]) else np.nan,
                            "aci_tot_fa_days": fa_aci[t],
                            "rq_tot_fa_days": fa_rq[t],
                            "aci_feeder_fpr_sd_pct": fsd_aci[t],
                            "rq_feeder_fpr_sd_pct": fsd_rq[t],
                            "aci_feeder_fpr_max_pct": fmax_aci[t],
                            "rq_feeder_fpr_max_pct": fmax_rq[t],
                        })

    df_matched = pd.DataFrame(matched_rows)
    df_matched.to_csv(OUT_DIR / "v36_expB_aci_vs_rq_matched_summary.csv", index=False)

    print("\n=== EXP B MATCHED SUMMARY (Y2 High-PV 49, Emp & Ceil) ===")
    m_y2 = df_matched[(df_matched["cohort"] == "Y2_HighPV49_FixedS0") & (df_matched["target_val"].isin([0.60, 1.00, 1.50, 200.0, 250.0, 300.0]))]
    print(m_y2[["scorer", "match_axis", "target_val", "quantile_rule", "aci_cap_pct", "rq_cap_pct", "delta_cap_aci_minus_rq_pp", "aci_feeder_fpr_sd_pct", "rq_feeder_fpr_sd_pct", "aci_feeder_fpr_max_pct", "rq_feeder_fpr_max_pct"]].to_string(index=False))

    print("\n=== EXP B MATCHED SUMMARY (Y1 Swapped, Emp & Ceil) ===")
    m_y1 = df_matched[(df_matched["cohort"] == "Y1_Swap_HighPV49_FixedS0") & (df_matched["target_val"].isin([0.60, 1.00, 1.50, 200.0, 250.0, 300.0]))]
    print(m_y1[["scorer", "match_axis", "target_val", "quantile_rule", "aci_cap_pct", "rq_cap_pct", "delta_cap_aci_minus_rq_pp", "aci_feeder_fpr_sd_pct", "rq_feeder_fpr_sd_pct", "aci_feeder_fpr_max_pct", "rq_feeder_fpr_max_pct"]].to_string(index=False))

    # Write MD5 manifest for results_v36/
    man_rows = []
    for fp in sorted(OUT_DIR.glob("*.csv")):
        if fp.name == "v36_manifest_md5.csv":
            continue
        man_rows.append({"filename": fp.name, "bytes": fp.stat().st_size, "md5": md5_file(fp)})
    pd.DataFrame(man_rows).to_csv(OUT_DIR / "v36_manifest_md5.csv", index=False)
    print(f"\n[v36] Done in {time.time()-t0:.1f}s. Exported {len(man_rows)} CSVs + manifest to {OUT_DIR}")


if __name__ == "__main__":
    main()
