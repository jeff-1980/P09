#!/usr/bin/env python3
"""
P09 Round-14 (v24) — Primary 30F Same-Scorer Cross-Budget Decision Boundary,
Post-Metering Persistence Baselines, and Valid-Day Coverage Sensitivity.

Addresses:
  - R1-M1: Fixed-scorer comparison across all deployment rosters (decoupling
           placement from scoring) with both event capture and worst unmonitored P99.
  - R1-M2: Multi-budget (K in {8, 12, 16, 20, 24, 28}) pre-locked capacity-reserve
           hybrid sweep under unified 30F endpoints (High-PV 49 & Moderate-PV 48).
  - R2-M2: Post-metering persistence baselines on the exact same roster & Monday
           weekly-batch clock + valid-day coverage threshold sensitivity + full
           reporting of tail (P90) AND total alert feeder-day volume at each point.

Outputs (written to results_r14/):
  1. r14_30f_cross_budget_same_scorer.csv
  2. r14_30f_same_scorer_bootstrap_cis.csv
  3. r14_30f_modpv48_cross_budget.csv
  4. r14_30f_persistence_baselines.csv
  5. r14_30f_valid_day_sensitivity.csv
"""
import argparse
import math
import os
import platform
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import scipy
import sklearn
from sklearn.linear_model import Ridge

warnings.filterwarnings("ignore")

SEED = 42
N_EST_REG = 200
B_BOOT = 2000

CAL_WEATHER = [
    "hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos",
    "is_weekend", "temp_c", "irr_wm2", "hdd", "cdd",
]
DER_STATIC = [
    "housing_units_count", "industry_and_commerce_count", "PV_systems_kW",
    "heat_pumps_kW", "storage_heaters_kW", "electric_heaters_kW",
    "EV_chargers_kW", "batteries_kW", "chp_kW",
]
PHYS_INTER = [
    "pv_x_irr", "hp_x_hdd", "sh_x_hdd", "therm_x_hdd", "pv_per_hu", "hp_per_hu",
]
EXTRA_COLS = [
    "feeder", "hour_utc", "month", "year_idx", "n_min", "rev_frac",
    "p_mean_kw", "p_min_kw", "p_abs_max_kw", "housing_safe",
]
S1_PV_HU = ["pv_x_irr", "housing_units_count"]
S1_FULL = ["pv_x_irr", "hp_x_hdd", "sh_x_hdd", "housing_units_count"]


def make_lgb_reg():
    return lgb.LGBMRegressor(
        n_estimators=N_EST_REG,
        learning_rate=0.06,
        num_leaves=31,
        subsample_for_bin=100000,
        random_state=SEED,
        n_jobs=4,
        verbose=-1,
    )


def fit_model(arm_type, df_tr, equal_30f, tgt_col="p_min_kw"):
    y_tr = df_tr[tgt_col].to_numpy(np.float64)
    if arm_type == "S0_PV_HU":
        return ("env", Ridge(alpha=10.0, random_state=SEED).fit(df_tr[S1_PV_HU].to_numpy(np.float64), y_tr), S1_PV_HU)
    elif arm_type == "Direct_30F":
        m = make_lgb_reg().fit(df_tr[equal_30f].to_numpy(np.float32), y_tr)
        return ("direct", m, equal_30f)
    elif arm_type == "PV_Add_30F":
        env = Ridge(alpha=10.0, random_state=SEED).fit(df_tr[S1_PV_HU].to_numpy(np.float64), y_tr)
        m = make_lgb_reg().fit(df_tr[equal_30f].to_numpy(np.float32), y_tr - env.predict(df_tr[S1_PV_HU].to_numpy(np.float64)))
        return ("res", env, S1_PV_HU, m, equal_30f)
    elif arm_type == "Full_Env_30F":
        env = Ridge(alpha=10.0, random_state=SEED).fit(df_tr[S1_FULL].to_numpy(np.float64), y_tr)
        m = make_lgb_reg().fit(df_tr[equal_30f].to_numpy(np.float32), y_tr - env.predict(df_tr[S1_FULL].to_numpy(np.float64)))
        return ("res", env, S1_FULL, m, equal_30f)
    raise ValueError(arm_type)


def predict_model(mdl, df_ev):
    if mdl[0] == "env":
        return mdl[1].predict(df_ev[mdl[2]].to_numpy(np.float64))
    if mdl[0] == "direct":
        return mdl[1].predict(df_ev[mdl[2]].to_numpy(np.float32))
    return mdl[1].predict(df_ev[mdl[2]].to_numpy(np.float64)) + mdl[3].predict(df_ev[mdl[4]].to_numpy(np.float32))


def recompute_interactions(df_in):
    df = df_in.copy()
    df["pv_x_irr"] = (df["PV_systems_kW"] * df["irr_wm2"] / 1000.0).astype("float32")
    df["hp_x_hdd"] = (df["heat_pumps_kW"] * df["hdd"]).astype("float32")
    df["sh_x_hdd"] = (df["storage_heaters_kW"] * df["hdd"]).astype("float32")
    df["therm_x_hdd"] = ((df["heat_pumps_kW"] + df["storage_heaters_kW"] + df["electric_heaters_kW"]) * df["hdd"]).astype("float32")
    df["pv_per_hu"] = (df["PV_systems_kW"] / df["housing_safe"]).astype("float32")
    df["hp_per_hu"] = ((df["heat_pumps_kW"] + df["storage_heaters_kW"]) / df["housing_safe"]).astype("float32")
    return df


def lock_topK(score_series, K):
    df_r = pd.DataFrame({"feeder": score_series.index.astype(int), "score": score_series.values})
    return list(df_r.sort_values(["score", "feeder"], ascending=[False, True])["feeder"].iloc[:K])


def lock_hybrid(pv_kw_s, rank_s, K, rho_cap):
    K_cap = int(round(K * rho_cap))
    if K_cap <= 0:
        return lock_topK(rank_s, K)
    if K_cap >= K:
        return lock_topK(pv_kw_s, K)
    top_cap = lock_topK(pv_kw_s, K_cap)
    return top_cap + lock_topK(rank_s.drop(index=top_cap), K - K_cap)


def simulate_weekly_clock(df_eval, scores_arr, thr_init, alpha_nom=0.005, use_aci=True, gamma_wk=0.07, finite_ceil=True, valid_score_mask=None):
    df_s = df_eval[["feeder", "cal_week", "hr_epoch", "true_rev_hr"]].copy()
    df_s["sc"] = scores_arr
    df_s["valid_sc"] = np.ones(len(df_s), dtype=bool) if valid_score_mask is None else np.asarray(valid_score_mask, dtype=bool)
    df_s["orig_idx"] = np.arange(len(df_s))
    df_s = df_s.sort_values(["feeder", "cal_week", "hr_epoch"]).reset_index(drop=True)
    f_v, w_v, yt_v, sc_v, val_v = df_s["feeder"].values, df_s["cal_week"].values, df_s["true_rev_hr"].values, df_s["sc"].values, df_s["valid_sc"].values
    al_s = np.zeros(len(df_s), dtype=bool)
    fw_chg = (np.diff(f_v) != 0) | (np.diff(w_v) != 0)
    w_brk = np.concatenate(([0], np.flatnonzero(fw_chg) + 1, [len(df_s)]))
    w_fid = f_v[w_brk[:-1]]
    f_brk = np.concatenate(([0], np.flatnonzero(np.diff(w_fid) != 0) + 1, [len(w_fid)]))
    for fi in range(len(f_brk) - 1):
        wa, wb = f_brk[fi], f_brk[fi + 1]
        alpha_curr = alpha_nom
        buf = np.empty(336, dtype=np.float32)
        buf_len = 0
        buf_pos = 0
        for wi in range(wa, wb):
            r0, r1 = w_brk[wi], w_brk[wi + 1]
            sc_w, yt_w, val_w = sc_v[r0:r1], yt_v[r0:r1], val_v[r0:r1]
            a_eff = alpha_curr if use_aci else alpha_nom
            if buf_len >= 48:
                q_lvl = min(1.0, max(0.0, (math.ceil((buf_len + 1) * (1.0 - a_eff)) / buf_len) if finite_ceil else (1.0 - a_eff)))
                thr = float(np.quantile(buf[:buf_len], q_lvl))
            else:
                thr = thr_init
            al_w = val_w & (sc_w >= thr)
            al_s[r0:r1] = al_w
            nm = val_w & (yt_w == 0)
            n_neg = int(nm.sum())
            fp_w = int(al_w[nm].sum())
            if use_aci and n_neg > 0:
                alpha_curr = min(0.50, max(0.0005, alpha_curr + gamma_wk * (alpha_nom - fp_w / n_neg)))
            for val in sc_w[nm]:
                buf[buf_pos] = val
                buf_pos = (buf_pos + 1) % 336
                if buf_len < 336:
                    buf_len += 1
    inv = np.empty(len(df_s), dtype=np.int64)
    inv[df_s["orig_idx"].values] = np.arange(len(df_s))
    return al_s[inv]


def compute_feeder_metrics(df_pw, alerts_pw, fids, min_hrs_per_day=1):
    """Return per-feeder dict of tp, pos, fp, neg, fa_days, valid_days, fa_rate_yr."""
    sub = df_pw[df_pw["feeder"].isin(fids)][["feeder", "day_id", "true_rev_hr"]].copy()
    sub["al"] = alerts_pw[df_pw["feeder"].isin(fids).values]
    out = {}
    for fid in fids:
        g = sub[sub["feeder"] == fid]
        pos = int(g["true_rev_hr"].sum())
        neg = int((g["true_rev_hr"] == 0).sum())
        tp = int(((g["true_rev_hr"] == 1) & g["al"]).sum())
        fp = int(((g["true_rev_hr"] == 0) & g["al"]).sum())
        dg = g.groupby("day_id", as_index=False).agg(
            n_hrs=("true_rev_hr", "count"),
            any_pos=("true_rev_hr", "max"),
            any_al=("al", "max"),
        )
        dg = dg[dg["n_hrs"] >= min_hrs_per_day]
        vd = int(len(dg))
        fad = int(((dg["any_pos"] == 0) & dg["any_al"]).sum())
        rate = 365.0 * fad / vd if vd > 0 else np.nan
        out[fid] = dict(tp=tp, pos=pos, fp=fp, neg=neg, fa_days=fad, valid_days=vd, fa_rate=rate)
    return out


def summarize_roster(f_metrics, sl, total_fleet_pos_pw, total_fleet_pos_full, fdr_pos_full_map, fdr_p99_exp, all_fids):
    tp = sum(f_metrics[f]["tp"] for f in sl)
    pos = sum(f_metrics[f]["pos"] for f in sl)
    fp = sum(f_metrics[f]["fp"] for f in sl)
    neg = sum(f_metrics[f]["neg"] for f in sl)
    tot_fad = sum(f_metrics[f]["fa_days"] for f in sl)
    tot_vd = sum(f_metrics[f]["valid_days"] for f in sl)
    rates = np.array([f_metrics[f]["fa_rate"] for f in sl], dtype=float)
    s1_pos_full = sum(fdr_pos_full_map[f] for f in sl)
    unmon = [f for f in all_fids if f not in set(sl)]
    worst_p99 = float(fdr_p99_exp.loc[unmon].max()) if unmon else 0.0
    return dict(
        s1_cap_full_pct=100.0 * s1_pos_full / total_fleet_pos_full if total_fleet_pos_full > 0 else 0.0,
        s1_cap_pw_pct=100.0 * pos / total_fleet_pos_pw if total_fleet_pos_pw > 0 else 0.0,
        obs_fpr_pct=100.0 * fp / neg if neg > 0 else 0.0,
        dep_rec_pct=100.0 * tp / pos if pos > 0 else 0.0,
        e2e_cap_pct=100.0 * tp / total_fleet_pos_pw if total_fleet_pos_pw > 0 else 0.0,
        e2e_hrs=int(tp),
        fa_mean_daywt=365.0 * tot_fad / tot_vd if tot_vd > 0 else np.nan,
        fa_med=float(np.nanmedian(rates)),
        fa_p90=float(np.nanpercentile(rates, 90)),
        tot_fa_hrs=int(fp),
        tot_fa_days=int(tot_fad),
        tot_valid_days=int(tot_vd),
        worst_unmon_p99_kw=worst_p99,
    )


def two_sided_mid_p(arr):
    p_pos = float((np.sum(arr > 0) + 0.5 * np.sum(arr == 0)) / len(arr))
    p_neg = float((np.sum(arr < 0) + 0.5 * np.sum(arr == 0)) / len(arr))
    return min(1.0, 2.0 * min(p_pos, p_neg))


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
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("P09_DATA_DIR", Path(__file__).resolve().parent.parent)))
    args = parser.parse_args()

    BASE = args.data_dir.resolve()
    R3_DIR = BASE / "results_r3"
    OUT_DIR = BASE / "results_r14"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print(f"[R14] Loading panel_joined.parquet and feeder_metadata_v1_1.csv from {BASE} ...")
    meta_v11 = pd.read_csv(R3_DIR / "feeder_metadata_v1_1.csv")
    meta_v11["date"] = pd.to_datetime(meta_v11["date"], utc=True).astype("datetime64[ns, UTC]")
    meta_v11["feeder"] = meta_v11["feeder"].astype("int32")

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

    # Moderate-PV 48 cohort (between Q50 and Q75, feeder-disjoint from High-PV 49)
    mod_pv_48 = sorted(list(m0_res.loc[(m0_res["pv_per_hu_start"] > pv50_0) & (m0_res["pv_per_hu_start"] < pv75_0), "feeder"].astype(int)))
    mod_pv_subs = set(m0_res.loc[m0_res["feeder"].isin(mod_pv_48), "substation"])
    low_pv_mod_tr = sorted(list(m0_res.loc[(m0_res["pv_per_hu_start"] <= pv50_0) & (~m0_res["substation"].isin(mod_pv_subs)), "feeder"].astype(int)))
    print(f"[R14] Cohorts: Low-PV train={len(low_pv_lso86)}, High-PV49={len(hi_pv_base49)}, Mod-PV48={len(mod_pv_48)} (train={len(low_pv_mod_tr)})")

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
    panel["day_id"] = (panel["hour_utc"].astype("int64") // (86400 * 10**9)).astype("int32")
    panel["hr_epoch"] = (panel["hour_utc"].astype("int64") // (3600 * 10**9)).astype("int32")
    df_res194 = panel[~panel["feeder"].isin(zero_hu_t0)].reset_index(drop=True)

    EQUAL_30F = CAL_WEATHER + DER_STATIC + PHYS_INTER + EXTRA_DSO_COLS
    assert len(EQUAL_30F) == 30, f"Expected 30F, got {len(EQUAL_30F)}"

    reg_t0 = meta_asof_t0[~meta_asof_t0["feeder"].isin(zero_hu_t0)].copy()
    reg_t0["substation_id"] = reg_t0["substation"]
    reg_t0["housing_safe"] = reg_t0["housing_units_count"].clip(lower=1.0).astype("float32")
    for c in DER_STATIC + EXTRA_DSO_COLS:
        reg_t0[c] = reg_t0[c].fillna(0.0).astype("float32")
    reg_t0 = reg_t0[["feeder", "substation_id", "housing_safe"] + DER_STATIC + EXTRA_DSO_COLS].sort_values("feeder").reset_index(drop=True)

    # =========================================================================
    # PART 1: High-PV 49 Primary 30F Fitting (exact parity with Round 13)
    # =========================================================================
    df_y1_tr = df_res194[(df_res194["year_idx"] == 0) & (df_res194["feeder"].isin(low_pv_lso86))].copy().reset_index(drop=True)
    weather_cal_y1 = df_y1_tr.groupby("hour_utc", as_index=False)[["month"] + CAL_WEATHER].mean().sort_values("hour_utc").reset_index(drop=True)
    for c in CAL_WEATHER:
        weather_cal_y1[c] = weather_cal_y1[c].astype("float32")

    sub_r = reg_t0[reg_t0["feeder"].isin(hi_pv_base49)].copy()
    sub_r["_k"] = 1
    wc = weather_cal_y1.copy()
    wc["_k"] = 1
    grid_49_y1 = recompute_interactions(sub_r.merge(wc, on="_k").drop(columns=["_k"]))
    r_hi = reg_t0[reg_t0["feeder"].isin(hi_pv_base49)].set_index("feeder")

    df_y2_49 = df_res194[(df_res194["year_idx"] == 1) & (df_res194["feeder"].isin(hi_pv_base49))][
        ["feeder", "substation_id", "hour_utc", "day_id", "hr_epoch", "p_min_kw", "p_min_per_hu"] + CAL_WEATHER
    ].copy()
    df_y2_49 = recompute_interactions(df_y2_49.merge(reg_t0.drop(columns=["substation_id"]), on="feeder", how="left"))
    df_y2_49["cal_week"] = ((df_y2_49["hour_utc"] - Y2_START_UTC).dt.total_seconds() // (7 * 86400)).astype("int32")
    df_y2_49["post_warmup"] = df_y2_49["cal_week"] >= 2
    df_y2_49["true_rev_hr"] = (df_y2_49["p_min_per_hu"] <= -1.0).astype("int8")
    df_y2_49 = df_y2_49.sort_values(["feeder", "hr_epoch"]).reset_index(drop=True)

    pw_m = df_y2_49["post_warmup"].values
    df_pw = df_y2_49[pw_m].copy().reset_index(drop=True)
    df_pw["block14"] = ((df_pw["cal_week"] - 2) // 2).clip(upper=24).astype("int32")

    fdr_pos_full_map = df_y2_49.groupby("feeder")["true_rev_hr"].sum().to_dict()
    total_pos_full = int(df_y2_49["true_rev_hr"].sum())
    total_pos_pw = int(df_pw["true_rev_hr"].sum())
    fdr_p99_exp = df_y2_49.groupby("feeder")["p_min_kw"].apply(lambda s: float(np.quantile(-s.to_numpy(np.float64), 0.99)))

    uniq_s = np.unique(df_y1_tr["substation_id"].values)
    cal_s = set(np.random.default_rng(SEED).choice(uniq_s, size=max(1, int(0.2 * len(uniq_s))), replace=False))
    cal_m = df_y1_tr["substation_id"].isin(cal_s).values
    df_fit_y1, df_cal_y1 = df_y1_tr[~cal_m], df_y1_tr[cal_m]
    neg_cal_y1 = df_cal_y1["p_min_per_hu"].to_numpy() > -1.0

    ARMS = ["S0_PV_HU", "Direct_30F", "PV_Add_30F", "Full_Env_30F"]
    SCORE_MAP, SCORES_Y2, THR_INIT, AL_CON, AL_NOM = {}, {}, {}, {}, {}
    SCORE_MAP["Rule_PV_kW"] = r_hi["PV_systems_kW"].astype(float)
    SCORE_MAP["Rule_PV_per_HU"] = (r_hi["PV_systems_kW"] / r_hi["housing_safe"]).astype(float)

    print(f"[R14] Fitting 4 primary 30F models ({time.time()-t0:.1f}s) ...")
    for nm in ARMS:
        mdl = fit_model(nm, df_y1_tr, EQUAL_30F, "p_min_kw")
        pred_kw = predict_model(mdl, df_y2_49)
        SCORES_Y2[nm] = -pred_kw / df_y2_49["housing_safe"].to_numpy(np.float64)
        eh = -predict_model(mdl, grid_49_y1) / grid_49_y1["housing_safe"].to_numpy(np.float64)
        SCORE_MAP[nm] = pd.DataFrame({"feeder": grid_49_y1["feeder"].values, "rf": (eh >= 0.5).astype(int)}).groupby("feeder")["rf"].sum().astype(float)

        mc = fit_model(nm, df_fit_y1, EQUAL_30F, "p_min_kw")
        scc = -predict_model(mc, df_cal_y1) / df_cal_y1["housing_safe"].to_numpy(np.float64)
        THR_INIT[nm] = float(np.quantile(scc[neg_cal_y1], 0.99))

        AL_CON[nm] = simulate_weekly_clock(df_y2_49, SCORES_Y2[nm], THR_INIT[nm], alpha_nom=0.005, use_aci=True, finite_ceil=True)
        AL_NOM[nm] = simulate_weekly_clock(df_y2_49, SCORES_Y2[nm], THR_INIT[nm], alpha_nom=0.010, use_aci=True, finite_ceil=False)

    F_MET_CON = {nm: compute_feeder_metrics(df_pw, AL_CON[nm][pw_m], hi_pv_base49, min_hrs_per_day=1) for nm in ARMS}
    F_MET_NOM = {nm: compute_feeder_metrics(df_pw, AL_NOM[nm][pw_m], hi_pv_base49, min_hrs_per_day=1) for nm in ARMS}

    # Verify exact parity with Round-13 at K=20
    s0_top20 = lock_topK(SCORE_MAP["S0_PV_HU"], 20)
    pva_top20 = lock_topK(SCORE_MAP["PV_Add_30F"], 20)
    chk_s0 = summarize_roster(F_MET_CON["S0_PV_HU"], s0_top20, total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49)
    chk_pva = summarize_roster(F_MET_CON["PV_Add_30F"], pva_top20, total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49)
    print(f"[R14 PARITY CHECK] S0_PV_HU Own={chk_s0['e2e_cap_pct']:.2f}% (exp 29.01%), PV_Add_30F Own={chk_pva['e2e_cap_pct']:.2f}% (exp 30.48%)")

    # =========================================================================
    # EXPERIMENT A1: Same-Scorer Cross-Budget Sweep on High-PV 49 (30F)
    # =========================================================================
    BUDGETS = [8, 12, 16, 20, 24, 28]
    ROSTER_SPECS = [
        ("Rule_PV_kW", 1.00, "Rule_PV_kW"),
        ("Hybrid_75cap_PVperHU", 0.75, "Rule_PV_per_HU"),
        ("Hybrid_50cap_PVperHU", 0.50, "Rule_PV_per_HU"),
        ("Hybrid_25cap_PVperHU", 0.25, "Rule_PV_per_HU"),
        ("Rule_PV_per_HU", 0.00, "Rule_PV_per_HU"),
        ("Hybrid_75cap_Linear", 0.75, "S0_PV_HU"),
        ("Hybrid_50cap_Linear", 0.50, "S0_PV_HU"),
        ("Hybrid_25cap_Linear", 0.25, "S0_PV_HU"),
        ("S0_PV_HU", 0.00, "S0_PV_HU"),
        ("Hybrid_75cap_PVAdd30F", 0.75, "PV_Add_30F"),
        ("Hybrid_50cap_PVAdd30F", 0.50, "PV_Add_30F"),
        ("Hybrid_25cap_PVAdd30F", 0.25, "PV_Add_30F"),
        ("PV_Add_30F", 0.00, "PV_Add_30F"),
        ("Full_Env_30F", 0.00, "Full_Env_30F"),
    ]

    cb_rows = []
    for K in BUDGETS:
        for rname, rho, sec_key in ROSTER_SPECS:
            sl = lock_hybrid(SCORE_MAP["Rule_PV_kW"], SCORE_MAP[sec_key], K, rho)
            K_cap = int(round(K * rho))
            for sc_nm in ["S0_PV_HU", "PV_Add_30F", "Full_Env_30F"]:
                if sc_nm == "Full_Env_30F" and K != 20:
                    continue
                res_c = summarize_roster(F_MET_CON[sc_nm], sl, total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49)
                res_n = summarize_roster(F_MET_NOM[sc_nm], sl, total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49)
                cb_rows.append({
                    "cohort": "High_PV_49",
                    "budget_K": K,
                    "K_cap_reserved": K_cap,
                    "rho_cap": rho,
                    "roster_rule": rname,
                    "fixed_scorer": sc_nm,
                    "s1_cap_full_pct": res_c["s1_cap_full_pct"],
                    "worst_unmon_p99_kw": res_c["worst_unmon_p99_kw"],
                    "con_obs_fpr_pct": res_c["obs_fpr_pct"],
                    "con_dep_rec_pct": res_c["dep_rec_pct"],
                    "con_e2e_cap_pct": res_c["e2e_cap_pct"],
                    "con_e2e_hrs": res_c["e2e_hrs"],
                    "con_fa_mean_daywt": res_c["fa_mean_daywt"],
                    "con_fa_p90_days": res_c["fa_p90"],
                    "con_tot_fa_days": res_c["tot_fa_days"],
                    "nom_e2e_cap_pct": res_n["e2e_cap_pct"],
                    "nom_fa_mean_daywt": res_n["fa_mean_daywt"],
                    "nom_fa_p90_days": res_n["fa_p90"],
                    "nom_tot_fa_days": res_n["tot_fa_days"],
                })
    df_cb = pd.DataFrame(cb_rows)
    df_cb.to_csv(OUT_DIR / "r14_30f_cross_budget_same_scorer.csv", index=False)
    print(f"[R14] Wrote r14_30f_cross_budget_same_scorer.csv ({len(df_cb)} rows)")

    # =========================================================================
    # EXPERIMENT A2: Same-Scorer Paired 3-Scope Bootstrap at K in {12, 16, 20, 24}
    # =========================================================================
    FID_LIST = hi_pv_base49
    FID_TO_IDX = {f: i for i, f in enumerate(FID_LIST)}
    FID_SUB = np.array([int(r_hi.loc[f, "substation_id"]) for f in FID_LIST])
    UNIQ_SUBS = sorted(set(FID_SUB.tolist()))
    SUB_TO_FIDS = {s: [i for i, fs in enumerate(FID_SUB) if fs == s] for s in UNIQ_SUBS}
    N_F, N_B = len(FID_LIST), 25

    fdr_pos_pw = np.zeros(N_F, dtype=np.int64)
    fb_pos_pw = np.zeros((N_F, N_B), dtype=np.int64)
    fb_days_pw = np.zeros((N_F, N_B), dtype=np.int64)
    fdr_days_pw = np.zeros(N_F, dtype=np.int64)
    for i, fid in enumerate(FID_LIST):
        g = df_pw[df_pw["feeder"] == fid]
        fdr_pos_pw[i] = int(g["true_rev_hr"].sum())
        dg = g.groupby(["day_id", "block14"], as_index=False)["true_rev_hr"].max()
        fdr_days_pw[i] = len(dg)
        for b in range(N_B):
            fb_pos_pw[i, b] = int(g[g["block14"] == b]["true_rev_hr"].sum())
            fb_days_pw[i, b] = int((dg["block14"] == b).sum())

    SC_TP_F, SC_TP_FB, SC_FAD_F, SC_FAD_FB = {}, {}, {}, {}
    for sc_nm in ["S0_PV_HU", "PV_Add_30F"]:
        al_pw = AL_CON[sc_nm][pw_m]
        tp_f = np.zeros(N_F, dtype=np.int64)
        tp_fb = np.zeros((N_F, N_B), dtype=np.int64)
        fad_f = np.zeros(N_F, dtype=np.int64)
        fad_fb = np.zeros((N_F, N_B), dtype=np.int64)
        df_tmp = df_pw[["feeder", "day_id", "block14", "true_rev_hr"]].copy()
        df_tmp["al"] = al_pw
        for i, fid in enumerate(FID_LIST):
            g = df_tmp[df_tmp["feeder"] == fid]
            tp_f[i] = int(((g["true_rev_hr"] == 1) & g["al"]).sum())
            dg = g.groupby(["day_id", "block14"], as_index=False).agg(any_pos=("true_rev_hr", "max"), any_al=("al", "max"))
            dg["fa"] = ((dg["any_pos"] == 0) & dg["any_al"]).astype(int)
            fad_f[i] = int(dg["fa"].sum())
            for b in range(N_B):
                gb = g[g["block14"] == b]
                tp_fb[i, b] = int(((gb["true_rev_hr"] == 1) & gb["al"]).sum())
                fad_fb[i, b] = int(dg[dg["block14"] == b]["fa"].sum())
        SC_TP_F[sc_nm], SC_TP_FB[sc_nm], SC_FAD_F[sc_nm], SC_FAD_FB[sc_nm] = tp_f, tp_fb, fad_f, fad_fb

    rng_b = np.random.default_rng(SEED)
    BLK_DRAWS = rng_b.integers(0, N_B, size=(B_BOOT, N_B))
    SUB_DRAWS = rng_b.integers(0, len(UNIQ_SUBS), size=(B_BOOT, len(UNIQ_SUBS)))

    def eval_roster_bootstrap(K, rA_spec, rB_spec, sc_nm):
        _, rhoA, secA = rA_spec
        _, rhoB, secB = rB_spec
        slA = [FID_TO_IDX[f] for f in lock_hybrid(SCORE_MAP["Rule_PV_kW"], SCORE_MAP[secA], K, rhoA)]
        slB = [FID_TO_IDX[f] for f in lock_hybrid(SCORE_MAP["Rule_PV_kW"], SCORE_MAP[secB], K, rhoB)]
        tp_f, tp_fb = SC_TP_F[sc_nm], SC_TP_FB[sc_nm]
        pt_cap = 100.0 * (tp_f[slA].sum() - tp_f[slB].sum()) / fdr_pos_pw.sum()
        unmonA = [FID_LIST[i] for i in range(N_F) if i not in set(slA)]
        unmonB = [FID_LIST[i] for i in range(N_F) if i not in set(slB)]
        pt_p99 = float(fdr_p99_exp.loc[unmonA].max() - fdr_p99_exp.loc[unmonB].max())

        # Scope 1: 14-day block bootstrap
        d_blk = np.empty(B_BOOT)
        for b in range(B_BOOT):
            bi = BLK_DRAWS[b]
            denom = fb_pos_pw[:, bi].sum()
            d_blk[b] = 100.0 * (tp_fb[slA][:, bi].sum() - tp_fb[slB][:, bi].sum()) / denom

        # Scope 2: Fixed-list substation bootstrap
        d_fix = np.empty(B_BOOT)
        for b in range(B_BOOT):
            s_idx = SUB_DRAWS[b]
            f_mult = np.zeros(N_F, dtype=np.int64)
            for si in s_idx:
                for fi in SUB_TO_FIDS[UNIQ_SUBS[si]]:
                    f_mult[fi] += 1
            denom = (f_mult * fdr_pos_pw).sum()
            d_fix[b] = 100.0 * ((f_mult[slA] * tp_f[slA]).sum() - (f_mult[slB] * tp_f[slB]).sum()) / denom

        # Scope 3: Substation re-rank bootstrap
        d_rer = np.empty(B_BOOT)
        pv_arr = np.array([SCORE_MAP["Rule_PV_kW"].loc[f] for f in FID_LIST])
        secA_arr = np.array([SCORE_MAP[secA].loc[f] for f in FID_LIST])
        secB_arr = np.array([SCORE_MAP[secB].loc[f] for f in FID_LIST])
        for b in range(B_BOOT):
            s_idx = SUB_DRAWS[b]
            pool = []
            for si in s_idx:
                pool.extend(SUB_TO_FIDS[UNIQ_SUBS[si]])
            pool = np.array(pool, dtype=np.int64)
            Nb = len(pool)
            Kb = max(1, min(Nb, int(round(K * Nb / N_F))))
            denom = fdr_pos_pw[pool].sum()

            def pick_pool(rho_v, sec_v):
                kc = int(round(Kb * rho_v))
                if kc >= Kb:
                    ord_p = np.lexsort((pool, -pv_arr[pool]))
                    return pool[ord_p[:Kb]]
                if kc <= 0:
                    ord_p = np.lexsort((pool, -sec_v[pool]))
                    return pool[ord_p[:Kb]]
                ord_c = np.lexsort((pool, -pv_arr[pool]))
                chosen_pos = ord_c[:kc]
                rem_pos = ord_c[kc:]
                rem_pool = pool[rem_pos]
                ord_r = np.lexsort((rem_pool, -sec_v[rem_pool]))
                return np.concatenate([pool[chosen_pos], rem_pool[ord_r[: Kb - kc]]])

            pA = pick_pool(rhoA, secA_arr)
            pB = pick_pool(rhoB, secB_arr)
            d_rer[b] = 100.0 * (tp_f[pA].sum() - tp_f[pB].sum()) / denom

        return dict(
            point_cap_delta_pp=pt_cap,
            point_p99_delta_kw=pt_p99,
            blk14_lo=float(np.percentile(d_blk, 2.5)),
            blk14_hi=float(np.percentile(d_blk, 97.5)),
            blk14_p=two_sided_mid_p(d_blk),
            fixsub_lo=float(np.percentile(d_fix, 2.5)),
            fixsub_hi=float(np.percentile(d_fix, 97.5)),
            fixsub_p=two_sided_mid_p(d_fix),
            rerank_lo=float(np.percentile(d_rer, 2.5)),
            rerank_hi=float(np.percentile(d_rer, 97.5)),
            rerank_p=two_sided_mid_p(d_rer),
        )

    spec_map = {x[0]: x for x in ROSTER_SPECS}
    SS_CONTRASTS = [
        # K=20 full same-scorer roster comparisons (R1-M1)
        (20, "PV_Add_30F", "Rule_PV_kW", "PV_Add_30F"),
        (20, "PV_Add_30F", "Rule_PV_per_HU", "PV_Add_30F"),
        (20, "PV_Add_30F", "S0_PV_HU", "PV_Add_30F"),
        (20, "S0_PV_HU", "Rule_PV_kW", "S0_PV_HU"),
        (20, "Rule_PV_per_HU", "Rule_PV_kW", "S0_PV_HU"),
        (20, "Hybrid_50cap_Linear", "Rule_PV_kW", "S0_PV_HU"),
        (20, "Hybrid_50cap_PVAdd30F", "Rule_PV_kW", "PV_Add_30F"),
        (20, "Hybrid_25cap_Linear", "Rule_PV_kW", "S0_PV_HU"),
        (20, "Hybrid_25cap_PVAdd30F", "Rule_PV_kW", "PV_Add_30F"),
        # Cross-budget K=12, 16, 24 same-scorer hybrid vs capacity (R1-M2)
        (12, "Hybrid_50cap_Linear", "Rule_PV_kW", "S0_PV_HU"),
        (12, "Hybrid_50cap_PVAdd30F", "Rule_PV_kW", "PV_Add_30F"),
        (16, "Hybrid_50cap_Linear", "Rule_PV_kW", "S0_PV_HU"),
        (16, "Hybrid_50cap_PVAdd30F", "Rule_PV_kW", "PV_Add_30F"),
        (24, "Hybrid_50cap_Linear", "Rule_PV_kW", "S0_PV_HU"),
        (24, "Hybrid_50cap_PVAdd30F", "Rule_PV_kW", "PV_Add_30F"),
    ]
    ss_rows = []
    for K, rA, rB, sc_nm in SS_CONTRASTS:
        res = eval_roster_bootstrap(K, spec_map[rA], spec_map[rB], sc_nm)
        ss_rows.append({"budget_K": K, "roster_A": rA, "roster_B": rB, "fixed_scorer": sc_nm, **res})
    df_ss = pd.DataFrame(ss_rows)
    for col in ["blk14_p", "fixsub_p", "rerank_p"]:
        df_ss[col + "_holm"] = holm_adjust(df_ss[col].values)
    df_ss.to_csv(OUT_DIR / "r14_30f_same_scorer_bootstrap_cis.csv", index=False)
    print(f"[R14] Wrote r14_30f_same_scorer_bootstrap_cis.csv ({len(df_ss)} rows)")

    # =========================================================================
    # EXPERIMENT A3: Moderate-PV 48 Cross-Budget under Primary 30F (R1-M2)
    # =========================================================================
    df_y1_mod = df_res194[(df_res194["year_idx"] == 0) & (df_res194["feeder"].isin(low_pv_mod_tr))].copy().reset_index(drop=True)
    w_mod = df_y1_mod.groupby("hour_utc", as_index=False)[["month"] + CAL_WEATHER].mean().sort_values("hour_utc").reset_index(drop=True)
    for c in CAL_WEATHER:
        w_mod[c] = w_mod[c].astype("float32")
    sub_mod = reg_t0[reg_t0["feeder"].isin(mod_pv_48)].copy()
    sub_mod["_k"] = 1
    w_mod["_k"] = 1
    grid_mod_y1 = recompute_interactions(sub_mod.merge(w_mod, on="_k").drop(columns=["_k"]))
    r_mod = reg_t0[reg_t0["feeder"].isin(mod_pv_48)].set_index("feeder")

    df_y2_mod = df_res194[(df_res194["year_idx"] == 1) & (df_res194["feeder"].isin(mod_pv_48))][
        ["feeder", "substation_id", "hour_utc", "day_id", "hr_epoch", "p_min_kw", "p_min_per_hu"] + CAL_WEATHER
    ].copy()
    df_y2_mod = recompute_interactions(df_y2_mod.merge(reg_t0.drop(columns=["substation_id"]), on="feeder", how="left"))
    df_y2_mod["cal_week"] = ((df_y2_mod["hour_utc"] - Y2_START_UTC).dt.total_seconds() // (7 * 86400)).astype("int32")
    df_y2_mod["post_warmup"] = df_y2_mod["cal_week"] >= 2
    df_y2_mod = df_y2_mod.sort_values(["feeder", "hr_epoch"]).reset_index(drop=True)
    fdr_p99_mod = df_y2_mod.groupby("feeder")["p_min_kw"].apply(lambda s: float(np.quantile(-s.to_numpy(np.float64), 0.99)))

    uniq_sm = np.unique(df_y1_mod["substation_id"].values)
    cal_sm = set(np.random.default_rng(SEED).choice(uniq_sm, size=max(1, int(0.2 * len(uniq_sm))), replace=False))
    cal_mm = df_y1_mod["substation_id"].isin(cal_sm).values
    df_fit_m, df_cal_m = df_y1_mod[~cal_mm], df_y1_mod[cal_mm]

    mod_rows = []
    for ep_name, thr_kw_hu, s1_thr in [("ModPV_Unified_1.0kW_HU", -1.0, 0.5), ("ModPV_Native_0.5kW_HU", -0.5, 0.25)]:
        df_y2_mod["true_rev_hr"] = (df_y2_mod["p_min_per_hu"] <= thr_kw_hu).astype("int8")
        pw_mm = df_y2_mod["post_warmup"].values
        df_pw_m = df_y2_mod[pw_mm].copy().reset_index(drop=True)
        tot_pos_full_m = int(df_y2_mod["true_rev_hr"].sum())
        tot_pos_pw_m = int(df_pw_m["true_rev_hr"].sum())
        fdr_pos_full_m = df_y2_mod.groupby("feeder")["true_rev_hr"].sum().to_dict()
        neg_cal_m = df_cal_m["p_min_per_hu"].to_numpy() > thr_kw_hu

        sm_mod = {
            "Rule_PV_kW": r_mod["PV_systems_kW"].astype(float),
            "Rule_PV_per_HU": (r_mod["PV_systems_kW"] / r_mod["housing_safe"]).astype(float),
        }
        fmet_m = {}
        for nm in ["S0_PV_HU", "PV_Add_30F"]:
            mdl = fit_model(nm, df_y1_mod, EQUAL_30F, "p_min_kw")
            sc_y2 = -predict_model(mdl, df_y2_mod) / df_y2_mod["housing_safe"].to_numpy(np.float64)
            eh = -predict_model(mdl, grid_mod_y1) / grid_mod_y1["housing_safe"].to_numpy(np.float64)
            sm_mod[nm] = pd.DataFrame({"feeder": grid_mod_y1["feeder"].values, "rf": (eh >= s1_thr).astype(int)}).groupby("feeder")["rf"].sum().astype(float)
            mc = fit_model(nm, df_fit_m, EQUAL_30F, "p_min_kw")
            scc = -predict_model(mc, df_cal_m) / df_cal_m["housing_safe"].to_numpy(np.float64)
            ti = float(np.quantile(scc[neg_cal_m], 0.99))
            al = simulate_weekly_clock(df_y2_mod, sc_y2, ti, alpha_nom=0.005, use_aci=True, finite_ceil=True)
            fmet_m[nm] = compute_feeder_metrics(df_pw_m, al[pw_mm], mod_pv_48, min_hrs_per_day=1)

        for K in [12, 16, 20, 24]:
            for rname, rho, sec_key in [
                ("Rule_PV_kW", 1.00, "Rule_PV_kW"),
                ("Hybrid_50cap_Linear", 0.50, "S0_PV_HU"),
                ("Hybrid_50cap_PVAdd30F", 0.50, "PV_Add_30F"),
                ("Rule_PV_per_HU", 0.00, "Rule_PV_per_HU"),
                ("S0_PV_HU", 0.00, "S0_PV_HU"),
                ("PV_Add_30F", 0.00, "PV_Add_30F"),
            ]:
                sl = lock_hybrid(sm_mod["Rule_PV_kW"], sm_mod[sec_key], K, rho)
                for sc_nm in ["S0_PV_HU", "PV_Add_30F"]:
                    res = summarize_roster(fmet_m[sc_nm], sl, tot_pos_pw_m, tot_pos_full_m, fdr_pos_full_m, fdr_p99_mod, mod_pv_48)
                    mod_rows.append({
                        "endpoint": ep_name,
                        "total_pw_event_hrs": tot_pos_pw_m,
                        "budget_K": K,
                        "rho_cap": rho,
                        "roster_rule": rname,
                        "fixed_scorer": sc_nm,
                        "s1_cap_full_pct": res["s1_cap_full_pct"],
                        "worst_unmon_p99_kw": res["worst_unmon_p99_kw"],
                        "con_obs_fpr_pct": res["obs_fpr_pct"],
                        "con_e2e_cap_pct": res["e2e_cap_pct"],
                        "con_fa_mean_daywt": res["fa_mean_daywt"],
                        "con_fa_p90_days": res["fa_p90"],
                        "con_tot_fa_days": res["tot_fa_days"],
                    })
    df_mod = pd.DataFrame(mod_rows)
    df_mod.to_csv(OUT_DIR / "r14_30f_modpv48_cross_budget.csv", index=False)
    print(f"[R14] Wrote r14_30f_modpv48_cross_budget.csv ({len(df_mod)} rows)")

    # =========================================================================
    # EXPERIMENT B1: Strict Post-Metering Persistence Baselines (R2-M1 / v25)
    # ZERO Year-1 target-feeder telemetry! Strictly Year-2 >= 2024-04-01 00:00 UTC.
    # Cold-start hours lacking a post-metering lag do NOT alert and do NOT enter
    # the FIFO negative buffer or ACI updates. Evaluated on both standard post-warmup
    # (cal_week >= 2, 351 d) and strict 4-week post-install (cal_week >= 4, 337 d).
    # =========================================================================
    df_y2_obs = df_y2_49[["feeder", "hour_utc", "hr_epoch", "cal_week", "p_min_per_hu"]].copy()
    df_y2_obs["obs_rev_score"] = (-df_y2_obs["p_min_per_hu"]).astype("float32")
    df_y2_obs["hod"] = df_y2_obs["hour_utc"].dt.hour.astype("int8")

    # 1) Persist_Lag168h (exact same hour 1 week ago, strictly within Year 2 >= 2024-04-01)
    lag168 = df_y2_obs[["feeder", "hr_epoch", "obs_rev_score"]].copy()
    lag168["hr_epoch"] = lag168["hr_epoch"] + 168
    lag168 = lag168.rename(columns={"obs_rev_score": "sc_lag168"})

    # 2) Persist_Lag24h_Daily (24h lag strictly within Year 2 >= 2024-04-01)
    lag24 = df_y2_obs[["feeder", "hr_epoch", "obs_rev_score"]].copy()
    lag24["hr_epoch"] = lag24["hr_epoch"] + 24
    lag24 = lag24.rename(columns={"obs_rev_score": "sc_lag24"})

    # 3) Persist_Roll4Wk_Hour (mean of same hour-of-day over completed post-metering weeks <= w-1, strictly Year 2)
    wk_hod = df_y2_obs.groupby(["feeder", "cal_week", "hod"], as_index=False)["obs_rev_score"].mean()
    wk_hod = wk_hod.sort_values(["feeder", "hod", "cal_week"])
    wk_hod["sc_roll4wk"] = (
        wk_hod.groupby(["feeder", "hod"])["obs_rev_score"]
        .transform(lambda s: s.shift(1).rolling(4, min_periods=1).mean())
    )

    df_p = df_y2_49[["feeder", "hr_epoch", "cal_week", "hour_utc"]].copy()
    df_p["hod"] = df_p["hour_utc"].dt.hour.astype("int8")
    df_p = df_p.merge(lag168, on=["feeder", "hr_epoch"], how="left")
    df_p = df_p.merge(lag24, on=["feeder", "hr_epoch"], how="left")
    df_p = df_p.merge(wk_hod[["feeder", "cal_week", "hod", "sc_roll4wk"]], on=["feeder", "cal_week", "hod"], how="left")

    val_lag168 = df_p["sc_lag168"].notna().values
    val_lag24 = df_p["sc_lag24"].notna().values
    val_roll4wk = df_p["sc_roll4wk"].notna().values
    for col in ["sc_lag168", "sc_lag24", "sc_roll4wk"]:
        df_p[col] = df_p[col].fillna(0.0).to_numpy(np.float64)

    # Initial warmup threshold from Y1 Low-PV negative hours (same protocol as models; zero target-feeder Y1 data)
    y1_neg_obs = (-df_cal_y1.loc[neg_cal_y1, "p_min_per_hu"]).to_numpy(np.float64)
    thr_init_pers = float(np.quantile(y1_neg_obs, 0.99))

    PERS_SPECS = [
        ("Linear_S0", "Weekly-batch (weather+reg)", SCORES_Y2["S0_PV_HU"], THR_INIT["S0_PV_HU"], None),
        ("PV_Add_30F", "Weekly-batch (weather+reg)", SCORES_Y2["PV_Add_30F"], THR_INIT["PV_Add_30F"], None),
        ("Full_Env_30F", "Weekly-batch (weather+reg)", SCORES_Y2["Full_Env_30F"], THR_INIT["Full_Env_30F"], None),
        ("Persist_Lag168h", "Weekly-batch (post-meter lag-7d)", df_p["sc_lag168"].values, thr_init_pers, val_lag168),
        ("Persist_Roll4Wk_Hour", "Weekly-batch (post-meter 4wk HoD)", df_p["sc_roll4wk"].values, thr_init_pers, val_roll4wk),
        ("Persist_Lag24h_Daily", "Daily-clock oracle (post-meter lag-24h)", df_p["sc_lag24"].values, thr_init_pers, val_lag24),
    ]

    pw4_m = (df_y2_49["cal_week"] >= 4).values
    df_pw4 = df_y2_49[pw4_m].copy().reset_index(drop=True)
    total_pos_pw4 = int(df_pw4["true_rev_hr"].sum())

    pers_rows = []
    for win_nm, w_mask, df_w, tot_pos_w in [
        ("PostWarmup_Wk2plus_351d", pw_m, df_pw, total_pos_pw),
        ("StrictPost4Wk_Wk4plus_337d", pw4_m, df_pw4, total_pos_pw4),
    ]:
        for reg_nm, a_nom, f_ceil in [("Conservative_0.005_ceil", 0.005, True), ("Nominal_0.010_emp", 0.010, False)]:
            for sc_nm, clock_desc, sc_arr, ti, v_mask in PERS_SPECS:
                al = simulate_weekly_clock(df_y2_49, sc_arr, ti, alpha_nom=a_nom, use_aci=True, finite_ceil=f_ceil, valid_score_mask=v_mask)
                fmet = compute_feeder_metrics(df_w, al[w_mask], s0_top20, min_hrs_per_day=1)
                res = summarize_roster(fmet, s0_top20, tot_pos_w, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49)
                pers_rows.append({
                    "eval_window": win_nm,
                    "regime": reg_nm,
                    "roster": "Fixed_S0_PV_HU_Top20",
                    "scorer": sc_nm,
                    "info_clock": clock_desc,
                    "obs_fpr_pct": res["obs_fpr_pct"],
                    "dep_rec_pct": res["dep_rec_pct"],
                    "e2e_cap_pct": res["e2e_cap_pct"],
                    "e2e_hrs": res["e2e_hrs"],
                    "fa_mean_daywt": res["fa_mean_daywt"],
                    "fa_med": res["fa_med"],
                    "fa_p90": res["fa_p90"],
                    "tot_fa_hrs": res["tot_fa_hrs"],
                    "tot_fa_days": res["tot_fa_days"],
                    "tot_valid_days": res["tot_valid_days"],
                })
    df_pers = pd.DataFrame(pers_rows)
    df_pers.to_csv(OUT_DIR / "r14_30f_persistence_baselines.csv", index=False)
    print(f"[R14] Wrote r14_30f_persistence_baselines.csv ({len(df_pers)} rows, strict Y2-only post-metering)")

    # =========================================================================
    # EXPERIMENT B2: Valid-Day Coverage Threshold Sensitivity (R2-M2)
    # =========================================================================
    vd_rows = []
    for reg_nm, al_dict in [("Conservative_0.005_ceil", AL_CON), ("Nominal_0.010_emp", AL_NOM)]:
        for min_h in [1, 12, 18, 24]:
            for excl_low_cov in [False, True]:
                for sc_nm in ["S0_PV_HU", "PV_Add_30F", "Full_Env_30F"]:
                    fmet = compute_feeder_metrics(df_pw, al_dict[sc_nm][pw_m], s0_top20, min_hrs_per_day=min_h)
                    used_sl = [f for f in s0_top20 if (not excl_low_cov) or (fmet[f]["valid_days"] >= int(0.95 * 351))]
                    res = summarize_roster(fmet, used_sl, total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49)
                    vd_rows.append({
                        "regime": reg_nm,
                        "min_valid_hrs_per_day": min_h,
                        "require_95pct_valid_days": excl_low_cov,
                        "n_feeders_included": len(used_sl),
                        "scorer": sc_nm,
                        "tot_valid_days": res["tot_valid_days"],
                        "tot_fa_days": res["tot_fa_days"],
                        "fa_mean_daywt": res["fa_mean_daywt"],
                        "fa_med": res["fa_med"],
                        "fa_p90": res["fa_p90"],
                    })
    df_vd = pd.DataFrame(vd_rows)
    df_vd.to_csv(OUT_DIR / "r14_30f_valid_day_sensitivity.csv", index=False)
    print(f"[R14] Wrote r14_30f_valid_day_sensitivity.csv ({len(df_vd)} rows)")
    print(f"[R14] ALL DONE in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
