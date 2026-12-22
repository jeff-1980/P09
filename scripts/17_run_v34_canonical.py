#!/usr/bin/env python3
"""
P09 v34 — Canonical Deterministic Unified Pipeline (SEGAN Revision v34)

Upgrades & Fixes over v33 (mock_review_v33_segan.md):
  1. FA33-05 / R1-M1:
     - Enforce uniform physical daylight gating on Stage-2 solar-reverse-flow alert
       emission: I_GHI > 0 W/m^2 for weather/NWP-informed scorers (which observe
       I_GHI, sacrificing 0 / 140,102 true Ep.A reverse-flow hours across Res194)
       and astronomical clear-sky solar elevation I_clr > 0 W/m^2 (zero NWP) for
       meter-only lag persistence baselines. Guarantees exact Night FP = 0 h across
       every scorer while keeping the 24-h 336-h rolling buffer intact.
  2. FA33-08 / R2-M1:
     - Transparently audit Year-1 Low-PV zero-censoring at raw 0.25/0.50 kW/HU
       cutoffs (1/86 non-zero feeder) alongside two non-censored Year-1 5-fold
       substation-grouped LSO CV regimes (zero Year-2 peeking):
         (a) Low-PV 86 fold-internal 90th-percentile solar-tail cutoff (47/86
             non-zero feeders) evaluated against realized Low-PV P_min < 0 reverse
             hours & worst unmonitored P99;
         (b) Year-1 Res194 5-fold LSO CV at operational 0.50 kW/HU (75/194
             non-zero feeders) evaluated against Year-1 Ep.A <= -1.0 kW/HU & P99.
     - Export full Year-2 High-PV sensitivity across w_f in {0.00, 0.25, 0.50,
       0.75, 1.00} (minmax & rank) across budgets K in {8, 12, 16, 20, 24, 28}.
  3. FA33-09 / R2-M4:
     - Add deduplicated without-replacement 80% substation subsampling dominance
       (prob_weak_3metric_dom_sub80, prob_strict_3metric_dom_sub80) alongside
       with-replacement substation cluster bootstrap across High-PV 49 and
       Mod-PV 48 / Disjoint-Sub 31 (eliminating duplicate-cluster top-K_b slot bias).
  4. R1-M2 / R1-M3 / FA33-13:
     - Export canonical S0_PV_HU fitted coefficients, unscaled Ridge(10) vs OLS(0)
       vs StandardScaler+Ridge(10) check on S0_PV_HU and Additive_LR_24F, Ep.A
       active-to-apparent power factor |P_mean|/S and peak-phase current
       amplification ratios, Feeder 45 winter-import attribution for the 200.9 A
       unmonitored I_max tail, and % of feeder-reverse hours masked by net-positive
       co-located multi-feeder substation load.
  5. R2-m3:
     - Explicitly label contrasts, units, block counts N_blk, and remainder-day
       handling (351 post-warmup days = 50x7+1, 25x14+1, 12x28+15) in block
       sensitivity output.

All outputs written to d:/audit_data/grid_p09/results_v34/ with MD5 manifest.
"""
import hashlib
import importlib.metadata
import math
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import binomtest, kendalltau, mstats, spearmanr
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SEED = 42
N_EST_REG = 200
B_GRID = 2000
B_CRIT = 10000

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
    "p_mean_kw", "p_min_kw", "p_abs_max_kw", "q_mean_kvar", "i_max_a", "housing_safe",
]
S1_PV_HU = ["pv_x_irr", "housing_units_count"]
S1_PLAIN_LR = ["PV_systems_kW", "irr_wm2", "housing_units_count"]
S1_PV_BAT_HU = ["pv_x_irr", "batteries_kW", "bat_x_irr", "housing_units_count"]
S1_FULL = ["pv_x_irr", "hp_x_hdd", "sh_x_hdd", "housing_units_count"]


def haurwitz_clearsky_ghi(ts_series: pd.Series, lat_deg: float = 48.5, lon_deg: float = 9.0) -> np.ndarray:
    """Astronomical Haurwitz clear-sky GHI (W/m^2) at hour midpoint t+30min, zero NWP."""
    t_mid = ts_series + pd.Timedelta(minutes=30)
    doy = t_mid.dt.dayofyear.to_numpy(np.float64)
    utc_hr = t_mid.dt.hour.to_numpy(np.float64) + t_mid.dt.minute.to_numpy(np.float64) / 60.0
    gamma = 2.0 * np.pi * (doy - 1.0) / 365.0
    eot_min = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2.0 * gamma)
        - 0.040849 * np.sin(2.0 * gamma)
    )
    decl = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2.0 * gamma)
        + 0.000907 * np.sin(2.0 * gamma)
        - 0.002697 * np.cos(3.0 * gamma)
        + 0.00148 * np.sin(3.0 * gamma)
    )
    solar_time_hr = utc_hr + (4.0 * lon_deg + eot_min) / 60.0
    ha = np.deg2rad(15.0 * (solar_time_hr - 12.0))
    lat = np.deg2rad(lat_deg)
    cos_z = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(ha)
    return np.where(cos_z > 0.0, 1098.0 * cos_z * np.exp(-0.057 / np.maximum(cos_z, 1e-6)), 0.0)


def make_lgb_reg(seed: int = SEED) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        n_estimators=N_EST_REG,
        learning_rate=0.06,
        num_leaves=31,
        subsample_for_bin=100000,
        random_state=seed,
        deterministic=True,
        force_row_wise=True,
        num_threads=4,
        verbose=-1,
    )


def fit_model(arm_type: str, df_tr: pd.DataFrame, feat_cols: list[str], non_inter_24f: list[str], tgt_col: str = "p_min_kw", seed: int = SEED):
    y_tr = df_tr[tgt_col].to_numpy(np.float64)
    if arm_type == "Plain_LR":
        return ("env", Ridge(alpha=10.0, random_state=seed).fit(df_tr[S1_PLAIN_LR].to_numpy(np.float64), y_tr), S1_PLAIN_LR)
    if arm_type == "Additive_LR_24F":
        return ("env", Ridge(alpha=10.0, random_state=seed).fit(df_tr[non_inter_24f].to_numpy(np.float64), y_tr), non_inter_24f)
    if arm_type == "S0_PV_HU":
        return ("env", Ridge(alpha=10.0, random_state=seed).fit(df_tr[S1_PV_HU].to_numpy(np.float64), y_tr), S1_PV_HU)
    if arm_type == "S0_PV_Bat_HU":
        return ("env", Ridge(alpha=10.0, random_state=seed).fit(df_tr[S1_PV_BAT_HU].to_numpy(np.float64), y_tr), S1_PV_BAT_HU)
    if arm_type in ("Direct_30F", "Direct_37F"):
        m = make_lgb_reg(seed=seed).fit(df_tr[feat_cols].to_numpy(np.float32), y_tr)
        return ("direct", m, feat_cols)
    if arm_type in ("PV_Add_30F", "PV_Add_37F"):
        env = Ridge(alpha=10.0, random_state=seed).fit(df_tr[S1_PV_HU].to_numpy(np.float64), y_tr)
        m = make_lgb_reg(seed=seed).fit(df_tr[feat_cols].to_numpy(np.float32), y_tr - env.predict(df_tr[S1_PV_HU].to_numpy(np.float64)))
        return ("res", env, S1_PV_HU, m, feat_cols)
    if arm_type in ("Full_Env_30F", "Full_Env_37F"):
        env = Ridge(alpha=10.0, random_state=seed).fit(df_tr[S1_FULL].to_numpy(np.float64), y_tr)
        m = make_lgb_reg(seed=seed).fit(df_tr[feat_cols].to_numpy(np.float32), y_tr - env.predict(df_tr[S1_FULL].to_numpy(np.float64)))
        return ("res", env, S1_FULL, m, feat_cols)
    raise ValueError(arm_type)


def predict_model(mdl, df_ev: pd.DataFrame) -> np.ndarray:
    if mdl[0] == "env":
        return mdl[1].predict(df_ev[mdl[2]].to_numpy(np.float64))
    if mdl[0] == "direct":
        return mdl[1].predict(df_ev[mdl[2]].to_numpy(np.float32))
    return mdl[1].predict(df_ev[mdl[2]].to_numpy(np.float64)) + mdl[3].predict(df_ev[mdl[4]].to_numpy(np.float32))


def recompute_interactions(df_in: pd.DataFrame) -> pd.DataFrame:
    df = df_in.copy()
    df["pv_x_irr"] = (df["PV_systems_kW"] * df["irr_wm2"] / 1000.0).astype("float32")
    df["bat_x_irr"] = (df["batteries_kW"] * df["irr_wm2"] / 1000.0).astype("float32")
    df["hp_x_hdd"] = (df["heat_pumps_kW"] * df["hdd"]).astype("float32")
    df["sh_x_hdd"] = (df["storage_heaters_kW"] * df["hdd"]).astype("float32")
    df["therm_x_hdd"] = ((df["heat_pumps_kW"] + df["storage_heaters_kW"] + df["electric_heaters_kW"]) * df["hdd"]).astype("float32")
    df["pv_per_hu"] = (df["PV_systems_kW"] / df["housing_safe"]).astype("float32")
    df["hp_per_hu"] = ((df["heat_pumps_kW"] + df["storage_heaters_kW"]) / df["housing_safe"]).astype("float32")
    return df


def lock_topK(score_series: pd.Series, K: int) -> list[int]:
    df_r = pd.DataFrame({"feeder": score_series.index.astype(int), "score": score_series.values})
    return list(df_r.sort_values(["score", "feeder"], ascending=[False, True])["feeder"].iloc[:K])


def lock_hybrid(pv_kw_s: pd.Series, rank_s: pd.Series, K: int, rho_cap: float) -> list[int]:
    K_cap = int(round(K * rho_cap))
    if K_cap <= 0:
        return lock_topK(rank_s, K)
    if K_cap >= K:
        return lock_topK(pv_kw_s, K)
    top_cap = lock_topK(pv_kw_s, K_cap)
    return top_cap + lock_topK(rank_s.drop(index=top_cap), K - K_cap)


def minmax_norm(s: pd.Series) -> pd.Series:
    rng = float(s.max() - s.min())
    return (s - float(s.min())) / max(rng, 1e-9)


def compute_t0_weighted_series(freq_s: pd.Series, p99_s: pd.Series, wf: float, mode: str = "minmax") -> pd.Series:
    if mode == "minmax":
        fn = minmax_norm(freq_s)
        pn = minmax_norm(p99_s)
    elif mode == "rank":
        fn = freq_s.rank(pct=True, method="average")
        pn = p99_s.rank(pct=True, method="average")
    else:
        raise ValueError(mode)
    return wf * fn + (1.0 - wf) * pn


def make_sub80_draws(n_subs: int, n_boot: int, seed: int = SEED) -> np.ndarray:
    """Without-replacement 80% substation subsampling draws (zero duplicate clusters)."""
    m_sub = max(2, min(n_subs - 1, int(round(0.80 * n_subs))))
    rng = np.random.default_rng(seed + 101)
    out = np.empty((n_boot, m_sub), dtype=np.int64)
    for b in range(n_boot):
        out[b] = np.sort(rng.choice(n_subs, size=m_sub, replace=False))
    return out


def simulate_weekly_clock(df_eval: pd.DataFrame, scores_arr: np.ndarray, thr_init: float,
                          alpha_nom: float = 0.005, use_aci: bool = True, gamma_wk: float = 0.07,
                          finite_ceil: bool = True, valid_score_mask=None, daylight_mask=None,
                          return_trace_fid: int | None = None):
    """
    Weekly online quantile / ACI calibrator with uniform physical daylight gating on alert emission.
    By default, gates solar-reverse-flow alerts to irr_wm2 > 0 (or caller-supplied astronomical
    clear-sky daylight_mask for zero-NWP persistence baselines) while preserving the 24-h 336-h
    rolling negative buffer and weekly ACI step.
    """
    df_s = df_eval[["feeder", "cal_week", "hr_epoch", "hour_utc", "true_rev_hr"]].copy()
    df_s["sc"] = scores_arr
    df_s["valid_sc"] = np.ones(len(df_s), dtype=bool) if valid_score_mask is None else np.asarray(valid_score_mask, dtype=bool)
    if daylight_mask is None:
        if "irr_wm2" in df_eval.columns:
            df_s["dl_gate"] = df_eval["irr_wm2"].to_numpy() > 0.0
        else:
            df_s["dl_gate"] = np.ones(len(df_s), dtype=bool)
    else:
        df_s["dl_gate"] = np.asarray(daylight_mask, dtype=bool)
    df_s["orig_idx"] = np.arange(len(df_s))
    df_s = df_s.sort_values(["feeder", "cal_week", "hr_epoch"]).reset_index(drop=True)
    f_v = df_s["feeder"].values
    w_v = df_s["cal_week"].values
    yt_v = df_s["true_rev_hr"].values
    sc_v = df_s["sc"].values
    val_v = df_s["valid_sc"].values
    dl_v = df_s["dl_gate"].values
    hr_v = df_s["hour_utc"].values

    al_s = np.zeros(len(df_s), dtype=bool)
    fw_chg = (np.diff(f_v) != 0) | (np.diff(w_v) != 0)
    w_brk = np.concatenate(([0], np.flatnonzero(fw_chg) + 1, [len(df_s)]))
    w_fid = f_v[w_brk[:-1]]
    f_brk = np.concatenate(([0], np.flatnonzero(np.diff(w_fid) != 0) + 1, [len(w_fid)]))
    trace_rows = []
    for fi in range(len(f_brk) - 1):
        wa, wb = f_brk[fi], f_brk[fi + 1]
        fid_curr = int(w_fid[wa])
        alpha_curr = alpha_nom
        buf = np.empty(336, dtype=np.float32)
        buf_len = 0
        buf_pos = 0
        for wi in range(wa, wb):
            r0, r1 = w_brk[wi], w_brk[wi + 1]
            sc_w, yt_w, val_w, dl_w = sc_v[r0:r1], yt_v[r0:r1], val_v[r0:r1], dl_v[r0:r1]
            a_eff = alpha_curr if use_aci else alpha_nom
            if buf_len >= 48:
                q_lvl = min(1.0, max(0.0, (math.ceil((buf_len + 1) * (1.0 - a_eff)) / buf_len) if finite_ceil else (1.0 - a_eff)))
                thr = float(np.quantile(buf[:buf_len], q_lvl))
            else:
                q_lvl = np.nan
                thr = thr_init
            al_w = val_w & dl_w & (sc_w >= thr)
            al_s[r0:r1] = al_w
            nm = val_w & (yt_w == 0)
            n_neg = int(nm.sum())
            fp_w = int(al_w[nm].sum())
            alpha_prev = alpha_curr
            buf_pre = buf_len
            if use_aci and n_neg > 0:
                alpha_curr = min(0.50, max(0.0005, alpha_curr + gamma_wk * (alpha_nom - fp_w / n_neg)))
            for val in sc_w[nm]:
                buf[buf_pos] = val
                buf_pos = (buf_pos + 1) % 336
                if buf_len < 336:
                    buf_len += 1
            if return_trace_fid is not None and fid_curr == return_trace_fid and int(w_v[r0]) <= 5:
                trace_rows.append({
                    "cal_week": int(w_v[r0]),
                    "week_start_utc": str(hr_v[r0])[:10],
                    "buf_len_before": buf_pre,
                    "alpha_curr": alpha_prev,
                    "q_lvl": q_lvl,
                    "thr_active": thr,
                    "n_neg_wk": n_neg,
                    "fp_wk": fp_w,
                    "wk_fpr": fp_w / max(1, n_neg),
                    "n_alerts_wk": int(al_w.sum()),
                    "alpha_next": alpha_curr,
                    "buf_len_after": buf_len,
                })
    inv = np.empty(len(df_s), dtype=np.int64)
    inv[df_s["orig_idx"].values] = np.arange(len(df_s))
    if return_trace_fid is not None:
        return al_s[inv], pd.DataFrame(trace_rows)
    return al_s[inv]


def simulate_online_local_reg(df_eval: pd.DataFrame, thr_init_fallback: float,
                              alpha_nom: float = 0.005, use_aci: bool = True,
                              gamma_wk: float = 0.07, finite_ceil: bool = True,
                              fallback_scores: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal weekly-refitted feeder-local 1D regression P_min ~ a_f + b_f * I_GHI with physical daylight gating."""
    df_s = df_eval[["feeder", "cal_week", "hr_epoch", "irr_wm2", "p_min_kw", "housing_safe", "true_rev_hr"]].copy()
    df_s["fb_sc"] = np.zeros(len(df_s), dtype=np.float64) if fallback_scores is None else np.asarray(fallback_scores, dtype=np.float64)
    df_s["orig_idx"] = np.arange(len(df_s))
    df_s = df_s.sort_values(["feeder", "cal_week", "hr_epoch"]).reset_index(drop=True)

    f_v = df_s["feeder"].values
    w_v = df_s["cal_week"].values
    irr_v = df_s["irr_wm2"].to_numpy(np.float64)
    pmin_v = df_s["p_min_kw"].to_numpy(np.float64)
    hu_v = df_s["housing_safe"].to_numpy(np.float64)
    yt_v = df_s["true_rev_hr"].values
    fb_v = df_s["fb_sc"].values

    al_s = np.zeros(len(df_s), dtype=bool)
    sc_out = np.zeros(len(df_s), dtype=np.float64)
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
        n_obs = 0
        sum_x = 0.0
        sum_x2 = 0.0
        sum_y = 0.0
        sum_xy = 0.0
        for wi in range(wa, wb):
            r0, r1 = w_brk[wi], w_brk[wi + 1]
            irr_w = irr_v[r0:r1]
            hu_w = hu_v[r0:r1]
            yt_w = yt_v[r0:r1]
            if n_obs >= 48:
                mx = sum_x / n_obs
                my = sum_y / n_obs
                var_x = max(sum_x2 / n_obs - mx * mx, 1e-6)
                cov_xy = sum_xy / n_obs - mx * my
                b_fw = cov_xy / (var_x + 1e-3)
                a_fw = my - b_fw * mx
                sc_w = -(a_fw + b_fw * irr_w) / hu_w
            else:
                sc_w = fb_v[r0:r1]
            sc_out[r0:r1] = sc_w
            a_eff = alpha_curr if use_aci else alpha_nom
            if buf_len >= 48:
                q_lvl = min(1.0, max(0.0, (math.ceil((buf_len + 1) * (1.0 - a_eff)) / buf_len) if finite_ceil else (1.0 - a_eff)))
                thr = float(np.quantile(buf[:buf_len], q_lvl))
            else:
                thr = thr_init_fallback
            al_w = (irr_w > 0.0) & (sc_w >= thr)
            al_s[r0:r1] = al_w
            nm = yt_w == 0
            n_neg = int(nm.sum())
            fp_w = int(al_w[nm].sum())
            if use_aci and n_neg > 0:
                alpha_curr = min(0.50, max(0.0005, alpha_curr + gamma_wk * (alpha_nom - fp_w / n_neg)))
            for val in sc_w[nm]:
                buf[buf_pos] = val
                buf_pos = (buf_pos + 1) % 336
                if buf_len < 336:
                    buf_len += 1
            yw = pmin_v[r0:r1]
            n_obs += len(irr_w)
            sum_x += float(irr_w.sum())
            sum_x2 += float((irr_w * irr_w).sum())
            sum_y += float(yw.sum())
            sum_xy += float((irr_w * yw).sum())

    inv = np.empty(len(df_s), dtype=np.int64)
    inv[df_s["orig_idx"].values] = np.arange(len(df_s))
    return al_s[inv], sc_out[inv]


def compute_feeder_metrics_rich(df_pw: pd.DataFrame, alerts_pw: np.ndarray, fids: list[int],
                                min_hrs_per_day: int = 1, near_miss_thr: float = -0.8) -> dict:
    m_f = df_pw["feeder"].isin(fids)
    sub = df_pw.loc[m_f, ["feeder", "day_id", "true_rev_hr", "p_min_per_hu", "irr_wm2"]].copy()
    sub["al"] = alerts_pw[m_f.values]
    sub["daylight"] = sub["irr_wm2"] > 0.0
    sub["near_miss"] = (sub["p_min_per_hu"] <= near_miss_thr).astype("int8")
    out = {}
    for fid in fids:
        g = sub[sub["feeder"] == fid]
        pos = int(g["true_rev_hr"].sum())
        neg = int((g["true_rev_hr"] == 0).sum())
        tp = int(((g["true_rev_hr"] == 1) & g["al"]).sum())
        fp = int(((g["true_rev_hr"] == 0) & g["al"]).sum())
        dl_neg = int(((g["true_rev_hr"] == 0) & g["daylight"]).sum())
        dl_fp = int(((g["true_rev_hr"] == 0) & g["daylight"] & g["al"]).sum())
        night_fp = int(((g["true_rev_hr"] == 0) & (~g["daylight"]) & g["al"]).sum())
        dg = g.groupby("day_id", as_index=False).agg(
            n_hrs=("true_rev_hr", "count"),
            any_pos=("true_rev_hr", "max"),
            any_nm=("near_miss", "max"),
            any_al=("al", "max"),
        )
        g_ev_days = set(dg.loc[dg["any_pos"] == 1, "day_id"].tolist())
        ev_day_fp_hrs = int(((g["true_rev_hr"] == 0) & g["al"] & g["day_id"].isin(g_ev_days)).sum())
        dg = dg[dg["n_hrs"] >= min_hrs_per_day]
        vd = int(len(dg))
        fad = int(((dg["any_pos"] == 0) & dg["any_al"]).sum())
        fad_nm = int(((dg["any_nm"] == 0) & dg["any_al"]).sum())
        rate = 365.0 * fad / vd if vd > 0 else np.nan
        rate_nm = 365.0 * fad_nm / vd if vd > 0 else np.nan
        out[fid] = dict(
            tp=tp, pos=pos, fp=fp, neg=neg,
            dl_fp=dl_fp, dl_neg=dl_neg, night_fp=night_fp,
            fa_days=fad, fa_days_nm=fad_nm, valid_days=vd,
            fa_rate=rate, fa_rate_nm=rate_nm,
            ev_day_fp_hrs=ev_day_fp_hrs,
        )
    return out


def summarize_roster_rich(f_metrics: dict, sl: list[int], total_fleet_pos_pw: int, total_fleet_pos_full: int,
                          fdr_pos_full_map: dict, fdr_p99_exp: pd.Series, all_fids: list[int], fdr_excess_e50: dict | None = None) -> dict:
    tp = sum(f_metrics[f]["tp"] for f in sl)
    pos = sum(f_metrics[f]["pos"] for f in sl)
    fp = sum(f_metrics[f]["fp"] for f in sl)
    neg = sum(f_metrics[f]["neg"] for f in sl)
    dl_fp = sum(f_metrics[f]["dl_fp"] for f in sl)
    dl_neg = sum(f_metrics[f]["dl_neg"] for f in sl)
    night_fp = sum(f_metrics[f]["night_fp"] for f in sl)
    tot_fad = sum(f_metrics[f]["fa_days"] for f in sl)
    tot_fad_nm = sum(f_metrics[f]["fa_days_nm"] for f in sl)
    tot_vd = sum(f_metrics[f]["valid_days"] for f in sl)
    ev_day_fp = sum(f_metrics[f]["ev_day_fp_hrs"] for f in sl)
    rates = np.array([f_metrics[f]["fa_rate"] for f in sl], dtype=float)
    rates_nm = np.array([f_metrics[f]["fa_rate_nm"] for f in sl], dtype=float)
    s1_pos_full = sum(fdr_pos_full_map[f] for f in sl)
    unmon = [f for f in all_fids if f not in set(sl)]
    unmon_p99 = np.sort(fdr_p99_exp.loc[unmon].to_numpy(float)) if unmon else np.array([0.0])
    worst_p99 = float(unmon_p99[-1])
    top3_unmon_p99 = float(unmon_p99[-min(3, len(unmon_p99)):].mean())
    sum_unmon_p99_gt40 = float(unmon_p99[unmon_p99 > 40.0].sum())
    unmon_exc_e50 = float(sum(fdr_excess_e50[f] for f in unmon)) if fdr_excess_e50 is not None else np.nan
    r_sorted = np.sort(rates)
    top3_fa = float(r_sorted[-min(3, len(r_sorted)):].mean())
    hd_p90 = float(mstats.hdquantiles(rates, prob=[0.90])[0]) if len(rates) >= 3 else float(np.nanpercentile(rates, 90))
    n_gt15 = int((rates > 15.0).sum())
    return dict(
        s1_cap_full_pct=100.0 * s1_pos_full / total_fleet_pos_full if total_fleet_pos_full > 0 else 0.0,
        s1_cap_pw_pct=100.0 * pos / total_fleet_pos_pw if total_fleet_pos_pw > 0 else 0.0,
        obs_fpr_pct=100.0 * fp / neg if neg > 0 else 0.0,
        daylight_fpr_pct=100.0 * dl_fp / dl_neg if dl_neg > 0 else 0.0,
        night_fp_hrs=int(night_fp),
        dep_rec_pct=100.0 * tp / pos if pos > 0 else 0.0,
        e2e_cap_pct=100.0 * tp / total_fleet_pos_pw if total_fleet_pos_pw > 0 else 0.0,
        e2e_hrs=int(tp),
        fa_mean_daywt=365.0 * tot_fad / tot_vd if tot_vd > 0 else np.nan,
        fa_mean_eqwt=float(np.nanmean(rates)),
        fa_med=float(np.nanmedian(rates)),
        fa_p90=float(np.nanpercentile(rates, 90)),
        fa_hd_p90=hd_p90,
        fa_top3_mean=top3_fa,
        fa_n_gt15d=n_gt15,
        fa_mean_nm=365.0 * tot_fad_nm / tot_vd if tot_vd > 0 else np.nan,
        fa_p90_nm=float(np.nanpercentile(rates_nm, 90)),
        tot_fa_hrs=int(fp),
        ev_day_fp_hrs=int(ev_day_fp),
        tot_fa_days=int(tot_fad),
        tot_fa_days_nm=int(tot_fad_nm),
        tot_valid_days=int(tot_vd),
        worst_unmon_p99_kw=worst_p99,
        top3_unmon_p99_mean_kw=top3_unmon_p99,
        sum_unmon_p99_gt40_kw=sum_unmon_p99_gt40,
        unmon_excess_energy_gt50kw_mwh=unmon_exc_e50 / 1000.0 if not np.isnan(unmon_exc_e50) else np.nan,
    )


def boot_p_ci_inversion(arr: np.ndarray) -> float:
    a = np.asarray(arr, dtype=float)
    n = len(a)
    p_le = (np.sum(a < 0) + 0.5 * np.sum(a == 0)) / n
    p_ge = (np.sum(a > 0) + 0.5 * np.sum(a == 0)) / n
    return float(min(1.0, 2.0 * min(p_le, p_ge)))


def boot_p_centered(arr: np.ndarray, pt: float) -> float:
    a = np.asarray(arr, dtype=float)
    centered = a - np.mean(a)
    return float((np.sum(np.abs(centered) >= abs(pt)) + 1.0) / (len(a) + 1.0))


def holm_adjust(pvals) -> np.ndarray:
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


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hd_p90_val(arr: np.ndarray) -> float:
    return float(mstats.hdquantiles(arr, prob=[0.90])[0]) if len(arr) >= 3 else float(np.nanpercentile(arr, 90))


def write_requirements_lock(out_path: Path) -> None:
    lines = [f"python=={sys.version.split()[0]}"]
    for dist in sorted(importlib.metadata.distributions(), key=lambda d: (d.metadata["Name"] or "").lower()):
        nm = dist.metadata["Name"]
        if nm:
            lines.append(f"{nm}=={dist.version}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.time()
    BASE = Path(os.environ.get("P09_DATA_DIR", str(Path(__file__).resolve().parent.parent))).resolve()
    R3_DIR = BASE / "results_r3"
    OUT_DIR = BASE / "results_v34"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_requirements_lock(OUT_DIR / "requirements_lock_v34.txt")

    print("[v34] Loading panel_joined.parquet & feeder_metadata_v1_1.csv ...")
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

    mod_pv_48 = sorted(list(m0_res.loc[(m0_res["pv_per_hu_start"] > pv50_0) & (m0_res["pv_per_hu_start"] < pv75_0), "feeder"].astype(int)))
    mod_pv_subs = set(m0_res.loc[m0_res["feeder"].isin(mod_pv_48), "substation"])
    low_pv_mod_tr = sorted(list(m0_res.loc[(m0_res["pv_per_hu_start"] <= pv50_0) & (~m0_res["substation"].isin(mod_pv_subs)), "feeder"].astype(int)))
    mod_pv_disjoint_sub = sorted([f for f in mod_pv_48 if int(m0_res.loc[m0_res["feeder"] == f, "substation"].iloc[0]) not in hi_pv_subs_base])
    print(f"[v34] Cohorts: Low86={len(low_pv_lso86)}, Hi49={len(hi_pv_base49)}, Mod48={len(mod_pv_48)}, ModDisjointSub={len(mod_pv_disjoint_sub)}")

    avail = set(pq.read_schema(BASE / "panel_joined.parquet").names)
    use_cols = [c for c in list(dict.fromkeys(EXTRA_COLS + CAL_WEATHER + DER_STATIC + PHYS_INTER)) if c in avail]
    panel = pd.read_parquet(BASE / "panel_joined.parquet", columns=use_cols)
    panel["hour_utc"] = pd.to_datetime(panel["hour_utc"], utc=True).astype("datetime64[ns, UTC]")
    panel["feeder"] = panel["feeder"].astype("int32")
    for c in panel.columns:
        if panel[c].dtype == "float64":
            panel[c] = panel[c].astype("float32")
    panel = panel.merge(feeder_sub_map, on="feeder", how="left")

    BDEW_G_COLS = [c for c in meta_v11.columns if c.startswith(("g0_", "g1_", "g2_", "g3_", "g4_", "g5_", "g6_"))]
    EXTRA_DSO_COLS = [c for c in ["hot_water_tanks_kW", "flow-type_heaters_kW", "public_lighting_kW", "other_consumers_kW"] if c in meta_v11.columns]
    NEW_META = [c for c in (BDEW_G_COLS + EXTRA_DSO_COLS) if c not in panel.columns]
    if NEW_META:
        m_add = meta_v11[["feeder", "date"] + NEW_META].sort_values("date").copy()
        panel = pd.merge_asof(panel.sort_values("hour_utc"), m_add, left_on="hour_utc", right_on="date", by="feeder", direction="backward").drop(columns=["date"])
        for c in NEW_META:
            panel[c] = panel[c].fillna(0.0).astype("float32")

    panel["p_min_per_hu"] = (panel["p_min_kw"] / panel["housing_safe"]).astype("float32")
    panel["bat_x_irr"] = (panel["batteries_kW"] * panel["irr_wm2"] / 1000.0).astype("float32")
    panel["day_id"] = (panel["hour_utc"].astype("int64") // (86400 * 10**9)).astype("int32")
    panel["hr_epoch"] = (panel["hour_utc"].astype("int64") // (3600 * 10**9)).astype("int32")
    panel["s_kva"] = np.sqrt(panel["p_mean_kw"].to_numpy(np.float64)**2 + panel["q_mean_kvar"].to_numpy(np.float64)**2).astype("float32")

    NON_INTER_24F = CAL_WEATHER + DER_STATIC + EXTRA_DSO_COLS
    EQUAL_30F = CAL_WEATHER + DER_STATIC + PHYS_INTER + EXTRA_DSO_COLS
    EQUAL_37F = EQUAL_30F + BDEW_G_COLS
    assert len(NON_INTER_24F) == 24 and len(EQUAL_30F) == 30 and len(EQUAL_37F) == 37

    # =========================================================================
    # PART 0: Diagnostics for Outlier Feeders & Excluded Zero-HU Commercial Feeders
    # =========================================================================
    diag_fids = sorted(list(zero_hu_t0)) + [104, 71, 101, 153]
    meta_end = meta_v11.sort_values(["feeder", "date"]).groupby("feeder", as_index=False).last().set_index("feeder")
    diag_rows = []
    for fid in diag_fids:
        pf_df = panel[panel["feeder"] == fid]
        me = meta_end.loc[fid]
        role = "ZeroHU_Commercial" if fid in zero_hu_t0 else ("Outlier_FA" if fid in (104, 71) else "Outlier_ExportP99")
        for yr in [0, 1]:
            g = pf_df[pf_df["year_idx"] == yr]
            diag_rows.append({
                "feeder": fid,
                "role": role,
                "substation_id": int(me["substation"]),
                "year_idx": yr + 1,
                "n_hrs": int(len(g)),
                "housing_units_end": int(me["housing_units_count"]),
                "ind_comm_end": int(me["industry_and_commerce_count"]),
                "pv_kw_end": float(me["PV_systems_kW"]),
                "bat_kw_end": float(me["batteries_kW"]),
                "hp_kw_end": float(me["heat_pumps_kW"]),
                "sh_kw_end": float(me["storage_heaters_kW"]),
                "ev_kw_end": float(me["EV_chargers_kW"]),
                "p_mean_kw_avg": float(g["p_mean_kw"].mean()),
                "p_min_p99_export_kw": float(np.quantile(-g["p_min_kw"].to_numpy(np.float64), 0.99)),
                "rev_hrs_lt0": int((g["p_min_kw"] < 0).sum()),
                "rev_hrs_le_m50kw": int((g["p_min_kw"] <= -50.0).sum()),
                "epa_hrs_le_m1_hu": int((g["p_min_per_hu"] <= -1.0).sum()) if me["housing_units_count"] > 0 else 0,
                "imax_p99_a": float(np.nanquantile(g["i_max_a"].to_numpy(np.float64), 0.99)),
            })
    pd.DataFrame(diag_rows).to_csv(OUT_DIR / "v34_feeder_diagnostics_outliers_comm.csv", index=False)

    df_res194 = panel[~panel["feeder"].isin(zero_hu_t0)].reset_index(drop=True)
    # Verify physical daylight fact across entire Res194: 0 Ep.A hours occur when irr_wm2 <= 0
    n_epa_res194 = int((df_res194["p_min_per_hu"] <= -1.0).sum())
    n_epa_night_res194 = int(((df_res194["p_min_per_hu"] <= -1.0) & (df_res194["irr_wm2"] <= 0.0)).sum())
    assert n_epa_night_res194 == 0, f"Unexpected nighttime Ep.A hours: {n_epa_night_res194}"

    reg_t0 = meta_asof_t0[~meta_asof_t0["feeder"].isin(zero_hu_t0)].copy()
    reg_t0["substation_id"] = reg_t0["substation"]
    reg_t0["housing_safe"] = reg_t0["housing_units_count"].clip(lower=1.0).astype("float32")
    for c in DER_STATIC + EXTRA_DSO_COLS + BDEW_G_COLS:
        reg_t0[c] = reg_t0[c].fillna(0.0).astype("float32")
    reg_t0 = reg_t0[["feeder", "substation_id", "housing_safe"] + DER_STATIC + EXTRA_DSO_COLS + BDEW_G_COLS].sort_values("feeder").reset_index(drop=True)

    # =========================================================================
    # PART 1: Transparent Year-1 Pre-Lock Audit of T0_Weighted Weight (FA33-08 / R2-M1)
    # =========================================================================
    print(f"[v34] Part 1: Year-1 5-fold LSO CV pre-lock audit (raw censored vs non-censored Q90 & Res194) ({time.time()-t0:.1f}s) ...")
    df_y1_tr = df_res194[(df_res194["year_idx"] == 0) & (df_res194["feeder"].isin(low_pv_lso86))].copy().reset_index(drop=True)
    df_y1_194 = df_res194[df_res194["year_idx"] == 0].copy().reset_index(drop=True)

    reg_y1 = meta_start[~meta_start["feeder"].isin(zero_hu_t0)].copy()
    reg_y1["substation_id"] = reg_y1["substation"]
    reg_y1["housing_safe"] = reg_y1["housing_units_count"].clip(lower=1.0).astype("float32")
    for c in DER_STATIC + EXTRA_DSO_COLS:
        reg_y1[c] = reg_y1[c].fillna(0.0).astype("float32")
    reg_y1 = reg_y1.sort_values("feeder").reset_index(drop=True)
    reg_y1_lo = reg_y1[reg_y1["feeder"].isin(low_pv_lso86)].sort_values("feeder").reset_index(drop=True)

    gkf_y1 = GroupKFold(n_splits=5)
    oof_lo_raw025, oof_lo_q90, oof_lo_p99 = {}, {}, {}
    for tr_i, va_i in gkf_y1.split(reg_y1_lo, groups=reg_y1_lo["substation_id"]):
        tr_f = set(reg_y1_lo.iloc[tr_i]["feeder"].astype(int))
        va_f = sorted(list(reg_y1_lo.iloc[va_i]["feeder"].astype(int)))
        d_tr = df_y1_tr[df_y1_tr["feeder"].isin(tr_f)].copy().reset_index(drop=True)
        m_s0 = fit_model("S0_PV_HU", d_tr, EQUAL_30F, NON_INTER_24F, "p_min_kw", seed=SEED)
        # Fold-internal 90th-percentile solar-dip threshold (zero High-PV & zero Year-2 peeking)
        eh_tr_in = -predict_model(m_s0, d_tr) / d_tr["housing_safe"].to_numpy(np.float64)
        thr_lo_q90 = float(np.quantile(eh_tr_in, 0.90))
        wcal_f = d_tr.groupby("hour_utc", as_index=False)[["month"] + CAL_WEATHER].mean().sort_values("hour_utc").reset_index(drop=True)
        for c in CAL_WEATHER:
            wcal_f[c] = wcal_f[c].astype("float32")
        sub_va = reg_y1_lo[reg_y1_lo["feeder"].isin(va_f)][["feeder", "substation_id", "housing_safe"] + DER_STATIC + EXTRA_DSO_COLS].copy()
        sub_va["_k"] = 1
        wcal_f["_k"] = 1
        grid_va = recompute_interactions(sub_va.merge(wcal_f, on="_k").drop(columns=["_k"]))
        pr_g = predict_model(m_s0, grid_va)
        eh = -pr_g / grid_va["housing_safe"].to_numpy(np.float64)
        for fid in va_f:
            mf = grid_va["feeder"].values == fid
            oof_lo_raw025[fid] = float((eh[mf] >= 0.25).sum())
            oof_lo_q90[fid] = float((eh[mf] >= thr_lo_q90).sum())
            oof_lo_p99[fid] = float(np.quantile(-pr_g[mf], 0.99))

    # Year-1 Res194 5-fold LSO CV (zero Year-2 peeking, operational 0.50 kW/HU threshold)
    res194_y1_fids = list(reg_y1["feeder"].astype(int))
    oof_194_y1_freq, oof_194_y1_p99 = {}, {}
    for tr_i, va_i in gkf_y1.split(reg_y1, groups=reg_y1["substation_id"]):
        tr_f = set(reg_y1.iloc[tr_i]["feeder"].astype(int))
        va_f = sorted(list(reg_y1.iloc[va_i]["feeder"].astype(int)))
        d_tr = df_y1_194[df_y1_194["feeder"].isin(tr_f)].copy().reset_index(drop=True)
        m_s0 = fit_model("S0_PV_HU", d_tr, EQUAL_30F, NON_INTER_24F, "p_min_kw", seed=SEED)
        wcal_f = d_tr.groupby("hour_utc", as_index=False)[["month"] + CAL_WEATHER].mean().sort_values("hour_utc").reset_index(drop=True)
        for c in CAL_WEATHER:
            wcal_f[c] = wcal_f[c].astype("float32")
        sub_va = reg_y1[reg_y1["feeder"].isin(va_f)][["feeder", "substation_id", "housing_safe"] + DER_STATIC + EXTRA_DSO_COLS].copy()
        sub_va["_k"] = 1
        wcal_f["_k"] = 1
        grid_va = recompute_interactions(sub_va.merge(wcal_f, on="_k").drop(columns=["_k"]))
        pr_g = predict_model(m_s0, grid_va)
        eh = -pr_g / grid_va["housing_safe"].to_numpy(np.float64)
        for fid in va_f:
            mf = grid_va["feeder"].values == fid
            oof_194_y1_freq[fid] = float((eh[mf] >= 0.50).sum())
            oof_194_y1_p99[fid] = float(np.quantile(-pr_g[mf], 0.99))

    def eval_y1_prelock_regime(reg_name: str, fids_pool: list[int], sub_ids_arr: np.ndarray,
                               s_freq: pd.Series, s_p99: pd.Series, s_pvkw: pd.Series,
                               y1_ev: pd.Series, y1_p99: pd.Series, budgets: list[int]) -> list[dict]:
        u_subs = sorted(set(sub_ids_arr.tolist()))
        sub_to_idx = {s: [i for i, ss in enumerate(sub_ids_arr) if ss == s] for s in u_subs}
        rng_p = np.random.default_rng(SEED)
        draws_wr = rng_p.integers(0, len(u_subs), size=(1000, len(u_subs)))
        draws_sub80 = make_sub80_draws(len(u_subs), 1000, seed=SEED)
        a_ev = y1_ev.loc[fids_pool].to_numpy(np.int64)
        a_p99 = y1_p99.loc[fids_pool].to_numpy(float)
        a_fr = s_freq.loc[fids_pool].to_numpy(float)
        a_pp99 = s_p99.loc[fids_pool].to_numpy(float)
        a_pv = s_pvkw.loc[fids_pool].to_numpy(float)
        n_nz = int((a_fr > 0.0).sum())
        rows_out = []
        for norm_mode in ["minmax", "rank"]:
            for wf in [0.00, 0.25, 0.50, 0.75, 1.00]:
                sc_full = compute_t0_weighted_series(s_freq.loc[fids_pool], s_p99.loc[fids_pool], wf, mode=norm_mode)
                for K_y1 in budgets:
                    sl_w = [fids_pool.index(f) for f in lock_topK(sc_full, K_y1)]
                    sl_c = [fids_pool.index(f) for f in lock_topK(s_pvkw.loc[fids_pool], K_y1)]
                    unm_w = [i for i in range(len(fids_pool)) if i not in set(sl_w)]
                    unm_c = [i for i in range(len(fids_pool)) if i not in set(sl_c)]
                    pt_dcap = 100.0 * (a_ev[sl_w].sum() - a_ev[sl_c].sum()) / max(1, a_ev.sum())
                    pt_dp99 = float(a_p99[unm_w].max() - a_p99[unm_c].max())

                    def run_boot(draws_mat):
                        dc, dp = np.empty(len(draws_mat)), np.empty(len(draws_mat))
                        for b in range(len(draws_mat)):
                            pl = np.array([i for si in draws_mat[b] for i in sub_to_idx[u_subs[si]]], dtype=np.int64)
                            Kb = max(1, min(len(pl) - 1, int(round(K_y1 * len(pl) / len(fids_pool)))))
                            f_sub, p_sub = a_fr[pl], a_pp99[pl]
                            if norm_mode == "minmax":
                                fn = (f_sub - f_sub.min()) / max(f_sub.max() - f_sub.min(), 1e-9)
                                pn = (p_sub - p_sub.min()) / max(p_sub.max() - p_sub.min(), 1e-9)
                            else:
                                fn = pd.Series(f_sub).rank(pct=True).to_numpy()
                                pn = pd.Series(p_sub).rank(pct=True).to_numpy()
                            sc_pl = wf * fn + (1.0 - wf) * pn
                            ord_w = np.lexsort((pl, -sc_pl))
                            ord_c = np.lexsort((pl, -a_pv[pl]))
                            sA, uA = pl[ord_w[:Kb]], pl[ord_w[Kb:]]
                            sB, uB = pl[ord_c[:Kb]], pl[ord_c[Kb:]]
                            dc[b] = 100.0 * (a_ev[sA].sum() - a_ev[sB].sum()) / max(1, a_ev[pl].sum())
                            dp[b] = float(a_p99[uA].max() - a_p99[uB].max())
                        return dc, dp

                    dc_wr, dp_wr = run_boot(draws_wr)
                    dc_s80, dp_s80 = run_boot(draws_sub80)
                    rows_out.append({
                        "prelock_regime": reg_name,
                        "n_feeders": len(fids_pool),
                        "n_nonzero_pred_freq": n_nz,
                        "norm_mode": norm_mode,
                        "w_freq": wf,
                        "w_p99": 1.0 - wf,
                        "budget_K_y1": K_y1,
                        "y1_s1_cap_delta_pp": pt_dcap,
                        "y1_worst_p99_delta_kw": pt_dp99,
                        "y1_prob_weak_2metric_dom_vs_cap": float(np.mean((dc_wr >= 0) & (dp_wr <= 0))),
                        "y1_prob_strict_2metric_dom_vs_cap": float(np.mean((dc_wr > 0) & (dp_wr < 0))),
                        "y1_prob_weak_2metric_dom_sub80": float(np.mean((dc_s80 >= 0) & (dp_s80 <= 0))),
                        "y1_prob_strict_2metric_dom_sub80": float(np.mean((dc_s80 > 0) & (dp_s80 < 0))),
                    })
        return rows_out

    s_y1_lo_pvkw = reg_y1_lo.set_index("feeder")["PV_systems_kW"].astype(float).loc[low_pv_lso86]
    y1_lo_ev05 = df_y1_tr.groupby("feeder")["p_min_per_hu"].apply(lambda s: int((s <= -0.5).sum())).loc[low_pv_lso86]
    y1_lo_ev0 = df_y1_tr.groupby("feeder")["p_min_per_hu"].apply(lambda s: int((s < 0.0).sum())).loc[low_pv_lso86]
    y1_lo_p99 = df_y1_tr.groupby("feeder")["p_min_kw"].apply(lambda s: float(np.quantile(-s.to_numpy(np.float64), 0.99))).loc[low_pv_lso86]
    y1_lo_subs = reg_y1_lo.set_index("feeder")["substation_id"].loc[low_pv_lso86].to_numpy(np.int64)

    s_y1_194_pvkw = reg_y1.set_index("feeder")["PV_systems_kW"].astype(float).loc[res194_y1_fids]
    y1_194_ev10 = df_y1_194.groupby("feeder")["p_min_per_hu"].apply(lambda s: int((s <= -1.0).sum())).loc[res194_y1_fids]
    y1_194_p99 = df_y1_194.groupby("feeder")["p_min_kw"].apply(lambda s: float(np.quantile(-s.to_numpy(np.float64), 0.99))).loc[res194_y1_fids]
    y1_194_subs = reg_y1.set_index("feeder")["substation_id"].loc[res194_y1_fids].to_numpy(np.int64)

    prelock_rows = []
    prelock_rows += eval_y1_prelock_regime(
        "LoPV86_Q90Tail_PminLt0", low_pv_lso86, y1_lo_subs,
        pd.Series(oof_lo_q90), pd.Series(oof_lo_p99), s_y1_lo_pvkw,
        y1_lo_ev0, y1_lo_p99, [15, 20, 25, 30],
    )
    prelock_rows += eval_y1_prelock_regime(
        "Res194_Y1_5Fold_0p50", res194_y1_fids, y1_194_subs,
        pd.Series(oof_194_y1_freq), pd.Series(oof_194_y1_p99), s_y1_194_pvkw,
        y1_194_ev10, y1_194_p99, [20, 40, 60, 80],
    )
    prelock_rows += eval_y1_prelock_regime(
        "LoPV86_Raw_0p25_Censored", low_pv_lso86, y1_lo_subs,
        pd.Series(oof_lo_raw025), pd.Series(oof_lo_p99), s_y1_lo_pvkw,
        y1_lo_ev05, y1_lo_p99, [15, 20, 25, 30],
    )
    df_pre = pd.DataFrame(prelock_rows)
    df_pre.to_csv(OUT_DIR / "v34_y1_t0_weight_prelock_cv.csv", index=False)

    # =========================================================================
    # PART 2: Canonical Primary 30F Pipeline (High-PV 49, Daylight-Gated Alerts)
    # =========================================================================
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
        ["feeder", "substation_id", "hour_utc", "day_id", "hr_epoch", "month", "p_mean_kw", "p_min_kw", "p_min_per_hu", "q_mean_kvar", "i_max_a", "s_kva"] + CAL_WEATHER
    ].copy()
    df_y2_49 = recompute_interactions(df_y2_49.merge(reg_t0.drop(columns=["substation_id"]), on="feeder", how="left"))
    df_y2_49["cal_week"] = ((df_y2_49["hour_utc"] - Y2_START_UTC).dt.total_seconds() // (7 * 86400)).astype("int32")
    df_y2_49["post_warmup"] = df_y2_49["cal_week"] >= 2
    df_y2_49["true_rev_hr"] = (df_y2_49["p_min_per_hu"] <= -1.0).astype("int8")
    df_y2_49 = df_y2_49.sort_values(["feeder", "hr_epoch"]).reset_index(drop=True)

    pw_m = df_y2_49["post_warmup"].values
    df_pw = df_y2_49[pw_m].copy().reset_index(drop=True)
    df_pw["block7"] = ((df_pw["cal_week"] - 2)).clip(upper=49).astype("int32")
    df_pw["block14"] = ((df_pw["cal_week"] - 2) // 2).clip(upper=24).astype("int32")
    df_pw["block28"] = ((df_pw["cal_week"] - 2) // 4).clip(upper=11).astype("int32")

    fdr_pos_full_map = df_y2_49.groupby("feeder")["true_rev_hr"].sum().to_dict()
    total_pos_full = int(df_y2_49["true_rev_hr"].sum())
    total_pos_pw = int(df_pw["true_rev_hr"].sum())
    fdr_p99_exp = df_y2_49.groupby("feeder")["p_min_kw"].apply(lambda s: float(np.quantile(-s.to_numpy(np.float64), 0.99)))
    fdr_excess_e50 = df_y2_49.groupby("feeder")["p_min_kw"].apply(lambda s: float(np.maximum(0.0, -s.to_numpy(np.float64) - 50.0).sum())).to_dict()

    true_top20_epa = set(lock_topK(pd.Series(fdr_pos_full_map), 20))
    true_top20_epb = set(lock_topK(fdr_p99_exp, 20))

    uniq_s = np.unique(df_y1_tr["substation_id"].values)
    cal_s = set(np.random.default_rng(SEED).choice(uniq_s, size=max(1, int(0.2 * len(uniq_s))), replace=False))
    cal_m = df_y1_tr["substation_id"].isin(cal_s).values
    df_fit_y1, df_cal_y1 = df_y1_tr[~cal_m], df_y1_tr[cal_m]
    neg_cal_y1 = df_cal_y1["p_min_per_hu"].to_numpy() > -1.0

    ARMS = ["Plain_LR", "Additive_LR_24F", "S0_PV_HU", "S0_PV_Bat_HU", "Direct_30F", "PV_Add_30F", "Full_Env_30F"]
    MODELS, SCORE_MAP, PRED_P99_T0, SCORES_Y2, THR_INIT, AL_CON, AL_NOM = {}, {}, {}, {}, {}, {}, {}
    SCORE_MAP["Rule_PV_kW"] = r_hi["PV_systems_kW"].astype(float)
    SCORE_MAP["Rule_PV_per_HU"] = (r_hi["PV_systems_kW"] / r_hi["housing_safe"]).astype(float)
    SCORE_MAP["Rule_PV_minus_HalfBat_per_HU"] = ((r_hi["PV_systems_kW"] - 0.5 * r_hi["batteries_kW"]).clip(lower=0.0) / r_hi["housing_safe"]).astype(float)

    print(f"[v34] Part 2: Fitting deterministic 30F models ({time.time()-t0:.1f}s) ...")
    rmse_rows = []
    trace_30f_df = None
    dl_y2_49 = df_y2_49["irr_wm2"].to_numpy() > 0.0
    for nm in ARMS:
        mdl = fit_model(nm, df_y1_tr, EQUAL_30F, NON_INTER_24F, "p_min_kw", seed=SEED)
        MODELS[nm] = mdl
        pred_kw = predict_model(mdl, df_y2_49)
        y_true_kw = df_y2_49["p_min_kw"].to_numpy(np.float64)
        rmse_all = float(np.sqrt(np.mean((y_true_kw - pred_kw) ** 2)))
        tmp_r = pd.DataFrame({"feeder": df_y2_49["feeder"].values, "err2": (y_true_kw - pred_kw) ** 2, "abs_p": np.abs(y_true_kw)})
        fdr_rmse_mean = float(np.sqrt(tmp_r.groupby("feeder")["err2"].mean()).mean())
        p95_thr = np.quantile(tmp_r["abs_p"], 0.95)
        rmse_p95 = float(np.sqrt(tmp_r.loc[tmp_r["abs_p"] >= p95_thr, "err2"].mean()))
        rmse_rows.append({"model": nm, "dual_lso_pmin_rmse_kw": rmse_all, "feeder_avg_rmse_kw": fdr_rmse_mean, "peak_p95_rmse_kw": rmse_p95})

        SCORES_Y2[nm] = -pred_kw / df_y2_49["housing_safe"].to_numpy(np.float64)
        pred_g_kw = predict_model(mdl, grid_49_y1)
        eh = -pred_g_kw / grid_49_y1["housing_safe"].to_numpy(np.float64)
        SCORE_MAP[nm] = pd.DataFrame({"feeder": grid_49_y1["feeder"].values, "rf": (eh >= 0.5).astype(int)}).groupby("feeder")["rf"].sum().astype(float)
        PRED_P99_T0[nm] = pd.DataFrame({"feeder": grid_49_y1["feeder"].values, "exp": -pred_g_kw}).groupby("feeder")["exp"].quantile(0.99).astype(float)

        mc = fit_model(nm, df_fit_y1, EQUAL_30F, NON_INTER_24F, "p_min_kw", seed=SEED)
        scc = -predict_model(mc, df_cal_y1) / df_cal_y1["housing_safe"].to_numpy(np.float64)
        THR_INIT[nm] = float(np.quantile(scc[neg_cal_y1], 0.99))

        if nm == "PV_Add_30F":
            AL_CON[nm], trace_30f_df = simulate_weekly_clock(df_y2_49, SCORES_Y2[nm], THR_INIT[nm], alpha_nom=0.005, use_aci=True, finite_ceil=True, daylight_mask=dl_y2_49, return_trace_fid=38)
        else:
            AL_CON[nm] = simulate_weekly_clock(df_y2_49, SCORES_Y2[nm], THR_INIT[nm], alpha_nom=0.005, use_aci=True, finite_ceil=True, daylight_mask=dl_y2_49)
        AL_NOM[nm] = simulate_weekly_clock(df_y2_49, SCORES_Y2[nm], THR_INIT[nm], alpha_nom=0.010, use_aci=True, finite_ceil=False, daylight_mask=dl_y2_49)

    if trace_30f_df is not None:
        trace_30f_df.to_csv(OUT_DIR / "v34_feeder38_trace_30f.csv", index=False)

    pd.DataFrame(rmse_rows).to_csv(OUT_DIR / "v34_dual_lso_30f_rmse.csv", index=False)

    # Export Engineering & Linear Regularization Audit (R1-M2, R1-M3, FA33-13)
    s0_ridge_est = MODELS["S0_PV_HU"][1]
    y_tr_lo = df_y1_tr["p_min_kw"].to_numpy(np.float64)
    y_ev_hi = df_y2_49["p_min_kw"].to_numpy(np.float64)
    eng_rows = [
        {"category": "S0_Coefficients", "item": "intercept_beta0_kw", "value": float(s0_ridge_est.intercept_), "aux1": float(len(df_y1_tr)), "aux2": float(len(low_pv_lso86))},
        {"category": "S0_Coefficients", "item": "coef_pv_x_irr_beta1", "value": float(s0_ridge_est.coef_[0]), "aux1": np.nan, "aux2": np.nan},
        {"category": "S0_Coefficients", "item": "coef_housing_units_beta4_kw_per_hu", "value": float(s0_ridge_est.coef_[1]), "aux1": np.nan, "aux2": np.nan},
    ]
    for arm_lbl, cols_use in [("S0_PV_HU", S1_PV_HU), ("Additive_LR_24F", NON_INTER_24F)]:
        Xtr = df_y1_tr[cols_use].to_numpy(np.float64)
        Xev = df_y2_49[cols_use].to_numpy(np.float64)
        for reg_tag, est in [
            ("Unscaled_Ridge_alpha10", Ridge(alpha=10.0, random_state=SEED)),
            ("Exact_OLS_alpha0", LinearRegression()),
            ("StandardScaler_Ridge_alpha10", make_pipeline(StandardScaler(), Ridge(alpha=10.0, random_state=SEED))),
        ]:
            est.fit(Xtr, y_tr_lo)
            rm = float(np.sqrt(np.mean((y_ev_hi - est.predict(Xev)) ** 2)))
            eng_rows.append({"category": "Linear_Regularization_Check", "item": f"{arm_lbl}__{reg_tag}", "value": rm, "aux1": np.nan, "aux2": np.nan})

    epa_hi = df_y2_49[df_y2_49["true_rev_hr"] == 1]
    pf_epa = np.abs(epa_hi["p_mean_kw"].to_numpy(np.float64)) / np.maximum(epa_hi["s_kva"].to_numpy(np.float64), 1e-3)
    i_amp_s = epa_hi["i_max_a"].to_numpy(np.float64) / np.maximum(epa_hi["s_kva"].to_numpy(np.float64) / (np.sqrt(3.0) * 0.400), 1.0)
    i_amp_pmin = epa_hi["i_max_a"].to_numpy(np.float64) / np.maximum(np.abs(epa_hi["p_min_kw"].to_numpy(np.float64)) / (np.sqrt(3.0) * 0.400), 1.0)
    eng_rows += [
        {"category": "EpA_PowerFactor_and_Unbalance", "item": "abs_Pmean_over_S_med_q25_q75", "value": float(np.median(pf_epa)), "aux1": float(np.percentile(pf_epa, 25)), "aux2": float(np.percentile(pf_epa, 75))},
        {"category": "EpA_PowerFactor_and_Unbalance", "item": "Imax_over_Ibal_Smean_med_q25_q75", "value": float(np.median(i_amp_s)), "aux1": float(np.percentile(i_amp_s, 25)), "aux2": float(np.percentile(i_amp_s, 75))},
        {"category": "EpA_PowerFactor_and_Unbalance", "item": "Imax_over_Ibal_Pmin_med_q25_q75", "value": float(np.median(i_amp_pmin)), "aux1": float(np.percentile(i_amp_pmin, 25)), "aux2": float(np.percentile(i_amp_pmin, 75))},
    ]

    # Construct formal T0-only multi-objective rankers from S0_PV_HU (strictly T0 inputs)
    SCORE_MAP["T0_PredP99_Only"] = compute_t0_weighted_series(SCORE_MAP["S0_PV_HU"], PRED_P99_T0["S0_PV_HU"], 0.00, "minmax")
    SCORE_MAP["T0_Weighted_25f_75p99"] = compute_t0_weighted_series(SCORE_MAP["S0_PV_HU"], PRED_P99_T0["S0_PV_HU"], 0.25, "minmax")
    SCORE_MAP["T0_Weighted_50_50"] = compute_t0_weighted_series(SCORE_MAP["S0_PV_HU"], PRED_P99_T0["S0_PV_HU"], 0.50, "minmax")
    SCORE_MAP["T0_Weighted_75f_25p99"] = compute_t0_weighted_series(SCORE_MAP["S0_PV_HU"], PRED_P99_T0["S0_PV_HU"], 0.75, "minmax")
    SCORE_MAP["T0_Rank_25f_75p99"] = compute_t0_weighted_series(SCORE_MAP["S0_PV_HU"], PRED_P99_T0["S0_PV_HU"], 0.25, "rank")

    F_MET_CON = {nm: compute_feeder_metrics_rich(df_pw, AL_CON[nm][pw_m], hi_pv_base49) for nm in ARMS}
    F_MET_NOM = {nm: compute_feeder_metrics_rich(df_pw, AL_NOM[nm][pw_m], hi_pv_base49) for nm in ARMS}

    s0_top20 = lock_topK(SCORE_MAP["S0_PV_HU"], 20)
    pva_top20 = lock_topK(SCORE_MAP["PV_Add_30F"], 20)
    fe_top20 = lock_topK(SCORE_MAP["Full_Env_30F"], 20)
    dir_top20 = lock_topK(SCORE_MAP["Direct_30F"], 20)
    pvkw_top20 = lock_topK(SCORE_MAP["Rule_PV_kW"], 20)
    pvhu_top20 = lock_topK(SCORE_MAP["Rule_PV_per_HU"], 20)
    hyb_lin_top20 = lock_hybrid(SCORE_MAP["Rule_PV_kW"], SCORE_MAP["S0_PV_HU"], 20, 0.50)
    hyb_pva_top20 = lock_hybrid(SCORE_MAP["Rule_PV_kW"], SCORE_MAP["PV_Add_30F"], 20, 0.50)
    hyb75_lin_top20 = lock_hybrid(SCORE_MAP["Rule_PV_kW"], SCORE_MAP["S0_PV_HU"], 20, 0.75)
    t0w_top20 = lock_topK(SCORE_MAP["T0_Weighted_25f_75p99"], 20)
    t0r_top20 = lock_topK(SCORE_MAP["T0_Rank_25f_75p99"], 20)
    t0p99_top20 = lock_topK(SCORE_MAP["T0_PredP99_Only"], 20)

    PIPELINES_15 = [
        ("Rule_PV_kW + Linear", pvkw_top20, "S0_PV_HU"),
        ("Rule_PV_per_HU + Linear", pvhu_top20, "S0_PV_HU"),
        ("S0_PV_HU (Own)", s0_top20, "S0_PV_HU"),
        ("Direct_30F (Own)", dir_top20, "Direct_30F"),
        ("Fixed S0_PV_HU + PV_Add_30F", s0_top20, "PV_Add_30F"),
        ("Fixed S0_PV_HU + Full_Env_30F", s0_top20, "Full_Env_30F"),
        ("PV_Add_30F (Own)", pva_top20, "PV_Add_30F"),
        ("Full_Env_30F (Own)", fe_top20, "Full_Env_30F"),
        ("Hybrid 10+10 (Cap+Lin) + Linear", hyb_lin_top20, "S0_PV_HU"),
        ("Hybrid 10+10 (Cap+Lin) + PV_Add_30F", hyb_lin_top20, "PV_Add_30F"),
        ("Hybrid 10+10 (Cap+PV_Add_30F) + PV_Add_30F", hyb_pva_top20, "PV_Add_30F"),
        ("Hybrid 15+5 (75% Cap+Lin) + Linear", hyb75_lin_top20, "S0_PV_HU"),
        ("T0_Weighted_25f_75p99 + Linear", t0w_top20, "S0_PV_HU"),
        ("T0_Rank_25f_75p99 + Linear", t0r_top20, "S0_PV_HU"),
        ("T0_PredP99_Only (0/100) + Linear", t0p99_top20, "S0_PV_HU"),
    ]
    p15_rows = []
    for pname, sl, sc_nm in PIPELINES_15:
        rc = summarize_roster_rich(F_MET_CON[sc_nm], sl, total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49, fdr_excess_e50)
        rn = summarize_roster_rich(F_MET_NOM[sc_nm], sl, total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49, fdr_excess_e50)
        p15_rows.append({
            "pipeline": pname,
            "s1_hits_epa": len(set(sl) & true_top20_epa),
            "s1_hits_epb": len(set(sl) & true_top20_epb),
            "s1_cap_full_pct": rc["s1_cap_full_pct"],
            "worst_unmon_p99_kw": rc["worst_unmon_p99_kw"],
            "top3_unmon_p99_mean_kw": rc["top3_unmon_p99_mean_kw"],
            "con_obs_fpr_pct": rc["obs_fpr_pct"],
            "con_daylight_fpr_pct": rc["daylight_fpr_pct"],
            "con_night_fp_hrs": rc["night_fp_hrs"],
            "con_dep_rec_pct": rc["dep_rec_pct"],
            "con_e2e_cap_pct": rc["e2e_cap_pct"],
            "con_e2e_hrs": rc["e2e_hrs"],
            "con_fa_mean_daywt": rc["fa_mean_daywt"],
            "con_fa_med": rc["fa_med"],
            "con_fa_p90": rc["fa_p90"],
            "con_fa_hd_p90": rc["fa_hd_p90"],
            "con_fa_top3_mean": rc["fa_top3_mean"],
            "con_fa_n_gt15d": rc["fa_n_gt15d"],
            "con_tot_fa_hrs": rc["tot_fa_hrs"],
            "con_ev_day_fp_hrs": rc["ev_day_fp_hrs"],
            "con_tot_fa_days": rc["tot_fa_days"],
            "con_tot_fa_days_nm": rc["tot_fa_days_nm"],
            "con_fa_p90_nm": rc["fa_p90_nm"],
            "nom_obs_fpr_pct": rn["obs_fpr_pct"],
            "nom_daylight_fpr_pct": rn["daylight_fpr_pct"],
            "nom_night_fp_hrs": rn["night_fp_hrs"],
            "nom_dep_rec_pct": rn["dep_rec_pct"],
            "nom_e2e_cap_pct": rn["e2e_cap_pct"],
            "nom_e2e_hrs": rn["e2e_hrs"],
            "nom_fa_mean_daywt": rn["fa_mean_daywt"],
            "nom_fa_p90": rn["fa_p90"],
            "nom_fa_hd_p90": rn["fa_hd_p90"],
            "nom_tot_fa_days": rn["tot_fa_days"],
        })
    df_p15 = pd.DataFrame(p15_rows)
    assert (df_p15["con_night_fp_hrs"] == 0).all() and (df_p15["nom_night_fp_hrs"] == 0).all(), "Non-zero night FP in primary summary!"
    df_p15.to_csv(OUT_DIR / "v34_primary_summary.csv", index=False)

    # Full Year-2 High-PV sensitivity across w_f in {0.00, 0.25, 0.50, 0.75, 1.00} x K in {8..28} (FA33-08 / R2-M1)
    y2_wf_rows = []
    for norm_mode in ["minmax", "rank"]:
        for wf in [0.00, 0.25, 0.50, 0.75, 1.00]:
            sc_wf = compute_t0_weighted_series(SCORE_MAP["S0_PV_HU"], PRED_P99_T0["S0_PV_HU"], wf, mode=norm_mode)
            for K in [8, 12, 16, 20, 24, 28]:
                sl_w = lock_topK(sc_wf, K)
                sl_c = lock_topK(SCORE_MAP["Rule_PV_kW"], K)
                rw = summarize_roster_rich(F_MET_CON["S0_PV_HU"], sl_w, total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49)
                rc = summarize_roster_rich(F_MET_CON["S0_PV_HU"], sl_c, total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49)
                y2_wf_rows.append({
                    "norm_mode": norm_mode, "w_freq": wf, "w_p99": 1.0 - wf, "budget_K": K,
                    "s1_cap_full_pct": rw["s1_cap_full_pct"], "con_e2e_cap_pct": rw["e2e_cap_pct"],
                    "cap_delta_vs_pvkw_pp": rw["e2e_cap_pct"] - rc["e2e_cap_pct"],
                    "worst_unmon_p99_kw": rw["worst_unmon_p99_kw"],
                    "p99_delta_vs_pvkw_kw": rw["worst_unmon_p99_kw"] - rc["worst_unmon_p99_kw"],
                    "con_fa_mean_daywt": rw["fa_mean_daywt"], "con_tot_fa_days": rw["tot_fa_days"],
                    "fa_days_delta_vs_pvkw": rw["tot_fa_days"] - rc["tot_fa_days"],
                })
    pd.DataFrame(y2_wf_rows).to_csv(OUT_DIR / "v34_y2_hipv49_weight_sensitivity.csv", index=False)

    # 4-cell matrix & Shapley
    c00 = summarize_roster_rich(F_MET_CON["S0_PV_HU"], s0_top20, total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49)["e2e_cap_pct"]
    c01 = summarize_roster_rich(F_MET_CON["PV_Add_30F"], s0_top20, total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49)["e2e_cap_pct"]
    c10 = summarize_roster_rich(F_MET_CON["S0_PV_HU"], pva_top20, total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49)["e2e_cap_pct"]
    c11 = summarize_roster_rich(F_MET_CON["PV_Add_30F"], pva_top20, total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49)["e2e_cap_pct"]
    c10_nom = summarize_roster_rich(F_MET_NOM["S0_PV_HU"], pva_top20, total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49)["e2e_cap_pct"]
    c10_p90 = summarize_roster_rich(F_MET_CON["S0_PV_HU"], pva_top20, total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49)["fa_p90"]
    sh_place = 0.5 * ((c10 - c00) + (c11 - c01))
    sh_score = 0.5 * ((c01 - c00) + (c11 - c10))
    pd.DataFrame([{
        "c00_s0_s0": c00, "c01_s0_pva": c01, "c10_pva_s0": c10, "c11_pva_pva": c11,
        "c10_nom_cap": c10_nom, "c10_con_fa_p90": c10_p90,
        "total_delta": c11 - c00, "shapley_placement_pp": sh_place, "shapley_scorer_pp": sh_score,
        "shapley_placement_pct": 100.0 * sh_place / (c11 - c00), "shapley_scorer_pct": 100.0 * sh_score / (c11 - c00),
    }]).to_csv(OUT_DIR / "v34_four_cell_matrix.csv", index=False)

    # Per-feeder FA ledger on Fixed S0 Top-20
    pf_rows = []
    for fid in s0_top20:
        ml, mp, mf = F_MET_CON["S0_PV_HU"][fid], F_MET_CON["PV_Add_30F"][fid], F_MET_CON["Full_Env_30F"][fid]
        pf_rows.append({
            "feeder": fid, "substation_id": int(r_hi.loc[fid, "substation_id"]), "valid_days": ml["valid_days"],
            "lin_fa_hrs": ml["fp"], "pva30_fa_hrs": mp["fp"], "fe30_fa_hrs": mf["fp"],
            "lin_fa_days": ml["fa_days"], "pva30_fa_days": mp["fa_days"], "fe30_fa_days": mf["fa_days"],
            "lin_fa_days_yr": ml["fa_rate"], "pva30_fa_days_yr": mp["fa_rate"], "fe30_fa_days_yr": mf["fa_rate"],
            "delta_pva30_vs_lin": mp["fa_rate"] - ml["fa_rate"], "delta_fe30_vs_lin": mf["fa_rate"] - ml["fa_rate"],
            "lin_ev_day_fp_hrs": ml["ev_day_fp_hrs"], "pva30_ev_day_fp_hrs": mp["ev_day_fp_hrs"], "fe30_ev_day_fp_hrs": mf["ev_day_fp_hrs"],
            "lin_fa_days_nm": ml["fa_days_nm"], "pva30_fa_days_nm": mp["fa_days_nm"], "fe30_fa_days_nm": mf["fa_days_nm"],
        })
    pd.DataFrame(pf_rows).to_csv(OUT_DIR / "v34_per_feeder_fa_fixed_s0.csv", index=False)

    # Pre-onset 1-2 h timing audit on canonical 30F
    pre_rows = []
    for nm in ["S0_PV_HU", "PV_Add_30F", "Full_Env_30F"]:
        sub_t = df_pw[df_pw["feeder"].isin(s0_top20)][["feeder", "day_id", "hr_epoch", "true_rev_hr"]].copy()
        sub_t["al"] = AL_CON[nm][pw_m][df_pw["feeder"].isin(s0_top20).values]
        ev_days = sub_t[sub_t["true_rev_hr"] == 1].groupby(["feeder", "day_id"], as_index=False)["hr_epoch"].min().rename(columns={"hr_epoch": "h_first"})
        m_ev = sub_t.merge(ev_days, on=["feeder", "day_id"], how="inner")
        m_ev["pre12"] = ((m_ev["hr_epoch"] >= m_ev["h_first"] - 2) & (m_ev["hr_epoch"] <= m_ev["h_first"] - 1) & m_ev["al"]).astype(int)
        m_ev["le2"] = ((m_ev["hr_epoch"] >= m_ev["h_first"] - 2) & (m_ev["hr_epoch"] <= m_ev["h_first"]) & m_ev["al"]).astype(int)
        d_ev = m_ev.groupby(["feeder", "day_id"], as_index=False).agg(any_pre=("pre12", "max"), any_le2=("le2", "max"))
        pre_rows.append({
            "scorer": nm, "list": "Fixed_S0_Top20", "n_event_feeder_days": int(len(d_ev)),
            "pre_1to2h_pct": 100.0 * float(d_ev["any_pre"].mean()),
            "onset_or_pre_le2h_pct": 100.0 * float(d_ev["any_le2"].mean()),
        })
    pd.DataFrame(pre_rows).to_csv(OUT_DIR / "v34_pre_onset_timing_30f.csv", index=False)

    # =========================================================================
    # PART 2B: Canonical 30F vs 37F Sensitivity Audit (Table S12, Deterministic)
    # =========================================================================
    print(f"[v34] Part 2B: Deterministic 30F vs 37F sensitivity audit (Table S12) ({time.time()-t0:.1f}s) ...")
    s12_models = {}
    for arm_37 in ["Direct_37F", "PV_Add_37F", "Full_Env_37F"]:
        mdl37 = fit_model(arm_37, df_y1_tr, EQUAL_37F, NON_INTER_24F, "p_min_kw", seed=SEED)
        pr_y2 = predict_model(mdl37, df_y2_49)
        rmse37 = float(np.sqrt(np.mean((df_y2_49["p_min_kw"].to_numpy(np.float64) - pr_y2) ** 2)))
        sc37 = -pr_y2 / df_y2_49["housing_safe"].to_numpy(np.float64)
        eh37 = -predict_model(mdl37, grid_49_y1) / grid_49_y1["housing_safe"].to_numpy(np.float64)
        smap37 = pd.DataFrame({"feeder": grid_49_y1["feeder"].values, "rf": (eh37 >= 0.5).astype(int)}).groupby("feeder")["rf"].sum().astype(float)
        mc37 = fit_model(arm_37, df_fit_y1, EQUAL_37F, NON_INTER_24F, "p_min_kw", seed=SEED)
        ti37 = float(np.quantile((-predict_model(mc37, df_cal_y1) / df_cal_y1["housing_safe"].to_numpy(np.float64))[neg_cal_y1], 0.99))
        al37_c = simulate_weekly_clock(df_y2_49, sc37, ti37, alpha_nom=0.005, use_aci=True, finite_ceil=True, daylight_mask=dl_y2_49)
        al37_n = simulate_weekly_clock(df_y2_49, sc37, ti37, alpha_nom=0.010, use_aci=True, finite_ceil=False, daylight_mask=dl_y2_49)
        s12_models[arm_37] = dict(
            rmse=rmse37, smap=smap37, top20=lock_topK(smap37, 20),
            fmet_c=compute_feeder_metrics_rich(df_pw, al37_c[pw_m], hi_pv_base49),
            fmet_n=compute_feeder_metrics_rich(df_pw, al37_n[pw_m], hi_pv_base49),
        )
    rmse_map_all = {r["model"]: r["dual_lso_pmin_rmse_kw"] for r in rmse_rows}
    for k37 in s12_models:
        rmse_map_all[k37] = s12_models[k37]["rmse"]

    S12_SPECS = [
        ("S0_PV_HU (Own, 0 g-cols)", s0_top20, "S0_PV_HU", 20),
        ("Direct_37F (Own, +g0-g6)", s12_models["Direct_37F"]["top20"], "Direct_37F", 20),
        ("Direct_30F (Own, no g0-g6)", dir_top20, "Direct_30F", len(set(dir_top20) & set(s12_models["Direct_37F"]["top20"]))),
        ("PV_Add_37F (Own, +g0-g6)", s12_models["PV_Add_37F"]["top20"], "PV_Add_37F", 20),
        ("PV_Add_30F (Own, no g0-g6)", pva_top20, "PV_Add_30F", len(set(pva_top20) & set(s12_models["PV_Add_37F"]["top20"]))),
        ("Full_Env_37F (Own, +g0-g6)", s12_models["Full_Env_37F"]["top20"], "Full_Env_37F", 20),
        ("Full_Env_30F (Own, no g0-g6)", fe_top20, "Full_Env_30F", len(set(fe_top20) & set(s12_models["Full_Env_37F"]["top20"]))),
        ("10+10 Hybrid PV_Add_37F (+g0-g6)", lock_hybrid(SCORE_MAP["Rule_PV_kW"], s12_models["PV_Add_37F"]["smap"], 20, 0.5), "PV_Add_37F", 20),
        ("10+10 Hybrid PV_Add_30F (no g0-g6)", hyb_pva_top20, "PV_Add_30F", len(set(hyb_pva_top20) & set(lock_hybrid(SCORE_MAP["Rule_PV_kW"], s12_models["PV_Add_37F"]["smap"], 20, 0.5)))),
        ("Fixed S0_PV_HU + PV_Add_37F scorer", s0_top20, "PV_Add_37F", 20),
        ("Fixed S0_PV_HU + PV_Add_30F scorer", s0_top20, "PV_Add_30F", 20),
        ("Fixed S0_PV_HU + Full_Env_37F scorer", s0_top20, "Full_Env_37F", 20),
        ("Fixed S0_PV_HU + Full_Env_30F scorer", s0_top20, "Full_Env_30F", 20),
    ]
    s12_rows = []
    for lbl, sl, sc_k, ov37 in S12_SPECS:
        fmc = s12_models[sc_k]["fmet_c"] if sc_k in s12_models else F_MET_CON[sc_k]
        fmn = s12_models[sc_k]["fmet_n"] if sc_k in s12_models else F_MET_NOM[sc_k]
        rc = summarize_roster_rich(fmc, sl, total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49)
        rn = summarize_roster_rich(fmn, sl, total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49)
        s12_rows.append({
            "pipeline": lbl, "scorer": sc_k, "dual_y1y2_rmse_kw": rmse_map_all[sc_k],
            "top20_overlap_vs_37F": ov37, "stage1_cap_pw_pct": rc["s1_cap_pw_pct"],
            "con_e2e_cap_pct": rc["e2e_cap_pct"], "nom_e2e_cap_pct": rn["e2e_cap_pct"],
            "worst_unmon_p99_kw": rc["worst_unmon_p99_kw"],
            "con_fa_days_mean_eqwt": rc["fa_mean_eqwt"], "con_fa_days_mean_daywt": rc["fa_mean_daywt"],
            "con_fa_days_p90": rc["fa_p90"], "con_tot_fa_hrs": rc["tot_fa_hrs"], "con_tot_fa_days": rc["tot_fa_days"],
        })
    pd.DataFrame(s12_rows).to_csv(OUT_DIR / "v34_no_g0g6_e2e_audit.csv", index=False)

    # =========================================================================
    # PART 3: Stage-2 Baselines (Uniform Daylight Gating, NWP vs Zero-NWP)
    # =========================================================================
    print(f"[v34] Part 3: Stage-2 baselines, astronomical clear-sky, online local reg, NWP noise & static FPR ({time.time()-t0:.1f}s) ...")
    df_y2_obs = df_y2_49[["feeder", "hour_utc", "hr_epoch", "cal_week", "month", "p_min_per_hu", "irr_wm2"]].copy()
    df_y2_obs["obs_rev_score"] = (-df_y2_obs["p_min_per_hu"]).astype("float32")
    df_y2_obs["hod"] = df_y2_obs["hour_utc"].dt.hour.astype("int8")

    lag168 = df_y2_obs[["feeder", "hr_epoch", "obs_rev_score"]].assign(hr_epoch=lambda d: d["hr_epoch"] + 168).rename(columns={"obs_rev_score": "sc_lag168"})
    lag24 = df_y2_obs[["feeder", "hr_epoch", "obs_rev_score", "irr_wm2"]].assign(hr_epoch=lambda d: d["hr_epoch"] + 24).rename(columns={"obs_rev_score": "sc_lag24", "irr_wm2": "irr_lag24"})
    lag1 = df_y2_obs[["feeder", "hr_epoch", "obs_rev_score"]].assign(hr_epoch=lambda d: d["hr_epoch"] + 1).rename(columns={"obs_rev_score": "sc_lag1"})
    wk_hod = df_y2_obs.groupby(["feeder", "cal_week", "hod"], as_index=False)["obs_rev_score"].mean().sort_values(["feeder", "hod", "cal_week"])
    wk_hod["sc_roll4wk"] = wk_hod.groupby(["feeder", "hod"])["obs_rev_score"].transform(lambda s: s.shift(1).rolling(4, min_periods=1).mean())

    df_y1_clim = df_y1_tr[["hour_utc", "month", "p_min_per_hu", "pv_per_hu"]].copy()
    df_y1_clim["hod"] = df_y1_clim["hour_utc"].dt.hour.astype("int8")
    df_y1_clim["obs_rev_nonneg"] = np.maximum(0.0, -df_y1_clim["p_min_per_hu"])
    clim_hm = df_y1_clim.groupby(["month", "hod"], as_index=False)["obs_rev_nonneg"].mean().rename(columns={"obs_rev_nonneg": "clim_base"})
    y1_mean_pvhu = float(df_y1_tr["pv_per_hu"].mean())

    df_p = df_y2_49[["feeder", "hr_epoch", "cal_week", "hour_utc", "month", "irr_wm2", "pv_per_hu"]].copy()
    df_p["hod"] = df_p["hour_utc"].dt.hour.astype("int8")
    df_p["irr_clr"] = haurwitz_clearsky_ghi(df_p["hour_utc"], lat_deg=48.5, lon_deg=9.0)
    clr_lag = df_p[["feeder", "hr_epoch", "irr_clr"]].assign(hr_epoch=lambda d: d["hr_epoch"] + 24).rename(columns={"irr_clr": "irr_clr_lag24"})
    df_p = df_p.merge(lag168, on=["feeder", "hr_epoch"], how="left")
    df_p = df_p.merge(lag24, on=["feeder", "hr_epoch"], how="left")
    df_p = df_p.merge(lag1, on=["feeder", "hr_epoch"], how="left")
    df_p = df_p.merge(clr_lag, on=["feeder", "hr_epoch"], how="left")
    df_p = df_p.merge(wk_hod[["feeder", "cal_week", "hod", "sc_roll4wk"]], on=["feeder", "cal_week", "hod"], how="left")
    df_p = df_p.merge(clim_hm, on=["month", "hod"], how="left")

    ratio_nwp = np.where(
        df_p["irr_lag24"].fillna(0).values >= 25.0,
        np.clip(df_p["irr_wm2"].values / np.maximum(df_p["irr_lag24"].fillna(25.0).values, 25.0), 0.0, 3.0),
        np.where(df_p["irr_wm2"].values >= 25.0, 1.0, 0.0),
    )
    sc_nwp24 = np.where(
        df_p["sc_lag24"].notna().values,
        np.where(df_p["sc_lag24"].fillna(0).values > 0, df_p["sc_lag24"].fillna(0).values * ratio_nwp, df_p["sc_lag24"].fillna(0).values),
        np.nan,
    )
    ratio_clr = np.where(
        df_p["irr_clr_lag24"].fillna(0).values >= 25.0,
        np.clip(df_p["irr_clr"].values / np.maximum(df_p["irr_clr_lag24"].fillna(25.0).values, 25.0), 0.0, 3.0),
        np.where(df_p["irr_clr"].values >= 25.0, 1.0, 0.0),
    )
    sc_clr24 = np.where(
        df_p["sc_lag24"].notna().values,
        np.where(
            df_p["irr_clr"].values > 0.0,
            np.where(df_p["sc_lag24"].fillna(0).values > 0, df_p["sc_lag24"].fillna(0).values * ratio_clr, df_p["sc_lag24"].fillna(0).values),
            np.minimum(df_p["sc_lag24"].fillna(0).values, 0.0),
        ),
        np.nan,
    )
    sc_clim_fixed = np.where(
        df_p["irr_wm2"].values > 1.0,
        df_p["clim_base"].fillna(0.0).values * (df_p["pv_per_hu"].values / max(y1_mean_pvhu, 1e-6)),
        0.0,
    )

    df_p["sc_nwp24"] = sc_nwp24
    df_p["sc_clr24"] = sc_clr24
    df_p["sc_clim"] = sc_clim_fixed

    val_lag168 = df_p["sc_lag168"].notna().values
    val_lag24 = df_p["sc_lag24"].notna().values
    val_nwp24 = df_p["sc_nwp24"].notna().values
    val_clr24 = df_p["sc_clr24"].notna().values
    val_lag1 = df_p["sc_lag1"].notna().values
    val_roll4wk = df_p["sc_roll4wk"].notna().values
    for col in ["sc_lag168", "sc_lag24", "sc_nwp24", "sc_clr24", "sc_lag1", "sc_roll4wk", "sc_clim"]:
        df_p[col] = df_p[col].fillna(0.0).to_numpy(np.float64)

    y1_neg_obs = (-df_cal_y1.loc[neg_cal_y1, "p_min_per_hu"]).to_numpy(np.float64)
    thr_init_pers = float(np.quantile(y1_neg_obs, 0.99))

    al_olr_con, sc_olr = simulate_online_local_reg(df_y2_49, THR_INIT["S0_PV_HU"], alpha_nom=0.005, use_aci=True, finite_ceil=True, fallback_scores=SCORES_Y2["S0_PV_HU"])
    al_olr_nom, _ = simulate_online_local_reg(df_y2_49, THR_INIT["S0_PV_HU"], alpha_nom=0.010, use_aci=True, finite_ceil=False, fallback_scores=SCORES_Y2["S0_PV_HU"])

    dl_clr_y2 = df_p["irr_clr"].values > 0.0
    PERS_SPECS = [
        ("Linear_S0", "Weather+reg (weekly)", SCORES_Y2["S0_PV_HU"], THR_INIT["S0_PV_HU"], None, dl_y2_49),
        ("PV_Add_30F", "Weather+reg (weekly)", SCORES_Y2["PV_Add_30F"], THR_INIT["PV_Add_30F"], None, dl_y2_49),
        ("Full_Env_30F", "Weather+reg (weekly)", SCORES_Y2["Full_Env_30F"], THR_INIT["Full_Env_30F"], None, dl_y2_49),
        ("Online_Local_Reg", "Feeder-local OLS (weekly)", sc_olr, THR_INIT["S0_PV_HU"], None, dl_y2_49),
        ("Climatology_HoDxMo", "Daylight Y1 HoDxMo (weekly)", df_p["sc_clim"].values, thr_init_pers, None, dl_y2_49),
        ("Persist_Lag168h", "Post-meter 7-d lag (weekly)", df_p["sc_lag168"].values, thr_init_pers, val_lag168, dl_clr_y2),
        ("Persist_Roll4Wk_Hour", "Post-meter 4-wk HoD (weekly)", df_p["sc_roll4wk"].values, thr_init_pers, val_roll4wk, dl_clr_y2),
        ("Persist_Lag24h_Daily", "Post-meter 24-h lag (weekly)", df_p["sc_lag24"].values, thr_init_pers, val_lag24, dl_clr_y2),
        ("Persist_ClearSky_24h", "Astron. clear-sky 24h (zero NWP)", df_p["sc_clr24"].values, thr_init_pers, val_clr24, dl_clr_y2),
        ("Persist_NWP_24h", "NWP-scaled 24-h persistence", df_p["sc_nwp24"].values, thr_init_pers, val_nwp24, dl_y2_49),
        ("Persist_Lag1h_UpperBound", "Post-meter 1-h lag (comm. bound)", df_p["sc_lag1"].values, thr_init_pers, val_lag1, dl_clr_y2),
    ]

    pw4_m = (df_y2_49["cal_week"] >= 4).values
    df_pw4 = df_y2_49[pw4_m].copy().reset_index(drop=True)
    total_pos_pw4 = int(df_pw4["true_rev_hr"].sum())

    pers_rows = []
    for win_nm, w_mask, df_w, tot_pos_w in [
        ("PostWarmup_Wk2plus_351d", pw_m, df_pw, total_pos_pw),
        ("StrictPost4Wk_Wk4plus_337d", pw4_m, df_pw4, total_pos_pw4),
    ]:
        s0_w_mask = df_w["feeder"].isin(s0_top20).values
        y_w_s0 = df_w.loc[s0_w_mask, "true_rev_hr"].values
        dl_w_s0 = (df_w.loc[s0_w_mask, "irr_wm2"].values > 0.0)
        for reg_nm, a_nom, f_ceil in [("Conservative_0.005_ceil", 0.005, True), ("Nominal_0.010_emp", 0.010, False)]:
            for sc_nm, clock_desc, sc_arr, ti, v_mask, dl_gate in PERS_SPECS:
                if sc_nm == "Online_Local_Reg":
                    al = al_olr_con if reg_nm == "Conservative_0.005_ceil" else al_olr_nom
                else:
                    al = simulate_weekly_clock(df_y2_49, sc_arr, ti, alpha_nom=a_nom, use_aci=True, finite_ceil=f_ceil, valid_score_mask=v_mask, daylight_mask=dl_gate)
                fmet = compute_feeder_metrics_rich(df_w, al[w_mask], s0_top20)
                res = summarize_roster_rich(fmet, s0_top20, tot_pos_w, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49)
                sc_w_s0 = sc_arr[w_mask][s0_w_mask]
                vm_w_s0 = np.ones(len(sc_w_s0), dtype=bool) if v_mask is None else v_mask[w_mask][s0_w_mask]
                auroc = float(roc_auc_score(y_w_s0[vm_w_s0], sc_w_s0[vm_w_s0]))
                auprc = float(average_precision_score(y_w_s0[vm_w_s0], sc_w_s0[vm_w_s0]))
                dl_vm = vm_w_s0 & dl_w_s0
                auprc_dl = float(average_precision_score(y_w_s0[dl_vm], sc_w_s0[dl_vm]))
                neg_s = np.sort(sc_w_s0[vm_w_s0 & (y_w_s0 == 0)])[::-1]
                thr_06 = neg_s[max(0, int(round(0.006 * len(neg_s))) - 1)]
                rec_06 = 100.0 * float((sc_w_s0[vm_w_s0 & (y_w_s0 == 1)] >= thr_06).mean())
                pers_rows.append({
                    "eval_window": win_nm, "regime": reg_nm, "scorer": sc_nm, "info_clock": clock_desc,
                    "auroc": auroc, "auprc": auprc, "auprc_daylight": auprc_dl, "pooled_rec_at_0p6pct_fpr": rec_06,
                    "obs_fpr_pct": res["obs_fpr_pct"], "daylight_fpr_pct": res["daylight_fpr_pct"],
                    "night_fp_hrs": res["night_fp_hrs"],
                    "dep_rec_pct": res["dep_rec_pct"], "e2e_cap_pct": res["e2e_cap_pct"], "e2e_hrs": res["e2e_hrs"],
                    "fa_mean_daywt": res["fa_mean_daywt"], "fa_med": res["fa_med"], "fa_p90": res["fa_p90"],
                    "fa_hd_p90": res["fa_hd_p90"], "fa_top3_mean": res["fa_top3_mean"],
                    "tot_fa_hrs": res["tot_fa_hrs"], "ev_day_fp_hrs": res["ev_day_fp_hrs"],
                    "tot_fa_days": res["tot_fa_days"], "tot_fa_days_nm": res["tot_fa_days_nm"],
                })
    df_pers = pd.DataFrame(pers_rows)
    assert (df_pers["night_fp_hrs"] == 0).all(), f"Non-zero night_fp_hrs in df_pers:\n{df_pers[df_pers['night_fp_hrs']>0]}"
    df_pers.to_csv(OUT_DIR / "v34_stage2_discrimination_and_persistence.csv", index=False)
    print("[PASS FA33-05] Uniform daylight gating verified: night_fp_hrs == 0 across ALL 11 Stage-2 scorers!")

    # Pooled AND Per-Feeder Ex-Post Static Matched-FPR (also daylight-gated!)
    sub_s0_mask = df_pw["feeder"].isin(s0_top20).values
    df_pw_s0 = df_pw[sub_s0_mask].copy().reset_index(drop=True)
    neg_s0_mask = (df_pw_s0["true_rev_hr"].values == 0)
    dl_s0_mask = (df_pw_s0["irr_wm2"].values > 0.0)
    n_neg_s0 = int(neg_s0_mask.sum())
    ex_rows = []
    for target_fpr, target_lbl in [(0.00600414, "ExPost_Static_Pooled_0.60pct_FPR"), (0.01000439, "ExPost_Static_Pooled_1.00pct_FPR")]:
        k_fp = int(round(target_fpr * n_neg_s0))
        for sc_nm in ["S0_PV_HU", "PV_Add_30F", "Full_Env_30F"]:
            sc_arr = np.where(dl_s0_mask, SCORES_Y2[sc_nm][pw_m][sub_s0_mask], -1e9)
            neg_sc = np.sort(sc_arr[neg_s0_mask])[::-1]
            thr = float(neg_sc[k_fp - 1])
            al_ex = dl_s0_mask & (sc_arr >= thr)
            fmet_ex = compute_feeder_metrics_rich(df_pw_s0, al_ex, s0_top20)
            res_ex = summarize_roster_rich(fmet_ex, s0_top20, total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49)
            ex_rows.append({
                "regime": target_lbl, "scorer": sc_nm, "obs_pooled_fpr_pct": res_ex["obs_fpr_pct"],
                "daylight_fpr_pct": res_ex["daylight_fpr_pct"], "fleet49_cap_pct": res_ex["e2e_cap_pct"],
                "dep_rec_pct": res_ex["dep_rec_pct"], "fa_mean_daywt": res_ex["fa_mean_daywt"],
                "fa_p90_days": res_ex["fa_p90"], "fa_hd_p90_days": res_ex["fa_hd_p90"],
                "fa_top3_mean": res_ex["fa_top3_mean"], "tot_fa_hrs": res_ex["tot_fa_hrs"], "tot_fa_days": res_ex["tot_fa_days"],
            })
    for sc_nm in ["S0_PV_HU", "PV_Add_30F", "Full_Env_30F"]:
        sc_arr = np.where(dl_s0_mask, SCORES_Y2[sc_nm][pw_m][sub_s0_mask], -1e9)
        al_pf = np.zeros(len(df_pw_s0), dtype=bool)
        for fid in s0_top20:
            mf = (df_pw_s0["feeder"].values == fid)
            mnf = mf & neg_s0_mask
            k_f = max(1, int(round(0.00600414 * mnf.sum())))
            thr_f = float(np.sort(sc_arr[mnf])[::-1][k_f - 1])
            al_pf[mf] = dl_s0_mask[mf] & (sc_arr[mf] >= thr_f)
        fmet_pf = compute_feeder_metrics_rich(df_pw_s0, al_pf, s0_top20)
        res_pf = summarize_roster_rich(fmet_pf, s0_top20, total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49)
        ex_rows.append({
            "regime": "ExPost_Static_PerFeeder_0.60pct_FPR", "scorer": sc_nm, "obs_pooled_fpr_pct": res_pf["obs_fpr_pct"],
            "daylight_fpr_pct": res_pf["daylight_fpr_pct"], "fleet49_cap_pct": res_pf["e2e_cap_pct"],
            "dep_rec_pct": res_pf["dep_rec_pct"], "fa_mean_daywt": res_pf["fa_mean_daywt"],
            "fa_p90_days": res_pf["fa_p90"], "fa_hd_p90_days": res_pf["fa_hd_p90"],
            "fa_top3_mean": res_pf["fa_top3_mean"], "tot_fa_hrs": res_pf["tot_fa_hrs"], "tot_fa_days": res_pf["tot_fa_days"],
        })
    pd.DataFrame(ex_rows).to_csv(OUT_DIR / "v34_expost_matched_fpr.csv", index=False)

    # Alpha-sweep frontier
    alpha_rows = []
    for a_val in [0.002, 0.003, 0.005, 0.007, 0.010, 0.015, 0.020]:
        for sc_nm, _, sc_arr, ti, v_mask, dl_gate in PERS_SPECS:
            if sc_nm in ["Persist_Roll4Wk_Hour", "Climatology_HoDxMo"]:
                continue
            if sc_nm == "Online_Local_Reg":
                al, _ = simulate_online_local_reg(df_y2_49, THR_INIT["S0_PV_HU"], alpha_nom=a_val, use_aci=True, finite_ceil=False, fallback_scores=SCORES_Y2["S0_PV_HU"])
            else:
                al = simulate_weekly_clock(df_y2_49, sc_arr, ti, alpha_nom=a_val, use_aci=True, finite_ceil=False, valid_score_mask=v_mask, daylight_mask=dl_gate)
            fmet = compute_feeder_metrics_rich(df_pw, al[pw_m], s0_top20)
            res = summarize_roster_rich(fmet, s0_top20, total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49)
            alpha_rows.append({
                "alpha_nom": a_val, "scorer": sc_nm, "obs_fpr_pct": res["obs_fpr_pct"],
                "daylight_fpr_pct": res["daylight_fpr_pct"], "e2e_cap_pct": res["e2e_cap_pct"],
                "fa_mean_daywt": res["fa_mean_daywt"], "fa_p90": res["fa_p90"], "fa_top3_mean": res["fa_top3_mean"], "tot_fa_days": res["tot_fa_days"],
            })
    pd.DataFrame(alpha_rows).to_csv(OUT_DIR / "v34_alpha_sweep_frontier.csv", index=False)

    # Day-Ahead GHI Cloud-Noise Perturbation Sensitivity (15% and 25% RMSE noise)
    noise_rows = []
    s0_pw_m = df_pw["feeder"].isin(s0_top20).values
    y_pw_s0 = df_pw.loc[s0_pw_m, "true_rev_hr"].values
    for sigma in [0.0, 0.15, 0.25]:
        seeds_use = [SEED] if sigma == 0.0 else [42, 43, 44, 45, 46]
        for sd_n in seeds_use:
            df_n = df_y2_49.copy()
            if sigma > 0.0:
                rng_n = np.random.default_rng(sd_n)
                eps = rng_n.normal(0.0, sigma, size=len(df_n))
                df_n["irr_wm2"] = np.where(df_n["irr_wm2"].values > 1.0, np.clip(df_n["irr_wm2"].values * (1.0 + eps), 0.0, 1100.0), 0.0).astype("float32")
                df_n = recompute_interactions(df_n)
            dl_n = df_n["irr_wm2"].to_numpy() > 0.0
            irr_l24_n = df_n[["feeder", "hr_epoch", "irr_wm2"]].assign(hr_epoch=lambda d: d["hr_epoch"] + 24).rename(columns={"irr_wm2": "irr_l24_n"})
            dp_n = df_n[["feeder", "hr_epoch", "irr_wm2"]].merge(irr_l24_n, on=["feeder", "hr_epoch"], how="left")
            dp_n["sc_lag24"] = df_p["sc_lag24"].values
            rat_n = np.where(dp_n["irr_l24_n"].fillna(0).values >= 25.0,
                             np.clip(dp_n["irr_wm2"].values / np.maximum(dp_n["irr_l24_n"].fillna(25.0).values, 25.0), 0.0, 3.0),
                             np.where(dp_n["irr_wm2"].values >= 25.0, 1.0, 0.0))
            sc_nwp_noisy = np.where(val_lag24, np.where(dp_n["sc_lag24"].values > 0, dp_n["sc_lag24"].values * rat_n, dp_n["sc_lag24"].values), 0.0)

            for sc_nm in ["S0_PV_HU", "PV_Add_30F", "Full_Env_30F", "Persist_NWP_24h"]:
                if sc_nm == "Persist_NWP_24h":
                    sc_y2_n = sc_nwp_noisy
                    ti_n, vm_n = thr_init_pers, val_nwp24
                else:
                    sc_y2_n = -predict_model(MODELS[sc_nm], df_n) / df_n["housing_safe"].to_numpy(np.float64)
                    ti_n, vm_n = THR_INIT[sc_nm], None
                al_n = simulate_weekly_clock(df_n, sc_y2_n, ti_n, alpha_nom=0.005, use_aci=True, finite_ceil=True, valid_score_mask=vm_n, daylight_mask=dl_n)
                fmet_n = compute_feeder_metrics_rich(df_pw, al_n[pw_m], s0_top20)
                res_n = summarize_roster_rich(fmet_n, s0_top20, total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49)
                sc_s0_n = sc_y2_n[pw_m][s0_pw_m]
                vm_s0_n = np.ones(len(sc_s0_n), dtype=bool) if vm_n is None else vm_n[pw_m][s0_pw_m]
                noise_rows.append({
                    "ghi_noise_sigma": sigma, "seed": sd_n, "scorer": sc_nm,
                    "auroc": float(roc_auc_score(y_pw_s0[vm_s0_n], sc_s0_n[vm_s0_n])),
                    "auprc": float(average_precision_score(y_pw_s0[vm_s0_n], sc_s0_n[vm_s0_n])),
                    "obs_fpr_pct": res_n["obs_fpr_pct"], "daylight_fpr_pct": res_n["daylight_fpr_pct"],
                    "e2e_cap_pct": res_n["e2e_cap_pct"],
                    "fa_mean_daywt": res_n["fa_mean_daywt"], "fa_p90": res_n["fa_p90"], "tot_fa_days": res_n["tot_fa_days"],
                })
    pd.DataFrame(noise_rows).to_csv(OUT_DIR / "v34_nwp_noise_sensitivity.csv", index=False)

    # =========================================================================
    # PART 4: Full K x rho Grid + T0 Multi-Objective + Both Cluster Bootstrap & Deduplicated 80% Subsampling
    # =========================================================================
    print(f"[v34] Part 4: Full K x rho grid, T0 multi-objective & cluster/deduplicated-80% substation resampling ({time.time()-t0:.1f}s) ...")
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
        ("T0_PredP99_Only", 0.00, "T0_PredP99_Only"),
        ("T0_Weighted_75f_25p99", 0.00, "T0_Weighted_75f_25p99"),
        ("T0_Weighted_50_50", 0.00, "T0_Weighted_50_50"),
        ("T0_Weighted_25f_75p99", 0.00, "T0_Weighted_25f_75p99"),
        ("T0_Rank_25f_75p99", 0.00, "T0_Rank_25f_75p99"),
    ]
    cb_rows = []
    for K in BUDGETS:
        for rname, rho, sec_key in ROSTER_SPECS:
            sl = lock_hybrid(SCORE_MAP["Rule_PV_kW"], SCORE_MAP[sec_key], K, rho)
            K_cap = int(round(K * rho))
            for sc_nm in ["S0_PV_HU", "PV_Add_30F", "Full_Env_30F"]:
                if sc_nm == "Full_Env_30F" and K != 20:
                    continue
                rc = summarize_roster_rich(F_MET_CON[sc_nm], sl, total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49, fdr_excess_e50)
                rn = summarize_roster_rich(F_MET_NOM[sc_nm], sl, total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49, fdr_excess_e50)
                cb_rows.append({
                    "cohort": "High_PV_49", "budget_K": K, "K_cap_reserved": K_cap, "rho_cap": rho,
                    "roster_rule": rname, "fixed_scorer": sc_nm,
                    "s1_cap_full_pct": rc["s1_cap_full_pct"],
                    "worst_unmon_p99_kw": rc["worst_unmon_p99_kw"],
                    "top3_unmon_p99_mean_kw": rc["top3_unmon_p99_mean_kw"],
                    "sum_unmon_p99_gt40_kw": rc["sum_unmon_p99_gt40_kw"],
                    "unmon_excess_energy_gt50kw_mwh": rc["unmon_excess_energy_gt50kw_mwh"],
                    "con_obs_fpr_pct": rc["obs_fpr_pct"], "con_daylight_fpr_pct": rc["daylight_fpr_pct"],
                    "con_dep_rec_pct": rc["dep_rec_pct"], "con_e2e_cap_pct": rc["e2e_cap_pct"], "con_e2e_hrs": rc["e2e_hrs"],
                    "con_fa_mean_daywt": rc["fa_mean_daywt"], "con_fa_p90_days": rc["fa_p90"], "con_fa_hd_p90_days": rc["fa_hd_p90"],
                    "con_tot_fa_days": rc["tot_fa_days"],
                    "nom_e2e_cap_pct": rn["e2e_cap_pct"], "nom_fa_mean_daywt": rn["fa_mean_daywt"], "nom_fa_p90_days": rn["fa_p90"], "nom_tot_fa_days": rn["tot_fa_days"],
                })
    pd.DataFrame(cb_rows).to_csv(OUT_DIR / "v34_cross_budget_same_scorer.csv", index=False)

    FID_LIST = hi_pv_base49
    FID_TO_IDX = {f: i for i, f in enumerate(FID_LIST)}
    FID_SUB = np.array([int(r_hi.loc[f, "substation_id"]) for f in FID_LIST])
    UNIQ_SUBS = sorted(set(FID_SUB.tolist()))
    SUB_TO_FIDS = {s: [i for i, fs in enumerate(FID_SUB) if fs == s] for s in UNIQ_SUBS}
    N_F = len(FID_LIST)
    p99_arr = np.array([fdr_p99_exp.loc[f] for f in FID_LIST], dtype=float)
    fdr_pos_pw = np.array([F_MET_CON["S0_PV_HU"][f]["pos"] for f in FID_LIST], dtype=np.int64)
    s0_freq_arr = np.array([SCORE_MAP["S0_PV_HU"].loc[f] for f in FID_LIST], dtype=float)
    s0_p99_arr = np.array([PRED_P99_T0["S0_PV_HU"].loc[f] for f in FID_LIST], dtype=float)
    pv_arr = np.array([SCORE_MAP["Rule_PV_kW"].loc[f] for f in FID_LIST], dtype=float)

    def build_block_arrays(blk_col, n_blk, al_dict):
        fb_pos = np.zeros((N_F, n_blk), dtype=np.int64)
        for i, fid in enumerate(FID_LIST):
            g = df_pw[df_pw["feeder"] == fid]
            for b in range(n_blk):
                fb_pos[i, b] = int(g.loc[g[blk_col] == b, "true_rev_hr"].sum())
        tp_f_map, tp_fb_map, fad_f_map, fad_fb_map, vd_f_map, vd_fb_map = {}, {}, {}, {}, {}, {}
        for sc_nm, al_full in al_dict.items():
            al_pw = al_full[pw_m]
            tp_f = np.zeros(N_F, dtype=np.int64)
            tp_fb = np.zeros((N_F, n_blk), dtype=np.int64)
            fad_f = np.zeros(N_F, dtype=np.int64)
            fad_fb = np.zeros((N_F, n_blk), dtype=np.int64)
            vd_f = np.zeros(N_F, dtype=np.int64)
            vd_fb = np.zeros((N_F, n_blk), dtype=np.int64)
            df_tmp = df_pw[["feeder", "day_id", blk_col, "true_rev_hr"]].copy()
            df_tmp["al"] = al_pw
            for i, fid in enumerate(FID_LIST):
                g = df_tmp[df_tmp["feeder"] == fid]
                tp_f[i] = int(((g["true_rev_hr"] == 1) & g["al"]).sum())
                dg = g.groupby(["day_id", blk_col], as_index=False).agg(any_pos=("true_rev_hr", "max"), any_al=("al", "max"))
                dg["fa"] = ((dg["any_pos"] == 0) & dg["any_al"]).astype(int)
                fad_f[i] = int(dg["fa"].sum())
                vd_f[i] = len(dg)
                for b in range(n_blk):
                    gb = g[g[blk_col] == b]
                    tp_fb[i, b] = int(((gb["true_rev_hr"] == 1) & gb["al"]).sum())
                    dgb = dg[dg[blk_col] == b]
                    fad_fb[i, b] = int(dgb["fa"].sum())
                    vd_fb[i, b] = len(dgb)
            tp_f_map[sc_nm], tp_fb_map[sc_nm] = tp_f, tp_fb
            fad_f_map[sc_nm], fad_fb_map[sc_nm] = fad_f, fad_fb
            vd_f_map[sc_nm], vd_fb_map[sc_nm] = vd_f, vd_fb
        return fb_pos, tp_f_map, tp_fb_map, fad_f_map, fad_fb_map, vd_f_map, vd_fb_map

    SC_USE = {k: AL_CON[k] for k in ["S0_PV_HU", "PV_Add_30F", "Full_Env_30F", "Direct_30F"]}
    fb14_pos, tp_f_m, tp_fb14_m, fad_f_m, fad_fb14_m, vd_f_m, vd_fb14_m = build_block_arrays("block14", 25, SC_USE)

    rng_g = np.random.default_rng(SEED)
    SUB_DRAWS_G = rng_g.integers(0, len(UNIQ_SUBS), size=(B_GRID, len(UNIQ_SUBS)))
    SUB80_DRAWS_G = make_sub80_draws(len(UNIQ_SUBS), B_GRID, seed=SEED)

    rng_c = np.random.default_rng(SEED)
    BLK14_DRAWS_C = rng_c.integers(0, 25, size=(B_CRIT, 25))
    SUB_DRAWS_C = rng_c.integers(0, len(UNIQ_SUBS), size=(B_CRIT, len(UNIQ_SUBS)))

    def dynamic_t0_scores_on_pool(pool: np.ndarray, rname: str) -> np.ndarray | None:
        if rname == "T0_PredP99_Only":
            return s0_p99_arr[pool]
        if rname in ("T0_Weighted_75f_25p99", "T0_Weighted_50_50", "T0_Weighted_25f_75p99", "T0_Rank_25f_75p99"):
            wf = 0.75 if rname == "T0_Weighted_75f_25p99" else (0.50 if rname == "T0_Weighted_50_50" else 0.25)
            f_p = s0_freq_arr[pool]
            p_p = s0_p99_arr[pool]
            if "Rank" in rname:
                fn = pd.Series(f_p).rank(pct=True, method="average").to_numpy()
                pn = pd.Series(p_p).rank(pct=True, method="average").to_numpy()
            else:
                fn = (f_p - f_p.min()) / max(f_p.max() - f_p.min(), 1e-9)
                pn = (p_p - p_p.min()) / max(p_p.max() - p_p.min(), 1e-9)
            return wf * fn + (1.0 - wf) * pn
        return None

    def pick_pool_from_idx(pool: np.ndarray, Kb: int, rho_v: float, sec_arr: np.ndarray, pool_direct_scores: np.ndarray | None = None):
        kc = int(round(Kb * rho_v))
        if kc >= Kb:
            ord_p = np.lexsort((pool, -pv_arr[pool]))
            return pool[ord_p[:Kb]], pool[ord_p[Kb:]]
        if kc <= 0:
            sc_p = pool_direct_scores if pool_direct_scores is not None else sec_arr[pool]
            ord_p = np.lexsort((pool, -sc_p))
            return pool[ord_p[:Kb]], pool[ord_p[Kb:]]
        ord_c = np.lexsort((pool, -pv_arr[pool]))
        chosen_pos = ord_c[:kc]
        rem_pos = ord_c[kc:]
        rem_pool = pool[rem_pos]
        ord_r = np.lexsort((rem_pool, -sec_arr[rem_pool]))
        return np.concatenate([pool[chosen_pos], rem_pool[ord_r[:Kb - kc]]]), rem_pool[ord_r[Kb - kc:]]

    grid_boot_rows = []
    GRID_RULES = [
        ("Hybrid_75cap_Linear", 0.75, "S0_PV_HU"),
        ("Hybrid_50cap_Linear", 0.50, "S0_PV_HU"),
        ("Hybrid_25cap_Linear", 0.25, "S0_PV_HU"),
        ("S0_PV_HU", 0.00, "S0_PV_HU"),
        ("Rule_PV_per_HU", 0.00, "Rule_PV_per_HU"),
        ("Hybrid_75cap_PVAdd30F", 0.75, "PV_Add_30F"),
        ("Hybrid_50cap_PVAdd30F", 0.50, "PV_Add_30F"),
        ("PV_Add_30F", 0.00, "PV_Add_30F"),
        ("T0_PredP99_Only", 0.00, "T0_PredP99_Only"),
        ("T0_Weighted_75f_25p99", 0.00, "T0_Weighted_75f_25p99"),
        ("T0_Weighted_50_50", 0.00, "T0_Weighted_50_50"),
        ("T0_Weighted_25f_75p99", 0.00, "T0_Weighted_25f_75p99"),
        ("T0_Rank_25f_75p99", 0.00, "T0_Rank_25f_75p99"),
    ]
    for K in BUDGETS:
        for rname, rho_v, sec_key in GRID_RULES:
            sec_arr = np.array([SCORE_MAP[sec_key].loc[f] for f in FID_LIST])
            sc_nm = "PV_Add_30F" if "PVAdd30F" in rname or rname == "PV_Add_30F" else "S0_PV_HU"
            tp_f, fad_f = tp_f_m[sc_nm], fad_f_m[sc_nm]
            is_dyn_t0 = rname in ("T0_PredP99_Only", "T0_Weighted_75f_25p99", "T0_Weighted_50_50", "T0_Weighted_25f_75p99", "T0_Rank_25f_75p99")

            def eval_grid_draws(draws_mat):
                dc, dp, df = np.empty(len(draws_mat)), np.empty(len(draws_mat)), np.empty(len(draws_mat))
                for b in range(len(draws_mat)):
                    pool = np.array([i for si in draws_mat[b] for i in SUB_TO_FIDS[UNIQ_SUBS[si]]], dtype=np.int64)
                    Nb = len(pool)
                    Kb = max(1, min(Nb - 1, int(round(K * Nb / N_F))))
                    denom = max(1, int(fdr_pos_pw[pool].sum()))
                    p_dyn = dynamic_t0_scores_on_pool(pool, rname) if is_dyn_t0 else None
                    selA, unmA = pick_pool_from_idx(pool, Kb, rho_v, sec_arr, pool_direct_scores=p_dyn)
                    selB, unmB = pick_pool_from_idx(pool, Kb, 1.0, pv_arr)
                    dc[b] = 100.0 * (tp_f[selA].sum() - tp_f[selB].sum()) / denom
                    dp[b] = float(p99_arr[unmA].max() - p99_arr[unmB].max()) if len(unmA) > 0 and len(unmB) > 0 else 0.0
                    df[b] = float(fad_f[selA].sum() - fad_f[selB].sum())
                return dc, dp, df

            d_cap, d_p99, d_fa = eval_grid_draws(SUB_DRAWS_G)
            dc_s80, dp_s80, df_s80 = eval_grid_draws(SUB80_DRAWS_G)
            grid_boot_rows.append({
                "budget_K": K, "roster_rule": rname, "rho_cap": rho_v, "fixed_scorer": sc_nm,
                "cap_delta_ci_lo": float(np.percentile(d_cap, 2.5)), "cap_delta_ci_hi": float(np.percentile(d_cap, 97.5)),
                "p99_delta_ci_lo": float(np.percentile(d_p99, 2.5)), "p99_delta_ci_hi": float(np.percentile(d_p99, 97.5)),
                "fa_delta_ci_lo": float(np.percentile(d_fa, 2.5)), "fa_delta_ci_hi": float(np.percentile(d_fa, 97.5)),
                "prob_strict_3metric_dom_vs_cap": float(np.mean((d_cap > 0) & (d_p99 < 0) & (d_fa < 0))),
                "prob_weak_3metric_dom_vs_cap": float(np.mean((d_cap >= 0) & (d_p99 <= 0) & (d_fa <= 0))),
                "prob_strict_3metric_dom_sub80": float(np.mean((dc_s80 > 0) & (dp_s80 < 0) & (df_s80 < 0))),
                "prob_weak_3metric_dom_sub80": float(np.mean((dc_s80 >= 0) & (dp_s80 <= 0) & (df_s80 <= 0))),
                "prob_cap_beats_cap": float(np.mean(d_cap > 0)),
                "prob_p99_matches_or_beats_cap": float(np.mean(d_p99 <= 0)),
            })
    pd.DataFrame(grid_boot_rows).to_csv(OUT_DIR / "v34_cross_budget_substation_bootstrap.csv", index=False)

    # Prebuild B=10,000 substation pools & multiplicities ONCE for BOTH S13 (33-row) AND S17 (15-row)
    POOLS_C = []
    FMULTS_C = np.zeros((B_CRIT, N_F), dtype=np.int64)
    DENOMS_C = np.zeros(B_CRIT, dtype=np.int64)
    for b in range(B_CRIT):
        pl = []
        for si in SUB_DRAWS_C[b]:
            fids_s = SUB_TO_FIDS[UNIQ_SUBS[si]]
            pl.extend(fids_s)
            for fi in fids_s:
                FMULTS_C[b, fi] += 1
        arr_p = np.array(pl, dtype=np.int64)
        POOLS_C.append(arr_p)
        DENOMS_C[b] = int(fdr_pos_pw[arr_p].sum())

    # 33-row S13 paired bootstrap + Harrell-Davis P90 CIs
    S13_SPECS = [
        ("Fixed_S0: PV_Add_30F vs Lin_S0", (0.0, "S0_PV_HU", "PV_Add_30F"), (0.0, "S0_PV_HU", "S0_PV_HU")),
        ("Fixed_S0: Full_Env_30F vs Lin_S0", (0.0, "S0_PV_HU", "Full_Env_30F"), (0.0, "S0_PV_HU", "S0_PV_HU")),
        ("Fixed_PVHU: PV_Add_30F vs Lin_S0", (0.0, "Rule_PV_per_HU", "PV_Add_30F"), (0.0, "Rule_PV_per_HU", "S0_PV_HU")),
        ("Fixed_PVHU: Full_Env_30F vs Lin_S0", (0.0, "Rule_PV_per_HU", "Full_Env_30F"), (0.0, "Rule_PV_per_HU", "S0_PV_HU")),
        ("Own: PV_Add_30F vs S0_PV_HU", (0.0, "PV_Add_30F", "PV_Add_30F"), (0.0, "S0_PV_HU", "S0_PV_HU")),
        ("Own: Full_Env_30F vs S0_PV_HU", (0.0, "Full_Env_30F", "Full_Env_30F"), (0.0, "S0_PV_HU", "S0_PV_HU")),
        ("Own: PV_Add_30F vs PV/HU+Lin", (0.0, "PV_Add_30F", "PV_Add_30F"), (0.0, "Rule_PV_per_HU", "S0_PV_HU")),
        ("Own: PV_Add_30F vs PV_kW+Lin", (0.0, "PV_Add_30F", "PV_Add_30F"), (1.0, "Rule_PV_kW", "S0_PV_HU")),
        ("10+10_PVAdd_30F vs 10+10_Linear", (0.5, "PV_Add_30F", "PV_Add_30F"), (0.5, "S0_PV_HU", "S0_PV_HU")),
        ("10+10_PVAdd_30F vs PV_kW (same PVAdd30F)", (0.5, "PV_Add_30F", "PV_Add_30F"), (1.0, "Rule_PV_kW", "PV_Add_30F")),
        ("10+10_Linear vs PV_kW (same S0)", (0.5, "S0_PV_HU", "S0_PV_HU"), (1.0, "Rule_PV_kW", "S0_PV_HU")),
    ]
    SCORE_ARRS = {k: np.array([SCORE_MAP[k].loc[f] for f in FID_LIST], dtype=float) for k in SCORE_MAP}
    s13_rows, hd_rows = [], []
    for cname, (rhoA, secA, scA), (rhoB, secB, scB) in S13_SPECS:
        slA = np.array([FID_TO_IDX[f] for f in lock_hybrid(SCORE_MAP["Rule_PV_kW"], SCORE_MAP[secA], 20, rhoA)], dtype=np.int64)
        slB = np.array([FID_TO_IDX[f] for f in lock_hybrid(SCORE_MAP["Rule_PV_kW"], SCORE_MAP[secB], 20, rhoB)], dtype=np.int64)
        pt_cap = 100.0 * (tp_f_m[scA][slA].sum() - tp_f_m[scB][slB].sum()) / fdr_pos_pw.sum()
        pt_fam = 365.0 * fad_f_m[scA][slA].sum() / vd_f_m[scA][slA].sum() - 365.0 * fad_f_m[scB][slB].sum() / vd_f_m[scB][slB].sum()
        rA_pt = 365.0 * fad_f_m[scA][slA] / vd_f_m[scA][slA]
        rB_pt = 365.0 * fad_f_m[scB][slB] / vd_f_m[scB][slB]
        pt_p90 = float(np.percentile(rA_pt, 90) - np.percentile(rB_pt, 90))
        pt_hd = float(hd_p90_val(rA_pt) - hd_p90_val(rB_pt))

        b_cap, b_fam, b_p90 = np.empty(B_CRIT), np.empty(B_CRIT), np.empty(B_CRIT)
        f_cap, f_fam, f_p90, f_hd = np.empty(B_CRIT), np.empty(B_CRIT), np.empty(B_CRIT), np.empty(B_CRIT)
        r_cap, r_fam, r_p90, r_hd = np.empty(B_CRIT), np.empty(B_CRIT), np.empty(B_CRIT), np.empty(B_CRIT)
        sA_arr, sB_arr = SCORE_ARRS[secA], SCORE_ARRS[secB]

        for b in range(B_CRIT):
            bi = BLK14_DRAWS_C[b]
            b_cap[b] = 100.0 * (tp_fb14_m[scA][slA][:, bi].sum() - tp_fb14_m[scB][slB][:, bi].sum()) / fb14_pos[:, bi].sum()
            vdA_b = vd_fb14_m[scA][slA][:, bi].sum(axis=1)
            vdB_b = vd_fb14_m[scB][slB][:, bi].sum(axis=1)
            faA_b = fad_fb14_m[scA][slA][:, bi].sum(axis=1)
            faB_b = fad_fb14_m[scB][slB][:, bi].sum(axis=1)
            b_fam[b] = 365.0 * faA_b.sum() / max(1, vdA_b.sum()) - 365.0 * faB_b.sum() / max(1, vdB_b.sum())
            b_p90[b] = np.percentile(365.0 * faA_b / np.maximum(1, vdA_b), 90) - np.percentile(365.0 * faB_b / np.maximum(1, vdB_b), 90)

            fm = FMULTS_C[b]
            denom = DENOMS_C[b]
            f_cap[b] = 100.0 * ((fm[slA] * tp_f_m[scA][slA]).sum() - (fm[slB] * tp_f_m[scB][slB]).sum()) / denom
            vA_s = (fm[slA] * vd_f_m[scA][slA]).sum()
            vB_s = (fm[slB] * vd_f_m[scB][slB]).sum()
            f_fam[b] = (365.0 * (fm[slA] * fad_f_m[scA][slA]).sum() / vA_s if vA_s > 0 else 0.0) - (365.0 * (fm[slB] * fad_f_m[scB][slB]).sum() / vB_s if vB_s > 0 else 0.0)
            repA = np.repeat(rA_pt, fm[slA])
            repB = np.repeat(rB_pt, fm[slB])
            f_p90[b] = (np.percentile(repA, 90) if len(repA) > 0 else 0.0) - (np.percentile(repB, 90) if len(repB) > 0 else 0.0)
            f_hd[b] = (hd_p90_val(repA) if len(repA) > 0 else 0.0) - (hd_p90_val(repB) if len(repB) > 0 else 0.0)

            pl = POOLS_C[b]
            Kb = max(1, min(len(pl) - 1, int(round(20 * len(pl) / N_F))))
            pA, _ = pick_pool_from_idx(pl, Kb, rhoA, sA_arr)
            pB, _ = pick_pool_from_idx(pl, Kb, rhoB, sB_arr)
            r_cap[b] = 100.0 * (tp_f_m[scA][pA].sum() - tp_f_m[scB][pB].sum()) / denom
            r_fam[b] = 365.0 * fad_f_m[scA][pA].sum() / vd_f_m[scA][pA].sum() - 365.0 * fad_f_m[scB][pB].sum() / vd_f_m[scB][pB].sum()
            rrA = 365.0 * fad_f_m[scA][pA] / vd_f_m[scA][pA]
            rrB = 365.0 * fad_f_m[scB][pB] / vd_f_m[scB][pB]
            r_p90[b] = np.percentile(rrA, 90) - np.percentile(rrB, 90)
            r_hd[b] = hd_p90_val(rrA) - hd_p90_val(rrB)

        for mname, pt, db, df_, dr in [
            ("capture_pp", pt_cap, b_cap, f_cap, r_cap),
            ("fa_mean_daywt", pt_fam, b_fam, f_fam, r_fam),
            ("fa_p90_days", pt_p90, b_p90, f_p90, r_p90),
        ]:
            s13_rows.append({
                "contrast": cname, "metric": mname, "point_delta": pt,
                "blk14_lo": float(np.percentile(db, 2.5)), "blk14_hi": float(np.percentile(db, 97.5)),
                "blk14_p": boot_p_ci_inversion(db), "blk14_p_cent": boot_p_centered(db, pt),
                "fixsub_lo": float(np.percentile(df_, 2.5)), "fixsub_hi": float(np.percentile(df_, 97.5)),
                "fixsub_p": boot_p_ci_inversion(df_), "fixsub_p_cent": boot_p_centered(df_, pt),
                "rerank_lo": float(np.percentile(dr, 2.5)), "rerank_hi": float(np.percentile(dr, 97.5)),
                "rerank_p": boot_p_ci_inversion(dr), "rerank_p_cent": boot_p_centered(dr, pt),
            })
        hd_rows.append({
            "contrast": cname, "point_delta_hdp90": pt_hd,
            "fixsub_lo": float(np.percentile(f_hd, 2.5)), "fixsub_hi": float(np.percentile(f_hd, 97.5)), "fixsub_p": boot_p_ci_inversion(f_hd),
            "rerank_lo": float(np.percentile(r_hd, 2.5)), "rerank_hi": float(np.percentile(r_hd, 97.5)), "rerank_p": boot_p_ci_inversion(r_hd),
        })
    df_s13 = pd.DataFrame(s13_rows)
    for col in ["blk14_p", "fixsub_p", "rerank_p", "blk14_p_cent", "fixsub_p_cent", "rerank_p_cent"]:
        df_s13[col + "_holm"] = holm_adjust(df_s13[col].values)
    df_s13.to_csv(OUT_DIR / "v34_paired_bootstrap_cis_33row.csv", index=False)
    df_hd = pd.DataFrame(hd_rows)
    df_hd["fixsub_p_holm"] = holm_adjust(df_hd["fixsub_p"].values)
    df_hd["rerank_p_holm"] = holm_adjust(df_hd["rerank_p"].values)
    df_hd.to_csv(OUT_DIR / "v34_hd_p90_key_contrasts.csv", index=False)
    print(f"[v34] S13 33-row Holm survivors (CI-inv): blk={(df_s13['blk14_p_holm']<0.05).sum()}, fix={(df_s13['fixsub_p_holm']<0.05).sum()}, rer={(df_s13['rerank_p_holm']<0.05).sum()}")

    # 15-row Same-Scorer Bootstrap using SHARED B=10,000 STREAMS
    spec_map = {x[0]: x for x in ROSTER_SPECS}
    SS_CONTRASTS = [
        (20, "PV_Add_30F", "Rule_PV_kW", "PV_Add_30F"),
        (20, "PV_Add_30F", "Rule_PV_per_HU", "PV_Add_30F"),
        (20, "PV_Add_30F", "S0_PV_HU", "PV_Add_30F"),
        (20, "S0_PV_HU", "Rule_PV_kW", "S0_PV_HU"),
        (20, "Rule_PV_per_HU", "Rule_PV_kW", "S0_PV_HU"),
        (20, "Hybrid_50cap_Linear", "Rule_PV_kW", "S0_PV_HU"),
        (20, "Hybrid_50cap_PVAdd30F", "Rule_PV_kW", "PV_Add_30F"),
        (20, "Hybrid_75cap_Linear", "Rule_PV_kW", "S0_PV_HU"),
        (20, "Hybrid_25cap_Linear", "Rule_PV_kW", "S0_PV_HU"),
        (12, "Hybrid_50cap_Linear", "Rule_PV_kW", "S0_PV_HU"),
        (12, "Hybrid_50cap_PVAdd30F", "Rule_PV_kW", "PV_Add_30F"),
        (16, "Hybrid_75cap_Linear", "Rule_PV_kW", "S0_PV_HU"),
        (16, "Hybrid_50cap_Linear", "Rule_PV_kW", "S0_PV_HU"),
        (24, "Hybrid_50cap_Linear", "Rule_PV_kW", "S0_PV_HU"),
        (24, "Hybrid_75cap_Linear", "Rule_PV_kW", "S0_PV_HU"),
    ]
    ss_rows = []
    for K, rA, rB, sc_nm in SS_CONTRASTS:
        _, rhoA, secA = spec_map[rA]
        _, rhoB, secB = spec_map[rB]
        slA = np.array([FID_TO_IDX[f] for f in lock_hybrid(SCORE_MAP["Rule_PV_kW"], SCORE_MAP[secA], K, rhoA)], dtype=np.int64)
        slB = np.array([FID_TO_IDX[f] for f in lock_hybrid(SCORE_MAP["Rule_PV_kW"], SCORE_MAP[secB], K, rhoB)], dtype=np.int64)
        tp_f, tp_fb = tp_f_m[sc_nm], tp_fb14_m[sc_nm]
        pt = 100.0 * (tp_f[slA].sum() - tp_f[slB].sum()) / fdr_pos_pw.sum()
        d_blk, d_fix, d_rer = np.empty(B_CRIT), np.empty(B_CRIT), np.empty(B_CRIT)
        secA_arr, secB_arr = SCORE_ARRS[secA], SCORE_ARRS[secB]
        for b in range(B_CRIT):
            bi = BLK14_DRAWS_C[b]
            d_blk[b] = 100.0 * (tp_fb[slA][:, bi].sum() - tp_fb[slB][:, bi].sum()) / fb14_pos[:, bi].sum()
            fm = FMULTS_C[b]
            denom = DENOMS_C[b]
            d_fix[b] = 100.0 * ((fm[slA] * tp_f[slA]).sum() - (fm[slB] * tp_f[slB]).sum()) / denom
            pl = POOLS_C[b]
            Kb = max(1, min(len(pl) - 1, int(round(K * len(pl) / N_F))))
            pA, _ = pick_pool_from_idx(pl, Kb, rhoA, secA_arr)
            pB, _ = pick_pool_from_idx(pl, Kb, rhoB, secB_arr)
            d_rer[b] = 100.0 * (tp_f[pA].sum() - tp_f[pB].sum()) / denom
        tost_lo, tost_hi = float(np.percentile(d_rer, 5.0)), float(np.percentile(d_rer, 95.0))
        ss_rows.append({
            "budget_K": K, "roster_A": rA, "roster_B": rB, "fixed_scorer": sc_nm, "point_delta_pp": pt,
            "blk14_lo": float(np.percentile(d_blk, 2.5)), "blk14_hi": float(np.percentile(d_blk, 97.5)),
            "blk14_p": boot_p_ci_inversion(d_blk), "blk14_p_cent": boot_p_centered(d_blk, pt),
            "fixsub_lo": float(np.percentile(d_fix, 2.5)), "fixsub_hi": float(np.percentile(d_fix, 97.5)),
            "fixsub_p": boot_p_ci_inversion(d_fix), "fixsub_p_cent": boot_p_centered(d_fix, pt),
            "rerank_lo": float(np.percentile(d_rer, 2.5)), "rerank_hi": float(np.percentile(d_rer, 97.5)),
            "rerank_p": boot_p_ci_inversion(d_rer), "rerank_p_cent": boot_p_centered(d_rer, pt),
            "rerank_90ci_lo": tost_lo, "rerank_90ci_hi": tost_hi, "tost_equiv_2pp": (tost_lo > -2.0) and (tost_hi < 2.0),
        })
    df_ss = pd.DataFrame(ss_rows)
    for col in ["blk14_p", "fixsub_p", "rerank_p", "blk14_p_cent", "fixsub_p_cent", "rerank_p_cent"]:
        df_ss[col + "_holm"] = holm_adjust(df_ss[col].values)
    df_ss.to_csv(OUT_DIR / "v34_same_scorer_bootstrap_cis_15row.csv", index=False)

    # Block-length sensitivity (7d, 14d, 28d) with explicit contrast labels & remainder days (R2-m3)
    blk_sens_rows = []
    for bcol, nb, lbl, rem_d in [("block7", 50, "7-day", 1), ("block14", 25, "14-day", 1), ("block28", 12, "28-day", 15)]:
        fbp, tpf, tpfb, fadf, fadfb, vdf, vdfb = build_block_arrays(bcol, nb, {"S0_PV_HU": AL_CON["S0_PV_HU"], "PV_Add_30F": AL_CON["PV_Add_30F"]})
        bdraws = np.random.default_rng(SEED).integers(0, nb, size=(B_GRID, nb))
        sl_pva = [FID_TO_IDX[f] for f in pva_top20]
        sl_cap = [FID_TO_IDX[f] for f in pvkw_top20]
        sl_s0 = [FID_TO_IDX[f] for f in s0_top20]
        dc_prim, dp90_pva = np.empty(B_GRID), np.empty(B_GRID)
        for b in range(B_GRID):
            bi = bdraws[b]
            dc_prim[b] = 100.0 * (tpfb["PV_Add_30F"][sl_pva][:, bi].sum() - tpfb["S0_PV_HU"][sl_cap][:, bi].sum()) / fbp[:, bi].sum()
            vd_b = vdfb["S0_PV_HU"][sl_s0][:, bi].sum(axis=1)
            r_lin = 365.0 * fadfb["S0_PV_HU"][sl_s0][:, bi].sum(axis=1) / np.maximum(vd_b, 1)
            r_pva = 365.0 * fadfb["PV_Add_30F"][sl_s0][:, bi].sum(axis=1) / np.maximum(vd_b, 1)
            dp90_pva[b] = np.percentile(r_pva, 90) - np.percentile(r_lin, 90)
        blk_sens_rows.append({
            "block_length": lbl, "n_blocks": nb, "last_block_extra_days": rem_d,
            "contrast_cap": "PV_Add_30F (Own) vs Rule_PV_kW + Linear (pp)",
            "prim_cap_ci_lo": float(np.percentile(dc_prim, 2.5)), "prim_cap_ci_hi": float(np.percentile(dc_prim, 97.5)),
            "contrast_p90": "Fixed S0: PV_Add_30F vs Linear S0 P90 FA (d/yr)",
            "fixed_s0_p90_ci_lo": float(np.percentile(dp90_pva, 2.5)), "fixed_s0_p90_ci_hi": float(np.percentile(dp90_pva, 97.5)),
        })
    pd.DataFrame(blk_sens_rows).to_csv(OUT_DIR / "v34_block_length_sensitivity.csv", index=False)

    # LOFO sensitivity
    target_drop_fids = [int(f) for f, v in fdr_p99_exp.items() if any(abs(v - tv) < 0.5 for tv in [89.55, 73.61, 64.74])]
    lofo_rows = []
    for drop_f in target_drop_fids:
        rem_fids = [f for f in hi_pv_base49 if f != drop_f]
        rem_pos_pw = sum(F_MET_CON["S0_PV_HU"][f]["pos"] for f in rem_fids)
        rem_pos_full = sum(fdr_pos_full_map[f] for f in rem_fids)
        for K in [8, 12, 16, 20, 24]:
            for rname, rho_v, sec_key in [("Rule_PV_kW", 1.0, "Rule_PV_kW"), ("Hybrid_75cap_Linear", 0.75, "S0_PV_HU"), ("Hybrid_50cap_Linear", 0.50, "S0_PV_HU"), ("S0_PV_HU", 0.0, "S0_PV_HU")]:
                sl = lock_hybrid(SCORE_MAP["Rule_PV_kW"].loc[rem_fids], SCORE_MAP[sec_key].loc[rem_fids], K, rho_v)
                res = summarize_roster_rich(F_MET_CON["S0_PV_HU"], sl, rem_pos_pw, rem_pos_full, fdr_pos_full_map, fdr_p99_exp, rem_fids)
                lofo_rows.append({
                    "dropped_feeder": drop_f, "dropped_p99_kw": float(fdr_p99_exp.loc[drop_f]),
                    "budget_K": K, "roster_rule": rname,
                    "worst_unmon_p99_kw": res["worst_unmon_p99_kw"], "e2e_cap_pct": res["e2e_cap_pct"], "tot_fa_days": res["tot_fa_days"],
                })
    pd.DataFrame(lofo_rows).to_csv(OUT_DIR / "v34_lofo_tail_sensitivity.csv", index=False)

    # =========================================================================
    # PART 5: 20-Seed Variance + Stage-1 Design Ablations + Mod-PV 48 (with Sub80 Deduplicated Dominance)
    # =========================================================================
    print(f"[v34] Part 5: 20-seed audit, Stage-1 ablations & Mod-PV 48 ({time.time()-t0:.1f}s) ...")
    seed_rows = []
    for sd in range(20):
        for nm in ["PV_Add_30F", "Full_Env_30F"]:
            mdl = fit_model(nm, df_y1_tr, EQUAL_30F, NON_INTER_24F, "p_min_kw", seed=sd)
            sc_y2 = -predict_model(mdl, df_y2_49) / df_y2_49["housing_safe"].to_numpy(np.float64)
            eh = -predict_model(mdl, grid_49_y1) / grid_49_y1["housing_safe"].to_numpy(np.float64)
            smap = pd.DataFrame({"feeder": grid_49_y1["feeder"].values, "rf": (eh >= 0.5).astype(int)}).groupby("feeder")["rf"].sum().astype(float)
            mc = fit_model(nm, df_fit_y1, EQUAL_30F, NON_INTER_24F, "p_min_kw", seed=sd)
            scc = -predict_model(mc, df_cal_y1) / df_cal_y1["housing_safe"].to_numpy(np.float64)
            ti = float(np.quantile(scc[neg_cal_y1], 0.99))
            al = simulate_weekly_clock(df_y2_49, sc_y2, ti, alpha_nom=0.005, use_aci=True, finite_ceil=True, daylight_mask=dl_y2_49)
            fmet = compute_feeder_metrics_rich(df_pw, al[pw_m], hi_pv_base49)
            sl_own = lock_topK(smap, 20)
            r_own = summarize_roster_rich(fmet, sl_own, total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49)
            r_s0 = summarize_roster_rich(fmet, s0_top20, total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49)
            r_pvhu = summarize_roster_rich(fmet, pvhu_top20, total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49)
            seed_rows.append({
                "seed": sd, "model": nm,
                "own_cap_pct": r_own["e2e_cap_pct"], "fixed_s0_cap_pct": r_s0["e2e_cap_pct"], "fixed_pvhu_cap_pct": r_pvhu["e2e_cap_pct"],
                "same_scorer_delta_vs_s0_pp": r_own["e2e_cap_pct"] - r_s0["e2e_cap_pct"],
                "same_scorer_delta_vs_pvhu_pp": r_own["e2e_cap_pct"] - r_pvhu["e2e_cap_pct"],
                "fixed_s0_fa_p90": r_s0["fa_p90"], "fixed_s0_tot_fa_days": r_s0["tot_fa_days"],
            })
    pd.DataFrame(seed_rows).to_csv(OUT_DIR / "v34_seed_variance_20seeds.csv", index=False)

    # Stage-1 design ablations
    abl_rows = []
    df_y1_49_w = df_res194[(df_res194["year_idx"] == 0) & (df_res194["feeder"].isin(hi_pv_base49))][["feeder", "hour_utc", "month"] + CAL_WEATHER].copy()
    grid_49_y1_local = recompute_interactions(df_y1_49_w.merge(reg_t0, on="feeder", how="left"))
    loc_scores = {}
    for nm in ["S0_PV_HU", "PV_Add_30F"]:
        eh_loc = -predict_model(MODELS[nm], grid_49_y1_local) / grid_49_y1_local["housing_safe"].to_numpy(np.float64)
        loc_scores[nm] = pd.DataFrame({"feeder": grid_49_y1_local["feeder"].values, "rf": (eh_loc >= 0.5).astype(int)}).groupby("feeder")["rf"].sum().astype(float)
    tau_avg = float(kendalltau(SCORE_MAP["S0_PV_HU"].loc[hi_pv_base49], SCORE_MAP["Rule_PV_per_HU"].loc[hi_pv_base49]).statistic)
    tau_loc = float(kendalltau(loc_scores["S0_PV_HU"].loc[hi_pv_base49], SCORE_MAP["Rule_PV_per_HU"].loc[hi_pv_base49]).statistic)
    cap_s0_loc = summarize_roster_rich(F_MET_CON["PV_Add_30F"], lock_topK(loc_scores["S0_PV_HU"], 20), total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49)["e2e_cap_pct"]
    cap_pva_loc = summarize_roster_rich(F_MET_CON["PV_Add_30F"], lock_topK(loc_scores["PV_Add_30F"], 20), total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49)["e2e_cap_pct"]
    abl_rows.append({"ablation": "Weather_Calendar", "variant": "Averaged_Y1_Cal", "fixed_pva_cap_pct": c01, "secondary_cap_pct": c11, "delta_pp": c11 - c01, "aux_name": "Kendall_tau_vs_PVHU", "aux_val": tau_avg})
    abl_rows.append({"ablation": "Weather_Calendar", "variant": "Local_Substation_Y1_Cal", "fixed_pva_cap_pct": cap_s0_loc, "secondary_cap_pct": cap_pva_loc, "delta_pp": cap_pva_loc - cap_s0_loc, "aux_name": "Kendall_tau_vs_PVHU", "aux_val": tau_loc})

    for v_nm, s_key in [
        ("Plain_LR_3F", "Plain_LR"),
        ("Additive_LR_24F", "Additive_LR_24F"),
        ("S0_PV_HU_Bilinear", "S0_PV_HU"),
        ("S0_PV_Bat_HU_Battery", "S0_PV_Bat_HU"),
        ("Rule_PV_minus_HalfBat_per_HU", "Rule_PV_minus_HalfBat_per_HU"),
    ]:
        sl_v = lock_topK(SCORE_MAP[s_key], 20)
        r_v = summarize_roster_rich(F_MET_CON["PV_Add_30F"], sl_v, total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49)
        r_own_v = summarize_roster_rich(F_MET_CON[s_key], sl_v, total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49) if s_key in F_MET_CON else r_v
        abl_rows.append({
            "ablation": "Linear_and_Battery", "variant": v_nm,
            "fixed_pva_cap_pct": r_v["e2e_cap_pct"], "secondary_cap_pct": r_own_v["e2e_cap_pct"],
            "delta_pp": c11 - r_v["e2e_cap_pct"],
            "aux_name": "Worst_Unmon_P99_kW", "aux_val": r_v["worst_unmon_p99_kw"],
        })

    eh_s0_g = -predict_model(MODELS["S0_PV_HU"], grid_49_y1) / grid_49_y1["housing_safe"].to_numpy(np.float64)
    eh_pva_g = -predict_model(MODELS["PV_Add_30F"], grid_49_y1) / grid_49_y1["housing_safe"].to_numpy(np.float64)
    for s1_t in [0.25, 0.50, 0.75, 1.00]:
        s_s0 = pd.DataFrame({"feeder": grid_49_y1["feeder"].values, "rf": (eh_s0_g >= s1_t).astype(int)}).groupby("feeder")["rf"].sum().astype(float)
        s_pva = pd.DataFrame({"feeder": grid_49_y1["feeder"].values, "rf": (eh_pva_g >= s1_t).astype(int)}).groupby("feeder")["rf"].sum().astype(float)
        c_s0 = summarize_roster_rich(F_MET_CON["PV_Add_30F"], lock_topK(s_s0, 20), total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49)["e2e_cap_pct"]
        c_pva = summarize_roster_rich(F_MET_CON["PV_Add_30F"], lock_topK(s_pva, 20), total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49)["e2e_cap_pct"]
        abl_rows.append({
            "ablation": "Stage1_Cutoff_Sweep", "variant": f"s1_thr={s1_t:.2f}",
            "fixed_pva_cap_pct": c_s0, "secondary_cap_pct": c_pva, "delta_pp": c_pva - c_s0,
            "aux_name": "Kendall_tau_S0_vs_PVA", "aux_val": float(kendalltau(s_s0.loc[hi_pv_base49], s_pva.loc[hi_pv_base49]).statistic),
        })

    for ep_t in [-0.50, -0.75, -1.00, -1.50]:
        df_ep = df_y2_49.copy()
        df_ep["true_rev_hr"] = (df_ep["p_min_per_hu"] <= ep_t).astype("int8")
        df_ep_pw = df_ep[pw_m].copy().reset_index(drop=True)
        tot_ep_pw, tot_ep_full = int(df_ep_pw["true_rev_hr"].sum()), int(df_ep["true_rev_hr"].sum())
        fpos_ep = df_ep.groupby("feeder")["true_rev_hr"].sum().to_dict()
        neg_c_ep = df_cal_y1["p_min_per_hu"].to_numpy() > ep_t
        ti_pva_ep = float(np.quantile((-predict_model(fit_model("PV_Add_30F", df_fit_y1, EQUAL_30F, NON_INTER_24F, "p_min_kw"), df_cal_y1) / df_cal_y1["housing_safe"].to_numpy(np.float64))[neg_c_ep], 0.99))
        al_ep = simulate_weekly_clock(df_ep, SCORES_Y2["PV_Add_30F"], ti_pva_ep, alpha_nom=0.005, use_aci=True, finite_ceil=True, daylight_mask=dl_y2_49)
        fmet_ep = compute_feeder_metrics_rich(df_ep_pw, al_ep[pw_m], hi_pv_base49)
        c_pva_ep = summarize_roster_rich(fmet_ep, pva_top20, tot_ep_pw, tot_ep_full, fpos_ep, fdr_p99_exp, hi_pv_base49)["e2e_cap_pct"]
        c_s0_ep = summarize_roster_rich(fmet_ep, s0_top20, tot_ep_pw, tot_ep_full, fpos_ep, fdr_p99_exp, hi_pv_base49)["e2e_cap_pct"]
        c_cap_ep = summarize_roster_rich(fmet_ep, pvkw_top20, tot_ep_pw, tot_ep_full, fpos_ep, fdr_p99_exp, hi_pv_base49)["e2e_cap_pct"]
        abl_rows.append({
            "ablation": "EpA_Threshold_Sweep", "variant": f"EpA<={ep_t:.2f} (prev={100*tot_ep_full/len(df_ep):.1f}%)",
            "fixed_pva_cap_pct": c_s0_ep, "secondary_cap_pct": c_pva_ep, "delta_pp": c_pva_ep - c_s0_ep,
            "aux_name": "PV_kW_Cap_pct", "aux_val": c_cap_ep,
        })
    pd.DataFrame(abl_rows).to_csv(OUT_DIR / "v34_stage1_ablations.csv", index=False)

    # Moderate-PV 48 + Disjoint-Sub 31 (with both Cluster Bootstrap & Deduplicated 80% Subsampling)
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
        ["feeder", "substation_id", "hour_utc", "day_id", "hr_epoch", "month", "p_min_kw", "p_min_per_hu"] + CAL_WEATHER
    ].copy()
    df_y2_mod = recompute_interactions(df_y2_mod.merge(reg_t0.drop(columns=["substation_id"]), on="feeder", how="left"))
    df_y2_mod["cal_week"] = ((df_y2_mod["hour_utc"] - Y2_START_UTC).dt.total_seconds() // (7 * 86400)).astype("int32")
    df_y2_mod["post_warmup"] = df_y2_mod["cal_week"] >= 2
    df_y2_mod = df_y2_mod.sort_values(["feeder", "hr_epoch"]).reset_index(drop=True)
    dl_y2_mod = df_y2_mod["irr_wm2"].to_numpy() > 0.0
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
        neg_cal_m = df_cal_m["p_min_per_hu"].to_numpy() > thr_kw_hu
        sm_mod = {"Rule_PV_kW": r_mod["PV_systems_kW"].astype(float), "Rule_PV_per_HU": (r_mod["PV_systems_kW"] / r_mod["housing_safe"]).astype(float)}
        p99_mod_t0 = {}
        fmet_m = {}
        for nm in ["S0_PV_HU", "PV_Add_30F"]:
            mdl = fit_model(nm, df_y1_mod, EQUAL_30F, NON_INTER_24F, "p_min_kw", seed=SEED)
            sc_y2 = -predict_model(mdl, df_y2_mod) / df_y2_mod["housing_safe"].to_numpy(np.float64)
            pr_g = predict_model(mdl, grid_mod_y1)
            eh = -pr_g / grid_mod_y1["housing_safe"].to_numpy(np.float64)
            sm_mod[nm] = pd.DataFrame({"feeder": grid_mod_y1["feeder"].values, "rf": (eh >= s1_thr).astype(int)}).groupby("feeder")["rf"].sum().astype(float)
            p99_mod_t0[nm] = pd.DataFrame({"feeder": grid_mod_y1["feeder"].values, "exp": -pr_g}).groupby("feeder")["exp"].quantile(0.99).astype(float)
            mc = fit_model(nm, df_fit_m, EQUAL_30F, NON_INTER_24F, "p_min_kw", seed=SEED)
            scc = -predict_model(mc, df_cal_m) / df_cal_m["housing_safe"].to_numpy(np.float64)
            al = simulate_weekly_clock(df_y2_mod, sc_y2, float(np.quantile(scc[neg_cal_m], 0.99)), alpha_nom=0.005, use_aci=True, finite_ceil=True, daylight_mask=dl_y2_mod)
            fmet_m[nm] = compute_feeder_metrics_rich(df_pw_m, al[pw_mm], mod_pv_48)

        for cohort_tag, fids_use, budgets_use in [("ModPV_All48", mod_pv_48, [12, 16, 20, 24]), ("ModPV_DisjointSub", mod_pv_disjoint_sub, [12, 16])]:
            sm_mod_c = dict(sm_mod)
            f_c = sm_mod["S0_PV_HU"].loc[fids_use]
            p_c = p99_mod_t0["S0_PV_HU"].loc[fids_use]
            sm_mod_c["T0_PredP99_Only"] = compute_t0_weighted_series(f_c, p_c, 0.00, "minmax")
            sm_mod_c["T0_Weighted_25f_75p99"] = compute_t0_weighted_series(f_c, p_c, 0.25, "minmax")
            sm_mod_c["T0_Rank_25f_75p99"] = compute_t0_weighted_series(f_c, p_c, 0.25, "rank")

            tot_pos_full_c = int(df_y2_mod[df_y2_mod["feeder"].isin(fids_use)]["true_rev_hr"].sum())
            tot_pos_pw_c = int(df_pw_m[df_pw_m["feeder"].isin(fids_use)]["true_rev_hr"].sum())
            fdr_pos_full_c = df_y2_mod[df_y2_mod["feeder"].isin(fids_use)].groupby("feeder")["true_rev_hr"].sum().to_dict()

            sub_c_ids = np.array([int(r_mod.loc[f, "substation_id"]) for f in fids_use])
            u_sub_c = sorted(set(sub_c_ids.tolist()))
            sub_c_to_idx = {s: [i for i, ss in enumerate(sub_c_ids) if ss == s] for s in u_sub_c}
            draws_c = np.random.default_rng(SEED).integers(0, len(u_sub_c), size=(1000, len(u_sub_c)))
            draws_c_sub80 = make_sub80_draws(len(u_sub_c), 1000, seed=SEED)
            c_tp = np.array([fmet_m["S0_PV_HU"][f]["tp"] for f in fids_use], dtype=np.int64)
            c_pos = np.array([fmet_m["S0_PV_HU"][f]["pos"] for f in fids_use], dtype=np.int64)
            c_fad = np.array([fmet_m["S0_PV_HU"][f]["fa_days"] for f in fids_use], dtype=np.int64)
            c_p99 = np.array([fdr_p99_mod.loc[f] for f in fids_use], dtype=float)
            c_pv = np.array([sm_mod_c["Rule_PV_kW"].loc[f] for f in fids_use], dtype=float)
            c_fc = np.array([f_c.loc[f] for f in fids_use], dtype=float)
            c_pc = np.array([p_c.loc[f] for f in fids_use], dtype=float)

            for K in budgets_use:
                for rname, rho, sec_key in [
                    ("Rule_PV_kW", 1.0, "Rule_PV_kW"),
                    ("Hybrid_75cap_Linear", 0.75, "S0_PV_HU"),
                    ("Hybrid_50cap_Linear", 0.50, "S0_PV_HU"),
                    ("S0_PV_HU", 0.0, "S0_PV_HU"),
                    ("PV_Add_30F", 0.0, "PV_Add_30F"),
                    ("T0_PredP99_Only", 0.0, "T0_PredP99_Only"),
                    ("T0_Weighted_25f_75p99", 0.0, "T0_Weighted_25f_75p99"),
                    ("T0_Rank_25f_75p99", 0.0, "T0_Rank_25f_75p99"),
                ]:
                    sl = lock_hybrid(sm_mod_c["Rule_PV_kW"].loc[fids_use], sm_mod_c[sec_key].loc[fids_use], K, rho)
                    res = summarize_roster_rich(fmet_m["S0_PV_HU"], sl, tot_pos_pw_c, tot_pos_full_c, fdr_pos_full_c, fdr_p99_mod, fids_use)
                    p_weak, p_weak_s80 = np.nan, np.nan
                    if rname != "Rule_PV_kW":
                        s_arr = np.array([sm_mod_c[sec_key].loc[f] for f in fids_use], dtype=float)

                        def eval_mod_draws(dmat):
                            dc_m, dp_m, df_m = np.empty(len(dmat)), np.empty(len(dmat)), np.empty(len(dmat))
                            for b in range(len(dmat)):
                                pl = np.array([i for si in dmat[b] for i in sub_c_to_idx[u_sub_c[si]]], dtype=np.int64)
                                Kb = max(1, min(len(pl) - 1, int(round(K * len(pl) / len(fids_use)))))
                                kc = int(round(Kb * rho))
                                ord_c = np.lexsort((pl, -c_pv[pl]))
                                sB, uB = pl[ord_c[:Kb]], pl[ord_c[Kb:]]
                                if kc >= Kb:
                                    sA, uA = sB, uB
                                elif kc <= 0:
                                    if rname == "T0_PredP99_Only":
                                        sc_p = c_pc[pl]
                                    elif rname in ("T0_Weighted_25f_75p99", "T0_Rank_25f_75p99"):
                                        fp_p, pp_p = c_fc[pl], c_pc[pl]
                                        if "Rank" in rname:
                                            fn_ = pd.Series(fp_p).rank(pct=True).to_numpy()
                                            pn_ = pd.Series(pp_p).rank(pct=True).to_numpy()
                                        else:
                                            fn_ = (fp_p - fp_p.min()) / max(fp_p.max() - fp_p.min(), 1e-9)
                                            pn_ = (pp_p - pp_p.min()) / max(pp_p.max() - pp_p.min(), 1e-9)
                                        sc_p = 0.25 * fn_ + 0.75 * pn_
                                    else:
                                        sc_p = s_arr[pl]
                                    ord_a = np.lexsort((pl, -sc_p))
                                    sA, uA = pl[ord_a[:Kb]], pl[ord_a[Kb:]]
                                else:
                                    rem_p = pl[ord_c[kc:]]
                                    ord_r = np.lexsort((rem_p, -s_arr[rem_p]))
                                    sA = np.concatenate([pl[ord_c[:kc]], rem_p[ord_r[:Kb - kc]]])
                                    uA = rem_p[ord_r[Kb - kc:]]
                                den_c = max(1, int(c_pos[pl].sum()))
                                dc_m[b] = 100.0 * (c_tp[sA].sum() - c_tp[sB].sum()) / den_c
                                dp_m[b] = float(c_p99[uA].max() - c_p99[uB].max()) if len(uA) > 0 and len(uB) > 0 else 0.0
                                df_m[b] = float(c_fad[sA].sum() - c_fad[sB].sum())
                            return float(np.mean((dc_m >= 0) & (dp_m <= 0) & (df_m <= 0)))

                        p_weak = eval_mod_draws(draws_c)
                        p_weak_s80 = eval_mod_draws(draws_c_sub80)
                    mod_rows.append({
                        "cohort": cohort_tag, "n_feeders": len(fids_use), "endpoint": ep_name, "budget_K": K, "rho_cap": rho, "roster_rule": rname,
                        "worst_unmon_p99_kw": res["worst_unmon_p99_kw"], "con_e2e_cap_pct": res["e2e_cap_pct"],
                        "con_fa_mean_daywt": res["fa_mean_daywt"], "con_fa_p90_days": res["fa_p90"], "con_tot_fa_days": res["tot_fa_days"],
                        "prob_weak_3metric_dom_vs_cap": p_weak,
                        "prob_weak_3metric_dom_sub80": p_weak_s80,
                    })
    pd.DataFrame(mod_rows).to_csv(OUT_DIR / "v34_modpv48_cross_budget.csv", index=False)

    # Valid-day coverage sensitivity
    vd_rows = []
    for reg_nm, al_dict in [("Conservative_0.005_ceil", AL_CON), ("Nominal_0.010_emp", AL_NOM)]:
        for min_h in [1, 12, 18, 24]:
            for excl_low_cov in [False, True]:
                for sc_nm in ["S0_PV_HU", "PV_Add_30F", "Full_Env_30F"]:
                    fmet = compute_feeder_metrics_rich(df_pw, al_dict[sc_nm][pw_m], s0_top20, min_hrs_per_day=min_h)
                    used_sl = [f for f in s0_top20 if (not excl_low_cov) or (fmet[f]["valid_days"] >= int(0.95 * 351))]
                    res = summarize_roster_rich(fmet, used_sl, total_pos_pw, total_pos_full, fdr_pos_full_map, fdr_p99_exp, hi_pv_base49)
                    vd_rows.append({
                        "regime": reg_nm, "min_valid_hrs_per_day": min_h, "require_95pct_valid_days": excl_low_cov,
                        "n_feeders_included": len(used_sl), "scorer": sc_nm, "tot_valid_days": res["tot_valid_days"],
                        "tot_fa_days": res["tot_fa_days"], "fa_mean_daywt": res["fa_mean_daywt"], "fa_med": res["fa_med"], "fa_p90": res["fa_p90"],
                    })
    pd.DataFrame(vd_rows).to_csv(OUT_DIR / "v34_valid_day_sensitivity.csv", index=False)

    # =========================================================================
    # PART 6: Direct Stage-1 Audit on I_max, Apparent Power S, Hourly P_mean & Substation Aggregation
    # =========================================================================
    print(f"[v34] Part 6: Stage-1 I_max / S / P_mean / Substation Aggregation audit ({time.time()-t0:.1f}s) ...")
    mdl_imax = fit_model("PV_Add_30F", df_y1_tr, EQUAL_30F, NON_INTER_24F, "i_max_a", seed=SEED)
    q95_imax_y1 = float(np.quantile(df_y1_tr["i_max_a"].to_numpy(np.float64), 0.95))
    pr_imax_g = predict_model(mdl_imax, grid_49_y1)
    SCORE_MAP["PV_Add_30F_ImaxTarget"] = pd.DataFrame({"feeder": grid_49_y1["feeder"].values, "hi": (pr_imax_g >= q95_imax_y1).astype(int)}).groupby("feeder")["hi"].sum().astype(float)

    q95_imax_y2_49 = float(np.quantile(df_y2_49["i_max_a"].to_numpy(np.float64), 0.95))
    q95_s_y2_49 = float(np.quantile(df_y2_49["s_kva"].to_numpy(np.float64), 0.95))
    df_y2_49["ep_pmean_m05"] = (df_y2_49["p_mean_kw"] / df_y2_49["housing_safe"] <= -0.5).astype("int8")
    df_y2_49["ep_imax_top5"] = (df_y2_49["i_max_a"] >= q95_imax_y2_49).astype("int8")
    df_y2_49["ep_imax_rev_top5"] = ((df_y2_49["i_max_a"] >= q95_imax_y2_49) & (df_y2_49["p_mean_kw"] < 0.0)).astype("int8")
    df_y2_49["ep_s_top5"] = (df_y2_49["s_kva"] >= q95_s_y2_49).astype("int8")
    df_y2_49["ep_s_rev_top5"] = ((df_y2_49["s_kva"] >= q95_s_y2_49) & (df_y2_49["p_mean_kw"] < 0.0)).astype("int8")

    f_ep_sums = df_y2_49.groupby("feeder")[["true_rev_hr", "ep_pmean_m05", "ep_imax_top5", "ep_imax_rev_top5", "ep_s_top5", "ep_s_rev_top5"]].sum()
    f_imax_p99 = df_y2_49.groupby("feeder")["i_max_a"].apply(lambda s: float(np.quantile(s.to_numpy(np.float64), 0.99)))
    f_s_p99 = df_y2_49.groupby("feeder")["s_kva"].apply(lambda s: float(np.quantile(s.to_numpy(np.float64), 0.99)))

    top_imax_fid = int(f_imax_p99.idxmax())
    g_top_imax = df_y2_49[df_y2_49["feeder"] == top_imax_fid]
    top1_imax_mask = g_top_imax["i_max_a"] >= float(f_imax_p99.loc[top_imax_fid])
    eng_rows.append({
        "category": "Worst_Unmonitored_Imax_Feeder",
        "item": f"feeder_{top_imax_fid}_winter_share_and_rev_share",
        "value": float(f_imax_p99.loc[top_imax_fid]),
        "aux1": float(g_top_imax.loc[top1_imax_mask, "month"].isin([11, 12, 1, 2]).mean()),
        "aux2": float((g_top_imax.loc[top1_imax_mask, "p_min_kw"] < 0.0).mean()),
    })

    ep_audit_rows = []
    for rname, rho, sec_key in [
        ("Rule_PV_kW", 1.00, "Rule_PV_kW"),
        ("Rule_PV_per_HU", 0.00, "Rule_PV_per_HU"),
        ("S0_PV_HU", 0.00, "S0_PV_HU"),
        ("Hybrid_75cap_Linear", 0.75, "S0_PV_HU"),
        ("Hybrid_50cap_Linear", 0.50, "S0_PV_HU"),
        ("T0_Weighted_25f_75p99", 0.00, "T0_Weighted_25f_75p99"),
        ("T0_PredP99_Only", 0.00, "T0_PredP99_Only"),
        ("PV_Add_30F", 0.00, "PV_Add_30F"),
        ("Full_Env_30F", 0.00, "Full_Env_30F"),
        ("PV_Add_30F_ImaxTarget", 0.00, "PV_Add_30F_ImaxTarget"),
    ]:
        sl = lock_hybrid(SCORE_MAP["Rule_PV_kW"], SCORE_MAP[sec_key], 20, rho)
        unm = [f for f in hi_pv_base49 if f not in set(sl)]
        n_subs_cov = int(r_hi.loc[sl, "substation_id"].nunique())
        ep_audit_rows.append({
            "audit_type": "HighPV49_K20_MultiEndpoint",
            "roster_rule": rname,
            "n_substations_visited": n_subs_cov,
            "s1_epA_pmin_m1_pct": 100.0 * float(f_ep_sums.loc[sl, "true_rev_hr"].sum() / max(1, f_ep_sums["true_rev_hr"].sum())),
            "s1_epC_pmean_m05_pct": 100.0 * float(f_ep_sums.loc[sl, "ep_pmean_m05"].sum() / max(1, f_ep_sums["ep_pmean_m05"].sum())),
            "s1_epD_imax_top5_pct": 100.0 * float(f_ep_sums.loc[sl, "ep_imax_top5"].sum() / max(1, f_ep_sums["ep_imax_top5"].sum())),
            "s1_epD_imax_rev_top5_pct": 100.0 * float(f_ep_sums.loc[sl, "ep_imax_rev_top5"].sum() / max(1, f_ep_sums["ep_imax_rev_top5"].sum())),
            "s1_epE_s_top5_pct": 100.0 * float(f_ep_sums.loc[sl, "ep_s_top5"].sum() / max(1, f_ep_sums["ep_s_top5"].sum())),
            "s1_epE_s_rev_top5_pct": 100.0 * float(f_ep_sums.loc[sl, "ep_s_rev_top5"].sum() / max(1, f_ep_sums["ep_s_rev_top5"].sum())),
            "worst_unmon_p99_kw": float(fdr_p99_exp.loc[unm].max()),
            "worst_unmon_imax_p99_a": float(f_imax_p99.loc[unm].max()),
            "worst_unmon_s_p99_kva": float(f_s_p99.loc[unm].max()),
        })

    # MV/LV Substation-level reverse-export aggregation check across ALL 200 feeders / 121 substations (Year 2)
    p_y2_all = panel[panel["year_idx"] == 1][["feeder", "substation_id", "hour_utc", "p_mean_kw", "p_min_kw", "s_kva"]].copy()
    sub_counts = p_y2_all.groupby("substation_id")["feeder"].nunique()
    multi_subs = set(sub_counts[sub_counts >= 2].index.tolist())
    sub_hr = p_y2_all.groupby(["substation_id", "hour_utc"], as_index=False).agg(
        p_sub_mean=("p_mean_kw", "sum"),
        sum_neg_fdr_pmean=("p_mean_kw", lambda s: float(np.minimum(s, 0.0).sum())),
        n_fdrs=("feeder", "count"),
    )
    sub_hr["is_multi"] = sub_hr["substation_id"].isin(multi_subs)
    sub_m = sub_hr[sub_hr["is_multi"]]
    sub_rev_mwh_net = float(np.maximum(0.0, -sub_m["p_sub_mean"]).sum() / 1000.0)
    sub_rev_mwh_gross_fdr = float(np.maximum(0.0, -sub_m["sum_neg_fdr_pmean"]).sum() / 1000.0)
    cancel_pct = 100.0 * (1.0 - sub_rev_mwh_net / max(1e-6, sub_rev_mwh_gross_fdr))

    pm_fdr = p_y2_all[p_y2_all["substation_id"].isin(multi_subs)].merge(
        sub_m[["substation_id", "hour_utc", "p_sub_mean"]], on=["substation_id", "hour_utc"], how="left"
    )
    fdr_rev_m = pm_fdr[pm_fdr["p_mean_kw"] < 0.0]
    masked_fdr_rev_pct = 100.0 * float((fdr_rev_m["p_sub_mean"] >= 0.0).mean())
    eng_rows.append({
        "category": "MultiFeeder_Substation_Cancellation",
        "item": "energy_cancel_pct_and_masked_feeder_rev_hrs_pct",
        "value": cancel_pct,
        "aux1": masked_fdr_rev_pct,
        "aux2": float(len(fdr_rev_m)),
    })
    pd.DataFrame(eng_rows).to_csv(OUT_DIR / "v34_engineering_and_linear_audit.csv", index=False)

    sub_rev_hrs = sub_hr.groupby("substation_id").agg(
        sub_rev_hrs=("p_sub_mean", lambda s: int((s < 0).sum())),
        sub_lt50_hrs=("p_sub_mean", lambda s: int((s <= -50.0).sum())),
        sub_p99_exp_kw=("p_sub_mean", lambda s: float(np.quantile(-s.to_numpy(np.float64), 0.99))),
    )
    ep_audit_rows.append({
        "audit_type": "Substation_Aggregation_50MultiSub",
        "roster_rule": f"MultiSub_50_NetVsGross (cancel={cancel_pct:.1f}%, masked_hrs={masked_fdr_rev_pct:.1f}%)",
        "n_substations_visited": len(multi_subs),
        "s1_epA_pmin_m1_pct": sub_rev_mwh_net,
        "s1_epC_pmean_m05_pct": sub_rev_mwh_gross_fdr,
        "s1_epD_imax_top5_pct": cancel_pct,
        "s1_epD_imax_rev_top5_pct": float(sub_rev_hrs["sub_rev_hrs"].sum()),
        "s1_epE_s_top5_pct": float(sub_rev_hrs["sub_lt50_hrs"].sum()),
        "s1_epE_s_rev_top5_pct": float(sub_rev_hrs["sub_p99_exp_kw"].max()),
        "worst_unmon_p99_kw": float(sub_rev_hrs.loc[list(multi_subs), "sub_p99_exp_kw"].max()),
        "worst_unmon_imax_p99_a": masked_fdr_rev_pct,
        "worst_unmon_s_p99_kva": np.nan,
    })
    pd.DataFrame(ep_audit_rows).to_csv(OUT_DIR / "v34_stage1_imax_s_substation_audit.csv", index=False)

    man_rows = [{"filename": p.name, "bytes": p.stat().st_size, "md5": md5_file(p)}
                for p in sorted(OUT_DIR.glob("v34_*.csv")) if p.name != "v34_manifest_md5.csv"]
    pd.DataFrame(man_rows).to_csv(OUT_DIR / "v34_manifest_md5.csv", index=False)
    print(f"[v34] Canonical script 17 DONE in {time.time()-t0:.1f}s! ({len(man_rows)} CSVs + MD5 manifest)")


if __name__ == "__main__":
    main()
