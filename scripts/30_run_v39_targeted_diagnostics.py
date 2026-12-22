#!/usr/bin/env python3
"""
P09 v39 — Three Targeted Deterministic Diagnostic Experiments Closing Codex Turn 5 & Turn 6 Reviews:
  Exp C: Budget coverage ratio (K/N), cohort structural heterogeneity, exact worst-unmonitored
         feeder rank-crossover trace, and metric-by-metric persistence decomposition explaining
         WHY T0_Weighted_25f_75p99 dominates PV_kW across High-PV K=8-24 (K/N=16.3-49.0%),
         tapers at K=28 (K/N=57.1%), and reverses on Moderate-PV Disjoint-31 (K=16, K/N=51.6%).
  Exp D: Pure feeder-local OLS without week-0 S0 fallback or threshold initialization control
         (`Local_OLS_PureLocal_HU` and 100% zero-registry `Local_OLS_PureLocal_ZeroReg` vs.
         canonical `Local_OLS_S0Init` and `S0_PV_HU`) across Year-2 High-PV 49 and Swapped
         Year-1 High-PV 49 (both 351-d w>=2 and strict post-4-week 337-d w>=4; Ceil & Emp).
  Exp E: Short-duration 1-minute excursion vs. sustained reverse-flow timescale sensitivity
         comparing primary Ep.A (1-min intra-hour P_min/HU <= -1.0) against sustained
         >=15-min (rev_frac >= 0.25), >=30-min (rev_frac >= 0.50), and 60-min hourly mean
         (P_mean/HU <= -1.0 and <= -0.5) on Year-2 High-PV 49 (K=20 Stage-1 & Stage-2).

Non-destructive: writes strictly to `d:/audit_data/grid_p09/results_v39/` without altering
`results_v34/` or `results_v36/`.
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

BASE = Path(os.environ.get("P09_DATA_DIR", str(Path(__file__).resolve().parent.parent))).resolve()
R3_DIR = BASE / "results_r3"
V34_DIR = BASE / "results_v34"
OUT_DIR = BASE / "results_v39"
OUT_DIR.mkdir(parents=True, exist_ok=True)

_spec = importlib.util.spec_from_file_location("v34_core", str(BASE / "scripts" / "17_run_v34_canonical.py"))
v34 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v34)

SEED = v34.SEED
CAL_WEATHER = v34.CAL_WEATHER
DER_STATIC = v34.DER_STATIC
PHYS_INTER = v34.PHYS_INTER
EXTRA_COLS = v34.EXTRA_COLS


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def gini_coeff(x: np.ndarray) -> float:
    a = np.sort(np.asarray(x, dtype=np.float64))
    a = a[np.isfinite(a)]
    if len(a) == 0 or np.sum(a) <= 0:
        return 0.0
    n = len(a)
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float(np.sum((2.0 * idx - n - 1.0) * a) / (n * np.sum(a)))


def simulate_online_local_reg_pure(
    df_eval: pd.DataFrame,
    alpha_nom: float = 0.005,
    use_aci: bool = True,
    gamma_wk: float = 0.07,
    finite_ceil: bool = True,
    normalize_by_hu: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Strictly causal weekly-refitted feeder-local OLS with ZERO S0 fallback and ZERO S0 threshold init.
    - While n_obs < 48 (week 0): emits NO alerts and pushes NO fallback scores into the buffer.
    - Once n_obs >= 48 (week >= 1): fits local OLS P_min ~ a_f + b_f * I_GHI using only local history.
      Score is -(a_f + b_f * I_GHI) / N_HU(T0) if normalize_by_hu else -(a_f + b_f * I_GHI).
    - While buf_len < 48 (local negative buffer not yet populated): emits NO alerts (abstains) and
      does not run ACI alpha updates, avoiding any cross-feeder threshold leakage.
    - Once buf_len >= 48 (by week 2, start of the 351-day post-warmup window): sets threshold strictly
      from each feeder's own local negative-class score buffer under uniform physical daylight gating.
    """
    df_s = df_eval[["feeder", "cal_week", "hr_epoch", "irr_wm2", "p_min_kw", "housing_safe", "true_rev_hr"]].copy()
    df_s["orig_idx"] = np.arange(len(df_s))
    df_s = df_s.sort_values(["feeder", "cal_week", "hr_epoch"]).reset_index(drop=True)

    f_v = df_s["feeder"].values
    w_v = df_s["cal_week"].values
    irr_v = df_s["irr_wm2"].to_numpy(np.float64)
    pmin_v = df_s["p_min_kw"].to_numpy(np.float64)
    hu_v = df_s["housing_safe"].to_numpy(np.float64)
    yt_v = df_s["true_rev_hr"].values

    al_s = np.zeros(len(df_s), dtype=bool)
    sc_out = np.full(len(df_s), np.nan, dtype=np.float64)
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
                raw_pred = -(a_fw + b_fw * irr_w)
                sc_w = (raw_pred / hu_w) if normalize_by_hu else raw_pred
                sc_out[r0:r1] = sc_w
                if buf_len >= 48:
                    a_eff = alpha_curr if use_aci else alpha_nom
                    q_lvl = min(
                        1.0,
                        max(
                            0.0,
                            (math.ceil((buf_len + 1) * (1.0 - a_eff)) / buf_len)
                            if finite_ceil
                            else (1.0 - a_eff),
                        ),
                    )
                    thr = float(np.quantile(buf[:buf_len], q_lvl))
                    al_w = (irr_w > 0.0) & (sc_w >= thr)
                else:
                    al_w = np.zeros(r1 - r0, dtype=bool)
                al_s[r0:r1] = al_w
                nm = yt_w == 0
                n_neg = int(nm.sum())
                if buf_len >= 48 and use_aci and n_neg > 0:
                    fp_w = int(al_w[nm].sum())
                    alpha_curr = min(0.50, max(0.0005, alpha_curr + gamma_wk * (alpha_nom - fp_w / n_neg)))
                for val in sc_w[nm]:
                    buf[buf_pos] = val
                    buf_pos = (buf_pos + 1) % 336
                    if buf_len < 336:
                        buf_len += 1
            else:
                al_s[r0:r1] = False

            yw = pmin_v[r0:r1]
            n_obs += len(irr_w)
            sum_x += float(irr_w.sum())
            sum_x2 += float((irr_w * irr_w).sum())
            sum_y += float(yw.sum())
            sum_xy += float((irr_w * yw).sum())

    inv = np.empty(len(df_s), dtype=np.int64)
    inv[df_s["orig_idx"].values] = np.arange(len(df_s))
    return al_s[inv], sc_out[inv]


def compute_rank_scores_t0(reg_sub: pd.DataFrame, weather_cal: pd.DataFrame, m_s0, fids: list[int]):
    """Compute Rule_PV_kW, Rule_PV_per_HU, S0 F_f(T0), E99_f(T0), and T0_Weighted_25f_75p99 inside pool."""
    sub_r = reg_sub[reg_sub["feeder"].isin(fids)].copy()
    sub_r["_k"] = 1
    wc = weather_cal.copy()
    wc["_k"] = 1
    grid = v34.recompute_interactions(sub_r.merge(wc, on="_k").drop(columns=["_k"]))
    pr_g = v34.predict_model(m_s0, grid)
    eh = -pr_g / grid["housing_safe"].to_numpy(np.float64)
    g_df = pd.DataFrame({
        "feeder": grid["feeder"].values,
        "rf": (eh >= 0.5).astype(int),
        "neg_p": -pr_g,
    })
    f_freq = g_df.groupby("feeder")["rf"].sum().astype(float)
    e_p99 = g_df.groupby("feeder")["neg_p"].quantile(0.99).astype(float)

    def _mm(s: pd.Series) -> pd.Series:
        lo, hi = float(s.min()), float(s.max())
        return (s - lo) / (hi - lo) if hi > lo else pd.Series(0.0, index=s.index)

    f_norm = _mm(f_freq)
    e_norm = _mm(e_p99)
    t0_wtd = 0.25 * f_norm + 0.75 * e_norm

    r_idx = reg_sub[reg_sub["feeder"].isin(fids)].set_index("feeder")
    pv_kw = r_idx["PV_systems_kW"].astype(float)
    hu = r_idx["housing_safe"].astype(float)
    pv_hu = pv_kw / hu
    return {
        "pv_kw": pv_kw,
        "hu": hu,
        "pv_hu": pv_hu,
        "f_freq": f_freq,
        "e_p99": e_p99,
        "f_norm": f_norm,
        "e_norm": e_norm,
        "t0_wtd": t0_wtd,
    }


def eval_stage2_roster_window(
    df_full: pd.DataFrame,
    alerts_full: np.ndarray,
    scores_full: np.ndarray,
    fids: list[int],
    sl_top20: list[int],
    min_week: int,
) -> dict:
    w_mask = df_full["cal_week"].values >= min_week
    df_w = df_full.loc[w_mask].copy().reset_index(drop=True)
    al_w = alerts_full[w_mask]
    sc_w = scores_full[w_mask]
    fmet = v34.compute_feeder_metrics_rich(df_w, al_w, fids)
    tot_pos_w = int(df_w["true_rev_hr"].sum())
    tot_pos_full = int(df_full["true_rev_hr"].sum())
    fdr_pos_map = df_full.groupby("feeder")["true_rev_hr"].sum().to_dict()
    fdr_p99_map = df_full.groupby("feeder")["p_min_kw"].apply(lambda s: float(np.quantile(-s.to_numpy(np.float64), 0.99)))
    summ = v34.summarize_roster_rich(fmet, sl_top20, tot_pos_w, tot_pos_full, fdr_pos_map, fdr_p99_map, fids)

    # Pooled AUROC / AUPRC on sl_top20 over the window (finite scores)
    m_sl = df_w["feeder"].isin(sl_top20).values & np.isfinite(sc_w)
    y_sl = df_w.loc[m_sl, "true_rev_hr"].to_numpy()
    s_sl = sc_w[m_sl]
    # Also feeder-mean AUROC (invariant to constant per-feeder N_HU scaling!)
    f_aurocs = []
    for fid in sl_top20:
        mf = (df_w["feeder"].values == fid) & np.isfinite(sc_w)
        yf = df_w.loc[mf, "true_rev_hr"].to_numpy()
        sf = sc_w[mf]
        if len(np.unique(yf)) == 2:
            f_aurocs.append(float(roc_auc_score(yf, sf)))
    summ["pooled_auroc"] = float(roc_auc_score(y_sl, s_sl)) if len(np.unique(y_sl)) == 2 else np.nan
    summ["pooled_auprc"] = float(average_precision_score(y_sl, s_sl)) if len(np.unique(y_sl)) == 2 else np.nan
    summ["feeder_mean_auroc"] = float(np.mean(f_aurocs)) if f_aurocs else np.nan
    return summ


def main() -> None:
    t0 = time.time()
    print("[v39] Loading panel_joined.parquet & feeder_metadata_v1_1.csv ...")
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

    mod_pv_48 = sorted(list(m0_res.loc[(m0_res["pv_per_hu_start"] > pv50_0) & (m0_res["pv_per_hu_start"] < pv75_0), "feeder"].astype(int)))
    mod_pv_subs = set(m0_res.loc[m0_res["feeder"].isin(mod_pv_48), "substation"])
    low_pv_mod_tr = sorted(list(m0_res.loc[(m0_res["pv_per_hu_start"] <= pv50_0) & (~m0_res["substation"].isin(mod_pv_subs)), "feeder"].astype(int)))
    mod_pv_disj31 = sorted([f for f in mod_pv_48 if int(m0_res.loc[m0_res["feeder"] == f, "substation"].iloc[0]) not in hi_pv_subs_base])

    avail = set(pq.read_schema(BASE / "panel_joined.parquet").names)
    use_cols = [c for c in list(dict.fromkeys(EXTRA_COLS + ["rev_frac"] + CAL_WEATHER + DER_STATIC + PHYS_INTER)) if c in avail]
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
    panel["p_mean_per_hu"] = (panel["p_mean_kw"] / panel["housing_safe"]).astype("float32")
    panel["bat_x_irr"] = (panel["batteries_kW"] * panel["irr_wm2"] / 1000.0).astype("float32")
    panel["day_id"] = (panel["hour_utc"].astype("int64") // (86400 * 10**9)).astype("int32")
    panel["hr_epoch"] = (panel["hour_utc"].astype("int64") // (3600 * 10**9)).astype("int32")

    NON_INTER_24F = CAL_WEATHER + DER_STATIC + EXTRA_DSO_COLS
    EQUAL_30F = CAL_WEATHER + DER_STATIC + PHYS_INTER + EXTRA_DSO_COLS
    df_res194 = panel[~panel["feeder"].isin(zero_hu_t0)].reset_index(drop=True)

    reg_t0 = meta_asof_t0[~meta_asof_t0["feeder"].isin(zero_hu_t0)].copy()
    reg_t0["substation_id"] = reg_t0["substation"]
    reg_t0["housing_safe"] = reg_t0["housing_units_count"].clip(lower=1.0).astype("float32")
    for c in DER_STATIC + EXTRA_DSO_COLS:
        reg_t0[c] = reg_t0[c].fillna(0.0).astype("float32")
    reg_t0 = reg_t0[["feeder", "substation_id", "housing_safe"] + DER_STATIC + EXTRA_DSO_COLS].sort_values("feeder").reset_index(drop=True)

    reg_y1start = meta_start[~meta_start["feeder"].isin(zero_hu_t0)].copy()
    reg_y1start["substation_id"] = reg_y1start["substation"]
    reg_y1start["housing_safe"] = reg_y1start["housing_units_count"].clip(lower=1.0).astype("float32")
    for c in DER_STATIC + EXTRA_DSO_COLS:
        reg_y1start[c] = reg_y1start[c].fillna(0.0).astype("float32")
    reg_y1start = reg_y1start[["feeder", "substation_id", "housing_safe"] + DER_STATIC + EXTRA_DSO_COLS].sort_values("feeder").reset_index(drop=True)

    # Fit canonical Y1 Low-PV86 models
    df_y1_tr = df_res194[(df_res194["year_idx"] == 0) & (df_res194["feeder"].isin(low_pv_lso86))].copy().reset_index(drop=True)
    weather_cal_y1 = df_y1_tr.groupby("hour_utc", as_index=False)[["month"] + CAL_WEATHER].mean().sort_values("hour_utc").reset_index(drop=True)
    for c in CAL_WEATHER:
        weather_cal_y1[c] = weather_cal_y1[c].astype("float32")

    m_s0 = v34.fit_model("S0_PV_HU", df_y1_tr, EQUAL_30F, NON_INTER_24F, "p_min_kw", seed=SEED)
    m_pva = v34.fit_model("PV_Add_30F", df_y1_tr, EQUAL_30F, NON_INTER_24F, "p_min_kw", seed=SEED)
    m_fe = v34.fit_model("Full_Env_30F", df_y1_tr, EQUAL_30F, NON_INTER_24F, "p_min_kw", seed=SEED)

    # Calibration split on Y1 Low-PV86 (identical to v34)
    uniq_s = np.unique(df_y1_tr["substation_id"].values)
    cal_s = set(np.random.default_rng(SEED).choice(uniq_s, size=max(1, int(0.2 * len(uniq_s))), replace=False))
    cal_m = df_y1_tr["substation_id"].isin(cal_s).values
    df_fit_y1, df_cal_y1 = df_y1_tr[~cal_m], df_y1_tr[cal_m]
    neg_cal_y1 = df_cal_y1["p_min_per_hu"].to_numpy() > -1.0

    # Build Year-2 High-PV 49 evaluation frame
    df_y2_49 = df_res194[(df_res194["year_idx"] == 1) & (df_res194["feeder"].isin(hi_pv_base49))][
        ["feeder", "substation_id", "hour_utc", "day_id", "hr_epoch", "month", "p_mean_kw", "p_min_kw", "p_min_per_hu", "p_mean_per_hu", "rev_frac"] + CAL_WEATHER
    ].copy()
    df_y2_49 = v34.recompute_interactions(df_y2_49.merge(reg_t0.drop(columns=["substation_id"]), on="feeder", how="left"))
    df_y2_49["cal_week"] = ((df_y2_49["hour_utc"] - Y2_START_UTC).dt.total_seconds() // (7 * 86400)).astype("int32")
    df_y2_49["post_warmup"] = df_y2_49["cal_week"] >= 2
    df_y2_49["true_rev_hr"] = (df_y2_49["p_min_per_hu"] <= -1.0).astype("int8")
    df_y2_49 = df_y2_49.sort_values(["feeder", "hr_epoch"]).reset_index(drop=True)
    pw_m = df_y2_49["post_warmup"].values
    df_pw_49 = df_y2_49[pw_m].copy().reset_index(drop=True)

    # =========================================================================
    # EXP C: Budget Coverage Ratio (K/N), Cohort Heterogeneity & Rank Crossovers
    # =========================================================================
    print(f"[v39] Exp C: Budget coverage K/N & failure-boundary mechanism ({time.time()-t0:.1f}s) ...")

    # Build ModPV Disjoint-31 evaluation frame & S0 model (trained on low_pv_mod_tr, matching v34)
    df_y1_mod_tr = df_res194[(df_res194["year_idx"] == 0) & (df_res194["feeder"].isin(low_pv_mod_tr))].copy().reset_index(drop=True)
    weather_cal_mod = df_y1_mod_tr.groupby("hour_utc", as_index=False)[["month"] + CAL_WEATHER].mean().sort_values("hour_utc").reset_index(drop=True)
    for c in CAL_WEATHER:
        weather_cal_mod[c] = weather_cal_mod[c].astype("float32")
    m_s0_mod = v34.fit_model("S0_PV_HU", df_y1_mod_tr, EQUAL_30F, NON_INTER_24F, "p_min_kw", seed=SEED)
    uniq_sm = np.unique(df_y1_mod_tr["substation_id"].values)
    cal_sm = set(np.random.default_rng(SEED).choice(uniq_sm, size=max(1, int(0.2 * len(uniq_sm))), replace=False))
    cm_m = df_y1_mod_tr["substation_id"].isin(cal_sm).values
    m_s0_mod_cal = v34.fit_model("S0_PV_HU", df_y1_mod_tr[~cm_m], EQUAL_30F, NON_INTER_24F, "p_min_kw", seed=SEED)
    sc_cal_m = -v34.predict_model(m_s0_mod_cal, df_y1_mod_tr[cm_m]) / df_y1_mod_tr[cm_m]["housing_safe"].to_numpy(np.float64)
    thr_s0_mod = float(np.quantile(sc_cal_m[df_y1_mod_tr[cm_m]["p_min_per_hu"].to_numpy() > -1.0], 0.99))

    df_y2_disj31 = df_res194[(df_res194["year_idx"] == 1) & (df_res194["feeder"].isin(mod_pv_disj31))][
        ["feeder", "substation_id", "hour_utc", "day_id", "hr_epoch", "month", "p_mean_kw", "p_min_kw", "p_min_per_hu"] + CAL_WEATHER
    ].copy()
    df_y2_disj31 = v34.recompute_interactions(df_y2_disj31.merge(reg_t0.drop(columns=["substation_id"]), on="feeder", how="left"))
    df_y2_disj31["cal_week"] = ((df_y2_disj31["hour_utc"] - Y2_START_UTC).dt.total_seconds() // (7 * 86400)).astype("int32")
    df_y2_disj31["post_warmup"] = df_y2_disj31["cal_week"] >= 2
    df_y2_disj31["true_rev_hr"] = (df_y2_disj31["p_min_per_hu"] <= -1.0).astype("int8")
    df_y2_disj31 = df_y2_disj31.sort_values(["feeder", "hr_epoch"]).reset_index(drop=True)
    pw_m31 = df_y2_disj31["post_warmup"].values
    df_pw_31 = df_y2_disj31[pw_m31].copy().reset_index(drop=True)

    # S0 Stage-2 alerts for High-PV 49 and Disj-31
    m_s0_cal = v34.fit_model("S0_PV_HU", df_fit_y1, EQUAL_30F, NON_INTER_24F, "p_min_kw", seed=SEED)
    sc_cal_s0 = -v34.predict_model(m_s0_cal, df_cal_y1) / df_cal_y1["housing_safe"].to_numpy(np.float64)
    thr_s0_y2 = float(np.quantile(sc_cal_s0[neg_cal_y1], 0.99))
    sc_s0_y2 = -v34.predict_model(m_s0, df_y2_49) / df_y2_49["housing_safe"].to_numpy(np.float64)
    al_s0_y2 = v34.simulate_weekly_clock(df_y2_49, sc_s0_y2, thr_s0_y2, alpha_nom=0.005, use_aci=True, finite_ceil=True)
    fmet_s0_49 = v34.compute_feeder_metrics_rich(df_pw_49, al_s0_y2[pw_m], hi_pv_base49)

    sc_s0_31 = -v34.predict_model(m_s0_mod, df_y2_disj31) / df_y2_disj31["housing_safe"].to_numpy(np.float64)
    al_s0_31 = v34.simulate_weekly_clock(df_y2_disj31, sc_s0_31, thr_s0_mod, alpha_nom=0.005, use_aci=True, finite_ceil=True)
    fmet_s0_31 = v34.compute_feeder_metrics_rich(df_pw_31, al_s0_31[pw_m31], mod_pv_disj31)

    # Load v34 bootstrap dominance values for exact cross-reference
    v34_cb_boot = pd.read_csv(V34_DIR / "v34_cross_budget_substation_bootstrap.csv")
    v34_mod_cb = pd.read_csv(V34_DIR / "v34_modpv48_cross_budget.csv")

    expC_mech_rows = []
    expC_trace_rows = []

    cohort_specs = [
        ("HighPV_49", hi_pv_base49, df_y2_49, df_pw_49, fmet_s0_49, weather_cal_y1, m_s0, [8, 12, 16, 20, 24, 28]),
        ("ModPV_Disjoint31", mod_pv_disj31, df_y2_disj31, df_pw_31, fmet_s0_31, weather_cal_mod, m_s0_mod, [4, 8, 12, 16, 20]),
    ]

    for cname, fids, df_c, df_c_pw, fmet_c, wcal_c, ms0_c, k_list in cohort_specs:
        sc_dict = compute_rank_scores_t0(reg_t0, wcal_c, ms0_c, fids)
        fdr_pos_full = df_c.groupby("feeder")["true_rev_hr"].sum().to_dict()
        tot_pos_full = int(df_c["true_rev_hr"].sum())
        tot_pos_pw = int(df_c_pw["true_rev_hr"].sum())
        fdr_p99 = df_c.groupby("feeder")["p_min_kw"].apply(lambda s: float(np.quantile(-s.to_numpy(np.float64), 0.99)))
        n_f = len(fids)
        n_sub = int(reg_t0.loc[reg_t0["feeder"].isin(fids), "substation_id"].nunique())

        pv_kw_arr = sc_dict["pv_kw"].loc[fids].to_numpy(float)
        pv_hu_arr = sc_dict["pv_hu"].loc[fids].to_numpy(float)
        ff_arr = sc_dict["f_freq"].loc[fids].to_numpy(float)
        ep99_arr = sc_dict["e_p99"].loc[fids].to_numpy(float)
        tp99_arr = fdr_p99.loc[fids].to_numpy(float)
        tpos_arr = np.array([fdr_pos_full.get(f, 0) for f in fids], dtype=float)

        rho_pv_pvhu = float(spearmanr(pv_kw_arr, pv_hu_arr).statistic)
        rho_f_e99 = float(spearmanr(ff_arr, ep99_arr).statistic)
        rho_pv_tp99 = float(spearmanr(pv_kw_arr, tp99_arr).statistic)
        rho_ep99_tp99 = float(spearmanr(ep99_arr, tp99_arr).statistic)
        rho_pv_tpos = float(spearmanr(pv_kw_arr, tpos_arr).statistic)
        rho_t0w_tp99 = float(spearmanr(sc_dict["t0_wtd"].loc[fids].to_numpy(float), tp99_arr).statistic)
        frac_zero_ff = float(np.mean(ff_arr == 0))

        # Exact ranks (1 = highest score)
        rank_pv = pd.Series(range(1, n_f + 1), index=v34.lock_topK(sc_dict["pv_kw"], n_f))
        rank_t0 = pd.Series(range(1, n_f + 1), index=v34.lock_topK(sc_dict["t0_wtd"], n_f))
        rank_tp99 = pd.Series(range(1, n_f + 1), index=fdr_p99.sort_values(ascending=False).index)

        for K in k_list:
            sl_pv = v34.lock_topK(sc_dict["pv_kw"], K)
            sl_t0 = v34.lock_topK(sc_dict["t0_wtd"], K)
            r_pv = v34.summarize_roster_rich(fmet_c, sl_pv, tot_pos_pw, tot_pos_full, fdr_pos_full, fdr_p99, fids)
            r_t0 = v34.summarize_roster_rich(fmet_c, sl_t0, tot_pos_pw, tot_pos_full, fdr_pos_full, fdr_p99, fids)

            unmon_pv = [f for f in fids if f not in set(sl_pv)]
            unmon_t0 = [f for f in fids if f not in set(sl_t0)]
            worst_f_pv = max(unmon_pv, key=lambda f: fdr_p99.loc[f])
            worst_f_t0 = max(unmon_t0, key=lambda f: fdr_p99.loc[f])

            # Overlap & swapped feeders
            only_t0 = sorted(set(sl_t0) - set(sl_pv))
            only_pv = sorted(set(sl_pv) - set(sl_t0))

            # Pull exact v34 bootstrap dominance where available
            weak_dom, sub80_dom, strict_dom = np.nan, np.nan, np.nan
            if cname == "HighPV_49":
                m_row = v34_cb_boot[
                    (v34_cb_boot["budget_K"] == K)
                    & (v34_cb_boot["roster_rule"] == "T0_Weighted_25f_75p99")
                    & (v34_cb_boot["fixed_scorer"] == "S0_PV_HU")
                ]
                if len(m_row) == 1:
                    weak_dom = 100.0 * float(m_row["prob_weak_3metric_dom_vs_cap"].iloc[0])
                    sub80_dom = 100.0 * float(m_row["prob_weak_3metric_dom_sub80"].iloc[0])
                    strict_dom = 100.0 * float(m_row["prob_strict_3metric_dom_vs_cap"].iloc[0])
            elif cname == "ModPV_Disjoint31" and K == 16:
                m_row = v34_mod_cb[
                    (v34_mod_cb["cohort"] == "ModPV_DisjointSub")
                    & (v34_mod_cb["endpoint"] == "ModPV_Unified_1.0kW_HU")
                    & (v34_mod_cb["budget_K"] == 16)
                    & (v34_mod_cb["roster_rule"] == "T0_Weighted_25f_75p99")
                ]
                if len(m_row) == 1:
                    weak_dom = 100.0 * float(m_row["prob_weak_3metric_dom_vs_cap"].iloc[0])
                    sub80_dom = 100.0 * float(m_row["prob_weak_3metric_dom_sub80"].iloc[0])

            d_cap = r_t0["e2e_cap_pct"] - r_pv["e2e_cap_pct"]
            d_p99 = r_t0["worst_unmon_p99_kw"] - r_pv["worst_unmon_p99_kw"]
            d_fa = r_t0["tot_fa_days"] - r_pv["tot_fa_days"]

            expC_mech_rows.append({
                "cohort": cname,
                "N_feeders": n_f,
                "N_substations": n_sub,
                "K": K,
                "coverage_K_over_N_pct": 100.0 * K / n_f,
                "pv_kw_cv": float(np.std(pv_kw_arr) / np.mean(pv_kw_arr)),
                "pv_kw_gini": gini_coeff(pv_kw_arr),
                "pv_hu_median": float(np.median(pv_hu_arr)),
                "pv_hu_iqr": float(np.quantile(pv_hu_arr, 0.75) - np.quantile(pv_hu_arr, 0.25)),
                "pv_hu_cv": float(np.std(pv_hu_arr) / np.mean(pv_hu_arr)),
                "spearman_pvkw_vs_pvhu": rho_pv_pvhu,
                "spearman_Ff_vs_E99": rho_f_e99,
                "spearman_pvkw_vs_trueP99": rho_pv_tp99,
                "spearman_E99_vs_trueP99": rho_ep99_tp99,
                "spearman_t0wtd_vs_trueP99": rho_t0w_tp99,
                "spearman_pvkw_vs_trueEvents": rho_pv_tpos,
                "frac_zero_pred_freq": frac_zero_ff,
                "roster_overlap_n": len(set(sl_pv) & set(sl_t0)),
                "n_swapped": len(only_t0),
                "pvkw_cap_pct": r_pv["e2e_cap_pct"],
                "t0wtd_cap_pct": r_t0["e2e_cap_pct"],
                "delta_cap_pp": d_cap,
                "pvkw_worst_p99_kw": r_pv["worst_unmon_p99_kw"],
                "t0wtd_worst_p99_kw": r_t0["worst_unmon_p99_kw"],
                "delta_p99_kw": d_p99,
                "pvkw_fa_days": r_pv["tot_fa_days"],
                "t0wtd_fa_days": r_t0["tot_fa_days"],
                "delta_fa_days": d_fa,
                "cap_improves": int(d_cap > 0),
                "p99_improves_or_ties": int(d_p99 <= 1e-9),
                "fa_improves_or_ties": int(d_fa <= 0),
                "weak_dom_cluster_pct": weak_dom,
                "weak_dom_sub80_pct": sub80_dom,
                "strict_dom_cluster_pct": strict_dom,
                "worst_unmon_feeder_pvkw": int(worst_f_pv),
                "worst_unmon_feeder_t0wtd": int(worst_f_t0),
            })

            for tag, wf in [("Rule_PV_kW", worst_f_pv), ("T0_Weighted_25f_75p99", worst_f_t0)]:
                expC_trace_rows.append({
                    "cohort": cname,
                    "K": K,
                    "coverage_K_over_N_pct": 100.0 * K / n_f,
                    "policy": tag,
                    "worst_unmon_feeder": int(wf),
                    "true_p99_kw": float(fdr_p99.loc[wf]),
                    "pv_kw_t0": float(sc_dict["pv_kw"].loc[wf]),
                    "hu_t0": float(sc_dict["hu"].loc[wf]),
                    "pv_per_hu_t0": float(sc_dict["pv_hu"].loc[wf]),
                    "pred_e99_kw": float(sc_dict["e_p99"].loc[wf]),
                    "pred_freq_hrs": float(sc_dict["f_freq"].loc[wf]),
                    "true_event_hrs": int(fdr_pos_full.get(wf, 0)),
                    "rank_by_pvkw": int(rank_pv.loc[wf]),
                    "rank_by_t0wtd": int(rank_t0.loc[wf]),
                    "rank_by_true_p99": int(rank_tp99.loc[wf]),
                    "swapped_in_by_t0": ";".join(str(x) for x in only_t0),
                    "swapped_out_by_t0": ";".join(str(x) for x in only_pv),
                })

    # Verify exact parity with v34 at High-PV K=20 & Disj-31 K=16
    df_expC_mech = pd.DataFrame(expC_mech_rows)
    df_expC_trace = pd.DataFrame(expC_trace_rows)
    k20_row = df_expC_mech[(df_expC_mech["cohort"] == "HighPV_49") & (df_expC_mech["K"] == 20)].iloc[0]
    assert abs(k20_row["pvkw_cap_pct"] - 22.18) < 0.01 and abs(k20_row["t0wtd_cap_pct"] - 24.85) < 0.01
    assert abs(k20_row["pvkw_worst_p99_kw"] - 67.8) < 0.1 and abs(k20_row["t0wtd_worst_p99_kw"] - 64.7) < 0.1
    assert int(k20_row["pvkw_fa_days"]) == 318 and int(k20_row["t0wtd_fa_days"]) == 275
    d31_row = df_expC_mech[(df_expC_mech["cohort"] == "ModPV_Disjoint31") & (df_expC_mech["K"] == 16)].iloc[0]
    assert abs(d31_row["pvkw_worst_p99_kw"] - 19.6) < 0.1 and abs(d31_row["t0wtd_worst_p99_kw"] - 33.5) < 0.1

    # =========================================================================
    # EXP D: Pure Feeder-Local OLS Without Week-0 S0 Initialization Control
    # =========================================================================
    print(f"[v39] Exp D: Pure feeder-local OLS without week-0 S0 init ({time.time()-t0:.1f}s) ...")

    # Year-2 High-PV 49 S0 Top-20 shortlist
    sc_hi49 = compute_rank_scores_t0(reg_t0, weather_cal_y1, m_s0, hi_pv_base49)
    sl_s0_y2 = v34.lock_topK(sc_hi49["f_freq"], 20)

    # Swapped Year-1 High-PV 49 (Train Y2 Low-PV86 -> Test Y1 High-PV49, T0_swap = 2023-04-01)
    df_y2_lo86 = df_res194[(df_res194["year_idx"] == 1) & (df_res194["feeder"].isin(low_pv_lso86))].copy().reset_index(drop=True)
    weather_cal_y2 = df_y2_lo86.groupby("hour_utc", as_index=False)[["month"] + CAL_WEATHER].mean().sort_values("hour_utc").reset_index(drop=True)
    for c in CAL_WEATHER:
        weather_cal_y2[c] = weather_cal_y2[c].astype("float32")
    m_s0_sw = v34.fit_model("S0_PV_HU", df_y2_lo86, EQUAL_30F, NON_INTER_24F, "p_min_kw", seed=SEED)
    uniq_s2 = np.unique(df_y2_lo86["substation_id"].values)
    cal_s2 = set(np.random.default_rng(SEED).choice(uniq_s2, size=max(1, int(0.2 * len(uniq_s2))), replace=False))
    cm2 = df_y2_lo86["substation_id"].isin(cal_s2).values
    m_s0_sw_cal = v34.fit_model("S0_PV_HU", df_y2_lo86[~cm2], EQUAL_30F, NON_INTER_24F, "p_min_kw", seed=SEED)
    sc_cal_sw = -v34.predict_model(m_s0_sw_cal, df_y2_lo86[cm2]) / df_y2_lo86[cm2]["housing_safe"].to_numpy(np.float64)
    thr_s0_sw = float(np.quantile(sc_cal_sw[df_y2_lo86[cm2]["p_min_per_hu"].to_numpy() > -1.0], 0.99))

    df_y1_49 = df_res194[(df_res194["year_idx"] == 0) & (df_res194["feeder"].isin(hi_pv_base49))][
        ["feeder", "substation_id", "hour_utc", "day_id", "hr_epoch", "month", "p_mean_kw", "p_min_kw", "p_min_per_hu"] + CAL_WEATHER
    ].copy()
    df_y1_49 = v34.recompute_interactions(df_y1_49.merge(reg_y1start.drop(columns=["substation_id"]), on="feeder", how="left"))
    df_y1_49["cal_week"] = ((df_y1_49["hour_utc"] - Y1_START_UTC).dt.total_seconds() // (7 * 86400)).astype("int32")
    df_y1_49["post_warmup"] = df_y1_49["cal_week"] >= 2
    df_y1_49["true_rev_hr"] = (df_y1_49["p_min_per_hu"] <= -1.0).astype("int8")
    df_y1_49 = df_y1_49.sort_values(["feeder", "hr_epoch"]).reset_index(drop=True)

    sc_sw49 = compute_rank_scores_t0(reg_y1start, weather_cal_y2, m_s0_sw, hi_pv_base49)
    sl_s0_sw = v34.lock_topK(sc_sw49["f_freq"], 20)
    sc_s0_sw = -v34.predict_model(m_s0_sw, df_y1_49) / df_y1_49["housing_safe"].to_numpy(np.float64)

    expD_rows = []
    for split_lbl, df_ev, sl20, sc_s0_vec, thr_s0_vec in [
        ("Year2_HighPV49", df_y2_49, sl_s0_y2, sc_s0_y2, thr_s0_y2),
        ("Swapped_Year1_HighPV49", df_y1_49, sl_s0_sw, sc_s0_sw, thr_s0_sw),
    ]:
        for reg_lbl, alpha_nom, fin_ceil in [
            ("Conservative_0.5pct_Ceil", 0.005, True),
            ("Nominal_1.0pct_Emp", 0.010, False),
        ]:
            variants = []
            # 1. Cross-feeder S0 reference
            al_s0 = v34.simulate_weekly_clock(df_ev, sc_s0_vec, thr_s0_vec, alpha_nom=alpha_nom, use_aci=True, finite_ceil=fin_ceil)
            variants.append(("S0_PV_HU_CrossFeeder", "DER+HU+Pilot", al_s0, sc_s0_vec))

            # 2. Canonical Local OLS with week-0 S0 fallback & tau_init + N_HU
            al_ols_s0, sc_ols_s0 = v34.simulate_online_local_reg(
                df_ev, thr_s0_vec, alpha_nom=alpha_nom, use_aci=True, finite_ceil=fin_ceil, fallback_scores=sc_s0_vec
            )
            variants.append(("Local_OLS_S0Init_HU", "Week0_S0+HU", al_ols_s0, sc_ols_s0))

            # 3. Pure-local OLS (ZERO S0 fallback, ZERO tau_init) with N_HU scaling
            al_pure_hu, sc_pure_hu = simulate_online_local_reg_pure(
                df_ev, alpha_nom=alpha_nom, use_aci=True, finite_ceil=fin_ceil, normalize_by_hu=True
            )
            variants.append(("Local_OLS_PureLocal_HU", "ZeroS0_HU_Only", al_pure_hu, sc_pure_hu))

            # 4. 100% Zero-registry Pure-local OLS (ZERO S0, ZERO tau_init, ZERO N_HU)
            al_pure_zr, sc_pure_zr = simulate_online_local_reg_pure(
                df_ev, alpha_nom=alpha_nom, use_aci=True, finite_ceil=fin_ceil, normalize_by_hu=False
            )
            variants.append(("Local_OLS_PureLocal_ZeroReg", "Zero_Registry", al_pure_zr, sc_pure_zr))

            for v_name, reg_dep, al_v, sc_v in variants:
                for win_lbl, min_w in [("PostWarmup_w>=2_351d", 2), ("StrictPost4wk_w>=4_337d", 4)]:
                    sm = eval_stage2_roster_window(df_ev, al_v, sc_v, hi_pv_base49, sl20, min_w)
                    expD_rows.append({
                        "split": split_lbl,
                        "regime": reg_lbl,
                        "window": win_lbl,
                        "model": v_name,
                        "registry_dependency": reg_dep,
                        "pooled_auroc": sm["pooled_auroc"],
                        "feeder_mean_auroc": sm["feeder_mean_auroc"],
                        "pooled_auprc": sm["pooled_auprc"],
                        "fpr_24h_pct": sm["obs_fpr_pct"],
                        "fpr_day_pct": sm["daylight_fpr_pct"],
                        "night_fp_hrs": sm["night_fp_hrs"],
                        "capture_pct": sm["e2e_cap_pct"],
                        "fa_mean_dyr": sm["fa_mean_daywt"],
                        "fa_p90_dyr": sm["fa_p90"],
                        "tot_fa_days": sm["tot_fa_days"],
                    })

    df_expD = pd.DataFrame(expD_rows)
    # Parity check with v34 canonical Local OLS
    chk_y2 = df_expD[
        (df_expD["split"] == "Year2_HighPV49")
        & (df_expD["regime"] == "Conservative_0.5pct_Ceil")
        & (df_expD["window"] == "PostWarmup_w>=2_351d")
        & (df_expD["model"] == "Local_OLS_S0Init_HU")
    ].iloc[0]
    assert abs(chk_y2["capture_pct"] - 28.81) < 0.02 and int(chk_y2["tot_fa_days"]) == 205, f"Y2 OLS parity fail: {chk_y2.to_dict()}"
    chk_sw = df_expD[
        (df_expD["split"] == "Swapped_Year1_HighPV49")
        & (df_expD["regime"] == "Conservative_0.5pct_Ceil")
        & (df_expD["window"] == "PostWarmup_w>=2_351d")
        & (df_expD["model"] == "Local_OLS_S0Init_HU")
    ].iloc[0]
    assert abs(chk_sw["capture_pct"] - 29.91) < 0.02 and int(chk_sw["tot_fa_days"]) == 175, f"Y1 OLS parity fail: {chk_sw.to_dict()}"
    assert int(df_expD["night_fp_hrs"].sum()) == 0

    # =========================================================================
    # EXP E: 1-min Excursion vs. Sustained Reverse-Flow Timescale Sensitivity
    # =========================================================================
    print(f"[v39] Exp E: 1-min vs. sustained reverse-flow timescale sensitivity ({time.time()-t0:.1f}s) ...")

    # Stage-1 rosters at K=20 (frozen T0 placements — identical hardware placement!)
    sub_r = reg_t0[reg_t0["feeder"].isin(hi_pv_base49)].copy()
    sub_r["_k"] = 1
    wc = weather_cal_y1.copy()
    wc["_k"] = 1
    grid_49_y1 = v34.recompute_interactions(sub_r.merge(wc, on="_k").drop(columns=["_k"]))

    # Fit 25F additive + PVxGHI for completeness
    from sklearn.linear_model import Ridge
    ADD_25F = NON_INTER_24F + ["pv_x_irr"]
    m_25f = Ridge(alpha=10.0, random_state=SEED).fit(df_y1_tr[ADD_25F].to_numpy(np.float64), df_y1_tr["p_min_kw"].to_numpy(np.float64))

    def s1_freq_map(mdl, is_ridge25=False):
        pr = mdl.predict(grid_49_y1[ADD_25F].to_numpy(np.float64)) if is_ridge25 else v34.predict_model(mdl, grid_49_y1)
        eh = -pr / grid_49_y1["housing_safe"].to_numpy(np.float64)
        return pd.DataFrame({"feeder": grid_49_y1["feeder"].values, "rf": (eh >= 0.5).astype(int)}).groupby("feeder")["rf"].sum().astype(float)

    rosters_k20 = {
        "Rule_PV_kW": v34.lock_topK(sc_hi49["pv_kw"], 20),
        "T0_Weighted_25f_75p99": v34.lock_topK(sc_hi49["t0_wtd"], 20),
        "Rule_PV_per_HU": v34.lock_topK(sc_hi49["pv_hu"], 20),
        "S0_PV_HU": v34.lock_topK(s1_freq_map(m_s0), 20),
        "Additive_LR_25F": v34.lock_topK(s1_freq_map(m_25f, True), 20),
        "PV_Add_30F": v34.lock_topK(s1_freq_map(m_pva), 20),
        "Full_Env_30F": v34.lock_topK(s1_freq_map(m_fe), 20),
    }

    # Precompute Stage-2 scores on Year-2 High-PV 49
    sc_pva_y2 = -v34.predict_model(m_pva, df_y2_49) / df_y2_49["housing_safe"].to_numpy(np.float64)
    sc_fe_y2 = -v34.predict_model(m_fe, df_y2_49) / df_y2_49["housing_safe"].to_numpy(np.float64)

    m_pva_cal = v34.fit_model("PV_Add_30F", df_fit_y1, EQUAL_30F, NON_INTER_24F, "p_min_kw", seed=SEED)
    m_fe_cal = v34.fit_model("Full_Env_30F", df_fit_y1, EQUAL_30F, NON_INTER_24F, "p_min_kw", seed=SEED)
    sc_cal_pva = -v34.predict_model(m_pva_cal, df_cal_y1) / df_cal_y1["housing_safe"].to_numpy(np.float64)
    sc_cal_fe = -v34.predict_model(m_fe_cal, df_cal_y1) / df_cal_y1["housing_safe"].to_numpy(np.float64)

    # Also fit P_mean models for hourly-mean endpoints (same deterministic spec)
    m_s0_pm = v34.fit_model("S0_PV_HU", df_y1_tr, EQUAL_30F, NON_INTER_24F, "p_mean_kw", seed=SEED)
    m_pva_pm = v34.fit_model("PV_Add_30F", df_y1_tr, EQUAL_30F, NON_INTER_24F, "p_mean_kw", seed=SEED)
    m_fe_pm = v34.fit_model("Full_Env_30F", df_y1_tr, EQUAL_30F, NON_INTER_24F, "p_mean_kw", seed=SEED)
    m_s0_pm_cal = v34.fit_model("S0_PV_HU", df_fit_y1, EQUAL_30F, NON_INTER_24F, "p_mean_kw", seed=SEED)
    m_pva_pm_cal = v34.fit_model("PV_Add_30F", df_fit_y1, EQUAL_30F, NON_INTER_24F, "p_mean_kw", seed=SEED)
    m_fe_pm_cal = v34.fit_model("Full_Env_30F", df_fit_y1, EQUAL_30F, NON_INTER_24F, "p_mean_kw", seed=SEED)

    sc_s0_pm = -v34.predict_model(m_s0_pm, df_y2_49) / df_y2_49["housing_safe"].to_numpy(np.float64)
    sc_pva_pm = -v34.predict_model(m_pva_pm, df_y2_49) / df_y2_49["housing_safe"].to_numpy(np.float64)
    sc_fe_pm = -v34.predict_model(m_fe_pm, df_y2_49) / df_y2_49["housing_safe"].to_numpy(np.float64)

    sc_cal_s0_pm = -v34.predict_model(m_s0_pm_cal, df_cal_y1) / df_cal_y1["housing_safe"].to_numpy(np.float64)
    sc_cal_pva_pm = -v34.predict_model(m_pva_pm_cal, df_cal_y1) / df_cal_y1["housing_safe"].to_numpy(np.float64)
    sc_cal_fe_pm = -v34.predict_model(m_fe_pm_cal, df_cal_y1) / df_cal_y1["housing_safe"].to_numpy(np.float64)

    endpoints = [
        (
            "EpA_1min_Primary",
            "P_min/HU <= -1.0 (any 1-min excursion)",
            (df_y2_49["p_min_per_hu"] <= -1.0).astype("int8").values,
            (df_cal_y1["p_min_per_hu"] > -1.0).values,
            "p_min",
        ),
        (
            "Sustained_15min_RevFrac25",
            "P_min/HU <= -1.0 & rev_frac >= 0.25 (>=15 rev min/h)",
            ((df_y2_49["p_min_per_hu"] <= -1.0) & (df_y2_49["rev_frac"] >= 0.25)).astype("int8").values,
            ~((df_cal_y1["p_min_per_hu"] <= -1.0) & (df_cal_y1["rev_frac"] >= 0.25)).values,
            "p_min",
        ),
        (
            "Sustained_30min_RevFrac50",
            "P_min/HU <= -1.0 & rev_frac >= 0.50 (>=30 rev min/h)",
            ((df_y2_49["p_min_per_hu"] <= -1.0) & (df_y2_49["rev_frac"] >= 0.50)).astype("int8").values,
            ~((df_cal_y1["p_min_per_hu"] <= -1.0) & (df_cal_y1["rev_frac"] >= 0.50)).values,
            "p_min",
        ),
        (
            "HourlyMean_60min_1.0",
            "60-min P_mean/HU <= -1.0",
            (df_y2_49["p_mean_per_hu"] <= -1.0).astype("int8").values,
            (df_cal_y1["p_mean_per_hu"] > -1.0).values,
            "p_mean",
        ),
        (
            "HourlyMean_60min_0.5",
            "60-min P_mean/HU <= -0.5",
            (df_y2_49["p_mean_per_hu"] <= -0.5).astype("int8").values,
            (df_cal_y1["p_mean_per_hu"] > -0.5).values,
            "p_mean",
        ),
    ]

    expE_rows = []
    for ep_name, ep_desc, y_ep, neg_cal_ep, target_kind in endpoints:
        df_ep = df_y2_49.copy()
        df_ep["true_rev_hr"] = y_ep
        if target_kind == "p_mean":
            df_ep["p_min_kw"] = df_ep["p_mean_kw"]  # so local OLS targets P_mean consistently
        df_ep_pw = df_ep[pw_m].copy().reset_index(drop=True)
        tot_ev_full = int(df_ep["true_rev_hr"].sum())
        tot_ev_pw = int(df_ep_pw["true_rev_hr"].sum())
        prev_pct = 100.0 * tot_ev_full / len(df_ep)
        night_ev_hrs = int(((df_ep["true_rev_hr"] == 1) & (df_ep["irr_wm2"] <= 0.0)).sum())
        fdr_pos_ep = df_ep.groupby("feeder")["true_rev_hr"].sum().to_dict()
        fdr_p99_ep = df_y2_49.groupby("feeder")["p_min_kw"].apply(lambda s: float(np.quantile(-s.to_numpy(np.float64), 0.99)))

        if target_kind == "p_min":
            sc_map_ep = {"S0_PV_HU": sc_s0_y2, "PV_Add_30F": sc_pva_y2, "Full_Env_30F": sc_fe_y2}
            cal_map_ep = {"S0_PV_HU": sc_cal_s0, "PV_Add_30F": sc_cal_pva, "Full_Env_30F": sc_cal_fe}
        else:
            sc_map_ep = {"S0_PV_HU": sc_s0_pm, "PV_Add_30F": sc_pva_pm, "Full_Env_30F": sc_fe_pm}
            cal_map_ep = {"S0_PV_HU": sc_cal_s0_pm, "PV_Add_30F": sc_cal_pva_pm, "Full_Env_30F": sc_cal_fe_pm}

        # Fixed PV+HU 30F Stage-2 alerts for Stage-1 placement comparison
        thr_pva_ep = float(np.quantile(cal_map_ep["PV_Add_30F"][neg_cal_ep], 0.99))
        al_pva_ep = v34.simulate_weekly_clock(df_ep, sc_map_ep["PV_Add_30F"], thr_pva_ep, alpha_nom=0.005, use_aci=True, finite_ceil=True)
        fmet_pva_ep = v34.compute_feeder_metrics_rich(df_ep_pw, al_pva_ep[pw_m], hi_pv_base49)

        # Stage-1 placement rows (fixed PV_Add_30F Stage-2 scorer)
        s1_caps = {}
        for r_lbl, sl20 in rosters_k20.items():
            sm = v34.summarize_roster_rich(fmet_pva_ep, sl20, tot_ev_pw, tot_ev_full, fdr_pos_ep, fdr_p99_ep, hi_pv_base49)
            s1_caps[r_lbl] = sm["e2e_cap_pct"]
            expE_rows.append({
                "endpoint": ep_name,
                "description": ep_desc,
                "section": "Stage1_FixedPVAdd30F",
                "arm": r_lbl,
                "event_hours_y2": tot_ev_full,
                "prevalence_pct": prev_pct,
                "night_event_hrs": night_ev_hrs,
                "s1_full_cap_pct": sm["s1_cap_full_pct"],
                "e2e_cap_pct": sm["e2e_cap_pct"],
                "worst_p99_kw": sm["worst_unmon_p99_kw"],
                "fpr_24h_pct": sm["obs_fpr_pct"],
                "night_fp_hrs": sm["night_fp_hrs"],
                "tot_fa_days": sm["tot_fa_days"],
            })

        # Stage-2 scorer rows on fixed S0 Top-20 shortlist
        sl_s0 = rosters_k20["S0_PV_HU"]
        for s_lbl in ["S0_PV_HU", "PV_Add_30F", "Full_Env_30F"]:
            thr_s = float(np.quantile(cal_map_ep[s_lbl][neg_cal_ep], 0.99))
            al_s = v34.simulate_weekly_clock(df_ep, sc_map_ep[s_lbl], thr_s, alpha_nom=0.005, use_aci=True, finite_ceil=True)
            fmet_s = v34.compute_feeder_metrics_rich(df_ep_pw, al_s[pw_m], hi_pv_base49)
            sm = v34.summarize_roster_rich(fmet_s, sl_s0, tot_ev_pw, tot_ev_full, fdr_pos_ep, fdr_p99_ep, hi_pv_base49)
            expE_rows.append({
                "endpoint": ep_name,
                "description": ep_desc,
                "section": "Stage2_FixedS0Top20",
                "arm": s_lbl,
                "event_hours_y2": tot_ev_full,
                "prevalence_pct": prev_pct,
                "night_event_hrs": night_ev_hrs,
                "s1_full_cap_pct": sm["s1_cap_full_pct"],
                "e2e_cap_pct": sm["e2e_cap_pct"],
                "worst_p99_kw": sm["worst_unmon_p99_kw"],
                "fpr_24h_pct": sm["obs_fpr_pct"],
                "night_fp_hrs": sm["night_fp_hrs"],
                "tot_fa_days": sm["tot_fa_days"],
            })

        # Pure-local zero-registry OLS on fixed S0 Top-20 shortlist
        al_pl, _ = simulate_online_local_reg_pure(df_ep, alpha_nom=0.005, use_aci=True, finite_ceil=True, normalize_by_hu=False)
        fmet_pl = v34.compute_feeder_metrics_rich(df_ep_pw, al_pl[pw_m], hi_pv_base49)
        sm_pl = v34.summarize_roster_rich(fmet_pl, sl_s0, tot_ev_pw, tot_ev_full, fdr_pos_ep, fdr_p99_ep, hi_pv_base49)
        expE_rows.append({
            "endpoint": ep_name,
            "description": ep_desc,
            "section": "Stage2_FixedS0Top20",
            "arm": "Local_OLS_PureLocal_ZeroReg",
            "event_hours_y2": tot_ev_full,
            "prevalence_pct": prev_pct,
            "night_event_hrs": night_ev_hrs,
            "s1_full_cap_pct": sm_pl["s1_cap_full_pct"],
            "e2e_cap_pct": sm_pl["e2e_cap_pct"],
            "worst_p99_kw": sm_pl["worst_unmon_p99_kw"],
            "fpr_24h_pct": sm_pl["obs_fpr_pct"],
            "night_fp_hrs": sm_pl["night_fp_hrs"],
            "tot_fa_days": sm_pl["tot_fa_days"],
        })

    df_expE = pd.DataFrame(expE_rows)
    assert int(df_expE["night_fp_hrs"].sum()) == 0
    assert int(df_expE["night_event_hrs"].sum()) == 0

    # Save CSVs & MD5 manifest
    out_files = [
        ("v39_expC_failure_boundary_mechanism.csv", df_expC_mech),
        ("v39_expC_feeder_crossover_trace.csv", df_expC_trace),
        ("v39_expD_pure_local_ols_control.csv", df_expD),
        ("v39_expE_timescale_sensitivity.csv", df_expE),
    ]
    man_rows = []
    for fname, df_out in out_files:
        fp = OUT_DIR / fname
        df_out.to_csv(fp, index=False)
        man_rows.append({
            "filename": fname,
            "rows": len(df_out),
            "bytes": fp.stat().st_size,
            "md5": md5_file(fp),
        })
    pd.DataFrame(man_rows).to_csv(OUT_DIR / "v39_manifest_md5.csv", index=False)

    print(f"\n[v39] ALL 3 DIAGNOSTICS COMPLETE in {time.time()-t0:.1f}s!")
    print("\n=== EXP C SUMMARY (K/N & Mechanism) ===")
    print(df_expC_mech[[
        "cohort", "K", "coverage_K_over_N_pct", "delta_cap_pp", "delta_p99_kw", "delta_fa_days",
        "weak_dom_cluster_pct", "weak_dom_sub80_pct", "worst_unmon_feeder_pvkw", "worst_unmon_feeder_t0wtd"
    ]].to_string(index=False))

    print("\n=== EXP C COHORT HETEROGENEITY ===")
    print(df_expC_mech.drop_duplicates("cohort")[[
        "cohort", "N_feeders", "pv_kw_cv", "pv_hu_median", "pv_hu_cv",
        "spearman_pvkw_vs_pvhu", "spearman_Ff_vs_E99", "spearman_pvkw_vs_trueP99",
        "spearman_E99_vs_trueP99", "frac_zero_pred_freq"
    ]].to_string(index=False))

    print("\n=== EXP C FEEDER CROSSOVER TRACE (Selected K) ===")
    print(df_expC_trace[
        ((df_expC_trace["cohort"] == "HighPV_49") & (df_expC_trace["K"].isin([16, 20, 24, 28])))
        | ((df_expC_trace["cohort"] == "ModPV_Disjoint31") & (df_expC_trace["K"].isin([8, 12, 16])))
    ][[
        "cohort", "K", "policy", "worst_unmon_feeder", "true_p99_kw", "pv_kw_t0", "hu_t0",
        "pv_per_hu_t0", "rank_by_pvkw", "rank_by_t0wtd"
    ]].to_string(index=False))

    print("\n=== EXP D PURE-LOCAL OLS CONTROL (Conservative 0.5% Ceil) ===")
    print(df_expD[df_expD["regime"] == "Conservative_0.5pct_Ceil"][[
        "split", "window", "model", "pooled_auroc", "feeder_mean_auroc", "fpr_24h_pct", "capture_pct", "tot_fa_days"
    ]].to_string(index=False))

    print("\n=== EXP E TIMESCALE SENSITIVITY ===")
    print(df_expE[[
        "endpoint", "section", "arm", "event_hours_y2", "prevalence_pct", "e2e_cap_pct", "tot_fa_days"
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
