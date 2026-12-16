#!/usr/bin/env python3
"""
P09 v33 — Out-of-Sample Confirmations, Table S8 (30F), Exp-4 (30F + Holm) & Audits

Runs strictly after 17_run_v33_canonical.py (imports deterministic 30F helpers, num_threads=4):
  Part A: Res194 5-fold Substation-Grouped LSO (budgets K = 20, 40, 60, 80, 100 + per-fold check,
          including Additive_LR_24F, T0_Weighted_25f_75p99, T0_Rank_25f_75p99, T0_PredP99_Only,
          dual Stage-2 scorers, B=10,000 substation re-rank CIs + TOST at K=20, 40, 80).
  Part B: Swapped-Year (Year 2 -> Year 1, N=49 High-PV, zero Y1 weather leakage on Stage-1 grid,
          dual Stage-2 scorers S0_PV_HU & PV_Add_30F across K=8..28, fixed Climatology_HoDxMo,
          Persist_ClearSky_24h, Persist_NWP_24h, Online_Local_Reg).
  Part C: Table S8 Canonical 30F Online Calibrator Audit (WeeklyBatch_ACI vs RollingQuantile_NoACI,
          Year-1 5-fold OOF median threshold thr_init_y1_med, ALPHA_GRID).
  Part D: Exp-4 Canonical 30F PV-Step Natural Experiment (n=23, 21 subs, 37,164 hi_irr hrs):
          Registry staleness (0..365d + +/-15% PV noise), Shapley decomposition, 7 Holm-adjusted
          paired substation-bootstrap contrasts, Additive_LR_24F, and pre-step placebo DiD.
  Part E: Time-Alignment Audit (2023-04-01 Sat vs 2024-04-01 Mon, DST), N=194 Spearman Audit,
          and unified v33_manifest_md5.csv update.
"""
import argparse
import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

BASE = Path(r"d:\audit_data\grid_p09")
R3_DIR = BASE / "results_r3"
OUT_DIR = BASE / "results_v33"
OUT_DIR.mkdir(parents=True, exist_ok=True)

_spec = importlib.util.spec_from_file_location("v33_core", str(BASE / "scripts" / "17_run_v33_canonical.py"))
v33 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v33)

SEED = v33.SEED
CAL_WEATHER = v33.CAL_WEATHER
DER_STATIC = v33.DER_STATIC
PHYS_INTER = v33.PHYS_INTER
EXTRA_COLS = v33.EXTRA_COLS
S1_PV_HU = v33.S1_PV_HU
S1_FULL = v33.S1_FULL


def eval_stage2_disc(df_ev: pd.DataFrame, y_true: np.ndarray, sc: np.ndarray, pos_fpr_thr: float) -> tuple[float, float, float, float]:
    auroc = float(roc_auc_score(y_true, sc))
    auprc = float(average_precision_score(y_true, sc))
    dl = df_ev["irr_wm2"].to_numpy() > 0.0
    auprc_dl = float(average_precision_score(y_true[dl], sc[dl]))
    rec_06 = 100.0 * float(np.mean(sc[y_true == 1] >= pos_fpr_thr))
    return auroc, auprc, auprc_dl, rec_06


def two_sided_and_tost(arr: np.ndarray, delta: float = 2.0) -> tuple[float, float, float, float, float, float]:
    a = np.asarray(arr, dtype=float)
    ci95_lo, ci95_hi = float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))
    ci90_lo, ci90_hi = float(np.percentile(a, 5.0)), float(np.percentile(a, 95.0))
    p_two = v33.boot_p_ci_inversion(a)
    # Schuirmann TOST p-value: max(P(d <= -delta), P(d >= +delta))
    p_lo = float(np.mean(a <= -delta))
    p_hi = float(np.mean(a >= delta))
    p_tost = max(p_lo, p_hi)
    return ci95_lo, ci95_hi, ci90_lo, ci90_hi, p_two, p_tost


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="ABCDE", help="Subset of A,B,C,D,E to execute")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    parts = {ch.upper() for ch in args.parts.replace(",", "")}
    t0 = time.time()
    print(f"[v33-18] Loading panel & metadata ...")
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
    assert len(NON_INTER_24F) == 24 and len(EQUAL_30F) == 30

    df_res194 = panel[~panel["feeder"].isin(zero_hu_t0)].reset_index(drop=True)
    reg_t0 = meta_asof_t0[~meta_asof_t0["feeder"].isin(zero_hu_t0)].copy()
    reg_t0["substation_id"] = reg_t0["substation"]
    reg_t0["housing_safe"] = reg_t0["housing_units_count"].clip(lower=1.0).astype("float32")
    for c in DER_STATIC + EXTRA_DSO_COLS:
        reg_t0[c] = reg_t0[c].fillna(0.0).astype("float32")
    reg_t0 = reg_t0[["feeder", "substation_id", "housing_safe"] + DER_STATIC + EXTRA_DSO_COLS].sort_values("feeder").reset_index(drop=True)
    r_t0_idx = reg_t0.set_index("feeder")
    res194_fids = list(reg_t0["feeder"].astype(int))

    # =========================================================================
    # PART A: Res194 5-Fold Substation-Grouped LSO (K=20, 40, 60, 80, 100 + per-fold)
    # =========================================================================
    if "A" in parts:
        print(f"[v33-18] Part A: Res194 5-fold LSO + non-saturated K=20,40,80 + TOST ({time.time()-t0:.1f}s) ...")
        gkf = GroupKFold(n_splits=5)
        df_y1_194 = df_res194[df_res194["year_idx"] == 0].copy().reset_index(drop=True)
        df_y2_194 = df_res194[df_res194["year_idx"] == 1][
            ["feeder", "substation_id", "hour_utc", "day_id", "hr_epoch", "month", "p_min_kw", "p_min_per_hu"] + CAL_WEATHER
        ].copy()
        df_y2_194 = v33.recompute_interactions(df_y2_194.merge(reg_t0.drop(columns=["substation_id"]), on="feeder", how="left"))
        df_y2_194["true_rev_hr"] = (df_y2_194["p_min_per_hu"] <= -1.0).astype("int8")
        df_y2_194["cal_week"] = ((df_y2_194["hour_utc"] - Y2_START_UTC).dt.total_seconds() // (7 * 86400)).astype("int32")
        df_y2_194["post_warmup"] = df_y2_194["cal_week"] >= 2
        df_y2_194 = df_y2_194.sort_values(["feeder", "hr_epoch"]).reset_index(drop=True)
        pw_m_194 = df_y2_194["post_warmup"].values
        df_pw_194 = df_y2_194[pw_m_194].copy().reset_index(drop=True)

        fdr_pos_full_194 = df_y2_194.groupby("feeder")["true_rev_hr"].sum().to_dict()
        total_pos_full_194 = int(df_y2_194["true_rev_hr"].sum())
        total_pos_pw_194 = int(df_pw_194["true_rev_hr"].sum())
        fdr_p99_194 = df_y2_194.groupby("feeder")["p_min_kw"].apply(lambda s: float(np.quantile(-s.to_numpy(np.float64), 0.99)))

        RES_ARMS = ["Plain_LR", "Additive_LR_24F", "S0_PV_HU", "S0_PV_Bat_HU", "Direct_30F", "PV_Add_30F", "Full_Env_30F"]
        rmse_err2 = {nm: 0.0 for nm in RES_ARMS}
        rmse_cnt = 0
        oof_s1 = {nm: {} for nm in RES_ARMS}
        oof_p99 = {nm: {} for nm in RES_ARMS}
        oof_al_con = {nm: np.zeros(len(df_y2_194), dtype=bool) for nm in ["S0_PV_HU", "PV_Add_30F", "Full_Env_30F"]}
        oof_al_nom = {nm: np.zeros(len(df_y2_194), dtype=bool) for nm in ["S0_PV_HU", "PV_Add_30F", "Full_Env_30F"]}
        fold_of_fid = {}

        for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(reg_t0, groups=reg_t0["substation_id"])):
            tr_f = set(reg_t0.iloc[tr_idx]["feeder"].astype(int))
            va_f = sorted(list(reg_t0.iloc[va_idx]["feeder"].astype(int)))
            for f in va_f:
                fold_of_fid[f] = fold_idx
            d_tr = df_y1_194[df_y1_194["feeder"].isin(tr_f)].copy().reset_index(drop=True)
            va_m2 = df_y2_194["feeder"].isin(va_f).values
            d_va = df_y2_194[va_m2].copy().reset_index(drop=True)
            y_va_true = d_va["p_min_kw"].to_numpy(np.float64)
            rmse_cnt += len(d_va)

            w_tr = d_tr.groupby("hour_utc", as_index=False)[["month"] + CAL_WEATHER].mean().sort_values("hour_utc").reset_index(drop=True)
            for c in CAL_WEATHER:
                w_tr[c] = w_tr[c].astype("float32")
            sub_va = reg_t0[reg_t0["feeder"].isin(va_f)].copy()
            sub_va["_k"] = 1
            w_tr["_k"] = 1
            grid_va = v33.recompute_interactions(sub_va.merge(w_tr, on="_k").drop(columns=["_k"]))

            u_str = np.unique(d_tr["substation_id"].values)
            cal_str = set(np.random.default_rng(SEED + fold_idx).choice(u_str, size=max(1, int(0.2 * len(u_str))), replace=False))
            cm = d_tr["substation_id"].isin(cal_str).values
            d_fit, d_cal = d_tr[~cm], d_tr[cm]
            neg_c = d_cal["p_min_per_hu"].to_numpy() > -1.0

            for nm in RES_ARMS:
                mdl = v33.fit_model(nm, d_tr, EQUAL_30F, NON_INTER_24F, "p_min_kw", seed=SEED)
                pk = v33.predict_model(mdl, d_va)
                rmse_err2[nm] += float(np.sum((y_va_true - pk) ** 2))
                pg = v33.predict_model(mdl, grid_va)
                eh = -pg / grid_va["housing_safe"].to_numpy(np.float64)
                s1_s = pd.DataFrame({"feeder": grid_va["feeder"].values, "rf": (eh >= 0.5).astype(int)}).groupby("feeder")["rf"].sum()
                p9_s = pd.DataFrame({"feeder": grid_va["feeder"].values, "exp": -pg}).groupby("feeder")["exp"].quantile(0.99)
                for f in va_f:
                    oof_s1[nm][f] = float(s1_s.loc[f])
                    oof_p99[nm][f] = float(p9_s.loc[f])

                if nm in oof_al_con:
                    sc_va = -pk / d_va["housing_safe"].to_numpy(np.float64)
                    mc = v33.fit_model(nm, d_fit, EQUAL_30F, NON_INTER_24F, "p_min_kw", seed=SEED)
                    scc = -v33.predict_model(mc, d_cal) / d_cal["housing_safe"].to_numpy(np.float64)
                    th = float(np.quantile(scc[neg_c], 0.99))
                    oof_al_con[nm][va_m2] = v33.simulate_weekly_clock(d_va, sc_va, th, alpha_nom=0.005, use_aci=True, finite_ceil=True)
                    oof_al_nom[nm][va_m2] = v33.simulate_weekly_clock(d_va, sc_va, th, alpha_nom=0.010, use_aci=True, finite_ceil=False)

        rmse_194 = {nm: float(np.sqrt(rmse_err2[nm] / rmse_cnt)) for nm in RES_ARMS}
        print("[v33-18] Res194 Dual-LSO OOF RMSE:", {k: round(v, 3) for k, v in rmse_194.items()})

        SCORE_194 = {nm: pd.Series(oof_s1[nm]).sort_index() for nm in RES_ARMS}
        P99_194 = {nm: pd.Series(oof_p99[nm]).sort_index() for nm in RES_ARMS}
        SCORE_194["Rule_PV_kW"] = r_t0_idx["PV_systems_kW"].astype(float)
        SCORE_194["Rule_PV_per_HU"] = (r_t0_idx["PV_systems_kW"] / r_t0_idx["housing_safe"]).astype(float)
        SCORE_194["T0_PredP99_Only"] = v33.compute_t0_weighted_series(SCORE_194["S0_PV_HU"], P99_194["S0_PV_HU"], 0.00, "minmax")
        SCORE_194["T0_Weighted_25f_75p99"] = v33.compute_t0_weighted_series(SCORE_194["S0_PV_HU"], P99_194["S0_PV_HU"], 0.25, "minmax")
        SCORE_194["T0_Rank_25f_75p99"] = v33.compute_t0_weighted_series(SCORE_194["S0_PV_HU"], P99_194["S0_PV_HU"], 0.25, "rank")

        F_MET_194_CON = {nm: v33.compute_feeder_metrics_rich(df_pw_194, oof_al_con[nm][pw_m_194], res194_fids) for nm in ["S0_PV_HU", "PV_Add_30F", "Full_Env_30F"]}
        F_MET_194_NOM = {nm: v33.compute_feeder_metrics_rich(df_pw_194, oof_al_nom[nm][pw_m_194], res194_fids) for nm in ["S0_PV_HU", "PV_Add_30F", "Full_Env_30F"]}

        # Per-fold ranking check (R1-M6)
        pf_rows = []
        for Kf_base, label in [(4, "K~20_fold4"), (8, "K~40_fold8"), (16, "K~80_fold16")]:
            sel_cap, sel_t0w, sel_s0, sel_pva = [], [], [], []
            for fi in range(5):
                ff = [f for f in res194_fids if fold_of_fid[f] == fi]
                kf = Kf_base if fi < 4 else Kf_base - (5 * Kf_base - (20 if Kf_base == 4 else (40 if Kf_base == 8 else 80)))
                # Keep exact fold allocation: 20=4*5, 40=8*5, 80=16*5!
                sel_cap += v33.lock_topK(SCORE_194["Rule_PV_kW"].loc[ff], Kf_base)
                sel_s0 += v33.lock_topK(SCORE_194["S0_PV_HU"].loc[ff], Kf_base)
                sel_pva += v33.lock_topK(SCORE_194["PV_Add_30F"].loc[ff], Kf_base)
                t0_fold = v33.compute_t0_weighted_series(SCORE_194["S0_PV_HU"].loc[ff], P99_194["S0_PV_HU"].loc[ff], 0.25, "minmax")
                sel_t0w += v33.lock_topK(t0_fold, Kf_base)
            for nm, sl in [("Rule_PV_kW", sel_cap), ("S0_PV_HU", sel_s0), ("PV_Add_30F", sel_pva), ("T0_Weighted_25f_75p99", sel_t0w)]:
                sc_use = "S0_PV_HU" if nm != "PV_Add_30F" else "PV_Add_30F"
                r = v33.summarize_roster_rich(F_MET_194_CON[sc_use], sl, total_pos_pw_194, total_pos_full_194, fdr_pos_full_194, fdr_p99_194, res194_fids)
                pf_rows.append({"fold_budget": label, "total_K": len(sl), "roster_rule": nm, "scorer": sc_use,
                                "s1_cap_full_pct": r["s1_cap_full_pct"], "worst_unmon_p99_kw": r["worst_unmon_p99_kw"],
                                "con_e2e_cap_pct": r["e2e_cap_pct"], "con_fa_mean_daywt": r["fa_mean_daywt"], "con_tot_fa_days": r["tot_fa_days"]})
        pd.DataFrame(pf_rows).to_csv(OUT_DIR / "v33_tier3_res194_perfold_check.csv", index=False)

        # Full Pooled-OOF budgets K=20, 40, 60, 80, 100
        res_rows = []
        ROSTERS_194 = [
            ("Rule_PV_kW", 1.0, "Rule_PV_kW"),
            ("Rule_PV_per_HU", 0.0, "Rule_PV_per_HU"),
            ("Hybrid_75_25", 0.75, "S0_PV_HU"),
            ("Hybrid_50_50", 0.50, "S0_PV_HU"),
            ("S0_PV_HU", 0.0, "S0_PV_HU"),
            ("PV_Add_30F", 0.0, "PV_Add_30F"),
            ("Full_Env_30F", 0.0, "Full_Env_30F"),
            ("T0_PredP99_Only", 0.0, "T0_PredP99_Only"),
            ("T0_Weighted_25f_75p99", 0.0, "T0_Weighted_25f_75p99"),
            ("T0_Rank_25f_75p99", 0.0, "T0_Rank_25f_75p99"),
        ]
        for K in [20, 40, 60, 80, 100]:
            for rname, rho, skey in ROSTERS_194:
                sl = v33.lock_hybrid(SCORE_194["Rule_PV_kW"], SCORE_194[skey], K, rho)
                for sc_nm in ["S0_PV_HU", "PV_Add_30F"]:
                    rc = v33.summarize_roster_rich(F_MET_194_CON[sc_nm], sl, total_pos_pw_194, total_pos_full_194, fdr_pos_full_194, fdr_p99_194, res194_fids)
                    rn = v33.summarize_roster_rich(F_MET_194_NOM[sc_nm], sl, total_pos_pw_194, total_pos_full_194, fdr_pos_full_194, fdr_p99_194, res194_fids)
                    res_rows.append({
                        "budget_K": K, "roster_rule": rname, "stage2_scorer": sc_nm,
                        "dual_lso_rmse_kw": rmse_194.get(skey, np.nan),
                        "s1_cap_full_pct": rc["s1_cap_full_pct"], "worst_unmon_p99_kw": rc["worst_unmon_p99_kw"],
                        "con_e2e_cap_pct": rc["e2e_cap_pct"], "con_fa_mean_daywt": rc["fa_mean_daywt"], "con_fa_p90": rc["fa_p90"], "con_tot_fa_days": rc["tot_fa_days"],
                        "nom_e2e_cap_pct": rn["e2e_cap_pct"], "nom_fa_mean_daywt": rn["fa_mean_daywt"], "nom_tot_fa_days": rn["tot_fa_days"],
                    })
        # Also save clean RMSE summary rows for Additive_LR_24F vs S0 vs trees
        for nm in RES_ARMS:
            res_rows.append({
                "budget_K": 0, "roster_rule": f"RMSE_ONLY_{nm}", "stage2_scorer": nm,
                "dual_lso_rmse_kw": rmse_194[nm], "s1_cap_full_pct": np.nan, "worst_unmon_p99_kw": np.nan,
                "con_e2e_cap_pct": np.nan, "con_fa_mean_daywt": np.nan, "con_fa_p90": np.nan, "con_tot_fa_days": np.nan,
                "nom_e2e_cap_pct": np.nan, "nom_fa_mean_daywt": np.nan, "nom_tot_fa_days": np.nan,
            })
        pd.DataFrame(res_rows).to_csv(OUT_DIR / "v33_tier3_res194_5fold_30f.csv", index=False)

        # B=10,000 substation re-rank bootstrap + TOST at K=20, 40, 80 (Res194)
        sub_194_ids = r_t0_idx["substation_id"].loc[res194_fids].to_numpy(np.int64)
        u_subs_194 = sorted(set(sub_194_ids.tolist()))
        sub194_to_idx = {s: [i for i, ss in enumerate(sub_194_ids) if ss == s] for s in u_subs_194}
        draws_194 = np.random.default_rng(SEED).integers(0, len(u_subs_194), size=(v33.B_CRIT, len(u_subs_194)))

        a_pv_194 = SCORE_194["Rule_PV_kW"].loc[res194_fids].to_numpy(float)
        a_p99_194 = fdr_p99_194.loc[res194_fids].to_numpy(float)
        a_f_s0 = SCORE_194["S0_PV_HU"].loc[res194_fids].to_numpy(float)
        a_p99_s0 = P99_194["S0_PV_HU"].loc[res194_fids].to_numpy(float)
        a_f_pva = SCORE_194["PV_Add_30F"].loc[res194_fids].to_numpy(float)

        tp_s0_194 = np.array([F_MET_194_CON["S0_PV_HU"][f]["tp"] for f in res194_fids], dtype=np.int64)
        pos_194 = np.array([F_MET_194_CON["S0_PV_HU"][f]["pos"] for f in res194_fids], dtype=np.int64)
        fad_s0_194 = np.array([F_MET_194_CON["S0_PV_HU"][f]["fa_days"] for f in res194_fids], dtype=np.int64)
        vd_194 = np.array([F_MET_194_CON["S0_PV_HU"][f]["valid_days"] for f in res194_fids], dtype=np.int64)

        tp_pva_194 = np.array([F_MET_194_CON["PV_Add_30F"][f]["tp"] for f in res194_fids], dtype=np.int64)
        fad_pva_194 = np.array([F_MET_194_CON["PV_Add_30F"][f]["fa_days"] for f in res194_fids], dtype=np.int64)
        tp_fe_194 = np.array([F_MET_194_CON["Full_Env_30F"][f]["tp"] for f in res194_fids], dtype=np.int64)
        fad_fe_194 = np.array([F_MET_194_CON["Full_Env_30F"][f]["fa_days"] for f in res194_fids], dtype=np.int64)

        ci_194_rows = []
        for K in [20, 40, 80]:
            for cname, mode, rho in [
                ("T0_Weighted_25f_75p99_vs_Rule_PV_kW", "t0w", 0.0),
                ("T0_Rank_25f_75p99_vs_Rule_PV_kW", "t0r", 0.0),
                ("T0_PredP99_Only_vs_Rule_PV_kW", "t0p99", 0.0),
                ("Hybrid_75_25_vs_Rule_PV_kW", "hyb", 0.75),
                ("Hybrid_50_50_vs_Rule_PV_kW", "hyb", 0.50),
                ("S0_PV_HU_vs_Rule_PV_kW", "s0", 0.0),
                ("PV_Add_30F_vs_Rule_PV_kW", "pva", 0.0),
                ("Fixed_S0_PVAdd30F_vs_S0_Linear", "sc_pva_vs_s0", 0.0),
                ("Fixed_S0_FullEnv30F_vs_S0_Linear", "sc_fe_vs_s0", 0.0),
            ]:
                dc, dp, df, dfm = np.empty(v33.B_CRIT), np.empty(v33.B_CRIT), np.empty(v33.B_CRIT), np.empty(v33.B_CRIT)
                for b in range(v33.B_CRIT):
                    pl = np.array([i for si in draws_194[b] for i in sub194_to_idx[u_subs_194[si]]], dtype=np.int64)
                    Kb = max(1, min(len(pl) - 1, int(round(K * len(pl) / len(res194_fids)))))
                    ord_pv = np.lexsort((pl, -a_pv_194[pl]))
                    s_pv, u_pv = pl[ord_pv[:Kb]], pl[ord_pv[Kb:]]
                    ord_s0 = np.lexsort((pl, -a_f_s0[pl]))
                    s_s0, u_s0 = pl[ord_s0[:Kb]], pl[ord_s0[Kb:]]
                    den = max(1, int(pos_194[pl].sum()))

                    if mode in ("sc_pva_vs_s0", "sc_fe_vs_s0"):
                        tp_b = tp_pva_194 if mode == "sc_pva_vs_s0" else tp_fe_194
                        fad_b = fad_pva_194 if mode == "sc_pva_vs_s0" else fad_fe_194
                        dc[b] = 100.0 * (tp_b[s_s0].sum() - tp_s0_194[s_s0].sum()) / den
                        dp[b] = 0.0
                        df[b] = float(fad_b[s_s0].sum() - fad_s0_194[s_s0].sum())
                        vds = max(1, int(vd_194[s_s0].sum()))
                        dfm[b] = 365.0 * df[b] / vds
                    else:
                        if mode == "s0":
                            sA, uA = s_s0, u_s0
                            tpA, fadA = tp_s0_194, fad_s0_194
                        elif mode == "pva":
                            ord_pva = np.lexsort((pl, -a_f_pva[pl]))
                            sA, uA = pl[ord_pva[:Kb]], pl[ord_pva[Kb:]]
                            tpA, fadA = tp_pva_194, fad_pva_194
                        elif mode == "hyb":
                            kc = int(round(Kb * rho))
                            rem = pl[ord_pv[kc:]]
                            ord_r = np.lexsort((rem, -a_f_s0[rem]))
                            sA = np.concatenate([pl[ord_pv[:kc]], rem[ord_r[:Kb - kc]]])
                            uA = rem[ord_r[Kb - kc:]]
                            tpA, fadA = tp_s0_194, fad_s0_194
                        else:
                            fp_p, pp_p = a_f_s0[pl], a_p99_s0[pl]
                            if mode == "t0p99":
                                sc_p = pp_p
                            elif mode == "t0r":
                                sc_p = 0.25 * pd.Series(fp_p).rank(pct=True).to_numpy() + 0.75 * pd.Series(pp_p).rank(pct=True).to_numpy()
                            else:
                                fn_ = (fp_p - fp_p.min()) / max(fp_p.max() - fp_p.min(), 1e-9)
                                pn_ = (pp_p - pp_p.min()) / max(pp_p.max() - pp_p.min(), 1e-9)
                                sc_p = 0.25 * fn_ + 0.75 * pn_
                            ord_a = np.lexsort((pl, -sc_p))
                            sA, uA = pl[ord_a[:Kb]], pl[ord_a[Kb:]]
                            tpA, fadA = tp_s0_194, fad_s0_194

                        tpB, fadB = tp_s0_194, fad_s0_194
                        dc[b] = 100.0 * (tpA[sA].sum() - tpB[s_pv].sum()) / den
                        dp[b] = float(a_p99_194[uA].max() - a_p99_194[u_pv].max()) if len(uA) > 0 and len(u_pv) > 0 else 0.0
                        df[b] = float(fadA[sA].sum() - fadB[s_pv].sum())
                        vds = max(1, int(vd_194[sA].sum()))
                        dfm[b] = 365.0 * fadA[sA].sum() / vds - 365.0 * fadB[s_pv].sum() / max(1, int(vd_194[s_pv].sum()))

                # Compute exact sample point estimate too
                if mode in ("sc_pva_vs_s0", "sc_fe_vs_s0"):
                    sl_s0 = v33.lock_topK(SCORE_194["S0_PV_HU"], K)
                    rA = v33.summarize_roster_rich(F_MET_194_CON["PV_Add_30F" if mode == "sc_pva_vs_s0" else "Full_Env_30F"], sl_s0, total_pos_pw_194, total_pos_full_194, fdr_pos_full_194, fdr_p99_194, res194_fids)
                    rB = v33.summarize_roster_rich(F_MET_194_CON["S0_PV_HU"], sl_s0, total_pos_pw_194, total_pos_full_194, fdr_pos_full_194, fdr_p99_194, res194_fids)
                else:
                    kmap = {"t0w": "T0_Weighted_25f_75p99", "t0r": "T0_Rank_25f_75p99", "t0p99": "T0_PredP99_Only", "s0": "S0_PV_HU", "pva": "PV_Add_30F", "hyb": "S0_PV_HU"}
                    slA = v33.lock_hybrid(SCORE_194["Rule_PV_kW"], SCORE_194[kmap[mode]], K, rho)
                    slB = v33.lock_topK(SCORE_194["Rule_PV_kW"], K)
                    rA = v33.summarize_roster_rich(F_MET_194_CON["PV_Add_30F" if mode == "pva" else "S0_PV_HU"], slA, total_pos_pw_194, total_pos_full_194, fdr_pos_full_194, fdr_p99_194, res194_fids)
                    rB = v33.summarize_roster_rich(F_MET_194_CON["S0_PV_HU"], slB, total_pos_pw_194, total_pos_full_194, fdr_pos_full_194, fdr_p99_194, res194_fids)

                c95_l, c95_h, c90_l, c90_h, p_c, p_tost = two_sided_and_tost(dc, delta=2.0)
                p95_l, p95_h, _, _, p_p99, _ = two_sided_and_tost(dp, delta=2.0)
                f95_l, f95_h, _, _, p_fd, _ = two_sided_and_tost(df, delta=2.0)
                fm95_l, fm95_h, _, _, p_fm, _ = two_sided_and_tost(dfm, delta=2.0)
                ci_194_rows.append({
                    "budget_K": K, "contrast": cname,
                    "cap_delta_pt_pp": rA["e2e_cap_pct"] - rB["e2e_cap_pct"],
                    "cap_ci95_lo": c95_l, "cap_ci95_hi": c95_h,
                    "cap_ci90_lo": c90_l, "cap_ci90_hi": c90_h,
                    "cap_p_boot": p_c, "cap_p_tost_2pp": p_tost,
                    "p99_delta_pt_kw": rA["worst_unmon_p99_kw"] - rB["worst_unmon_p99_kw"],
                    "p99_ci95_lo": p95_l, "p99_ci95_hi": p95_h, "p99_p_boot": p_p99,
                    "fa_days_delta_pt": rA["tot_fa_days"] - rB["tot_fa_days"],
                    "fa_days_ci95_lo": f95_l, "fa_days_ci95_hi": f95_h, "fa_days_p_boot": p_fd,
                    "fa_mean_delta_pt": rA["fa_mean_daywt"] - rB["fa_mean_daywt"],
                    "fa_mean_ci95_lo": fm95_l, "fa_mean_ci95_hi": fm95_h, "fa_mean_p_boot": p_fm,
                    "prob_weak_dom_vs_cap": float(np.mean((dc >= 0) & (dp <= 0) & (df <= 0))) if "vs_Rule_PV_kW" in cname else np.nan,
                })
        pd.DataFrame(ci_194_rows).to_csv(OUT_DIR / "v33_tier3_res194_substation_cis.csv", index=False)

    # =========================================================================
    # PART B: Swapped-Year (Year 2 -> Year 1, zero Y1 weather leakage, dual scorer)
    # =========================================================================
    if "B" in parts:
        print(f"[v33-18] Part B: Swapped-Year (Y2 -> Y1) confirmation + fixed Climatology ({time.time()-t0:.1f}s) ...")
        # Train on Y2 Low-PV86 (using Y2 training data), Stage-1 grid on Y1_start registry + STRICTLY Y2 weather!
        df_y2_tr = df_res194[(df_res194["year_idx"] == 1) & (df_res194["feeder"].isin(low_pv_lso86))].copy().reset_index(drop=True)
        w_y2_tr = df_y2_tr.groupby("hour_utc", as_index=False)[["month"] + CAL_WEATHER].mean().sort_values("hour_utc").reset_index(drop=True)
        for c in CAL_WEATHER:
            w_y2_tr[c] = w_y2_tr[c].astype("float32")

        reg_y1_all = meta_start[~meta_start["feeder"].isin(zero_hu_t0)].copy()
        reg_y1_all["substation_id"] = reg_y1_all["substation"]
        reg_y1_all["housing_safe"] = reg_y1_all["housing_units_count"].clip(lower=1.0).astype("float32")
        for c in DER_STATIC + EXTRA_DSO_COLS:
            reg_y1_all[c] = reg_y1_all[c].fillna(0.0).astype("float32")
        reg_y1_hi = reg_y1_all[reg_y1_all["feeder"].isin(hi_pv_base49)].sort_values("feeder").reset_index(drop=True)
        r_y1_hi = reg_y1_hi.set_index("feeder")

        sub_y1_hi = reg_y1_hi[["feeder", "substation_id", "housing_safe"] + DER_STATIC + EXTRA_DSO_COLS].copy()
        sub_y1_hi["_k"] = 1
        w_y2_tr["_k"] = 1
        grid_hi_y2weather = v33.recompute_interactions(sub_y1_hi.merge(w_y2_tr, on="_k").drop(columns=["_k"]))

        df_y1_hi = df_res194[(df_res194["year_idx"] == 0) & (df_res194["feeder"].isin(hi_pv_base49))][
            ["feeder", "substation_id", "hour_utc", "day_id", "hr_epoch", "month", "p_min_kw", "p_min_per_hu"] + CAL_WEATHER
        ].copy()
        df_y1_hi = v33.recompute_interactions(df_y1_hi.merge(reg_y1_hi[["feeder", "housing_safe"] + DER_STATIC + EXTRA_DSO_COLS], on="feeder", how="left"))
        df_y1_hi["true_rev_hr"] = (df_y1_hi["p_min_per_hu"] <= -1.0).astype("int8")
        df_y1_hi["cal_week"] = ((df_y1_hi["hour_utc"] - Y1_START_UTC).dt.total_seconds() // (7 * 86400)).astype("int32")
        df_y1_hi["post_warmup"] = df_y1_hi["cal_week"] >= 2
        df_y1_hi = df_y1_hi.sort_values(["feeder", "hr_epoch"]).reset_index(drop=True)
        pw_m_sw = df_y1_hi["post_warmup"].values
        df_pw_sw = df_y1_hi[pw_m_sw].copy().reset_index(drop=True)

        fdr_pos_full_sw = df_y1_hi.groupby("feeder")["true_rev_hr"].sum().to_dict()
        total_pos_full_sw = int(df_y1_hi["true_rev_hr"].sum())
        total_pos_pw_sw = int(df_pw_sw["true_rev_hr"].sum())
        fdr_p99_sw = df_y1_hi.groupby("feeder")["p_min_kw"].apply(lambda s: float(np.quantile(-s.to_numpy(np.float64), 0.99)))

        u_sw = np.unique(df_y2_tr["substation_id"].values)
        cal_sw = set(np.random.default_rng(SEED).choice(u_sw, size=max(1, int(0.2 * len(u_sw))), replace=False))
        cm_sw = df_y2_tr["substation_id"].isin(cal_sw).values
        d_fit_sw, d_cal_sw = df_y2_tr[~cm_sw], df_y2_tr[cm_sw]
        neg_c_sw = d_cal_sw["p_min_per_hu"].to_numpy() > -1.0

        SW_SCORE_MAP = {"Rule_PV_kW": r_y1_hi["PV_systems_kW"].astype(float), "Rule_PV_per_HU": (r_y1_hi["PV_systems_kW"] / r_y1_hi["housing_safe"]).astype(float)}
        SW_P99 = {}
        SW_SCORES_Y1, SW_THR, SW_AL_CON, SW_RMSE = {}, {}, {}, {}
        y1_true_kw = df_y1_hi["p_min_kw"].to_numpy(np.float64)
        for nm in RES_ARMS:
            mdl = v33.fit_model(nm, df_y2_tr, EQUAL_30F, NON_INTER_24F, "p_min_kw", seed=SEED)
            pk = v33.predict_model(mdl, df_y1_hi)
            SW_RMSE[nm] = float(np.sqrt(np.mean((y1_true_kw - pk) ** 2)))
            SW_SCORES_Y1[nm] = -pk / df_y1_hi["housing_safe"].to_numpy(np.float64)
            pg = v33.predict_model(mdl, grid_hi_y2weather)
            eh = -pg / grid_hi_y2weather["housing_safe"].to_numpy(np.float64)
            SW_SCORE_MAP[nm] = pd.DataFrame({"feeder": grid_hi_y2weather["feeder"].values, "rf": (eh >= 0.5).astype(int)}).groupby("feeder")["rf"].sum().astype(float)
            SW_P99[nm] = pd.DataFrame({"feeder": grid_hi_y2weather["feeder"].values, "exp": -pg}).groupby("feeder")["exp"].quantile(0.99).astype(float)
            mc = v33.fit_model(nm, d_fit_sw, EQUAL_30F, NON_INTER_24F, "p_min_kw", seed=SEED)
            scc = -v33.predict_model(mc, d_cal_sw) / d_cal_sw["housing_safe"].to_numpy(np.float64)
            SW_THR[nm] = float(np.quantile(scc[neg_c_sw], 0.99))
            SW_AL_CON[nm] = v33.simulate_weekly_clock(df_y1_hi, SW_SCORES_Y1[nm], SW_THR[nm], alpha_nom=0.005, use_aci=True, finite_ceil=True)

        SW_SCORE_MAP["T0_PredP99_Only"] = v33.compute_t0_weighted_series(SW_SCORE_MAP["S0_PV_HU"], SW_P99["S0_PV_HU"], 0.00, "minmax")
        SW_SCORE_MAP["T0_Weighted_25f_75p99"] = v33.compute_t0_weighted_series(SW_SCORE_MAP["S0_PV_HU"], SW_P99["S0_PV_HU"], 0.25, "minmax")
        SW_SCORE_MAP["T0_Rank_25f_75p99"] = v33.compute_t0_weighted_series(SW_SCORE_MAP["S0_PV_HU"], SW_P99["S0_PV_HU"], 0.25, "rank")

        F_MET_SW = {nm: v33.compute_feeder_metrics_rich(df_pw_sw, SW_AL_CON[nm][pw_m_sw], hi_pv_base49) for nm in ["S0_PV_HU", "PV_Add_30F", "Full_Env_30F"]}

        # Swapped-Year bootstrap setup (49 feeders, 41 subs)
        sub_sw_ids = r_y1_hi["substation_id"].loc[hi_pv_base49].to_numpy(np.int64)
        u_subs_sw = sorted(set(sub_sw_ids.tolist()))
        subsw_to_idx = {s: [i for i, ss in enumerate(sub_sw_ids) if ss == s] for s in u_subs_sw}
        draws_sw = np.random.default_rng(SEED).integers(0, len(u_subs_sw), size=(v33.B_GRID, len(u_subs_sw)))
        a_pv_sw = SW_SCORE_MAP["Rule_PV_kW"].loc[hi_pv_base49].to_numpy(float)
        a_p99_sw = fdr_p99_sw.loc[hi_pv_base49].to_numpy(float)
        a_f_s0_sw = SW_SCORE_MAP["S0_PV_HU"].loc[hi_pv_base49].to_numpy(float)
        a_p99_s0_sw = SW_P99["S0_PV_HU"].loc[hi_pv_base49].to_numpy(float)

        sw_rows = []
        for K in [8, 12, 16, 20, 24, 28]:
            for rname, rho, skey in [
                ("Rule_PV_kW", 1.0, "Rule_PV_kW"),
                ("Hybrid_75_25", 0.75, "S0_PV_HU"),
                ("Hybrid_50_50", 0.50, "S0_PV_HU"),
                ("S0_PV_HU", 0.0, "S0_PV_HU"),
                ("PV_Add_30F", 0.0, "PV_Add_30F"),
                ("Full_Env_30F", 0.0, "Full_Env_30F"),
                ("T0_PredP99_Only", 0.0, "T0_PredP99_Only"),
                ("T0_Weighted_25f_75p99", 0.0, "T0_Weighted_25f_75p99"),
                ("T0_Rank_25f_75p99", 0.0, "T0_Rank_25f_75p99"),
            ]:
                sl = v33.lock_hybrid(SW_SCORE_MAP["Rule_PV_kW"], SW_SCORE_MAP[skey], K, rho)
                for sc_nm in ["S0_PV_HU", "PV_Add_30F"]:
                    r = v33.summarize_roster_rich(F_MET_SW[sc_nm], sl, total_pos_pw_sw, total_pos_full_sw, fdr_pos_full_sw, fdr_p99_sw, hi_pv_base49)
                    p_weak = np.nan
                    if sc_nm == "S0_PV_HU" and rname in ("Hybrid_75_25", "Hybrid_50_50", "T0_PredP99_Only", "T0_Weighted_25f_75p99", "T0_Rank_25f_75p99"):
                        tp_a = np.array([F_MET_SW["S0_PV_HU"][f]["tp"] for f in hi_pv_base49], dtype=np.int64)
                        pos_a = np.array([F_MET_SW["S0_PV_HU"][f]["pos"] for f in hi_pv_base49], dtype=np.int64)
                        fad_a = np.array([F_MET_SW["S0_PV_HU"][f]["fa_days"] for f in hi_pv_base49], dtype=np.int64)
                        dc, dp, df = np.empty(v33.B_GRID), np.empty(v33.B_GRID), np.empty(v33.B_GRID)
                        for b in range(v33.B_GRID):
                            pl = np.array([i for si in draws_sw[b] for i in subsw_to_idx[u_subs_sw[si]]], dtype=np.int64)
                            Kb = max(1, min(len(pl) - 1, int(round(K * len(pl) / len(hi_pv_base49)))))
                            ord_pv = np.lexsort((pl, -a_pv_sw[pl]))
                            sB, uB = pl[ord_pv[:Kb]], pl[ord_pv[Kb:]]
                            kc = int(round(Kb * rho))
                            if kc > 0:
                                rem = pl[ord_pv[kc:]]
                                ord_r = np.lexsort((rem, -a_f_s0_sw[rem]))
                                sA = np.concatenate([pl[ord_pv[:kc]], rem[ord_r[:Kb - kc]]])
                                uA = rem[ord_r[Kb - kc:]]
                            else:
                                fp_p, pp_p = a_f_s0_sw[pl], a_p99_s0_sw[pl]
                                if rname == "T0_PredP99_Only":
                                    sc_p = pp_p
                                elif rname == "T0_Rank_25f_75p99":
                                    sc_p = 0.25 * pd.Series(fp_p).rank(pct=True).to_numpy() + 0.75 * pd.Series(pp_p).rank(pct=True).to_numpy()
                                else:
                                    fn_ = (fp_p - fp_p.min()) / max(fp_p.max() - fp_p.min(), 1e-9)
                                    pn_ = (pp_p - pp_p.min()) / max(pp_p.max() - pp_p.min(), 1e-9)
                                    sc_p = 0.25 * fn_ + 0.75 * pn_
                                ord_a = np.lexsort((pl, -sc_p))
                                sA, uA = pl[ord_a[:Kb]], pl[ord_a[Kb:]]
                            den = max(1, int(pos_a[pl].sum()))
                            dc[b] = 100.0 * (tp_a[sA].sum() - tp_a[sB].sum()) / den
                            dp[b] = float(a_p99_sw[uA].max() - a_p99_sw[uB].max()) if len(uA) > 0 and len(uB) > 0 else 0.0
                            df[b] = float(fad_a[sA].sum() - fad_a[sB].sum())
                        p_weak = float(np.mean((dc >= 0) & (dp <= 0) & (df <= 0)))
                    sw_rows.append({
                        "budget_K": K, "roster_rule": rname, "stage2_scorer": sc_nm,
                        "dual_lso_rmse_kw": SW_RMSE.get(skey, np.nan),
                        "s1_cap_full_pct": r["s1_cap_full_pct"], "worst_unmon_p99_kw": r["worst_unmon_p99_kw"],
                        "con_e2e_cap_pct": r["e2e_cap_pct"], "con_fa_mean_daywt": r["fa_mean_daywt"],
                        "con_fa_p90": r["fa_p90"], "con_tot_fa_days": r["tot_fa_days"],
                        "prob_weak_dom_vs_cap": p_weak,
                    })
        pd.DataFrame(sw_rows).to_csv(OUT_DIR / "v33_tier3_swapped_year_y2_to_y1.csv", index=False)

        # Swapped-Year Stage-2 comparison on fixed S0_PV_HU Top-20
        s0_sw_top20 = v33.lock_topK(SW_SCORE_MAP["S0_PV_HU"], 20)
        df_y1_hi["hod"] = df_y1_hi["hour_utc"].dt.hour.astype("int32")
        df_y2_tr["hod"] = df_y2_tr["hour_utc"].dt.hour.astype("int32")
        # Fixed daylight Climatology on Y2 LoPV training baseline
        y2_mean_pvhu = float(df_y2_tr["pv_per_hu"].mean())
        df_y2_tr["pos_exp_hu"] = np.maximum(0.0, -df_y2_tr["p_min_per_hu"].to_numpy(np.float64))
        clim_sw_tbl = df_y2_tr.groupby(["month", "hod"], as_index=False)["pos_exp_hu"].mean().rename(columns={"pos_exp_hu": "clim_base"})
        df_y1_hi = df_y1_hi.merge(clim_sw_tbl, on=["month", "hod"], how="left")
        irr_sw = df_y1_hi["irr_wm2"].to_numpy(np.float64)
        clim_sw_sc = np.where(irr_sw > 1.0, df_y1_hi["clim_base"].fillna(0.0).to_numpy(np.float64) * (df_y1_hi["pv_per_hu"].to_numpy(np.float64) / max(y2_mean_pvhu, 1e-6)), 0.0)
        cal_clim_sw = d_cal_sw.assign(hod=d_cal_sw["hour_utc"].dt.hour.astype("int32")).merge(clim_sw_tbl, on=["month", "hod"], how="left")
        clim_cal_sw_sc = np.where(cal_clim_sw["irr_wm2"].to_numpy(np.float64) > 1.0, cal_clim_sw["clim_base"].fillna(0.0).to_numpy(np.float64) * (cal_clim_sw["pv_per_hu"].to_numpy(np.float64) / max(y2_mean_pvhu, 1e-6)), 0.0)

        df_y1_hi = df_y1_hi.sort_values(["feeder", "hr_epoch"]).reset_index(drop=True)
        y1_grp = df_y1_hi.groupby("feeder")
        pmin_sw = df_y1_hi["p_min_per_hu"].to_numpy(np.float64)
        lag24_sw = (-y1_grp["p_min_per_hu"].shift(24).fillna(0.0)).to_numpy(np.float64)
        lag24_val_sw = y1_grp["p_min_per_hu"].shift(24).notna().to_numpy()
        lag1_sw = (-y1_grp["p_min_per_hu"].shift(1).fillna(0.0)).to_numpy(np.float64)
        lag1_val_sw = y1_grp["p_min_per_hu"].shift(1).notna().to_numpy()
        irr24_sw = y1_grp["irr_wm2"].shift(24).fillna(0.0).to_numpy(np.float64)
        clr_sw = v33.haurwitz_clearsky_ghi(df_y1_hi["hour_utc"])
        df_y1_hi["clr_sw"] = clr_sw
        clr24_sw = df_y1_hi.groupby("feeder")["clr_sw"].shift(24).fillna(0.0).to_numpy(np.float64)
        nwp24_sw = np.clip(-y1_grp["p_min_per_hu"].shift(24).fillna(0.0).to_numpy(np.float64), 0.0, None) * np.where(irr24_sw > 20.0, np.clip(irr_sw / np.maximum(irr24_sw, 1.0), 0.0, 3.0), 0.0)
        clr_sc_sw = np.clip(-y1_grp["p_min_per_hu"].shift(24).fillna(0.0).to_numpy(np.float64), 0.0, None) * np.where((clr24_sw > 20.0) & (clr_sw > 1.0), np.clip(clr_sw / np.maximum(clr24_sw, 1.0), 0.0, 3.0), 0.0)

        al_olr_sw, sc_olr_sw = v33.simulate_online_local_reg(df_y1_hi, SW_THR["S0_PV_HU"], alpha_nom=0.005, use_aci=True, finite_ceil=True, fallback_scores=SW_SCORES_Y1["S0_PV_HU"])

        df_pw_sw = df_y1_hi[df_y1_hi["post_warmup"].values].copy().reset_index(drop=True)
        pw_sw_m = df_y1_hi["post_warmup"].values
        m_sw20 = df_y1_hi["feeder"].isin(s0_sw_top20).values & pw_sw_m
        df_sw20 = df_y1_hi[m_sw20].copy()
        yt_sw20 = df_sw20["true_rev_hr"].to_numpy()
        total_pos_pw_sw = int(df_pw_sw["true_rev_hr"].sum())

        sw_s2_rows = []
        for b_nm, sc_all, al_pre, thr_b, vmask in [
            ("Linear_S0", SW_SCORES_Y1["S0_PV_HU"], SW_AL_CON["S0_PV_HU"], SW_THR["S0_PV_HU"], None),
            ("PV_Add_30F", SW_SCORES_Y1["PV_Add_30F"], SW_AL_CON["PV_Add_30F"], SW_THR["PV_Add_30F"], None),
            ("Full_Env_30F", SW_SCORES_Y1["Full_Env_30F"], SW_AL_CON["Full_Env_30F"], SW_THR["Full_Env_30F"], None),
            ("Online_Local_Reg", sc_olr_sw, al_olr_sw, SW_THR["S0_PV_HU"], None),
            ("Climatology_HoDxMo", clim_sw_sc, None, float(np.quantile(clim_cal_sw_sc[neg_c_sw], 0.99)), None),
            ("Persist_ClearSky_24h", clr_sc_sw, None, SW_THR["S0_PV_HU"], lag24_val_sw),
            ("Persist_NWP_24h", nwp24_sw, None, SW_THR["S0_PV_HU"], lag24_val_sw),
            ("Persist_Lag24h_Daily", lag24_sw, None, SW_THR["S0_PV_HU"], lag24_val_sw),
            ("Persist_Lag1h_UpperBound", lag1_sw, None, SW_THR["S0_PV_HU"], lag1_val_sw),
        ]:
            al = al_pre if al_pre is not None else v33.simulate_weekly_clock(df_y1_hi, sc_all, thr_b, alpha_nom=0.005, use_aci=True, finite_ceil=True, valid_score_mask=vmask)
            fm = v33.compute_feeder_metrics_rich(df_pw_sw, al[pw_sw_m], hi_pv_base49)
            rs = v33.summarize_roster_rich(fm, s0_sw_top20, total_pos_pw_sw, total_pos_full_sw, fdr_pos_full_sw, fdr_p99_sw, hi_pv_base49)
            sc20 = sc_all[m_sw20]
            q_pos = float(np.quantile(sc20[yt_sw20 == 0], 1.0 - 0.006))
            auroc, auprc, auprc_dl, rec_06 = eval_stage2_disc(df_sw20, yt_sw20, sc20, q_pos)
            if b_nm == "Climatology_HoDxMo":
                assert auroc > 0.80 and rs["night_fp_hrs"] == 0, f"Swapped Climatology check failed: {auroc}, {rs['night_fp_hrs']}"
            sw_s2_rows.append({
                "scorer": b_nm, "auroc": auroc, "auprc": auprc, "pooled_rec_0p6pct": rec_06,
                "obs_fpr_pct": rs["obs_fpr_pct"], "night_fp_hrs": rs["night_fp_hrs"],
                "con_e2e_cap_pct": rs["e2e_cap_pct"], "con_fa_mean_daywt": rs["fa_mean_daywt"], "con_tot_fa_days": rs["tot_fa_days"],
            })
        pd.DataFrame(sw_s2_rows).to_csv(OUT_DIR / "v33_tier3_swapped_year_stage2.csv", index=False)

    # =========================================================================
    # PART C: Table S8 Canonical 30F Online Calibrator Audit (WeeklyBatch_ACI vs RollingQuantile)
    # =========================================================================
    if "C" in parts:
        print(f"[v33-18] Part C: Table S8 canonical 30F ACI vs RQ + 5-fold Y1 OOF threshold ({time.time()-t0:.1f}s) ...")
        df_y1_lo86 = df_res194[(df_res194["year_idx"] == 0) & (df_res194["feeder"].isin(low_pv_lso86))].copy().reset_index(drop=True)
        reg_lo86 = meta_start[meta_start["feeder"].isin(low_pv_lso86)].sort_values("feeder").reset_index(drop=True)
        reg_hi49_t0 = reg_t0[reg_t0["feeder"].isin(hi_pv_base49)].sort_values("feeder").reset_index(drop=True)
        r_hi_t0 = reg_hi49_t0.set_index("feeder")

        df_y2_hi49 = df_res194[(df_res194["year_idx"] == 1) & (df_res194["feeder"].isin(hi_pv_base49))][
            ["feeder", "substation_id", "hour_utc", "day_id", "hr_epoch", "month", "p_min_kw", "p_min_per_hu"] + CAL_WEATHER
        ].copy()
        df_y2_hi49 = v33.recompute_interactions(df_y2_hi49.merge(reg_t0.drop(columns=["substation_id"]), on="feeder", how="left"))
        df_y2_hi49["true_rev_hr"] = (df_y2_hi49["p_min_per_hu"] <= -1.0).astype("int8")
        df_y2_hi49["cal_week"] = ((df_y2_hi49["hour_utc"] - Y2_START_UTC).dt.total_seconds() // (7 * 86400)).astype("int32")
        df_y2_hi49["post_warmup"] = df_y2_hi49["cal_week"] >= 2
        df_y2_hi49 = df_y2_hi49.sort_values(["feeder", "hr_epoch"]).reset_index(drop=True)
        pw_m_49 = df_y2_hi49["post_warmup"].values
        df_pw_49 = df_y2_hi49[pw_m_49].copy().reset_index(drop=True)
        tot_pos_pw_49 = int(df_pw_49["true_rev_hr"].sum())
        tot_pos_full_49 = int(df_y2_hi49["true_rev_hr"].sum())
        fpos_49 = df_y2_hi49.groupby("feeder")["true_rev_hr"].sum().to_dict()
        fp99_49 = df_y2_hi49.groupby("feeder")["p_min_kw"].apply(lambda s: float(np.quantile(-s.to_numpy(np.float64), 0.99)))

        # 5-fold Y1 OOF threshold median vs 20% internal split
        w_y1_lo = df_y1_lo86.groupby("hour_utc", as_index=False)[["month"] + CAL_WEATHER].mean().sort_values("hour_utc").reset_index(drop=True)
        for c in CAL_WEATHER:
            w_y1_lo[c] = w_y1_lo[c].astype("float32")
        sub_hi_y1 = reg_hi49_t0.copy()
        sub_hi_y1["_k"] = 1
        w_y1_lo["_k"] = 1
        grid_49 = v33.recompute_interactions(sub_hi_y1.merge(w_y1_lo, on="_k").drop(columns=["_k"]))

        gkf_y1 = GroupKFold(n_splits=5)
        u_86 = np.unique(df_y1_lo86["substation_id"].values)
        cal_86 = set(np.random.default_rng(SEED).choice(u_86, size=max(1, int(0.2 * len(u_86))), replace=False))
        cm86 = df_y1_lo86["substation_id"].isin(cal_86).values
        d_fit86, d_cal86 = df_y1_lo86[~cm86], df_y1_lo86[cm86]
        neg_c86 = d_cal86["p_min_per_hu"].to_numpy() > -1.0

        S8_SCORES, S8_TOP20, S8_THR_20PCT, S8_THR_5FOLD_MED = {}, {}, {}, {}
        for nm in ["S0_PV_HU", "PV_Add_30F", "Full_Env_30F"]:
            mdl = v33.fit_model(nm, df_y1_lo86, EQUAL_30F, NON_INTER_24F, "p_min_kw", seed=SEED)
            S8_SCORES[nm] = -v33.predict_model(mdl, df_y2_hi49) / df_y2_hi49["housing_safe"].to_numpy(np.float64)
            pg = v33.predict_model(mdl, grid_49)
            eh = -pg / grid_49["housing_safe"].to_numpy(np.float64)
            s1_map = pd.DataFrame({"feeder": grid_49["feeder"].values, "rf": (eh >= 0.5).astype(int)}).groupby("feeder")["rf"].sum()
            S8_TOP20[nm] = v33.lock_topK(s1_map, 20)
            mc = v33.fit_model(nm, d_fit86, EQUAL_30F, NON_INTER_24F, "p_min_kw", seed=SEED)
            scc = -v33.predict_model(mc, d_cal86) / d_cal86["housing_safe"].to_numpy(np.float64)
            S8_THR_20PCT[nm] = float(np.quantile(scc[neg_c86], 0.99))

            fold_q = []
            for tr_i, va_i in gkf_y1.split(reg_lo86, groups=reg_lo86["substation"]):
                tr_f = set(reg_lo86.iloc[tr_i]["feeder"].astype(int))
                va_f = set(reg_lo86.iloc[va_i]["feeder"].astype(int))
                mf = v33.fit_model(nm, df_y1_lo86[df_y1_lo86["feeder"].isin(tr_f)], EQUAL_30F, NON_INTER_24F, "p_min_kw", seed=SEED)
                dfv = df_y1_lo86[df_y1_lo86["feeder"].isin(va_f)]
                scv = -v33.predict_model(mf, dfv) / dfv["housing_safe"].to_numpy(np.float64)
                nv = dfv["p_min_per_hu"].to_numpy() > -1.0
                fold_q.append(float(np.quantile(scv[nv], 0.99)))
            S8_THR_5FOLD_MED[nm] = float(np.median(fold_q))

        s8_rows = []
        for init_mode, thr_dict in [("Y1_20pct_SubSplit", S8_THR_20PCT), ("Y1_5Fold_OOF_Med", S8_THR_5FOLD_MED)]:
            for roster_nm, sl in [("Fixed_S0_Top20", S8_TOP20["S0_PV_HU"]), ("Own_Top20", None)]:
                for sc_nm in ["S0_PV_HU", "PV_Add_30F", "Full_Env_30F"]:
                    if init_mode == "Y1_5Fold_OOF_Med" and (roster_nm != "Fixed_S0_Top20" or sc_nm != "PV_Add_30F"):
                        pass
                    sl_use = S8_TOP20[sc_nm] if sl is None else sl
                    for alpha_nom in [0.0025, 0.005, 0.010, 0.015, 0.020]:
                        for cal_nm, use_aci, fceil in [
                            ("WeeklyBatch_ACI_Ceil", True, True),
                            ("WeeklyBatch_ACI_Emp", True, False),
                            ("RollingQuantile_NoACI_Ceil", False, True),
                            ("RollingQuantile_NoACI_Emp", False, False),
                        ]:
                            if init_mode == "Y1_5Fold_OOF_Med" and alpha_nom not in (0.005, 0.010):
                                continue
                            al = v33.simulate_weekly_clock(df_y2_hi49, S8_SCORES[sc_nm], thr_dict[sc_nm], alpha_nom=alpha_nom, use_aci=use_aci, finite_ceil=fceil)
                            fm = v33.compute_feeder_metrics_rich(df_pw_49, al[pw_m_49], hi_pv_base49)
                            r = v33.summarize_roster_rich(fm, sl_use, tot_pos_pw_49, tot_pos_full_49, fpos_49, fp99_49, hi_pv_base49)
                            s8_rows.append({
                                "init_cal": init_mode, "roster": roster_nm, "scorer": sc_nm, "calibrator": cal_nm,
                                "alpha_nom": alpha_nom, "thr_init": thr_dict[sc_nm],
                                "obs_fpr_pct": r["obs_fpr_pct"], "daylight_fpr_pct": r["daylight_fpr_pct"],
                                "dep_rec_pct": r["dep_rec_pct"], "e2e_cap_pct": r["e2e_cap_pct"],
                                "fa_mean_daywt": r["fa_mean_daywt"], "fa_p90": r["fa_p90"], "tot_fa_days": r["tot_fa_days"],
                            })
        pd.DataFrame(s8_rows).to_csv(OUT_DIR / "v33_table_s8_30f_aci_vs_rq.csv", index=False)

    # =========================================================================
    # PART D: Exp-4 Canonical 30F Registry Staleness, Shapley, Holm Contrasts & Placebo DiD
    # =========================================================================
    if "D" in parts:
        print(f"[v33-18] Part D: Exp-4 canonical 30F staleness, Shapley + Holm & placebo DiD ({time.time()-t0:.1f}s) ...")
        der_steps = pd.read_csv(BASE / "results" / "audit_der_steps.csv")
        c23_raw = der_steps[(der_steps["PV_systems_kW_delta"] >= 15.0) & (~der_steps["feeder"].isin(zero_hu_t0))].copy()
        meta_s = meta_v11.sort_values(["feeder", "date"]).copy()
        meta_s["dpv"] = meta_s.groupby("feeder")["PV_systems_kW"].diff()
        first_step = meta_s[meta_s["dpv"] >= 15.0].groupby("feeder", as_index=False)["date"].first().rename(columns={"date": "step_utc"})
        p_sort = df_res194.sort_values(["feeder", "hour_utc"]).reset_index(drop=True)
        tr_dates = p_sort.groupby("feeder")["hour_utc"].agg(t_min="min", t_max="max").reset_index()
        cand23 = c23_raw[["feeder"]].merge(feeder_sub_map, on="feeder").merge(first_step, on="feeder").merge(tr_dates, on="feeder")
        cand23 = cand23[((cand23["step_utc"] - cand23["t_min"]).dt.days >= 60) & ((cand23["t_max"] - cand23["step_utc"]).dt.days >= 60)].copy()
        cand23 = cand23[["feeder", "substation_id", "step_utc"]].sort_values("feeder").reset_index(drop=True)
        focal_fids = list(cand23["feeder"].astype(int))
        focal_subs = set(cand23["substation_id"].astype(int))
        assert len(cand23) == 23 and len(focal_subs) == 21, f"Unexpected cand23: {len(cand23)}, {len(focal_subs)}"

        # Extract exact pre-step frozen DER columns (immediately before step_utc) for each focal feeder
        pre_step_cols = DER_STATIC + EXTRA_DSO_COLS + ["housing_safe"]
        pre_records = []
        for _, row in cand23.iterrows():
            fid = int(row["feeder"])
            st = row["step_utc"]
            pre_row = p_sort[(p_sort["feeder"] == fid) & (p_sort["hour_utc"] < st)].iloc[-1]
            rec = {"feeder": fid}
            for c in pre_step_cols:
                rec[c] = float(pre_row[c])
            pre_records.append(rec)
        pre_df = pd.DataFrame(pre_records)

        df_tr_e4 = p_sort[~p_sort["substation_id"].isin(focal_subs)].copy().reset_index(drop=True)
        df_e4_post = p_sort[p_sort["irr_wm2"] >= 300.0].merge(cand23[["feeder", "step_utc"]], on="feeder", how="inner")
        df_e4_post = df_e4_post[df_e4_post["hour_utc"] >= df_e4_post["step_utc"]].copy().reset_index(drop=True)
        assert len(df_e4_post) == 37164, f"Expected 37164 hi_irr hrs, got {len(df_e4_post)}"

        # Fit canonical 30F models on unseen substations (predicting hourly p_mean_kw)
        E4_ARMS = ["Plain_LR", "Additive_LR_24F", "S0_PV_HU", "Direct_30F", "PV_Add_30F", "Full_Env_30F"]
        E4_MOD = {nm: v33.fit_model(nm, df_tr_e4, EQUAL_30F, NON_INTER_24F, "p_mean_kw", seed=SEED) for nm in E4_ARMS}

        # Build counterfactual stale DataFrames
        def make_e4_df(lag_days: int | None = None, pv_noise_pct: float = 0.0) -> tuple[pd.DataFrame, np.ndarray]:
            df_tmp = df_e4_post.copy()
            if lag_days is None:
                # Fully frozen pre-step registry across entire post-step period
                stale_mask = np.ones(len(df_tmp), dtype=bool)
            elif lag_days == 0:
                stale_mask = np.zeros(len(df_tmp), dtype=bool)
            else:
                stale_mask = (df_tmp["hour_utc"] < df_tmp["step_utc"] + pd.Timedelta(days=lag_days)).to_numpy()

            if np.any(stale_mask):
                df_pre_m = df_tmp[["feeder"]].merge(pre_df, on="feeder", how="left")
                for c in pre_step_cols:
                    vals = df_tmp[c].to_numpy(np.float32).copy()
                    vals[stale_mask] = df_pre_m[c].to_numpy(np.float32)[stale_mask]
                    df_tmp[c] = vals
            if pv_noise_pct != 0.0:
                df_tmp["PV_systems_kW"] = (df_tmp["PV_systems_kW"] * (1.0 + pv_noise_pct / 100.0)).astype("float32")
            df_tmp = v33.recompute_interactions(df_tmp)
            return df_tmp, stale_mask

        df_e4_upd, _ = make_e4_df(lag_days=0)
        df_e4_frz, _ = make_e4_df(lag_days=None)
        y_e4_true = df_e4_upd["p_mean_kw"].to_numpy(np.float64)

        # Precompute hourly predictions on Updated & Frozen
        pred_upd = {nm: v33.predict_model(E4_MOD[nm], df_e4_upd) for nm in E4_ARMS}
        pred_frz = {nm: v33.predict_model(E4_MOD[nm], df_e4_frz) for nm in E4_ARMS}
        sq_upd = {nm: (y_e4_true - pred_upd[nm]) ** 2 for nm in E4_ARMS}
        sq_frz = {nm: (y_e4_true - pred_frz[nm]) ** 2 for nm in E4_ARMS}

        # Substation-clustered bootstrap on the 21 focal substations (B=10,000)
        e4_sub_ids = df_e4_upd["substation_id"].to_numpy(np.int64)
        u_e4_subs = sorted(focal_subs)
        sub_sq_upd = {nm: np.array([sq_upd[nm][e4_sub_ids == s].sum() for s in u_e4_subs]) for nm in E4_ARMS}
        sub_sq_frz = {nm: np.array([sq_frz[nm][e4_sub_ids == s].sum() for s in u_e4_subs]) for nm in E4_ARMS}
        sub_cnt_e4 = np.array([int((e4_sub_ids == s).sum()) for s in u_e4_subs], dtype=np.float64)
        draws_e4 = np.random.default_rng(SEED).integers(0, len(u_e4_subs), size=(v33.B_CRIT, len(u_e4_subs)))

        def e4_boot_rmse(sub_sq_vec: np.ndarray) -> np.ndarray:
            num = np.sum(sub_sq_vec[draws_e4], axis=1)
            den = np.sum(sub_cnt_e4[draws_e4], axis=1)
            return np.sqrt(num / den)

        # 7 Primary Exp-4 Paired Contrasts (all Holm-adjusted together) + Shapley breakdown
        CONTRAST_SPECS = [
            ("C1_Registry_Updated_vs_Frozen_PV_Add_30F", "diff", (sub_sq_upd["PV_Add_30F"], sub_sq_frz["PV_Add_30F"])),
            ("C2_Registry_Updated_vs_Frozen_Full_Env_30F", "diff", (sub_sq_upd["Full_Env_30F"], sub_sq_frz["Full_Env_30F"])),
            ("C3_Model_PV_Add_30F_vs_Direct_30F_Updated", "diff", (sub_sq_upd["PV_Add_30F"], sub_sq_upd["Direct_30F"])),
            ("C4_Model_Full_Env_30F_vs_Direct_30F_Updated", "diff", (sub_sq_upd["Full_Env_30F"], sub_sq_upd["Direct_30F"])),
            ("C5_Model_PV_Add_30F_vs_S0_PV_HU_Updated", "diff", (sub_sq_upd["PV_Add_30F"], sub_sq_upd["S0_PV_HU"])),
            ("C6_Bilinear_S0_vs_Additive_LR_24F_Updated", "diff", (sub_sq_upd["S0_PV_HU"], sub_sq_upd["Additive_LR_24F"])),
            ("C7_Additive_LR_24F_vs_Plain_LR_Updated", "diff", (sub_sq_upd["Additive_LR_24F"], sub_sq_upd["Plain_LR"])),
        ]
        e4_contrast_rows = []
        raw_pvals = []
        boot_vecs = {}
        pts = {}
        for cid, _, (sA, sB) in CONTRAST_SPECS:
            pt = float(np.sqrt(sA.sum() / sub_cnt_e4.sum()) - np.sqrt(sB.sum() / sub_cnt_e4.sum()))
            bv = e4_boot_rmse(sA) - e4_boot_rmse(sB)
            p_raw = v33.boot_p_ci_inversion(bv)
            pts[cid] = pt
            boot_vecs[cid] = bv
            raw_pvals.append(p_raw)
        p_holm = v33.holm_adjust(raw_pvals)
        for idx, (cid, _, (sA, sB)) in enumerate(CONTRAST_SPECS):
            bv = boot_vecs[cid]
            e4_contrast_rows.append({
                "contrast_id": cid, "n_feeders": 23, "n_subs": 21, "total_hi_hrs": len(df_e4_upd),
                "rmse_A": float(np.sqrt(sA.sum() / sub_cnt_e4.sum())),
                "rmse_B": float(np.sqrt(sB.sum() / sub_cnt_e4.sum())),
                "delta_kw": pts[cid],
                "ci95_lo": float(np.percentile(bv, 2.5)), "ci95_hi": float(np.percentile(bv, 97.5)),
                "p_boot_raw": raw_pvals[idx], "p_holm_7": float(p_holm[idx]),
            })

        # Add Shapley decomposition rows (Direct_30F -> PV_Add_30F, Plain_LR -> Full_Env_30F, Additive_LR_24F -> Full_Env_30F)
        for m0, m1 in [("Direct_30F", "PV_Add_30F"), ("Direct_30F", "Full_Env_30F"), ("Additive_LR_24F", "Full_Env_30F"), ("S0_PV_HU", "Full_Env_30F")]:
            r00 = np.sqrt(sub_sq_frz[m0].sum() / sub_cnt_e4.sum())
            r01 = np.sqrt(sub_sq_upd[m0].sum() / sub_cnt_e4.sum())
            r10 = np.sqrt(sub_sq_frz[m1].sum() / sub_cnt_e4.sum())
            r11 = np.sqrt(sub_sq_upd[m1].sum() / sub_cnt_e4.sum())
            b00, b01, b10, b11 = e4_boot_rmse(sub_sq_frz[m0]), e4_boot_rmse(sub_sq_upd[m0]), e4_boot_rmse(sub_sq_frz[m1]), e4_boot_rmse(sub_sq_upd[m1])
            sh_tot = b11 - b00
            sh_reg = 0.5 * ((b01 - b00) + (b11 - b10))
            sh_mod = 0.5 * ((b10 - b00) + (b11 - b01))
            sh_int = (b11 - b01) - (b10 - b00)
            sh_diff = sh_reg - sh_mod
            for comp, val_pt, b_vec in [
                ("Total_Combined", float(r11 - r00), sh_tot),
                ("Shapley_Registry", float(0.5 * ((r01 - r00) + (r11 - r10))), sh_reg),
                ("Shapley_Model", float(0.5 * ((r10 - r00) + (r11 - r01))), sh_mod),
                ("Interaction_Term", float((r11 - r01) - (r10 - r00)), sh_int),
                ("Diff_Reg_Minus_Mod", float(0.5 * ((r01 - r00) + (r11 - r10)) - 0.5 * ((r10 - r00) + (r11 - r01))), sh_diff),
            ]:
                e4_contrast_rows.append({
                    "contrast_id": f"Shapley_{m0}_to_{m1}__{comp}", "n_feeders": 23, "n_subs": 21, "total_hi_hrs": len(df_e4_upd),
                    "rmse_A": float(r11), "rmse_B": float(r00), "delta_kw": val_pt,
                    "ci95_lo": float(np.percentile(b_vec, 2.5)), "ci95_hi": float(np.percentile(b_vec, 97.5)),
                    "p_boot_raw": v33.boot_p_ci_inversion(b_vec), "p_holm_7": np.nan,
                })
        pd.DataFrame(e4_contrast_rows).to_csv(OUT_DIR / "v33_exp4_30f_contrasts_holm.csv", index=False)

        # Staleness curve (0..365d + PV noise -15/+15%)
        stale_rows = []
        for sc_lbl, lag_d, noise_p in [
            ("Stale_0d", 0, 0.0), ("Stale_30d", 30, 0.0), ("Stale_60d", 60, 0.0),
            ("Stale_90d", 90, 0.0), ("Stale_180d", 180, 0.0), ("Stale_365d", 365, 0.0),
            ("Frozen_All", None, 0.0), ("PV_noise_-15pct", 0, -15.0), ("PV_noise_+15pct", 0, 15.0),
        ]:
            df_s, smask = make_e4_df(lag_days=lag_d, pv_noise_pct=noise_p)
            n_subs_st = int(df_s.loc[smask, "substation_id"].nunique()) if np.any(smask) else 0
            for nm in E4_ARMS:
                pk = v33.predict_model(E4_MOD[nm], df_s)
                stale_rows.append({
                    "scenario": sc_lbl, "lag_days": -1 if lag_d is None else lag_d, "noise_pct": noise_p, "arm": nm,
                    "rmse_hi_irr": float(np.sqrt(np.mean((y_e4_true - pk) ** 2))),
                    "stale_hi_hrs": int(smask.sum()), "total_hi_hrs": len(df_s),
                    "stale_hi_frac": float(np.mean(smask)), "n_stale_subs": n_subs_st,
                    "n_feeders": 23, "n_subs": 21,
                })
        pd.DataFrame(stale_rows).to_csv(OUT_DIR / "v33_exp4_30f_staleness.csv", index=False)

        # 45-day Pre-Step Placebo DiD vs PV-invariant control feeders outside 21 focal subs
        der_steps = pd.read_csv(BASE / "results" / "audit_der_steps.csv")
        ctrl_fids = sorted(list(der_steps.loc[(~der_steps["feeder"].isin(zero_hu_t0)) & (der_steps["PV_systems_kW_delta"] == 0.0), "feeder"].astype(int)))
        ctrl_fids = [f for f in ctrl_fids if int(feeder_sub_map.loc[feeder_sub_map["feeder"] == f, "substation_id"].iloc[0]) not in focal_subs]
        # Pre-step window [-60d, -30d) vs [-30d, 0) strictly before step_utc on focal feeders,
        # paired on calendar dates with ctrl_fids (assigning matching step dates round-robin across ctrl)
        p_pre_hi = p_sort[p_sort["irr_wm2"] >= 300.0].merge(cand23[["feeder", "step_utc"]], on="feeder", how="inner")
        w1_tr = p_pre_hi[(p_pre_hi["hour_utc"] >= p_pre_hi["step_utc"] - pd.Timedelta(days=60)) & (p_pre_hi["hour_utc"] < p_pre_hi["step_utc"] - pd.Timedelta(days=30))].copy()
        w2_tr = p_pre_hi[(p_pre_hi["hour_utc"] >= p_pre_hi["step_utc"] - pd.Timedelta(days=30)) & (p_pre_hi["hour_utc"] < p_pre_hi["step_utc"])].copy()

        # Use median focal step date for PV-invariant control feeders (exact simultaneous calendar contrast without focal spill)
        ctrl_step_map = pd.DataFrame({"feeder": ctrl_fids, "step_utc": [cand23["step_utc"].iloc[i % len(cand23)] for i in range(len(ctrl_fids))]})
        p_ctrl_hi = p_sort[p_sort["irr_wm2"] >= 300.0].merge(ctrl_step_map, on="feeder", how="inner")
        w1_ct = p_ctrl_hi[(p_ctrl_hi["hour_utc"] >= p_ctrl_hi["step_utc"] - pd.Timedelta(days=60)) & (p_ctrl_hi["hour_utc"] < p_ctrl_hi["step_utc"] - pd.Timedelta(days=30))].copy()
        w2_ct = p_ctrl_hi[(p_ctrl_hi["hour_utc"] >= p_ctrl_hi["step_utc"] - pd.Timedelta(days=30)) & (p_ctrl_hi["hour_utc"] < p_ctrl_hi["step_utc"])].copy()

        did_rows = []
        rng_did = np.random.default_rng(SEED)
        ctrl_subs = sorted(set(w1_ct["substation_id"].astype(int).tolist()))
        for nm in E4_ARMS:
            e1_tr = (w1_tr["p_mean_kw"].to_numpy(float) - v33.predict_model(E4_MOD[nm], w1_tr)) ** 2
            e2_tr = (w2_tr["p_mean_kw"].to_numpy(float) - v33.predict_model(E4_MOD[nm], w2_tr)) ** 2
            e1_ct = (w1_ct["p_mean_kw"].to_numpy(float) - v33.predict_model(E4_MOD[nm], w1_ct)) ** 2
            e2_ct = (w2_ct["p_mean_kw"].to_numpy(float) - v33.predict_model(E4_MOD[nm], w2_ct)) ** 2
            tr_delta = float(np.sqrt(e2_tr.mean()) - np.sqrt(e1_tr.mean()))
            ct_delta = float(np.sqrt(e2_ct.mean()) - np.sqrt(e1_ct.mean()))
            did_pt = tr_delta - ct_delta

            # Substation-cluster bootstrap for placebo DiD
            tr_s1 = np.array([e1_tr[w1_tr["substation_id"].to_numpy() == s].sum() for s in u_e4_subs])
            tr_c1 = np.array([(w1_tr["substation_id"].to_numpy() == s).sum() for s in u_e4_subs], dtype=float)
            tr_s2 = np.array([e2_tr[w2_tr["substation_id"].to_numpy() == s].sum() for s in u_e4_subs])
            tr_c2 = np.array([(w2_tr["substation_id"].to_numpy() == s).sum() for s in u_e4_subs], dtype=float)
            ct_s1 = np.array([e1_ct[w1_ct["substation_id"].to_numpy() == s].sum() for s in ctrl_subs])
            ct_c1 = np.array([(w1_ct["substation_id"].to_numpy() == s).sum() for s in ctrl_subs], dtype=float)
            ct_s2 = np.array([e2_ct[w2_ct["substation_id"].to_numpy() == s].sum() for s in ctrl_subs])
            ct_c2 = np.array([(w2_ct["substation_id"].to_numpy() == s).sum() for s in ctrl_subs], dtype=float)

            b_tr = rng_did.integers(0, len(u_e4_subs), size=(v33.B_GRID, len(u_e4_subs)))
            b_ct = rng_did.integers(0, len(ctrl_subs), size=(v33.B_GRID, len(ctrl_subs)))
            td_b = np.sqrt(np.sum(tr_s2[b_tr], 1) / np.maximum(1, np.sum(tr_c2[b_tr], 1))) - np.sqrt(np.sum(tr_s1[b_tr], 1) / np.maximum(1, np.sum(tr_c1[b_tr], 1)))
            cd_b = np.sqrt(np.sum(ct_s2[b_ct], 1) / np.maximum(1, np.sum(ct_c2[b_ct], 1))) - np.sqrt(np.sum(ct_s1[b_ct], 1) / np.maximum(1, np.sum(ct_c1[b_ct], 1)))
            did_b = td_b - cd_b
            did_rows.append({
                "arm": nm, "n_treated_fdr": len(focal_fids), "n_treated_subs": len(u_e4_subs), "n_ctrl_fdr": len(ctrl_fids),
                "treated_pre_delta_kw": tr_delta, "ctrl_pre_delta_kw": ct_delta, "placebo_did_kw": did_pt,
                "did_ci95_lo": float(np.percentile(did_b, 2.5)), "did_ci95_hi": float(np.percentile(did_b, 97.5)),
                "did_p_boot": v33.boot_p_ci_inversion(did_b),
            })
        pd.DataFrame(did_rows).to_csv(OUT_DIR / "v33_exp4_30f_placebo_did.csv", index=False)

    # =========================================================================
    # PART E: Time-Alignment Audit, N=194 Spearman Audit & Unified MD5 Manifest
    # =========================================================================
    if "E" in parts:
        print(f"[v33-18] Part E: Time-alignment audit, N=194 Spearman & MD5 manifest ({time.time()-t0:.1f}s) ...")
        ta_rows = []
        for y_idx, y_lbl, y_start in [(0, "Year1_2023_04_01_Sat", Y1_START_UTC), (1, "Year2_2024_04_01_Mon", Y2_START_UTC)]:
            dy = df_res194[df_res194["year_idx"] == y_idx].copy()
            dy["cal_week"] = ((dy["hour_utc"] - y_start).dt.total_seconds() // (7 * 86400)).astype("int32")
            dy_pw = dy[dy["cal_week"] >= 2]
            day_hrs = dy_pw.groupby(["feeder", "day_id"])["hour_utc"].count()
            ta_rows.append({
                "period": y_lbl, "start_weekday": y_start.day_name(), "n_feeders": int(dy["feeder"].nunique()),
                "total_rows": int(len(dy)), "min_cal_week": int(dy["cal_week"].min()), "max_cal_week": int(dy["cal_week"].max()),
                "post_warmup_rows": int(len(dy_pw)), "post_warmup_days_per_feeder_med": float(dy_pw.groupby("feeder")["day_id"].nunique().median()),
                "day_hrs_min": int(day_hrs.min()), "day_hrs_p5": float(np.percentile(day_hrs, 5)),
                "day_hrs_max": int(day_hrs.max()), "pct_days_24h": float(100.0 * (day_hrs == 24).mean()),
                "pct_days_23h_dst_or_gap": float(100.0 * (day_hrs == 23).mean()),
                "pct_days_25h_dst": float(100.0 * (day_hrs == 25).mean()),
            })
        pd.DataFrame(ta_rows).to_csv(OUT_DIR / "v33_time_alignment_audit.csv", index=False)

        if "A" in parts:
            # Full N=194 cross-feeder Spearman audit (actual EpA & EpB vs Stage-1 scores)
            y2_epa_194 = pd.Series(fdr_pos_full_194).loc[res194_fids].to_numpy(float)
            y2_epb_194 = fdr_p99_194.loc[res194_fids].to_numpy(float)
            sp_rows = []
            for nm in ["Rule_PV_kW", "Rule_PV_per_HU", "S0_PV_HU", "PV_Add_30F", "T0_Weighted_25f_75p99", "T0_PredP99_Only"]:
                sc_v = SCORE_194[nm].loc[res194_fids].to_numpy(float)
                r_a, p_a = spearmanr(sc_v, y2_epa_194)
                r_b, p_b = spearmanr(sc_v, y2_epb_194)
                # Substation-clustered 95% CI
                ba = np.array([spearmanr(sc_v[np.array([i for si in draws_194[b] for i in sub194_to_idx[u_subs_194[si]]])],
                                         y2_epa_194[np.array([i for si in draws_194[b] for i in sub194_to_idx[u_subs_194[si]]])])[0] for b in range(v33.B_GRID)])
                bb = np.array([spearmanr(sc_v[np.array([i for si in draws_194[b] for i in sub194_to_idx[u_subs_194[si]]])],
                                         y2_epb_194[np.array([i for si in draws_194[b] for i in sub194_to_idx[u_subs_194[si]]])])[0] for b in range(v33.B_GRID)])
                sp_rows.append({
                    "cohort": "Res194_5Fold_Y2", "ranker": nm, "n_feeders": len(res194_fids),
                    "spearman_epa": float(r_a), "epa_ci95_lo": float(np.percentile(ba, 2.5)), "epa_ci95_hi": float(np.percentile(ba, 97.5)),
                    "spearman_epb_p99": float(r_b), "epb_ci95_lo": float(np.percentile(bb, 2.5)), "epb_ci95_hi": float(np.percentile(bb, 97.5)),
                })
            pd.DataFrame(sp_rows).to_csv(OUT_DIR / "v33_spearman_n194_audit.csv", index=False)

        # Rebuild unified v33 MD5 manifest covering ALL v33_*.csv
        man_rows = [{"filename": p.name, "bytes": p.stat().st_size, "md5": v33.md5_file(p)}
                    for p in sorted(OUT_DIR.glob("v33_*.csv")) if p.name != "v33_manifest_md5.csv"]
        pd.DataFrame(man_rows).to_csv(OUT_DIR / "v33_manifest_md5.csv", index=False)
        print(f"[v33-18] DONE in {time.time()-t0:.1f}s! Unified manifest covers {len(man_rows)} CSV files.")


if __name__ == "__main__":
    main()
