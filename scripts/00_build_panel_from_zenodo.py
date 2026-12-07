#!/usr/bin/env python3
"""
Standalone CLI Upstream Ingestion Script for FeederBW v1.1 (Zenodo 10.5281/zenodo.19550073)
Downloads and MD5-verifies official Zenodo archives (8.55 GB 1-min telemetry + weather + v1.1 metadata)
and builds `panel_joined.parquet` + `results/audit_der_steps.csv` + `results_r3/feeder_metadata_v1_1.csv`
locally without requiring Google Colab or Google Drive.

Usage:
    python scripts/00_build_panel_from_zenodo.py --data-dir ./p09_data
"""

import argparse
import hashlib
import json
import re
import subprocess
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ZENODO_V10_BASE = "https://zenodo.org/api/records/17831177/files"
ZENODO_V11_META_SPEC = (
    "https://zenodo.org/api/records/19550073/files/feeder_metadata.csv/content",
    177870,
    "d93ced868ce0c9600ec8bce6b0df196c",
)

BATCH_SPECS = [
    ("weather_data.parquet", 105578255, "6f4263241741e2b59722f024f17bbacf"),
    ("feeder_measurement_data_001-040.zip", 1697455667, "9aeb811da458e9137e7318f918b74b30"),
    ("feeder_measurement_data_041-080.zip", 1694329072, "c9d616dc746943a5f72e4175911170c2"),
    ("feeder_measurement_data_081-120.zip", 1685824608, "6979a158742641310cbe1c480b59f1d2"),
    ("feeder_measurement_data_121-160.zip", 1697631248, "773df953e799e3ce9b84463b001df3f8"),
    ("feeder_measurement_data_161-200.zip", 1667802546, "c237f9a0ccb3cb3ff09bb59caaf529b7"),
]


def md5_file(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def fetch_verified(url: str, dst: Path, exp_size: int, exp_md5: str) -> None:
    if dst.exists() and dst.stat().st_size == exp_size and md5_file(dst) == exp_md5:
        print(f"[CACHED OK] {dst.name} (md5={exp_md5})")
        return
    print(f"[DOWNLOADING] {dst.name} ({exp_size / 1e6:.1f} MB) ...")
    subprocess.check_call(["curl", "-fSL", "--retry", "5", "--retry-delay", "3", url, "-o", str(dst)])
    got_md5 = md5_file(dst)
    if dst.stat().st_size != exp_size or got_md5 != exp_md5:
        raise RuntimeError(f"Checksum/size mismatch for {dst.name}: got {got_md5}, expected {exp_md5}")


def extract_feeder_id(name: str) -> int:
    nums = re.findall(r"\d+", Path(name).stem)
    return int(nums[-1]) if nums else -1


def main() -> None:
    parser = argparse.ArgumentParser(description="Build FeederBW v1.1 hourly panel from public Zenodo archives.")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()

    base = args.data_dir.resolve()
    raw_dir = base / "raw_zenodo"
    r1_dir = base / "results"
    r3_dir = base / "results_r3"
    for d in (raw_dir, r1_dir, r3_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Fetch pinned FeederBW v1.1 feeder_metadata.csv (Zenodo record 19550073; exact MD5 lock)
    meta_v11_path = r3_dir / "feeder_metadata_v1_1.csv"
    fetch_verified(ZENODO_V11_META_SPEC[0], meta_v11_path, ZENODO_V11_META_SPEC[1], ZENODO_V11_META_SPEC[2])

    # 2. Fetch weather + 5 telemetry zip batches & verify official MD5s
    for fname, exp_sz, exp_md5 in BATCH_SPECS:
        fetch_verified(f"{ZENODO_V10_BASE}/{fname}/content", raw_dir / fname, exp_sz, exp_md5)

    # 3. Aggregate 1-minute feeder telemetry to hourly panel (>= 30 valid minutes/hour)
    t0 = time.time()
    hourly_parts = []
    for fname, _, _ in BATCH_SPECS[1:]:
        with zipfile.ZipFile(raw_dir / fname, "r") as zf:
            for m in sorted(n for n in zf.namelist() if n.endswith(".parquet")):
                fid = extract_feeder_id(m)
                with zf.open(m) as f:
                    df = pd.read_parquet(
                        f,
                        columns=[
                            "timestamp_UTC", "voltage_one_phase_V", "active_power_kW",
                            "reactive_power_kVar", "apparent_power_kVA",
                            "l1_apparent_current_A", "l2_apparent_current_A",
                            "l3_apparent_current_A", "lpen_apparent_current_A",
                        ],
                    )
                ts = pd.to_datetime(df["timestamp_UTC"], utc=True)
                df["hour_utc"] = ts.dt.floor("h")
                df["p_net_kw"] = df["active_power_kW"].astype("float32")
                df["p_abs_kw"] = df["p_net_kw"].abs()
                df["is_reverse"] = (df["p_net_kw"] < 0).astype("float32")
                df["q_net_kvar"] = df["reactive_power_kVar"].astype("float32")
                I3 = df[["l1_apparent_current_A", "l2_apparent_current_A", "l3_apparent_current_A"]].abs().astype("float32")
                i_mean = I3.mean(axis=1)
                i_max = I3.max(axis=1)
                df["i_max_a"] = i_max
                df["i_pen_a"] = df["lpen_apparent_current_A"].abs().astype("float32")
                df["phase_unbal"] = np.where(i_mean > 1.0, (i_max - i_mean) / i_mean, np.nan).astype("float32")
                v_dev = (df["voltage_one_phase_V"].astype("float32") - 230.0).abs() / 230.0 * 100.0
                df["v_dev_pct"] = v_dev
                df["v_exc_5pct"] = (v_dev > 5.0).astype("float32")

                agg = df.groupby("hour_utc", observed=True, sort=False).agg(
                    n_min=("p_net_kw", "count"),
                    p_mean_kw=("p_net_kw", "mean"),
                    p_min_kw=("p_net_kw", "min"),
                    p_max_kw=("p_net_kw", "max"),
                    p_abs_max_kw=("p_abs_kw", "max"),
                    rev_frac=("is_reverse", "mean"),
                    q_mean_kvar=("q_net_kvar", "mean"),
                    i_max_a=("i_max_a", "max"),
                    i_pen_max_a=("i_pen_a", "max"),
                    phase_unbal_p95=("phase_unbal", "max"),
                    v_dev_max_pct=("v_dev_pct", "max"),
                    v_exc_5pct=("v_exc_5pct", "max"),
                ).reset_index()
                agg["feeder"] = np.int32(fid)
                agg = agg[agg["n_min"] >= 30].copy()
                for c in agg.columns:
                    if agg[c].dtype == "float64":
                        agg[c] = agg[c].astype("float32")
                hourly_parts.append(agg)
        print(f"Processed {fname} ({time.time() - t0:.1f}s)")

    panel = pd.concat(hourly_parts, ignore_index=True).sort_values(["hour_utc", "feeder"]).reset_index(drop=True)
    meta_df = pd.read_csv(meta_v11_path)
    meta_df["date"] = pd.to_datetime(meta_df["date"], utc=True)
    meta_sorted = meta_df.sort_values(["feeder", "date"]).copy()

    # Export audit_der_steps.csv
    der_cols = ["PV_systems_kW", "heat_pumps_kW", "EV_chargers_kW", "batteries_kW", "storage_heaters_kW", "housing_units_count"]
    step_rows = []
    for fid, g in meta_sorted.groupby("feeder"):
        row = {"feeder": int(fid), "n_snapshots": len(g)}
        for c in der_cols:
            v0, v1 = float(g[c].iloc[0]), float(g[c].iloc[-1])
            row[f"{c}_start"], row[f"{c}_end"], row[f"{c}_delta"] = v0, v1, v1 - v0
            diffs = g[c].diff()
            if diffs.notna().any() and diffs.max() > 0:
                idx_max = diffs.idxmax()
                row[f"{c}_max_step"] = float(diffs.loc[idx_max])
                row[f"{c}_max_step_date"] = str(g.loc[idx_max, "date"].date())
            else:
                row[f"{c}_max_step"], row[f"{c}_max_step_date"] = 0.0, ""
        step_rows.append(row)
    pd.DataFrame(step_rows).to_csv(r1_dir / "audit_der_steps.csv", index=False)

    meta_join_cols = [
        "feeder", "date", "housing_units_count", "industry_and_commerce_count",
        "storage_heaters_kW", "heat_pumps_kW", "electric_heaters_kW",
        "EV_chargers_kW", "batteries_kW", "PV_systems_kW", "chp_kW",
    ]
    meta_asof = meta_sorted[meta_join_cols].sort_values("date").copy()
    meta_asof["feeder"] = meta_asof["feeder"].astype("int32")
    panel = pd.merge_asof(panel.sort_values("hour_utc"), meta_asof, left_on="hour_utc", right_on="date", by="feeder", direction="backward").drop(columns=["date"])

    meta_init = meta_sorted.groupby("feeder", as_index=False).first()[
        ["feeder", "PV_systems_kW", "heat_pumps_kW", "EV_chargers_kW", "storage_heaters_kW", "housing_units_count"]
    ]
    meta_init.columns = ["feeder", "PV_init_kW", "HP_init_kW", "EV_init_kW", "SH_init_kW", "housing_init"]
    meta_init["feeder"] = meta_init["feeder"].astype("int32")
    panel = panel.merge(meta_init, on="feeder", how="left")

    weather_df = pd.read_parquet(raw_dir / "weather_data.parquet")
    weather_df["hour_utc"] = pd.to_datetime(weather_df["timestamp_UTC"], utc=True).dt.floor("h")
    weather_df["feeder"] = weather_df["feeder"].astype("int32")
    w_num = ["direct_radiation_W/m2", "diffuse_radiation_W/m2", "air_temperature_C"]
    w_agg = weather_df.groupby(["feeder", "hour_utc"], observed=True)[w_num].mean().reset_index()
    panel = panel.merge(w_agg, on=["feeder", "hour_utc"], how="left")

    panel["temp_c"] = panel["air_temperature_C"].astype("float32")
    panel["irr_wm2"] = (panel["direct_radiation_W/m2"].clip(lower=0.0) + panel["diffuse_radiation_W/m2"].clip(lower=0.0)).astype("float32")
    panel["hdd"] = (15.0 - panel["temp_c"]).clip(lower=0.0)
    panel["cdd"] = (panel["temp_c"] - 22.0).clip(lower=0.0)

    hr = panel["hour_utc"].dt.hour
    dow = panel["hour_utc"].dt.dayofweek
    doy = panel["hour_utc"].dt.dayofyear
    panel["hour_sin"] = np.sin(2 * np.pi * hr / 24.0).astype("float32")
    panel["hour_cos"] = np.cos(2 * np.pi * hr / 24.0).astype("float32")
    panel["dow_sin"] = np.sin(2 * np.pi * dow / 7.0).astype("float32")
    panel["dow_cos"] = np.cos(2 * np.pi * dow / 7.0).astype("float32")
    panel["doy_sin"] = np.sin(2 * np.pi * doy / 365.25).astype("float32")
    panel["doy_cos"] = np.cos(2 * np.pi * doy / 365.25).astype("float32")
    panel["is_weekend"] = (dow >= 5).astype("float32")
    panel["month"] = panel["hour_utc"].dt.month.astype("int8")
    panel["year_idx"] = (panel["hour_utc"] >= pd.Timestamp("2024-04-01", tz="UTC")).astype("int8")

    panel["housing_safe"] = panel["housing_units_count"].clip(lower=1.0).astype("float32")
    panel["pv_x_irr"] = (panel["PV_systems_kW"] * panel["irr_wm2"] / 1000.0).astype("float32")
    panel["hp_x_hdd"] = (panel["heat_pumps_kW"] * panel["hdd"]).astype("float32")
    panel["sh_x_hdd"] = (panel["storage_heaters_kW"] * panel["hdd"]).astype("float32")
    panel["therm_x_hdd"] = ((panel["heat_pumps_kW"] + panel["storage_heaters_kW"] + panel["electric_heaters_kW"]) * panel["hdd"]).astype("float32")
    panel["pv_per_hu"] = (panel["PV_systems_kW"] / panel["housing_safe"]).astype("float32")
    panel["hp_per_hu"] = ((panel["heat_pumps_kW"] + panel["storage_heaters_kW"]) / panel["housing_safe"]).astype("float32")
    panel["p_per_hu"] = (panel["p_mean_kw"] / panel["housing_safe"]).astype("float32")
    panel["p_abs_per_hu"] = (panel["p_abs_max_kw"] / panel["housing_safe"]).astype("float32")
    panel = panel.dropna(subset=["p_mean_kw", "temp_c", "irr_wm2", "PV_systems_kW", "housing_units_count"]).reset_index(drop=True)

    fleet_p95_abs_per_hu = float(panel["p_abs_per_hu"].quantile(0.95))
    panel["y_stress_p95"] = (panel["p_abs_per_hu"] >= fleet_p95_abs_per_hu).astype("int8")
    panel["y_reverse_stress"] = (panel["p_min_kw"] / panel["housing_safe"] <= -1.0).astype("int8")

    f_sum = panel.groupby("feeder").agg(
        housing=("housing_safe", "mean"),
        pv_kw=("PV_systems_kW", "mean"),
        hp_kw=("heat_pumps_kW", "mean"),
        sh_kw=("storage_heaters_kW", "mean"),
        ev_kw=("EV_chargers_kW", "mean"),
        pv_per_hu=("pv_per_hu", "mean"),
        hp_per_hu=("hp_per_hu", "mean"),
        rev_frac=("rev_frac", "mean"),
        p_mean_kw=("p_mean_kw", "mean"),
        p_abs_p95_kw=("p_abs_max_kw", lambda s: float(np.quantile(s, 0.95))),
        p_abs_per_hu_p95=("p_abs_per_hu", lambda s: float(np.quantile(s, 0.95))),
        stress_rate=("y_stress_p95", "mean"),
        rev_stress_rate=("y_reverse_stress", "mean"),
        phase_unbal_p95=("phase_unbal_p95", "median"),
    ).reset_index()
    sum_mid = panel[(panel["month"].isin([5, 6, 7, 8])) & (panel["hour_utc"].dt.hour.between(10, 15))]
    win_eve = panel[(panel["month"].isin([11, 12, 1, 2])) & (panel["hour_utc"].dt.hour.between(16, 21))]
    f_sum = f_sum.merge(sum_mid.groupby("feeder")["p_per_hu"].mean().rename("summer_midday_p_per_hu"), on="feeder", how="left")
    f_sum = f_sum.merge(win_eve.groupby("feeder")["p_per_hu"].mean().rename("winter_evening_p_per_hu"), on="feeder", how="left")
    f_sum.to_csv(r1_dir / "audit_feeder_profiles.csv", index=False)

    out_pq = base / "panel_joined.parquet"
    panel.to_parquet(out_pq, index=False)
    print(f"[SUCCESS] Wrote {out_pq} ({len(panel):,} rows across {panel['feeder'].nunique()} feeders) + audit_der_steps.csv + audit_feeder_profiles.csv")


if __name__ == "__main__":
    main()
