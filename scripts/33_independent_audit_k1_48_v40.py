"""Read-only v39 audit of High-PV 49, in the Year-2 0.5% ceiling regime.

Loads the existing hourly panel, metadata, and archived CSVs only. Fits S0 and
replays weekly S0 and pure local OLS. Reconstructs the Table 5 budget grid
and then extends it to K=1..48. Training and test data stay on disk unchanged.
The paper's other models and raw minute-level inputs are not regenerated.

Usage with Python 3.14, numpy, pandas, pyarrow, and scikit-learn
    py verify_v39.py --data D:/audit_data/grid_p09 --repo D:/audit_data/grid_p09/github_P09
Add --out results.csv to save a new CSV file. Existing files are protected.
"""

import hashlib
import math
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

parser = ArgumentParser(description=__doc__)
parser.add_argument(
    "--data",
    type=Path,
    required=True,
    help="Folder containing panel_joined.parquet and results_r3/",
)
parser.add_argument(
    "--repo",
    type=Path,
    help="v39.0 release root with results_v34, results_v36 and results_v39. Defaults to --data.",
)
parser.add_argument(
    "--out", type=Path, help="New CSV path. Omit for console output only."
)
args = parser.parse_args()
D = args.data
R = args.repo or D
V = R / "results_v34"
for v in (34, 36, 39):
    base = R / f"results_v{v}"
    mf = pd.read_csv(base / f"v{v}_manifest_md5.csv")
    mismatch = [
        r.filename
        for r in mf.itertuples()
        if hashlib.md5((base / r.filename).read_bytes()).hexdigest() != r.md5
    ]
    assert not mismatch, mismatch
    print(f"Verified {len(mf)} MD5 checksums for v{v}")
rq = pd.read_csv(R / "results_v36/v36_expB_aci_vs_rq_matched_summary.csv")
rq_valid = rq.dropna(subset=["delta_cap_aci_minus_rq_pp"])
print(
    "All supported comparisons, n, counts favouring rolling capture / ACI SD / ACI max:",
    len(rq_valid),
    (rq_valid.delta_cap_aci_minus_rq_pp < 0).sum(),
    (rq_valid.aci_feeder_fpr_sd_pct < rq_valid.rq_feeder_fpr_sd_pct).sum(),
    (rq_valid.aci_feeder_fpr_max_pct < rq_valid.rq_feeder_fpr_max_pct).sum(),
)
# Rebuild membership from the initial PV density. Remove sibling substations from training.
y2 = pd.Timestamp("2024-04-01", tz="UTC")
m = pd.read_csv(D / "results_r3/feeder_metadata_v1_1.csv")
m.date = pd.to_datetime(m.date, utc=True)
m = m.sort_values("date")
t0 = m[m.date < y2].groupby("feeder").last()
t0 = t0[t0.housing_units_count > 0]
start = m.groupby("feeder").first().loc[t0.index]
dens0 = start.PV_systems_kW / start.housing_units_count
hi = start.index[dens0 >= dens0.quantile(0.75)]
lo = start.index[
    (dens0 <= dens0.quantile(0.5)) & ~start.substation.isin(start.loc[hi].substation)
]
print("high, low", len(hi), len(lo))
# Load only the panel fields needed to verify the endpoints and fit S0.
p = pd.read_parquet(
    D / "panel_joined.parquet",
    columns=[
        "hour_utc",
        "year_idx",
        "n_min",
        "feeder",
        "p_min_kw",
        "p_mean_kw",
        "irr_wm2",
        "rev_frac",
        "housing_safe",
        "housing_units_count",
        "pv_x_irr",
    ],
)
p["evt"] = p.p_min_kw / p.housing_safe <= -1
print("res", p.loc[p.feeder.isin(start.index), "evt"].sum())
tr = p[(p.year_idx == 0) & p.feeder.isin(lo)].copy()
test = (
    p[(p.year_idx == 1) & p.feeder.isin(hi)].sort_values(["feeder", "hour_utc"]).copy()
)
test["week"] = (test.hour_utc - y2).dt.days // 7
test["pos"] = test.evt.astype(int)
test["day"] = test.hour_utc.dt.floor("D")
print(
    "panel",
    len(p),
    len(tr),
    len(test),
    test.evt.sum(),
    test[test.week >= 2].evt.sum(),
    test.hour_utc.min(),
    test.hour_utc.max(),
)
et = test[test.evt]
print(
    "HU discrepancies",
    test[test.housing_safe != test.feeder.map(t0.housing_units_count)].shape,
    (test.p_min_kw / test.feeder.map(t0.housing_units_count) <= -1).sum(),
)
for frac in [0.25, 0.5]:
    a = et[et.rev_frac >= frac]
    num = a.n_min * a.rev_frac
    print(
        "fraction",
        frac,
        len(a),
        "partial",
        sum(a.n_min < 60),
        "min/count below",
        num.min(),
        sum(np.rint(num) < frac * 60),
        "noninteger",
        sum(abs(num - np.rint(num)) > 0.001),
    )
    print(
        a.loc[
            np.rint(num) < frac * 60, ["feeder", "hour_utc", "n_min", "rev_frac"]
        ].head(2)
    )
    print("complete", sum(a.n_min == 60), "out of", sum(et.n_min == 60))
print(
    "Y1 test dates",
    p[(p.year_idx == 0) & p.feeder.isin(hi)].hour_utc.agg(["min", "max", "nunique"]),
)


# Fit the original Ridge and a second fit for held-out threshold initialization.
def ridge(d):
    return Ridge(alpha=10.0).fit(
        d[["pv_x_irr", "housing_units_count"]].to_numpy(float),
        d.p_min_kw.to_numpy(float),
    )


md = ridge(tr)
print("beta", md.intercept_, md.coef_)
subs = np.unique(start.loc[lo].substation)
cals = np.random.default_rng(42).choice(subs, int(0.2 * len(subs)), replace=False)
mask = tr.feeder.map(start.substation).isin(cals)
cal = tr[mask & ~tr.evt]
ti = np.quantile(
    -ridge(tr[~mask]).predict(cal[["pv_x_irr", "housing_units_count"]].to_numpy(float))
    / cal.housing_safe,
    0.99,
)
w = tr.groupby("hour_utc").irr_wm2.mean().to_numpy("float32")
pv = t0.loc[hi].PV_systems_kW.astype("float32")
hu = t0.loc[hi].housing_units_count.astype("float32")


def s0(f, irr):
    return (
        -md.intercept_
        - md.coef_[0] * (irr.astype("float32") * pv[f] / 1000.0).astype(float)
        - md.coef_[1] * hu[f]
    )


# One weather calendar for the candidate pool, using Year 1 only.
freq = pd.Series({f: (s0(f, w) / hu[f] >= 0.5).sum() for f in hi})
pred99 = pd.Series({f: np.quantile(s0(f, w), 0.99) for f in hi})


def scale(a):
    return (a - a.min()) / (a.max() - a.min())


def order(x):
    return list(x.sort_index().sort_values(ascending=False, kind="stable").index)


o1, o2, os, oh = map(
    order, [pv, 0.25 * scale(freq) + 0.75 * scale(pred99), freq, pv / hu]
)
assert set(os[:20]) == set(pd.read_csv(V / "v34_per_feeder_fa_fixed_s0.csv").feeder)
print("cal", ti, len(w))


dlt = test.housing_safe != test.feeder.map(t0.housing_units_count)
print(
    "HU",
    test[dlt].groupby("feeder").size(),
    100 * dlt.mean(),
    "label fraction diff",
    100
    * (
        (test.p_min_kw / test.feeder.map(t0.housing_units_count) <= -1) != test.evt
    ).mean(),
)


# The 39-row family below is a sensitivity check, not a prespecified analysis.
def holm(v):
    so = np.argsort(v)
    return np.minimum(
        1, np.maximum.accumulate(np.array(v)[so] * np.arange(len(v), 0, -1))
    )[np.argsort(so)]


cont = pd.read_csv(V / "v34_tier3_res194_substation_cis.csv")
for col in ["cap_p_boot", "fa_mean_p_boot", "cap_p_tost_2pp"]:
    cont["holm_" + col] = holm(cont[col].values)
print("contrasts", len(cont))
print(
    cont[
        cont.contrast.str.contains(
            "Weighted|Fixed_S0|vs_S0_SameScorer_PVA|PVperHU_SameScorer_PVA"
        )
    ][
        [
            "budget_K",
            "contrast",
            "cap_p_boot",
            "holm_cap_p_boot",
            "fa_mean_p_boot",
            "holm_fa_mean_p_boot",
            "cap_p_tost_2pp",
            "holm_cap_p_tost_2pp",
        ]
    ].to_string(index=False)
)
rq = rq[rq.target_val.isin([0.6, 1, 1.5, 200, 250, 300])].dropna()
print(
    "matched",
    len(rq),
    rq.delta_cap_aci_minus_rq_pp.agg(["min", "max"]).tolist(),
    (rq.aci_feeder_fpr_sd_pct < rq.rq_feeder_fpr_sd_pct).sum(),
    (rq.aci_feeder_fpr_max_pct < rq.rq_feeder_fpr_max_pct).sum(),
)
b = pd.read_csv(V / "v34_paired_bootstrap_cis_33row.csv")
print(
    "holm33",
    [
        (
            c,
            sum(holm(b[c].values) < 0.05),
            abs(holm(b[c].values) - b[c + "_holm"]).max(),
        )
        for c in ["blk14_p", "fixsub_p", "rerank_p"]
    ],
)


# The historical negative-class filter uses as-of Ep.A even without score scaling.
def simulate(f, df, method="S0", scale_hu=False):
    """Issue scores before incorporating that week's observations into the local model."""
    buf = np.array([], dtype=np.float32)
    alpha = 0.005
    n = 0
    x1 = x2 = y1 = xy = 0.0
    aa, ss = [], []
    for week, sub in df.groupby("week"):
        x = sub.irr_wm2.to_numpy(float)
        y = sub.p_min_kw.to_numpy(float)
        neg = ~sub.evt.to_numpy()
        canfit = method == "S0" or n >= 48
        use = len(buf) >= 48 or method == "S0"
        if method == "S0":
            scores = s0(f, x) / hu[f]
        elif canfit:
            slope = (xy / n - x1 * y1 / n**2) / (
                max(x2 / n - (x1 / n) ** 2, 1e-6) + 1e-3
            )
            scores = -(y1 / n + slope * (x - x1 / n)) / (hu[f] if scale_hu else 1.0)
        else:
            scores = np.full(len(sub), np.nan)
        if use:
            threshold = (
                ti
                if len(buf) < 48
                else np.quantile(
                    buf, min(1, math.ceil((len(buf) + 1) * (1 - alpha)) / len(buf))
                )
            )
            alert = (scores >= threshold) & (x > 0)
            if neg.sum():
                alpha = np.clip(alpha + 0.07 * (0.005 - alert[neg].mean()), 0.0005, 0.5)
        else:
            alert = np.zeros(len(y), dtype=bool)
        if canfit:
            buf = np.r_[buf, scores[neg].astype("float32")][-336:]
        n += len(x)
        x1 += x.sum()
        x2 += (x * x).sum()
        y1 += y.sum()
        xy += (x * y).sum()
        aa.extend(alert)
        ss.extend(scores)
    return np.array(aa), np.array(ss)


tot = test[test.week >= 2].evt.sum()


def evaluate(method="S0", scale_hu=False):
    """One false-alarm day per feeder-date with an alert and no event."""
    rows = []
    for f, df in test.groupby("feeder"):
        alerts, scores = simulate(f, df, method, scale_hu)
        pp = df.week.to_numpy() >= 2
        flag = alerts[pp]
        yy = df.evt.to_numpy()[pp]
        day = df.day.to_numpy()[pp]
        fa = len(set(day[flag]) - set(day[yy]))
        auc = roc_auc_score(yy, scores[pp]) if len(set(yy)) == 2 else np.nan
        rows.append(
            [
                f,
                (flag & yy).sum(),
                fa,
                ((~yy) & flag).sum(),
                (~yy).sum(),
                np.quantile(-df.p_min_kw.to_numpy(float), 0.99),
                auc,
                df.evt.sum(),
                (alerts[~pp] & df.evt.to_numpy()[~pp]).sum(),
                (alerts[~pp] & ~df.evt.to_numpy()[~pp]).sum(),
                (~df.evt.to_numpy()[~pp]).sum(),
            ]
        )
    return pd.DataFrame(
        rows,
        columns=[
            "f",
            "tp",
            "fa",
            "fp",
            "neg",
            "p99",
            "auc",
            "pos",
            "c_tp",
            "c_fp",
            "c_neg",
        ],
    ).set_index("f")


def metrics(data, sl):
    s = data.loc[sl]
    return np.array(
        [
            s.tp.sum() * 100 / tot,
            data.drop(sl).p99.max(),
            s.fa.sum(),
            s.fp.sum() * 100 / s.neg.sum(),
            s.auc.mean(),
            100 * s.pos.sum() / test.evt.sum(),
            s.c_tp.sum(),
            100 * s.c_fp.sum() / s.c_neg.sum(),
        ]
    )


s = evaluate()
l = evaluate("ols")
print("capture, P99, FA, 24h FPR, mean AUC, placement, cold TP, cold FPR")
for name, roster in [("S0", os), ("PV/HU", oh), ("PVkW", o1), ("T0", o2)]:
    print(name, "S0", metrics(s, roster[:20]), "ols", metrics(l, roster[:20]))
assert (
    round(metrics(s, os[:20])[0], 2) == 29.01
    and metrics(s, os[:20])[2] == 209
    and round(metrics(l, os[:20])[0], 2) == 30.15
    and metrics(l, os[:20])[2] == 218
)
out = []
for k in range(1, 49):
    a1, a2 = metrics(s, o1[:k]), metrics(s, o2[:k])
    out.append(
        [
            k,
            k / 49 * 100,
            *a1[:3],
            *a2[:3],
            *(a2 - a1)[:3],
            len(set(o2[:k]) - set(o1[:k])),
        ]
    )
ks = pd.DataFrame(
    out,
    columns=[
        "K",
        "coverage_pct",
        "PV_cap_pct",
        "PV_p99_kw",
        "PV_FA_days",
        "W_cap_pct",
        "W_p99_kw",
        "W_FA_days",
        "delta_cap_pp",
        "delta_p99_kw",
        "delta_FA_days",
        "swaps",
    ],
)

t = pd.read_csv(R / "results_v39/v39_expC_failure_boundary_mechanism.csv").query(
    "cohort=='HighPV_49'"
)

observed = ks.set_index("K").loc[t.K].iloc[:, 1:10].values
expected = t[
    [
        "pvkw_cap_pct",
        "pvkw_worst_p99_kw",
        "pvkw_fa_days",
        "t0wtd_cap_pct",
        "t0wtd_worst_p99_kw",
        "t0wtd_fa_days",
        "delta_cap_pp",
        "delta_p99_kw",
        "delta_fa_days",
    ]
].values
print(
    "Maximum absolute error vs archived S24 cells:", np.abs(observed - expected).max()
)
np.testing.assert_allclose(observed, expected, atol=1e-6, rtol=0)
print("Published fixed-list burden totals")
fa_cols = [
    "lin_fa_days",
    "pva30_fa_days",
    "fe30_fa_days",
    "lin_fa_hrs",
    "pva30_fa_hrs",
    "fe30_fa_hrs",
    "lin_ev_day_fp_hrs",
    "pva30_ev_day_fp_hrs",
    "fe30_ev_day_fp_hrs",
]
print(pd.read_csv(V / "v34_per_feeder_fa_fixed_s0.csv")[fa_cols].sum())
# Recompute randomized station draws with the original seeds, paired within each pool.

rng = np.random.default_rng(143)
c1 = np.random.default_rng(42).integers(0, 43, (2000, 43))
c2 = [np.sort(rng.choice(43, 34, replace=False)) for i in range(2000)]
ids = t0.loc[hi].substation.to_numpy()
index = [np.where(ids == v)[0] for v in sorted(set(ids))]
tp = s.tp.to_numpy()
fa = s.fa.to_numpy()
p99 = s.p99.to_numpy()
pv0 = pv.to_numpy().astype(float)
fi = freq.to_numpy().astype(float)
pi = pred99.to_numpy().astype(float)


def boot(draws):
    """Re-rank in each pool. Compare cumulative true positives and false-alarm
    counts, then compare the suffix maxima of unmonitored P99. A given pool
    has the same event denominator for both policies. All deltas in diffs
    are oriented so a positive value favours the 25/75 policy."""

    outcomes = []
    for draw in draws:
        ix = np.concatenate([index[i] for i in draw])
        nn = len(ix)
        k = np.clip(np.rint(np.arange(1, 49) * nn / 49).astype(int), 1, nn - 1)
        v = ix[np.lexsort((ix, -pv0[ix]))]
        w = ix[np.lexsort((ix, -0.25 * scale(fi[ix]) - 0.75 * scale(pi[ix])))]
        cap = tp[w].cumsum()[k - 1] - tp[v].cumsum()[k - 1]
        risk = (
            np.maximum.accumulate(p99[v[::-1]])[::-1][k]
            - np.maximum.accumulate(p99[w[::-1]])[::-1][k]
        )
        alarms = fa[v].cumsum()[k - 1] - fa[w].cumsum()[k - 1]
        diffs = np.stack([cap, risk, alarms])
        outcomes.append(
            np.stack(
                [
                    np.all(diffs >= 0, axis=0),
                    np.all(diffs > 0, axis=0),
                    np.all(diffs == 0, axis=0),
                ]
            )
        )
    return np.array(outcomes).mean(0) * 100


checks = (
    pd.read_csv(V / "v34_cross_budget_substation_bootstrap.csv")
    .query("roster_rule=='T0_Weighted_25f_75p99'")
    .set_index("budget_K")
)
for dd, prefix, suffix in [(c1, "cluster", "vs_cap"), (c2, "sub80", "sub80")]:
    z = boot(dd)
    for j, metric in enumerate(["weak", "strict", "all_equal"]):
        ks[prefix + "_" + metric + "_pct"] = z[j]
        if j < 2:
            assert np.allclose(
                z[j][checks.index.to_numpy() - 1],
                100 * checks[f"prob_{metric}_3metric_dom_{suffix}"].to_numpy(),
                atol=0.0001,
            )
    ks[prefix + "_weak_excluding_full_ties_pct"] = z[0] - z[2]
print(
    ks.iloc[7:32, [0, 1, 8, 9, 10, 12, 13, 14, 15, 16, 17, 18, 19]]
    .round(3)
    .to_string(index=False)
)
ks["published_grid"] = ks.K.isin([8, 12, 16, 20, 24, 28])
if args.out:
    ks.to_csv(args.out, mode="x", index=False, float_format="%.6f")
print("p99 decline", 100 * (1 - ks.W_p99_kw[19] / ks.PV_p99_kw[19]))
for t in (0, 1):
    h = p[(p.year_idx == t) & p.feeder.isin(hi)]
    print(
        "time",
        t,
        h.hour_utc.min() + pd.Timedelta(days=14),
        h.hour_utc.max(),
        h.hour_utc.dt.floor("D").nunique() - 14,
    )
print("leaders")
print("PV 22-30", o1[21:30], "25/75", o2[21:30])
for k in range(22, 31):
    print(k, "added", set(o2[:k]) - set(o1[:k]), "removed", set(o1[:k]) - set(o2[:k]))
print(s.loc[sorted(set(o1[20:31] + o2[20:31])), ["tp", "fa", "p99"]])
print("cold detail")
cold = test[(test.week < 2) & test.feeder.isin(os[:20])]
print(
    len(cold),
    sum(cold.evt),
    len(cold) - sum(cold.evt),
    sum(s.loc[os[:20]].c_fp),
    sum(s.loc[os[:20]].c_tp),
)
print(
    "Complete-hour retention",
    [(et.loc[et.n_min == 60, "rev_frac"] >= q).mean() for q in (0.25, 0.5)],
)
