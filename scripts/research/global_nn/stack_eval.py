# Research script (2026-10-01): does the pretrained network add anything to TimesFM, the market-context model or the KNN?
# Run from the repo root after train_eval.py:  python scripts/research/global_nn/stack_eval.py preds_A_gru_s0.npz [more preds ...]
"""
Joins the network's out-of-time P(up) for the 9 app assets with the signals the app already has, on the same (asset, date)
rows, and answers two questions with the SAME acceptance rule used for every earlier idea in this project:

  1. Standalone: AUC of each signal for "the asset rose over the next 21 bars" (0.5 = no information).
  2. Incremental: does the rank-average of [existing signal, network] beat the existing signal alone?
     Accept only if dAUC >= +0.004, the 95% block-bootstrap interval excludes 0, and dAUC > 0 in BOTH 2013-2019 and 2020-2026.

Signals: market context (core/regime_model.py, walk-forward since 2013), TimesFM zero-shot (512-bar context, 2018+ exports),
the KNN's raw vote x confidence (2018+ exports, date shifted back one bar to the bar its features describe).
"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "research" / "global_nn"))

import numpy as np                    # noqa: E402
import pandas as pd                   # noqa: E402
from scipy.stats import rankdata      # noqa: E402
from sklearn.metrics import roc_auc_score   # noqa: E402

from core import market_context as mc, regime_model as rm   # noqa: E402
from core.validation import load_predictions                # noqa: E402
from train_eval import APP, Universe, WORK                  # noqa: E402

DATA = ROOT / "matlab_engine" / "data"


def block_idx(dates):
    b = (pd.to_datetime(dates).map(pd.Timestamp.toordinal) // 21).values
    ub, inv = np.unique(b, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    starts = np.searchsorted(inv[order], np.arange(len(ub)))
    ends = np.append(starts[1:], len(order))
    return order, starts, ends


def auc_ci(y, p, dates, n=300, seed=0):
    a = roc_auc_score(y, p)
    order, starts, ends = block_idx(dates)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n):
        pick = rng.integers(0, len(starts), len(starts))
        ii = np.concatenate([order[starts[k]:ends[k]] for k in pick])
        if y[ii].min() != y[ii].max():
            bs.append(roc_auc_score(y[ii], p[ii]))
    return a, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def paired(y, a, b, dates, n=300, seed=1):
    """AUC(a) - AUC(b) with a block bootstrap."""
    d0 = roc_auc_score(y, a) - roc_auc_score(y, b)
    order, starts, ends = block_idx(dates)
    rng = np.random.default_rng(seed)
    ds = []
    for _ in range(n):
        pick = rng.integers(0, len(starts), len(starts))
        ii = np.concatenate([order[starts[k]:ends[k]] for k in pick])
        if y[ii].min() != y[ii].max():
            ds.append(roc_auc_score(y[ii], a[ii]) - roc_auc_score(y[ii], b[ii]))
    return d0, np.percentile(ds, 2.5), np.percentile(ds, 97.5)


def rank01(x):
    return (rankdata(x) - 0.5) / len(x)


def within_asset_auc(df, col):
    """Mean over assets of each asset's OWN time-series AUC (removes the 'which asset' effect that inflates pooled AUC)."""
    v = []
    for a, g in df.groupby("asset"):
        if len(g) > 300 and g["y"].nunique() > 1:
            v.append(roc_auc_score(g["y"], g[col]))
    return float(np.mean(v)) if v else np.nan


def expanding_z(df, col, embargo=32):
    """Per-asset z-score of `col` using only the asset's EARLIER values (a 32-day embargo, like core/regime_model.py)."""
    out = pd.Series(np.nan, index=df.index)
    for a, g in df.sort_values("date").groupby("asset"):
        v, d = g[col].values, g["date"].values
        cut = np.searchsorted(d, d - np.timedelta64(embargo, "D"), side="right")
        z = np.full(len(g), np.nan)
        for i in range(len(g)):
            if cut[i] >= 250:
                past = v[:cut[i]]
                z[i] = (v[i] - past.mean()) / (past.std() + 1e-9)
        out.loc[g.index] = z
    return out


def selective(df, cols, label, qs=(0.0, 0.5, 0.7, 0.8)):
    """Up-rate when only the best (1-q) of days by the signal are taken; threshold = the asset's own earlier quantile."""
    d = df.sort_values(["asset", "date"]).copy()
    zs = {c: expanding_z(d, c) for c in cols}
    d["score"] = np.mean([zs[c] for c in cols], axis=0)
    d = d.dropna(subset=["score"])
    print(f"  {label}: rows with enough history {len(d):,}")
    base = d["y"].mean() * 100
    for q in qs:
        if q == 0.0:
            sel = d
        else:
            thr = []
            for a, g in d.groupby("asset"):
                dd = g["date"].values
                cut = np.searchsorted(dd, dd - np.timedelta64(32, "D"), side="right")
                sc = g["score"].values
                t = np.array([np.quantile(sc[:c], q) if c >= 200 else np.nan for c in cut])
                thr.append(pd.Series(t, index=g.index))
            thr = pd.concat(thr)
            sel = d[(d["score"] >= thr.loc[d.index]) & thr.loc[d.index].notna()]
        ind = max(1, round(len(sel) / 21))
        up = sel["y"].mean() * 100
        se = np.sqrt(up / 100 * (1 - up / 100) / ind) * 100
        print(f"    top {int((1 - q) * 100):3d}% of days: up-rate {up:5.1f}%  (+/-{1.96 * se:4.1f})  ~{ind} independent trades   lift {up - base:+.1f} vs all days {base:.1f}%")


def verdict(name, df, base_col, new_col):
    y = df["y"].values
    base, new = df[base_col].values, df[new_col].values
    mix = 0.5 * rank01(base) + 0.5 * rank01(new)
    d, lo, hi = paired(y, mix, base, df["date"])
    half1 = df["date"] < pd.Timestamp("2020-01-01")
    h = []
    for m in (half1, ~half1):
        if m.sum() > 500 and y[m].min() != y[m].max():
            h.append(roc_auc_score(y[m], 0.5 * rank01(base[m]) + 0.5 * rank01(new[m])) - roc_auc_score(y[m], base[m]))
        else:
            h.append(np.nan)
    ok = d >= 0.004 and lo > 0 and all(x > 0 for x in h if not np.isnan(x))
    tmp = df.assign(_mix=mix)
    print(f"    within-asset mean AUC: base {within_asset_auc(df, base_col):.4f}  network {within_asset_auc(df, new_col):.4f}  rank-average {within_asset_auc(tmp, '_mix'):.4f}")
    print(f"  [{name}] AUC(base) {roc_auc_score(y, base):.4f} -> AUC(rank-average with the network) {roc_auc_score(y, mix):.4f}   "
          f"dAUC {d:+.4f} (95% {lo:+.4f} to {hi:+.4f});  2013-19 {h[0]:+.4f}, 2020-26 {h[1]:+.4f}   -> {'ACCEPT' if ok else 'reject'}")


def main(files):
    U = Universe()
    parts = [np.load(WORK / f) for f in files]
    idx = parts[0]["idx"]
    assert all((q["idx"] == idx).all() for q in parts), "prediction files must cover the same windows"
    p_nn = np.mean([rankdata(q["p"]) / len(idx) for q in parts], axis=0) if len(parts) > 1 else parts[0]["p"]
    inv = {v: k for k, v in APP.items()}
    nn = pd.DataFrame({"asset": [inv.get(str(U.names[s])) for s in U.sid[idx]], "g": idx, "date": pd.to_datetime(U.dates[idx], unit="D"),
                       "p_nn": p_nn})
    nn = nn.dropna(subset=["asset"])
    nn["date"] = nn["date"].dt.normalize()
    print(f"network predictions for the app assets: {len(nn):,} rows, {nn['date'].min().date()} .. {nn['date'].max().date()}")

    # ---- market context (walk-forward, 2013+)
    D = rm.build_dataset(panel=mc.load_panel(refresh=False))
    wf = rm.walk_forward(D)
    wf = wf.rename(columns={"asset_id": "asset", "p_up": "p_ctx"})[["date", "asset", "y", "p_ctx"]]
    wf["date"] = pd.to_datetime(wf["date"]).dt.normalize()
    j = wf.merge(nn[["date", "asset", "p_nn"]], on=["date", "asset"], how="inner").dropna()
    print(f"\n=== market context vs network: {len(j):,} joined rows, {j['date'].min().date()} .. {j['date'].max().date()}")
    for col, nm in (("p_ctx", "market context"), ("p_nn", "network")):
        a, lo, hi = auc_ci(j["y"].values, j[col].values, j["date"])
        print(f"  standalone {nm:15s} AUC {a:.4f} (95% {lo:.4f}-{hi:.4f})")
    print(f"  rank correlation context vs network: {pd.Series(j['p_ctx']).corr(pd.Series(j['p_nn']), method='spearman'):+.3f}")
    verdict("context + network", j, "p_ctx", "p_nn")
    verdict("network + context", j, "p_nn", "p_ctx")
    print()
    print("=== selective long-only win rate (thresholds from each asset's own earlier scores only)")
    selective(j, ["p_ctx"], "market context alone")
    selective(j, ["p_nn"], "network alone")
    selective(j, ["p_ctx", "p_nn"], "context + network (z-score average)")
    for a_ in sorted(j["asset"].unique()):
        m = j["asset"] == a_
        if m.sum() > 300 and j.loc[m, "y"].nunique() > 1:
            print(f"    {a_:8} AUC context {roc_auc_score(j.loc[m, 'y'], j.loc[m, 'p_ctx']):.3f}   network {roc_auc_score(j.loc[m, 'y'], j.loc[m, 'p_nn']):.3f}   rows {int(m.sum())}")

    # ---- TimesFM zero-shot (512-bar context) on the dates it was exported for
    lab = D[["date", "asset_id", "y"]].rename(columns={"asset_id": "asset"})
    lab["date"] = pd.to_datetime(lab["date"]).dt.normalize()
    rows = []
    for a_ in APP:
        f = DATA / f"{a_}_timesfm_oos.csv"
        if f.exists():
            t = pd.read_csv(f, parse_dates=["date"])
            t = t[t["context"] == 512][["date", "tfm_ret_pct"]].assign(asset=a_)
            rows.append(t)
    if rows:
        t = pd.concat(rows)
        t["date"] = pd.to_datetime(t["date"]).dt.normalize()
        k = t.merge(lab, on=["date", "asset"]).merge(nn[["date", "asset", "p_nn"]], on=["date", "asset"]).dropna()
        k = k.rename(columns={"tfm_ret_pct": "p_tfm"})
        print(f"\n=== TimesFM zero-shot vs network: {len(k):,} joined rows, {k['date'].min().date()} .. {k['date'].max().date()}")
        for col, nm in (("p_tfm", "TimesFM"), ("p_nn", "network")):
            a, lo, hi = auc_ci(k["y"].values, k[col].values, k["date"])
            print(f"  standalone {nm:15s} AUC {a:.4f} (95% {lo:.4f}-{hi:.4f})")
        print(f"  rank correlation TimesFM vs network: {pd.Series(k['p_tfm']).corr(pd.Series(k['p_nn']), method='spearman'):+.3f}")
        verdict("TimesFM + network", k, "p_tfm", "p_nn")

    # ---- KNN (raw vote x confidence); its export date is the bar AFTER the one its features describe
    rows = []
    for a_ in APP:
        kdf = load_predictions(a_)
        if kdf is None or kdf.empty:
            continue
        kdf = kdf[kdf["raw_dir"] != 0].copy()
        kdf["p_knn"] = kdf["raw_dir"] * kdf["confidence"]
        cal = pd.Series(sorted(nn.loc[nn["asset"] == a_, "date"].unique()))
        if cal.empty:
            continue
        prev = cal.shift(1)
        mp = dict(zip(cal, prev))          # next-bar date -> the previous bar's date (calendar of the network's rows)
        kdf["date"] = pd.to_datetime(kdf["date"]).dt.normalize().map(mp)
        rows.append(kdf[["date", "p_knn"]].assign(asset=a_))
    if rows:
        kn = pd.concat(rows).dropna()
        k2 = kn.merge(lab, on=["date", "asset"]).merge(nn[["date", "asset", "p_nn"]], on=["date", "asset"]).dropna()
        print(f"\n=== KNN vs network: {len(k2):,} joined rows, {k2['date'].min().date()} .. {k2['date'].max().date()}")
        for col, nm in (("p_knn", "KNN vote*conf"), ("p_nn", "network")):
            a, lo, hi = auc_ci(k2["y"].values, k2[col].values, k2["date"])
            print(f"  standalone {nm:15s} AUC {a:.4f} (95% {lo:.4f}-{hi:.4f})")
        verdict("KNN + network", k2, "p_knn", "p_nn")


if __name__ == "__main__":
    main(sys.argv[1:] or ["preds_A_gru_s0.npz"])
