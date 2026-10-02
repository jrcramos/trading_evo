# Research script (2026-10-01): does giving the KNN a drift prior ("long unless the analogs strongly say short") beat always-long?
# Run from the repo root: python scripts/research/drift_prior_test.py   (reads matlab_engine/data/<ASSET>_oos_predictions.csv)
"""
Question (from the user): always-long wins 55-68% of 21-day windows, so maybe the analogs should be trusted asymmetrically.

Three honest checks on the KNN's real per-bar out-of-sample exports (every bar was predicted from analogs whose 21-day
outcome was already known):

 1. Information: AUC of the KNN's continuous scores for "the market rose over the next 21 bars" (0.5 = none).
 2. Drift-aware rule: predict UP unless score < -b. b is chosen on earlier data only (expanding window, 21-bar embargo, 4 folds
    from the 50% mark, the same protocol as core/validation.py) and applied unchanged to the next block. Scored on
    non-overlapping 21-bar trades (mean over the 21 phase offsets), against always-long and the plain symmetric vote.
 3. What AUC would 70% need? (binormal model at each asset's base rate.)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from core.timesfm_backtest import ASSETS                                   # noqa: E402
from core.validation import HORIZON, load_predictions, wilson_interval     # noqa: E402

GRID = np.round(np.arange(-0.2, 1.101, 0.1), 2)     # b = 1.1 means "always long"


def thin_acc(df: pd.DataFrame, col: str) -> float:
    """Accuracy over non-overlapping 21-bar trades, averaged over phase offsets (rows with col == 0 are skipped)."""
    out = []
    for off in range(HORIZON):
        s = df.iloc[off::HORIZON]
        s = s[s[col] != 0]
        if len(s):
            out.append((s[col] == s["actual_dir"]).mean())
    return float(np.mean(out) * 100) if out else float("nan")


def load(asset: str) -> pd.DataFrame | None:
    df = load_predictions(asset)
    if df is None or df.empty:
        return None
    df = df.copy()
    df["score"] = df["raw_dir"] * df["confidence"]          # signed vote strength
    df["up"] = (df["actual_dir"] == 1).astype(int)
    return df


def auc_ci(df: pd.DataFrame, col: str, n: int = 300, seed: int = 0):
    d = df[df[col] != 0] if col == "score" else df
    if d["up"].nunique() < 2:
        return float("nan"), float("nan"), float("nan")
    a = roc_auc_score(d["up"], d[col])
    rng = np.random.default_rng(seed)
    blocks = (d["date"].map(pd.Timestamp.toordinal) // 21).values
    ub = np.unique(blocks)
    idx = {u: np.where(blocks == u)[0] for u in ub}
    y, x = d["up"].values, d[col].values
    bs = []
    for _ in range(n):
        ii = np.concatenate([idx[u] for u in rng.choice(ub, len(ub))])
        if y[ii].min() != y[ii].max():
            bs.append(roc_auc_score(y[ii], x[ii]))
    return a, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def walk_rule(df: pd.DataFrame, criterion: str = "acc") -> pd.DataFrame:
    """Expanding-window walk-forward of the drift-aware rule. Returns the scored out-of-sample rows with the rule's call."""
    n = len(df)
    first = int(n * 0.5)
    fold = max((n - first) // 4, HORIZON * 2)
    parts, cut = [], first
    while cut + HORIZON < n:
        test = df.iloc[cut: min(cut + fold, n)]
        train = df.iloc[: max(cut - HORIZON, 0)]
        tr = train[train["raw_dir"] != 0].iloc[::HORIZON]      # bars where the KNN had an opinion, one per horizon
        best_b, best = GRID[-1], -1.0
        for b in GRID:
            call = np.where(tr["score"] > -b, 1, -1)
            wins = int((call == tr["actual_dir"]).sum())
            m = len(tr)
            val = wins / max(m, 1) if criterion == "acc" else wilson_interval(wins, m)["low"]
            if val > best + 1e-12:
                best, best_b = val, b
        t = test.copy()
        t["b"] = best_b
        t["rule"] = np.where(t["raw_dir"] == 0, 1, np.where(t["score"] > -best_b, 1, -1))
        parts.append(t)
        cut += fold
    return pd.concat(parts)


def paired_diff(df: pd.DataFrame, a: str, b: str, n: int = 300, seed: int = 1):
    """Accuracy(a) - accuracy(b) on non-overlapping trades with a 21-bar block bootstrap."""
    rng = np.random.default_rng(seed)
    blocks = (df["date"].map(pd.Timestamp.toordinal) // 21).values
    ub = np.unique(blocks)
    idx = {u: np.where(blocks == u)[0] for u in ub}
    ya = (df[a] == df["actual_dir"]).values.astype(float)
    yb = (df[b] == df["actual_dir"]).values.astype(float)
    base = (ya - yb).mean() * 100
    ds = []
    for _ in range(n):
        ii = np.concatenate([idx[u] for u in rng.choice(ub, len(ub))])
        ds.append((ya[ii] - yb[ii]).mean() * 100)
    return base, np.percentile(ds, 2.5), np.percentile(ds, 97.5)


def auc_needed_for(acc: float, base_rate: float) -> float:
    """Binormal model: AUC at which the best threshold classifier reaches accuracy `acc` when P(up) = base_rate."""
    from scipy.optimize import brentq

    def best_acc(d):                                    # d = separation in sigma units; scan thresholds
        xs = np.linspace(-6, 6 + d, 1200)
        accs = base_rate * (1 - norm.cdf(xs - d)) + (1 - base_rate) * norm.cdf(xs)
        return accs.max()
    try:
        d = brentq(lambda d: best_acc(d) - acc, 0.0, 6.0)
    except ValueError:
        return float("nan")
    return float(norm.cdf(d / np.sqrt(2)))


def main() -> None:
    rows, pooled = [], []
    print(f"{'asset':8} {'always long':>11} {'KNN vote':>9} {'drift rule':>10} {'(b>=1.1 share)':>14}  {'AUC vote':>9}  {'AUC pred ret':>13}   rule - always long (95% CI)")
    for a in ASSETS:
        df = load(a)
        if df is None:
            continue
        wf = walk_rule(df)
        wf = wf.assign(long_=1, knn=np.where(wf["raw_dir"] == 0, 1, wf["raw_dir"]))
        al, kv, dr = thin_acc(wf, "long_"), thin_acc(wf, "knn"), thin_acc(wf, "rule")
        always_share = float((wf["b"] >= GRID[-1] - 1e-9).mean())
        d, lo, hi = paired_diff(wf, "rule", "long_")
        auc_v = auc_ci(df.iloc[int(len(df) * 0.5):], "score")
        auc_p = auc_ci(df.iloc[int(len(df) * 0.5):], "pred_cum_return")
        print(f"{a:8} {al:10.1f}% {kv:8.1f}% {dr:9.1f}% {always_share*100:12.0f}%  {auc_v[0]:.3f}({auc_v[1]:.2f}-{auc_v[2]:.2f}) {auc_p[0]:.3f}({auc_p[1]:.2f}-{auc_p[2]:.2f})   {d:+.1f} ({lo:+.1f} to {hi:+.1f})")
        pooled.append(wf.assign(asset=a))
    P = pd.concat(pooled)
    # Pooled: weight every asset equally (each asset's own non-overlapping accuracy, averaged)
    def asset_mean(col):
        return float(np.mean([thin_acc(g, col) for _, g in P.groupby("asset")]))
    print("\nPOOLED (mean over assets):  always long %.1f%%   plain KNN vote %.1f%%   drift-aware rule %.1f%%" % (
        asset_mean("long_"), asset_mean("knn"), asset_mean("rule")))
    d, lo, hi = paired_diff(P.sort_values("date"), "rule", "long_")
    print("drift-aware rule minus always long, all bars pooled: %+.2f points (95%% CI %+.2f to %+.2f)" % (d, lo, hi))
    d, lo, hi = paired_diff(P.sort_values("date"), "knn", "long_")
    print("plain KNN vote minus always long, all bars pooled:   %+.2f points (95%% CI %+.2f to %+.2f)" % (d, lo, hi))

    print("\nWhat AUC would a classifier need for 70% accuracy at the base rates seen here?")
    for br in (0.50, 0.55, 0.58, 0.62, 0.68):
        print(f"  base rate {br:.0%}: AUC {auc_needed_for(0.70, br):.2f}   (for 65%: {auc_needed_for(0.65, br):.2f})")
    print("  Best honest AUC found anywhere in this project (market context, pooled): 0.54")


if __name__ == "__main__":
    main()
