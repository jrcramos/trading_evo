# Research script (2026-10-01): can the KNN warn about DANGER (big moves, drawdowns) better than a plain trailing-volatility formula?
# Run from the repo root:  python scripts/research/knn_danger_test.py        (writes scripts/research/_work/knn_danger.json)
"""
Direction is the one thing the KNN cannot do (AUC about 0.5 on every asset, see the playbook). Risk is different: volatility clusters, so
"how big will the next 21 days' moves be?" is far more predictable than "up or down?". The Trade Brain already uses trailing volatility
for that. The question here is whether the KNN's own saved outputs (confidence, analog coherence, predicted move, regime, vote) add anything.

PRE-REGISTERED (before any result): target = log of the next 21 days' realised volatility, plus the event "the asset falls more than
1.5 of its own 21-day sigmas at some point in the next 21 days". Baseline = log trailing 21-day and 63-day volatility with an intercept
per asset. Candidate = baseline plus the KNN features. Fit on dates before 2022-01-01 and score on dates from 2022-01-01 (out of time),
pooled over the nine assets. The KNN "adds danger information" only if the out-of-time R2 (volatility) or AUC (event) improves by a
margin whose 95% block-bootstrap interval excludes zero. Anything else means: no.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from core.timesfm_backtest import ASSETS, load_closes     # noqa: E402

DATA = ROOT / "matlab_engine" / "data"
OUT = ROOT / "scripts" / "research" / "_work" / "knn_danger.json"
H = 21
SPLIT = pd.Timestamp("2022-01-01")


def build():
    frames = []
    for aid in ASSETS:
        p = DATA / f"{aid}_oos_predictions.csv"
        if not p.exists():
            continue
        k = pd.read_csv(p)
        k["date"] = pd.to_datetime(k["date"])
        k = k.set_index("date")
        c = load_closes(aid)
        c.index = pd.DatetimeIndex(c.index).tz_localize(None) if pd.DatetimeIndex(c.index).tz is not None else pd.DatetimeIndex(c.index)
        c = c[~c.index.duplicated()].sort_index()
        lr = np.log(c).diff()
        rv21 = lr.rolling(21).std()
        rv63 = lr.rolling(63).std()
        fwd_rv = lr[::-1].rolling(H).std()[::-1].shift(-1)          # std of the NEXT 21 daily returns (t+1 .. t+21)
        logp = np.log(c)
        fwd_min = pd.concat([logp.shift(-j) - logp for j in range(1, H + 1)], axis=1).min(axis=1)   # worst point of the next 21 days
        d = pd.DataFrame({"rv21": rv21, "rv63": rv63, "fwd_rv": fwd_rv, "fwd_min": fwd_min}).join(k, how="inner")
        d["asset"] = aid
        d["z_down"] = d["fwd_min"] / (d["rv63"] * np.sqrt(H))      # worst drop in units of the asset's own 21-day sigma
        frames.append(d.dropna(subset=["rv21", "rv63", "fwd_rv", "fwd_min", "confidence", "coherence", "pred_cum_return"]))
    df = pd.concat(frames).sort_index()
    df = df[(df["rv21"] > 0) & (df["rv63"] > 0) & (df["fwd_rv"] > 0)]
    return df


def design(df, with_knn):
    X = pd.DataFrame(index=df.index)
    X["l21"] = np.log(df["rv21"])
    X["l63"] = np.log(df["rv63"])
    if with_knn:
        X["coh"] = df["coherence"]
        X["conf"] = df["confidence"]
        X["abs_pred"] = df["pred_cum_return"].abs() / (df["rv63"] * np.sqrt(H))       # predicted move in sigma units
        X["vote_conf"] = df["raw_dir"] * df["confidence"]
        for r in (1, 2):
            X[f"reg{r}"] = (df["regime"] == r).astype(float)
    for a in sorted(df["asset"].unique())[1:]:
        X[f"a_{a}"] = (df["asset"] == a).astype(float)
    X["c"] = 1.0
    return X


def fit_ols(X, y):
    beta, *_ = np.linalg.lstsq(X.values, y.values, rcond=None)
    return beta


def r2(y, p):
    return 1 - float(((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def logit_fit(X, y, l2=1.0, iters=60):
    A = X.values
    w = np.zeros(A.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(A @ w, -30, 30)))
        g = A.T @ (p - y.values) + l2 * np.r_[w[:-1], 0.0]
        W = p * (1 - p)
        Hm = (A.T * W) @ A + l2 * np.eye(A.shape[1])
        w -= np.linalg.solve(Hm + 1e-9 * np.eye(len(w)), g)
    return w


def block_bootstrap_diff(dates, y, p_base, p_knn, stat, n=1000, seed=3):
    """95% interval of stat(y, p_knn) - stat(y, p_base) with 21-day blocks of calendar time."""
    rng = np.random.default_rng(seed)
    order = np.argsort(dates.values)
    y, pb, pk = y.values[order], p_base[order], p_knn[order]
    m = len(y)
    block = 21 * 9                     # nine assets share each calendar day, so about 21 days of rows per asset
    nb = int(np.ceil(m / block))
    out = []
    for _ in range(n):
        starts = rng.integers(0, max(m - block, 1), nb)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:m]
        try:
            out.append(stat(y[idx], pk[idx]) - stat(y[idx], pb[idx]))
        except Exception:
            continue
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main():
    df = build()
    train, test = df[df.index < SPLIT], df[df.index >= SPLIT]
    print(f"{len(df):,} asset-days, {df['asset'].nunique()} assets; train {train.index.min().date()}..{train.index.max().date()} ({len(train):,}), "
          f"test {test.index.min().date()}..{test.index.max().date()} ({len(test):,})")
    y_tr, y_te = np.log(train["fwd_rv"]), np.log(test["fwd_rv"])
    res = {"n_train": len(train), "n_test": len(test)}

    # 1) volatility forecast: log next-21-day realised volatility
    Xb_tr, Xb_te = design(train, False), design(test, False)
    Xk_tr, Xk_te = design(train, True), design(test, True)
    pb = Xb_te.values @ fit_ols(Xb_tr, y_tr)
    pk = Xk_te.values @ fit_ols(Xk_tr, y_tr)
    naive = np.log(test["rv21"]).values                       # "next month will look like the last month"
    rb, rk = r2(y_te, pb), r2(y_te, pk)
    lo, hi = block_bootstrap_diff(test.index, y_te, pb, pk, r2)
    print("\nNext-21-day volatility (log), out of time:")
    print(f"  naive (last 21 days)            R2 {r2(y_te, naive):6.3f}")
    print(f"  baseline (trailing 21d + 63d)   R2 {rb:6.3f}")
    print(f"  baseline + KNN outputs          R2 {rk:6.3f}   gain {rk-rb:+.4f}  95% interval [{lo:+.4f}, {hi:+.4f}]")
    res["vol"] = {"naive_r2": r2(y_te, naive), "baseline_r2": rb, "with_knn_r2": rk, "gain": rk - rb, "gain_ci": [lo, hi]}

    # 2) event: the worst point of the next 21 days is more than 1.5 sigma below today
    ev_tr, ev_te = (train["z_down"] < -1.5).astype(float), (test["z_down"] < -1.5).astype(float)
    print(f"\nDownside event (worst drop in the next 21 days beyond 1.5 own-sigmas): {ev_tr.mean()*100:.1f}% of train days, {ev_te.mean()*100:.1f}% of test days")
    wb = logit_fit(Xb_tr, ev_tr)
    wk = logit_fit(Xk_tr, ev_tr)
    sb, sk = Xb_te.values @ wb, Xk_te.values @ wk
    ab, ak = auc(ev_te, sb), auc(ev_te, sk)
    lo, hi = block_bootstrap_diff(test.index, ev_te, sb, sk, auc)
    print(f"  baseline (trailing vol)         AUC {ab:.3f}")
    print(f"  baseline + KNN outputs          AUC {ak:.3f}   gain {ak-ab:+.4f}  95% interval [{lo:+.4f}, {hi:+.4f}]")
    res["event"] = {"rate_test": float(ev_te.mean()), "baseline_auc": ab, "with_knn_auc": ak, "gain": ak - ab, "gain_ci": [lo, hi]}

    # 3) each KNN output on its own against the same event, for the record
    print("\nEach KNN output alone, AUC for the downside event (0.5 = nothing; trailing vol shown for scale):")
    res["single"] = {}
    for name, s in (("trailing 63d volatility", test["rv63"]), ("KNN coherence", test["coherence"]), ("KNN confidence", test["confidence"]),
                    ("KNN |predicted move| / sigma", test["pred_cum_return"].abs() / (test["rv63"] * np.sqrt(H))), ("KNN regime", test["regime"])):
        a = auc(ev_te, s)
        res["single"][name] = a
        print(f"  {name:32} AUC {a:.3f}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print("\nsaved", OUT)


if __name__ == "__main__":
    main()
