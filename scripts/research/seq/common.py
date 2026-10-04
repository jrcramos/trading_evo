# Research code (2026-10-04 sequential study): shared causal KNN stand-in + daily simulator + metrics. See PREREGISTRATION.md.
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from core.timesfm_backtest import ASSETS, load_closes  # noqa: E402

WORK = ROOT / "scripts" / "research" / "_work" / "seq"
WORK.mkdir(parents=True, exist_ok=True)
H, L, K, SEP = 21, 28, 10, 14        # same as ideas 6/8/9
SIDE_COST = 0.0008                   # 0.16% round trip
FIRST = 300                          # first bar index with a signal


def knn_signal(aid: str) -> pd.DataFrame:
    """Causal KNN up/down call at every bar (median of the 10 best non-adjacent analogs' 21-bar returns). Cached."""
    f = WORK / f"knn_{aid}.parquet"
    if f.exists():
        return pd.read_parquet(f)
    s = load_closes(aid)
    p = s.values.astype(float)
    N = len(p)
    W = np.lib.stride_tricks.sliding_window_view(np.log(p), L)
    R = rankdata(W, axis=1).astype(np.float32)
    R -= R.mean(axis=1, keepdims=True)
    R /= np.linalg.norm(R, axis=1, keepdims=True) + 1e-9
    fwd = np.full(N, np.nan)
    fwd[: N - H] = p[H:] / p[:-H] - 1
    med = np.full(N, np.nan)
    for t in range(FIRST, N):
        last_end = t - H
        sims = R[: last_end - L + 2] @ R[t - L + 1]
        ends = np.arange(L - 1, last_end + 1)
        chosen = []
        for o in np.argsort(-sims):
            e = ends[o]
            if all(abs(e - c) >= SEP for c in chosen):
                chosen.append(e)
                if len(chosen) == K:
                    break
        med[t] = np.median(fwd[chosen])
    df = pd.DataFrame({"close": p, "knn_med": med}, index=s.index)
    df.to_parquet(f)
    return df


def frame(aid: str) -> pd.DataFrame:
    d = knn_signal(aid).copy()
    d["sma200"] = d["close"].rolling(200, min_periods=200).mean()
    d["ret_next"] = d["close"].shift(-1) / d["close"] - 1      # return earned by a position decided at this close
    d["knn_long"] = (d["knn_med"] >= 0).astype(float).where(d["knn_med"].notna())
    d["trend_ok"] = (d["close"] > d["sma200"]).astype(float).where(d["sma200"].notna())
    return d


def simulate(w: pd.Series, ret_next: pd.Series) -> pd.Series:
    """Daily net strategy return for target weights w (decided at the close, earning the next bar)."""
    w = w.fillna(0.0)
    turn = w.diff().abs().fillna(w.abs())
    return (w * ret_next.fillna(0.0) - SIDE_COST * turn).iloc[:-1]


def metrics(r: pd.Series) -> dict:
    r = r.dropna()
    yrs = (r.index[-1] - r.index[0]).days / 365.25
    ppy = len(r) / max(yrs, 1e-9)
    eq = (1 + r).cumprod()
    return {
        "cagr": float((eq.iloc[-1] ** (1 / yrs) - 1) * 100) if eq.iloc[-1] > 0 else -100.0,
        "sharpe": float(r.mean() / (r.std() + 1e-12) * np.sqrt(ppy)),
        "mdd": float(abs((eq / eq.cummax() - 1).min()) * 100),
        "years": round(yrs, 1),
    }


def pooled(rets: dict) -> pd.Series:
    """Equal-weight, daily-rebalanced portfolio of whichever assets have a return that day."""
    return pd.DataFrame(rets).mean(axis=1, skipna=True).dropna()


def block_boot_mean_diff(d: pd.Series, block=21, n=3000, seed=0):
    x = d.dropna().values
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(len(x) / block))
    starts = np.arange(len(x) - block + 1)
    means = np.empty(n)
    for i in range(n):
        idx = rng.choice(starts, nb)
        means[i] = np.concatenate([x[s:s + block] for s in idx])[: len(x)].mean()
    return float(x.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def hysteresis(close, sma, up=1.02, dn=0.98):
    out, state = np.zeros(len(close)), 0.0
    for i, (c, m) in enumerate(zip(close, sma)):
        if np.isfinite(m):
            if c > up * m:
                state = 1.0
            elif c < dn * m:
                state = 0.0
        out[i] = state if np.isfinite(m) else np.nan
    return pd.Series(out, index=close.index)
