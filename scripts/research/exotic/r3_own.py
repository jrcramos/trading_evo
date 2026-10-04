# Lane A round 3 (ideas 13 and 14): own-asset trendiness and entropy features, all trailing windows of the asset's daily log returns (value of bar t uses returns up to and including t).
import numpy as np
import pandas as pd
from numba import njit


# ======================================================================================================
# Idea 13: trendiness
# ======================================================================================================
def _agg_var(lr: pd.Series, q: int, W: int):
    """Mean-adjusted variance of overlapping q-day sums over the trailing W days (Lo-MacKinlay numerator, divided by the number of sums)."""
    mu = lr.rolling(W, min_periods=W).mean()
    Sq = lr.rolling(q, min_periods=q).sum()
    m = W - q + 1
    s1 = Sq.rolling(m, min_periods=m).sum()
    s2 = (Sq ** 2).rolling(m, min_periods=m).sum()
    return (s2 - 2 * q * mu * s1 + m * (q * mu) ** 2) / m


def trend_from_lr(lr: np.ndarray) -> pd.DataFrame:
    r = pd.Series(np.asarray(lr, float))
    r.iloc[0] = np.nan                                                          # the first bar has no return
    out = {}
    v1 = _agg_var(r, 1, 252)
    for q in (5, 10, 21):
        out[f"lvr{q}"] = np.log(_agg_var(r, q, 252) / (q * v1))
    # aggregated-variance Hurst exponent over a 504-day window: slope of log Var(q-day sum) on log q, q in 1,2,4,8,16,32; H = slope / 2
    qs = [1, 2, 4, 8, 16, 32]
    LV = np.column_stack([np.log(_agg_var(r, q, 504).to_numpy()) for q in qs])
    lq = np.log(np.array(qs, float))
    lqc = lq - lq.mean()
    out["hurst504"] = 0.5 * ((LV - LV.mean(1, keepdims=True)) @ lqc) / (lqc ** 2).sum()
    # Kaufman efficiency ratio of the log price over n days
    ar = r.abs()
    cum = r.fillna(0).cumsum()
    for n in (21, 63):
        net = (cum - cum.shift(n)).abs()
        path = ar.rolling(n, min_periods=n).sum()
        out[f"er{n}"] = net / path
    return pd.DataFrame({k: np.asarray(v, float) for k, v in out.items()})


def trend_features(panel) -> pd.DataFrame:
    F = trend_from_lr(panel.lr)
    F.index = pd.DatetimeIndex(panel.dates)
    return F


# ======================================================================================================
# Idea 14: entropy
# ======================================================================================================
@njit(cache=True)
def _pattern_ids(x, m):
    """Ordinal pattern index of every length-m window ending at i (delay 1), -1 until i >= m-1 or if a NaN is inside. Ties are broken by position (stable)."""
    n = len(x)
    out = np.full(n, -1, np.int64)
    perm = np.empty(m, np.int64)
    for i in range(m - 1, n):
        bad = False
        for k in range(m):
            if np.isnan(x[i - m + 1 + k]):
                bad = True
        if bad:
            continue
        # rank of each element within the window (stable), then a base-m code of the rank vector
        code = 0
        for a in range(m):
            rk = 0
            va = x[i - m + 1 + a]
            for b in range(m):
                vb = x[i - m + 1 + b]
                if vb < va or (vb == va and b < a):
                    rk += 1
            code = code * m + rk
        out[i] = code
    return out


@njit(cache=True)
def _perm_entropy(codes, W, ncode, norm):
    """Normalised Shannon entropy of the pattern distribution inside each trailing window of W pattern codes (counts updated incrementally)."""
    n = len(codes)
    out = np.full(n, np.nan)
    cnt = np.zeros(ncode, np.int64)
    valid = 0
    for i in range(n):
        c = codes[i]
        if c >= 0:
            cnt[c] += 1
            valid += 1
        j = i - W
        if j >= 0 and codes[j] >= 0:
            cnt[codes[j]] -= 1
            valid -= 1
        if i >= W - 1 and valid >= int(0.9 * W):
            h = 0.0
            for k in range(ncode):
                if cnt[k] > 0:
                    p = cnt[k] / valid
                    h -= p * np.log(p)
            out[i] = h / norm
    return out


def perm_entropy(lr, m, W):
    x = np.asarray(lr, float).copy()
    x[0] = np.nan
    codes = _pattern_ids(x, m)
    # base-m codes of rank vectors: not all m^m codes are valid permutations, only m! occur; entropy normalised by log(m!)
    ncode = m ** m
    import math
    return _perm_entropy(codes, W, ncode, math.log(math.factorial(m)))


@njit(cache=True)
def _phi_counts(x, m, r):
    """Number of ordered pairs (i, j), i != j, of length-m templates within Chebyshev distance r, and number of templates. Templates i = 0..n-m."""
    n = len(x) - m + 1
    tot = 0
    for i in range(n):
        for j in range(i + 1, n):
            ok = True
            for k in range(m):
                if abs(x[i + k] - x[j + k]) > r:
                    ok = False
                    break
            if ok:
                tot += 1
    return tot, n


@njit(cache=True)
def _sampen_window(x, m, rr):
    # N - m templates of length m and of length m+1 (the same start points), self-matches excluded
    n = len(x) - m
    a = 0
    b = 0
    for i in range(n):
        for j in range(i + 1, n):
            ok = True
            for k in range(m):
                if abs(x[i + k] - x[j + k]) > rr:
                    ok = False
                    break
            if ok:
                b += 1
                if abs(x[i + m] - x[j + m]) <= rr:
                    a += 1
    if b == 0:
        return np.nan
    if a == 0:
        a_ = 0.5
    else:
        a_ = a
    return -np.log(a_ / b)


@njit(cache=True)
def _apen_window(x, m, rr):
    def phi(mm):
        n = len(x) - mm + 1
        s = 0.0
        for i in range(n):
            c = 0
            for j in range(n):
                ok = True
                for k in range(mm):
                    if abs(x[i + k] - x[j + k]) > rr:
                        ok = False
                        break
                if ok:
                    c += 1
            s += np.log(c / n)
        return s / n
    return phi(m) - phi(m + 1)


@njit(cache=True)
def _rolling_entropy(x, W, m, rcoef, kind, step):
    n = len(x)
    out = np.full(n, np.nan)
    for i in range(W - 1, n, step):
        w = x[i - W + 1:i + 1]
        if np.isnan(w).any():
            continue
        sd = np.std(w)
        if sd <= 0:
            continue
        rr = rcoef * sd
        out[i] = _sampen_window(w, m, rr) if kind == 0 else _apen_window(w, m, rr)
    return out


def entropy_from_lr(lr) -> pd.DataFrame:
    x = np.asarray(lr, float).copy()
    x[0] = np.nan
    out = {"pe3_63": perm_entropy(lr, 3, 63), "pe4_126": perm_entropy(lr, 4, 126), "pe4_252": perm_entropy(lr, 4, 252)}
    out["se126"] = _rolling_entropy(x, 126, 2, 0.2, 0, 1)
    out["se252"] = _rolling_entropy(x, 252, 2, 0.2, 0, 1)
    out["ae126"] = _rolling_entropy(x, 126, 2, 0.2, 1, 1)
    return pd.DataFrame(out)


def entropy_features(panel) -> pd.DataFrame:
    F = entropy_from_lr(panel.lr)
    F.index = pd.DatetimeIndex(panel.dates)
    return F
