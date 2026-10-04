# Research script (2026-10-03 exotic round 3, lane B, idea 16): fractional differentiation (fixed-width window, Lopez de Prado), a plain ADF test, and the
# causality unit tests. Pure numpy. No shipped file is modified.
import numpy as np

THRESH = 1e-4          # weights below this are dropped (fixed-width window)
MAX_WIDTH = 500        # cap on the window length (bars); all research queries start at bar >= 731, so the 28-bar descriptors are always defined
ADF_CRIT_5 = -2.862    # MacKinnon 5% critical value, constant, large sample
ADF_LAGS = 10


def ffd_weights(d, thresh=THRESH, max_width=MAX_WIDTH):
    """w[0] = 1, w[k] = -w[k-1] (d - k + 1) / k until |w[k]| < thresh (or max_width). d = 0 -> [1]; d = 1 -> [1, -1]."""
    w = [1.0]
    k = 1
    while k < max_width:
        wk = -w[-1] * (d - k + 1) / k
        if abs(wk) < thresh:
            break
        w.append(wk)
        k += 1
    return np.asarray(w, dtype=np.float64)


def ffd(x, d, thresh=THRESH, max_width=MAX_WIDTH):
    """Causal fixed-width fractional difference: out[t] = sum_{k=0}^{L-1} w[k] * x[t-k], NaN for t < L-1 or if any value in the window is not finite.
    Uses ONLY x[t-L+1 .. t]."""
    x = np.asarray(x, dtype=np.float64)
    w = ffd_weights(d, thresh, max_width)
    L = len(w)
    out = np.full(len(x), np.nan)
    if len(x) < L:
        return out
    fin = np.isfinite(x)
    xz = np.where(fin, x, 0.0)
    conv = np.convolve(xz, w, mode="full")[: len(x)]                 # conv[t] = sum_k w[k] xz[t-k]
    cnt = np.convolve(fin.astype(float), np.ones(L), mode="full")[: len(x)]
    ok = cnt >= L - 1e-9
    ok[: L - 1] = False
    out[ok] = conv[ok]
    return out


def adf_stat(x, lags=ADF_LAGS):
    """Augmented Dickey-Fuller t-statistic of the unit-root coefficient (regression with a constant and `lags` lagged differences)."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 100 + lags:
        return np.nan
    dx = np.diff(x)
    y = dx[lags:]
    cols = [np.ones(len(y)), x[lags:-1]]
    for i in range(1, lags + 1):
        cols.append(dx[lags - i: -i])
    X = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    s2 = res @ res / (len(y) - X.shape[1])
    cov = s2 * np.linalg.inv(X.T @ X)
    return float(beta[1] / np.sqrt(cov[1, 1]))


D_GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)


def min_d(x, grid=D_GRID, crit=ADF_CRIT_5, thresh=THRESH, max_width=MAX_WIDTH, tail=2500):
    """Smallest d on the grid whose fixed-width fractional difference of x rejects the unit root (ADF t-stat below the 5% critical value),
    tested on the last `tail` finite values of the FD series. Returns (d, stat, table)."""
    table = {}
    for d in grid:
        f = ffd(x, float(d), thresh, max_width) if d > 0 else np.asarray(x, dtype=np.float64)
        f = f[np.isfinite(f)][-tail:]
        st = adf_stat(f)
        table[float(d)] = st
        if np.isfinite(st) and st < crit:
            return float(d), float(st), table
    return float(grid[-1]), table[float(grid[-1])], table


# ======================================================================================================
# Unit tests
# ======================================================================================================
def run_unit_tests(verbose=True):
    rng = np.random.default_rng(0)
    # weights: d = 0 identity, d = 1 first difference, known d = 0.5 weights (1, -0.5, -0.125, -0.0625)
    assert np.allclose(ffd_weights(0.0), [1.0])
    assert np.allclose(ffd_weights(1.0), [1.0, -1.0])
    assert np.allclose(ffd_weights(0.5, thresh=1e-12, max_width=4), [1.0, -0.5, -0.125, -0.0625])
    x = np.cumsum(rng.normal(size=3000)) + 100
    assert np.allclose(ffd(x, 1.0)[1:], np.diff(x))
    assert np.allclose(ffd(x, 0.0), x)
    # causality: the value at t is a function of x[<= t] only: replace everything after t by noise and recompute
    for d in (0.2, 0.4, 0.7):
        full = ffd(x, d)
        for t in (700, 1500, 2999):
            y = x.copy()
            y[t + 1:] = rng.normal(size=len(y) - t - 1) * 1e3
            part = ffd(y, d)
            assert np.array_equal(np.isnan(full[: t + 1]), np.isnan(part[: t + 1]))
            assert np.allclose(full[: t + 1], part[: t + 1], equal_nan=True), f"fracdiff at t <= {t} changed when the future was replaced (d={d})"
    # fixed width: the first L-1 values are NaN, the window is exactly len(w)
    L = len(ffd_weights(0.4))
    f = ffd(x, 0.4)
    assert np.isnan(f[: L - 1]).all() and np.isfinite(f[L - 1:]).all()
    # a NaN inside the window blanks exactly the windows containing it
    y = x.copy(); y[1000] = np.nan
    g = ffd(y, 0.4)
    assert np.isnan(g[1000:1000 + L]).all() and np.isfinite(g[1000 + L:]).all()
    # ADF: a random walk does not reject, white noise does, the minimum d of a random walk lies strictly between 0 and 1
    assert adf_stat(x) > -2.86
    assert adf_stat(rng.normal(size=3000)) < -10
    dm, st, _ = min_d(x)
    assert 0.0 < dm <= 1.0, dm
    if verbose:
        print(f"fracdiff unit tests passed (weights, d=1 equals diff, causality by future replacement, fixed width {L}, NaN handling, ADF); random-walk min d = {dm:.2f} (ADF {st:.2f})")
    return True


if __name__ == "__main__":
    run_unit_tests()
