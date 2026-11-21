"""
Data layer of the mixture-of-experts analog forecaster (see core/moe_engine.py).

Everything here is CAUSAL: the value stored for bar t uses only bars <= t (context series are already lagged one day by
core/market_context.py). `tests/test_moe.py` proves it by truncating the history and recomputing.

Units. The 21-bar-ahead log return is divided by a causal volatility scale `s_t`, so assets of different volatility share one
space: z_h(t) = log(P[t+h] / P[t]) / s_t. Analog outcomes are stored in the same z units, which replaces the app's
"vol-scale the neighbour's return by sigma_now / sigma_then" step.

Regimes follow the MATLAB rule (core/regime_labels.py): the rank of the 21-bar volatility inside its own trailing 756 bars,
kept continuous here (terciles route the specialist experts).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from core.regime_labels import MIN_HIST, RANK_WINDOW, matlab_volatility

logger = logging.getLogger("OmniKNN-MoE")

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "matlab_engine" / "data"
CONTEXT_PATH = ROOT_DIR / "data_cache" / "market_context_1d.csv"

ASSETS = ["BTC", "ETH", "GOLD", "GOOGL", "JPY_USD", "NVDA", "SP500", "BRK_B", "US10Y", "EUR_USD", "COPPER", "NIKKEI", "NASDAQ", "WTOIL",
          "INTEL", "KR200", "AAPL", "AMD", "META", "SAMSUNG", "XMR"]     # 2026-11-21: needs a MoE retrain
HORIZON = 21                       # bars; fixed by the app
H_GRID = (5, 10, 15, 21)           # horizons at which the distribution is scored and displayed
WIN = 28                           # analog window length (the app's seq_len)
SEP = 10                           # candidates are at least this many bars apart
Z_CLIP = 8.0
MIN_LIBRARY = 500                  # a query needs at least this many eligible library bars
NO_VOLUME = {"SP500", "JPY_USD", "EUR_USD", "NIKKEI", "NASDAQ"}   # their 'Volume' column is not traded volume: use the close location in the bar instead

# global-market series viewed through their causal expanding percentile rank (view V3 and the networks' context inputs)
CTX_SERIES = ["vix", "vix_term", "move", "skew", "c10_3m", "hyg_lqd_m21", "dxy_r63", "spx_dd252", "spx_rv21",
              "cu_gold_m63", "oil_r63", "nfci"]
CTX_MIN_PRESENT = 8

IND_NAMES = ["ret1n", "rsi14", "macd", "bbpos", "dd233", "pos233", "volratio", "flow"]


# ---------------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------------
def _parse_dates(col: pd.Series) -> pd.DatetimeIndex:
    """'2024-01-31 00:00:00+00:00' (yfinance files) or '31-Jan-2024' (BTCUSDT file), as core.timesfm_backtest.parse_dates."""
    s = col.astype(str).str.strip()
    iso = pd.to_datetime(s.str[:10], format="%Y-%m-%d", errors="coerce")
    dmy = pd.to_datetime(s, format="%d-%b-%Y", errors="coerce")
    return pd.DatetimeIndex(iso.fillna(dmy))


def _is_forming(out: pd.DataFrame, asset: str, now: Optional[pd.Timestamp] = None) -> bool:
    """The MATLAB rule (future_forecast_knn.m, applied to every asset): the newest bar is still forming when it is dated today (UTC) or
    snapshotted earlier with under 35% of the recent median volume. Mirrored exactly so the live range and the MATLAB card use the same bar."""
    if not len(out):
        return False
    ts = now if now is not None else pd.Timestamp.now(tz="UTC")
    today = (ts.tz_convert(None) if ts.tzinfo is not None else ts).normalize()
    if out.index[-1].normalize() >= today:
        return True
    if len(out) > 25:
        v = out["volume"].to_numpy(float)
        med = np.nanmedian(v[-21:-1])
        if np.isfinite(med) and med > 0 and v[-1] < 0.35 * med:
            return True
    return False


def load_ohlcv(asset: str, data_dir: Optional[Path] = None, drop_last="auto", now: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """Daily bars of an asset (same CSV the MATLAB engine reads). The models only ever see CLOSED bars. drop_last: True drops the final bar
    always (research datasets), False never, "auto" drops it when it is still forming (the app's rule: dated today in UTC, or under 35% of the
    recent median volume)."""
    d = Path(data_dir or DATA_DIR)
    aid = asset.strip().upper()
    path = d / f"{aid}_1d.csv"
    if aid in ("BTC", "BTCUSDT") and (d / "BTCUSDT_1d.csv").exists():
        path = d / "BTCUSDT_1d.csv"
    df = pd.read_csv(path)
    idx = _parse_dates(df.iloc[:, 0])
    out = pd.DataFrame({c.lower(): pd.to_numeric(df[c], errors="coerce").values for c in ("Open", "High", "Low", "Close", "Volume")},
                       index=idx)
    out = out[~out.index.isna()]
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out = out[(out["close"] > 0) & out["close"].notna()]
    if len(out) and (drop_last is True or (drop_last == "auto" and _is_forming(out, aid, now))):
        out = out.iloc[:-1]
    return out


def load_context(path: Optional[Path] = None) -> Optional[pd.DataFrame]:
    p = Path(path or CONTEXT_PATH)
    if not p.exists():
        return None
    return pd.read_csv(p, index_col=0, parse_dates=True).sort_index()


# ---------------------------------------------------------------------------------------------------
# Causal building blocks
# ---------------------------------------------------------------------------------------------------
def ewma_vol(lr: np.ndarray, lam: float = 0.94, warm: int = 20) -> np.ndarray:
    """RiskMetrics-style EWMA standard deviation of daily log returns, seeded with the first `warm` returns."""
    n = len(lr)
    v = np.full(n, np.nan)
    if n <= warm:
        return v
    var = float(np.mean(lr[1:warm + 1] ** 2))
    v[warm] = np.sqrt(var)
    for t in range(warm + 1, n):
        var = lam * var + (1.0 - lam) * lr[t] ** 2
        v[t] = np.sqrt(var)
    return v


def vol_scale(lr: np.ndarray) -> np.ndarray:
    """s_t: geometric mean of a 0.94-EWMA volatility and a 63-bar standard deviation. Known at the close of bar t."""
    e = ewma_vol(lr)
    r63 = pd.Series(lr).rolling(63, min_periods=21).std(ddof=1).to_numpy()
    s = np.sqrt(e * r63)
    s[~np.isfinite(s)] = np.nan
    return np.maximum(s, 1e-6)


def rolling_rank(x: np.ndarray, win: int = RANK_WINDOW, min_hist: int = MIN_HIST) -> np.ndarray:
    """Continuous version of the MATLAB regime rule: share of the trailing `win` values (this one included, ties half) below x[t].
    Fewer than `min_hist` values so far -> NaN."""
    n = len(x)
    r = np.full(n, np.nan)
    for t in range(min_hist - 1, n):
        w = x[max(0, t - win + 1): t + 1]
        w = w[np.isfinite(w)]
        if len(w) < min_hist or not np.isfinite(x[t]):
            continue
        r[t] = (np.count_nonzero(w < x[t]) + 0.5 * np.count_nonzero(w == x[t])) / len(w)
    return r


def expanding_rank(x: np.ndarray, min_hist: int = 250) -> np.ndarray:
    """Causal percentile of x[t] among all finite values up to t (ties half). NaN until `min_hist` finite values exist."""
    n = len(x)
    r = np.full(n, np.nan)
    seen: List[float] = []
    import bisect
    for t in range(n):
        v = x[t]
        if not np.isfinite(v):
            continue
        if len(seen) >= min_hist:
            lo = bisect.bisect_left(seen, v)
            hi = bisect.bisect_right(seen, v)
            r[t] = (lo + 0.5 * (hi - lo)) / len(seen)
        bisect.insort(seen, v)
    return r


def _ema(x: np.ndarray, span: int) -> np.ndarray:
    return pd.Series(x).ewm(span=span, adjust=False).mean().to_numpy()


def _rsi(close: np.ndarray, span: int = 14) -> np.ndarray:
    d = np.r_[0.0, np.diff(close)]
    up = pd.Series(np.maximum(d, 0.0)).ewm(alpha=1.0 / span, adjust=False).mean().to_numpy()
    dn = pd.Series(np.maximum(-d, 0.0)).ewm(alpha=1.0 / span, adjust=False).mean().to_numpy()
    return up / (up + dn + 1e-12)


def context_percentiles(ctx: Optional[pd.DataFrame], index: pd.DatetimeIndex) -> np.ndarray:
    """[len(index), len(CTX_SERIES)] causal expanding percentile rank of the global-market series, aligned to `index`
    (last known value; NaN where a series is not yet available)."""
    out = np.full((len(index), len(CTX_SERIES)), np.nan)
    if ctx is None or ctx.empty:
        return out
    c = ctx.copy()
    cols = {}
    for name in CTX_SERIES:
        if name == "vix_term" and "vix_term" not in c:
            continue
        if name in c:
            cols[name] = expanding_rank(c[name].to_numpy(float))
    pc = pd.DataFrame(cols, index=c.index).reindex(columns=CTX_SERIES)
    al = pc.reindex(pc.index.union(index)).sort_index().ffill().reindex(index)
    return al.to_numpy(float)


# ---------------------------------------------------------------------------------------------------
# Per-asset panel
# ---------------------------------------------------------------------------------------------------
@dataclass
class Panel:
    asset: str
    dates: pd.DatetimeIndex
    close: np.ndarray
    lr: np.ndarray                    # daily log return (lr[0] = 0)
    s: np.ndarray                     # causal volatility scale
    vol21: np.ndarray                 # MATLAB regime volatility (21-bar std)
    asset_pct: np.ndarray             # continuous regime rank in [0, 1]
    global_pct: np.ndarray            # the same rank for SP500, aligned by date
    ind: np.ndarray                   # [N, 8] standardised indicators (view V2 inputs)
    ctx_pct: np.ndarray               # [N, len(CTX_SERIES)]
    qfeat: np.ndarray                 # [N, nq] scale-free state features of bar t (network inputs)
    qnames: List[str]
    zpath: np.ndarray                 # [N, HORIZON] z-units cumulative forward log return, NaN where not yet known
    valid_v1: np.ndarray = field(default=None)
    valid_v2: np.ndarray = field(default=None)
    valid_v3: np.ndarray = field(default=None)

    @property
    def n(self) -> int:
        return len(self.close)


def _zscore_trailing(x: np.ndarray, win: int = 504, min_periods: int = 126) -> np.ndarray:
    s = pd.Series(x)
    m = s.rolling(win, min_periods=min_periods).mean()
    sd = s.rolling(win, min_periods=min_periods).std(ddof=1)
    z = ((s - m) / (sd + 1e-12)).clip(-4, 4)
    return z.to_numpy()


def build_panel(asset: str, ohlcv: pd.DataFrame, ctx: Optional[pd.DataFrame], sp_pct: Optional[pd.Series] = None) -> Panel:
    aid = asset.upper()
    o, h, l, c = (ohlcv[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    v = ohlcv["volume"].to_numpy(float)
    N = len(c)
    lr = np.r_[0.0, np.diff(np.log(c))]
    s = vol_scale(lr)
    vol21 = matlab_volatility(c)
    apct = rolling_rank(vol21)
    if sp_pct is not None and aid != "SP500":
        gp = sp_pct.reindex(sp_pct.index.union(ohlcv.index)).sort_index().ffill().reindex(ohlcv.index).to_numpy(float)
    else:
        gp = apct.copy()

    lc = np.log(c)
    sr = pd.Series(lr)
    sd5 = sr.rolling(5, min_periods=3).std(ddof=1).to_numpy()
    sd21 = sr.rolling(21, min_periods=10).std(ddof=1).to_numpy()
    sd63 = sr.rolling(63, min_periods=21).std(ddof=1).to_numpy()
    sd252 = sr.rolling(252, min_periods=126).std(ddof=1).to_numpy()
    ema21, ema50, ema200 = _ema(c, 21), _ema(c, 50), _ema(c, 200)
    macd = _ema(c, 21) - _ema(c, 89)
    macd_hist = (macd - _ema(macd, 7)) / (c + 1e-12)
    sma21 = pd.Series(c).rolling(21, min_periods=10).mean().to_numpy()
    std21 = pd.Series(c).rolling(21, min_periods=10).std(ddof=1).to_numpy()
    bbpos = (c - sma21) / (2.0 * std21 + 1e-12)
    hi233 = pd.Series(c).rolling(233, min_periods=60).max().to_numpy()
    lo233 = pd.Series(c).rolling(233, min_periods=60).min().to_numpy()
    dd233 = c / hi233 - 1.0
    pos233 = np.where(hi233 - lo233 > 1e-12, (c - lo233) / (hi233 - lo233 + 1e-12), 0.5)
    rsi = _rsi(c)
    volratio = np.log((sd5 + 1e-9) / (sd21 + 1e-9))
    rng = np.maximum(h - l, 1e-12)
    clv = (2 * c - h - l) / rng
    if aid in NO_VOLUME or not np.isfinite(v).any() or (v <= 0).mean() > 0.2:
        flow = clv
    else:
        lv = np.log(np.maximum(v, 1.0))
        flow = lv - _ema(lv, 21)
    raw = np.column_stack([lr / s, rsi, macd_hist / s, bbpos, dd233 / s, pos233, volratio, flow])
    ind = np.column_stack([_zscore_trailing(raw[:, j]) for j in range(raw.shape[1])])

    ctxp = context_percentiles(ctx, ohlcv.index)

    def mom(k: int) -> np.ndarray:
        out = np.full(N, np.nan)
        out[k:] = (lc[k:] - lc[:-k]) / (s[k:] * np.sqrt(k))
        return np.clip(out, -6, 6)

    drift = pd.Series(lr).rolling(756, min_periods=252).mean().to_numpy() / s
    atr = pd.Series(rng / c).rolling(14, min_periods=7).mean().to_numpy()
    cols = {
        "mom1": mom(1), "mom5": mom(5), "mom10": mom(10), "mom21": mom(21), "mom63": mom(63), "mom126": mom(126), "mom252": mom(252),
        "vr_5_21": volratio, "vr_21_63": np.log((sd21 + 1e-9) / (sd63 + 1e-9)), "vr_21_252": np.log((sd21 + 1e-9) / (sd252 + 1e-9)),
        "s_rel": np.log(s / (sd252 + 1e-9)),
        "asset_pct": apct, "global_pct": gp, "asset_pct_d21": apct - pd.Series(apct).shift(21).to_numpy(),
        "rsi14": rsi, "bbpos": np.clip(bbpos, -3, 3), "pos233": pos233, "dd233": np.clip(dd233 / (s * np.sqrt(63)), -8, 0),
        "ema21": np.clip((c / ema21 - 1) / (s * np.sqrt(10)), -6, 6), "ema50": np.clip((c / ema50 - 1) / (s * np.sqrt(25)), -6, 6),
        "ema200": np.clip((c / ema200 - 1) / (s * np.sqrt(100)), -6, 6),
        "clv5": pd.Series(clv).rolling(5, min_periods=3).mean().to_numpy(), "rng_atr": np.clip(rng / c / (atr + 1e-9), 0, 5),
        "skew63": pd.Series(lr).rolling(63, min_periods=30).skew().to_numpy(), "kurt63": np.clip(pd.Series(lr).rolling(63, min_periods=30).kurt().to_numpy(), -2, 20),
        "drift756": np.clip(drift, -0.5, 0.5),
    }
    for k, nm in enumerate(CTX_SERIES):
        cols[f"ctx_{nm}"] = ctxp[:, k]
    qnames = list(cols)
    qfeat = np.column_stack([cols[k] for k in qnames]).astype(np.float32)

    zpath = np.full((N, HORIZON), np.nan)
    for hh in range(1, HORIZON + 1):
        zpath[: N - hh, hh - 1] = np.clip((lc[hh:] - lc[: N - hh]) / s[: N - hh], -Z_CLIP, Z_CLIP)

    ok_s = np.isfinite(s)
    valid_v1 = np.zeros(N, bool)
    valid_v1[WIN - 1:] = ok_s[WIN - 1:]
    valid_v2 = np.zeros(N, bool)
    fin = np.isfinite(ind).all(1)
    ok = fin & ok_s
    valid_v2[WIN - 1:] = pd.Series(ok).rolling(WIN).min().to_numpy()[WIN - 1:] == 1.0
    valid_v3 = (np.isfinite(ctxp).sum(1) >= CTX_MIN_PRESENT) & ok_s
    return Panel(aid, ohlcv.index, c, lr, s, vol21, apct, gp, ind.astype(np.float32), ctxp.astype(np.float32), qfeat, qnames, zpath,
                 valid_v1, valid_v2, valid_v3)


def build_all(assets: Sequence[str] = ASSETS, data_dir: Optional[Path] = None, ctx: Optional[pd.DataFrame] = None, drop_last=True) -> Dict[str, Panel]:
    """Panels for every asset; SP500's regime rank is the global regime of everyone else."""
    if ctx is None:
        ctx = load_context()
    sp = load_ohlcv("SP500", data_dir, drop_last)
    sp_apct = pd.Series(rolling_rank(matlab_volatility(sp["close"].to_numpy(float))), index=sp.index)
    out = {}
    for a in assets:
        oh = sp if a.upper() == "SP500" else load_ohlcv(a, data_dir, drop_last)
        out[a.upper()] = build_panel(a, oh, ctx, sp_apct)
    return out


# ---------------------------------------------------------------------------------------------------
# Analog views: row-normalised descriptors so that rho = a . b (1 = identical)
# ---------------------------------------------------------------------------------------------------
def _rank_rows(W: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata
    return rankdata(W, axis=1).astype(np.float32)


def _norm_rows(W: np.ndarray) -> np.ndarray:
    W = W - W.mean(1, keepdims=True)
    return (W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-12)).astype(np.float32)


def windows(x: np.ndarray, L: int = WIN) -> np.ndarray:
    """[N, L] with row j = x[j-L+1 .. j] (oldest first); NaN where the window is incomplete."""
    N = len(x)
    W = np.full((N, L), np.nan, dtype=np.float64)
    for k in range(L):
        off = L - 1 - k
        W[off:, k] = x[: N - off] if off else x
    return W


def view_descriptors(p: Panel) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """name -> (query matrix [N, D], library matrix [N, D], valid mask [N]) in float32. rho(query t, library j) = Q[t] . L[j];
    1 means identical, the app's distance is d = 1 - rho.

    v1  price shape: Pearson of the 28-bar log-price window.
    v2  indicator windows: Spearman of the flattened 28-bar windows of 8 standardised indicators (the app's recipe).
    v3  global context: rho = 1 - |u_t - u_j|^2 / (2 D) on the percentile-rank vector, written as a plain dot product by
        augmenting the query and library vectors.
    """
    out: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    lc = np.log(p.close)
    W1 = windows(lc)
    v1 = p.valid_v1 & np.isfinite(W1).all(1)
    D1 = np.zeros_like(W1, dtype=np.float32)
    D1[v1] = _norm_rows(W1[v1])
    out["v1"] = (D1, D1, v1)

    cols = [windows(p.ind[:, j].astype(np.float64)) for j in range(p.ind.shape[1])]
    W2 = np.hstack(cols)
    v2 = p.valid_v2 & np.isfinite(W2).all(1)
    D2 = np.zeros_like(W2, dtype=np.float32)
    D2[v2] = _norm_rows(_rank_rows(W2[v2]))
    out["v2"] = (D2, D2, v2)

    c = p.ctx_pct.astype(np.float64)
    cc = np.where(np.isfinite(c), c, 0.5)
    u = (cc - 0.5) / 0.2887
    D = u.shape[1]
    sq = (u ** 2).sum(1, keepdims=True)
    ones = np.ones((len(u), 1))
    Q = np.hstack([u / np.sqrt(D), 1.0 - sq / (2.0 * D), ones]).astype(np.float32)
    L = np.hstack([u / np.sqrt(D), ones, -sq / (2.0 * D)]).astype(np.float32)
    out["v3"] = (Q, L, p.valid_v3.copy())
    return out
