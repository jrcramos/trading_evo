# Lane A idea 9 (exotic round 2): daily realized-volatility features from Binance 5-minute klines. See RESULTS.md (preregistration).
# Day t = the UTC calendar day; the features of day t use ONLY 5-minute bars opened inside that day (00:00 .. 23:55 UTC), so they are known at the
# same moment as the daily bar's close. `truncation_test` proves it numerically (features unchanged when all later 5-minute data is deleted).
import numpy as np
import pandas as pd
from pathlib import Path

IDIR = Path(__file__).resolve().parents[1] / "_work" / "exotic" / "intraday"
BARS = 288                       # 5-minute bars per UTC day
NIGHT = 96                       # first 8 hours of the UTC day (00:00-08:00): the "overnight / Asia session" part of a 24h market
MIN_BARS = 250                   # a day with fewer real 5-minute bars is treated as missing
FEATS = ["lrv1", "lrv5", "lrv21", "jump5", "jump21", "sj5", "sj21", "night5", "night21"]
RANGE_FEATS = ["lpk1", "lpk5", "lpk21"]      # daily-range control (needs only the daily bar)


def load_5m(sym):
    z = np.load(IDIR / f"{sym}_5m.npz")
    return {k: z[k] for k in z.files}


def daily_measures(k, last_day=None):
    """k: dict of 5-minute arrays (t in ms). Returns a DataFrame indexed by UTC day with rv, bv, rs_pos, rs_neg, rv_night, nbars.
    The 5-minute grid is complete (missing bars -> carried close, zero return); the first return of a day is measured from the previous day's last close."""
    t = k["t"]
    day = (t // 86_400_000).astype(np.int64)
    d0, d1 = int(day[0]), int(day[-1]) if last_day is None else int(last_day)
    n_days = d1 - d0 + 1
    slot = (t % 86_400_000) // 300_000
    keep = day <= d1
    grid = np.full(n_days * BARS, np.nan)
    real = np.zeros(n_days * BARS, bool)
    pos = (day[keep] - d0) * BARS + slot[keep]
    grid[pos] = k["c"][keep]
    real[pos] = True
    g = pd.Series(grid).ffill().to_numpy()
    lg = np.log(g)
    r = np.r_[0.0, np.diff(lg)]
    r[np.isnan(r)] = 0.0
    R = r.reshape(n_days, BARS)
    nb = real.reshape(n_days, BARS).sum(1)
    r2 = R ** 2
    rv = r2.sum(1)
    absr = np.abs(R)
    bv = (np.pi / 2.0) * (absr[:, 1:] * absr[:, :-1]).sum(1)
    out = pd.DataFrame({"rv": rv, "bv": bv, "rs_pos": (r2 * (R > 0)).sum(1), "rs_neg": (r2 * (R < 0)).sum(1), "rv_night": r2[:, :NIGHT].sum(1), "nb": nb},
                       index=pd.to_datetime(np.arange(d0, d1 + 1) * 86_400_000, unit="ms"))
    out.loc[out["nb"] < MIN_BARS, ["rv", "bv", "rs_pos", "rs_neg", "rv_night"]] = np.nan
    return out


def features(dm: pd.DataFrame, s_by_day: pd.Series):
    """9 scale-free features per day, aligned to the index of `s_by_day` (the causal vol scale s_t of the daily panel; day t's value is known at the close of day t)."""
    dm = dm.reindex(s_by_day.index)
    s = s_by_day.to_numpy(float)
    f = {}
    for w, nm in ((1, "lrv1"), (5, "lrv5"), (21, "lrv21")):
        f[nm] = np.log(np.sqrt(dm["rv"].rolling(w, min_periods=max(1, int(0.6 * w))).mean()) / s)
    jump = (np.maximum(dm["rv"] - dm["bv"], 0) / dm["rv"])
    for w in (5, 21):
        f[f"jump{w}"] = jump.rolling(w, min_periods=int(0.6 * w)).mean()
        sp, sn, sv = (dm[c].rolling(w, min_periods=int(0.6 * w)).sum() for c in ("rs_pos", "rs_neg", "rv"))
        f[f"sj{w}"] = (sp - sn) / sv
        f[f"night{w}"] = dm["rv_night"].rolling(w, min_periods=int(0.6 * w)).sum() / sv
    return pd.DataFrame({k: f[k] for k in FEATS}).to_numpy(float)


def range_features(ohlc: pd.DataFrame):
    """Daily-range (Parkinson) control: the intraday information already inside the daily high / low."""
    pk = (np.log(ohlc["high"] / ohlc["low"]) ** 2) / (4 * np.log(2))
    s = ohlc["s"]
    f = {}
    for w, nm in ((1, "lpk1"), (5, "lpk5"), (21, "lpk21")):
        f[nm] = np.log(np.sqrt(pk.rolling(w, min_periods=max(1, int(0.6 * w))).mean()) / s)
    return pd.DataFrame({k: f[k] for k in RANGE_FEATS}).to_numpy(float)


def forward_rv_intraday(dm: pd.DataFrame, index: pd.DatetimeIndex):
    """sqrt(mean of the next 21 days' 5-minute RV) at each day t (days t+1..t+21): the variant training target (outcome-side, only used on rows whose window ended)."""
    rv = dm["rv"].reindex(index)
    fwd = rv[::-1].rolling(21, min_periods=18).mean()[::-1].shift(-1)
    return np.sqrt(fwd.to_numpy(float))


def truncation_test(k, sym_dates, cut_day, s_by_day):
    """Recompute every feature with all 5-minute bars after `cut_day` (an int day number) deleted; days up to cut_day must be identical."""
    day = (k["t"] // 86_400_000).astype(np.int64)
    kt = {a: v[day <= cut_day] for a, v in k.items()}
    a = features(daily_measures(k), s_by_day)
    b = features(daily_measures(kt, last_day=cut_day), s_by_day)
    ix = np.where(s_by_day.index <= pd.Timestamp(cut_day * 86_400_000, unit="ms"))[0]
    both = np.isfinite(a[ix]) & np.isfinite(b[ix])
    return float(np.max(np.abs(a[ix][both] - b[ix][both]))), int((np.isfinite(a[ix]) != np.isfinite(b[ix])).sum())
