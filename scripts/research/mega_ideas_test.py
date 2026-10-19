"""
10,000+ idea study on the live trade stream (protocol: scripts/research/MEGA_IDEAS_2026-10-19.md, fixed before any result).

Every idea = a causal signal at the entry close (technical rule in the Sullivan-Timmermann-White / Brock-Lakonishok-LeBaron universe,
oscillators, momentum, Kakushadze-style time-series alphas, volatility/drawdown/range states, calendar, S&P 500 cross-asset rules, the macro
panel) x a usage mode (veto, require agreement, flip a short to long, or a flag gate). Each idea has a placebo twin: the same signal circularly
shifted in time by 1-5 years within its asset. Discovery 2016-2020 with Benjamini-Hochberg q=0.10; confirmation 2021-2026 one-sided p<0.05.

    python scripts/research/mega_ideas_test.py <stream_rows.csv>
The stream file needs columns date, asset, ret (21-day simple return), dir (live direction, -1/0/+1). Writes _work/mega_ideas_*.csv.
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from _novel_common import load_asset, load_ohlc, WORK  # noqa: E402
from core.timesfm_backtest import parse_dates  # noqa: E402
from core.validation import MATLAB_DATA_DIR  # noqa: E402
from core.market_context import load_panel  # noqa: E402

T0 = time.time()
SPLIT = pd.Timestamp("2021-01-01")


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def load_volume(aid, dates):
    path = Path(MATLAB_DATA_DIR) / f"{aid}_1d.csv"
    if aid == "BTC" and (Path(MATLAB_DATA_DIR) / "BTCUSDT_1d.csv").exists():
        path = Path(MATLAB_DATA_DIR) / "BTCUSDT_1d.csv"
    d = pd.read_csv(path)
    if "Volume" not in d.columns:
        return np.full(len(dates), np.nan)
    s = pd.Series(d["Volume"].astype(float).values, index=parse_dates(d.iloc[:, 0]))
    s = s[~s.index.isna()]; s = s[~s.index.duplicated(keep="last")].sort_index()
    v = s.reindex(dates).values
    return np.where(v > 0, v, np.nan)


# --------------------------------------------------------------------------------------------- signal families
def sgn_band(x, lo, hi):
    """+1 above hi, -1 below lo, 0 between, nan where x is nan"""
    out = np.where(x > hi, 1.0, np.where(x < lo, -1.0, 0.0))
    return np.where(np.isnan(x), np.nan, out)


def technical(c, o, h, l, v, prefix=""):
    """directional rules (+1/-1/0) and flags (1/0) on one price series; all windows end at the decision bar (causal)"""
    D, Fl = {}, {}
    s = pd.Series(c)
    ma = {n: s.rolling(n, min_periods=n).mean().values for n in (1, 2, 5, 10, 15, 20, 25, 30, 40, 50, 75, 100, 125, 150, 200, 250)}
    # 1 filter rules (STW)
    for e in (1, 2, 5, 10, 21, 63, 126, 252):
        lo_ = s.rolling(e + 1, min_periods=e + 1).min().values; hi_ = s.rolling(e + 1, min_periods=e + 1).max().values
        up = c / lo_ - 1; dn = 1 - c / hi_
        for x in (0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.25, 0.30, 0.40, 0.50):
            sig = np.where((up >= x) & (up >= dn), 1.0, np.where((dn >= x) & (dn > up), -1.0, 0.0))
            D[f"{prefix}filter_e{e}_x{x}"] = np.where(np.isnan(up), np.nan, sig)
    # 2 moving-average crosses with bands (STW / BLL)
    for sh in (1, 2, 5, 10, 15, 20, 25, 30, 40, 50):
        for lg in (20, 50, 75, 100, 125, 150, 200, 250):
            if sh >= lg:
                continue
            r = ma[sh] / ma[lg] - 1
            for b in (0.0, 0.0025, 0.005, 0.01, 0.02, 0.03, 0.05):
                D[f"{prefix}ma_{sh}_{lg}_b{b}"] = sgn_band(r, -b, b)
    # 3 support / resistance breakouts and 4 channel breakouts
    for n in (5, 10, 15, 20, 25, 50, 63, 100, 126, 150, 200, 250):
        hmax = s.rolling(n, min_periods=n).max().shift(1).values; lmin = s.rolling(n, min_periods=n).min().shift(1).values
        for b in (0.0, 0.005, 0.01, 0.02, 0.03, 0.05):
            sig = np.where(c > hmax * (1 + b), 1.0, np.where(c < lmin * (1 - b), -1.0, 0.0))
            D[f"{prefix}sr_n{n}_b{b}"] = np.where(np.isnan(hmax), np.nan, sig)
        width = hmax / lmin - 1
        pos = (c - lmin) / np.maximum(hmax - lmin, 1e-12)
        for wmax in (0.02, 0.05, 0.10, 0.15, 0.20, 0.30):
            sig = np.where(width <= wmax, np.where(c > hmax, 1.0, np.where(c < lmin, -1.0, 0.0)), 0.0)
            D[f"{prefix}chan_n{n}_w{wmax}"] = np.where(np.isnan(width), np.nan, sig)
        for th in (0.2, 0.3, 0.4):
            D[f"{prefix}chanpos_n{n}_t{th}"] = sgn_band(pos, th, 1 - th)          # trend-following position in the channel
            D[f"{prefix}chanposMR_n{n}_t{th}"] = -sgn_band(pos, th, 1 - th)       # mean reversion
    # 5 on-balance volume crosses
    if v is not None and np.isfinite(v).sum() > 500:
        obv = pd.Series(np.nancumsum(np.sign(np.r_[0, np.diff(c)]) * np.nan_to_num(v)))
        for sh in (1, 2, 5, 10, 20):
            for lg in (20, 50, 100, 200):
                r = obv.rolling(sh).mean().values - obv.rolling(lg).mean().values
                sc = obv.diff().abs().rolling(lg).mean().values + 1e-12
                for b in (0.0, 0.5, 1.0, 2.0):
                    D[f"{prefix}obv_{sh}_{lg}_b{b}"] = sgn_band(r / sc, -b, b)
    # 6 momentum / rate of change with skip
    for n in (5, 10, 15, 21, 42, 63, 84, 126, 189, 252):
        for k in (0, 5, 21):
            if k >= n:
                continue
            roc = s.shift(k).values / s.shift(n).values - 1
            for th in (0.0, 0.01, 0.02, 0.05, 0.10):
                D[f"{prefix}roc_n{n}_k{k}_t{th}"] = sgn_band(roc, -th, th)
                D[f"{prefix}rocMR_n{n}_k{k}_t{th}"] = -sgn_band(roc, -th, th)
    # 7 RSI, 8 Bollinger, 9 stochastic: trend and mean-reversion readings
    d1 = s.diff()
    for n in (2, 3, 5, 7, 9, 14, 21, 28):
        up = d1.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean(); dn = (-d1.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
        rsi = (100 - 100 / (1 + up / dn.replace(0, np.nan))).values
        for lo_, hi_ in ((10, 90), (20, 80), (25, 75), (30, 70), (35, 65), (40, 60), (45, 55)):
            D[f"{prefix}rsi{n}_{lo_}"] = sgn_band(rsi, lo_, hi_); D[f"{prefix}rsiMR{n}_{lo_}"] = -sgn_band(rsi, lo_, hi_)
    for n in (10, 20, 50, 100, 200):
        z = ((s - s.rolling(n).mean()) / s.rolling(n).std()).values
        for k in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
            D[f"{prefix}boll{n}_{k}"] = sgn_band(z, -k, k); D[f"{prefix}bollMR{n}_{k}"] = -sgn_band(z, -k, k)
    hs, ls = pd.Series(h), pd.Series(l)
    for n in (5, 9, 14, 21, 50):
        hh = hs.rolling(n).max().values; ll = ls.rolling(n).min().values
        k_ = 100 * (c - ll) / np.maximum(hh - ll, 1e-12)
        for lo_, hi_ in ((10, 90), (20, 80), (25, 75), (30, 70), (35, 65), (40, 60), (45, 55)):
            D[f"{prefix}stoch{n}_{lo_}"] = sgn_band(k_, lo_, hi_); D[f"{prefix}stochMR{n}_{lo_}"] = -sgn_band(k_, lo_, hi_)
    # 10 MACD
    for f_, sl_, sg_ in ((5, 35, 5), (8, 17, 9), (12, 26, 9), (19, 39, 9), (24, 52, 9), (50, 100, 20)):
        m = s.ewm(span=f_, adjust=False).mean() - s.ewm(span=sl_, adjust=False).mean(); sigl = m.ewm(span=sg_, adjust=False).mean()
        D[f"{prefix}macd_{f_}_{sl_}"] = np.sign(m.values); D[f"{prefix}macdhist_{f_}_{sl_}"] = np.sign((m - sigl).values)
    # 13 consecutive closes
    up1 = (d1 > 0).astype(int); dn1 = (d1 < 0).astype(int)
    run_up = up1.groupby((up1 != up1.shift()).cumsum()).cumsum().where(up1 == 1, 0).values
    run_dn = dn1.groupby((dn1 != dn1.shift()).cumsum()).cumsum().where(dn1 == 1, 0).values
    for k in range(2, 8):
        sig = np.where(run_up >= k, 1.0, np.where(run_dn >= k, -1.0, 0.0))
        D[f"{prefix}streak{k}"] = sig; D[f"{prefix}streakMR{k}"] = -sig
    # 18 Kakushadze-style time-series alphas (single-asset versions)
    eps = 1e-9
    a101 = (c - o) / (h - l + eps)
    mid = (h + l) / 2 - c
    vv = pd.Series(v if v is not None else np.full(len(c), np.nan))
    a12 = np.sign(vv.diff().values) * -d1.values
    for w in (1, 5, 10, 21):
        for nm, x in (("a101", a101), ("amid", mid), ("a12", a12)):
            sm = pd.Series(x).rolling(w, min_periods=w).mean().values
            D[f"{prefix}{nm}_w{w}"] = np.sign(sm); D[f"{prefix}{nm}MR_w{w}"] = -np.sign(sm)
    for n in (5, 10, 21, 63):
        tsr = s.rolling(n).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True).values
        D[f"{prefix}tsrank{n}"] = sgn_band(tsr, 0.3, 0.7); D[f"{prefix}tsrankMR{n}"] = -sgn_band(tsr, 0.3, 0.7)
        if v is not None and np.isfinite(v).sum() > 500:
            cv = s.rolling(n).corr(vv).values
            D[f"{prefix}pvcorr{n}"] = sgn_band(cv, -0.3, 0.3) * np.where(np.isnan(d1.values), np.nan, np.sign(s.diff(n).values))
    # flags: volatility, drawdown, range, volume states
    lr = np.r_[np.nan, np.diff(np.log(c))]
    for w in (10, 21, 63, 126):
        vol = pd.Series(lr).rolling(w).std()
        pct = vol.expanding(min_periods=252).rank(pct=True).values
        for p in (0.1, 0.2, 0.3, 0.7, 0.8, 0.9):
            Fl[f"{prefix}volpct{w}_{'lo' if p < .5 else 'hi'}{p}"] = np.where(np.isnan(pct), np.nan, (pct < p) if p < .5 else (pct > p))
    for n in (21, 63, 126, 252, 504):
        ddn = 1 - c / s.rolling(n, min_periods=n).max().values
        for dd in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50):
            Fl[f"{prefix}dd{n}_{dd}"] = np.where(np.isnan(ddn), np.nan, ddn > dd)
    atr = pd.Series(np.maximum(h - l, np.abs(h - np.r_[np.nan, c[:-1]]))).rolling(14).mean().values
    for m_ in (1.5, 2.0, 2.5, 3.0):
        Fl[f"{prefix}range_{m_}"] = np.where(np.isnan(atr), np.nan, (h - l) > m_ * atr)
    for m_ in (1.0, 2.0, 3.0):
        Fl[f"{prefix}gapup_{m_}"] = np.where(np.isnan(atr), np.nan, (o - np.r_[np.nan, c[:-1]]) > m_ * atr / 2)
        Fl[f"{prefix}gapdn_{m_}"] = np.where(np.isnan(atr), np.nan, (np.r_[np.nan, c[:-1]] - o) > m_ * atr / 2)
    if v is not None and np.isfinite(v).sum() > 500:
        vz = ((vv - vv.rolling(63).mean()) / vv.rolling(63).std()).values
        for z in (-1.0, 1.0, 2.0, 3.0):
            Fl[f"{prefix}volz_{z}"] = np.where(np.isnan(vz), np.nan, (vz < z) if z < 0 else (vz > z))
    return D, Fl


def calendar_flags(dates):
    Fl = {}
    idx = pd.DatetimeIndex(dates); ym = idx.to_period("M"); pos = pd.Series(np.arange(len(idx)), index=idx)
    first = pos.groupby(ym).cumcount().values; last = pos[::-1].groupby(ym[::-1]).cumcount().values[::-1]
    for m in range(1, 13):
        Fl[f"cal_month{m}"] = (idx.month == m).astype(float)
    for d in range(5):
        Fl[f"cal_wd{d}"] = (idx.dayofweek == d).astype(float)
    for a_, b_ in ((1, 1), (2, 2), (3, 2), (3, 3), (4, 1), (1, 4)):
        Fl[f"cal_tom_f{a_}_l{b_}"] = ((first < a_) | (last < b_)).astype(float)
    Fl["cal_mid_month"] = ((idx.day >= 10) & (idx.day <= 20)).astype(float)
    Fl["cal_q_end_month"] = idx.month.isin([3, 6, 9, 12]).astype(float)
    Fl["cal_nov_apr"] = idx.month.isin([11, 12, 1, 2, 3, 4]).astype(float)
    Fl["cal_presidential_y3"] = ((idx.year % 4) == 3).astype(float)
    return Fl


# --------------------------------------------------------------------------------------------- main
def main(stream_path):
    rows = pd.read_csv(stream_path, parse_dates=["date"]).sort_values(["date", "asset"]).reset_index(drop=True)
    R = len(rows); dirn = rows["dir"].values.astype(float); ret = rows["ret"].values * 100.0
    assets = sorted(rows.asset.unique())
    log(f"stream: {R} rows, {int((dirn != 0).sum())} trades, assets {assets}")

    rng = np.random.default_rng(20261019)
    DIR, FLG, DIRp, FLGp = {}, {}, {}, {}

    def put(store, store_p, name, full, ix, rmask, offset):
        if name not in store:
            store[name] = np.full(R, np.nan); store_p[name] = np.full(R, np.nan)
        store[name][rmask] = full[ix]
        store_p[name][rmask] = np.roll(full, offset)[ix]

    # per-asset rules
    for aid in assets:
        a = load_asset(aid); oh = load_ohlc(aid)
        o, h, l, c = (oh[k].reindex(a.dates).values.astype(float) for k in ("Open", "High", "Low", "Close"))
        v = load_volume(aid, a.dates)
        rmask = (rows.asset == aid).values
        ix = np.searchsorted(a.dates.values, rows.date[rmask].values)
        n = len(c)
        D, Fl = technical(c, o, h, l, v)
        Fl.update(calendar_flags(a.dates))
        for name, full in D.items():
            put(DIR, DIRp, name, full, ix, rmask, int(rng.integers(252, min(1260, n - 1))))
        for name, full in Fl.items():
            put(FLG, FLGp, name, np.asarray(full, float), ix, rmask, int(rng.integers(252, min(1260, n - 1))))
        log(f"{aid}: {len(D)} directional rules, {len(Fl)} flags")

    # S&P 500 rules applied to every asset (cross-asset), on the S&P calendar
    a = load_asset("SP500"); oh = load_ohlc("SP500")
    o, h, l, c = (oh[k].reindex(a.dates).values.astype(float) for k in ("Open", "High", "Low", "Close"))
    D, Fl = technical(c, o, h, l, None, prefix="spx_")
    keepD = {k: v_ for k, v_ in D.items() if k.startswith(("spx_ma_", "spx_roc_", "spx_filter_e21", "spx_filter_e63", "spx_sr_", "spx_macd"))}
    ix = np.clip(np.searchsorted(a.dates.values, rows.date.values, side="right") - 1, 0, len(c) - 1)
    allm = np.ones(R, bool)
    for name, full in keepD.items():
        put(DIR, DIRp, name, full, ix, allm, int(rng.integers(252, 1260)))
    for name, full in Fl.items():
        if name.startswith(("spx_volpct", "spx_dd")):
            put(FLG, FLGp, name, np.asarray(full, float), ix, allm, int(rng.integers(252, 1260)))
    log(f"S&P 500 cross-asset: {len(keepD)} rules")

    # macro panel flags: each column above / below its pre-2016 quantiles, and its 21-day change sign
    panel = load_panel(refresh=False).sort_index()
    pix = np.clip(np.searchsorted(panel.index.values, rows.date.values, side="right") - 1, 0, len(panel) - 1)
    for col in panel.columns:
        x = panel[col].ffill().values.astype(float)
        pre = x[(panel.index < "2016-01-01") & np.isfinite(x)]
        if len(pre) < 500 or np.nanstd(pre) == 0:
            continue
        for q in (0.1, 0.2, 0.3, 0.7, 0.8, 0.9):
            th = np.quantile(pre, q)
            full = np.where(np.isnan(x), np.nan, (x < th) if q < .5 else (x > th))
            put(FLG, FLGp, f"mac_{col}_{'lo' if q < .5 else 'hi'}{q}", full, pix, allm, int(rng.integers(252, 1260)))
        ch = pd.Series(x).diff(21).values
        put(DIR, DIRp, f"mac_{col}_chg21", np.sign(ch), pix, allm, int(rng.integers(252, 1260)))
        put(DIR, DIRp, f"mac_{col}_chg21neg", -np.sign(ch), pix, allm, int(rng.integers(252, 1260)))
    # cross-asset breadth: share of the assets above their 200-day average
    cl = pd.concat({aid: pd.Series(load_asset(aid).p, index=load_asset(aid).dates) for aid in assets}, axis=1).sort_index().ffill()
    br = (cl > cl.rolling(200, min_periods=150).mean()).astype(float).where(cl.notna()).mean(axis=1).astype(float)
    bix = np.clip(np.searchsorted(br.index.values, rows.date.values, side="right") - 1, 0, len(br) - 1)
    for th in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        put(FLG, FLGp, f"breadth_gt{th}", np.where(np.isnan(br.values), np.nan, br.values > th), bix, allm, int(rng.integers(252, 1260)))
    log(f"signals: {len(DIR)} directional, {len(FLG)} flags")

    # --------------------------------------------------------------------------------------- ideas = signal x mode
    def ideas(DIRx, FLGx):
        names, deltas, nchg = [], [], []
        S = np.nan_to_num(np.vstack(list(DIRx.values())), nan=0.0); dn = list(DIRx.keys())
        F = np.nan_to_num(np.vstack(list(FLGx.values())), nan=0.0) > 0.5; fn = list(FLGx.keys())
        Fk = np.isfinite(np.vstack(list(FLGx.values())))
        sh, lg = dirn == -1, dirn == 1
        modes_d = {
            "vetoS": lambda s: np.where(sh & (s > 0), 0.0, dirn),
            "vetoL": lambda s: np.where(lg & (s < 0), 0.0, dirn),
            "vetoB": lambda s: np.where((sh & (s > 0)) | (lg & (s < 0)), 0.0, dirn),
            "agree": lambda s: np.where(s == dirn, dirn, 0.0),
            "flipS": lambda s: np.where(sh & (s > 0), 1.0, dirn),
        }
        for mname, fn_ in modes_d.items():
            new = fn_(S)
            deltas.append((new - dirn) * ret); nchg.append(new != dirn); names += [f"{x}|{mname}" for x in dn]
        modes_f = {
            "flat_if": lambda f, k: np.where(f, 0.0, dirn), "noS_if": lambda f, k: np.where(f & sh, 0.0, dirn),
            "noL_if": lambda f, k: np.where(f & lg, 0.0, dirn), "flat_ifnot": lambda f, k: np.where(~f & k, 0.0, dirn),
            "noS_ifnot": lambda f, k: np.where(~f & k & sh, 0.0, dirn), "noL_ifnot": lambda f, k: np.where(~f & k & lg, 0.0, dirn),
        }
        for mname, fn_ in modes_f.items():
            new = fn_(F, Fk)
            deltas.append((new - dirn) * ret); nchg.append(new != dirn); names += [f"{x}|{mname}" for x in fn]
        return names, np.vstack(deltas).astype(np.float32), np.vstack(nchg)

    names, DL, CH = ideas(DIR, FLG)
    names_p, DLp, CHp = ideas(DIRp, FLGp)
    log(f"ideas: {len(names)} real + {len(names_p)} placebo")
    np.savez_compressed(WORK / "mega_ideas_matrix.npz", names=np.array(names), DL=DL, CH=CH, names_p=np.array(names_p), DLp=DLp, CHp=CHp,
                        asset=rows.asset.values, date=rows.date.values.astype("datetime64[D]").astype(str), dirn=dirn, ret=ret)

    # --------------------------------------------------------------------------------------- statistics
    blk = (pd.DatetimeIndex(rows.date).values.astype("datetime64[D]").astype(np.int64) // 21)
    early = (rows.date < SPLIT).values

    def stats(DLx, CHx, mask):
        b = blk[mask]; ub, inv = np.unique(b, return_inverse=True); B = np.zeros((mask.sum(), len(ub)), np.float32); B[np.arange(mask.sum()), inv] = 1
        sums = DLx[:, mask] @ B; nb = sums.shape[1]
        mean = sums.mean(1); sd = sums.std(1, ddof=1) + 1e-12
        t = mean / (sd / np.sqrt(nb)); p = norm.sf(t)
        return DLx[:, mask].mean(1), t, p, CHx[:, mask].sum(1)

    def bh(p, q=0.10):
        m = len(p); o = np.argsort(p); thr = q * np.arange(1, m + 1) / m
        ok = p[o] <= thr; k = np.max(np.where(ok)[0]) + 1 if ok.any() else 0
        out = np.zeros(m, bool); out[o[:k]] = True; return out

    res = {}
    for tag, DLx, CHx, nm in (("real", DL, CH, names), ("placebo", DLp, CHp, names_p)):
        m1, t1, p1, c1 = stats(DLx, CHx, early); m2, t2, p2, c2 = stats(DLx, CHx, ~early); mf, tf, pf, cf = stats(DLx, CHx, np.ones(R, bool))
        disc = bh(p1) & (c1 >= 20)
        conf = disc & (m2 > 0) & (p2 < 0.05) & (c2 >= 20)
        hlz = (tf > 3.0) & (c1 >= 20) & (c2 >= 20)
        rho = spearmanr(t1, t2, nan_policy="omit").correlation
        top_disc = np.argsort(-t1)[:100]
        top_rho = np.mean(m2[top_disc] > 0)
        res[tag] = dict(n=len(nm), disc=int(disc.sum()), conf=int(conf.sum()), hlz=int(hlz.sum()), rho=rho, top100_pos_late=top_rho,
                        max_t_disc=float(np.nanmax(t1)))
        out = pd.DataFrame({"idea": nm, "d_early": m1, "t_early": t1, "p_early": p1, "n_early": c1, "d_late": m2, "t_late": t2, "p_late": p2,
                            "n_late": c2, "d_full": mf, "t_full": tf, "bh_discovery": disc, "confirmed": conf, "hlz_t3": hlz})
        out.to_csv(WORK / f"mega_ideas_{tag}.csv", index=False)
        log(f"{tag}: {res[tag]}")
        if tag == "real":
            print("\nTop 15 by discovery t (2016-2020) and how they did in 2021-2026:")
            print(out.sort_values("t_early", ascending=False).head(15)[["idea", "d_early", "t_early", "n_early", "d_late", "t_late", "n_late", "confirmed"]]
                  .to_string(index=False, float_format=lambda x: f"{x:+.3f}"))
            if conf.any():
                print("\nCONFIRMED ideas:")
                print(out[out.confirmed].sort_values("t_full", ascending=False)[["idea", "d_early", "t_early", "d_late", "t_late", "d_full", "t_full", "n_early", "n_late"]]
                      .to_string(index=False, float_format=lambda x: f"{x:+.3f}"))
    print("\nSUMMARY real vs placebo:")
    print(pd.DataFrame(res).T.to_string())


if __name__ == "__main__":
    main(sys.argv[1])
