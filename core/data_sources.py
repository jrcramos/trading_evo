"""
Source-specific repairs and downloads for the daily price files (2026-10-05).

* JPY_USD and EUR_USD (Yahoo JPY=X, EURUSD=X): since 2010-08-04 Yahoo's daily FX "Close" is a snapshot taken at the START
  of the bar (London midnight), i.e. the previous day's close: |Close - Open| is ~0 on every bar and the returns line up with
  the Fed's daily rate one day late (JPY_USD: correlation 0.81 shifted vs 0.19 as labelled). `fx_snapshot_fix` sets each bar's
  close to the next bar's open (the rate at the end of that day); the newest bar keeps its live close. EUR_USD was repaired
  from 2026-12-11: until then each bar's High / Low and the same day's dollar index already held the move from its close to
  the next (dollar-index change of day t against EUR_USD's change of day t+1: -0.86; same day -0.08), so every EUR_USD
  backtest scored the future (EVO_STRATEGY_PLAYBOOK.md Log, 2026-12-11).
* WTOIL (Yahoo CL=F): a continuous front-month series that jumps when the expiring contract is replaced by the next one
  (the day after the last trading day: 3 business days before the 25th of the month, 4 if the 25th is not a business day;
  the rule matches the EIA contract series on 277 of 279 rolls since 2001). `roll_adjust` ratio-adjusts every bar before
  each roll by the gap between the two contracts on the day before it, so returns are continuous and the newest prices stay
  the real CL=F quotes. Gap sources, best first: the EIA contract-1 / contract-2 series (to April 2024, when the EIA
  stopped publishing them), the next contract's own Yahoo history (contracts still trading), else an estimate that gives
  the roll day the USO oil fund's return.
* BTC: one source for every BTC file (data_cache/BTC_1d.csv, matlab_engine/data/BTC_1d.csv and BTCUSDT_1d.csv): Binance
  BTCUSDT daily candles (from 2017-08-17) with the volume summed over Binance, Bitfinex, Coinbase and Kraken, exactly what
  matlab_engine/get_historical_data.m built. Each exchange keeps its own incrementally updated file in matlab_engine/data.
* Bad price prints (2026-11-10): Yahoo serves single daily bars whose Low or High is a stray tick far from every trade of
  that day (EUR_USD 2012-01-27 Low 0.7606 on a 1.309 bar; holiday FX bars; BRK-B before its 2010 split). They fake stop /
  take-profit / liquidation hits in every replay that walks the daily High and Low. `clip_bad_prints` pulls such a wick
  back to the bar's own Open / Close: the reviewed bars in BAD_PRINTS, plus any wick more than PRINT_SIGMAS daily moves
  beyond the bar's body that neither neighbouring bar trades into (a real crash has trading near its low the day before or after).
* Wrong whole bars (2026-11-10): Yahoo's 2008 history of EURUSD=X and JPY=X has day and month swapped for 1-12 August:
  the bar of 2008-08-01 is served as 2008-01-08, 08-04 as 04-08, ... 08-12 as 12-08 (Open, High, Low and Close all belong
  to another day), and 13-25 August is missing. `apply_bar_corrections` rewrites the reviewed bars of
  config/price_corrections.csv on every download; `drop_island_bars` removes, for any asset, a bar whose whole range lies
  far outside the bars on both sides of it (the price cannot jump away and back without trading in between).
"""

from __future__ import annotations

import io
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"}


# ======================================================================================================
# JPY_USD, EUR_USD: Yahoo FX closes are start-of-day snapshots since 2010-08-04
# ======================================================================================================
FX_SNAPSHOT_SINCE = pd.Timestamp("2010-08-04", tz="UTC")
FX_SNAPSHOT_ASSETS = ("JPY_USD", "EUR_USD")


SNAPSHOT_RATIO = 0.1     # median |Close - Open| / (High - Low) below this = snapshot bars (0.00-0.03 since 2010, ~0.45 for real closes)


def fx_snapshot_fix(df: pd.DataFrame, since: pd.Timestamp = FX_SNAPSHOT_SINCE, asset: str = "JPY_USD") -> pd.DataFrame:
    """Close of each bar from `since` on = Open of the next bar (the newest bar keeps its live close); High/Low widened to
    contain it. Expects one row per trading day, sorted, tz-aware UTC index (after drop_non_trading_days).
    Guard: only bars that still look like snapshots are repaired (21-bar median of |Close - Open| / (High - Low) below
    SNAPSHOT_RATIO), so if Yahoo starts publishing real closes again those bars are left alone instead of shifted a day."""
    if df is None or len(df) < 2:
        return df
    out = df.copy()
    idx = pd.DatetimeIndex(out.index)
    since = since if idx.tz is not None else since.tz_localize(None)
    rng = (out["High"] - out["Low"]).where(out["High"] > out["Low"])
    ratio = (out["Close"] - out["Open"]).abs() / rng
    snapshot = (ratio.rolling(21, center=True, min_periods=5).median() < SNAPSHOT_RATIO).to_numpy()
    recent = np.asarray(idx >= since)[-60:]
    if recent.any() and not snapshot[-60:][recent].mean() > 0.5:
        logger.warning(f"{asset}: Yahoo's recent daily bars no longer look like start-of-day snapshots; leaving them unshifted.")
    nxt_open = out["Open"].shift(-1)
    fix = np.asarray(idx >= since) & snapshot & nxt_open.notna().to_numpy()
    out.loc[fix, "Close"] = nxt_open[fix]
    out["High"] = np.maximum(out["High"].to_numpy(), np.maximum(out["Open"].to_numpy(), out["Close"].to_numpy()))
    out["Low"] = np.minimum(out["Low"].to_numpy(), np.minimum(out["Open"].to_numpy(), out["Close"].to_numpy()))
    return out


# ======================================================================================================
# Bad price prints: a stray Low / High tick on one daily bar
# ======================================================================================================
PRINT_SIGMAS = 12.0      # wick length beyond the bar's body, in daily close-to-close standard deviations (prior 250 bars)
PRINT_MIN_BARS = 60      # bars of history needed before the automatic rule judges a wick

# Reviewed bad prints the automatic rule is too cautious to catch: asset -> [(day, column, wick as a fraction of the body
# edge when reviewed, evidence)]. A listed wick is only clipped while it is still at least half that long, so a bar the
# source later corrects (or rescales after a split) is left alone.
BAD_PRINTS: Dict[str, List[Tuple[str, str, float, str]]] = {
    "EUR_USD": [("2012-01-27", "Low", 0.419, "Low 0.7606 on a 1.3089 / 1.3093 bar; the days around it trade 1.29-1.32")],
    "JPY_USD": [("2024-12-25", "Low", 0.069, "Low 146.20 on Christmas Day; the days around it trade 156.1-158.1"),
                ("2020-01-01", "High", 0.025, "High 111.41 on New Year's Day; the days around it trade 107.9-109.6")],
    "BRK_B": [("2009-01-29", "Low", 0.138, "Low 50.02; BRK-A / 1500 traded 58.27-59.83 that day"),
              ("2009-02-03", "High", 0.148, "High 68.40; BRK-A / 1500 traded 59.13-60.33 that day")],
    "BTC": [("2011-11-25", "High", 4.0, "Bitstamp High 15.00 on a 2.50 / 2.75 bar; the days around it trade 2.2-3.1")],
}


def clip_bad_prints(df: pd.DataFrame, asset_id: Optional[str] = None, sigmas: float = PRINT_SIGMAS) -> pd.DataFrame:
    """Low / High prints that no trading supports are set to the bar's own min / max of Open and Close. Open and Close are
    never changed. Two rules:
    * the reviewed bars of BAD_PRINTS[asset_id];
    * automatic: the wick reaches more than `sigmas` daily moves (standard deviation of the prior 250 close-to-close log
      returns, at least PRINT_MIN_BARS of them) beyond the body AND neither the bar before nor the bar after trades past the
      midpoint between body and print. The newest bar has no next bar yet: its print is clipped now and judged again on
      the next refresh, which downloads it afresh. Real crashes pass (BTC 2013-04-10, 2020-03-12; WTOIL April 2020; COPPER 2025-07-30).
    Expects sorted rows with positive Open / High / Low / Close; returns the frame unchanged when nothing is clipped."""
    if df is None or len(df) == 0 or not {"Open", "High", "Low", "Close"}.issubset(df.columns):
        return df
    o, h, l, c = (df[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    lo_body, hi_body = np.minimum(o, c), np.maximum(o, c)
    with np.errstate(divide="ignore", invalid="ignore"):
        ex_lo, ex_hi = np.log(lo_body / l), np.log(h / hi_body)          # wick lengths (log)
        ret = pd.Series(np.log(c[1:] / c[:-1]))
        sd = np.r_[np.nan, np.nan, ret.rolling(250, min_periods=PRINT_MIN_BARS).std().to_numpy()[:-1]] if len(c) > 2 else np.full(len(c), np.nan)
        near_l = np.minimum(np.r_[l[1:], np.inf], np.r_[np.inf, l[:-1]])       # the lowest / highest the bars on either side traded
        near_h = np.maximum(np.r_[h[1:], -np.inf], np.r_[-np.inf, h[:-1]])
        bad_lo = (ex_lo > sigmas * sd) & ~(near_l <= np.sqrt(l * lo_body))
        bad_hi = (ex_hi > sigmas * sd) & ~(near_h >= np.sqrt(h * hi_body))
    days = pd.DatetimeIndex(df.index).strftime("%Y-%m-%d")
    for day, col, wick, _why in BAD_PRINTS.get(str(asset_id or "").upper(), []):
        at = np.flatnonzero(days == day)
        with np.errstate(divide="ignore", invalid="ignore"):
            for i in at:
                if col == "Low" and lo_body[i] / l[i] - 1 >= wick / 2:
                    bad_lo[i] = True
                elif col == "High" and h[i] / hi_body[i] - 1 >= wick / 2:
                    bad_hi[i] = True
    if not (bad_lo.any() or bad_hi.any()):
        return df
    out = df.copy()
    for mask, col, old, new in ((bad_lo, "Low", l, lo_body), (bad_hi, "High", h, hi_body)):
        for i in np.flatnonzero(mask):
            logger.warning(f"{asset_id or 'price data'} {days[i]}: bad {col} print {old[i]:.6g} set to {new[i]:.6g} (bar Open {o[i]:.6g}, Close {c[i]:.6g}).")
        out[col] = np.where(mask, new, old)
    return out


# ======================================================================================================
# Wrong whole bars: a bar that carries another day's prices
# ======================================================================================================
CORRECTIONS_FILE = Path(__file__).resolve().parent.parent / "config" / "price_corrections.csv"
ISLAND_SIGMAS = 4.0      # gap between a bar's range and BOTH neighbours' ranges, in daily standard deviations (prior 250 bars)
_corrections_cache: Dict[str, Any] = {"stamp": None, "rows": {}}


def load_bar_corrections(path: Optional[Path] = None) -> Dict[str, pd.DataFrame]:
    """Reviewed bars by asset: columns date, open, high, low, close, replaces_close, source (see config/price_corrections.csv).
    replaces_close = the wrong Close the source serves on that day; empty = the source has no bar on that day."""
    path = Path(path or CORRECTIONS_FILE)
    try:
        stamp = (str(path), path.stat().st_mtime_ns)
    except OSError:
        return {}
    if _corrections_cache["stamp"] != stamp:
        try:
            t = pd.read_csv(path, dtype={"asset": str, "date": str, "source": str})
            t["asset"] = t["asset"].str.upper()
            rows = {a: g.reset_index(drop=True) for a, g in t.groupby("asset")}
        except Exception as e:
            logger.error(f"Could not read {path.name} ({e}); no reviewed bars are applied.")
            rows = {}
        _corrections_cache.update(stamp=stamp, rows=rows)
    return _corrections_cache["rows"]


def apply_bar_corrections(df: pd.DataFrame, asset_id: Optional[str], path: Optional[Path] = None) -> pd.DataFrame:
    """Reviewed bars of config/price_corrections.csv written into a daily frame (sorted, tz-aware UTC index):
    * the frame has that day and its Close is still the wrong one on record (replaces_close): Open / High / Low / Close replaced;
    * the frame has no bar on that day although it has bars before and after it: the bar is added;
    * anything else (the source now serves another value, or the frame does not reach that day): left alone.
    Volume of a rewritten bar is 0, which the sanitizer then fills like any other missing volume."""
    table = load_bar_corrections(path).get(str(asset_id or "").upper())
    if table is None or df is None or len(df) < 2:
        return df
    idx = pd.DatetimeIndex(df.index)
    days = idx.strftime("%Y-%m-%d")
    first, last = days.min(), days.max()
    pos = {d: i for i, d in enumerate(days)}
    close = df["Close"].to_numpy(float)
    replace, add = [], []
    for r in table.itertuples(index=False):
        i = pos.get(r.date)
        if i is None:
            if first < r.date < last:
                add.append(r)
        elif pd.notna(r.replaces_close) and abs(close[i] / float(r.replaces_close) - 1) < 1e-4:
            replace.append((i, r))
    if not replace and not add:
        return df
    out = df.copy()
    cols = [out.columns.get_loc(k) for k in ("Open", "High", "Low", "Close")]
    vol = out.columns.get_loc("Volume") if "Volume" in out.columns else None
    for i, r in replace:
        out.iloc[i, cols] = [float(r.open), float(r.high), float(r.low), float(r.close)]
        if vol is not None:
            out.iloc[i, vol] = 0.0
    if add:
        stamps = pd.DatetimeIndex([pd.Timestamp(r.date) for r in add])
        stamps = stamps.tz_localize(idx.tz) if idx.tz is not None else stamps
        new = pd.DataFrame({"Open": [float(r.open) for r in add], "High": [float(r.high) for r in add],
                            "Low": [float(r.low) for r in add], "Close": [float(r.close) for r in add]}, index=stamps)
        if vol is not None:
            new["Volume"] = 0.0
        new.index.name = out.index.name
        out = pd.concat([out, new.reindex(columns=out.columns)]).sort_index()
    changed = sorted([r.date for _, r in replace] + [r.date for r in add])
    logger.warning(f"{asset_id}: {len(replace)} wrong bar(s) rewritten and {len(add)} missing bar(s) added from "
                   f"{Path(path or CORRECTIONS_FILE).name} ({', '.join(changed[:6])}{' ...' if len(changed) > 6 else ''}).")
    return out


def drop_island_bars(df: pd.DataFrame, asset_id: Optional[str] = None, sigmas: float = ISLAND_SIGMAS) -> pd.DataFrame:
    """Removes a bar whose whole High-Low range lies more than `sigmas` daily moves (standard deviation of the prior 250
    close-to-close log returns, at least PRINT_MIN_BARS of them) above the Highs, or below the Lows, of BOTH the bar before
    and the bar after: the price would have left and come back without a single trade in between, so the bar belongs to
    another day or another instrument. No price is made up: the day is simply absent, like a holiday. Only judged where both
    neighbours have a real range (High > Low; close-only history such as SP500 before 1962 is left alone), so a crash day
    is never an island: the day before or after trades through the same prices. The newest bar has no bar after it and is
    never dropped. On the files of 2026-11-10 this finds the 2008 EUR_USD / JPY_USD bars and nothing else in any asset."""
    if df is None or len(df) < 3 or not {"High", "Low", "Close"}.issubset(df.columns):
        return df
    h, l, c = (df[k].to_numpy(float) for k in ("High", "Low", "Close"))
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = pd.Series(np.log(c[1:] / c[:-1]))
        sd = np.r_[np.nan, np.nan, ret.rolling(250, min_periods=PRINT_MIN_BARS).std().to_numpy()[:-1]]
        above = np.log(l[1:-1] / np.maximum(h[:-2], h[2:]))
        below = np.log(np.minimum(l[:-2], l[2:]) / h[1:-1])
        ranged = (h[:-2] > l[:-2]) & (h[2:] > l[2:])
        island = np.r_[False, (np.maximum(above, below) > sigmas * sd[1:-1]) & ranged, False]
    if not island.any():
        return df
    days = pd.DatetimeIndex(df.index).strftime("%Y-%m-%d")
    for i in np.flatnonzero(island):
        logger.warning(f"{asset_id or 'price data'} {days[i]}: bar removed, its range {l[i]:.6g}-{h[i]:.6g} is outside both neighbours "
                       f"({l[i - 1]:.6g}-{h[i - 1]:.6g} before, {l[i + 1]:.6g}-{h[i + 1]:.6g} after). Add the right bar to config/price_corrections.csv.")
    return df[~island]


# ======================================================================================================
# WTOIL: CL=F contract-roll adjustment
# ======================================================================================================
MONTH_CODES = "FGHJKMNQUVXZ"
EIA_URL = "https://www.eia.gov/dnav/pet/hist_xls/{code}d.xls"
MATCH_TOL = 0.005


def cl_roll_days(days: pd.DatetimeIndex) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    """(last trading day of the expiring contract, roll day = next trading day) for every roll inside `days`. Business days
    are the series' own days; after its last day, weekdays (except Dec 25 / Jan 1) stand in for the unknown calendar."""
    days = pd.DatetimeIndex(days).normalize()
    if len(days) < 10:
        return []
    tz = days.tz
    future = pd.bdate_range(days[-1] + pd.Timedelta(days=1), days[-1] + pd.Timedelta(days=40), tz=tz)
    future = future[~((future.month == 12) & (future.day == 25)) & ~((future.month == 1) & (future.day == 1))]
    bdays = days.append(future)
    out = []
    for per in pd.period_range(days[0].tz_localize(None).to_period("M"), days[-1].tz_localize(None).to_period("M"), freq="M"):
        t25 = pd.Timestamp(per.year, per.month, 25, tz=tz)
        before = bdays[bdays < t25]
        if len(before) < 4 or before[0] > t25 - pd.Timedelta(days=20):
            continue
        ltd = before[-3] if t25 in bdays else before[-4]
        after = days[days > ltd]
        if ltd in days and len(after) and after[0] <= days[-1]:
            out.append((ltd, after[0]))
    return out


def _eia_series(cache_dir: Path, code: str) -> Optional[pd.Series]:
    path = cache_dir / f"eia_{code}d.xls"
    if not path.exists():
        try:
            r = requests.get(EIA_URL.format(code=code), timeout=30, headers=UA)
            r.raise_for_status()
            path.write_bytes(r.content)
        except Exception as e:
            logger.warning(f"EIA {code} download failed ({e}); older oil rolls fall back to estimates.")
            return None
    try:
        x = pd.read_excel(path, sheet_name=1, skiprows=2)
        x.columns = ["date", "v"]
        s = pd.Series(pd.to_numeric(x["v"], errors="coerce").values, index=pd.to_datetime(x["date"])).dropna()
        return s[~s.index.duplicated(keep="last")]
    except Exception as e:
        logger.warning(f"EIA {code} file unreadable ({e}).")
        return None


def _yahoo_closes(symbol: str, start: pd.Timestamp) -> Optional[pd.Series]:
    try:
        import yfinance as yf
        h = yf.Ticker(symbol).history(start=start.strftime("%Y-%m-%d"), interval="1d", auto_adjust=False)
        if h is None or h.empty:
            return None
        s = h["Close"].astype(float)
        s.index = pd.DatetimeIndex(s.index).tz_localize(None).normalize()
        return s
    except Exception:
        return None


def cl_roll_gaps(raw_close: pd.Series, cache_dir: Path) -> Dict[pd.Timestamp, Tuple[float, str]]:
    """{roll day: (new / old contract price on the day before, source)} for every roll in the raw (unadjusted) CL=F closes.
    Results are cached in cache_dir/wtoil_roll_gaps.json (exact gaps never change; estimates are recomputed until an exact one exists)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cpath = cache_dir / "wtoil_roll_gaps.json"
    try:
        cached = json.loads(cpath.read_text(encoding="utf-8")) if cpath.exists() else {}
    except Exception:
        cached = {}
    y = raw_close.copy()
    y.index = pd.DatetimeIndex(y.index).tz_localize(None).normalize() if pd.DatetimeIndex(y.index).tz is not None else pd.DatetimeIndex(y.index).normalize()
    rolls = cl_roll_days(y.index)
    c1 = c2 = uso = None
    out: Dict[pd.Timestamp, Tuple[float, str]] = {}
    for p, d in rolls:
        key = d.strftime("%Y-%m-%d")
        settled = d < pd.Timestamp.now().normalize() - pd.Timedelta(days=60)   # its contracts have expired: no exact source will appear
        if key in cached and (cached[key].get("source") in ("eia", "contract") or settled):
            out[d] = (float(cached[key]["gap"]), cached[key]["source"])
            continue
        gap, src = None, None
        if c1 is None:
            c1, c2 = _eia_series(cache_dir, "RCLC1"), _eia_series(cache_dir, "RCLC2")
            c1 = c1 if c1 is not None else pd.Series(dtype=float)
            c2 = c2 if c2 is not None else pd.Series(dtype=float)
        if p in c1.index and p in c2.index and abs(y[p] / c1[p] - 1) < MATCH_TOL:
            gap, src = float(c2[p] / c1[p]), "eia"
        if gap is None:
            m = (d.month + 1) % 12 + 1                       # roll in month M -> the new front contract is month M + 2
            yr = d.year + (1 if d.month >= 11 else 0)
            new = _yahoo_closes(f"CL{MONTH_CODES[m - 1]}{yr % 100:02d}.NYM", p - pd.Timedelta(days=7))
            if new is not None and p in new.index and d in new.index and abs(new[d] / y[d] - 1) < MATCH_TOL:
                gap, src = float(new[p] / y[p]), "contract"
        if gap is None:
            if uso is None:
                uso = _yahoo_closes("USO", y.index[0])
                uso = uso if uso is not None else pd.Series(dtype=float)
            if p in uso.index and d in uso.index:
                gap, src = float((y[d] / y[p]) / (uso[d] / uso[p])), "uso_estimate"
            else:
                gap, src = 1.0, "none"
        out[d] = (gap, src)
        cached[key] = {"gap": gap, "source": src, "prev_day": p.strftime("%Y-%m-%d")}
    try:
        cpath.write_text(json.dumps(cached, indent=1, sort_keys=True), encoding="utf-8")
    except Exception as e:
        logger.debug(f"Could not cache oil roll gaps: {e}")
    return out


def roll_adjust(df: pd.DataFrame, gaps: Dict[pd.Timestamp, Tuple[float, str]]) -> pd.DataFrame:
    """Multiply Open/High/Low/Close of every bar before each roll day by that roll's gap (ratio back-adjustment)."""
    if df is None or df.empty or not gaps:
        return df
    out = df.copy()
    days = pd.DatetimeIndex(out.index)
    days = days.tz_localize(None).normalize() if days.tz is not None else days.normalize()
    factor = np.ones(len(out))
    for d, (g, _) in gaps.items():
        if np.isfinite(g) and g > 0:
            factor[np.asarray(days < d)] *= g
    for col in ("Open", "High", "Low", "Close"):
        out[col] = out[col].to_numpy(dtype=float) * factor
    return out


# ======================================================================================================
# BTC: Binance prices + four-exchange volume (port of matlab_engine/get_historical_data.m)
# ======================================================================================================
BTC_START = pd.Timestamp("2017-08-17", tz="UTC")
DAY_MS = 86_400_000
EXCHANGE_FILES = {"binance": "BTC_Binance_1d.csv", "bitfinex": "BTC_Bitfinex_1d.csv", "coinbase": "BTC_Coinbase_1d.csv", "kraken": "BTC_Kraken_1d.csv"}
OHLCV = ["Open", "High", "Low", "Close", "Volume"]


def _frame(rows, cols=OHLCV) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=cols, index=pd.DatetimeIndex([], tz="UTC"))
    t, vals = zip(*rows)
    idx = pd.to_datetime(list(t), unit="ms", utc=True).normalize()
    df = pd.DataFrame(list(vals), columns=cols, index=idx).astype(float)
    return df[~df.index.duplicated(keep="last")].sort_index()


def _binance(session: requests.Session, start_ms: int) -> pd.DataFrame:
    rows = []
    while True:
        r = session.get("https://api.binance.com/api/v3/klines",
                        params={"symbol": "BTCUSDT", "interval": "1d", "startTime": start_ms, "limit": 1000}, timeout=20)
        r.raise_for_status()
        batch = r.json()
        rows += [(int(k[0]), [float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5])]) for k in batch]
        if len(batch) < 1000:
            break
        start_ms = int(batch[-1][0]) + DAY_MS
        time.sleep(0.1)
    return _frame(rows)


def _bitfinex(session: requests.Session, start_ms: int) -> pd.DataFrame:
    rows = []
    while True:
        r = session.get("https://api-pub.bitfinex.com/v2/candles/trade:1D:tBTCUSD/hist",
                        params={"limit": 1000, "start": start_ms, "sort": 1}, timeout=20)
        r.raise_for_status()
        batch = r.json()
        rows += [(int(b[0]), [float(b[1]), float(b[3]), float(b[4]), float(b[2]), float(b[5])]) for b in batch]   # MTS, O, C, H, L, V
        if len(batch) < 1000:
            break
        start_ms = int(batch[-1][0]) + DAY_MS
        time.sleep(0.2)
    return _frame(rows)


def _coinbase(session: requests.Session, start: pd.Timestamp) -> pd.DataFrame:
    rows, now = [], pd.Timestamp.now(tz="UTC")
    while start < now:
        end = min(start + pd.Timedelta(days=250), now)
        r = session.get("https://api.exchange.coinbase.com/products/BTC-USD/candles",
                        params={"granularity": 86400, "start": start.strftime("%Y-%m-%dT%H:%M:%SZ"), "end": end.strftime("%Y-%m-%dT%H:%M:%SZ")},
                        timeout=20)
        r.raise_for_status()
        rows += [(int(b[0]) * 1000, [float(b[3]), float(b[2]), float(b[1]), float(b[4]), float(b[5])]) for b in r.json()]  # t, L, H, O, C, V
        start = end
        time.sleep(0.2)
    return _frame(rows)


def _kraken(session: requests.Session) -> pd.DataFrame:
    r = session.get("https://api.kraken.com/0/public/OHLC", params={"pair": "XXBTZUSD", "interval": 1440}, timeout=20)
    r.raise_for_status()
    raw = r.json()["result"]["XXBTZUSD"]
    return _frame([(int(k[0]) * 1000, [float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[6])]) for k in raw])


def _read_exchange_file(path: Path) -> pd.DataFrame:
    """The per-exchange files keep MATLAB's layout (OpenTime as dd-MMM-yyyy) so get_historical_data.m can still read them."""
    if not path.exists():
        return _frame([])
    df = pd.read_csv(path)
    t = df.columns[0]
    idx = pd.DatetimeIndex(pd.to_datetime(df[t].astype(str), format="%d-%b-%Y", errors="coerce", utc=True))
    if idx.isna().all():
        idx = pd.DatetimeIndex(pd.to_datetime(df[t].astype(str), errors="coerce", utc=True))
    out = df[OHLCV].astype(float).set_axis(idx.normalize())
    out = out[out.index.notna()]
    return out[~out.index.duplicated(keep="last")].sort_index()


def _write_exchange_file(df: pd.DataFrame, path: Path) -> None:
    out = df[OHLCV].copy()
    out.insert(0, "OpenTime", pd.DatetimeIndex(out.index).strftime("%d-%b-%Y"))
    tmp = path.with_suffix(".tmp")
    out.to_csv(tmp, index=False)
    tmp.replace(path)


def _update_exchange(name: str, data_dir: Path, session: requests.Session, full: bool) -> pd.DataFrame:
    path = data_dir / EXCHANGE_FILES[name]
    saved = _read_exchange_file(path)
    start = BTC_START if (full or saved.empty) and name != "kraken" else (saved.index[-1] - pd.Timedelta(days=2) if not saved.empty else BTC_START)
    try:
        if name == "binance":
            new = _binance(session, int(start.timestamp() * 1000))
        elif name == "bitfinex":
            new = _bitfinex(session, int(start.timestamp() * 1000))
        elif name == "coinbase":
            new = _coinbase(session, start)
        else:
            new = _kraken(session)
    except Exception as e:
        logger.warning(f"BTC {name} update failed ({e}); using its saved file ({len(saved)} rows).")
        return saved
    if new.empty:
        merged = saved
    elif saved.empty:
        merged = new
    else:
        merged = pd.concat([saved[saved.index < new.index.min()], new])
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    if not merged.empty:
        _write_exchange_file(merged, path)
    return merged


def btc_consolidated(data_dir: Path, full: bool = False, session: Optional[requests.Session] = None) -> Optional[pd.DataFrame]:
    """Binance BTCUSDT OHLC + Volume summed over Binance, Bitfinex, Coinbase and Kraken (0 where an exchange has no candle),
    from 2017-08-17. Each exchange file is updated incrementally (the whole history when `full`; Kraken only serves its last
    720 days, so its file keeps what it has accumulated). None if Binance is unavailable and nothing is saved."""
    session = session or requests.Session()
    session.headers.update(UA)
    parts = {name: _update_exchange(name, data_dir, session, full) for name in EXCHANGE_FILES}
    bn = parts["binance"]
    if bn.empty:
        return None
    vol = bn["Volume"].copy()
    for name in ("bitfinex", "coinbase", "kraken"):
        if not parts[name].empty:
            vol = vol + parts[name]["Volume"].reindex(bn.index).fillna(0.0)
    out = bn[["Open", "High", "Low", "Close"]].copy()
    out["Volume"] = vol
    out.index.name = "Date"
    return out
