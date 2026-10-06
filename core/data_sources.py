"""
Source-specific repairs and downloads for the daily price files (2026-10-05).

* JPY_USD (Yahoo JPY=X): since 2010-08-04 Yahoo's daily FX "Close" is a snapshot taken at the START of the bar (London
  midnight), i.e. the previous day's close: |Close - Open| is ~0 on every bar and the returns line up with the Fed's daily
  rate one day late (correlation 0.81 shifted vs 0.19 as labelled). `fx_snapshot_fix` sets each bar's close to the next
  bar's open (the rate at the end of that day); the newest bar keeps its live close.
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
"""

from __future__ import annotations

import io
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"}


# ======================================================================================================
# JPY_USD: Yahoo FX closes are start-of-day snapshots since 2010-08-04
# ======================================================================================================
FX_SNAPSHOT_SINCE = pd.Timestamp("2010-08-04", tz="UTC")


SNAPSHOT_RATIO = 0.1     # median |Close - Open| / (High - Low) below this = snapshot bars (0.00-0.03 since 2010, ~0.45 for real closes)


def fx_snapshot_fix(df: pd.DataFrame, since: pd.Timestamp = FX_SNAPSHOT_SINCE) -> pd.DataFrame:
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
        logger.warning("JPY_USD: Yahoo's recent daily bars no longer look like start-of-day snapshots; leaving them unshifted.")
    nxt_open = out["Open"].shift(-1)
    fix = np.asarray(idx >= since) & snapshot & nxt_open.notna().to_numpy()
    out.loc[fix, "Close"] = nxt_open[fix]
    out["High"] = np.maximum(out["High"].to_numpy(), np.maximum(out["Open"].to_numpy(), out["Close"].to_numpy()))
    out["Low"] = np.minimum(out["Low"].to_numpy(), np.minimum(out["Open"].to_numpy(), out["Close"].to_numpy()))
    return out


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
