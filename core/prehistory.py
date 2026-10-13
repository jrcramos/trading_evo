"""
Older daily history from other exchanges, prepended to an asset's price file (2026-10-13, user decision: train on all data available).

BTC: Bitstamp BTC/USD from 2011-08-18 until the Binance series starts (2017-08-17). ETH: Bitfinex ETH/USD from 2016-03-09 until the
Yahoo series starts (2017-11-09). Prices are used as they are (on the first 120 overlapping days the closes agree within about 1-2%);
volume is rescaled by the median volume ratio on those days so the series has one level (Binance's consolidated BTC volume is ~4.7x
Bitstamp's; Yahoo's ETH volume is in dollars, ~12,800x Bitfinex's ETH count).

The processed rows live in data_cache/<ASSET>_prehistory_1d.csv. core/data_engine.py prepends them every time it writes the asset's
price files, so a full re-download of the newer source never drops them; only rows older than the newer series' first bar are added.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data_cache"
SOURCES = {"BTC": "Bitstamp BTC/USD daily (api/v2/ohlc)", "ETH": "Bitfinex tETHUSD daily (v2 candles)"}


def path_for(asset: str, cache_dir: Optional[Path] = None) -> Path:
    return Path(cache_dir or CACHE_DIR) / f"{asset.upper()}_prehistory_1d.csv"


def _utc_index(df: pd.DataFrame) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(pd.to_datetime(df.index, utc=True))
    return idx.normalize()


def build(asset: str, raw: pd.DataFrame, newer: pd.DataFrame, overlap_days: int = 120, cache_dir: Optional[Path] = None) -> Path:
    """raw: the other exchange's OHLCV with a 'Date' column (UTC days); newer: the asset's current price frame (index = dates)."""
    raw = raw.copy()
    raw.index = pd.DatetimeIndex(pd.to_datetime(raw.pop("Date"), utc=True)).normalize()
    raw = raw[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    raw = raw[~raw.index.duplicated(keep="last")].sort_index()
    new = newer.copy()
    new.index = _utc_index(new)
    first = new.index.min()
    ov = raw.index.intersection(new.index[new.index < first + pd.Timedelta(days=overlap_days)])
    scale = float(np.nanmedian(new.loc[ov, "Volume"].to_numpy() / raw.loc[ov, "Volume"].replace(0, np.nan).to_numpy())) if len(ov) else 1.0
    pre = raw[raw.index < first].copy()
    pre["Volume"] = pre["Volume"] * scale
    pre = pre[(pre[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
    out = pre.copy()
    out.index = pd.Index(out.index.strftime("%Y-%m-%d 00:00:00+00:00"), name="Date")
    p = path_for(asset, cache_dir)
    out.to_csv(p, index_label="Date")
    return p


def prepend(df: pd.DataFrame, asset: str, cache_dir: Optional[Path] = None) -> pd.DataFrame:
    """df with the stored older rows added in front (only those before df's first bar). Unchanged when there is no file."""
    p = path_for(asset, cache_dir)
    if df is None or df.empty or not p.exists():
        return df
    try:
        pre = pd.read_csv(p, index_col=0, parse_dates=True)
        idx = pd.DatetimeIndex(df.index)
        pidx = pd.DatetimeIndex(pre.index)
        if idx.tz is not None and pidx.tz is None:
            pidx = pidx.tz_localize("UTC")
        elif idx.tz is None and pidx.tz is not None:
            pidx = pidx.tz_convert("UTC").tz_localize(None)
        pre.index = pidx
        pre = pre[pre.index < idx.min()]
        if pre.empty:
            return df
        cols = [c for c in df.columns if c in pre.columns]
        return pd.concat([pre[cols], df[cols]]).sort_index()
    except Exception:
        return df
