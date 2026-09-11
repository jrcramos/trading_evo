"""
Data Ingestion & Sanitization Engine
Handles multi-asset historical data fetching (Yahoo Finance, Binance, CSV),
disk caching, validation, calendar alignment, and zero-volume handling.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).resolve().parent.parent / "data_cache"
CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
MATLAB_DATA_DIR = Path(__file__).resolve().parent.parent / "matlab_engine" / "data"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
MATLAB_DATA_DIR.mkdir(parents=True, exist_ok=True)


def load_assets_registry() -> List[Dict[str, Any]]:
    """Loads configured assets from config/assets.json."""
    path = CONFIG_DIR / "assets.json"
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("assets", [])


def save_assets_registry(assets: List[Dict[str, Any]]) -> None:
    """Saves configured assets to config/assets.json."""
    path = CONFIG_DIR / "assets.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"assets": assets}, f, indent=2)


def get_asset_by_id(asset_id: str) -> Optional[Dict[str, Any]]:
    """Look up asset metadata by its ID (e.g., BTC, MSTR, SP500)."""
    assets = load_assets_registry()
    asset_id_clean = asset_id.strip().upper()
    for a in assets:
        if a["id"].upper() == asset_id_clean or a["symbol"].upper() == asset_id_clean:
            return a
    return None


class DataEngine:
    """Multi-asset data engine with intelligent caching and sanitization."""

    def __init__(self, cache_dir: Optional[Path] = None):
        self.cache_dir = cache_dir or CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._ticker_board_cache: Dict[str, Any] = {"timestamp": 0.0, "data": []}

    def get_cache_path(self, asset_id: str) -> Path:
        return self.cache_dir / f"{asset_id.upper()}_1d.csv"

    def fetch_data(
        self,
        symbol: str,
        asset_id: Optional[str] = None,
        period: str = "max",
        force_refresh: bool = False,
        fallback_symbol: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Fetches daily OHLCV data. Uses cached CSV if less than 12h old unless force_refresh is True.
        Synchronizes clean data with matlab_engine/data for native MATLAB execution.
        """
        resolved_id = (asset_id or symbol.replace("^", "").replace("=", "").replace("-", "_")).upper()
        cache_file = self.get_cache_path(resolved_id)
        matlab_file = MATLAB_DATA_DIR / f"{resolved_id}_1d.csv"

        # Check cache freshness
        target_cache = cache_file if cache_file.exists() else (matlab_file if matlab_file.exists() else None)
        if not force_refresh and target_cache and target_cache.exists():
            mod_time = datetime.fromtimestamp(target_cache.stat().st_mtime, tz=timezone.utc)
            if datetime.now(timezone.utc) - mod_time < timedelta(hours=8):
                try:
                    df = pd.read_csv(target_cache, index_col=0, parse_dates=True)
                    if not df.empty and len(df) > 100:
                        return self._sanitize_dataframe(df)
                except Exception as e:
                    logger.warning(f"Failed to read cache for {resolved_id}: {e}")

        # Fetch from Yahoo Finance
        df = self._fetch_yfinance(symbol)

        # Try fallback if primary failed or too small
        if (df is None or len(df) < 100) and fallback_symbol:
            logger.info(f"Primary symbol {symbol} yielded insufficient data. Trying fallback {fallback_symbol}...")
            df = self._fetch_yfinance(fallback_symbol)

        if df is None or df.empty or len(df) < 50:
            # Fallback to cache if exists, even if stale
            for c_path in [cache_file, matlab_file]:
                if c_path.exists():
                    logger.warning(f"Fetch failed; using existing cached data from {c_path.name} for {resolved_id}.")
                    return self._sanitize_dataframe(pd.read_csv(c_path, index_col=0, parse_dates=True))
            raise ValueError(f"Could not retrieve sufficient OHLCV data for {symbol} (at least 50 bars required).")

        df = self._sanitize_dataframe(df)

        # Save to both data_cache and matlab_engine/data for native MATLAB consumption
        try:
            df.to_csv(cache_file)
            df.to_csv(matlab_file)
            if resolved_id == "BTC":
                df.to_csv(MATLAB_DATA_DIR / "BTCUSDT_1d.csv")
        except Exception as e:
            logger.warning(f"Failed to write cache / sync MATLAB data for {resolved_id}: {e}")

        return df

    def _fetch_yfinance(self, symbol: str) -> Optional[pd.DataFrame]:
        try:
            ticker = yf.Ticker(symbol)
            # Fetch maximum available history with daily interval
            df = ticker.history(period="max", interval="1d", auto_adjust=False)
            if df.empty:
                # Try download approach
                df = yf.download(symbol, period="max", interval="1d", progress=False, auto_adjust=False)
            if df.empty:
                return None

            # Handle multi-index columns if returned
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [c[0] for c in df.columns]

            return df
        except Exception as e:
            logger.error(f"Error fetching {symbol} via yfinance: {e}")
            return None

    def _sanitize_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Sanitizes columns, removes duplicates, handles zero volumes, and forward fills."""
        # Standardize column names
        rename_map = {}
        for col in df.columns:
            clean_col = str(col).strip().capitalize()
            if clean_col in ["Open", "High", "Low", "Close", "Adj close", "Volume"]:
                rename_map[col] = "Close" if clean_col == "Adj close" and "Close" not in df.columns else clean_col

        df = df.rename(columns=rename_map)
        req_cols = ["Open", "High", "Low", "Close"]
        for c in req_cols:
            if c not in df.columns:
                if "Close" in df.columns:
                    df[c] = df["Close"]
                else:
                    raise ValueError(f"Missing required price column: {c}")

        if "Volume" not in df.columns:
            df["Volume"] = 1.0

        # Select only standard OHLCV
        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()

        # Clean index
        df.index = pd.to_datetime(df.index, utc=True)
        df = df[~df.index.duplicated(keep="last")]
        df = df.sort_index()

        # Remove zero or negative close prices
        df = df[df["Close"] > 1e-6]

        # Forward-fill and backward-fill missing data
        df = df.ffill().bfill()

        # Handle zero or flat volume (common in Forex like JPY=X or indices)
        vol = df["Volume"].values.astype(float)
        if np.all(vol <= 1e-4) or np.isnan(vol).all():
            # Generate pseudo-volume from price range for indicator stability
            pseudo_vol = np.abs(df["High"].values - df["Low"].values) / (df["Close"].values + 1e-8) * 1e6
            pseudo_vol = np.maximum(pseudo_vol, 1.0)
            df["Volume"] = pseudo_vol
        else:
            # Replace non-positive volume with median
            med_vol = np.nanmedian(vol[vol > 0]) if np.any(vol > 0) else 1000.0
            df["Volume"] = np.where(df["Volume"] > 0, df["Volume"], med_vol)

        return df

    def get_asset_data(self, asset_id: str, force_refresh: bool = False) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """High-level convenience method to fetch asset data using registry config."""
        asset_info = get_asset_by_id(asset_id)
        if not asset_info:
            # Fallback if raw symbol provided
            asset_info = {
                "id": asset_id.upper(),
                "name": asset_id.upper(),
                "symbol": asset_id,
                "category": "Custom",
                "fallback_symbol": None,
                "tick_decimals": 2,
            }

        df = self.fetch_data(
            symbol=asset_info["symbol"],
            asset_id=asset_info["id"],
            force_refresh=force_refresh,
            fallback_symbol=asset_info.get("fallback_symbol"),
        )
        return df, asset_info

    def get_market_summary(self, asset_id: str, df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """Computes summary metrics for UI display."""
        if df is None:
            df, _ = self.get_asset_data(asset_id)

        if df.empty or len(df) < 2:
            return {
                "current_price": 0.0,
                "change_24h_pct": 0.0,
                "high_24h": 0.0,
                "low_24h": 0.0,
                "volume_24h": 0.0,
                "bars_count": 0,
                "latest_date": "N/A",
            }

        last_row = df.iloc[-1]
        prev_row = df.iloc[-2]
        curr_price = float(last_row["Close"])
        prev_price = float(prev_row["Close"])
        chg_pct = (curr_price - prev_price) / prev_price * 100.0

        return {
            "current_price": curr_price,
            "change_24h_pct": round(chg_pct, 2),
            "high_24h": float(last_row["High"]),
            "low_24h": float(last_row["Low"]),
            "volume_24h": float(last_row["Volume"]),
            "bars_count": len(df),
            "latest_date": df.index[-1].strftime("%Y-%m-%d"),
        }

    def get_timeframe_history(self, asset_id: str, timeframe: str = "30d") -> Dict[str, Any]:
        """
        Retrieves historical price action across key horizons:
        1d (15m intraday), 7d (1h bars), 30d (daily), 1y (daily), all (full daily).
        """
        tf = timeframe.lower().strip()
        asset_info = get_asset_by_id(asset_id)
        symbol = asset_info["symbol"] if asset_info else asset_id

        df = None
        dates: List[str] = []

        try:
            ticker = yf.Ticker(symbol)
            if tf in ("1d", "24h"):
                raw_df = ticker.history(period="1d", interval="15m", auto_adjust=False)
                if raw_df is None or raw_df.empty or len(raw_df) < 4:
                    raw_df = ticker.history(period="2d", interval="15m", auto_adjust=False)
                    if raw_df is not None and not raw_df.empty:
                        raw_df = raw_df.tail(32)
                if raw_df is not None and not raw_df.empty:
                    df = self._sanitize_dataframe(raw_df)
                    dates = [d.strftime("%H:%M") for d in df.index]

            elif tf == "7d":
                raw_df = ticker.history(period="7d", interval="1h", auto_adjust=False)
                if raw_df is not None and not raw_df.empty:
                    df = self._sanitize_dataframe(raw_df)
                    dates = [d.strftime("%b %d %H:%M") for d in df.index]

            elif tf in ("30d", "1m", "1mo"):
                daily_df, _ = self.get_asset_data(asset_id)
                df = daily_df.tail(30)
                dates = [d.strftime("%Y-%m-%d") for d in df.index]

            elif tf in ("1y", "12m"):
                daily_df, _ = self.get_asset_data(asset_id)
                df = daily_df.tail(365)
                dates = [d.strftime("%Y-%m-%d") for d in df.index]

            elif tf == "all":
                df, _ = self.get_asset_data(asset_id)
                dates = [d.strftime("%Y-%m-%d") for d in df.index]
        except Exception as e:
            logger.warning(f"Error fetching timeframe {tf} for {asset_id}: {e}")

        # Fallback to daily data slice if intraday fetch returned None
        if df is None or df.empty:
            daily_df, _ = self.get_asset_data(asset_id)
            if tf in ("1d", "24h"):
                df = daily_df.tail(2)
            elif tf == "7d":
                df = daily_df.tail(7)
            elif tf in ("30d", "1m", "1mo"):
                df = daily_df.tail(30)
            elif tf in ("1y", "12m"):
                df = daily_df.tail(365)
            else:
                df = daily_df
            dates = [d.strftime("%Y-%m-%d") for d in df.index]

        if df.empty:
            return {
                "asset_id": asset_id,
                "timeframe": tf,
                "current_price": 0.0,
                "change_pct": 0.0,
                "high": 0.0,
                "low": 0.0,
                "volume_total": 0.0,
                "dates": [],
                "open": [],
                "highs": [],
                "lows": [],
                "close": [],
                "volume": [],
            }

        curr_p = float(df["Close"].iloc[-1])
        start_p = float(df["Close"].iloc[0])
        chg_pct = round(((curr_p - start_p) / start_p) * 100.0, 2) if start_p > 0 else 0.0

        return {
            "asset_id": asset_id,
            "timeframe": tf,
            "current_price": round(curr_p, 4),
            "change_pct": chg_pct,
            "high": round(float(df["High"].max()), 4),
            "low": round(float(df["Low"].min()), 4),
            "volume_total": round(float(df["Volume"].sum()), 2),
            "bars_count": len(df),
            "dates": dates,
            "open": [round(float(x), 4) for x in df["Open"]],
            "highs": [round(float(x), 4) for x in df["High"]],
            "lows": [round(float(x), 4) for x in df["Low"]],
            "close": [round(float(x), 4) for x in df["Close"]],
            "volume": [round(float(x), 2) for x in df["Volume"]],
        }

    def get_live_ticker_board(self) -> List[Dict[str, Any]]:
        """
        Fast multi-asset live price board with real-time quotes, 24h change %,
        24h range (High/Low), and last tick timestamp. Cached for 5s for fast polling.
        """
        import time
        now_ts = time.time()
        if now_ts - self._ticker_board_cache.get("timestamp", 0) < 5.0 and self._ticker_board_cache.get("data"):
            return self._ticker_board_cache["data"]

        assets = load_assets_registry()
        board: List[Dict[str, Any]] = []
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

        for a in assets:
            asset_id = a["id"]
            try:
                summary = self.get_market_summary(asset_id)
                board.append({
                    "id": asset_id,
                    "name": a.get("name", asset_id),
                    "symbol": a.get("symbol", asset_id),
                    "category": a.get("category", "Custom"),
                    "price": summary.get("current_price", 0.0),
                    "change_24h_pct": summary.get("change_24h_pct", 0.0),
                    "high_24h": summary.get("high_24h", 0.0),
                    "low_24h": summary.get("low_24h", 0.0),
                    "volume_24h": summary.get("volume_24h", 0.0),
                    "updated_at": now_utc,
                })
            except Exception as e:
                logger.warning(f"Failed to get ticker board item for {asset_id}: {e}")

        self._ticker_board_cache = {"timestamp": now_ts, "data": board}
        return board

    def sync_macro_indicators(self, force_refresh: bool = False) -> pd.DataFrame:
        """
        Synchronizes 10+ years of daily macro indicator series:
        - ^TNX: 10-Year US Treasury Yield
        - ^FVX: 5-Year US Treasury Yield
        - DX-Y.NYB: US Dollar Index (DXY)
        - TIP: iShares TIPS Bond ETF (Inflation / Real Yields)
        - CL=F: WTI Crude Oil (Energy / Headline Inflation)
        - SPY: S&P 500 ETF (Macro Equity Beta)

        Saves clean dataset to matlab_engine/data/macro_indicators_1d.csv
        and data_cache/macro_indicators_1d.csv for native MATLAB consumption.
        """
        matlab_macro_path = MATLAB_DATA_DIR / "macro_indicators_1d.csv"
        cache_macro_path = self.cache_dir / "macro_indicators_1d.csv"

        if not force_refresh and matlab_macro_path.exists():
            mod_time = datetime.fromtimestamp(matlab_macro_path.stat().st_mtime, tz=timezone.utc)
            if datetime.now(timezone.utc) - mod_time < timedelta(hours=12):
                try:
                    df = pd.read_csv(matlab_macro_path, index_col=0, parse_dates=True)
                    if not df.empty and len(df) > 500:
                        return df
                except Exception as e:
                    logger.warning(f"Failed to read cached macro data: {e}")

        logger.info("Fetching fresh 10Y macro indicators (^TNX, ^FVX, DXY, TIP, CL=F, SPY)...")
        tickers = {
            "TNX_10Y": "^TNX",
            "FVX_5Y": "^FVX",
            "DXY": "DX-Y.NYB",
            "TIPS": "TIP",
            "OIL_WTI": "CL=F",
            "SPY": "SPY",
        }
        dfs = {}
        for name, sym in tickers.items():
            try:
                raw = yf.download(sym, period="15y", progress=False)
                if isinstance(raw.columns, pd.MultiIndex):
                    raw.columns = raw.columns.get_level_values(0)
                if "Close" in raw.columns:
                    s = raw["Close"].dropna()
                    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
                    dfs[name] = s
            except Exception as e:
                logger.warning(f"Failed fetching macro ticker {sym}: {e}")

        if not dfs:
            if matlab_macro_path.exists():
                return pd.read_csv(matlab_macro_path, index_col=0, parse_dates=True)
            return pd.DataFrame()

        macro_df = pd.DataFrame(dfs).ffill().bfill()
        macro_df.index.name = "Date"
        macro_df.to_csv(matlab_macro_path)
        macro_df.to_csv(cache_macro_path)
        logger.info(f"Synchronized {len(macro_df)} macro daily bars to {matlab_macro_path}")
        return macro_df

