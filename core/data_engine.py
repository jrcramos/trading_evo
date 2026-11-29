"""
Data Ingestion & Sanitization Engine
Handles multi-asset historical data fetching (Yahoo Finance, Binance, CSV),
disk caching, validation, calendar alignment, and zero-volume handling.
"""

from __future__ import annotations

import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import re
import shutil
import threading

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from core import data_sources, prehistory, price_settled

# Silence noisy scraping logs from yfinance (delisted warnings, 404s, curl internal messages)
logging.getLogger("yfinance").setLevel(logging.CRITICAL)

logger = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).resolve().parent.parent / "data_cache"
CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
MATLAB_DATA_DIR = Path(__file__).resolve().parent.parent / "matlab_engine" / "data"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
MATLAB_DATA_DIR.mkdir(parents=True, exist_ok=True)

# Binary copies of the make_inputs studio indicator files (matlab_engine/data/<ASSET>_studio_indicators.json, ~100 MB
# of JSON, ~15 s to parse): <ASSET>.npy (indicators x dates, float64, NaN = missing) + <ASSET>.json (dates, indicator
# names, and the source file's size + mtime). Rebuilt on the first Studio open after the source changes.
STUDIO_IND_CACHE_DIR = CACHE_DIR / "studio_indicators"
_studio_ind_locks: Dict[str, threading.Lock] = {}
_studio_ind_guard = threading.Lock()


def _parse_json_file(path: Path) -> Any:
    try:
        import orjson  # several times faster on these files
        return orjson.loads(path.read_bytes())
    except ImportError:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)


def _studio_ind_paths(json_path: Path) -> Tuple[str, Path, Path]:
    name = Path(json_path).name.replace("_studio_indicators.json", "")
    return name, STUDIO_IND_CACHE_DIR / f"{name}.npy", STUDIO_IND_CACHE_DIR / f"{name}.json"


def studio_indicator_cache_fresh(json_path: Path) -> bool:
    """True when the binary copy of this studio indicator file matches the file (reads only the small meta file)."""
    try:
        st = Path(json_path).stat()
        _, npy_path, meta_path = _studio_ind_paths(json_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return npy_path.exists() and meta.get("source") == {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
    except Exception:
        return False


def load_studio_indicator_matrix(json_path: Path) -> Optional[Tuple[List[str], List[str], np.ndarray]]:
    """(dates, indicator names, matrix[indicator, date]) of a make_inputs studio indicator file, or None."""
    json_path = Path(json_path)
    try:
        st = json_path.stat()
    except OSError:
        return None
    stamp = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
    name, npy_path, meta_path = _studio_ind_paths(json_path)

    def _read_cache():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("source") != stamp:
                return None
            mat = np.load(npy_path, allow_pickle=False)
            if mat.shape != (len(meta["keys"]), len(meta["dates"])):
                return None
            return meta["dates"], meta["keys"], mat
        except Exception:
            return None

    hit = _read_cache()
    if hit is not None:
        return hit
    with _studio_ind_guard:
        lock = _studio_ind_locks.setdefault(name, threading.Lock())
    with lock:
        hit = _read_cache()  # another request may have just built it
        if hit is not None:
            return hit
        try:
            data = _parse_json_file(json_path)
        except Exception as e:
            logger.warning(f"Failed reading {json_path}: {e}")
            return None
        raw = data.get("indicators") if isinstance(data, dict) else None
        if not isinstance(raw, dict):
            return None
        dates = [str(d) for d in data.get("dates", [])]
        keys = [k for k, v in raw.items() if isinstance(v, list)]
        mat = np.full((len(keys), len(dates)), np.nan)
        for r, k in enumerate(keys):
            arr = raw[k][: len(dates)]
            if arr:
                mat[r, : len(arr)] = np.array([np.nan if v is None else v for v in arr], dtype=float)
        try:
            STUDIO_IND_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            tmp_npy = npy_path.with_name(f"{name}.{os.getpid()}.{threading.get_ident()}.tmp.npy")
            np.save(tmp_npy, mat, allow_pickle=False)
            os.replace(tmp_npy, npy_path)
            tmp_meta = meta_path.with_name(f"{name}.{os.getpid()}.{threading.get_ident()}.tmp.json")
            tmp_meta.write_text(json.dumps({"source": stamp, "dates": dates, "keys": keys}), encoding="utf-8")
            os.replace(tmp_meta, meta_path)
        except Exception as e:
            logger.warning(f"Could not write the studio indicator cache for {name}: {e}")
        return dates, keys, mat


# Regex for validating asset IDs to prevent path traversal
_VALID_ASSET_ID_RE = re.compile(r'^[A-Za-z0-9_=^\-\.]{1,30}$')

# Per-file write locks to prevent CSV corruption from concurrent threads
_csv_write_locks: Dict[str, threading.Lock] = {}
_csv_locks_guard = threading.Lock()


def _get_csv_lock(path: str) -> threading.Lock:
    """Returns a per-file threading lock for safe concurrent CSV writes."""
    with _csv_locks_guard:
        if path not in _csv_write_locks:
            _csv_write_locks[path] = threading.Lock()
        return _csv_write_locks[path]


def validate_asset_id(asset_id: str) -> str:
    """Validates and sanitizes an asset ID to prevent path traversal or injection."""
    clean = asset_id.strip().upper()
    if not _VALID_ASSET_ID_RE.match(clean):
        raise ValueError(f"Invalid asset ID: '{asset_id}'. Must be 1-30 alphanumeric/underscore characters.")
    return clean


def is_24x7_asset(asset_id: str) -> bool:
    """True for assets that trade every calendar day (crypto). Everything else has weekend closures."""
    clean = (asset_id or "").strip().upper()
    try:
        info = get_asset_by_id(clean) or {}
    except Exception:
        info = {}
    return "crypto" in str(info.get("category", "")).lower() or clean in ("BTC", "ETH", "SOL", "BTCUSDT")


def data_is_current(df: pd.DataFrame, asset_id: str, now: Optional[datetime] = None) -> Tuple[bool, str]:
    """
    Whether a daily OHLCV frame is recent and continuous enough to trade on.
    Judged from the BARS, never from the file's modification time (every cache read rewrites the file,
    which once kept a history that stopped in 2018 looking "fresh" forever).
      * last bar no older than 3 days (24/7 assets) or 5 days (exchange-traded, covers weekends/holidays)
      * no gap longer than 20 calendar days within the last 3 years
    """
    if df is None or df.empty:
        return False, "no data"
    idx = pd.to_datetime(df.index, utc=True, errors="coerce")
    idx = idx[~idx.isna()].sort_values()
    if len(idx) < 2:
        return False, "too few bars"
    now = now or datetime.now(timezone.utc)
    max_age = 3 if is_24x7_asset(asset_id) else 5
    age = (now - idx[-1].to_pydatetime()).days
    if age > max_age:
        return False, f"last bar {idx[-1].date()} is {age} days old (limit {max_age})"
    # Every gap that ENDS inside the last 3 years (including the jump INTO the window from older data).
    gaps = pd.Series(idx[1:] - idx[:-1], index=idx[1:])
    gaps = gaps[gaps.index >= idx[-1] - pd.Timedelta(days=3 * 365)]
    if not gaps.empty and gaps.max() > pd.Timedelta(days=20):
        return False, f"{gaps.max().days}-day gap in price history ending {gaps.idxmax().date()}"
    return True, "ok"


def is_binance_btc(df: pd.DataFrame) -> bool:
    """True when a BTC frame is the Binance series of core/data_sources.py (starts 2017-08-17, volume counted in BTC)
    rather than an older Yahoo BTC-USD download (starts 2014, volume in dollars)."""
    try:
        idx = pd.to_datetime(df.index, utc=True)
        idx = idx[idx >= data_sources.BTC_START]          # older Bitstamp rows (core/prehistory.py) may precede the Binance series
        return len(idx) > 0 and idx.min().normalize() == data_sources.BTC_START and float(np.nanmedian(df["Volume"].tail(365))) < 1e7
    except Exception:
        return False


def label_bars_by_trading_day(df: pd.DataFrame, asset_id: str) -> pd.DataFrame:
    """
    Re-label bars stamped late in the UTC day with the trading day they belong to. Yahoo stamps daily FX bars at London
    midnight, which is 23:00 UTC of the PREVIOUS day during summer time, so a Monday bar arrives labelled Sunday 23:00 and
    the weekend filter below used to throw it away: JPY_USD lost every Monday from April to October (about 12% of its
    bars), and the rest of its bars were dated one day early. Stamps at 12:00 UTC or later move to the next day; stamps
    earlier in the day (equities, indices, winter-time FX) are left exactly as they are. The Tokyo midnight of the Nikkei
    (^N225) is 15:00 UTC of the previous day: the shift used to add only one hour, which is enough for 23:00 but left
    15:00 on the previous day, so NIKKEI lost every Monday and the rest of its history was dated one day early (until
    2026-10-26). Adding 12 hours moves any stamp from 12:00 to 23:59 UTC into the next day.
    """
    if df is None or df.empty or is_24x7_asset(asset_id):
        return df
    try:
        idx = pd.to_datetime(df.index, utc=True, errors="coerce")
        late = np.asarray(idx.hour >= 12)
        if not late.any():
            return df
        shifted = pd.DatetimeIndex(np.where(late, (idx + pd.Timedelta(hours=12)).normalize(), idx))
        out = df.copy()
        out.index = shifted
        out.index.name = df.index.name
        return out[~out.index.duplicated(keep="last")].sort_index()
    except Exception:
        return df


def drop_non_trading_days(df: pd.DataFrame, asset_id: str) -> pd.DataFrame:
    """
    Removes Saturday/Sunday rows for non-24/7 assets. Real exchange data never has them,
    so any such row is a synthetic bar created from a live quote and must not reach the model.
    Bars are first labelled with their trading day (see label_bars_by_trading_day), otherwise a real
    Monday bar stamped Sunday 23:00 UTC would be mistaken for a weekend row.
    """
    if df is None or df.empty or is_24x7_asset(asset_id):
        return df
    df = label_bars_by_trading_day(df, asset_id)
    try:
        return df[pd.DatetimeIndex(df.index).dayofweek < 5]
    except Exception:
        return df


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
    """Look up asset metadata by its ID (e.g., BTC, NVDA, SP500)."""
    assets = load_assets_registry()
    asset_id_clean = asset_id.strip().upper()
    for a in assets:
        candidates = {a["id"].upper(), a["symbol"].upper()}
        if a.get("fallback_symbol"):
            candidates.add(a["fallback_symbol"].upper())
        if a["id"].upper() == "GOOGL":
            candidates.update({"GOOG", "GOOGLE"})
        if a["id"].upper() == "BRK_B":
            candidates.update({"BRK-B", "BRKB", "BRK.B", "BERKSHIRE"})
        if asset_id_clean in candidates:
            return a
    return None


class DataEngine:
    """Multi-asset data engine with intelligent caching and sanitization."""

    # Live quotes are shared by every DataEngine in the process (2026-11-23: the journal built its own empty engine, so its
    # "Mark Price (Live)" was the price file's last close: Friday's close for stocks all day Monday). _LIVE_QUOTES keeps the last
    # good board item per asset with its time, so a quote that is slow or fails keeps the last real quote (up to LIVE_QUOTE_MAX_AGE_S)
    # instead of dropping back to the file's close.
    _SHARED_LIVE_PRICES: Dict[str, float] = {}
    _LIVE_QUOTES: Dict[str, Tuple[float, Dict[str, Any]]] = {}
    _LIVE_QUOTES_LOCK = threading.Lock()
    LIVE_QUOTE_MAX_AGE_S = 900.0
    BOARD_WAIT_S = 6.0
    BOARD_WORKERS = 8

    def __init__(self, cache_dir: Optional[Path] = None):
        self.cache_dir = cache_dir or CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._ticker_board_cache: Dict[str, Any] = {"timestamp": 0.0, "data": []}
        self._live_price_cache: Dict[str, float] = DataEngine._SHARED_LIVE_PRICES
        self._quote_inflight: Dict[str, Any] = {}
        self._quote_executor: Optional[ThreadPoolExecutor] = None
        self._board_lock = threading.Lock()
        self._http_session = requests.Session()
        self._http_session.headers.update({
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        })

    def get_cache_path(self, asset_id: str) -> Path:
        return self.cache_dir / f"{asset_id.upper()}_1d.csv"

    def fetch_data(
        self,
        symbol: str,
        asset_id: Optional[str] = None,
        period: str = "max",
        force_refresh: bool = False,
        fallback_symbol: Optional[str] = None,
        allow_stale: bool = False,
        full_history: bool = False,
    ) -> pd.DataFrame:
        """
        Fetches daily OHLCV data. Uses cached CSV if less than 8h old (or any cache if allow_stale is True) unless force_refresh is True.
        A refresh downloads only the last few weeks and appends them to the saved history (see _incremental_update); the whole
        history is downloaded again when full_history is True (Scenario 2), once a week, or when the new bars disagree with the saved ones.
        Synchronizes clean data with matlab_engine/data for native MATLAB execution.
        """
        resolved_id = (asset_id or symbol.replace("^", "").replace("=", "").replace("-", "_")).upper()
        cache_file = self.get_cache_path(resolved_id)
        matlab_file = MATLAB_DATA_DIR / f"{resolved_id}_1d.csv"

        # Check cache freshness
        target_cache = cache_file if cache_file.exists() else (matlab_file if matlab_file.exists() else None)
        if not force_refresh and target_cache and target_cache.exists():
            mod_time = datetime.fromtimestamp(target_cache.stat().st_mtime, tz=timezone.utc)
            if allow_stale or (datetime.now(timezone.utc) - mod_time < timedelta(hours=8)):
                try:
                    df_raw = pd.read_csv(target_cache, index_col=0, parse_dates=True)
                    cache_ok, why = data_is_current(df_raw, resolved_id)
                    if not cache_ok and not allow_stale:
                        logger.warning(f"Cached data for {resolved_id} is not current ({why}); re-downloading.")
                    elif resolved_id == "BTC" and not is_binance_btc(df_raw):
                        logger.info("Cached BTC history is not the Binance series; rebuilding it.")
                    elif not df_raw.empty and len(df_raw) > 50:
                        df_clean = drop_non_trading_days(self._sanitize_dataframe(df_raw, resolved_id), resolved_id)
                        if not df_clean.equals(df_raw):
                            self._write_price_files(df_clean, resolved_id, cache_file, matlab_file)
                        return df_clean
                except Exception as e:
                    logger.warning(f"Failed to read cache for {resolved_id}: {e}")

        if resolved_id == "BTC":
            df = self._fetch_btc(full_history)
            if df is not None:
                if self._write_price_files(df, resolved_id, cache_file, matlab_file):
                    price_settled.record_download(resolved_id, matlab_file.parent)
                return df
            logger.error("Binance BTC data unavailable; keeping the saved BTC history (no Yahoo fallback, so every BTC file stays one source).")
            for c_path in [cache_file, matlab_file]:
                if c_path.exists():
                    return drop_non_trading_days(self._sanitize_dataframe(pd.read_csv(c_path, index_col=0, parse_dates=True), resolved_id), resolved_id)
            raise ValueError("Could not retrieve BTC data from Binance and no saved history exists.")

        if not full_history:
            df = self._incremental_update(symbol, resolved_id, cache_file, matlab_file)
            if df is not None:
                if self._write_price_files(df, resolved_id, cache_file, matlab_file):
                    price_settled.record_download(resolved_id, matlab_file.parent)
                return df

        # Fetch the whole history from Yahoo Finance
        df = self._fetch_yfinance(symbol)

        # Try fallback if primary failed or too small
        if (df is None or len(df) < 100) and fallback_symbol:
            logger.info(f"Primary symbol {symbol} yielded insufficient data. Trying fallback {fallback_symbol}...")
            df = self._fetch_yfinance(fallback_symbol)

        if df is None or df.empty or len(df) < 50:
            # Fallback to cache if exists, even if stale
            for c_path in [cache_file, matlab_file]:
                if c_path.exists():
                    cached = drop_non_trading_days(
                        self._sanitize_dataframe(pd.read_csv(c_path, index_col=0, parse_dates=True), resolved_id), resolved_id
                    )
                    ok, why = data_is_current(cached, resolved_id)
                    logger.log(
                        logging.WARNING if ok else logging.ERROR,
                        f"Fetch failed; using cached {c_path.name} for {resolved_id}"
                        + ("" if ok else f" although it is NOT current ({why}). Signals for it are unreliable."),
                    )
                    return cached
            raise ValueError(f"Could not retrieve sufficient OHLCV data for {symbol} (at least 50 bars required).")

        df = drop_non_trading_days(self._sanitize_dataframe(df, resolved_id), resolved_id)
        df = self._repair_source(df, resolved_id)
        if self._write_price_files(df, resolved_id, cache_file, matlab_file):
            self._record_full_refresh(resolved_id)
            price_settled.record_download(resolved_id, matlab_file.parent)
        return df

    def _repair_source(self, df: pd.DataFrame, resolved_id: str, roll_gaps: Optional[Dict[Any, Any]] = None) -> pd.DataFrame:
        """Repairs specific to a data source, applied to freshly downloaded Yahoo bars only (see core/data_sources.py):
        JPY_USD closes are start-of-day snapshots since 2010-08-04; WTOIL (CL=F) jumps at every contract roll."""
        if resolved_id == "JPY_USD":
            return data_sources.fx_snapshot_fix(df)
        if resolved_id == "WTOIL":
            gaps = roll_gaps if roll_gaps is not None else data_sources.cl_roll_gaps(df["Close"], self.cache_dir)
            return data_sources.roll_adjust(df, gaps)
        return df

    def _fetch_btc(self, full_history: bool) -> Optional[pd.DataFrame]:
        """BTC from Binance (OHLC) + Binance/Bitfinex/Coinbase/Kraken volume; every exchange file updates incrementally."""
        try:
            df = data_sources.btc_consolidated(MATLAB_DATA_DIR, full=full_history, session=self._http_session)
        except Exception as e:
            logger.warning(f"BTC consolidation failed: {e}")
            return None
        if df is None or len(df) < 300:
            return None
        return self._sanitize_dataframe(df, "BTC")

    def _write_price_files(self, df: pd.DataFrame, resolved_id: str, cache_file: Path, matlab_file: Path) -> bool:
        """Save to both data_cache and matlab_engine/data for native MATLAB consumption (written once, then copied)."""
        try:
            df = prehistory.prepend(df, resolved_id, cache_dir=cache_file.parent)   # older exchange history (BTC, ETH), never dropped by a re-download
            df.index.name = "Date"
            out = df
            idx = pd.DatetimeIndex(df.index)
            if idx.tz is not None:
                # pandas formats tz-aware stamps slowly; this is the exact text it would write ("2026-10-05 00:00:00+00:00").
                stamps = np.datetime_as_string(idx.tz_convert("UTC").tz_localize(None).values, unit="s")
                out = df.set_axis(pd.Index(np.char.add(np.char.replace(stamps, "T", " "), "+00:00"), name="Date"))
            out.to_csv(cache_file, index_label="Date")
            shutil.copyfile(cache_file, matlab_file)
            if resolved_id == "BTC":
                shutil.copyfile(cache_file, MATLAB_DATA_DIR / "BTCUSDT_1d.csv")
            return True
        except Exception as e:
            logger.warning(f"Failed to write cache / sync MATLAB data for {resolved_id}: {e}")
            return False

    # ------------------------------------------------------------------------------------------------
    # Incremental refresh: download only the recent bars and append them to the saved history
    # ------------------------------------------------------------------------------------------------
    INCREMENTAL_LOOKBACK_DAYS = 14      # recent window re-downloaded on every refresh (overlaps the saved history)
    FULL_REFRESH_EVERY_DAYS = 7         # safety net: the whole history is downloaded again at least this often
    OVERLAP_TOLERANCE = 0.005           # settled closes must agree within 0.5%, else the history changed (split, revision)

    def _full_refresh_log_path(self) -> Path:
        return self.cache_dir / "_full_refresh.json"

    def _last_full_refresh(self, key: str) -> Optional[datetime]:
        try:
            stamp = json.loads(self._full_refresh_log_path().read_text(encoding="utf-8")).get(key)
            return datetime.fromisoformat(stamp) if stamp else None
        except Exception:
            return None

    def _record_full_refresh(self, key: str) -> None:
        path = self._full_refresh_log_path()
        with _get_csv_lock(str(path)):
            try:
                log = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            except Exception:
                log = {}
            log[key] = datetime.now(timezone.utc).isoformat()
            try:
                path.write_text(json.dumps(log, indent=1), encoding="utf-8")
            except Exception as e:
                logger.debug(f"Could not record the full refresh of {key}: {e}")

    @classmethod
    def _merge_recent(cls, saved: pd.DataFrame, recent: pd.DataFrame, tolerance: Optional[float] = None) -> Optional[pd.DataFrame]:
        """
        Append freshly downloaded recent bars to the saved history. The newest two saved bars may still be forming (or carry a
        live price), so they are replaced without checking; the settled bars before them that both frames share must agree within
        `tolerance` (closes, or every column of a multi-series frame). Returns None when they do not (a split or a revised
        history), or when the two frames do not overlap at all: then the caller downloads the whole history.
        """
        tol = cls.OVERLAP_TOLERANCE if tolerance is None else tolerance
        if saved is None or recent is None or saved.empty or recent.empty:
            return None
        cols = ["Close"] if "Close" in saved.columns and "Close" in recent.columns else [c for c in saved.columns if c in recent.columns]
        if not cols:
            return None
        day_s, day_r = saved.index.normalize(), recent.index.normalize()
        settled = day_s[:-2]
        common = day_r.intersection(settled)
        if len(common) < 3:
            return None
        a = saved[cols].set_axis(day_s)[~day_s.duplicated(keep="last")].loc[common].astype(float)
        b = recent[cols].set_axis(day_r)[~day_r.duplicated(keep="last")].loc[common].astype(float)
        dev = (b / a - 1).abs().max().max()
        if not np.isfinite(dev) or dev > tol:
            logger.info(f"Recent bars disagree with the saved history (max {dev:.2%} on settled days); downloading the whole history.")
            return None
        # A settled saved bar the fresh download happens to lack (a Yahoo hiccup) is kept rather than silently dropped.
        kept = saved[(day_s >= day_r.min()) & day_s.isin(settled) & ~day_s.isin(day_r)]
        return pd.concat([saved[day_s < day_r.min()], kept, recent]).sort_index()

    def _incremental_update(self, symbol: str, resolved_id: str, cache_file: Path, matlab_file: Path) -> Optional[pd.DataFrame]:
        """Saved history + the last INCREMENTAL_LOOKBACK_DAYS downloaded fresh, or None when a full download is needed."""
        source = cache_file if cache_file.exists() else (matlab_file if matlab_file.exists() else None)
        last_full = self._last_full_refresh(resolved_id)
        now = datetime.now(timezone.utc)
        if source is None or last_full is None or now - last_full > timedelta(days=self.FULL_REFRESH_EVERY_DAYS):
            return None
        try:
            saved = drop_non_trading_days(self._sanitize_dataframe(pd.read_csv(source, index_col=0, parse_dates=True), resolved_id), resolved_id)
        except Exception as e:
            logger.warning(f"Could not read the saved history of {resolved_id} ({e}); downloading the whole history.")
            return None
        if len(saved) < 300 or now - saved.index[-1].to_pydatetime() > timedelta(days=60):
            return None
        start = (saved.index[-1] - pd.Timedelta(days=self.INCREMENTAL_LOOKBACK_DAYS)).strftime("%Y-%m-%d")
        recent = self._fetch_yfinance(symbol, max_retries=2, start=start)
        if recent is None or recent.empty:
            return None
        try:
            recent = drop_non_trading_days(self._sanitize_dataframe(recent, resolved_id), resolved_id)
            gaps = None
            if resolved_id == "WTOIL":
                gaps = self._known_roll_gaps(saved, recent)
                if gaps is None:
                    return None
            recent = self._repair_source(recent, resolved_id, roll_gaps=gaps)
        except Exception:
            return None
        merged = self._merge_recent(saved, recent)
        if merged is None:
            return None
        merged = drop_non_trading_days(self._sanitize_dataframe(merged, resolved_id), resolved_id)
        ok, why = data_is_current(merged, resolved_id)
        if not ok:
            logger.info(f"Incremental refresh of {resolved_id} is not current ({why}); downloading the whole history.")
            return None
        logger.info(f"{resolved_id}: refreshed the last {len(recent)} bars (saved history {len(saved)} bars).")
        return merged

    def _known_roll_gaps(self, saved: pd.DataFrame, recent: pd.DataFrame) -> Optional[Dict[Any, Any]]:
        """Oil rolls inside the freshly downloaded window, with the gaps a full download already cached; None when one is
        new (then the whole history must be re-adjusted, so the caller downloads it all)."""
        naive = lambda i: pd.DatetimeIndex(i).tz_convert(None).normalize() if pd.DatetimeIndex(i).tz is not None else pd.DatetimeIndex(i).normalize()
        days = naive(saved.index).append(naive(recent.index)).unique().sort_values()
        first = naive(recent.index).min()
        try:
            cached = json.loads((self.cache_dir / "wtoil_roll_gaps.json").read_text(encoding="utf-8"))
        except Exception:
            cached = {}
        out = {}
        for _, d in data_sources.cl_roll_days(days):
            if d >= first:
                rec = cached.get(d.strftime("%Y-%m-%d"))
                if rec is None:
                    return None
                out[d] = (float(rec["gap"]), rec["source"])
        return out

    def _fetch_yfinance(self, symbol: str, max_retries: int = 3, start: Optional[str] = None) -> Optional[pd.DataFrame]:
        """Fetches data from Yahoo Finance with exponential backoff retry logic: the whole history, or only the bars from `start` on."""
        span = {"start": start} if start else {"period": "max"}
        for attempt in range(1, max_retries + 1):
            try:
                ticker = yf.Ticker(symbol)
                df = ticker.history(interval="1d", auto_adjust=False, **span)
                if df.empty:
                    # Try download approach
                    df = yf.download(symbol, interval="1d", progress=False, auto_adjust=False, **span)
                if df.empty:
                    if attempt < max_retries:
                        wait = 2 ** attempt
                        logger.info(f"yfinance returned empty for {symbol} (attempt {attempt}/{max_retries}), retrying in {wait}s...")
                        time.sleep(wait)
                        continue
                    return None

                # Handle multi-index columns if returned
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = [c[0] for c in df.columns]

                return df
            except Exception as e:
                if attempt < max_retries:
                    wait = 2 ** attempt
                    logger.warning(f"yfinance error for {symbol} (attempt {attempt}/{max_retries}): {e}. Retrying in {wait}s...")
                    time.sleep(wait)
                else:
                    logger.error(f"yfinance failed for {symbol} after {max_retries} attempts: {e}")
        return None

    def _sanitize_dataframe(self, df: pd.DataFrame, asset_id: Optional[str] = None, clip_prints: bool = True) -> pd.DataFrame:
        """Sanitizes columns, removes duplicates, handles zero volumes, and forward fills. `asset_id` adds the reviewed bars
        of that asset (config/price_corrections.csv, data_sources.BAD_PRINTS) to the automatic wrong-bar and bad-print rules;
        clip_prints=False skips all of them (intraday chart bars)."""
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
        df.index.name = "Date"
        df = df[~df.index.duplicated(keep="last")]
        df = df.sort_index()

        # Remove zero or negative close prices
        df = df[df["Close"] > 1e-6]

        # Whole bars that carry another day's prices (Yahoo's 2008 EURUSD=X / JPY=X bars with day and month swapped): the
        # reviewed bars of config/price_corrections.csv first, then any bar left that lies outside both of its neighbours.
        if clip_prints:
            df = data_sources.drop_island_bars(data_sources.apply_bar_corrections(df, asset_id), asset_id)

        # Inter-bar sanity check: detect single-bar scale jumps (e.g. GLD $377 injected into GC=F $4200 series)
        if len(df) >= 3:
            close_vals = df["Close"].values.astype(float)
            prev_close = np.roll(close_vals, 1)
            prev_close[0] = close_vals[0]
            next_close = np.roll(close_vals, -1)
            next_close[-1] = close_vals[-1]
            # Flag a single bar that drops > 40% or jumps > 100% vs the prior bar AND snaps back next bar
            # (a scale glitch). A move that persists is a real crash/rally (e.g. a -60% dot-com crash day)
            # and must be kept.
            jump = (close_vals < 0.60 * prev_close) | (close_vals > 2.0 * prev_close)
            reverts = np.abs(next_close / np.maximum(prev_close, 1e-12) - 1.0) < 0.20
            reverts[-1] = False
            anomalous_bar = jump & reverts & (prev_close > 10.0)
            if np.any(anomalous_bar):
                logger.warning(f"Detected {np.sum(anomalous_bar)} scale-corrupted price bar(s). Sanitizing to prior Close...")
                for col in ["Open", "High", "Low", "Close"]:
                    df[col] = np.where(anomalous_bar, prev_close, df[col].values)

        # Sanity check: detect and repair corrupt flash ticks where Low or High is wildly anomalous
        # e.g., Low = 379.19 when Open = 4315.0 and Close = 4157.5
        min_oc = np.minimum(df["Open"].values, df["Close"].values)
        max_oc = np.maximum(df["Open"].values, df["Close"].values)
        bad_low = (df["Low"].values < 0.60 * min_oc) & (min_oc > 10.0)
        if np.any(bad_low):
            logger.warning(f"Detected {np.sum(bad_low)} corrupt Low price tick(s). Sanitizing to min(Open, Close)...")
            df["Low"] = np.where(bad_low, min_oc, df["Low"].values)

        bad_high = (df["High"].values > 1.70 * max_oc) & (max_oc > 10.0)
        if np.any(bad_high):
            logger.warning(f"Detected {np.sum(bad_high)} corrupt High price tick(s). Sanitizing to max(Open, Close)...")
            df["High"] = np.where(bad_high, max_oc, df["High"].values)

        # Stray Low / High ticks at any price level (the two checks above only see a 40% / 70% wick on prices above 10, so
        # they never looked at an FX rate): see data_sources.clip_bad_prints.
        if clip_prints:
            df = data_sources.clip_bad_prints(df, asset_id)

        # Forward-fill and backward-fill missing data
        df = df.ffill().bfill()

        # Non-positive Open/High/Low on a bar whose Close is positive (WTI CL=F opened at -14 on 2020-04-21, the day after the
        # -37.63 expiry close): log-range features cannot take them, so clip them to the bar's Close.
        for col in ["Open", "High", "Low"]:
            df[col] = np.where(df[col].values > 1e-6, df[col].values, df["Close"].values)

        # OHLC envelope: High >= max(Open, Close) and Low <= min(Open, Close). Yahoo's FX bars (JPY=X, still 10-17 a year) and
        # old futures bars (GC=F before 2012) break it, which feeds negative wick lengths into range-based indicators.
        df["High"] = np.maximum(df["High"].values, np.maximum(df["Open"].values, df["Close"].values))
        df["Low"] = np.minimum(df["Low"].values, np.minimum(df["Open"].values, df["Close"].values))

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

    def get_asset_data(
        self, asset_id: str, force_refresh: bool = False, allow_stale: bool = False, full_history: bool = False
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """High-level convenience method to fetch asset data using registry config (full_history: re-download every bar)."""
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
            allow_stale=allow_stale,
            full_history=full_history,
        )
        return df, asset_info

    def get_market_summary(
        self, asset_id: str, df: Optional[pd.DataFrame] = None, allow_stale: bool = True
    ) -> Dict[str, Any]:
        """Computes summary metrics for UI display. Page loads (df None, allow_stale) reuse the summary until the price file changes:
        reading 21 full price files took ~7 s per Market Matrix load (2026-11-23)."""
        memo_key = None
        if df is None and allow_stale:
            try:
                rid = str(asset_id).strip().upper()
                paths = [self.get_cache_path(rid), MATLAB_DATA_DIR / f"{rid}_1d.csv"]
                stats = tuple((p.stat().st_mtime_ns, p.stat().st_size) if p.exists() else None for p in paths)
                if any(stats):
                    memo_key = (rid, stats)
                    hit = self.__dict__.setdefault("_summary_memo", {}).get(rid)
                    if hit and hit[0] == memo_key:
                        return dict(hit[1])
            except Exception:
                memo_key = None
        if df is None:
            df, _ = self.get_asset_data(asset_id, allow_stale=allow_stale)
        out = self._market_summary_of(df)
        if memo_key is not None:
            self.__dict__.setdefault("_summary_memo", {})[memo_key[0]] = (memo_key, dict(out))
        return out

    @staticmethod
    def _market_summary_of(df: pd.DataFrame) -> Dict[str, Any]:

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
                    df = self._sanitize_dataframe(raw_df, clip_prints=False)
                    dates = [d.strftime("%H:%M") for d in df.index]

            elif tf == "7d":
                raw_df = ticker.history(period="7d", interval="1h", auto_adjust=False)
                if raw_df is not None and not raw_df.empty:
                    df = self._sanitize_dataframe(raw_df, clip_prints=False)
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

    def _fetch_single_live_quote(self, a: Dict[str, Any], now_utc: str) -> Dict[str, Any]:
        """Fetches real-time market quote using Binance (crypto) or Yahoo v8 chart API, with fallback to yfinance and local summary."""
        asset_id = a["id"]
        clean_id = asset_id.strip().upper()
        symbol = a.get("symbol", asset_id)
        fallback = a.get("fallback_symbol")
        category = str(a.get("category", "")).lower()

        quote_data = None

        # 1. High-speed crypto feed via Binance API (50ms, zero rate limits)
        if category == "crypto" or clean_id in ("BTC", "ETH"):
            bin_pair = "BTCUSDT" if clean_id == "BTC" else ("ETHUSDT" if clean_id == "ETH" else None)
            if bin_pair:
                try:
                    r = self._http_session.get(f"https://api.binance.com/api/v3/ticker/24hr?symbol={bin_pair}", timeout=3.0)
                    if r.status_code == 200:
                        d = r.json()
                        lp = float(d["lastPrice"])
                        chg = float(d["priceChangePercent"])
                        dh = float(d["highPrice"])
                        dl = float(d["lowPrice"])
                        vol = float(d.get("volume", 0.0))
                        quote_data = (lp, chg, dh, dl, vol)
                except Exception as e:
                    logger.debug(f"Binance quote fetch notice for {clean_id}: {e}")

        # Determine reference price from cache to prevent scale-mismatched quotes (e.g. GLD $377 vs GC=F $4200)
        ref_price = self._live_price_cache.get(clean_id)
        if not ref_price or ref_price <= 0:
            ref_file = self.cache_dir / f"{clean_id}_1d.csv"
            if not ref_file.exists():
                ref_file = MATLAB_DATA_DIR / f"{clean_id}_1d.csv"
            if ref_file.exists():
                try:
                    tdf = pd.read_csv(ref_file, index_col=0).tail(2)
                    if not tdf.empty and "Close" in tdf.columns:
                        ref_price = float(tdf["Close"].iloc[-1])
                except Exception as e:
                    logger.warning(f"reference price unavailable ({type(e).__name__}: {e})")

        # 2. Yahoo Finance v8 chart API (direct fast JSON endpoint, thread-safe via requests)
        if not quote_data:
            for sym in [symbol, fallback]:
                if not sym or sym in ("BTCUSDT", "ETHUSDT", "BRKB"):
                    continue
                try:
                    r = self._http_session.get(
                        f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?interval=1d&range=5d",
                        timeout=3.5,
                    )
                    if r.status_code == 200:
                        res_list = r.json().get("chart", {}).get("result")
                        if res_list and len(res_list) > 0:
                            meta = res_list[0].get("meta", {})
                            lp = meta.get("regularMarketPrice")
                            if lp is not None and float(lp) > 0:
                                lp = float(lp)
                                if ref_price and ref_price > 10.0 and (lp < 0.55 * ref_price or lp > 1.85 * ref_price):
                                    logger.warning(f"Rejecting anomalous live quote {lp} for {clean_id} (symbol {sym}) vs reference {ref_price}")
                                    continue
                                prev = float(meta.get("chartPreviousClose") or meta.get("previousClose") or lp)
                                chg = ((lp - prev) / prev * 100.0) if prev > 0 else 0.0
                                dh = float(meta.get("regularMarketDayHigh") or meta.get("dayHigh") or lp)
                                dl = float(meta.get("regularMarketDayLow") or meta.get("dayLow") or lp)
                                if dl < 0.55 * lp or dl <= 0:
                                    dl = lp
                                if dh > 1.85 * lp or dh <= 0:
                                    dh = lp
                                vol = float(meta.get("regularMarketVolume") or 0.0)
                                quote_data = (lp, chg, dh, dl, vol)
                                break
                except Exception as e:
                    logger.debug(f"Yahoo chart quote fetch notice for {sym}: {e}")

        # 3. Fallback to yfinance with thread-safe requests session
        if not quote_data:
            for sym in [symbol, fallback]:
                if not sym or sym in ("BTCUSDT", "ETHUSDT", "BRKB"):
                    continue
                try:
                    t = yf.Ticker(sym, session=self._http_session)
                    fi = t.fast_info
                    lp = fi["last_price"] if "last_price" in fi else getattr(fi, "last_price", None)
                    if lp is not None and float(lp) > 0:
                        lp = float(lp)
                        if ref_price and ref_price > 10.0 and (lp < 0.55 * ref_price or lp > 1.85 * ref_price):
                            logger.warning(f"Rejecting anomalous live quote {lp} for {clean_id} (symbol {sym}) vs reference {ref_price}")
                            continue
                        pc_raw = fi["previous_close"] if "previous_close" in fi else getattr(fi, "previous_close", None)
                        if pc_raw is None:
                            pc_raw = fi["regular_market_previous_close"] if "regular_market_previous_close" in fi else getattr(fi, "regular_market_previous_close", lp)
                        pc = float(pc_raw or lp)
                        dh = float(fi["day_high"] if "day_high" in fi else getattr(fi, "day_high", lp) or lp)
                        dl = float(fi["day_low"] if "day_low" in fi else getattr(fi, "day_low", lp) or lp)
                        if dl < 0.55 * lp or dl <= 0:
                            dl = lp
                        if dh > 1.85 * lp or dh <= 0:
                            dh = lp
                        vol = float(fi["last_volume"] if "last_volume" in fi else getattr(fi, "last_volume", 0.0) or 0.0)
                        chg = ((lp - pc) / pc * 100.0) if pc > 0 else 0.0
                        quote_data = (lp, chg, dh, dl, vol)
                        break
                except Exception as e:
                    logger.debug(f"yfinance quote fetch notice for {sym}: {e}")

        if quote_data:
            lp, chg, dh, dl, vol = quote_data
            half_spread = lp * (0.00015 if ("USD" in symbol or "BTC" in symbol or "ETH" in symbol) else 0.00025)
            bid = round(lp - half_spread, 4 if lp < 10 else 2)
            ask = round(lp + half_spread, 4 if lp < 10 else 2)
            spread = round(max(0.0, ask - bid), 4 if lp < 10 else 2)
            spread_pct = round((spread / lp) * 100.0, 3) if lp > 0 else 0.0

            self._live_price_cache[clean_id] = lp
            item = {
                "id": asset_id,
                "name": a.get("name", asset_id),
                "symbol": symbol,
                "category": a.get("category", "Custom"),
                "price": round(lp, 4 if lp < 10 else 2),
                "bid": bid,
                "ask": ask,
                "spread": spread,
                "spread_pct": spread_pct,
                "change_24h_pct": round(chg, 2),
                "high_24h": round(dh, 4 if dh < 10 else 2),
                "low_24h": round(dl, 4 if dl < 10 else 2),
                "volume_24h": round(vol, 2),
                "updated_at": now_utc,
            }
            with DataEngine._LIVE_QUOTES_LOCK:
                DataEngine._LIVE_QUOTES[clean_id] = (time.time(), dict(item))
            try:
                self._update_csv_latest_price(clean_id, lp, high=dh, low=dl, volume=vol)
            except Exception as e:
                logger.debug(f"Live bar write skipped for {clean_id}: {e}")
            return item

        # 4. Every quote source failed: keep the last real quote while it is recent, else the price file's last close
        last = self.last_good_quote(clean_id)
        if last:
            return last
        try:
            summary = self.get_market_summary(asset_id, allow_stale=True)
            lp = summary.get("current_price", 0.0)
            if lp > 0:
                self._live_price_cache[clean_id] = lp
            half_spread = lp * 0.0002
            bid = round(lp - half_spread, 4 if lp < 10 else 2)
            ask = round(lp + half_spread, 4 if lp < 10 else 2)
            spread = round(max(0.0, ask - bid), 4 if lp < 10 else 2)
            spread_pct = round((spread / lp) * 100.0, 3) if lp > 0 else 0.0
            return {
                "id": asset_id,
                "name": a.get("name", asset_id),
                "symbol": symbol,
                "category": a.get("category", "Custom"),
                "price": lp,
                "bid": bid,
                "ask": ask,
                "spread": spread,
                "spread_pct": spread_pct,
                "change_24h_pct": summary.get("change_24h_pct", 0.0),
                "high_24h": summary.get("high_24h", 0.0),
                "low_24h": summary.get("low_24h", 0.0),
                "volume_24h": summary.get("volume_24h", 0.0),
                "updated_at": now_utc,
            }
        except Exception as e:
            logger.warning(f"Failed to get fallback ticker board item for {asset_id}: {e}")
            return {
                "id": asset_id,
                "name": a.get("name", asset_id),
                "symbol": symbol,
                "category": a.get("category", "Custom"),
                "price": 0.0,
                "bid": 0.0,
                "ask": 0.0,
                "spread": 0.0,
                "spread_pct": 0.0,
                "change_24h_pct": 0.0,
                "high_24h": 0.0,
                "low_24h": 0.0,
                "volume_24h": 0.0,
                "updated_at": now_utc,
            }

    def _update_csv_latest_price(
        self, asset_id: str, live_price: float, high: float = 0.0, low: float = 0.0, volume: float = 0.0
    ) -> None:
        """Updates the latest bar in the asset CSV or appends today's bar so calculations have the latest price."""
        if live_price <= 0:
            return
        clean_id = asset_id.strip().upper()
        now_ts = time.time()
        if not hasattr(self, "_last_csv_update"):
            self._last_csv_update = {}
        if now_ts - self._last_csv_update.get(clean_id, 0) < 60.0:
            return
        self._last_csv_update[clean_id] = now_ts

        target_files = [
            self.cache_dir / f"{clean_id}_1d.csv",
            MATLAB_DATA_DIR / f"{clean_id}_1d.csv",
        ]
        if clean_id == "BTC":
            target_files.append(MATLAB_DATA_DIR / "BTCUSDT_1d.csv")

        now_dt = datetime.now(timezone.utc)
        today_utc = now_dt.strftime("%Y-%m-%d")
        trades_24x7 = is_24x7_asset(clean_id)
        if not trades_24x7 and now_dt.weekday() >= 5:
            return  # Exchange closed: never write a synthetic weekend bar from a live quote.

        for c_path in target_files:
            if not c_path.exists():
                continue
            lock = _get_csv_lock(str(c_path))
            with lock:
                try:
                    df = pd.read_csv(c_path, index_col=0)
                    if df.empty or "Close" not in df.columns:
                        continue
                    recent_c = float(df["Close"].iloc[-1])
                    if recent_c > 10.0 and (live_price < 0.55 * recent_c or live_price > 1.85 * recent_c):
                        logger.warning(f"Rejecting anomalous live_price {live_price} for {clean_id} (last Close was {recent_c})")
                        continue

                    last_idx = str(df.index[-1])[:10]

                    safe_high = high if (high > 0 and live_price <= high <= 1.5 * live_price) else live_price
                    safe_low = low if (low > 0 and 0.5 * live_price <= low <= live_price) else live_price

                    if last_idx == today_utc:
                        curr_bar_low = float(df["Low"].iloc[-1]) if "Low" in df.columns else live_price
                        curr_bar_high = float(df["High"].iloc[-1]) if "High" in df.columns else live_price

                        if curr_bar_low < 0.55 * live_price or curr_bar_low <= 0:
                            lo_val = safe_low
                        else:
                            lo_val = min(curr_bar_low, live_price, safe_low)

                        if curr_bar_high > 1.85 * live_price or curr_bar_high <= 0:
                            hi_val = safe_high
                        else:
                            hi_val = max(curr_bar_high, live_price, safe_high)

                        vol_val = max(float(df["Volume"].iloc[-1]), volume) if "Volume" in df.columns else volume

                        df.iloc[-1, df.columns.get_loc("Close")] = live_price
                        if "High" in df.columns:
                            df.iloc[-1, df.columns.get_loc("High")] = hi_val
                        if "Low" in df.columns:
                            df.iloc[-1, df.columns.get_loc("Low")] = lo_val
                        if "Volume" in df.columns and volume > 0:
                            df.iloc[-1, df.columns.get_loc("Volume")] = vol_val
                    elif last_idx < today_utc and not trades_24x7:
                        # Non-24/7 asset with no real bar for today yet (pre-market / session not open):
                        # do NOT fabricate an Open=Close=live bar. The next real fetch supplies the true bar.
                        continue
                    elif last_idx < today_utc:
                        new_idx = f"{today_utc} 00:00:00+00:00"
                        new_row = {
                            "Open": live_price,
                            "High": safe_high,
                            "Low": safe_low,
                            "Close": live_price,
                            "Volume": volume if volume > 0 else 1.0,
                        }
                        new_df = pd.DataFrame([new_row], index=[new_idx])
                        df = pd.concat([df, new_df])

                    # Write to temp file first, then atomically replace
                    tmp_path = c_path.with_suffix(".tmp")
                    # Keep the file's own time-column name (MATLAB's BTCUSDT_1d.csv uses 'OpenTime').
                    label = df.index.name or "Date"
                    df.to_csv(tmp_path, index_label=label)
                    tmp_path.replace(c_path)
                except Exception as e:
                    logger.debug(f"Failed to update CSV with latest price for {clean_id} at {c_path}: {e}")

    @classmethod
    def last_good_quote(cls, asset_id: str, max_age_s: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """The last successfully fetched board item of an asset if it is younger than max_age_s (default LIVE_QUOTE_MAX_AGE_S),
        with 'quote_age_s' added; None otherwise."""
        clean_id = str(asset_id).strip().upper()
        limit = cls.LIVE_QUOTE_MAX_AGE_S if max_age_s is None else max_age_s
        with cls._LIVE_QUOTES_LOCK:
            hit = cls._LIVE_QUOTES.get(clean_id)
        if not hit:
            return None
        age = time.time() - hit[0]
        if age > limit:
            return None
        out = dict(hit[1])
        out["quote_age_s"] = round(age, 1)
        return out

    @classmethod
    def recent_live_prices(cls, max_age_s: Optional[float] = None) -> Dict[str, float]:
        """{asset id: price} of every live quote fetched in this process within max_age_s (default LIVE_QUOTE_MAX_AGE_S)."""
        limit = cls.LIVE_QUOTE_MAX_AGE_S if max_age_s is None else max_age_s
        now = time.time()
        with cls._LIVE_QUOTES_LOCK:
            items = list(cls._LIVE_QUOTES.items())
        out: Dict[str, float] = {}
        for aid, (ts, item) in items:
            p = float(item.get("price") or 0.0)
            if now - ts <= limit and p > 0:
                out[aid] = p
        return out

    def get_live_price(self, asset_id: str) -> Optional[float]:
        """Returns the latest real-time market price for an asset (a quote fetched in the last 2 minutes, else a new one)."""
        clean_id = asset_id.strip().upper()
        last = self.last_good_quote(clean_id, max_age_s=120.0)
        if last and float(last.get("price") or 0.0) > 0:
            return float(last["price"])
        asset_info = get_asset_by_id(clean_id)
        if asset_info:
            now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            res = self._fetch_single_live_quote(asset_info, now_utc)
            if res and res.get("price", 0.0) > 0:
                val = float(res["price"])
                self._live_price_cache[clean_id] = val
                return val
        return None

    def get_live_ticker_board(self, force_refresh: bool = False) -> List[Dict[str, Any]]:
        """
        Fast multi-asset live price board with real-time quotes, 24h change %,
        24h range (High/Low), and last tick timestamp. Cached for 8s for responsive polling.
        """
        now_ts = time.time()
        cached_data = self._ticker_board_cache.get("data")
        last_ts = self._ticker_board_cache.get("timestamp", 0.0)

        if not force_refresh and cached_data and (now_ts - last_ts < 8.0):
            return cached_data

        # Thread lock to prevent stampede from multiple concurrent callers
        acquired = self._board_lock.acquire(blocking=not bool(cached_data))
        if not acquired:
            # If another thread is refreshing and we already have cached data, return it immediately
            return cached_data or []

        try:
            # Re-check under lock
            now_ts = time.time()
            if not force_refresh and self._ticker_board_cache.get("data") and (now_ts - self._ticker_board_cache.get("timestamp", 0.0) < 8.0):
                return self._ticker_board_cache["data"]

            assets = load_assets_registry()
            now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

            # A persistent pool, and the board does not wait for stragglers: a quote still running after BOARD_WAIT_S (Yahoo
            # sometimes stalls 3.5 s per symbol) shows its last good quote now and refreshes the shared cache when it lands. Before
            # 2026-11-23 a pass of 21 assets often ran past the wait and the late ones showed the price file's close.
            if self._quote_executor is None:
                self._quote_executor = ThreadPoolExecutor(max_workers=self.BOARD_WORKERS, thread_name_prefix="LiveQuote")
            future_to_asset = {}
            for a in assets:
                aid = a["id"]
                prev = self._quote_inflight.get(aid)
                if prev is not None and not prev.done():
                    continue                                            # still fetching from an earlier pass
                fut = self._quote_executor.submit(self._fetch_single_live_quote, a, now_utc)
                self._quote_inflight[aid] = fut
                future_to_asset[fut] = a

            board_map: Dict[str, Dict[str, Any]] = {}
            try:
                for future in as_completed(future_to_asset, timeout=self.BOARD_WAIT_S):
                    try:
                        res = future.result()
                        if res and res.get("id"):
                            board_map[res["id"]] = res
                    except Exception as e:
                        a = future_to_asset.get(future, {})
                        logger.debug(f"Live quote fetch error for {a.get('id')}: {e}")
            except Exception as e:
                late = [a.get("id") for f, a in future_to_asset.items() if not f.done()]
                logger.debug(f"Live quotes still running after {self.BOARD_WAIT_S:.0f} s ({', '.join(late)}): last good quotes used ({e})")

            board: List[Dict[str, Any]] = []
            for a in assets:
                aid = a["id"]
                last = None if aid in board_map else self.last_good_quote(aid)
                if aid in board_map:
                    board.append(board_map[aid])
                elif last:
                    board.append(last)
                else:
                    summary = self.get_market_summary(aid, allow_stale=True)
                    lp = float(summary.get("current_price", 0.0))
                    half_spread = lp * 0.0002
                    bid = round(lp - half_spread, 4 if lp < 10 else 2)
                    ask = round(lp + half_spread, 4 if lp < 10 else 2)
                    spread = round(max(0.0, ask - bid), 4 if lp < 10 else 2)
                    spread_pct = round((spread / lp) * 100.0, 3) if lp > 0 else 0.0
                    board.append({
                        "id": aid,
                        "name": a.get("name", aid),
                        "symbol": a.get("symbol", aid),
                        "category": a.get("category", "Custom"),
                        "price": lp,
                        "bid": bid,
                        "ask": ask,
                        "spread": spread,
                        "spread_pct": spread_pct,
                        "change_24h_pct": summary.get("change_24h_pct", 0.0),
                        "high_24h": summary.get("high_24h", 0.0),
                        "low_24h": summary.get("low_24h", 0.0),
                        "volume_24h": summary.get("volume_24h", 0.0),
                        "updated_at": now_utc,
                    })

            self._ticker_board_cache = {"timestamp": time.time(), "data": board}
            return board
        finally:
            self._board_lock.release()

    def sync_macro_indicators(self, force_refresh: bool = False, full_history: bool = False) -> pd.DataFrame:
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
        A refresh downloads only the recent weeks and appends them; the full 15 years are downloaded again when full_history
        is True (Scenario 2), once a week, or when the recent values disagree with the saved ones (e.g. a dividend re-adjusts SPY / TIP).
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

        tickers = {
            "TNX_10Y": "^TNX",
            "FVX_5Y": "^FVX",
            "DXY": "DX-Y.NYB",
            "TIPS": "TIP",
            "OIL_WTI": "CL=F",
            "SPY": "SPY",
        }
        saved = None
        last_full = self._last_full_refresh("MACRO")
        if (not full_history and matlab_macro_path.exists() and last_full is not None
                and datetime.now(timezone.utc) - last_full <= timedelta(days=self.FULL_REFRESH_EVERY_DAYS)):
            try:
                saved = pd.read_csv(matlab_macro_path, index_col=0, parse_dates=True)
                saved = saved if len(saved) > 500 and set(tickers) <= set(saved.columns) else None
            except Exception:
                saved = None
        start = (saved.index[-1] - pd.Timedelta(days=self.INCREMENTAL_LOOKBACK_DAYS)).strftime("%Y-%m-%d") if saved is not None else None
        logger.info("Fetching macro indicators (^TNX, ^FVX, DXY, TIP, CL=F, SPY): " + (f"bars since {start}" if start else "full 15 years") + "...")
        dfs = {}
        for name, sym in tickers.items():
            try:
                raw = yf.download(sym, start=start, progress=False) if start else yf.download(sym, period="15y", progress=False)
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

        macro_df = None
        if saved is not None and len(dfs) == len(tickers):
            merged = self._merge_recent(saved, pd.DataFrame(dfs)[list(saved.columns.intersection(list(tickers)))], tolerance=0.001)
            if merged is not None:
                macro_df = merged.ffill()
        if macro_df is None and saved is not None:
            return self.sync_macro_indicators(force_refresh=True, full_history=True)   # the saved history changed: rebuild it
        if macro_df is None:
            macro_df = pd.DataFrame(dfs).ffill().bfill()
            self._record_full_refresh("MACRO")
        macro_df.index.name = "Date"
        macro_df.to_csv(matlab_macro_path)
        macro_df.to_csv(cache_macro_path)
        logger.info(f"Synchronized {len(macro_df)} macro daily bars to {matlab_macro_path}")
        return macro_df

    def get_studio_chart_data(self, asset_id: str, horizon: str = "1y") -> Dict[str, Any]:
        """
        TradingView-grade data preparation:
        1. Full historical OHLCV data.
        2. Computed technical overlays: SMA (20, 50, 200), EMA (12, 26), Bollinger Bands (20, 2), ATR (14).
        3. Oscillators: RSI (14), MACD (12, 26, 9), Volume & Volume SMA.
        4. Forward 21-day Monte Carlo predictive cone (P5-P95, P25-P75, P50).
        5. Top historical analogs projected forward across the next 21 days.
        """
        h = horizon.lower().strip()
        daily_df, asset_info = self.get_asset_data(asset_id)
        if daily_df.empty:
            raise ValueError(f"No price data available for {asset_id}")

        df = daily_df.copy()
        
        # Load exact indicators calculated by make_inputs.m
        json_path = MATLAB_DATA_DIR / f"{asset_id.upper()}_studio_indicators.json"
        if not json_path.exists():
            try:
                from core.export_make_inputs import export_asset_studio_indicators
                export_asset_studio_indicators(asset_id, df)
            except Exception as e:
                logger.warning(f"Could not auto-generate make_inputs dataset for {asset_id}: {e}")

        # The make_inputs file is ~100 MB of JSON (~15 s to parse): read through a binary copy rebuilt when it changes
        make_inputs_matrix = load_studio_indicator_matrix(json_path) if json_path.exists() else None

        # Slice according to the selected horizon, in CALENDAR days: "1 YEAR" is the last 365 days for every asset
        # (it used to be the last 365 bars, i.e. ~17 months of a stock, and the "(1Y)" change covered that span).
        span_days = {
            "7d": 7, "1w": 7, "30d": 30, "1m": 30, "90d": 90, "3m": 90, "180d": 180, "6m": 180,
            "1y": 365, "12m": 365, "3y": 365 * 3, "36m": 365 * 3,
        }.get(h)
        if span_days is None:  # "all"
            sub_df = df
        else:
            sub_df = df[df.index > df.index[-1] - pd.Timedelta(days=span_days)]
            if len(sub_df) < 2:
                sub_df = df.tail(2)
        dates = [d.strftime("%Y-%m-%d") for d in sub_df.index]
        idx_slice = slice(-len(sub_df), None)

        max_price = float(sub_df["Close"].max()) if not sub_df.empty else 1.0
        if max_price <= 0:
            max_price = 1.0

        def _clean_series(s):
            vals = s.iloc[idx_slice].values
            return [None if np.isnan(v) else round(float(v), 5) for v in vals]

        def _history_before(full_df, window_df):
            pre = full_df[full_df.index < window_df.index[0]] if not window_df.empty else full_df.iloc[0:0]

            def col(name):
                if name not in pre.columns:
                    return []
                a = np.round(pre[name].to_numpy(dtype=float), 5)
                return np.where(np.isnan(a), None, a).tolist()

            return {
                "dates": np.datetime_as_string(pre.index.values.astype("datetime64[D]"), unit="D").tolist(),
                "open": col("Open"), "high": col("High"), "low": col("Low"), "close": col("Close"), "volume": col("Volume"),
            }

        def _norm_series(s):
            """Normalize price series by max price of horizon: price / max(price)"""
            vals = s.iloc[idx_slice].values
            return [None if np.isnan(v) else round(float(v) / max_price, 5) for v in vals]

        # Extract and date-align make_inputs indicators
        ind_dict = {}
        n_sub = len(sub_df)
        sub_dates = [d.strftime("%Y-%m-%d") for d in sub_df.index]

        if make_inputs_matrix is not None:
            json_dates, keys, mat = make_inputs_matrix
            row_of = {k: r for r, k in enumerate(keys)}
            date_to_idx = {d: i for i, d in enumerate(json_dates)}
            cols = np.array([date_to_idx.get(dt, -1) for dt in sub_dates], dtype=np.int64)
            hit = cols >= 0
            # bars after the file's last date (today's bar before make_inputs ran) repeat the last value in the window
            tail = (~hit) & np.array([bool(json_dates) and dt > json_dates[-1] for dt in sub_dates], dtype=bool)
            if n_sub:
                tail[0] = False
            block = np.full((len(keys), n_sub), np.nan)
            if hit.any():
                block[:, hit] = mat[:, cols[hit]]
            if tail.any() and hit.any():
                hit_block = block[:, hit]
                fin = np.isfinite(hit_block)
                has = fin.any(axis=1)
                last_idx = hit_block.shape[1] - 1 - np.argmax(fin[:, ::-1], axis=1)
                last_val = np.where(has, hit_block[np.arange(len(keys)), last_idx], np.nan)
                block[:, tail] = last_val[:, None]

            def _out(row):
                return np.where(np.isfinite(row), row, None).tolist()

            for r, k in enumerate(keys):
                # A normalized price-scale indicator is rescaled by this horizon's max price
                if k.endswith("_norm") and k[:-5] in row_of:
                    ind_dict[k] = _out(np.round(block[row_of[k[:-5]]] / max_price, 5))
                else:
                    ind_dict[k] = _out(block[r])

        # Native full-history rolling drawdowns (100% full coverage across ALL bars with zero phase shift)
        if not df.empty and "Close" in df.columns:
            full_close = df["Close"]
            for w in [13, 34, 55, 89, 144, 233, 377]:
                roll_max = full_close.rolling(w, min_periods=1).max()
                dd_w = ((full_close - roll_max) / (roll_max + 1e-10)).iloc[-n_sub:].values
                dd_list = [round(float(v), 5) for v in dd_w]
                ind_dict[f"Drawdown_{w}"] = dd_list
                ind_dict[f"drawdown_{w}"] = dd_list

        # Load latest forward signal & analogs
        from core.pipeline import get_pipeline
        pipeline = get_pipeline()
        sig = pipeline.load_matlab_signal(asset_id, refresh=False)

        forecast_payload = None
        if sig and sig.get("forecast_prices") and sig["forecast_prices"].get("p50"):
            entry_p = sig.get("entry_price") or float(sub_df["Close"].iloc[-1])
            last_dt = sub_df.index[-1]
            # The fan has one point per BAR: weekends and exchange holidays are skipped for every asset but crypto (the
            # Studio used to label the 21 bars with calendar days, so a stock's "+21D" landed ~9 days early).
            from core.horizon import forecast_dates
            fwd_dates = forecast_dates(asset_id, last_dt) or [(last_dt + timedelta(days=i+1)).strftime("%Y-%m-%d") for i in range(21)]
            
            fp = sig["forecast_prices"]
            p5 = [round(float(x), 4) for x in fp.get("p5", [])]
            p25 = [round(float(x), 4) for x in fp.get("p25", [])]
            p50 = [round(float(x), 4) for x in fp.get("p50", [])]
            p75 = [round(float(x), 4) for x in fp.get("p75", [])]
            p95 = [round(float(x), 4) for x in fp.get("p95", [])]

            analogs_list = []
            raw_analogs = sig.get("primary_analogs") or sig.get("analogs") or []
            for idx, an in enumerate(raw_analogs):
                rank = an.get("rank") or an.get("id") or (idx + 1)
                match_dt = an.get("date") or an.get("match_date") or "Historical"
                sim = round(float(an.get("similarity", 0.0)), 3)
                term_ret = round(float(an.get("terminal_return_pct", 0.0)), 2)
                
                # Compute 21-day forward projected price path starting from current entry_p
                traj_raw = []
                if an.get("trajectory") and len(an["trajectory"]) >= 21:
                    traj_raw = [float(x) for x in an["trajectory"][:21]]
                elif an.get("trajectory_returns") and len(an["trajectory_returns"]) > 1:
                    # Index 0 is Day 0 anchor (0.0%), indices 1..21 are 21 forward days percentage returns
                    traj_raw = [round(entry_p * (1.0 + float(r) / 100.0), 4) for r in an["trajectory_returns"][1:22]]
                elif an.get("historical_prices") and len(an["historical_prices"]) > 1:
                    base_p = float(an["historical_prices"][0]) or 1.0
                    traj_raw = [round(entry_p * (float(p) / base_p), 4) for p in an["historical_prices"][1:22]]
                else:
                    traj_raw = [round(entry_p * (1.0 + (term_ret * (d / 21.0)) / 100.0), 4) for d in range(1, 22)]
                
                while len(traj_raw) < 21:
                    traj_raw.append(traj_raw[-1] if traj_raw else entry_p)
                traj_raw = traj_raw[:21]
                
                traj_norm = [round(float(x) / max_price, 5) for x in traj_raw]
                
                analogs_list.append({
                    "id": rank,
                    "rank": rank,
                    "match_date": match_dt,
                    "date": match_dt,
                    "similarity": sim,
                    "terminal_return_pct": term_ret,
                    "direction": an.get("direction", "UP ↗" if term_ret >= 0 else "DOWN ↘"),
                    "trajectory": [round(float(x), 4) for x in traj_raw],
                    "trajectory_norm": traj_norm,
                    "trajectory_returns": an.get("trajectory_returns", []),
                    "historical_prices": an.get("historical_prices", []),
                })

            forecast_payload = {
                "entry_price": round(entry_p, 4),
                "entry_price_norm": round(entry_p / max_price, 5),
                "max_price": round(max_price, 4),
                "forward_dates": fwd_dates,
                "p5": p5,
                "p25": p25,
                "p50": p50,
                "p75": p75,
                "p95": p95,
                "p5_norm": [round(x / max_price, 5) for x in p5],
                "p25_norm": [round(x / max_price, 5) for x in p25],
                "p50_norm": [round(x / max_price, 5) for x in p50],
                "p75_norm": [round(x / max_price, 5) for x in p75],
                "p95_norm": [round(x / max_price, 5) for x in p95],
                "direction": sig.get("direction", "NEUTRAL"),
                "status_badge": sig.get("status_badge", "SAFE"),
                "regime_name": sig.get("regime_name", "Regime 2"),
                "take_profit": sig.get("take_profit"),
                "stop_loss": sig.get("stop_loss"),
                "tp_pct": sig.get("tp_pct"),
                "sl_pct": sig.get("sl_pct"),
                "risk_reward": sig.get("risk_reward"),
                "signal_entry_price": sig.get("entry_price"),
                "signal_date": sig.get("date"),
                "exit_date": sig.get("exit_date"),
                # load_matlab_signal() reports confidence in percent under "confidence" (there is no "confidence_pct")
                "confidence_pct": sig.get("confidence_pct", sig.get("confidence")),
                "agreement_models": sig.get("agreement_models"),
                "analogs": analogs_list,
            }

        return {
            "success": True,
            "asset_id": asset_id,
            "horizon": h,
            "bars_count": len(sub_df),
            "dates": dates,
            "max_price": round(max_price, 4),
            "ohlcv": {
                "open": _clean_series(sub_df["Open"]),
                "high": _clean_series(sub_df["High"]),
                "low": _clean_series(sub_df["Low"]),
                "close": _clean_series(sub_df["Close"]),
                "volume": _clean_series(sub_df["Volume"]),
            },
            "ohlcv_norm": {
                "open": _norm_series(sub_df["Open"]),
                "high": _norm_series(sub_df["High"]),
                "low": _norm_series(sub_df["Low"]),
                "close": _norm_series(sub_df["Close"]),
            },
            "indicators": ind_dict,
            "forecast": forecast_payload,
            # The daily bars BEFORE the window, so the Studio's own indicators (library, pro overlays, EMAs) warm up on
            # the whole history and are already settled on the first visible bar. Empty for "all".
            "history": _history_before(df, sub_df),
        }


