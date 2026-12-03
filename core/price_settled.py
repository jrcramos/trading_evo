"""
Which daily bars of a price file hold their FINAL close (user 2026-11-29: "make sure trade auto closing is done after prices
updates").

The live board writes the forming bar of today into the price files every minute, and that row stays in the file as it was last
written until the next real download replaces it (core/data_engine.py _merge_recent replaces the newest bars). So right after
midnight UTC, or after the app was off at the end of a day, yesterday's row can still carry an intraday price. The journal must
not close a trade at such a row's close (the 21-bar horizon, the evolved strategy's flat / flip, a strategy resize): it waits
until the asset has been downloaded again.

Every real download (Binance, Yahoo, incremental or whole history) stamps the asset in <price dir>/_price_downloads.json. A bar
dated D is settled when the last download came at least SETTLE_MARGIN after D's UTC midnight end, i.e. bars dated before
settled_before(asset) are final. Exchange-traded assets end their day before midnight UTC, so the same rule is safe for them.
Without a stamp (a file never downloaded since this was added) the old rule applies: every bar before today is settled.
"""
from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

LOG_NAME = "_price_downloads.json"
SETTLE_MARGIN = timedelta(minutes=30)   # a source can publish the closed daily bar a few minutes late
_LOCK = threading.Lock()


def record_download(asset_id: str, price_dir: Path, when: Optional[datetime] = None) -> None:
    """Stamp a real download of the asset's daily bars."""
    key = str(asset_id or "").strip().upper()
    if not key:
        return
    path = Path(price_dir) / LOG_NAME
    stamp = (when or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat()
    with _LOCK:
        try:
            log = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        except Exception:
            log = {}
        log[key] = stamp
        try:
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(log, indent=1, sort_keys=True), encoding="utf-8")
            tmp.replace(path)
        except Exception as e:
            logger.warning(f"Could not stamp the {key} price download: {e}")


def last_download(asset_id: str, price_dir: Path) -> Optional[datetime]:
    key = str(asset_id or "").strip().upper()
    try:
        stamp = json.loads((Path(price_dir) / LOG_NAME).read_text(encoding="utf-8")).get(key)
        return datetime.fromisoformat(stamp).astimezone(timezone.utc) if stamp else None
    except Exception:
        return None


def settled_before(asset_id: str, price_dir: Path, now: Optional[datetime] = None) -> str:
    """ISO date: the asset's bars dated BEFORE it hold their final close."""
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    today = now.strftime("%Y-%m-%d")
    got = last_download(asset_id, price_dir)
    if got is None:
        return today
    return min(today, (got - SETTLE_MARGIN).strftime("%Y-%m-%d"))


def parse_dates(col):
    """Dates from the price CSVs: '2024-01-31 00:00:00+00:00' (yfinance) or '31-Jan-2024' (exchange files)."""
    import pandas as pd
    s = col.astype(str).str.strip()
    iso = pd.to_datetime(s.str[:10], format="%Y-%m-%d", errors="coerce")
    dmy = pd.to_datetime(s, format="%d-%b-%Y", errors="coerce")
    return iso.fillna(dmy)
