"""
Bars, not calendar days: crypto has a bar every calendar day, the other assets skip weekends and US exchange holidays (2026-2027
listed; after that holidays are ignored). Used for the "bars held" figure of an open trade.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Optional, Union

import numpy as np

# Full-day NYSE closures (Juneteenth / Independence Day / Christmas use the observed weekday).
HOLIDAYS = (
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19", "2026-07-03", "2026-09-07",
    "2026-11-26", "2026-12-25",
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18", "2027-07-05", "2027-09-06",
    "2027-11-25", "2027-12-24",
)
_ALWAYS_OPEN = {"BTC", "ETH", "SOL", "BTCUSDT", "ETHUSDT"}

DateLike = Union[str, date, datetime]


def _to_date(d: DateLike) -> Optional[date]:
    if isinstance(d, datetime):
        return d.date()
    if isinstance(d, date):
        return d
    try:
        return datetime.strptime(str(d)[:10], "%Y-%m-%d").date()
    except (TypeError, ValueError):
        return None


def trades_every_day(asset_id: str) -> bool:
    """True for assets whose price file has a bar for every calendar day (crypto)."""
    aid = str(asset_id or "").strip().upper()
    if aid in _ALWAYS_OPEN:
        return True
    try:
        from core.data_engine import get_asset_by_id

        return str((get_asset_by_id(aid) or {}).get("category", "")).strip().lower() == "crypto"
    except Exception:
        return False


def bars_elapsed(asset_id: str, start: DateLike, today: Optional[DateLike] = None) -> int:
    """Bars completed since `start` (at least 1)."""
    s = _to_date(start)
    t = _to_date(today) if today is not None else datetime.now(timezone.utc).date()
    if s is None or t is None:
        return 1
    if trades_every_day(asset_id):
        n = (t - s).days
    else:
        first = np.busday_offset(np.datetime64(s), 0, roll="backward", holidays=HOLIDAYS)
        n = int(np.busday_count(np.datetime64(first), np.datetime64(t), holidays=HOLIDAYS))
    return max(1, n)
