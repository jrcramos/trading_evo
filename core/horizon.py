"""
Trade horizon in BARS, not calendar days.

The KNN forecasts and every accuracy figure in the playbook use a 21-BAR horizon: 21 rows of the daily price files. For
crypto (24/7) a bar is a calendar day, so 21 bars = 21 days. For equities, indices, gold and FX the price files skip
weekends, so 21 bars is about 29 calendar days. The journal used to close every trade after 21 CALENDAR days, i.e. after
roughly 15 bars for those assets: the target and the stop were judged over a shorter window than the one the model was
validated on. This module gives one definition of "21 bars later" that the signal builder, the journal and the
dashboard all share.

US exchange holidays for 2026-2027 are skipped (they match the days missing from the price files: Juneteenth,
Independence Day observed, Labor Day, ...). After 2027 the list runs out and holidays are ignored, which makes the computed
exit at most a bar early; the journal closes on the first real bar on or after the computed date, so a trade is never
closed before its 21st bar.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import List, Optional, Union

import numpy as np

HORIZON_BARS = 21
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


def horizon_exit_date(asset_id: str, start: DateLike, bars: int = HORIZON_BARS) -> Optional[str]:
    """
    Date `bars` bars after the bar the entry price belongs to. A start date that falls on a weekend refers to the last
    completed bar (Friday's close), so it is rolled back before counting.
    """
    d = _to_date(start)
    if d is None:
        return None
    if trades_every_day(asset_id):
        return (d + timedelta(days=bars)).isoformat()
    return str(np.busday_offset(np.datetime64(d), bars, roll="backward", holidays=HOLIDAYS))


def forecast_dates(asset_id: str, start: DateLike, n: int = HORIZON_BARS) -> List[str]:
    """The n bar dates that follow `start` (weekends skipped for non-crypto assets)."""
    d = _to_date(start)
    if d is None:
        return []
    if trades_every_day(asset_id):
        return [(d + timedelta(days=i + 1)).isoformat() for i in range(n)]
    base = np.datetime64(d)
    base = np.busday_offset(base, 0, roll="backward", holidays=HOLIDAYS)
    return [str(np.busday_offset(base, i + 1, holidays=HOLIDAYS)) for i in range(n)]


def bars_elapsed(asset_id: str, start: DateLike, today: Optional[DateLike] = None) -> int:
    """Bars completed since `start` (at least 1, at most HORIZON_BARS), for the 'Day n/21' display."""
    s = _to_date(start)
    t = _to_date(today) if today is not None else datetime.now(timezone.utc).date()
    if s is None or t is None:
        return 1
    if trades_every_day(asset_id):
        n = (t - s).days
    else:
        first = np.busday_offset(np.datetime64(s), 0, roll="backward", holidays=HOLIDAYS)
        n = int(np.busday_count(np.datetime64(first), np.datetime64(t), holidays=HOLIDAYS))
    return max(1, min(n, HORIZON_BARS))
