"""
Trading costs charged to every trade's P&L.

The journal used to book the raw price move: no exchange fee, no slippage, no funding. A trade that "won" 0.2% was a
loss once costs were paid, and a 21-day long on a perpetual pays funding every day. Costs are expressed as a percent of
the position's NOTIONAL (so they are the same on the unleveraged price move and on the leveraged dollar result):

    round-trip cost = 2 x (fee + slippage)  +  funding x days held (longs only)

* fee_pct_per_side       taker fee, charged on entry and on exit               (default 0.05 %)
* slippage_pct_per_side  adverse fill versus the signal / stop price            (default 0.03 %)
* daily_funding_pct      funding paid per day by a LONG; a short is NOT credited, because positive funding is not
                         guaranteed and the point of this module is to avoid flattering the results   (default = the
                         app's `daily_funding_rate` setting, 0.03 %)

The defaults are the same for every asset class: the app sizes every asset as a leveraged perpetual-style position
(core/allocation.py, matlab_engine/trade_signal.m), so one cost model keeps assets comparable. Override with a `trade_costs`
object in config/app_settings.json, e.g. {"fee_pct_per_side": 0.02, "slippage_pct_per_side": 0.01, "daily_funding_pct": 0.01}.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

SETTINGS_PATH = Path(__file__).resolve().parent.parent / "config" / "app_settings.json"
DEFAULTS: Dict[str, float] = {"fee_pct_per_side": 0.05, "slippage_pct_per_side": 0.03, "daily_funding_pct": 0.03}

# Tests set this to {"fee_pct_per_side": 0, ...} to get raw price moves; None means "read the settings file".
OVERRIDE: Optional[Dict[str, float]] = None


_CACHE: Dict[str, Any] = {"mtime": None, "data": {}}


def _settings() -> Dict[str, Any]:
    """The settings file, re-read only when it changes (it is consulted once per trade record)."""
    try:
        mtime = SETTINGS_PATH.stat().st_mtime
        if _CACHE["mtime"] != mtime:
            _CACHE["data"], _CACHE["mtime"] = json.loads(SETTINGS_PATH.read_text(encoding="utf-8")), mtime
        return _CACHE["data"]
    except Exception:
        return {}


def get_costs() -> Dict[str, float]:
    if OVERRIDE is not None:
        return dict(OVERRIDE)
    s = _settings()
    out = dict(DEFAULTS)
    try:
        if s.get("daily_funding_rate") is not None:
            out["daily_funding_pct"] = float(s["daily_funding_rate"])
    except (TypeError, ValueError):
        pass
    for k, v in (s.get("trade_costs") or {}).items():
        if k in out:
            try:
                out[k] = max(0.0, float(v))
            except (TypeError, ValueError):
                pass
    return out


def round_trip_pct(direction: str, days_held: float, costs: Optional[Dict[str, float]] = None) -> float:
    """Total cost, in percent of notional, of opening and closing a position held for `days_held` calendar days."""
    c = costs or get_costs()
    days = max(float(days_held or 0.0), 0.0)
    cost = 2.0 * (c["fee_pct_per_side"] + c["slippage_pct_per_side"])
    if str(direction).upper() == "LONG":
        cost += c["daily_funding_pct"] * days
    return cost


def days_between(start: str, end: str) -> float:
    """Calendar days from `start` to `end` (ISO dates); 0 when either is unreadable."""
    try:
        from datetime import datetime

        return float(max((datetime.strptime(str(end)[:10], "%Y-%m-%d") - datetime.strptime(str(start)[:10], "%Y-%m-%d")).days, 0))
    except (TypeError, ValueError):
        return 0.0
