"""
Trading costs charged to every trade's P&L.

The journal used to book the raw price move: no exchange fee, no slippage, no funding. A trade that "won" 0.2% was a
loss once costs were paid, and a 21-day long on a perpetual pays funding every day. Costs are expressed as a percent of
the position's NOTIONAL (so they are the same on the unleveraged price move and on the leveraged dollar result):

    round-trip cost = 2 x (fee + slippage)  +  funding x days held (longs only)

* fee_pct_per_side       taker fee, charged on entry and on exit               (default 0.05 %)
* slippage_pct_per_side  adverse fill versus the signal / stop price            (default 0.03 %)
* daily_funding_pct      funding paid per day by a LONG; a short is NOT credited, because positive funding is not
                         guaranteed and the point of this module is to avoid flattering the results. This is the CRYPTO
                         rate (default = the app's `daily_funding_rate` setting, 0.03 % a day = Binance's standard
                         0.01 % per 8 hours, about 11 % a year).

Funding differs by asset class. A perpetual on crypto pays the 0.03 % baseline; a long on a stock, index or commodity CFD /
margin account pays financing of roughly the short-term rate plus 2-3 % (about 6-7 % a year, 0.02 % a day), and a currency pair
pays or earns the rate differential (taken as 0.01 % a day, a rough figure). Spot and ETF holders pay none. The non-crypto
numbers are estimates; override any asset with `daily_funding_pct_by_asset` in the `trade_costs` object of
config/app_settings.json, e.g. {"fee_pct_per_side": 0.02, "daily_funding_pct_by_asset": {"GOLD": 0.0, "SP500": 0.0}}.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from core import app_settings

SETTINGS_PATH = app_settings.SETTINGS_PATH
DEFAULTS: Dict[str, float] = {"fee_pct_per_side": 0.05, "slippage_pct_per_side": 0.03, "daily_funding_pct": 0.03}

# Daily funding for non-crypto assets, % of notional per day a LONG is held (the crypto rate is the settings value above).
NON_CRYPTO_FUNDING_PCT: Dict[str, float] = {
    "NVDA": 0.02, "GOOGL": 0.02, "BRK_B": 0.02, "SP500": 0.02, "GOLD": 0.02, "JPY_USD": 0.01,
    "WTOIL": 0.02, "US10Y": 0.02, "EUR_USD": 0.01, "COPPER": 0.02, "NIKKEI": 0.02, "NASDAQ": 0.02,
    "INTEL": 0.02, "KR200": 0.02, "AAPL": 0.02, "AMD": 0.02, "META": 0.02, "SAMSUNG": 0.02,     # 2026-11-21
}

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


def daily_funding_pct(asset_id: Optional[str] = None) -> float:
    """Funding a LONG pays per day on this asset, in percent of notional (see the module docstring)."""
    base = get_costs()["daily_funding_pct"]
    if OVERRIDE is not None or not asset_id:
        return base
    aid = str(asset_id).strip().upper()
    custom = (_settings().get("trade_costs") or {}).get("daily_funding_pct_by_asset") or {}
    try:
        if aid in custom:
            return max(0.0, float(custom[aid]))
    except (TypeError, ValueError):
        pass
    return NON_CRYPTO_FUNDING_PCT.get(aid, base)


def round_trip_pct(direction: str, days_held: float, costs: Optional[Dict[str, float]] = None,
                   asset_id: Optional[str] = None) -> float:
    """Total cost, in percent of notional, of opening and closing a position held for `days_held` calendar days."""
    c = costs or get_costs()
    if costs is None and asset_id:
        c = {**c, "daily_funding_pct": daily_funding_pct(asset_id)}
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
