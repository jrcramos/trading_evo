"""
The app's settings in one place: config/app_settings.json (git-ignored, written by the Settings page) over DEFAULTS, and the asset list
from config/assets.json.

Every module that needs a setting reads it here (2026-10-23). Before, several modules read the JSON with defaults of their own, and they
disagreed: the default leverage was 3 in the app, 4 in the gate tuner and 5 in MATLAB; the take-profit cap default lived in six places.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("Evo-Settings")

ROOT = Path(__file__).resolve().parent.parent
SETTINGS_PATH = ROOT / "config" / "app_settings.json"
ASSETS_PATH = ROOT / "config" / "assets.json"

DEFAULTS: Dict[str, Any] = {
    "capital": 1000.0,
    "default_leverage": 3,
    "discord_webhook_url": "",
    "discord_active_signals_webhook_url": "",
    "discord_closed_signals_webhook_url": "",
    "discord_bot_name": "Evo Trading Hub",
    "discord_avatar_url": "",
    "auto_run_enabled": False,
    "auto_run_time": "18:00",
    "trade_monitor_enabled": True,
    "trade_monitor_interval_minutes": 30,
    "auto_backup_enabled": True,
    "auto_backup_type": "essential",
    "auto_backup_keep_count": 14,
    "auto_backup_on_job_complete": True,
    # The assets the user really trades (2026-11-21, Settings "Currently trading"). Only these run in the daily Scenario 1 (the
    # scheduled run and "run all"), open journal trades and post to Discord. None = every registered asset (the old behaviour).
    "traded_assets": None,
    # Dollars every traded asset gets on its own (2026-11-21, user: "always assume I have $100 for it"). Every card's dollar figure is
    # on this; the % figures are % of it, so the user scales by hand. `capital` stays the total of the account.
    "capital_per_asset": 100.0,
    # Lowest leverage the exchange lets you set (Hyperliquid: 2x up; user 2026-11-21: "long at 1x does not exist"). A smaller
    # position is placed at this leverage with extra isolated margin, so it is backed exactly as at 1x.
    "min_exchange_leverage": 2,
}


def read_saved(path: Optional[Path] = None) -> Dict[str, Any]:
    """The saved settings exactly as stored (no defaults); {} when the file is missing or unreadable."""
    p = Path(path or SETTINGS_PATH)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        logger.warning(f"Cannot read {p.name} ({e}); using the defaults")
        return {}


def load(path: Optional[Path] = None) -> Dict[str, Any]:
    """The saved settings over DEFAULTS."""
    return {**DEFAULTS, **read_saved(path)}


def traded_assets(settings: Optional[Dict[str, Any]] = None) -> List[str]:
    """The assets the user trades (Settings 'traded_assets'), in registry order; every registered asset when nothing is picked."""
    s = settings if settings is not None else load()
    reg = asset_ids()
    pick = s.get("traded_assets")
    if pick is None:
        return reg
    on = {str(a).strip().upper() for a in pick}
    return [a for a in reg if a in on]


def is_traded(asset: str, settings: Optional[Dict[str, Any]] = None) -> bool:
    """Nothing picked = every asset is traded (the old behaviour), registered or not."""
    s = settings if settings is not None else load()
    pick = s.get("traded_assets")
    if pick is None:
        return True
    return str(asset or "").strip().upper() in {str(a).strip().upper() for a in pick}


def asset_capital(settings: Optional[Dict[str, Any]] = None) -> float:
    """The dollars one traded asset is sized on (Settings 'capital_per_asset', $100)."""
    s = settings if settings is not None else load()
    try:
        v = float(s.get("capital_per_asset") or 0.0)
    except (TypeError, ValueError):
        v = 0.0
    return v if v > 0 else float(DEFAULTS["capital_per_asset"])


def min_leverage(settings: Optional[Dict[str, Any]] = None) -> int:
    """The lowest leverage the exchange accepts (Settings 'min_exchange_leverage', 2)."""
    s = settings if settings is not None else load()
    try:
        return max(1, int(s.get("min_exchange_leverage") or DEFAULTS["min_exchange_leverage"]))
    except (TypeError, ValueError):
        return int(DEFAULTS["min_exchange_leverage"])


def asset_ids(path: Optional[Path] = None) -> List[str]:
    """The registered assets (config/assets.json), in registry order."""
    p = Path(path or ASSETS_PATH)
    try:
        return [str(a["id"]).upper() for a in json.loads(p.read_text(encoding="utf-8")).get("assets", []) if a.get("id")]
    except Exception as e:
        logger.warning(f"Cannot read {p.name} ({e}); no assets")
        return []
