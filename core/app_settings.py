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

logger = logging.getLogger("OmniKNN-Settings")

ROOT = Path(__file__).resolve().parent.parent
SETTINGS_PATH = ROOT / "config" / "app_settings.json"
ASSETS_PATH = ROOT / "config" / "assets.json"

DEFAULTS: Dict[str, Any] = {
    "capital": 1000.0,
    "default_leverage": 3,
    "discord_webhook_url": "",
    "discord_active_signals_webhook_url": "",
    "discord_closed_signals_webhook_url": "",
    "discord_bot_name": "OmniKNN Trading Hub",
    "discord_avatar_url": "",
    "auto_run_enabled": False,
    "auto_run_time": "18:00",
    "trade_monitor_enabled": True,
    "trade_monitor_interval_minutes": 30,
    "auto_backup_enabled": True,
    "auto_backup_type": "essential",
    "auto_backup_keep_count": 14,
    "auto_backup_on_job_complete": True,
    "min_risk_reward": 1.2,
    "risk_per_trade_pct": 2.0,
    # Position size printed on every card: margin as % of capital (crypto separately). 2026-10-12, user's choice.
    "margin_pct_per_trade": 30.0,
    "crypto_margin_pct_per_trade": 10.0,
    # Trend-aligned sizing (2026-10-12, user's choice; core/trend_sizing.py): margin x trend_size_up when the call goes with the
    # 200-day trend, x trend_size_down against it. Same calls, only the size changes.
    "trend_sizing_enabled": True,
    "trend_size_up": 1.5,
    "trend_size_down": 0.5,
    # 200-day trend filter (core/pipeline.py::_apply_trend_filter): a LONG whose last closed close is below its 200-day average becomes
    # no trade. Was a hidden saved setting (on since 2026-10-04) until 2026-10-26; web Settings switch since then.
    "trend_filter_enabled": False,
    # Stacking limits (core/risk_limits.py): correlated assets count as one bet.
    "max_open_per_cluster": 2,
    # Shorts: "probe" sizes every
    # SHORT whose walk-forward edge is unproven at `short_probe_scale` of its normal size, "off" abstains, and
    # "normal" leaves the sizing untouched.
    "shorts_mode": "probe",
    "short_probe_scale": 0.5,
    # The 7 KNNs (daily, weekly, 2- to 6-bar): the fan's mean, median and P5-P95 are their average, and a
    # LONG / SHORT needs all seven to agree. Both are written to matlab_engine/data/fan_settings.json before every MATLAB run.
    "timescale_fan_enabled": True,
    "timescale_agreement_gate": True,
    # How many of the 7 KNNs must point the same way as the call (4-7). 6 since 2026-10-19: walk-forward history showed the 6-of-7 calls
    # earn the same as the 7-of-7 ones with 1.8x as many trades. Written to each asset's gate file by core/gate_tuner.py.
    "timescale_min_agree": 6,
    # Minimum risk:reward of a fan-bracket trade (take-profit fan P95 / stop fan P5); written to fan_settings.json as min_rr.
    "fan_min_risk_reward": 1.0,
    # Take-profit cap of a fan-bracket trade in % from the entry (0 = off); written to fan_settings.json as tp_cap_pct.
    # Default off since 2026-10-23: with the +5% cap the replay won 54-80% of trades yet lost money (average loss 2-4x the average win); without it, better on both the validation and the test years.
    "take_profit_cap_pct": 0.0,
    # Per-asset tuned gates (core/gate_tuner.py, refreshed by every Scenario 2); written to fan_settings.json as tuned_gates.
    "tuned_gates_enabled": True,
    # Trade module (2026-11-10, core/evo_strategy.py): "knn" = the KNN's calls decide the trades (as before); "evo" = for the assets in
    # evo_assets the asset's evolved strategy decides direction and size, and the KNN only draws its ranges. Assets not in the list
    # stay on the KNN. Default: nothing changes until the user switches it on.
    "trade_module": "knn",
    "evo_assets": [],
    # The assets the user really trades (2026-11-21, Settings "Currently trading"). Only these run in the daily Scenario 1 (the
    # scheduled run and "run all"), open journal trades and post to Discord. None = every registered asset (the old behaviour).
    "traded_assets": None,
    # Dollars every traded asset gets on its own (2026-11-21, user: "always assume I have $100 for it"). Every card's dollar figure is
    # on this; the % figures are % of it, so the user scales by hand. `capital` stays the total for the Portfolio tab / allocation.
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
