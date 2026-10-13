"""
OmniKNN API - Pydantic Request & Response Schemas
Provides validated models for asset management, configuration updates, and webhooks.
"""

from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class AssetCreateRequest(BaseModel):
    id: str
    name: str
    symbol: str
    category: str = "Custom"
    fallback_symbol: Optional[str] = None
    default_leverage: float = 2.0
    tick_decimals: int = 2


class DiscordChannel(BaseModel):
    """One Discord webhook and what it is used for.
    purposes: any of "all_signals" (every card incl. abstain), "active_signals" (LONG/SHORT entries only),
    "closed_trades" (TP / SL / horizon settlements)."""
    id: Optional[str] = None
    name: str = ""
    webhook_url: str = ""
    purposes: List[str] = []
    enabled: bool = True


class SettingsUpdateRequest(BaseModel):
    capital: Optional[float] = None
    default_leverage: Optional[float] = None
    risk_per_trade_pct: Optional[float] = None
    margin_pct_per_trade: Optional[float] = Field(None, gt=0, le=100)          # card position size: margin as % of capital
    crypto_margin_pct_per_trade: Optional[float] = Field(None, gt=0, le=100)   # the same for BTC / ETH
    trend_sizing_enabled: Optional[bool] = None         # margin x trend_size_up with the 200-day trend, x trend_size_down against it
    trend_size_up: Optional[float] = Field(None, gt=0, le=3)
    trend_size_down: Optional[float] = Field(None, gt=0, le=3)
    training_method: Optional[Literal["holdout_years", "latest_window"]] = None   # Scenario 2: tune on all years except held-out ones
    training_test_years: Optional[List[int]] = None
    training_validation_years: Optional[List[int]] = None
    min_risk_reward: Optional[float] = None
    max_open_per_cluster: Optional[int] = Field(None, ge=1, le=10)
    shorts_mode: Optional[Literal["probe", "off", "normal"]] = None
    short_probe_scale: Optional[float] = Field(None, ge=0.05, le=1.0)
    timescale_fan_enabled: Optional[bool] = None        # fan = average of the 7 KNNs (else mixture-of-experts band + daily KNN median)
    timescale_agreement_gate: Optional[bool] = None     # a LONG / SHORT needs all 7 KNNs to point the same way
    fan_min_risk_reward: Optional[float] = Field(None, ge=0.1, le=5.0)  # minimum risk:reward of a fan-bracket trade
    take_profit_cap_pct: Optional[float] = Field(None, ge=0.0, le=100.0)  # fan-bracket take-profit cap, % from entry (0 = off)
    tuned_gates_enabled: Optional[bool] = None          # per-asset tuned gates from Scenario 2 (core/gate_tuner.py)
    discord_channels: Optional[List[DiscordChannel]] = None
    discord_webhook_url: Optional[str] = None
    discord_active_signals_webhook_url: Optional[str] = None
    discord_closed_signals_webhook_url: Optional[str] = None
    discord_bot_name: Optional[str] = None
    discord_avatar_url: Optional[str] = None
    auto_run_enabled: Optional[bool] = None
    auto_run_time: Optional[str] = None
    trade_monitor_enabled: Optional[bool] = None
    trade_monitor_interval_minutes: Optional[int] = None
    api_key: Optional[str] = None


class WebhookTestRequest(BaseModel):
    webhook_url: str


class BackupCreateRequest(BaseModel):
    backup_type: str = "essential"  # "essential", "full", "models"
    asset_id: Optional[str] = None
    note: Optional[str] = ""


class BackupRestoreRequest(BaseModel):
    filename: str
    safety_snapshot: bool = True

