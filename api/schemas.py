"""
Evo Trading Hub API - Pydantic Request & Response Schemas
Provides validated models for asset management, configuration updates, and webhooks.
"""

from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class AssetCreateRequest(BaseModel):
    # The id becomes part of file names (<ID>_1d.csv, <ID>_last_signal.json ...) and MATLAB calls: letters, digits and
    # "_" only (BRK_B, EUR_USD); an empty id or one with "/" or ".." used to be accepted.
    id: str = Field(..., pattern=r"^\s*[A-Za-z0-9_]{1,24}\s*$")
    name: str = Field(..., min_length=1)
    symbol: str = Field(..., min_length=1)
    category: str = "Custom"
    fallback_symbol: Optional[str] = None
    default_leverage: float = Field(2.0, ge=1, le=50)
    tick_decimals: int = Field(2, ge=0, le=10)


class DiscordChannel(BaseModel):
    """One Discord webhook and what it is used for.
    purposes: any of "all_signals" (every card incl. abstain), "active_signals" (LONG/SHORT entries only),
    "closed_trades" (closed trades: stop, flat / flip, by hand)."""
    id: Optional[str] = None
    name: str = ""
    webhook_url: str = ""
    purposes: List[str] = []
    enabled: bool = True


class SettingsUpdateRequest(BaseModel):
    # Bounded so a typo cannot reach the engine (leverage 0 is a division by zero in the liquidation price)
    capital: Optional[float] = Field(None, gt=0)
    default_leverage: Optional[float] = Field(None, ge=1, le=50)
    traded_assets: Optional[List[str]] = Field(None, max_length=64)  # Currently trading: only these run in the daily Scenario 1
    capital_per_asset: Optional[float] = Field(None, gt=0, le=1e9)   # dollars every traded asset is sized on ($100)
    min_exchange_leverage: Optional[int] = Field(None, ge=1, le=10)  # lowest leverage the exchange accepts (Hyperliquid 2x)
    discord_channels: Optional[List[DiscordChannel]] = None
    discord_webhook_url: Optional[str] = None
    discord_active_signals_webhook_url: Optional[str] = None
    discord_closed_signals_webhook_url: Optional[str] = None
    discord_bot_name: Optional[str] = None
    discord_avatar_url: Optional[str] = None
    auto_run_enabled: Optional[bool] = None
    auto_run_time: Optional[str] = Field(None, pattern=r"^([01]?\d|2[0-3]):[0-5]\d$")   # HH:MM, UTC
    trade_monitor_enabled: Optional[bool] = None
    trade_monitor_interval_minutes: Optional[int] = Field(None, ge=1, le=1440)
    auto_backup_enabled: Optional[bool] = None
    auto_backup_type: Optional[Literal["essential", "full", "models"]] = None
    auto_backup_keep_count: Optional[int] = Field(None, ge=1, le=365)
    auto_backup_on_job_complete: Optional[bool] = None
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

