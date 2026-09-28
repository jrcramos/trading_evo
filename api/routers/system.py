"""
OmniKNN API - System, Scheduler & Settings Router
Provides health checks, system metadata, scheduler telemetry, and settings management.
"""

from pathlib import Path
from typing import Any, Dict

from fastapi import APIRouter, Request

from api.context import pipeline
from api.schemas import SettingsUpdateRequest, WebhookTestRequest
from core.data_engine import load_assets_registry

router = APIRouter(prefix="/api", tags=["System & Orchestration"])

MATLAB_DIR = Path(__file__).resolve().parent.parent.parent / "matlab_engine"


@router.get("/status")
def get_status() -> Dict[str, Any]:
    """Returns hub system status, engine version, and cached model counts."""
    assets = load_assets_registry()
    mat_models = list((MATLAB_DIR / "data").glob("*_knn_model.mat")) + list(MATLAB_DIR.glob("knn_model.mat"))
    sched_status = pipeline.scheduler.get_status() if pipeline.scheduler else {"scheduler_active": False}
    return {
        "status": "ONLINE",
        "name": "OmniKNN Trading Prediction Hub",
        "version": "2.0.0",
        "engine": "MATLAB R2025b (Native Quantitative Core)",
        "tracked_assets_count": len(assets),
        "models_cached": len(mat_models),
        "scheduler": sched_status,
    }


@router.get("/scheduler/status")
def get_scheduler_status_endpoint() -> Dict[str, Any]:
    """Returns real-time status of the daily automated background scheduler and trade monitor."""
    if pipeline.scheduler:
        return {"success": True, "scheduler": pipeline.scheduler.get_status()}
    return {"success": False, "error": "Scheduler not initialized"}


@router.post("/scheduler/trade-monitor")
def trigger_trade_monitor_endpoint() -> Dict[str, Any]:
    """Manually triggers an immediate trade lifecycle monitoring & reconciliation cycle."""
    if pipeline.scheduler:
        res = pipeline.scheduler.trigger_trade_monitor_now()
        return res
    return {"success": False, "error": "Scheduler not initialized"}


@router.get("/settings")
def get_settings(request: Request) -> Dict[str, Any]:
    """Retrieves current application settings (masks API key for non-local callers)."""
    settings_copy = dict(pipeline.settings)
    client_ip = request.client.host if request.client else ""
    if client_ip not in ("127.0.0.1", "::1", "localhost", "testclient"):
        if "api_key" in settings_copy:
            k = str(settings_copy["api_key"])
            settings_copy["api_key"] = f"{k[:6]}...{k[-4:]}" if len(k) > 10 else "***"
    return {"settings": settings_copy}


@router.post("/settings")
def update_settings(req: SettingsUpdateRequest) -> Dict[str, Any]:
    """Updates application settings and synchronizes with MATLAB environment."""
    updates = req.model_dump(exclude_unset=True)
    pipeline.save_settings(updates)
    return {"success": True, "settings": pipeline.settings}


@router.post("/settings/test-webhook")
def test_discord_webhook(req: WebhookTestRequest) -> Dict[str, Any]:
    """Tests a Discord webhook URL."""
    res = pipeline.notifier.test_connection(req.webhook_url)
    return res
