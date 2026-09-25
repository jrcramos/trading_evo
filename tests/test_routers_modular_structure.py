"""
Unit tests verifying the modular router architecture of OmniKNN.
Validates that routers are decoupled, routes are registered, and backward compatibility is preserved.
"""

from pathlib import Path
import sys

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import pytest
from fastapi.testclient import TestClient

from api.app import (
    app,
    pipeline,
    analog_engine,
    AssetCreateRequest,
    SettingsUpdateRequest,
    WebhookTestRequest,
)
from api.context import get_pipeline, get_analog_engine
from api.routers.auth import router as auth_router
from api.routers.system import router as system_router
from api.routers.market import router as market_router
from api.routers.pipeline import router as pipeline_router
from api.routers.journal import router as journal_router
from api.routers.analogs_export import router as analogs_export_router
from api.routers.predict import router as predict_router
from api.routers.websockets import router as websockets_router


def test_backward_compatibility_exports():
    """Verifies that api.app re-exports all singletons and schemas expected by consumers."""
    assert app is not None
    assert pipeline is not None
    assert analog_engine is not None
    assert pipeline is get_pipeline()
    assert analog_engine is get_analog_engine()
    assert AssetCreateRequest is not None
    assert SettingsUpdateRequest is not None
    assert WebhookTestRequest is not None


def test_routers_registered():
    """Verifies that all domain routers are mounted on the FastAPI app."""
    router_tags = {tag for r in app.routes if hasattr(r, "tags") for tag in (r.tags or [])}
    expected_http_tags = {
        "Authentication & Security",
        "System & Orchestration",
        "Market Data & Assets",
        "Pipeline & Execution Engine",
        "Trade Journal & Performance Analytics",
        "Analog Search & ML Training Export",
        "External Prediction API & TimesFM",
    }
    for tag in expected_http_tags:
        assert tag in router_tags, f"Expected tag '{tag}' not found in registered app routes"

    # Verify WebSocket routes specifically
    ws_paths = {r.path for r in app.routes if hasattr(r, "path") and r.path.startswith("/ws/")}
    assert "/ws/live-quotes" in ws_paths
    assert "/ws/pipeline" in ws_paths



def test_core_route_paths_exist():
    """Verifies that critical REST and WebSocket paths exist on the application."""
    route_paths = {r.path for r in app.routes if hasattr(r, "path")}
    
    expected_paths = [
        "/api/status",
        "/api/scheduler/status",
        "/api/settings",
        "/api/auth/token",
        "/api/auth/verify",
        "/api/auth/regenerate-key",
        "/api/assets",
        "/api/assets/{asset_id}",
        "/api/assets/{asset_id}/history",
        "/api/assets/{asset_id}/studio",
        "/api/studio/indicators/catalog",
        "/api/live-prices",
        "/api/pipeline/run/{asset_id}",
        "/api/pipeline/optimize/{asset_id}",
        "/api/pipeline/run-all",
        "/api/jobs/start",
        "/api/jobs/active",
        "/api/jobs/{job_id}",
        "/api/backtest/{asset_id}",
        "/api/journal",
        "/api/journal/reconcile",
        "/api/performance",
        "/api/analogs/{asset_id}/current",
        "/api/analogs/{asset_id}/history",
        "/api/export/{asset_id}/training-dataset",
        "/api/v1/predict/{asset_id}",
        "/api/v1/predict/{asset_id}/range",
        "/api/v1/predict/{asset_id}/latest",
        "/api/v1/predict/{asset_id}/hybrid",
        "/api/timesfm/{asset_id}/forecast",
        "/api/v1/assets",
        "/api/v1/schema",
        "/ws/live-quotes",
        "/ws/pipeline",
    ]
    
    for path in expected_paths:
        assert path in route_paths, f"Expected route path '{path}' missing from app.routes"
