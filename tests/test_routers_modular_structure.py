"""
Unit tests verifying the modular router architecture of the Evo Trading Hub.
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
    AssetCreateRequest,
    SettingsUpdateRequest,
    WebhookTestRequest,
)
from api.context import get_pipeline
from api.routers.auth import router as auth_router
from api.routers.system import router as system_router
from api.routers.market import router as market_router
from api.routers.pipeline import router as pipeline_router
from api.routers.journal import router as journal_router
from api.routers.websockets import router as websockets_router


def test_backward_compatibility_exports():
    """Verifies that api.app re-exports all singletons and schemas expected by consumers."""
    assert app is not None
    assert pipeline is not None
    assert pipeline is get_pipeline()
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
        "/api/pipeline/run-all",
        "/api/jobs/start",
        "/api/jobs/active",
        "/api/jobs/{job_id}",
        "/api/journal",
        "/api/journal/reconcile",
        "/api/performance",
        "/api/evo/explain",
        "/api/evo/{asset_id}/chart.png",
        "/ws/live-quotes",
        "/ws/pipeline",
    ]
    
    for path in expected_paths:
        assert path in route_paths, f"Expected route path '{path}' missing from app.routes"
