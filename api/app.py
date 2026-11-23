"""
OmniKNN Trading Hub - FastAPI Backend Server
Modular Application Factory & Service Orchestrator.
Mounts security middleware, real-time WebSocket channels, and domain routers.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from api.context import analog_engine, pipeline, timesfm_engine
from api.routers.analogs_export import router as analogs_export_router
from api.routers.auth import router as auth_router
from api.routers.backups import router as backups_router
from api.routers.hub_extras import router as hub_extras_router
from api.routers.journal import router as journal_router
from api.routers.market import router as market_router
from api.routers.moe import router as moe_router
from api.routers.pipeline import router as pipeline_router
from api.routers.portfolio import router as portfolio_router
from api.routers.predict import router as predict_router
from api.routers.system import router as system_router
from api.routers.websockets import router as websockets_router
from api.schemas import AssetCreateRequest, SettingsUpdateRequest, WebhookTestRequest
from api.websockets import websocket_manager

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logging.getLogger("yfinance").setLevel(logging.CRITICAL)
logger = logging.getLogger("OmniKNN-API")

# Windows CPython asyncio fix: silence harmless WinError 10054 when browser tabs close or refresh
if sys.platform.startswith("win"):
    try:
        from asyncio.proactor_events import _ProactorBasePipeTransport
        _orig_call_connection_lost = _ProactorBasePipeTransport._call_connection_lost

        def _safe_call_connection_lost(self, exc):
            try:
                _orig_call_connection_lost(self, exc)
            except (ConnectionResetError, BrokenPipeError, OSError):
                if hasattr(self, "_sock") and self._sock is not None:
                    try:
                        self._sock.close()
                    except Exception:
                        pass
                    self._sock = None
                if hasattr(self, "_server") and self._server is not None:
                    try:
                        self._server._detach()
                    except Exception:
                        pass
                    self._server = None
                self._called_connection_lost = True

        _ProactorBasePipeTransport._call_connection_lost = _safe_call_connection_lost
    except Exception:
        pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Modern FastAPI lifespan context manager for startup and shutdown hooks."""
    try:
        loop = asyncio.get_running_loop()

        def _silence_winerror_10054(l, context):
            exc = context.get("exception")
            if isinstance(exc, (ConnectionResetError, BrokenPipeError)) or (
                isinstance(exc, OSError) and getattr(exc, "winerror", None) in (10054, 10053, 10038)
            ):
                return
            l.default_exception_handler(context)

        loop.set_exception_handler(_silence_winerror_10054)
    except Exception:
        pass

    websocket_manager.initialize(pipeline)
    logger.info("OmniKNN WebSocket Manager initialized on server startup.")
    if os.environ.get("OMNIKNN_READINGS_REFRESH") == "1":  # set by run_hub.py; tests never refresh the real readings
        pipeline.readings_refresh_enabled = True
        pipeline.start_readings_refresh()
        pipeline.start_card_warmer()    # every card built in the background, so the Market Matrix loads at once (2026-11-23)
    yield
    logger.info("OmniKNN Server shutting down gracefully.")


app = FastAPI(
    title="OmniKNN Trading Prediction Hub",
    description="Institutional-grade regime-conditional KNN analog forecasting and orchestration hub",
    version="2.0.0",
    lifespan=lifespan,
)

# --- CORS Configuration ---
DEFAULT_ALLOWED_ORIGINS = [
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]
custom_origins_env = os.getenv("OMNIKNN_ALLOWED_ORIGINS", os.getenv("CORS_ORIGINS", ""))
custom_origins = [o.strip() for o in custom_origins_env.split(",") if o.strip()]
configured_origins = list(set(DEFAULT_ALLOWED_ORIGINS + custom_origins))

app.add_middleware(
    CORSMiddleware,
    allow_origins=configured_origins,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "PUT", "PATCH", "OPTIONS", "HEAD"],
    allow_headers=["*"],
)


# --- Host header check (DNS-rebinding guard) ---
# The hub listens on 127.0.0.1 only and hands its API key to any loopback caller (/api/auth/token). A web page on
# another site could re-point its own domain at 127.0.0.1 (DNS rebinding) and read that key through the user's browser.
# Only requests addressed to a local host name are served; OMNIKNN_ALLOWED_HOSTS adds more (comma-separated).
allowed_hosts = ["localhost", "127.0.0.1", "testserver", "testclient"] + [
    h.strip() for h in os.getenv("OMNIKNN_ALLOWED_HOSTS", "").split(",") if h.strip()
]
app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts)


# Cache-control middleware to prevent browser stale-cache issues
@app.middleware("http")
async def add_no_cache_headers(request: Request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/static") or request.url.path == "/" or request.url.path.endswith(".html"):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


# --- Authentication Middleware for Destructive / Mutating Operations ---
MUTATING_METHODS = {"POST", "DELETE", "PUT", "PATCH"}
EXEMPT_MUTATING_PATHS = {"/api/auth/verify"}


@app.middleware("http")
async def require_auth_for_mutating_operations(request: Request, call_next):
    """
    Guards all mutating / destructive operations (POST, DELETE, PUT, PATCH on /api/*)
    behind API key authentication to prevent unauthorized execution.
    API keys can be supplied via:
      1. 'X-API-Key: <key>' header
      2. 'Authorization: Bearer <key>' header
      3. '?api_key=<key>' query parameter
    """
    path = request.url.path
    if request.method in MUTATING_METHODS and path.startswith("/api/"):
        if path not in EXEMPT_MUTATING_PATHS:
            provided_key = request.headers.get("X-API-Key")
            if not provided_key:
                auth_header = request.headers.get("Authorization", "")
                if auth_header.startswith("Bearer "):
                    provided_key = auth_header[7:].strip()
            if not provided_key:
                provided_key = request.query_params.get("api_key")

            if not pipeline.verify_api_key(provided_key):
                return JSONResponse(
                    status_code=401,
                    content={
                        "success": False,
                        "error": "Unauthorized",
                        "detail": (
                            "A valid API key is required to perform mutating operations. "
                            "Please provide a valid key via the 'X-API-Key' header, "
                            "'Authorization: Bearer <key>', or '?api_key=' parameter."
                        ),
                    },
                )
    return await call_next(request)


# --- Register Modular Domain Routers ---
app.include_router(auth_router)
app.include_router(system_router)
app.include_router(backups_router)
app.include_router(market_router)
app.include_router(pipeline_router)
app.include_router(journal_router)
app.include_router(portfolio_router)
app.include_router(moe_router)
app.include_router(analogs_export_router)
app.include_router(predict_router)
app.include_router(hub_extras_router)
app.include_router(websockets_router)

# --- Static Frontend Serving ---
WEB_DIR = Path(__file__).resolve().parent.parent / "web"

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/favicon.ico", include_in_schema=False)
    def serve_favicon():
        ico = WEB_DIR / "favicon.ico"
        if ico.exists():
            return FileResponse(str(ico))
        return Response(status_code=404)

    @app.get("/favicon.svg", include_in_schema=False)
    def serve_favicon_svg():
        svg = WEB_DIR / "favicon.svg"
        if svg.exists():
            return FileResponse(str(svg), media_type="image/svg+xml")
        return Response(status_code=404)

    @app.get("/", include_in_schema=False)
    def serve_ui():
        index_file = WEB_DIR / "index.html"
        if index_file.exists():
            return FileResponse(str(index_file))
        return {"message": "Web UI index.html not found."}


# --- Backward Compatibility Exports ---
__all__ = [
    "app",
    "pipeline",
    "analog_engine",
    "timesfm_engine",
    "AssetCreateRequest",
    "SettingsUpdateRequest",
    "WebhookTestRequest",
]
