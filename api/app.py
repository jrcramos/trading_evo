"""
OmniKNN Trading Hub - FastAPI Backend Server
Provides RESTful APIs for multi-asset orchestration, pipeline execution,
backtesting, Discord dispatch, trade journaling, and serving the Web UI.
"""

from __future__ import annotations

import asyncio
import io
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from api.websockets import websocket_manager

from core.analog_engine import AnalogEngine
try:
    from core.timesfm_engine import timesfm_engine
except ImportError:
    timesfm_engine = None
from core.data_engine import get_asset_by_id, load_assets_registry, save_assets_registry
from core.pipeline import OmniKNNPipeline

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

app = FastAPI(
    title="OmniKNN Trading Prediction Hub",
    description="Institutional-grade regime-conditional KNN analog forecasting and orchestration hub",
    version="2.0.0",
)

# --- CORS Configuration (Hardened from Wildcard) ---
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

# Initialize master pipeline (v2.1.0 with interactive analog trajectory overlays)
pipeline = OmniKNNPipeline()
if pipeline.scheduler:
    pipeline.scheduler.start()
analog_engine = AnalogEngine()


@app.on_event("startup")
async def on_startup():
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


WEB_DIR = Path(__file__).resolve().parent.parent / "web"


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


# Pydantic models for request bodies
class AssetCreateRequest(BaseModel):
    id: str
    name: str
    symbol: str
    category: str = "Custom"
    fallback_symbol: Optional[str] = None
    default_leverage: float = 2.0
    tick_decimals: int = 2


class SettingsUpdateRequest(BaseModel):
    capital: Optional[float] = None
    default_leverage: Optional[float] = None
    risk_per_trade_pct: Optional[float] = None
    discord_webhook_url: Optional[str] = None
    discord_active_signals_webhook_url: Optional[str] = None
    discord_bot_name: Optional[str] = None
    discord_avatar_url: Optional[str] = None
    auto_run_enabled: Optional[bool] = None
    auto_run_time: Optional[str] = None
    api_key: Optional[str] = None


class WebhookTestRequest(BaseModel):
    webhook_url: str


# --- Auth & Security Endpoints ---

@app.get("/api/auth/token", tags=["Authentication & Security"])
def get_auth_token(request: Request) -> Dict[str, Any]:
    """
    Returns active API key only to local loopback clients (localhost / 127.0.0.1 / ::1).
    Remote network clients receive 403 Forbidden to prevent secret exfiltration.
    """
    client_ip = request.client.host if request.client else ""
    if client_ip in ("127.0.0.1", "::1", "localhost", "testclient"):
        return {"success": True, "api_key": pipeline.get_api_key(), "is_local": True}
    return JSONResponse(
        status_code=403,
        content={
            "success": False,
            "error": "Forbidden",
            "detail": "API key auto-discovery is restricted to loopback connections (localhost). Please configure API key manually.",
        },
    )


@app.post("/api/auth/verify", tags=["Authentication & Security"])
def verify_auth_token(request: Request, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Verifies whether an API key is valid."""
    key = request.headers.get("X-API-Key")
    if not key:
        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            key = auth_header[7:].strip()
    if not key and payload and isinstance(payload, dict):
        key = payload.get("api_key")
    if not key:
        key = request.query_params.get("api_key")

    is_valid = pipeline.verify_api_key(key)
    return {"success": is_valid, "valid": is_valid}


@app.post("/api/auth/regenerate-key", tags=["Authentication & Security"])
def regenerate_auth_key() -> Dict[str, Any]:
    """Regenerates the system API key (protected by existing key through auth middleware)."""
    new_key = pipeline.regenerate_api_key()
    return {"success": True, "api_key": new_key, "message": "API key successfully regenerated."}


# --- API Routes ---

@app.get("/api/status")
def get_status() -> Dict[str, Any]:
    """Returns hub system status and version info."""
    assets = load_assets_registry()
    matlab_dir = Path(__file__).resolve().parent.parent / "matlab_engine"
    mat_models = list((matlab_dir / "data").glob("*_knn_model.mat")) + list(matlab_dir.glob("knn_model.mat"))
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


@app.get("/api/scheduler/status", tags=["System & Orchestration"])
def get_scheduler_status_endpoint() -> Dict[str, Any]:
    """Returns real-time status of the daily automated background scheduler."""
    if pipeline.scheduler:
        return {"success": True, "scheduler": pipeline.scheduler.get_status()}
    return {"success": False, "error": "Scheduler not initialized"}


@app.get("/api/assets")
def list_assets() -> Dict[str, Any]:
    """Lists all configured assets with their current price, market metrics, and last saved signal."""
    assets = load_assets_registry()
    summaries = []

    for a in assets:
        asset_id = a["id"]
        try:
            summary = pipeline.data_engine.get_market_summary(asset_id)
        except Exception:
            summary = {"current_price": 0.0, "change_24h_pct": 0.0, "bars_count": 0}

        # Automatically load latest signal from MATLAB / disk cache so dashboard is never empty
        last_sig = None
        try:
            last_sig = pipeline.load_matlab_signal(asset_id)
        except Exception as e:
            logger.warning(f"Failed to load last signal for {asset_id}: {e}")

        acc = pipeline.get_asset_accuracy(asset_id)
        summaries.append({
            **a,
            "market": summary,
            "last_signal": last_sig,
            "historical_accuracy": acc,
        })

    return {"assets": summaries}


@app.get("/api/assets/{asset_id}/history")
def get_asset_history(
    asset_id: str,
    timeframe: str = Query("30d", pattern="^(1d|24h|7d|30d|1m|1mo|1y|12m|all)$"),
) -> Dict[str, Any]:
    """
    Returns historical price series across 1D (15m intraday), 7D (1h bars), 30D (daily), 1Y (daily), or ALL.
    """
    from core.data_engine import get_asset_by_id
    if not get_asset_by_id(asset_id):
        raise HTTPException(status_code=404, detail=f"Asset '{asset_id}' not found.")

    try:
        history = pipeline.data_engine.get_timeframe_history(asset_id=asset_id, timeframe=timeframe)
        return {"success": True, "history": history}
    except ValueError as ve:
        raise HTTPException(status_code=404, detail=str(ve))
    except Exception as e:
        logger.error(f"Failed to fetch history for {asset_id} ({timeframe}): {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/assets/{asset_id}/studio")
def get_asset_studio_data(
    asset_id: str,
    response: Response,
    horizon: str = Query("1y", pattern="^(7d|1w|30d|1m|90d|3m|180d|6m|1y|12m|3y|all)$"),
) -> Dict[str, Any]:
    """
    Returns rich TradingView-grade studio chart data including full OHLCV history,
    computed indicator overlays (SMA, EMA, Bollinger Bands, RSI, MACD, ATR),
    and forward 21-day Monte Carlo fan + historical analog trajectories.
    """
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    from core.data_engine import get_asset_by_id
    if not get_asset_by_id(asset_id):
        raise HTTPException(status_code=404, detail=f"Asset '{asset_id}' not found.")

    try:
        data = pipeline.data_engine.get_studio_chart_data(asset_id=asset_id, horizon=horizon)
        return data
    except ValueError as ve:
        raise HTTPException(status_code=404, detail=str(ve))
    except Exception as e:
        logger.error(f"Failed to fetch studio data for {asset_id} ({horizon}): {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/studio/indicators/catalog")
def get_studio_indicators_catalog() -> Dict[str, Any]:
    """
    Returns the comprehensive catalog of 222+ indicators from make_inputs.m,
    trend overlays, and OmniKNN forecasts for TradingView-style search, filtering, and selection.
    """
    import json
    from pathlib import Path
    from core.indicator_catalog import get_full_indicator_catalog
    features_json = Path(__file__).resolve().parent.parent / "matlab_engine" / "data" / "make_inputs_all_feature_names.json"
    feat_names = []
    if features_json.exists():
        try:
            with open(features_json, "r", encoding="utf-8") as f:
                feat_names = json.load(f)
        except Exception as e:
            logger.warning(f"Could not read make_inputs_all_feature_names.json: {e}")
    return get_full_indicator_catalog(feat_names)


@app.get("/api/live-prices", tags=["Market Data"])
def get_live_prices() -> Dict[str, Any]:
    """
    Fast streaming quote endpoint for the top live market ticker board.
    Returns real-time prices, 24h change %, 24h ranges, and timestamps.
    """
    try:
        board = pipeline.data_engine.get_live_ticker_board()
        return {"success": True, "board": board, "count": len(board)}
    except Exception as e:
        logger.error(f"Failed to fetch live ticker board: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# --- Real-Time WebSocket Streaming Endpoints ---

@app.websocket("/ws/live-quotes")
async def websocket_live_quotes(websocket: WebSocket):
    """
    Low-latency real-time streaming market quote ticker board.
    Streams price ticks, bid/ask spreads, 24h ranges, and timestamps with zero polling delay.
    """
    await websocket_manager.connect_quotes(websocket)
    try:
        while True:
            data = await websocket.receive_json()
            action = data.get("action")
            if action == "ping":
                await websocket.send_json({"type": "pong", "time": datetime.now(timezone.utc).isoformat()})
            elif action == "refresh_quotes":
                board = await asyncio.to_thread(pipeline.data_engine.get_live_ticker_board, force_refresh=True)
                await websocket.send_json({
                    "type": "quotes",
                    "board": board,
                    "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                    "count": len(board),
                })
    except WebSocketDisconnect:
        websocket_manager.disconnect_quotes(websocket)
    except Exception as e:
        logger.debug(f"Quote WebSocket connection closed: {e}")
        websocket_manager.disconnect_quotes(websocket)


@app.websocket("/ws/pipeline")
async def websocket_pipeline(websocket: WebSocket):
    """
    Real-time streaming pipeline execution progress, step updates, and log lines.
    Pushes updates instantly without requiring client HTTP polling.
    """
    await websocket_manager.connect_pipeline(websocket)
    try:
        while True:
            data = await websocket.receive_json()
            action = data.get("action")
            if action == "ping":
                await websocket.send_json({"type": "pong"})
    except WebSocketDisconnect:
        websocket_manager.disconnect_pipeline(websocket)
    except Exception as e:
        logger.debug(f"Pipeline WebSocket connection closed: {e}")
        websocket_manager.disconnect_pipeline(websocket)



@app.post("/api/assets")
def add_asset(
    asset_req: AssetCreateRequest,
    background_tasks: BackgroundTasks,
    auto_calibrate: bool = Query(True, description="Automatically screen features and optimize thresholds for this asset"),
) -> Dict[str, Any]:
    """Adds a new asset ticker to the registry and automatically kicks off feature optimization."""
    assets = load_assets_registry()
    clean_id = asset_req.id.strip().upper()

    if any(a["id"].upper() == clean_id for a in assets):
        raise HTTPException(status_code=400, detail=f"Asset '{clean_id}' already exists.")

    new_asset = {
        "id": clean_id,
        "name": asset_req.name.strip(),
        "symbol": asset_req.symbol.strip(),
        "category": asset_req.category.strip(),
        "fallback_symbol": asset_req.fallback_symbol.strip() if asset_req.fallback_symbol else None,
        "enabled": True,
        "tick_decimals": asset_req.tick_decimals,
        "currency": "USD",
        "default_leverage": asset_req.default_leverage,
    }

    assets.append(new_asset)
    save_assets_registry(assets)

    if auto_calibrate:
        logger.info(f"Queuing automatic background feature optimization & calibration for new asset '{clean_id}'...")
        background_tasks.add_task(pipeline.ensure_asset_optimized, clean_id)

    return {"success": True, "asset": new_asset, "auto_calibrating": auto_calibrate}


@app.delete("/api/assets/{asset_id}")
def delete_asset(asset_id: str) -> Dict[str, Any]:
    """Removes an asset from the registry."""
    assets = load_assets_registry()
    clean_id = asset_id.strip().upper()
    initial_len = len(assets)
    assets = [a for a in assets if a["id"].upper() != clean_id]

    if len(assets) == initial_len:
        raise HTTPException(status_code=404, detail=f"Asset '{clean_id}' not found.")

    save_assets_registry(assets)
    return {"success": True, "removed": clean_id}


@app.post("/api/pipeline/run/{asset_id}")
def run_asset_pipeline(
    asset_id: str,
    force_refresh: bool = Query(False),
    force_rebuild_model: bool = Query(False),
    dispatch_discord: bool = Query(False),
    scenario: int = Query(1, ge=1, le=3, description="Execution scenario (1: Daily Forecast, 2: Refinement & Backtest, 3: Full Rebuild)"),
) -> Dict[str, Any]:
    """
    Executes pipeline for a single asset with scenario 1, 2, or 3.
    """
    try:
        signal = pipeline.run_pipeline(
            asset_id=asset_id,
            force_refresh=force_refresh or (scenario > 1),
            force_rebuild_model=force_rebuild_model or (scenario == 3),
            dispatch_discord=dispatch_discord,
            scenario=scenario,
        )
        return {"success": True, "signal": signal, "scenario": scenario}
    except Exception as e:
        logger.error(f"Pipeline execution failed for {asset_id} (Scenario {scenario}): {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/pipeline/optimize/{asset_id}")
def optimize_asset_endpoint(asset_id: str) -> Dict[str, Any]:
    """
    Executes Scenario 3 Full Optimization for this asset:
    Screens all candidate features natively via Information Coefficient (IC),
    optimizes 63-model ensemble across 3 volatility regimes, tunes 3D selective thresholds,
    and updates the walk-forward causal backtest.
    """
    from core.data_engine import get_asset_by_id
    if not get_asset_by_id(asset_id):
        raise HTTPException(status_code=404, detail=f"Asset '{asset_id}' not found.")

    try:
        res = pipeline.optimize_asset(asset_id)
        return res
    except Exception as e:
        logger.error(f"Asset optimization failed for {asset_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/pipeline/run-all")
def run_all_assets_pipeline(
    force_refresh: bool = Query(False),
    dispatch_discord: bool = Query(False),
    scenario: int = Query(1, ge=1, le=3, description="Execution scenario (1: Daily Forecast, 2: Refinement & Backtest, 3: Full Rebuild)"),
) -> Dict[str, Any]:
    """Executes the pipeline across all registered assets with scenario 1, 2, or 3."""
    try:
        results = pipeline.run_all_pipelines(
            force_refresh=force_refresh or (scenario > 1),
            dispatch_discord=dispatch_discord,
            scenario=scenario,
        )
        return {"success": True, "signals": results, "scenario": scenario}
    except Exception as e:
        logger.error(f"Batch pipeline execution failed (Scenario {scenario}): {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/pipeline/optimize-all")
def optimize_all_assets_endpoint(
    background: bool = Query(True, description="Run in background tasks"),
    background_tasks: BackgroundTasks = None,
) -> Dict[str, Any]:
    """
    Executes Scenario 3 Full Optimization across all registered assets:
    Dynamic IC feature screening, regime boundary fitting, 3D threshold optimization,
    and out-of-sample backtesting to ensure all assets match BTC directional accuracy.
    """
    if background:
        if background_tasks:
            background_tasks.add_task(pipeline.optimize_all_assets)
        return {"success": True, "message": "Batch optimization started across all assets in background."}
    try:
        results = pipeline.optimize_all_assets()
        return {"success": True, "results": results}
    except Exception as e:
        logger.error(f"Batch optimization failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))# --- Background Job Execution Engine (Persistent Across Refreshes) ---

@app.post("/api/jobs/start")
def start_job_endpoint(
    scenario: int = Query(1, ge=1, le=3, description="Execution scenario (1: Daily, 2: Refine & Backtest, 3: Full Rebuild)"),
    asset_id: str = Query("ALL", description="Target asset ticker (e.g. BTC, ETH), comma-separated list (e.g. BTC,ETH,SOL), or ALL"),
    force_refresh: bool = Query(True),
    dispatch_discord: bool = Query(False),
) -> Dict[str, Any]:
    """Starts a background pipeline scenario job and returns immediately with job ID."""
    from core.job_manager import get_job_manager
    jm = get_job_manager()
    try:
        job = jm.start_job(
            scenario=scenario,
            asset_id=asset_id,
            force_refresh=force_refresh,
            dispatch_discord=dispatch_discord,
        )
        return {"success": True, "job": job.to_dict()}
    except RuntimeError as re:
        raise HTTPException(status_code=409, detail=str(re))
    except Exception as e:
        logger.error(f"Failed to start job: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/jobs/active")
def get_active_job_endpoint() -> Dict[str, Any]:
    """Returns the currently active job or recent job for persistent UI reconnection."""
    from core.job_manager import get_job_manager
    jm = get_job_manager()
    job = jm.get_active_job()
    return {
        "active": bool(job and job.status == "RUNNING"),
        "job": job.to_dict() if job else None,
    }


@app.get("/api/jobs/{job_id}")
def get_job_endpoint(job_id: str) -> Dict[str, Any]:
    """Returns status, progress, and logs for a specific job."""
    from core.job_manager import get_job_manager
    jm = get_job_manager()
    job = jm.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return {"success": True, "job": job.to_dict()}


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job_endpoint(job_id: str) -> Dict[str, Any]:
    """Cancels a running background pipeline job and terminates its process tree."""
    from core.job_manager import get_job_manager
    jm = get_job_manager()
    cancelled = jm.cancel_job(job_id)
    if not cancelled:
        raise HTTPException(status_code=400, detail=f"Job '{job_id}' could not be cancelled or is not running.")
    return {"success": True, "message": f"Job '{job_id}' cancelled successfully."}


@app.post("/api/jobs/dismiss")
def dismiss_job_endpoint(job_id: Optional[str] = Query(None)) -> Dict[str, Any]:
    """Dismisses a completed, failed, or cancelled job banner from active status."""
    from core.job_manager import get_job_manager
    jm = get_job_manager()
    dismissed = jm.dismiss_job(job_id)
    return {"success": True, "dismissed": dismissed}


@app.get("/api/backtest/{asset_id}")
def get_backtest(asset_id: str) -> Dict[str, Any]:
    """Retrieves cached walk-forward backtest results for an asset."""
    try:
        results = pipeline.load_matlab_backtest(asset_id)
        return {"success": True, "backtest": results}
    except Exception as e:
        raise HTTPException(status_code=404, detail=f"No backtest results found for {asset_id}. Please execute backtest first.")


@app.post("/api/backtest/{asset_id}")
def run_backtest_endpoint(
    asset_id: str,
    test_fraction: float = Query(0.20, ge=0.05, le=0.50),
    force_rerun: bool = Query(True),
) -> Dict[str, Any]:
    """Executes walk-forward causal backtest for an asset natively via MATLAB R2025b."""
    try:
        results = pipeline.run_backtest(
            asset_id=asset_id, test_fraction=test_fraction, force_rerun=force_rerun
        )
        return {"success": True, "backtest": results}
    except Exception as e:
        logger.error(f"Backtest failed for {asset_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/signals/dispatch/{asset_id}")
def dispatch_signal_discord(asset_id: str) -> Dict[str, Any]:
    """Generates the latest trade signal and sends it immediately to the Discord webhook."""
    try:
        signal = pipeline.run_pipeline(asset_id=asset_id, force_refresh=False, dispatch_discord=True)
        return {
            "success": signal.get("discord_dispatched", False),
            "signal": signal,
            "message": "Signal successfully posted to Discord." if signal.get("discord_dispatched") else "Failed to send to Discord. Check webhook URL in Settings.",
        }
    except Exception as e:
        logger.error(f"Discord dispatch failed for {asset_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/journal")
def get_journal(
    limit: int = Query(100, ge=1, le=1000),
    asset_id: Optional[str] = Query(None, description="Filter by asset ticker (e.g. BTC, ETH)"),
    filter_type: Optional[str] = Query("all", description="Filter type: all, closed, active, abstain"),
    direction: Optional[str] = Query(None, description="Filter by direction: LONG, SHORT, ABSTAIN"),
) -> Dict[str, Any]:
    """Retrieves trade journal audit records and historical closed trade cards."""
    return pipeline.journal.get_enriched_records(
        limit=limit,
        asset_id=asset_id,
        filter_type=filter_type,
        direction=direction,
    )


@app.post("/api/journal/reconcile", tags=["Trade Journal"])
def reconcile_journal_trades() -> Dict[str, Any]:
    """
    Evaluates active forward trades against historical bars and marks
    concluded trades (21-day horizon or TP/SL hit) as officially CLOSED.
    """
    try:
        res = pipeline.journal.reconcile_and_persist_trades()
        return {"success": True, **res}
    except Exception as e:
        logger.error(f"Journal reconciliation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/performance")
def get_performance_dashboard(
    asset_id: Optional[str] = Query(None, description="Optional filter by asset ticker (e.g. BTC, ETH)"),
    timeframe: str = Query("1Y", description="Timeframe: 1M, 3M, 6M, 1Y, 3Y, 5Y, ALL"),
    initial_capital: Optional[float] = Query(None, description="Initial capital for equity curve calculations"),
) -> Dict[str, Any]:
    """
    Returns real-time mark-to-market performance analytics:
    - Institutional risk metrics (Sharpe, Sortino, Profit Factor, Drawdown, Expectancy)
    - Active open positions with live prices and TP/SL progress
    - Cumulative equity curves and benchmark overlays (S&P 500 & BTC)
    - Asset-by-asset profit attribution
    """
    try:
        from core.portfolio_analytics import get_full_performance_dashboard_data

        capital = initial_capital or float(pipeline.settings.get("capital", 10000.0))

        # Fetch current live market quotes first so mark-to-market uses fresh ticks
        live_prices: Dict[str, float] = {}
        try:
            board = pipeline.data_engine.get_live_ticker_board()
            for item in board:
                aid = str(item.get("id", "")).upper()
                p = float(item.get("price", 0.0))
                if aid and p > 0:
                    live_prices[aid] = p
        except Exception as e_board:
            logger.warning(f"Could not fetch live ticker board for performance MtM: {e_board}")

        all_records_data = pipeline.journal.get_enriched_records(limit=None, live_prices=live_prices)
        records = all_records_data.get("records", [])

        return get_full_performance_dashboard_data(
            journal_records=records,
            live_prices=live_prices,
            initial_capital=capital,
            timeframe=timeframe,
            asset_id=asset_id,
        )
    except Exception as e:
        logger.error(f"Error computing performance dashboard: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/settings")
def get_settings(request: Request) -> Dict[str, Any]:
    """Retrieves current application settings (masks API key for non-local callers)."""
    settings_copy = dict(pipeline.settings)
    client_ip = request.client.host if request.client else ""
    if client_ip not in ("127.0.0.1", "::1", "localhost", "testclient"):
        if "api_key" in settings_copy:
            k = str(settings_copy["api_key"])
            settings_copy["api_key"] = f"{k[:6]}...{k[-4:]}" if len(k) > 10 else "***"
    return {"settings": settings_copy}


@app.post("/api/settings")
def update_settings(req: SettingsUpdateRequest) -> Dict[str, Any]:
    """Updates application settings."""
    updates = req.model_dump(exclude_unset=True)
    pipeline.save_settings(updates)
    return {"success": True, "settings": pipeline.settings}


@app.post("/api/settings/test-webhook")
def test_discord_webhook(req: WebhookTestRequest) -> Dict[str, Any]:
    """Tests a Discord webhook URL."""
    res = pipeline.notifier.test_connection(req.webhook_url)
    return res

# ========================================================================================
# --- Analog Data Export & ML Training Endpoints ---
# ========================================================================================

@app.get("/api/analogs/{asset_id}/current")
def get_current_analogs(
    asset_id: str,
    lookback: int = Query(28, ge=7, le=120, description="Number of bars in the query window"),
    forecast_len: int = Query(21, ge=5, le=60, description="Forecast horizon in days"),
    n_top: int = Query(10, ge=3, le=50, description="Number of top analogs to return"),
) -> Dict[str, Any]:
    """
    Returns today's live analog matches with full trajectories,
    similarity scores, predicted direction, and forecast envelope.
    """
    if not get_asset_by_id(asset_id):
        raise HTTPException(status_code=404, detail=f"Asset '{asset_id}' not found.")
    try:
        result = analog_engine.get_current_analogs(
            asset_id=asset_id, lookback=lookback, forecast_len=forecast_len, n_top=n_top,
        )
        return {"success": True, **result}
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Current analogs failed for {asset_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/analogs/{asset_id}/history")
def get_analog_history(
    asset_id: str,
    lookback: int = Query(28, ge=7, le=120),
    forecast_len: int = Query(21, ge=5, le=60),
    n_top: int = Query(10, ge=3, le=50),
    step: int = Query(1, ge=1, le=63, description="Compute every N-th day (use 21 for non-overlapping cycles)"),
    start_date: Optional[str] = Query(None, description="Start date filter (YYYY-MM-DD)"),
    end_date: Optional[str] = Query(None, description="End date filter (YYYY-MM-DD)"),
    include_trajectories: bool = Query(False, description="Include full 22-point trajectory arrays per analog (large payload)"),
) -> Dict[str, Any]:
    """
    Walk-forward historical analog predictions across every valid date.
    For each date, returns the top-N analogs that were matched using only
    data available at that time, plus the predicted vs actual outcome.

    Use `step=21` for non-overlapping 21-day prediction cycles.
    Use `step=1` for daily predictions (slower but most complete).
    """
    if not get_asset_by_id(asset_id):
        raise HTTPException(status_code=404, detail=f"Asset '{asset_id}' not found.")
    try:
        records = analog_engine.compute_historical_analog_series(
            asset_id=asset_id, lookback=lookback, forecast_len=forecast_len,
            n_top=n_top, step=step, start_date=start_date, end_date=end_date,
            include_trajectories=include_trajectories,
        )
        return {"success": True, "asset_id": asset_id.upper(), "count": len(records), "records": records}
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Analog history failed for {asset_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/analogs/{asset_id}/accuracy")
def get_analog_accuracy(
    asset_id: str,
    lookback: int = Query(28, ge=7, le=120),
    forecast_len: int = Query(21, ge=5, le=60),
    n_top: int = Query(10, ge=3, le=50),
    step: int = Query(1, ge=1, le=63),
) -> Dict[str, Any]:
    """
    Returns aggregate accuracy statistics for the analog predictions:
    overall directional accuracy, accuracy by regime and year,
    Sharpe/Sortino/profit factor for a naive follow-the-analog strategy.
    """
    if not get_asset_by_id(asset_id):
        raise HTTPException(status_code=404, detail=f"Asset '{asset_id}' not found.")
    try:
        stats = analog_engine.get_analog_accuracy_stats(
            asset_id=asset_id, lookback=lookback, forecast_len=forecast_len,
            n_top=n_top, step=step,
        )
        return {"success": True, **stats}
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Analog accuracy failed for {asset_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/export/{asset_id}/training-dataset")
def export_training_dataset(
    asset_id: str,
    lookback: int = Query(28, ge=7, le=120),
    forecast_len: int = Query(21, ge=5, le=60),
    n_top: int = Query(10, ge=3, le=50),
    step: int = Query(1, ge=1, le=63),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None),
    format: str = Query("json", pattern="^(json|csv)$", description="Output format: json or csv"),
) -> Any:
    """
    Exports a flat, ML-ready training dataset. Each row is one prediction day with:
    - OHLCV price data and volatility regime
    - Per-analog similarity scores and terminal returns
    - Aggregate analog features (mean, median, p25, p75, IQR, bullish %)
    - Predicted direction from analog consensus
    - Ground truth: actual 21-day return and direction (labels)

    Use `format=csv` for direct consumption by pandas/sklearn/etc.
    """
    if not get_asset_by_id(asset_id):
        raise HTTPException(status_code=404, detail=f"Asset '{asset_id}' not found.")
    try:
        result = analog_engine.export_training_dataset(
            asset_id=asset_id, lookback=lookback, forecast_len=forecast_len,
            n_top=n_top, step=step, start_date=start_date, end_date=end_date,
            output_format=format,
        )
        if format == "csv":
            return Response(
                content=result,
                media_type="text/csv",
                headers={"Content-Disposition": f"attachment; filename={asset_id.upper()}_training_dataset.csv"},
            )
        return {"success": True, "asset_id": asset_id.upper(), "count": len(result), "rows": result}
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Training dataset export failed for {asset_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/export/{asset_id}/analog-trajectories")
def export_analog_trajectories(
    asset_id: str,
    lookback: int = Query(28, ge=7, le=120),
    forecast_len: int = Query(21, ge=5, le=60),
    n_top: int = Query(10, ge=3, le=50),
    step: int = Query(21, ge=1, le=63, description="Default step=21 for non-overlapping cycles (trajectory data is large)"),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None),
) -> Dict[str, Any]:
    """
    Exports the full per-day analog trajectory matrices for sequence modeling.
    Each prediction day includes the 22-point cumulative return curve for
    each of the top-N matched analogs.

    Suitable for RNN/Transformer training where each input is a matrix
    of shape (n_top, forecast_len+1).
    """
    if not get_asset_by_id(asset_id):
        raise HTTPException(status_code=404, detail=f"Asset '{asset_id}' not found.")
    try:
        records = analog_engine.export_analog_trajectories(
            asset_id=asset_id, lookback=lookback, forecast_len=forecast_len,
            n_top=n_top, step=step, start_date=start_date, end_date=end_date,
        )
        return {"success": True, "asset_id": asset_id.upper(), "count": len(records), "records": records}
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Trajectory export failed for {asset_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/export/{asset_id}/signal-history")
def export_signal_history(
    asset_id: str,
    limit: int = Query(500, ge=1, le=5000),
) -> Dict[str, Any]:
    """
    Exports the complete signal history from the trade journal in a flat,
    ML-consumable format. Filters to the specified asset.
    """
    clean_id = asset_id.strip().upper()
    all_signals = analog_engine.export_signal_history(limit=limit)
    filtered = [s for s in all_signals if s.get("asset_id", "").upper() == clean_id]
    return {"success": True, "asset_id": clean_id, "count": len(filtered), "signals": filtered}


@app.get("/api/export/bulk")
def export_bulk_training_data(
    lookback: int = Query(28, ge=7, le=120),
    forecast_len: int = Query(21, ge=5, le=60),
    n_top: int = Query(10, ge=3, le=50),
    step: int = Query(21, ge=1, le=63, description="Step between prediction days (21 = non-overlapping)"),
    assets: Optional[str] = Query(None, description="Comma-separated asset IDs (e.g. 'BTC,ETH,GOLD'). Default: all."),
    format: str = Query("json", pattern="^(json|csv)$"),
) -> Any:
    """
    Exports training data across multiple registered assets in one call.
    Returns a combined dataset with an 'asset_id' column for each row.
    """
    all_assets = load_assets_registry()
    if assets:
        target_ids = [a.strip().upper() for a in assets.split(",")]
        all_assets = [a for a in all_assets if a["id"].upper() in target_ids]

    combined_rows: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []

    for asset_info in all_assets:
        aid = asset_info["id"].upper()
        try:
            rows = analog_engine.export_training_dataset(
                asset_id=aid, lookback=lookback, forecast_len=forecast_len,
                n_top=n_top, step=step, output_format="json",
            )
            for row in rows:
                row["asset_id"] = aid
            combined_rows.extend(rows)
        except Exception as e:
            logger.warning(f"Bulk export skipped {aid}: {e}")
            errors.append({"asset_id": aid, "error": str(e)})

    if format == "csv":
        if not combined_rows:
            return Response(content="", media_type="text/csv")
        import csv as csv_mod
        output = io.StringIO()
        # Ensure asset_id is the first column
        fieldnames = ["asset_id"] + [k for k in combined_rows[0].keys() if k != "asset_id"]
        writer = csv_mod.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(combined_rows)
        return Response(
            content=output.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=omniknn_bulk_training_dataset.csv"},
        )

    return {
        "success": True,
        "total_rows": len(combined_rows),
        "assets_included": list(set(r["asset_id"] for r in combined_rows)),
        "errors": errors,
        "rows": combined_rows,
    }


# ========================================================================================
# --- External Prediction API v1 (for external tools, bots, and ML pipelines) ---
# ========================================================================================

PREDICTION_RESPONSE_SCHEMA = {
    "type": "object",
    "description": "KNN analog prediction for a single date. Walk-forward safe — only data available up to the query date is used.",
    "properties": {
        "asset_id": {"type": "string", "description": "Registered asset ticker (e.g. BTC, ETH, GOLD)"},
        "query_date": {"type": "string", "format": "date", "description": "The date you requested (YYYY-MM-DD)"},
        "resolved_date": {"type": "string", "format": "date", "description": "Actual trading day used (may differ if query_date was a weekend/holiday)"},
        "close": {"type": "number", "description": "Closing price on the resolved date"},
        "regime": {"type": "integer", "enum": [1, 2, 3], "description": "Volatility regime: 1=Low, 2=Medium, 3=High"},
        "regime_name": {"type": "string", "description": "Human-readable regime label"},
        "lookback": {"type": "integer", "description": "Query window length (bars)"},
        "forecast_len": {"type": "integer", "description": "Forecast horizon (days)"},
        "n_analogs_found": {"type": "integer", "description": "Number of analogs matched"},
        "predicted_direction": {"type": "string", "enum": ["UP", "DOWN", "NEUTRAL"], "description": "Consensus direction from analog median return"},
        "predicted_median_return": {"type": "number", "description": "Median terminal return across analogs (%)"},
        "predicted_mean_return": {"type": "number", "description": "Mean terminal return across analogs (%)"},
        "predicted_p25_return": {"type": "number", "description": "25th percentile return (%)"},
        "predicted_p75_return": {"type": "number", "description": "75th percentile return (%)"},
        "analog_bullish_pct": {"type": "number", "description": "Percentage of analogs with positive terminal return"},
        "analogs": {
            "type": "array",
            "description": "Top-N matched analog records",
            "items": {
                "type": "object",
                "properties": {
                    "rank": {"type": "integer"},
                    "date": {"type": "string", "format": "date"},
                    "similarity": {"type": "number", "description": "Spearman rank correlation (0-1)"},
                    "terminal_return_pct": {"type": "number"},
                    "direction": {"type": "string", "enum": ["UP", "DOWN"]},
                    "trajectory_returns": {"type": "array", "items": {"type": "number"}, "description": "Day-by-day cumulative return curve (optional)"},
                    "trajectory_dates": {"type": "array", "items": {"type": "string"}, "description": "Dates for each trajectory point (optional)"},
                },
            },
        },
        "ground_truth": {
            "type": ["object", "null"],
            "description": "Actual outcome (null if forecast horizon hasn't elapsed yet)",
            "properties": {
                "exit_date": {"type": "string", "format": "date"},
                "exit_price": {"type": "number"},
                "actual_return_21d": {"type": "number"},
                "actual_direction": {"type": "string", "enum": ["UP", "DOWN"]},
                "prediction_correct": {"type": ["boolean", "null"]},
            },
        },
    },
}


@app.get("/api/v1/predict/{asset_id}", tags=["External Prediction API"])
def predict_single_date(
    asset_id: str,
    date: Optional[str] = Query(None, description="Target date for prediction (YYYY-MM-DD). If omitted, automatically defaults to the latest available trading day."),
    lookback: int = Query(28, ge=7, le=120, description="Query window length in bars"),
    forecast_len: int = Query(21, ge=5, le=60, description="Forecast horizon in days"),
    n_top: int = Query(10, ge=3, le=50, description="Number of top analogs to return"),
    include_trajectories: bool = Query(True, description="Include day-by-day return trajectories per analog"),
) -> Dict[str, Any]:
    """
    **Single-date KNN analog prediction for any historical date or today's live prediction.**

    Returns the top-N Spearman rank correlation analog matches using only
    data available up to the query date (walk-forward safe). If `date` is omitted,
    the endpoint automatically predicts for the latest available trading day.

    If the forecast horizon has already elapsed, the response includes
    `ground_truth` with the actual outcome for backtesting.

    **Examples:**
    ```
    # Latest live prediction (no date param needed):
    GET /api/v1/predict/BTC

    # Historical prediction:
    GET /api/v1/predict/BTC?date=2024-03-15&n_top=10
    ```
    """
    if not get_asset_by_id(asset_id):
        raise HTTPException(status_code=404, detail=f"Asset '{asset_id.upper()}' is not registered. Use GET /api/v1/assets to list available assets.")
    try:
        result = analog_engine.predict_for_date(
            asset_id=asset_id,
            date_str=date,
            lookback=lookback,
            forecast_len=forecast_len,
            n_top=n_top,
            include_trajectories=include_trajectories,
        )
        return {"success": True, **result}
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"External predict failed for {asset_id} on {date}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/predict/{asset_id}/range", tags=["External Prediction API"])
def predict_date_range(
    asset_id: str,
    start_date: str = Query(..., description="Start date (YYYY-MM-DD)"),
    end_date: str = Query(..., description="End date (YYYY-MM-DD)"),
    lookback: int = Query(28, ge=7, le=120),
    forecast_len: int = Query(21, ge=5, le=60),
    n_top: int = Query(10, ge=3, le=50),
    step: int = Query(21, ge=1, le=63, description="Predict every N-th day. Use 21 for non-overlapping cycles, 1 for daily (slow)."),
    include_trajectories: bool = Query(False, description="Include trajectory arrays (large payload)"),
    format: str = Query("json", pattern="^(json|csv)$", description="Output format: json or csv"),
) -> Any:
    """
    **Batch predictions over a date range — the ML training feeder endpoint.**

    Returns one prediction record per step-day with analog features,
    aggregate statistics, and ground truth labels. Use `format=csv` for
    direct pandas/sklearn consumption.

    Each record includes per-analog similarity scores and returns as
    individual columns (`analog_1_similarity`, `analog_1_return`, etc.)
    ready for feature engineering.

    **Example:**
    ```
    GET /api/v1/predict/BTC/range?start_date=2023-01-01&end_date=2024-01-01&step=21&format=csv
    ```
    """
    if not get_asset_by_id(asset_id):
        raise HTTPException(status_code=404, detail=f"Asset '{asset_id.upper()}' is not registered.")
    try:
        result = analog_engine.predict_for_range(
            asset_id=asset_id,
            start_date=start_date,
            end_date=end_date,
            lookback=lookback,
            forecast_len=forecast_len,
            n_top=n_top,
            step=step,
            include_trajectories=include_trajectories,
            output_format=format,
        )
        if format == "csv":
            return Response(
                content=result,
                media_type="text/csv",
                headers={"Content-Disposition": f"attachment; filename={asset_id.upper()}_predictions_{start_date}_to_{end_date}.csv"},
            )
        return {
            "success": True,
            "asset_id": asset_id.upper(),
            "start_date": start_date,
            "end_date": end_date,
            "step": step,
            "count": len(result),
            "predictions": result,
        }
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"External range predict failed for {asset_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/predict/{asset_id}/latest", tags=["External Prediction API"])
def predict_latest(
    asset_id: str,
    lookback: int = Query(28, ge=7, le=120),
    forecast_len: int = Query(21, ge=5, le=60),
    n_top: int = Query(10, ge=3, le=50),
    include_trajectories: bool = Query(True),
) -> Dict[str, Any]:
    """
    **Today's live prediction — shorthand for the most recent available date.**

    Returns the same response shape as the single-date endpoint, using the
    latest available trading day. `ground_truth` will be null since the
    forecast horizon hasn't elapsed yet.

    **Example:**
    ```
    GET /api/v1/predict/BTC/latest
    ```
    """
    if not get_asset_by_id(asset_id):
        raise HTTPException(status_code=404, detail=f"Asset '{asset_id.upper()}' is not registered.")
    try:
        # Get the latest available date from the data
        prices, dates, _ = analog_engine._load_price_data(asset_id.strip().upper())
        latest_date = str(dates[-1])[:10]
        result = analog_engine.predict_for_date(
            asset_id=asset_id,
            date_str=latest_date,
            lookback=lookback,
            forecast_len=forecast_len,
            n_top=n_top,
            include_trajectories=include_trajectories,
        )
        return {"success": True, **result}
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"External latest predict failed for {asset_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/predict/{asset_id}/hybrid", tags=["External Prediction API"])
def predict_hybrid(
    asset_id: str,
    lookback: int = Query(28, ge=7, le=120),
    forecast_len: int = Query(21, ge=5, le=60),
    n_top: int = Query(10, ge=3, le=50),
    blend_weight: float = Query(0.30, ge=0.0, le=1.0, description="Weight given to TimesFM 3.0 (0.0 to 1.0)"),
) -> Dict[str, Any]:
    """
    **Hybrid OmniKNN + Google TimesFM 3.0 Foundation Forecast.**
    Returns causal KNN analogs, standalone TimesFM trajectory, and consensus blended signal.
    """
    clean_id = asset_id.strip().upper()
    if not get_asset_by_id(clean_id):
        raise HTTPException(status_code=404, detail=f"Asset '{clean_id}' is not registered.")
    try:
        prices, dates, df = analog_engine._load_price_data(clean_id)
        latest_date = str(dates[-1])[:10]
        result = analog_engine.predict_for_date(
            asset_id=clean_id,
            date_str=latest_date,
            lookback=lookback,
            forecast_len=forecast_len,
            n_top=n_top,
            include_trajectories=True,
            include_timesfm=True,
        )
        # Custom blend if blend_weight != default
        if "timesfm_forecast" in result and timesfm_engine is not None and blend_weight != 0.30:
            result["blended_forecast"] = timesfm_engine.blend_signals(
                omni_return_pct=result.get("predicted_median_return", 0.0),
                omni_direction=result.get("predicted_direction", "UP"),
                omni_confidence=75.0,
                tfm_forecast=result["timesfm_forecast"],
                blend_weight=blend_weight,
            )
        return {"success": True, **result}
    except Exception as e:
        logger.error(f"Hybrid prediction failed for {clean_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/timesfm/{asset_id}/forecast", tags=["TimesFM Foundation Model"])
def get_timesfm_forecast(
    asset_id: str,
    horizon: int = Query(21, ge=5, le=60, description="Forecast horizon in days"),
    lookback: int = Query(128, ge=30, le=512, description="Context history bars"),
) -> Dict[str, Any]:
    """
    **Direct Google TimesFM 3.0 Foundation Price Forecast.**
    Executes in-memory on CUDA/CPU directly using cached weights.
    """
    clean_id = asset_id.strip().upper()
    if not get_asset_by_id(clean_id):
        raise HTTPException(status_code=404, detail=f"Asset '{clean_id}' is not registered.")
    if timesfm_engine is None or not timesfm_engine.is_available():
        raise HTTPException(status_code=503, detail="TimesFM 3.0 is not available on this server.")
    try:
        prices, dates, _ = analog_engine._load_price_data(clean_id)
        fc = timesfm_engine.forecast_prices(prices, horizon=horizon, lookback=lookback)
        if not fc:
            raise HTTPException(status_code=500, detail="TimesFM inference failed to produce forecast.")
        return {
            "success": True,
            "asset_id": clean_id,
            "as_of_date": str(dates[-1])[:10],
            "timesfm_forecast": fc,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"TimesFM forecast failed for {clean_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/timesfm/{asset_id}/volatility", tags=["TimesFM Foundation Model"])
def get_timesfm_volatility(
    asset_id: str,
    horizon: int = Query(21, ge=5, le=60, description="Forecast horizon in days"),
    lookback: int = Query(90, ge=30, le=250, description="Volatility context bars"),
) -> Dict[str, Any]:
    """
    **Direct Google TimesFM 3.0 Forward Volatility Forecast.**
    Predicts 21-day annualized volatility and future volatility regime conditioned on volume.
    """
    clean_id = asset_id.strip().upper()
    if not get_asset_by_id(clean_id):
        raise HTTPException(status_code=404, detail=f"Asset '{clean_id}' is not registered.")
    if timesfm_engine is None or not timesfm_engine.is_available():
        raise HTTPException(status_code=503, detail="TimesFM 3.0 is not available on this server.")
    try:
        _, dates, df = analog_engine._load_price_data(clean_id)
        vol_fc = timesfm_engine.forecast_volatility(df, horizon=horizon, lookback=lookback)
        if not vol_fc:
            raise HTTPException(status_code=500, detail="TimesFM volatility inference failed.")
        return {
            "success": True,
            "asset_id": clean_id,
            "as_of_date": str(dates[-1])[:10],
            "volatility_forecast": vol_fc,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"TimesFM volatility failed for {clean_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/assets", tags=["External Prediction API"])
def list_available_assets() -> Dict[str, Any]:
    """
    **Lists all assets available for prediction with date range coverage.**

    Use this to discover which asset IDs are valid for the prediction endpoints
    and what date ranges have cached data.

    **Example:**
    ```
    GET /api/v1/assets
    ```
    """
    try:
        summaries = analog_engine.get_available_assets_summary()
        return {
            "success": True,
            "count": len(summaries),
            "assets": summaries,
        }
    except Exception as e:
        logger.error(f"Asset listing failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/schema", tags=["External Prediction API"])
def get_prediction_schema() -> Dict[str, Any]:
    """
    **Self-describing JSON schema for prediction responses.**

    Returns the JSON Schema of the single-date prediction response so that
    external tools can auto-discover the structure without reading docs.

    **Example:**
    ```
    GET /api/v1/schema
    ```
    """
    return {
        "success": True,
        "api_version": "v1",
        "endpoints": {
            "predict_single": {
                "method": "GET",
                "path": "/api/v1/predict/{asset_id}",
                "description": "Single-date KNN analog prediction",
                "required_params": ["date"],
                "optional_params": ["lookback", "forecast_len", "n_top", "include_trajectories"],
            },
            "predict_range": {
                "method": "GET",
                "path": "/api/v1/predict/{asset_id}/range",
                "description": "Batch predictions over a date range (ML training feeder)",
                "required_params": ["start_date", "end_date"],
                "optional_params": ["lookback", "forecast_len", "n_top", "step", "include_trajectories", "format"],
            },
            "predict_latest": {
                "method": "GET",
                "path": "/api/v1/predict/{asset_id}/latest",
                "description": "Today's live prediction (most recent available date)",
                "required_params": [],
                "optional_params": ["lookback", "forecast_len", "n_top", "include_trajectories"],
            },
            "list_assets": {
                "method": "GET",
                "path": "/api/v1/assets",
                "description": "List all available assets with date range coverage",
                "required_params": [],
                "optional_params": [],
            },
        },
        "prediction_response_schema": PREDICTION_RESPONSE_SCHEMA,
    }


# --- Static Frontend Serving ---
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/favicon.ico")
    def serve_favicon():
        ico = WEB_DIR / "favicon.ico"
        if ico.exists():
            return FileResponse(str(ico))
        return Response(status_code=404)

    @app.get("/favicon.svg")
    def serve_favicon_svg():
        svg = WEB_DIR / "favicon.svg"
        if svg.exists():
            return FileResponse(str(svg), media_type="image/svg+xml")
        return Response(status_code=404)

    @app.get("/")
    def serve_ui():
        index_file = WEB_DIR / "index.html"
        if index_file.exists():
            return FileResponse(str(index_file))
        return {"message": "Web UI index.html not found."}
