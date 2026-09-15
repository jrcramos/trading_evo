"""
OmniKNN Trading Hub - FastAPI Backend Server
Provides RESTful APIs for multi-asset orchestration, pipeline execution,
backtesting, Discord dispatch, trade journaling, and serving the Web UI.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from core.data_engine import get_asset_by_id, load_assets_registry, save_assets_registry
from core.pipeline import OmniKNNPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("OmniKNN-API")

app = FastAPI(
    title="OmniKNN Trading Prediction Hub",
    description="Institutional-grade regime-conditional KNN analog forecasting and orchestration hub",
    version="2.0.0",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize master pipeline (v2.1.0 with interactive analog trajectory overlays)
pipeline = OmniKNNPipeline()

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


# Cache-control middleware to prevent browser stale-cache issues
@app.middleware("http")
async def add_no_cache_headers(request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/static") or request.url.path == "/" or request.url.path.endswith(".html"):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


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
    discord_bot_name: Optional[str] = None
    discord_avatar_url: Optional[str] = None
    auto_run_enabled: Optional[bool] = None
    auto_run_time: Optional[str] = None


class WebhookTestRequest(BaseModel):
    webhook_url: str


# --- API Routes ---

@app.get("/api/status")
def get_status() -> Dict[str, Any]:
    """Returns hub system status and version info."""
    assets = load_assets_registry()
    matlab_dir = Path(__file__).resolve().parent.parent / "matlab_engine"
    mat_models = list((matlab_dir / "data").glob("*_knn_model.mat")) + list(matlab_dir.glob("knn_model.mat"))
    return {
        "status": "ONLINE",
        "name": "OmniKNN Trading Prediction Hub",
        "version": "2.0.0",
        "engine": "MATLAB R2025b (Native Quantitative Core)",
        "tracked_assets_count": len(assets),
        "models_cached": len(mat_models),
    }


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


@app.get("/api/live-prices")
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
    asset_id: str = Query("ALL", description="Target asset ticker (e.g. BTC, ETH) or ALL"),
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
def get_journal(limit: int = Query(50, ge=1, le=500)) -> Dict[str, Any]:
    """Retrieves trade journal audit records."""
    records = pipeline.journal.get_records(limit=limit)
    return {"records": records, "count": len(records)}


@app.get("/api/settings")
def get_settings() -> Dict[str, Any]:
    """Retrieves current application settings."""
    return {"settings": pipeline.settings}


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
