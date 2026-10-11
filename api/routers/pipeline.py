"""
OmniKNN API - Pipeline, Jobs & Backtest Execution Router
Handles single/multi-asset forecasting, 63-model optimization, background job monitoring, and backtesting.
"""

import logging
from typing import Any, Dict, Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query

from api.context import pipeline
from core.data_engine import get_asset_by_id
from core.pipeline import RunCancelled

logger = logging.getLogger("OmniKNN-PipelineRouter")

router = APIRouter(prefix="/api", tags=["Pipeline & Execution Engine"])


@router.post("/pipeline/run/{asset_id}")
def run_asset_pipeline(
    asset_id: str,
    force_refresh: bool = Query(False),
    force_rebuild_model: bool = Query(False),
    dispatch_discord: bool = Query(False),
    scenario: int = Query(1, ge=1, le=2, description="Execution scenario (1: Today's prediction, 2: Full reset)"),
) -> Dict[str, Any]:
    """Executes pipeline for a single asset with scenario 1 (today's prediction) or 2 (full reset)."""
    try:
        signal = pipeline.run_pipeline(
            asset_id=asset_id,
            force_refresh=force_refresh or (scenario > 1),
            force_rebuild_model=force_rebuild_model or (scenario == 2),
            dispatch_discord=dispatch_discord,
            scenario=scenario,
        )
        return {"success": True, "signal": signal, "scenario": scenario}
    except RunCancelled as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        logger.error(f"Pipeline execution failed for {asset_id} (Scenario {scenario}): {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/pipeline/optimize/{asset_id}")
def optimize_asset_endpoint(asset_id: str) -> Dict[str, Any]:
    """
    Executes the Scenario 2 full reset for this asset:
    Screens candidate features via IC, optimizes 63-model ensemble,
    tunes 3D selective thresholds, and updates the walk-forward backtest.
    """
    if not get_asset_by_id(asset_id):
        raise HTTPException(status_code=404, detail=f"Asset '{asset_id}' not found.")

    try:
        res = pipeline.optimize_asset(asset_id)
        return res
    except Exception as e:
        logger.error(f"Asset optimization failed for {asset_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/pipeline/run-all")
def run_all_assets_pipeline(
    force_refresh: bool = Query(False),
    dispatch_discord: bool = Query(False),
    scenario: int = Query(1, ge=1, le=2, description="Execution scenario (1: Today's prediction, 2: Full reset)"),
) -> Dict[str, Any]:
    """Executes the pipeline across all registered assets with scenario 1 (today's prediction) or 2 (full reset)."""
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


@router.post("/pipeline/optimize-all")
def optimize_all_assets_endpoint(
    background: bool = Query(True, description="Run in background tasks"),
    background_tasks: BackgroundTasks = None,
) -> Dict[str, Any]:
    """
    Executes the Scenario 2 full reset across all registered assets:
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
        raise HTTPException(status_code=500, detail=str(e))


# --- Background Job Execution Engine (Persistent Across Refreshes) ---

@router.post("/jobs/start")
def start_job_endpoint(
    scenario: int = Query(1, ge=1, le=2, description="Execution scenario (1: Today's prediction, 2: Full reset)"),
    asset_id: str = Query("ALL", description="Target asset ticker, comma-separated list, or ALL"),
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


@router.get("/jobs/active")
def get_active_job_endpoint() -> Dict[str, Any]:
    """Returns the currently active job or recent job for persistent UI reconnection."""
    from core.job_manager import get_job_manager
    jm = get_job_manager()
    job = jm.get_active_job()
    return {
        "active": bool(job and job.status == "RUNNING"),
        "job": job.to_dict() if job else None,
    }


@router.get("/jobs/{job_id}")
def get_job_endpoint(job_id: str) -> Dict[str, Any]:
    """Returns status, progress, and logs for a specific job."""
    from core.job_manager import get_job_manager
    jm = get_job_manager()
    job = jm.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return {"success": True, "job": job.to_dict()}


@router.post("/jobs/{job_id}/cancel")
def cancel_job_endpoint(job_id: str) -> Dict[str, Any]:
    """Cancels the job and every other scenario run in flight, killing their MATLAB / research processes."""
    from core.job_manager import get_job_manager
    jm = get_job_manager()
    cancelled = jm.cancel_job(job_id)
    if not cancelled:
        raise HTTPException(status_code=400, detail=f"Job '{job_id}' could not be cancelled or is not running.")
    return {"success": True, "message": "All running scenario jobs cancelled: nothing more is journaled or posted."}


@router.post("/jobs/dismiss")
def dismiss_job_endpoint(job_id: Optional[str] = Query(None)) -> Dict[str, Any]:
    """Dismisses a completed, failed, or cancelled job banner from active status."""
    from core.job_manager import get_job_manager
    jm = get_job_manager()
    dismissed = jm.dismiss_job(job_id)
    return {"success": True, "dismissed": dismissed}


@router.get("/backtest/{asset_id}")
def get_backtest(asset_id: str) -> Dict[str, Any]:
    """Retrieves cached walk-forward backtest results for an asset."""
    try:
        results = pipeline.load_matlab_backtest(asset_id)
        return {"success": True, "backtest": results}
    except Exception as e:
        raise HTTPException(status_code=404, detail=f"No backtest results found for {asset_id}. Please execute backtest first.")


@router.post("/backtest/{asset_id}")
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


@router.post("/signals/dispatch/{asset_id}")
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
