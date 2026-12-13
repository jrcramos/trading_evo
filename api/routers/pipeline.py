"""
API - runs and background jobs: one asset's or every asset's strategy run (Scenario 1 = today, 2 = full price reset), job status,
cancel, and re-posting a card to Discord.
"""

import logging
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Query

from api.context import pipeline
from core.pipeline import RunCancelled

logger = logging.getLogger("PipelineRouter")

router = APIRouter(prefix="/api", tags=["Pipeline & Execution Engine"])


@router.post("/pipeline/run/{asset_id}")
def run_asset_pipeline(
    asset_id: str,
    force_refresh: bool = Query(False),
    force_rebuild_model: bool = Query(False),
    dispatch_discord: bool = Query(False),
    scenario: int = Query(1, ge=1, le=2, description="Execution scenario (1: Today's prediction, 2: Full reset)"),
) -> Dict[str, Any]:
    """Executes pipeline for a single asset with scenario 1 (today's reading) or 2 (full reset)."""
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


@router.post("/pipeline/run-all")
def run_all_assets_pipeline(
    force_refresh: bool = Query(False),
    dispatch_discord: bool = Query(False),
    scenario: int = Query(1, ge=1, le=2, description="Execution scenario (1: Today's prediction, 2: Full reset)"),
) -> Dict[str, Any]:
    """Executes the pipeline across all registered assets with scenario 1 (today's reading) or 2 (full reset)."""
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


@router.post("/signals/dispatch/{asset_id}")
def dispatch_signal_discord(asset_id: str) -> Dict[str, Any]:
    """Generates the latest trade signal and sends it immediately to the Discord webhook. The prices are downloaded first, as for
    a Run (2026-12-13): the cached file may hold live-quote bars and miss days, and this run journals and posts what it reads."""
    try:
        signal = pipeline.run_pipeline(asset_id=asset_id, force_refresh=True, dispatch_discord=True)
        return {
            "success": signal.get("discord_dispatched", False),
            "signal": signal,
            "message": "Signal successfully posted to Discord." if signal.get("discord_dispatched") else "Failed to send to Discord. Check webhook URL in Settings.",
        }
    except Exception as e:
        logger.error(f"Discord dispatch failed for {asset_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))
