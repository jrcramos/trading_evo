"""
OmniKNN API - Analog Search & ML Training Dataset Export Router
Provides walk-forward historical analog matching, trajectory matrices, and ML-ready flat datasets.
"""

import io
import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query, Response

from api.context import analog_engine
from core.data_engine import get_asset_by_id, load_assets_registry

logger = logging.getLogger("OmniKNN-AnalogsExportRouter")

router = APIRouter(prefix="/api", tags=["Analog Search & ML Training Export"])


@router.get("/analogs/{asset_id}/current")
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


@router.get("/analogs/{asset_id}/history")
def get_analog_history(
    asset_id: str,
    lookback: int = Query(28, ge=7, le=120),
    forecast_len: int = Query(21, ge=5, le=60),
    n_top: int = Query(10, ge=3, le=50),
    step: int = Query(1, ge=1, le=63, description="Compute every N-th day (use 21 for non-overlapping cycles)"),
    start_date: Optional[str] = Query(None, description="Start date filter (YYYY-MM-DD)"),
    end_date: Optional[str] = Query(None, description="End date filter (YYYY-MM-DD)"),
    include_trajectories: bool = Query(False, description="Include full 22-point trajectory arrays per analog"),
    engine_mode: Optional[str] = Query(None, description="Engine mode: 'pca_cluster' or 'spearman'"),
) -> Dict[str, Any]:
    """
    Walk-forward historical analog predictions across every valid date.
    Returns the top-N analogs that were matched using only data available at that time.
    """
    if not get_asset_by_id(asset_id):
        raise HTTPException(status_code=404, detail=f"Asset '{asset_id}' not found.")
    try:
        records = analog_engine.compute_historical_analog_series(
            asset_id=asset_id, lookback=lookback, forecast_len=forecast_len,
            n_top=n_top, step=step, start_date=start_date, end_date=end_date,
            include_trajectories=include_trajectories, engine_mode=engine_mode,
        )
        return {"success": True, "asset_id": asset_id.upper(), "count": len(records), "records": records}
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Analog history failed for {asset_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/analogs/{asset_id}/accuracy")
def get_analog_accuracy(
    asset_id: str,
    lookback: int = Query(28, ge=7, le=120),
    forecast_len: int = Query(21, ge=5, le=60),
    n_top: int = Query(10, ge=3, le=50),
    step: int = Query(1, ge=1, le=63),
    engine_mode: Optional[str] = Query(None, description="Engine mode: 'pca_cluster' or 'spearman'"),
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
            n_top=n_top, step=step, engine_mode=engine_mode,
        )
        return {"success": True, **stats}
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Analog accuracy failed for {asset_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/export/{asset_id}/training-dataset")
def export_training_dataset(
    asset_id: str,
    lookback: int = Query(28, ge=7, le=120),
    forecast_len: int = Query(21, ge=5, le=60),
    n_top: int = Query(10, ge=3, le=50),
    step: int = Query(1, ge=1, le=63),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None),
    format: str = Query("json", pattern="^(json|csv)$", description="Output format: json or csv"),
    engine_mode: Optional[str] = Query(None, description="Engine mode: 'pca_cluster' or 'spearman'"),
) -> Any:
    """Exports a flat, ML-ready training dataset."""
    if not get_asset_by_id(asset_id):
        raise HTTPException(status_code=404, detail=f"Asset '{asset_id}' not found.")
    try:
        result = analog_engine.export_training_dataset(
            asset_id=asset_id, lookback=lookback, forecast_len=forecast_len,
            n_top=n_top, step=step, start_date=start_date, end_date=end_date,
            output_format=format, engine_mode=engine_mode,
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


@router.get("/export/{asset_id}/analog-trajectories")
def export_analog_trajectories(
    asset_id: str,
    lookback: int = Query(28, ge=7, le=120),
    forecast_len: int = Query(21, ge=5, le=60),
    n_top: int = Query(10, ge=3, le=50),
    step: int = Query(21, ge=1, le=63, description="Default step=21 for non-overlapping cycles"),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None),
) -> Dict[str, Any]:
    """Exports full per-day analog trajectory matrices for sequence modeling."""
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


@router.get("/export/{asset_id}/signal-history")
def export_signal_history(
    asset_id: str,
    limit: int = Query(500, ge=1, le=5000),
) -> Dict[str, Any]:
    """Exports signal history from trade journal in flat ML-ready format."""
    clean_id = asset_id.strip().upper()
    all_signals = analog_engine.export_signal_history(limit=limit)
    filtered = [s for s in all_signals if s.get("asset_id", "").upper() == clean_id]
    return {"success": True, "asset_id": clean_id, "count": len(filtered), "signals": filtered}


@router.get("/export/bulk")
def export_bulk_training_data(
    lookback: int = Query(28, ge=7, le=120),
    forecast_len: int = Query(21, ge=5, le=60),
    n_top: int = Query(10, ge=3, le=50),
    step: int = Query(21, ge=1, le=63, description="Step between prediction days (21 = non-overlapping)"),
    assets: Optional[str] = Query(None, description="Comma-separated asset IDs. Default: all."),
    format: str = Query("json", pattern="^(json|csv)$"),
) -> Any:
    """Exports training data across multiple registered assets in one call."""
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
