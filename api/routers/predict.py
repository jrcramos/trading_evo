"""
OmniKNN API - External Prediction API v1 & TimesFM 3.0 Router
Provides external consumers, algorithmic bots, and researchers with clean forecasting endpoints.
"""

import logging
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Query, Response

from api.context import analog_engine, timesfm_engine
from core.data_engine import get_asset_by_id

logger = logging.getLogger("OmniKNN-PredictRouter")

router = APIRouter(tags=["External Prediction API & TimesFM"])

PREDICTION_RESPONSE_SCHEMA = {
    "type": "object",
    "description": "KNN analog prediction for a single date. Walk-forward safe.",
    "properties": {
        "asset_id": {"type": "string"},
        "query_date": {"type": "string", "format": "date"},
        "resolved_date": {"type": "string", "format": "date"},
        "close": {"type": "number"},
        "regime": {"type": "integer", "enum": [1, 2, 3]},
        "regime_name": {"type": "string"},
        "lookback": {"type": "integer"},
        "forecast_len": {"type": "integer"},
        "n_analogs_found": {"type": "integer"},
        "predicted_direction": {"type": "string", "enum": ["UP", "DOWN", "NEUTRAL"]},
        "predicted_median_return": {"type": "number"},
        "predicted_mean_return": {"type": "number"},
        "predicted_p5_return": {"type": ["number", "null"], "description": "5% point of the 21-bar return in % from `close` (mixture-of-experts range, today's prediction only)"},
        "predicted_p25_return": {"type": "number", "description": "25% point in %: the mixture-of-experts range for today's prediction, else the analogs' quartile"},
        "predicted_p75_return": {"type": "number", "description": "75% point in %: as predicted_p25_return"},
        "predicted_p95_return": {"type": ["number", "null"], "description": "95% point in % (mixture-of-experts range, today's prediction only)"},
        "analog_p25_return": {"type": "number", "description": "the analogs' own 25% quartile (what predicted_p25_return was before the range engine)"},
        "analog_p75_return": {"type": "number"},
        "range_source": {"type": "string", "enum": ["moe", "analogs"], "description": "moe = the volatility-routed mixture of experts (same range as the forecast fan and the trade card)"},
        "range_note": {"type": "string"},
        "range": {"type": "object", "description": "present when range_source is moe: p5..p95 in %, anchor_date / anchor_price, trained_through, and (with include_trajectories) 21-point price paths"},
        "analog_bullish_pct": {"type": "number"},
        "conformal_nonconformity": {"type": "number", "description": "Inductive Conformal Non-Conformity score alpha_t (Vovk et al.). <= 0.88 indicates In-Distribution; > 0.88 indicates an out-of-distribution anomaly (gated to ABSTAIN)."},
        "conformal_in_distribution": {"type": "boolean", "description": "True if alpha_t <= 0.88, False if Out-of-Distribution Anomaly"},
        "conformal_regime": {"type": "string", "enum": ["in_distribution", "conformal_anomaly", "uncalibrated"]},
        "hybrid_mode": {"type": "string", "description": "Active dynamical regime (smap_contractive, smap_orc_limit_cycle, smap_momentum_expansion, dwb_barycenter)"},
        "spectral_radius": {"type": "number", "description": "Jacobian spectral radius rho(J_t) governing contractive stability"},
        "analogs": {"type": "array"},
        "ground_truth": {"type": ["object", "null"]},
    },
}


@router.get("/api/v1/predict/{asset_id}")
def predict_single_date(
    asset_id: str,
    date: Optional[str] = Query(None, description="Target date (YYYY-MM-DD). Defaults to latest available trading day."),
    lookback: int = Query(28, ge=7, le=120),
    forecast_len: int = Query(21, ge=5, le=60),
    n_top: int = Query(10, ge=3, le=50),
    include_trajectories: bool = Query(True),
    engine_mode: Optional[str] = Query(None, description="Engine mode: 'pca_cluster' or 'spearman'"),
) -> Dict[str, Any]:
    """Single-date KNN analog prediction for any historical date or today's live prediction."""
    if not get_asset_by_id(asset_id):
        raise HTTPException(status_code=404, detail=f"Asset '{asset_id.upper()}' is not registered.")
    try:
        result = analog_engine.predict_for_date(
            asset_id=asset_id,
            date_str=date,
            lookback=lookback,
            forecast_len=forecast_len,
            n_top=n_top,
            include_trajectories=include_trajectories,
            engine_mode=engine_mode,
        )
        return {"success": True, **result}
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"External predict failed for {asset_id} on {date}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/api/v1/predict/{asset_id}/range")
def predict_date_range(
    asset_id: str,
    start_date: str = Query(..., description="Start date (YYYY-MM-DD)"),
    end_date: str = Query(..., description="End date (YYYY-MM-DD)"),
    lookback: int = Query(28, ge=7, le=120),
    forecast_len: int = Query(21, ge=5, le=60),
    n_top: int = Query(10, ge=3, le=50),
    step: int = Query(21, ge=1, le=63, description="Predict every N-th day (21 = non-overlapping)"),
    include_trajectories: bool = Query(False),
    format: str = Query("json", pattern="^(json|csv)$"),
    engine_mode: Optional[str] = Query(None, description="Engine mode: 'pca_cluster' or 'spearman'"),
) -> Any:
    """Batch predictions over a date range — the ML training feeder endpoint."""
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
            engine_mode=engine_mode,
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


@router.get("/api/v1/predict/{asset_id}/latest")
def predict_latest(
    asset_id: str,
    lookback: int = Query(28, ge=7, le=120),
    forecast_len: int = Query(21, ge=5, le=60),
    n_top: int = Query(10, ge=3, le=50),
    include_trajectories: bool = Query(True),
) -> Dict[str, Any]:
    """Today's live prediction — shorthand for the most recent available date."""
    if not get_asset_by_id(asset_id):
        raise HTTPException(status_code=404, detail=f"Asset '{asset_id.upper()}' is not registered.")
    try:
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


@router.get("/api/v1/predict/{asset_id}/hybrid")
def predict_hybrid(
    asset_id: str,
    lookback: int = Query(28, ge=7, le=120),
    forecast_len: int = Query(21, ge=5, le=60),
    n_top: int = Query(10, ge=3, le=50),
    blend_weight: float = Query(0.30, ge=0.0, le=1.0, description="Weight given to TimesFM 3.0 (0.0 to 1.0)"),
) -> Dict[str, Any]:
    """Hybrid OmniKNN + Google TimesFM 3.0 Foundation Forecast."""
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


@router.get("/api/timesfm/{asset_id}/forecast")
def get_timesfm_forecast(
    asset_id: str,
    horizon: int = Query(21, ge=5, le=60, description="Forecast horizon in days"),
    lookback: int = Query(512, ge=30, le=512, description="Context history bars (512 backtested best)"),
) -> Dict[str, Any]:
    """Direct Google TimesFM 3.0 Foundation Price Forecast."""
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


@router.get("/api/timesfm/{asset_id}/volatility")
def get_timesfm_volatility(
    asset_id: str,
    horizon: int = Query(21, ge=5, le=60, description="Forecast horizon in days"),
    lookback: int = Query(90, ge=30, le=250, description="Volatility context bars"),
) -> Dict[str, Any]:
    """Direct Google TimesFM 3.0 Forward Volatility Forecast."""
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


@router.get("/api/v1/assets")
def list_available_assets() -> Dict[str, Any]:
    """Lists all assets available for prediction with date range coverage."""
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


@router.get("/api/v1/schema")
def get_prediction_schema() -> Dict[str, Any]:
    """Self-describing JSON schema for prediction responses."""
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
