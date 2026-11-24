"""
OmniKNN API - Market Data & Assets Router
Handles asset registry, multi-timeframe history explorers, studio feeds, indicators, and live quotes.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query, Response

from api.context import pipeline
from api.schemas import AssetCreateRequest
from core.data_engine import get_asset_by_id, load_assets_registry, save_assets_registry
from core.indicator_catalog import get_full_indicator_catalog

logger = logging.getLogger("OmniKNN-MarketRouter")

router = APIRouter(prefix="/api", tags=["Market Data & Assets"])


@router.get("/assets")
def list_assets() -> Dict[str, Any]:
    """Lists all configured assets with their current price, market metrics, and last saved signal.
    Shows the saved readings at once; today's refresh (market context, range, ledger) runs in the background and
    `readings_refresh` tells the page when newer readings are in."""
    refresh_status = pipeline.start_readings_refresh()
    assets = load_assets_registry()
    summaries = []
    from core import app_settings

    for a in assets:
        asset_id = a["id"]
        try:
            summary = pipeline.data_engine.get_market_summary(asset_id)
        except Exception:
            summary = {"current_price": 0.0, "change_24h_pct": 0.0, "bars_count": 0}

        # Automatically load latest signal from MATLAB / disk cache so dashboard is never empty
        last_sig = None
        try:
            last_sig = pipeline.load_matlab_signal(asset_id, refresh=False)
        except Exception as e:
            logger.warning(f"Failed to load last signal for {asset_id}: {e}")

        acc = pipeline.get_asset_accuracy(asset_id)
        summaries.append({
            **a,
            # Settings 'Trading' (2026-11-23): the main page's run target defaults to these
            "traded": app_settings.is_traded(asset_id, pipeline.settings),
            "market": summary,
            "last_signal": last_sig,
            "historical_accuracy": acc,
        })

    return {"assets": summaries, "readings_refresh": refresh_status}


@router.get("/assets/{asset_id}/signal")
def asset_signal(asset_id: str) -> Dict[str, Any]:
    """One asset's saved card, as /assets gives it (no run, no refresh): the Market Matrix redraws a card right after its trade module
    is switched instead of waiting for all assets to be rebuilt."""
    clean = asset_id.strip().upper()
    if not get_asset_by_id(clean):
        raise HTTPException(status_code=404, detail=f"Unknown asset '{clean}'.")
    return {"id": clean, "last_signal": pipeline.load_matlab_signal(clean, refresh=False),
            "historical_accuracy": pipeline.get_asset_accuracy(clean)}


@router.get("/readings/refresh-status")
def readings_refresh_status() -> Dict[str, Any]:
    """Whether the background refresh of today's readings is running, and what it changed when it finished."""
    return pipeline.readings_refresh_status()


@router.post("/assets")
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


@router.delete("/assets/{asset_id}")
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


@router.get("/assets/{asset_id}/history")
def get_asset_history(
    asset_id: str,
    timeframe: str = Query("30d", pattern="^(1d|24h|7d|30d|1m|1mo|1y|12m|all)$"),
) -> Dict[str, Any]:
    """
    Returns historical price series across 1D (15m intraday), 7D (1h bars), 30D (daily), 1Y (daily), or ALL.
    """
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


def _dump_json(data: Any) -> bytes:
    try:
        import orjson
        return orjson.dumps(data, option=orjson.OPT_SERIALIZE_NUMPY | orjson.OPT_NON_STR_KEYS)
    except ImportError:
        return json.dumps(data, default=lambda o: o.item() if hasattr(o, "item") else str(o), allow_nan=False).encode("utf-8")


@router.get("/assets/{asset_id}/studio")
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
    no_cache = {"Cache-Control": "no-cache, no-store, must-revalidate, max-age=0", "Pragma": "no-cache", "Expires": "0"}
    response.headers.update(no_cache)
    if not get_asset_by_id(asset_id):
        raise HTTPException(status_code=404, detail=f"Asset '{asset_id}' not found.")

    try:
        data = pipeline.data_engine.get_studio_chart_data(asset_id=asset_id, horizon=horizon)
        # A few MB of number lists: FastAPI's default encoder took several seconds on them, orjson takes milliseconds
        return Response(content=_dump_json(data), media_type="application/json", headers=no_cache)
    except ValueError as ve:
        raise HTTPException(status_code=404, detail=str(ve))
    except Exception as e:
        logger.error(f"Failed to fetch studio data for {asset_id} ({horizon}): {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/studio/indicators/catalog")
def get_studio_indicators_catalog() -> Dict[str, Any]:
    """
    Returns the comprehensive catalog of 222+ indicators from make_inputs.m,
    trend overlays, and OmniKNN forecasts for TradingView-style search, filtering, and selection.
    """
    features_json = Path(__file__).resolve().parent.parent.parent / "matlab_engine" / "data" / "make_inputs_all_feature_names.json"
    feat_names = []
    if features_json.exists():
        try:
            with open(features_json, "r", encoding="utf-8") as f:
                feat_names = json.load(f)
        except Exception as e:
            logger.warning(f"Could not read make_inputs_all_feature_names.json: {e}")
    return get_full_indicator_catalog(feat_names)


@router.get("/live-prices")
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
