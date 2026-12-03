"""
API - trade journal (records, reconcile, manual close) and the live P&L / performance dashboard.
"""

import logging
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Query

from api.context import pipeline
from core.portfolio_analytics import get_full_performance_dashboard_data

logger = logging.getLogger("JournalRouter")

router = APIRouter(prefix="/api", tags=["Trade Journal & Performance Analytics"])


@router.get("/journal")
def get_journal(
    limit: int = Query(100, ge=1, le=1000),
    asset_id: Optional[str] = Query(None, description="Filter by asset ticker (e.g. BTC, ETH)"),
    filter_type: Optional[str] = Query("all", description="Filter type: all, closed, active, abstain"),
    direction: Optional[str] = Query(None, description="Filter by direction: LONG, SHORT, ABSTAIN"),
) -> Dict[str, Any]:
    """Retrieves the real trade journal (audit records, closed trades and open positions), marked at the live quotes."""
    return pipeline.journal.get_enriched_records(
        limit=limit,
        asset_id=asset_id,
        filter_type=filter_type,
        direction=direction,
        live_prices=_live_prices(),
    )


@router.post("/journal/reconcile")
def reconcile_journal_trades() -> Dict[str, Any]:
    """
    Evaluates open strategy trades against the price bars and books the ones their strategy ended (flat, other side, stop).
    """
    try:
        res = pipeline.journal.reconcile_and_persist_trades()
        return {"success": True, **res}
    except Exception as e:
        logger.error(f"Journal reconciliation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/journal/{trade_id}/close")
def close_journal_trade(
    trade_id: str,
    exit_price: Optional[float] = Query(None, gt=0, description="Exit price; defaults to the current mark"),
) -> Dict[str, Any]:
    """Manually closes one open trade (a strategy trade otherwise stays open until its strategy ends it)."""
    try:
        closed = pipeline.journal.close_trade_manually(trade_id, exit_price=exit_price, live_prices=_live_prices())
        return {"success": True, "trade": closed}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Manual close failed for {trade_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


def _live_prices() -> Dict[str, float]:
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
    return live_prices


@router.get("/performance")
def get_performance_dashboard(
    asset_id: Optional[str] = Query(None, description="Optional filter by asset ticker (e.g. BTC, ETH)"),
    timeframe: str = Query("1Y", description="Timeframe: 1M, 3M, 6M, 1Y, 3Y, 5Y, ALL"),
    initial_capital: Optional[float] = Query(None, description="Initial capital for equity curve calculations"),
) -> Dict[str, Any]:
    """
    Real forward-trade performance (synthetic replay cards are never included):
    - Institutional risk metrics (Sharpe, Sortino, Profit Factor, Drawdown, Expectancy) over closed real trades
    - Active open positions with live prices
    - Cumulative equity curves and benchmark overlays (S&P 500 & BTC)
    - Asset-by-asset profit attribution
    """
    try:
        capital = initial_capital or float(pipeline.settings.get("capital", 1000.0))
        live_prices = _live_prices()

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
