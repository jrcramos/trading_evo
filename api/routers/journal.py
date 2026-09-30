"""
OmniKNN API - Trade Journal & Performance Analytics Router
Handles SQLite audit logging, automated reconciliation, and live mark-to-market performance analytics.
"""

import logging
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Query

from api.context import pipeline
from core.portfolio_analytics import get_full_performance_dashboard_data

logger = logging.getLogger("OmniKNN-JournalRouter")

router = APIRouter(prefix="/api", tags=["Trade Journal & Performance Analytics"])


@router.get("/journal")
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


@router.post("/journal/reconcile")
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


@router.get("/forward-ledger")
def get_forward_ledger() -> Dict[str, Any]:
    """
    Live out-of-sample test of the market-context filter: every reading logged once per asset and bar, resolved 21 bars
    later (direction and two fixed take-profit / stop brackets). The verdict is withheld until enough independent trades
    have resolved, so an early lucky streak cannot be mistaken for skill.
    """
    from core import forward_ledger

    try:
        resolved_now = forward_ledger.resolve()
        return {"success": True, "resolved_now": resolved_now, **forward_ledger.report()}
    except Exception as e:
        logger.error(f"Forward ledger report failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/performance")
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
