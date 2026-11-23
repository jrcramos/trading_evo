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
    Evaluates active forward trades against historical bars and marks
    concluded trades (21-day horizon or TP/SL hit) as officially CLOSED.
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
    """Manually closes one open trade (otherwise it stays open until its target, stop or 21-bar horizon)."""
    try:
        closed = pipeline.journal.close_trade_manually(trade_id, exit_price=exit_price, live_prices=_live_prices())
        return {"success": True, "trade": closed}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Manual close failed for {trade_id}: {e}", exc_info=True)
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


def _ledger_snapshot() -> Optional[Dict[str, Any]]:
    """Resolve what can be resolved and return the small progress summary the dashboard shows (None if unavailable)."""
    try:
        from core import forward_ledger

        forward_ledger.resolve()
        rep = forward_ledger.report()
        snap = {k: rep.get(k) for k in (
            "logged_rows", "resolved_rows", "first_logged", "first_resolved_expected", "min_independent_favorable", "status")}
        fav = rep.get("favorable") or {}
        snap["favorable_independent"] = fav.get("independent_trades", 0)
        return snap
    except Exception as e:
        logger.warning(f"Forward ledger snapshot unavailable: {e}")
        return None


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
    - Live scoreboard: results against the same-window market, always-long, a direction-blind caller and a coin flip
    - Institutional risk metrics (Sharpe, Sortino, Profit Factor, Drawdown, Expectancy) over closed real trades
    - Active open positions with live prices, TP/SL progress and R-multiples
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
            ledger=_ledger_snapshot(),
        )
    except Exception as e:
        logger.error(f"Error computing performance dashboard: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/live-scoreboard")
def get_live_scoreboard() -> Dict[str, Any]:
    """The honest live scoreboard alone (see core/live_scoreboard.py)."""
    try:
        live_prices = _live_prices()
        data = pipeline.journal.get_enriched_records(limit=None, live_prices=live_prices)
        dash = get_full_performance_dashboard_data(
            journal_records=data.get("records", []),
            live_prices=live_prices,
            ledger=_ledger_snapshot(),
        )
        return dash["scoreboard"]
    except Exception as e:
        logger.error(f"Error computing live scoreboard: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
