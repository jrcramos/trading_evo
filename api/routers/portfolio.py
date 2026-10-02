"""
OmniKNN API - Risk-Managed Portfolio (Trade Brain)
A long-only, volatility-budgeted portfolio of the hub's assets. It forecasts nothing and never touches the trade journal.
"""

import logging
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Query

from api.context import pipeline
from core.trade_brain import BrainConfig, cached_report

logger = logging.getLogger("OmniKNN-PortfolioRouter")

router = APIRouter(prefix="/api/portfolio", tags=["Risk-Managed Portfolio"])


def _ids(csv: Optional[str]) -> tuple:
    return tuple(sorted({x.strip().upper() for x in (csv or "").split(",") if x.strip()}))


@router.get("/trade-brain")
def get_trade_brain(
    capital: Optional[float] = Query(None, gt=0, le=1e9, description="Dollars to size the holdings with (default: the app's capital setting)"),
    target_vol: float = Query(0.10, ge=0.03, le=0.30, description="Annualised volatility target of the whole book"),
    trend_filter: bool = Query(False, description="Defensive mode: hold an asset only above its 200-day average and up over 12 months"),
    include: Optional[str] = Query(None, description="Comma-separated asset ids to hold even if their class is not held (e.g. GOLD)"),
    exclude: Optional[str] = Query(None, description="Comma-separated asset ids never to hold"),
    since: str = Query("2010-01-01", pattern=r"^\d{4}-\d{2}-\d{2}$", description="Start of the chart and the first stats row"),
) -> Dict[str, Any]:
    """Target holdings, backtest versus the same assets without risk control and versus the S&P 500, and the survivor-free method check."""
    try:
        cap = float(capital if capital is not None else (pipeline.settings.get("capital") or 1000.0))
        cfg = BrainConfig(target_vol=target_vol, trend_filter=trend_filter, include=_ids(include), exclude=_ids(exclude))
        report = cached_report(cap, cfg, since)
        if not report.get("success"):
            raise HTTPException(status_code=503, detail=report.get("error", "Trade Brain unavailable"))
        return report
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Trade Brain report failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
