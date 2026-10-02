"""
OmniKNN API - Mixture-of-experts range engine (core/moe_engine.py).

Read-only: the 21-bar range of every asset, how the experts were weighted, and the out-of-time evidence behind it. Since 2026-10-02 this range is the
fan's P5 / P25 / P75 / P95 and the card's stop-loss; it does not decide direction.
"""

import logging
from typing import Any, Dict

from fastapi import APIRouter, HTTPException

logger = logging.getLogger("OmniKNN-MoERouter")

router = APIRouter(prefix="/api/moe", tags=["Mixture-of-Experts Range"])


@router.get("/status")
def moe_status() -> Dict[str, Any]:
    """Whether the trained models exist, what they were trained through, and the evidence file's verdict."""
    from core.moe_engine import get_engine

    eng = get_engine()
    if not eng.available():
        return {"available": False, "note": "models/moe is empty: train it once with `python -m core.moe_train` (about 2 hours on a GPU)."}
    eng._load()
    meta = (eng._moe.meta if eng._moe else {}) or {}
    rep = eng.report()
    return {"available": True, "trained_through": meta.get("trained_through"), "created": meta.get("created"), "rows": meta.get("n_rows"),
            "experts": getattr(eng._moe, "gate_experts", []), "verdict": rep.get("verdict"), "evidence": rep.get("confirmation")}


@router.get("/readings")
def moe_readings() -> Dict[str, Any]:
    """The latest reading of every asset (computed once per data version, then cached)."""
    from core.moe_engine import get_engine

    eng = get_engine()
    if not eng.available():
        raise HTTPException(status_code=503, detail="The mixture-of-experts models are not trained yet.")
    res = eng.readings()
    if not res:
        raise HTTPException(status_code=503, detail="The mixture-of-experts readings could not be computed (see the server log).")
    return {"success": True, "readings": res}


@router.get("/readings/{asset_id}")
def moe_reading(asset_id: str) -> Dict[str, Any]:
    from core.moe_engine import get_engine

    eng = get_engine()
    if not eng.available():
        raise HTTPException(status_code=503, detail="The mixture-of-experts models are not trained yet.")
    r = eng.reading(asset_id)
    if r is None:
        raise HTTPException(status_code=404, detail=f"No reading for {asset_id.upper()}.")
    return {"success": True, "asset_id": asset_id.upper(), "reading": r}
