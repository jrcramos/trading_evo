"""
OmniKNN API - System, Scheduler & Settings Router
Provides health checks, system metadata, scheduler telemetry, and settings management.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Query, Request

from api.context import pipeline
from api.schemas import SettingsUpdateRequest, WebhookTestRequest
from core import app_settings
from core.allocation import build_allocation
from core.risk_limits import DEFAULT_MAX_PER_CLUSTER, check_new_position
from core.data_engine import get_asset_by_id, load_assets_registry
from core.validation import validate_asset

logger = logging.getLogger("OmniKNN-SystemRouter")

router = APIRouter(prefix="/api", tags=["System & Orchestration"])

MATLAB_DIR = Path(__file__).resolve().parent.parent.parent / "matlab_engine"


@router.get("/status")
def get_status() -> Dict[str, Any]:
    """Returns hub system status, engine version, and cached model counts."""
    assets = load_assets_registry()
    mat_models = list((MATLAB_DIR / "data").glob("*_knn_model.mat")) + list(MATLAB_DIR.glob("knn_model.mat"))
    sched_status = pipeline.scheduler.get_status() if pipeline.scheduler else {"scheduler_active": False}
    return {
        "status": "ONLINE",
        "name": "OmniKNN Trading Prediction Hub",
        "version": "2.0.0",
        "engine": "MATLAB R2025b (Native Quantitative Core)",
        "tracked_assets_count": len(assets),
        "models_cached": len(mat_models),
        "scheduler": sched_status,
    }


@router.get("/validation/{asset_id}")
def get_asset_validation(asset_id: str) -> Dict[str, Any]:
    """Honest out-of-sample validation: non-overlapping accuracy, fixed blocks, walk-forward re-tune, and `holdout_years` (the picked permutation's validation + test years, optimistic)."""
    if not get_asset_by_id(asset_id):
        raise HTTPException(status_code=404, detail=f"Asset '{asset_id.upper()}' is not registered.")
    return validate_asset(get_asset_by_id(asset_id)["id"])


@router.get("/allocation")
def get_capital_allocation(
    capital: Optional[float] = Query(None, gt=0, description="Override capital (defaults to saved setting)"),
    kelly_fraction: float = Query(0.5, gt=0, le=1.0, description="Fraction of full Kelly (0.25 = quarter)"),
    heat_budget_pct: Optional[float] = Query(None, gt=0, le=50, description="Max % of capital lost if every stop hits"),
) -> Dict[str, Any]:
    """Joint, correlation-aware sizing of every active signal (see core/allocation.py)."""
    s = pipeline.settings
    cap = float(capital if capital is not None else s.get("capital", 1000.0))
    lev = float(s.get("default_leverage", app_settings.DEFAULTS["default_leverage"]))
    signals: Dict[str, Dict[str, Any]] = {}
    validations: Dict[str, Dict[str, Any]] = {}
    for asset in load_assets_registry():
        aid = asset["id"].upper()
        sig = pipeline.load_matlab_signal(aid, refresh=False)
        if sig:
            signals[aid] = sig
            validations[aid] = validate_asset(aid)
    # Trades already open: they carry risk the allocator must not hand out again, and a signal that the position limits
    # would refuse (asset already open, correlated group full) must not be sized as if it could be opened.
    try:
        open_now = pipeline.journal.open_positions(reconcile=True)
        cap_cluster = int(s.get("max_open_per_cluster", DEFAULT_MAX_PER_CLUSTER))
        for aid, sig in signals.items():
            if str(sig.get("direction", "")).upper() in ("LONG", "SHORT"):
                verdict = check_new_position(open_now, aid, sig["direction"], cap_cluster, cluster_cap=sig.get("trade_module") != "evo")
                if not verdict["allowed"]:
                    sig["position_blocked"] = True
                    sig["governance_note"] = verdict["reason"]
                    if verdict["code"] == "already_open":
                        sig["already_open"] = True
    except Exception as e:
        logger.warning(f"Allocation: open-position context unavailable ({e})")
        open_now = []
    alloc_mode = str(s.get("allocation_mode", "risk_parity")).lower()
    return build_allocation(
        signals,
        validations,
        open_positions=open_now,
        capital=cap,
        leverage=lev,
        max_risk_pct=float(s.get("risk_per_trade_pct", 2.0)),
        daily_funding_pct=float(s.get("daily_funding", s.get("daily_funding_rate", 0.03))),
        heat_budget_pct=heat_budget_pct,
        kelly_fraction=kelly_fraction,
        allocation_mode=alloc_mode,
    )


@router.get("/scheduler/status")
def get_scheduler_status_endpoint() -> Dict[str, Any]:
    """Returns real-time status of the daily automated background scheduler and trade monitor."""
    if pipeline.scheduler:
        return {"success": True, "scheduler": pipeline.scheduler.get_status()}
    return {"success": False, "error": "Scheduler not initialized"}


@router.post("/scheduler/trade-monitor")
def trigger_trade_monitor_endpoint() -> Dict[str, Any]:
    """Manually triggers an immediate trade lifecycle monitoring & reconciliation cycle."""
    if pipeline.scheduler:
        res = pipeline.scheduler.trigger_trade_monitor_now()
        return res
    return {"success": False, "error": "Scheduler not initialized"}


@router.get("/settings")
def get_settings(request: Request) -> Dict[str, Any]:
    """Retrieves current application settings (masks API key for non-local callers)."""
    settings_copy = dict(pipeline.settings)
    client_ip = request.client.host if request.client else ""
    if client_ip not in ("127.0.0.1", "::1", "localhost", "testclient"):
        if "api_key" in settings_copy:
            k = str(settings_copy["api_key"])
            settings_copy["api_key"] = f"{k[:6]}...{k[-4:]}" if len(k) > 10 else "***"
    return {"settings": settings_copy}


def _evo_rows(cmp: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    from core import app_settings, evo_compare, evo_strategy
    s = pipeline.settings
    on = set(evo_strategy.enabled_assets(s))
    picked = {str(a).upper() for a in (s.get("evo_assets") or [])}
    have = set(evo_strategy.available_assets())
    rows = []
    for a in app_settings.asset_ids():
        st = evo_strategy.load_strategy(a) or {}
        r = evo_strategy.reading(a) or {}
        c = ((cmp or {}).get("assets") or {}).get(a) or {}
        rows.append({"asset": a, "has_strategy": a in have, "selected": a in picked and a in have, "trading": a in on,
                     "max_leverage": st.get("max_leverage"), "created": st.get("created"), "stats": st.get("stats"),
                     "verdict": c.get("verdict"), "evo": c.get("evo"), "knn": c.get("knn"), "hold": c.get("hold"),
                     "reading": {k: r.get(k) for k in ("bar_date", "direction", "position", "since")} if r else None})
    return {"trade_module": str(s.get("trade_module", "knn")), "strategies": rows,
            "compare": {k: (cmp or {}).get(k) for k in ("built_at", "knn_setup", "rule")} if cmp else None,
            "compare_stale": evo_compare.stale(cmp), "recommended": evo_compare.recommended(cmp)}


@router.get("/evo/strategies")
def evo_strategies() -> Dict[str, Any]:
    """Per asset, for the Settings page: which module trades it, and the evolved strategy against the KNN's calls on the validation and
    the test years (core/evo_compare.py, models/evo/compare.json) with the verdict, plus the strategy's last reading."""
    from core import evo_compare
    return _evo_rows(evo_compare.load())


@router.post("/evo/compare")
def evo_compare_rebuild() -> Dict[str, Any]:
    """Rebuild the evolved strategy vs KNN table with the current Settings (about 25 s for all assets; no MATLAB)."""
    from core import evo_compare
    try:
        cmp = evo_compare.build(settings=pipeline.settings)
    except Exception as e:
        logger.error(f"Evolved strategy vs KNN table failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    return _evo_rows(cmp)


@router.post("/settings")
def update_settings(req: SettingsUpdateRequest) -> Dict[str, Any]:
    """Updates application settings and synchronizes with MATLAB environment."""
    # A cleared number field arrives as null (NaN in the form): ignore it instead of storing None, which broke the
    # MATLAB settings file (capital={None:.2f}) and every later sizing step.
    updates = req.model_dump(exclude_unset=True, exclude_none=True)
    try:
        pipeline.save_settings(updates)
    except ValueError as e:  # e.g. malformed Discord webhook URL
        raise HTTPException(status_code=400, detail=str(e))
    return {"success": True, "settings": pipeline.settings}


@router.post("/settings/test-webhook")
def test_discord_webhook(req: WebhookTestRequest) -> Dict[str, Any]:
    """Tests a Discord webhook URL."""
    res = pipeline.notifier.test_connection(req.webhook_url)
    return res
