"""
OmniKNN API - System, Scheduler & Settings Router
Provides health checks, system metadata, scheduler telemetry, and settings management.
"""

import logging
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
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

# --- Code updated while the hub runs ---
# The server loads its Python code once, at start. After an update the web page (static files, served fresh) is new, but the server keeps
# building cards with the old code until it restarts (2026-11-16: the strategy cards showed a 0.00% order and margin because the running
# server predated those fields). The page asks /system/code-status and offers /system/restart.
_ROOT = Path(__file__).resolve().parent.parent.parent
_STARTED_AT = datetime.now(timezone.utc)
_LAUNCH = {"executable": sys.executable, "argv": list(sys.argv), "cwd": os.getcwd()}


def _code_files() -> Dict[str, float]:
    """Modification time of every Python file the server runs (core, api, the strategy research code core imports, the launcher)."""
    out: Dict[str, float] = {}
    for folder in (_ROOT / "core", _ROOT / "api", _ROOT / "scripts" / "research" / "evo"):
        for p in folder.rglob("*.py"):
            if "__pycache__" in p.parts or "_work" in p.parts:
                continue
            try:
                out[p.relative_to(_ROOT).as_posix()] = p.stat().st_mtime
            except OSError:
                pass
    for name in ("run_hub.py", "scripts/research/fib_backtest.py", "scripts/research/failed_break_test.py"):
        p = _ROOT / name
        if p.exists():
            out[name] = p.stat().st_mtime
    return out


_CODE_AT_START = _code_files()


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
    traded = set(app_settings.traded_assets(s))
    rows = []
    for a in app_settings.asset_ids():
        st = evo_strategy.load_strategy(a) or {}
        r = evo_strategy.reading(a) or {}
        c = ((cmp or {}).get("assets") or {}).get(a) or {}
        rows.append({"asset": a, "traded": a in traded, "has_strategy": a in have, "selected": a in picked and a in have, "trading": a in on,
                     "passes_fair_bar": evo_compare.passes_fair_bar(st or None),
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


@router.get("/system/code-status")
def code_status() -> Dict[str, Any]:
    """Whether the Python code on disk changed after the server started (then it still runs the old code until restarted)."""
    now = _code_files()
    changed = sorted(k for k in set(now) | set(_CODE_AT_START) if now.get(k) != _CODE_AT_START.get(k))
    newest = max((now[k] for k in changed if k in now), default=None)
    return {"started_at": _STARTED_AT.isoformat(), "pid": os.getpid(), "stale": bool(changed), "n_changed": len(changed),
            "changed": changed[:12],
            "changed_at": datetime.fromtimestamp(newest, timezone.utc).isoformat() if newest else None}


@router.post("/system/restart")
def restart_hub(request: Request) -> Dict[str, Any]:
    """Restart the hub so it runs the code on disk. Refused while a run or the readings refresh is working. A small detached helper waits
    until this server has let go of its port, then starts the same command again in a new window (with --no-browser: the open page reloads
    itself); this process stops its scheduler and exits."""
    from core.job_manager import get_job_manager

    job = get_job_manager().get_active_job()
    if job and job.status == "RUNNING":
        raise HTTPException(status_code=409, detail="A run is in progress: restart after it finishes (or cancel it).")
    try:
        if pipeline.readings_refresh_status().get("running"):
            raise HTTPException(status_code=409, detail="Today's readings are being refreshed: try again in a minute.")
    except HTTPException:
        raise
    except Exception as e:
        logger.debug(f"readings refresh status unknown ({e})")
    port = int(request.url.port or 8000)
    argv = list(_LAUNCH["argv"])
    if argv and Path(argv[0]).name == "run_hub.py" and "--no-browser" not in argv:
        argv.append("--no-browser")
    cmd = [_LAUNCH["executable"]] + argv
    helper = (
        "import socket, subprocess, time\n"
        f"port, cmd, cwd = {port!r}, {cmd!r}, {_LAUNCH['cwd']!r}\n"
        "for _ in range(240):\n"
        "    s = socket.socket()\n"
        "    s.settimeout(0.5)\n"
        "    try:\n"
        "        s.connect(('127.0.0.1', port))\n"
        "    except OSError:\n"
        "        break\n"
        "    finally:\n"
        "        s.close()\n"
        "    time.sleep(0.5)\n"
        "time.sleep(1.0)\n"
        "subprocess.Popen(cmd, cwd=cwd, creationflags=getattr(subprocess, 'CREATE_NEW_CONSOLE', 0))\n")
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    subprocess.Popen([_LAUNCH["executable"], "-c", helper], cwd=_LAUNCH["cwd"], creationflags=flags, close_fds=True)
    logger.info(f"Restart requested from the web page: relaunching {' '.join(cmd)} on port {port}.")

    def _exit_soon() -> None:
        time.sleep(0.8)                      # let the response reach the page
        try:
            if pipeline.scheduler:
                pipeline.scheduler.stop()
        except Exception as e:
            logger.debug(f"scheduler stop skipped ({e})")
        os._exit(0)

    threading.Thread(target=_exit_soon, daemon=True).start()
    return {"restarting": True, "pid": os.getpid(), "command": cmd}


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
