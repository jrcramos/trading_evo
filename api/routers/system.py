"""
API - system status, scheduler, settings, the Strategies tab data (evolved and network), and the restart after a code update.
"""

import logging
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from fastapi import APIRouter, HTTPException, Request

from api.context import pipeline
from api.schemas import SettingsUpdateRequest, WebhookTestRequest
from core.data_engine import load_assets_registry

logger = logging.getLogger("SystemRouter")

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
    for name in ("run_hub.py",):
        p = _ROOT / name
        if p.exists():
            out[name] = p.stat().st_mtime
    return out


_CODE_AT_START = _code_files()


@router.get("/status")
def get_status() -> Dict[str, Any]:
    """Returns hub system status, engine version, and cached model counts."""
    assets = load_assets_registry()
    from core import evo_strategy
    sched_status = pipeline.scheduler.get_status() if pipeline.scheduler else {"scheduler_active": False}
    return {
        "status": "ONLINE",
        "name": "Evo Trading Hub",
        "version": "3.0.0",
        "engine": "Evolved strategy or network per asset, whichever its Retrain picked (inputs: MATLAB make_inputs)",
        "tracked_assets_count": len(assets),
        "strategies": len(evo_strategy.available_assets()),
        "scheduler": sched_status,
    }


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


@router.get("/evo/explain")
def evo_explain_all() -> Dict[str, Any]:
    """Per asset with a strategy (evolved or network), for the Strategies tab: what the strategy reads (input families, inputs, members,
    lean, dead band, gain, smoothing, size limits), its record on the train / validation / test years, today's reading and the exact
    split of today's score into the inputs that pushed it (core/evo_explain.py). A saved reading made by the strategy the asset had
    before its last Retrain is left out (reading_note says so) until a run of the asset reads the new one. Read-only."""
    from core import evo_explain
    return {"assets": evo_explain.explain_all()}


@router.get("/evo/retrain/status")
def evo_retrain_status() -> Dict[str, Any]:
    """The Strategies tab's Retrain (evolution and networks, the best kept): state, step, per-asset outcome and the log's last lines (core/evo_retrain.py)."""
    from core import evo_retrain
    return evo_retrain.status()


@router.post("/evo/retrain")
def evo_retrain_start(assets: str, restarts: int = 12, procs: int = 1) -> Dict[str, Any]:
    """Retrain the named assets (comma-separated): evolution and networks, and a strategy is replaced only when the best new one (either
    kind) passes the fair bar and beats it. A replaced asset's card says 'run the asset' until a run reads the new strategy."""
    from core import evo_retrain
    try:
        return evo_retrain.start(assets.split(","), restarts=restarts, procs=procs)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))


@router.post("/evo/retrain/cancel")
def evo_retrain_cancel() -> Dict[str, Any]:
    from core import evo_retrain
    try:
        return evo_retrain.cancel()
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))


@router.get("/evo/{asset_id}/chart.png")
def evo_chart(asset_id: str):
    """The strategy's own chart (price coloured by the side held, position below), as sent to Discord."""
    from fastapi.responses import Response
    from core import evo_strategy
    png = evo_strategy.chart_png(asset_id.strip().upper())
    if not png:
        raise HTTPException(status_code=404, detail="No strategy reading to draw for this asset.")
    return Response(content=png, media_type="image/png", headers={"Cache-Control": "no-store"})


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
    """Updates application settings."""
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
