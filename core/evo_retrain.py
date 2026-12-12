"""
The Evolved Strategies tab's "Retrain" (2026-12-04): starts scripts/research/evo/retrain_pick.py for the chosen assets as its own
process, reads its progress and log, and cancels it. The process is detached from the hub, so a hub restart does not stop a
retrain (each one takes about 2-4.5 hours per asset, AAPL's 45 years 4.2 h, then 5-15 minutes of networks: scripts/research/nn/retrain_nn.py); the best new
strategy, evolved or network, replaces the old one only when it passes the fair bar and beats it (retrain_pick.py), and the app
reads strategy files fresh, so no restart is needed after an export.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "scripts" / "research" / "_work" / "evo"
STATUS_FILE = WORK / "retrain_status.json"
LOG_FILE = WORK / "retrain.log"
GROUPS_FILE = ROOT / "models" / "evo" / "input_groups.json"
GROUPS_BACKUP = WORK / "retrain_input_groups_before.json"

MAX_PROCS = 2            # MATLAB processes at once (about 2 GB of RAM each; the daily run needs its own)
_lock = threading.Lock()


def _pid_alive(pid: Optional[int]) -> bool:
    if not pid:
        return False
    if os.name == "nt":
        r = subprocess.run(["tasklist", "/FI", f"PID eq {int(pid)}", "/NH"], capture_output=True, text=True)
        return str(int(pid)) in r.stdout
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def _just_started(st: Dict[str, Any]) -> bool:
    """The minute after Start, before the process has written its own status (and pid)."""
    try:
        age = (datetime.now(timezone.utc) - datetime.fromisoformat(st.get("started_at"))).total_seconds()
        return not st.get("pid") and age < 60
    except Exception:
        return False


def _read_status() -> Dict[str, Any]:
    try:
        return json.loads(STATUS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write_status(st: Dict[str, Any]) -> None:
    st["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    STATUS_FILE.write_text(json.dumps(st, indent=1), encoding="utf-8")


def status(log_lines: int = 60) -> Dict[str, Any]:
    st = _read_status()
    if st.get("state") == "RUNNING" and not _pid_alive(st.get("pid")) and not _just_started(st):
        st.update(state="FAILED", error="The retrain process stopped without finishing (killed, or the PC restarted).",
                  step="Failed")
        _write_status(st)
    log: List[str] = []
    if LOG_FILE.exists():
        try:
            log = [ln for ln in LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines()
                   if ln.strip() and "evo_prepare: BRK_B" not in ln][-log_lines:]
        except Exception:
            log = []
    known: List[str] = []
    traded: List[str] = []
    try:
        from core import app_settings
        known = list(app_settings.asset_ids())
        traded = [a.upper() for a in app_settings.traded_assets()]
    except Exception:
        pass
    return {"running": st.get("state") == "RUNNING", "status": st or None, "log": log, "assets": known, "traded": traded}


def start(assets: List[str], restarts: int = 12, procs: int = 1) -> Dict[str, Any]:
    from core import app_settings
    known = {a.upper() for a in app_settings.asset_ids()}
    assets = [a.strip().upper() for a in assets if a and a.strip()]
    assets = list(dict.fromkeys(assets))
    if not assets:
        raise ValueError("Pick at least one asset.")
    bad = [a for a in assets if a not in known]
    if bad:
        raise ValueError(f"Not an asset of the app: {', '.join(bad)}")
    restarts = max(2, min(int(restarts), 32))
    procs = max(1, min(int(procs), MAX_PROCS, len(assets)))
    with _lock:
        if status()["running"]:
            raise RuntimeError("A retrain is already running.")
        WORK.mkdir(parents=True, exist_ok=True)
        # written before the process starts, which then writes its own (with its pid) at once: never the other way round
        _write_status({"state": "RUNNING", "pid": None, "assets": assets, "restarts": restarts, "procs": procs,
                       "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "step": "Starting",
                       "results": {}, "error": None})
        flags = 0
        if os.name == "nt":
            flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        subprocess.Popen([sys.executable, "-u", "-m", "scripts.research.evo.retrain_pick", *assets,
                          "--restarts", str(restarts), "--procs", str(procs)],
                         cwd=str(ROOT), creationflags=flags, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, close_fds=True)
    return status()


def cancel() -> Dict[str, Any]:
    with _lock:
        st = _read_status()
        if st.get("state") != "RUNNING":
            raise RuntimeError("No retrain is running.")
        pid = st.get("pid")
        if not pid:
            raise RuntimeError("The retrain is still starting: try again in a few seconds.")
        if pid and _pid_alive(pid):
            if os.name == "nt":                                   # the whole tree: train_assets and its MATLAB processes
                subprocess.run(["taskkill", "/PID", str(int(pid)), "/T", "/F"], capture_output=True)
            else:
                os.kill(int(pid), 9)
        if GROUPS_BACKUP.exists():                                # the group test may have rewritten it already
            GROUPS_FILE.write_text(GROUPS_BACKUP.read_text(encoding="utf-8"), encoding="utf-8")
        st.update(state="CANCELLED", step="Cancelled", error=None,
                  finished_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        _write_status(st)
    return status()
