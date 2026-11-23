"""
OmniKNN Trading Hub — Server-Side Persistent Job Manager
Provides asynchronous background job execution for the two pipeline scenarios (1: today's prediction, 2: full reset).
Maintains job state across browser refreshes, tracks per-step and per-asset progress,
stores live execution logs, and supports clean process cancellation.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger("OmniKNN-JobManager")

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
CONFIG_DIR.mkdir(parents=True, exist_ok=True)
STATE_FILE = CONFIG_DIR / "jobs_state.json"


class Job:
    """Represents a single pipeline execution task."""

    def __init__(
        self,
        job_id: str,
        scenario: int,
        target_asset: str = "ALL",
        force_refresh: bool = True,
        dispatch_discord: bool = False,
    ):
        self.id = job_id
        self.scenario = scenario
        self.target_asset = target_asset.upper()
        self.force_refresh = force_refresh
        self.dispatch_discord = dispatch_discord
        self.status = "PENDING"  # PENDING, RUNNING, COMPLETED, FAILED, CANCELLED
        self.progress_pct: float = 0.0
        self.current_asset: Optional[str] = None
        self.asset_index: int = 0
        self.total_assets: int = 1
        self.current_step: str = "Initialized"
        self.step_number: int = 0
        self.total_steps: int = 5
        self.started_at: str = datetime.now(timezone.utc).isoformat()
        self.completed_at: Optional[str] = None
        self.error: Optional[str] = None
        self.logs: List[Dict[str, str]] = []
        self.results: List[Dict[str, Any]] = []

    def add_log(self, text: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
        clean_text = text.strip()
        if clean_text:
            self.logs.append({"time": ts, "message": clean_text})
            if len(self.logs) > 500:
                self.logs.pop(0)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "scenario": self.scenario,
            "target_asset": self.target_asset,
            "force_refresh": self.force_refresh,
            "dispatch_discord": self.dispatch_discord,
            "status": self.status,
            "progress_pct": round(self.progress_pct, 1),
            "current_asset": self.current_asset,
            "asset_index": self.asset_index,
            "total_assets": self.total_assets,
            "current_step": self.current_step,
            "step_number": self.step_number,
            "total_steps": self.total_steps,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "error": self.error,
            "logs": self.logs[-100:],  # Return latest 100 log lines to frontend
            "results_count": len(self.results),
            "results": [
                {
                    "asset_id": r.get("asset_id"),
                    "direction": r.get("direction"),
                    "status_badge": r.get("status_badge"),
                    "date": r.get("date"),
                    "entry_price": r.get("entry_price"),
                    "confidence": r.get("confidence"),
                    "signal": r if "dates" in r else None,
                }
                for r in self.results
                if isinstance(r, dict) and "asset_id" in r
            ],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Job:
        job = cls(
            job_id=data.get("id", "job_unknown"),
            scenario=data.get("scenario", 1),
            target_asset=data.get("target_asset", "ALL"),
            force_refresh=data.get("force_refresh", True),
            dispatch_discord=data.get("dispatch_discord", False),
        )
        job.status = data.get("status", "COMPLETED")
        job.progress_pct = float(data.get("progress_pct", 0.0))
        job.current_asset = data.get("current_asset")
        job.asset_index = int(data.get("asset_index", 0))
        job.total_assets = int(data.get("total_assets", 1))
        job.current_step = data.get("current_step", "Done")
        job.started_at = data.get("started_at", "")
        job.completed_at = data.get("completed_at")
        job.error = data.get("error")
        job.logs = data.get("logs", [])
        job.results = data.get("results", [])
        return job


class JobManager:
    """Coordinates background job runs, persistence, progress updates, and process lifetime."""

    def __init__(self):
        self._lock = threading.RLock()
        self._active_job: Optional[Job] = None
        self._recent_jobs: List[Job] = []
        self._worker_thread: Optional[threading.Thread] = None
        self._subscribers: List[Callable[[Dict[str, Any]], None]] = []
        self._load_state()

    def add_subscriber(self, callback: Callable[[Dict[str, Any]], None]) -> None:
        """Registers a listener for live job events (WebSockets, notifications)."""
        with self._lock:
            if callback not in self._subscribers:
                self._subscribers.append(callback)

    def remove_subscriber(self, callback: Callable[[Dict[str, Any]], None]) -> None:
        """Unregisters a listener."""
        with self._lock:
            if callback in self._subscribers:
                self._subscribers.remove(callback)

    def _notify_subscribers(self, event_type: str, data: Dict[str, Any]) -> None:
        """Dispatches event to all subscribers safely."""
        with self._lock:
            callbacks = list(self._subscribers)
        for cb in callbacks:
            try:
                cb({"event": event_type, **data})
            except Exception as e:
                logger.debug(f"Subscriber callback notice: {e}")

    def _load_state(self) -> None:
        if not STATE_FILE.exists():
            return
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            recent_raw = data.get("recent_jobs", [])
            self._recent_jobs = [Job.from_dict(d) for d in recent_raw if isinstance(d, dict)]
            active_raw = data.get("active_job")
            if active_raw and isinstance(active_raw, dict):
                loaded_job = Job.from_dict(active_raw)
                # If a job was marked RUNNING or PENDING when the server was killed/reloaded, mark it FAILED
                if loaded_job.status in ("RUNNING", "PENDING"):
                    loaded_job.status = "FAILED"
                    loaded_job.error = "Server reloaded while job was in progress."
                    loaded_job.completed_at = datetime.now(timezone.utc).isoformat()
                    self._recent_jobs.insert(0, loaded_job)
                    self._active_job = None
                    self._save_state()
                else:
                    self._active_job = loaded_job
        except Exception as e:
            logger.warning(f"Failed to load jobs state from {STATE_FILE}: {e}")

    def _save_state(self) -> None:
        try:
            payload = {
                "active_job": self._active_job.to_dict() if self._active_job else None,
                "recent_jobs": [j.to_dict() for j in self._recent_jobs[:10]],
            }
            with open(STATE_FILE, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
        except Exception as e:
            logger.warning(f"Failed to save jobs state to {STATE_FILE}: {e}")

    def is_running(self) -> bool:
        """A job is running or about to (no side effects, unlike get_active_job)."""
        with self._lock:
            return bool(self._active_job and self._active_job.status in ("RUNNING", "PENDING"))

    def get_active_job(self) -> Optional[Job]:
        with self._lock:
            if self._active_job:
                # If active job is completed or failed and older than 10 minutes, archive it
                if self._active_job.status in ("COMPLETED", "FAILED", "CANCELLED"):
                    if self._active_job.completed_at:
                        try:
                            comp_dt = datetime.fromisoformat(self._active_job.completed_at)
                            now_dt = datetime.now(timezone.utc)
                            if (now_dt - comp_dt).total_seconds() > 600:
                                self._recent_jobs.insert(0, self._active_job)
                                self._active_job = None
                                self._save_state()
                        except Exception as e:
                            logger.debug(f"best-effort step skipped ({type(e).__name__}: {e})")
                return self._active_job
            # If no active job, check the most recent completed job within last 2 minutes
            if self._recent_jobs:
                most_recent = self._recent_jobs[0]
                if most_recent.completed_at:
                    try:
                        comp_dt = datetime.fromisoformat(most_recent.completed_at)
                        now_dt = datetime.now(timezone.utc)
                        if (now_dt - comp_dt).total_seconds() < 120:
                            return most_recent
                    except Exception as e:
                        logger.debug(f"best-effort step skipped ({type(e).__name__}: {e})")
            return None

    def get_job(self, job_id: str) -> Optional[Job]:
        with self._lock:
            if self._active_job and self._active_job.id == job_id:
                return self._active_job
            for j in self._recent_jobs:
                if j.id == job_id:
                    return j
            return None

    def dismiss_job(self, job_id: Optional[str] = None) -> bool:
        """Dismisses completed/failed job banner from active status."""
        with self._lock:
            changed = False
            if self._active_job and (job_id is None or self._active_job.id == job_id):
                if self._active_job.status in ("COMPLETED", "FAILED", "CANCELLED"):
                    self._recent_jobs.insert(0, self._active_job)
                    self._active_job = None
                    changed = True
            if self._recent_jobs and (job_id is None or self._recent_jobs[0].id == job_id):
                if self._recent_jobs[0].status in ("COMPLETED", "FAILED", "CANCELLED"):
                    self._recent_jobs[0].completed_at = "1970-01-01T00:00:00+00:00"
                    changed = True
            if changed:
                self._save_state()
            return changed

    def start_job(
        self,
        scenario: int,
        asset_id: str = "ALL",
        force_refresh: bool = True,
        dispatch_discord: bool = False,
    ) -> Job:
        if scenario not in (1, 2):
            raise ValueError(f"Unknown scenario {scenario}: use 1 (today's prediction) or 2 (full reset).")
        with self._lock:
            if self._active_job and self._active_job.status in ("RUNNING", "PENDING"):
                if self._worker_thread and self._worker_thread.is_alive():
                    raise RuntimeError(
                        f"Another job ({self._active_job.id}) is currently running for {self._active_job.target_asset} (Scenario {self._active_job.scenario})."
                    )
                else:
                    self._active_job.status = "FAILED"
                    self._active_job.error = "Previous job worker thread terminated unexpectedly."
                    self._active_job.completed_at = datetime.now(timezone.utc).isoformat()
                    self._recent_jobs.insert(0, self._active_job)
                    self._active_job = None
            if self._active_job:  # a finished or cancelled job stays in the history instead of vanishing
                self._recent_jobs.insert(0, self._active_job)

            now_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            clean_target = asset_id.strip().upper()
            safe_target_id = clean_target.lower().replace(",", "_").replace(" ", "")[:30]
            job_id = f"job_{now_str}_{safe_target_id}_s{scenario}"

            new_job = Job(
                job_id=job_id,
                scenario=scenario,
                target_asset=clean_target,
                force_refresh=force_refresh,
                dispatch_discord=dispatch_discord,
            )
            self._active_job = new_job
            self._save_state()
            job_dict = new_job.to_dict()

        # Notify subscribers outside the lock to prevent deadlock
        self._notify_subscribers("job_started", {"job": job_dict})

        # Start worker thread
        self._worker_thread = threading.Thread(
            target=self._run_job_worker,
            args=(new_job,),
            daemon=True,
            name=f"Worker-{new_job.id}",
        )
        self._worker_thread.start()
        return new_job

    def cancel_job(self, job_id: str) -> bool:
        """
        Cancel in the web front: stops this job AND every other scenario run still in flight (an earlier cancelled
        job's asset still finishing, a single-asset run), killing their MATLAB / research processes. Nothing they
        produce afterwards is journaled or posted to Discord.
        """
        from core.pipeline import cancel_all_runs

        with self._lock:
            targets = []
            if self._active_job and self._active_job.status in ("RUNNING", "PENDING"):
                targets.append(self._active_job)
            targets += [j for j in self._recent_jobs if j.id == job_id and j.status in ("RUNNING", "PENDING")]
            for job in targets:
                self._mark_cancelled(job, "Job cancellation requested by user.")
            self._save_state()
            job_dicts = [j.to_dict() for j in targets]

        runs = cancel_all_runs()

        # Notify subscribers outside the lock
        for job_dict in job_dicts:
            self._notify_subscribers("job_cancelled", {"job": job_dict})
        return bool(targets) or runs > 0

    @staticmethod
    def _mark_cancelled(job: Job, log_msg: str) -> None:
        job.status = "CANCELLED"
        job.completed_at = datetime.now(timezone.utc).isoformat()
        job.add_log(log_msg)

    def update_job_progress(
        self,
        job_id: str,
        asset_id: str,
        asset_index: int,
        total_assets: int,
        step_name: str,
        step_num: int,
        total_steps: int,
        pct: float,
        log_msg: Optional[str] = None,
    ) -> None:
        with self._lock:
            if not self._active_job or self._active_job.id != job_id:
                return
            job = self._active_job
            if job.status != "RUNNING":
                return
            job.current_asset = asset_id
            job.asset_index = asset_index
            job.total_assets = total_assets
            job.current_step = step_name
            job.step_number = step_num
            job.total_steps = total_steps
            job.progress_pct = min(100.0, max(0.0, pct))
            if log_msg:
                job.add_log(log_msg)
            self._save_state()
            job_dict = job.to_dict()
        self._notify_subscribers("job_progress", {"job": job_dict, "log": log_msg})

    def _run_job_worker(self, job: Job) -> None:
        from core.data_engine import load_assets_registry
        from core.pipeline import RunCancelled, current_run_epoch, get_pipeline

        # Taken before anything runs: a Cancel from here on stops every asset of this job, even one about to start
        epoch = current_run_epoch()
        try:
            pipeline = get_pipeline()
            with self._lock:
                if job.status == "CANCELLED":  # cancelled before its worker started
                    return
                job.status = "RUNNING"
                job.add_log(f"Job {job.id} started. Scenario: {job.scenario}, Target: {job.target_asset}")
                self._save_state()
                started_dict = job.to_dict()
            self._notify_subscribers("job_progress", {"job": started_dict, "log": f"Started {job.id}"})

            # Determine target assets
            if job.target_asset == "ALL":
                reg = load_assets_registry()
                target_assets = [a["id"] for a in reg if a.get("enabled", True)]
                if job.scenario == 1:
                    # the daily run: only the assets the user trades (Settings 'Currently trading', 2026-11-21)
                    from core import app_settings
                    traded = set(app_settings.traded_assets(pipeline.settings))
                    skipped = [a for a in target_assets if a.upper() not in traded]
                    target_assets = [a for a in target_assets if a.upper() in traded]
                    if skipped:
                        job.add_log(f"Not traded, skipped (Settings 'Currently trading'): {', '.join(skipped)}")
                    if not target_assets:
                        raise RuntimeError("No asset is ticked in Settings 'Currently trading': nothing to run.")
            elif "," in job.target_asset:
                target_assets = [t.strip().upper() for t in job.target_asset.split(",") if t.strip()]
            else:
                target_assets = [job.target_asset.strip().upper()]

            total_assets = len(target_assets)
            job.total_assets = total_assets

            for idx, asset_id in enumerate(target_assets):
                if job.status == "CANCELLED":
                    job.add_log("Job loop aborted due to cancellation.")
                    break

                job.current_asset = asset_id
                job.asset_index = idx + 1
                base_pct = (idx / total_assets) * 100.0
                asset_span = 100.0 / total_assets

                job.add_log(f"[{idx + 1}/{total_assets}] Starting {asset_id} (Scenario {job.scenario})...")
                self.update_job_progress(
                    job.id,
                    asset_id=asset_id,
                    asset_index=idx + 1,
                    total_assets=total_assets,
                    step_name="Step 1/5: Syncing Market Data",
                    step_num=1,
                    total_steps=5,
                    pct=base_pct + asset_span * 0.15,
                    log_msg=f"Ingesting latest prices & indicators for {asset_id}...",
                )

                # Execute pipeline with active tracking
                def _pipeline_step_cb(step_desc: str, sub_pct: float, log_text: Optional[str] = None):
                    if job.status == "CANCELLED":
                        return
                    calc_pct = base_pct + asset_span * min(0.95, sub_pct)
                    self.update_job_progress(
                        job.id,
                        asset_id=asset_id,
                        asset_index=idx + 1,
                        total_assets=total_assets,
                        step_name=step_desc,
                        step_num=int(sub_pct * 5),
                        total_steps=5,
                        pct=calc_pct,
                        log_msg=log_text,
                    )

                try:
                    # Register progress callback with pipeline
                    sig = pipeline.run_pipeline(
                        asset_id=asset_id,
                        force_refresh=job.force_refresh,
                        dispatch_discord=job.dispatch_discord,
                        scenario=job.scenario,
                        job_id=job.id,
                        step_callback=_pipeline_step_cb,
                        epoch=epoch,
                    )
                    job.results.append(sig)
                    job.add_log(
                        f"[{idx + 1}/{total_assets}] {asset_id} completed successfully! Signal: {sig.get('direction')} [{sig.get('status_badge')}]."
                    )
                except RunCancelled:
                    newly_cancelled = False
                    with self._lock:
                        if job.status != "CANCELLED":
                            self._mark_cancelled(job, "Job cancelled.")
                            newly_cancelled = True
                        job.add_log(f"[{idx + 1}/{total_assets}] {asset_id} stopped by Cancel: nothing journaled or posted.")
                        self._save_state()
                        job_dict = job.to_dict()
                    if newly_cancelled:
                        self._notify_subscribers("job_cancelled", {"job": job_dict})
                    break
                except Exception as asset_err:
                    job.add_log(f"[{idx + 1}/{total_assets}] Error running {asset_id}: {asset_err}")
                    logger.error(f"Job {job.id} asset error ({asset_id}): {asset_err}", exc_info=True)
                    job.results.append({
                        "asset_id": asset_id,
                        "error": str(asset_err),
                        "direction": "ERROR",
                        "status_badge": "ERROR",
                    })

                self.update_job_progress(
                    job.id,
                    asset_id=asset_id,
                    asset_index=idx + 1,
                    total_assets=total_assets,
                    step_name="Asset Completed",
                    step_num=5,
                    total_steps=5,
                    pct=(idx + 1) / total_assets * 100.0,
                )

            if job.status != "CANCELLED":
                # Create an automatic post-job snapshot if enabled in settings
                try:
                    s = pipeline.settings if pipeline else {}
                    if bool(s.get("auto_backup_enabled", True)) and bool(s.get("auto_backup_on_job_complete", True)):
                        from core.backup_manager import backup_manager
                        bk_type = str(s.get("auto_backup_type", "essential")).strip().lower()
                        if bk_type not in ("essential", "models", "full"):
                            bk_type = "essential"
                        keep_count = max(1, int(s.get("auto_backup_keep_count", 14)))
                        bk_res = backup_manager.run_auto_backup(
                            backup_type=bk_type,
                            reason=f"Post-Scenario {job.scenario} ({job.target_asset})",
                            keep_count=keep_count,
                        )
                        if getattr(pipeline, "scheduler", None) is not None:
                            now_d = datetime.now(timezone.utc).strftime("%Y-%m-%d")
                            pipeline.scheduler._mark_backup(now_d, bk_res["filename"], bk_res["created_at"])
                            pipeline.scheduler._last_backup_status = f"OK ({bk_res['filename']}, {bk_res['size_mb']} MB)"
                        job.add_log(f"Automatic snapshot saved: {bk_res['filename']} ({bk_res['size_mb']} MB).")
                except Exception as bk_err:
                    logger.warning(f"Post-job automatic backup skipped: {bk_err}")

                job.status = "COMPLETED"
                job.progress_pct = 100.0
                job.current_step = f"Completed Scenario {job.scenario} across {total_assets} assets."
                job.completed_at = datetime.now(timezone.utc).isoformat()
                job.add_log(f"Job {job.id} finished successfully with {len(job.results)} results.")
                self._notify_subscribers("job_completed", {"job": job.to_dict()})

        except Exception as e:
            job.status = "FAILED"
            job.error = str(e)
            job.completed_at = datetime.now(timezone.utc).isoformat()
            job.add_log(f"Job failed with critical error: {e}")
            logger.error(f"Job {job.id} fatal error: {e}", exc_info=True)
            self._notify_subscribers("job_failed", {"job": job.to_dict()})

        finally:
            with self._lock:
                self._save_state()


_job_manager_instance: Optional[JobManager] = None


def get_job_manager() -> JobManager:
    """Singleton getter for JobManager."""
    global _job_manager_instance
    if _job_manager_instance is None:
        _job_manager_instance = JobManager()
    return _job_manager_instance
