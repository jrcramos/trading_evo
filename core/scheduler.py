"""
OmniKNN Trading Hub — Daily Automated Background Scheduler
Monitors configured auto-run time and triggers Scenario 1
(Daily Multi-Asset Ingestion, 21-Day Analog Forecasts, and Discord Dispatch)
at the user-specified UTC time (e.g. 18:00 UTC).
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, Optional

logger = logging.getLogger("OmniKNN-Scheduler")


class DailyAutoRunScheduler:
    """
    Thread-safe background daemon scheduler for OmniKNN Trading Hub.
    Periodically checks settings and triggers daily automated execution.
    """

    _instance: Optional["DailyAutoRunScheduler"] = None
    _lock = threading.Lock()

    def __init__(self, pipeline=None):
        self.pipeline = pipeline
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._last_run_date: Optional[str] = None
        self._last_run_timestamp: Optional[str] = None
        self._last_run_status: Optional[str] = None

    @classmethod
    def get_instance(cls, pipeline=None) -> "DailyAutoRunScheduler":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls(pipeline=pipeline)
        elif pipeline is not None and cls._instance.pipeline is None:
            cls._instance.pipeline = pipeline
        return cls._instance

    def start(self) -> None:
        """Starts the scheduler thread if not already running."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                logger.info("DailyAutoRunScheduler is already active.")
                return

            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run_loop,
                name="OmniKNN-DailyScheduler",
                daemon=True,
            )
            self._thread.start()
            logger.info("DailyAutoRunScheduler daemon successfully started.")

    def stop(self) -> None:
        """Signals the scheduler daemon to stop."""
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
            logger.info("DailyAutoRunScheduler stopped.")

    def _run_loop(self) -> None:
        """Main evaluation loop, wakes up every 15 seconds."""
        logger.info("DailyAutoRunScheduler monitor loop initialized.")
        while not self._stop_event.is_set():
            try:
                self._check_and_trigger()
            except Exception as e:
                logger.error(f"Error in scheduler check loop: {e}", exc_info=True)

            # Sleep in short increments to allow graceful shutdown
            for _ in range(15):
                if self._stop_event.is_set():
                    break
                time.sleep(1.0)

    def _check_and_trigger(self) -> None:
        """Evaluates whether the scheduled time has arrived."""
        if not self.pipeline:
            from core.pipeline import get_pipeline
            self.pipeline = get_pipeline()

        settings = self.pipeline.settings if self.pipeline else {}
        enabled = bool(settings.get("auto_run_enabled", False))
        scheduled_time = str(settings.get("auto_run_time", "18:00")).strip()

        if not enabled:
            return

        now_utc = datetime.now(timezone.utc)
        current_time_str = now_utc.strftime("%H:%M")
        current_date_str = now_utc.strftime("%Y-%m-%d")

        # If current time has passed the target and haven't run today
        if current_time_str >= scheduled_time and self._last_run_date != current_date_str:
            logger.info(
                f"⏰ Scheduled auto-run time reached ({scheduled_time} UTC). "
                f"Triggering Scenario 1 (Multi-Asset Update + Discord Dispatch)..."
            )
            self._last_run_date = current_date_str
            self._last_run_timestamp = now_utc.isoformat()
            self._last_run_status = "TRIGGERING"

            try:
                # Launch via JobManager so progress is visible in the UI banner
                from core.job_manager import get_job_manager
                jm = get_job_manager()
                job = jm.start_job(
                    scenario=1,
                    asset_id="ALL",
                    force_refresh=True,
                    dispatch_discord=True,
                )
                self._last_run_status = f"JOB_STARTED_{job.id}"
                logger.info(f"Scheduled pipeline successfully launched as background job {job.id}.")
            except Exception as e:
                self._last_run_status = f"ERROR: {str(e)}"
                logger.error(f"Failed to start scheduled pipeline job: {e}", exc_info=True)

    def trigger_now(self) -> Dict[str, Any]:
        """Manually trigger immediate execution of scheduled job."""
        from core.job_manager import get_job_manager
        jm = get_job_manager()
        job = jm.start_job(
            scenario=1,
            asset_id="ALL",
            force_refresh=True,
            dispatch_discord=True,
        )
        now_utc = datetime.now(timezone.utc)
        self._last_run_date = now_utc.strftime("%Y-%m-%d")
        self._last_run_timestamp = now_utc.isoformat()
        self._last_run_status = f"MANUAL_TRIGGER_{job.id}"
        return {"success": True, "job_id": job.id}

    def get_status(self) -> Dict[str, Any]:
        """Returns comprehensive status of the scheduler."""
        settings = self.pipeline.settings if self.pipeline else {}
        enabled = bool(settings.get("auto_run_enabled", False))
        scheduled_time = str(settings.get("auto_run_time", "18:00")).strip()

        now_utc = datetime.now(timezone.utc)
        is_alive = self._thread is not None and self._thread.is_alive()

        # Compute next estimated run time
        try:
            target_hour, target_minute = map(int, scheduled_time.split(":"))
            next_run = now_utc.replace(hour=target_hour, minute=target_minute, second=0, microsecond=0)
            if next_run <= now_utc:
                next_run += timedelta(days=1)
            next_run_str = next_run.strftime("%Y-%m-%d %H:%M:%S UTC")
        except Exception:
            next_run_str = f"{scheduled_time} UTC (daily)"

        return {
            "scheduler_active": is_alive,
            "auto_run_enabled": enabled,
            "scheduled_time_utc": scheduled_time,
            "current_utc_time": now_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
            "next_estimated_run": next_run_str if enabled else "DISABLED",
            "last_run_date": self._last_run_date,
            "last_run_timestamp": self._last_run_timestamp,
            "last_run_status": self._last_run_status or "IDLE",
        }


def get_scheduler(pipeline=None) -> DailyAutoRunScheduler:
    """Convenience accessor for DailyAutoRunScheduler singleton."""
    return DailyAutoRunScheduler.get_instance(pipeline=pipeline)
