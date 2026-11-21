"""
OmniKNN Trading Hub — Daily Automated Background Scheduler
Monitors configured auto-run time and triggers Scenario 1
(Daily Multi-Asset Ingestion, 21-Day Analog Forecasts, and Discord Dispatch)
at the user-specified UTC time (e.g. 18:00 UTC).
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Dict, Optional

# Last day the daily auto-run fired, kept on disk: held only in memory, a hub restarted after the scheduled time on a
# day the run had already happened ran Scenario 1 (and posted the cards to Discord) a second time.
STATE_PATH = Path(__file__).resolve().parent.parent / "config" / "scheduler_state.json"


def _minutes_of_day(hhmm: str) -> Optional[int]:
    """'18:00' -> 1080, '9:30' -> 570; None when unparseable. (The times used to be compared as text, so '9:30' was
    never reached: '10:00' < '9:30' as strings.)"""
    try:
        h, m = str(hhmm).strip().split(":")[:2]
        h, m = int(h), int(m)
    except (ValueError, TypeError):
        return None
    if not (0 <= h <= 23 and 0 <= m <= 59):
        return None
    return h * 60 + m

logger = logging.getLogger("OmniKNN-Scheduler")


class DailyAutoRunScheduler:
    """
    Thread-safe background daemon scheduler for OmniKNN Trading Hub.
    Periodically checks settings and triggers:
    1. Daily automated pipeline execution (Scenario 1) at user-specified UTC time (e.g. 18:00 UTC).
    2. Continuous automated active trade lifecycle monitoring (TP / SL / 21d Expiration)
       every 30 minutes (configurable) with zero cost and Discord alerts.
    """

    _instance: Optional["DailyAutoRunScheduler"] = None
    _lock = threading.Lock()

    def __init__(self, pipeline=None, state_path: Optional[Path] = None, backup_mgr=None):
        self.pipeline = pipeline
        self.backup_mgr = backup_mgr
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._start_time = time.time()
        self._state_path = Path(state_path) if state_path else STATE_PATH
        state_data = self._load_state_dict()
        self._last_run_date: Optional[str] = (str(state_data.get("last_auto_run_date") or "")[:10]) or None
        self._last_run_timestamp: Optional[str] = None
        self._last_run_status: Optional[str] = None
        self._last_trade_monitor_time: float = 0.0
        self._last_trade_monitor_timestamp: Optional[str] = None
        self._last_trade_monitor_status: Optional[str] = None
        self._last_backup_date: Optional[str] = (str(state_data.get("last_auto_backup_date") or "")[:10]) or None
        self._last_backup_timestamp: Optional[str] = state_data.get("last_auto_backup_timestamp")
        self._last_backup_filename: Optional[str] = state_data.get("last_auto_backup_filename")
        self._last_backup_status: Optional[str] = (
            f"OK ({self._last_backup_filename})" if self._last_backup_filename else None
        )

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

    def _load_state_dict(self) -> Dict[str, Any]:
        try:
            with open(self._state_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError, AttributeError):
            return {}

    def _load_last_run_date(self) -> Optional[str]:
        d = str(self._load_state_dict().get("last_auto_run_date") or "")[:10]
        return d or None

    def _save_state_dict(self, updates: Dict[str, Any]) -> None:
        try:
            current = self._load_state_dict()
            for k, v in updates.items():
                if v is None:
                    current.pop(k, None)
                else:
                    current[k] = v
            if not current:
                if self._state_path.exists():
                    self._state_path.unlink()
                return
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._state_path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(current, f, indent=2)
            os.replace(tmp, self._state_path)
        except OSError as e:
            logger.warning(f"Could not save the scheduler state ({e}); a restart today may run the daily job again.")

    def _mark_run(self, date_str: str) -> None:
        """Remember (in memory and on disk) that the daily run fired on date_str (UTC)."""
        self._last_run_date = date_str
        self._save_state_dict({"last_auto_run_date": date_str})

    def _mark_backup(self, date_str: str, filename: str, timestamp: str) -> None:
        """Remember (in memory and on disk) that the daily automated backup ran on date_str (UTC)."""
        self._last_backup_date = date_str
        self._last_backup_filename = filename
        self._last_backup_timestamp = timestamp
        self._save_state_dict({
            "last_auto_backup_date": date_str,
            "last_auto_backup_filename": filename,
            "last_auto_backup_timestamp": timestamp,
        })

    def stop(self) -> None:
        """Signals the scheduler daemon to stop."""
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
            logger.info("DailyAutoRunScheduler stopped.")

    def _run_loop(self) -> None:
        """Main evaluation loop, wakes up every 15 seconds."""
        logger.info("OmniKNN background daemon scheduler monitor loop initialized.")
        while not self._stop_event.is_set():
            try:
                # 1. Daily Scenario 1 Auto-Run (18:00 UTC)
                self._check_and_trigger()
            except Exception as e:
                logger.error(f"Error in scheduler check loop: {e}", exc_info=True)

            try:
                # 2. Automated Active Trade Lifecycle Monitor (default: every 30 mins)
                self._check_trade_monitor()
            except Exception as e:
                logger.error(f"Error in trade monitor check loop: {e}", exc_info=True)

            try:
                # 3. Daily Automated Backup Snapshot (once per UTC day + retention pruning)
                self._check_auto_backup()
            except Exception as e:
                logger.error(f"Error in automated backup check loop: {e}", exc_info=True)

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
        current_date_str = now_utc.strftime("%Y-%m-%d")
        target_min = _minutes_of_day(scheduled_time)
        if target_min is None:
            if self._last_run_status != f"INVALID_TIME {scheduled_time}":
                logger.error(f"Daily auto-run time '{scheduled_time}' is not HH:MM; the scheduled run is skipped.")
                self._last_run_status = f"INVALID_TIME {scheduled_time}"
            return

        # If current time has passed the target and haven't run today
        if now_utc.hour * 60 + now_utc.minute >= target_min and self._last_run_date != current_date_str:
            # While another job holds the engine, wait quietly (checked every 15 s) and run once it is done
            try:
                from core.job_manager import get_job_manager
                busy = get_job_manager().get_active_job()
            except Exception:
                busy = None
            if busy is not None and getattr(busy, "status", "") in ("RUNNING", "PENDING"):
                if not str(self._last_run_status or "").startswith("WAITING"):
                    logger.info(f"Scheduled run waits for job {getattr(busy, 'id', '?')} to finish.")
                self._last_run_status = f"WAITING: job {getattr(busy, 'id', '?')} is running"
                return
            logger.info(
                f"⏰ Scheduled auto-run time reached ({scheduled_time} UTC). "
                f"Triggering Scenario 1 (Multi-Asset Update + Discord Dispatch)..."
            )
            self._mark_run(current_date_str)
            self._last_run_timestamp = now_utc.isoformat()
            self._last_run_status = "TRIGGERING"

            try:
                # Detect weekend: traditional exchanges are closed, so only run 24/7 crypto assets
                is_weekend = now_utc.weekday() in (5, 6)  # 5 = Saturday, 6 = Sunday
                target_scope = "ALL"
                if is_weekend:
                    from core.data_engine import load_assets_registry
                    assets = load_assets_registry()
                    from core import app_settings
                    traded = set(app_settings.traded_assets(settings))
                    crypto_ids = [
                        a["id"] for a in assets
                        if a.get("enabled", True) and a["id"].upper() in traded and (
                            "crypto" in str(a.get("category", "")).lower()
                            or a["id"].upper() in ("BTC", "ETH", "SOL")
                        )
                    ]
                    if crypto_ids:
                        target_scope = ",".join(crypto_ids)
                        logger.info(
                            f"Weekend schedule: Traditional markets closed. "
                            f"Restricting scheduled daily pipeline to crypto targets ({target_scope})."
                        )
                    else:
                        # no traded crypto: nothing trades on a weekend (Settings 'Currently trading')
                        self._last_run_status = "WEEKEND: no traded crypto asset, nothing to run"
                        logger.info("Weekend schedule: no crypto asset is in 'Currently trading'; the scheduled run is skipped.")
                        return

                # Launch via JobManager so progress is visible in the UI banner
                from core.job_manager import get_job_manager
                jm = get_job_manager()
                job = jm.start_job(
                    scenario=1,
                    asset_id=target_scope,
                    force_refresh=True,
                    dispatch_discord=True,
                )
                self._last_run_status = f"JOB_STARTED_{job.id}"
                logger.info(f"Scheduled pipeline successfully launched as background job {job.id} (targets: {target_scope}).")
            except RuntimeError as e:
                if "currently running" in str(e):
                    # Another job (a manual run or a Full Reset) holds the engine: try again when it is done instead of
                    # losing today's run (the day used to be marked done before the job was refused).
                    self._last_run_date = None
                    self._save_state_dict({"last_auto_run_date": None})
                    self._last_run_status = f"WAITING: {e}"
                    logger.info(f"Scheduled run postponed until the running job finishes: {e}")
                else:
                    self._last_run_status = f"ERROR: {str(e)}"
                    logger.error(f"Failed to start scheduled pipeline job: {e}", exc_info=True)
            except Exception as e:
                self._last_run_status = f"ERROR: {str(e)}"
                logger.error(f"Failed to start scheduled pipeline job: {e}", exc_info=True)

    def _check_trade_monitor(self) -> None:
        """
        Periodically checks and reconciles active trades against live prices,
        TP/SL limits, and 21-day holding horizon expirations (default: every 30 mins).
        Dispatches Discord closure alerts if any trade concludes.
        """
        if not self.pipeline:
            from core.pipeline import get_pipeline
            self.pipeline = get_pipeline()

        settings = self.pipeline.settings if self.pipeline else {}
        enabled = bool(settings.get("trade_monitor_enabled", True))
        if not enabled:
            return

        interval_mins = max(1, int(settings.get("trade_monitor_interval_minutes", 30)))
        interval_secs = interval_mins * 60

        now_ts = time.time()
        # Give 5s grace period on initial daemon startup
        if self._last_trade_monitor_time == 0.0:
            if now_ts - self._start_time < 5.0:
                return

        if now_ts - self._last_trade_monitor_time < interval_secs:
            return

        self._last_trade_monitor_time = now_ts
        now_utc = datetime.now(timezone.utc)
        self._last_trade_monitor_timestamp = now_utc.isoformat()

        try:
            from core.journal import TradeJournal
            journal = TradeJournal()
            res = journal.reconcile_and_persist_trades()
            rec_count = res.get("reconciled_count", 0)
            active_count = res.get("active_count", 0)
            self._last_trade_monitor_status = f"CHECKED (Reconciled: {rec_count}, Active: {active_count})"

            if rec_count > 0:
                logger.info(
                    f"🎯 Automated Trade Monitor reconciled {rec_count} completed trade(s). "
                    f"Active positions remaining: {active_count}."
                )
                # Closure alerts are sent by TradeJournal itself (once per trade, with retry),
                # so every reconcile path announces closures - not only this monitor.
            else:
                logger.debug(f"Trade Monitor cycle finished. Active positions: {active_count}.")
        except Exception as e:
            self._last_trade_monitor_status = f"ERROR: {str(e)}"
            logger.error(f"Error during automated trade monitor cycle: {e}", exc_info=True)

    def _get_backup_manager(self):
        if self.backup_mgr is not None:
            return self.backup_mgr
        from core.backup_manager import backup_manager
        return backup_manager

    def _check_auto_backup(self) -> Optional[Dict[str, Any]]:
        """
        Ensures at least one automated backup snapshot is taken each UTC day when
        auto_backup_enabled is True, and prunes older [Auto] snapshots beyond auto_backup_keep_count.
        """
        if not self.pipeline:
            from core.pipeline import get_pipeline
            self.pipeline = get_pipeline()

        settings = self.pipeline.settings if self.pipeline else {}
        enabled = bool(settings.get("auto_backup_enabled", True))
        if not enabled:
            return None

        # Give 10s grace period on initial daemon startup so server launch stays fast
        if time.time() - self._start_time < 10.0:
            return None

        now_utc = datetime.now(timezone.utc)
        current_date_str = now_utc.strftime("%Y-%m-%d")
        mgr = self._get_backup_manager()
        if (
            self._last_backup_date == current_date_str
            and self._last_backup_filename
            and (mgr.backups_dir / self._last_backup_filename).exists()
        ):
            return None

        return self.ensure_daily_backup(reason=f"Daily scheduled snapshot ({current_date_str})")

    def ensure_daily_backup(self, reason: str = "Daily scheduled snapshot") -> Optional[Dict[str, Any]]:
        """
        Creates today's automated backup if none has been recorded for the current UTC date.
        """
        if not self.pipeline:
            from core.pipeline import get_pipeline
            self.pipeline = get_pipeline()

        settings = self.pipeline.settings if self.pipeline else {}
        if not bool(settings.get("auto_backup_enabled", True)):
            return None

        now_utc = datetime.now(timezone.utc)
        current_date_str = now_utc.strftime("%Y-%m-%d")
        mgr = self._get_backup_manager()
        if (
            self._last_backup_date == current_date_str
            and self._last_backup_filename
            and (mgr.backups_dir / self._last_backup_filename).exists()
        ):
            return None

        backup_type = str(settings.get("auto_backup_type", "essential")).strip().lower()
        if backup_type not in ("essential", "models", "full"):
            backup_type = "essential"
        keep_count = max(1, int(settings.get("auto_backup_keep_count", 14)))

        try:
            mgr = self._get_backup_manager()
            res = mgr.run_auto_backup(
                backup_type=backup_type,
                reason=reason,
                keep_count=keep_count,
            )
            self._mark_backup(current_date_str, res["filename"], res["created_at"])
            self._last_backup_status = f"OK ({res['filename']}, {res['size_mb']} MB)"
            logger.info(
                f"💾 Automated daily backup created: {res['filename']} "
                f"({res['size_mb']} MB, {res['files_count']} files, pruned {res.get('pruned_count', 0)} old)."
            )
            return res
        except Exception as e:
            self._last_backup_status = f"ERROR: {str(e)}"
            logger.error(f"Failed to create automated daily backup: {e}", exc_info=True)
            return None

    def trigger_backup_now(self, reason: str = "Manual auto-backup trigger") -> Dict[str, Any]:
        """Forces an immediate automated backup snapshot and updates scheduler state."""
        if not self.pipeline:
            from core.pipeline import get_pipeline
            self.pipeline = get_pipeline()

        settings = self.pipeline.settings if self.pipeline else {}
        backup_type = str(settings.get("auto_backup_type", "essential")).strip().lower()
        if backup_type not in ("essential", "models", "full"):
            backup_type = "essential"
        keep_count = max(1, int(settings.get("auto_backup_keep_count", 14)))

        mgr = self._get_backup_manager()
        res = mgr.run_auto_backup(
            backup_type=backup_type,
            reason=reason,
            keep_count=keep_count,
        )
        now_utc = datetime.now(timezone.utc)
        self._mark_backup(now_utc.strftime("%Y-%m-%d"), res["filename"], res["created_at"])
        self._last_backup_status = f"OK ({res['filename']}, {res['size_mb']} MB)"
        return res

    def trigger_trade_monitor_now(self) -> Dict[str, Any]:
        """Manually trigger immediate execution of trade monitoring & reconciliation."""
        if not self.pipeline:
            from core.pipeline import get_pipeline
            self.pipeline = get_pipeline()

        from core.journal import TradeJournal
        journal = TradeJournal()
        res = journal.reconcile_and_persist_trades()
        now_ts = time.time()
        self._last_trade_monitor_time = now_ts
        now_utc = datetime.now(timezone.utc)
        self._last_trade_monitor_timestamp = now_utc.isoformat()
        rec_count = res.get("reconciled_count", 0)
        active_count = res.get("active_count", 0)
        self._last_trade_monitor_status = f"MANUAL_TRIGGER (Reconciled: {rec_count}, Active: {active_count})"

        closed_trades = res.get("closed_trades", [])  # alerts are dispatched inside TradeJournal

        return {
            "success": True,
            "reconciled_count": rec_count,
            "active_count": active_count,
            "closed_trades": closed_trades,
            "timestamp": self._last_trade_monitor_timestamp,
        }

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
        self._mark_run(now_utc.strftime("%Y-%m-%d"))
        self._last_run_timestamp = now_utc.isoformat()
        self._last_run_status = f"MANUAL_TRIGGER_{job.id}"
        return {"success": True, "job_id": job.id}

    def get_status(self) -> Dict[str, Any]:
        """Returns comprehensive status of the scheduler and trade monitor."""
        settings = self.pipeline.settings if self.pipeline else {}
        enabled = bool(settings.get("auto_run_enabled", False))
        scheduled_time = str(settings.get("auto_run_time", "18:00")).strip()

        enabled_tm = bool(settings.get("trade_monitor_enabled", True))
        interval_tm = max(1, int(settings.get("trade_monitor_interval_minutes", 30)))
        enabled_bk = bool(settings.get("auto_backup_enabled", True))
        bk_type = str(settings.get("auto_backup_type", "essential")).strip().lower()
        bk_keep = max(1, int(settings.get("auto_backup_keep_count", 14)))
        bk_on_job = bool(settings.get("auto_backup_on_job_complete", True))

        now_utc = datetime.now(timezone.utc)
        is_alive = self._thread is not None and self._thread.is_alive()

        # Compute next estimated daily run time
        try:
            target_hour, target_minute = map(int, scheduled_time.split(":"))
            next_run = now_utc.replace(hour=target_hour, minute=target_minute, second=0, microsecond=0)
            if next_run <= now_utc:
                next_run += timedelta(days=1)
            next_run_str = next_run.strftime("%Y-%m-%d %H:%M:%S UTC")
        except Exception:
            next_run_str = f"{scheduled_time} UTC (daily)"

        # Compute next estimated trade monitor check
        if enabled_tm:
            if self._last_trade_monitor_time > 0:
                next_tm_ts = self._last_trade_monitor_time + (interval_tm * 60)
                next_tm_dt = datetime.fromtimestamp(next_tm_ts, timezone.utc)
                next_tm_str = next_tm_dt.strftime("%Y-%m-%d %H:%M:%S UTC")
            else:
                next_tm_str = "PENDING_FIRST_CYCLE"
        else:
            next_tm_str = "DISABLED"

        return {
            "scheduler_active": is_alive,
            "auto_run_enabled": enabled,
            "scheduled_time_utc": scheduled_time,
            "current_utc_time": now_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
            "next_estimated_run": next_run_str if enabled else "DISABLED",
            "last_run_date": self._last_run_date,
            "last_run_timestamp": self._last_run_timestamp,
            "last_run_status": self._last_run_status or "IDLE",
            "trade_monitor_enabled": enabled_tm,
            "trade_monitor_interval_minutes": interval_tm,
            "last_trade_monitor_timestamp": self._last_trade_monitor_timestamp,
            "last_trade_monitor_status": self._last_trade_monitor_status or "IDLE",
            "next_estimated_trade_monitor": next_tm_str,
            "auto_backup_enabled": enabled_bk,
            "auto_backup_type": bk_type,
            "auto_backup_keep_count": bk_keep,
            "auto_backup_on_job_complete": bk_on_job,
            "last_backup_date": self._last_backup_date,
            "last_backup_timestamp": self._last_backup_timestamp,
            "last_backup_filename": self._last_backup_filename,
            "last_backup_status": self._last_backup_status or ("PENDING_TODAY" if enabled_bk else "DISABLED"),
        }


def get_scheduler(pipeline=None) -> DailyAutoRunScheduler:
    """Convenience accessor for DailyAutoRunScheduler singleton."""
    return DailyAutoRunScheduler.get_instance(pipeline=pipeline)
