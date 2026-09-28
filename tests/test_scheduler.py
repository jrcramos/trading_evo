"""
Unit tests for DailyAutoRunScheduler background daemon and automated trade lifecycle monitor.
"""

from pathlib import Path
import sys
import time
from datetime import datetime, timezone
import pytest

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from core.scheduler import DailyAutoRunScheduler
from core.pipeline import get_pipeline


def test_scheduler_status_and_defaults():
    pipeline = get_pipeline()
    scheduler = DailyAutoRunScheduler(pipeline=pipeline)

    status = scheduler.get_status()
    assert "trade_monitor_enabled" in status
    assert status["trade_monitor_enabled"] is True
    assert status["trade_monitor_interval_minutes"] == 30
    assert "last_trade_monitor_status" in status
    assert "next_estimated_trade_monitor" in status


def test_scheduler_manual_trade_monitor_trigger():
    pipeline = get_pipeline()
    scheduler = DailyAutoRunScheduler(pipeline=pipeline)

    res = scheduler.trigger_trade_monitor_now()
    assert res["success"] is True
    assert "reconciled_count" in res
    assert "active_count" in res
    assert "timestamp" in res

    # Verify telemetry in get_status()
    status = scheduler.get_status()
    assert status["last_trade_monitor_timestamp"] is not None
    assert "MANUAL_TRIGGER" in status["last_trade_monitor_status"]


def test_trade_monitor_interval_evaluation():
    pipeline = get_pipeline()
    scheduler = DailyAutoRunScheduler(pipeline=pipeline)

    # Configure short interval in pipeline settings
    pipeline.settings["trade_monitor_enabled"] = True
    pipeline.settings["trade_monitor_interval_minutes"] = 10

    # Ensure grace period passes
    scheduler._start_time = time.time() - 10.0
    scheduler._last_trade_monitor_time = 0.0

    scheduler._check_trade_monitor()
    assert scheduler._last_trade_monitor_time > 0
    first_run_time = scheduler._last_trade_monitor_time

    # Immediate second check should skip because 10 mins haven't elapsed
    scheduler._check_trade_monitor()
    assert scheduler._last_trade_monitor_time == first_run_time


def test_closed_signals_webhook_configuration():
    pipeline = get_pipeline()
    notifier = pipeline.notifier
    assert hasattr(notifier, "closed_signals_webhook_url")
    assert notifier.closed_signals_webhook_url.startswith("https://discord.com/api/webhooks/")

