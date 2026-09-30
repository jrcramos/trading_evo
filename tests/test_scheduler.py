"""
Unit tests for DailyAutoRunScheduler background daemon and automated trade lifecycle monitor.

Hermetic: they use a stub pipeline with explicit settings and a fake journal. They used to build the real pipeline, so
they depended on the user's saved monitor interval and Discord webhooks, and "trigger" ran a real reconcile of the real
trade journal (which can close trades and post alerts).
"""

from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import core.journal as journal_mod
from core.notifier import SignalNotifier
from core.scheduler import DailyAutoRunScheduler


class _FakeJournal:
    calls = 0

    def reconcile_and_persist_trades(self, *a, **k):
        _FakeJournal.calls += 1
        return {"reconciled_count": 0, "active_count": 3, "closed_trades": []}


@pytest.fixture(autouse=True)
def fake_journal(monkeypatch):
    _FakeJournal.calls = 0
    monkeypatch.setattr(journal_mod, "TradeJournal", _FakeJournal)


def _pipeline(**settings):
    base = {"trade_monitor_enabled": True, "trade_monitor_interval_minutes": 30}
    base.update(settings)
    return SimpleNamespace(settings=base)


def test_scheduler_status_reflects_the_configured_monitor():
    scheduler = DailyAutoRunScheduler(pipeline=_pipeline(trade_monitor_interval_minutes=15))
    status = scheduler.get_status()
    assert status["trade_monitor_enabled"] is True
    assert status["trade_monitor_interval_minutes"] == 15
    assert "last_trade_monitor_status" in status
    assert "next_estimated_trade_monitor" in status


def test_scheduler_status_defaults_when_unconfigured():
    status = DailyAutoRunScheduler(pipeline=SimpleNamespace(settings={})).get_status()
    assert status["trade_monitor_enabled"] is True
    assert status["trade_monitor_interval_minutes"] == 30


def test_scheduler_manual_trade_monitor_trigger():
    scheduler = DailyAutoRunScheduler(pipeline=_pipeline())

    res = scheduler.trigger_trade_monitor_now()
    assert res["success"] is True
    assert res["reconciled_count"] == 0 and res["active_count"] == 3
    assert "timestamp" in res
    assert _FakeJournal.calls == 1

    status = scheduler.get_status()
    assert status["last_trade_monitor_timestamp"] is not None
    assert "MANUAL_TRIGGER" in status["last_trade_monitor_status"]


def test_trade_monitor_interval_evaluation():
    scheduler = DailyAutoRunScheduler(pipeline=_pipeline(trade_monitor_interval_minutes=10))

    # Ensure grace period passes
    scheduler._start_time = time.time() - 10.0
    scheduler._last_trade_monitor_time = 0.0

    scheduler._check_trade_monitor()
    assert scheduler._last_trade_monitor_time > 0
    first_run_time = scheduler._last_trade_monitor_time
    assert _FakeJournal.calls == 1

    # Immediate second check should skip because 10 mins haven't elapsed
    scheduler._check_trade_monitor()
    assert scheduler._last_trade_monitor_time == first_run_time
    assert _FakeJournal.calls == 1


def test_disabled_monitor_never_reconciles():
    scheduler = DailyAutoRunScheduler(pipeline=_pipeline(trade_monitor_enabled=False))
    scheduler._start_time = time.time() - 10.0
    scheduler._check_trade_monitor()
    assert _FakeJournal.calls == 0


def test_closed_signals_webhook_configuration():
    url = "https://discord.com/api/webhooks/1/test"
    notifier = SignalNotifier(closed_signals_webhook_url=url)
    assert notifier.closed_signals_webhook_url == url
