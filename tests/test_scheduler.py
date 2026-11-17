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


def test_daily_run_fires_once_per_day_across_restarts(tmp_path, monkeypatch):
    """The 'already ran today' date survives a restart, so a hub restarted after the scheduled time does not run
    Scenario 1 (and post the cards to Discord) a second time."""
    import core.job_manager as jm_mod

    started = []

    class _FakeJobs:
        def start_job(self, **kw):
            started.append(kw)
            return SimpleNamespace(id=f"job{len(started)}")

    monkeypatch.setattr(jm_mod, "get_job_manager", lambda: _FakeJobs())
    state = tmp_path / "scheduler_state.json"
    settings = {"auto_run_enabled": True, "auto_run_time": "00:00"}   # always "passed"

    first = DailyAutoRunScheduler(pipeline=SimpleNamespace(settings=settings), state_path=state)
    first._check_and_trigger()
    first._check_and_trigger()
    assert len(started) == 1 and state.exists()

    restarted = DailyAutoRunScheduler(pipeline=SimpleNamespace(settings=settings), state_path=state)
    restarted._check_and_trigger()
    assert len(started) == 1          # the restart sees today's run on disk


def test_daily_run_waits_for_a_running_job_instead_of_skipping_the_day(tmp_path, monkeypatch):
    import core.job_manager as jm_mod

    started = []
    busy = {"job": SimpleNamespace(id="full-reset", status="RUNNING")}

    class _Jobs:
        def get_active_job(self):
            return busy["job"]

        def start_job(self, **kw):
            started.append(kw)
            return SimpleNamespace(id="daily")

    monkeypatch.setattr(jm_mod, "get_job_manager", lambda: _Jobs())
    s = DailyAutoRunScheduler(pipeline=SimpleNamespace(settings={"auto_run_enabled": True, "auto_run_time": "00:00"}),
                              state_path=tmp_path / "state.json")
    s._check_and_trigger()
    assert started == [] and s._last_run_date is None and s._last_run_status.startswith("WAITING")
    busy["job"] = None                 # the Full Reset finished
    s._check_and_trigger()
    assert len(started) == 1 and s._last_run_date is not None


def test_daily_run_time_is_compared_as_a_time_not_text(tmp_path, monkeypatch):
    from core import scheduler as sched_mod

    assert sched_mod._minutes_of_day("9:30") == 570
    assert sched_mod._minutes_of_day("18:00") == 1080
    assert sched_mod._minutes_of_day("25:00") is None and sched_mod._minutes_of_day("noon") is None

    import core.job_manager as jm_mod
    started = []
    monkeypatch.setattr(jm_mod, "get_job_manager",
                        lambda: SimpleNamespace(start_job=lambda **kw: started.append(kw) or SimpleNamespace(id="j")))

    class _Clock(sched_mod.datetime):
        @classmethod
        def now(cls, tz=None):
            return sched_mod.datetime(2026, 11, 3, 10, 0, tzinfo=sched_mod.timezone.utc)

    monkeypatch.setattr(sched_mod, "datetime", _Clock)
    s = DailyAutoRunScheduler(pipeline=SimpleNamespace(settings={"auto_run_enabled": True, "auto_run_time": "9:30"}),
                              state_path=tmp_path / "state.json")
    s._check_and_trigger()
    assert len(started) == 1          # 10:00 is after 9:30 ('10:00' >= '9:30' is False as text)


def test_closed_signals_webhook_configuration():
    url = "https://discord.com/api/webhooks/1/test"
    notifier = SignalNotifier(closed_signals_webhook_url=url)
    assert notifier.closed_signals_webhook_url == url


def test_daily_auto_backup_runs_once_per_day_and_coexists_with_run_state(tmp_path):
    """The scheduler takes one automated backup per UTC day and persists last_auto_backup_date alongside last_auto_run_date."""
    from core.backup_manager import BackupManager

    root = tmp_path / "proj"
    (root / "config").mkdir(parents=True)
    (root / "config" / "app_settings.json").write_text('{"capital": 1000}', encoding="utf-8")
    backups_dir = tmp_path / "backups"
    mgr = BackupManager(project_root=root, backups_dir=backups_dir)

    state_file = tmp_path / "scheduler_state.json"
    settings = {"auto_backup_enabled": True, "auto_backup_type": "essential", "auto_backup_keep_count": 5}
    sched = DailyAutoRunScheduler(
        pipeline=SimpleNamespace(settings=settings),
        state_path=state_file,
        backup_mgr=mgr,
    )
    sched._start_time = time.time() - 30.0  # past the 10s startup grace window

    res1 = sched._check_auto_backup()
    assert res1 is not None and res1["success"] is True
    assert len(mgr.list_backups()) == 1

    # Second check on the same day is a no-op
    res2 = sched._check_auto_backup()
    assert res2 is None
    assert len(mgr.list_backups()) == 1

    # Restarting the scheduler reads last_auto_backup_date from state_file and does not duplicate today's backup
    restarted = DailyAutoRunScheduler(
        pipeline=SimpleNamespace(settings=settings),
        state_path=state_file,
        backup_mgr=mgr,
    )
    restarted._start_time = time.time() - 30.0
    assert restarted._check_auto_backup() is None
    assert restarted.get_status()["last_backup_filename"] == res1["filename"]
