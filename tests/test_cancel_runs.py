"""Cancel in the web front stops every scenario run in flight: nothing is journaled or posted after it."""

import subprocess
import sys
import threading
import time

import pandas as pd
import pytest

from core import job_manager as jm_mod
from core import pipeline as pl


class _Recorder:
    def __init__(self):
        self.logged, self.posted = [], []

    # journal
    def log_signal(self, sig):
        self.logged.append(sig)

    def open_positions(self, reconcile=True):
        return []

    # notifier
    def has_signal_targets(self):
        return True

    def send_discord_signal(self, sig):
        self.posted.append(sig)
        return {"success": True}


def _bare_pipeline(monkeypatch, matlab):
    """A pipeline whose data, MATLAB, journal and Discord are all stand-ins (no real file, process or post)."""
    p = pl.OmniKNNPipeline.__new__(pl.OmniKNNPipeline)
    rec = _Recorder()
    p.journal = rec
    p.notifier = rec
    p.settings = {}
    df = pd.DataFrame({"Open": [1.0], "High": [1.0], "Low": [1.0], "Close": [1.0], "Volume": [1.0]},
                      index=pd.to_datetime(["2026-10-09"]))

    class _Data:
        def get_asset_data(self, *a, **k):
            return df, {"id": "ZZCANCEL"}

        def sync_macro_indicators(self, *a, **k):
            pass

    p.data_engine = _Data()
    p._refresh_validation = lambda aid: None
    p.run_matlab_pipeline = matlab
    monkeypatch.setattr(pl, "get_asset_by_id", lambda aid: {"id": aid})
    monkeypatch.setattr(pl, "data_is_current", lambda df, aid: (True, ""))
    return p, rec


def _long(asset_id):
    return {"asset_id": asset_id, "date": "2026-10-11", "direction": "LONG", "entry_price": 1.0, "chart_history": {}}


def test_uncancelled_run_journals_and_posts(monkeypatch):
    p, rec = _bare_pipeline(monkeypatch, lambda aid, **k: _long(aid))
    p.run_pipeline("zzcancel", force_refresh=True, dispatch_discord=True)
    assert len(rec.logged) == 1 and len(rec.posted) == 1


def test_cancel_during_matlab_run_neither_journals_nor_posts(monkeypatch):
    def matlab(aid, **k):
        pl.cancel_all_runs()  # Cancel pressed while MATLAB was running
        return _long(aid)

    p, rec = _bare_pipeline(monkeypatch, matlab)
    with pytest.raises(pl.RunCancelled):
        p.run_pipeline("zzcancel", force_refresh=True, dispatch_discord=True)
    assert rec.logged == [] and rec.posted == []


def test_run_from_before_cancel_stops_before_matlab(monkeypatch):
    calls = []
    p, rec = _bare_pipeline(monkeypatch, lambda aid, **k: calls.append(aid) or _long(aid))
    epoch = pl.current_run_epoch()
    pl.cancel_all_runs()
    with pytest.raises(pl.RunCancelled):
        p.run_pipeline("zzcancel", force_refresh=True, dispatch_discord=True, epoch=epoch)
    assert calls == [] and rec.logged == [] and rec.posted == []


def test_run_queued_behind_matlab_lock_is_dropped_on_cancel():
    p = pl.OmniKNNPipeline.__new__(pl.OmniKNNPipeline)
    ran, raised = [], []
    p._run_matlab_pipeline_locked = lambda *a, **k: ran.append(a) or {"asset_id": "BTC"}

    def _queued():
        try:
            p.run_matlab_pipeline("btc", scenario=1)
        except pl.RunCancelled:
            raised.append(True)

    pl._MATLAB_RUN_LOCK.acquire()  # another asset's MATLAB run holds the lock
    try:
        t = threading.Thread(target=_queued)
        t.start()
        time.sleep(0.3)
        pl.cancel_all_runs()
    finally:
        pl._MATLAB_RUN_LOCK.release()
    t.join(5)
    assert raised == [True] and ran == []
    assert not pl._MATLAB_RUN_LOCK.locked()


def test_cancel_kills_the_live_matlab_process(monkeypatch):
    real_popen = subprocess.Popen
    started = []

    def fake_popen(args, *a, **k):
        if args and args[0] == "matlab":  # a long sleeper stands in for MATLAB
            proc = real_popen([sys.executable, "-c", "import time; time.sleep(120)"], *a, **k)
            started.append(proc)
            return proc
        return real_popen(args, *a, **k)

    monkeypatch.setattr(pl.subprocess, "Popen", fake_popen)
    p = pl.OmniKNNPipeline.__new__(pl.OmniKNNPipeline)
    p._write_daily_funding = lambda aid: None
    p._prepare_range_override = lambda aid, cb=None: None
    raised = []

    def _run():
        try:
            p._run_matlab_pipeline_locked("ZZCANCEL", scenario=1)
        except pl.RunCancelled:
            raised.append(True)

    t = threading.Thread(target=_run)
    t.start()
    for _ in range(100):
        if started:
            break
        time.sleep(0.05)
    time.sleep(0.3)
    t0 = time.time()
    pl.cancel_all_runs()
    t.join(30)
    assert raised == [True]
    assert time.time() - t0 < 30
    assert started[0].poll() is not None  # the process is gone
    assert started[0].pid not in pl._live_children


def _job_manager(tmp_path, monkeypatch, run_pipeline):
    monkeypatch.setattr(jm_mod, "STATE_FILE", tmp_path / "jobs_state.json")

    class _Pipe:
        pass

    fake = _Pipe()
    fake.run_pipeline = run_pipeline
    monkeypatch.setattr(pl, "get_pipeline", lambda: fake)
    return jm_mod.JobManager()


def test_job_stops_at_the_cancelled_asset(tmp_path, monkeypatch):
    ran = []

    def run_pipeline(asset_id, **k):
        ran.append(asset_id)
        if asset_id == "AAA":
            pl.cancel_all_runs()
            raise pl.RunCancelled("AAA run cancelled")
        return {"asset_id": asset_id, "direction": "ABSTAIN"}

    jm = _job_manager(tmp_path, monkeypatch, run_pipeline)
    job = jm_mod.Job(job_id="job_test_cancel", scenario=1, target_asset="AAA,BBB")
    jm._active_job = job
    jm._run_job_worker(job)
    assert job.status == "CANCELLED"
    assert ran == ["AAA"]  # BBB never started
    assert job.results == []


def test_cancelled_job_stays_in_history(tmp_path, monkeypatch):
    jm = _job_manager(tmp_path, monkeypatch, lambda asset_id, **k: {"asset_id": asset_id, "direction": "ABSTAIN"})
    first = jm.start_job(scenario=1, asset_id="AAA")
    jm.cancel_job(first.id)
    jm._worker_thread.join(5)
    second = jm.start_job(scenario=1, asset_id="AAA")
    jm._worker_thread.join(5)
    assert any(j is first for j in jm._recent_jobs)
    assert jm._active_job is second
