"""Page loads show the saved readings; today's refresh (market context, range, ledger) runs in the background."""

import threading
import time
from datetime import datetime, timedelta, timezone

import pytest

from core import forward_ledger, moe_engine, regime_model
from core import pipeline as pl


def _bare_pipeline():
    p = pl.OmniKNNPipeline.__new__(pl.OmniKNNPipeline)
    p.readings_refresh_enabled = False
    p._readings_lock = threading.Lock()
    p._readings_state = {"running": False, "run_id": 0, "started_at": None, "finished_at": None,
                         "updated": False, "updated_assets": [], "message": ""}
    return p


def test_page_load_uses_the_saved_range_and_never_computes_it(monkeypatch):
    eng = moe_engine.MoEEngine.__new__(moe_engine.MoEEngine)
    eng._readings = {"BTC": {"as_of": "2026-10-10", "terminal_pct": {"p5": -9.0, "p95": 11.0}}}
    eng.available = lambda: True
    eng.compute_all = lambda *a, **k: pytest.fail("a page load must not compute the range")
    monkeypatch.setattr(moe_engine, "get_engine", lambda: eng)
    got = _bare_pipeline()._moe_prediction("BTC", {}, refresh=False)
    assert got["as_of"] == "2026-10-10"


@pytest.mark.parametrize("refresh", [False, True])
def test_page_load_uses_the_saved_panel_and_logs_no_ledger_row(monkeypatch, refresh):
    seen, logged = [], []

    def predict_live(aid, raw_dir, active, refresh_panel=True):
        seen.append(refresh_panel)
        return {"p_up": 0.5}

    monkeypatch.setattr(regime_model, "predict_live", predict_live)
    monkeypatch.setattr(forward_ledger, "record", lambda *a, **k: logged.append(a))
    monkeypatch.setattr(forward_ledger, "report", lambda: {"logged_rows": 3})
    ctx = _bare_pipeline()._regime_prediction("BTC", {"v_sum": 1.0, "direction_final": 1}, refresh=refresh)
    assert seen == [refresh]
    assert len(logged) == (1 if refresh else 0)
    assert ctx["live_track"]["logged_rows"] == 3  # the page still shows the ledger's track record


def test_refresh_runs_only_when_switched_on_one_at_a_time_and_not_too_often(monkeypatch):
    p = _bare_pipeline()
    started, gate = [], threading.Event()

    def fake_refresh():
        started.append(1)
        gate.wait(5)
        with p._readings_lock:
            p._readings_state.update(running=False)

    p._refresh_readings = fake_refresh
    assert p.start_readings_refresh()["running"] is False and started == []  # off unless the hub launcher enables it

    p.readings_refresh_enabled = True
    assert p.start_readings_refresh()["running"] is True
    assert p.start_readings_refresh()["run_id"] == 1  # a second page load joins the running refresh
    gate.set()
    for _ in range(100):
        if not p.readings_refresh_status()["running"]:
            break
        time.sleep(0.02)
    assert started == [1]
    assert p.start_readings_refresh()["run_id"] == 1  # finished moments ago: not again yet

    old = (datetime.now(timezone.utc) - timedelta(seconds=p.READINGS_REFRESH_EVERY_S + 5)).isoformat()
    p._readings_state["started_at"] = old
    assert p.start_readings_refresh()["run_id"] == 2


def test_refresh_reports_what_changed(monkeypatch):
    from core import market_context

    p = _bare_pipeline()
    calls = []

    class _Data:
        def get_asset_data(self, aid, *a, **k):
            calls.append(("prices", aid))

    p.data_engine = _Data()
    p.load_matlab_signal = lambda aid, *a, **k: calls.append(("signal", aid))
    monkeypatch.setattr(pl, "load_assets_registry", lambda: [{"id": "BTC"}, {"id": "GOLD"}])
    monkeypatch.setattr(market_context, "load_panel", lambda refresh=True: calls.append(("panel", refresh)))
    prints = iter([{"panel": 1.0, "BTC": ("2026-10-10", "2026-10-11"), "GOLD": ("2026-10-09", "2026-10-09")},
                   {"panel": 2.0, "BTC": ("2026-10-11", "2026-10-12"), "GOLD": ("2026-10-09", "2026-10-09")}])
    p._readings_fingerprint = lambda ids: next(prints)
    p._readings_state["running"] = True
    p._refresh_readings()
    st = p.readings_refresh_status()
    assert calls[0] == ("panel", True)
    assert ("prices", "BTC") in calls and ("signal", "GOLD") in calls
    assert st["running"] is False and st["updated"] is True
    assert st["updated_assets"] == ["BTC"]
    assert st["message"] == "new data for BTC; market context refreshed"


def test_refresh_status_endpoint_is_idle_without_the_hub_launcher():
    from fastapi.testclient import TestClient
    from api.app import app

    res = TestClient(app).get("/api/readings/refresh-status")
    assert res.status_code == 200
    assert res.json()["running"] is False
