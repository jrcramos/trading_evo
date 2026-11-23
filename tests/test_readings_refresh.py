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


def test_page_load_cards_are_reused_only_while_no_input_changes(monkeypatch):
    """Page loads rebuilt every card (~1 s per asset, 15-40 s per Market Matrix load). A built card is reused only while
    no input file and no setting has changed; refresh=True is never cached; callers get copies."""
    p = object.__new__(pl.OmniKNNPipeline)
    p.settings = {"capital": 1000.0}
    stamp = {"v": (1, 10)}
    calls = []
    monkeypatch.setattr(pl.OmniKNNPipeline, "_signal_inputs_stamp", staticmethod(lambda: stamp["v"]))
    monkeypatch.setattr(pl.OmniKNNPipeline, "_STAMP_MEMO_S", 0.0)       # see every change at once (the memo is tested below)
    p._load_matlab_signal_built = lambda aid, df=None, refresh=True: calls.append(aid) or {"asset_id": aid.upper(), "n": len(calls)}

    first = p.load_matlab_signal("BTC", refresh=False)
    again = p.load_matlab_signal("btc", refresh=False)
    assert len(calls) == 1 and first == again
    again["n"] = 99                                              # a caller editing its copy does not touch the cache
    assert p.load_matlab_signal("BTC", refresh=False)["n"] == 1

    stamp["v"] = (2, 10)                                         # a file changed (a run, the readings refresh, a save)
    p.load_matlab_signal("BTC", refresh=False)
    assert len(calls) == 2
    p.settings["capital"] = 2000.0                               # a setting changed in memory
    p.load_matlab_signal("BTC", refresh=False)
    assert len(calls) == 3
    p.load_matlab_signal("BTC", refresh=True)                    # refresh=True always rebuilds
    assert len(calls) == 4


def _cached_pipeline(monkeypatch, assets, newest_ns):
    p = object.__new__(pl.OmniKNNPipeline)
    p.settings = {"capital": 1000.0}
    scans, calls = [], []
    monkeypatch.setattr(pl.OmniKNNPipeline, "_signal_inputs_stamp", staticmethod(lambda: scans.append(1) or (newest_ns(), 10)))
    monkeypatch.setattr(pl, "load_assets_registry", lambda: [{"id": a} for a in assets])
    p._load_matlab_signal_built = lambda aid, df=None, refresh=True: calls.append(aid) or {"asset_id": aid}
    return p, scans, calls


def test_one_folder_scan_serves_a_whole_page_load(monkeypatch):
    """2026-11-23: the cache check scanned the data folders twice per asset (42 scans, ~7 s, per Market Matrix load)."""
    p, scans, calls = _cached_pipeline(monkeypatch, ["A", "B", "C"], lambda: 1)
    for a in "ABC":
        p.load_matlab_signal(a, refresh=False)
    assert calls == ["A", "B", "C"]
    scans.clear()
    p.__dict__.pop("_stamp_memo", None)                          # a later page load: the last scan is too old to reuse
    for a in "ABC":                                              # warm page load: every card from the cache, one scan
        p.load_matlab_signal(a, refresh=False)
    assert calls == ["A", "B", "C"] and len(scans) == 1


def test_card_warmer_builds_missing_cards_and_waits_for_files_to_settle(monkeypatch):
    import time as _t
    from core import job_manager
    newest = {"ns": int((_t.time() - 3600) * 1e9)}
    p, _scans, calls = _cached_pipeline(monkeypatch, ["A", "B"], lambda: newest["ns"])
    running = {"v": False}
    monkeypatch.setattr(job_manager, "get_job_manager", lambda: type("J", (), {"is_running": lambda self: running["v"]})())

    assert p.warm_card_cache() == ["A", "B"] and calls == ["A", "B"]
    assert p.warm_card_cache() == []                             # all cached: nothing rebuilt
    p.load_matlab_signal("A", refresh=False)
    assert calls == ["A", "B"]                                   # the page load finds it ready

    newest["ns"] = int(_t.time() * 1e9)                          # a file was just written (a run or a refresh is writing)
    _t.sleep(1.05)
    assert p.warm_card_cache() == []                             # not settled yet: wait
    assert p.warm_card_cache(settle=False) == ["A", "B"]         # the readings refresh warms at once when it is done

    newest["ns"] = int((_t.time() - 3600) * 1e9) + 1
    running["v"] = True
    _t.sleep(1.05)
    assert p.warm_card_cache() == []                             # never while a job runs


def test_live_quote_in_todays_bar_does_not_count_as_new_input(tmp_path):
    """The live price board rewrites today's bar about once a minute while a page is open; the cards are built from closed bars,
    so a price file counts only by its last date (2026-11-23: every card was thrown away each minute)."""
    f = tmp_path / "ZZ_1d.csv"
    f.write_text("Date,Open,High,Low,Close,Volume\n2026-11-20 00:00:00+00:00,1,2,0.5,1.5,10\n"
                 "2026-11-21 00:00:00+00:00,1.5,2,1,1.8,12\n", encoding="utf-8")
    before = pl.OmniKNNPipeline._price_file_tail(str(f))
    f.write_text(f.read_text(encoding="utf-8").replace("1.5,2,1,1.8,12", "1.5,2.4,1,2.2,30"), encoding="utf-8")   # live quote
    assert pl.OmniKNNPipeline._price_file_tail(str(f)) == before == "2026-11-21"
    with open(f, "a", encoding="utf-8") as h:
        h.write("2026-11-22 00:00:00+00:00,2.2,2.3,2.1,2.25,5\n")                                                  # a new bar
    assert pl.OmniKNNPipeline._price_file_tail(str(f)) == "2026-11-22"
