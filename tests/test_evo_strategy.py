"""Evolved strategy trade module (core/evo_strategy.py). Everything in temporary folders: no MATLAB, no real data file is written."""

import json

import numpy as np
import pandas as pd
import pytest

from core import evo_strategy as evo


def _strategy(**over):
    s = {"asset": "TEST", "feature_names": ["a", "b"], "w": [1.0, -1.0], "bias": 0.0, "dead_band": 0.5, "gain": 2.0, "smoothing": 0.0,
         "emax": 4.0, "lev": 0.5, "max_leverage": 2.0, "mu": [0.0, 0.0], "sd": [1.0, 1.0], "good": [True, True]}
    s.update(over)
    return s


def test_positions_dead_band_cap_and_side():
    f = pd.DataFrame({"a": [0.0, 2.0, -2.0, 5.0], "b": [0.0, 0.0, 0.0, -5.0]}, index=["d1", "d2", "d3", "d4"])
    out = evo.positions(_strategy(), f)
    r2 = np.sqrt(2)
    # score = (a - b) / sqrt(2); size = min(4, 2 * max(0, |score| - 0.5)) * 0.5
    assert out["position"].iloc[0] == 0.0                                    # inside the dead-band: flat
    assert out["position"].iloc[1] == pytest.approx(2 * (2 / r2 - 0.5) * 0.5)
    assert out["position"].iloc[2] == pytest.approx(-2 * (2 / r2 - 0.5) * 0.5)   # same size, short
    assert out["position"].iloc[3] == pytest.approx(4.0 * 0.5)               # capped at emax * lev


def test_positions_smoothing_matches_matlab_filter():
    f = pd.DataFrame({"a": [1.0, 1.0, 1.0], "b": [0.0, 0.0, 0.0]}, index=["d1", "d2", "d3"])
    out = evo.positions(_strategy(smoothing=0.5, dead_band=0.0), f)
    raw = 1 / np.sqrt(2)
    assert list(out["score"]) == pytest.approx([0.5 * raw, 0.75 * raw, 0.875 * raw])   # filter(1 - al, [1, -al], x) from 0


def test_positions_standardise_clip_and_missing():
    f = pd.DataFrame({"a": [100.0, np.nan], "b": [0.0, 0.0]}, index=["d1", "d2"])
    out = evo.positions(_strategy(mu=[1.0, 0.0], sd=[2.0, 1.0], dead_band=0.0, good=[True, False]), f)
    assert out["score"].iloc[0] == pytest.approx(5 / np.sqrt(2))             # z clipped to +5; input b is switched off
    assert out["score"].iloc[1] == 0.0                                       # a missing input counts as 0


def test_positions_refuse_missing_input():
    with pytest.raises(ValueError):
        evo.positions(_strategy(), pd.DataFrame({"a": [1.0]}, index=["d1"]))


def test_sizing_splits_capital_and_sets_the_stop():
    sz = evo.sizing(-1.5, 100.0, 4, 1000.0)
    assert sz["share_pct"] == 25.0 and sz["notional_pct"] == pytest.approx(37.5)
    # margin = the asset's whole share (as tested); leverage = notional / margin = the position; the exchange setting rounds up
    assert sz["margin_pct"] == pytest.approx(25.0) and sz["margin_usd"] == pytest.approx(250.0)
    assert sz["leverage"] == pytest.approx(1.5) and sz["exchange_leverage"] == 2.0
    assert sz["margin_usd"] * sz["leverage"] == pytest.approx(1000.0 * 0.375)   # the journal's notional is unchanged
    assert sz["stop_price"] == pytest.approx(100 * (1 + 0.95 / 1.5))         # a short's stop lies above the entry
    small = evo.sizing(0.4, 100.0, 1, 1000.0)
    assert small["stop_price"] is None and small["exchange_leverage"] == 2.0  # a move of 237% cannot happen to a long
    assert small["margin_usd"] == pytest.approx(1000.0) and small["leverage"] == pytest.approx(0.4)
    # no 1x on Hyperliquid (user 2026-11-21): set 2x and add the other half, so the order's whole value backs it as at 1x
    assert small["order_margin_pct"] == pytest.approx(20.0) and small["add_margin_pct"] == pytest.approx(20.0)
    assert small["total_margin_pct"] == pytest.approx(40.0)
    one = evo.sizing(0.4, 100.0, 1, 1000.0, min_leverage=1)                    # an exchange that takes 1x: the old rule
    assert one["exchange_leverage"] == 1.0 and one["add_margin_pct"] == 0.0 and one["total_margin_pct"] == pytest.approx(40.0)
    assert evo.sizing(0.0, 100.0, 4, 1000.0)["margin_usd"] == 0.0


def test_enabled_needs_module_selection_and_file(tmp_path, monkeypatch):
    monkeypatch.setattr(evo, "STRATEGY_DIR", tmp_path)
    monkeypatch.setattr(evo.app_settings, "asset_ids", lambda path=None: ["GOLD", "BTC", "NVDA"])
    (tmp_path / "GOLD.json").write_text(json.dumps(_strategy(asset="GOLD")), encoding="utf-8")
    (tmp_path / "BTC.json").write_text(json.dumps(_strategy(asset="BTC")), encoding="utf-8")
    assert evo.enabled_assets({"trade_module": "knn", "evo_assets": ["GOLD"]}) == []
    assert evo.enabled_assets({"trade_module": "evo", "evo_assets": ["gold", "NVDA"]}) == ["GOLD"]   # NVDA has no strategy file
    assert evo.is_enabled("gold", {"trade_module": "evo", "evo_assets": ["GOLD"]})
    assert not evo.is_enabled("BTC", {"trade_module": "evo", "evo_assets": ["GOLD"]})


def test_compute_reads_the_last_closed_bar(tmp_path, monkeypatch):
    monkeypatch.setattr(evo, "STRATEGY_DIR", tmp_path)
    (tmp_path / "TEST.json").write_text(json.dumps(_strategy(dead_band=0.0)), encoding="utf-8")
    frame = pd.DataFrame({"a": [1.0, 1.0, -1.0, 9.0], "b": [0.0, 0.0, 0.0, 0.0]},
                         index=["2026-11-05", "2026-11-06", "2026-11-09", "2026-11-10"])
    monkeypatch.setattr(evo, "feature_frame", lambda asset, settings: frame)
    r = evo.compute("test", settings={}, today="2026-11-10")                 # the bar dated today is still forming
    assert r["bar_date"] == "2026-11-09" and r["direction"] == "SHORT"
    assert r["since"] == "2026-11-09" and r["bars_in_side"] == 1
    assert r["previous_position"] > 0 > r["position"]
    assert r["history"]["dates"][-1] == "2026-11-09"


def test_card_keeps_one_advice_and_status_label():
    r = {"direction": "LONG", "position": 1.2, "previous_position": 1.0, "score": 0.8, "bar_date": "2026-11-09", "since": "2026-11-03",
         "bars_in_side": 5, "max_leverage": 6.5, "stats": None}
    sz = evo.sizing(1.2, 4000.0, 2, 1000.0)
    knn = "  TRADE SIGNAL CARD — x\n  ACTIONABLE ADVICE:   SHORT ▼\n  Advice Reason:       gate\n  STATUS:          MARGINAL\n"
    txt = evo.card_text("GOLD", "2026-11-10", 4000.0, r, sz, None, knn)
    assert txt.count("ACTIONABLE ADVICE:") == 1 and txt.count("Advice Reason:") == 1 and txt.count("\n  STATUS:") == 1
    assert "ACTIONABLE ADVICE:   LONG" in txt and "KNN's own call:      SHORT" in txt
    assert "Take-Profit:     none" in txt and "LONG 60.00% of capital" in txt       # 1.2x of a 50% share
    assert "Leverage to set:   2x, isolated" in txt and "ADD 20.00%" in txt and "50.00%" in txt    # 2x takes 30%, add 20% -> the share
    stale = evo.card_text("GOLD", "2026-11-10", 4000.0, None, None, "no reading yet (run the asset)", knn)
    assert "ACTIONABLE ADVICE:   NO TRADE" in stale and "no reading yet" in stale


def test_pipeline_module_sets_direction_or_refuses_a_stale_reading(tmp_path, monkeypatch):
    from core import pipeline as pl

    class J:
        def find_open_position(self, *a, **k):
            return None

        def get_records(self, limit=None):
            return []

    p = pl.OmniKNNPipeline.__new__(pl.OmniKNNPipeline)
    p.settings = {"capital": 1000.0, "trade_module": "evo", "evo_assets": ["GOLD"]}
    p.journal = J()
    monkeypatch.setattr(evo, "enabled_assets", lambda settings=None: ["GOLD"])
    base = {"asset_id": "GOLD", "date": "2026-11-10", "feature_date": "2026-11-09", "direction": "LONG", "entry_price": 4000.0,
            "take_profit": 4400.0, "stop_loss": 3700.0, "card_text": "  ACTIONABLE ADVICE:   LONG ▲\n  STATUS:          OK\n"}
    reading = {"direction": "SHORT", "position": -2.0, "previous_position": -1.0, "score": -1.1, "bar_date": "2026-11-09",
               "since": "2026-11-05", "bars_in_side": 3, "max_leverage": 6.5, "stats": None, "history": None, "strategy_created": "x"}
    monkeypatch.setattr(evo, "reading", lambda asset: reading)
    sig = dict(base)
    p._apply_evo_module(sig, "GOLD")
    assert sig["direction"] == "SHORT" and sig["knn_direction"] == "LONG" and sig["status"] == "ACTIVE_TRADE"
    assert sig["take_profit"] == 0.0 and sig["stop_loss"] == pytest.approx(4000 * (1 + 0.95 / 2), rel=1e-4)
    assert sig["position_size"]["notional_pct"] == 200.0 and sig["position_size"]["leverage"] == 2.0
    # the matrix card's "Today": a 1x -> 2x short adds 100% of the asset's own $100 (capital_per_asset, 2026-11-21)
    assert sig["evo_strategy"]["today"]["code"] == "resize" and sig["evo_strategy"]["today"]["delta_pct"] == pytest.approx(100.0)
    assert sig["evo_strategy"]["today"]["scale_pct"] == pytest.approx(100.0) and sig["position_size"]["scale_pct"] == 100.0
    assert sig["evo_strategy"]["today"]["text"].startswith("ADD 100% to your open SHORT (x2.00): from 100.00% ($100.00) to 200.00% ($200.00)")
    assert sig["position_size"]["capital"] == 100.0 and sig["position_size"]["share_pct"] == 100.0
    assert sig["position_size"]["prev_exchange_leverage"] == 2.0 and sig["position_size"]["prev_total_margin_pct"] == 100.0
    assert sig["position_size"]["loss_at_stop_pct"] == pytest.approx(-95.0)          # the stop takes 0.95 of the share

    # under the share there is no stop: the most at risk is the isolated margin (the order itself at 1x), not the whole share
    monkeypatch.setattr(evo, "reading", lambda asset: {**reading, "position": -0.5, "previous_position": -0.5})
    sig = dict(base)
    p._apply_evo_module(sig, "GOLD")
    assert sig["stop_loss"] == 0.0 and sig["position_size"]["loss_at_stop_pct"] == pytest.approx(-50.0)
    assert sig["evo_strategy"]["today"]["code"] == "hold"

    monkeypatch.setattr(evo, "reading", lambda asset: {**reading, "bar_date": "2026-11-06"})    # older than the card's closed bar
    sig = dict(base)
    p._apply_evo_module(sig, "GOLD")
    assert sig["direction"] == "ABSTAIN" and sig["status"] == "NO_TRADE" and sig["position_size"] is None
    assert "older than the last closed bar" in sig["actionable_reason"]

    monkeypatch.setattr(evo, "reading", lambda asset: {**reading, "direction": "FLAT", "position": 0.0})
    sig = dict(base)
    p._apply_evo_module(sig, "GOLD")
    assert sig["direction"] == "ABSTAIN" and sig["status_badge"] == "FLAT (evolved strategy)" and sig["stop_loss"] == 0.0


def test_action_says_what_the_closed_bar_changed():
    a = lambda p, q: evo.action({"position": p, "previous_position": q})["code"]      # noqa: E731
    assert a(1.2, 0.0) == "open" and a(-1.0, 0.8) == "flip" and a(0.0, 1.0) == "close" and a(0.0, 0.0) == "flat"
    assert a(1.5, 1.2) == "resize" and a(1.22, 1.2) == "hold"
    assert evo.action({"position": -2.0, "previous_position": 1.0})["text"] == "Changed side: close the LONG, open SHORT 2.00x of the share"
    # with the card's sizing the title speaks in % of capital and names the leverage to set ("1.18x" read like a leverage)
    sz = evo.sizing(-1.18, 1.1, 12, 1000.0, -1.61)
    assert (evo.action({"position": -1.18, "previous_position": -1.61, "sizing": sz})["text"] ==
            "Hold SHORT, size -27%: 13.42% ($134.20) -> 9.83% ($98.30) of capital at 2x")
    assert evo.action(None)["code"] == "none" and evo.action({"position": 1.0, "problem": "old reading"})["code"] == "none"


def test_chart_is_a_png_and_never_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(evo, "DATA_DIR", tmp_path)
    dates = [f"2026-10-{d:02d}" for d in range(1, 21)]
    pd.DataFrame({"Date": [d + " 00:00:00+00:00" for d in dates], "Close": np.linspace(100, 120, 20)}).to_csv(tmp_path / "TEST_1d.csv", index=False)
    r = {"position": -1.0, "previous_position": 1.0, "bar_date": dates[-1],
         "history": {"dates": dates, "position": [0.0] * 5 + [1.0] * 10 + [-1.0] * 5}}
    png = evo.chart_png("TEST", r)
    assert png is not None and png[:8] == b"\x89PNG\r\n\x1a\n"
    assert evo.chart_png("TEST", {"history": {"dates": dates[:2], "position": [0.0, 0.0]}}) is None     # too short to draw
    assert evo.chart_png("MISSING", r) is None                                                          # no price file


# ------------------------------------------------------------------ closing a position when the strategy goes flat / turns (2026-11-13)

def _reading(dates, pos, sid="s1", **over):
    r = {"asset": "GOLD", "bar_date": dates[-1], "position": pos[-1], "previous_position": pos[-2] if len(pos) > 1 else 0.0,
         "direction": evo._direction(pos[-1]), "strategy_id": sid, "strategy_created": "2026-11-01",
         "history": {"dates": list(dates), "position": list(pos)}}
    r.update(over)
    return r


def test_strategy_id_changes_with_the_numbers_only():
    a = evo.strategy_id(_strategy())
    assert a == evo.strategy_id({**_strategy(), "stats": {"x": 1}, "created": "2027-01-01"})    # labels do not count
    assert a != evo.strategy_id(_strategy(w=[1.0, -0.9]))


def test_published_log_is_carried_over_and_strategy_since_tracks_a_retrain():
    r1 = evo.with_published(_reading(["d1", "d2"], [1.0, 1.0]), None)
    assert r1["published"]["dates"] == ["d2"] and r1["strategy_since"] == "d2"
    r2 = evo.with_published(_reading(["d2", "d3"], [1.0, 0.5]), r1)
    assert r2["published"] == {"dates": ["d2", "d3"], "position": [1.0, 0.5], "strategy_id": ["s1", "s1"]}
    assert r2["strategy_since"] == "d2"                                  # same file: since its first live bar
    r3 = evo.with_published(_reading(["d3", "d4"], [0.0, 0.7], sid="s2"), r2)
    assert r3["strategy_since"] == "d4" and r3["published"]["dates"] == ["d2", "d3", "d4"]   # retrained: since today


def test_exit_signal_flat_flip_published_wins_and_retrain_cutoff():
    dates = ["d1", "d2", "d3", "d4", "d5"]
    snap = {"strategy_id": "s1"}
    assert evo.exit_signal(_reading(dates, [1.0, 1.2, 0.8, 0.0, 0.0]), "LONG", "d1", snap) == \
        {"bar_date": "d4", "position": 0.0, "reason": "strategy_flat"}
    assert evo.exit_signal(_reading(dates, [-1.0, -1.0, 0.3, 0.0, 0.0]), "SHORT", "d1", snap)["reason"] == "strategy_flip"
    assert evo.exit_signal(_reading(dates, [1.0, 1.0, 1.0, 0.5, 0.2]), "LONG", "d1", snap) is None    # smaller is still held
    assert evo.exit_signal(_reading(dates, [0.0, 0.0, 1.0, 1.0, 1.0]), "LONG", "d3", snap) is None    # flat BEFORE entry ignored
    # the app published d3 = 0 (what the user was told) although the recomputed history says 1.0: the published reading wins
    r = _reading(dates, [1.0, 1.0, 1.0, 1.0, 1.0], published={"dates": ["d3"], "position": [0.0], "strategy_id": ["s0"]})
    assert evo.exit_signal(r, "LONG", "d1", snap)["bar_date"] == "d3"
    # retrained file (s2, live since d4): its recomputed d2 flat never happened for this trade; its live d5 flat counts
    r = _reading(dates, [1.0, 0.0, 1.0, 1.0, 0.0], sid="s2", strategy_since="d4")
    assert evo.exit_signal(r, "LONG", "d1", snap)["bar_date"] == "d5"
    assert evo.exit_signal(r, "LONG", "d1", {"strategy_id": "s2"})["bar_date"] == "d2"       # same file: the whole history
    assert evo.exit_signal(None, "LONG", "d1", snap) is None


def _journal_with_trade(tmp_path, monkeypatch, closes, direction="LONG", stop=0.0, entry_bar="2026-10-01"):
    from core.journal import TradeJournal
    days = pd.bdate_range(entry_bar, periods=len(closes)).strftime("%Y-%m-%d")
    df = pd.DataFrame({"_DateStr": days, "Open": closes, "High": [c * 1.01 for c in closes], "Low": [c * 0.99 for c in closes],
                       "Close": closes})
    monkeypatch.setattr(TradeJournal, "_load_prices", staticmethod(lambda aid: df))
    j = TradeJournal(db_path=tmp_path / "j.db", txt_path=tmp_path / "j.txt")
    j.log_signal({"id": "t1", "asset_id": "GOLD", "date": entry_bar, "direction": direction, "entry_price": closes[0],
                  "take_profit": 0.0, "stop_loss": stop, "exit_date": days[min(21, len(days) - 1)], "status": "ACTIVE_TRADE",
                  "trade_module": "evo", "evo_strategy": {"bar_date": entry_bar, "strategy_id": "s1"},
                  "position_size": {"margin_usd": 50.0, "leverage": 2.0, "notional_pct": 10.0}})
    return j, list(days)


def test_journal_closes_the_whole_trade_at_the_flat_bar_close(tmp_path, monkeypatch):
    closes = [100.0, 102.0, 104.0, 103.0, 101.0, 99.0]
    j, days = _journal_with_trade(tmp_path, monkeypatch, closes)
    monkeypatch.setattr(evo, "reading", lambda a: _reading(days, [1.0, 1.0, 1.5, 0.0, 0.0, 0.0]))
    res = j.reconcile_and_persist_trades(live_prices={})
    assert res["reconciled_count"] == 1
    t = j.get_records()[0]
    assert t["outcome"] == "WIN" and t["exit_date"] == days[3] and t["exit_price"] == 103.0     # that bar's close, not later
    assert t["exit_reason"] == "strategy_flat" and t["gross_pnl_pct"] == pytest.approx(3.0)
    assert t["dollar_pnl"] == pytest.approx(100.0 * t["pnl_pct"] / 100.0, abs=0.01)              # entry size: $50 x 2


def test_journal_flip_closes_and_a_short_runs_past_21_bars(tmp_path, monkeypatch):
    closes = list(np.linspace(100, 80, 30))
    j, days = _journal_with_trade(tmp_path, monkeypatch, closes, direction="SHORT")
    monkeypatch.setattr(evo, "reading", lambda a: _reading(days, [-1.0] * 30))
    j.reconcile_and_persist_trades(live_prices={})
    t = j.get_records()[0]
    assert t["outcome"] is None and "WIN" not in str(t["status"])                               # 30 bars, no horizon close
    ev = j._evaluate_live_signal(dict(t), live_prices={})
    assert ev["outcome"] == "ACTIVE" and ev["exit_date"] is None
    monkeypatch.setattr(evo, "reading", lambda a: _reading(days, [-1.0] * 25 + [0.4] * 5))
    j.reconcile_and_persist_trades(live_prices={})
    t = j.get_records()[0]
    assert t["exit_reason"] == "strategy_flip" and t["exit_date"] == days[25] and t["outcome"] == "WIN"


def test_journal_keeps_the_trade_open_without_a_reading(tmp_path, monkeypatch):
    j, days = _journal_with_trade(tmp_path, monkeypatch, [100.0] * 30)
    monkeypatch.setattr(evo, "reading", lambda a: None)
    assert j.reconcile_and_persist_trades(live_prices={})["reconciled_count"] == 0           # never closed on a guess


def test_journal_stop_before_the_flat_bar(tmp_path, monkeypatch):
    closes = [100.0, 98.0, 60.0, 61.0, 62.0]
    j, days = _journal_with_trade(tmp_path, monkeypatch, closes, stop=70.0)
    monkeypatch.setattr(evo, "reading", lambda a: _reading(days, [1.0, 1.0, 1.0, 0.0, 0.0]))
    j.reconcile_and_persist_trades(live_prices={})
    t = j.get_records()[0]
    assert t["exit_reason"] == "stop" and t["exit_date"] == days[2] and t["exit_price"] == 60.0 and t["outcome"] == "LOSS"


def test_chart_draws_a_title_with_dollar_amounts(tmp_path, monkeypatch):
    # 2026-11-24: "($188.65) -> 73.36% ($73.36)" in the title was read as a math formula and the chart was never sent
    monkeypatch.setattr(evo, "DATA_DIR", tmp_path)
    dates = [f"2026-10-{d:02d}" for d in range(1, 21)]
    pd.DataFrame({"Date": dates, "Close": np.linspace(100, 120, 20)}).to_csv(tmp_path / "TEST_1d.csv", index=False)
    r = {"position": 0.7336, "previous_position": 1.8865, "bar_date": dates[-1], "sizing": {"share_pct": 100.0, "capital": 100.0,
         "exchange_leverage": 2}, "history": {"dates": dates, "position": [0.0] * 5 + [1.8865] * 14 + [0.7336]}}
    assert "$" in evo.action(r)["text"]
    assert evo.chart_png("TEST", r) is not None


def test_size_changes_follow_the_held_size_not_the_bar_before():
    pos = [("d2", 1.02), ("d3", 1.04), ("d4", 1.06), ("d5", 0.5), ("d6", 0.0), ("d7", 2.0)]
    # three small steps add up: the third is 0.06 from the held 1.0 -> a resize; then a reduce; flat ends the walk
    assert evo.size_changes("LONG", 1.0, pos) == [("d4", 1.0, 1.06), ("d5", 1.06, 0.5)]
    assert evo.size_changes("SHORT", 1.0, [("d2", -1.5), ("d3", 0.2)]) == [("d2", 1.0, 1.5)]
    trade = {"direction": "LONG", "date": "d1", "evo_strategy": {"bar_date": "d1", "position": 2.5363, "strategy_id": "s1"}}
    r = _reading(["d1", "d2"], [1.8865, 0.7336])         # recomputed d1 differs from the 2.5363 the app published (GOLD 2026-11-23)
    assert evo.held_size(trade, r, before_bar="d2") == pytest.approx(2.5363)
    assert evo.held_size(trade, r) == pytest.approx(0.7336)
    r3 = _reading(["d1", "d2", "d3"], [1.8865, 1.4, 0.7336])      # d2 booked at 1.0 although the history now says 1.4
    assert evo.held_size({**trade, "evo_size_events": [{"bar_date": "d2", "from_x": 2.5363, "to_x": 1.0}]}, r3, "d3") == 1.0
    assert evo.held_size({**trade, "evo_strategy": {"bar_date": "d1", "adopted": True}}, r) is None


def _journal_sized_trade(tmp_path, monkeypatch, closes, position, direction="LONG"):
    j, days = _journal_with_trade(tmp_path, monkeypatch, closes, direction=direction)
    with j._get_connection() as conn:          # a strategy trade opened at `position` x of a $100 share
        conn.execute("UPDATE signals SET extra_json = json_set(extra_json, '$.evo_strategy.position', ?, "
                     "'$.position_size', json(?)) WHERE id = 't1';",
                     (position, json.dumps({"margin_usd": 100.0, "leverage": abs(position), "notional_pct": 100 * abs(position)})))
        conn.commit()
    monkeypatch.setattr("core.trade_costs.round_trip_pct", lambda *a, **k: 0.0)       # costs off: exact arithmetic
    return j, days


def test_journal_books_a_reduce_as_its_own_closed_row(tmp_path, monkeypatch):
    closes = [100.0, 110.0, 120.0, 90.0, 95.0]
    j, days = _journal_sized_trade(tmp_path, monkeypatch, closes, 2.0)
    monkeypatch.setattr(evo, "reading", lambda a: _reading(days, [2.0, 0.5, 0.5, 0.5, 0.5]))   # REDUCE 2.0 -> 0.5 at days[1]
    j.reconcile_and_persist_trades(live_prices={})
    rows = {r["id"]: r for r in j.get_records(limit=None)}
    part = rows[f"t1__reduce_{days[1]}"]
    # 75% of a $200 long closed at 110 from 100: +10% on $150 = +$15, counted as a WIN
    assert part["outcome"] == "WIN" and part["exit_reason"] == "strategy_reduce" and part["closed_fraction_pct"] == 75.0
    assert part["pnl_pct"] == pytest.approx(10.0) and part["dollar_pnl"] == pytest.approx(15.0) and part["exit_price"] == 110.0
    ev = j._evaluate_live_signal(dict(rows["t1"]), live_prices={})
    # what is left: $50 at 100, marked at the last close 95
    assert ev["outcome"] == "ACTIVE" and ev["held_notional_usd"] == pytest.approx(50.0) and ev["dollar_pnl"] == pytest.approx(-2.5)
    assert rows["t1"]["evo_size_events"] == [{"bar_date": days[1], "from_x": 2.0, "to_x": 0.5, "price": 110.0, "kind": "reduce"}]
    j.reconcile_and_persist_trades(live_prices={})
    assert sum(1 for r in j.get_records(limit=None) if r.get("partial_close")) == 1        # booked once
    # the booked reduce stays as booked even if the recomputed history later says otherwise; the flat bar closes the rest
    monkeypatch.setattr(evo, "reading", lambda a: _reading(days, [2.0, 2.0, 0.5, 0.0, 0.0]))
    j.reconcile_and_persist_trades(live_prices={})
    t = {r["id"]: r for r in j.get_records(limit=None)}["t1"]
    assert t["exit_reason"] == "strategy_flat" and t["exit_date"] == days[3]
    assert t["dollar_pnl"] == pytest.approx(-5.0)                     # $50 left, 100 -> 90


def test_journal_add_moves_the_average_entry_and_the_stop(tmp_path, monkeypatch):
    closes = [100.0, 200.0, 200.0, 210.0]
    j, days = _journal_sized_trade(tmp_path, monkeypatch, closes, 1.0)
    monkeypatch.setattr(evo, "reading", lambda a: _reading(days, [1.0, 2.0, 2.0, 2.0]))        # ADD 1.0 -> 2.0 at days[1] (200)
    j.reconcile_and_persist_trades(live_prices={})
    t = j.get_records()[0]
    ev = j._evaluate_live_signal(dict(t), live_prices={})
    # lots: 1 unit at 100 + 0.5 unit at 200 -> 1.5 units, $200 basis, average 133.33; marked at 210: +$115
    assert ev["avg_entry_price"] == pytest.approx(400 / 3, rel=1e-6) and ev["dollar_pnl"] == pytest.approx(115.0)
    # the stop at the size held: the move that loses 95% of the $100 share on 1.5 units
    assert ev["stop_loss_now"] == pytest.approx(400 / 3 - 95 / 1.5, rel=1e-6)
    assert not any(r.get("partial_close") for r in j.get_records(limit=None))                  # an add closes nothing


def test_hold_update_keeps_the_entry_size_and_stop(tmp_path, monkeypatch):
    j, days = _journal_with_trade(tmp_path, monkeypatch, [100.0] * 5, stop=55.0)
    j.update_open_evo_trade("t1", {"stop_loss": 81.0, "position_size": {"notional_pct": 30.0, "margin_usd": 75.0, "leverage": 4.0},
                                   "evo_strategy": {"bar_date": days[-1], "position": 4.0}})
    t = j.get_records()[0]
    assert t["stop_loss"] == 55.0 and t["position_size"]["margin_usd"] == 50.0 and t["evo_strategy"]["bar_date"] == "2026-10-01"
    assert t["evo_latest"] == {"bar_date": days[-1], "position": 4.0, "notional_pct": 30.0, "margin_pct": None, "leverage": 4.0,
                               "stop_price": 81.0}


def test_card_says_the_strategy_closed_the_trade():
    from core import pipeline as pl

    closed = {"id": "t1", "asset_id": "GOLD", "trade_module": "evo", "direction": "LONG", "date": "2026-11-02", "entry_price": 4000.0,
              "exit_price": 4100.0, "exit_date": "2026-11-09", "pnl_pct": 2.3, "dollar_pnl": 4.6, "outcome": "WIN",
              "exit_reason": "strategy_flat"}

    class J:
        def strategy_closes(self, asset, since):
            return [c for c in [closed] if c["asset_id"] == asset and c["exit_date"] >= since]

        def find_open_position(self, *a, **k):
            return None

    p = pl.OmniKNNPipeline.__new__(pl.OmniKNNPipeline)
    p.journal = J()
    card = "  ACTIONABLE ADVICE:   NO TRADE\n  Advice Reason:       flat\n"
    sig = {"card_text": card}
    p._evo_close_note(sig, "GOLD", {"bar_date": "2026-11-09", "published": {"dates": ["2026-11-06", "2026-11-09"]}}, "ABSTAIN")
    assert sig["closed_trade_id"] == "t1" and sig["status_badge"] == "CLOSED LONG (strategy flat)"
    assert "CLOSE YOUR WHOLE LONG" in sig["close_recommendation"] and "$4,100.00" in sig["close_recommendation"]
    assert "CLOSE ADVICE:" in sig["card_text"]
    # a day's run was skipped: the trade the strategy closed on the 9th is still reported on the next published bar
    sig = {"card_text": card}
    p._evo_close_note(sig, "GOLD", {"bar_date": "2026-11-11", "published": {"dates": ["2026-11-06", "2026-11-11"]}}, "ABSTAIN")
    assert sig.get("closed_trade_id") == "t1"
    sig = {"card_text": card}                                     # ... but not again once a later bar has been published
    p._evo_close_note(sig, "GOLD", {"bar_date": "2026-11-12", "published": {"dates": ["2026-11-11", "2026-11-12"]}}, "ABSTAIN")
    assert "closed_trade_id" not in sig and "close_recommendation" not in sig


def test_journal_reads_only_the_rows_it_needs(tmp_path, monkeypatch):
    j, days = _journal_with_trade(tmp_path, monkeypatch, [100.0, 101.0, 102.0, 103.0])
    for i in range(3):
        j.log_signal({"id": f"a{i}", "asset_id": "GOLD", "date": days[0], "direction": "ABSTAIN", "status": "NO_TRADE"})
    j.log_signal({"id": "c1", "asset_id": "GOLD", "date": days[0], "direction": "LONG", "entry_price": 1.0, "outcome": "WIN",
                  "pnl_pct": 1.0, "status": "CLOSED_WIN (+1.00%)", "exit_date": days[2], "trade_module": "evo",
                  "exit_reason": "strategy_flat"})
    assert [r["id"] for r in j.get_records(limit=None, where=j.OPEN_ROWS_SQL)] == ["t1"]
    assert [r["id"] for r in j.open_positions(reconcile=False)] == ["t1"]
    assert [r["id"] for r in j.strategy_closes("gold", days[1])] == ["c1"] and j.strategy_closes("GOLD", days[3]) == []
    assert len(j.get_records(limit=None)) == 5


def test_cluster_limit_is_a_knn_rule_only():
    from core.risk_limits import check_new_position
    open_ = [{"asset_id": "GOOGL", "direction": "SHORT", "trade_module": "evo", "date": "2026-11-12"},
             {"asset_id": "SP500", "direction": "SHORT", "trade_module": "evo", "date": "2026-11-12"}]
    assert check_new_position(open_, "BRK_B", "SHORT", 2, cluster_cap=False)["allowed"]            # the strategy opens
    assert check_new_position(open_, "NASDAQ", "SHORT", 2)["allowed"]                             # strategy trades use no KNN place
    knn = [dict(r, trade_module=None) for r in open_]
    assert check_new_position(knn, "NASDAQ", "SHORT", 2)["code"] == "cluster_cap"                 # the KNN keeps its rule
    v = check_new_position(open_, "GOOGL", "SHORT", 2, cluster_cap=False)
    assert v["code"] == "already_open"                                                            # one position per asset stays


def test_open_knn_trade_is_handed_to_the_strategy(tmp_path, monkeypatch):
    closes = [100.0, 101.0, 102.0, 99.0, 98.0]
    start = (pd.Timestamp.utcnow().normalize() - pd.offsets.BDay(6)).strftime("%Y-%m-%d")     # its 21 bars are not over yet
    j, days = _journal_with_trade(tmp_path, monkeypatch, closes, entry_bar=start)
    with j._get_connection() as conn:                                          # make it a KNN trade with a target and 21 bars
        conn.execute("UPDATE signals SET take_profit = 150.0, extra_json = json_remove(extra_json, '$.trade_module', '$.evo_strategy') "
                     "WHERE id = 't1';")
        conn.commit()
    monkeypatch.setattr(evo, "reading", lambda a: _reading(days, [1.0, 1.0, 0.0, 0.0, 0.0]))
    assert j.reconcile_and_persist_trades(live_prices={})["reconciled_count"] == 0     # KNN rules: target far, 21 bars not reached
    assert j.adopt_into_evo("GOLD", from_bar=days[2]) == ["t1"] and j.adopt_into_evo("GOLD") == []
    j.reconcile_and_persist_trades(live_prices={})
    t = j.get_records()[0]
    # flat since days[2], but bars up to days[2] were the KNN's: the strategy's first say is days[3], so it closes there
    assert t["trade_module"] == "evo" and t["exit_reason"] == "strategy_flat" and t["exit_date"] == days[3] and t["exit_price"] == 99.0


def test_a_reading_a_bar_behind_is_read_again(monkeypatch):
    from core import pipeline as pl
    p = pl.OmniKNNPipeline.__new__(pl.OmniKNNPipeline)
    p.settings = {}
    calls = []
    monkeypatch.setattr(p, "_refresh_evo_reading", lambda a, on: calls.append(a), raising=False)
    monkeypatch.setattr(evo, "is_enabled", lambda a, s=None: True)
    fresh = {"trade_module": "evo", "direction": "SHORT", "evo_strategy": {"problem": None}}
    monkeypatch.setattr(p, "_load_matlab_signal_built", lambda a, df=None, refresh=True: dict(fresh), raising=False)
    stale = {"trade_module": "evo", "direction": "ABSTAIN", "chart_history": {"x": 1},
             "evo_strategy": {"problem": "its reading is from 2026-11-10, older than the last closed bar 2026-11-11 (run the asset)"}}
    out = p._heal_stale_evo_reading("SP500", stale)
    assert calls == ["SP500"] and out["direction"] == "SHORT" and out["chart_history"] == {"x": 1}
    ok = {"trade_module": "evo", "direction": "LONG", "evo_strategy": {"problem": None}}
    assert p._heal_stale_evo_reading("SP500", ok) is ok and calls == ["SP500"]                    # nothing to heal: untouched
    knn = {"trade_module": None, "direction": "LONG"}
    assert p._heal_stale_evo_reading("NIKKEI", knn) is knn


def test_verdict_needs_both_held_out_sets():
    from core import evo_compare as ec
    g = lambda v, t: {"validation": {"growth": v}, "test": {"growth": t}}      # noqa: E731
    assert ec.verdict(g(30, 12), g(20, 7)) == "evo"
    assert ec.verdict(g(275, 9.7), g(27, 35)) == "mixed"                       # ETH on 2026-11-13
    assert ec.verdict(g(1, 1), g(5, 5)) == "knn"
    assert ec.verdict(None, g(1, 1)) == "knn"                                  # no strategy file
    assert ec.verdict(g(None, 3), g(1, 1)) == "mixed"
    cmp = {"assets": {"A": {"verdict": "evo"}, "B": {"verdict": "mixed"}, "C": {"verdict": "evo"}}}
    assert ec.recommended(cmp) == ["A", "C"]


def test_members_trade_their_average_position():
    f = pd.DataFrame({"a": [0.0, 2.0, -2.0, 5.0], "b": [0.0, 0.0, 0.0, -5.0]}, index=["d1", "d2", "d3", "d4"])
    one = _strategy()
    two = _strategy(w=[-1.0, 1.0])
    both = {**_strategy(), "members": [{k: one[k] for k in ("w", "bias", "dead_band", "gain", "smoothing")},
                                       {k: two[k] for k in ("w", "bias", "dead_band", "gain", "smoothing")}]}
    for k in ("w", "bias", "dead_band", "gain", "smoothing"):
        both.pop(k)
    avg = (evo.positions(one, f)["position"] + evo.positions(two, f)["position"]) / 2
    assert list(evo.positions(both, f)["position"]) == pytest.approx(list(avg))
    assert evo.strategy_id(both) != evo.strategy_id(one)
    assert evo.strategy_id(one) == evo.strategy_id({**one, "stats": {"x": 1}})


def test_extra_inputs_are_deterministic_and_never_look_ahead(tmp_path):
    from core import evo_extra_inputs as ex
    days = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    a = ex._astro_features(ex._ephemeris(days))
    b = ex._astro_features(ex._ephemeris(days))
    assert a.shape[1] == 71 and float((a - b).abs().max().max()) == 0.0               # the same numbers every time
    assert set(a["ast_mercury_retro"].unique()) == {0.0, 1.0} and a["ast_cei"].max() > 0
    # other markets: a bar dated on the row's own day is never used
    d = pd.bdate_range("2023-01-02", periods=300)
    for ref in ex.XM_REFS:
        pd.DataFrame({"Date": d.strftime("%Y-%m-%d"), "Close": np.exp(np.linspace(0, 1, 300))}).to_csv(tmp_path / f"{ref}_1d.csv", index=False)
    rows = [d[250].strftime("%Y-%m-%d"), d[251].strftime("%Y-%m-%d")]
    x = ex.cross_frame(rows, tmp_path)
    px = pd.Series(np.exp(np.linspace(0, 1, 300)), index=d)
    assert x.loc[rows[0], "xm_sp500_r5"] == pytest.approx(np.log(px.iloc[249] / px.iloc[244]))   # from the bar BEFORE the row's date
    c = ex.calendar_frame(["2026-12-31", "2026-07-03"])
    assert c.loc["2026-12-31", "cal_turn_of_month"] == 1.0 and c.loc["2026-07-03", "cal_to_holiday"] < 0.2


def test_retrain_leaves_out_the_groups_an_asset_does_not_use(tmp_path, monkeypatch):
    from scripts.research.evo import train_assets as ta
    f = tmp_path / "input_groups.json"
    f.write_text(json.dumps({"default": [], "assets": {"GOLD": {"groups": ["ast", "xm"]}}}), encoding="utf-8")
    monkeypatch.setattr(ta, "GROUPS_FILE", f)
    assert ta.drop_prefixes("GOLD") == ["knn_", "cal_"]
    assert ta.drop_prefixes("BTC") == ["knn_", "ast_", "cal_", "xm_"]                 # not tested yet: the base inputs


def test_closure_alert_names_the_strategy_exit():
    from unittest.mock import MagicMock, patch
    from core.notifier import SignalNotifier

    n = SignalNotifier()
    with patch("requests.post") as post:
        post.return_value = MagicMock(status_code=204)
        n.send_trade_closure_alert({"asset_id": "GOLD", "direction": "LONG", "outcome": "WIN", "entry_price": 4000.0, "exit_price": 4100.0,
                                    "pnl_pct": 2.3, "dollar_pnl": 4.6, "exit_date": "2026-11-09", "exit_reason": "strategy_flat",
                                    "trade_module": "evo"}, webhook_url_override="https://discord.com/api/webhooks/dummy/1")
        title = post.call_args.kwargs["json"]["embeds"][0]["title"]
    assert "STRATEGY WENT FLAT" in title and "CLOSE THE WHOLE LONG" in title and "21-BAR" not in title


# ------------------------------------------------------------------ the order as placed on the exchange (2026-11-16)

def test_sizing_gives_the_order_leverage_and_margin_to_add():
    big = evo.sizing(-1.18, 1.1, 12, 1000.0, -1.61)                 # EUR_USD 2026-11-16: 12 assets, 8.33% each
    assert big["order_pct"] == pytest.approx(100 / 12 * 1.18) and big["exchange_leverage"] == 2.0
    assert big["order_margin_pct"] == pytest.approx(big["order_pct"] / 2)
    assert big["order_margin_pct"] + big["add_margin_pct"] == pytest.approx(100 / 12)     # the whole share backs it
    assert big["prev_order_pct"] == pytest.approx(100 / 12 * 1.61)
    small = evo.sizing(-0.25, 590.0, 12, 1000.0, -0.18)              # under 1x: set 2x, add margin up to the order's value
    assert small["exchange_leverage"] == 2.0 and small["add_margin_pct"] == pytest.approx(small["order_pct"] / 2)
    assert small["total_margin_pct"] == pytest.approx(small["order_pct"])
    assert small["prev_exchange_leverage"] == 2.0 and small["prev_total_margin_pct"] == pytest.approx(small["prev_order_pct"])
    assert evo.sizing(1.0, 100.0, 4, 1000.0, -1.0)["prev_order_pct"] == 0.0               # other side the bar before
    assert evo.sizing(-1.5, 100.0, 4, 1000.0)["margin_usd"] * 1.5 == pytest.approx(375.0)  # journal notional unchanged


def test_order_change_says_what_to_trade_today():
    def ch(p, q):
        r = {"position": p, "previous_position": q}
        return evo.order_change(r, evo.sizing(p, 100.0, 4, 1000.0, q))
    # a resize says how far to scale the OPEN order, in % of itself, with the dollars on $1,000 (user 2026-11-17)
    assert ch(-1.18, -1.61)["code"] == "resize" and ch(-1.18, -1.61)["text"] == (
        "REDUCE your open SHORT by 27% (close 27% of it): from 40.25% ($402.50) to 29.50% ($295.00) of capital = $107.50 (10.75%) less")
    assert ch(1.5, 1.0)["text"] == ("ADD 50% to your open LONG (x1.50): from 25.00% ($250.00) to 37.50% ($375.00) of capital "
                                    "= $125.00 (12.50%) more")
    assert ch(1.5, 1.0)["scale_pct"] == pytest.approx(50.0) and ch(1.0, 0.0)["scale_pct"] is None
    assert ch(1.0, 0.0)["text"] == "new position: OPEN a LONG of 25.00% ($250.00) of capital at 2x"
    assert ch(-1.0, 1.0)["text"] == "the strategy changed side: CLOSE your whole LONG, then OPEN a SHORT of 25.00% ($250.00) of capital at 2x"
    assert ch(1.21, 1.2)["code"] == "hold" and ch(1.21, 1.2)["text"].startswith("nothing: keep your LONG")


def test_card_says_how_far_to_scale_the_open_order_in_dollars():
    # EUR_USD 2026-11-17 (user: "ADD 7.88% of capital" did not say how much to scale the open order; capital is $1,000)
    r = {"direction": "SHORT", "position": -2.128, "previous_position": -1.182, "score": -0.17, "bar_date": "2026-11-16",
         "since": "2026-11-06", "bars_in_side": 7, "stats": None}
    sz = evo.sizing(-2.128, 1.1006, 12, 1000.0, -1.182)
    assert sz["scale_pct"] == pytest.approx(100 * (2.128 / 1.182 - 1)) and sz["prev_exchange_leverage"] == 2.0
    txt = evo.card_text("EUR_USD", "2026-11-17", 1.1006, r, sz, None, "")
    # the dollars are the % as shown x $1,000 (17.73% = $177.30), so before / after / difference add up on the card
    assert ("Today:             ADD 80% to your open SHORT (x1.80): from 9.85% ($98.50) to 17.73% ($177.30) of capital "
            "= $78.80 (7.88%) more") in txt
    assert "Order size:        SHORT 17.73% of capital = $177.30" in txt
    assert "Leverage to set:   3x, isolated margin (the bar before: 2x)" in txt
    assert "8.33% ($83.30) in the position in total, unchanged" in txt and "until it holds $83.30" in txt
    assert "capital $1,000.00; 12 asset(s) on the strategy, 8.33% = $83.30 of capital each" in txt
    assert txt.index("- Today:") < txt.index("- Order size:")              # what to do first, then the numbers it ends at
    # a new position: the margin a fresh order takes and what to add, in dollars too
    new = evo.card_text("EUR_USD", "2026-11-17", 1.1006, {**r, "previous_position": 0.0}, evo.sizing(-2.128, 1.1006, 12, 1000.0, 0.0), None, "")
    assert "the 3x order takes 5.91% ($59.10); ADD 2.42% ($24.20) to the position's margin" in new
    assert evo.usd(-8.3) == "-$8.30" and evo.usd(-8.3, 1000) == "-$83.00" and evo.usd(17.733, 1000) == "$177.30" and evo.scale_txt(1.05) == "+5.0%"


KNN_SIZED = """========================================================================
  TRADE SIGNAL CARD — 2026-11-13
========================================================================
  ACTIONABLE ADVICE:   LONG ▲

  Entry Price:     $592.940  (current close)
  Take-Profit:     $675.847  (+14.0% asset, +55.9% leveraged)  [P95 of the 6 slower KNNs at bar 21]
  Stop-Loss:       $560.280  (-5.5% asset, -22.0% leveraged)
  Risk:Reward:     1 : 2.54

  FUNDING DISCOUNT ANALYSIS (21-Day Horizon at 0.0200% daily):
  Accumulated Funding:  -0.42% asset (-1.68% leveraged at 4x)
  Net Stop-Loss PnL:    -23.7% leveraged (Funding Discounted)

  POSITION SIZE (% of your capital; Settings: 30% per trade, 10% for crypto):
  - Margin:            45.0% of capital  (notional 180.0% at 4x)
  KELLY REFERENCE (margin as % of capital | p_win = 61.3% [held-out years long], edge unproven: probe size):
  - Quarter Kelly 3.2% | Half Kelly 3.2% | Full Kelly 3.2%

  Liquidation:     $446.940  (-24.6% from entry, at 4x leverage with 0.5% MMR)

  Expected Move:   +2.7% asset (+10.9% on a LONG at 4x) over 21 days (fan mean [average of 7 KNNs])
  Forecast Range:  $562.407 (P5) -> $671.140 (P95) [average of 7 KNNs]

========================================================================
  LEVERAGE RISK ANALYSIS (Range: 2x - 7x)
========================================================================
  Multiplier  Leveraged TP  Leveraged SL  Liquidation Price  Liq Dist  SL Cushion  Risk Assessment
     4x                +55.9%        -22.0%              $446.940      -24.6%      +19.1%  SAFE (Active)
========================================================================
  LEVERAGE & RISK MANAGEMENT ADVISORY:
     Recommended Leverage:  2x - 5x  (Maintains safe liquidation buffer & capital protection)
========================================================================

========================================================================
  TIMESFM & VOLATILITY VALIDATION (70/30 Hybrid)
========================================================================
  Weekly KNN:              +5.5% mean
  STATUS:          STRONG TRADE
"""


def test_strategy_card_drops_the_knns_own_sizing_and_leverage():
    out = evo.knn_ranges_only(KNN_SIZED)
    for gone in ("POSITION SIZE", "KELLY", "45.0% of capital", "FUNDING", "Liquidation", "LEVERAGE RISK", "Recommended Leverage",
                 "at 4x", "leveraged"):
        assert gone not in out, gone
    for kept in ("KNN take-profit: $675.847  (+14.0% asset)  [P95", "KNN stop-loss:   $560.280  (-5.5% asset)",
                 "KNN risk:reward: 1 : 2.54", "Expected Move:   +2.7% asset over 21 days", "Forecast Range:", "TIMESFM",
                 "Weekly KNN:", "STATUS:          STRONG TRADE"):
        assert kept in out, kept
    assert out.count("=" * 72) == 4          # card head (2) + TimesFM head (2): the leverage section's 4 bars are gone
    r = {"direction": "SHORT", "position": -0.25, "previous_position": -0.18, "score": -0.7, "bar_date": "2026-11-13",
         "since": "2026-11-10", "bars_in_side": 4, "max_leverage": 5.3, "stats": None}
    txt = evo.card_text("BRK_B", "2026-11-13", 592.94, r, evo.sizing(-0.25, 592.94, 12, 1000.0, -0.18), None, KNN_SIZED)
    assert "Order size:        SHORT 2.08% of capital" in txt and "Leverage to set:   2x" in txt
    assert "2.08% ($20.80) in the position in total" in txt and "the order's whole value, as tested at 1x" in txt
    assert txt.count("ACTIONABLE ADVICE:") == 1 and "45.0% of capital" not in txt and "Recommended Leverage" not in txt
