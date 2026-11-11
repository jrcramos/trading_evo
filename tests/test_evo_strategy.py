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
    assert sz["leverage"] == 2.0 and sz["margin_pct"] == pytest.approx(18.75) and sz["margin_usd"] == pytest.approx(187.5)
    assert sz["stop_price"] == pytest.approx(100 * (1 + 0.95 / 1.5))         # a short's stop lies above the entry
    small = evo.sizing(0.4, 100.0, 1, 1000.0)
    assert small["stop_price"] is None and small["leverage"] == 1.0          # a move of 237% cannot happen to a long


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
    assert "Take-Profit:     none" in txt and "60.0% of capital" in txt       # 1.2x of a 50% share
    stale = evo.card_text("GOLD", "2026-11-10", 4000.0, None, None, "no reading yet (run the asset)", knn)
    assert "ACTIONABLE ADVICE:   NO TRADE" in stale and "no reading yet" in stale


def test_pipeline_module_sets_direction_or_refuses_a_stale_reading(tmp_path, monkeypatch):
    from core import pipeline as pl

    class J:
        def find_open_position(self, *a, **k):
            return None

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
    assert evo.action({"position": -2.0, "previous_position": 1.0})["text"] == "Changed side: close the LONG, open SHORT 2.00x"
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
