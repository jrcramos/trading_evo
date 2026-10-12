"""Trend-aligned sizing (2026-10-12): margin x1.5 with the 200-day trend, x0.5 against it; the card and the journal follow."""

import numpy as np
import pandas as pd

from core import pipeline as pl
from core import trend_sizing as ts


def _csv(tmp_path, closes, name="TEST_1d.csv", end="2026-10-10"):
    dates = pd.date_range(end=end, periods=len(closes), freq="D")
    pd.DataFrame({"Date": dates.strftime("%Y-%m-%d 00:00:00+00:00"), "Close": closes}).to_csv(tmp_path / name, index=False)


def _pipe(**settings):
    p = pl.OmniKNNPipeline.__new__(pl.OmniKNNPipeline)
    p.settings = {"capital": 1000.0, "margin_pct_per_trade": 30.0, "crypto_margin_pct_per_trade": 10.0,
                  "trend_sizing_enabled": True, "trend_size_up": 1.5, "trend_size_down": 0.5, **settings}
    return p


def test_multiplier_rule():
    assert ts.multiplier("LONG", +1) == 1.5 and ts.multiplier("LONG", -1) == 0.5
    assert ts.multiplier("SHORT", -1) == 1.5 and ts.multiplier("SHORT", +1) == 0.5
    assert ts.multiplier("LONG", 0) == 1.0 and ts.multiplier("ABSTAIN", 1) == 1.0
    assert ts.multiplier("LONG", 1, up=1.25, down=0.75) == 1.25


def test_trend_side_uses_only_closed_bars_and_needs_200(tmp_path):
    _csv(tmp_path, np.linspace(100, 200, 300))                      # rising: above its average
    t = ts.trend_side("TEST", tmp_path, today="2026-10-11")
    assert t["side"] == 1 and t["dist_pct"] > 0 and t["date"] == "2026-10-10"
    falling = ts.trend_side("TEST", tmp_path, today="2026-10-11")
    _csv(tmp_path, np.linspace(200, 100, 300))
    assert ts.trend_side("TEST", tmp_path, today="2026-10-11")["side"] == -1
    # today's bar is still forming: a crash on it must not flip the side
    c = list(np.linspace(100, 200, 299)) + [1.0]
    _csv(tmp_path, c, end="2026-10-11")
    assert ts.trend_side("TEST", tmp_path, today="2026-10-11")["side"] == 1
    _csv(tmp_path, np.linspace(100, 200, 150))
    assert ts.trend_side("TEST", tmp_path, today="2026-10-11")["side"] == 0


def test_position_size_fallback_applies_the_multiplier(monkeypatch):
    p = _pipe()
    monkeypatch.setattr(ts, "trend_side", lambda a, *x, **k: {"side": 1, "dist_pct": 8.0})
    long_ = p._position_size("SP500", {}, "LONG", 4, tp_pct=3.0, sl_pct=2.0)
    assert long_["margin_pct"] == 45.0 and long_["base_margin_pct"] == 30.0 and long_["trend_mult"] == 1.5
    assert long_["margin_usd"] == 450.0 and long_["notional_pct"] == 180.0 and "WITH the trend" in long_["trend_label"]
    short = p._position_size("SP500", {}, "SHORT", 4, tp_pct=3.0, sl_pct=2.0)
    assert short["margin_pct"] == 15.0 and short["trend_mult"] == 0.5 and "AGAINST the trend" in short["trend_label"]
    btc = p._position_size("BTC", {}, "LONG", 4, tp_pct=3.0, sl_pct=2.0)
    assert btc["margin_pct"] == 15.0 and btc["base_margin_pct"] == 10.0


def test_matlab_numbers_are_not_multiplied_twice(monkeypatch):
    p = _pipe()
    monkeypatch.setattr(ts, "trend_side", lambda a, *x, **k: (_ for _ in ()).throw(AssertionError("must not be called")))
    s = {"position_margin_pct": 45.0, "position_margin_base_pct": 30.0, "position_trend_mult": 1.5, "position_trend_side": 1,
         "position_trend_label": "LONG above its 200-day average (+8.0%): WITH the trend, margin x1.5",
         "position_loss_at_sl_pct": -3.6, "position_gain_at_tp_pct": 5.4}
    got = p._position_size("SP500", s, "LONG", 4, tp_pct=3.0, sl_pct=2.0)
    assert got["margin_pct"] == 45.0 and got["loss_at_stop_pct"] == -3.6 and got["gain_at_tp_pct"] == 5.4 and got["base_margin_pct"] == 30.0


def test_switch_off_keeps_the_base_size(monkeypatch):
    p = _pipe(trend_sizing_enabled=False)
    monkeypatch.setattr(ts, "trend_side", lambda a, *x, **k: (_ for _ in ()).throw(AssertionError("must not be called")))
    got = p._position_size("SP500", {}, "LONG", 4, tp_pct=3.0, sl_pct=2.0)
    assert got["margin_pct"] == 30.0 and got["trend_mult"] == 1.0 and got["trend_label"] == ""
