"""A run downloads the other markets its strategy reads (its xm_ inputs) before the reading (2026-12-13 recheck before trading real
money: with the reference files left from Dec 4-7, NVDA read 1.17x instead of 1.45x and BTC 1.21x instead of 1.45x)."""

import pandas as pd
import pytest

from core import pipeline as pl


class _Data:
    def __init__(self):
        self.calls = []

    def get_asset_data(self, aid, force_refresh=False, **k):
        self.calls.append((aid, force_refresh))
        return pd.DataFrame({"Close": 1.0}, index=pd.date_range("2025-01-01", "2026-12-11", freq="B", tz="UTC")), {"id": aid}


def _pipeline(data):
    p = pl.TradingPipeline.__new__(pl.TradingPipeline)
    p.data_engine = data
    p._reference_refreshed = {}
    return p


def test_a_run_downloads_the_markets_its_strategy_reads(monkeypatch):
    names = ["EMA_Dist_5", "xm_sp500_r5", "xm_eur_usd_trend", "xm_btc_r21", "fibu_side"]
    monkeypatch.setattr(pl.evo_strategy, "load_strategy", lambda a: {"feature_names": names})
    monkeypatch.setattr(pl, "data_is_current", lambda df, a: (True, "ok"))
    d = _Data()
    _pipeline(d)._refresh_reference_markets("NVDA", True)
    assert d.calls == [("SP500", True), ("EUR_USD", True), ("BTC", True)]
    d = _Data()
    _pipeline(d)._refresh_reference_markets("BTC", True)        # its own prices are the run's own download
    assert d.calls == [("SP500", True), ("EUR_USD", True)]


def test_a_reference_that_is_not_current_stops_the_run(monkeypatch):
    monkeypatch.setattr(pl.evo_strategy, "load_strategy", lambda a: {"feature_names": ["xm_us10y_r5", "xm_gold_r5"]})
    monkeypatch.setattr(pl, "data_is_current", lambda df, a: (False, "last bar 9 days old") if a == "US10Y" else (True, "ok"))
    with pytest.raises(RuntimeError, match="US10Y"):
        _pipeline(_Data())._refresh_reference_markets("AMD", True)


def test_a_strategy_without_other_markets_downloads_nothing(monkeypatch):
    monkeypatch.setattr(pl.evo_strategy, "load_strategy", lambda a: {"feature_names": ["EMA_Dist_5", "ast_moon_phase_sin"]})
    d = _Data()
    _pipeline(d)._refresh_reference_markets("ETH", True)
    assert d.calls == []
