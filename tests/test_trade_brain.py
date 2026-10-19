"""The Trade Brain: a long-only, volatility-budgeted portfolio. Its guarantees are mechanical, so they are tested mechanically."""
import numpy as np
import pandas as pd
import pytest

from core import trade_brain as tb
from core.trade_brain import BrainConfig, TradeBrain


def _closes(n=700, vols=(0.01, 0.02, 0.03), seed=1, start="2022-01-03"):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n)
    return pd.DataFrame({f"A{i}": 100 * np.exp(np.cumsum(rng.normal(0.0003, v, n))) for i, v in enumerate(vols)}, index=idx)


CLASSES = {"A0": "stock", "A1": "stock", "A2": "crypto"}


def test_weights_use_only_data_up_to_their_own_close():
    close = _closes()
    brain = TradeBrain(CLASSES, BrainConfig())
    full = brain.target_weights(close)
    for t in (150, 300, 450, 699):
        cut = brain.target_weights(close.iloc[: t + 1]).iloc[-1]
        assert np.allclose(cut.values, full.iloc[t].values, atol=1e-12), t


def test_inverse_volatility_weights_and_no_leverage():
    close = _closes(vols=(0.01, 0.02), seed=3)
    # a huge target would call for leverage: the book is capped at 100% invested
    big = TradeBrain({"A0": "stock", "A1": "stock"}, BrainConfig(target_vol=5.0)).target_weights(close).iloc[-1]
    assert big.sum() == pytest.approx(1.0, abs=1e-9) and (big >= 0).all()
    assert big["A0"] / big["A1"] == pytest.approx(2.0, rel=0.25)         # the calmer asset gets about twice the weight
    # a small target de-risks: gross ~ target / realised volatility of the unscaled book, well below 100%
    small = TradeBrain({"A0": "stock", "A1": "stock"}, BrainConfig(target_vol=0.02)).target_weights(close).iloc[-1]
    assert 0.0 < small.sum() < 0.5
    # never short, never more than 100%, on any day
    allw = TradeBrain(CLASSES, BrainConfig()).target_weights(_closes())
    assert (allw >= -1e-12).all().all() and (allw.sum(axis=1) <= 1.0 + 1e-9).all()


def test_fx_and_futures_are_not_held_unless_asked():
    close = _closes(vols=(0.01, 0.01, 0.01, 0.01))
    classes = {"A0": "stock", "A1": "fx", "A2": "future", "A3": "crypto"}
    w = TradeBrain(classes).target_weights(close).iloc[-1]
    assert w["A1"] == 0.0 and w["A2"] == 0.0 and w["A0"] > 0 and w["A3"] > 0
    w2 = TradeBrain(classes, BrainConfig(include=("A2",))).target_weights(close).iloc[-1]
    assert w2["A2"] > 0 and w2["A1"] == 0.0                              # an override holds the futures series, FX stays out
    w3 = TradeBrain(classes, BrainConfig(exclude=("A3",))).target_weights(close).iloc[-1]
    assert w3["A3"] == 0.0


def test_a_series_with_no_history_yet_gets_no_weight():
    close = _closes()
    close.iloc[:400, 2] = np.nan                                         # the third asset only starts at bar 400
    w = TradeBrain(CLASSES).target_weights(close)
    assert (w["A2"].iloc[:430] == 0.0).all() and w["A2"].iloc[-1] > 0


def test_weights_are_held_for_the_whole_week():
    close = _closes()
    brain = TradeBrain(CLASSES, BrainConfig(no_trade_buffer=0.0))        # the raw rule; the band is tested below
    tw = brain.target_weights(close)
    wk = brain.weekly(tw)
    for _, g in wk.iloc[200:].groupby(wk.index[200:].to_period("W-FRI")):
        assert g.iloc[:-1].diff().abs().iloc[1:].sum().sum() < 1e-12      # last week's weights, held until the week's last bar
        assert np.allclose(g.iloc[-1].values, tw.loc[g.index[-1]].values)  # on which the new weights (decided at that close) take over


def test_costs_are_charged_on_turnover_only():
    idx = pd.bdate_range("2023-01-02", periods=300)
    flat = pd.DataFrame({"A0": 100.0, "A1": 100.0}, index=idx)           # nothing moves: returns are exactly minus the costs
    brain = TradeBrain({"A0": "stock", "A1": "crypto"}, BrainConfig(target_vol=100.0))
    r, held = brain.backtest(flat.assign(A0=100.0 + np.arange(300) * 0.0))
    # no volatility -> weights are undefined (no position), so no turnover and no cost
    assert r.abs().sum() == 0.0
    rng = np.random.default_rng(0)
    close = pd.DataFrame({"A0": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 300))), "A1": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 300)))}, index=idx)
    r2, held2 = TradeBrain({"A0": "stock", "A1": "crypto"}).backtest(close)
    gross = (held2 * close.pct_change().fillna(0)).sum(axis=1)
    cost = (held2.diff().abs() * pd.Series({"A0": 5e-4, "A1": 15e-4})).sum(axis=1)
    assert np.allclose((gross - cost).values, r2.values)
    assert (r2 - gross).sum() < 0                                          # costs only ever reduce the result


def test_a_trade_is_decided_at_the_close_and_earns_from_two_bars_later():
    close = _closes(n=400, vols=(0.01,), seed=9)
    brain = TradeBrain({"A0": "stock"}, BrainConfig(target_vol=5.0))
    w = brain.weekly(brain.target_weights(close))
    r, held = brain.backtest(close)
    assert np.allclose(held.values[2:], w.values[:-2])                    # held on day t = decided on day t-2 (traded at t-1's close)


def test_performance_annualises_by_the_calendar_not_by_252():
    # Ken French's daily data trade six days a week before 1953 (about 313 bars a year here). Dividing the bar count by 252 overstated the
    # years and understated the CAGR (the market's 1927-2026 CAGR came out 9.8% instead of 10.2%).
    idx = pd.date_range("1930-01-01", "1934-12-31", freq="D")
    idx = idx[idx.dayofweek != 6]                                               # Monday-Saturday
    n = len(idx)
    years = (idx[-1] - idx[0]).days / 365.25
    growth = 1.10 ** (years / n)                                                # compounds to exactly +10% a year
    r = pd.Series(growth - 1 + 0.001 * np.where(np.arange(n) % 2 == 0, 1, -1), index=idx)
    p = tb.performance(r)
    assert p["cagr"] == pytest.approx(0.10, abs=0.003)
    assert p["volatility"] == pytest.approx(r.std() * np.sqrt(n / years), rel=1e-6)    # about 313 bars a year, not 252
    # the old arithmetic would have said (1.1 ** (years / (n / 252))) - 1, about 8% instead of 10%
    assert p["cagr"] > 0.095


def test_performance_sharpe_is_excess_of_cash_only_when_a_risk_free_series_is_given():
    idx = pd.bdate_range("2020-01-01", periods=600)
    r = pd.Series(0.0004 + 0.01 * np.sin(np.arange(600)), index=idx)
    rf = pd.Series(0.0002, index=idx)
    plain, excess = tb.performance(r), tb.performance(r, rf=rf)
    assert excess["sharpe"] < plain["sharpe"]
    assert excess["cagr"] == plain["cagr"] and excess["max_drawdown"] == plain["max_drawdown"]     # only the Sharpe ratio changes
    assert plain["sharpe"] == pytest.approx(r.mean() / r.std() * np.sqrt(len(r) / ((idx[-1] - idx[0]).days / 365.25)), rel=1e-9)


def test_rebalance_info_knows_weekends_and_holidays():
    assert tb.rebalance_info(pd.Timestamp("2026-09-25")) == {"is_rebalance_day": True, "next_rebalance": "2026-09-25"}     # a Friday
    assert tb.rebalance_info(pd.Timestamp("2026-09-23")) == {"is_rebalance_day": False, "next_rebalance": "2026-09-25"}    # a Wednesday
    assert tb.rebalance_info(pd.Timestamp("2026-04-02"))["is_rebalance_day"] is True                                         # Good Friday 2026-04-03: Thursday is the last trading day


def test_a_bar_dated_today_is_left_out(monkeypatch):
    import core.timesfm_backtest as tfb

    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    idx = pd.date_range(end=today, periods=50, freq="D")
    monkeypatch.setattr(tfb, "load_closes", lambda aid, d=None: pd.Series(np.linspace(100, 110, 50), index=idx))
    close = tb.load_app_closes([{"id": "SP500"}, {"id": "BTC"}])
    assert close.index[-1] == today - pd.Timedelta(days=1)
    close2 = tb.load_app_closes([{"id": "SP500"}], drop_forming_bar=False)
    assert close2.index[-1] == today


def test_classification_follows_the_symbol_before_the_category():
    assert tb.classify({"category": "Commodity", "symbol": "GC=F"}) == "future"
    assert tb.classify({"category": "Commodity", "symbol": "GLD"}) == "commodity"
    assert tb.classify({"category": "Forex", "symbol": "JPY=X"}) == "fx"
    assert tb.classify({"category": "Crypto", "symbol": "BTC-USD"}) == "crypto"
    assert tb.classify({"category": "Equity", "symbol": "NVDA"}) == "stock"
    assert tb.classify({"category": "Index", "symbol": "^GSPC"}) == "index"


def test_report_shape_holdings_and_exclusions():
    close = _closes(n=900, vols=(0.008, 0.015, 0.02, 0.01), seed=5)
    close.columns = ["SP500", "NVDA", "BTC", "GOLD"]
    assets = [{"id": "SP500", "name": "S&P 500", "category": "Index", "symbol": "^GSPC"}, {"id": "NVDA", "name": "NVIDIA", "category": "Equity", "symbol": "NVDA"},
              {"id": "BTC", "name": "Bitcoin", "category": "Crypto", "symbol": "BTC-USD"}, {"id": "GOLD", "name": "Gold", "category": "Commodity", "symbol": "GC=F"},
              {"id": "JPY_USD", "name": "Yen", "category": "Forex", "symbol": "JPY=X"}]
    r = tb.build_report(capital=2000.0, cfg=BrainConfig(), since="2022-06-01", assets=assets, close=close, now=pd.Timestamp("2030-01-01"))
    assert r["success"] and r["capital"] == 2000.0
    held = {p["asset_id"]: p for p in r["positions"]}
    assert set(held) == {"SP500", "NVDA", "BTC"}
    assert {e["asset_id"] for e in r["excluded"]} == {"GOLD", "JPY_USD"}
    assert sum(p["weight"] for p in r["positions"]) == pytest.approx(r["invested_pct"] / 100, abs=0.002)
    assert r["invested_pct"] + r["cash_pct"] == pytest.approx(100.0, abs=0.2)
    assert all(p["dollars"] == pytest.approx(p["weight"] * 2000.0, abs=0.2) for p in r["positions"])
    assert [p["weight"] for p in r["positions"]] == sorted((p["weight"] for p in r["positions"]), reverse=True)
    n = len(r["chart"]["dates"])
    assert n > 50 and all(len(v) == n for v in r["chart"]["equity"].values()) and len(r["chart"]["exposure"]) == n
    assert r["series_names"][0] == "Trade Brain" and len(r["stats"]) == 4
    assert r["forward_days"] == 0                                           # nothing has happened since go-live in this synthetic data
    r2 = tb.build_report(capital=2000.0, cfg=BrainConfig(include=("GOLD",)), since="2022-06-01", assets=assets, close=close, now=pd.Timestamp("2030-01-01"))
    assert "GOLD" in {p["asset_id"] for p in r2["positions"]}


def test_the_api_validates_its_parameters_and_passes_them_on(monkeypatch):
    from fastapi.testclient import TestClient

    import api.routers.portfolio as pr
    from api.app import app

    seen = {}

    def fake(capital, cfg, since):
        seen.update(capital=capital, cfg=cfg, since=since)
        return {"success": True, "positions": []}

    monkeypatch.setattr(pr, "cached_report", fake)
    client = TestClient(app)
    ok = client.get("/api/portfolio/trade-brain?capital=5000&target_vol=0.08&trend_filter=true&include=gold,btc&exclude=nvda")
    assert ok.status_code == 200 and ok.json()["success"]
    assert seen["capital"] == 5000.0 and seen["cfg"].target_vol == 0.08 and seen["cfg"].trend_filter is True
    assert seen["cfg"].include == ("BTC", "GOLD") and seen["cfg"].exclude == ("NVDA",)
    assert client.get("/api/portfolio/trade-brain?target_vol=0.9").status_code == 422
    assert client.get("/api/portfolio/trade-brain?capital=-5").status_code == 422
    assert client.get("/api/portfolio/trade-brain?since=yesterday").status_code == 422


def test_bw_semicov_and_orc_fragility_scaler():
    close = _closes(n=300, vols=(0.01, 0.02, 0.015), seed=11)
    classes = {c: "stock" for c in close.columns}
    brain = TradeBrain(classes, BrainConfig(target_vol=0.10, max_gross=1.0, bw_semicov_scaler=True, orc_fragility_brake=True))
    w = brain.target_weights(close)
    assert (w >= -1e-12).all().all()
    assert (w.sum(axis=1) <= 1.0 + 1e-9).all()
    assert w.iloc[-1].sum() > 0.0


def test_no_trade_band_leaves_small_moves_alone_and_takes_big_ones():
    close = _closes()
    raw = TradeBrain(CLASSES, BrainConfig(no_trade_buffer=0.0))
    banded = TradeBrain(CLASSES, BrainConfig(no_trade_buffer=0.02))
    tw = raw.target_weights(close)
    wr, wb = raw.weekly(tw), banded.weekly(tw)
    turn_raw = wr.diff().abs().sum().sum()
    turn_band = wb.diff().abs().sum().sum()
    assert turn_band < turn_raw                                          # fewer, bigger trades
    assert (wb.diff().abs().max(axis=1).iloc[1:].replace(0, np.nan).dropna() > 0.02 - 1e-12).all()   # every move that happens exceeds the band
    assert np.allclose(banded.weekly(wb).values, wb.values)              # idempotent
    off = TradeBrain(CLASSES, BrainConfig(no_trade_buffer=0.0)).weekly(tw)
    assert np.allclose(off.values, wr.values)
