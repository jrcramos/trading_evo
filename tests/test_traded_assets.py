"""Settings 'Currently trading' (2026-11-21): only the ticked assets run in the daily Scenario 1, journal and post; every traded asset
is sized on its own capital ($100); the exchange takes no leverage under 2x."""

import pytest

from core import app_settings


def test_traded_assets_default_is_every_asset_and_follows_the_registry_order():
    reg = app_settings.asset_ids()
    assert reg, "config/assets.json lists no asset"
    assert app_settings.traded_assets({"traded_assets": None}) == reg            # nothing picked: the old behaviour
    pick = [reg[-1].lower(), reg[0]]                                              # any case, any order
    assert app_settings.traded_assets({"traded_assets": pick}) == [reg[0], reg[-1]]
    assert app_settings.traded_assets({"traded_assets": []}) == []
    assert app_settings.is_traded(reg[0].lower(), {"traded_assets": [reg[0]]})
    assert not app_settings.is_traded(reg[-1], {"traded_assets": [reg[0]]}) or len(reg) == 1
    assert app_settings.is_traded("NOT_REGISTERED", {"traded_assets": None})       # nothing picked: everything trades


def test_asset_capital_and_min_leverage_defaults():
    assert app_settings.asset_capital({}) == 100.0
    assert app_settings.asset_capital({"capital_per_asset": 250}) == 250.0
    assert app_settings.asset_capital({"capital_per_asset": 0}) == 100.0          # a cleared field never sizes on $0
    assert app_settings.min_leverage({}) == 2 and app_settings.min_leverage({"min_exchange_leverage": 1}) == 1


def test_scenario_1_run_all_skips_untraded_assets_but_full_reset_does_not(monkeypatch):
    from core import pipeline as pl

    reg = [{"id": a, "name": a, "symbol": a} for a in app_settings.asset_ids()[:3]]
    assert len(reg) == 3
    monkeypatch.setattr(pl, "load_assets_registry", lambda: reg)
    p = pl.OmniKNNPipeline.__new__(pl.OmniKNNPipeline)
    p.settings = {**app_settings.DEFAULTS, "traded_assets": [reg[1]["id"]]}
    ran = []
    monkeypatch.setattr(p, "run_pipeline", lambda asset_id, **k: ran.append((asset_id, k["scenario"])) or {"asset_id": asset_id})
    p.run_all_pipelines(scenario=1)
    assert ran == [(reg[1]["id"], 1)]
    ran.clear()
    p.run_all_pipelines(scenario=2)
    assert [a for a, _ in ran] == [a["id"] for a in reg]


def test_knn_card_size_is_on_the_assets_own_capital():
    from core import pipeline as pl

    p = pl.OmniKNNPipeline.__new__(pl.OmniKNNPipeline)
    p.settings = {**app_settings.DEFAULTS, "capital": 1000.0, "trend_sizing_enabled": False}
    ps = p._position_size("GOLD", {"position_margin_pct": 30.0}, "LONG", 4, 10.0, 5.0)
    assert ps["capital"] == 100.0 and ps["margin_usd"] == pytest.approx(30.0)     # 30% of the asset's $100, not of $1,000


def test_untraded_asset_gets_its_card_but_is_not_journaled_or_posted(monkeypatch):
    from tests.test_cancel_runs import _bare_pipeline, _long

    p, rec = _bare_pipeline(monkeypatch, lambda aid, **k: _long(aid))
    p.settings = {"traded_assets": ["BTC"]}
    sig = p.run_pipeline("zzcancel", force_refresh=True, dispatch_discord=True)
    assert sig["direction"] == "LONG" and sig["traded"] is False and rec.logged == [] and rec.posted == []
    p.settings = {"traded_assets": ["ZZCANCEL"]}
    p.run_pipeline("zzcancel", force_refresh=True, dispatch_discord=True)
    assert len(rec.logged) == 1 and len(rec.posted) == 1
