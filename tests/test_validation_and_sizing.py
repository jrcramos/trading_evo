import pandas as pd

from core import validation
from core.journal import TradeJournal


def _write_oos(tmp_path, n=400):
    rows = []
    for i in range(n):
        d = pd.Timestamp("2024-01-01") + pd.Timedelta(days=i)
        actual = 0.02 if i % 2 == 0 else -0.02
        rows.append({"date": d.strftime("%Y-%m-%d"), "raw_dir": 1, "active_dir": 1 if i % 4 < 3 else 0,
                     "confidence": 1.0, "regime": 1, "actual_cum_return": actual})
    pd.DataFrame(rows).to_csv(tmp_path / "TST_oos_predictions.csv", index=False)


def test_wilson_interval_widens_with_small_n():
    small = validation.wilson_interval(7, 10)
    big = validation.wilson_interval(700, 1000)
    assert (small["high"] - small["low"]) > (big["high"] - big["low"])


def test_validation_uses_non_overlapping_sample(tmp_path):
    _write_oos(tmp_path)
    res = validation.validate_asset("TST", data_dir=tmp_path)
    assert res["available"]
    assert res["active_vote"]["independent_trades"] < res["bars"] / 10
    assert res["fixed_blocks"]["blocks"] > 0


def test_validation_missing_export(tmp_path):
    assert validation.validate_asset("NOPE", data_dir=tmp_path)["available"] is False


def test_notional_prefers_recorded_size_then_risk_rule():
    sized = {"kelly_sizing": {"recommended_position_usd": 50.0, "effective_leverage": 4}}
    assert TradeJournal._position_notional(sized) == 200.0
    # 2% of $1000 = $20 risk over a 10% stop distance -> $200 notional
    legacy = {"entry_price": 100.0, "stop_loss": 90.0}
    assert abs(TradeJournal._position_notional(legacy) - 200.0) < 1e-6


def test_performance_breakdown_flags_underperformers(tmp_path):
    j = TradeJournal(db_path=tmp_path / "j.db", txt_path=tmp_path / "j.txt")
    for i in range(6):
        j.log_signal({"id": f"a{i}", "asset_id": "AAA", "date": "2026-01-01", "direction": "LONG",
                      "regime": 1, "outcome": "LOSS" if i < 5 else "WIN", "pnl_pct": -1.0, "dollar_pnl": -5.0})
    res = j.performance_breakdown(min_trades=5, alert_win_rate=45.0)
    assert "AAA" in res["flagged"]


# ---- walk-forward validation -------------------------------------------------------------------
import numpy as np

from core import allocation


def _synthetic_oos(tmp_path, edge=0.0, n=900, seed=1):
    """Confidence is informative only when edge > 0; otherwise direction is a coin flip."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        conf = rng.uniform(0.1, 1.0)
        actual = rng.choice([-1, 1])
        hit = rng.random() < 0.5 + edge * conf
        pred = actual if hit else -actual
        rows.append({"date": (pd.Timestamp("2018-01-01") + pd.Timedelta(days=i)).strftime("%Y-%m-%d"),
                     "raw_dir": pred, "active_dir": pred, "confidence": conf,
                     "regime": int(rng.integers(1, 4)), "actual_cum_return": 0.03 * actual})
    pd.DataFrame(rows).to_csv(tmp_path / "SYN_oos_predictions.csv", index=False)


def _years(monkeypatch, val, test):
    """Give the synthetic asset a picked year permutation (the card's figure scores its validation + test years)."""
    monkeypatch.setattr(validation, "heldout_years", lambda *a, **k: {"validation": list(val), "test": list(test)})


def test_walk_forward_finds_no_edge_in_noise(tmp_path, monkeypatch):
    _years(monkeypatch, [2019, 2021], [2020])
    _synthetic_oos(tmp_path, edge=0.0)
    res = validation.validate_asset("SYN", data_dir=tmp_path)
    # Tuning on noise must never yield a proven edge or a meaningful win probability.
    assert res["sizing_inputs"]["edge_proven"] is False
    assert res["sizing_inputs"]["p_win"] < 0.52


def test_walk_forward_detects_real_edge(tmp_path, monkeypatch):
    _years(monkeypatch, [2019, 2021], [2020])
    _synthetic_oos(tmp_path, edge=0.40, n=1600)
    res = validation.validate_asset("SYN", data_dir=tmp_path)
    assert res["walk_forward"]["accuracy"]["accuracy_pct"] > 60
    assert res["sizing_inputs"]["p_win"] > 0.52


def test_card_figure_is_matlabs_votes_on_the_heldout_years_nothing_retuned(tmp_path, monkeypatch):
    _years(monkeypatch, [2019], [2020])
    _synthetic_oos(tmp_path, edge=0.40, n=1600)
    df = validation.load_predictions("SYN", tmp_path)
    df.loc[df["confidence"] < 0.5, "active_dir"] = 0                    # MATLAB's own gate: these days are not traded
    df.to_csv(tmp_path / "SYN_oos_predictions.csv", index=False)
    wf = validation.validate_asset("SYN", data_dir=tmp_path)["walk_forward"]
    df = validation.load_predictions("SYN", tmp_path)
    held = df[df["date"].dt.year.isin([2019, 2020])].reset_index(drop=True)
    assert wf["method"] == "heldout_years" and wf["validation_years"] == [2019] and wf["test_years"] == [2020]
    assert wf["accuracy"] == validation.non_overlapping_accuracy(held, "active_dir")
    assert wf["test_years_only"] == validation.non_overlapping_accuracy(held[held["date"].dt.year == 2020].reset_index(drop=True), "active_dir")
    assert wf["oos_signals"] == int((held["active_dir"] != 0).sum())


def test_no_picked_permutation_means_no_figure(tmp_path, monkeypatch):
    _years(monkeypatch, [], [])
    _synthetic_oos(tmp_path, edge=0.40, n=1600)
    res = validation.validate_asset("SYN", data_dir=tmp_path)
    assert res["walk_forward"]["available"] is False and res["sizing_inputs"]["edge_proven"] is False


def _wf_result(acc, n, low, up_pct=50.0, mix=50.0):
    block = {"available": True, "accuracy_pct": acc, "independent_trades": n, "ci95": {"low": low, "high": 99.0}}
    return {"base_rate_up_pct": up_pct,
            "walk_forward": {"available": True, "accuracy": block, "long_calls": block, "short_calls": None,
                             "baseline_same_mix_pct": mix}}


def test_win_probability_shrinks_with_few_trades():
    few = _wf_result(70.0, 10, 40.0)
    many = _wf_result(70.0, 400, 65.0)
    assert validation.honest_win_probability(few)["p_win_long"] < validation.honest_win_probability(many)["p_win_long"]
    assert validation.honest_win_probability(few)["edge_proven"] is False
    assert validation.honest_win_probability(many)["edge_proven"] is True
    assert validation.honest_win_probability({})["p_win"] == 0.50


def test_win_probability_shrinks_toward_base_rate_not_fifty():
    # Asset that rises 68% of the time; the model's longs hit 62% on few trades.
    res = validation.honest_win_probability(_wf_result(62.0, 20, 45.0, up_pct=68.0, mix=68.0))
    assert res["p_win_long"] > 0.62            # pulled UP toward the 68% base rate, not down toward 50%
    assert res["long"]["edge_proven"] is False  # 62% does not beat simply being long (68%)
    # No short calls in the walk-forward: a short's honest win chance is just the down-rate (32%).
    assert abs(res["p_win_short"] - 0.32) < 1e-6


def _drift_oos(tmp_path, up=0.70, n=1200, seed=3):
    """Market that rises `up` of the time; the 'model' is always long with random confidence."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        actual = 1 if rng.random() < up else -1
        rows.append({"date": (pd.Timestamp("2015-01-01") + pd.Timedelta(days=i)).strftime("%Y-%m-%d"),
                     "raw_dir": 1, "active_dir": 1, "confidence": rng.uniform(0.1, 1.0),
                     "regime": int(rng.integers(1, 4)), "actual_cum_return": 0.03 * actual})
    pd.DataFrame(rows).to_csv(tmp_path / "DRF_oos_predictions.csv", index=False)


def test_drift_is_not_mistaken_for_skill(tmp_path, monkeypatch):
    _years(monkeypatch, [2016], [2017])
    _drift_oos(tmp_path)
    res = validation.validate_asset("DRF", data_dir=tmp_path)
    wf = res["walk_forward"]
    assert wf["accuracy"]["accuracy_pct"] > 60            # looks good against 50%...
    assert abs(wf["baseline_same_mix_pct"] - wf["always_long_pct"]) < 1.0
    si = res["sizing_inputs"]
    assert si["edge_proven"] is False                      # ...but adds nothing over always-long
    assert si["p_win_short"] < 0.40                        # shorts against the drift lose most of the time


def test_short_against_drift_gets_no_allocation():
    # 1:1 reward:risk. At 33% a short is clearly negative EV; at 64% the long is clearly positive.
    sigs = {"S": _sig("S", "SHORT", tp=96, sl=104), "L": _sig("L", tp=104, sl=96)}
    drift = {"sizing_inputs": {"source": "walk_forward", "p_win": 0.55, "edge_proven": False,
                               "long": {"p_win": 0.64, "edge_proven": False},
                               "short": {"p_win": 0.33, "edge_proven": False}}}
    out = _alloc(sigs, {"S": drift, "L": drift})
    assert [a["asset_id"] for a in out["allocations"]] == ["L"]
    assert any(s["asset_id"] == "S" and "negative expected value" in s["reason"] for s in out["skipped"])


# ---- portfolio allocation -----------------------------------------------------------------------
def _sig(aid, direction="LONG", entry=100.0, tp=110.0, sl=95.0):
    return {"asset_id": aid, "direction": direction, "entry_price": entry, "take_profit": tp, "stop_loss": sl}


def _val(p=0.58, proven=True):
    return {"sizing_inputs": {"p_win": p, "edge_proven": proven, "source": "walk_forward"}}


def _flat_corr(rho):
    def fn(ids, data_dir=None):
        n = len(ids)
        return np.full((n, n), rho) + np.eye(n) * (1 - rho)
    return fn


def _alloc(sigs, vals, rho=0.0, max_risk_pct=2.0, **kw):
    return allocation.build_allocation(sigs, vals, capital=10_000, leverage=3, max_risk_pct=max_risk_pct,
                                       corr_fn=_flat_corr(rho), **kw)


def test_allocation_respects_risk_caps_and_margin():
    sigs = {k: _sig(k) for k in ("A", "B", "C", "D")}
    out = _alloc(sigs, {k: _val() for k in sigs}, rho=0.5, heat_budget_pct=4.0)
    s = out["summary"]
    assert s["portfolio_heat_pct"] <= 4.0 + 0.05
    assert s["total_margin_usd"] <= 10_000 * 0.85 + 1
    for a in out["allocations"]:
        assert a["risk_pct"] <= 2.0 + 0.05


def test_correlated_assets_get_less_than_uncorrelated():
    sigs = {k: _sig(k, tp=104, sl=98) for k in ("A", "B")}
    vals = {k: _val(0.60) for k in sigs}
    low = _alloc(sigs, vals, rho=0.0, kelly_fraction=0.03, heat_budget_pct=50, max_risk_pct=50)
    high = _alloc(sigs, vals, rho=0.95, kelly_fraction=0.03, heat_budget_pct=50, max_risk_pct=50)
    assert high["summary"]["total_notional_usd"] < low["summary"]["total_notional_usd"]


def test_unproven_edge_only_gets_probe_size_and_negative_ev_is_skipped():
    sigs = {"P": _sig("P"), "U": _sig("U"), "N": _sig("N", tp=101, sl=90)}
    vals = {"P": _val(0.58, True), "U": _val(0.58, False), "N": _val(0.55, True)}
    out = _alloc(sigs, vals)
    by = {a["asset_id"]: a for a in out["allocations"]}
    assert by["U"]["risk_usd"] < by["P"]["risk_usd"] * 0.5
    assert any(x["asset_id"] == "N" for x in out["skipped"])  # payoff 1:10 at 55% is negative EV


def test_abstain_and_open_positions_are_not_sized():
    sigs = {"X": {"direction": "ABSTAIN"}, "Y": {**_sig("Y"), "already_open": True}, "Z": _sig("Z")}
    out = _alloc(sigs, {k: _val() for k in sigs})
    assert [a["asset_id"] for a in out["allocations"]] == ["Z"]
    assert {s["asset_id"] for s in out["skipped"]} == {"X", "Y"}


def test_long_short_pair_in_correlated_assets_hedges():
    both_long = {"A": _sig("A", tp=104, sl=98), "B": _sig("B", tp=104, sl=98)}
    hedged = {"A": _sig("A", tp=104, sl=98), "B": _sig("B", "SHORT", tp=96, sl=102)}
    vals = {k: _val(0.60) for k in both_long}
    a = _alloc(both_long, vals, rho=0.9, kelly_fraction=0.03, heat_budget_pct=50, max_risk_pct=50)
    b = _alloc(hedged, vals, rho=0.9, kelly_fraction=0.03, heat_budget_pct=50, max_risk_pct=50)
    assert b["summary"]["total_notional_usd"] > a["summary"]["total_notional_usd"]


def test_price_csv_date_formats_both_parse():
    from core.timesfm_backtest import parse_dates
    got = parse_dates(pd.Series(["2024-01-31 00:00:00+00:00", "17-Aug-2017", "garbage"]))
    assert got.iloc[0] == pd.Timestamp("2024-01-31")
    assert got.iloc[1] == pd.Timestamp("2017-08-17")
    assert pd.isna(got.iloc[2])


def test_research_refresh_runs_after_a_full_reset_inside_matlab_lock():
    from core import pipeline as pl

    p = pl.OmniKNNPipeline.__new__(pl.OmniKNNPipeline)
    calls = []
    p._run_matlab_pipeline_locked = lambda *a, **k: {"asset_id": "ETH"}
    p._run_research_refresh = lambda aid, cb=None: calls.append((aid, pl._MATLAB_RUN_LOCK.locked()))
    p.load_matlab_signal = lambda aid: {"asset_id": aid, "fresh": True}
    assert p.run_matlab_pipeline("eth", scenario=1) == {"asset_id": "ETH"}
    assert calls == []                                    # today's prediction: no research refresh
    assert p.run_matlab_pipeline("eth", scenario=2)["fresh"] is True
    assert calls == [("ETH", True)]        # ran while the MATLAB lock was still held
    assert not pl._MATLAB_RUN_LOCK.locked()


def test_risk_parity_weights_inverse_volatility(tmp_path):
    # Low-volatility asset L (std ~0.005) vs High-volatility asset H (std ~0.030)
    dates = pd.date_range("2024-01-01", periods=250, freq="D")
    rng = np.random.default_rng(42)
    p_low = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.005, size=250)))
    p_high = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.030, size=250)))

    pd.DataFrame({"Date": dates, "Close": p_low}).to_csv(tmp_path / "LOW_1d.csv", index=False)
    pd.DataFrame({"Date": dates, "Close": p_high}).to_csv(tmp_path / "HIGH_1d.csv", index=False)

    rp = allocation.compute_risk_parity_weights(["LOW", "HIGH"], data_dir=tmp_path, lookback=63)
    assert rp["LOW"]["normalized_weight"] > rp["HIGH"]["normalized_weight"]
    assert abs(rp["LOW"]["normalized_weight"] + rp["HIGH"]["normalized_weight"] - 1.0) < 1e-3


def test_risk_parity_trend_governance_drops_asset_below_sma200(tmp_path):
    # Asset A in strong uptrend (above SMA200), Asset B in downtrend (below SMA200)
    dates = pd.date_range("2024-01-01", periods=250, freq="D")
    # Steady rise
    p_up = np.linspace(100, 200, 250)
    # Steady fall
    p_down = np.linspace(200, 100, 250)

    pd.DataFrame({"Date": dates, "Close": p_up}).to_csv(tmp_path / "UP_1d.csv", index=False)
    pd.DataFrame({"Date": dates, "Close": p_down}).to_csv(tmp_path / "DOWN_1d.csv", index=False)

    rp = allocation.compute_risk_parity_weights(["UP", "DOWN"], data_dir=tmp_path, apply_trend_filter=True)
    assert rp["UP"]["above_sma200"] is True
    assert rp["DOWN"]["above_sma200"] is False
    assert rp["DOWN"]["normalized_weight"] == 0.0
    assert rp["UP"]["normalized_weight"] == 1.0


def test_build_allocation_risk_parity_mode(tmp_path):
    sigs = {
        "A": {"direction": "LONG", "entry_price": 100.0, "take_profit": 110.0, "stop_loss": 95.0},
        "B": {"direction": "LONG", "entry_price": 50.0, "take_profit": 55.0, "stop_loss": 48.0},
    }
    vals = {
        "A": {"sizing_inputs": {"p_win": 0.55, "edge_proven": True}},
        "B": {"sizing_inputs": {"p_win": 0.55, "edge_proven": True}},
    }
    out = allocation.build_allocation(
        sigs, vals, capital=10_000, leverage=3, allocation_mode="risk_parity", data_dir=tmp_path
    )
    assert out["summary"]["allocation_mode"] == "risk_parity"
    assert len(out["allocations"]) == 2
    assert out["summary"]["portfolio_heat_usd"] <= 10_000 * 0.06  # within heat cap

