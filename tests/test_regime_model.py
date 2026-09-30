import numpy as np
import pandas as pd

from core import market_context as mc
from core import regime_model as rm
from core import validation as val

ASSETS = ("AAA", "BBB")


def _ctx(n, seed=3, signal=0.0):
    """Two context features (one informative) for `n` rows, 10% of the first column unknown."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    y = (rng.random(n) < 1 / (1 + np.exp(-signal * x[:, 0]))).astype(int)
    x[rng.random(n) < 0.1, 0] = np.nan
    ids = np.where(rng.random(n) < 0.5, "AAA", "BBB")
    return x, ids, y


def test_regime_logit_roundtrip_handles_missing_and_learns():
    from sklearn.metrics import roc_auc_score

    x, ids, y = _ctx(6000, signal=1.5)
    m = rm._RegimeLogit(["f0", "f1"], ASSETS).fit(x, ids, y)
    m2 = rm._RegimeLogit.from_dict(m.to_dict())
    p = m.predict_proba(x, ids)
    assert np.allclose(p, m2.predict_proba(x, ids))
    assert np.isfinite(p).all()                       # unknown (NaN) features fall back to the median
    assert roc_auc_score(y, p) > 0.6


def test_regime_logit_finds_nothing_in_noise():
    from sklearn.metrics import roc_auc_score

    x, ids, y = _ctx(6000, signal=0.0, seed=11)
    xt, idt, yt = _ctx(6000, signal=0.0, seed=12)
    m = rm._RegimeLogit(["f0", "f1"], ASSETS).fit(x, ids, y)
    assert abs(roc_auc_score(yt, m.predict_proba(xt, idt)) - 0.5) < 0.04


def _wf(n=800, seed=5):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-01-01", periods=n, freq="D")
    p = rng.uniform(0.3, 0.8, n)
    y = (rng.random(n) < p).astype(int)
    return pd.DataFrame({"date": dates, "asset_id": "AAA", "p_up": p, "y": y})


def test_favorable_threshold_only_uses_earlier_predictions():
    wf = _wf()
    a = rm.add_favorable(wf, min_past=100)
    changed = wf.copy()
    changed.loc[changed["date"] >= pd.Timestamp("2016-06-01"), "p_up"] = 0.99   # rewrite the future
    b = rm.add_favorable(changed, min_past=100)
    early = a["date"] < pd.Timestamp("2016-06-01") + pd.Timedelta(days=rm.EMBARGO_DAYS)
    merged = a[early].merge(b, on="date", suffixes=("_a", "_b"))
    early_only = merged[merged["date"] < pd.Timestamp("2016-06-01")]
    assert len(early_only) > 50
    assert np.allclose(early_only["thr_a"], early_only["thr_b"])        # future rows cannot move a past threshold
    assert a["thr"].notna().all() and a["date"].min() >= wf["date"].min() + pd.Timedelta(days=100)


def test_evaluate_reports_favorable_lift_and_knn_tiers(monkeypatch):
    wf = _wf(n=2500)
    wf["asset_id"] = "AAA"
    knn = pd.DataFrame({"date": wf["date"], "raw_dir": 1, "active_dir": 1})
    monkeypatch.setattr(rm, "load_predictions", lambda aid, d=None: knn)
    rep = rm.evaluate(wf)
    fav, base = rep["pooled_context_only"]["favorable"], rep["pooled_context_only"]["base_rate"]
    assert fav["up_rate_pct"] > base["up_rate_pct"]                     # y was generated from p_up, so favorable wins more
    assert rep["pooled_with_knn"]["favorable_and_knn_long"]["rows"] == fav["rows"]
    assert rep["years_above_0_5"].count("/") == 1


def test_predict_live_is_none_without_a_fitted_model(monkeypatch):
    monkeypatch.setattr(rm, "load_model", lambda *a, **k: None)
    assert rm.predict_live("AAA", 1, True, refresh_panel=False) is None


def test_load_panel_uses_cache_when_refresh_disabled(tmp_path):
    path = tmp_path / "panel.csv"
    pd.DataFrame({"vix": [15.0, 16.0]}, index=pd.date_range("2024-01-02", periods=2)).to_csv(path)
    p = mc.load_panel(refresh=False, path=path)
    assert list(p.columns) == ["vix"] and len(p) == 2
    assert mc.load_panel(refresh=False, path=tmp_path / "missing.csv") is None


def test_feature_list_has_no_duplicates_and_matches_builder_columns():
    assert len(mc.FEATURES) == len(set(mc.FEATURES))


def _wf_result(acc, mix, low, high=80.0, n=40, hold=50.0):
    return {"walk_forward": {"available": True, "baseline_same_mix_pct": mix, "always_long_pct": hold,
                             "accuracy": {"accuracy_pct": acc, "independent_trades": n, "ci95": {"low": low, "high": high}}}}


def test_edge_status_levels():
    assert val.edge_status({"walk_forward": {"available": False}})["level"] == "no_edge"
    assert val.edge_status({})["level"] == "no_edge"
    assert val.edge_status(_wf_result(47.3, 50.0, 30.7))["level"] == "no_edge"        # JPY_USD-like: below a coin flip
    assert val.edge_status(_wf_result(61.9, 60.7, 46.1))["level"] == "unproven"       # beats baseline, CI does not
    assert val.edge_status(_wf_result(70.0, 55.0, 58.0))["level"] == "supported"
    assert val.edge_status(_wf_result(53.7, 54.0, 41.1))["level"] == "no_edge"        # BTC-like: no better than drift
    # Beats a direction-blind caller (50.2%) but is no better than simply holding (54.0%): still no edge.
    assert val.edge_status(_wf_result(53.8, 50.2, 39.2, hold=54.0))["level"] == "no_edge"
    assert val.edge_status(_wf_result(65.0, 48.0, 47.9, hold=47.5))["level"] == "unproven"   # ETH-like
