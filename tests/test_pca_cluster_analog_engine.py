import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pytest

from core.analog_engine import (
    AnalogEngine,
    OnlineAgACICalibrator,
    apply_causal_asset_physics,
    compute_conformal_nonconformity,
    compute_gp_ard_uncertainty,
    compute_local_lyapunov_exponent,
    compute_ollivier_ricci_curvatures,
    compute_ou_mean_reversion_signal,
    compute_smap_dwb_hybrid_prediction,
    compute_smap_knn_prediction,
    compute_state_features,
)


@pytest.fixture(autouse=True)
def _no_live_price(monkeypatch):
    """The engine reads the price files read-only; asking the data engine for a live price refreshed the REAL price files (BTC
    changed during a test run on 2026-10-23), so every test here runs on the stored bars only."""
    from core import data_engine
    monkeypatch.setattr(data_engine.DataEngine, "get_live_price", lambda self, asset_id: None)


def test_compute_state_features_shape_and_validity():
    N = 250
    np.random.seed(42)
    p = 100.0 * np.exp(np.cumsum(np.random.normal(0.0005, 0.015, N)))
    highs = p * (1.0 + np.random.uniform(0.001, 0.02, N))
    lows = p * (1.0 - np.random.uniform(0.001, 0.02, N))
    volumes = np.random.uniform(1000, 5000, N)

    feats = compute_state_features(p, highs, lows, volumes)
    assert feats.shape == (N, 20)
    assert not np.isnan(feats).any()
    assert not np.isinf(feats).any()


def test_compute_analogs_pca_cluster_mode():
    eng = AnalogEngine()
    N = 300
    dates = pd.date_range("2023-01-01", periods=N, freq="D").astype(str).values
    np.random.seed(42)
    prices = 100.0 * np.exp(np.cumsum(np.random.normal(0.001, 0.02, N)))

    result = eng.compute_analogs_for_date(
        prices=prices,
        dates=dates,
        target_idx=N - 1,
        lookback=28,
        forecast_len=21,
        n_top=10,
        include_trajectories=True,
        engine_mode="pca_cluster",
    )

    assert result["engine_mode"] == "pca_cluster"
    assert "cluster_id" in result
    assert isinstance(result["cluster_id"], int)
    assert "cluster_drift" in result
    assert "predicted_blended_return" in result
    assert "predicted_smap_return" in result
    assert "gp_uncertainty_std" in result
    assert "bracket_80_lower" in result
    assert "bracket_80_upper" in result
    assert result["bracket_80_lower"] <= result["bracket_80_upper"]
    assert result["predicted_direction"] in ("UP", "DOWN")
    assert len(result["analogs"]) == 10

    first_analog = result["analogs"][0]
    assert "similarity" in first_analog
    assert 0.0 <= first_analog["similarity"] <= 1.0
    assert len(first_analog["trajectory_returns"]) == 22
    assert len(first_analog["projected_prices"]) == 21


def test_compute_analogs_spearman_mode():
    eng = AnalogEngine()
    N = 300
    dates = pd.date_range("2023-01-01", periods=N, freq="D").astype(str).values
    np.random.seed(42)
    prices = 100.0 * np.exp(np.cumsum(np.random.normal(0.001, 0.02, N)))

    result = eng.compute_analogs_for_date(
        prices=prices,
        dates=dates,
        target_idx=N - 1,
        lookback=28,
        forecast_len=21,
        n_top=10,
        include_trajectories=True,
        engine_mode="spearman",
    )

    assert result["engine_mode"] == "spearman"
    assert "cluster_id" not in result
    assert result["predicted_direction"] in ("UP", "DOWN")
    assert len(result["analogs"]) == 10


def test_get_current_analogs_live_data():
    eng = AnalogEngine()
    out = eng.get_current_analogs("BTC", lookback=28, forecast_len=21, n_top=10)
    assert out["asset_id"] == "BTC"
    assert out["engine_mode"] == "pca_cluster"
    assert "cluster_id" in out
    assert "predicted_blended_return" in out
    assert len(out["analogs"]) == 10
    assert out["predicted_direction"] in ("UP", "DOWN")


def test_predict_for_date_pca_cluster():
    eng = AnalogEngine()
    out = eng.predict_for_date("BTC", lookback=28, forecast_len=21, n_top=10, engine_mode="pca_cluster")
    assert out["asset_id"] == "BTC"
    assert out["engine_mode"] == "pca_cluster"
    assert "cluster_id" in out
    assert "predicted_blended_return" in out
    assert len(out["analogs"]) == 10
    assert out["predicted_direction"] in ("UP", "DOWN")


def test_compute_historical_analog_series_pca_cluster():
    eng = AnalogEngine()
    records = eng.compute_historical_analog_series(
        "BTC",
        lookback=28,
        forecast_len=21,
        n_top=5,
        step=60,
        start_date="2024-01-01",
        use_cache=False,
        engine_mode="pca_cluster",
    )
    assert len(records) > 0
    first = records[0]
    assert first["engine_mode"] == "pca_cluster"
    assert "cluster_id" in first
    assert "cluster_drift" in first
    assert "predicted_blended_return" in first


def test_get_analog_accuracy_stats_pca_cluster():
    eng = AnalogEngine()
    stats = eng.get_analog_accuracy_stats(
        "BTC",
        lookback=28,
        forecast_len=21,
        n_top=5,
        step=60,
        engine_mode="pca_cluster",
    )
    assert stats["asset_id"] == "BTC"
    assert stats["total_predictions"] > 0
    assert "overall_accuracy_pct" in stats
    assert "strategy_metrics" in stats


def test_compute_smap_knn_prediction_accuracy():
    # Setup known linear surface: y = 2*x1 - 3*x2 + 5
    rng = np.random.default_rng(42)
    X = rng.normal(size=(20, 2))
    y = 2.0 * X[:, 0] - 3.0 * X[:, 1] + 5.0
    q = np.array([0.5, -0.2])
    true_y = 2.0 * 0.5 - 3.0 * (-0.2) + 5.0  # 6.6
    pred_y = compute_smap_knn_prediction(q, X, y, theta=1.0)
    assert abs(pred_y - true_y) < 0.1

    # Edge cases
    assert compute_smap_knn_prediction(q, np.empty((0, 2)), np.empty(0)) == 0.0
    assert compute_smap_knn_prediction(q, X[:1], y[:1]) == float(y[0])


def test_compute_gp_ard_uncertainty_calibration():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(15, 3))
    y = 1.5 * X[:, 0] + rng.normal(0, 0.2, size=15)
    q = np.array([0.0, 0.0, 0.0])
    mu, sigma = compute_gp_ard_uncertainty(q, X, y)
    assert isinstance(mu, float)
    assert isinstance(sigma, float)
    assert sigma > 0.0
    lo = mu - 1.282 * sigma
    hi = mu + 1.282 * sigma
    assert lo < hi


def test_compute_local_lyapunov_exponent():
    rng = np.random.default_rng(42)
    # 1. Contractive linear dynamics: X_+1 = 0.5 * X_0 (spectral radius 0.5 < 1 => LE < 0)
    X_0 = rng.normal(size=(20, 2))
    X_fwd = 0.5 * X_0
    q = np.array([0.0, 0.0])
    le, rho, is_contractive = compute_local_lyapunov_exponent(q, X_0, X_fwd, holding_period=21)
    assert isinstance(le, float)
    assert isinstance(rho, float)
    assert rho < 0.99
    assert le < 0.0
    assert is_contractive is True

    # 2. Divergent chaotic dynamics: X_+1 = 2.0 * X_0 (spectral radius 2.0 > 1 => LE > 0)
    X_div = 2.0 * X_0
    le_div, rho_div, is_contractive_div = compute_local_lyapunov_exponent(q, X_0, X_div, holding_period=21)
    assert rho_div > 1.01
    assert le_div > 0.0
    assert is_contractive_div is False


def test_compute_smap_dwb_hybrid_prediction():
    rng = np.random.default_rng(42)
    X_0 = rng.normal(size=(20, 2))
    q = np.array([0.0, 0.0])
    y_nb = rng.normal(loc=2.0, scale=1.0, size=20)

    # 1. Contractive state (rho < 1.0) -> routes to S-Map
    X_fwd_contractive = 0.5 * X_0
    pred, rho, mode = compute_smap_dwb_hybrid_prediction(
        q, X_0, X_fwd_contractive, y_nb, current_volatility=0.015
    )
    assert rho < 1.0
    assert mode == "smap_contractive"
    assert isinstance(pred, float)

    # 2. High-volatility momentum expansion (vol >= 50%) -> routes to S-Map
    X_fwd_chaotic = 2.0 * X_0
    pred_hi, rho_hi, mode_hi = compute_smap_dwb_hybrid_prediction(
        q, X_0, X_fwd_chaotic, y_nb, current_volatility=0.04  # ~63% annualized vol
    )
    assert rho_hi > 1.0
    assert mode_hi == "smap_momentum_expansion"

    # 3. Chaotic, low-volatility state -> routes to DWB
    hist_ret = rng.normal(loc=0.5, scale=2.0, size=200)
    hist_vol = rng.uniform(0.01, 0.03, size=200)
    pred_dwb, rho_dwb, mode_dwb = compute_smap_dwb_hybrid_prediction(
        q, X_0, X_fwd_chaotic, y_nb,
        historical_returns=hist_ret,
        historical_volatilities=hist_vol,
        current_volatility=0.015,  # ~24% annualized vol
    )
    assert rho_dwb > 1.0
    assert mode_dwb == "dwb_barycenter"
    assert isinstance(pred_dwb, float)


def test_compute_ollivier_ricci_curvatures_and_mdr():
    rng = np.random.default_rng(42)
    # Tightly clustered simplex has positive Ollivier-Ricci curvature
    X_cluster = rng.normal(loc=0.0, scale=0.1, size=(15, 4))
    q = np.zeros(4)
    kappas = compute_ollivier_ricci_curvatures(q, X_cluster)
    assert kappas.shape == (15,)
    assert np.all((kappas >= -2.0) & (kappas <= 1.0))
    assert float(np.mean(kappas)) > 0.0

    # Test MDR + Macro-DWB path in compute_smap_dwb_hybrid_prediction
    P_train = rng.normal(size=(120, 4))
    hist_ret = rng.normal(loc=1.0, scale=2.0, size=120)
    hist_vol = rng.uniform(0.01, 0.025, size=120)
    hist_macro = rng.normal(size=(120, 2))
    cur_macro = np.zeros(2)
    X_fwd_neutral = 1.05 * X_cluster  # rho ~ 1.05 (< 1.12 with mean_orc > 0.10)
    y_nb = rng.normal(loc=1.5, scale=0.5, size=15)

    pred_lc, rho_lc, mode_lc = compute_smap_dwb_hybrid_prediction(
        q, X_cluster, X_fwd_neutral, y_nb,
        historical_returns=hist_ret,
        historical_volatilities=hist_vol,
        current_volatility=0.015,
        training_manifold=P_train,
        historical_macro=hist_macro,
        current_macro=cur_macro,
    )
    assert mode_lc in ("smap_orc_limit_cycle", "smap_contractive")
    assert isinstance(pred_lc, float)


def test_online_agaci_calibrator():
    cal = OnlineAgACICalibrator(target_coverage=0.80, window=63)
    assert cal.get_multiplier() == pytest.approx(1.282, abs=1e-4)
    rng = np.random.default_rng(42)
    for _ in range(30):
        y = float(rng.normal(0.0, 2.5))
        cal.update(y_true=y, mu_hat=0.0, sigma_hat=1.5)
    mult = cal.get_multiplier()
    assert 0.90 <= mult <= 2.00
    assert mult > 1.282  # Heavy residuals expand the conformal multiplier


def test_apply_causal_asset_physics_and_ou():
    # 1. OU Mean-Reversion on an oversold commodity price series
    t_grid = np.arange(160, dtype=float)
    prices_oil = 80.0 + 2.0 * np.sin(t_grid / 10.0)
    prices_oil[-5:] = 65.0  # Sharp dip below 63d MA -> positive OU reversion
    ou_sig = compute_ou_mean_reversion_signal(prices_oil)
    assert ou_sig > 0.0

    dates = pd.date_range("2023-01-01", periods=len(prices_oil), freq="D").strftime("%Y-%m-%d").values
    nb_rets = np.zeros(15)
    hist_vols = np.full(150, 0.02)

    ret_oil, mode_oil = apply_causal_asset_physics(
        "WTOIL", 1.0, "dwb_barycenter", prices_oil, dates, nb_rets, hist_vols, 0.025
    )
    assert "ou_storage" in mode_oil
    assert ret_oil > 1.0  # Boosted by positive OU mean reversion

    # 2. Secular Equity Drift Gate on NVDA (252d strong uptrend above 200d SMA)
    prices_eq = 100.0 * np.exp(np.linspace(0.0, 0.45, 260))
    dates_eq = pd.date_range("2023-01-01", periods=260, freq="D").strftime("%Y-%m-%d").values
    ret_eq, mode_eq = apply_causal_asset_physics(
        "NVDA", -0.8, "dwb_barycenter", prices_eq, dates_eq, nb_rets, hist_vols, 0.015
    )
    assert mode_eq.endswith("_secular_bull_gate")
    assert ret_eq > 0.0


def test_compute_conformal_nonconformity_and_gating():
    rng = np.random.default_rng(42)

    # 1. In-distribution query: q in the center of neighbors
    P_nb = rng.normal(loc=0.0, scale=1.0, size=(10, 6))
    q_in = np.mean(P_nb, axis=0)
    alpha_in = compute_conformal_nonconformity(q_in, P_nb)
    assert isinstance(alpha_in, float)
    assert alpha_in <= 0.88  # Certified In-Distribution

    # 2. Out-of-distribution anomaly query: q far away from neighbors
    q_out = np.full(6, 10.0)
    alpha_out = compute_conformal_nonconformity(q_out, P_nb)
    assert alpha_out > 0.88  # Certified Out-of-Distribution Anomaly
    assert alpha_out > alpha_in * 3.0

    # 3. Validation within AnalogEngine.compute_analogs_for_date
    engine = AnalogEngine()
    N = 250
    prices = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, N)))
    dates = pd.date_range("2023-01-01", periods=N, freq="D").strftime("%Y-%m-%d").values

    res = engine.compute_analogs_for_date(
        prices=prices,
        dates=dates,
        target_idx=N - 1,
        lookback=28,
        forecast_len=21,
        n_top=10,
        include_trajectories=False,
        engine_mode="pca_cluster",
        asset_id="TEST",
    )

    assert "conformal_nonconformity" in res
    assert "conformal_in_distribution" in res
    assert "conformal_regime" in res
    assert isinstance(res["conformal_nonconformity"], float)
    assert isinstance(res["conformal_in_distribution"], bool)
    assert res["conformal_regime"] in ("in_distribution", "conformal_anomaly")



def test_gate_tuner_min_agree_follows_the_settings():
    from core.gate_tuner import base_params
    assert base_params({})["min_agree"] == 6                                   # default since 2026-10-19
    assert base_params({"timescale_min_agree": 7})["min_agree"] == 7
    assert base_params({"timescale_min_agree": 2})["min_agree"] == 4          # clamped to 4-7
    assert base_params({"timescale_agreement_gate": False})["min_agree"] == 1  # switching the gate off still switches it off
