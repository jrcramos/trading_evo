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
    compute_gp_ard_uncertainty,
    compute_local_lyapunov_exponent,
    compute_smap_knn_prediction,
    compute_state_features,
)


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


