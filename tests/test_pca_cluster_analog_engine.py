import numpy as np
import pandas as pd
import pytest

from core.analog_engine import AnalogEngine, compute_state_features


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

