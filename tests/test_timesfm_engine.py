import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))
"""
Unit and Integration Tests for Google TimesFM 3.0 Direct In-Process Engine
"""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.app import app
from core.timesfm_engine import TimesFMEngine, timesfm_engine


@pytest.fixture
def sample_prices():
    np.random.seed(42)
    base = 60000.0
    returns = np.random.normal(0.001, 0.02, 120)
    prices = [base]
    for r in returns:
        prices.append(prices[-1] * (1.0 + r))
    return np.array(prices, dtype=float)


@pytest.fixture
def sample_df(sample_prices):
    n = len(sample_prices)
    dates = pd.date_range("2025-01-01", periods=n, freq="D")
    df = pd.DataFrame({
        "Open": sample_prices * 0.99,
        "High": sample_prices * 1.01,
        "Low": sample_prices * 0.98,
        "Close": sample_prices,
        "Volume": np.random.uniform(1e8, 5e8, n),
    }, index=dates)
    return df


def test_timesfm_availability_and_singleton():
    engine1 = TimesFMEngine.get_instance()
    engine2 = TimesFMEngine.get_instance()
    assert engine1 is engine2
    assert engine1 is timesfm_engine
    assert timesfm_engine.is_available() is True


def test_timesfm_price_forecast(sample_prices):
    result = timesfm_engine.forecast_prices(sample_prices, horizon=21, lookback=100)
    assert result is not None
    assert result["status"] == "SUCCESS"
    assert result["horizon"] == 21
    assert len(result["trajectory"]) == 21
    assert result["predicted_direction"] in ("UP", "DOWN")
    assert isinstance(result["predicted_return_pct"], float)
    assert "quantiles" in result
    assert "p10" in result["quantiles"]
    assert "p90" in result["quantiles"]


def test_timesfm_volatility_forecast(sample_df):
    vol_res = timesfm_engine.forecast_volatility(sample_df, horizon=21, lookback=90)
    assert vol_res is not None
    assert vol_res["status"] == "SUCCESS"
    assert vol_res["predicted_avg_volatility"] > 0.0
    assert vol_res["regime"] in ("LOW", "MEDIUM", "HIGH")
    assert len(vol_res["volatility_trajectory"]) == 21


def test_timesfm_blend_signals():
    # 1. Bullish agreement
    res_agree = timesfm_engine.blend_signals(
        omni_return_pct=5.0,
        omni_direction="UP",
        omni_confidence=70.0,
        tfm_forecast={"status": "SUCCESS", "predicted_return_pct": 3.0, "predicted_direction": "UP"},
        blend_weight=0.30
    )
    assert res_agree["blended_direction"] == "UP"
    assert res_agree["agreement"] == "AGREE_BULLISH"
    assert res_agree["effective_confidence"] > 70.0  # Boosted
    assert res_agree["warning"] is None

    # 2. Conflicting disagreement
    res_disagree = timesfm_engine.blend_signals(
        omni_return_pct=-4.0,
        omni_direction="DOWN",
        omni_confidence=70.0,
        tfm_forecast={"status": "SUCCESS", "predicted_return_pct": 6.0, "predicted_direction": "UP"},
        blend_weight=0.30
    )
    assert "CONTRARIAN_SHORT" in res_disagree["agreement"]
    assert res_disagree["effective_confidence"] < 70.0  # Reduced
    assert "Contrarian Short Trap" in res_disagree["warning"]


def test_timesfm_fail_safe_fallback():
    # Empty price array should fail gracefully without exception
    empty_res = timesfm_engine.forecast_prices([], horizon=21)
    assert empty_res is None

    # Blend with missing TimesFM forecast falls back cleanly to pure OmniKNN
    fallback = timesfm_engine.blend_signals(
        omni_return_pct=2.5,
        omni_direction="UP",
        omni_confidence=60.0,
        tfm_forecast=None,
    )
    assert fallback["blended_return_pct"] == 2.5
    assert fallback["blended_direction"] == "UP"
    assert fallback["agreement"] == "TIMESFM_UNAVAILABLE"


def test_api_timesfm_endpoints():
    client = TestClient(app)

    # 1. Dedicated price forecast endpoint
    r_fc = client.get("/api/timesfm/BTC/forecast")
    assert r_fc.status_code == 200
    d_fc = r_fc.json()
    assert d_fc["success"] is True
    assert "timesfm_forecast" in d_fc
    assert len(d_fc["timesfm_forecast"]["trajectory"]) == 21

    # 2. Dedicated volatility endpoint
    r_vol = client.get("/api/timesfm/BTC/volatility")
    assert r_vol.status_code == 200
    d_vol = r_vol.json()
    assert d_vol["success"] is True
    assert "volatility_forecast" in d_vol
    assert d_vol["volatility_forecast"]["predicted_avg_volatility"] > 0

    # 3. Hybrid predict endpoint
    r_hyb = client.get("/api/v1/predict/BTC/hybrid")
    assert r_hyb.status_code == 200
    d_hyb = r_hyb.json()
    assert d_hyb["success"] is True
    assert "blended_forecast" in d_hyb
    assert "timesfm_forecast" in d_hyb
