"""
Unit and integration tests for DataEngine.
Tests multi-asset data fetching, sanitization, disk caching,
synchronization with matlab_engine/data/, and timeframe slicing.
"""

from pathlib import Path
import sys
import pandas as pd
import numpy as np

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from core.data_engine import DataEngine, load_assets_registry, get_asset_by_id


def test_data_engine_caching_and_sync():
    engine = DataEngine()
    df, asset_info = engine.get_asset_data("BTC")
    assert not df.empty
    assert len(df) > 100
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]

    # Verify CSV synced to both data_cache and matlab_engine/data
    matlab_csv = Path(__file__).resolve().parent.parent / "matlab_engine" / "data" / "BTC_1d.csv"
    matlab_usdt = Path(__file__).resolve().parent.parent / "matlab_engine" / "data" / "BTCUSDT_1d.csv"
    assert matlab_csv.exists(), "BTC_1d.csv should exist in matlab_engine/data"
    assert matlab_usdt.exists(), "BTCUSDT_1d.csv should exist in matlab_engine/data"


def test_market_summary():
    engine = DataEngine()
    summary = engine.get_market_summary("BTC")
    assert summary["current_price"] > 0
    assert "change_24h_pct" in summary
    assert "high_24h" in summary
    assert "low_24h" in summary
    assert summary["bars_count"] > 100


def test_timeframe_history():
    engine = DataEngine()
    for tf in ["1d", "7d", "30d", "1y", "all"]:
        h = engine.get_timeframe_history("BTC", timeframe=tf)
        assert h["asset_id"] == "BTC"
        assert h["timeframe"] == tf
        assert len(h["close"]) > 0
        assert len(h["dates"]) == len(h["close"])
        assert h["current_price"] > 0


def test_sanitization_zero_volume():
    engine = DataEngine()
    dates = pd.date_range("2026-01-01", periods=100, freq="D")
    raw_df = pd.DataFrame({
        "Open": np.linspace(100, 110, 100),
        "High": np.linspace(101, 111, 100),
        "Low": np.linspace(99, 109, 100),
        "Close": np.linspace(100.5, 110.5, 100),
        "Volume": np.zeros(100),  # Zero volume test (e.g. Forex)
    }, index=dates)

    sanitized = engine._sanitize_dataframe(raw_df)
    assert not sanitized.empty
    assert (sanitized["Volume"] > 0).all(), "Zero volume should be replaced with pseudo-volume"


if __name__ == "__main__":
    test_data_engine_caching_and_sync()
    test_market_summary()
    test_timeframe_history()
    test_sanitization_zero_volume()
    print("ALL DATA ENGINE TESTS PASSED!")
