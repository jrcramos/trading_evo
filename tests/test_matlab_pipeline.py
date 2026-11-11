"""
Unit and Integration Tests for OmniKNN Native MATLAB Quantitative Pipeline.
Verifies MATLAB signal loading, dynamic trade advice parsing,
settings synchronization with MATLAB data directory, and backtesting.
"""

from pathlib import Path
import sys

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from core.pipeline import OmniKNNPipeline, get_pipeline
from core.data_engine import load_assets_registry


def test_pipeline_initialization():
    pipeline = get_pipeline()
    assert isinstance(pipeline, OmniKNNPipeline)
    assert pipeline.data_engine is not None
    assert pipeline.journal is not None
    assert pipeline.notifier is not None


def test_matlab_signal_loading_all_assets():
    pipeline = get_pipeline()
    assets = load_assets_registry()
    assert len(assets) >= 7, "Expected at least 7 default assets"

    for asset in assets:
        asset_id = asset["id"]
        sig = pipeline.load_matlab_signal(asset_id)
        assert sig is not None, f"Failed to load signal for {asset_id}"
        assert sig["asset_id"] == asset_id
        assert sig["direction"] in ["LONG", "SHORT", "ABSTAIN"]
        # A card is LONG / SHORT / ABSTAIN, or the position-limit badges when a trade is already open or the limit is reached,
        # or the trade module's own badges for an asset on its evolved strategy (FLAT ..., NO TRADE ..., CLOSE <side> RECOMMENDED)
        assert sig["status_badge"].split(" ")[0] in ["LONG", "SHORT", "ABSTAIN", "HOLD", "NOT", "FLAT", "NO", "CLOSE"]
        assert sig["confidence"] >= 0.0 and sig["confidence"] <= 100.0
        assert sig["entry_price"] > 0.0
        assert "take_profit" in sig and "stop_loss" in sig
        assert "forecast_prices" in sig
        assert "p5" in sig["forecast_prices"] and "p50" in sig["forecast_prices"] and "p95" in sig["forecast_prices"]
        assert len(sig["forecast_prices"]["p50"]) == 21
        assert "kelly_sizing" in sig
        assert "quarter_size" in sig["kelly_sizing"]
        assert "engine" in sig and ("MATLAB" in sig["engine"] or sig.get("trade_module") == "evo")   # evo: the strategy's own engine name


def test_dynamic_advice_parsing():
    pipeline = get_pipeline()
    nvda_sig = pipeline.load_matlab_signal("NVDA")
    assert nvda_sig is not None
    assert nvda_sig["direction"] in ["SHORT", "ABSTAIN", "LONG"]

    eth_sig = pipeline.load_matlab_signal("ETH")
    assert eth_sig is not None
    assert eth_sig["direction"] in ["ABSTAIN", "LONG", "SHORT"]


def test_matlab_backtest_loading():
    pipeline = get_pipeline()
    for asset_id in ["BTC", "WTOIL"]:
        bt = pipeline.load_matlab_backtest(asset_id)
        assert bt is not None
        assert bt["asset_id"] == asset_id
        assert bt["win_rate_pct"] > 50.0
        assert bt["profit_factor"] >= 1.0
        assert bt["coverage_pct"] >= 20.0
        assert len(bt["equity_curve"]) > 10
        assert "recent_trades" in bt


def test_settings_sync_to_matlab():
    pipeline = get_pipeline()
    original_capital = pipeline.settings.get("capital", 1000.0)
    test_capital = 1250.0
    pipeline.save_settings({"capital": test_capital})
    txt_path = Path(__file__).resolve().parent.parent / "matlab_engine" / "data" / "app_settings.txt"
    assert txt_path.exists()
    content = txt_path.read_text(encoding="utf-8")
    assert f"capital={test_capital:.2f}" in content
    pipeline.save_settings({"capital": original_capital})


if __name__ == "__main__":
    test_pipeline_initialization()
    test_matlab_signal_loading_all_assets()
    test_dynamic_advice_parsing()
    test_matlab_backtest_loading()
    test_settings_sync_to_matlab()
    print("ALL MATLAB PIPELINE TESTS PASSED!")
