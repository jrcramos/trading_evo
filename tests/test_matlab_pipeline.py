"""
The pipeline builds every asset's card from its saved strategy reading (no MATLAB run, no file written).
"""

from pathlib import Path
import sys

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from core.pipeline import TradingPipeline, get_pipeline
from core.data_engine import load_assets_registry


def test_pipeline_initialization():
    pipeline = get_pipeline()
    assert isinstance(pipeline, TradingPipeline)
    assert pipeline.data_engine is not None
    assert pipeline.journal is not None
    assert pipeline.notifier is not None


def test_every_asset_gets_a_card():
    pipeline = get_pipeline()
    assets = load_assets_registry()
    assert len(assets) >= 7, "Expected at least 7 default assets"

    for asset in assets:
        asset_id = asset["id"]
        sig = pipeline.load_matlab_signal(asset_id, refresh=False)
        assert sig is not None, f"No card for {asset_id}"
        assert sig["asset_id"] == asset_id
        assert sig["direction"] in ["LONG", "SHORT", "ABSTAIN"]
        # LONG / SHORT, the position-limit badges, or the strategy's own (FLAT ..., NO TRADE ..., CLOSE <side> RECOMMENDED)
        assert sig["status_badge"].split(" ")[0] in ["LONG", "SHORT", "ABSTAIN", "HOLD", "NOT", "FLAT", "NO", "CLOSE"]
        assert sig["entry_price"] > 0.0
        assert "take_profit" in sig and "stop_loss" in sig
        assert sig.get("trade_module") == "evo"
        assert "ACTIONABLE ADVICE:" in (sig.get("card_text") or "")
        assert "KNN" not in (sig.get("card_text") or "")
