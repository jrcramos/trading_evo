"""
Edge-case, boundary condition, and error handling tests for OmniKNN Hub.
Tests invalid asset IDs, malformed query params, concurrency, and sanitization boundaries.
"""

from pathlib import Path
import sys
import pytest

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from fastapi.testclient import TestClient
from api.app import app, pipeline
from core.data_engine import DataEngine

client = TestClient(app, headers={"X-API-Key": pipeline.get_api_key()})


def test_invalid_asset_history():
    # Non-existent asset ID
    res = client.get("/api/assets/UNKNOWN_COIN_999/history")
    assert res.status_code == 404
    assert "not found" in res.json()["detail"].lower()


def test_invalid_asset_backtest():
    res = client.get("/api/backtest/UNKNOWN_COIN_999")
    assert res.status_code == 404


def test_empty_asset_add_rejected():
    # Pydantic schema validation failure (missing required symbol field)
    res = client.post("/api/assets", json={"id": "   ", "name": "Empty"})
    assert res.status_code == 422


def test_asset_ids_that_cannot_be_file_names_are_rejected():
    # The id becomes part of file names: path characters and empty ids are refused before the registry is touched
    for bad in ("   ", "../EVIL", "A/B", "BTC.USD", "X" * 30):
        res = client.post("/api/assets", json={"id": bad, "name": "Bad", "symbol": "BAD"}, params={"auto_calibrate": False})
        assert res.status_code == 422, bad


def test_duplicate_asset_add_rejected():
    res = client.post("/api/assets", json={"id": "BTC", "name": "Bitcoin Duplicate", "symbol": "BTC-USD"})
    assert res.status_code == 400
    assert "already exists" in res.json()["detail"].lower()


def test_remove_invalid_asset_404():
    res = client.delete("/api/assets/NON_EXISTENT_ASSET_XYZ")
    assert res.status_code == 404


def test_settings_partial_update():
    res = client.post("/api/settings", json={"capital": 2500.0})
    assert res.status_code == 200
    assert res.json()["settings"]["capital"] == 2500.0

    # Clean up
    client.post("/api/settings", json={"capital": 1000.0})


def test_data_engine_unknown_asset():
    engine = DataEngine()
    with pytest.raises(ValueError) as exc_info:
        engine.get_asset_data("TOTALLY_UNKNOWN_ASSET_XYZ")
    assert "Could not retrieve sufficient OHLCV data" in str(exc_info.value)


def test_settings_reject_impossible_values_and_ignore_cleared_fields():
    """A cleared number field arrives as null: it must not overwrite the saved value (it used to be stored as None
    and broke the MATLAB settings file). Impossible values are refused before they reach the engine."""
    before = client.get("/api/settings").json()["settings"]
    assert client.post("/api/settings", json={"default_leverage": 0}).status_code == 422
    assert client.post("/api/settings", json={"capital": -5}).status_code == 422
    assert client.post("/api/settings", json={"auto_run_time": "25:99"}).status_code == 422
    assert client.post("/api/settings", json={"trade_monitor_interval_minutes": 0}).status_code == 422
    res = client.post("/api/settings", json={"capital": None})
    assert res.status_code == 200
    assert res.json()["settings"]["capital"] == before["capital"]
