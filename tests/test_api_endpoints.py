"""
Integration and regression tests for FastAPI REST endpoints.
Tests status, live pricing, historical explorers, settings, and backtest endpoints.
"""

from pathlib import Path
import sys
import pytest

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from fastapi.testclient import TestClient
from api.app import app

client = TestClient(app)


def test_api_status():
    response = client.get("/api/status")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ONLINE"
    assert "MATLAB R2025b" in data["engine"]
    assert data["tracked_assets_count"] >= 7
    assert data["models_cached"] > 0


def test_api_assets_list():
    response = client.get("/api/assets")
    assert response.status_code == 200
    data = response.json()
    assert "assets" in data
    assert len(data["assets"]) >= 7

    # Check that BTC has market summary and loaded signal
    btc = next((a for a in data["assets"] if a["id"] == "BTC"), None)
    assert btc is not None
    assert "market" in btc
    assert "last_signal" in btc
    assert btc["last_signal"]["direction"] in ["LONG", "SHORT", "ABSTAIN"]


def test_api_live_prices():
    response = client.get("/api/live-prices")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert "board" in data
    assert len(data["board"]) >= 7
    for item in data["board"]:
        assert "price" in item
        assert "change_24h_pct" in item
        assert "symbol" in item


def test_api_asset_history_timeframes():
    # 30d timeframe
    res30 = client.get("/api/assets/BTC/history?timeframe=30d")
    assert res30.status_code == 200
    d30 = res30.json()["history"]
    assert d30["asset_id"] == "BTC"
    assert len(d30["close"]) > 0
    assert len(d30["dates"]) == len(d30["close"])

    # 7d timeframe
    res7 = client.get("/api/assets/BTC/history?timeframe=7d")
    assert res7.status_code == 200
    d7 = res7.json()["history"]
    assert len(d7["close"]) > 0

    # 1d timeframe
    res1 = client.get("/api/assets/BTC/history?timeframe=1d")
    assert res1.status_code == 200
    d1 = res1.json()["history"]
    assert len(d1["close"]) > 0


def test_api_backtest_btc():
    response = client.post("/api/backtest/BTC?force_rerun=false")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert "backtest" in data
    bt = data["backtest"]
    assert bt["asset_id"] == "BTC"
    assert bt["win_rate_pct"] > 50.0
    assert bt["profit_factor"] > 1.0
    assert "equity_curve" in bt
    assert len(bt["equity_curve"]) > 0

    # Test GET cached backtest for BTC and MSTR
    for a in ["BTC", "MSTR"]:
        get_res = client.get(f"/api/backtest/{a}")
        assert get_res.status_code == 200
        get_data = get_res.json()
        assert get_data["success"] is True
        assert get_data["backtest"]["asset_id"] == a
        assert len(get_data["backtest"]["equity_curve"]) > 0


def test_api_settings_lifecycle():
    # GET settings
    get_res = client.get("/api/settings")
    assert get_res.status_code == 200
    initial_settings = get_res.json()["settings"]
    orig_cap = initial_settings.get("capital", 1000.0)

    # POST update settings
    post_res = client.post("/api/settings", json={"capital": 1500.0, "default_leverage": 4.0})
    assert post_res.status_code == 200
    updated = post_res.json()["settings"]
    assert updated["capital"] == 1500.0
    assert updated["default_leverage"] == 4.0

    # Revert
    client.post("/api/settings", json={"capital": orig_cap})


def test_api_journal():
    response = client.get("/api/journal?limit=10")
    assert response.status_code == 200
    data = response.json()
    assert "records" in data
    assert "count" in data


def test_api_serve_ui():
    response = client.get("/")
    assert response.status_code == 200
    assert "OmniKNN" in response.text
    assert "<!DOCTYPE html>" in response.text


if __name__ == "__main__":
    test_api_status()
    test_api_assets_list()
    test_api_live_prices()
    test_api_asset_history_timeframes()
    test_api_backtest_btc()
    test_api_settings_lifecycle()
    test_api_journal()
    test_api_serve_ui()
    print("ALL API ENDPOINT TESTS PASSED!")
