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
from api.app import app, pipeline

client = TestClient(app, headers={"X-API-Key": pipeline.get_api_key()})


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

    # Test GET cached backtest for BTC and NVDA
    for a in ["BTC", "NVDA"]:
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


def test_api_code_status_and_one_assets_card():
    # the page's "code was updated, restart" notice reads this
    st = client.get("/api/system/code-status").json()
    assert {"started_at", "stale", "changed", "n_changed", "changed_at"} <= set(st)
    # the Market Matrix redraws one card right after its module is switched
    assert client.get("/api/assets/NOPE/signal").status_code == 404
    one = client.get("/api/assets/GOLD/signal")
    assert one.status_code == 200 and one.json()["id"] == "GOLD" and "last_signal" in one.json()


def test_api_restart_refused_while_a_run_is_in_progress(monkeypatch):
    # never restarts here (that would end the test process): only the refusal is checked
    import core.job_manager as jm

    class Busy:
        status = "RUNNING"

    class Manager:
        def get_active_job(self):
            return Busy()

    monkeypatch.setattr(jm, "get_job_manager", lambda: Manager())
    res = client.post("/api/system/restart")
    assert res.status_code == 409 and "run is in progress" in res.json()["detail"]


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


def test_api_performance_dashboard():
    response = client.get("/api/performance")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert "kpis" in data
    assert "active_positions" in data
    assert "equity_curve" in data
    assert "asset_attribution" in data
    assert "direction_breakdown" in data
    assert "sharpe_ratio" in data["kpis"]
    assert "profit_factor" in data["kpis"]
    assert "equity" in data["equity_curve"]
    assert "benchmarks" in data["equity_curve"]


def test_api_scheduler_status():
    response = client.get("/api/scheduler/status")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert "scheduler" in data
    sched = data["scheduler"]
    assert "scheduler_active" in sched
    assert "auto_run_enabled" in sched
    assert "scheduled_time_utc" in sched

    # Check that /api/status also contains scheduler metadata
    status_res = client.get("/api/status")
    assert status_res.status_code == 200
    assert "scheduler" in status_res.json()


def test_api_jobs_active_and_dismiss():
    response = client.get("/api/jobs/active")
    assert response.status_code == 200
    data = response.json()
    assert "active" in data

    dismiss_res = client.post("/api/jobs/dismiss")
    assert dismiss_res.status_code == 200
    assert dismiss_res.json()["success"] is True


def test_api_journal_reconcile():
    response = client.post("/api/journal/reconcile")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert "reconciled_count" in data


def test_api_active_signals_webhook_setting():
    hook_url = "https://discord.com/api/webhooks/test/active123"
    res = client.post("/api/settings", json={"discord_active_signals_webhook_url": hook_url, "auto_run_enabled": True, "auto_run_time": "19:30"})
    assert res.status_code == 200
    settings = res.json()["settings"]
    assert settings["discord_active_signals_webhook_url"] == hook_url
    assert settings["auto_run_enabled"] is True
    assert settings["auto_run_time"] == "19:30"

    # Clean up
    client.post("/api/settings", json={"discord_active_signals_webhook_url": "", "auto_run_enabled": False, "auto_run_time": "18:00"})


if __name__ == "__main__":
    test_api_status()
    test_api_assets_list()
    test_api_live_prices()
    test_api_asset_history_timeframes()
    test_api_backtest_btc()
    test_api_settings_lifecycle()
    test_api_journal()
    test_api_performance_dashboard()
    test_api_scheduler_status()
    test_api_jobs_active_and_dismiss()
    test_api_journal_reconcile()
    test_api_active_signals_webhook_setting()
    test_api_serve_ui()
    print("ALL API ENDPOINT TESTS PASSED!")
