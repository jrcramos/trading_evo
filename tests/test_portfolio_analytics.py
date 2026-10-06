"""
Unit tests for core/portfolio_analytics.py
Validates Sharpe, Sortino, Drawdown, Profit Factor, Expectancy,
Active Mark-to-Market evaluations, and Equity series calculations.
"""

from pathlib import Path
import sys
import pytest

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from core.portfolio_analytics import (
    calculate_risk_metrics,
    evaluate_active_positions,
    build_portfolio_equity_series,
    get_asset_attribution,
    get_full_performance_dashboard_data,
)


def test_calculate_risk_metrics_basic():
    # 3 wins (+5%, +10%, +15%), 1 loss (-5%)
    pnl = [5.0, 10.0, -5.0, 15.0]
    metrics = calculate_risk_metrics(pnl)

    assert metrics["total_trades"] == 4
    assert metrics["winning_trades"] == 3
    assert metrics["losing_trades"] == 1
    assert metrics["win_rate"] == 75.0
    # Gross profit = 30, gross loss = 5 -> PF = 6.0
    assert metrics["profit_factor"] == 6.0
    assert metrics["avg_win_pct"] == 10.0
    assert metrics["avg_loss_pct"] == 5.0
    assert metrics["payoff_ratio"] == 2.0
    assert metrics["sharpe_ratio"] > 0
    assert metrics["sortino_ratio"] > 0
    assert metrics["max_drawdown_pct"] > 0


def test_calculate_risk_metrics_empty():
    metrics = calculate_risk_metrics([])
    assert metrics["total_trades"] == 0
    assert metrics["profit_factor"] == 0.0
    assert metrics["win_rate"] == 0.0
    assert metrics["sharpe_ratio"] == 0.0


def test_evaluate_active_positions_long_in_profit():
    records = [
        {
            "id": "BTC_test_1",
            "asset_id": "BTC",
            "direction": "LONG",
            "outcome": "ACTIVE",
            "entry_price": 60000.0,
            "take_profit": 66000.0,
            "stop_loss": 57000.0,
            "date": "2026-09-01",
            "status": "ACTIVE_TRADE",
            "kelly_sizing": {"recommended_position_usd": 2500.0, "effective_leverage": 4},   # $10,000 notional
        }
    ]
    # Current price is 63000 (+5%)
    live_prices = {"BTC": 63000.0}
    active = evaluate_active_positions(records, live_prices, default_capital_per_trade=10000.0)

    assert len(active) == 1
    pos = active[0]
    assert pos["asset_id"] == "BTC"
    assert pos["direction"] == "LONG"
    assert pos["unrealized_pct"] == 5.0
    assert pos["unrealized_dollar"] == 500.0
    # Range is 57000 to 66000 (9000). Current 63000 is (63000-57000)/9000 = 66.7%
    assert 66.0 <= pos["gauge_pct"] <= 67.0


def test_evaluate_active_positions_short_in_profit():
    records = [
        {
            "id": "ETH_test_1",
            "asset_id": "ETH",
            "direction": "SHORT",
            "outcome": "ACTIVE",
            "entry_price": 3000.0,
            "take_profit": 2700.0,
            "stop_loss": 3150.0,
            "date": "2026-09-01",
            "status": "ACTIVE_TRADE",
            "kelly_sizing": {"recommended_position_usd": 2500.0, "effective_leverage": 4},   # $10,000 notional
        }
    ]
    # Price dropped to 2850 (+5% for short)
    live_prices = {"ETH": 2850.0}
    active = evaluate_active_positions(records, live_prices, default_capital_per_trade=10000.0)

    assert len(active) == 1
    pos = active[0]
    assert pos["asset_id"] == "ETH"
    assert pos["direction"] == "SHORT"
    assert pos["unrealized_pct"] == 5.0
    assert pos["unrealized_dollar"] == 500.0


def test_evaluate_multiple_active_positions_same_asset():
    records = [
        {
            "id": "GOOGL_trade_1",
            "asset_id": "GOOGL",
            "direction": "LONG",
            "outcome": "ACTIVE",
            "entry_price": 343.92,
            "take_profit": 361.87,
            "stop_loss": 314.72,
            "date": "2026-09-27",
            "status": "ACTIVE_TRADE",
        },
        {
            "id": "GOOGL_trade_2",
            "asset_id": "GOOGL",
            "direction": "LONG",
            "outcome": "ACTIVE",
            "entry_price": 345.51,
            "take_profit": 363.90,
            "stop_loss": 316.91,
            "date": "2026-09-25",
            "status": "ACTIVE_TRADE",
        },
    ]
    live_prices = {"GOOGL": 343.92}
    active = evaluate_active_positions(records, live_prices, default_capital_per_trade=1000.0)
    assert len(active) == 2
    prices = [p["entry_price"] for p in active]
    assert 343.92 in prices
    assert 345.51 in prices


def test_build_portfolio_equity_series():
    closed_trades = [
        {"date": "2026-01-01", "pnl_pct": 5.0, "dollar_pnl": 500.0, "asset_id": "BTC"},
        {"date": "2026-01-02", "pnl_pct": 10.0, "dollar_pnl": 1000.0, "asset_id": "ETH"},
        {"date": "2026-01-03", "pnl_pct": -3.0, "dollar_pnl": -300.0, "asset_id": "NVDA"},
    ]
    res = build_portfolio_equity_series(closed_trades, initial_capital=10000.0, timeframe="ALL")

    assert len(res["dates"]) == 3
    assert res["equity"][0] == 10500.0
    assert res["equity"][1] == 11500.0
    assert res["equity"][2] == 11200.0
    assert res["current_equity"] == 11200.0
    assert res["total_dollar_gain"] == 1200.0
    assert len(res["drawdown"]) == 3


def test_asset_attribution():
    closed_trades = [
        {"asset_id": "BTC", "pnl_pct": 5.0, "dollar_pnl": 500.0},
        {"asset_id": "BTC", "pnl_pct": 3.0, "dollar_pnl": 300.0},
        {"asset_id": "ETH", "pnl_pct": -2.0, "dollar_pnl": -200.0},
    ]
    attribution = get_asset_attribution(closed_trades)
    assert len(attribution) == 2
    btc = next(a for a in attribution if a["asset_id"] == "BTC")
    assert btc["trades"] == 2
    assert btc["wins"] == 2
    assert btc["total_dollar_pnl"] == 800.0


def test_multi_asset_benchmarks():
    closed_trades = [
        {"date": "2024-01-02", "pnl_pct": 5.0, "dollar_pnl": 500.0, "asset_id": "BTC"},
        {"date": "2024-01-03", "pnl_pct": 2.0, "dollar_pnl": 200.0, "asset_id": "ETH"},
    ]
    res = build_portfolio_equity_series(closed_trades, initial_capital=10000.0)
    assert "benchmarks" in res
    benchmarks = res["benchmarks"]
    assert "BTC" in benchmarks
    assert "SP500" in benchmarks
    assert "ETH" in benchmarks
    assert "NVDA" in benchmarks

    btc_bm = benchmarks["BTC"]
    assert btc_bm["id"] == "BTC"
    assert btc_bm["name"] == "Bitcoin"
    assert len(btc_bm["series"]) == len(res["dates"])
    assert "latest_return_pct" in btc_bm



def test_a_trade_with_no_recorded_size_is_sized_so_a_stop_out_costs_two_percent_of_capital():
    rec = {"id": "legacy", "asset_id": "ETH", "direction": "SHORT", "outcome": "ACTIVE", "entry_price": 3000.0,
           "take_profit": 2700.0, "stop_loss": 3150.0, "date": "2026-09-01", "status": "ACTIVE_TRADE"}
    pos = evaluate_active_positions([rec], {"ETH": 3150.0})[0]          # price at the stop
    assert pos["unrealized_pct"] == -5.0
    assert pos["unrealized_dollar"] == pytest.approx(-20.0)              # 2% of the $1,000 default capital
    assert pos["position_size_usd"] == pytest.approx(400.0)


def test_kpis_and_equity_curve_use_the_same_dollars():
    trades = [
        {"asset_id": "ETH", "direction": "LONG", "outcome": "WIN", "pnl_pct": 5.0, "dollar_pnl": 50.0,
         "date": "2026-09-01", "exit_date": "2026-09-05", "status": "CLOSED_WIN"},
        {"asset_id": "BTC", "direction": "SHORT", "outcome": "LOSS", "pnl_pct": -10.0, "dollar_pnl": -100.0,
         "date": "2026-09-02", "exit_date": "2026-09-08", "status": "CLOSED_LOSS"},
    ]
    d = get_full_performance_dashboard_data(trades, {}, initial_capital=1000.0, timeframe="ALL")
    assert d["kpis"]["total_realized_dollar"] == -50.0
    assert d["equity_curve"]["current_equity"] == 950.0                  # not rescaled by capital / 10000
    assert d["kpis"]["total_portfolio_value"] == 950.0                   # capital + realized + floating (none open)
    # account drawdown: 1050 peak -> 950 = 9.52%, the same figure the chart's underwater curve ends on
    assert d["kpis"]["max_drawdown_pct"] == pytest.approx(9.52, abs=0.01)
    assert min(d["equity_curve"]["drawdown"]) == pytest.approx(-9.52, abs=0.01)
    attr = {a["asset_id"]: a["total_dollar_pnl"] for a in d["asset_attribution"]}
    assert attr == {"ETH": 50.0, "BTC": -100.0}


def test_time_under_water_counts_calendar_days_below_the_previous_peak():
    from core.portfolio_analytics import time_under_water
    dates = ["2026-09-01", "2026-09-03", "2026-09-10", "2026-09-20", "2026-09-25"]
    eq = [1000.0, 1100.0, 1050.0, 1090.0, 1120.0]        # peak 09-03, below it until 09-25 makes a new high
    assert time_under_water(dates, eq) == {"current_days_under_water": 0, "longest_days_under_water": 17}
    assert time_under_water(dates[:4], eq[:4])["current_days_under_water"] == 17
    assert time_under_water([], []) == {"current_days_under_water": 0, "longest_days_under_water": 0}
