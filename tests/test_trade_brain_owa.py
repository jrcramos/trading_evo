"""Unit tests for TradeBrain OWA-SSD optimization (Francesco Cesarone / Roma Tre, 2026)."""
import numpy as np
import pandas as pd
import pytest
from core.trade_brain import BrainConfig, TradeBrain, solve_owa_ssd_weights


def test_solve_owa_ssd_weights():
    np.random.seed(42)
    T, N = 63, 4
    win_ret = np.random.randn(T, N) * 0.01 + 0.0005
    bench_ret = win_ret.mean(axis=1)

    weights = solve_owa_ssd_weights(win_ret, bench_ret, max_weight=0.50)
    assert len(weights) == N
    assert np.all(weights >= -1e-6)
    assert np.all(weights <= 0.50 + 1e-6)
    assert np.isclose(np.sum(weights), 1.0, atol=1e-3)


def test_trade_brain_with_owa_ssd_config():
    dates = pd.date_range("2024-01-01", periods=150, freq="B")
    np.random.seed(123)
    p1 = 100 * np.exp(np.cumsum(np.random.randn(150) * 0.01))
    p2 = 100 * np.exp(np.cumsum(np.random.randn(150) * 0.015))
    close = pd.DataFrame({"STOCK1": p1, "STOCK2": p2}, index=dates)

    cfg = BrainConfig(target_vol=0.10, vol_lookback=40, owa_ssd=True)
    brain = TradeBrain(classes={"STOCK1": "stock", "STOCK2": "stock"}, cfg=cfg)

    weights = brain.target_weights(close)
    assert isinstance(weights, pd.DataFrame)
    assert weights.shape == close.shape
    assert np.all(weights.values >= -1e-6)
    # Gross leverage should not exceed max_gross
    gross = weights.abs().sum(axis=1)
    assert (gross <= 1.0 + 1e-6).all()


def test_solve_turnover_regularized_owa_ssd():
    from core.trade_brain import solve_turnover_regularized_owa_ssd
    np.random.seed(42)
    T, N = 63, 4
    win_ret = np.random.randn(T, N) * 0.01 + 0.0005
    bench_ret = win_ret[:, 0]
    prev_w = np.array([0.40, 0.20, 0.20, 0.20])

    # With positive turnover penalty, new weights must stay closer to prev_w
    w_unreg = solve_owa_ssd_weights(win_ret, bench_ret, max_weight=0.50)
    w_reg = solve_turnover_regularized_owa_ssd(win_ret, bench_ret, prev_w, gamma_turnover=0.08, max_weight=0.50)

    turnover_unreg = 0.5 * np.sum(np.abs(w_unreg - prev_w))
    turnover_reg = 0.5 * np.sum(np.abs(w_reg - prev_w))

    assert turnover_reg <= turnover_unreg + 1e-6
    assert np.all(w_reg >= -1e-6)
    assert np.isclose(np.sum(w_reg), 1.0, atol=1e-3)


def test_trade_brain_no_trade_buffer():
    dates = pd.date_range("2024-01-01", periods=150, freq="B")
    np.random.seed(123)
    p1 = 100 * np.exp(np.cumsum(np.random.randn(150) * 0.01))
    p2 = 100 * np.exp(np.cumsum(np.random.randn(150) * 0.015))
    close = pd.DataFrame({"STOCK1": p1, "STOCK2": p2}, index=dates)

    cfg = BrainConfig(target_vol=0.10, vol_lookback=40, owa_ssd=True, no_trade_buffer=0.03)
    brain = TradeBrain(classes={"STOCK1": "stock", "STOCK2": "stock"}, cfg=cfg)

    weights = brain.target_weights(close)
    assert isinstance(weights, pd.DataFrame)
    assert weights.shape == close.shape
    assert (weights.abs().sum(axis=1) <= 1.0 + 1e-6).all()


