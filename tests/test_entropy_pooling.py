"""Unit tests for core/entropy_pooling.py (Manuel Polley / ECB, 2026)."""
import numpy as np
import pytest
from core.entropy_pooling import entropy_pool_analogs


def test_entropy_pooling_uniform_prior_and_quantiles():
    np.random.seed(42)
    K, H = 25, 21
    trajectories = np.random.randn(H, K) * 0.02

    # Without views, returns prior weights (1/K)
    p_tilde, q = entropy_pool_analogs(trajectories, [], [])
    assert len(p_tilde) == K
    assert np.isclose(np.sum(p_tilde), 1.0)
    assert q.shape == (H, 5)
    # Quantiles must be monotonically increasing at each step
    for t in range(H):
        assert q[t, 0] <= q[t, 1] <= q[t, 2] <= q[t, 3] <= q[t, 4]


def test_entropy_pooling_view_satisfaction():
    np.random.seed(42)
    K, H = 30, 21
    trajectories = np.random.randn(H, K) * 0.05

    view_horizons = [5, 10, 21]
    view_targets = [0.02, 0.04, 0.08]

    p_tilde, q = entropy_pool_analogs(trajectories, view_horizons, view_targets)
    assert np.isclose(np.sum(p_tilde), 1.0)
    assert np.all(p_tilde >= 0.0)

    # Check that expectations of twisted probabilities closely match views
    for h, tgt in zip(view_horizons, view_targets):
        step_returns = trajectories[h - 1, :]
        realized_exp = np.sum(p_tilde * step_returns)
        # Should be within tight optimization tolerance
        assert abs(realized_exp - tgt) < 0.025


def test_entropy_pooling_transposed_input():
    np.random.seed(42)
    K, H = 20, 21
    # Pass [K, H]
    trajs = np.random.randn(K, H) * 0.03
    p_tilde, q = entropy_pool_analogs(trajs, [21], [0.05])
    assert len(p_tilde) == K
    assert q.shape == (H, 5)
