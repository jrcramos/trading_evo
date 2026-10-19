"""
Unit Tests for MathWorks Finance Conference 2026 Novel Innovations
Covers:
  - Chance-Constrained Intra-Trade Sizing (Peña-Ordieres 2026)
  - Bayesian Drift Posterior (Hierarchical Base-Rate Prior)
  - Volatility-Regime Conditioned Beta Drift Prior (Idea 8)
  - Minnesota Volatility Shrinkage (Doan-Litterman-Sims)
  - Empirical Bayes Cross-Asset Win-Rate Shrinkage (James-Stein)
  - Path-Dependent Barrier Optimizer
  - Asymmetric Short Convexity Sizing
  - Conformal Non-Conformity Gating (Vovk / Shafer 2005)
  - Asymmetric Skew-Target Take-Profit Expansion (Idea 12)
  - Rolling Brier Calibration Ensemble Weighting (Idea 9)
  - Systemic Absorption Ratio (Idea 15 / Kritzman 2011)
  - Turnover-Regularized OWA-SSD with MDR Tilt (Ideas 14 & 15)
"""

import numpy as np
import pytest

from core.trend_sizing import (
    chance_constrained_sizing,
    bayesian_drift_posterior,
    regime_conditioned_drift_posterior,
    minnesota_volatility_shrinkage,
    empirical_bayes_shrinkage,
    optimize_path_dependent_barriers,
    asymmetric_short_convexity_sizing,
    conformal_non_conformity_gate,
    asymmetric_skew_take_profit_barrier,
    rolling_brier_ensemble_weights,
)
from core.trade_brain import (
    compute_systemic_absorption_ratio,
    solve_mdr_turnover_regularized_owa_ssd,
    solve_turnover_regularized_owa_ssd,
)


def test_chance_constrained_sizing():
    np.random.seed(42)
    H_steps, K = 21, 30
    trajs = np.random.randn(H_steps, K) * 0.02
    # Ensure some drawdown
    trajs[:10, :] -= 0.03

    res_long = chance_constrained_sizing(trajs, "LONG", leverage=4.0, base_margin=0.30, dd_limit=0.05, alpha_risk=0.10)
    assert "margin" in res_long
    assert res_long["margin"] > 0.0
    assert res_long["margin"] <= 0.45

    res_short = chance_constrained_sizing(trajs, "SHORT", leverage=4.0, base_margin=0.30, dd_limit=0.05, alpha_risk=0.10)
    assert "margin" in res_short
    assert res_short["margin"] > 0.0

    res_neutral = chance_constrained_sizing(trajs, "ABSTAIN", leverage=4.0)
    assert res_neutral["margin"] == 0.0


def test_bayesian_drift_posterior():
    # 15 up out of 30, base rate 0.55, prior weight 15
    res = bayesian_drift_posterior(k_up=15, total_votes=30, historical_base_rate=0.55, prior_weight=15.0)
    assert res["action"] in ("LONG", "SHORT", "FLAT")
    assert 0.0 < res["p_up_post"] < 1.0
    # Because of positive drift prior, p_up_post should be > 0.50 even if raw votes are 50%
    assert res["p_up_post"] > 0.50


def test_regime_conditioned_drift_posterior():
    np.random.seed(101)
    hist_vols = np.random.uniform(0.01, 0.05, 100)

    # In low-vol regime (0.012), base rate should be low_vol (0.65)
    res_low = regime_conditioned_drift_posterior(
        k_up=15, total_votes=30, current_volatility=0.012, historical_volatilities=hist_vols
    )
    assert res_low["vol_regime"] == "low_vol"
    assert res_low["base_rate"] == 0.65
    assert res_low["p_up_post"] >= 0.52
    assert res_low["action"] == "LONG"

    # In high-vol crisis regime (0.048), base rate should be high_vol (0.45)
    res_high = regime_conditioned_drift_posterior(
        k_up=15, total_votes=30, current_volatility=0.048, historical_volatilities=hist_vols
    )
    assert res_high["vol_regime"] == "high_vol"
    assert res_high["base_rate"] == 0.45
    assert res_high["p_up_post"] < 0.50


def test_minnesota_volatility_shrinkage():
    analog_sig = 0.08
    baseline_sig = 0.02
    shrunk = minnesota_volatility_shrinkage(analog_sig, baseline_sig, prior_weight=0.35)
    assert baseline_sig < shrunk < analog_sig


def test_empirical_bayes_shrinkage():
    res = empirical_bayes_shrinkage(asset_win_rate=0.75, asset_trades_count=10, cross_asset_mean_win_rate=0.56)
    assert "shrunk_win_rate" in res
    # With small n=10, 75% should be shrunk towards 56%
    assert 0.56 < res["shrunk_win_rate"] < 0.75


def test_optimize_path_dependent_barriers():
    np.random.seed(42)
    H_steps, K = 21, 30
    trajs = np.random.randn(H_steps, K) * 0.02 + 0.01

    res = optimize_path_dependent_barriers(trajs, direction=1, sigma_21=0.04)
    assert res["optimized"] is True
    assert res["tp_dist"] >= 0.025
    assert res["sl_dist"] >= 0.02
    assert res["reward_to_risk"] > 0.0


def test_asymmetric_short_convexity_sizing():
    np.random.seed(42)
    H_steps, K = 21, 30
    # Simulate upward squeeze paths
    trajs = np.random.exponential(scale=0.05, size=(H_steps, K))

    res_short = asymmetric_short_convexity_sizing(base_margin=0.30, direction="SHORT", analog_trajectories=trajs)
    assert res_short["margin"] <= 0.30
    assert res_short["squeeze_skew"] > 0.0
    assert res_short["penalty_factor"] < 1.0

    res_long = asymmetric_short_convexity_sizing(base_margin=0.30, direction="LONG", analog_trajectories=trajs)
    assert res_long["margin"] == 0.30


def test_conformal_non_conformity_gate():
    calib = np.array([0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75])
    # Very poor match quality -> ABSTAIN
    alien_corrs = np.array([0.10, 0.12, 0.15])
    res_alien = conformal_non_conformity_gate(alien_corrs, calib, abstain_quantile=0.15)
    assert res_alien["action"] == "ABSTAIN"
    assert res_alien["is_alien"] is True

    # High match quality -> PASS
    good_corrs = np.array([0.65, 0.68, 0.72])
    res_good = conformal_non_conformity_gate(good_corrs, calib, abstain_quantile=0.15)
    assert res_good["action"] == "PASS"
    assert res_good["is_alien"] is False


def test_asymmetric_skew_take_profit_barrier():
    np.random.seed(42)
    H_steps, K = 21, 40
    # Positively skewed forward distribution
    trajs = np.random.exponential(scale=0.04, size=(H_steps, K))

    res_long = asymmetric_skew_take_profit_barrier(direction=1, analog_trajectories=trajs, sigma_21=0.03)
    assert res_long["skewness"] > 0.80
    assert res_long["expanded"] is True
    assert res_long["tp_barrier"] >= 2.5 * 0.03

    # For SHORT, should not expand
    res_short = asymmetric_skew_take_profit_barrier(direction=-1, analog_trajectories=trajs, sigma_21=0.03)
    assert res_short["expanded"] is False
    assert res_short["tp_barrier"] == pytest.approx(max(1.5 * 0.03, 0.03))


def test_rolling_brier_ensemble_weights():
    initial_errors = np.array([0.25, 0.25, 0.25])
    # Model 1 predicts 0.90, Model 2 predicts 0.50, Model 3 predicts 0.10, Actual outcome is 1.0 (UP)
    probs = np.array([0.90, 0.50, 0.10])
    weights, updated_brier = rolling_brier_ensemble_weights(
        initial_errors, half_life_discount=0.80, recent_forecast_probs=probs, realized_outcome=1.0
    )
    assert len(weights) == 3
    assert np.isclose(np.sum(weights), 1.0)
    # Model 1 was accurate -> lowest Brier error -> highest ensemble weight
    assert weights[0] > weights[1] > weights[2]


def test_compute_systemic_absorption_ratio():
    np.random.seed(42)
    T, N = 63, 5
    # Highly correlated market
    shared_factor = np.random.randn(T, 1)
    returns = shared_factor + np.random.randn(T, N) * 0.1
    ratio = compute_systemic_absorption_ratio(returns, top_k_eigenvalues=2)
    # Should explain majority of variance
    assert ratio > 0.60
    assert ratio <= 1.0


def test_solve_mdr_turnover_regularized_owa_ssd():
    np.random.seed(42)
    T, N = 63, 4
    win_ret = np.random.randn(T, N) * 0.01 + 0.0005
    bench_ret = win_ret[:, 0]
    prev_w = np.array([0.25, 0.25, 0.25, 0.25])

    weights = solve_mdr_turnover_regularized_owa_ssd(
        win_ret, bench_ret, prev_w, gamma_turnover=0.03, max_weight=0.50, mdr_tilt_weight=0.30
    )
    assert len(weights) == N
    assert np.all(weights >= -1e-6)
    assert np.all(weights <= 0.50 + 1e-6)
    assert np.sum(weights) <= 1.0 + 1e-3
