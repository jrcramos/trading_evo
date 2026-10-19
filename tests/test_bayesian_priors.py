"""
Unit tests for Bayesian Prior enhancements in OmniKNN:
  - Beta-Binomial Drift Prior (bayesian_drift_posterior)
  - Minnesota-Style Volatility Prior Shrinkage (minnesota_volatility_shrinkage)
  - Empirical Bayes (James-Stein) Shrinkage for Kelly Sizing (empirical_bayes_shrinkage)
"""

import pytest
import numpy as np
from core.trend_sizing import (
    bayesian_drift_posterior,
    minnesota_volatility_shrinkage,
    empirical_bayes_shrinkage,
)


def test_bayesian_drift_posterior_long():
    # 22 positive votes out of 30 with 58% base rate -> strong Long
    res = bayesian_drift_posterior(k_up=22, total_votes=30, historical_base_rate=0.58, prior_weight=15.0)
    assert res["action"] == "LONG"
    assert res["p_up_post"] > 0.60
    assert res["raw_consensus"] > 0.70


def test_bayesian_drift_posterior_prevents_bleeding_counter_trend_short():
    # 13 positive votes out of 30 (43.3% raw votes up, so naive vote would say SHORT)
    # But in an asset with a strong 65% secular upward drift prior:
    res = bayesian_drift_posterior(k_up=13, total_votes=30, historical_base_rate=0.65, prior_weight=15.0)
    # The posterior belief is pulled up to: (13 + 15*0.65) / 45 = (13 + 9.75) / 45 = 0.5055
    # The Bayesian rule refuses to take a counter-trend short (action is LONG or FLAT, NOT SHORT)
    assert res["action"] != "SHORT"
    assert res["p_up_post"] > 0.48


def test_bayesian_drift_posterior_allows_conviction_short():
    # Only 3 positive votes out of 30 (90% short agreement)
    res = bayesian_drift_posterior(k_up=3, total_votes=30, historical_base_rate=0.60, prior_weight=15.0)
    # Posterior is: (3 + 9) / 45 = 12 / 45 = 0.2667 <= 0.44 -> strong SHORT permitted
    assert res["action"] == "SHORT"
    assert res["p_up_post"] < 0.35


def test_minnesota_volatility_shrinkage():
    # Analog dispersion has an extreme spike (e.g. 0.15) due to an outlier neighbor
    # Historical unconditional 21-day baseline is 0.05
    analog_sigma = 0.15
    baseline_sigma = 0.05
    w_prior = 0.40

    shrunk_sigma = minnesota_volatility_shrinkage(analog_sigma, baseline_sigma, prior_weight=w_prior)
    
    # Expected variance: 0.60 * 0.15^2 + 0.40 * 0.05^2 = 0.60 * 0.0225 + 0.40 * 0.0025 = 0.0135 + 0.0010 = 0.0145
    # Expected std: sqrt(0.0145) = 0.1204
    assert baseline_sigma < shrunk_sigma < analog_sigma
    assert np.isclose(shrunk_sigma, np.sqrt(0.60 * 0.15**2 + 0.40 * 0.05**2), atol=1e-4)


def test_empirical_bayes_shrinkage_sample_size_dynamics():
    # Asset A has small sample size (n=6) with a lucky 83.3% win rate
    res_small = empirical_bayes_shrinkage(asset_win_rate=0.833, asset_trades_count=6, cross_asset_mean_win_rate=0.56)
    # Asset B has large sample size (n=80) with 83.3% win rate
    res_large = empirical_bayes_shrinkage(asset_win_rate=0.833, asset_trades_count=80, cross_asset_mean_win_rate=0.56)

    # Small sample must shrink significantly toward grand mean
    assert res_small["shrinkage_factor"] > res_large["shrinkage_factor"]
    assert res_small["shrunk_win_rate"] < res_large["shrunk_win_rate"]
    assert res_small["shrunk_win_rate"] < 0.75  # Clamped down from 83.3%
    assert res_large["shrunk_win_rate"] > 0.75  # Real track record respected


def test_optimize_path_dependent_barriers():
    from core.trend_sizing import optimize_path_dependent_barriers
    np.random.seed(42)
    # 21 steps x 25 analog trajectories
    H, K = 21, 25
    trajs = np.cumsum(np.random.randn(H, K) * 0.005 + 0.001, axis=0) # Upward trending paths
    res = optimize_path_dependent_barriers(trajectories=trajs, direction=1, sigma_21=0.04)

    assert res["optimized"] is True
    assert res["tp_dist"] > 0.02
    assert res["sl_dist"] > 0.02
    assert res["reward_to_risk"] >= 1.0


def test_asymmetric_short_convexity_sizing():
    from core.trend_sizing import asymmetric_short_convexity_sizing
    np.random.seed(42)
    # Long trade is not penalized
    res_long = asymmetric_short_convexity_sizing(base_margin=0.30, direction="LONG", analog_trajectories=np.random.randn(21, 20)*0.01)
    assert res_long["margin"] == 0.30
    assert res_long["constrained"] is False

    # Short trade where analogs have massive upside excursions (short squeeze risk)
    trajs = np.random.randn(21, 25) * 0.01
    trajs[-1, :5] = 0.25 # 5 massive upside outliers (+25%)
    res_short = asymmetric_short_convexity_sizing(base_margin=0.30, direction="SHORT", analog_trajectories=trajs, gamma_squeeze=0.50)
    assert res_short["margin"] < 0.30
    assert res_short["constrained"] is True
    assert res_short["squeeze_skew"] > 1.0


def test_conformal_non_conformity_gate():
    from core.trend_sizing import conformal_non_conformity_gate
    # Normal regime: top-K correlations match typical calibration
    calib = np.linspace(0.40, 0.85, 50)
    good_corrs = np.array([0.75, 0.72, 0.70])
    res_pass = conformal_non_conformity_gate(good_corrs, calib, abstain_quantile=0.15)
    assert res_pass["action"] == "PASS"
    assert res_pass["is_alien"] is False

    # Black Swan / Alien regime: top-K correlations are terrible (e.g. 0.20)
    alien_corrs = np.array([0.22, 0.20, 0.18])
    res_abstain = conformal_non_conformity_gate(alien_corrs, calib, abstain_quantile=0.15)
    assert res_abstain["action"] == "ABSTAIN"
    assert res_abstain["is_alien"] is True


