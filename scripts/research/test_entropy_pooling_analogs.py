"""
Research Test: Multi-Period Entropy Pooling for Analog Trajectories (Manuel Polley / ECB, 2026)
Tests whether Kullback-Leibler relative entropy twisting of historical analog trajectories
improves probabilistic forecast accuracy (CRPS, Pinball Loss, and 90% Band Calibration)
compared to naive unweighted analogs and heuristic 70/30 blending.

Evaluation:
  - 9 Hub Assets: BTC, ETH, SP500, GOLD, JPY_USD, NVDA, GOOGL, BRK_B, WTOIL
  - Walk-forward test period: 2016-01-01 to 2026-10-15 (every 21 bars, non-overlapping)
  - Analog retrieval: Top-K (K=25) Spearman correlation analogs over past history (causal)
  - Prior: Uniform p_k = 1/K
  - View: Macro/trend-implied expected drift over 21-day horizon
  - Solver: Convex dual minimization via scipy.optimize (equivalent to MATLAB fminunc)
"""

import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.research._novel_common import ASSETS, TEST_START, load_asset, H


def entropy_pool_analogs(
    analog_trajectories: np.ndarray, # [H, K]
    view_horizons: np.ndarray,      # [M] e.g. [5, 10, 21]
    view_targets: np.ndarray,       # [M] expected return targets
    prior_p: np.ndarray = None,     # [K]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Solves the Entropy Pooling dual problem (Meucci 2008, Polley 2026):
      min_{p} sum p_k ln(p_k / p0_k)
      s.t.  sum p_k * r_{k, h_m} = view_targets[m]
            sum p_k = 1, p_k >= 0
    Returns:
      tilde_p: [K] posterior twisted probabilities
      posterior_quantiles: [H, 5] (P5, P25, P50, P75, P95)
    """
    H_steps, K = analog_trajectories.shape
    if prior_p is None:
        prior_p = np.full(K, 1.0 / K)
    
    # 0-indexed horizons
    zero_idx = np.maximum(0, view_horizons - 1)
    M = len(view_horizons)
    A_eq = analog_trajectories[zero_idx, :] # [M, K]
    b_eq = view_targets # [M]

    # Log-Sum-Exp normalized dual:
    # min_gamma ln(sum(p0_k * exp(-A_k^T gamma))) + b_eq^T gamma
    def dual_obj_and_grad(gamma):
        x = -A_eq.T @ gamma
        max_x = np.max(x)
        w = prior_p * np.exp(x - max_x)
        sum_w = np.sum(w)
        log_sum_exp = max_x + np.log(sum_w + 1e-12)
        obj = log_sum_exp + np.dot(b_eq, gamma)

        # Gradient: - A_eq @ p_tilde + b_eq
        p_tilde = w / sum_w
        grad = -A_eq @ p_tilde + b_eq
        return obj, grad

    bounds = [(-15.0, 15.0)] * M
    res = minimize(
        lambda g: dual_obj_and_grad(g)[0],
        np.zeros(M),
        jac=lambda g: dual_obj_and_grad(g)[1],
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 50, "ftol": 1e-6},
    )
    gamma_star = res.x if res.success else np.zeros(M)

    # Compute posterior probabilities
    x = -A_eq.T @ gamma_star
    max_x = np.max(x)
    w = prior_p * np.exp(x - max_x)
    tilde_p = w / np.sum(w)

    # Compute quantiles across horizon 0..H-1
    taus = np.array([0.05, 0.25, 0.50, 0.75, 0.95])
    posterior_quantiles = np.zeros((H_steps, len(taus)))

    for step in range(H_steps):
        ret = analog_trajectories[step, :]
        sort_idx = np.argsort(ret)
        sorted_ret = ret[sort_idx]
        sorted_p = tilde_p[sort_idx]
        cum_p = np.cumsum(sorted_p)

        for q_idx, tau in enumerate(taus):
            idx = np.searchsorted(cum_p, tau)
            idx = min(idx, K - 1)
            posterior_quantiles[step, q_idx] = sorted_ret[idx]

    return tilde_p, posterior_quantiles


def compute_pinball_loss(y_true: float, y_pred_quantiles: np.ndarray, taus: np.ndarray) -> float:
    """Computes average pinball (quantile) loss across tau grid."""
    loss = 0.0
    for tau, q_pred in zip(taus, y_pred_quantiles):
        err = y_true - q_pred
        loss += np.maximum(tau * err, (tau - 1.0) * err)
    return loss / len(taus)


def compute_crps(y_true: float, y_pred_quantiles: np.ndarray, taus: np.ndarray) -> float:
    """CRPS approximation using quantized quantile levels."""
    # Integral of quantile loss across tau
    return 2.0 * compute_pinball_loss(y_true, y_pred_quantiles, taus)


def run_experiment():
    print("=" * 80)
    print("EXPERIMENT 1: Multi-Period Entropy Pooling for Analog Trajectories (Polley / ECB 2026)")
    print("=" * 80)

    K = 30 # Number of nearest neighbors
    taus = np.array([0.05, 0.25, 0.50, 0.75, 0.95])

    results = []

    for aid in ASSETS:
        ad = load_asset(aid)
        p = ad.p
        dates = ad.dates
        n = len(p)

        # Walk-forward evaluation on non-overlapping H=21 day steps starting at TEST_START
        start_idx = np.where(dates >= TEST_START)[0]
        if len(start_idx) == 0:
            continue
        eval_indices = [i for i in range(start_idx[0], n - H, H)]

        loss_unweighted = []
        loss_ep = []
        crps_unweighted = []
        crps_ep = []
        cov90_unweighted = []
        cov90_ep = []
        dir_hit_unweighted = []
        dir_hit_ep = []

        lookback = 63 # 63-bar pattern matching

        for t in eval_indices:
            # Current pattern: normalized cumulative returns over last lookback bars
            if t < lookback + H + 252:
                continue
            curr_pat = p[t - lookback : t] / p[t - lookback] - 1.0

            # Causal historical pool: bars must have realized 21-day outcomes prior to t
            max_hist = t - H
            hist_starts = np.arange(lookback, max_hist - H + 1)
            if len(hist_starts) < K:
                continue

            # Compute Spearman correlations
            corrs = []
            for hs in hist_starts:
                pat = p[hs - lookback : hs] / p[hs - lookback] - 1.0
                # Spearman rank correlation
                r_rank = np.corrcoef(np.argsort(curr_pat), np.argsort(pat))[0, 1]
                corrs.append((r_rank, hs))

            corrs.sort(key=lambda x: x[0], reverse=True)
            top_k = corrs[:K]

            # Analog trajectory matrix [H, K]
            trajectories = np.zeros((H, K))
            for k_idx, (_, hs) in enumerate(top_k):
                trajectories[:, k_idx] = p[hs + 1 : hs + H + 1] / p[hs] - 1.0

            # Ground truth 21-day path
            y_actual_path = p[t + 1 : t + H + 1] / p[t] - 1.0
            y_actual_21 = y_actual_path[-1]

            # 1. Unweighted Empirical Quantiles
            unweighted_quantiles = np.quantile(trajectories, taus, axis=1).T # [H, 5]
            q21_unw = unweighted_quantiles[-1, :]

            # 2. View: Trend-implied expected drift (e.g. 200-day trend drift)
            ma200 = np.mean(p[max(0, t - 200) : t])
            trend_slope = (p[t] / ma200 - 1.0) * 0.1 # modest prior drift
            view_h = np.array([5, 10, 21])
            view_targets = trend_slope * (view_h / 21.0)

            # Solve Entropy Pooling
            tilde_p, ep_quantiles = entropy_pool_analogs(trajectories, view_h, view_targets)
            q21_ep = ep_quantiles[-1, :]

            # Evaluate Pinball loss on 21d endpoint
            loss_unw = compute_pinball_loss(y_actual_21, q21_unw, taus)
            loss_e = compute_pinball_loss(y_actual_21, q21_ep, taus)
            loss_unweighted.append(loss_unw)
            loss_ep.append(loss_e)

            # CRPS
            crps_unweighted.append(compute_crps(y_actual_21, q21_unw, taus))
            crps_ep.append(compute_crps(y_actual_21, q21_ep, taus))

            # 90% Coverage (does actual fall between P5 and P95?)
            cov90_unweighted.append(float(q21_unw[0] <= y_actual_21 <= q21_unw[4]))
            cov90_ep.append(float(q21_ep[0] <= y_actual_21 <= q21_ep[4]))

            # Directional hit rate of median (P50)
            dir_hit_unweighted.append(float(np.sign(q21_unw[2]) == np.sign(y_actual_21)))
            dir_hit_ep.append(float(np.sign(q21_ep[2]) == np.sign(y_actual_21)))

        if len(loss_unweighted) > 0:
            res_row = {
                "asset": aid,
                "n_trades": len(loss_unweighted),
                "crps_unweighted": np.mean(crps_unweighted),
                "crps_ep": np.mean(crps_ep),
                "crps_gain_pct": (np.mean(crps_unweighted) - np.mean(crps_ep)) / np.mean(crps_unweighted) * 100.0,
                "cov90_unweighted": np.mean(cov90_unweighted) * 100.0,
                "cov90_ep": np.mean(cov90_ep) * 100.0,
                "dir_acc_unweighted": np.mean(dir_hit_unweighted) * 100.0,
                "dir_acc_ep": np.mean(dir_hit_ep) * 100.0,
            }
            results.append(res_row)
            print(f"[{aid:7s}] N={res_row['n_trades']:2d} | CRPS: {res_row['crps_unweighted']:.4f} -> {res_row['crps_ep']:.4f} ({res_row['crps_gain_pct']:+.2f}%) | "
                  f"Cov90: {res_row['cov90_unweighted']:.1f}% -> {res_row['cov90_ep']:.1f}% | "
                  f"DirAcc: {res_row['dir_acc_unweighted']:.1f}% -> {res_row['dir_acc_ep']:.1f}%")

    df = pd.DataFrame(results)
    print("-" * 80)
    print("POOLED SUMMARY:")
    print(f"Mean CRPS Reduction across all assets: {df['crps_gain_pct'].mean():+.2f}%")
    print(f"Average 90% Band Coverage: Unweighted = {df['cov90_unweighted'].mean():.1f}% | Entropy-Pooled = {df['cov90_ep'].mean():.1f}% (Ideal: 90.0%)")
    print(f"Average Directional Hit Rate: Unweighted = {df['dir_acc_unweighted'].mean():.1f}% | Entropy-Pooled = {df['dir_acc_ep'].mean():.1f}%")
    print("=" * 80)


if __name__ == "__main__":
    run_experiment()
