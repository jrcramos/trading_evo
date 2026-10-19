"""
Multi-Period Entropy Pooling for Historical Analog Trajectories (Manuel Polley / ECB, 2026)

Twists the empirical discrete distribution of historical analog trajectories to satisfy
external multi-period trajectory views (e.g., from foundation models like TimesFM or macro expectations)
using minimum relative entropy (Kullback-Leibler divergence).
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple
import numpy as np
from scipy.optimize import minimize


def entropy_pool_analogs(
    analog_trajectories: np.ndarray,      # [H, K] or [K, H]
    view_horizons: Sequence[int],         # e.g. [5, 10, 21] (1-based indices)
    view_targets: Sequence[float],        # expected targets at each horizon
    prior_weights: Optional[np.ndarray] = None, # [K] prior weights
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Solves the convex dual Entropy Pooling problem:
      min_{p} sum p_k ln(p_k / p0_k)
      s.t.  sum p_k * r_{k, h_m} = view_targets[m]
            sum p_k = 1, p_k >= 0

    Returns:
      posterior_weights: [K] twisted probabilities
      posterior_quantiles: [H, 5] (P5, P25, P50, P75, P95) across all H steps
    """
    trajs = np.array(analog_trajectories, dtype=float)
    if trajs.ndim != 2:
        raise ValueError("analog_trajectories must be a 2D matrix")
    
    # Standardize to [H, K] (time steps x neighbors)
    if len(view_horizons) > 0:
        max_h = max(view_horizons)
        if trajs.shape[0] < max_h and trajs.shape[1] >= max_h:
            trajs = trajs.T
    H_steps, K = trajs.shape

    if prior_weights is None or len(prior_weights) != K:
        prior_p = np.full(K, 1.0 / K)
    else:
        prior_p = np.array(prior_weights, dtype=float)
        prior_p = prior_p / np.sum(prior_p)

    if len(view_horizons) == 0 or len(view_targets) == 0:
        taus = np.array([0.05, 0.25, 0.50, 0.75, 0.95])
        return prior_p, np.quantile(trajs, taus, axis=1).T

    zero_idx = np.clip(np.array(view_horizons) - 1, 0, H_steps - 1)
    M = len(view_horizons)
    A_eq = trajs[zero_idx, :] # [M, K]
    b_eq = np.array(view_targets, dtype=float) # [M]

    # Numerically stable Log-Sum-Exp Dual Objective
    def dual_obj_and_grad(gamma):
        x = -A_eq.T @ gamma
        max_x = np.max(x)
        w = prior_p * np.exp(x - max_x)
        sum_w = np.sum(w)
        log_sum_exp = max_x + np.log(max(sum_w, 1e-12))
        obj = log_sum_exp + np.dot(b_eq, gamma)
        p_tilde = w / max(sum_w, 1e-12)
        grad = -A_eq @ p_tilde + b_eq
        return obj, grad

    bounds = [(-15.0, 15.0)] * M
    res = minimize(
        lambda g: dual_obj_and_grad(g)[0],
        np.zeros(M),
        jac=lambda g: dual_obj_and_grad(g)[1],
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 60, "ftol": 1e-6},
    )
    gamma_star = res.x if res.success else np.zeros(M)

    x = -A_eq.T @ gamma_star
    max_x = np.max(x)
    w = prior_p * np.exp(x - max_x)
    tilde_p = w / np.sum(w)

    # Compute posterior quantiles across horizon 0..H-1
    taus = np.array([0.05, 0.25, 0.50, 0.75, 0.95])
    posterior_quantiles = np.zeros((H_steps, len(taus)))

    for step in range(H_steps):
        ret = trajs[step, :]
        sort_idx = np.argsort(ret)
        sorted_ret = ret[sort_idx]
        sorted_p = tilde_p[sort_idx]
        cum_p = np.cumsum(sorted_p)

        for q_idx, tau in enumerate(taus):
            idx = np.searchsorted(cum_p, tau)
            idx = min(idx, K - 1)
            posterior_quantiles[step, q_idx] = sorted_ret[idx]

    return tilde_p, posterior_quantiles
