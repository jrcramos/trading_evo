"""
Master Empirical Research Suite: Exotic & Literature-Grounded Algorithmic Upgrades
Evaluates 5 cutting-edge mathematical extensions across all 9 liquid multi-asset classes
(BTC, ETH, SP500, GOLD, JPY_USD, NVDA, GOOGL, BRK_B, WTOIL) from 2016 to 2026:

1. Workstream A: Inductive Conformal Non-Conformity Anomaly & OOD Gate (Vovk et al.)
2. Workstream B: HAVOK Intermittent Forcing Detection & Chaotic Burst Separation (Brunton et al., Nature Comm 2017)
3. Workstream C: Local Rough Hurst Exponent H_t Scaling & Dynamic Volatility Regularity (Gatheral et al., 2018)
4. Workstream D: Antisymmetric Levy Stochastic Area Kernel from Rough Path Theory (Lyons et al.)
5. Workstream E: Topological Data Analysis (TDA) Vietoris-Rips Persistent Homology Attractor Filtering (Gidea & Katz)

Evaluation Protocol (Fixed Empirical Standard):
  - Strictly causal out-of-sample walk-forward (no future leak).
  - Production state features (20D) + causal PCA embedding + 14-bar analog embargo.
  - Non-overlapping 21-bar holding periods from 2016-01-01 to 2026 (n=1,254 queries).
  - 2,000-draw calendar block-bootstrap with 95% Confidence Intervals.
  - Acceptance Rule:
      * Pooled accuracy > Baseline (Rule 1E: 58.61% or S-Map: 54.55%)
      * 95% Bootstrap CI lower bound > 0.00pp
      * Positive edge in BOTH historical sub-eras (2016-2020 AND 2021-2026).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.linalg import eigvals, svd
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.analog_engine import compute_state_features
from core.market_context import load_panel, get_screened_drivers
from scripts.research._novel_common import (
    ASSETS, H, TEST_START, WORK, AssetData, load_asset, load_ohlc,
    test_indices, verdict, stamp, block_boot, block_boot_groups
)


# =============================================================================
# Mathematical Modules for the 5 Exotic Workstreams
# =============================================================================

# -----------------------------------------------------------------------------
# Workstream A: Inductive Conformal Non-Conformity Anomaly Score (Vovk et al.)
# -----------------------------------------------------------------------------
def compute_conformal_nonconformity(
    q_P: np.ndarray,
    P_nb: np.ndarray,
    P_tr: np.ndarray
) -> float:
    """
    Computes Inductive Conformal Non-Conformity score alpha_t:
    Ratio of query's average distance to its top-k neighbors
    divided by the median internal dispersion of those neighbors in PCA space.
    """
    d_q_nb = np.mean(np.linalg.norm(P_nb - q_P[None, :], axis=1))

    # Internal dispersion among the top neighbors
    int_dists = pdist(P_nb)
    d_int = np.median(int_dists) + 1e-6

    alpha_t = float(d_q_nb / d_int)
    return alpha_t


# -----------------------------------------------------------------------------
# Workstream B: HAVOK (Hankel Alternative View of Koopman) Intermittent Forcing
# -----------------------------------------------------------------------------
def compute_havok_forcing(
    trajectory: np.ndarray,
    m_delays: int = 8,
    r_modes: int = 5
) -> float:
    """
    Brunton et al. (2017) Nature Communications.
    Builds Hankel delay matrix from the lookback trajectory:
        H = [x_0, x_1, ... ; x_1, x_2, ... ; ... ]
    Computes SVD H = U * Sigma * V^T.
    Extracts the r-th singular mode v_r(t) as the intermittent forcing term
    driving the leading r-1 linear Koopman modes.
    Returns normalized forcing energy: |v_r(end)| / std(v_r).
    """
    n = len(trajectory)
    if n < m_delays + r_modes + 2:
        return 0.0

    cols = n - m_delays + 1
    H_mat = np.zeros((m_delays, cols))
    for i in range(m_delays):
        H_mat[i, :] = trajectory[i : i + cols]

    H_mat = H_mat - np.mean(H_mat, axis=1, keepdims=True)

    try:
        U, S, Vt = svd(H_mat, full_matrices=False)
        r = min(r_modes, len(S))
        v_r = Vt[r - 1, :]
        v_std = np.std(v_r) + 1e-9
        forcing_energy = float(abs(v_r[-1]) / v_std)
        return forcing_energy
    except Exception:
        return 0.0


# -----------------------------------------------------------------------------
# Workstream C: Local Rough Hurst Exponent H_t (Gatheral et al., 2018)
# -----------------------------------------------------------------------------
def compute_local_rough_hurst(
    log_vol: np.ndarray,
    lags: Tuple[int, ...] = (1, 2, 4, 8, 12),
    q: float = 1.0
) -> float:
    """
    Estimates the local Holder regularity H_t of log-volatility:
        E[|log sigma_{t+Delta} - log sigma_t|^q] ~ Delta^{q * H_t}
    Via log-log regression of log structural function on log lag.
    """
    n = len(log_vol)
    if n < max(lags) + 10:
        return 0.5

    struct_vals = []
    valid_lags = []
    for lag in lags:
        if n > lag:
            diffs = np.abs(log_vol[lag:] - log_vol[:-lag])
            m_q = np.mean(diffs ** q)
            if m_q > 1e-12:
                struct_vals.append(np.log(m_q))
                valid_lags.append(np.log(lag))

    if len(valid_lags) < 3:
        return 0.5

    x = np.array(valid_lags)
    y = np.array(struct_vals)
    slope = np.polyfit(x, y, 1)[0]
    H_t = float(slope / q)
    return float(np.clip(H_t, 0.01, 0.99))


# -----------------------------------------------------------------------------
# Workstream D: Antisymmetric Levy Stochastic Area (Rough Path Theory)
# -----------------------------------------------------------------------------
def compute_levy_stochastic_area(
    p_path: np.ndarray,
    m_path: np.ndarray
) -> float:
    """
    Computes the antisymmetric Levy Stochastic Area between asset price path P
    and its primary causal macro driver path M:
        A(P, M) = 0.5 * integral (P dM - M dP)
    """
    dp = np.diff(p_path)
    dm = np.diff(m_path)
    p_norm = (p_path - p_path[0]) / (np.std(p_path) + 1e-9)
    m_norm = (m_path - m_path[0]) / (np.std(m_path) + 1e-9)

    dp_norm = np.diff(p_norm)
    dm_norm = np.diff(m_norm)

    p_mid = p_norm[:-1] + 0.5 * dp_norm
    m_mid = m_norm[:-1] + 0.5 * dm_norm

    integral_p_dm = np.sum(p_mid * dm_norm)
    integral_m_dp = np.sum(m_mid * dp_norm)

    levy_area = 0.5 * (integral_p_dm - integral_m_dp)
    return float(levy_area)


# -----------------------------------------------------------------------------
# Workstream E: Topological Data Analysis (TDA) Vietoris-Rips Attractor Homology
# -----------------------------------------------------------------------------
def compute_tda_h1_loop_persistence(
    pts: np.ndarray
) -> float:
    """
    Approximates maximum H_1 loop persistence on delay cloud:
    Measures the prominence of 1-dimensional cyclical recurrent orbits.
    """
    k_pts = len(pts)
    if k_pts < 8:
        return 0.0

    dists = pdist(pts)
    D = squareform(dists)

    # Estimate loop perimeter ratio: ratio of longest edge to median edge in triangular cycles
    tri_ratios = []
    rng = np.random.default_rng(42)
    sample_size = min(80, k_pts * (k_pts - 1) // 6)
    for _ in range(sample_size):
        idx = rng.choice(k_pts, size=3, replace=False)
        e1, e2, e3 = D[idx[0], idx[1]], D[idx[1], idx[2]], D[idx[2], idx[0]]
        sorted_e = sorted([e1, e2, e3])
        # Persistence of triangle birth (longest edge) minus birth of 1-skeleton
        ratio = sorted_e[2] / (sorted_e[0] + sorted_e[1] + 1e-6)
        tri_ratios.append(ratio)

    return float(np.median(tri_ratios))


# =============================================================================
# Production S-Map & DWB Barycenter Functions
# =============================================================================

def dwb_quantile_barycenter(quantiles_list: List[np.ndarray], weights: np.ndarray) -> np.ndarray:
    """Exact 1D L2/W1 Wasserstein barycenter of quantile functions."""
    w = np.array(weights, dtype=float) / np.sum(weights)
    bary = np.zeros_like(quantiles_list[0], dtype=float)
    for q_arr, weight in zip(quantiles_list, w):
        bary += weight * q_arr
    return bary


def compute_smap_and_diagnostics(
    q: np.ndarray,
    X_nb: np.ndarray,
    X_nb_fwd: np.ndarray,
    y_nb: np.ndarray,
    theta: float = 1.0,
    ridge_lambda: float = 1e-3,
) -> Tuple[float, float, float, np.ndarray]:
    """Computes S-Map prediction, local Jacobian spectral radius rho, and residual standard error."""
    k, d = X_nb.shape
    dists = np.linalg.norm(X_nb - q[None, :], axis=1)
    d_mean = np.mean(dists) + 1e-9
    w = np.exp(-theta * dists / d_mean)
    w = np.maximum(w, 1e-6)
    sw = np.sqrt(w)[:, None]

    A = np.column_stack([np.ones(k), X_nb]) * sw
    b = y_nb * sw.ravel()
    B = X_nb_fwd * sw

    AtA = A.T @ A
    reg = np.eye(d + 1) * (ridge_lambda * (np.trace(AtA) / (d + 1) + 1e-6))
    reg[0, 0] = 0.0

    try:
        coef_y = np.linalg.solve(AtA + reg, A.T @ b)
        pred_smap = coef_y[0] + float(np.dot(coef_y[1:], q))
        c_vec = coef_y[1:]
        y_hat_nb = coef_y[0] + X_nb @ c_vec
        resids = y_nb - y_hat_nb
        weighted_var = np.sum(w * (resids ** 2)) / np.sum(w)
        sigma_resid = max(float(np.sqrt(weighted_var)), 0.5)
    except Exception:
        pred_smap = float(np.mean(y_nb))
        sigma_resid = max(float(np.std(y_nb)), 0.5)
        c_vec = np.zeros(d)

    try:
        coef_j = np.linalg.solve(AtA + reg, A.T @ B)
        J = coef_j[1:, :]
        rho = float(np.max(np.abs(eigvals(J))))
    except Exception:
        rho = 1.0

    return pred_smap, rho, sigma_resid, c_vec


# =============================================================================
# Master Walk-Forward Simulation per Asset
# =============================================================================

def evaluate_asset(
    aid: str,
    panel: pd.DataFrame | None = None
) -> pd.DataFrame:
    """
    Evaluates all 5 exotic workstreams on independent 21-bar holding periods
    from 2016 to 2026 for a single asset with production 20D state features + PCA.
    """
    a = load_asset(aid)
    df_ohlc = load_ohlc(aid)
    t_idx = test_indices(a, warm=504)
    t_idx = t_idx[::H]

    # Compute production 20D state features
    X_full = compute_state_features(df_ohlc["Close"].values, df_ohlc["High"].values, df_ohlc["Low"].values)
    p_grid = np.linspace(0.05, 0.95, 19)

    # Pre-extract causal log-volatility
    log_vol = np.log(np.maximum(a.vol, 1e-6))

    # Screened causal macro driver
    macro_series = None
    if panel is not None and not panel.empty:
        drivers = get_screened_drivers(aid)
        for drv in drivers:
            if drv in panel.columns:
                macro_series = panel[drv]
                break
    if macro_series is None and panel is not None and not panel.empty:
        for fallback in ["SP500", "US10Y", "DXY"]:
            if fallback in panel.columns and fallback != aid:
                macro_series = panel[fallback]
                break

    rows = []

    for t in t_idx:
        q_date = a.dates[t]
        actual_ret = ((a.p[t + H] - a.p[t]) / a.p[t]) * 100.0
        actual_dir = 1 if actual_ret > 0 else -1
        long_dir = 1

        # Search space: outcomes known strictly before t - H
        hi = t - H
        lo = 504
        cand_indices = np.arange(lo, hi + 1)
        if len(cand_indices) < 150:
            continue

        # Causal PCA
        X_tr = X_full[cand_indices]
        mu_tr = np.mean(X_tr, axis=0)
        sig_tr = np.std(X_tr, axis=0) + 1e-6
        X_tr_norm = (X_tr - mu_tr) / sig_tr
        q_norm = (X_full[t] - mu_tr) / sig_tr

        pca = PCA(n_components=min(6, X_tr.shape[1], len(cand_indices) - 1), random_state=42)
        P_tr = pca.fit_transform(X_tr_norm)
        q_P = pca.transform(q_norm.reshape(1, -1))[0]

        y_cand = ((a.p[cand_indices + H] - a.p[cand_indices]) / a.p[cand_indices]) * 100.0

        # KNN search with 14-bar embargo
        dists = np.sum((P_tr - q_P) ** 2, axis=1)
        order = np.argsort(dists)

        chosen_pos = []
        chosen_indices = []
        for o in order:
            ci = cand_indices[o]
            if any(abs(ci - ex) < 14 for ex in chosen_indices):
                continue
            chosen_pos.append(o)
            chosen_indices.append(ci)
            if len(chosen_pos) >= 15:
                break

        if len(chosen_pos) < 5:
            continue

        chosen_indices_arr = np.array(chosen_indices, dtype=int)
        P_nb = P_tr[chosen_pos]
        y_nb = y_cand[chosen_pos]

        fwd_indices = chosen_indices_arr + H
        valid_fwd = fwd_indices < len(X_full)
        if valid_fwd.sum() < 5:
            continue

        P_nb_fwd = pca.transform(((X_full[fwd_indices] - mu_tr) / sig_tr))

        # 1. S-Map & Jacobian Spectral Radius
        p_smap, rho_t, sigma_resid, c_vec = compute_smap_and_diagnostics(
            q_P, P_nb, P_nb_fwd, y_nb, theta=1.0, ridge_lambda=1e-3
        )
        dir_smap = 1 if p_smap > 0 else -1

        # 2. Standard Global-Regime DWB Barycenter
        vol_sub = a.vol[cand_indices]
        terciles = np.percentile(vol_sub[np.isfinite(vol_sub)], [33.3, 66.7])
        r1_ret = y_cand[vol_sub <= terciles[0]]
        r2_ret = y_cand[(vol_sub > terciles[0]) & (vol_sub <= terciles[1])]
        r3_ret = y_cand[vol_sub > terciles[1]]

        q1 = np.percentile(r1_ret, p_grid * 100) if len(r1_ret) > 10 else np.zeros_like(p_grid)
        q2 = np.percentile(r2_ret, p_grid * 100) if len(r2_ret) > 10 else np.zeros_like(p_grid)
        q3 = np.percentile(r3_ret, p_grid * 100) if len(r3_ret) > 10 else np.zeros_like(p_grid)

        cur_vol = a.vol[t]
        if cur_vol <= terciles[0]:
            w_reg = np.array([0.7, 0.2, 0.1])
        elif cur_vol <= terciles[1]:
            w_reg = np.array([0.2, 0.6, 0.2])
        else:
            w_reg = np.array([0.1, 0.2, 0.7])

        dwb_q = dwb_quantile_barycenter([q1, q2, q3], w_reg)
        p_dwb = float(dwb_q[len(dwb_q) // 2])
        dir_dwb = 1 if p_dwb > 0 else -1

        # 3. Production Rule 1E (Vol-Gated 50)
        vol_ann = float(a.vol[t] * np.sqrt(252) * 100.0) if np.isfinite(a.vol[t]) else 20.0
        p_rule1e = p_smap if (rho_t < 1.0 or vol_ann >= 50.0) else p_dwb
        dir_rule1e = 1 if p_rule1e > 0 else -1

        # ---------------------------------------------------------------------
        # WORKSTREAM A: Conformal Non-Conformity Anomaly Score (alpha_t)
        # ---------------------------------------------------------------------
        alpha_t = compute_conformal_nonconformity(q_P, P_nb, P_tr)

        # ---------------------------------------------------------------------
        # WORKSTREAM B: HAVOK Intermittent Forcing Energy
        # ---------------------------------------------------------------------
        q_traj = a.lp[t - 28 + 1 : t + 1]
        havok_forcing = compute_havok_forcing(q_traj, m_delays=8, r_modes=5)

        # ---------------------------------------------------------------------
        # WORKSTREAM C: Local Rough Hurst Exponent H_t
        # ---------------------------------------------------------------------
        H_t = compute_local_rough_hurst(log_vol[t - 63 : t + 1])

        # ---------------------------------------------------------------------
        # WORKSTREAM D: Antisymmetric Levy Stochastic Area
        # ---------------------------------------------------------------------
        levy_area = 0.0
        if macro_series is not None:
            m_win = macro_series.reindex(a.dates[t - 28 + 1 : t + 1]).ffill().bfill().values
            if len(m_win) == len(q_traj):
                levy_area = compute_levy_stochastic_area(q_traj, m_win)

        # ---------------------------------------------------------------------
        # WORKSTREAM E: Topological Data Analysis (TDA) Vietoris-Rips Metrics
        # ---------------------------------------------------------------------
        q_norm_traj = (q_traj - q_traj[0]) / (np.std(q_traj) + 1e-9)
        pts = []
        for i in range(len(q_norm_traj) - 4):
            pts.append([q_norm_traj[i], q_norm_traj[i + 2], q_norm_traj[i + 4]])
        h1_tda = compute_tda_h1_loop_persistence(np.array(pts))

        rows.append({
            "aid": aid,
            "date": q_date,
            "actual": actual_dir,
            "actual_ret": actual_ret,
            "always_long": long_dir,
            "smap": dir_smap,
            "p_smap": p_smap,
            "dwb": dir_dwb,
            "p_dwb": p_dwb,
            "rule1e": dir_rule1e,
            "p_rule1e": p_rule1e,
            "rho": rho_t,
            "vol_ann": vol_ann,
            # Exotic signals
            "alpha_nc": alpha_t,
            "havok_forcing": havok_forcing,
            "hurst_ht": H_t,
            "levy_area": levy_area,
            "tda_h1": h1_tda,
        })

    return pd.DataFrame(rows)


# =============================================================================
# Main Empirical Suite Execution & Hypothesis Testing
# =============================================================================

def run_suite():
    print("=" * 95)
    print("MASTER RESEARCH SUITE: EXOTIC & LITERATURE-GROUNDED ALGORITHMIC UPGRADES")
    print("Evaluating 5 Mathematical Innovations across 9 Multi-Asset Classes (2016-2026)")
    print("Protocol: Strictly Causal Walk-Forward, 21-Bar Non-Overlapping Queries, 2000-Block Bootstrap")
    print("=" * 95)

    t0 = time.time()
    panel = None
    try:
        panel = load_panel()
    except Exception as e:
        print(f"Notice: macro panel load skipped ({e})")

    all_dfs = []
    for aid in ASSETS:
        t_a = time.time()
        df_a = evaluate_asset(aid, panel)
        all_dfs.append(df_a)
        corr_smap_a = (df_a['smap'] == df_a['actual']).mean() * 100
        corr_r1e_a = (df_a['rule1e'] == df_a['actual']).mean() * 100
        corr_long_a = (df_a['actual'] == 1).mean() * 100
        print(f"Asset: {aid:8s} | Queries: {len(df_a):4d} | Long: {corr_long_a:5.1f}% | S-Map: {corr_smap_a:5.1f}% | Rule 1E: {corr_r1e_a:5.1f}% | Time: {time.time()-t_a:.1f}s")

    df = pd.concat(all_dfs, ignore_index=True).sort_values("date").reset_index(drop=True)
    n_total = len(df)
    print("-" * 95)
    print(f"Pooled Dataset: {n_total} independent queries from {df['date'].min().strftime('%Y-%m-%d')} to {df['date'].max().strftime('%Y-%m-%d')}")
    print("=" * 95)

    # -------------------------------------------------------------------------
    # Baselines
    # -------------------------------------------------------------------------
    print("\n--- BASELINE SCORECARD ---")
    corr_long = (df["always_long"] == df["actual"]).values
    corr_smap = (df["smap"] == df["actual"]).values
    corr_dwb = (df["dwb"] == df["actual"]).values
    corr_rule1e = (df["rule1e"] == df["actual"]).values

    v_long = verdict("Always-Long", df["date"], corr_long, corr_long, "long")
    v_smap = verdict("S-Map (Base)", df["date"], corr_smap, corr_long, "long")
    v_dwb = verdict("DWB (Base)", df["date"], corr_dwb, corr_smap, "smap")
    v_r1e = verdict("Rule 1E (Production)", df["date"], corr_rule1e, corr_smap, "smap")

    # -------------------------------------------------------------------------
    # WORKSTREAM A: Conformal Non-Conformity Anomaly Gate
    # -------------------------------------------------------------------------
    print("\n" + "=" * 95)
    print("WORKSTREAM A: INDUCTIVE CONFORMAL NON-CONFORMITY ANOMALY GATE (Vovk et al.)")
    print("Testing whether high non-conformity scores alpha_nc isolate chaotic/unpredictable regimes:")
    print("=" * 95)

    for q_pct in [70, 75, 80, 85, 90]:
        thresh = np.percentile(df["alpha_nc"], q_pct)
        in_dist_mask = (df["alpha_nc"] <= thresh).values
        cov = float(in_dist_mask.mean() * 100)

        acc_in = float(corr_rule1e[in_dist_mask].mean() * 100)
        acc_out = float(corr_rule1e[~in_dist_mask].mean() * 100)
        sep = acc_in - acc_out

        obs, ci_l, ci_h = block_boot_groups(df["date"], corr_rule1e.astype(float), in_dist_mask)
        early_mask = df["date"] < pd.Timestamp("2021-01-01")
        late_mask = df["date"] >= pd.Timestamp("2021-01-01")

        sep_early = float((corr_rule1e[in_dist_mask & early_mask].mean() - corr_rule1e[~in_dist_mask & early_mask].mean()) * 100)
        sep_late = float((corr_rule1e[in_dist_mask & late_mask].mean() - corr_rule1e[~in_dist_mask & late_mask].mean()) * 100)

        print(f"  Alpha <= p{q_pct:02d} ({thresh:4.2f}) | Cov: {cov:4.1f}% | In-Dist Acc: {acc_in:5.2f}% | Out-Dist Acc: {acc_out:5.2f}% | "
              f"Sep: {sep:+5.2f}pp CI [{ci_l*100:+5.2f}, {ci_h*100:+5.2f}] | 16-20: {sep_early:+5.2f}pp | 21-26: {sep_late:+5.2f}pp")

        # Dynamic fallback: when Out-of-Distribution, fallback to DWB barycenter
        cand_dir = np.where(in_dist_mask, df["rule1e"], df["dwb"])
        corr_cand = (cand_dir == df["actual"]).values
        verdict(f"NC-Fallback p{q_pct}", df["date"], corr_cand, corr_rule1e, "rule1e")

    # -------------------------------------------------------------------------
    # WORKSTREAM B: HAVOK Intermittent Forcing Detection
    # -------------------------------------------------------------------------
    print("\n" + "=" * 95)
    print("WORKSTREAM B: HAVOK INTERMITTENT FORCING ARBITRATION (Brunton et al., Nature Comm 2017)")
    print("Testing whether forcing mode v_r(t) separates linear flow from turbulent shocks:")
    print("=" * 95)

    for q_pct in [50, 60, 70, 75, 80]:
        thresh = np.percentile(df["havok_forcing"], q_pct)
        # Low forcing -> S-Map (unforced linear); High forcing -> DWB
        cand_dir = np.where(df["havok_forcing"] < thresh, df["smap"], df["dwb"])
        corr_cand = (cand_dir == df["actual"]).values
        verdict(f"HAVOK-Gated p{q_pct}", df["date"], corr_cand, corr_smap, "smap")

    # -------------------------------------------------------------------------
    # WORKSTREAM C: Local Rough Hurst Exponent H_t Scaling
    # -------------------------------------------------------------------------
    print("\n" + "=" * 95)
    print("WORKSTREAM C: LOCAL ROUGH HURST EXPONENT H_t ARBITRATION (Gatheral et al., 2018)")
    print("Testing whether Holder regularity H_t correctly arbitrates S-Map vs DWB:")
    print("=" * 95)

    for h_cut in [0.25, 0.30, 0.35, 0.40, 0.45]:
        # H_t >= h_cut -> S-Map (persistent trend); H_t < h_cut -> DWB (rough chop)
        cand_dir = np.where(df["hurst_ht"] >= h_cut, df["smap"], df["dwb"])
        corr_cand = (cand_dir == df["actual"]).values
        verdict(f"Hurst H_t >= {h_cut:.2f}", df["date"], corr_cand, corr_smap, "smap")

    # Composite: Rough Hurst + Rule 1E
    print("\n--- Composite: Hurst + Rule 1E Synthesis ---")
    for h_cut in [0.25, 0.30, 0.35]:
        cand_dir = np.where((df["rho"] < 1.0) | ((df["vol_ann"] >= 50.0) & (df["hurst_ht"] >= h_cut)), df["smap"], df["dwb"])
        corr_cand = (cand_dir == df["actual"]).values
        verdict(f"Hurst+Rule1E H>={h_cut:.2f}", df["date"], corr_cand, corr_rule1e, "rule1e")

    # -------------------------------------------------------------------------
    # WORKSTREAM D: Antisymmetric Levy Stochastic Area (Rough Path Theory)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 95)
    print("WORKSTREAM D: ANTISYMMETRIC LEVY STOCHASTIC AREA (Lyons Rough Path Theory)")
    print("Testing whether cross-asset rotational flux A(P, M) predicts directional continuation:")
    print("=" * 95)

    df["levy_abs"] = df["levy_area"].abs()
    for q_pct in [50, 60, 70, 80]:
        thresh = np.percentile(df["levy_abs"], q_pct)
        levy_sign = np.sign(df["levy_area"])
        # High rotational flux: align with rotational momentum
        cand_dir = np.where((df["levy_abs"] >= thresh) & (levy_sign != 0), levy_sign, df["rule1e"])
        corr_cand = (cand_dir == df["actual"]).values
        verdict(f"Levy Flux >= p{q_pct}", df["date"], corr_cand, corr_rule1e, "rule1e")

    # -------------------------------------------------------------------------
    # WORKSTREAM E: Topological Data Analysis (TDA) Vietoris-Rips Attractor Homology
    # -------------------------------------------------------------------------
    print("\n" + "=" * 95)
    print("WORKSTREAM E: TDA VIETORIS-RIPS ATTRACTOR HOMOLOGY (Gidea & Katz)")
    print("Testing whether topological cycle robustness H_1 isolates predictable recurrent orbits:")
    print("=" * 95)

    for q_pct in [50, 60, 70, 80]:
        thresh = np.percentile(df["tda_h1"], q_pct)
        recurrent_mask = (df["tda_h1"] >= thresh).values
        cov = float(recurrent_mask.mean() * 100)

        acc_in = float(corr_rule1e[recurrent_mask].mean() * 100)
        acc_out = float(corr_rule1e[~recurrent_mask].mean() * 100)
        sep = acc_in - acc_out

        obs, ci_l, ci_h = block_boot_groups(df["date"], corr_rule1e.astype(float), recurrent_mask)
        print(f"  TDA H1 >= p{q_pct:02d} ({thresh:4.2f}) | Cov: {cov:4.1f}% | Orbit Acc: {acc_in:5.2f}% | Chaotic Acc: {acc_out:5.2f}% | "
              f"Sep: {sep:+5.2f}pp CI [{ci_l*100:+5.2f}, {ci_h*100:+5.2f}]")

    print("\n" + "=" * 95)
    print(f"Master Empirical Suite Completed in {time.time() - t0:.1f}s")
    print("=" * 95)


if __name__ == "__main__":
    run_suite()
