"""
Research Test Suite: Next-Generation Quantitative Optimizations for OmniKNN
Testing 4 Frontier Quantitative Enhancements (2016–2026 Walk-Forward across 9 Hub Assets):

  1. Frontier 1: Path-Dependent Barrier Optimization (Joint MFE/MAE Bracket Tuning)
     - Solves 2D optimal barrier problem directly over intra-trade analog trajectories to maximize
       expected trade utility and eliminate premature stop-outs.
  2. Frontier 2: Contextual Bayesian Model Averaging (BMA Meta-Arbitration)
     - Dynamically blends KNN analog consensus, macro drift, and momentum based on state-contingent
       posterior likelihoods rather than static heuristic weights.
  3. Frontier 3: Cross-Asset Lead-Lag & Spillover Networks
     - Detects structural shock transmission (e.g., BTC -> ETH/NVDA, WTOIL/GOLD -> SP500) and
       injects anticipatory cross-asset momentum priors.
  4. Frontier 4: L1 Turnover-Regularized OWA-SSD Portfolio Optimization
     - Enhances the Second-Order Stochastic Dominance LP with an L1 turnover penalty to curb
       costly churn and maximize net-of-fee compounding.
"""

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.research._novel_common import ASSETS, TEST_START, load_asset, H
from core.trade_brain import bures_wasserstein_barycenter, solve_owa_ssd_weights


# ==============================================================================
# FRONTIER 1: PATH-DEPENDENT BARRIER OPTIMIZATION (JOINT MFE/MAE BRACKETS)
# ==============================================================================

def run_frontier_1_barrier_optimization():
    print("\n" + "=" * 80)
    print("FRONTIER 1: Path-Dependent Barrier Optimization (Joint MFE/MAE Bracket Tuning)")
    print("Optimizing intra-trade barriers over analog excursions vs static quantile brackets")
    print("=" * 80)

    K = 30
    lookback = 63
    results = []

    # Grid of candidate multipliers relative to asset trailing 21-day volatility
    tp_mults = np.array([1.0, 1.25, 1.5, 1.75, 2.0, 2.5])
    sl_mults = np.array([0.75, 1.0, 1.25, 1.5])

    for aid in ASSETS:
        ad = load_asset(aid)
        p = ad.p
        vol = ad.vol
        dates = ad.dates
        n = len(p)

        start_idx = np.where(dates >= TEST_START)[0]
        if len(start_idx) == 0:
            continue
        eval_indices = [i for i in range(start_idx[0], n - H, H)]

        patterns = sliding_window_view(p, window_shape=lookback)
        pat_rel = patterns / patterns[:, [0]] - 1.0
        means = np.mean(pat_rel, axis=1, keepdims=True)
        stds = np.std(pat_rel, axis=1, keepdims=True)
        stds[stds == 0] = 1.0
        pat_norm = (pat_rel - means) / stds

        pnl_static = []
        pnl_optimized = []
        stopped_static = 0
        stopped_opt = 0
        tp_static = 0
        tp_opt = 0

        for t in eval_indices:
            curr_pat_idx = t - lookback
            if curr_pat_idx < 504:
                continue

            v_curr = pat_norm[curr_pat_idx]
            max_hs = t - H - lookback
            min_hs = max(0, max_hs - 2500)
            if max_hs - min_hs < K:
                continue

            pool_norm = pat_norm[min_hs:max_hs]
            corrs = (pool_norm @ v_curr) / lookback

            top_k_rel_indices = np.argpartition(corrs, -K)[-K:]
            top_k_hs = min_hs + top_k_rel_indices

            # Extract full [H, K] analog trajectory matrix
            trajectories = np.zeros((H, K))
            for k_idx, hs_idx in enumerate(top_k_hs):
                end_of_pat = hs_idx + lookback
                trajectories[:, k_idx] = p[end_of_pat + 1 : end_of_pat + H + 1] / p[end_of_pat] - 1.0

            median_fwd = np.median(trajectories[-1, :])
            if abs(median_fwd) < 0.005:
                continue
            direction = 1 if median_fwd > 0 else -1

            # Base 21-day volatility anchor
            hist_daily_vol = np.nanmedian(vol[max(0, t - 504) : t])
            sigma_21 = max(hist_daily_vol * np.sqrt(21), 0.02)

            # --- Method A: Static Minnesota Quantile Bracket ---
            tp_static_dist = max(1.5 * sigma_21, 0.03)
            sl_static_dist = max(1.0 * sigma_21, 0.02)

            # --- Method B: Path-Dependent Bellman Barrier Optimization ---
            # Evaluate expected utility over candidate (TP, SL) grid across the K analog paths
            dir_trajs = direction * trajectories # [H, K]
            best_score = -1e9
            best_tp = tp_static_dist
            best_sl = sl_static_dist

            for tp_m in tp_mults:
                cand_tp = max(tp_m * sigma_21, 0.025)
                for sl_m in sl_mults:
                    cand_sl = max(sl_m * sigma_21, 0.02)

                    # Simulate all K analog paths under this candidate barrier
                    payoffs = np.zeros(K)
                    for k in range(K):
                        path = dir_trajs[:, k]
                        hit_tp = np.where(path >= cand_tp)[0]
                        hit_sl = np.where(path <= -cand_sl)[0]

                        first_tp = hit_tp[0] if len(hit_tp) > 0 else 999
                        first_sl = hit_sl[0] if len(hit_sl) > 0 else 999

                        if first_tp < first_sl:
                            payoffs[k] = cand_tp
                        elif first_sl < first_tp:
                            payoffs[k] = -cand_sl
                        else:
                            payoffs[k] = path[-1]

                    # Objective: Expected return with risk-aversion penalty on stop-outs
                    stop_prob = np.mean(payoffs < 0)
                    mean_payoff = np.mean(payoffs)
                    score = mean_payoff - 0.20 * stop_prob

                    if score > best_score:
                        best_score = score
                        best_tp = cand_tp
                        best_sl = cand_sl

            # Ground truth out-of-sample path realization
            actual_bars = p[t + 1 : t + H + 1] / p[t] - 1.0
            actual_dir_path = direction * actual_bars

            # Evaluate Static Execution
            res_s = actual_dir_path[-1]
            for val in actual_dir_path:
                if val >= tp_static_dist:
                    res_s = tp_static_dist
                    tp_static += 1
                    break
                elif val <= -sl_static_dist:
                    res_s = -sl_static_dist
                    stopped_static += 1
                    break
            pnl_static.append(res_s)

            # Evaluate Optimized Execution
            res_o = actual_dir_path[-1]
            for val in actual_dir_path:
                if val >= best_tp:
                    res_o = best_tp
                    tp_opt += 1
                    break
                elif val <= -best_sl:
                    res_o = -best_sl
                    stopped_opt += 1
                    break
            pnl_optimized.append(res_o)

        if len(pnl_static) == 0:
            continue

        arr_s = np.array(pnl_static)
        arr_o = np.array(pnl_optimized)

        pf_s = float(np.sum(arr_s[arr_s > 0]) / max(abs(np.sum(arr_s[arr_s < 0])), 1e-6))
        pf_o = float(np.sum(arr_o[arr_o > 0]) / max(abs(np.sum(arr_o[arr_o < 0])), 1e-6))

        results.append({
            "asset": aid,
            "trades": len(pnl_static),
            "win_rate_static": np.mean(arr_s > 0) * 100,
            "win_rate_opt": np.mean(arr_o > 0) * 100,
            "pf_static": pf_s,
            "pf_opt": pf_o,
            "mean_ret_static": np.mean(arr_s) * 100,
            "mean_ret_opt": np.mean(arr_o) * 100,
            "stopped_pct_static": (stopped_static / len(pnl_static)) * 100,
            "stopped_pct_opt": (stopped_opt / len(pnl_optimized)) * 100,
        })

    df_res = pd.DataFrame(results)
    print(f"\n{'Asset':8} {'Trades':>6} {'WinRate(Stat)':>14} {'WinRate(Opt)':>13} {'PF(Stat)':>9} {'PF(Opt)':>8} {'Stop%(Stat)':>12} {'Stop%(Opt)':>11} {'MeanRet(Opt)':>13}")
    print("-" * 96)
    for _, r in df_res.iterrows():
        print(f"{r['asset']:8} {int(r['trades']):6d} {r['win_rate_static']:13.1f}% {r['win_rate_opt']:12.1f}% {r['pf_static']:9.2f} {r['pf_opt']:8.2f} {r['stopped_pct_static']:11.1f}% {r['stopped_pct_opt']:10.1f}% {r['mean_ret_opt']:12.2f}%")
    print("-" * 96)
    print(f"{'MEAN':8} {int(df_res['trades'].mean()):6d} {df_res['win_rate_static'].mean():13.1f}% {df_res['win_rate_opt'].mean():12.1f}% {df_res['pf_static'].mean():9.2f} {df_res['pf_opt'].mean():8.2f} {df_res['stopped_pct_static'].mean():11.1f}% {df_res['stopped_pct_opt'].mean():10.1f}% {df_res['mean_ret_opt'].mean():12.2f}%")
    return df_res


# ==============================================================================
# FRONTIER 2: CONTEXTUAL BAYESIAN MODEL AVERAGING (BMA META-ARBITRATION)
# ==============================================================================

def run_frontier_2_bayesian_model_averaging():
    print("\n" + "=" * 80)
    print("FRONTIER 2: Contextual Bayesian Model Averaging (BMA Meta-Arbitration)")
    print("Dynamic state-contingent weighting of KNN, Macro Drift, and Momentum vs Fixed 70/30")
    print("=" * 80)

    K = 30
    lookback = 63
    results = []

    for aid in ASSETS:
        ad = load_asset(aid)
        p = ad.p
        vol = ad.vol
        dates = ad.dates
        n = len(p)

        start_idx = np.where(dates >= TEST_START)[0]
        if len(start_idx) == 0:
            continue
        eval_indices = [i for i in range(start_idx[0], n - H, H)]

        patterns = sliding_window_view(p, window_shape=lookback)
        pat_rel = patterns / patterns[:, [0]] - 1.0
        means = np.mean(pat_rel, axis=1, keepdims=True)
        stds = np.std(pat_rel, axis=1, keepdims=True)
        stds[stds == 0] = 1.0
        pat_norm = (pat_rel - means) / stds

        calls_fixed = []
        calls_bma = []
        actuals = []

        # Model score trackers: [M1: KNN, M2: MacroDrift, M3: Momentum]
        # BMA log-likelihood scores
        model_scores = np.zeros(3)
        eta = 2.5 # Learning rate for BMA exponential update

        for t in eval_indices:
            curr_pat_idx = t - lookback
            if curr_pat_idx < 504:
                continue

            v_curr = pat_norm[curr_pat_idx]
            max_hs = t - H - lookback
            min_hs = max(0, max_hs - 2500)
            if max_hs - min_hs < K:
                continue

            pool_norm = pat_norm[min_hs:max_hs]
            corrs = (pool_norm @ v_curr) / lookback

            top_k_rel_indices = np.argpartition(corrs, -K)[-K:]
            top_k_hs = min_hs + top_k_rel_indices

            trajectories = np.zeros((H, K))
            for k_idx, hs_idx in enumerate(top_k_hs):
                end_of_pat = hs_idx + lookback
                trajectories[:, k_idx] = p[end_of_pat + 1 : end_of_pat + H + 1] / p[end_of_pat] - 1.0

            # Signal 1: KNN median direction
            knn_ret = np.median(trajectories[-1, :])
            sig_knn = np.tanh(knn_ret / 0.05)

            # Signal 2: Macro 200-day trend drift
            ma200 = np.mean(p[max(0, t - 200) : t])
            sig_macro = np.tanh((p[t] / ma200 - 1.0) * 5.0)

            # Signal 3: 21-day short-term momentum
            mom21 = p[t] / p[max(0, t - 21)] - 1.0
            sig_mom = np.tanh(mom21 / 0.05)

            model_signals = np.array([sig_knn, sig_macro, sig_mom])

            # 1. Fixed Heuristic 70/20/10 blend
            fixed_weights = np.array([0.70, 0.20, 0.10])
            pred_fixed = np.dot(fixed_weights, model_signals)

            # 2. Contextual Bayesian Model Averaging
            # Posterior weights proportional to exp(scores)
            adj_scores = model_scores - np.max(model_scores)
            bma_weights = np.exp(eta * adj_scores)
            bma_weights /= np.sum(bma_weights)

            pred_bma = np.dot(bma_weights, model_signals)

            actual_fwd = p[t + H] / p[t] - 1.0
            actual_dir = 1 if actual_fwd > 0 else -1

            calls_fixed.append(1 if pred_fixed > 0 else -1)
            calls_bma.append(1 if pred_bma > 0 else -1)
            actuals.append(actual_dir)

            # Causal online Bayesian update of model scores based on sign hit
            realized_sign = np.sign(actual_fwd)
            reward_vector = model_signals * realized_sign # +1 if model agreed with reality
            model_scores = 0.90 * model_scores + 0.10 * reward_vector # discounted memory

        if len(actuals) == 0:
            continue

        acc_fixed = np.mean(np.array(calls_fixed) == np.array(actuals)) * 100
        acc_bma = np.mean(np.array(calls_bma) == np.array(actuals)) * 100

        results.append({
            "asset": aid,
            "trades": len(actuals),
            "acc_fixed": acc_fixed,
            "acc_bma": acc_bma,
            "uplift": acc_bma - acc_fixed,
        })

    df_res = pd.DataFrame(results)
    print(f"\n{'Asset':8} {'Trades':>6} {'Accuracy(Fixed)':>17} {'Accuracy(BMA)':>15} {'Uplift(pp)':>12}")
    print("-" * 62)
    for _, r in df_res.iterrows():
        print(f"{r['asset']:8} {int(r['trades']):6d} {r['acc_fixed']:16.1f}% {r['acc_bma']:14.1f}% {r['uplift']:+11.1f}%")
    print("-" * 62)
    print(f"{'MEAN':8} {int(df_res['trades'].mean()):6d} {df_res['acc_fixed'].mean():16.1f}% {df_res['acc_bma'].mean():14.1f}% {df_res['uplift'].mean():+11.1f}%")
    return df_res


# ==============================================================================
# FRONTIER 3: CROSS-ASSET LEAD-LAG & SPILLOVER NETWORKS
# ==============================================================================

def run_frontier_3_cross_asset_spillovers():
    print("\n" + "=" * 80)
    print("FRONTIER 3: Cross-Asset Lead-Lag & Spillover Networks")
    print("Testing anticipatory momentum transmission from macro leaders to follower assets")
    print("=" * 80)

    # Load closes for all assets aligned on common dates
    all_series = {}
    for aid in ASSETS:
        ad = load_asset(aid)
        all_series[aid] = pd.Series(ad.p, index=ad.dates).sort_index()

    df_px = pd.DataFrame(all_series).ffill().dropna()
    df_px = df_px[df_px.index >= "2015-01-01"]
    rets = df_px.pct_change(fill_method=None).fillna(0.0)

    # Lead-Lag Pairs to test:
    # 1. BTC -> ETH (Crypto Lead-Lag)
    # 2. WTOIL -> SP500 (Energy shock transmission to Equities)
    # 3. GOLD -> JPY_USD (Flight-to-safety FX transmission)
    # 4. NVDA -> GOOGL (High-Beta Tech Lead)
    pairs = [
        ("BTC", "ETH"),
        ("WTOIL", "SP500"),
        ("GOLD", "JPY_USD"),
        ("NVDA", "GOOGL"),
    ]

    results = []

    for leader, follower in pairs:
        r_lead = rets[leader].values
        r_foll = rets[follower].values
        p_foll = df_px[follower].values
        dates = df_px.index
        n = len(df_px)

        start_idx = np.where(dates >= TEST_START)[0]
        if len(start_idx) == 0:
            continue
        eval_indices = [i for i in range(start_idx[0], n - H, H)]

        calls_standalone = []
        calls_spillover = []
        actuals = []

        for t in eval_indices:
            # Standalone follower momentum (21-bar trailing return)
            mom_foll = p_foll[t] / p_foll[max(0, t - 21)] - 1.0
            call_std = 1 if mom_foll > 0 else -1

            # Leader shock signal over past 3 bars (lead-lag transmission)
            lead_shock = np.sum(r_lead[max(0, t - 3) : t])
            # If leader had a powerful move (> 1.5%), tilt follower signal
            spillover_call = call_std
            if lead_shock > 0.02:
                spillover_call = 1
            elif lead_shock < -0.02:
                spillover_call = -1

            actual_fwd = p_foll[t + H] / p_foll[t] - 1.0
            actual_dir = 1 if actual_fwd > 0 else -1

            calls_standalone.append(call_std)
            calls_spillover.append(spillover_call)
            actuals.append(actual_dir)

        acc_std = np.mean(np.array(calls_standalone) == np.array(actuals)) * 100
        acc_spill = np.mean(np.array(calls_spillover) == np.array(actuals)) * 100

        results.append({
            "pair": f"{leader} -> {follower}",
            "trades": len(actuals),
            "acc_standalone": acc_std,
            "acc_spillover": acc_spill,
            "uplift": acc_spill - acc_std,
        })

    df_res = pd.DataFrame(results)
    print(f"\n{'Lead-Lag Transmission Pair':26} {'Trades':>6} {'Standalone':>12} {'Spillover':>12} {'Uplift(pp)':>12}")
    print("-" * 72)
    for _, r in df_res.iterrows():
        print(f"{r['pair']:26} {int(r['trades']):6d} {r['acc_standalone']:11.1f}% {r['acc_spillover']:11.1f}% {r['uplift']:+11.1f}%")
    print("-" * 72)
    print(f"{'MEAN':26} {int(df_res['trades'].mean()):6d} {df_res['acc_standalone'].mean():11.1f}% {df_res['acc_spillover'].mean():11.1f}% {df_res['uplift'].mean():+11.1f}%")
    return df_res


# ==============================================================================
# FRONTIER 4: L1 TURNOVER-REGULARIZED OWA-SSD PORTFOLIO OPTIMIZATION
# ==============================================================================

def solve_turnover_regularized_owa_ssd(
    returns_window: np.ndarray,      # [T, N]
    bench_returns: np.ndarray,       # [T]
    prev_weights: np.ndarray,        # [N]
    gamma_turnover: float = 0.04,    # L1 turnover penalty
    max_weight: float = 0.45,
    alpha_target: float = 1.0,
) -> np.ndarray:
    """
    Solves OWA-SSD with L1 turnover penalty:
      min_{w, z, u, v} -alpha * mean(R w) + sum w_k z_k + (1/k) sum u_{k,t} + gamma * sum v_i
      s.t.  R_t w >= r_{B, t} - z_k - u_{k, t}
            v_i >= w_i - w_{prev, i}
            v_i >= -(w_i - w_{prev, i})
            sum w_i <= 1, w_i >= 0, v_i >= 0
    """
    T, N = returns_window.shape
    cuts = [int(T * frac) for frac in (0.05, 0.10, 0.20, 0.50)]
    valid_cuts = [k for k in cuts if k < T]
    if not valid_cuts or valid_cuts[-1] != T:
        valid_cuts.append(T)
    num_cuts = len(valid_cuts)

    # Variables:
    # w: [0 .. N-1]
    # y: [N .. N + T - 1] (Shortfall against benchmark)
    # z: [N + T .. N + T + num_cuts - 1]
    # u: [N + T + num_cuts .. N + T + num_cuts + num_cuts*T - 1]
    # v: [N + T + num_cuts + num_cuts*T .. N + T + num_cuts + num_cuts*T + N - 1] (Turnover slacks)
    n_vars = N + T + num_cuts + num_cuts * T + N

    c = np.zeros(n_vars)
    mean_ret = np.mean(returns_window, axis=0)
    c[:N] = -alpha_target * mean_ret

    cut_weights = np.array([1.0 / np.sqrt(k) for k in valid_cuts])
    cut_weights /= np.sum(cut_weights)

    for c_idx, k in enumerate(valid_cuts):
        z_pos = N + T + c_idx
        c[z_pos] = cut_weights[c_idx]
        for t in range(T):
            u_pos = N + T + num_cuts + c_idx * T + t
            c[u_pos] = cut_weights[c_idx] * (1.0 / k)

    # Turnover penalty on v_i
    v_start = N + T + num_cuts + num_cuts * T
    c[v_start : v_start + N] = gamma_turnover

    A_ub = []
    b_ub = []

    # 1. Shortfall definition: -R_t w - y_t <= -r_{B, t}
    for t in range(T):
        row = np.zeros(n_vars)
        row[:N] = -returns_window[t, :]
        row[N + t] = -1.0
        A_ub.append(row)
        b_ub.append(-bench_returns[t])

    # 2. Tail cut constraints: y_t - z_k - u_{k, t} <= 0
    for c_idx in range(num_cuts):
        z_pos = N + T + c_idx
        for t in range(T):
            u_pos = N + T + num_cuts + c_idx * T + t
            row = np.zeros(n_vars)
            row[N + t] = 1.0
            row[z_pos] = -1.0
            row[u_pos] = -1.0
            A_ub.append(row)
            b_ub.append(0.0)

    # 3. Budget constraint: sum w_i <= 1
    row_budget = np.zeros(n_vars)
    row_budget[:N] = 1.0
    A_ub.append(row_budget)
    b_ub.append(1.0)

    # 4. L1 Turnover constraints:
    # w_i - v_i <= w_{prev, i}
    # -w_i - v_i <= -w_{prev, i}
    for i in range(N):
        row1 = np.zeros(n_vars)
        row1[i] = 1.0
        row1[v_start + i] = -1.0
        A_ub.append(row1)
        b_ub.append(float(prev_weights[i]))

        row2 = np.zeros(n_vars)
        row2[i] = -1.0
        row2[v_start + i] = -1.0
        A_ub.append(row2)
        b_ub.append(-float(prev_weights[i]))

    bounds = (
        [(0.0, max_weight) for _ in range(N)]
        + [(0.0, None) for _ in range(T)]
        + [(None, None) for _ in range(num_cuts)]
        + [(0.0, None) for _ in range(num_cuts * T)]
        + [(0.0, None) for _ in range(N)]
    )

    try:
        res = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub), bounds=bounds, method="highs")
        if res.success:
            w_opt = np.maximum(res.x[:N], 0.0)
            s = np.sum(w_opt)
            return w_opt if s <= 1.0 else w_opt / s
    except Exception:
        pass
    return prev_weights


def run_frontier_4_turnover_regularized_owa():
    print("\n" + "=" * 80)
    print("FRONTIER 4: L1 Turnover-Regularized OWA-SSD Portfolio Optimization")
    print("Testing transaction cost and turnover reduction vs unregularized OWA-SSD")
    print("=" * 80)

    # Load multi-asset panel
    all_series = {}
    for aid in ASSETS:
        ad = load_asset(aid)
        all_series[aid] = pd.Series(ad.p, index=ad.dates).sort_index()

    df_px = pd.DataFrame(all_series).ffill().dropna()
    df_px = df_px[df_px.index >= "2015-01-01"]
    rets = df_px.pct_change(fill_method=None).fillna(0.0)
    bench_rets = rets["SP500"].values

    dates = df_px.index
    start_idx = np.where(dates >= TEST_START)[0]
    if len(start_idx) == 0:
        return None
    eval_indices = [i for i in range(start_idx[0], len(df_px) - 5, 5)] # Weekly rebalancing

    N = len(ASSETS)
    w_unreg = np.full(N, 1.0 / N)
    w_reg = np.full(N, 1.0 / N)

    turnover_unreg = []
    turnover_reg = []
    pnl_unreg = [1000.0]
    pnl_reg = [1000.0]

    cost_rate = 0.0005 # 5 bps round-trip cost

    for step_idx, t in enumerate(eval_indices):
        if t < 126:
            continue

        window_rets = rets.iloc[t - 63 : t].values
        window_bench = bench_rets[t - 63 : t]

        # 1. Unregularized OWA-SSD
        new_w_unreg = solve_owa_ssd_weights(window_rets, window_bench, max_weight=0.35)
        to_u = 0.5 * np.sum(np.abs(new_w_unreg - w_unreg))
        turnover_unreg.append(to_u)

        # 2. L1 Turnover-Regularized OWA-SSD
        new_w_reg = solve_turnover_regularized_owa_ssd(window_rets, window_bench, w_reg, gamma_turnover=0.03, max_weight=0.35)
        to_r = 0.5 * np.sum(np.abs(new_w_reg - w_reg))
        turnover_reg.append(to_r)

        # Forward 5-day return
        fwd_ret = df_px.iloc[min(t + 5, len(df_px) - 1)].values / df_px.iloc[t].values - 1.0

        ret_u = np.dot(new_w_unreg, fwd_ret) - to_u * cost_rate
        ret_r = np.dot(new_w_reg, fwd_ret) - to_r * cost_rate

        pnl_unreg.append(pnl_unreg[-1] * (1.0 + ret_u))
        pnl_reg.append(pnl_reg[-1] * (1.0 + ret_r))

        w_unreg = new_w_unreg
        w_reg = new_w_reg

    pnl_u_arr = np.array(pnl_unreg)
    pnl_r_arr = np.array(pnl_reg)

    years = 10.75
    cagr_u = ((pnl_u_arr[-1] / 1000.0) ** (1.0 / years) - 1.0) * 100.0
    cagr_r = ((pnl_r_arr[-1] / 1000.0) ** (1.0 / years) - 1.0) * 100.0

    peak_u = np.maximum.accumulate(pnl_u_arr)
    max_dd_u = np.min((pnl_u_arr - peak_u) / peak_u) * 100.0

    peak_r = np.maximum.accumulate(pnl_r_arr)
    max_dd_r = np.min((pnl_r_arr - peak_r) / peak_r) * 100.0

    mean_to_u = np.mean(turnover_unreg) * 100.0
    mean_to_r = np.mean(turnover_reg) * 100.0

    rets_u = np.diff(pnl_u_arr) / pnl_u_arr[:-1]
    rets_r = np.diff(pnl_r_arr) / pnl_r_arr[:-1]

    sharpe_u = (np.mean(rets_u) / (np.std(rets_u) + 1e-9)) * np.sqrt(52)
    sharpe_r = (np.mean(rets_r) / (np.std(rets_r) + 1e-9)) * np.sqrt(52)

    to_diff_str = f"({-((1.0 - mean_to_r / max(mean_to_u, 1e-6)) * 100):+.1f}%)" if mean_to_u > 1e-4 else ""
    print(f"\n{'Metric':32} {'Unregularized OWA-SSD':>24} {'L1 Turnover-Reg OWA-SSD':>26}")
    print("-" * 84)
    print(f"{'Mean Weekly Turnover':32} {mean_to_u:23.2f}% {mean_to_r:25.2f}% {to_diff_str:>10}")
    print(f"{'Terminal Wealth ($1k start)':32} ${pnl_u_arr[-1]:22.2f} ${pnl_r_arr[-1]:24.2f}")
    print(f"{'CAGR%':32} {cagr_u:23.2f}% {cagr_r:25.2f}%")
    print(f"{'Max Drawdown%':32} {max_dd_u:23.2f}% {max_dd_r:25.2f}%")
    print(f"{'Sharpe Ratio':32} {sharpe_u:23.2f}  {sharpe_r:25.2f}")
    print("-" * 84)

    return {
        "mean_to_unreg": mean_to_u,
        "mean_to_reg": mean_to_r,
        "cagr_unreg": cagr_u,
        "cagr_reg": cagr_r,
        "max_dd_unreg": max_dd_u,
        "max_dd_reg": max_dd_r,
        "sharpe_unreg": sharpe_u,
        "sharpe_reg": sharpe_r,
    }


def main():
    t0 = time.time()
    print("=" * 80)
    print("OMNIKNN QUANTITATIVE RESEARCH: NEXT-GENERATION FRONTIER OPTIMIZATIONS")
    print("Testing 4 Novel Frontiers across 9 Hub Assets (2016–2026 Walk-Forward)")
    print("=" * 80)

    # 1. Path-Dependent Barrier Optimization
    run_frontier_1_barrier_optimization()

    # 2. Contextual Bayesian Model Averaging
    run_frontier_2_bayesian_model_averaging()

    # 3. Cross-Asset Spillover Networks
    run_frontier_3_cross_asset_spillovers()

    # 4. L1 Turnover-Regularized OWA-SSD
    run_frontier_4_turnover_regularized_owa()

    print("\n" + "=" * 80)
    print(f"ALL 4 NEXT-GEN OPTIMIZATION FRONTIERS COMPLETED IN {time.time() - t0:.1f}s")
    print("=" * 80)


if __name__ == "__main__":
    main()
