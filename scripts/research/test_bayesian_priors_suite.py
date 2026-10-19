"""
Research Test Suite: Bayesian Priors Across the OmniKNN Architecture
Inspired by MathWorks Finance Conference 2026:
  - "From Prompts to Priors: Enhancing Macroeconomic Modeling with LLM-Informed Bayesian VARs and DSGEs" (Benet Cerda / ECB)
  - Multi-Period Entropy Pooling (Polley / ECB)
  - Goal-Based Chance-Constrained Sizing (Pena-Ordieres / MathWorks)

Evaluates 4 Quantitative Innovations using Bayesian Priors:
  1. Experiment A: Beta-Binomial Drift Prior on Directional Trade Gating
  2. Experiment B: Informative Recency & Volatility Priors p_0 in Entropy Pooling
  3. Experiment C: Empirical Bayes (James-Stein) Shrinkage on Kelly Position Sizing
  4. Experiment D: Minnesota-Style Volatility Prior for Analog Conformal Brackets

Walk-forward evaluation over 9 hub assets:
  BTC, ETH, GOLD, GOOGL, JPY_USD, NVDA, SP500, BRK_B, WTOIL
Period: 2016-01-01 to 2026-10-15 (strictly causal, non-overlapping H=21 day trade episodes).
"""

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.research._novel_common import ASSETS, TEST_START, load_asset, H


# ==============================================================================
# EXPERIMENT A: BETA-BINOMIAL DRIFT PRIOR ON DIRECTIONAL DECISIONS
# ==============================================================================

def run_experiment_a_drift_prior():
    print("\n" + "=" * 80)
    print("EXPERIMENT A: Beta-Binomial Drift Prior on Directional Decisions")
    print("Testing if asymmetric Bayesian drift gating beats symmetric KNN and always-long")
    print("=" * 80)

    K = 30
    lookback = 63
    N0_prior = 15.0  # Equivalent prior pseudo-observations

    results = []

    for aid in ASSETS:
        ad = load_asset(aid)
        p = ad.p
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

        calls_sym = []
        calls_long = []
        calls_bayes = []
        calls_bayes_abstain = []
        actuals = []
        returns_sym = []
        returns_bayes = []

        is_crypto = aid in ("BTC", "ETH")
        leverage = 2.0 if is_crypto else 4.0

        for t in eval_indices:
            curr_pat_idx = t - lookback
            if curr_pat_idx < 504:  # Require at least 2 years of history for trailing drift prior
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

            # Extract 21-day trajectories
            trajectories = np.zeros((H, K))
            for k_idx, hs_idx in enumerate(top_k_hs):
                end_of_pat = hs_idx + lookback
                trajectories[:, k_idx] = p[end_of_pat + 1 : end_of_pat + H + 1] / p[end_of_pat] - 1.0

            # 1. Trailing historical drift base rate over past 504 bars (strictly causal)
            hist_fwd_21 = p[min(t - 1, max_hs + lookback) : max_hs + lookback : -H]
            # Empirical base rate of positive 21-day returns in history
            hist_sample = p[lookback + H : t : H] / p[lookback : t - H : H] - 1.0
            base_rate = float(np.mean(hist_sample > 0)) if len(hist_sample) > 5 else 0.55
            base_rate = np.clip(base_rate, 0.40, 0.75)

            # Prior: Beta(alpha0, beta0)
            alpha0 = N0_prior * base_rate
            beta0 = N0_prior * (1.0 - base_rate)

            # KNN Evidence: number of analogs predicting positive 21-day return
            fwd_ends = trajectories[-1, :]
            k_up = int(np.sum(fwd_ends > 0))

            # Posterior probability: E[P(Up | k)]
            p_up_post = (k_up + alpha0) / (K + N0_prior)

            # Symmetric vote
            raw_knn_vote = 1 if (k_up / K) >= 0.50 else -1

            # Bayesian decision rule:
            # Requires p_up_post >= 0.50 to go LONG.
            # To go SHORT, p_up_post must fall below 0.45 (hurdle against secular drift)
            bayes_dir = 1 if p_up_post >= 0.50 else -1
            bayes_abstain_dir = 1 if p_up_post >= 0.52 else (-1 if p_up_post <= 0.44 else 0)

            actual_fwd = p[t + H] / p[t] - 1.0
            actual_dir = 1 if actual_fwd > 0 else -1

            calls_sym.append(raw_knn_vote)
            calls_long.append(1)
            calls_bayes.append(bayes_dir)
            calls_bayes_abstain.append(bayes_abstain_dir)
            actuals.append(actual_dir)

            cost = 0.0063
            returns_sym.append(actual_fwd * raw_knn_vote * leverage - cost)
            if bayes_abstain_dir != 0:
                returns_bayes.append(actual_fwd * bayes_abstain_dir * leverage - cost)
            else:
                returns_bayes.append(0.0)

        if len(actuals) == 0:
            continue

        acc_sym = np.mean(np.array(calls_sym) == np.array(actuals)) * 100
        acc_long = np.mean(np.array(calls_long) == np.array(actuals)) * 100
        acc_bayes = np.mean(np.array(calls_bayes) == np.array(actuals)) * 100
        
        # Abstain accuracy (on active trades)
        act_mask = np.array(calls_bayes_abstain) != 0
        acc_bayes_abstain = np.mean(np.array(calls_bayes_abstain)[act_mask] == np.array(actuals)[act_mask]) * 100 if np.sum(act_mask) > 0 else float("nan")
        active_pct = (np.sum(act_mask) / len(actuals)) * 100

        # Profit Factor
        r_sym = np.array(returns_sym)
        r_bayes = np.array(returns_bayes)
        pf_sym = float(np.sum(r_sym[r_sym > 0]) / max(abs(np.sum(r_sym[r_sym < 0])), 1e-6))
        pf_bayes = float(np.sum(r_bayes[r_bayes > 0]) / max(abs(np.sum(r_bayes[r_bayes < 0])), 1e-6))

        results.append({
            "asset": aid,
            "trades": len(actuals),
            "acc_sym": acc_sym,
            "acc_long": acc_long,
            "acc_bayes": acc_bayes,
            "acc_bayes_abstain": acc_bayes_abstain,
            "active_pct": active_pct,
            "pf_sym": pf_sym,
            "pf_bayes": pf_bayes,
        })

    df_res = pd.DataFrame(results)
    print(f"\n{'Asset':8} {'Trades':>6} {'Symmetric':>10} {'AlwaysLong':>11} {'BayesPrior':>11} {'BayesAbstain':>13} {'Active%':>8} {'PF(Sym)':>8} {'PF(Bayes)':>10}")
    print("-" * 88)
    for _, r in df_res.iterrows():
        print(f"{r['asset']:8} {int(r['trades']):6d} {r['acc_sym']:9.1f}% {r['acc_long']:10.1f}% {r['acc_bayes']:10.1f}% {r['acc_bayes_abstain']:12.1f}% {r['active_pct']:7.1f}% {r['pf_sym']:8.2f} {r['pf_bayes']:10.2f}")
    print("-" * 88)
    print(f"{'MEAN':8} {int(df_res['trades'].mean()):6d} {df_res['acc_sym'].mean():9.1f}% {df_res['acc_long'].mean():10.1f}% {df_res['acc_bayes'].mean():10.1f}% {df_res['acc_bayes_abstain'].mean():12.1f}% {df_res['active_pct'].mean():7.1f}% {df_res['pf_sym'].mean():8.2f} {df_res['pf_bayes'].mean():10.2f}")
    return df_res


# ==============================================================================
# EXPERIMENT B: INFORMATIVE PRIORS p_0 IN MULTI-PERIOD ENTROPY POOLING
# ==============================================================================

def run_experiment_b_entropy_pooling_priors():
    print("\n" + "=" * 80)
    print("EXPERIMENT B: Informative Priors p_0 in Multi-Period Entropy Pooling (Polley 2026)")
    print("Testing Uniform Prior (1/K) vs Temporal Decay Prior vs Vol-Congruence Joint Prior")
    print("=" * 80)

    from core.entropy_pooling import entropy_pool_analogs

    K = 30
    lookback = 63
    taus = np.array([0.05, 0.25, 0.50, 0.75, 0.95])

    def compute_crps(y_true, y_quantiles):
        # 2 * pinball loss
        err = y_true - y_quantiles
        loss = np.maximum(taus * err, (taus - 1.0) * err)
        return float(2.0 * np.mean(loss))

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

        crps_unif = []
        crps_recency = []
        crps_joint = []
        cov_unif = []
        cov_joint = []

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

            # Extract 21-day trajectories
            trajectories = np.zeros((H, K))
            delta_days = np.zeros(K)
            vol_analogs = np.zeros(K)

            for k_idx, hs_idx in enumerate(top_k_hs):
                end_of_pat = hs_idx + lookback
                trajectories[:, k_idx] = p[end_of_pat + 1 : end_of_pat + H + 1] / p[end_of_pat] - 1.0
                delta_days[k_idx] = t - end_of_pat
                vol_analogs[k_idx] = vol[end_of_pat] if end_of_pat < len(vol) and not np.isnan(vol[end_of_pat]) else 0.02

            curr_vol = vol[t] if t < len(vol) and not np.isnan(vol[t]) else 0.02

            # Prior 1: Uniform
            p0_unif = np.full(K, 1.0 / K)

            # Prior 2: Exponential Recency Decay (half-life = 3 years = 756 days)
            w_rec = np.exp(-delta_days / 756.0)
            p0_rec = w_rec / np.sum(w_rec)

            # Prior 3: Joint (Recency * Volatility Congruence)
            vol_ratio = (vol_analogs - curr_vol) / max(curr_vol, 1e-4)
            w_vol = np.exp(-0.5 * (vol_ratio ** 2))
            w_joint = w_rec * w_vol
            p0_joint = w_joint / np.sum(w_joint)

            # Realistic view: Trend slope over 200-day SMA
            ma200 = np.mean(p[max(0, t - 200) : t])
            trend_slope = (p[t] / ma200 - 1.0) * 0.10
            view_h = [5, 10, 21]
            view_targets = [trend_slope * (vh / 21.0) for vh in view_h]

            # Solve Entropy Pooling with different priors
            _, q_unif = entropy_pool_analogs(trajectories, view_h, view_targets, prior_weights=p0_unif)
            _, q_rec = entropy_pool_analogs(trajectories, view_h, view_targets, prior_weights=p0_rec)
            _, q_joint = entropy_pool_analogs(trajectories, view_h, view_targets, prior_weights=p0_joint)

            actual_fwd = p[t + H] / p[t] - 1.0

            q21_unif = q_unif[-1, :]
            q21_rec = q_rec[-1, :]
            q21_joint = q_joint[-1, :]

            crps_unif.append(compute_crps(actual_fwd, q21_unif))
            crps_recency.append(compute_crps(actual_fwd, q21_rec))
            crps_joint.append(compute_crps(actual_fwd, q21_joint))

            cov_unif.append(1 if (q21_unif[0] <= actual_fwd <= q21_unif[-1]) else 0)
            cov_joint.append(1 if (q21_joint[0] <= actual_fwd <= q21_joint[-1]) else 0)

        if len(crps_unif) == 0:
            continue

        results.append({
            "asset": aid,
            "crps_unif": np.mean(crps_unif),
            "crps_rec": np.mean(crps_recency),
            "crps_joint": np.mean(crps_joint),
            "cov_unif": np.mean(cov_unif) * 100,
            "cov_joint": np.mean(cov_joint) * 100,
            "crps_impr": (1.0 - np.mean(crps_joint) / max(np.mean(crps_unif), 1e-6)) * 100,
        })

    df_res = pd.DataFrame(results)
    print(f"\n{'Asset':8} {'CRPS(Unif)':>11} {'CRPS(Recency)':>14} {'CRPS(JointPrior)':>17} {'CRPS Impr%':>11} {'Cov90(Unif)':>12} {'Cov90(Joint)':>13}")
    print("-" * 92)
    for _, r in df_res.iterrows():
        print(f"{r['asset']:8} {r['crps_unif']:11.4f} {r['crps_rec']:14.4f} {r['crps_joint']:17.4f} {r['crps_impr']:10.1f}% {r['cov_unif']:11.1f}% {r['cov_joint']:12.1f}%")
    print("-" * 92)
    print(f"{'MEAN':8} {df_res['crps_unif'].mean():11.4f} {df_res['crps_rec'].mean():14.4f} {df_res['crps_joint'].mean():17.4f} {df_res['crps_impr'].mean():10.1f}% {df_res['cov_unif'].mean():11.1f}% {df_res['cov_joint'].mean():12.1f}%")
    return df_res


# ==============================================================================
# EXPERIMENT C: EMPIRICAL BAYES (JAMES-STEIN) SHRINKAGE ON KELLY SIZING
# ==============================================================================

def run_experiment_c_empirical_bayes_kelly():
    print("\n" + "=" * 80)
    print("EXPERIMENT C: Empirical Bayes (James-Stein) Shrinkage on Kelly Sizing")
    print("Testing if shrinking small-sample asset win rates to grand mean reduces drawdowns")
    print("=" * 80)

    K = 30
    lookback = 63
    start_capital = 1000.0

    # Collect trade outcomes sequentially across time for all assets
    # Step 1: Pre-generate chronological trade stream for each asset
    asset_trades = {aid: [] for aid in ASSETS}

    for aid in ASSETS:
        ad = load_asset(aid)
        p = ad.p
        dates = ad.dates
        n = len(p)
        is_crypto = aid in ("BTC", "ETH")
        leverage = 2.0 if is_crypto else 4.0
        base_margin = 0.10 if is_crypto else 0.30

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

        for t in eval_indices:
            curr_pat_idx = t - lookback
            if curr_pat_idx < 252:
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

            analog_median_end = np.median(trajectories[-1, :])
            if abs(analog_median_end) < 0.005:
                continue
            direction = 1 if analog_median_end > 0 else -1

            actual_path = p[t + 1 : t + H + 1] / p[t] - 1.0
            actual_return = actual_path[-1] * direction
            cost = 0.0063
            net_return = actual_return * leverage - cost

            asset_trades[aid].append({
                "date": dates[t],
                "aid": aid,
                "net_return": net_return,
                "is_win": net_return > 0,
                "is_crypto": is_crypto,
                "base_margin": base_margin,
            })

    # Combine and sort trades chronologically
    all_trades = []
    for aid, trs in asset_trades.items():
        all_trades.extend(trs)
    all_trades.sort(key=lambda x: x["date"])

    print(f"Total evaluated multi-asset trade episodes: {len(all_trades)}")

    # Sizing simulation engines
    # Strategies:
    # 1. Baseline Static Margin (30% stock / 10% crypto)
    # 2. Rolling Unshrunk Quarter-Kelly (using last 20 trades of this asset)
    # 3. Empirical Bayes Shrunk Quarter-Kelly (James-Stein shrinkage toward cross-asset mean)
    # 4. Joint EB-Kelly + 5% Drawdown Cap

    strategies = [
        "Baseline (Static Margin)",
        "Rolling Unshrunk Kelly",
        "Empirical Bayes Shrunk Kelly",
        "EB-Kelly + Cap",
    ]

    equity = {s: [start_capital] for s in strategies}
    history_per_asset = {aid: [] for aid in ASSETS}

    for trade in all_trades:
        aid = trade["aid"]
        r = trade["net_return"]
        is_crypto = trade["is_crypto"]
        base_m = trade["base_margin"]

        # Update historical record for this asset
        hist = history_per_asset[aid]

        # 1. Baseline size
        m_base = base_m

        # 2. Rolling Unshrunk Kelly
        if len(hist) < 10:
            m_unshrunk = base_m
            m_eb = base_m
        else:
            recent = hist[-25:] # rolling window
            wins = [x for x in recent if x > 0]
            losses = [x for x in recent if x < 0]
            p_hat = len(wins) / len(recent)
            avg_w = np.mean(wins) if len(wins) > 0 else 0.10
            avg_l = abs(np.mean(losses)) if len(losses) > 0 else 0.08
            b_hat = avg_w / max(avg_l, 1e-4)

            # Unshrunk Kelly
            f_star = (p_hat * (b_hat + 1.0) - 1.0) / max(b_hat, 1e-4)
            m_unshrunk = float(np.clip(0.25 * f_star, 0.02, 0.45))

            # 3. Empirical Bayes (James-Stein) Shrinkage
            # Pool recent win rates across all assets that have history
            all_p_hats = []
            for other_aid in ASSETS:
                o_hist = history_per_asset[other_aid][-25:]
                if len(o_hist) >= 5:
                    all_p_hats.append(np.mean([x > 0 for x in o_hist]))

            grand_p = float(np.mean(all_p_hats)) if len(all_p_hats) >= 3 else 0.55
            # Sample variance of proportion
            s2_i = (p_hat * (1.0 - p_hat)) / len(recent)
            var_between = float(np.var(all_p_hats)) if len(all_p_hats) >= 3 else 0.01
            tau2 = max(0.001, var_between - np.mean([s2_i]))
            shrinkage_B = s2_i / (s2_i + tau2)
            shrinkage_B = np.clip(shrinkage_B, 0.10, 0.85)

            # Shrunk win rate toward ensemble prior
            p_tilde = (1.0 - shrinkage_B) * p_hat + shrinkage_B * grand_p

            f_star_eb = (p_tilde * (b_hat + 1.0) - 1.0) / max(b_hat, 1e-4)
            m_eb = float(np.clip(0.25 * f_star_eb, 0.02, 0.45))

        m_eb_cap = min(m_eb, 0.25 if not is_crypto else 0.10)

        # Apply trade outcome to equity
        sizes = {
            "Baseline (Static Margin)": m_base,
            "Rolling Unshrunk Kelly": m_unshrunk,
            "Empirical Bayes Shrunk Kelly": m_eb,
            "EB-Kelly + Cap": m_eb_cap,
        }

        for s in strategies:
            sz = sizes[s]
            curr_eq = equity[s][-1]
            pnl_amt = curr_eq * sz * r
            new_eq = max(curr_eq + pnl_amt, 1.0)
            equity[s].append(new_eq)

        history_per_asset[aid].append(r)

    # Compute comparative performance
    summary = []
    for s in strategies:
        eq = np.array(equity[s])
        peak = np.maximum.accumulate(eq)
        dd = (eq - peak) / peak
        max_dd = float(np.min(dd)) * 100.0

        n_years = 10.75
        cagr = ((eq[-1] / start_capital) ** (1.0 / n_years) - 1.0) * 100.0

        rets = np.diff(eq) / eq[:-1]
        sharpe = (np.mean(rets) / (np.std(rets) + 1e-9)) * np.sqrt(52)
        downside = rets[rets < 0]
        sortino = (np.mean(rets) / (np.std(downside) + 1e-9)) * np.sqrt(52) if len(downside) > 0 else 0.0
        calmar = cagr / abs(max_dd) if abs(max_dd) > 0 else 0.0

        summary.append({
            "Strategy": s,
            "Terminal $": eq[-1],
            "CAGR%": cagr,
            "MaxDD%": max_dd,
            "Sharpe": sharpe,
            "Sortino": sortino,
            "Calmar": calmar,
        })

    df_sum = pd.DataFrame(summary)
    print(f"\n{'Sizing Strategy':32} {'Terminal $':>14} {'CAGR%':>9} {'MaxDD%':>9} {'Sharpe':>8} {'Sortino':>9} {'Calmar':>8}")
    print("-" * 94)
    for _, r in df_sum.iterrows():
        print(f"{r['Strategy']:32} ${r['Terminal $']:13.2f} {r['CAGR%']:8.2f}% {r['MaxDD%']:8.2f}% {r['Sharpe']:8.2f} {r['Sortino']:9.2f} {r['Calmar']:8.2f}")
    print("-" * 94)
    return df_sum


# ==============================================================================
# EXPERIMENT D: MINNESOTA-STYLE VOLATILITY PRIOR FOR CONFORMAL BRACKETS
# ==============================================================================

def run_experiment_d_minnesota_vol_prior():
    print("\n" + "=" * 80)
    print("EXPERIMENT D: Minnesota-Style Volatility Prior for Analog Conformal Brackets")
    print("Testing if shrinking analog path dispersion to unconditional vol stabilizes brackets")
    print("=" * 80)

    K = 30
    lookback = 63
    w_prior = 0.35 # Weight given to Minnesota long-term volatility prior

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

        pnl_raw = []
        pnl_minnesota = []
        stopped_raw = 0
        stopped_minnesota = 0
        tp_raw = 0
        tp_minnesota = 0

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

            median_fwd = np.median(trajectories[-1, :])
            if abs(median_fwd) < 0.005:
                continue
            direction = 1 if median_fwd > 0 else -1

            # 1. Raw Empirical Analog Brackets
            q10_raw = np.quantile(trajectories[-1, :], 0.10)
            q90_raw = np.quantile(trajectories[-1, :], 0.90)
            if direction == 1:
                tp_dist_raw = max(q90_raw, 0.03)
                sl_dist_raw = max(-q10_raw, 0.02)
            else:
                tp_dist_raw = max(-q10_raw, 0.03)
                sl_dist_raw = max(q90_raw, 0.02)

            # 2. Minnesota-Style Volatility Shrunk Brackets
            # Historical unconditional 21-day volatility anchor: sigma_21 = sigma_daily * sqrt(21)
            hist_daily_vol = np.nanmedian(vol[max(0, t - 504) : t])
            prior_sigma_21 = hist_daily_vol * np.sqrt(21)

            # Analog empirical standard deviation
            analog_sigma_21 = np.std(trajectories[-1, :])
            shrunk_sigma_21 = np.sqrt((1.0 - w_prior) * (analog_sigma_21 ** 2) + w_prior * (prior_sigma_21 ** 2))

            # Minnesota brackets scaled by shrunk volatility
            tp_dist_mn = max(1.5 * shrunk_sigma_21, 0.03)
            sl_dist_mn = max(1.0 * shrunk_sigma_21, 0.02)

            # Simulate intra-trade bar-by-bar path
            actual_bars = p[t + 1 : t + H + 1] / p[t] - 1.0
            actual_dir_path = direction * actual_bars

            # Check execution for Raw brackets
            res_raw = actual_dir_path[-1] # default expiration at horizon
            for step_ret in actual_dir_path:
                if step_ret >= tp_dist_raw:
                    res_raw = tp_dist_raw
                    tp_raw += 1
                    break
                elif step_ret <= -sl_dist_raw:
                    res_raw = -sl_dist_raw
                    stopped_raw += 1
                    break
            pnl_raw.append(res_raw)

            # Check execution for Minnesota brackets
            res_mn = actual_dir_path[-1]
            for step_ret in actual_dir_path:
                if step_ret >= tp_dist_mn:
                    res_mn = tp_dist_mn
                    tp_minnesota += 1
                    break
                elif step_ret <= -sl_dist_mn:
                    res_mn = -sl_dist_mn
                    stopped_minnesota += 1
                    break
            pnl_minnesota.append(res_mn)

        if len(pnl_raw) == 0:
            continue

        pnl_raw_arr = np.array(pnl_raw)
        pnl_mn_arr = np.array(pnl_minnesota)
        total_trades = len(pnl_raw)

        pf_raw = float(np.sum(pnl_raw_arr[pnl_raw_arr > 0]) / max(abs(np.sum(pnl_raw_arr[pnl_raw_arr < 0])), 1e-6))
        pf_mn = float(np.sum(pnl_mn_arr[pnl_mn_arr > 0]) / max(abs(np.sum(pnl_mn_arr[pnl_mn_arr < 0])), 1e-6))

        results.append({
            "asset": aid,
            "trades": total_trades,
            "win_rate_raw": np.mean(pnl_raw_arr > 0) * 100,
            "win_rate_mn": np.mean(pnl_mn_arr > 0) * 100,
            "pf_raw": pf_raw,
            "pf_mn": pf_mn,
            "mean_ret_raw": np.mean(pnl_raw_arr) * 100,
            "mean_ret_mn": np.mean(pnl_mn_arr) * 100,
        })

    df_res = pd.DataFrame(results)
    print(f"\n{'Asset':8} {'Trades':>6} {'WinRate(Raw)':>13} {'WinRate(MN)':>12} {'PF(Raw)':>9} {'PF(MN)':>8} {'MeanRet(Raw)':>13} {'MeanRet(MN)':>12}")
    print("-" * 88)
    for _, r in df_res.iterrows():
        print(f"{r['asset']:8} {int(r['trades']):6d} {r['win_rate_raw']:12.1f}% {r['win_rate_mn']:11.1f}% {r['pf_raw']:9.2f} {r['pf_mn']:8.2f} {r['mean_ret_raw']:12.2f}% {r['mean_ret_mn']:11.2f}%")
    print("-" * 88)
    print(f"{'MEAN':8} {int(df_res['trades'].mean()):6d} {df_res['win_rate_raw'].mean():12.1f}% {df_res['win_rate_mn'].mean():11.1f}% {df_res['pf_raw'].mean():9.2f} {df_res['pf_mn'].mean():8.2f} {df_res['mean_ret_raw'].mean():12.2f}% {df_res['mean_ret_mn'].mean():12.2f}%")
    return df_res


def main():
    t0 = time.time()
    print("=" * 80)
    print("OMNIKNN QUANTITATIVE RESEARCH: BAYESIAN PRIORS EMPIRICAL SUITE")
    print("Testing 4 Prior Innovations across 9 Assets (2016-2026 Walk-Forward)")
    print("=" * 80)

    # 1. Beta-Binomial Drift Prior
    res_a = run_experiment_a_drift_prior()

    # 2. Informative Priors in Entropy Pooling
    res_b = run_experiment_b_entropy_pooling_priors()

    # 3. Empirical Bayes Kelly Sizing
    res_c = run_experiment_c_empirical_bayes_kelly()

    # 4. Minnesota Volatility Prior Brackets
    res_d = run_experiment_d_minnesota_vol_prior()

    print("\n" + "=" * 80)
    print(f"ALL 4 BAYESIAN PRIOR EXPERIMENTS COMPLETED IN {time.time() - t0:.1f}s")
    print("=" * 80)


if __name__ == "__main__":
    main()
