"""
Research Test Suite: Advanced Frontier Quantitative Optimizations
Benchmarking 4 Next-Level Hypotheses across 9 Hub Assets (2016–2026 Walk-Forward):

  1. Test 1: Fractional Differentiation (d in [0.35, 0.45]) for Analog Memory
     - Preserves stationarity (no unit root explosion) while retaining high correlation (>0.70)
       with price levels, enabling KNN to recognize multi-month cycles and base formations.
  2. Test 2: Conformal Non-Conformity Gating (The "Black Swan" Abstention Gate)
     - Measures analog match quality. If top-K neighbor correlation falls into the bottom 15%
       historical quantile (unprecedented regime), the model safely ABSTAINS (100% cash).
  3. Test 3: Asymmetric Adverse-Convexity Short Sizing
     - Adjusts short position sizing for upside squeeze risk and adverse leverage expansion
       via analog right-tail skewness penalty.
  4. Test 4: Dynamic No-Trade Buffers (Tracking-Error Band Rebalancing)
     - Applies Donker-Litterman no-trade bandwidths in Trade Brain to eliminate micro-rebalancing
       and minimize turnover friction.
"""

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.research._novel_common import ASSETS, TEST_START, load_asset, H
from core.trade_brain import solve_owa_ssd_weights, solve_turnover_regularized_owa_ssd


# ==============================================================================
# TEST 1: FRACTIONAL DIFFERENTIATION FOR ANALOG MEMORY
# ==============================================================================

def get_fractional_weights(d: float, size: int = 64, thres: float = 1e-4) -> np.ndarray:
    """Binomial expansion weights for (1 - B)^d."""
    w = [1.0]
    for k in range(1, size):
        w_k = -w[-1] / k * (d - k + 1)
        if abs(w_k) < thres:
            break
        w.append(w_k)
    return np.array(w)


def fractional_diff(series: np.ndarray, d: float, size: int = 64) -> np.ndarray:
    """Applies causal fractional differentiation with fixed-width memory window."""
    w = get_fractional_weights(d, size=size)
    conv = np.convolve(series, w, mode="valid")
    # Pad start with first valid value to preserve exact array indexing
    pad = np.full(len(w) - 1, conv[0])
    return np.concatenate([pad, conv])


def run_test_1_fractional_diff_memory():
    print("\n" + "=" * 80)
    print("TEST 1: Fractional Differentiation (d=0.38) for Analog Pattern Memory")
    print("Comparing Standard Normalized Patterns vs Long-Memory Fractionally Differentiated Patterns")
    print("=" * 80)

    K = 30
    lookback = 63
    d_frac = 0.38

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

        # 1. Standard patterns (normalized price)
        pats_std = sliding_window_view(p, window_shape=lookback)
        rel_std = pats_std / pats_std[:, [0]] - 1.0
        m_s = np.mean(rel_std, axis=1, keepdims=True)
        s_s = np.std(rel_std, axis=1, keepdims=True)
        s_s[s_s == 0] = 1.0
        norm_std = (rel_std - m_s) / s_s

        # 2. Fractionally differentiated series (preserving cycle memory)
        fd_price = fractional_diff(p, d=d_frac, size=64)
        pats_fd = sliding_window_view(fd_price, window_shape=lookback)
        m_fd = np.mean(pats_fd, axis=1, keepdims=True)
        s_fd = np.std(pats_fd, axis=1, keepdims=True)
        s_fd[s_fd == 0] = 1.0
        norm_fd = (pats_fd - m_fd) / s_fd

        calls_std = []
        calls_fd = []
        actuals = []
        pnl_std = []
        pnl_fd = []

        is_crypto = aid in ("BTC", "ETH")
        leverage = 2.0 if is_crypto else 4.0
        cost = 0.0063

        for t in eval_indices:
            curr_pat_idx = t - lookback
            if curr_pat_idx < 504:
                continue

            max_hs = t - H - lookback
            min_hs = max(0, max_hs - 2500)
            if max_hs - min_hs < K:
                continue

            # Standard search
            v_curr_s = norm_std[curr_pat_idx]
            pool_s = norm_std[min_hs:max_hs]
            corrs_s = (pool_s @ v_curr_s) / lookback
            top_k_s = min_hs + np.argpartition(corrs_s, -K)[-K:]

            # Fractional diff search
            v_curr_fd = norm_fd[curr_pat_idx]
            pool_fd = norm_fd[min_hs:max_hs]
            corrs_fd = (pool_fd @ v_curr_fd) / lookback
            top_k_fd = min_hs + np.argpartition(corrs_fd, -K)[-K:]

            # Trajectories Standard
            trajs_s = np.zeros((H, K))
            for k_idx, hs_idx in enumerate(top_k_s):
                end_p = hs_idx + lookback
                trajs_s[:, k_idx] = p[end_p + 1 : end_p + H + 1] / p[end_p] - 1.0

            # Trajectories Fractional Diff
            trajs_fd = np.zeros((H, K))
            for k_idx, hs_idx in enumerate(top_k_fd):
                end_p = hs_idx + lookback
                trajs_fd[:, k_idx] = p[end_p + 1 : end_p + H + 1] / p[end_p] - 1.0

            med_s = np.median(trajs_s[-1, :])
            med_fd = np.median(trajs_fd[-1, :])

            dir_s = 1 if med_s > 0 else -1
            dir_fd = 1 if med_fd > 0 else -1

            actual_fwd = p[t + H] / p[t] - 1.0
            actual_dir = 1 if actual_fwd > 0 else -1

            calls_std.append(dir_s)
            calls_fd.append(dir_fd)
            actuals.append(actual_dir)

            pnl_std.append(actual_fwd * dir_s * leverage - cost)
            pnl_fd.append(actual_fwd * dir_fd * leverage - cost)

        if len(actuals) == 0:
            continue

        acc_s = np.mean(np.array(calls_std) == np.array(actuals)) * 100
        acc_fd = np.mean(np.array(calls_fd) == np.array(actuals)) * 100

        r_s = np.array(pnl_std)
        r_fd = np.array(pnl_fd)

        pf_s = float(np.sum(r_s[r_s > 0]) / max(abs(np.sum(r_s[r_s < 0])), 1e-6))
        pf_fd = float(np.sum(r_fd[r_fd > 0]) / max(abs(np.sum(r_fd[r_fd < 0])), 1e-6))

        results.append({
            "asset": aid,
            "trades": len(actuals),
            "acc_std": acc_s,
            "acc_fd": acc_fd,
            "uplift_acc": acc_fd - acc_s,
            "pf_std": pf_s,
            "pf_fd": pf_fd,
        })

    df_res = pd.DataFrame(results)
    print(f"\n{'Asset':8} {'Trades':>6} {'Acc(Std)':>10} {'Acc(FracDiff)':>14} {'Uplift(pp)':>12} {'PF(Std)':>9} {'PF(FracDiff)':>14}")
    print("-" * 80)
    for _, r in df_res.iterrows():
        print(f"{r['asset']:8} {int(r['trades']):6d} {r['acc_std']:9.1f}% {r['acc_fd']:13.1f}% {r['uplift_acc']:+11.1f}% {r['pf_std']:9.2f} {r['pf_fd']:14.2f}")
    print("-" * 80)
    print(f"{'MEAN':8} {int(df_res['trades'].mean()):6d} {df_res['acc_std'].mean():9.1f}% {df_res['acc_fd'].mean():13.1f}% {df_res['uplift_acc'].mean():+11.1f}% {df_res['pf_std'].mean():9.2f} {df_res['pf_fd'].mean():14.2f}")
    return df_res


# ==============================================================================
# TEST 2: CONFORMAL NON-CONFORMITY GATING (THE "BLACK SWAN" ABSTENTION GATE)
# ==============================================================================

def run_test_2_conformal_non_conformity_gate():
    print("\n" + "=" * 80)
    print("TEST 2: Conformal Non-Conformity Gating (The 'Black Swan' Abstention Gate)")
    print("Testing if abstaining when analog match quality is alien (< 15th percentile) cuts tail drawdowns")
    print("=" * 80)

    K = 30
    lookback = 63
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
        m = np.mean(pat_rel, axis=1, keepdims=True)
        s = np.std(pat_rel, axis=1, keepdims=True)
        s[s == 0] = 1.0
        pat_norm = (pat_rel - m) / s

        is_crypto = aid in ("BTC", "ETH")
        leverage = 2.0 if is_crypto else 4.0
        cost = 0.0063

        pnl_ungated = []
        pnl_gated = []
        actuals_ungated = []
        calls_ungated = []
        actuals_gated = []
        calls_gated = []

        # Rolling tracker of historical match correlations for conformal thresholding
        match_quality_history = []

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

            top_k_indices = np.argpartition(corrs, -K)[-K:]
            top_k_hs = min_hs + top_k_indices
            mean_match_quality = float(np.mean(corrs[top_k_indices]))

            # Ground truth trade outcome
            trajectories = np.zeros((H, K))
            for k_idx, hs_idx in enumerate(top_k_hs):
                end_p = hs_idx + lookback
                trajectories[:, k_idx] = p[end_p + 1 : end_p + H + 1] / p[end_p] - 1.0

            med_end = np.median(trajectories[-1, :])
            direction = 1 if med_end > 0 else -1

            actual_fwd = p[t + H] / p[t] - 1.0
            actual_dir = 1 if actual_fwd > 0 else -1
            trade_ret = actual_fwd * direction * leverage - cost

            # 1. Ungated baseline
            calls_ungated.append(direction)
            actuals_ungated.append(actual_dir)
            pnl_ungated.append(trade_ret)

            # 2. Conformal Non-Conformity Gating
            # If current match quality is in the bottom 15% of historical memory -> ABSTAIN
            if len(match_quality_history) >= 20:
                conf_threshold = float(np.quantile(match_quality_history, 0.15))
            else:
                conf_threshold = 0.35

            if mean_match_quality >= conf_threshold:
                calls_gated.append(direction)
                actuals_gated.append(actual_dir)
                pnl_gated.append(trade_ret)
            else:
                pnl_gated.append(0.0) # Safe abstention in cash

            match_quality_history.append(mean_match_quality)

        if len(actuals_ungated) == 0:
            continue

        acc_ung = np.mean(np.array(calls_ungated) == np.array(actuals_ungated)) * 100
        acc_gat = np.mean(np.array(calls_gated) == np.array(actuals_gated)) * 100 if len(calls_gated) > 0 else float("nan")

        r_ung = np.array(pnl_ungated)
        r_gat = np.array(pnl_gated)

        pf_ung = float(np.sum(r_ung[r_ung > 0]) / max(abs(np.sum(r_ung[r_ung < 0])), 1e-6))
        pf_gat = float(np.sum(r_gat[r_gat > 0]) / max(abs(np.sum(r_gat[r_gat < 0])), 1e-6))

        worst_loss_ung = float(np.min(r_ung)) * 100
        worst_loss_gat = float(np.min(r_gat[r_gat != 0])) * 100 if np.any(r_gat != 0) else 0.0

        results.append({
            "asset": aid,
            "trades_total": len(pnl_ungated),
            "trades_active": len(calls_gated),
            "abstained_pct": (1.0 - len(calls_gated) / len(pnl_ungated)) * 100,
            "acc_ungated": acc_ung,
            "acc_gated": acc_gat,
            "pf_ungated": pf_ung,
            "pf_gated": pf_gat,
            "worst_ungated": worst_loss_ung,
            "worst_gated": worst_loss_gat,
        })

    df_res = pd.DataFrame(results)
    print(f"\n{'Asset':8} {'Total':>6} {'Active':>7} {'Abstain%':>9} {'Acc(Ung)':>9} {'Acc(Gat)':>9} {'PF(Ung)':>8} {'PF(Gat)':>8} {'WorstLoss(Ung)':>15} {'WorstLoss(Gat)':>15}")
    print("-" * 100)
    for _, r in df_res.iterrows():
        print(f"{r['asset']:8} {int(r['trades_total']):6d} {int(r['trades_active']):7d} {r['abstained_pct']:8.1f}% {r['acc_ungated']:8.1f}% {r['acc_gated']:8.1f}% {r['pf_ungated']:8.2f} {r['pf_gated']:8.2f} {r['worst_ungated']:14.1f}% {r['worst_gated']:14.1f}%")
    print("-" * 100)
    print(f"{'MEAN':8} {int(df_res['trades_total'].mean()):6d} {int(df_res['trades_active'].mean()):7d} {df_res['abstained_pct'].mean():8.1f}% {df_res['acc_ungated'].mean():8.1f}% {df_res['acc_gated'].mean():8.1f}% {df_res['pf_ungated'].mean():8.2f} {df_res['pf_gated'].mean():8.2f} {df_res['worst_ungated'].mean():14.1f}% {df_res['worst_gated'].mean():14.1f}%")
    return df_res


# ==============================================================================
# TEST 3: ASYMMETRIC ADVERSE-CONVEXITY SIZING FOR SHORTS
# ==============================================================================

def run_test_3_asymmetric_convexity_short_sizing():
    print("\n" + "=" * 80)
    print("TEST 3: Asymmetric Adverse-Convexity Sizing for Shorts")
    print("Penalizing short position sizes based on analog upside squeeze skewness")
    print("=" * 80)

    K = 30
    lookback = 63
    start_capital = 1000.0

    all_trades = []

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
        m = np.mean(pat_rel, axis=1, keepdims=True)
        s = np.std(pat_rel, axis=1, keepdims=True)
        s[s == 0] = 1.0
        pat_norm = (pat_rel - m) / s

        is_crypto = aid in ("BTC", "ETH")
        leverage = 2.0 if is_crypto else 4.0
        base_margin = 0.10 if is_crypto else 0.30
        cost = 0.0063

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

            top_k_indices = np.argpartition(corrs, -K)[-K:]
            top_k_hs = min_hs + top_k_indices

            trajectories = np.zeros((H, K))
            for k_idx, hs_idx in enumerate(top_k_hs):
                end_p = hs_idx + lookback
                trajectories[:, k_idx] = p[end_p + 1 : end_p + H + 1] / p[end_p] - 1.0

            med_end = np.median(trajectories[-1, :])
            if abs(med_end) < 0.005:
                continue
            direction = 1 if med_end > 0 else -1

            # Asymmetric Convexity Penalty on Shorts
            # Compute positive tail excursion of analog paths (squeeze risk)
            if direction == -1:
                # Analog moves that went UP against the short
                upside_excursions = np.maximum(trajectories[-1, :], 0.0)
                mean_up = np.mean(upside_excursions)
                std_up = np.std(upside_excursions) + 1e-6
                # Squeeze skewness proxy
                squeeze_skew = float(np.mean((upside_excursions - mean_up) ** 3) / (std_up ** 3))
                # Convexity penalty reduces short margin size when squeeze risk is elevated
                convexity_penalty = 1.0 / (1.0 + 0.40 * max(0.0, squeeze_skew))
                margin_asym = base_margin * convexity_penalty
            else:
                margin_asym = base_margin

            actual_fwd = p[t + H] / p[t] - 1.0
            actual_ret = actual_fwd * direction * leverage - cost

            all_trades.append({
                "date": dates[t],
                "aid": aid,
                "direction": direction,
                "ret": actual_ret,
                "margin_sym": base_margin,
                "margin_asym": margin_asym,
            })

    all_trades.sort(key=lambda x: x["date"])

    # Simulate equity growth
    eq_sym = [start_capital]
    eq_asym = [start_capital]

    short_losses_sym = []
    short_losses_asym = []

    for tr in all_trades:
        r = tr["ret"]
        m_s = tr["margin_sym"]
        m_a = tr["margin_asym"]

        pnl_s = eq_sym[-1] * m_s * r
        pnl_a = eq_asym[-1] * m_a * r

        eq_sym.append(max(eq_sym[-1] + pnl_s, 1.0))
        eq_asym.append(max(eq_asym[-1] + pnl_a, 1.0))

        if tr["direction"] == -1 and r < 0:
            short_losses_sym.append(pnl_s)
            short_losses_asym.append(pnl_a)

    eq_s_arr = np.array(eq_sym)
    eq_a_arr = np.array(eq_asym)

    peak_s = np.maximum.accumulate(eq_s_arr)
    max_dd_s = np.min((eq_s_arr - peak_s) / peak_s) * 100

    peak_a = np.maximum.accumulate(eq_a_arr)
    max_dd_a = np.min((eq_a_arr - peak_a) / peak_a) * 100

    years = 10.75
    cagr_s = ((eq_s_arr[-1] / start_capital) ** (1.0 / years) - 1.0) * 100
    cagr_a = ((eq_a_arr[-1] / start_capital) ** (1.0 / years) - 1.0) * 100

    rets_s = np.diff(eq_s_arr) / eq_s_arr[:-1]
    rets_a = np.diff(eq_a_arr) / eq_a_arr[:-1]

    sharpe_s = (np.mean(rets_s) / (np.std(rets_s) + 1e-9)) * np.sqrt(52)
    sharpe_a = (np.mean(rets_a) / (np.std(rets_a) + 1e-9)) * np.sqrt(52)

    down_s = rets_s[rets_s < 0]
    down_a = rets_a[rets_a < 0]
    sortino_s = (np.mean(rets_s) / (np.std(down_s) + 1e-9)) * np.sqrt(52)
    sortino_a = (np.mean(rets_a) / (np.std(down_a) + 1e-9)) * np.sqrt(52)

    total_short_loss_s = abs(sum(short_losses_sym))
    total_short_loss_a = abs(sum(short_losses_asym))
    loss_reduction = (1.0 - total_short_loss_a / max(total_short_loss_s, 1e-6)) * 100

    print(f"\n{'Metric':32} {'Symmetric Sizing':>20} {'Asymmetric Short Sizing':>25}")
    print("-" * 80)
    print(f"{'Terminal Wealth ($1k start)':32} ${eq_s_arr[-1]:19.2f} ${eq_a_arr[-1]:24.2f}")
    print(f"{'CAGR%':32} {cagr_s:19.2f}% {cagr_a:24.2f}%")
    print(f"{'Max Drawdown%':32} {max_dd_s:19.2f}% {max_dd_a:24.2f}%")
    print(f"{'Sharpe Ratio':32} {sharpe_s:19.2f}  {sharpe_a:24.2f}")
    print(f"{'Sortino Ratio':32} {sortino_s:19.2f}  {sortino_a:24.2f}")
    print(f"{'Total Short Loss ($)':32} ${total_short_loss_s:19.2f} ${total_short_loss_a:24.2f} ({-loss_reduction:+.1f}%)")
    print("-" * 80)

    return {
        "terminal_sym": eq_s_arr[-1],
        "terminal_asym": eq_a_arr[-1],
        "cagr_sym": cagr_s,
        "cagr_asym": cagr_a,
        "max_dd_sym": max_dd_s,
        "max_dd_asym": max_dd_a,
        "sharpe_sym": sharpe_s,
        "sharpe_asym": sharpe_a,
        "sortino_sym": sortino_s,
        "sortino_asym": sortino_a,
    }


# ==============================================================================
# TEST 4: DYNAMIC NO-TRADE BANDS (TRACKING-ERROR BUFFER REBALANCING)
# ==============================================================================

def run_test_4_dynamic_no_trade_buffers():
    print("\n" + "=" * 80)
    print("TEST 4: Dynamic No-Trade Bands (Tracking-Error Buffer Rebalancing)")
    print("Testing if 2% no-trade buffers eliminate micro-churn while preserving risk-adjusted CAGR")
    print("=" * 80)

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
    eval_indices = [i for i in range(start_idx[0], len(df_px) - 5, 5)]

    N = len(ASSETS)
    w_raw = np.full(N, 1.0 / N)
    w_buf = np.full(N, 1.0 / N)

    buffer_threshold = 0.02 # 2% no-trade band
    cost_rate = 0.0005

    turnover_raw = []
    turnover_buf = []
    rebalances_raw = 0
    rebalances_buf = 0

    pnl_raw = [1000.0]
    pnl_buf = [1000.0]

    for t in eval_indices:
        if t < 126:
            continue

        win_r = rets.iloc[t - 63 : t].values
        win_b = bench_rets[t - 63 : t]

        # Target optimal weights from OWA-SSD
        w_target = solve_owa_ssd_weights(win_r, win_b, max_weight=0.35)

        # 1. Raw Rebalance (Full execution)
        to_raw = 0.5 * np.sum(np.abs(w_target - w_raw))
        turnover_raw.append(to_raw)
        if to_raw > 1e-4:
            rebalances_raw += 1

        # 2. Buffered Rebalance (Donker-Litterman No-Trade Band)
        w_new_buf = w_buf.copy()
        for i in range(N):
            diff = abs(w_target[i] - w_buf[i])
            if diff > buffer_threshold:
                w_new_buf[i] = w_target[i]
        
        # Renormalize surviving buffered weights
        s = np.sum(w_new_buf)
        if s > 1.0:
            w_new_buf /= s

        to_buf = 0.5 * np.sum(np.abs(w_new_buf - w_buf))
        turnover_buf.append(to_buf)
        if to_buf > 1e-4:
            rebalances_buf += 1

        # Forward 5-day return
        fwd_ret = df_px.iloc[min(t + 5, len(df_px) - 1)].values / df_px.iloc[t].values - 1.0

        r_raw = np.dot(w_target, fwd_ret) - to_raw * cost_rate
        r_buf = np.dot(w_new_buf, fwd_ret) - to_buf * cost_rate

        pnl_raw.append(pnl_raw[-1] * (1.0 + r_raw))
        pnl_buf.append(pnl_buf[-1] * (1.0 + r_buf))

        w_raw = w_target
        w_buf = w_new_buf

    pnl_raw_arr = np.array(pnl_raw)
    pnl_buf_arr = np.array(pnl_buf)

    years = 10.75
    cagr_raw = ((pnl_raw_arr[-1] / 1000.0) ** (1.0 / years) - 1.0) * 100
    cagr_buf = ((pnl_buf_arr[-1] / 1000.0) ** (1.0 / years) - 1.0) * 100

    peak_raw = np.maximum.accumulate(pnl_raw_arr)
    max_dd_raw = np.min((pnl_raw_arr - peak_raw) / peak_raw) * 100

    peak_buf = np.maximum.accumulate(pnl_buf_arr)
    max_dd_buf = np.min((pnl_buf_arr - peak_buf) / peak_buf) * 100

    mean_to_raw = np.mean(turnover_raw) * 100
    mean_to_buf = np.mean(turnover_buf) * 100

    rets_raw = np.diff(pnl_raw_arr) / pnl_raw_arr[:-1]
    rets_buf = np.diff(pnl_buf_arr) / pnl_buf_arr[:-1]

    sharpe_raw = (np.mean(rets_raw) / (np.std(rets_raw) + 1e-9)) * np.sqrt(52)
    sharpe_buf = (np.mean(rets_buf) / (np.std(rets_buf) + 1e-9)) * np.sqrt(52)

    churn_cut = (1.0 - mean_to_buf / max(mean_to_raw, 1e-6)) * 100
    trades_cut = (1.0 - rebalances_buf / max(rebalances_raw, 1)) * 100

    print(f"\n{'Metric':32} {'Raw Weekly Rebalance':>22} {'2% Buffered Rebalance':>24}")
    print("-" * 80)
    print(f"{'Active Rebalance Events':32} {rebalances_raw:21d} {rebalances_buf:23d} ({-trades_cut:+.1f}%)")
    print(f"{'Mean Weekly Turnover':32} {mean_to_raw:21.2f}% {mean_to_buf:23.2f}% ({-churn_cut:+.1f}%)")
    print(f"{'Terminal Wealth ($1k start)':32} ${pnl_raw_arr[-1]:20.2f} ${pnl_buf_arr[-1]:22.2f}")
    print(f"{'CAGR%':32} {cagr_raw:21.2f}% {cagr_buf:23.2f}%")
    print(f"{'Max Drawdown%':32} {max_dd_raw:21.2f}% {max_dd_buf:23.2f}%")
    print(f"{'Sharpe Ratio':32} {sharpe_raw:21.2f}  {sharpe_buf:23.2f}")
    print("-" * 80)

    return {
        "rebalances_raw": rebalances_raw,
        "rebalances_buf": rebalances_buf,
        "mean_to_raw": mean_to_raw,
        "mean_to_buf": mean_to_buf,
        "terminal_raw": pnl_raw_arr[-1],
        "terminal_buf": pnl_buf_arr[-1],
        "cagr_raw": cagr_raw,
        "cagr_buf": cagr_buf,
        "max_dd_raw": max_dd_raw,
        "max_dd_buf": max_dd_buf,
        "sharpe_raw": sharpe_raw,
        "sharpe_buf": sharpe_buf,
    }


def main():
    t0 = time.time()
    print("=" * 80)
    print("OMNIKNN ADVANCED FRONTIER QUANTITATIVE SUITE")
    print("Testing 4 Novel Enhancements across 9 Hub Assets (2016–2026 Walk-Forward)")
    print("=" * 80)

    # 1. Fractional Differentiation Memory
    run_test_1_fractional_diff_memory()

    # 2. Conformal Non-Conformity Gating
    run_test_2_conformal_non_conformity_gate()

    # 3. Asymmetric Short Sizing
    run_test_3_asymmetric_convexity_short_sizing()

    # 4. Dynamic No-Trade Buffers
    run_test_4_dynamic_no_trade_buffers()

    print("\n" + "=" * 80)
    print(f"ALL 4 ADVANCED FRONTIER TESTS COMPLETED IN {time.time() - t0:.1f}s")
    print("=" * 80)


if __name__ == "__main__":
    main()
