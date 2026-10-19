"""
Research Test: Goal-Based Dynamic Chance-Constrained Position Sizing (Alejandra Peña-Ordieres / MathWorks 2026)
Tests whether chance-constrained drawdown budgeting across historical analog trajectories
reduces portfolio maximum drawdown and improves risk-adjusted returns (Calmar & Sortino)
compared to static 30%/10% Kelly sizing.

Evaluation:
  - 9 Hub Assets: BTC, ETH, SP500, GOLD, JPY_USD, NVDA, GOOGL, BRK_B, WTOIL
  - Test period: 2016-01-01 to 2026-10-15 (non-overlapping 21-bar trade episodes)
  - Leverage: 4x (stocks/forex/commodities), 2x (crypto)
  - High-performance vectorized analog retrieval
"""

import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.research._novel_common import ASSETS, TEST_START, load_asset, H


def chance_constrained_size(
    trajectories: np.ndarray,      # [H, K] analog percentage returns
    direction: int,                # +1 (LONG), -1 (SHORT)
    leverage: float = 4.0,         # Effective trade leverage
    max_margin: float = 0.45,      # Maximum permissible margin
    dd_limit: float = 0.05,        # 5% portfolio drawdown limit on a single trade
    alpha_risk: float = 0.10,      # Maximum 10% probability of breaching dd_limit
) -> float:
    """
    Computes optimal margin size m in [0, max_margin] satisfying:
      P( min_{t in 1..H} (direction * path_k(t) * leverage * m) < -dd_limit ) <= alpha_risk
    """
    K = trajectories.shape[1]
    path_returns = direction * trajectories # [H, K]
    min_excursions = np.min(path_returns, axis=0) # [K] minimum return along path

    adverse = -np.minimum(min_excursions, 0.0) * leverage # [K] >= 0
    worst_acceptable_adverse = np.quantile(adverse, 1.0 - alpha_risk)

    if worst_acceptable_adverse <= 1e-4:
        return max_margin
    
    m_star = dd_limit / worst_acceptable_adverse
    return float(np.clip(m_star, 0.02, max_margin))


def run_experiment():
    print("=" * 80, flush=True)
    print("EXPERIMENT 4: Goal-Based Dynamic Chance-Constrained Sizing (Peña-Ordieres / MathWorks 2026)", flush=True)
    print("=" * 80, flush=True)

    K = 30
    lookback = 63
    start_capital = 1000.0

    strategies = [
        "Baseline (Static 30%/10% Trend)",
        "Quarter Kelly",
        "Candidate 4A (Chance-Constrained 5% DD)",
        "Candidate 4B (Conservative CC 3% DD)",
    ]

    pnl = {s: [start_capital] for s in strategies}
    asset_results = []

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

        # Precompute normalized price patterns
        # Shape: (n - lookback, lookback)
        patterns = sliding_window_view(p, window_shape=lookback)
        # Normalize patterns by their starting price: p_t / p_0 - 1
        pat_rel = patterns / patterns[:, [0]] - 1.0
        # Standardize patterns along lookback axis for fast correlation
        means = np.mean(pat_rel, axis=1, keepdims=True)
        stds = np.std(pat_rel, axis=1, keepdims=True)
        stds[stds == 0] = 1.0
        pat_norm = (pat_rel - means) / stds

        n_trades_asset = 0

        for t in eval_indices:
            # Pattern index for current date t is t - lookback
            curr_pat_idx = t - lookback
            if curr_pat_idx < 252:
                continue

            v_curr = pat_norm[curr_pat_idx]

            # Causal historical pool: ends before t - H
            # Candidate pattern index hs must be such that hs + lookback <= t - H
            max_hs = t - H - lookback
            # Limit candidate pool to trailing 2500 trading days for relevance & speed
            min_hs = max(0, max_hs - 2500)
            if max_hs - min_hs < K:
                continue

            # Vectorized Pearson correlation across historical patterns: [M, lookback] @ [lookback] / lookback
            pool_norm = pat_norm[min_hs:max_hs]
            corrs = (pool_norm @ v_curr) / lookback

            top_k_rel_indices = np.argpartition(corrs, -K)[-K:]
            top_k_hs = min_hs + top_k_rel_indices

            # Extract 21-day trajectories
            trajectories = np.zeros((H, K))
            for k_idx, hs_idx in enumerate(top_k_hs):
                end_of_pat = hs_idx + lookback
                trajectories[:, k_idx] = p[end_of_pat + 1 : end_of_pat + H + 1] / p[end_of_pat] - 1.0

            # Signal from analog median
            analog_median_end = np.median(trajectories[-1, :])
            if abs(analog_median_end) < 0.005:
                continue
            direction = 1 if analog_median_end > 0 else -1

            # Actual realized path & trade outcome
            actual_path = p[t + 1 : t + H + 1] / p[t] - 1.0
            actual_return = actual_path[-1] * direction
            cost = 0.0063
            net_return = actual_return * leverage - cost

            # 1. Baseline Sizing
            ma200 = np.mean(p[max(0, t - 200) : t])
            with_trend = (p[t] >= ma200 and direction == 1) or (p[t] < ma200 and direction == -1)
            m_base = base_margin * (1.5 if with_trend else 0.5)

            # 2. Quarter Kelly Sizing
            m_kelly = base_margin * 0.75

            # 3. Candidate 4A: Chance Constrained (5% DD limit at alpha=0.10)
            m_cc_5 = chance_constrained_size(trajectories, direction, leverage=leverage, max_margin=base_margin * 1.5, dd_limit=0.05, alpha_risk=0.10)

            # 4. Candidate 4B: Conservative Chance Constrained (3% DD limit at alpha=0.08)
            m_cc_3 = chance_constrained_size(trajectories, direction, leverage=leverage, max_margin=base_margin * 1.5, dd_limit=0.03, alpha_risk=0.08)

            sizes = {
                "Baseline (Static 30%/10% Trend)": m_base,
                "Quarter Kelly": m_kelly,
                "Candidate 4A (Chance-Constrained 5% DD)": m_cc_5,
                "Candidate 4B (Conservative CC 3% DD)": m_cc_3,
            }

            for s_name, m_val in sizes.items():
                curr_cap = pnl[s_name][-1]
                pnl_delta = curr_cap * m_val * net_return
                new_cap = max(curr_cap + pnl_delta, 10.0)
                pnl[s_name].append(new_cap)

            n_trades_asset += 1

        print(f"[{aid:7s}] Finished {n_trades_asset} trades.", flush=True)

    print("\n" + "=" * 80, flush=True)
    print(f"{'Sizing Strategy':<42} {'Terminal $':>12} {'CAGR':>8} {'MaxDD':>8} {'Calmar':>8}", flush=True)
    print("-" * 80, flush=True)

    years = 10.75
    for s_name in strategies:
        series = np.array(pnl[s_name])
        term_val = series[-1]
        cagr = (term_val / start_capital) ** (1.0 / years) - 1.0
        cummax = np.maximum.accumulate(series)
        dd = (series - cummax) / cummax
        max_dd = np.min(dd) * 100.0
        calmar = (cagr * 100.0 / abs(max_dd)) if abs(max_dd) > 0 else 0.0

        print(f"{s_name:<42} ${term_val:>11.2f} {cagr*100:>7.2f}% {max_dd:>7.2f}% {calmar:>8.2f}", flush=True)

    print("=" * 80, flush=True)


if __name__ == "__main__":
    run_experiment()
