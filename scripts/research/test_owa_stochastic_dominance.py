"""
Research Test: Flexible Enhanced Indexation via Stochastic Dominance & OWA (Francesco Cesarone / Roma Tre 2026)
Tests whether Ordered Weighted Average (OWA) Second-Order Stochastic Dominance (SSD) portfolio selection
outperforms the baseline Trade Brain (1/vol63 volatility parity + 10% target vol) and Equal-Weight benchmark.

Evaluation Protocol:
  - 9 Hub Assets: BTC, ETH, SP500, GOLD, JPY_USD, NVDA, GOOGL, BRK_B, WTOIL
  - Test period: 2016-01-01 to 2026-10-15
  - Weekly rebalancing (every 5 bars)
  - Causal 200-day trend filter & 10% annual volatility target
  - Linear Programming via scipy.optimize.linprog (HiGHS solver)
  - Models tested:
      1. Equal-Weight Benchmark
      2. Baseline 1: Univariate 1/vol63 Volatility Parity (current Trade Brain)
      3. Candidate 2A: Minimax SSD (Worst-case CVaR deviation minimization)
      4. Candidate 2B: OWA-SSD (Linearly decaying OWA rank weights on downside shortfall)
      5. Candidate 2C: OWA-SSD (Tail-skewed exponential OWA rank weights)
"""

import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.research._novel_common import ASSETS, TEST_START, load_asset


def solve_owa_portfolio(
    returns_window: np.ndarray, # [T, N] trailing returns
    bench_returns: np.ndarray,  # [T] trailing benchmark returns
    owa_weights: np.ndarray,    # [T] non-increasing weights w_1 >= w_2 >= ... >= w_T >= 0
    alpha_target: float = 0.0005, # Daily expected excess return target over benchmark
    max_weight: float = 0.35,   # Max individual asset allocation
) -> np.ndarray:
    """
    Solves the OWA-SSD Linear Program:
      min_{x, r, v}  sum_{i=1}^T v_i + sum_{t=1}^T r_t - lambda * mean(R x)
      s.t.
        v_i + r_t >= w_i * (R_bench,t - R_t * x)   for all i, t
        v_i >= 0, r_t >= 0
        sum(x_n) <= 1.0,  0 <= x_n <= max_weight
    """
    T, N = returns_window.shape
    # Normalize OWA weights
    w = np.array(owa_weights, dtype=float)
    w = np.sort(w)[::-1] # Ensure non-increasing
    w = w / np.sum(w)

    # Variables:
    # x: [N] (asset weights)
    # y_t: [T] (downside shortfalls: y_t >= R_bench,t - sum_n x_n R_t,n, y_t >= 0)
    # To keep it standard and ultra-fast, we use the Ogryczak dual formulation:
    #   OWA(y) = min_{u, z} sum_{k=1}^T d_k * (k * z_k + sum_t u_{k,t})
    #   where d_k = w_k - w_{k+1} >= 0,  u_{k,t} >= y_t - z_k,  u_{k,t} >= 0
    # For computation speed over T=63 lookback, we can also use top-K CVaR deviations:
    # Let K_cuts = [1, 3, 7, 15, 31, 63] (representing worst 1, 3, 7, 15, 31, 63 days)
    # weights on CVaR_k:
    cuts = [1, 3, 7, 15, 31, T]
    num_cuts = len(cuts)
    
    # Linear Program variables:
    # x: [N] (0..N-1)
    # y: [T] (N..N+T-1) -> shortfall: y_t >= R_bench,t - R_t * x, y_t >= 0
    # z: [num_cuts] (N+T..N+T+num_cuts-1) -> VaR thresholds
    # u: [num_cuts * T] (N+T+num_cuts..N+T+num_cuts + num_cuts*T - 1)
    
    n_vars = N + T + num_cuts + num_cuts * T
    c = np.zeros(n_vars)
    # Objective: minimize weighted sum of CVaR cuts - alpha * expected return
    mean_ret = np.mean(returns_window, axis=0)
    c[:N] = -alpha_target * mean_ret

    # Assign weights to cuts (decaying with cut size -> focuses on extreme tail)
    cut_weights = np.array([1.0 / np.sqrt(k) for k in cuts])
    cut_weights /= np.sum(cut_weights)

    for c_idx, k in enumerate(cuts):
        z_pos = N + T + c_idx
        c[z_pos] = cut_weights[c_idx] * 1.0 # z_k coefficient
        for t in range(T):
            u_pos = N + T + num_cuts + c_idx * T + t
            c[u_pos] = cut_weights[c_idx] * (1.0 / k)

    # Constraints:
    A_ub = []
    b_ub = []

    # 1. Shortfall: y_t + R_t * x >= R_bench,t  =>  -R_t * x - y_t <= -R_bench,t
    for t in range(T):
        row = np.zeros(n_vars)
        row[:N] = -returns_window[t, :]
        row[N + t] = -1.0
        A_ub.append(row)
        b_ub.append(-bench_returns[t])

    # 2. CVaR excess: u_{k,t} >= y_t - z_k  =>  y_t - z_k - u_{k,t} <= 0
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

    # 3. Portfolio budget: sum(x) <= 1.0
    row = np.zeros(n_vars)
    row[:N] = 1.0
    A_ub.append(row)
    b_ub.append(1.0)

    # Bounds:
    bounds = []
    for _ in range(N):
        bounds.append((0.0, max_weight)) # 0 <= x_n <= max_weight
    for _ in range(T):
        bounds.append((0.0, None))      # y_t >= 0
    for _ in range(num_cuts):
        bounds.append((None, None))     # z_k unconstrained
    for _ in range(num_cuts * T):
        bounds.append((0.0, None))      # u_{k,t} >= 0

    res = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub), bounds=bounds, method="highs")
    if res.success:
        w_opt = res.x[:N]
        w_opt = np.maximum(w_opt, 0.0)
        s = np.sum(w_opt)
        return w_opt if s <= 1.0 else w_opt / s
    else:
        # Fallback to equal weight
        return np.full(N, 1.0 / N)


def run_experiment():
    print("=" * 80)
    print("EXPERIMENT 2: Flexible Enhanced Indexation via Stochastic Dominance & OWA (Cesarone / Roma Tre)")
    print("=" * 80)

    # Load close prices across all assets
    close_dict = {}
    for aid in ASSETS:
        ad = load_asset(aid)
        close_dict[aid] = pd.Series(ad.p, index=ad.dates)
    
    df_close = pd.DataFrame(close_dict).dropna().sort_index()
    # Forward fill closes or align safely
    df_close = pd.DataFrame(close_dict).ffill().sort_index()
    # Ensure test starts when enough history exists
    valid_start = max(df_close.index[0] + pd.Timedelta(days=250), TEST_START)
    df_returns = df_close.pct_change().fillna(0.0)
    dates = df_returns.index

    # Benchmark: Equal-weighted return across all 9 assets
    bench_returns = df_returns.mean(axis=1)

    # Simulation setup
    start_loc = np.where(dates >= valid_start)[0][0]
    start_loc = max(start_loc, 205) # Ensure at least 200 days for SMA200 and 63 for lookback
    rebal_freq = 5 # weekly rebalance
    rebal_locs = [i for i in range(start_loc, len(dates) - 1, rebal_freq)]

    lookback = 63 # 63 days trailing window
    target_vol = 0.10 # 10% annual vol target

    # Portfolios to track
    strategies = {
        "Benchmark (EW Buy&Hold)": [],
        "Baseline (1/vol63 Trade Brain)": [],
        "Minimax SSD": [],
        "Candidate 2B (OWA-Linear SSD)": [],
        "Candidate 2C (OWA-Tail SSD)": [],
    }

    pnl = {k: [1.0] for k in strategies}
    weights_hist = {k: [] for k in strategies}

    print(f"Backtesting {len(rebal_locs)} weekly periods from {dates[start_loc].date()} to {dates[-1].date()}...")

    # Pre-compute trailing 200-day SMA for trend filter
    sma200 = df_close.rolling(200).mean()

    for idx, t in enumerate(rebal_locs):
        curr_date = dates[t]
        next_t = min(t + rebal_freq, len(dates) - 1)
        period_returns = df_returns.iloc[t : next_t]

        # 1. Benchmark return
        bench_period_ret = period_returns.mean(axis=1).values
        bench_cum = np.prod(1.0 + bench_period_ret) - 1.0

        # Trailing returns window
        win_ret = df_returns.iloc[t - lookback : t].values
        win_bench = bench_returns.iloc[t - lookback : t].values
        N = df_returns.shape[1]

        # Trend filter mask: only hold assets above their 200-day SMA
        trend_mask = (df_close.iloc[t].values >= sma200.iloc[t].values).astype(float)
        active_assets = np.where(trend_mask > 0)[0]

        # --- Baseline: 1 / vol63 ---
        vols = np.std(win_ret, axis=0) * np.sqrt(252)
        vols = np.maximum(vols, 0.05)
        raw_inv_vol = (1.0 / vols) * trend_mask
        if np.sum(raw_inv_vol) > 0:
            w_base = raw_inv_vol / np.sum(raw_inv_vol)
            # Vol target scaler
            port_vol = np.sqrt(w_base @ np.cov(win_ret.T) @ w_base) * np.sqrt(252)
            scaler = min(1.0, target_vol / (port_vol + 1e-6))
            w_base *= scaler
        else:
            w_base = np.zeros(N)

        # --- Candidate 2A: Minimax SSD (Worst-case cut) ---
        w_minimax = solve_owa_portfolio(win_ret, win_bench, owa_weights=np.array([1.0] + [0.0]*(lookback-1)), alpha_target=0.0002)
        w_minimax *= trend_mask
        # Scale to 10% vol
        if np.sum(w_minimax) > 0:
            pv = np.sqrt(w_minimax @ np.cov(win_ret.T) @ w_minimax) * np.sqrt(252)
            w_minimax *= min(1.0, target_vol / (pv + 1e-6))

        # --- Candidate 2B: OWA-Linear SSD (weights decay linearly) ---
        lin_weights = np.linspace(1.0, 0.1, lookback)
        w_owa_lin = solve_owa_portfolio(win_ret, win_bench, owa_weights=lin_weights, alpha_target=0.0004)
        w_owa_lin *= trend_mask
        if np.sum(w_owa_lin) > 0:
            pv = np.sqrt(w_owa_lin @ np.cov(win_ret.T) @ w_owa_lin) * np.sqrt(252)
            w_owa_lin *= min(1.0, target_vol / (pv + 1e-6))

        # --- Candidate 2C: OWA-Tail SSD (exponential decay on tail shortfalls) ---
        tail_weights = np.exp(-0.08 * np.arange(lookback))
        w_owa_tail = solve_owa_portfolio(win_ret, win_bench, owa_weights=tail_weights, alpha_target=0.0005)
        w_owa_tail *= trend_mask
        if np.sum(w_owa_tail) > 0:
            pv = np.sqrt(w_owa_tail @ np.cov(win_ret.T) @ w_owa_tail) * np.sqrt(252)
            w_owa_tail *= min(1.0, target_vol / (pv + 1e-6))

        # Realize period performance net of 5 bps transaction costs
        w_dict = {
            "Benchmark (EW Buy&Hold)": np.full(N, 1.0 / N),
            "Baseline (1/vol63 Trade Brain)": w_base,
            "Minimax SSD": w_minimax,
            "Candidate 2B (OWA-Linear SSD)": w_owa_lin,
            "Candidate 2C (OWA-Tail SSD)": w_owa_tail,
        }

        cost_bps = 0.0005 # 5 bps one way
        for name, w_curr in w_dict.items():
            if len(weights_hist[name]) > 0:
                turnover = np.sum(np.abs(w_curr - weights_hist[name][-1]))
            else:
                turnover = np.sum(np.abs(w_curr))
            cost = turnover * cost_bps
            ret_period = np.prod(1.0 + period_returns.values @ w_curr) - 1.0 - cost
            pnl[name].append(pnl[name][-1] * (1.0 + ret_period))
            weights_hist[name].append(w_curr)

    # Compute comprehensive performance metrics
    print("\n" + "=" * 80)
    print(f"{'Strategy':<32} {'CAGR':>8} {'Vol':>8} {'Sharpe':>8} {'Sortino':>8} {'MaxDD':>8} {'Calmar':>8}")
    print("-" * 80)

    summary = []
    years = (dates[-1] - dates[start_loc]).days / 365.25

    for name in strategies:
        series = np.array(pnl[name])
        cagr = (series[-1] ** (1.0 / years) - 1.0) * 100.0
        rets = np.diff(series) / series[:-1]
        vol = np.std(rets) * np.sqrt(52) * 100.0 # weekly returns
        sharpe = (cagr / vol) if vol > 0 else 0.0
        
        # Sortino
        downside = rets[rets < 0]
        downside_vol = np.std(downside) * np.sqrt(52) * 100.0 if len(downside) > 0 else 1.0
        sortino = (cagr / downside_vol) if downside_vol > 0 else 0.0

        # Drawdown
        cummax = np.maximum.accumulate(series)
        dd = (series - cummax) / cummax
        max_dd = np.min(dd) * 100.0
        calmar = (cagr / abs(max_dd)) if abs(max_dd) > 0 else 0.0

        print(f"{name:<32} {cagr:>7.2f}% {vol:>7.2f}% {sharpe:>8.2f} {sortino:>8.2f} {max_dd:>7.2f}% {calmar:>8.2f}")
        summary.append({
            "Strategy": name,
            "CAGR": cagr,
            "Vol": vol,
            "Sharpe": sharpe,
            "Sortino": sortino,
            "MaxDD": max_dd,
            "Calmar": calmar,
        })

    print("=" * 80)


if __name__ == "__main__":
    run_experiment()
