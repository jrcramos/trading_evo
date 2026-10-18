"""
Workstream 3: Decoupled 1/vol63 Weights + Bures-Wasserstein Portfolio Vol-Budget Scaler (2026-10-17)

Investigates unifying 1/vol63's superior CAGR (+15.34%, 1.23 Sharpe) with Bures-Wasserstein's
drawdown shield (-18.46% vs -23.19% Max Drawdown):
  1. Baseline 1:  Univariate 1/vol63 Volatility Parity (current trade_brain.py baseline)
  2. Baseline 2:  Static Bures-Wasserstein ERC (Idea 11: 0.96 Sharpe, -18.46% MaxDD)
  3. Test 3A:     Decoupled Cross-Sectional Weights (1/vol63) + Bures-Wasserstein Portfolio Budget Scaler
  4. Test 3B:     Downside Semicovariance Bures-Wasserstein Barycenter (Sigma_BW^-) Scaler
  5. Test 3C:     Downside Semicovariance ERC Allocation

Evaluation Protocol:
  - Assets: BTC, ETH, GOLD, GOOGL, JPY_USD, NVDA, SP500, BRK_B, WTOIL
  - Weekly rebalancing (every 5 bars) from 2016-01-01 to 2026-10-17.
  - Causal 200-day SMA + 12M trend filter active across all assets.
  - 10% annual volatility target.
  - Metrics: CAGR, Realized Vol, Vol Tracking Error, Sharpe, Max Drawdown, Calmar Ratio.
"""

import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.research._novel_common import ASSETS, TEST_START, WORK, load_asset, stamp


# -----------------------------------------------------------------------------
# Bures-Wasserstein & Semicovariance Mathematics
# -----------------------------------------------------------------------------

def matrix_sqrt(A: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eigh(A)
    vals = np.maximum(vals, 1e-8)
    return vecs @ np.diag(np.sqrt(vals)) @ vecs.T


def matrix_inv_sqrt(A: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eigh(A)
    vals = np.maximum(vals, 1e-8)
    return vecs @ np.diag(1.0 / np.sqrt(vals)) @ vecs.T


def bures_wasserstein_barycenter(
    cov_matrices: List[np.ndarray],
    weights: List[float],
    max_iter: int = 15,
    tol: float = 1e-6,
) -> np.ndarray:
    """Riemannian fixed-point iteration for the Bures-Wasserstein barycenter."""
    M = len(cov_matrices)
    w = np.array(weights) / np.sum(weights)
    p = cov_matrices[0].shape[0]

    Sigma = np.zeros((p, p))
    for m in range(M):
        Sigma += w[m] * cov_matrices[m]

    for _ in range(max_iter):
        Sigma_sqrt = matrix_sqrt(Sigma)
        Sigma_inv_sqrt = matrix_inv_sqrt(Sigma)

        sum_inner = np.zeros((p, p))
        for m in range(M):
            inner = Sigma_sqrt @ cov_matrices[m] @ Sigma_sqrt
            sum_inner += w[m] * matrix_sqrt(inner)

        Sigma_next = Sigma_inv_sqrt @ (sum_inner @ sum_inner) @ Sigma_inv_sqrt
        Sigma_next = 0.5 * (Sigma_next + Sigma_next.T)

        diff = np.linalg.norm(Sigma_next - Sigma, ord="fro") / (np.linalg.norm(Sigma, ord="fro") + 1e-9)
        Sigma = Sigma_next
        if diff < tol:
            break

    return Sigma


def compute_downside_semicovariance(returns: np.ndarray) -> np.ndarray:
    """Downside semicovariance matrix: r^- = min(r, 0)."""
    r_neg = np.minimum(returns, 0.0)
    T, p = r_neg.shape
    if T < 2:
        return np.eye(p) * 1e-4
    cov = (r_neg.T @ r_neg) / float(T)
    cov_sym = 0.5 * (cov + cov.T)
    return cov_sym + 1e-6 * np.eye(p)


def compute_erc_weights(cov: np.ndarray) -> np.ndarray:
    """Equal Risk Contribution (ERC) cyclical coordinate descent."""
    p = cov.shape[0]
    cov_sym = 0.5 * (cov + cov.T)
    cov_reg = cov_sym + 1e-4 * np.trace(cov_sym) / p * np.eye(p)
    inv_diag = 1.0 / np.sqrt(np.maximum(np.diag(cov_reg), 1e-8))
    w = inv_diag / np.sum(inv_diag)
    for _ in range(15):
        mrc = cov_reg @ w
        mrc_pos = np.maximum(mrc, 1e-8)
        w = w * (1.0 / np.sqrt(mrc_pos))
        w = np.maximum(w, 0.0)
        w_sum = np.sum(w)
        if w_sum > 1e-9:
            w = w / w_sum
        else:
            w = np.ones(p) / p
    return w


# -----------------------------------------------------------------------------
# Portfolio Simulation Pipeline
# -----------------------------------------------------------------------------

def run_bw_vol_scaler_and_semicov():
    print("=" * 120)
    print("WORKSTREAM 3: Decoupled 1/vol63 Weights + Bures-Wasserstein Vol-Budget Scaler & Semicovariance")
    print("Weekly Rebalance | 2016-2026 | 9 Multi-Asset Universe | 10% Vol Target | Trend Filter")
    print("=" * 120)

    t_start = time.time()

    # Load price data across all 9 assets
    asset_data = {}
    for aid in ASSETS:
        asset_data[aid] = load_asset(aid)

    # Build aligned price matrix
    common_dates = None
    for aid, a in asset_data.items():
        if common_dates is None:
            common_dates = a.dates
        else:
            common_dates = common_dates.intersection(a.dates)

    common_dates = common_dates.sort_values()
    common_dates = common_dates[common_dates >= pd.Timestamp("2015-01-01")]

    px_df = pd.DataFrame(index=common_dates)
    for aid, a in asset_data.items():
        s = pd.Series(a.p, index=a.dates).reindex(common_dates).ffill()
        px_df[aid] = s

    rets_df = px_df.pct_change(fill_method=None).fillna(0.0)
    log_rets = np.log(px_df).diff().fillna(0.0)

    # Trailing 200-day SMA and 252-day trend filter
    sma200 = px_df.rolling(200, min_periods=150).mean()
    mom252 = px_df / px_df.shift(252) - 1.0
    uptrend_mask = (px_df > sma200) & (mom252 > 0.0)

    # Trailing 63-day volatility for 1/vol63 baseline
    vol63 = log_rets.rolling(63, min_periods=42).std() * np.sqrt(252)

    # Test dates: weekly rebalance on Fridays from 2016-01-01
    test_dates = [d for d in common_dates if d >= TEST_START]
    rebal_dates = [test_dates[i] for i in range(0, len(test_dates), 5)]

    horizons = [21, 63, 126]
    cov_weights = [0.5, 0.3, 0.2]  # Recent horizon emphasized

    # Portfolio return streams
    strategies = [
        "vol63_baseline",      # 1/vol63 weights + realized vol scaler (Baseline)
        "static_bw_erc",       # Static Bures-Wasserstein ERC weights + realized vol scaler
        "test_3a_decoupled",   # 1/vol63 relative weights + BW portfolio vol scaler
        "test_3b_semicov_bw",  # 1/vol63 relative weights + Downside Semicov BW vol scaler
        "test_3c_semicov_erc", # Downside Semicov BW ERC weights + realized vol scaler
    ]

    daily_rets = {s: [] for s in strategies}
    daily_dates = []

    cur_weights = {s: np.zeros(len(ASSETS)) for s in strategies}
    target_vol = 0.10

    for idx in range(len(test_dates) - 1):
        dt = test_dates[idx]
        next_dt = test_dates[idx + 1]

        # Check if rebalance day
        if dt in rebal_dates:
            loc = common_dates.get_loc(dt)
            if loc >= 130:
                # 1. Compute multi-horizon standard and downside covariances
                cov_list_std = []
                cov_list_semi = []
                for h in horizons:
                    sub_rets = rets_df.iloc[loc - h:loc].values
                    # Annualized standard covariance
                    c_std = np.cov(sub_rets, rowvar=False) * 252.0
                    c_std = 0.5 * (c_std + c_std.T) + 1e-5 * np.eye(len(ASSETS))
                    cov_list_std.append(c_std)

                    # Annualized downside semicovariance (scaled by 2 for total-risk parity)
                    c_semi = compute_downside_semicovariance(sub_rets) * 252.0 * 2.0
                    cov_list_semi.append(c_semi)

                # Bures-Wasserstein Barycenters
                Sigma_BW_std = bures_wasserstein_barycenter(cov_list_std, cov_weights)
                Sigma_BW_semi = bures_wasserstein_barycenter(cov_list_semi, cov_weights)

                # Asset trend filters
                trend = uptrend_mask.loc[dt].values.astype(float)

                # --- S1: 1/vol63 Baseline ---
                v_cur = vol63.loc[dt].values
                v_cur_safe = np.maximum(v_cur, 0.01)
                inv_v = (1.0 / v_cur_safe) * trend
                sum_inv = np.sum(inv_v)
                w_rel_63 = inv_v / sum_inv if sum_inv > 1e-6 else np.zeros(len(ASSETS))

                # Realized trailing volatility of unscaled book
                past_book_ret = (rets_df.iloc[loc - 63:loc].values @ w_rel_63)
                sig_realized_book = np.std(past_book_ret) * np.sqrt(252) + 1e-6
                scale_base = min(1.0, target_vol / sig_realized_book)
                cur_weights["vol63_baseline"] = w_rel_63 * scale_base

                # --- S2: Static BW ERC ---
                w_erc = compute_erc_weights(Sigma_BW_std) * trend
                w_erc = w_erc / np.sum(w_erc) if np.sum(w_erc) > 1e-6 else np.zeros(len(ASSETS))
                past_erc_ret = (rets_df.iloc[loc - 63:loc].values @ w_erc)
                sig_erc_realized = np.std(past_erc_ret) * np.sqrt(252) + 1e-6
                scale_erc = min(1.0, target_vol / sig_erc_realized)
                cur_weights["static_bw_erc"] = w_erc * scale_erc

                # --- Test 3A: Decoupled 1/vol63 Weights + BW Portfolio Vol Scaler ---
                # Keep relative asset weights 100% IDENTICAL to 1/vol63:
                # Use Sigma_BW_std ONLY to measure portfolio variance!
                var_port_bw = float(w_rel_63 @ Sigma_BW_std @ w_rel_63)
                sig_port_bw = np.sqrt(max(var_port_bw, 1e-8))
                scale_3a = min(1.0, target_vol / sig_port_bw)
                cur_weights["test_3a_decoupled"] = w_rel_63 * scale_3a

                # --- Test 3B: Decoupled 1/vol63 Weights + Downside Semicov BW Vol Scaler ---
                var_port_semi = float(w_rel_63 @ Sigma_BW_semi @ w_rel_63)
                sig_port_semi = np.sqrt(max(var_port_semi, 1e-8))
                scale_3b = min(1.0, target_vol / sig_port_semi)
                cur_weights["test_3b_semicov_bw"] = w_rel_63 * scale_3b

                # --- Test 3C: Downside Semicov ERC Weights + Semicov Vol Scaler ---
                w_semi_erc = compute_erc_weights(Sigma_BW_semi) * trend
                w_semi_erc = w_semi_erc / np.sum(w_semi_erc) if np.sum(w_semi_erc) > 1e-6 else np.zeros(len(ASSETS))
                var_port_c = float(w_semi_erc @ Sigma_BW_semi @ w_semi_erc)
                sig_port_c = np.sqrt(max(var_port_c, 1e-8))
                scale_3c = min(1.0, target_vol / sig_port_c)
                cur_weights["test_3c_semicov_erc"] = w_semi_erc * scale_3c

        # Compute next-day realized portfolio return
        r_step = rets_df.loc[next_dt].values
        daily_dates.append(next_dt)
        for s in strategies:
            r_p = float(np.dot(cur_weights[s], r_step))
            daily_rets[s].append(r_p)

    df_res = pd.DataFrame(daily_rets, index=pd.DatetimeIndex(daily_dates))
    stamp("bw_vol_scaler_daily_returns.csv", df_res)

    print("\n" + "=" * 120)
    print("BACKTEST PERFORMANCE SUMMARY (2016-2026):")
    print("=" * 120)

    summary_rows = []
    n_days = len(df_res)
    years = n_days / 252.0

    early_mask = df_res.index < pd.Timestamp("2021-01-01")
    late_mask = df_res.index >= pd.Timestamp("2021-01-01")
    yrs_e = early_mask.sum() / 252.0
    yrs_l = late_mask.sum() / 252.0

    for s in strategies:
        r = df_res[s].values
        cum = np.cumprod(1.0 + r)
        total_ret = cum[-1] - 1.0
        cagr = (cum[-1]) ** (1.0 / years) - 1.0 if cum[-1] > 0 else -1.0
        ann_vol = float(np.std(r) * np.sqrt(252))
        vol_err = abs(ann_vol - target_vol) * 100.0
        sharpe = (cagr - 0.0) / ann_vol if ann_vol > 0 else 0.0

        # Max drawdown
        peak = np.maximum.accumulate(cum)
        dd = (cum - peak) / peak
        max_dd = float(np.min(dd))
        calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0

        # Sub-eras
        r_e = r[early_mask]
        cum_e = np.cumprod(1.0 + r_e)
        cagr_e = (cum_e[-1]) ** (1.0 / yrs_e) - 1.0 if len(cum_e) and cum_e[-1] > 0 else 0.0

        r_l = r[late_mask]
        cum_l = np.cumprod(1.0 + r_l)
        cagr_l = (cum_l[-1]) ** (1.0 / yrs_l) - 1.0 if len(cum_l) and cum_l[-1] > 0 else 0.0

        summary_rows.append({
            "strategy": s,
            "cagr_pct": cagr * 100.0,
            "ann_vol_pct": ann_vol * 100.0,
            "vol_err_pp": vol_err,
            "sharpe": sharpe,
            "max_dd_pct": max_dd * 100.0,
            "calmar": calmar,
            "cagr_16_20": cagr_e * 100.0,
            "cagr_21_26": cagr_l * 100.0,
        })

    sum_df = pd.DataFrame(summary_rows)
    print(sum_df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    stamp("bw_vol_scaler_summary.csv", sum_df)

    print(f"\nDone in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    run_bw_vol_scaler_and_semicov()
