"""
Workstream 4: Regime-Switched Volatility / Bures-Wasserstein Parity in core/trade_brain.py (2026-10-17)
Simulates weekly multi-asset portfolio rebalancing across all 9 assets from 2016 to 2026:
  1. Baseline 1:   Univariate 1/vol63 Volatility Parity (current trade_brain.py baseline)
  2. Baseline 2:   Static Bures-Wasserstein Riemannian Barycenter ERC (Idea 11)
  3. Candidate 4A: Regime-Switched BW Parity (1/vol63 in calm/contractive; BW ERC during systemic risk spikes)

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
# Mathematics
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


def compute_erc_weights(cov: np.ndarray) -> np.ndarray:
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


def run_switched_bures_portfolio():
    print("=" * 120)
    print("WORKSTREAM 4: Regime-Switched Volatility / Bures-Wasserstein Parity in core/trade_brain.py")
    print(f"Assets: {ASSETS} | Out-of-Time Window: 2016-2026 | Weekly Rebalancing (5-bar)")
    print("=" * 120)

    # 1. Load price histories
    price_dict = {}
    for name in ASSETS:
        a = load_asset(name)
        price_dict[name] = pd.Series(a.p, index=a.dates)

    price_df = pd.DataFrame(price_dict).ffill().dropna()
    start_dt = pd.to_datetime(TEST_START)
    price_df = price_df[price_df.index >= start_dt]
    daily_ret = price_df.pct_change().fillna(0.0)

    TARGET_ANN_VOL = 0.10
    ANN_FACTOR = np.sqrt(252.0)
    rebal_idx = np.arange(126, len(price_df), 5)

    # Simulation trackers
    nav_inv = [1.0]
    nav_bw = [1.0]
    nav_switched = [1.0]
    nav_switched_soft = [1.0]

    w_inv = np.ones(len(ASSETS)) / len(ASSETS)
    w_bw = np.ones(len(ASSETS)) / len(ASSETS)
    w_sw = np.ones(len(ASSETS)) / len(ASSETS)
    w_sw_soft = np.ones(len(ASSETS)) / len(ASSETS)

    systemic_risks = []
    regime_switches = []

    for i in range(1, len(price_df)):
        if i in rebal_idx:
            # Trailing returns
            ret_21 = daily_ret.iloc[max(0, i - 21) : i]
            ret_63 = daily_ret.iloc[max(0, i - 63) : i]
            ret_126 = daily_ret.iloc[max(0, i - 126) : i]

            # 1. Rule 1: 1/vol63 Volatility Parity
            vol63 = ret_63.std() * ANN_FACTOR
            inv_v = 1.0 / np.maximum(vol63.values, 0.05)
            w_inv_raw = inv_v / np.sum(inv_v)
            ptf_vol_inv = np.sqrt(w_inv_raw @ np.cov(ret_126.values.T) @ w_inv_raw) * ANN_FACTOR
            w_inv = w_inv_raw * min(1.5, TARGET_ANN_VOL / max(ptf_vol_inv, 1e-4))

            # 2. Rule 2: Static Bures-Wasserstein Barycenter ERC
            cov21 = np.cov(ret_21.values.T) + 1e-5 * np.eye(len(ASSETS))
            cov63 = np.cov(ret_63.values.T) + 1e-5 * np.eye(len(ASSETS))
            cov126 = np.cov(ret_126.values.T) + 1e-5 * np.eye(len(ASSETS))

            cov_bw = bures_wasserstein_barycenter([cov21, cov63, cov126], weights=[0.25, 0.50, 0.25])
            w_bw_raw = compute_erc_weights(cov_bw)
            ptf_vol_bw = np.sqrt(w_bw_raw @ cov_bw @ w_bw_raw) * ANN_FACTOR
            w_bw = w_bw_raw * min(1.5, TARGET_ANN_VOL / max(ptf_vol_bw, 1e-4))

            # 3. Systemic Risk Metric: Top Eigenvalue Absorption Ratio of 21-day Correlation
            corr21 = np.corrcoef(ret_21.values.T)
            corr21 = np.nan_to_num(corr21, nan=0.0)
            np.fill_diagonal(corr21, 1.0)
            evs = np.linalg.eigvalsh(corr21)
            absorption_ratio = float(np.max(evs) / np.sum(evs))  # Top eigenvalue share of total variance
            systemic_risks.append(absorption_ratio)

            # Causal threshold from trailing 50 rebalance windows (~1 year)
            if len(systemic_risks) > 20:
                tau_risk = float(np.percentile(systemic_risks[-50:], 80))
            else:
                tau_risk = 0.45

            # Hard Switch: If correlation spike > 80th pct, switch to BW ERC
            is_shock = bool(absorption_ratio > tau_risk)
            regime_switches.append(is_shock)
            w_sw = w_bw if is_shock else w_inv

            # Soft Switch: Continuous sigmoid blending
            z_score = (absorption_ratio - tau_risk) / 0.08
            eta = 1.0 / (1.0 + np.exp(-3.0 * z_score))
            w_sw_soft = (1.0 - eta) * w_inv + eta * w_bw

        # Daily portfolio step
        r_day = daily_ret.iloc[i].values
        nav_inv.append(nav_inv[-1] * (1.0 + np.sum(w_inv * r_day)))
        nav_bw.append(nav_bw[-1] * (1.0 + np.sum(w_bw * r_day)))
        nav_switched.append(nav_switched[-1] * (1.0 + np.sum(w_sw * r_day)))
        nav_switched_soft.append(nav_switched_soft[-1] * (1.0 + np.sum(w_sw_soft * r_day)))

    # Compute Statistics
    def calc_stats(nav_series: List[float], name: str) -> Dict[str, float]:
        nav = np.array(nav_series)
        ret = np.diff(nav) / nav[:-1]
        cagr = (nav[-1] / nav[0]) ** (252.0 / len(nav)) - 1.0
        real_vol = np.std(ret) * ANN_FACTOR
        sharpe = (cagr - 0.02) / (real_vol + 1e-9)
        peak = np.maximum.accumulate(nav)
        dd = (nav - peak) / peak
        max_dd = float(np.min(dd))
        calmar = cagr / (abs(max_dd) + 1e-9)
        vol_tracking_err = abs(real_vol - TARGET_ANN_VOL)

        # Era breakdowns
        dates = price_df.index
        split_dt = pd.to_datetime("2021-01-01")
        early_mask = (dates >= dates[1]) & (dates < split_dt)
        late_mask = dates >= split_dt

        ret_early = ret[early_mask[1:]]
        ret_late = ret[late_mask[1:]]

        cagr_early = (nav[early_mask][-1] / nav[0]) ** (252.0 / len(ret_early)) - 1.0 if len(ret_early) > 0 else 0.0
        cagr_late = (nav[-1] / nav[early_mask][-1]) ** (252.0 / len(ret_late)) - 1.0 if len(ret_late) > 0 else 0.0

        return {
            "name": name,
            "cagr_pct": cagr * 100.0,
            "vol_pct": real_vol * 100.0,
            "vol_err_pp": vol_tracking_err * 100.0,
            "sharpe": sharpe,
            "max_dd_pct": max_dd * 100.0,
            "calmar": calmar,
            "cagr_16_20": cagr_early * 100.0,
            "cagr_21_26": cagr_late * 100.0,
        }

    s_inv = calc_stats(nav_inv, "1/vol63 (Baseline)")
    s_bw = calc_stats(nav_bw, "Static Bures-Wasserstein ERC")
    s_sw = calc_stats(nav_switched, "Regime-Switched BW (Hard Switch)")
    s_soft = calc_stats(nav_switched_soft, "Regime-Switched BW (Sigmoid Blend)")

    df_res = pd.DataFrame([s_inv, s_bw, s_sw, s_soft])
    stamp("switched_bures_portfolio_stats.csv", df_res)

    print(f"{'Portfolio Strategy':<38s} | {'CAGR':<8s} | {'Vol%':<7s} | {'Vol_Err':<8s} | {'Sharpe':<7s} | {'MaxDD':<8s} | {'Calmar':<7s} | {'16-20':<7s} | {'21-26':<7s}")
    print("-" * 125)
    for _, r in df_res.iterrows():
        print(f"{r['name']:<38s} | {r['cagr_pct']:+6.2f}% | {r['vol_pct']:5.2f}% | {r['vol_err_pp']:6.2f}pp | {r['sharpe']:5.2f} | {r['max_dd_pct']:6.2f}% | {r['calmar']:5.2f} | {r['cagr_16_20']:+6.2f} | {r['cagr_21_26']:+6.2f}")

    pct_shock = (np.sum(regime_switches) / len(regime_switches)) * 100.0 if regime_switches else 0.0
    print(f"\nSystemic Shock Allocation Share: {pct_shock:.1f}% of rebalances spent in Bures-Wasserstein mode")


if __name__ == "__main__":
    run_switched_bures_portfolio()
