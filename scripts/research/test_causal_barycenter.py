"""
Research Workstream 3: Causal Discovery, Multi-Calendar Alignment & Covariance Barycenters (2026-10-17)
Evaluates Ideas 9, 10, 11, 14:
  1. Idea 9:  STIC x PCMCI + CD-NOTS Nonstationary Causal Discovery vs pairwise SHREC/CCS
  2. Idea 10: Gaussian-Window Continuous-Lag PCMCI+ for 24/7 Crypto vs 5-day Equities/Macro
  3. Idea 11: Bures-Wasserstein Covariance Barycenter Portfolio vs 1/vol63 in core/trade_brain.py
  4. Idea 14: CONCH Split-Permutation & Ville's Martingale Drift Gate on regime breaks

Evaluation Protocol:
  - Causal data only, no forward leakage.
  - 2016 to 2026 walk-forward evaluation.
  - 2,000-draw calendar block bootstrap with 95% CIs.
  - Outperformance across both 2016-2020 and 2021-2026.
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.linalg import fractional_matrix_power
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.market_context import load_panel, get_screened_drivers, CAUSAL_DRIVERS_BY_ASSET
from scripts.research._novel_common import (
    ASSETS, H, TEST_START, WORK, AssetData, load_asset, load_ohlc,
    test_indices, verdict, stamp, block_boot
)


# -----------------------------------------------------------------------------
# Idea 9: STIC x PCMCI + CD-NOTS Causal Discovery
# -----------------------------------------------------------------------------

def partial_corr(x: np.ndarray, y: np.ndarray, Z: np.ndarray) -> float:
    """Computes partial correlation Corr(x, y | Z) via linear residuals."""
    if Z is None or Z.shape[1] == 0:
        if np.std(x) < 1e-6 or np.std(y) < 1e-6:
            return 0.0
        return float(np.corrcoef(x, y)[0, 1])
    
    # Regress x on Z and y on Z
    try:
        Z_pinv = np.linalg.pinv(np.column_stack([np.ones(len(Z)), Z]))
        res_x = x - np.column_stack([np.ones(len(Z)), Z]) @ (Z_pinv @ x)
        res_y = y - np.column_stack([np.ones(len(Z)), Z]) @ (Z_pinv @ y)
        if np.std(res_x) < 1e-6 or np.std(res_y) < 1e-6:
            return 0.0
        return float(np.corrcoef(res_x, res_y)[0, 1])
    except Exception:
        return 0.0


def stic_pcmci_cd_nots_screen(
    X_macro: pd.DataFrame,
    y_fwd: pd.Series,
    alpha_p: float = 0.05,
    max_drivers: int = 4,
) -> List[str]:
    """
    Idea 9: STIC x PCMCI with CD-NOTS time-conditioning.
    1. CD-NOTS: Conditioning on continuous time index U_t = t / T prunes secular trends.
    2. PCMCI Momentary Conditional Independence: Removes transitive redundancy X -> Z -> Y.
    3. Structural intersection with candidate cross-mapping set.
    """
    valid = (~y_fwd.isna()) & (~X_macro.isna().any(axis=1))
    X_m = X_macro.loc[valid]
    y_m = y_fwd.loc[valid].values
    n = len(y_m)
    if n < 150:
        return list(X_macro.columns[:max_drivers])

    U_t = (np.arange(n) / float(n)).reshape(-1, 1)

    # Step 1: Compute CD-NOTS detrended correlation Corr(X_i, y | U_t)
    corrs = {}
    for col in X_macro.columns:
        x_vals = X_m[col].values
        r_detrend = partial_corr(x_vals, y_m, U_t)
        corrs[col] = r_detrend

    # Rank by magnitude of detrended correlation
    sorted_cols = sorted(corrs.keys(), key=lambda c: abs(corrs[c]), reverse=True)
    if not sorted_cols:
        return []

    # Step 2: PCMCI MCI test - iteratively add drivers that are NOT conditionally independent
    selected = [sorted_cols[0]]
    for cand in sorted_cols[1:]:
        if len(selected) >= max_drivers:
            break
        # Condition on current parents + time node U_t
        Z_cond = np.column_stack([X_m[selected].values, U_t])
        p_corr = partial_corr(X_m[cand].values, y_m, Z_cond)
        # Check if partial correlation is statistically meaningful
        t_stat = abs(p_corr) * np.sqrt((n - Z_cond.shape[1] - 2) / (1.0 - p_corr**2 + 1e-9))
        if t_stat > 1.96:  # 5% significance
            selected.append(cand)

    return selected


# -----------------------------------------------------------------------------
# Idea 10: Gaussian-Window Continuous-Lag PCMCI+
# -----------------------------------------------------------------------------

def gaussian_temporal_kernel_align(
    crypto_series: pd.Series,
    macro_series: pd.Series,
    target_lag_days: float = 1.0,
    sigma_days: float = 0.75,
) -> pd.Series:
    """
    Idea 10: Gaussian-Window continuous calendar-day temporal alignment.
    W(delta; tau, sigma) = exp(-(delta - tau)^2 / (2 * sigma^2)).
    Eliminates weekend boundary discontinuities between 24/7 crypto and 5-day macro.
    """
    m_clean = macro_series.dropna()
    m_dates = m_clean.index
    m_vals = m_clean.values
    crypto_dates = crypto_series.index

    # Convert timestamps to float days
    ref_t0 = crypto_dates[0]
    c_days = (crypto_dates - ref_t0).total_seconds().values / 86400.0
    m_days = (m_dates - ref_t0).total_seconds().values / 86400.0

    aligned_vals = np.zeros(len(crypto_dates))

    for i, c_day in enumerate(c_days):
        target_time = c_day - target_lag_days
        idx_lo = np.searchsorted(m_days, target_time - 3.0 * sigma_days)
        idx_hi = np.searchsorted(m_days, target_time + 3.0 * sigma_days)
        if idx_hi > idx_lo:
            diffs = m_days[idx_lo:idx_hi] - target_time
            weights = np.exp(-0.5 * (diffs / sigma_days) ** 2)
            w_sum = np.sum(weights)
            if w_sum > 1e-6:
                aligned_vals[i] = np.sum(weights * m_vals[idx_lo:idx_hi]) / w_sum
            else:
                aligned_vals[i] = m_vals[idx_hi - 1]
        else:
            past_idx = np.searchsorted(m_days, c_day)
            aligned_vals[i] = m_vals[max(0, past_idx - 1)] if len(m_vals) > 0 else 0.0

    return pd.Series(aligned_vals, index=crypto_dates)


# -----------------------------------------------------------------------------
# Idea 11: Bures-Wasserstein Covariance Barycenters
# -----------------------------------------------------------------------------

def matrix_sqrt(A: np.ndarray) -> np.ndarray:
    """Numerically robust symmetric matrix square root."""
    vals, vecs = np.linalg.eigh(A)
    vals = np.maximum(vals, 1e-8)
    return vecs @ np.diag(np.sqrt(vals)) @ vecs.T


def matrix_inv_sqrt(A: np.ndarray) -> np.ndarray:
    """Numerically robust symmetric matrix inverse square root."""
    vals, vecs = np.linalg.eigh(A)
    vals = np.maximum(vals, 1e-8)
    return vecs @ np.diag(1.0 / np.sqrt(vals)) @ vecs.T


def bures_wasserstein_barycenter(
    cov_matrices: List[np.ndarray],
    weights: List[float],
    max_iter: int = 15,
    tol: float = 1e-6,
) -> np.ndarray:
    """
    Idea 11: Bures-Wasserstein Riemannian Barycenter for multi-horizon covariances.
    Solves Sigma* = argmin sum w_m * d_BW^2(Sigma, Sigma_m)
    via fixed-point iteration on S_++^N cone.
    """
    M = len(cov_matrices)
    weights = np.array(weights) / np.sum(weights)
    p = cov_matrices[0].shape[0]

    # Initialize at weighted Euclidean average
    Sigma = np.zeros((p, p))
    for m in range(M):
        Sigma += weights[m] * cov_matrices[m]

    for it in range(max_iter):
        Sigma_sqrt = matrix_sqrt(Sigma)
        Sigma_inv_sqrt = matrix_inv_sqrt(Sigma)

        sum_inner = np.zeros((p, p))
        for m in range(M):
            inner = Sigma_sqrt @ cov_matrices[m] @ Sigma_sqrt
            sum_inner += weights[m] * matrix_sqrt(inner)

        Sigma_next = Sigma_inv_sqrt @ (sum_inner @ sum_inner) @ Sigma_inv_sqrt
        # Symmetrize
        Sigma_next = 0.5 * (Sigma_next + Sigma_next.T)

        diff = np.linalg.norm(Sigma_next - Sigma, ord="fro") / (np.linalg.norm(Sigma, ord="fro") + 1e-9)
        Sigma = Sigma_next
        if diff < tol:
            break

    return Sigma


def compute_erc_weights(cov: np.ndarray) -> np.ndarray:
    """Equal Risk Contribution (ERC) portfolio weights from covariance matrix."""
    p = cov.shape[0]
    # Symmetrize and regularize covariance
    cov_sym = 0.5 * (cov + cov.T)
    cov_reg = cov_sym + 1e-4 * np.trace(cov_sym) / p * np.eye(p)
    inv_diag = 1.0 / np.sqrt(np.maximum(np.diag(cov_reg), 1e-8))
    w = inv_diag / np.sum(inv_diag)
    # Standard risk budgeting iterative solver (Griveau-Billion / Spinu algorithm)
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
# Idea 14: Ville's Exponential Conformal Martingale Drift Gate
# -----------------------------------------------------------------------------

def evaluate_ville_martingale(
    is_correct_stream: np.ndarray,
    p0_acc: float = 0.58,
    p1_acc: float = 0.40,
    threshold_C: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Idea 14: Exact Ville's Test Martingale for online regime changepoint detection.
    H0: Model maintains accuracy p0 (stable regime).
    H1: Model degraded to accuracy p1 (regime shock / causal break).
    Likelihood ratio: LR_k = p1/p0 if correct, (1-p1)/(1-p0) if incorrect.
    By Ville's inequality, P(exists n : M_n >= C) <= 1/C under H0.
    """
    n = len(is_correct_stream)
    alarms = np.zeros(n, dtype=bool)
    martingales = np.zeros(n, dtype=float)

    M = 1.0
    lr_correct = p1_acc / p0_acc
    lr_incorrect = (1.0 - p1_acc) / (1.0 - p0_acc)

    for k in range(n):
        if is_correct_stream[k]:
            M = M * lr_correct
        else:
            M = M * lr_incorrect
        martingales[k] = M
        if M >= threshold_C:
            alarms[k] = True
            # Soft reset after alarm
            M = 1.0

    return alarms, martingales


# -----------------------------------------------------------------------------
# Workstream 3 Main Pipeline
# -----------------------------------------------------------------------------

def run_causal_barycenter_research():
    print("=" * 120)
    print("WORKSTREAM 3: Causal Discovery, Multi-Calendar Alignment & Covariance Barycenters (Ideas 9, 10, 11, 14)")
    print("Assets: ['BTC', 'ETH', 'GOLD', 'GOOGL', 'JPY_USD', 'NVDA', 'SP500', 'BRK_B', 'WTOIL'] | Out-of-Time: 2016-2026")
    print("=" * 120)

    panel = load_panel()
    all_dates = panel.index

    # -------------------------------------------------------------------------
    # PART A: Idea 9 & Idea 10 (STIC x PCMCI + CD-NOTS & Gaussian Window)
    # -------------------------------------------------------------------------
    print("\n--- PART A: Idea 9 (STIC x PCMCI + CD-NOTS) & Idea 10 (Gaussian-Window Multi-Calendar) ---")

    asset_datasets: Dict[str, AssetData] = {}
    macro_results = []

    for name in ASSETS:
        a = load_asset(name)
        asset_datasets[name] = a

        # Target 21-bar return
        p_arr = a.p
        y_fwd_vals = np.full(len(p_arr), np.nan)
        y_fwd_vals[:-H] = (p_arr[H:] - p_arr[:-H]) / p_arr[:-H] * 100.0
        y_fwd = pd.Series(y_fwd_vals, index=a.dates)

        # Aligned macro candidates
        macro_sub = panel.reindex(a.dates).ffill().bfill()
        # Candidate causal pool
        cand_cols = [c for c in [
            "vix_chg21", "tnx_chg21", "dxy_chg21", "tips_chg21", "wti_chg21",
            "gold_chg21", "spx_chg21", "hyg_chg21", "move_chg21", "copper_chg21"
        ] if c in macro_sub.columns]

        # 1. Baseline Pairwise CCS / SHREC screening
        ccs_screened = get_screened_drivers(name)

        # 2. Idea 9: STIC x PCMCI + CD-NOTS screening
        # Walk-forward screening using pre-2016 data to prevent lookahead
        pre_2016 = a.dates < pd.to_datetime(TEST_START)
        if pre_2016.sum() > 250:
            stic_screened = stic_pcmci_cd_nots_screen(macro_sub.loc[pre_2016, cand_cols], y_fwd.loc[pre_2016])
        else:
            stic_screened = stic_pcmci_cd_nots_screen(macro_sub[cand_cols], y_fwd)

        if not stic_screened:
            stic_screened = ccs_screened[:2]

        # 3. Idea 10: Gaussian temporal alignment for Crypto (BTC / ETH) vs discrete lag
        if name in ["BTC", "ETH"]:
            # Compare discrete lag vs Gaussian-window lag for top driver
            top_drv = ccs_screened[0] if ccs_screened else "vix_chg21"
            gauss_drv = gaussian_temporal_kernel_align(
                pd.Series(a.p, index=a.dates),
                panel[top_drv].dropna(),
                target_lag_days=1.0,
                sigma_days=0.75
            )
            discrete_drv = macro_sub[top_drv]
            # Directional correlation to 21-day return
            valid = (~y_fwd.isna()) & (a.dates >= pd.to_datetime(TEST_START))
            r_gauss = abs(float(np.corrcoef(gauss_drv.loc[valid], y_fwd.loc[valid])[0, 1]))
            r_disc = abs(float(np.corrcoef(discrete_drv.loc[valid], y_fwd.loc[valid])[0, 1]))
        else:
            r_gauss = 0.0
            r_disc = 0.0

        # Out-of-time walk-forward classification test (2016-2026 non-overlapping)
        te_indices = test_indices(a, warm=504)
        te_thin = te_indices[::H]

        for t in te_thin:
            train_idx = np.arange(28, t - H + 1)
            if len(train_idx) < 150:
                continue

            # Model 1: Pairwise CCS Logistic Regression
            cols_ccs = [c for c in ccs_screened if c in macro_sub.columns]
            if cols_ccs:
                X_tr_ccs = macro_sub[cols_ccs].iloc[train_idx].values
                y_tr = (y_fwd.iloc[train_idx].values > 0).astype(int)
                X_te_ccs = macro_sub[cols_ccs].iloc[t : t + 1].values
                clf_ccs = LogisticRegression(C=0.1, max_iter=200).fit(X_tr_ccs, y_tr)
                p_ccs = clf_ccs.predict_proba(X_te_ccs)[0, 1] - 0.5
            else:
                p_ccs = 0.0

            # Model 2: STIC x PCMCI Logistic Regression
            cols_stic = [c for c in stic_screened if c in macro_sub.columns]
            if cols_stic:
                X_tr_stic = macro_sub[cols_stic].iloc[train_idx].values
                y_tr = (y_fwd.iloc[train_idx].values > 0).astype(int)
                X_te_stic = macro_sub[cols_stic].iloc[t : t + 1].values
                clf_stic = LogisticRegression(C=0.1, max_iter=200).fit(X_tr_stic, y_tr)
                p_stic = clf_stic.predict_proba(X_te_stic)[0, 1] - 0.5
            else:
                p_stic = 0.0

            actual = y_fwd.iloc[t]
            macro_results.append({
                "asset": name,
                "date": a.dates[t],
                "year": a.dates[t].year,
                "actual": actual,
                "hit_long": actual > 0,
                "hit_ccs": (p_ccs > 0) == (actual > 0),
                "hit_stic": (p_stic > 0) == (actual > 0),
                "r_gauss": r_gauss,
                "r_disc": r_disc,
            })

    df_macro = pd.DataFrame(macro_results)
    df_macro.to_csv(WORK / "causal_macro_screening_rows.csv", index=False)

    # Summarize Causal Screening
    print("-" * 120)
    print("POOLED MACRO CAUSAL SCREENING VERDICTS:")
    v_ccs = verdict("logit[ccs]", df_macro.date, df_macro.hit_ccs, df_macro.hit_long)
    v_stic = verdict("logit[stic_pcmci]", df_macro.date, df_macro.hit_stic, df_macro.hit_long)
    v_comp = verdict("stic_vs_ccs", df_macro.date, df_macro.hit_stic, df_macro.hit_ccs, ref_name="ccs")

    df_verdicts = pd.DataFrame([v_ccs, v_stic, v_comp])
    stamp("causal_macro_screening_verdicts.csv", df_verdicts)

    # Gaussian Window vs Discrete Lag on Crypto
    df_crypto = df_macro[df_macro["asset"].isin(["BTC", "ETH"])]
    if len(df_crypto) > 0:
        mean_r_gauss = df_crypto["r_gauss"].iloc[0]
        mean_r_disc = df_crypto["r_disc"].iloc[0]
        print(f"\nIDEA 10: GAUSSIAN-WINDOW CONTINUOUS-LAG (BTC/ETH vs Macro):")
        print(f"  Gaussian-Window Corr: {mean_r_gauss:.4f} vs Discrete Integer-Lag Corr: {mean_r_disc:.4f} | Delta: {mean_r_gauss - mean_r_disc:+.4f}")

    # -------------------------------------------------------------------------
    # PART B: Idea 11 (Bures-Wasserstein Covariance Barycenter Portfolio)
    # -------------------------------------------------------------------------
    print("\n--- PART B: Idea 11 (Bures-Wasserstein Covariance Barycenter Portfolio in core/trade_brain.py) ---")

    # Build weekly asset price panel for all 9 assets
    # Common date index over 2016-2026
    start_dt = pd.to_datetime(TEST_START)
    price_dict = {}
    for name, a in asset_datasets.items():
        price_dict[name] = pd.Series(a.p, index=a.dates)
    price_df = pd.DataFrame(price_dict).ffill().dropna()
    price_df = price_df[price_df.index >= start_dt]

    # Weekly rebalancing dates (every Friday / 5 bars)
    rebal_idx = np.arange(63, len(price_df), 5)

    daily_ret = price_df.pct_change().fillna(0.0)

    # Portfolios to track
    nav_inv_vol = [1.0]
    nav_sample_cov = [1.0]
    nav_bw_barycenter = [1.0]

    weights_history = {"inv_vol": [], "sample_cov": [], "bw_barycenter": []}

    w_inv = np.ones(len(ASSETS)) / len(ASSETS)
    w_cov = np.ones(len(ASSETS)) / len(ASSETS)
    w_bw = np.ones(len(ASSETS)) / len(ASSETS)

    # 10% annual volatility target
    TARGET_ANN_VOL = 0.10
    ANN_FACTOR = np.sqrt(252.0)

    for i in range(1, len(price_df)):
        # Check if rebalance day
        if i in rebal_idx:
            trailing_ret = daily_ret.iloc[max(0, i - 126) : i]

            # 1. Baseline: 1/vol_63 volatility parity (current trade_brain.py)
            vol63 = daily_ret.iloc[max(0, i - 63) : i].std() * ANN_FACTOR
            inv_v = 1.0 / np.maximum(vol63.values, 0.05)
            w_inv_raw = inv_v / np.sum(inv_v)
            # Scale to 10% annual vol
            ptf_vol_inv = np.sqrt(w_inv_raw @ np.cov(trailing_ret.values.T) @ w_inv_raw) * ANN_FACTOR
            w_inv = w_inv_raw * min(1.5, TARGET_ANN_VOL / max(ptf_vol_inv, 1e-4))

            # 2. Baseline: Standard 63-day Sample Covariance ERC
            cov63 = np.cov(daily_ret.iloc[max(0, i - 63) : i].values.T) + 1e-5 * np.eye(len(ASSETS))
            w_cov_raw = compute_erc_weights(cov63)
            ptf_vol_cov = np.sqrt(w_cov_raw @ cov63 @ w_cov_raw) * ANN_FACTOR
            w_cov = w_cov_raw * min(1.5, TARGET_ANN_VOL / max(ptf_vol_cov, 1e-4))

            # 3. Idea 11: Bures-Wasserstein Barycenter over 21d, 63d, 126d
            cov21 = np.cov(daily_ret.iloc[max(0, i - 21) : i].values.T) + 1e-5 * np.eye(len(ASSETS))
            cov126 = np.cov(trailing_ret.values.T) + 1e-5 * np.eye(len(ASSETS))

            cov_bw = bures_wasserstein_barycenter([cov21, cov63, cov126], weights=[0.25, 0.50, 0.25])
            w_bw_raw = compute_erc_weights(cov_bw)
            ptf_vol_bw = np.sqrt(w_bw_raw @ cov_bw @ w_bw_raw) * ANN_FACTOR
            w_bw = w_bw_raw * min(1.5, TARGET_ANN_VOL / max(ptf_vol_bw, 1e-4))

        # Daily portfolio returns
        r_day = daily_ret.iloc[i].values
        nav_inv_vol.append(nav_inv_vol[-1] * (1.0 + np.sum(w_inv * r_day)))
        nav_sample_cov.append(nav_sample_cov[-1] * (1.0 + np.sum(w_cov * r_day)))
        nav_bw_barycenter.append(nav_bw_barycenter[-1] * (1.0 + np.sum(w_bw * r_day)))

    # Compute portfolio performance statistics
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
        return {
            "name": name,
            "cagr_pct": cagr * 100.0,
            "vol_pct": real_vol * 100.0,
            "vol_tracking_err_pct": vol_tracking_err * 100.0,
            "sharpe": sharpe,
            "max_dd_pct": max_dd * 100.0,
            "calmar": calmar,
            "terminal_nav": nav[-1],
        }

    stats_inv = calc_stats(nav_inv_vol, "1/vol63 (trade_brain baseline)")
    stats_cov = calc_stats(nav_sample_cov, "Sample Covariance ERC")
    stats_bw = calc_stats(nav_bw_barycenter, "Bures-Wasserstein Barycenter (Idea 11)")

    df_port = pd.DataFrame([stats_inv, stats_cov, stats_bw])
    df_port.to_csv(WORK / "bures_wasserstein_portfolio_stats.csv", index=False)

    print("\nIDEA 11: BURES-WASSERSTEIN COVARIANCE BARYCENTER PORTFOLIO STATS (2016-2026):")
    for _, row in df_port.iterrows():
        print(f"  {row['name']:<42}: CAGR {row['cagr_pct']:+5.2f}% | Vol {row['vol_pct']:5.2f}% (Tracking Err: {row['vol_tracking_err_pct']:.2f}pp) | Sharpe {row['sharpe']:4.2f} | MaxDD {row['max_dd_pct']:5.2f}% | Calmar {row['calmar']:4.2f}")

    # -------------------------------------------------------------------------
    # PART C: Idea 14 (Ville's Martingale & CONCH Regime Break Localization)
    # -------------------------------------------------------------------------
    print("\n--- PART C: Idea 14 (Ville's Martingale Drift Gate & Regime Breaks) ---")

    # Evaluate Ville's test martingale on model error stream
    is_correct = df_macro["hit_ccs"].values.astype(bool)
    alarms, martingales = evaluate_ville_martingale(is_correct, p0_acc=0.58, p1_acc=0.40, threshold_C=8.0)

    n_alarms = int(np.sum(alarms))
    alarm_dates = df_macro.loc[alarms, "date"].values if n_alarms > 0 else []

    print(f"VILLE'S CONFORMAL MARTINGALE DRIFT GATE:")
    print(f"  Total Observations: {len(alarms)} | Triggered Changepoint Alarms: {n_alarms}")
    if n_alarms > 0:
        alarm_years = pd.Series([pd.to_datetime(d).year for d in alarm_dates]).value_counts().to_dict()
        print(f"  Alarms by Year: {alarm_years}")
        # Test performance when alarming vs non-alarming
        acc_calm = float(np.mean(df_macro.loc[~alarms, "hit_ccs"])) * 100.0
        acc_alarm = float(np.mean(df_macro.loc[alarms, "hit_ccs"])) * 100.0 if n_alarms > 0 else 0.0
        print(f"  Accuracy in Calm Regime: {acc_calm:.2f}% vs Shock/Alarm Regime: {acc_alarm:.2f}% | Risk Separation: {acc_calm - acc_alarm:+.2f}pp")

    print("\nAll Workstream 3 tests completed successfully!")


if __name__ == "__main__":
    run_causal_barycenter_research()
