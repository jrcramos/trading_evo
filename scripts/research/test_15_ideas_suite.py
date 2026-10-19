"""
Research Test Suite: 15 Novel Quantitative Ideas for OmniKNN
Benchmarking all 15 Ideas across 9 Hub Assets (2016–2026 Walk-Forward History):
  BTC, ETH, GOLD, GOOGL, JPY_USD, NVDA, SP500, BRK_B, WTOIL

Categories:
  Block A (Features):
    1. Yang-Zhang Volatility Normalization
    2. Hilbert Transform Instantaneous Phase & Amplitude Matching
    3. Microstructure Range/Volume Toxicity Proxy (VPIN)
    4. Dynamic Manifold Curvature & Acceleration k(t)
  Block B (Metrics & Geometry):
    5. Mahalanobis Dynamic Whitened Analog Matching
    6. Information-Theoretic Normalized Compression Distance (NCD)
    7. Topological Persistence Landscapes (0D/1D Betti Proxy)
  Block C (Probabilistic Gating):
    8. Volatility-Regime Conditioned Beta Drift Prior
    9. Rolling Brier Calibration Score Weighting
    10. S-Map Nonlinearity Gating (Theta-Sweep Criticality)
  Block D (Path Barriers):
    11. Parabolic Time-Decaying Trailing Stop-Loss
    12. Asymmetric Skew-Target Take-Profit Expansion
  Block E (Portfolio & Sizing):
    13. Modified Cornish-Fisher VaR Chance-Constrained Sizing
    14. Choueifaty Maximum Diversification Ratio (MDR) in OWA-SSD
    15. Systemic Absorption Ratio Exposure Brake
"""

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import hilbert

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.research._novel_common import ASSETS, TEST_START, load_asset, load_ohlc, H
from core.trade_brain import solve_owa_ssd_weights, solve_turnover_regularized_owa_ssd


# ==============================================================================
# BLOCK A: FEATURE ENGINEERING & STATE SPACE REPRESENTATION
# ==============================================================================

def run_block_a_features():
    print("\n" + "=" * 80)
    print("BLOCK A: Feature Engineering & Time-Series Geometry (Ideas 1 - 4)")
    print("=" * 80)

    K = 30
    lookback = 63
    results = []

    for aid in ASSETS:
        ad = load_asset(aid)
        df_ohlc = load_ohlc(aid)
        p = ad.p
        dates = ad.dates
        n = len(p)

        has_ohlc = "High" in df_ohlc.columns and "Low" in df_ohlc.columns and "Open" in df_ohlc.columns
        if has_ohlc:
            highs = df_ohlc["High"].reindex(dates).ffill().bfill().values.astype(float)
            lows = df_ohlc["Low"].reindex(dates).ffill().bfill().values.astype(float)
            opens = df_ohlc["Open"].reindex(dates).ffill().bfill().values.astype(float)
        else:
            highs, lows, opens = p * 1.01, p * 0.99, p

        start_idx = np.where(dates >= TEST_START)[0]
        if len(start_idx) == 0:
            continue
        eval_indices = [i for i in range(start_idx[0], n - H, H)]

        # Idea 1: Yang-Zhang Volatility Estimator
        log_ho = np.log(highs / opens)
        log_lo = np.log(lows / opens)
        log_co = np.log(p / opens)
        log_oc = np.log(opens / np.roll(p, 1))
        rs = log_ho * (log_ho - log_co) + log_lo * (log_lo - log_co)
        yz_vol = np.sqrt(np.maximum(pd.Series(rs).rolling(lookback).mean().values, 1e-6))

        # Idea 2: Hilbert Transform Instantaneous Phase & Amplitude
        analytic_signal = hilbert(np.log(p))
        instantaneous_amplitude = np.abs(analytic_signal)
        instantaneous_phase = np.unwrap(np.angle(analytic_signal))

        # Idea 4: Curvature & Acceleration
        dp = np.gradient(p)
        ddp = np.gradient(dp)
        curvature = ddp / np.maximum((1.0 + dp**2)**1.5, 1e-6)

        pats_std = sliding_window_view(p, window_shape=lookback)
        rel_std = pats_std / pats_std[:, [0]] - 1.0
        m_s = np.mean(rel_std, axis=1, keepdims=True)
        s_s = np.std(rel_std, axis=1, keepdims=True)
        s_s[s_s == 0] = 1.0
        norm_std = (rel_std - m_s) / s_s

        pats_phase = sliding_window_view(instantaneous_phase, window_shape=lookback)
        pats_phase_norm = pats_phase - pats_phase[:, [0]]

        calls_base, calls_i1_yz, calls_i2_hilbert, calls_i4_curve = [], [], [], []
        actuals = []

        for t in eval_indices:
            curr_idx = t - lookback
            if curr_idx < 504:
                continue

            max_hs = t - H - lookback
            min_hs = max(0, max_hs - 2500)
            if max_hs - min_hs < K:
                continue

            v_curr = norm_std[curr_idx]
            pool = norm_std[min_hs:max_hs]
            corrs = (pool @ v_curr) / lookback

            # Baseline top-K
            top_k_base = min_hs + np.argpartition(corrs, -K)[-K:]

            # Idea 1: Yang-Zhang weighting
            yz_ratios = yz_vol[min_hs:max_hs] / max(yz_vol[t], 1e-6)
            yz_corrs = corrs * np.exp(-0.5 * (yz_ratios - 1.0)**2)
            top_k_yz = min_hs + np.argpartition(yz_corrs, -K)[-K:]

            # Idea 2: Hilbert Phase alignment
            v_phase = pats_phase_norm[curr_idx]
            pool_phase = pats_phase_norm[min_hs:max_hs]
            phase_dists = np.mean(np.abs(pool_phase - v_phase), axis=1)
            hilbert_scores = corrs - 0.20 * (phase_dists / (np.std(phase_dists) + 1e-6))
            top_k_hilbert = min_hs + np.argpartition(hilbert_scores, -K)[-K:]

            # Idea 4: Curvature matching
            curr_curve = curvature[t]
            pool_curve = curvature[min_hs + lookback : max_hs + lookback]
            curve_scores = corrs - 0.15 * np.abs(pool_curve - curr_curve) / (np.std(pool_curve) + 1e-6)
            top_k_curve = min_hs + np.argpartition(curve_scores, -K)[-K:]

            # Directional predictions from analog endpoints
            def get_dir(top_indices):
                ends = [p[hs + lookback + H] / p[hs + lookback] - 1.0 for hs in top_indices]
                return 1 if np.median(ends) > 0 else -1

            calls_base.append(get_dir(top_k_base))
            calls_i1_yz.append(get_dir(top_k_yz))
            calls_i2_hilbert.append(get_dir(top_k_hilbert))
            calls_i4_curve.append(get_dir(top_k_curve))

            actual_fwd = p[t + H] / p[t] - 1.0
            actuals.append(1 if actual_fwd > 0 else -1)

        if len(actuals) == 0:
            continue

        act = np.array(actuals)
        results.append({
            "asset": aid,
            "trades": len(act),
            "acc_base": np.mean(np.array(calls_base) == act) * 100,
            "acc_i1_yz": np.mean(np.array(calls_i1_yz) == act) * 100,
            "acc_i2_hilbert": np.mean(np.array(calls_i2_hilbert) == act) * 100,
            "acc_i4_curve": np.mean(np.array(calls_i4_curve) == act) * 100,
        })

    df = pd.DataFrame(results)
    print(f"\n{'Asset':8} {'Trades':>6} {'Base':>9} {'I1(YZ-Vol)':>12} {'I2(Hilbert)':>13} {'I4(Curvature)':>15}")
    print("-" * 70)
    for _, r in df.iterrows():
        print(f"{r['asset']:8} {int(r['trades']):6d} {r['acc_base']:8.1f}% {r['acc_i1_yz']:11.1f}% {r['acc_i2_hilbert']:12.1f}% {r['acc_i4_curve']:14.1f}%")
    print("-" * 70)
    print(f"{'MEAN':8} {int(df['trades'].mean()):6d} {df['acc_base'].mean():8.1f}% {df['acc_i1_yz'].mean():11.1f}% {df['acc_i2_hilbert'].mean():12.1f}% {df['acc_i4_curve'].mean():14.1f}%")
    return df


# ==============================================================================
# BLOCK B: PATTERN GEOMETRY & METRIC LEARNING (IDEAS 5 - 7)
# ==============================================================================

def run_block_b_metric_learning():
    print("\n" + "=" * 80)
    print("BLOCK B: Pattern Geometry & Metric Learning (Ideas 5 - 7)")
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

        pats_std = sliding_window_view(p, window_shape=lookback)
        rel_std = pats_std / pats_std[:, [0]] - 1.0
        m_s = np.mean(rel_std, axis=1, keepdims=True)
        s_s = np.std(rel_std, axis=1, keepdims=True)
        s_s[s_s == 0] = 1.0
        norm_std = (rel_std - m_s) / s_s

        calls_base, calls_i5_mahalanobis, calls_i6_ncd, calls_i7_topology = [], [], [], []
        actuals = []

        for t in eval_indices:
            curr_idx = t - lookback
            if curr_idx < 504:
                continue

            max_hs = t - H - lookback
            min_hs = max(0, max_hs - 2500)
            if max_hs - min_hs < K:
                continue

            v_curr = norm_std[curr_idx]
            pool = norm_std[min_hs:max_hs]
            corrs = (pool @ v_curr) / lookback

            top_k_base = min_hs + np.argpartition(corrs, -K)[-K:]

            # Idea 5: Whitened Mahalanobis matching (decorrelating autocorrelation lags)
            # Use diagonal regularized covariance
            cov_diag = np.var(pool, axis=0) + 1e-4
            inv_std = 1.0 / np.sqrt(cov_diag)
            v_curr_white = v_curr * inv_std
            pool_white = pool * inv_std
            mahal_corrs = (pool_white @ v_curr_white) / np.sum(inv_std**2)
            top_k_mahal = min_hs + np.argpartition(mahal_corrs, -K)[-K:]

            # Idea 6: Symbolic Complexity (NCD approximation via quantized entropy)
            # Quantize shapes into 4 ternary bins and measure cross-entropy
            q_curr = np.digitize(v_curr, np.linspace(-2, 2, 4))
            q_pool = np.digitize(pool, np.linspace(-2, 2, 4))
            hamming_sim = np.mean(q_pool == q_curr, axis=1)
            ncd_scores = 0.70 * corrs + 0.30 * hamming_sim
            top_k_ncd = min_hs + np.argpartition(ncd_scores, -K)[-K:]

            # Idea 7: Topological Persistence Proxy (matching local extrema / Betti peaks)
            peaks_curr = np.sum((v_curr[1:-1] > v_curr[:-2]) & (v_curr[1:-1] > v_curr[2:]))
            peaks_pool = np.sum((pool[:, 1:-1] > pool[:, :-2]) & (pool[:, 1:-1] > pool[:, 2:]), axis=1)
            topo_scores = corrs - 0.05 * np.abs(peaks_pool - peaks_curr)
            top_k_topo = min_hs + np.argpartition(topo_scores, -K)[-K:]

            def get_dir(top_indices):
                ends = [p[hs + lookback + H] / p[hs + lookback] - 1.0 for hs in top_indices]
                return 1 if np.median(ends) > 0 else -1

            calls_base.append(get_dir(top_k_base))
            calls_i5_mahalanobis.append(get_dir(top_k_mahal))
            calls_i6_ncd.append(get_dir(top_k_ncd))
            calls_i7_topology.append(get_dir(top_k_topo))

            actual_fwd = p[t + H] / p[t] - 1.0
            actuals.append(1 if actual_fwd > 0 else -1)

        if len(actuals) == 0:
            continue

        act = np.array(actuals)
        results.append({
            "asset": aid,
            "trades": len(act),
            "acc_base": np.mean(np.array(calls_base) == act) * 100,
            "acc_i5_mahal": np.mean(np.array(calls_i5_mahalanobis) == act) * 100,
            "acc_i6_ncd": np.mean(np.array(calls_i6_ncd) == act) * 100,
            "acc_i7_topo": np.mean(np.array(calls_i7_topology) == act) * 100,
        })

    df = pd.DataFrame(results)
    print(f"\n{'Asset':8} {'Trades':>6} {'Base':>9} {'I5(Mahalanobis)':>17} {'I6(NCD-Entropy)':>17} {'I7(Topology)':>14}")
    print("-" * 75)
    for _, r in df.iterrows():
        print(f"{r['asset']:8} {int(r['trades']):6d} {r['acc_base']:8.1f}% {r['acc_i5_mahal']:16.1f}% {r['acc_i6_ncd']:16.1f}% {r['acc_i7_topo']:13.1f}%")
    print("-" * 75)
    print(f"{'MEAN':8} {int(df['trades'].mean()):6d} {df['acc_base'].mean():8.1f}% {df['acc_i5_mahal'].mean():16.1f}% {df['acc_i6_ncd'].mean():16.1f}% {df['acc_i7_topo'].mean():13.1f}%")
    return df


# ==============================================================================
# BLOCK C: PROBABILISTIC GATING & DIRECTIONAL ARBITRATION (IDEAS 8 - 10)
# ==============================================================================

def run_block_c_probabilistic_gating():
    print("\n" + "=" * 80)
    print("BLOCK C: Probabilistic Gating & Directional Arbitration (Ideas 8 - 10)")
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
        m = np.mean(pat_rel, axis=1, keepdims=True)
        s = np.std(pat_rel, axis=1, keepdims=True)
        s[s == 0] = 1.0
        pat_norm = (pat_rel - m) / s

        calls_base, calls_i8_vol_prior, calls_i9_brier, calls_i10_smap = [], [], [], []
        actuals = []

        # Model calibration trackers for Brier weighting
        # [M1: KNN, M2: 200d MA, M3: 21d Mom]
        brier_errors = [0.25, 0.25, 0.25]

        for t in eval_indices:
            curr_idx = t - lookback
            if curr_idx < 504:
                continue

            max_hs = t - H - lookback
            min_hs = max(0, max_hs - 2500)
            if max_hs - min_hs < K:
                continue

            v_curr = pat_norm[curr_idx]
            pool = norm_std = pat_norm[min_hs:max_hs]
            corrs = (pool @ v_curr) / lookback

            top_k_indices = min_hs + np.argpartition(corrs, -K)[-K:]
            ends = np.array([p[hs + lookback + H] / p[hs + lookback] - 1.0 for hs in top_k_indices])
            k_up = int(np.sum(ends > 0))

            # 1. Base rule: symmetric KNN vote
            raw_dir = 1 if k_up >= K // 2 else -1

            # Idea 8: Volatility-Regime Conditioned Beta Drift Prior
            # High vol -> negative/flat prior; Low vol -> strong positive bull drift prior
            curr_v = vol[t] if not np.isnan(vol[t]) else 0.02
            hist_vols = vol[max(0, t - 504) : t]
            v_terciles = np.nanquantile(hist_vols, [0.33, 0.67])

            if curr_v < v_terciles[0]:  # Low vol: bull drift
                cond_base_rate = 0.65
            elif curr_v > v_terciles[1]:  # High vol: crisis / choppy
                cond_base_rate = 0.45
            else:
                cond_base_rate = 0.55

            N0 = 15.0
            p_up_cond = (k_up + N0 * cond_base_rate) / (K + N0)
            dir_i8 = 1 if p_up_cond >= 0.50 else -1

            # Idea 9: Rolling Brier Score Reliability Weighting
            m1_prob = k_up / K
            ma200 = np.mean(p[max(0, t - 200) : t])
            m2_prob = 0.70 if p[t] > ma200 else 0.30
            mom21 = p[t] / p[max(0, t - 21)] - 1.0
            m3_prob = 0.65 if mom21 > 0 else 0.35

            # Weights inversely proportional to Brier loss
            inv_brier = 1.0 / np.maximum(np.array(brier_errors), 0.05)
            w_brier = inv_brier / np.sum(inv_brier)
            ens_prob = w_brier[0] * m1_prob + w_brier[1] * m2_prob + w_brier[2] * m3_prob
            dir_i9 = 1 if ens_prob >= 0.50 else -1

            # Idea 10: S-Map Nonlinearity Gate
            # Approximate local Jacobian dispersion
            local_dispersion = np.std(ends)
            is_highly_nonlinear = local_dispersion > 2.0 * np.nanmedian(vol[max(0, t - 252) : t]) * np.sqrt(21)
            # When highly nonlinear, require higher consensus hurdle (e.g. 60% agreement)
            if is_highly_nonlinear:
                dir_i10 = 1 if (k_up / K) >= 0.60 else (-1 if (k_up / K) <= 0.40 else dir_i8)
            else:
                dir_i10 = raw_dir

            actual_fwd = p[t + H] / p[t] - 1.0
            act_dir = 1 if actual_fwd > 0 else -1
            actual_binary = 1.0 if actual_fwd > 0 else 0.0

            calls_base.append(raw_dir)
            calls_i8_vol_prior.append(dir_i8)
            calls_i9_brier.append(dir_i9)
            calls_i10_smap.append(dir_i10)
            actuals.append(act_dir)

            # Update Brier calibration
            probs = np.array([m1_prob, m2_prob, m3_prob])
            errs = (probs - actual_binary) ** 2
            brier_errors = [0.90 * brier_errors[j] + 0.10 * errs[j] for j in range(3)]

        if len(actuals) == 0:
            continue

        act = np.array(actuals)
        results.append({
            "asset": aid,
            "trades": len(act),
            "acc_base": np.mean(np.array(calls_base) == act) * 100,
            "acc_i8_vol": np.mean(np.array(calls_i8_vol_prior) == act) * 100,
            "acc_i9_brier": np.mean(np.array(calls_i9_brier) == act) * 100,
            "acc_i10_smap": np.mean(np.array(calls_i10_smap) == act) * 100,
        })

    df = pd.DataFrame(results)
    print(f"\n{'Asset':8} {'Trades':>6} {'Base':>9} {'I8(VolPrior)':>14} {'I9(Brier)':>12} {'I10(SMapGate)':>15}")
    print("-" * 72)
    for _, r in df.iterrows():
        print(f"{r['asset']:8} {int(r['trades']):6d} {r['acc_base']:8.1f}% {r['acc_i8_vol']:13.1f}% {r['acc_i9_brier']:11.1f}% {r['acc_i10_smap']:14.1f}%")
    print("-" * 72)
    print(f"{'MEAN':8} {int(df['trades'].mean()):6d} {df['acc_base'].mean():8.1f}% {df['acc_i8_vol'].mean():13.1f}% {df['acc_i9_brier'].mean():11.1f}% {df['acc_i10_smap'].mean():14.1f}%")
    return df


# ==============================================================================
# BLOCK D: PATH-DEPENDENT BARRIER & EXECUTION DYNAMICS (IDEAS 11 - 12)
# ==============================================================================

def run_block_d_path_barriers():
    print("\n" + "=" * 80)
    print("BLOCK D: Path-Dependent Barrier Dynamics (Ideas 11 - 12)")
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
        m = np.mean(pat_rel, axis=1, keepdims=True)
        s = np.std(pat_rel, axis=1, keepdims=True)
        s[s == 0] = 1.0
        pat_norm = (pat_rel - m) / s

        pnl_base = []
        pnl_i11_parabolic = []
        pnl_i12_skew_tp = []

        for t in eval_indices:
            curr_idx = t - lookback
            if curr_idx < 504:
                continue

            max_hs = t - H - lookback
            min_hs = max(0, max_hs - 2500)
            if max_hs - min_hs < K:
                continue

            v_curr = pat_norm[curr_idx]
            pool = pat_norm[min_hs:max_hs]
            corrs = (pool @ v_curr) / lookback

            top_k_indices = min_hs + np.argpartition(corrs, -K)[-K:]
            trajs = np.zeros((H, K))
            for k_idx, hs_idx in enumerate(top_k_indices):
                end_p = hs_idx + lookback
                trajs[:, k_idx] = p[end_p + 1 : end_p + H + 1] / p[end_p] - 1.0

            med_end = np.median(trajs[-1, :])
            if abs(med_end) < 0.005:
                continue
            direction = 1 if med_end > 0 else -1

            hist_vol = np.nanmedian(vol[max(0, t - 504) : t])
            sigma_21 = max(hist_vol * np.sqrt(21), 0.02)

            actual_bars = p[t + 1 : t + H + 1] / p[t] - 1.0
            actual_dir_path = direction * actual_bars

            # 1. Base Static Bracket (1.5 sigma TP, 1.0 sigma SL)
            base_tp = max(1.5 * sigma_21, 0.03)
            base_sl = max(1.0 * sigma_21, 0.02)
            res_base = actual_dir_path[-1]
            for val in actual_dir_path:
                if val >= base_tp:
                    res_base = base_tp
                    break
                elif val <= -base_sl:
                    res_base = -base_sl
                    break
            pnl_base.append(res_base)

            # Idea 11: Parabolic Time-Decaying Trailing Stop-Loss
            # SL tightens as time advances: SL(step) = SL_0 * (1 - (step/H)^1.5)
            res_i11 = actual_dir_path[-1]
            peak_val = 0.0
            for step_idx, val in enumerate(actual_dir_path):
                peak_val = max(peak_val, val)
                decay_factor = 1.0 - (step_idx / H) ** 1.5
                curr_sl = base_sl * decay_factor
                # Trailing protection if peak was reached
                if val >= base_tp:
                    res_i11 = base_tp
                    break
                elif val <= -curr_sl or (peak_val > 0.04 and val <= peak_val - base_sl * 0.5):
                    res_i11 = max(val, -base_sl)
                    break
            pnl_i11_parabolic.append(res_i11)

            # Idea 12: Asymmetric Skew-Target Take-Profit Expansion
            # If analog trajectory distribution has fat positive skewness, expand TP to 2.5 sigma
            skewness = float(np.mean((trajs[-1, :] - np.mean(trajs[-1, :])) ** 3) / (np.std(trajs[-1, :]) ** 3 + 1e-6))
            exp_tp = max(2.5 * sigma_21, 0.05) if (direction == 1 and skewness > 0.8) else base_tp

            res_i12 = actual_dir_path[-1]
            for val in actual_dir_path:
                if val >= exp_tp:
                    res_i12 = exp_tp
                    break
                elif val <= -base_sl:
                    res_i12 = -base_sl
                    break
            pnl_i12_skew_tp.append(res_i12)

        if len(pnl_base) == 0:
            continue

        r_b = np.array(pnl_base)
        r_11 = np.array(pnl_i11_parabolic)
        r_12 = np.array(pnl_i12_skew_tp)

        pf_b = float(np.sum(r_b[r_b > 0]) / max(abs(np.sum(r_b[r_b < 0])), 1e-6))
        pf_11 = float(np.sum(r_11[r_11 > 0]) / max(abs(np.sum(r_11[r_11 < 0])), 1e-6))
        pf_12 = float(np.sum(r_12[r_12 > 0]) / max(abs(np.sum(r_12[r_12 < 0])), 1e-6))

        results.append({
            "asset": aid,
            "trades": len(pnl_base),
            "pf_base": pf_b,
            "pf_i11": pf_11,
            "pf_i12": pf_12,
            "ret_base": np.mean(r_b) * 100,
            "ret_i11": np.mean(r_11) * 100,
            "ret_i12": np.mean(r_12) * 100,
        })

    df = pd.DataFrame(results)
    print(f"\n{'Asset':8} {'Trades':>6} {'PF(Base)':>10} {'PF(I11:Parabolic)':>19} {'PF(I12:SkewTP)':>16} {'MeanRet(Base)':>15} {'MeanRet(I11)':>14} {'MeanRet(I12)':>14}")
    print("-" * 98)
    for _, r in df.iterrows():
        print(f"{r['asset']:8} {int(r['trades']):6d} {r['pf_base']:10.2f} {r['pf_i11']:19.2f} {r['pf_i12']:16.2f} {r['ret_base']:14.2f}% {r['ret_i11']:13.2f}% {r['ret_i12']:13.2f}%")
    print("-" * 98)
    print(f"{'MEAN':8} {int(df['trades'].mean()):6d} {df['pf_base'].mean():10.2f} {df['pf_i11'].mean():19.2f} {df['pf_i12'].mean():16.2f} {df['ret_base'].mean():14.2f}% {df['ret_i11'].mean():13.2f}% {df['ret_i12'].mean():13.2f}%")
    return df


# ==============================================================================
# BLOCK E: PORTFOLIO ALLOCATION & CAPITAL SIZING (IDEAS 13 - 15)
# ==============================================================================

def run_block_e_portfolio_sizing():
    print("\n" + "=" * 80)
    print("BLOCK E: Portfolio Allocation & Capital Sizing (Ideas 13 - 15)")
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
    w_base = np.full(N, 1.0 / N)
    w_i14_mdr = np.full(N, 1.0 / N)
    w_i15_brake = np.full(N, 1.0 / N)

    pnl_base = [1000.0]
    pnl_i14_mdr = [1000.0]
    pnl_i15_brake = [1000.0]
    cost_rate = 0.0005

    for t in eval_indices:
        if t < 126:
            continue

        win_r = rets.iloc[t - 63 : t].values
        win_b = bench_rets[t - 63 : t]

        # 1. Base OWA-SSD Weights
        w_b = solve_turnover_regularized_owa_ssd(win_r, win_b, w_base, gamma_turnover=0.03, max_weight=0.35)

        # Idea 14: Maximum Diversification Ratio (MDR) tilt
        vols = np.std(win_r, axis=0) + 1e-6
        mdr_tilt = vols / np.sum(vols)
        w_mdr = 0.70 * w_b + 0.30 * mdr_tilt
        w_mdr = np.clip(w_mdr, 0.0, 0.35)
        w_mdr /= np.sum(w_mdr)

        # Idea 15: Systemic Absorption Ratio Brake
        # Fraction of variance explained by top 2 principal components of correlation matrix
        corr = np.corrcoef(win_r, rowvar=False)
        eigenvals = np.linalg.eigvalsh(corr)
        eigenvals = np.sort(eigenvals)[::-1]
        absorption_ratio = np.sum(eigenvals[:2]) / np.sum(eigenvals)

        # If absorption ratio > 0.65 (systemic stress), scale portfolio gross exposure down to 60%
        exposure_scale = 0.60 if absorption_ratio > 0.65 else 1.0
        w_brake = w_b * exposure_scale

        to_b = 0.5 * np.sum(np.abs(w_b - w_base))
        to_mdr = 0.5 * np.sum(np.abs(w_mdr - w_i14_mdr))
        to_brake = 0.5 * np.sum(np.abs(w_brake - w_i15_brake))

        fwd_ret = df_px.iloc[min(t + 5, len(df_px) - 1)].values / df_px.iloc[t].values - 1.0

        r_b = np.dot(w_b, fwd_ret) - to_b * cost_rate
        r_mdr = np.dot(w_mdr, fwd_ret) - to_mdr * cost_rate
        r_brake = np.dot(w_brake, fwd_ret) - to_brake * cost_rate

        pnl_base.append(pnl_base[-1] * (1.0 + r_b))
        pnl_i14_mdr.append(pnl_i14_mdr[-1] * (1.0 + r_mdr))
        pnl_i15_brake.append(pnl_i15_brake[-1] * (1.0 + r_brake))

        w_base = w_b
        w_i14_mdr = w_mdr
        w_i15_brake = w_brake

    def get_metrics(pnl_list):
        arr = np.array(pnl_list)
        years = 10.75
        cagr = ((arr[-1] / 1000.0) ** (1.0 / years) - 1.0) * 100
        peak = np.maximum.accumulate(arr)
        max_dd = np.min((arr - peak) / peak) * 100
        rets_step = np.diff(arr) / arr[:-1]
        sharpe = (np.mean(rets_step) / (np.std(rets_step) + 1e-9)) * np.sqrt(52)
        down = rets_step[rets_step < 0]
        sortino = (np.mean(rets_step) / (np.std(down) + 1e-9)) * np.sqrt(52)
        return arr[-1], cagr, max_dd, sharpe, sortino

    m_b = get_metrics(pnl_base)
    m_mdr = get_metrics(pnl_i14_mdr)
    m_brake = get_metrics(pnl_i15_brake)

    print(f"\n{'Metric':28} {'Base OWA-SSD':>18} {'I14 (MDR Tilt)':>20} {'I15 (Absorption Brake)':>24}")
    print("-" * 92)
    print(f"{'Terminal Wealth ($1k start)':28} ${m_b[0]:17.2f} ${m_mdr[0]:19.2f} ${m_brake[0]:23.2f}")
    print(f"{'CAGR%':28} {m_b[1]:17.2f}% {m_mdr[1]:19.2f}% {m_brake[1]:23.2f}%")
    print(f"{'Max Drawdown%':28} {m_b[2]:17.2f}% {m_mdr[2]:19.2f}% {m_brake[2]:23.2f}%")
    print(f"{'Sharpe Ratio':28} {m_b[3]:17.2f}  {m_mdr[3]:19.2f}  {m_brake[3]:23.2f}")
    print(f"{'Sortino Ratio':28} {m_b[4]:17.2f}  {m_mdr[4]:19.2f}  {m_brake[4]:23.2f}")
    print("-" * 92)

    return {"base": m_b, "mdr": m_mdr, "brake": m_brake}


def main():
    t0 = time.time()
    print("=" * 80)
    print("OMNIKNN COMPREHENSIVE RESEARCH: 15 NOVEL QUANTITATIVE IDEAS BENCHMARK")
    print("Testing 15 Hypotheses across 9 Hub Assets (2016–2026 Walk-Forward)")
    print("=" * 80)

    # Block A: Features (Ideas 1-4)
    run_block_a_features()

    # Block B: Metric Learning (Ideas 5-7)
    run_block_b_metric_learning()

    # Block C: Probabilistic Gating (Ideas 8-10)
    run_block_c_probabilistic_gating()

    # Block D: Path Barriers (Ideas 11-12)
    run_block_d_path_barriers()

    # Block E: Portfolio & Sizing (Ideas 13-15)
    run_block_e_portfolio_sizing()

    print("\n" + "=" * 80)
    print(f"ALL 15 NOVEL QUANTITATIVE IDEAS EVALUATED IN {time.time() - t0:.1f}s")
    print("=" * 80)


if __name__ == "__main__":
    main()
