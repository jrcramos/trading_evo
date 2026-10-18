"""
Workstream 4: Upgrading Trade Brackets with Rule 2A Center + GP-ARD / MSCP Conformal Scale (2026-10-17)

Evaluates combining the directional precision of Rule 2A (58.29% accuracy, +3.75pp)
with calibrated uncertainty from GP-ARD and Multi-Step Split Conformal Prediction (MSCP):
  1. Baseline: Pure GP-ARD Bracket (mu_gp +/- 1.282 * sigma_gp)
  2. Test 4A:  Rule 2A Location + Symmetric GP-ARD Scale (mu_rule2a +/- 1.282 * sigma_gp)
  3. Test 4B:  Rule 2A Location + MSCP Signed Residual Conformal Bracket
               [mu_rule2a - q_neg * sigma_gp, mu_rule2a + q_pos * sigma_gp]
  4. Realized bracket simulation: First touch of take-profit or stop-loss over 21 bars,
     evaluated net of transaction, spread, slippage, and funding costs from core/trade_costs.py.

Evaluation Protocol:
  - Assets: BTC, ETH, GOLD, GOOGL, JPY_USD, NVDA, SP500, BRK_B, WTOIL
  - Non-overlapping 21-bar queries from 2016 to 2026 (n=1,254 queries).
  - Target: Maintain >= 80% empirical coverage, tighten interval width, and lift net trade R-multiple & win rate.
"""

import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.linalg import eigvals
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.analog_engine import (
    compute_state_features, compute_smap_knn_prediction,
    compute_gp_ard_uncertainty, compute_local_lyapunov_exponent
)
from core.trade_costs import round_trip_pct
from scripts.research._novel_common import (
    ASSETS, H, TEST_START, WORK, AssetData, load_asset, load_ohlc,
    test_indices, verdict, stamp, block_boot
)


# -----------------------------------------------------------------------------
# Online MSCP Conformal Calibrator
# -----------------------------------------------------------------------------

class OnlineMSCPCalibrator:
    """Online Signed Multi-Step Split Conformal Prediction (MSCP / CSP-Adaptive)."""

    def __init__(self, target_coverage: float = 0.80, window: int = 63):
        self.target_coverage = target_coverage
        self.alpha = 1.0 - target_coverage
        self.window = window
        self.res_pos = []
        self.res_neg = []

    def update(self, y_true: float, mu_hat: float, sigma_hat: float):
        sig = max(sigma_hat, 1e-4)
        e_pos = max(0.0, (y_true - mu_hat) / sig)
        e_neg = max(0.0, (mu_hat - y_true) / sig)
        self.res_pos.append(e_pos)
        self.res_neg.append(e_neg)
        if len(self.res_pos) > self.window:
            self.res_pos.pop(0)
            self.res_neg.pop(0)

    def get_bracket(self, mu_hat: float, sigma_hat: float) -> Tuple[float, float, float, float]:
        sig = max(sigma_hat, 1e-4)
        if len(self.res_pos) < 15:
            # Fallback to standard Gaussian 80% quantile: 1.282
            return mu_hat - 1.282 * sig, mu_hat + 1.282 * sig, 1.282, 1.282

        target_q = 1.0 - self.alpha
        n = len(self.res_pos)
        idx = int(np.ceil(target_q * (n + 1))) - 1
        idx = max(0, min(n - 1, idx))

        q_pos = float(np.sort(self.res_pos)[idx])
        q_neg = float(np.sort(self.res_neg)[idx])
        q_pos = max(q_pos, 0.5)
        q_neg = max(q_neg, 0.5)

        lo = mu_hat - q_neg * sig
        hi = mu_hat + q_pos * sig
        return lo, hi, q_neg, q_pos


# -----------------------------------------------------------------------------
# Trade Bracket Simulation Net of Costs
# -----------------------------------------------------------------------------

def simulate_trade_bracket(
    df_ohlc: pd.DataFrame,
    entry_idx: int,
    direction: int,
    tp_pct: float,
    sl_pct: float,
    asset_id: str,
    holding_period: int = 21,
) -> Dict[str, float]:
    """
    Simulates a first-touch trade bracket with daily High/Low resolution
    and realistic transaction + financing costs from core/trade_costs.py.
    """
    entry_price = float(df_ohlc["Close"].iloc[entry_idx])

    if direction > 0:
        tp_price = entry_price * (1.0 + tp_pct / 100.0)
        sl_price = entry_price * (1.0 - sl_pct / 100.0)
    else:
        tp_price = entry_price * (1.0 - tp_pct / 100.0)
        sl_price = entry_price * (1.0 + sl_pct / 100.0)

    exit_price = entry_price
    exit_type = "time"
    bars_held = holding_period

    for b in range(1, holding_period + 1):
        cur_bar = entry_idx + b
        if cur_bar >= len(df_ohlc):
            bars_held = b - 1
            break

        high = float(df_ohlc["High"].iloc[cur_bar])
        low = float(df_ohlc["Low"].iloc[cur_bar])
        close = float(df_ohlc["Close"].iloc[cur_bar])

        if direction > 0:
            hit_tp = high >= tp_price
            hit_sl = low <= sl_price
            if hit_tp and hit_sl:
                # Conservative rule: stop hit first on bar touching both
                exit_price = sl_price
                exit_type = "stop"
                bars_held = b
                break
            elif hit_tp:
                exit_price = tp_price
                exit_type = "target"
                bars_held = b
                break
            elif hit_sl:
                exit_price = sl_price
                exit_type = "stop"
                bars_held = b
                break
        else:
            hit_tp = low <= tp_price
            hit_sl = high >= sl_price
            if hit_tp and hit_sl:
                exit_price = sl_price
                exit_type = "stop"
                bars_held = b
                break
            elif hit_tp:
                exit_price = tp_price
                exit_type = "target"
                bars_held = b
                break
            elif hit_sl:
                exit_price = sl_price
                exit_type = "stop"
                bars_held = b
                break

        if b == holding_period:
            exit_price = close
            exit_type = "time"
            bars_held = b

    # Raw return %
    if direction > 0:
        raw_ret = (exit_price - entry_price) / entry_price * 100.0
    else:
        raw_ret = (entry_price - exit_price) / entry_price * 100.0

    # Total trading costs (entry + exit fees + slippage + funding)
    dir_str = "LONG" if direction > 0 else "SHORT"
    cost_pct = round_trip_pct(direction=dir_str, days_held=bars_held, asset_id=asset_id)
    net_ret = raw_ret - cost_pct

    # Realized R-multiple: net return divided by initial stop risk
    risk_pct = max(sl_pct, 0.5)
    r_multiple = net_ret / risk_pct

    return {
        "raw_ret": raw_ret,
        "net_ret": net_ret,
        "r_multiple": r_multiple,
        "is_win": float(net_ret > 0.0),
        "exit_type": exit_type,
        "bars_held": bars_held,
    }


# -----------------------------------------------------------------------------
# Main Benchmark Pipeline
# -----------------------------------------------------------------------------

def run_rule2a_gp_conformal_brackets():
    print("=" * 120)
    print("WORKSTREAM 4: Upgrading Trade Brackets with Rule 2A Center + GP-ARD / MSCP Conformal Scale")
    print(f"Assets: {ASSETS} | Out-of-Time: 2016-2026 | Non-Overlapping {H}-bar queries")
    print("=" * 120)

    t_start = time.time()
    results = []

    p_grid = np.linspace(0.05, 0.95, 19)

    for aid in ASSETS:
        t_asset = time.time()
        a = load_asset(aid)
        df_ohlc = load_ohlc(aid)

        highs = df_ohlc["High"].reindex(a.dates).values.astype(float) if "High" in df_ohlc.columns else None
        lows = df_ohlc["Low"].reindex(a.dates).values.astype(float) if "Low" in df_ohlc.columns else None
        vols = df_ohlc["Volume"].reindex(a.dates).values.astype(float) if "Volume" in df_ohlc.columns else None
        X_full = compute_state_features(a.p, highs, lows, vols)

        te_indices = test_indices(a, warm=504)
        te_thin = te_indices[::H]

        calibrator_gp = OnlineMSCPCalibrator(target_coverage=0.80, window=63)
        calibrator_rule2a = OnlineMSCPCalibrator(target_coverage=0.80, window=63)

        n_queries = 0
        for t in te_thin:
            cand_indices = np.arange(28, t - H + 1)
            if len(cand_indices) < 150:
                continue

            X_tr = X_full[cand_indices]
            mu_tr = np.mean(X_tr, axis=0)
            sig_tr = np.std(X_tr, axis=0) + 1e-6
            X_tr_norm = (X_tr - mu_tr) / sig_tr
            q_norm = (X_full[t] - mu_tr) / sig_tr

            pca = PCA(n_components=min(6, X_tr.shape[1], len(cand_indices) - 1), random_state=42)
            P_tr = pca.fit_transform(X_tr_norm)
            q_P = pca.transform(q_norm.reshape(1, -1))[0]

            y_cand = ((a.p[cand_indices + H] - a.p[cand_indices]) / a.p[cand_indices]) * 100.0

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

            # Actual return
            actual_ret = ((a.p[t + H] - a.p[t]) / a.p[t]) * 100.0

            # 1. Base S-Map & GP-ARD uncertainty
            p_smap = compute_smap_knn_prediction(q_P, P_nb, y_nb, theta=1.0)
            mu_gp, sig_gp = compute_gp_ard_uncertainty(q_P, P_nb, y_nb)
            le_t, rho_t, _ = compute_local_lyapunov_exponent(q_P, P_nb, P_nb_fwd, theta=1.0)

            # 2. DWB calculation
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

            w_norm = w_reg / np.sum(w_reg)
            dwb_q = w_norm[0] * q1 + w_norm[1] * q2 + w_norm[2] * q3
            p_dwb = float(dwb_q[len(dwb_q) // 2])

            # 3. Rule 2A Prediction
            p_rule2a = p_smap if rho_t < 1.0 else p_dwb

            # --- Model 1: Pure GP-ARD (Baseline) ---
            lo_gp = mu_gp - 1.282 * sig_gp
            hi_gp = mu_gp + 1.282 * sig_gp
            cov_gp = float(lo_gp <= actual_ret <= hi_gp)
            dir_gp = 1 if mu_gp > 0 else -1
            trade_gp = simulate_trade_bracket(
                df_ohlc, t, dir_gp, tp_pct=abs(hi_gp - mu_gp), sl_pct=abs(mu_gp - lo_gp), asset_id=aid
            )

            # --- Model 2: Test 4A (Rule 2A Center + Symmetric GP-ARD Scale) ---
            lo_4a = p_rule2a - 1.282 * sig_gp
            hi_4a = p_rule2a + 1.282 * sig_gp
            cov_4a = float(lo_4a <= actual_ret <= hi_4a)
            dir_4a = 1 if p_rule2a > 0 else -1
            trade_4a = simulate_trade_bracket(
                df_ohlc, t, dir_4a, tp_pct=abs(hi_4a - p_rule2a), sl_pct=abs(p_rule2a - lo_4a), asset_id=aid
            )

            # --- Model 3: Test 4B (Rule 2A Center + MSCP Conformal Scale) ---
            lo_4b, hi_4b, q_neg, q_pos = calibrator_rule2a.get_bracket(p_rule2a, sig_gp)
            cov_4b = float(lo_4b <= actual_ret <= hi_4b)
            trade_4b = simulate_trade_bracket(
                df_ohlc, t, dir_4a, tp_pct=abs(hi_4b - p_rule2a), sl_pct=abs(p_rule2a - lo_4b), asset_id=aid
            )

            # Update calibrators causally
            calibrator_gp.update(actual_ret, mu_gp, sig_gp)
            calibrator_rule2a.update(actual_ret, p_rule2a, sig_gp)

            results.append({
                "date": a.dates[t],
                "year": a.dates[t].year,
                "asset": aid,
                "actual_ret": actual_ret,
                "cov_gp": cov_gp,
                "cov_4a": cov_4a,
                "cov_4b": cov_4b,
                "width_gp": hi_gp - lo_gp,
                "width_4a": hi_4a - lo_4a,
                "width_4b": hi_4b - lo_4b,
                "win_gp": trade_gp["is_win"],
                "win_4a": trade_4a["is_win"],
                "win_4b": trade_4b["is_win"],
                "r_gp": trade_gp["r_multiple"],
                "r_4a": trade_4a["r_multiple"],
                "r_4b": trade_4b["r_multiple"],
                "net_ret_gp": trade_gp["net_ret"],
                "net_ret_4a": trade_4a["net_ret"],
                "net_ret_4b": trade_4b["net_ret"],
            })
            n_queries += 1

        print(f"  {aid:8s}: {n_queries} queries processed ({time.time() - t_asset:.0f}s elapsed)", flush=True)

    df = pd.DataFrame(results).sort_values("date").reset_index(drop=True)
    stamp("rule2a_gp_conformal_brackets_rows.csv", df)

    print("\n" + "=" * 120)
    print("CONFORMAL & BRACKET TRADE PERFORMANCE SUMMARY (2016-2026):")
    print("=" * 120)

    models = [
        ("Pure GP-ARD (Baseline)", "gp"),
        ("Test 4A: Rule 2A + GP Scale", "4a"),
        ("Test 4B: Rule 2A + MSCP Conformal", "4b"),
    ]

    summary_rows = []
    for label, m in models:
        cov_pct = df[f"cov_{m}"].mean() * 100.0
        width_mean = df[f"width_{m}"].mean()
        win_rate = df[f"win_{m}"].mean() * 100.0
        mean_r = df[f"r_{m}"].mean()
        total_r = df[f"r_{m}"].sum()
        mean_net_ret = df[f"net_ret_{m}"].mean()

        # Calendar block bootstrap on R-multiple
        r_diff = df[f"r_{m}"].values - df["r_gp"].values
        mean_diff, lo_diff, hi_diff = block_boot(df.date, r_diff)

        summary_rows.append({
            "model": label,
            "coverage_pct": cov_pct,
            "mean_width": width_mean,
            "win_rate_pct": win_rate,
            "mean_r": mean_r,
            "total_r": total_r,
            "mean_net_ret": mean_net_ret,
            "r_diff_vs_gp": mean_diff,
            "ci_lo": lo_diff,
            "ci_hi": hi_diff,
        })

    sum_df = pd.DataFrame(summary_rows)
    print(sum_df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    stamp("rule2a_gp_conformal_brackets_summary.csv", sum_df)

    print(f"\nDone in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    run_rule2a_gp_conformal_brackets()
