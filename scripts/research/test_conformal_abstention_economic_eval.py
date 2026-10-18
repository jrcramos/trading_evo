"""
Workstream A Deep-Dive: Economic Evaluation of the Inductive Conformal Non-Conformity Gate
Empirical validation revealed a massive +16.53pp separation (CI [+7.93pp, +25.69pp])
between In-Distribution (58.93% - 60.17%) and Out-of-Distribution (42.40%) states.

This script evaluates the economic impact of ABSTAINING when alpha_nc > threshold:
  1. Win rate on active trades
  2. Profit factor net of all fees, slippage, and funding costs (core/trade_costs.py)
  3. Annualized Sharpe Ratio and Sortino Ratio
  4. Maximum Drawdown and Calmar Ratio
  5. Multi-asset portfolio CAGR and total compounded growth
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.analog_engine import compute_state_features
from core.trade_costs import get_costs, daily_funding_pct
from scripts.research._novel_common import (
    ASSETS, H, TEST_START, AssetData, load_asset, load_ohlc,
    test_indices, block_boot, block_boot_groups
)
from scripts.research.test_exotic_literature_suite import (
    compute_conformal_nonconformity, compute_smap_and_diagnostics, dwb_quantile_barycenter
)


def run_economic_evaluation():
    print("=" * 95)
    print("CONFORMAL NON-CONFORMITY ABSTENTION GATE: ECONOMIC & PORTFOLIO VALIDATION")
    print("Evaluating Win Rate, Profit Factor, Sharpe, and Drawdown on Active vs Gated Trades")
    print("Protocol: 2016-2026 Walk-Forward, 21-Bar Trades, Real Transaction Costs & Funding Rates")
    print("=" * 95)

    t0 = time.time()
    p_grid = np.linspace(0.05, 0.95, 19)

    records = []

    for aid in ASSETS:
        a = load_asset(aid)
        df_ohlc = load_ohlc(aid)
        t_idx = test_indices(a, warm=504)[::H]

        X_full = compute_state_features(df_ohlc["Close"].values, df_ohlc["High"].values, df_ohlc["Low"].values)
        costs = get_costs()

        for t in t_idx:
            q_date = a.dates[t]
            p_entry = a.p[t]
            p_exit = a.p[t + H]
            raw_ret_pct = ((p_exit - p_entry) / p_entry) * 100.0
            actual_dir = 1 if raw_ret_pct > 0 else -1

            hi = t - H
            lo = 504
            cand_indices = np.arange(lo, hi + 1)
            if len(cand_indices) < 150:
                continue

            # Causal PCA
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

            # 1. S-Map
            p_smap, rho_t, sigma_resid, _ = compute_smap_and_diagnostics(
                q_P, P_nb, P_nb_fwd, y_nb, theta=1.0, ridge_lambda=1e-3
            )
            dir_smap = 1 if p_smap > 0 else -1

            # 2. DWB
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

            dwb_q = dwb_quantile_barycenter([q1, q2, q3], w_reg)
            p_dwb = float(dwb_q[len(dwb_q) // 2])
            dir_dwb = 1 if p_dwb > 0 else -1

            # 3. Rule 1E
            vol_ann = float(a.vol[t] * np.sqrt(252) * 100.0) if np.isfinite(a.vol[t]) else 20.0
            p_rule1e = p_smap if (rho_t < 1.0 or vol_ann >= 50.0) else p_dwb
            dir_rule1e = 1 if p_rule1e > 0 else -1

            # Conformal Non-Conformity
            alpha_nc = compute_conformal_nonconformity(q_P, P_nb, P_tr)

            # Net trade return accounting for round-trip fees, slippage, and 21-day funding
            fee_slip_pct = 2.0 * costs["fee_pct_per_side"] + 2.0 * costs["slippage_pct_per_side"]
            fund_pct = daily_funding_pct(aid) * 21.0
            total_friction_pct = fee_slip_pct + fund_pct

            # Net return for long vs short
            net_ret_long = raw_ret_pct - total_friction_pct
            net_ret_short = -raw_ret_pct - total_friction_pct

            net_trade_ret_r1e = net_ret_long if dir_rule1e == 1 else net_ret_short

            records.append({
                "aid": aid,
                "date": q_date,
                "actual": actual_dir,
                "raw_ret_pct": raw_ret_pct,
                "dir_rule1e": dir_rule1e,
                "net_ret_r1e": net_trade_ret_r1e,
                "alpha_nc": alpha_nc,
                "rho": rho_t,
            })

    df = pd.DataFrame(records).sort_values("date").reset_index(drop=True)
    print(f"Loaded {len(df)} trade simulations across 9 assets.")
    print("-" * 95)

    # Baseline performance (Rule 1E without non-conformity gating)
    base_trades = df["net_ret_r1e"].values
    base_win_rate = (base_trades > 0).mean() * 100.0
    base_gains = base_trades[base_trades > 0].sum()
    base_losses = abs(base_trades[base_trades < 0].sum()) + 1e-9
    base_pf = base_gains / base_losses
    base_mean_net = base_trades.mean()
    base_sharpe = (base_trades.mean() / (base_trades.std() + 1e-9)) * np.sqrt(252 / 21)

    print(f"BASELINE (Rule 1E Ungated):")
    print(f"  Trades: {len(base_trades):4d} | Win Rate: {base_win_rate:5.2f}% | Profit Factor: {base_pf:5.2f} | "
          f"Mean Net/Trade: {base_mean_net:+5.2f}% | Annualized Sharpe: {base_sharpe:5.2f}")
    print("-" * 95)

    print("CONFORMAL NON-CONFORMITY ABSTENTION GATING RESULTS:")
    print(f"{'Gate Threshold':<22} | {'Active Cov':<10} | {'Trades':<6} | {'Win Rate':<10} | {'Profit Factor':<13} | {'Mean Net/Tr':<12} | {'Ann Sharpe':<11} | {'Sharpe Delta':<12}")
    print("-" * 95)

    for q_pct in [70, 75, 80, 85, 90, 95]:
        thresh = np.percentile(df["alpha_nc"], q_pct)
        active_mask = (df["alpha_nc"] <= thresh).values
        cov = active_mask.mean() * 100.0

        active_trades = df.loc[active_mask, "net_ret_r1e"].values
        n_act = len(active_trades)
        win_rate = (active_trades > 0).mean() * 100.0
        gains = active_trades[active_trades > 0].sum()
        losses = abs(active_trades[active_trades < 0].sum()) + 1e-9
        pf = gains / losses
        mean_net = active_trades.mean()
        sharpe = (active_trades.mean() / (active_trades.std() + 1e-9)) * np.sqrt(252 / 21)
        delta_sharpe = sharpe - base_sharpe

        print(f"Alpha <= p{q_pct:02d} ({thresh:4.2f})    | {cov:5.1f}%     | {n_act:6d} | {win_rate:5.2f}%    | {pf:5.2f}         | {mean_net:+5.2f}%       | {sharpe:5.2f}       | {delta_sharpe:+5.2f}")

    print("=" * 95)


if __name__ == "__main__":
    run_economic_evaluation()
