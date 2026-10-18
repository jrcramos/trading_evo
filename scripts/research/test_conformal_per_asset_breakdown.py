"""
Detailed Per-Asset Breakdown of Workstream A: Conformal Non-Conformity Gate (p75 = 0.88)
Evaluates whether gating out high non-conformity queries improves directional accuracy
and profit factor across all 9 liquid assets individually.
"""

import sys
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
    test_indices
)
from scripts.research.test_exotic_literature_suite import (
    compute_conformal_nonconformity, compute_smap_and_diagnostics, dwb_quantile_barycenter
)

def run_per_asset_analysis():
    print("=" * 95)
    print("PER-ASSET VERIFICATION: CONFORMAL NON-CONFORMITY GATE (Alpha <= p75)")
    print("=" * 95)

    p_grid = np.linspace(0.05, 0.95, 19)
    costs = get_costs()
    results = []

    for aid in ASSETS:
        a = load_asset(aid)
        df_ohlc = load_ohlc(aid)
        t_idx = test_indices(a, warm=504)[::H]

        X_full = compute_state_features(df_ohlc["Close"].values, df_ohlc["High"].values, df_ohlc["Low"].values)

        asset_records = []
        for t in t_idx:
            q_date = a.dates[t]
            raw_ret_pct = ((a.p[t + H] - a.p[t]) / a.p[t]) * 100.0
            actual_dir = 1 if raw_ret_pct > 0 else -1

            hi = t - H
            lo = 504
            cand_indices = np.arange(lo, hi + 1)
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

            p_smap, rho_t, _, _ = compute_smap_and_diagnostics(
                q_P, P_nb, P_nb_fwd, y_nb, theta=1.0, ridge_lambda=1e-3
            )
            dir_smap = 1 if p_smap > 0 else -1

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

            vol_ann = float(a.vol[t] * np.sqrt(252) * 100.0) if np.isfinite(a.vol[t]) else 20.0
            p_rule1e = p_smap if (rho_t < 1.0 or vol_ann >= 50.0) else p_dwb
            dir_rule1e = 1 if p_rule1e > 0 else -1

            alpha_nc = compute_conformal_nonconformity(q_P, P_nb, P_tr)

            fee_slip_pct = 2.0 * costs["fee_pct_per_side"] + 2.0 * costs["slippage_pct_per_side"]
            fund_pct = daily_funding_pct(aid) * 21.0
            total_friction_pct = fee_slip_pct + fund_pct

            net_trade_ret = (raw_ret_pct - total_friction_pct) if dir_rule1e == 1 else (-raw_ret_pct - total_friction_pct)

            asset_records.append({
                "aid": aid,
                "date": q_date,
                "correct": (dir_rule1e == actual_dir),
                "net_ret": net_trade_ret,
                "alpha_nc": alpha_nc,
            })

        df_a = pd.DataFrame(asset_records)
        thresh = np.percentile(df_a["alpha_nc"], 75)
        in_mask = df_a["alpha_nc"] <= thresh

        base_acc = df_a["correct"].mean() * 100.0
        gated_acc = df_a.loc[in_mask, "correct"].mean() * 100.0
        diff_acc = gated_acc - base_acc

        # Profit factors
        b_trades = df_a["net_ret"].values
        b_pf = b_trades[b_trades > 0].sum() / (abs(b_trades[b_trades < 0].sum()) + 1e-9)

        g_trades = df_a.loc[in_mask, "net_ret"].values
        g_pf = g_trades[g_trades > 0].sum() / (abs(g_trades[g_trades < 0].sum()) + 1e-9)
        diff_pf = g_pf - b_pf

        print(f"Asset: {aid:8s} | Baseline Acc: {base_acc:5.1f}% -> Gated Acc: {gated_acc:5.1f}% ({diff_acc:+5.1f}pp) | "
              f"Base PF: {b_pf:4.2f} -> Gated PF: {g_pf:4.2f} ({diff_pf:+4.2f}) | Trades: {len(g_trades)}/{len(b_trades)}")

        results.append({
            "asset": aid,
            "base_acc": base_acc,
            "gated_acc": gated_acc,
            "diff_acc": diff_acc,
            "base_pf": b_pf,
            "gated_pf": g_pf,
            "diff_pf": diff_pf,
        })

    df_res = pd.DataFrame(results)
    print("-" * 95)
    print(f"POOLED AVERAGE: Baseline Acc: {df_res['base_acc'].mean():5.2f}% -> Gated Acc: {df_res['gated_acc'].mean():5.2f}% ({df_res['diff_acc'].mean():+5.2f}pp) | "
          f"Base PF: {df_res['base_pf'].mean():4.2f} -> Gated PF: {df_res['gated_pf'].mean():4.2f} ({df_res['diff_pf'].mean():+4.2f})")
    print(f"Assets with improved accuracy: {(df_res['diff_acc'] >= 0).sum()}/9")
    print(f"Assets with improved Profit Factor: {(df_res['diff_pf'] >= 0).sum()}/9")
    print("=" * 95)

if __name__ == "__main__":
    run_per_asset_analysis()
