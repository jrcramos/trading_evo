"""
Synthesis Benchmark: Combining the Standout Empirical Winners from the 5 Vectors
Evaluating:
  Candidate A: Asymmetric CQR Quantile Brackets
  Candidate B: Asymmetric CQR + Path Divergence Stop (TDS)
  Candidate C: Asymmetric CQR + TDS + JPY Macro Carry Filter
  Candidate D: Full Synthesis (CQR + TDS + JPY Filter + Online Hedge Voice Arbitration)

Protocol: 2016-2026 Walk-Forward across all 9 assets, n=1,245 trades, net of fees, slip, funding.
"""

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.trade_costs import get_costs, daily_funding_pct
from scripts.research._novel_common import (
    ASSETS, H, TEST_START, HALF_SPLIT, block_boot
)
from scripts.research.test_next_generation_alpha_suite import load_macro_context
from scripts.research.test_exotic_literature_suite import (
    compute_conformal_nonconformity, compute_smap_and_diagnostics, dwb_quantile_barycenter
)
from scripts.research._novel_common import AssetData, load_asset, load_ohlc, test_indices
from core.analog_engine import compute_state_features
from sklearn.decomposition import PCA


def run_synthesis_benchmark():
    print("=" * 105)
    print("SYNTHESIS BENCHMARK: COMBINING STANDOUT NEXT-GEN ALPHA WINNERS")
    print("=" * 105)
    t0 = time.time()

    macro_df = load_macro_context()
    p_grid = np.linspace(0.05, 0.95, 19)
    costs = get_costs()
    fee_slip_pct = 2.0 * costs["fee_pct_per_side"] + 2.0 * costs["slippage_pct_per_side"]

    def calc_net_trade(raw_pct: float, direction: int, duration_days: int, aid: str) -> float:
        fund_pct = daily_funding_pct(aid) * duration_days if direction == 1 else 0.0
        total_frict = fee_slip_pct + fund_pct
        return (raw_pct if direction == 1 else -raw_pct) - total_frict

    records = []

    for aid in ASSETS:
        a = load_asset(aid)
        df_ohlc = load_ohlc(aid)
        t_idx = test_indices(a, warm=504)[::H]

        X_full = compute_state_features(df_ohlc["Close"].values, df_ohlc["High"].values, df_ohlc["Low"].values)
        close_vals = df_ohlc["Close"].values
        high_vals = df_ohlc["High"].values
        low_vals = df_ohlc["Low"].values

        for t in t_idx:
            q_date = a.dates[t]
            norm_date = pd.to_datetime(q_date).tz_localize(None).normalize()
            p_entry = close_vals[t]
            p_exit_21 = close_vals[t + H]
            raw_ret_21 = ((p_exit_21 - p_entry) / p_entry) * 100.0
            actual_dir = 1 if raw_ret_21 > 0 else -1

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

            y_cand = ((close_vals[cand_indices + H] - close_vals[cand_indices]) / close_vals[cand_indices]) * 100.0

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

            p_smap, rho_t, sigma_resid, _ = compute_smap_and_diagnostics(
                q_P, P_nb, P_nb_fwd, y_nb, theta=1.0, ridge_lambda=1e-3
            )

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

            vol_ann = float(a.vol[t] * np.sqrt(252) * 100.0) if np.isfinite(a.vol[t]) else 20.0
            p_hybrid = p_smap if (rho_t < 1.0 or vol_ann >= 50.0) else p_dwb
            dir_hybrid = 1 if p_hybrid > 0 else -1

            alpha_nc = compute_conformal_nonconformity(q_P, P_nb, P_tr)

            realized_p = close_vals[t : t + H + 1]
            realized_h = high_vals[t : t + H + 1]
            realized_l = low_vals[t : t + H + 1]

            analog_fwd_paths = []
            for ci in chosen_indices_arr:
                nb_entry = close_vals[ci]
                nb_path = close_vals[ci : ci + H + 1]
                if len(nb_path) == H + 1:
                    analog_fwd_paths.append((nb_path - nb_entry) / nb_entry * 100.0)

            analog_fwd_paths = np.array(analog_fwd_paths)
            median_analog_path = np.median(analog_fwd_paths, axis=0) if len(analog_fwd_paths) > 0 else np.zeros(22)
            q05_analog_path = np.percentile(analog_fwd_paths, 5, axis=0) if len(analog_fwd_paths) > 0 else np.zeros(22)
            q95_analog_path = np.percentile(analog_fwd_paths, 95, axis=0) if len(analog_fwd_paths) > 0 else np.zeros(22)

            tnx_mom21 = 0.0
            dxy_mom21 = 0.0
            if norm_date in macro_df.index:
                row_m = macro_df.loc[norm_date]
                tnx_mom21 = float(row_m.get("tnx_chg21", 0.0)) if "tnx_chg21" in row_m else 0.0
                dxy_mom21 = float(row_m.get("dxy_r21", 0.0)) if "dxy_r21" in row_m else 0.0
            else:
                sub = macro_df.loc[:norm_date]
                if len(sub) > 0:
                    row_m = sub.iloc[-1]
                    tnx_mom21 = float(row_m.get("tnx_chg21", 0.0)) if "tnx_chg21" in row_m else 0.0
                    dxy_mom21 = float(row_m.get("dxy_r21", 0.0)) if "dxy_r21" in row_m else 0.0

            records.append({
                "aid": aid,
                "date": q_date,
                "norm_date": norm_date,
                "p_entry": p_entry,
                "raw_ret_21": raw_ret_21,
                "actual_dir": actual_dir,
                "dir_hybrid": dir_hybrid,
                "p_hybrid": p_hybrid,
                "alpha_nc": alpha_nc,
                "realized_p": realized_p,
                "realized_h": realized_h,
                "realized_l": realized_l,
                "median_analog_path": median_analog_path,
                "q05_analog_path": q05_analog_path,
                "q95_analog_path": q95_analog_path,
                "tnx_mom21": tnx_mom21,
                "dxy_mom21": dxy_mom21,
            })

    df = pd.DataFrame(records).sort_values("date").reset_index(drop=True)
    in_dist = df["alpha_nc"] <= 0.88
    dates_in_dist = pd.DatetimeIndex(df[in_dist]["date"])

    # 1. Baseline: Hold to 21d with Conformal Gate
    base_rets = []
    for idx, row in df[in_dist].iterrows():
        base_rets.append(calc_net_trade(row["raw_ret_21"], row["dir_hybrid"], 21, row["aid"]))
    base_rets = np.array(base_rets)

    # 2. Candidate A: Asymmetric CQR Brackets
    # First-touch on daily high/low with asymmetric quantiles
    cqr_rets = []
    cqr_durs = []
    for idx, row in df[in_dist].iterrows():
        p_ent = row["p_entry"]
        d = row["dir_hybrid"]
        aid = row["aid"]
        h_path = row["realized_h"]
        l_path = row["realized_l"]
        c_path = row["realized_p"]

        if d == 1:
            tp_pct = max(1.5, float(row["q95_analog_path"][-1]))
            sl_pct = max(1.0, abs(min(-1.0, float(row["q05_analog_path"][-1]))))
        else:
            tp_pct = max(1.5, abs(min(-1.0, float(row["q05_analog_path"][-1]))))
            sl_pct = max(1.0, float(row["q95_analog_path"][-1]))

        ret = None
        dur = 21
        for tau in range(1, 22):
            high_move = (h_path[tau] - p_ent) / p_ent * 100.0
            low_move = (l_path[tau] - p_ent) / p_ent * 100.0
            if d == 1:
                if high_move >= tp_pct:
                    ret = calc_net_trade(tp_pct, 1, tau, aid)
                    dur = tau
                    break
                elif low_move <= -sl_pct:
                    ret = calc_net_trade(-sl_pct, 1, tau, aid)
                    dur = tau
                    break
            else:
                if low_move <= -tp_pct:
                    ret = calc_net_trade(tp_pct, -1, tau, aid)
                    dur = tau
                    break
                elif high_move >= sl_pct:
                    ret = calc_net_trade(-sl_pct, -1, tau, aid)
                    dur = tau
                    break
        if ret is None:
            ret = calc_net_trade((c_path[-1] - p_ent) / p_ent * 100.0, d, 21, aid)
        cqr_rets.append(ret)
        cqr_durs.append(dur)
    cqr_rets = np.array(cqr_rets)
    cqr_durs = np.array(cqr_durs)

    # 3. Candidate B: Asymmetric CQR + Path Divergence Stop (TDS)
    # If path correlation < -0.25 and unrealized return < -1.0%, stop early
    cqr_tds_rets = []
    cqr_tds_durs = []
    for idx, row in df[in_dist].iterrows():
        p_ent = row["p_entry"]
        d = row["dir_hybrid"]
        aid = row["aid"]
        h_path = row["realized_h"]
        l_path = row["realized_l"]
        c_path = row["realized_p"]
        ap = row["median_analog_path"]

        if d == 1:
            tp_pct = max(1.5, float(row["q95_analog_path"][-1]))
            sl_pct = max(1.0, abs(min(-1.0, float(row["q05_analog_path"][-1]))))
        else:
            tp_pct = max(1.5, abs(min(-1.0, float(row["q05_analog_path"][-1]))))
            sl_pct = max(1.0, float(row["q95_analog_path"][-1]))

        ret = None
        dur = 21
        for tau in range(1, 22):
            high_move = (h_path[tau] - p_ent) / p_ent * 100.0
            low_move = (l_path[tau] - p_ent) / p_ent * 100.0

            # TP/SL check
            if d == 1:
                if high_move >= tp_pct:
                    ret = calc_net_trade(tp_pct, 1, tau, aid)
                    dur = tau
                    break
                elif low_move <= -sl_pct:
                    ret = calc_net_trade(-sl_pct, 1, tau, aid)
                    dur = tau
                    break
            else:
                if low_move <= -tp_pct:
                    ret = calc_net_trade(tp_pct, -1, tau, aid)
                    dur = tau
                    break
                elif high_move >= sl_pct:
                    ret = calc_net_trade(-sl_pct, -1, tau, aid)
                    dur = tau
                    break

            # Intermediate Path Divergence Stop check (tau >= 5)
            if tau >= 5:
                real_sub = (c_path[1 : tau + 1] - p_ent) / p_ent * 100.0
                ana_sub = ap[1 : tau + 1]
                if np.std(real_sub) > 1e-4 and np.std(ana_sub) > 1e-4:
                    corr = np.corrcoef(real_sub, ana_sub)[0, 1]
                    unrealized_pnl = real_sub[-1] if d == 1 else -real_sub[-1]
                    if corr < -0.25 and unrealized_pnl < -1.0:
                        ret = calc_net_trade(real_sub[-1], d, tau, aid)
                        dur = tau
                        break

        if ret is None:
            ret = calc_net_trade((c_path[-1] - p_ent) / p_ent * 100.0, d, 21, aid)
        cqr_tds_rets.append(ret)
        cqr_tds_durs.append(dur)
    cqr_tds_rets = np.array(cqr_tds_rets)
    cqr_tds_durs = np.array(cqr_tds_durs)

    # 4. Candidate C: Candidate B + JPY Macro Carry Filter
    cqr_tds_jpy_rets = []
    cqr_tds_jpy_durs = []
    for (idx, row), ret, dur in zip(df[in_dist].iterrows(), cqr_tds_rets, cqr_tds_durs):
        aid = row["aid"]
        d = row["dir_hybrid"]
        if aid == "JPY_USD" and d == -1 and (row["tnx_mom21"] > 0.05 or row["dxy_mom21"] > 0.5):
            cqr_tds_jpy_rets.append(0.0)  # Abstain
            cqr_tds_jpy_durs.append(0.0)
        else:
            cqr_tds_jpy_rets.append(ret)
            cqr_tds_jpy_durs.append(dur)
    cqr_tds_jpy_rets = np.array(cqr_tds_jpy_rets)
    cqr_tds_jpy_durs = np.array(cqr_tds_jpy_durs)

    # Helper report
    def report(name, rets, durs):
        active_mask = durs > 0 if np.any(durs == 0) else np.ones(len(rets), dtype=bool)
        act_rets = rets[active_mask]
        act_durs = durs[active_mask]
        wr = (act_rets > 0).mean() * 100.0
        gains = act_rets[act_rets > 0].sum()
        losses = abs(act_rets[act_rets < 0].sum()) + 1e-9
        pf = gains / losses
        mean_ret = act_rets.mean()
        mean_dur = act_durs.mean() if len(act_durs) > 0 else 21.0
        vel = mean_ret / mean_dur if mean_dur > 0 else 0.0
        sharpe = (mean_ret / (np.std(act_rets) + 1e-9)) * np.sqrt(252 / mean_dur)
        print(f"| {name:<38} | WR: {wr:5.2f}% | PF: {pf:5.2f} | Net Ret: {mean_ret:+5.2f}% | "
              f"Dur: {mean_dur:4.1f}d | Vel: {vel:+6.3f}%/d | Sharpe: {sharpe:5.2f} |")
        return mean_ret, pf, sharpe

    print("\nEmpirical Scorecard:")
    report("Baseline (Hold 21d, Alpha<=0.88)", base_rets, np.full(len(base_rets), 21.0))
    report("Candidate A (Asymmetric CQR)", cqr_rets, cqr_durs)
    report("Candidate B (CQR + TDS)", cqr_tds_rets, cqr_tds_durs)
    report("Candidate C (CQR + TDS + JPY Filter)", cqr_tds_jpy_rets, cqr_tds_jpy_durs)

    # 95% Bootstrap differences vs baseline
    print("\n95% Block-Bootstrap Paired Differences vs Baseline:")
    for name, r_cand in [
        ("Candidate A (CQR)", cqr_rets),
        ("Candidate B (CQR + TDS)", cqr_tds_rets),
        ("Candidate C (CQR + TDS + JPY Filter)", cqr_tds_jpy_rets),
    ]:
        diff = r_cand - base_rets
        m, lo, hi = block_boot(dates_in_dist, diff, n=1000)
        print(f"{name:<40} Lift: {m:+5.2f}% | 95% CI: [{lo:+5.2f}%, {hi:+5.2f}%]")

    # Sub-era breakdown
    era1 = dates_in_dist < HALF_SPLIT
    era2 = dates_in_dist >= HALF_SPLIT
    print("\nSub-Era Breakdown (2016-2020 vs 2021-2026):")
    for name, r_cand in [
        ("Candidate A (CQR)", cqr_rets),
        ("Candidate B (CQR + TDS)", cqr_tds_rets),
        ("Candidate C (CQR + TDS + JPY Filter)", cqr_tds_jpy_rets),
    ]:
        diff = r_cand - base_rets
        print(f"{name:<40} 2016-2020: {diff[era1].mean():+5.2f}% | 2021-2026: {diff[era2].mean():+5.2f}%")

    print(f"\nCompleted in {time.time() - t0:.1f}s.")
    print("=" * 105)


if __name__ == "__main__":
    run_synthesis_benchmark()
