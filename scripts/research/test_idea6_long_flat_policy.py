# Research script: Idea 6 - Long/Flat vs. Long/Short Policy Benchmark
# Tests whether standing aside (cash 0%) on bearish KNN votes outperforms
# taking active short positions across all 9 assets from 2016 to present.

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.timesfm_backtest import ASSETS, load_closes

H = 21           # 21-bar forecast horizon
L = 28           # 28-bar lookback window
K = 10           # top 10 analogs
SEP = 14         # 14-bar separation
TEST_START = pd.Timestamp("2016-01-01")

# Realistic perpetual execution costs: fee 0.05% + slippage 0.03% = 0.08% per side (0.16% roundtrip)
ROUNDTRIP_COST = 0.0016


def run_policy_for_asset(aid: str):
    s = load_closes(aid)
    dates = s.index
    p = s.values.astype(float)
    N = len(p)

    # Rank-normalized price windows
    lp = np.log(p)
    W = np.lib.stride_tricks.sliding_window_view(lp, L)
    R = rankdata(W, axis=1).astype(np.float32)
    R -= R.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(R, axis=1, keepdims=True) + 1e-9
    R /= norm

    # Forward 21-bar price returns
    fwd = np.full(N, np.nan)
    fwd[: N - H] = (p[H:] - p[:-H]) / p[:-H]

    test_mask = (dates >= TEST_START) & (np.arange(N) >= L + 252) & (np.arange(N) < N - H)
    test_indices = np.where(test_mask)[0]

    signals = []
    trade_dates = []

    for t in test_indices:
        q_norm = R[t - L + 1]
        max_cand_end = t - H  # causal embargo

        cand_R = R[: max_cand_end - L + 2]
        cand_ends = np.arange(L - 1, max_cand_end + 1)
        sims = cand_R @ q_norm

        order = np.argsort(-sims)
        chosen = []
        for o in order:
            end_idx = cand_ends[o]
            if all(abs(end_idx - ex) >= SEP for ex in chosen):
                chosen.append(end_idx)
                if len(chosen) == K:
                    break

        med_ret = np.median(fwd[chosen])
        signals.append(1 if med_ret >= 0 else -1)
        trade_dates.append(dates[t])

    df = pd.DataFrame({
        "date": trade_dates,
        "signal": signals,
        "ret_21": fwd[test_indices],
    })

    # Thin across all 21 offsets to compute non-overlapping performance metrics
    def evaluate_policy_curves(pos_rule):
        """pos_rule maps signal (+1/-1) to portfolio exposure:
        - Long/Short: +1 if signal>0 else -1
        - Long/Flat:  +1 if signal>0 else 0
        - Buy & Hold: +1 always
        """
        sharpes = []
        cagrs = []
        mdds = []
        total_rets = []

        for off in range(H):
            sub = df.iloc[off::H].copy()
            if len(sub) < 10:
                continue

            # Position
            if pos_rule == "ls":
                pos = sub["signal"].values
            elif pos_rule == "lf":
                pos = np.where(sub["signal"].values > 0, 1.0, 0.0)
            elif pos_rule == "bh":
                pos = np.ones(len(sub))

            # Trade returns net of roundtrip cost on position changes
            raw_ret = pos * sub["ret_21"].values
            # Cost charged when entering a trade
            costs = np.where(pos != 0, ROUNDTRIP_COST, 0.0)
            net_ret = raw_ret - costs

            # Equity curve
            eq = np.cumprod(1.0 + net_ret)
            total_ret = (eq[-1] - 1.0) * 100.0

            # Years
            years = (sub["date"].iloc[-1] - sub["date"].iloc[0]).days / 365.25
            cagr = (eq[-1] ** (1.0 / max(1e-3, years)) - 1.0) * 100.0 if eq[-1] > 0 else -100.0

            # Max drawdown
            peak = np.maximum.accumulate(eq)
            dd = (eq - peak) / peak
            mdd = abs(np.min(dd)) * 100.0

            # Annualized Sharpe (holding period is 21 trading days, ~12 trades/year)
            trades_per_year = 252.0 / H
            mean_r = np.mean(net_ret)
            std_r = np.std(net_ret) + 1e-9
            sharpe = (mean_r / std_r) * np.sqrt(trades_per_year)

            sharpes.append(sharpe)
            cagrs.append(cagr)
            mdds.append(mdd)
            total_rets.append(total_ret)

        return {
            "cagr": float(np.mean(cagrs)),
            "mdd": float(np.mean(mdds)),
            "sharpe": float(np.mean(sharpes)),
            "total_ret": float(np.mean(total_rets)),
        }

    res_ls = evaluate_policy_curves("ls")
    res_lf = evaluate_policy_curves("lf")
    res_bh = evaluate_policy_curves("bh")

    n_indep = len(df) / H

    return {
        "asset": aid,
        "n_indep": round(n_indep, 1),
        "ls_sharpe": round(res_ls["sharpe"], 2),
        "ls_cagr": round(res_ls["cagr"], 1),
        "ls_mdd": round(res_ls["mdd"], 1),
        "lf_sharpe": round(res_lf["sharpe"], 2),
        "lf_cagr": round(res_lf["cagr"], 1),
        "lf_mdd": round(res_lf["mdd"], 1),
        "bh_sharpe": round(res_bh["sharpe"], 2),
        "bh_cagr": round(res_bh["cagr"], 1),
        "bh_mdd": round(res_bh["mdd"], 1),
    }


def main():
    print("=" * 95)
    print("IDEA 6: LONG/FLAT (STAND ASIDE) VS. LONG/SHORT POLICY BENCHMARK")
    print("Testing 2016-present walk-forward causal, independent 21-bar trade evaluation net of costs")
    print("=" * 95)

    t0 = time.time()
    results = []
    for aid in ASSETS:
        res = run_policy_for_asset(aid)
        results.append(res)
        print(f"Asset: {aid:8s} | "
              f"Long/Short: Sharpe {res['ls_sharpe']:+4.2f}, CAGR {res['ls_cagr']:+5.1f}%, MDD {res['ls_mdd']:4.1f}% | "
              f"Long/Flat: Sharpe {res['lf_sharpe']:+4.2f}, CAGR {res['lf_cagr']:+5.1f}%, MDD {res['lf_mdd']:4.1f}% | "
              f"Buy&Hold: Sharpe {res['bh_sharpe']:+4.2f}")

    df_summary = pd.DataFrame(results)
    print("-" * 95)
    mean_ls_s = df_summary["ls_sharpe"].mean()
    mean_ls_c = df_summary["ls_cagr"].mean()
    mean_ls_m = df_summary["ls_mdd"].mean()

    mean_lf_s = df_summary["lf_sharpe"].mean()
    mean_lf_c = df_summary["lf_cagr"].mean()
    mean_lf_m = df_summary["lf_mdd"].mean()

    mean_bh_s = df_summary["bh_sharpe"].mean()
    mean_bh_c = df_summary["bh_cagr"].mean()
    mean_bh_m = df_summary["bh_mdd"].mean()

    print(f"AVERAGE  | Long/Short: Sharpe {mean_ls_s:+4.2f}, CAGR {mean_ls_c:+5.1f}%, MDD {mean_ls_m:4.1f}% | "
          f"Long/Flat: Sharpe {mean_lf_s:+4.2f}, CAGR {mean_lf_c:+5.1f}%, MDD {mean_lf_m:4.1f}% | "
          f"Buy&Hold: Sharpe {mean_bh_s:+4.2f}, CAGR {mean_bh_c:+5.1f}%, MDD {mean_bh_m:4.1f}%")
    print("=" * 95)
    print(f"Run completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
