# Research script: Idea 9 - Macro Trend Filter Circuit Breaker (Close > SMA200)
# Tests whether gating Long/Flat KNN entries with a 200-day moving average filter
# reduces maximum drawdowns and improves Sharpe ratio across all 9 assets from 2016 to present.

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
SMA_WIN = 200    # 200-bar simple moving average
TEST_START = pd.Timestamp("2016-01-01")
ROUNDTRIP_COST = 0.0016


def run_trend_experiment_for_asset(aid: str):
    s = load_closes(aid)
    dates = s.index
    p = s.values.astype(float)
    N = len(p)

    # 200-day SMA computed causally
    sma200 = pd.Series(p).rolling(SMA_WIN, min_periods=SMA_WIN).mean().values

    # Rank-normalized price windows
    lp = np.log(p)
    W = np.lib.stride_tricks.sliding_window_view(lp, L)
    R = rankdata(W, axis=1).astype(np.float32)
    R -= R.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(R, axis=1, keepdims=True) + 1e-9
    R /= norm

    # Forward 21-bar returns
    fwd = np.full(N, np.nan)
    fwd[: N - H] = (p[H:] - p[:-H]) / p[:-H]

    test_mask = (dates >= TEST_START) & (np.arange(N) >= max(L, SMA_WIN) + 50) & (np.arange(N) < N - H)
    test_indices = np.where(test_mask)[0]

    signals_knn = []
    trend_ok = []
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
        signals_knn.append(1 if med_ret >= 0 else 0)
        # Macro Trend Gate: Close > SMA200
        trend_ok.append(bool(p[t] > sma200[t]))
        trade_dates.append(dates[t])

    df = pd.DataFrame({
        "date": trade_dates,
        "knn_long": signals_knn,
        "trend_ok": trend_ok,
        "ret_21": fwd[test_indices],
    })

    # Position rules:
    # 1. Base Long/Flat: Long when KNN is long
    df["pos_base"] = df["knn_long"]
    # 2. Trend-Filtered Long/Flat: Long when KNN is long AND Close > SMA200
    df["pos_trend"] = np.where(df["knn_long"] & df["trend_ok"], 1, 0)
    # 3. Buy & Hold
    df["pos_bh"] = 1

    def eval_policy(pos_col):
        sharpes, cagrs, mdds, expos = [], [], [], []
        for off in range(H):
            sub = df.iloc[off::H]
            if len(sub) < 10:
                continue
            pos = sub[pos_col].values
            raw_ret = pos * sub["ret_21"].values
            costs = np.where(pos != 0, ROUNDTRIP_COST, 0.0)
            net_ret = raw_ret - costs

            eq = np.cumprod(1.0 + net_ret)
            years = (sub["date"].iloc[-1] - sub["date"].iloc[0]).days / 365.25
            cagr = (eq[-1] ** (1.0 / max(1e-3, years)) - 1.0) * 100.0 if eq[-1] > 0 else -100.0

            peak = np.maximum.accumulate(eq)
            dd = (eq - peak) / peak
            mdd = abs(np.min(dd)) * 100.0

            trades_per_year = 252.0 / H
            sharpe = (np.mean(net_ret) / (np.std(net_ret) + 1e-9)) * np.sqrt(trades_per_year)

            sharpes.append(sharpe)
            cagrs.append(cagr)
            mdds.append(mdd)
            expos.append(np.mean(pos) * 100.0)

        return {
            "sharpe": float(np.mean(sharpes)),
            "cagr": float(np.mean(cagrs)),
            "mdd": float(np.mean(mdds)),
            "expo": float(np.mean(expos)),
        }

    res_base = eval_policy("pos_base")
    res_trend = eval_policy("pos_trend")
    res_bh = eval_policy("pos_bh")

    return {
        "asset": aid,
        "base_sh": round(res_base["sharpe"], 2),
        "base_cagr": round(res_base["cagr"], 1),
        "base_mdd": round(res_base["mdd"], 1),
        "base_expo": round(res_base["expo"], 1),
        "trend_sh": round(res_trend["sharpe"], 2),
        "trend_cagr": round(res_trend["cagr"], 1),
        "trend_mdd": round(res_trend["mdd"], 1),
        "trend_expo": round(res_trend["expo"], 1),
        "bh_sh": round(res_bh["sharpe"], 2),
        "bh_cagr": round(res_bh["cagr"], 1),
        "bh_mdd": round(res_bh["mdd"], 1),
    }


def main():
    print("=" * 105)
    print("IDEA 9: MACRO TREND FILTER CIRCUIT BREAKER (Close > SMA200) BENCHMARK")
    print("Testing 2016-present causal walk-forward: Base Long/Flat vs. Trend-Filtered Long/Flat")
    print("Non-overlapping independent 21-bar trade evaluation (averaged over 21 offsets, net of fees)")
    print("=" * 105)

    t0 = time.time()
    results = []
    for aid in ASSETS:
        res = run_trend_experiment_for_asset(aid)
        results.append(res)
        print(f"Asset: {aid:8s} | "
              f"Base L/F: Sh {res['base_sh']:+4.2f}, CAGR {res['base_cagr']:+5.1f}%, MDD {res['base_mdd']:4.1f}% (Exp {res['base_expo']:4.1f}%) | "
              f"Trend L/F: Sh {res['trend_sh']:+4.2f}, CAGR {res['trend_cagr']:+5.1f}%, MDD {res['trend_mdd']:4.1f}% (Exp {res['trend_expo']:4.1f}%) | "
              f"MDD cut: {res['base_mdd'] - res['trend_mdd']:+4.1f}%")

    df_sum = pd.DataFrame(results)
    print("-" * 105)
    mean_b_sh = df_sum["base_sh"].mean()
    mean_b_cg = df_sum["base_cagr"].mean()
    mean_b_md = df_sum["base_mdd"].mean()

    mean_t_sh = df_sum["trend_sh"].mean()
    mean_t_cg = df_sum["trend_cagr"].mean()
    mean_t_md = df_sum["trend_mdd"].mean()

    print(f"AVERAGE  | "
          f"Base L/F: Sh {mean_b_sh:+4.2f}, CAGR {mean_b_cg:+5.1f}%, MDD {mean_b_md:4.1f}% | "
          f"Trend L/F: Sh {mean_t_sh:+4.2f}, CAGR {mean_t_cg:+5.1f}%, MDD {mean_t_md:4.1f}% | "
          f"Avg MDD cut: {mean_b_md - mean_t_md:+4.1f}%")
    print("=" * 105)
    print(f"Run completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
