# Research script: Idea 4 - Dynamic Time Warping (DTW) Elastic Warping KNN
# Evaluates whether allowing non-linear time warping (Sakoe-Chiba band r=3)
# produces better analogs and beats rigid Spearman/Euclidean distance walk-forward.

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.timesfm_backtest import ASSETS, load_closes

H = 21           # 21-bar forecast horizon
L = 28           # 28-bar lookback window
K = 10           # top 10 analogs
SEP = 14         # 14-bar separation
R_BAND = 3       # Sakoe-Chiba window constraint (+/- 3 bars)
TEST_START = pd.Timestamp("2016-01-01")


@njit(fastmath=True)
def dtw_distance_banded(s1: np.ndarray, s2: np.ndarray, r: int) -> float:
    """Computes DTW distance with Sakoe-Chiba band r."""
    n = len(s1)
    m = len(s2)
    # DP table
    dp = np.full((n + 1, m + 1), np.inf, dtype=np.float32)
    dp[0, 0] = 0.0

    for i in range(1, n + 1):
        j_start = max(1, i - r)
        j_end = min(m, i + r)
        for j in range(j_start, j_end + 1):
            cost = (s1[i - 1] - s2[j - 1]) ** 2
            prev = min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
            dp[i, j] = cost + prev

    return dp[n, m]


@njit(fastmath=True)
def batch_dtw_distances(query: np.ndarray, candidates: np.ndarray, r: int) -> np.ndarray:
    """Computes DTW distance from query to each candidate window."""
    n_cand = candidates.shape[0]
    dists = np.empty(n_cand, dtype=np.float32)
    for i in range(n_cand):
        dists[i] = dtw_distance_banded(query, candidates[i], r)
    return dists


def get_zscored_windows(p: np.ndarray, L: int):
    lp = np.log(p)
    W = np.lib.stride_tricks.sliding_window_view(lp, L)  # (N - L + 1, L)
    W_mean = W.mean(axis=1, keepdims=True)
    W_std = W.std(axis=1, keepdims=True) + 1e-9
    W_norm = (W - W_mean) / W_std
    return W_norm.astype(np.float32)


def run_dtw_for_asset(aid: str):
    s = load_closes(aid)
    dates = s.index
    p = s.values.astype(float)
    N = len(p)

    W_norm = get_zscored_windows(p, L)

    # Forward 21-bar returns
    fwd = np.full(N, np.nan)
    fwd[: N - H] = (p[H:] - p[:-H]) / p[:-H]

    test_mask = (dates >= TEST_START) & (np.arange(N) >= L + 252) & (np.arange(N) < N - H)
    test_indices = np.where(test_mask)[0]

    preds_dtw = []
    actual_dir = []
    actual_ret = []
    trade_dates = []

    for t in test_indices:
        q_window = W_norm[t - L + 1]
        max_cand_end = t - H  # causal embargo: 21-bar outcome must be known before bar t

        cand_W = W_norm[: max_cand_end - L + 2]
        cand_ends = np.arange(L - 1, max_cand_end + 1)
        cand_returns = fwd[cand_ends]

        # Compute DTW distance to all candidates
        dists = batch_dtw_distances(q_window, cand_W, R_BAND)

        # Select top K with minimum 14-bar separation
        order = np.argsort(dists)
        chosen = []
        for o in order:
            end_idx = cand_ends[o]
            if all(abs(end_idx - ex) >= SEP for ex in chosen):
                chosen.append(end_idx)
                if len(chosen) == K:
                    break

        med_ret = np.median(fwd[chosen])
        preds_dtw.append(1 if med_ret >= 0 else -1)

        realized_ret = fwd[t]
        actual_ret.append(realized_ret)
        actual_dir.append(1 if realized_ret >= 0 else -1)
        trade_dates.append(dates[t])

    df_res = pd.DataFrame({
        "date": trade_dates,
        "dtw": preds_dtw,
        "actual": actual_dir,
        "actual_ret": actual_ret,
        "always_long": 1,
    })

    def get_thin_acc(col):
        accs = []
        for off in range(H):
            sub = df_res.iloc[off::H]
            if len(sub) > 0:
                accs.append((sub[col] == sub["actual"]).mean() * 100.0)
        return float(np.mean(accs))

    acc_dtw = get_thin_acc("dtw")
    acc_long = get_thin_acc("always_long")
    n_indep = len(df_res) / H

    return {
        "asset": aid,
        "n_indep": round(n_indep, 1),
        "acc_dtw": round(acc_dtw, 2),
        "acc_long": round(acc_long, 2),
        "diff_vs_long": round(acc_dtw - acc_long, 2),
    }


def main():
    print("=" * 80)
    print("IDEA 4: DYNAMIC TIME WARPING (DTW) ELASTIC WARPING KNN BENCHMARK")
    print(f"Testing Sakoe-Chiba band r={R_BAND}, 2016-present walk-forward causal")
    print("Non-overlapping 21-bar trade evaluation (averaged over all 21 offsets)")
    print("=" * 80)

    t0 = time.time()
    results = []
    for aid in ASSETS:
        res = run_dtw_for_asset(aid)
        results.append(res)
        print(f"Asset: {aid:8s} | DTW Acc: {res['acc_dtw']:5.1f}% | "
              f"Always-Long: {res['acc_long']:5.1f}% ({res['diff_vs_long']:+5.1f}) | Trades: {res['n_indep']}")

    df_summary = pd.DataFrame(results)
    print("-" * 80)
    mean_dtw = df_summary["acc_dtw"].mean()
    mean_long = df_summary["acc_long"].mean()

    print(f"AVERAGE  | DTW Acc: {mean_dtw:5.1f}% | "
          f"Always-Long: {mean_long:5.1f}% ({mean_dtw - mean_long:+5.1f})")
    print("=" * 80)
    print(f"Run completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
