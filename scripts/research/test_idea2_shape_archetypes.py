# Research script: Idea 2 - Pre-Made Shape Archetypes (K-Means Centroid Discretization)
# Fits K-means shape archetypes on historical causal price windows (L=28),
# assigns each market state to its closest shape bin, and evaluates 21-bar directional edge.

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.timesfm_backtest import ASSETS, load_closes

H = 21           # 21-bar forecast horizon
L = 28           # 28-bar lookback window
N_CLUSTERS = 8   # 8 canonical shape archetypes (can test 8 and 12)
TEST_START = pd.Timestamp("2016-01-01")


def get_normalized_windows(p: np.ndarray, L: int):
    """
    Computes scale-free standardized price shape paths:
    De-trended or z-scored cumulative returns over window L.
    Shape: (N - L + 1, L)
    """
    lp = np.log(p)
    W = np.lib.stride_tricks.sliding_window_view(lp, L)  # (N - L + 1, L)
    # Z-score each window so amplitude is normalized and mean is 0
    W_mean = W.mean(axis=1, keepdims=True)
    W_std = W.std(axis=1, keepdims=True) + 1e-9
    W_norm = (W - W_mean) / W_std
    return W_norm.astype(np.float32)


def run_shape_archetype_for_asset(aid: str, n_clusters: int = N_CLUSTERS):
    s = load_closes(aid)
    dates = s.index
    p = s.values.astype(float)
    N = len(p)

    W_norm = get_normalized_windows(p, L)

    # Forward 21-bar returns
    fwd = np.full(N, np.nan)
    fwd[: N - H] = (p[H:] - p[:-H]) / p[:-H]

    test_mask = (dates >= TEST_START) & (np.arange(N) >= L + 252) & (np.arange(N) < N - H)
    test_indices = np.where(test_mask)[0]

    preds_shape_mean = []
    preds_shape_vote = []
    actual_dir = []
    actual_ret = []
    trade_dates = []

    # To be strictly causal and efficient, we refit K-Means yearly, or fit expanding clusters
    # Let's refit yearly at start of each calendar year to avoid any lookahead
    current_year = None
    kmeans = None
    cluster_centers = None

    for t in test_indices:
        t_year = dates[t].year
        max_cand_end = t - H  # strictly causal embargo: outcome was known before bar t

        # Re-fit clusters whenever entering a new year or at start
        if t_year != current_year or kmeans is None:
            current_year = t_year
            # Training library: all windows ending at or before max_cand_end
            train_ends = np.arange(L - 1, max_cand_end + 1)
            train_W = W_norm[: max_cand_end - L + 2]
            
            # Fit KMeans on historical shapes
            kmeans = KMeans(n_clusters=n_clusters, n_init=5, random_state=42)
            kmeans.fit(train_W)
            cluster_centers = kmeans.cluster_centers_

        # Map candidate history into clusters and compute empirical cluster return
        train_W = W_norm[: max_cand_end - L + 2]
        cand_ends = np.arange(L - 1, max_cand_end + 1)
        cand_returns = fwd[cand_ends]

        # Fast cluster assignment for candidates: distance to cluster_centers
        # (N_cand, L) vs (K, L)
        dists = np.sum((train_W[:, None, :] - cluster_centers[None, :, :]) ** 2, axis=2)
        cand_labels = np.argmin(dists, axis=1)

        # Query window at bar t
        q_window = W_norm[t - L + 1]
        q_dists = np.sum((cluster_centers - q_window[None, :]) ** 2, axis=1)
        q_label = np.argmin(q_dists)

        # Look at historical outcomes of this exact shape cluster
        in_cluster = (cand_labels == q_label)
        cluster_outcomes = cand_returns[in_cluster]

        if len(cluster_outcomes) >= 5:
            med_ret = np.median(cluster_outcomes)
            up_share = (cluster_outcomes > 0).mean()
        else:
            med_ret = np.median(cand_returns)
            up_share = (cand_returns > 0).mean()

        preds_shape_mean.append(1 if med_ret >= 0 else -1)
        preds_shape_vote.append(1 if up_share >= 0.50 else -1)

        realized_ret = fwd[t]
        actual_ret.append(realized_ret)
        actual_dir.append(1 if realized_ret >= 0 else -1)
        trade_dates.append(dates[t])

    df_res = pd.DataFrame({
        "date": trade_dates,
        "shape_mean": preds_shape_mean,
        "shape_vote": preds_shape_vote,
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

    acc_shape_mean = get_thin_acc("shape_mean")
    acc_shape_vote = get_thin_acc("shape_vote")
    acc_long = get_thin_acc("always_long")

    n_indep = len(df_res) / H

    return {
        "asset": aid,
        "n_indep": round(n_indep, 1),
        "acc_shape_mean": round(acc_shape_mean, 2),
        "acc_shape_vote": round(acc_shape_vote, 2),
        "acc_long": round(acc_long, 2),
        "diff_vs_long": round(acc_shape_mean - acc_long, 2),
    }


def main():
    print("=" * 80)
    print("IDEA 2: PRE-MADE SHAPE ARCHETYPES (K-MEANS CENTROIDS) BENCHMARK")
    print(f"Testing K={N_CLUSTERS} shape archetypes, 2016-present walk-forward causal")
    print("Non-overlapping 21-bar trade evaluation (averaged over all 21 offsets)")
    print("=" * 80)

    t0 = time.time()
    results = []
    for aid in ASSETS:
        res = run_shape_archetype_for_asset(aid)
        results.append(res)
        print(f"Asset: {aid:8s} | Shape Mean: {res['acc_shape_mean']:5.1f}% | "
              f"Shape Vote: {res['acc_shape_vote']:5.1f}% | Always-Long: {res['acc_long']:5.1f}% "
              f"({res['diff_vs_long']:+5.1f}) | Trades: {res['n_indep']}")

    df_summary = pd.DataFrame(results)
    print("-" * 80)
    mean_s_mean = df_summary["acc_shape_mean"].mean()
    mean_s_vote = df_summary["acc_shape_vote"].mean()
    mean_long = df_summary["acc_long"].mean()

    print(f"AVERAGE  | Shape Mean: {mean_s_mean:5.1f}% | Shape Vote: {mean_s_vote:5.1f}% | "
          f"Always-Long: {mean_long:5.1f}% ({mean_s_mean - mean_long:+5.1f})")
    print("=" * 80)
    print(f"Run completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
