# Research script: Idea 14 - 2D Computer Vision Representations (Gramian Angular Fields & Markov Transition Fields)
# Encodes 28-day price trajectories into 2D polar/angular matrices (GADF) and Markov state-transition kernels (MTF).
# Tests whether 2D structural similarity (SSIM / Frobenius distance) discovers more predictive analogs than 1D Euclidean distance.

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.timesfm_backtest import ASSETS, load_closes

H = 21           # 21-bar forecast horizon
L = 28           # 28-bar lookback window
Q_BINS = 4       # Quartile bins for MTF
TEST_START = pd.Timestamp("2016-01-01")


def compute_gadf(p_win: np.ndarray) -> np.ndarray:
    """
    Computes Gramian Angular Difference Field (GADF) of shape (L, L).
    GADF(i, j) = sin(phi_i - phi_j) = sqrt(1 - x_i^2) * x_j - x_i * sqrt(1 - x_j^2)
    """
    p_min, p_max = np.min(p_win), np.max(p_win)
    rng = p_max - p_min + 1e-9
    # Scale to [-1, 1]
    x_scaled = ((p_win - p_max) + (p_win - p_min)) / rng
    x_scaled = np.clip(x_scaled, -1.0, 1.0)
    
    sin_phi = np.sqrt(np.maximum(1.0 - x_scaled ** 2, 0.0))
    cos_phi = x_scaled
    
    # Outer product for sin(phi_i - phi_j) = sin_i * cos_j - cos_i * sin_j
    gadf = np.outer(sin_phi, cos_phi) - np.outer(cos_phi, sin_phi)
    return gadf.astype(np.float32)


def compute_mtf(p_win: np.ndarray, q_bins: int = Q_BINS) -> np.ndarray:
    """
    Computes Markov Transition Field (MTF) of shape (L, L).
    Assigns each bar to a quantile bin, builds empirical transition matrix W,
    then constructs M[i, j] = W[bin(i), bin(j)].
    """
    # Daily returns within window
    rets = np.diff(p_win)
    # Discretize into q_bins
    quantiles = np.quantile(rets, np.linspace(0, 1, q_bins + 1))
    quantiles[0] -= 1e-5
    quantiles[-1] += 1e-5
    
    bins = np.digitize(rets, quantiles) - 1
    bins = np.clip(bins, 0, q_bins - 1)
    
    # Transition counts
    W = np.zeros((q_bins, q_bins), dtype=np.float32)
    for t in range(len(bins) - 1):
        W[bins[t], bins[t + 1]] += 1.0
    # Normalize rows
    row_sums = W.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    W = W / row_sums
    
    # Pad bins to length L (repeat last bin for alignment)
    bins_full = np.pad(bins, (1, 0), mode='edge')
    
    # M[i, j] = W[bins_full[i], bins_full[j]]
    mtf = W[bins_full[:, None], bins_full[None, :]]
    return mtf.astype(np.float32)


def run_gadf_mtf_for_asset(aid: str):
    s = load_closes(aid)
    dates = s.index
    p = s.values.astype(float)
    N = len(p)
    lp = np.log(p)

    # Precompute GADF and MTF matrices for all windows
    # To keep distance computations blazing fast, extract upper triangular / downsampled feature vectors
    gadf_feats = []
    mtf_feats = []
    
    # Indices of upper triangle for symmetric / skew-symmetric matrices
    triu_idx = np.triu_indices(L, k=1)

    for i in range(N - L + 1):
        p_w = lp[i : i + L]
        g = compute_gadf(p_w)
        m = compute_mtf(p_w)
        gadf_feats.append(g[triu_idx])
        mtf_feats.append(m[triu_idx])

    gadf_feats = np.array(gadf_feats, dtype=np.float32)
    mtf_feats = np.array(mtf_feats, dtype=np.float32)
    
    # Combined 2D representation
    combined_feats = np.hstack([gadf_feats, mtf_feats])

    # Forward 21-bar returns
    fwd = np.full(N, np.nan)
    fwd[: N - H] = (p[H:] - p[:-H]) / p[:-H]

    test_mask = (dates >= TEST_START) & (np.arange(N) >= L + 252) & (np.arange(N) < N - H)
    test_indices = np.where(test_mask)[0]

    preds_gadf = []
    preds_mtf = []
    preds_comb = []
    actual_dir = []
    actual_ret = []
    trade_dates = []

    k = 15

    for t in test_indices:
        q_idx = t - L + 1
        max_cand_end = t - H  # causal embargo
        max_cand_idx = max_cand_end - L + 1

        if max_cand_idx < 30:
            continue

        cand_ends = np.arange(L - 1, max_cand_end + 1)
        cand_returns = fwd[cand_ends]

        # 1. GADF Nearest Neighbors
        q_g = gadf_feats[q_idx]
        cand_g = gadf_feats[: max_cand_idx + 1]
        dist_g = np.sum((cand_g - q_g) ** 2, axis=1)
        top_k_g = cand_returns[np.argpartition(dist_g, k)[:k]]
        preds_gadf.append(1 if np.median(top_k_g) >= 0 else -1)

        # 2. MTF Nearest Neighbors
        q_m = mtf_feats[q_idx]
        cand_m = mtf_feats[: max_cand_idx + 1]
        dist_m = np.sum((cand_m - q_m) ** 2, axis=1)
        top_k_m = cand_returns[np.argpartition(dist_m, k)[:k]]
        preds_mtf.append(1 if np.median(top_k_m) >= 0 else -1)

        # 3. Combined GADF + MTF 2D Vision Representation
        q_c = combined_feats[q_idx]
        cand_c = combined_feats[: max_cand_idx + 1]
        dist_c = np.sum((cand_c - q_c) ** 2, axis=1)
        top_k_c = cand_returns[np.argpartition(dist_c, k)[:k]]
        preds_comb.append(1 if np.median(top_k_c) >= 0 else -1)

        realized_ret = fwd[t]
        actual_ret.append(realized_ret)
        actual_dir.append(1 if realized_ret >= 0 else -1)
        trade_dates.append(dates[t])

    df_res = pd.DataFrame({
        "date": trade_dates,
        "gadf": preds_gadf,
        "mtf": preds_mtf,
        "comb": preds_comb,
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
        return float(np.mean(accs)) if accs else 0.0

    acc_gadf = get_thin_acc("gadf")
    acc_mtf = get_thin_acc("mtf")
    acc_comb = get_thin_acc("comb")
    acc_long = get_thin_acc("always_long")
    n_indep = len(df_res) / H

    return {
        "asset": aid,
        "n_indep": round(n_indep, 1),
        "acc_gadf": round(acc_gadf, 2),
        "acc_mtf": round(acc_mtf, 2),
        "acc_comb": round(acc_comb, 2),
        "acc_long": round(acc_long, 2),
        "diff_gadf_vs_long": round(acc_gadf - acc_long, 2),
        "diff_mtf_vs_long": round(acc_mtf - acc_long, 2),
        "diff_comb_vs_long": round(acc_comb - acc_long, 2),
    }


def main():
    print("=" * 85)
    print("IDEA 14: 2D COMPUTER VISION FIELDS (GADF & MTF) BENCHMARK")
    print("Testing Gramian Angular Fields (polar sin diffs) & Markov Transition Fields")
    print("2016-present walk-forward, 21-bar non-overlapping trade evaluation")
    print("=" * 85)

    t0 = time.time()
    results = []
    for aid in ASSETS:
        res = run_gadf_mtf_for_asset(aid)
        results.append(res)
        print(f"Asset: {aid:8s} | GADF: {res['acc_gadf']:5.1f}% ({res['diff_gadf_vs_long']:+5.1f}) | "
              f"MTF: {res['acc_mtf']:5.1f}% ({res['diff_mtf_vs_long']:+5.1f}) | "
              f"Comb: {res['acc_comb']:5.1f}% ({res['diff_comb_vs_long']:+5.1f}) | "
              f"Always-Long: {res['acc_long']:5.1f}% | Trades: {res['n_indep']}")

    df_summary = pd.DataFrame(results)
    print("-" * 85)
    mean_gadf = df_summary["acc_gadf"].mean()
    mean_mtf = df_summary["acc_mtf"].mean()
    mean_comb = df_summary["acc_comb"].mean()
    mean_long = df_summary["acc_long"].mean()

    print(f"AVERAGE  | GADF: {mean_gadf:5.1f}% ({mean_gadf - mean_long:+5.1f}) | "
          f"MTF: {mean_mtf:5.1f}% ({mean_mtf - mean_long:+5.1f}) | "
          f"Comb: {mean_comb:5.1f}% ({mean_comb - mean_long:+5.1f}) | "
          f"Always-Long: {mean_long:5.1f}%")
    print("=" * 85)
    print(f"Run completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
