# Research script: Idea 13 - Path Signatures (Rough Path Theory & Iterated Integrals)
# Computes Chen's iterated path integrals (levels 1, 2, and 3) on (Price, Volatility) trajectories.
# Evaluates whether the geometric invariants (increments, Levy area, curvature)
# provide superior analog retrieval or directional regression vs always-long.

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.timesfm_backtest import ASSETS, load_closes

H = 21           # 21-bar forecast horizon
L = 28           # 28-bar lookback window
TEST_START = pd.Timestamp("2016-01-01")


def compute_path_signature_2d(p_win: np.ndarray, v_win: np.ndarray) -> np.ndarray:
    """
    Computes truncated signature up to level 3 for a 2D path (Price, Vol/Range).
    Input: p_win (L,), v_win (L,)
    Returns: 1D feature vector of signature components.
    """
    # Normalize paths to start at 0
    p = p_win - p_win[0]
    v = v_win - v_win[0]
    
    dp = np.diff(p)
    dv = np.diff(v)
    n = len(dp)
    
    # Level 1: Increments (2 terms)
    s1_p = p[-1]
    s1_v = v[-1]
    
    # Level 2: Double iterated integrals (4 terms)
    # \int_0^T X_t dY_t approximated for piecewise linear path
    p_mid = p[:-1] + 0.5 * dp
    v_mid = v[:-1] + 0.5 * dv
    
    s2_pp = 0.5 * (s1_p ** 2)
    s2_vv = 0.5 * (s1_v ** 2)
    s2_pv = np.sum(p_mid * dv)
    s2_vp = np.sum(v_mid * dp)
    
    # Anti-symmetric Levy Area (signed geometric area enclosed)
    levy_area = 0.5 * (s2_pv - s2_vp)
    
    # Level 3: Triple iterated integrals (key geometric terms: 8 terms)
    # Cumulative integrals
    int_p = np.cumsum(dp)
    int_v = np.cumsum(dv)
    
    s3_ppp = (s1_p ** 3) / 6.0
    s3_vvv = (s1_v ** 3) / 6.0
    s3_ppv = np.sum(0.5 * (p_mid ** 2) * dv)
    s3_vve = np.sum(0.5 * (v_mid ** 2) * dp)
    s3_pvp = np.sum(p_mid * v_mid * dp)
    s3_vpv = np.sum(p_mid * v_mid * dv)
    
    sig = np.array([
        s1_p, s1_v,
        s2_pp, s2_vv, s2_pv, s2_vp, levy_area,
        s3_ppp, s3_vvv, s3_ppv, s3_vve, s3_pvp, s3_vpv
    ], dtype=np.float32)
    
    return sig


def run_signature_for_asset(aid: str):
    s = load_closes(aid)
    dates = s.index
    p = s.values.astype(float)
    N = len(p)
    
    # Volatility proxy: 14-day rolling standard deviation of log returns
    ret1 = np.zeros(N)
    ret1[1:] = np.diff(np.log(p))
    vol = pd.Series(ret1).rolling(14, min_periods=1).std().values
    vol = np.nan_to_num(vol, nan=0.01)

    lp = np.log(p)
    lvol = np.log(np.maximum(vol, 1e-4))
    
    # Precompute signatures for all valid L-length windows
    sigs = []
    for i in range(N - L + 1):
        p_w = lp[i : i + L]
        v_w = lvol[i : i + L]
        # Standardize within window to make scale-free
        p_std = (p_w - np.mean(p_w)) / (np.std(p_w) + 1e-6)
        v_std = (v_w - np.mean(v_w)) / (np.std(v_w) + 1e-6)
        sigs.append(compute_path_signature_2d(p_std, v_std))
    sigs = np.array(sigs, dtype=np.float32)

    # Forward 21-bar returns
    fwd = np.full(N, np.nan)
    fwd[: N - H] = (p[H:] - p[:-H]) / p[:-H]

    test_mask = (dates >= TEST_START) & (np.arange(N) >= L + 252) & (np.arange(N) < N - H)
    test_indices = np.where(test_mask)[0]

    preds_sig_knn = []
    preds_sig_ridge = []
    actual_dir = []
    actual_ret = []
    trade_dates = []

    # Annual refit for Ridge to ensure fast & strictly causal learning
    current_year = None
    ridge_model = None

    for t in test_indices:
        q_idx = t - L + 1
        q_sig = sigs[q_idx]
        max_cand_end = t - H  # causal embargo: 21-bar outcome must be known before bar t
        max_cand_idx = max_cand_end - L + 1

        if max_cand_idx < 30:
            continue

        cand_sigs = sigs[: max_cand_idx + 1]
        cand_ends = np.arange(L - 1, max_cand_end + 1)
        cand_returns = fwd[cand_ends]

        # 1. Signature KNN: Euclidean distance in normalized signature space
        # Standardize candidates
        mean_sig = np.mean(cand_sigs, axis=0)
        std_sig = np.std(cand_sigs, axis=0) + 1e-6
        cand_sigs_norm = (cand_sigs - mean_sig) / std_sig
        q_sig_norm = (q_sig - mean_sig) / std_sig

        dists = np.linalg.norm(cand_sigs_norm - q_sig_norm, axis=1)
        k = 15
        top_k_idx = np.argpartition(dists, k)[:k]
        top_k_returns = cand_returns[top_k_idx]
        knn_pred = 1 if np.median(top_k_returns) >= 0 else -1
        preds_sig_knn.append(knn_pred)

        # 2. Causal Walk-Forward Ridge Regression on Signatures
        bar_date = dates[t]
        if bar_date.year != current_year:
            current_year = bar_date.year
            ridge_model = Ridge(alpha=10.0)
            ridge_model.fit(cand_sigs_norm, cand_returns)

        pred_fwd = ridge_model.predict(q_sig_norm.reshape(1, -1))[0]
        preds_sig_ridge.append(1 if pred_fwd >= 0 else -1)

        realized_ret = fwd[t]
        actual_ret.append(realized_ret)
        actual_dir.append(1 if realized_ret >= 0 else -1)
        trade_dates.append(bar_date)

    df_res = pd.DataFrame({
        "date": trade_dates,
        "sig_knn": preds_sig_knn,
        "sig_ridge": preds_sig_ridge,
        "actual": actual_dir,
        "actual_ret": actual_ret,
        "always_long": 1,
    })

    # Thin across all 21 offsets
    def get_thin_acc(col):
        accs = []
        for off in range(H):
            sub = df_res.iloc[off::H]
            if len(sub) > 0:
                accs.append((sub[col] == sub["actual"]).mean() * 100.0)
        return float(np.mean(accs)) if accs else 0.0

    acc_knn = get_thin_acc("sig_knn")
    acc_ridge = get_thin_acc("sig_ridge")
    acc_long = get_thin_acc("always_long")
    n_indep = len(df_res) / H

    return {
        "asset": aid,
        "n_indep": round(n_indep, 1),
        "acc_sig_knn": round(acc_knn, 2),
        "acc_sig_ridge": round(acc_ridge, 2),
        "acc_long": round(acc_long, 2),
        "diff_knn_vs_long": round(acc_knn - acc_long, 2),
        "diff_ridge_vs_long": round(acc_ridge - acc_long, 2),
    }


def main():
    print("=" * 85)
    print("IDEA 13: PATH SIGNATURES (ITERATED INTEGRALS / ROUGH PATHS) BENCHMARK")
    print("Testing truncated signature (increments, Levy area, curvature) on (Price, Vol)")
    print("2016-present walk-forward, 21-bar non-overlapping trade evaluation")
    print("=" * 85)

    t0 = time.time()
    results = []
    for aid in ASSETS:
        res = run_signature_for_asset(aid)
        results.append(res)
        print(f"Asset: {aid:8s} | Sig KNN: {res['acc_sig_knn']:5.1f}% ({res['diff_knn_vs_long']:+5.1f}) | "
              f"Sig Ridge: {res['acc_sig_ridge']:5.1f}% ({res['diff_ridge_vs_long']:+5.1f}) | "
              f"Always-Long: {res['acc_long']:5.1f}% | Trades: {res['n_indep']}")

    df_summary = pd.DataFrame(results)
    print("-" * 85)
    mean_knn = df_summary["acc_sig_knn"].mean()
    mean_ridge = df_summary["acc_sig_ridge"].mean()
    mean_long = df_summary["acc_long"].mean()

    print(f"AVERAGE  | Sig KNN: {mean_knn:5.1f}% ({mean_knn - mean_long:+5.1f}) | "
          f"Sig Ridge: {mean_ridge:5.1f}% ({mean_ridge - mean_long:+5.1f}) | "
          f"Always-Long: {mean_long:5.1f}%")
    print("=" * 85)
    print(f"Run completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
