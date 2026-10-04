# Research script: Idea 16 - Phase-Space Attractor Reconstruction & Recurrence Quantification (Takens' Theorem)
# Reconstructs multi-dimensional dynamical attractor via delay coordinates: y_t = [r_t, r_{t-tau}, ..., r_{t-(m-1)tau}].
# Computes Recurrence Quantification Analysis (RQA): Determinism (DET), Laminarity (LAM), and Recurrence Rate (RR).
# Tests:
# 1. Direct Phase-Space KNN (matching multi-dimensional attractor orbits).
# 2. RQA Determinism Gating: Trading only when the phase trajectory enters a deterministic (high-DET) laminar pocket.

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.timesfm_backtest import ASSETS, load_closes

H = 21           # 21-bar forecast horizon
M_DIM = 4        # Embedding dimension (Takens)
TAU = 2          # Delay lag
W_RQA = 28       # Sliding window for RQA computation
TEST_START = pd.Timestamp("2016-01-01")


def compute_delay_embeddings(rets: np.ndarray, m: int = M_DIM, tau: int = TAU) -> np.ndarray:
    """
    Constructs delay vectors y_t = [r_t, r_{t-tau}, ..., r_{t-(m-1)*tau}].
    Shape: (N, m)
    """
    N = len(rets)
    max_lag = (m - 1) * tau
    Y = np.zeros((N, m), dtype=np.float32)
    for i in range(m):
        lag = i * tau
        Y[lag:, i] = rets[: N - lag]
    return Y


def compute_rqa_metrics(Y_win: np.ndarray) -> np.ndarray:
    """
    Computes RQA Determinism (DET), Laminarity (LAM), and Recurrence Rate (RR) over Y_win (L, m).
    """
    L = len(Y_win)
    # Pairwise Euclidean distances
    dists = np.linalg.norm(Y_win[:, None, :] - Y_win[None, :, :], axis=-1)
    
    # Threshold epsilon: 0.5 * std of distances
    eps = 0.5 * np.std(dists) + 1e-6
    R = (dists < eps).astype(int)
    
    # Recurrence Rate (excluding line of identity)
    np.fill_diagonal(R, 0)
    rr = R.sum() / float(L * (L - 1) + 1e-6)
    
    # Diagonal line structures (Determinism DET)
    diag_pts = 0
    total_pts = R.sum() + 1e-6
    for k in range(-L + 2, L - 1):
        if k == 0:
            continue
        diag = np.diagonal(R, offset=k)
        # Find runs of 1s of length >= 2
        run = 0
        for val in diag:
            if val == 1:
                run += 1
            else:
                if run >= 2:
                    diag_pts += run
                run = 0
        if run >= 2:
            diag_pts += run

    det = diag_pts / total_pts

    # Vertical line structures (Laminarity LAM)
    vert_pts = 0
    for col in range(L):
        run = 0
        for val in R[:, col]:
            if val == 1:
                run += 1
            else:
                if run >= 2:
                    vert_pts += run
                run = 0
        if run >= 2:
            vert_pts += run

    lam = vert_pts / total_pts

    return np.array([det, lam, rr], dtype=np.float32)


def run_phase_space_for_asset(aid: str):
    s = load_closes(aid)
    dates = s.index
    p = s.values.astype(float)
    N = len(p)

    rets = np.zeros(N)
    rets[1:] = np.diff(np.log(p))

    # Phase-space delay vectors
    Y = compute_delay_embeddings(rets, M_DIM, TAU)

    # Precompute RQA features causally
    rqa_feats = []
    for i in range(N):
        if i < W_RQA + (M_DIM - 1) * TAU:
            rqa_feats.append(np.zeros(3, dtype=np.float32))
        else:
            rqa_feats.append(compute_rqa_metrics(Y[i - W_RQA + 1 : i + 1]))
    rqa_feats = np.array(rqa_feats, dtype=np.float32)

    # Forward 21-bar returns
    fwd = np.full(N, np.nan)
    fwd[: N - H] = (p[H:] - p[:-H]) / p[:-H]

    test_mask = (dates >= TEST_START) & (np.arange(N) >= W_RQA + 252) & (np.arange(N) < N - H)
    test_indices = np.where(test_mask)[0]

    preds_ps_knn = []
    preds_rqa_gated = []
    gated_active = []
    actual_dir = []
    actual_ret = []
    trade_dates = []

    k = 15

    for t in test_indices:
        max_cand_end = t - H  # causal embargo
        if max_cand_end < 100:
            continue

        cand_indices = np.arange(W_RQA + 20, max_cand_end + 1)
        cand_Y = Y[cand_indices]
        cand_returns = fwd[cand_indices]

        # 1. Phase-Space Trajectory Nearest Neighbors
        q_Y = Y[t]
        dists = np.sum((cand_Y - q_Y) ** 2, axis=1)
        top_k = cand_returns[np.argpartition(dists, k)[:k]]
        pred_ps = 1 if np.median(top_k) >= 0 else -1
        preds_ps_knn.append(pred_ps)

        # 2. RQA Determinism Gating:
        # Check trailing DET (determinism of the attractor)
        # If DET is in top 40% (high deterministic pocket), take the directional momentum trade
        # Otherwise stay flat (0)
        curr_det = rqa_feats[t, 0]
        past_dets = rqa_feats[cand_indices, 0]
        det_threshold = np.quantile(past_dets, 0.60)
        
        is_deterministic = curr_det >= det_threshold
        if is_deterministic:
            pred_gated = pred_ps
            is_act = True
        else:
            pred_gated = 0
            is_act = False

        preds_rqa_gated.append(pred_gated)
        gated_active.append(is_act)

        realized_ret = fwd[t]
        actual_ret.append(realized_ret)
        actual_dir.append(1 if realized_ret >= 0 else -1)
        trade_dates.append(dates[t])

    df_res = pd.DataFrame({
        "date": trade_dates,
        "ps_knn": preds_ps_knn,
        "rqa_gated": preds_rqa_gated,
        "gated_active": gated_active,
        "actual": actual_dir,
        "actual_ret": actual_ret,
        "always_long": 1,
    })

    def get_thin_acc(col, active_only=False):
        accs = []
        for off in range(H):
            sub = df_res.iloc[off::H]
            if active_only:
                sub = sub[sub["gated_active"]]
            if len(sub) > 0:
                accs.append((sub[col] == sub["actual"]).mean() * 100.0)
        return float(np.mean(accs)) if accs else 0.0

    acc_ps = get_thin_acc("ps_knn")
    acc_gated = get_thin_acc("rqa_gated", active_only=True)
    acc_long = get_thin_acc("always_long")
    share_active = df_res["gated_active"].mean() * 100.0
    n_indep = len(df_res) / H

    return {
        "asset": aid,
        "n_indep": round(n_indep, 1),
        "acc_ps_knn": round(acc_ps, 2),
        "acc_rqa_gated": round(acc_gated, 2),
        "share_active": round(share_active, 1),
        "acc_long": round(acc_long, 2),
        "diff_ps_vs_long": round(acc_ps - acc_long, 2),
        "diff_gated_vs_long": round(acc_gated - acc_long, 2),
    }


def main():
    print("=" * 85)
    print("IDEA 16: PHASE-SPACE ATTRACTOR (TAKENS' EMBEDDING & RQA) BENCHMARK")
    print("Testing Delay Coordinates (m=4, tau=2) & Recurrence Quantification Gating (DET)")
    print("2016-present walk-forward, 21-bar non-overlapping trade evaluation")
    print("=" * 85)

    t0 = time.time()
    results = []
    for aid in ASSETS:
        res = run_phase_space_for_asset(aid)
        results.append(res)
        print(f"Asset: {aid:8s} | PS KNN: {res['acc_ps_knn']:5.1f}% ({res['diff_ps_vs_long']:+5.1f}) | "
              f"RQA Gated: {res['acc_rqa_gated']:5.1f}% (active {res['share_active']:4.1f}%) | "
              f"Always-Long: {res['acc_long']:5.1f}% | Trades: {res['n_indep']}")

    df_summary = pd.DataFrame(results)
    print("-" * 85)
    mean_ps = df_summary["acc_ps_knn"].mean()
    mean_gated = df_summary[df_summary["acc_rqa_gated"] > 0]["acc_rqa_gated"].mean()
    mean_long = df_summary["acc_long"].mean()

    print(f"AVERAGE  | PS KNN: {mean_ps:5.1f}% ({mean_ps - mean_long:+5.1f}) | "
          f"RQA Gated: {mean_gated:5.1f}% | "
          f"Always-Long: {mean_long:5.1f}%")
    print("=" * 85)
    print(f"Run completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
