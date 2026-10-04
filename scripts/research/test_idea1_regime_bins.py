# Research script: Idea 1 - Volatility-Regime Conditioned KNN (Regime Bins)
# Compares unbinned baseline KNN vs hard regime binning vs soft volatility-penalized KNN
# across all 9 assets on non-overlapping causal 21-bar trades.

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.timesfm_backtest import ASSETS, load_closes
from core.regime_labels import matlab_volatility, regime_labels_from_vol

H = 21           # 21-bar forecast horizon
L = 28           # 28-bar lookback window (production default)
K = 10           # top 10 analogs (production default)
SEP = 14         # 14-bar minimum separation (production default)
TEST_START = pd.Timestamp("2016-01-01")


def compute_continuous_vol_rank(vol: np.ndarray, win: int = 756, min_hist: int = 63) -> np.ndarray:
    """Rolling causal percentile of volatility in [0, 1]."""
    n = len(vol)
    rank = np.full(n, 0.5, dtype=np.float32)
    for t in range(min_hist - 1, n):
        w = vol[max(0, t - win + 1): t + 1]
        r = (np.count_nonzero(w < vol[t]) + 0.5 * np.count_nonzero(w == vol[t])) / len(w)
        rank[t] = r
    return rank


def run_experiment_for_asset(aid: str):
    s = load_closes(aid)
    dates = s.index
    p = s.values.astype(float)
    N = len(p)

    # Volatility and regimes
    vol = matlab_volatility(p)
    reg = regime_labels_from_vol(vol)
    vol_rank = compute_continuous_vol_rank(vol)

    # Normalized rank representations of sliding price windows
    lp = np.log(p)
    W = np.lib.stride_tricks.sliding_window_view(lp, L)  # shape: (N - L + 1, L)
    R = rankdata(W, axis=1).astype(np.float32)
    R -= R.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(R, axis=1, keepdims=True) + 1e-9
    R /= norm

    # Forward 21-bar returns
    fwd = np.full(N, np.nan)
    fwd[: N - H] = (p[H:] - p[:-H]) / p[:-H]

    # Test indices: bars >= TEST_START where full lookback and forward return exist
    test_mask = (dates >= TEST_START) & (np.arange(N) >= L + 63) & (np.arange(N) < N - H)
    test_indices = np.where(test_mask)[0]

    preds_base = []
    preds_hard = []
    preds_soft = []
    actual_dir = []
    actual_ret = []
    trade_dates = []

    for t in test_indices:
        q_norm = R[t - L + 1]
        q_reg = reg[t]
        q_rank = vol_rank[t]

        max_cand_end = t - H   # causal embargo: candidate 21-bar outcome must be known before bar t
        if max_cand_end < L - 1:
            continue

        cand_ends = np.arange(L - 1, max_cand_end + 1)
        cand_R = R[: max_cand_end - L + 2]
        base_sims = cand_R @ q_norm

        cand_regs = reg[cand_ends]
        cand_ranks = vol_rank[cand_ends]

        # 1. Base selection
        chosen_base = []
        for o in np.argsort(-base_sims):
            end_idx = cand_ends[o]
            if all(abs(end_idx - ex) >= SEP for ex in chosen_base):
                chosen_base.append(end_idx)
                if len(chosen_base) == K:
                    break

        # 2. Hard regime binning (candidate must be in exact same regime)
        hard_sims = np.where(cand_regs == q_reg, base_sims, -999.0)
        chosen_hard = []
        for o in np.argsort(-hard_sims):
            if hard_sims[o] <= -900.0:
                break
            end_idx = cand_ends[o]
            if all(abs(end_idx - ex) >= SEP for ex in chosen_hard):
                chosen_hard.append(end_idx)
                if len(chosen_hard) == K:
                    break
        # Fallback to base if fewer than 3 same-regime analogs
        if len(chosen_hard) < 3:
            chosen_hard = chosen_base

        # 3. Soft volatility penalty: sim - 0.3 * |vol_rank_diff|
        soft_sims = base_sims - 0.3 * np.abs(cand_ranks - q_rank)
        chosen_soft = []
        for o in np.argsort(-soft_sims):
            end_idx = cand_ends[o]
            if all(abs(end_idx - ex) >= SEP for ex in chosen_soft):
                chosen_soft.append(end_idx)
                if len(chosen_soft) == K:
                    break

        # Outcomes of chosen analogs
        med_base = float(np.median(fwd[chosen_base]))
        med_hard = float(np.median(fwd[chosen_hard]))
        med_soft = float(np.median(fwd[chosen_soft]))

        preds_base.append(1 if med_base >= 0 else -1)
        preds_hard.append(1 if med_hard >= 0 else -1)
        preds_soft.append(1 if med_soft >= 0 else -1)

        realized_ret = fwd[t]
        actual_ret.append(realized_ret)
        actual_dir.append(1 if realized_ret >= 0 else -1)
        trade_dates.append(dates[t])

    df_res = pd.DataFrame({
        "date": trade_dates,
        "base": preds_base,
        "hard": preds_hard,
        "soft": preds_soft,
        "actual": actual_dir,
        "actual_ret": actual_ret,
        "always_long": 1,
    })

    # Compute non-overlapping accuracy across all 21 offsets
    def get_thin_acc(col):
        accs = []
        for off in range(H):
            sub = df_res.iloc[off::H]
            if len(sub) > 0:
                accs.append((sub[col] == sub["actual"]).mean() * 100.0)
        return float(np.mean(accs))

    acc_base = get_thin_acc("base")
    acc_hard = get_thin_acc("hard")
    acc_soft = get_thin_acc("soft")
    acc_long = get_thin_acc("always_long")

    n_indep = len(df_res) / H

    return {
        "asset": aid,
        "n_bars": len(df_res),
        "n_indep": round(n_indep, 1),
        "acc_base": round(acc_base, 2),
        "acc_hard": round(acc_hard, 2),
        "acc_soft": round(acc_soft, 2),
        "acc_long": round(acc_long, 2),
        "diff_hard_vs_base": round(acc_hard - acc_base, 2),
        "diff_hard_vs_long": round(acc_hard - acc_long, 2),
        "diff_soft_vs_base": round(acc_soft - acc_base, 2),
        "diff_soft_vs_long": round(acc_soft - acc_long, 2),
    }


def main():
    print("=" * 80)
    print("IDEA 1: VOLATILITY-REGIME CONDITIONED KNN BENCHMARK")
    print("Testing 2016-present walk-forward causal out-of-sample accuracy")
    print("Non-overlapping 21-bar trade evaluation (averaged over all 21 offsets)")
    print("=" * 80)

    t0 = time.time()
    results = []
    for aid in ASSETS:
        res = run_experiment_for_asset(aid)
        results.append(res)
        print(f"Asset: {aid:8s} | Base: {res['acc_base']:5.1f}% | Hard Bins: {res['acc_hard']:5.1f}% ({res['diff_hard_vs_base']:+5.1f}) | "
              f"Soft Vol: {res['acc_soft']:5.1f}% ({res['diff_soft_vs_base']:+5.1f}) | Always-Long: {res['acc_long']:5.1f}% | Trades: {res['n_indep']}")

    df_summary = pd.DataFrame(results)
    print("-" * 80)
    mean_base = df_summary["acc_base"].mean()
    mean_hard = df_summary["acc_hard"].mean()
    mean_soft = df_summary["acc_soft"].mean()
    mean_long = df_summary["acc_long"].mean()

    print(f"AVERAGE  | Base: {mean_base:5.1f}% | Hard Bins: {mean_hard:5.1f}% ({mean_hard - mean_base:+5.1f}) | "
          f"Soft Vol: {mean_soft:5.1f}% ({mean_soft - mean_base:+5.1f}) | Always-Long: {mean_long:5.1f}% ({mean_hard - mean_long:+5.1f})")
    print("=" * 80)
    print(f"Run completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
