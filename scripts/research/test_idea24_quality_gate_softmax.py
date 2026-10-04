# Research script: Idea 24 - Quality-Floor Gate (rho >= 0.65) & Softmax Kernel Weighting
# 1. Softmax Kernel Weighting: w_k = exp(beta * rho_k) / sum(exp(beta * rho_j)) with beta = 4.0
# 2. Quality-Floor Gate: Only trade if mean similarity of top-5 analogs >= 0.65 (abstain on novel market states).
# Evaluated walk-forward 2016-present across all 9 assets on non-overlapping 21-bar trades.

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.timesfm_backtest import ASSETS, parse_dates, MATLAB_DATA_DIR

H = 21           # 21-bar forecast horizon
L = 28           # 28-bar lookback window
K = 15           # top 15 analogs
SEP = 14         # 14-bar separation
BETA = 4.0       # Softmax temperature
RHO_FLOOR = 0.65 # Quality floor threshold
TEST_START = pd.Timestamp("2016-01-01")


def load_ohlc(aid: str):
    path = Path(MATLAB_DATA_DIR) / f"{aid}_1d.csv"
    if aid in ("BTC", "BTCUSDT") and (Path(MATLAB_DATA_DIR) / "BTCUSDT_1d.csv").exists():
        path = Path(MATLAB_DATA_DIR) / "BTCUSDT_1d.csv"
    df = pd.read_csv(path)
    df.index = parse_dates(df.iloc[:, 0])
    df = df[~df.index.isna()].sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df


def run_quality_gate_for_asset(aid: str):
    df = load_ohlc(aid)
    dates = df.index
    p = df["Close"].values.astype(float)
    N = len(p)

    lp = np.log(p)
    W = np.lib.stride_tricks.sliding_window_view(lp, L)
    R = rankdata(W, axis=1).astype(np.float32)
    R -= R.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(R, axis=1, keepdims=True) + 1e-9
    R /= norm

    fwd = np.full(N, np.nan)
    fwd[: N - H] = (p[H:] - p[:-H]) / p[:-H]

    test_mask = (dates >= TEST_START) & (np.arange(N) >= L + 252) & (np.arange(N) < N - H)
    test_indices = np.where(test_mask)[0]

    preds_base = []
    preds_softmax = []
    preds_gated = []
    gated_active = []
    actual_dir = []
    actual_ret = []
    trade_dates = []

    for t in test_indices:
        q_norm = R[t - L + 1]
        max_cand_end = t - H

        cand_R = R[: max_cand_end - L + 2]
        cand_ends = np.arange(L - 1, max_cand_end + 1)
        sims = cand_R @ q_norm

        order = np.argsort(-sims)
        chosen = []
        chosen_sims = []
        for o in order:
            end_idx = cand_ends[o]
            if all(abs(end_idx - ex) >= SEP for ex in chosen):
                chosen.append(end_idx)
                chosen_sims.append(float(sims[o]))
                if len(chosen) == K:
                    break

        cand_fwds = fwd[chosen]
        sims_arr = np.array(chosen_sims)

        # 1. Base Median KNN
        pred_base = 1 if np.median(cand_fwds) >= 0 else -1
        preds_base.append(pred_base)

        # 2. Softmax Kernel Weighted KNN
        # weights = exp(beta * rho) / sum
        exp_weights = np.exp(BETA * (sims_arr - np.max(sims_arr)))
        weights = exp_weights / np.sum(exp_weights)
        weighted_fwd = np.sum(weights * cand_fwds)
        pred_softmax = 1 if weighted_fwd >= 0 else -1
        preds_softmax.append(pred_softmax)

        # 3. Quality-Floor Gated Softmax
        # Only take trade if top-5 mean similarity >= RHO_FLOOR
        mean_top5_sim = np.mean(sims_arr[:5])
        is_active = mean_top5_sim >= RHO_FLOOR
        if is_active:
            pred_gated = pred_softmax
        else:
            pred_gated = 0

        preds_gated.append(pred_gated)
        gated_active.append(is_active)

        realized_ret = fwd[t]
        actual_ret.append(realized_ret)
        actual_dir.append(1 if realized_ret >= 0 else -1)
        trade_dates.append(dates[t])

    df_res = pd.DataFrame({
        "date": trade_dates,
        "base": preds_base,
        "softmax": preds_softmax,
        "gated": preds_gated,
        "active": gated_active,
        "actual": actual_dir,
        "actual_ret": actual_ret,
        "always_long": 1,
    })

    def get_thin_acc(col, active_only=False):
        accs = []
        for off in range(H):
            sub = df_res.iloc[off::H]
            if active_only:
                sub = sub[sub["active"]]
            if len(sub) > 0:
                accs.append((sub[col] == sub["actual"]).mean() * 100.0)
        return float(np.mean(accs)) if accs else 0.0

    acc_base = get_thin_acc("base")
    acc_soft = get_thin_acc("softmax")
    acc_gated = get_thin_acc("gated", active_only=True)
    acc_long = get_thin_acc("always_long")
    share_active = df_res["active"].mean() * 100.0
    n_indep = len(df_res) / H

    return {
        "asset": aid,
        "n_indep": round(n_indep, 1),
        "acc_base": round(acc_base, 2),
        "acc_soft": round(acc_soft, 2),
        "acc_gated": round(acc_gated, 2),
        "share_active": round(share_active, 1),
        "acc_long": round(acc_long, 2),
        "diff_soft_vs_base": round(acc_soft - acc_base, 2),
        "diff_gated_vs_long": round(acc_gated - acc_long, 2),
    }


def main():
    print("=" * 95)
    print("IDEA 24: QUALITY-FLOOR GATE (rho >= 0.65) & SOFTMAX KERNEL WEIGHTING BENCHMARK")
    print("Softmax weighting beta=4.0; Gating when top-5 mean similarity >= 0.65")
    print("Walk-forward 2016-present across all 9 assets, 21-bar non-overlapping trade evaluation")
    print("=" * 95)

    t0 = time.time()
    results = []
    for aid in ASSETS:
        res = run_quality_gate_for_asset(aid)
        results.append(res)
        print(f"Asset: {aid:8s} | "
              f"Base: {res['acc_base']:5.1f}% | "
              f"Softmax: {res['acc_soft']:5.1f}% ({res['diff_soft_vs_base']:+4.1f}) | "
              f"Gated: {res['acc_gated']:5.1f}% ({res['diff_gated_vs_long']:+4.1f}) [Active {res['share_active']:4.1f}%] | "
              f"Always-Long: {res['acc_long']:5.1f}%")

    df_summary = pd.DataFrame(results)
    print("-" * 95)
    mean_base = df_summary["acc_base"].mean()
    mean_soft = df_summary["acc_soft"].mean()
    mean_gated = df_summary[df_summary["acc_gated"] > 0]["acc_gated"].mean()
    mean_long = df_summary["acc_long"].mean()

    print(f"AVERAGE  | "
          f"Base: {mean_base:5.1f}% | "
          f"Softmax: {mean_soft:5.1f}% ({mean_soft - mean_base:+4.1f}) | "
          f"Gated: {mean_gated:5.1f}% ({mean_gated - mean_long:+4.1f}) | "
          f"Always-Long: {mean_long:5.1f}%")
    print("=" * 95)
    print(f"Run completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
