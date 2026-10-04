# Research script: Idea 23 - Composite Distance KNN (Rank Correlation + Volatility & Trend Penalty)
# Tests whether adding regime-distance penalties (volatility log ratio and trend distance)
# to Spearman rank correlation eliminates false analogs from mismatched regimes.
# Distance: D(q, c) = (1 - rho_spearman) + 0.35 * |ln(vol_q) - ln(vol_c)| + 0.50 * |trend_q - trend_c|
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


def run_composite_knn_for_asset(aid: str):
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

    # Trailing 21-bar volatility
    ret1 = np.zeros(N)
    ret1[1:] = np.diff(lp)
    vol21 = pd.Series(ret1).rolling(21, min_periods=21).std().fillna(0.02).values
    vol21 = np.maximum(vol21, 0.005)
    ln_vol = np.log(vol21)

    # Macro trend: distance from SMA200
    sma200 = pd.Series(p).rolling(200, min_periods=200).mean().values
    trend_dist = (p - sma200) / np.maximum(sma200, 1e-6)
    trend_dist = np.nan_to_num(trend_dist, nan=0.0)

    # Forward 21-bar returns
    fwd = np.full(N, np.nan)
    fwd[: N - H] = (p[H:] - p[:-H]) / p[:-H]

    test_mask = (dates >= TEST_START) & (np.arange(N) >= max(L, 200) + 252) & (np.arange(N) < N - H)
    test_indices = np.where(test_mask)[0]

    preds_base_knn = []
    preds_composite_knn = []
    actual_dir = []
    actual_ret = []
    trade_dates = []

    for t in test_indices:
        q_norm = R[t - L + 1]
        q_ln_vol = ln_vol[t]
        q_trend = trend_dist[t]

        max_cand_end = t - H  # causal embargo: 21-bar outcome must be known before bar t
        cand_R = R[: max_cand_end - L + 2]
        cand_ends = np.arange(L - 1, max_cand_end + 1)
        sims_spearman = cand_R @ q_norm  # Spearman correlation

        # 1. Base Spearman KNN (Rank only)
        order_base = np.argsort(-sims_spearman)
        chosen_base = []
        for o in order_base:
            end_idx = cand_ends[o]
            if all(abs(end_idx - ex) >= SEP for ex in chosen_base):
                chosen_base.append(end_idx)
                if len(chosen_base) == K:
                    break
        fwd_base = fwd[chosen_base]
        pred_base = 1 if np.median(fwd_base) >= 0 else -1
        preds_base_knn.append(pred_base)

        # 2. Composite Distance KNN
        # Distance = (1 - rho) + 0.35 * |ln_vol_diff| + 0.50 * |trend_diff|
        cand_ln_vols = ln_vol[cand_ends]
        cand_trends = trend_dist[cand_ends]

        d_shape = 1.0 - sims_spearman
        d_vol = np.abs(cand_ln_vols - q_ln_vol)
        d_tr = np.abs(cand_trends - q_trend)
        comp_dist = d_shape + 0.35 * d_vol + 0.50 * d_tr

        order_comp = np.argsort(comp_dist)
        chosen_comp = []
        for o in order_comp:
            end_idx = cand_ends[o]
            if all(abs(end_idx - ex) >= SEP for ex in chosen_comp):
                chosen_comp.append(end_idx)
                if len(chosen_comp) == K:
                    break
        fwd_comp = fwd[chosen_comp]
        pred_comp = 1 if np.median(fwd_comp) >= 0 else -1
        preds_composite_knn.append(pred_comp)

        realized_ret = fwd[t]
        actual_ret.append(realized_ret)
        actual_dir.append(1 if realized_ret >= 0 else -1)
        trade_dates.append(dates[t])

    df_res = pd.DataFrame({
        "date": trade_dates,
        "base_knn": preds_base_knn,
        "comp_knn": preds_composite_knn,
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

    acc_base = get_thin_acc("base_knn")
    acc_comp = get_thin_acc("comp_knn")
    acc_long = get_thin_acc("always_long")
    n_indep = len(df_res) / H

    return {
        "asset": aid,
        "n_indep": round(n_indep, 1),
        "acc_base_knn": round(acc_base, 2),
        "acc_comp_knn": round(acc_comp, 2),
        "acc_long": round(acc_long, 2),
        "diff_base_vs_long": round(acc_base - acc_long, 2),
        "diff_comp_vs_base": round(acc_comp - acc_base, 2),
        "diff_comp_vs_long": round(acc_comp - acc_long, 2),
    }


def main():
    print("=" * 95)
    print("IDEA 23: COMPOSITE DISTANCE KNN (RANK CORRELATION + VOLATILITY & TREND PENALTY)")
    print("D(q, c) = (1 - rho_spearman) + 0.35 * |ln_vol_diff| + 0.50 * |trend_diff|")
    print("Walk-forward 2016-present across all 9 assets, 21-bar non-overlapping trade evaluation")
    print("=" * 95)

    t0 = time.time()
    results = []
    for aid in ASSETS:
        res = run_composite_knn_for_asset(aid)
        results.append(res)
        print(f"Asset: {aid:8s} | "
              f"Base KNN: {res['acc_base_knn']:5.1f}% ({res['diff_base_vs_long']:+5.1f}) | "
              f"Comp KNN: {res['acc_comp_knn']:5.1f}% ({res['diff_comp_vs_long']:+5.1f}) [vs Base: {res['diff_comp_vs_base']:+5.1f}] | "
              f"Always-Long: {res['acc_long']:5.1f}% | Trades: {res['n_indep']}")

    df_summary = pd.DataFrame(results)
    print("-" * 95)
    mean_base = df_summary["acc_base_knn"].mean()
    mean_comp = df_summary["acc_comp_knn"].mean()
    mean_long = df_summary["acc_long"].mean()

    print(f"AVERAGE  | "
          f"Base KNN: {mean_base:5.1f}% ({mean_base - mean_long:+5.1f}) | "
          f"Comp KNN: {mean_comp:5.1f}% ({mean_comp - mean_long:+5.1f}) [vs Base: {mean_comp - mean_base:+5.1f}] | "
          f"Always-Long: {mean_long:5.1f}%")
    print("=" * 95)
    print(f"Run completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
