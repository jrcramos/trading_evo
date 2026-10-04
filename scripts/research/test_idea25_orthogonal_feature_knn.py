# Research script: Idea 25 - Low-Dimensional Orthogonal Feature Space KNN
# Replaces 28D price vector with a 5D orthogonal market state vector:
# 1. Trend Slope: (Close - SMA50) / SMA50
# 2. Volatility Ratio: ATR(14) / ATR(63) (expansion vs compression)
# 3. Normalized 21d Momentum: (Close - Close[t-21]) / (ATR(21) * sqrt(21))
# 4. Bollinger Band %B: (Close - LowerBand) / (UpperBand - LowerBand)
# 5. RSI(14) / 100.0
# Evaluates nearest neighbors in R^5 vs 28D price vector across all 9 assets (2016-present).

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


def compute_orthogonal_features(p: np.ndarray, highs: np.ndarray, lows: np.ndarray) -> np.ndarray:
    """
    Computes 5D orthogonal stationary feature matrix of shape (N, 5).
    """
    N = len(p)
    ps = pd.Series(p)
    
    # True Range
    prev_close = np.roll(p, 1)
    prev_close[0] = p[0]
    tr = np.maximum(highs - lows, np.maximum(np.abs(highs - prev_close), np.abs(lows - prev_close)))
    atr14 = pd.Series(tr).rolling(14, min_periods=14).mean().values
    atr63 = pd.Series(tr).rolling(63, min_periods=63).mean().values
    atr21 = pd.Series(tr).rolling(21, min_periods=21).mean().values
    
    # 1. Trend Slope: (Close - SMA50) / SMA50
    sma50 = ps.rolling(50, min_periods=50).mean().values
    f1_trend = (p - sma50) / np.maximum(sma50, 1e-6)

    # 2. Volatility Ratio: ATR14 / ATR63
    f2_vol = atr14 / np.maximum(atr63, 1e-6)

    # 3. Normalized 21d Momentum: (Close - Close[t-21]) / (ATR21 * sqrt(21))
    mom21 = np.zeros(N)
    mom21[21:] = p[21:] - p[:-21]
    f3_mom = mom21 / (np.maximum(atr21, 1e-6) * np.sqrt(21.0))

    # 4. Bollinger %B (20, 2)
    sma20 = ps.rolling(20, min_periods=20).mean().values
    std20 = ps.rolling(20, min_periods=20).std().values
    upper = sma20 + 2.0 * std20
    lower = sma20 - 2.0 * std20
    bw = upper - lower
    f4_bb = (p - lower) / np.maximum(bw, 1e-6)

    # 5. RSI(14)
    diff = np.diff(p)
    gains = np.maximum(diff, 0.0)
    losses = np.maximum(-diff, 0.0)
    ag = pd.Series(gains).rolling(14, min_periods=14).mean().values
    al = pd.Series(losses).rolling(14, min_periods=14).mean().values
    rs = ag / np.maximum(al, 1e-9)
    rsi14 = np.full(N, 0.5)
    rsi14[1:] = (100.0 - (100.0 / (1.0 + rs))) / 100.0

    feats = np.column_stack([
        np.nan_to_num(f1_trend, nan=0.0),
        np.nan_to_num(f2_vol, nan=1.0),
        np.nan_to_num(f3_mom, nan=0.0),
        np.nan_to_num(f4_bb, nan=0.5),
        np.nan_to_num(rsi14, nan=0.5),
    ]).astype(np.float32)

    return feats


def run_orthogonal_knn_for_asset(aid: str):
    df = load_ohlc(aid)
    dates = df.index
    p = df["Close"].values.astype(float)
    highs = df["High"].values.astype(float)
    lows = df["Low"].values.astype(float)
    N = len(p)

    # 1. 28D Spearman Rank Price Windows (Base)
    lp = np.log(p)
    W = np.lib.stride_tricks.sliding_window_view(lp, 28)
    R = rankdata(W, axis=1).astype(np.float32)
    R -= R.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(R, axis=1, keepdims=True) + 1e-9
    R /= norm

    # 2. 5D Orthogonal Feature Matrix
    X_5d = compute_orthogonal_features(p, highs, lows)

    fwd = np.full(N, np.nan)
    fwd[: N - H] = (p[H:] - p[:-H]) / p[:-H]

    test_mask = (dates >= TEST_START) & (np.arange(N) >= 252) & (np.arange(N) < N - H)
    test_indices = np.where(test_mask)[0]

    preds_base_28d = []
    preds_ortho_5d = []
    actual_dir = []
    actual_ret = []
    trade_dates = []

    for t in test_indices:
        max_cand_end = t - H  # causal embargo
        if max_cand_end < 100:
            continue

        cand_ends = np.arange(27, max_cand_end + 1)
        cand_fwds = fwd[cand_ends]

        # 1. Base 28D Price Spearman KNN
        q_norm = R[t - 27]
        cand_R = R[: max_cand_end - 27 + 1]
        sims_28d = cand_R @ q_norm
        order_28d = np.argsort(-sims_28d)
        chosen_28d = []
        for o in order_28d:
            idx = cand_ends[o]
            if all(abs(idx - ex) >= SEP for ex in chosen_28d):
                chosen_28d.append(idx)
                if len(chosen_28d) == K:
                    break
        fwd_28d = fwd[chosen_28d]
        preds_base_28d.append(1 if np.median(fwd_28d) >= 0 else -1)

        # 2. 5D Orthogonal Feature KNN
        q_5d = X_5d[t]
        cand_X_5d = X_5d[cand_ends]
        # Standardize features using only trailing candidate history
        mean_x = np.mean(cand_X_5d, axis=0)
        std_x = np.std(cand_X_5d, axis=0) + 1e-6
        cand_x_norm = (cand_X_5d - mean_x) / std_x
        q_x_norm = (q_5d - mean_x) / std_x

        # Euclidean distance in R^5
        dists_5d = np.sum((cand_x_norm - q_x_norm) ** 2, axis=1)
        order_5d = np.argsort(dists_5d)
        chosen_5d = []
        for o in order_5d:
            idx = cand_ends[o]
            if all(abs(idx - ex) >= SEP for ex in chosen_5d):
                chosen_5d.append(idx)
                if len(chosen_5d) == K:
                    break
        fwd_5d = fwd[chosen_5d]
        preds_ortho_5d.append(1 if np.median(fwd_5d) >= 0 else -1)

        realized_ret = fwd[t]
        actual_ret.append(realized_ret)
        actual_dir.append(1 if realized_ret >= 0 else -1)
        trade_dates.append(dates[t])

    df_res = pd.DataFrame({
        "date": trade_dates,
        "base_28d": preds_base_28d,
        "ortho_5d": preds_ortho_5d,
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

    acc_28d = get_thin_acc("base_28d")
    acc_5d = get_thin_acc("ortho_5d")
    acc_long = get_thin_acc("always_long")
    n_indep = len(df_res) / H

    return {
        "asset": aid,
        "n_indep": round(n_indep, 1),
        "acc_28d": round(acc_28d, 2),
        "acc_5d": round(acc_5d, 2),
        "acc_long": round(acc_long, 2),
        "diff_5d_vs_28d": round(acc_5d - acc_28d, 2),
        "diff_5d_vs_long": round(acc_5d - acc_long, 2),
    }


def main():
    print("=" * 95)
    print("IDEA 25: LOW-DIMENSIONAL ORTHOGONAL FEATURE SPACE KNN BENCHMARK")
    print("Comparing 5D State Vector (Slope, ATR ratio, Mom21, BB%B, RSI14) vs 28D Raw Price Vector")
    print("Walk-forward 2016-present across all 9 assets, 21-bar non-overlapping trade evaluation")
    print("=" * 95)

    t0 = time.time()
    results = []
    for aid in ASSETS:
        res = run_orthogonal_knn_for_asset(aid)
        results.append(res)
        print(f"Asset: {aid:8s} | "
              f"Base 28D: {res['acc_28d']:5.1f}% | "
              f"Ortho 5D: {res['acc_5d']:5.1f}% ({res['diff_5d_vs_28d']:+4.1f}) [vs Long: {res['diff_5d_vs_long']:+4.1f}] | "
              f"Always-Long: {res['acc_long']:5.1f}%")

    df_summary = pd.DataFrame(results)
    print("-" * 95)
    mean_28d = df_summary["acc_28d"].mean()
    mean_5d = df_summary["acc_5d"].mean()
    mean_long = df_summary["acc_long"].mean()

    print(f"AVERAGE  | "
          f"Base 28D: {mean_28d:5.1f}% | "
          f"Ortho 5D: {mean_5d:5.1f}% ({mean_5d - mean_28d:+4.1f}) [vs Long: {mean_5d - mean_long:+4.1f}] | "
          f"Always-Long: {mean_long:5.1f}%")
    print("=" * 95)
    print(f"Run completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
