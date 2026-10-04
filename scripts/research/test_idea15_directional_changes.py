# Research script: Idea 15 - Intrinsic Event-Time / Directional Changes (DC) Shape Profiling
# Slices price trajectories by price change thresholds (theta = 1.5 * daily ATR) rather than calendar time.
# Discretizes market paths into Directional Change (DC) & Overshoot (OS) event shapes:
# (Overshoot ratio, Time ratio, Event velocity, and Trend State).
# Tests whether matching intrinsic event-time shapes beats always-long in 21-bar forward prediction.

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.timesfm_backtest import ASSETS, load_closes

H = 21           # 21-bar forecast horizon
TEST_START = pd.Timestamp("2016-01-01")


def compute_dc_features(p: np.ndarray, t: int, atr: float) -> np.ndarray:
    """
    Computes causal Directional Change (DC) features for the history up to bar t.
    Uses threshold theta = 1.5 * atr.
    Traces backwards or running forward to find the most recent confirmed DC and OS events.
    Returns: [current_dir, os_ratio, time_ratio, velocity, n_recent_dc]
    """
    theta = 1.5 * max(atr, 0.005)
    
    # Trace the last 60 bars to find recent DC events
    lb = min(t, 120)
    sub_p = p[t - lb : t + 1]
    
    # Standard DC algorithm (Guillaume et al.)
    mode = 0  # 1 = upward DC, -1 = downward DC
    last_peak = sub_p[0]
    last_trough = sub_p[0]
    peak_idx = 0
    trough_idx = 0
    
    events = [] # list of (type: +1/-1, start_idx, conf_idx, end_idx, extreme_val)

    for i in range(1, len(sub_p)):
        cp = sub_p[i]
        if mode == 0:
            if cp >= last_trough * (1.0 + theta):
                mode = 1
                last_peak = cp
                peak_idx = i
                events.append((1, trough_idx, i, last_trough))
            elif cp <= last_peak * (1.0 - theta):
                mode = -1
                last_trough = cp
                trough_idx = i
                events.append((-1, peak_idx, i, last_peak))
        elif mode == 1:
            if cp > last_peak:
                last_peak = cp
                peak_idx = i
            elif cp <= last_peak * (1.0 - theta):
                # Confirmed downward DC
                mode = -1
                last_trough = cp
                trough_idx = i
                events.append((-1, peak_idx, i, last_peak))
        elif mode == -1:
            if cp < last_trough:
                last_trough = cp
                trough_idx = i
            elif cp >= last_trough * (1.0 + theta):
                # Confirmed upward DC
                mode = 1
                last_peak = cp
                peak_idx = i
                events.append((1, trough_idx, i, last_trough))

    if not events:
        return np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    last_event = events[-1]
    last_mode = last_event[0]
    conf_idx = last_event[2]
    
    # Calculate overshoot metrics from confirmation to bar t
    bars_since_conf = (len(sub_p) - 1) - conf_idx
    if last_mode == 1:
        os_move = (sub_p[-1] - sub_p[conf_idx]) / sub_p[conf_idx]
    else:
        os_move = (sub_p[conf_idx] - sub_p[-1]) / sub_p[conf_idx]
        
    os_ratio = os_move / theta
    time_ratio = float(bars_since_conf) / max(conf_idx - last_event[1], 1)
    velocity = (sub_p[-1] - sub_p[0]) / (sub_p[0] * len(sub_p))
    n_recent_dc = float(len(events))

    return np.array([float(last_mode), os_ratio, time_ratio, velocity, n_recent_dc], dtype=np.float32)


def run_dc_for_asset(aid: str):
    s = load_closes(aid)
    dates = s.index
    p = s.values.astype(float)
    N = len(p)
    
    # Rolling 21-bar ATR / absolute returns as vol measure
    rets = np.zeros(N)
    rets[1:] = np.abs(np.diff(p)) / p[:-1]
    atr = pd.Series(rets).rolling(21, min_periods=1).mean().values
    atr = np.nan_to_num(atr, nan=0.02)

    # Forward 21-bar returns
    fwd = np.full(N, np.nan)
    fwd[: N - H] = (p[H:] - p[:-H]) / p[:-H]

    test_mask = (dates >= TEST_START) & (np.arange(N) >= 252) & (np.arange(N) < N - H)
    test_indices = np.where(test_mask)[0]

    # Pre-extract DC features for all bars causally
    dc_feats = []
    for i in range(N):
        if i < 60:
            dc_feats.append(np.zeros(5, dtype=np.float32))
        else:
            dc_feats.append(compute_dc_features(p, i, atr[i]))
    dc_feats = np.array(dc_feats, dtype=np.float32)

    preds_dc_knn = []
    preds_dc_state = []
    actual_dir = []
    actual_ret = []
    trade_dates = []

    k = 15

    for t in test_indices:
        q_feat = dc_feats[t]
        max_cand_end = t - H  # causal embargo
        if max_cand_end < 100:
            continue

        cand_indices = np.arange(60, max_cand_end + 1)
        cand_feats = dc_feats[cand_indices]
        cand_returns = fwd[cand_indices]

        # 1. Intrinsic DC Shape Nearest Neighbors
        # Normalize features by trailing statistics
        feat_mean = np.mean(cand_feats, axis=0)
        feat_std = np.std(cand_feats, axis=0) + 1e-6
        cand_norm = (cand_feats - feat_mean) / feat_std
        q_norm = (q_feat - feat_mean) / feat_std

        dists = np.sum((cand_norm - q_norm) ** 2, axis=1)
        top_k = cand_returns[np.argpartition(dists, k)[:k]]
        pred_knn = 1 if np.median(top_k) >= 0 else -1
        preds_dc_knn.append(pred_knn)

        # 2. DC State Rule:
        # If in confirmed Upward DC with overshoot < 2.0 (trend continuation): Long (+1)
        # If in confirmed Downward DC or extreme exhaustion (os_ratio > 3.0): Short (-1)
        last_mode = q_feat[0]
        os_ratio = q_feat[1]
        if last_mode == 1 and os_ratio < 2.5:
            pred_state = 1
        elif last_mode == -1 and os_ratio < 2.5:
            pred_state = -1
        else:
            # Mean reversion upon extreme overshoot exhaustion
            pred_state = -1 if last_mode == 1 else 1
        preds_dc_state.append(pred_state)

        realized_ret = fwd[t]
        actual_ret.append(realized_ret)
        actual_dir.append(1 if realized_ret >= 0 else -1)
        trade_dates.append(dates[t])

    df_res = pd.DataFrame({
        "date": trade_dates,
        "dc_knn": preds_dc_knn,
        "dc_state": preds_dc_state,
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

    acc_knn = get_thin_acc("dc_knn")
    acc_state = get_thin_acc("dc_state")
    acc_long = get_thin_acc("always_long")
    n_indep = len(df_res) / H

    return {
        "asset": aid,
        "n_indep": round(n_indep, 1),
        "acc_dc_knn": round(acc_knn, 2),
        "acc_dc_state": round(acc_state, 2),
        "acc_long": round(acc_long, 2),
        "diff_knn_vs_long": round(acc_knn - acc_long, 2),
        "diff_state_vs_long": round(acc_state - acc_long, 2),
    }


def main():
    print("=" * 85)
    print("IDEA 15: INTRINSIC EVENT-TIME / DIRECTIONAL CHANGES (DC) SHAPE BENCHMARK")
    print("Testing Event-Driven Threshold Slicing (Overshoot & Time Ratios, Velocity)")
    print("2016-present walk-forward, 21-bar non-overlapping trade evaluation")
    print("=" * 85)

    t0 = time.time()
    results = []
    for aid in ASSETS:
        res = run_dc_for_asset(aid)
        results.append(res)
        print(f"Asset: {aid:8s} | DC KNN: {res['acc_dc_knn']:5.1f}% ({res['diff_knn_vs_long']:+5.1f}) | "
              f"DC State: {res['acc_dc_state']:5.1f}% ({res['diff_state_vs_long']:+5.1f}) | "
              f"Always-Long: {res['acc_long']:5.1f}% | Trades: {res['n_indep']}")

    df_summary = pd.DataFrame(results)
    print("-" * 85)
    mean_knn = df_summary["acc_dc_knn"].mean()
    mean_state = df_summary["acc_dc_state"].mean()
    mean_long = df_summary["acc_long"].mean()

    print(f"AVERAGE  | DC KNN: {mean_knn:5.1f}% ({mean_knn - mean_long:+5.1f}) | "
          f"DC State: {mean_state:5.1f}% ({mean_state - mean_long:+5.1f}) | "
          f"Always-Long: {mean_long:5.1f}%")
    print("=" * 85)
    print(f"Run completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
