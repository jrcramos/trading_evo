# Research script: Idea 5 - Asymmetric Volatility Brackets & Confidence Abstention
# Evaluates whether using the KNN for asymmetric volatility brackets (TP=+1.0 sigma, SL=-0.5 sigma)
# and abstaining on weak consensus produces a positive mathematical expectancy (E[R] > 0).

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
K = 10           # top 10 analogs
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


def run_brackets_for_asset(aid: str):
    df = load_ohlc(aid)
    dates = df.index
    p = df["Close"].values.astype(float)
    highs = df["High"].values.astype(float)
    lows = df["Low"].values.astype(float)
    N = len(p)

    # Normalized rank representations of sliding price windows
    lp = np.log(p)
    W = np.lib.stride_tricks.sliding_window_view(lp, L)
    R = rankdata(W, axis=1).astype(np.float32)
    R -= R.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(R, axis=1, keepdims=True) + 1e-9
    R /= norm

    # Trailing 21-bar daily return volatility
    ret1 = np.zeros(N)
    ret1[1:] = np.diff(lp)
    vol21_daily = pd.Series(ret1).rolling(21, min_periods=21).std().fillna(0.02).values
    vol_h = vol21_daily * np.sqrt(H)  # 21-bar horizon volatility (1-sigma)

    test_mask = (dates >= TEST_START) & (np.arange(N) >= L + 252) & (np.arange(N) < N - H)
    test_indices = np.where(test_mask)[0]

    uncond_R = []
    knn_all_R = []
    knn_gated_R = []
    gated_active = []

    for t in test_indices:
        q_norm = R[t - L + 1]
        max_cand_end = t - H  # causal embargo

        cand_R = R[: max_cand_end - L + 2]
        cand_ends = np.arange(L - 1, max_cand_end + 1)
        sims = cand_R @ q_norm

        order = np.argsort(-sims)
        chosen = []
        for o in order:
            end_idx = cand_ends[o]
            if all(abs(end_idx - ex) >= SEP for ex in chosen):
                chosen.append(end_idx)
                if len(chosen) == K:
                    break

        # Forward returns of chosen analogs
        cand_fwds = (p[np.array(chosen) + H] - p[chosen]) / p[chosen]
        med_fwd = np.median(cand_fwds)
        up_share = (cand_fwds > 0).mean()
        knn_vote_long = (med_fwd >= 0)
        high_conviction = (up_share >= 0.70)

        # Evaluate the 21-bar trade using High/Low barrier hits
        entry_p = p[t]
        sigma = max(0.01, vol_h[t])
        
        # Long bracket: TP = +1.0 sigma (Reward = +2.0R), SL = -0.5 sigma (Risk = 1.0R)
        # So Risk unit = 0.5 * sigma
        tp_price = entry_p * (1.0 + 1.0 * sigma)
        sl_price = entry_p * (1.0 - 0.5 * sigma)
        risk_unit = 0.5 * sigma * entry_p

        trade_r = None
        for d in range(1, H + 1):
            h_bar = highs[t + d]
            l_bar = lows[t + d]

            # Conservative barrier check: if both hit on the same day, count as stop loss hit
            if l_bar <= sl_price:
                trade_r = -1.0  # stopped out (-1R)
                break
            elif h_bar >= tp_price:
                trade_r = +2.0  # target hit (+2R)
                break

        if trade_r is None:
            # Exited at the close of bar 21
            exit_p = p[t + H]
            trade_r = (exit_p - entry_p) / risk_unit
            # Cap at bounds
            trade_r = float(np.clip(trade_r, -1.0, 2.0))

        # 1. Unconditional Long
        uncond_R.append(trade_r)

        # 2. KNN Directional (take trade when KNN says Long)
        knn_all_R.append(trade_r if knn_vote_long else 0.0)

        # 3. Gated High-Conviction Long (only take trade when >= 70% analogs agree)
        if high_conviction:
            knn_gated_R.append(trade_r)
            gated_active.append(True)
        else:
            knn_gated_R.append(0.0)
            gated_active.append(False)

    df_res = pd.DataFrame({
        "uncond_R": uncond_R,
        "knn_all_R": knn_all_R,
        "knn_gated_R": knn_gated_R,
        "gated_active": gated_active,
    })

    # Thinning across all 21 offsets
    def get_thin_stats(col, active_only=False):
        exp_list = []
        win_list = []
        for off in range(H):
            sub = df_res.iloc[off::H]
            if active_only:
                sub = sub[sub["gated_active"]]
            if len(sub) > 0:
                vals = sub[col].values
                exp_list.append(np.mean(vals))
                win_list.append((vals > 0).mean() * 100.0)
        return float(np.mean(exp_list)) if exp_list else 0.0, float(np.mean(win_list)) if win_list else 0.0

    exp_uncond, win_uncond = get_thin_stats("uncond_R")
    exp_knn, win_knn = get_thin_stats("knn_all_R")
    exp_gated, win_gated = get_thin_stats("knn_gated_R", active_only=True)
    active_pct = df_res["gated_active"].mean() * 100.0

    n_indep = len(df_res) / H

    return {
        "asset": aid,
        "n_indep": round(n_indep, 1),
        "exp_uncond": round(exp_uncond, 3),
        "win_uncond": round(win_uncond, 1),
        "exp_knn": round(exp_knn, 3),
        "exp_gated": round(exp_gated, 3),
        "win_gated": round(win_gated, 1),
        "active_pct": round(active_pct, 1),
    }


def main():
    print("=" * 85)
    print("IDEA 5: ASYMMETRIC VOLATILITY BRACKETS (TP=+1.0s / SL=-0.5s, 2:1 R:R)")
    print("Testing 2016-present walk-forward causal, independent 21-bar trade evaluation")
    print("=" * 85)

    t0 = time.time()
    results = []
    for aid in ASSETS:
        res = run_brackets_for_asset(aid)
        results.append(res)
        print(f"Asset: {aid:8s} | Uncond E[R]: {res['exp_uncond']:+5.3f} (Win {res['win_uncond']:4.1f}%) | "
              f"KNN E[R]: {res['exp_knn']:+5.3f} | "
              f"Gated (>=70%): E[R] {res['exp_gated']:+5.3f} (Win {res['win_gated']:4.1f}%, active {res['active_pct']:4.1f}%) | "
              f"Trades: {res['n_indep']}")

    df_summary = pd.DataFrame(results)
    print("-" * 85)
    mean_uncond = df_summary["exp_uncond"].mean()
    mean_knn = df_summary["exp_knn"].mean()
    mean_gated = df_summary[df_summary["active_pct"] > 0]["exp_gated"].mean()
    mean_gated_win = df_summary[df_summary["active_pct"] > 0]["win_gated"].mean()

    print(f"AVERAGE  | Uncond E[R]: {mean_uncond:+5.3f} | KNN E[R]: {mean_knn:+5.3f} | "
          f"Gated (>=70%) E[R]: {mean_gated:+5.3f} (Win {mean_gated_win:4.1f}%)")
    print("=" * 85)
    print(f"Run completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
