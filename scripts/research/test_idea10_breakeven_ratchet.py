# Research script: Idea 10 - Break-Even Trailing Ratchet Benchmark
# Evaluates whether moving the Stop-Loss to entry price (0.0R) once a trade reaches
# a floating profit threshold (+0.8R or +1.0R) improves trade expectancy and reduces loss frequency.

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
ROUNDTRIP_COST = 0.0016


def load_ohlc(aid: str):
    path = Path(MATLAB_DATA_DIR) / f"{aid}_1d.csv"
    if aid in ("BTC", "BTCUSDT") and (Path(MATLAB_DATA_DIR) / "BTCUSDT_1d.csv").exists():
        path = Path(MATLAB_DATA_DIR) / "BTCUSDT_1d.csv"
    df = pd.read_csv(path)
    df.index = parse_dates(df.iloc[:, 0])
    df = df[~df.index.isna()].sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df


def run_ratchet_experiment_for_asset(aid: str):
    df = load_ohlc(aid)
    dates = df.index
    p = df["Close"].values.astype(float)
    highs = df["High"].values.astype(float)
    lows = df["Low"].values.astype(float)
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
    vol21_daily = pd.Series(ret1).rolling(21, min_periods=21).std().fillna(0.02).values
    vol_h = vol21_daily * np.sqrt(H)

    test_mask = (dates >= TEST_START) & (np.arange(N) >= L + 252) & (np.arange(N) < N - H)
    test_indices = np.where(test_mask)[0]

    r_standard = []
    r_ratchet_08 = []
    r_ratchet_10 = []
    trade_dates = []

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

        cand_fwds = (p[np.array(chosen) + H] - p[chosen]) / p[chosen]
        med_fwd = np.median(cand_fwds)

        # Long/Flat policy: only evaluate when KNN signal is Long
        if med_fwd < 0:
            r_standard.append(0.0)
            r_ratchet_08.append(0.0)
            r_ratchet_10.append(0.0)
            trade_dates.append(dates[t])
            continue

        entry_p = p[t]
        sigma = max(0.01, vol_h[t])
        risk_unit = 0.5 * sigma * entry_p   # 1R = 0.5 sigma

        tp_price = entry_p * (1.0 + 1.0 * sigma)  # +2.0 R
        sl_base = entry_p * (1.0 - 0.5 * sigma)   # -1.0 R

        # Thresholds to trigger break-even
        be_thresh_08 = entry_p * (1.0 + 0.4 * sigma)  # +0.8 R
        be_thresh_10 = entry_p * (1.0 + 0.5 * sigma)  # +1.0 R

        trade_std, trade_r08, trade_r10 = None, None, None
        active_sl_08 = sl_base
        active_sl_10 = sl_base

        for d in range(1, H + 1):
            h_bar = highs[t + d]
            l_bar = lows[t + d]

            # 1. Standard (no ratchet)
            if trade_std is None:
                if l_bar <= sl_base:
                    trade_std = -1.0
                elif h_bar >= tp_price:
                    trade_std = +2.0

            # 2. Ratchet at +0.8R
            if trade_r08 is None:
                # Check ratchet activation
                if h_bar >= be_thresh_08 and active_sl_08 < entry_p:
                    active_sl_08 = entry_p  # ratchet to breakeven
                if l_bar <= active_sl_08:
                    trade_r08 = 0.0 if active_sl_08 == entry_p else -1.0
                elif h_bar >= tp_price:
                    trade_r08 = +2.0

            # 3. Ratchet at +1.0R
            if trade_r10 is None:
                if h_bar >= be_thresh_10 and active_sl_10 < entry_p:
                    active_sl_10 = entry_p  # ratchet to breakeven
                if l_bar <= active_sl_10:
                    trade_r10 = 0.0 if active_sl_10 == entry_p else -1.0
                elif h_bar >= tp_price:
                    trade_r10 = +2.0

        exit_p = p[t + H]
        if trade_std is None:
            trade_std = float(np.clip((exit_p - entry_p) / risk_unit, -1.0, 2.0))
        if trade_r08 is None:
            trade_r08 = float(np.clip((exit_p - entry_p) / risk_unit, -1.0, 2.0))
        if trade_r10 is None:
            trade_r10 = float(np.clip((exit_p - entry_p) / risk_unit, -1.0, 2.0))

        r_standard.append(trade_std)
        r_ratchet_08.append(trade_r08)
        r_ratchet_10.append(trade_r10)
        trade_dates.append(dates[t])

    df_res = pd.DataFrame({
        "date": trade_dates,
        "std": r_standard,
        "r08": r_ratchet_08,
        "r10": r_ratchet_10,
    })

    def eval_stats(col):
        exp_list = []
        win_list = []
        scratch_list = []
        loss_list = []
        for off in range(H):
            sub = df_res.iloc[off::H]
            active = sub[sub[col] != 0.0][col].values
            if len(active) < 5:
                continue
            exp_list.append(np.mean(active))
            win_list.append((active > 0.0).mean() * 100.0)
            scratch_list.append((active == 0.0).mean() * 100.0)
            loss_list.append((active < 0.0).mean() * 100.0)
        return {
            "exp": float(np.mean(exp_list)) if exp_list else 0.0,
            "win": float(np.mean(win_list)) if win_list else 0.0,
            "scratch": float(np.mean(scratch_list)) if scratch_list else 0.0,
            "loss": float(np.mean(loss_list)) if loss_list else 0.0,
        }

    s_std = eval_stats("std")
    s_08 = eval_stats("r08")
    s_10 = eval_stats("r10")

    return {
        "asset": aid,
        "std_exp": round(s_std["exp"], 3), "std_win": round(s_std["win"], 1), "std_loss": round(s_std["loss"], 1),
        "r08_exp": round(s_08["exp"], 3), "r08_win": round(s_08["win"], 1), "r08_loss": round(s_08["loss"], 1),
        "r10_exp": round(s_10["exp"], 3), "r10_win": round(s_10["win"], 1), "r10_loss": round(s_10["loss"], 1),
    }


def main():
    print("=" * 105)
    print("IDEA 10: BREAK-EVEN TRAILING RATCHET BENCHMARK (TP=+2.0R, SL=-1.0R)")
    print("Testing 2016-present causal walk-forward across all 9 assets")
    print("=" * 105)

    t0 = time.time()
    results = []
    for aid in ASSETS:
        res = run_ratchet_experiment_for_asset(aid)
        results.append(res)
        print(f"Asset: {aid:8s} | "
              f"Standard: E[R] {res['std_exp']:+5.3f} (Win {res['std_win']:4.1f}%, Loss {res['std_loss']:4.1f}%) | "
              f"Ratchet +0.8R: E[R] {res['r08_exp']:+5.3f} (Loss {res['r08_loss']:4.1f}%) | "
              f"Ratchet +1.0R: E[R] {res['r10_exp']:+5.3f} (Loss {res['r10_loss']:4.1f}%)")

    df_sum = pd.DataFrame(results)
    print("-" * 105)
    print(f"AVERAGE  | "
          f"Standard: E[R] {df_sum['std_exp'].mean():+5.3f} (Win {df_sum['std_win'].mean():4.1f}%, Loss {df_sum['std_loss'].mean():4.1f}%) | "
          f"Ratchet +0.8R: E[R] {df_sum['r08_exp'].mean():+5.3f} (Loss {df_sum['r08_loss'].mean():4.1f}%) | "
          f"Ratchet +1.0R: E[R] {df_sum['r10_exp'].mean():+5.3f} (Loss {df_sum['r10_loss'].mean():4.1f}%)")
    print("=" * 105)
    print(f"Run completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
