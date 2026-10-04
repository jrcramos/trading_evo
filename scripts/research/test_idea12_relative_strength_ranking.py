# Research script: Idea 12 - Cross-Sectional Relative Strength (RS) Ranking
# Evaluates whether allocating capital to the Top-2 or Top-3 Relative Strength leaders
# among active KNN Long signals outperforms equal-weight allocation across all active signals.

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.timesfm_backtest import ASSETS, load_closes

H = 21           # 21-bar forecast horizon
L = 28           # 28-bar lookback window
K = 10           # top 10 analogs
SEP = 14         # 14-bar separation
RS_WINDOW = 63   # 63-day relative strength lookback (~3 months)
TEST_START = pd.Timestamp("2016-01-01")
ROUNDTRIP_COST = 0.0016


def run_rs_experiment():
    print("=" * 105)
    print("IDEA 12: CROSS-SECTIONAL RELATIVE STRENGTH (RS) RANKING BENCHMARK")
    print("Evaluating Top-2 and Top-3 RS Leaders vs. Equal-Weight All Longs (2016-present walk-forward)")
    print("=" * 105)

    t0 = time.time()

    # Load all asset prices into aligned daily close DataFrame
    close_dict = {}
    for aid in ASSETS:
        s = load_closes(aid)
        close_dict[aid] = s
    df_closes = pd.DataFrame(close_dict).dropna(how="all").sort_index()
    # Forward fill weekend dates for equities so all 9 series align on calendar trading days
    df_closes = df_closes.ffill().dropna()

    dates = df_closes.index
    N = len(df_closes)

    # Precompute daily returns and 63-day risk-adjusted momentum (Return63 / Vol63) causally
    df_ret1 = df_closes.pct_change().fillna(0.0)
    df_ret63 = df_closes.pct_change(RS_WINDOW).fillna(0.0)
    df_vol63 = df_ret1.rolling(RS_WINDOW, min_periods=RS_WINDOW).std().fillna(0.02) * np.sqrt(252)
    df_rs = df_ret63 / (df_vol63 + 1e-9)

    # Precompute KNN signals for all assets causally
    signals_dict = {}
    for aid in ASSETS:
        p = df_closes[aid].values.astype(float)
        lp = np.log(p)
        W = np.lib.stride_tricks.sliding_window_view(lp, L)
        R = rankdata(W, axis=1).astype(np.float32)
        R -= R.mean(axis=1, keepdims=True)
        norm = np.linalg.norm(R, axis=1, keepdims=True) + 1e-9
        R /= norm

        fwd = np.full(N, np.nan)
        fwd[: N - H] = (p[H:] - p[:-H]) / p[:-H]

        sig = np.zeros(N, dtype=int)
        for t in range(max(L, RS_WINDOW) + 50, N - H):
            if dates[t] < TEST_START:
                continue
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

            med_ret = np.median(fwd[chosen])
            if med_ret >= 0:
                sig[t] = 1

        signals_dict[aid] = sig

    df_signals = pd.DataFrame(signals_dict, index=dates)

    # Daily portfolio simulation from TEST_START
    test_dates = [d for d in dates if d >= TEST_START]
    ret_equal = []
    ret_top2 = []
    ret_top3 = []

    pos_equal_prev = np.zeros(len(ASSETS))
    pos_top2_prev = np.zeros(len(ASSETS))
    pos_top3_prev = np.zeros(len(ASSETS))

    for d in test_dates:
        t_loc = dates.get_loc(d)
        if t_loc >= N - 1:
            break

        # Next day return
        next_ret = df_ret1.iloc[t_loc + 1].values

        # Active KNN Long assets today
        active_mask = (df_signals.loc[d].values == 1)
        active_assets = [ASSETS[i] for i in range(len(ASSETS)) if active_mask[i]]

        # 1. Equal Weight All Longs
        pos_eq = np.zeros(len(ASSETS))
        if len(active_assets) > 0:
            weight = 1.0 / len(active_assets)
            for i in range(len(ASSETS)):
                if active_mask[i]: pos_eq[i] = weight

        # 2 & 3: Rank by RS score among active Longs
        rs_scores = df_rs.loc[d].values
        ranked_active = sorted(
            [(ASSETS[i], rs_scores[i], i) for i in range(len(ASSETS)) if active_mask[i]],
            key=lambda x: x[1],
            reverse=True
        )

        pos_t2 = np.zeros(len(ASSETS))
        if len(ranked_active) >= 1:
            n_pick = min(2, len(ranked_active))
            w = 1.0 / n_pick
            for k in range(n_pick):
                idx = ranked_active[k][2]
                pos_t2[idx] = w

        pos_t3 = np.zeros(len(ASSETS))
        if len(ranked_active) >= 1:
            n_pick = min(3, len(ranked_active))
            w = 1.0 / n_pick
            for k in range(n_pick):
                idx = ranked_active[k][2]
                pos_t3[idx] = w

        # Calculate daily net return after turnover costs
        def get_day_ret(pos, pos_prev):
            turnover = np.sum(np.abs(pos - pos_prev))
            cost = turnover * (ROUNDTRIP_COST / 2.0)
            gross = np.sum(pos * next_ret)
            return gross - cost

        ret_equal.append(get_day_ret(pos_eq, pos_equal_prev))
        ret_top2.append(get_day_ret(pos_t2, pos_top2_prev))
        ret_top3.append(get_day_ret(pos_t3, pos_top3_prev))

        pos_equal_prev = pos_eq
        pos_top2_prev = pos_t2
        pos_top3_prev = pos_t3

    def calc_stats(ret_series):
        r = np.array(ret_series)
        eq = np.cumprod(1.0 + r)
        years = len(r) / 252.0
        cagr = (eq[-1] ** (1.0 / years) - 1.0) * 100.0
        peak = np.maximum.accumulate(eq)
        mdd = abs(np.min((eq - peak) / peak)) * 100.0
        vol = np.std(r) * np.sqrt(252.0)
        sharpe = (np.mean(r) * 252.0) / (vol + 1e-9)
        return {"sharpe": round(sharpe, 2), "cagr": round(cagr, 1), "mdd": round(mdd, 1), "vol": round(vol * 100.0, 1)}

    s_eq = calc_stats(ret_equal)
    s_t2 = calc_stats(ret_top2)
    s_t3 = calc_stats(ret_top3)

    print(f"Strategy: Equal-Weight All Longs | Sharpe: {s_eq['sharpe']:+4.2f} | CAGR: {s_eq['cagr']:+5.1f}% | MDD: {s_eq['mdd']:4.1f}% | Vol: {s_eq['vol']:4.1f}%")
    print(f"Strategy: Top-2 RS Momentum     | Sharpe: {s_t2['sharpe']:+4.2f} | CAGR: {s_t2['cagr']:+5.1f}% | MDD: {s_t2['mdd']:4.1f}% | Vol: {s_t2['vol']:4.1f}%")
    print(f"Strategy: Top-3 RS Momentum     | Sharpe: {s_t3['sharpe']:+4.2f} | CAGR: {s_t3['cagr']:+5.1f}% | MDD: {s_t3['mdd']:4.1f}% | Vol: {s_t3['vol']:4.1f}%")
    print("=" * 105)
    print(f"Run completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    run_rs_experiment()
