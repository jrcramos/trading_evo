# Research script: Idea 8 - Dynamic Analog Range Stops vs. Fixed / Volatility Brackets
# Compares 3 risk-management barrier rules on Long/Flat trades from 2016 to present:
# 1. Fixed Percentage (TP=+6%, SL=-3%)
# 2. Volatility Sized (TP=+1.0 sigma, SL=-0.5 sigma)
# 3. Dynamic Analog Range (SL=P10 of analog maximum adverse excursion, TP=P75 of analog favorable excursion)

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


def run_experiment_for_asset(aid: str):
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

    # Precompute per-bar forward maximum favorable excursion (MFE) and maximum adverse excursion (MAE) over next 21 bars
    mfe = np.full(N, np.nan)
    mae = np.full(N, np.nan)
    for i in range(N - H):
        mfe[i] = (np.max(highs[i + 1 : i + H + 1]) - p[i]) / p[i]
        mae[i] = (np.min(lows[i + 1 : i + H + 1]) - p[i]) / p[i]

    test_mask = (dates >= TEST_START) & (np.arange(N) >= L + 252) & (np.arange(N) < N - H)
    test_indices = np.where(test_mask)[0]

    ret_fixed = []
    ret_vol = []
    ret_analog = []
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

        # Long/Flat rule: only trade when KNN vote is LONG
        if med_fwd < 0:
            ret_fixed.append(0.0)
            ret_vol.append(0.0)
            ret_analog.append(0.0)
            trade_dates.append(dates[t])
            continue

        entry_p = p[t]
        sigma = max(0.01, vol_h[t])

        # Barriers for each rule
        # Rule 1: Fixed 6% TP, 3% SL
        tp_fix = entry_p * 1.06
        sl_fix = entry_p * 0.97

        # Rule 2: Volatility bracket (1.0 sigma TP, 0.5 sigma SL)
        tp_vol = entry_p * (1.0 + 1.0 * sigma)
        sl_vol = entry_p * (1.0 - 0.5 * sigma)

        # Rule 3: Analog dynamic range (P10 of analog MAE for SL, P75 of analog MFE for TP)
        analog_maes = mae[chosen]
        analog_mfes = mfe[chosen]
        # Adverse excursion is negative, so P15 gives the realistic lower bound
        sl_drop = abs(float(np.percentile(analog_maes, 15)))
        sl_drop = np.clip(sl_drop, 0.015, 0.15)  # clamp safety bounds
        tp_gain = max(0.02, float(np.percentile(analog_mfes, 75)))
        
        sl_analog = entry_p * (1.0 - sl_drop)
        tp_analog = entry_p * (1.0 + tp_gain)

        # Simulate path over next 21 bars
        r_fix_t, r_vol_t, r_ana_t = None, None, None

        for d in range(1, H + 1):
            h_bar = highs[t + d]
            l_bar = lows[t + d]

            # Rule 1
            if r_fix_t is None:
                if l_bar <= sl_fix: r_fix_t = -0.03
                elif h_bar >= tp_fix: r_fix_t = +0.06

            # Rule 2
            if r_vol_t is None:
                if l_bar <= sl_vol: r_vol_t = -0.5 * sigma
                elif h_bar >= tp_vol: r_vol_t = +1.0 * sigma

            # Rule 3
            if r_ana_t is None:
                if l_bar <= sl_analog: r_ana_t = -sl_drop
                elif h_bar >= tp_analog: r_ana_t = +tp_gain

        exit_p = p[t + H]
        if r_fix_t is None: r_fix_t = (exit_p - entry_p) / entry_p
        if r_vol_t is None: r_vol_t = (exit_p - entry_p) / entry_p
        if r_ana_t is None: r_ana_t = (exit_p - entry_p) / entry_p

        ret_fixed.append(r_fix_t - ROUNDTRIP_COST)
        ret_vol.append(r_vol_t - ROUNDTRIP_COST)
        ret_analog.append(r_ana_t - ROUNDTRIP_COST)
        trade_dates.append(dates[t])

    df_res = pd.DataFrame({
        "date": trade_dates,
        "fixed": ret_fixed,
        "vol": ret_vol,
        "analog": ret_analog,
    })

    def eval_metric(col):
        sharpes, cagrs, mdds, wins = [], [], [], []
        for off in range(H):
            sub = df_res.iloc[off::H]
            if len(sub) < 10:
                continue
            r = sub[col].values
            eq = np.cumprod(1.0 + r)
            years = (sub["date"].iloc[-1] - sub["date"].iloc[0]).days / 365.25
            cagr = (eq[-1] ** (1.0 / max(1e-3, years)) - 1.0) * 100.0 if eq[-1] > 0 else -100.0
            peak = np.maximum.accumulate(eq)
            dd = (eq - peak) / peak
            mdd = abs(np.min(dd)) * 100.0
            trades_per_year = 252.0 / H
            sharpe = (np.mean(r) / (np.std(r) + 1e-9)) * np.sqrt(trades_per_year)
            active = r[r != 0]
            win = (active > 0).mean() * 100.0 if len(active) else 0.0

            sharpes.append(sharpe)
            cagrs.append(cagr)
            mdds.append(mdd)
            wins.append(win)

        return {
            "sharpe": float(np.mean(sharpes)),
            "cagr": float(np.mean(cagrs)),
            "mdd": float(np.mean(mdds)),
            "win": float(np.mean(wins)),
        }

    m_fix = eval_metric("fixed")
    m_vol = eval_metric("vol")
    m_ana = eval_metric("analog")

    return {
        "asset": aid,
        "fix_sh": m_fix["sharpe"], "fix_cagr": m_fix["cagr"], "fix_mdd": m_fix["mdd"], "fix_win": m_fix["win"],
        "vol_sh": m_vol["sharpe"], "vol_cagr": m_vol["cagr"], "vol_mdd": m_vol["mdd"], "vol_win": m_vol["win"],
        "ana_sh": m_ana["sharpe"], "ana_cagr": m_ana["cagr"], "ana_mdd": m_ana["mdd"], "ana_win": m_ana["win"],
    }


def main():
    print("=" * 100)
    print("IDEA 8: DYNAMIC ANALOG RANGE STOPS VS FIXED & VOLATILITY BRACKETS")
    print("Testing 2016-present causal walk-forward across all 9 assets")
    print("=" * 100)

    t0 = time.time()
    results = []
    for aid in ASSETS:
        res = run_experiment_for_asset(aid)
        results.append(res)
        print(f"Asset: {aid:8s} | "
              f"Fixed (6%/3%): Sh {res['fix_sh']:+4.2f}, CAGR {res['fix_cagr']:+5.1f}%, MDD {res['fix_mdd']:4.1f}% | "
              f"Vol Bracket: Sh {res['vol_sh']:+4.2f}, CAGR {res['vol_cagr']:+5.1f}%, MDD {res['vol_mdd']:4.1f}% | "
              f"Analog Range: Sh {res['ana_sh']:+4.2f}, CAGR {res['ana_cagr']:+5.1f}%, MDD {res['ana_mdd']:4.1f}%")

    df_sum = pd.DataFrame(results)
    print("-" * 100)
    print(f"AVERAGE  | "
          f"Fixed (6%/3%): Sh {df_sum['fix_sh'].mean():+4.2f}, CAGR {df_sum['fix_cagr'].mean():+5.1f}%, MDD {df_sum['fix_mdd'].mean():4.1f}% | "
          f"Vol Bracket: Sh {df_sum['vol_sh'].mean():+4.2f}, CAGR {df_sum['vol_cagr'].mean():+5.1f}%, MDD {df_sum['vol_mdd'].mean():4.1f}% | "
          f"Analog Range: Sh {df_sum['ana_sh'].mean():+4.2f}, CAGR {df_sum['ana_cagr'].mean():+5.1f}%, MDD {df_sum['ana_mdd'].mean():4.1f}%")
    print("=" * 100)
    print(f"Run completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
