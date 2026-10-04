# Research script: Idea 19 - Time-Decay & Progress Expiry (Dynamic Trade Horizon)
# Tests whether cutting stalled/underwater trades early (at bar 7 of 21)
# improves Sharpe ratio, CAGR, and capital efficiency vs rigid 21-bar holding.
# Rule A: If P(t+7) < Entry Price, exit immediately at bar t+7.
# Rule B: If P(t+7) < Entry Price, ratchet stop to breakeven (Entry Price).
# Evaluated across all 9 assets, walk-forward 2016 to present.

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
CHECK_BAR = 7    # Bar 7 progress check (1/3 of horizon)
L = 28           # 28-bar lookback window
K = 15           # top 15 analogs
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


def run_progress_expiry_for_asset(aid: str):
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

    sma200 = pd.Series(p).rolling(200, min_periods=200).mean().values

    # Precompute per-bar forward MFE and MAE
    mfe = np.full(N, np.nan)
    mae = np.full(N, np.nan)
    for i in range(N - H):
        mfe[i] = (np.max(highs[i + 1 : i + H + 1]) - p[i]) / p[i]
        mae[i] = (np.min(lows[i + 1 : i + H + 1]) - p[i]) / p[i]

    test_mask = (dates >= TEST_START) & (np.arange(N) >= max(L, 200) + 252) & (np.arange(N) < N - H)
    test_indices = np.where(test_mask)[0]

    ret_bnh = []
    ret_base = []
    ret_early_exit = []
    ret_be_ratchet = []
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

        entry_p = p[t]
        exit_p = p[t + H]
        raw_bnh_ret = (exit_p - entry_p) / entry_p

        cand_fwds = (p[np.array(chosen) + H] - p[chosen]) / p[chosen]
        analog_maes = np.abs(mae[chosen])
        analog_mfes = mfe[chosen]
        med_fwd = np.median(cand_fwds)

        # Dynamic Analog Range Stops
        sl_drop = np.clip(float(np.percentile(analog_maes, 85)), 0.02, 0.15)
        tp_gain = max(0.02, float(np.percentile(analog_mfes, 75)))
        sl_price = entry_p * (1.0 - sl_drop)
        tp_price = entry_p * (1.0 + tp_gain)

        is_uptrend = p[t] > sma200[t]
        is_long = (med_fwd >= 0) and is_uptrend

        # Buy-and-Hold
        ret_bnh.append(raw_bnh_ret)

        if not is_long:
            ret_base.append(0.0)
            ret_early_exit.append(0.0)
            ret_be_ratchet.append(0.0)
            trade_dates.append(dates[t])
            continue

        # 1. Base Shipped Path Simulation (21 bars)
        r_base = None
        for d in range(1, H + 1):
            h_bar = highs[t + d]
            l_bar = lows[t + d]
            if l_bar <= sl_price:
                r_base = -sl_drop
                break
            elif h_bar >= tp_price:
                r_base = +tp_gain
                break
        if r_base is None:
            r_base = raw_bnh_ret
        ret_base.append(r_base - ROUNDTRIP_COST)

        # 2. Rule A: Early Exit at Bar 7 if underwater
        r_early = None
        for d in range(1, H + 1):
            h_bar = highs[t + d]
            l_bar = lows[t + d]
            if l_bar <= sl_price:
                r_early = -sl_drop
                break
            elif h_bar >= tp_price:
                r_early = +tp_gain
                break
            # Check progress at bar 7
            if d == CHECK_BAR and p[t + d] < entry_p:
                r_early = (p[t + d] - entry_p) / entry_p
                break
        if r_early is None:
            r_early = raw_bnh_ret
        ret_early_exit.append(r_early - ROUNDTRIP_COST)

        # 3. Rule B: Breakeven Limit Exit if underwater at Bar 7
        # If at bar 7 price is underwater, set target to entry_p (scratch trade if it recovers), stop stays at sl_price
        r_be = None
        target_p = tp_price
        for d in range(1, H + 1):
            h_bar = highs[t + d]
            l_bar = lows[t + d]
            if l_bar <= sl_price:
                r_be = -sl_drop
                break
            elif h_bar >= target_p:
                r_be = (target_p - entry_p) / entry_p
                break
            # At bar 7, if underwater, lower the target to breakeven (entry_p) to scratch the trade on any bounce
            if d == CHECK_BAR and p[t + d] < entry_p:
                target_p = entry_p
        if r_be is None:
            r_be = raw_bnh_ret
        ret_be_ratchet.append(r_be - ROUNDTRIP_COST)

        trade_dates.append(dates[t])

    df_res = pd.DataFrame({
        "date": trade_dates,
        "bnh": ret_bnh,
        "base": ret_base,
        "early_exit": ret_early_exit,
        "be_ratchet": ret_be_ratchet,
    })

    def evaluate_series(col):
        sharpes, cagrs, mdds = [], [], []
        years = (dates[test_indices[-1]] - dates[test_indices[0]]).days / 365.25

        for off in range(H):
            sub = df_res.iloc[off::H]
            r = sub[col].values
            if len(r) == 0:
                continue

            cum = np.cumprod(1.0 + r)
            cagr = (cum[-1] ** (1.0 / max(years, 0.5)) - 1.0) * 100.0
            cagrs.append(cagr)

            peaks = np.maximum.accumulate(cum)
            dds = (cum - peaks) / peaks
            mdd = np.min(dds) * 100.0
            mdds.append(abs(mdd))

            if np.std(r) > 1e-6:
                sh = (np.mean(r) / np.std(r)) * np.sqrt(252.0 / H)
            else:
                sh = 0.0
            sharpes.append(sh)

        return {
            "sharpe": float(np.mean(sharpes)),
            "cagr": float(np.mean(cagrs)),
            "mdd": float(np.mean(mdds)),
        }

    m_bnh = evaluate_series("bnh")
    m_base = evaluate_series("base")
    m_early = evaluate_series("early_exit")
    m_be = evaluate_series("be_ratchet")

    return {
        "asset": aid,
        "bnh_sharpe": round(m_bnh["sharpe"], 2),
        "bnh_cagr": round(m_bnh["cagr"], 1),
        "bnh_mdd": round(m_bnh["mdd"], 1),
        "base_sharpe": round(m_base["sharpe"], 2),
        "base_cagr": round(m_base["cagr"], 1),
        "base_mdd": round(m_base["mdd"], 1),
        "early_sharpe": round(m_early["sharpe"], 2),
        "early_cagr": round(m_early["cagr"], 1),
        "early_mdd": round(m_early["mdd"], 1),
        "be_sharpe": round(m_be["sharpe"], 2),
        "be_cagr": round(m_be["cagr"], 1),
        "be_mdd": round(m_be["mdd"], 1),
        "diff_early_sharpe": round(m_early["sharpe"] - m_base["sharpe"], 2),
    }


def main():
    print("=" * 95)
    print("IDEA 19: TIME-DECAY & PROGRESS EXPIRY (DYNAMIC TRADE HORIZON) BENCHMARK")
    print("Evaluating Bar-7 Stalled Progress Checks (Early Exit vs Breakeven Ratchet)")
    print("Comparison: Buy-and-Hold vs Shipped Base vs Early-Exit vs BE-Ratchet (2016-present)")
    print("=" * 95)

    t0 = time.time()
    results = []
    for aid in ASSETS:
        res = run_progress_expiry_for_asset(aid)
        results.append(res)
        print(f"Asset: {aid:8s} | "
              f"Base: Sh {res['base_sharpe']:4.2f}, CAGR {res['base_cagr']:5.1f}%, MDD {res['base_mdd']:4.1f}% | "
              f"EarlyExit: Sh {res['early_sharpe']:4.2f} ({res['diff_early_sharpe']:+4.2f}), CAGR {res['early_cagr']:5.1f}%, MDD {res['early_mdd']:4.1f}% | "
              f"BE-Ratch: Sh {res['be_sharpe']:4.2f}, CAGR {res['be_cagr']:5.1f}%, MDD {res['be_mdd']:4.1f}%")

    df_summary = pd.DataFrame(results)
    print("-" * 95)
    print(f"AVERAGE  | "
          f"Base: Sh {df_summary['base_sharpe'].mean():4.2f}, CAGR {df_summary['base_cagr'].mean():5.1f}%, MDD {df_summary['base_mdd'].mean():4.1f}% | "
          f"EarlyExit: Sh {df_summary['early_sharpe'].mean():4.2f} ({df_summary['diff_early_sharpe'].mean():+4.2f}), CAGR {df_summary['early_cagr'].mean():5.1f}%, MDD {df_summary['early_mdd'].mean():4.1f}% | "
          f"BE-Ratch: Sh {df_summary['be_sharpe'].mean():4.2f}, CAGR {df_summary['be_cagr'].mean():5.1f}%, MDD {df_summary['be_mdd'].mean():4.1f}%")
    print("=" * 95)
    print(f"Run completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
