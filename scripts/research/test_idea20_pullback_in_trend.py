# Research script: Idea 20 - Multi-Timeframe Pullback Entries inside Macro Trend
# Evaluates whether decoupling Macro Trend from Micro Entry Timing improves trade expectancy:
# Macro Condition: Close > SMA200 and KNN Analog Vote >= 0 (captures secular drift).
# Micro Condition: Enter only on local mean-reversion pullbacks (RSI(2) < 30 or 3-day drop < -0.5 sigma).
# Comparison: Buy-and-Hold vs Shipped Base (Any Bar Entry) vs Pullback Dip Entry.
# Walk-forward 2016-present across all 9 assets.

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


def compute_rsi(p: np.ndarray, period: int = 2) -> np.ndarray:
    diff = np.diff(p)
    gains = np.maximum(diff, 0.0)
    losses = np.maximum(-diff, 0.0)
    
    rsi = np.full(len(p), 50.0)
    if len(p) <= period:
        return rsi

    avg_gain = pd.Series(gains).rolling(period, min_periods=period).mean().values
    avg_loss = pd.Series(losses).rolling(period, min_periods=period).mean().values

    rs = avg_gain / np.maximum(avg_loss, 1e-9)
    rsi[1:] = 100.0 - (100.0 / (1.0 + rs))
    return np.nan_to_num(rsi, nan=50.0)


def run_pullback_experiment_for_asset(aid: str):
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

    # 200-day trend
    sma200 = pd.Series(p).rolling(200, min_periods=200).mean().values

    # 2-period RSI for micro pullback timing
    rsi2 = compute_rsi(p, period=2)

    # 3-day return for momentum dip
    ret3 = np.zeros(N)
    ret3[3:] = (p[3:] - p[:-3]) / p[:-3]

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
    ret_pullback_rsi = []
    ret_pullback_dip = []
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

        # Path simulation
        realized_trade_ret = None
        for d in range(1, H + 1):
            h_bar = highs[t + d]
            l_bar = lows[t + d]
            if l_bar <= sl_price:
                realized_trade_ret = -sl_drop
                break
            elif h_bar >= tp_price:
                realized_trade_ret = +tp_gain
                break
        if realized_trade_ret is None:
            realized_trade_ret = raw_bnh_ret
        realized_trade_ret -= ROUNDTRIP_COST

        # Policy Gate: Long/Flat + Macro Trend Filter
        is_uptrend = p[t] > sma200[t]
        is_macro_long = (med_fwd >= 0) and is_uptrend

        # Micro Timing Conditions:
        # Pullback 1: RSI(2) < 30
        is_rsi_pullback = is_macro_long and (rsi2[t] < 35.0)
        # Pullback 2: 3-day drop < -1.0%
        is_dip_pullback = is_macro_long and (ret3[t] < -0.01)

        ret_bnh.append(raw_bnh_ret)

        # 1. Base Shipped Model (enters on any bar where macro is long)
        ret_base.append(realized_trade_ret if is_macro_long else 0.0)

        # 2. Pullback RSI Entry
        ret_pullback_rsi.append(realized_trade_ret if is_rsi_pullback else 0.0)

        # 3. Pullback 3-Day Dip Entry
        ret_pullback_dip.append(realized_trade_ret if is_dip_pullback else 0.0)

        trade_dates.append(dates[t])

    df_res = pd.DataFrame({
        "date": trade_dates,
        "bnh": ret_bnh,
        "base": ret_base,
        "pb_rsi": ret_pullback_rsi,
        "pb_dip": ret_pullback_dip,
    })

    def evaluate_series(col):
        sharpes, cagrs, mdds, expos = [], [], [], []
        years = (dates[test_indices[-1]] - dates[test_indices[0]]).days / 365.25

        for off in range(H):
            sub = df_res.iloc[off::H]
            r = sub[col].values
            if len(r) == 0:
                continue

            expos.append((r != 0.0).mean() * 100.0)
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
            "exposure": float(np.mean(expos)),
        }

    m_bnh = evaluate_series("bnh")
    m_base = evaluate_series("base")
    m_rsi = evaluate_series("pb_rsi")
    m_dip = evaluate_series("pb_dip")

    return {
        "asset": aid,
        "bnh_sharpe": round(m_bnh["sharpe"], 2),
        "bnh_cagr": round(m_bnh["cagr"], 1),
        "base_sharpe": round(m_base["sharpe"], 2),
        "base_cagr": round(m_base["cagr"], 1),
        "base_mdd": round(m_base["mdd"], 1),
        "rsi_sharpe": round(m_rsi["sharpe"], 2),
        "rsi_cagr": round(m_rsi["cagr"], 1),
        "rsi_mdd": round(m_rsi["mdd"], 1),
        "rsi_exp": round(m_rsi["exposure"], 1),
        "dip_sharpe": round(m_dip["sharpe"], 2),
        "dip_cagr": round(m_dip["cagr"], 1),
        "dip_mdd": round(m_dip["mdd"], 1),
        "dip_exp": round(m_dip["exposure"], 1),
    }


def main():
    print("=" * 95)
    print("IDEA 20: MULTI-TIMEFRAME PULLBACK ENTRIES INSIDE MACRO TREND BENCHMARK")
    print("Evaluating Macro Trend (Close > SMA200) + Micro Dip Entry Timing (RSI(2) < 35 or 3d Drop)")
    print("Comparison: Base (Any Bar) vs RSI(2) Dip vs 3-Day Drop Dip (2016-present)")
    print("=" * 95)

    t0 = time.time()
    results = []
    for aid in ASSETS:
        res = run_pullback_experiment_for_asset(aid)
        results.append(res)
        print(f"Asset: {aid:8s} | "
              f"Base: Sh {res['base_sharpe']:4.2f}, CAGR {res['base_cagr']:5.1f}%, MDD {res['base_mdd']:4.1f}% | "
              f"RSI-Dip: Sh {res['rsi_sharpe']:4.2f}, CAGR {res['rsi_cagr']:5.1f}%, MDD {res['rsi_mdd']:4.1f}% (Exp {res['rsi_exp']:4.1f}%) | "
              f"3d-Dip: Sh {res['dip_sharpe']:4.2f}, CAGR {res['dip_cagr']:5.1f}%, MDD {res['dip_mdd']:4.1f}% (Exp {res['dip_exp']:4.1f}%)")

    df_summary = pd.DataFrame(results)
    print("-" * 95)
    print(f"AVERAGE  | "
          f"Base: Sh {df_summary['base_sharpe'].mean():4.2f}, CAGR {df_summary['base_cagr'].mean():5.1f}%, MDD {df_summary['base_mdd'].mean():4.1f}% | "
          f"RSI-Dip: Sh {df_summary['rsi_sharpe'].mean():4.2f}, CAGR {df_summary['rsi_cagr'].mean():5.1f}%, MDD {df_summary['rsi_mdd'].mean():4.1f}% (Exp {df_summary['rsi_exp'].mean():4.1f}%) | "
          f"3d-Dip: Sh {df_summary['dip_sharpe'].mean():4.2f}, CAGR {df_summary['dip_cagr'].mean():5.1f}%, MDD {df_summary['dip_mdd'].mean():4.1f}% (Exp {df_summary['dip_exp'].mean():4.1f}%)")
    print("=" * 95)
    print(f"Run completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
