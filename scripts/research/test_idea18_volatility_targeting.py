# Research script: Idea 18 - Continuous Volatility-Targeted Sizing
# Evaluates Moreira & Muir / Barroso-Santa-Clara Volatility-Managed Portfolios.
# Replaces binary gating with continuous risk-budget scaling:
# w_t = clip(sigma_median / sigma_pred(t), 0.25, 1.50)
# Applied to the production Long/Flat policy + SMA200 Trend Filter + Dynamic Analog Range Stops.
# Walk-forward 2016 to present across all 9 assets.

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


def run_vol_targeting_for_asset(aid: str):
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

    # Trailing 21-bar volatility (annualized horizon)
    ret1 = np.zeros(N)
    ret1[1:] = np.diff(lp)
    vol21_daily = pd.Series(ret1).rolling(21, min_periods=21).std().fillna(0.02).values
    vol_h = vol21_daily * np.sqrt(H)

    # 200-day Simple Moving Average (Macro Trend Filter)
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
    ret_base_shipped = []
    ret_vol_targeted = []
    trade_dates = []

    # Historical baseline median volatility (calculated causally before test window)
    pre_test_vol = vol_h[: test_indices[0]]
    baseline_median_vol = float(np.median(pre_test_vol[~np.isnan(pre_test_vol)]))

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
        sigma = max(0.01, vol_h[t])
        exit_p = p[t + H]
        raw_bnh_ret = (exit_p - entry_p) / entry_p

        # Analogs' forward metrics
        cand_fwds = (p[np.array(chosen) + H] - p[chosen]) / p[chosen]
        analog_maes = np.abs(mae[chosen])
        analog_mfes = mfe[chosen]
        med_fwd = np.median(cand_fwds)

        # Dynamic Analog Range Stops
        sl_drop = np.clip(float(np.percentile(analog_maes, 85)), 0.02, 0.15)
        tp_gain = max(0.02, float(np.percentile(analog_mfes, 75)))
        sl_price = entry_p * (1.0 - sl_drop)
        tp_price = entry_p * (1.0 + tp_gain)

        # Path simulation for the trade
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

        # Policy Gate: Long/Flat + Macro Trend Filter (Close > SMA200)
        is_uptrend = p[t] > sma200[t]
        is_long = (med_fwd >= 0) and is_uptrend

        # 1. Buy-and-Hold
        ret_bnh.append(raw_bnh_ret)

        # 2. Base Shipped Model (1.0x constant weight when active)
        if is_long:
            ret_base_shipped.append(realized_trade_ret)
        else:
            ret_base_shipped.append(0.0)

        # 3. Continuous Volatility-Targeted Sizing:
        # Scale weight inversely with current regime volatility:
        # w_t = clip(median_vol / current_vol, 0.25, 1.50)
        if is_long:
            w_t = np.clip(baseline_median_vol / sigma, 0.25, 1.50)
            ret_vol_targeted.append(w_t * realized_trade_ret)
        else:
            ret_vol_targeted.append(0.0)

        trade_dates.append(dates[t])

    df_res = pd.DataFrame({
        "date": trade_dates,
        "bnh": ret_bnh,
        "base_shipped": ret_base_shipped,
        "vol_targeted": ret_vol_targeted,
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
    m_base = evaluate_series("base_shipped")
    m_vt = evaluate_series("vol_targeted")

    return {
        "asset": aid,
        "bnh_sharpe": round(m_bnh["sharpe"], 2),
        "bnh_cagr": round(m_bnh["cagr"], 1),
        "bnh_mdd": round(m_bnh["mdd"], 1),
        "base_sharpe": round(m_base["sharpe"], 2),
        "base_cagr": round(m_base["cagr"], 1),
        "base_mdd": round(m_base["mdd"], 1),
        "vt_sharpe": round(m_vt["sharpe"], 2),
        "vt_cagr": round(m_vt["cagr"], 1),
        "vt_mdd": round(m_vt["mdd"], 1),
        "diff_sharpe": round(m_vt["sharpe"] - m_base["sharpe"], 2),
        "diff_cagr": round(m_vt["cagr"] - m_base["cagr"], 1),
    }


def main():
    print("=" * 95)
    print("IDEA 18: CONTINUOUS VOLATILITY-TARGETED SIZING BENCHMARK")
    print("Scaling weight w_t = clip(sigma_median / sigma_pred, 0.25, 1.50) on Shipped Strategy")
    print("Comparison: Buy-and-Hold vs Shipped Base (1.0x) vs Vol-Targeted Sizing (2016-present)")
    print("=" * 95)

    t0 = time.time()
    results = []
    for aid in ASSETS:
        res = run_vol_targeting_for_asset(aid)
        results.append(res)
        print(f"Asset: {aid:8s} | "
              f"BnH: Sh {res['bnh_sharpe']:4.2f}, CAGR {res['bnh_cagr']:5.1f}%, MDD {res['bnh_mdd']:4.1f}% | "
              f"Base: Sh {res['base_sharpe']:4.2f}, CAGR {res['base_cagr']:5.1f}%, MDD {res['base_mdd']:4.1f}% | "
              f"Vol-Tgt: Sh {res['vt_sharpe']:4.2f} ({res['diff_sharpe']:+4.2f}), CAGR {res['vt_cagr']:5.1f}% ({res['diff_cagr']:+5.1f}%), MDD {res['vt_mdd']:4.1f}%")

    df_summary = pd.DataFrame(results)
    print("-" * 95)
    print(f"AVERAGE  | "
          f"BnH: Sh {df_summary['bnh_sharpe'].mean():4.2f}, CAGR {df_summary['bnh_cagr'].mean():5.1f}%, MDD {df_summary['bnh_mdd'].mean():4.1f}% | "
          f"Base: Sh {df_summary['base_sharpe'].mean():4.2f}, CAGR {df_summary['base_cagr'].mean():5.1f}%, MDD {df_summary['base_mdd'].mean():4.1f}% | "
          f"Vol-Tgt: Sh {df_summary['vt_sharpe'].mean():4.2f} ({df_summary['diff_sharpe'].mean():+4.2f}), CAGR {df_summary['vt_cagr'].mean():5.1f}% ({df_summary['diff_cagr'].mean():+5.1f}%), MDD {df_summary['vt_mdd'].mean():4.1f}%")
    print("=" * 95)
    print(f"Run completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
