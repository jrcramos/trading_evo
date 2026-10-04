# Research script: Idea 22 - Risk Parity Portfolio with Dynamic Analog Range Stops
# Combines:
# 1. Cross-Asset Risk Parity Allocation (Idea 21: Inverse 63-day Volatility)
# 2. Macro Trend Governance (Close > SMA200)
# 3. Individual Asset Dynamic Analog Range Stops (Idea 8: P15 of Analog Adverse Excursion)
# If an asset drops to its analog stop level during the 21-bar cycle, its weight is shifted to Cash.
# Evaluated walk-forward 2016-present across all 9 assets.

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.timesfm_backtest import ASSETS, parse_dates, MATLAB_DATA_DIR

TEST_START = pd.Timestamp("2016-01-01")
REBALANCE_DAYS = 21  # 21-bar holding cycle
L = 28
K = 15
SEP = 14
ROUNDTRIP_COST = 0.0010


def load_all_data():
    dfs = {}
    for aid in ASSETS:
        path = Path(MATLAB_DATA_DIR) / f"{aid}_1d.csv"
        if aid in ("BTC", "BTCUSDT") and (Path(MATLAB_DATA_DIR) / "BTCUSDT_1d.csv").exists():
            path = Path(MATLAB_DATA_DIR) / "BTCUSDT_1d.csv"
        df = pd.read_csv(path)
        df.index = parse_dates(df.iloc[:, 0])
        df = df[~df.index.isna()].sort_index()
        df = df[~df.index.duplicated(keep="last")]
        dfs[aid] = df
    return dfs


def main():
    print("=" * 95)
    print("IDEA 22: RISK PARITY PORTFOLIO WITH DYNAMIC ANALOG RANGE STOPS BENCHMARK")
    print("Combining Multi-Asset Risk Parity + SMA200 Trend Filter + Analog Range Stop Circuit Breakers")
    print("Comparison: Equal-Weight BnH vs Risk-Parity + Trend vs RP + Trend + Analog Stops (2016-present)")
    print("=" * 95)

    t0 = time.time()
    raw_dfs = load_all_data()
    
    # Common date index
    common_dates = None
    for aid in ASSETS:
        idx = raw_dfs[aid].index
        common_dates = idx if common_dates is None else common_dates.intersection(idx)
    common_dates = common_dates.sort_values()

    # Build aligned arrays
    closes = pd.DataFrame({aid: raw_dfs[aid].loc[common_dates, "Close"] for aid in ASSETS}).ffill()
    highs = pd.DataFrame({aid: raw_dfs[aid].loc[common_dates, "High"] for aid in ASSETS}).ffill()
    lows = pd.DataFrame({aid: raw_dfs[aid].loc[common_dates, "Low"] for aid in ASSETS}).ffill()

    dates = closes.index
    N, M = closes.shape

    # Trailing 63-day volatility and SMA200
    rets = np.log(closes).diff().fillna(0.0)
    vol63 = rets.rolling(63, min_periods=21).std().fillna(0.02) * np.sqrt(252.0)
    sma200 = closes.rolling(200, min_periods=200).mean()

    # Precompute analogs' P15 MAE stops for each asset
    analog_stops = pd.DataFrame(np.full((N, M), 0.05), index=dates, columns=ASSETS)

    for a_idx, aid in enumerate(ASSETS):
        p_arr = closes[aid].values
        low_arr = lows[aid].values
        lp = np.log(p_arr)
        W = np.lib.stride_tricks.sliding_window_view(lp, L)
        R = rankdata(W, axis=1).astype(np.float32)
        R -= R.mean(axis=1, keepdims=True)
        R /= (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)

        mae = np.full(N, np.nan)
        for i in range(N - REBALANCE_DAYS):
            mae[i] = (np.min(low_arr[i + 1 : i + REBALANCE_DAYS + 1]) - p_arr[i]) / p_arr[i]

        for t in range(max(L, 200) + 252, N - REBALANCE_DAYS, REBALANCE_DAYS):
            max_cand_end = t - REBALANCE_DAYS
            cand_R = R[: max_cand_end - L + 2]
            cand_ends = np.arange(L - 1, max_cand_end + 1)
            sims = cand_R @ R[t - L + 1]
            order = np.argsort(-sims)
            chosen = []
            for o in order:
                end_idx = cand_ends[o]
                if all(abs(end_idx - ex) >= SEP for ex in chosen):
                    chosen.append(end_idx)
                    if len(chosen) == K:
                        break
            a_maes = np.abs(mae[chosen])
            sl_drop = np.clip(float(np.percentile(a_maes, 85)), 0.02, 0.15)
            # Propagate for the 21 bars of this cycle
            analog_stops.iloc[t : t + REBALANCE_DAYS, a_idx] = sl_drop

    test_mask = (dates >= TEST_START) & (np.arange(N) >= max(L, 200) + 252)
    test_indices = np.where(test_mask)[0]

    # Daily simulation
    p_ew = []
    p_rpt = []
    p_rpt_stops = []
    daily_dates = []

    current_w_ew = np.ones(M) / M
    current_w_rpt = np.ones(M) / M
    current_w_stops = np.ones(M) / M
    entry_prices = closes.iloc[test_indices[0]].values.copy()
    is_stopped_out = np.zeros(M, dtype=bool)

    for i, t in enumerate(test_indices):
        bar_date = dates[t]
        c_p = closes.iloc[t].values
        prev_p = closes.iloc[t - 1].values
        d_low = lows.iloc[t].values
        d_ret = (c_p - prev_p) / prev_p

        # Rebalance every 21 bars
        if i % REBALANCE_DAYS == 0:
            current_w_ew = np.ones(M) / M
            entry_prices = prev_p.copy()
            is_stopped_out = np.zeros(M, dtype=bool)

            # Risk Parity weights
            curr_vols = vol63.iloc[t - 1].values
            inv_vols = 1.0 / np.maximum(curr_vols, 0.01)
            base_rp_w = inv_vols / np.sum(inv_vols)

            # Trend filter
            is_above = (prev_p > sma200.iloc[t - 1].values).astype(float)
            current_w_rpt = base_rp_w * is_above
            current_w_stops = current_w_rpt.copy()

        # Check stops for Idea 22
        active_returns_stops = np.zeros(M)
        for a in range(M):
            if current_w_stops[a] > 0 and not is_stopped_out[a]:
                sl_drop = analog_stops.iloc[t, a]
                sl_level = entry_prices[a] * (1.0 - sl_drop)
                if d_low[a] <= sl_level:
                    # Stopped out at stop level
                    active_returns_stops[a] = -sl_drop - ROUNDTRIP_COST
                    is_stopped_out[a] = True
                    current_w_stops[a] = 0.0  # cash for rest of cycle
                else:
                    active_returns_stops[a] = d_ret[a]
            else:
                active_returns_stops[a] = 0.0

        r_ew = np.sum(current_w_ew * d_ret)
        r_rpt = np.sum(current_w_rpt * d_ret)
        r_rpt_stops = np.sum(active_returns_stops)

        p_ew.append(r_ew)
        p_rpt.append(r_rpt)
        p_rpt_stops.append(r_rpt_stops)
        daily_dates.append(bar_date)

    df_res = pd.DataFrame({
        "date": daily_dates,
        "ew": p_ew,
        "rpt": p_rpt,
        "rpt_stops": p_rpt_stops,
    })

    years = (dates[test_indices[-1]] - dates[test_indices[0]]).days / 365.25

    def get_portfolio_metrics(col):
        r = df_res[col].values
        cum = np.cumprod(1.0 + r)
        cagr = (cum[-1] ** (1.0 / years) - 1.0) * 100.0
        peaks = np.maximum.accumulate(cum)
        mdd = np.min((cum - peaks) / peaks) * 100.0
        daily_sharpe = (np.mean(r) / np.std(r)) * np.sqrt(252.0)
        return {
            "cagr": round(cagr, 1),
            "sharpe": round(daily_sharpe, 2),
            "mdd": round(abs(mdd), 1),
        }

    m_ew = get_portfolio_metrics("ew")
    m_rpt = get_portfolio_metrics("rpt")
    m_stops = get_portfolio_metrics("rpt_stops")

    print(f"Equal-Weight BnH         | Sharpe: {m_ew['sharpe']:4.2f} | CAGR: {m_ew['cagr']:5.1f}% | MDD: {m_ew['mdd']:4.1f}%")
    print(f"RP + Trend (Idea 21)     | Sharpe: {m_rpt['sharpe']:4.2f} | CAGR: {m_rpt['cagr']:5.1f}% | MDD: {m_rpt['mdd']:4.1f}%")
    print(f"RP + Trend + Analog Stops| Sharpe: {m_stops['sharpe']:4.2f} | CAGR: {m_stops['cagr']:5.1f}% | MDD: {m_stops['mdd']:4.1f}%")
    print("=" * 95)
    print(f"Run completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
