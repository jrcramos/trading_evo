# Research script: Idea 21 - Cross-Asset Risk Parity & Rebalancing Portfolio
# Rather than trading assets in independent silos, evaluates dynamic portfolio allocation across all 9 assets:
# Assets: BTC, ETH, GOLD, GOOGL, JPY_USD, MSTR, NVDA, SP500, BRK_B.
# Rules:
# 1. Equal-Weight Buy-and-Hold Portfolio (1/N rebalanced periodically).
# 2. Inverse-Volatility Risk Parity Portfolio: w_i = (1/sigma_i) / sum(1/sigma_j).
# 3. Dynamic Risk Parity + SMA200 Macro Trend Governance (assets below SMA200 sit in Cash).
# Evaluates Sharpe ratio, CAGR, and Max Drawdown from 2016 to present.

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.timesfm_backtest import ASSETS, parse_dates, MATLAB_DATA_DIR

TEST_START = pd.Timestamp("2016-01-01")
REBALANCE_DAYS = 21  # Rebalance every 21 bars (matches 21-bar horizon)
ROUNDTRIP_COST = 0.0010


def load_all_prices():
    dfs = {}
    for aid in ASSETS:
        path = Path(MATLAB_DATA_DIR) / f"{aid}_1d.csv"
        if aid in ("BTC", "BTCUSDT") and (Path(MATLAB_DATA_DIR) / "BTCUSDT_1d.csv").exists():
            path = Path(MATLAB_DATA_DIR) / "BTCUSDT_1d.csv"
        df = pd.read_csv(path)
        df.index = parse_dates(df.iloc[:, 0])
        df = df[~df.index.isna()].sort_index()
        df = df[~df.index.duplicated(keep="last")]
        dfs[aid] = df["Close"].astype(float)
    
    # Outer align across dates
    p_df = pd.DataFrame(dfs).ffill().dropna()
    return p_df


def main():
    print("=" * 95)
    print("IDEA 21: CROSS-ASSET RISK PARITY & REBALANCING PORTFOLIO BENCHMARK")
    print("Evaluating Multi-Asset Diversification across 9 Assets (BTC, ETH, GOLD, GOOGL, JPY, MSTR, NVDA, SP500, BRK_B)")
    print("Comparison: Equal-Weight BnH vs Risk-Parity vs Trend-Governed Risk Parity (2016-present)")
    print("=" * 95)

    t0 = time.time()
    prices = load_all_prices()
    dates = prices.index
    N, M = prices.shape

    # Trailing 63-day volatility for risk parity
    rets = np.log(prices).diff().fillna(0.0)
    vol63 = rets.rolling(63, min_periods=21).std().fillna(0.02) * np.sqrt(252.0)

    # 200-day moving average for macro trend
    sma200 = prices.rolling(200, min_periods=200).mean()

    test_mask = (dates >= TEST_START) & (np.arange(N) >= 252)
    test_indices = np.where(test_mask)[0]

    # Daily simulation of portfolios
    p_ret_ew = []
    p_ret_rp = []
    p_ret_rp_trend = []
    daily_dates = []

    current_w_ew = np.ones(M) / M
    current_w_rp = np.ones(M) / M
    current_w_rpt = np.ones(M) / M

    for i, t in enumerate(test_indices):
        bar_date = dates[t]
        d_ret = (prices.iloc[t].values - prices.iloc[t - 1].values) / prices.iloc[t - 1].values

        # Rebalance every 21 bars
        if i % REBALANCE_DAYS == 0:
            # 1. Equal-Weight
            current_w_ew = np.ones(M) / M

            # 2. Risk Parity (Inverse Volatility)
            curr_vols = vol63.iloc[t - 1].values
            inv_vols = 1.0 / np.maximum(curr_vols, 0.01)
            current_w_rp = inv_vols / np.sum(inv_vols)

            # 3. Risk Parity + Trend Governance (assets below SMA200 get weight = 0, placed in cash)
            is_above_sma = (prices.iloc[t - 1].values > sma200.iloc[t - 1].values).astype(float)
            w_rpt = current_w_rp * is_above_sma
            # Don't scale up remaining: idle cash stays cash to cut drawdown
            current_w_rpt = w_rpt

        r_ew = np.sum(current_w_ew * d_ret)
        r_rp = np.sum(current_w_rp * d_ret)
        r_rpt = np.sum(current_w_rpt * d_ret)

        p_ret_ew.append(r_ew)
        p_ret_rp.append(r_rp)
        p_ret_rp_trend.append(r_rpt)
        daily_dates.append(bar_date)

    df_res = pd.DataFrame({
        "date": daily_dates,
        "ew": p_ret_ew,
        "rp": p_ret_rp,
        "rp_trend": p_ret_rp_trend,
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
    m_rp = get_portfolio_metrics("rp")
    m_rpt = get_portfolio_metrics("rp_trend")

    print(f"Equal-Weight BnH   | Sharpe: {m_ew['sharpe']:4.2f} | CAGR: {m_ew['cagr']:5.1f}% | MDD: {m_ew['mdd']:4.1f}%")
    print(f"Risk-Parity (1/Vol)| Sharpe: {m_rp['sharpe']:4.2f} | CAGR: {m_rp['cagr']:5.1f}% | MDD: {m_rp['mdd']:4.1f}%")
    print(f"RP + Trend Filter  | Sharpe: {m_rpt['sharpe']:4.2f} | CAGR: {m_rpt['cagr']:5.1f}% | MDD: {m_rpt['mdd']:4.1f}%")
    print("=" * 95)
    print(f"Run completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
