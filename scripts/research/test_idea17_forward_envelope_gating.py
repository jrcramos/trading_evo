# Research script: Idea 17 - Forward Path Envelope Asymmetry Gating
# Rather than predicting terminal 21-bar return sign, extracts the forward path envelope from analogs:
# MFE (Maximum Favorable Excursion) vs MAE (Maximum Adverse Excursion).
# Computes the expected Excursion Asymmetry Ratio: E[MFE] / (E[|MAE|] + eps).
# Policy:
# - If analog envelope shows favorable asymmetry (Ratio >= 1.5 & E[MFE] >= 0.8 sigma): Execute LONG with Dynamic Analog Range Stops.
# - If analog envelope shows adverse or symmetric risk (Ratio < 1.5 or severe MAE danger): GO FLAT (0% exposure).
# Evaluates Sharpe ratio, CAGR, and Max Drawdown vs Shipped KNN Long/Flat and Buy-and-Hold (2016-present).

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


def run_envelope_experiment_for_asset(aid: str):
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

    # Precompute per-bar forward MFE and MAE
    mfe = np.full(N, np.nan)
    mae = np.full(N, np.nan)
    for i in range(N - H):
        mfe[i] = (np.max(highs[i + 1 : i + H + 1]) - p[i]) / p[i]
        mae[i] = (np.min(lows[i + 1 : i + H + 1]) - p[i]) / p[i]

    test_mask = (dates >= TEST_START) & (np.arange(N) >= L + 252) & (np.arange(N) < N - H)
    test_indices = np.where(test_mask)[0]

    ret_bnh = []
    ret_knn_longflat = []
    ret_envelope_gated = []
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
        sigma = max(0.01, vol_h[t])
        exit_p = p[t + H]
        raw_bnh_ret = (exit_p - entry_p) / entry_p

        # Analogs' forward metrics
        cand_fwds = (p[np.array(chosen) + H] - p[chosen]) / p[chosen]
        analog_maes = np.abs(mae[chosen])
        analog_mfes = mfe[chosen]

        med_fwd = np.median(cand_fwds)
        med_mfe = np.median(analog_mfes)
        med_mae = np.median(analog_maes)

        # Excursion Asymmetry Ratio
        asym_ratio = med_mfe / (med_mae + 1e-4)

        # Dynamic Analog Range Stops for active trades
        sl_drop = np.clip(float(np.percentile(analog_maes, 85)), 0.02, 0.15)  # 85th percentile of drop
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

        # Policy 1: Always Long Buy-and-Hold
        ret_bnh.append(raw_bnh_ret)

        # Policy 2: Shipped KNN Long/Flat (trades whenever median analog return >= 0)
        if med_fwd >= 0:
            ret_knn_longflat.append(realized_trade_ret)
        else:
            ret_knn_longflat.append(0.0)

        # Policy 3: Envelope Asymmetry Gated
        # Trade LONG only if:
        # 1. Directional analog vote is non-negative (med_fwd >= 0)
        # 2. Excursion Asymmetry Ratio is favorable (asym_ratio >= 1.3)
        # 3. Expected favorable excursion is substantial (med_mfe >= 0.7 * sigma)
        if (med_fwd >= 0) and (asym_ratio >= 1.3) and (med_mfe >= 0.7 * sigma):
            ret_envelope_gated.append(realized_trade_ret)
        else:
            ret_envelope_gated.append(0.0)

        trade_dates.append(dates[t])

    df_res = pd.DataFrame({
        "date": trade_dates,
        "bnh": ret_bnh,
        "knn_lf": ret_knn_longflat,
        "envelope_gated": ret_envelope_gated,
    })

    # Thinning across all 21 offsets to calculate annualized performance metrics
    def evaluate_series(col):
        sharpes = []
        cagrs = []
        mdds = []
        exposures = []

        years = (dates[test_indices[-1]] - dates[test_indices[0]]).days / 365.25

        for off in range(H):
            sub = df_res.iloc[off::H]
            r = sub[col].values
            if len(r) == 0:
                continue
            
            # Exposure
            active_mask = (r != 0.0)
            exposures.append(active_mask.mean() * 100.0)

            # Cumulative compounding
            cum = np.cumprod(1.0 + r)
            cagr = (cum[-1] ** (1.0 / max(years, 0.5)) - 1.0) * 100.0
            cagrs.append(cagr)

            # Max Drawdown
            peaks = np.maximum.accumulate(cum)
            dds = (cum - peaks) / peaks
            mdd = np.min(dds) * 100.0
            mdds.append(abs(mdd))

            # Annualized Sharpe (assuming ~12.2 trades per year)
            if np.std(r) > 1e-6:
                sh = (np.mean(r) / np.std(r)) * np.sqrt(252.0 / H)
            else:
                sh = 0.0
            sharpes.append(sh)

        return {
            "sharpe": float(np.mean(sharpes)),
            "cagr": float(np.mean(cagrs)),
            "mdd": float(np.mean(mdds)),
            "exposure": float(np.mean(exposures)),
        }

    m_bnh = evaluate_series("bnh")
    m_knn = evaluate_series("knn_lf")
    m_env = evaluate_series("envelope_gated")

    return {
        "asset": aid,
        "bnh_sharpe": round(m_bnh["sharpe"], 2),
        "bnh_cagr": round(m_bnh["cagr"], 1),
        "bnh_mdd": round(m_bnh["mdd"], 1),
        "knn_sharpe": round(m_knn["sharpe"], 2),
        "knn_cagr": round(m_knn["cagr"], 1),
        "knn_mdd": round(m_knn["mdd"], 1),
        "env_sharpe": round(m_env["sharpe"], 2),
        "env_cagr": round(m_env["cagr"], 1),
        "env_mdd": round(m_env["mdd"], 1),
        "env_exposure": round(m_env["exposure"], 1),
    }


def main():
    print("=" * 95)
    print("IDEA 17: FORWARD PATH ENVELOPE ASYMMETRY GATING BENCHMARK")
    print("Evaluating Analog Excursion Asymmetry (MFE/MAE Ratio >= 1.3 & MFE >= 0.7 sigma)")
    print("Comparison: Buy-and-Hold vs Shipped KNN Long/Flat vs Envelope Gated (2016-present)")
    print("=" * 95)

    t0 = time.time()
    results = []
    for aid in ASSETS:
        res = run_envelope_experiment_for_asset(aid)
        results.append(res)
        print(f"Asset: {aid:8s} | "
              f"BnH: Sh {res['bnh_sharpe']:4.2f}, CAGR {res['bnh_cagr']:5.1f}%, MDD {res['bnh_mdd']:4.1f}% | "
              f"KNN-LF: Sh {res['knn_sharpe']:4.2f}, CAGR {res['knn_cagr']:5.1f}%, MDD {res['knn_mdd']:4.1f}% | "
              f"ENV-Gate: Sh {res['env_sharpe']:4.2f}, CAGR {res['env_cagr']:5.1f}%, MDD {res['env_mdd']:4.1f}% (Exp {res['env_exposure']:4.1f}%)")

    df_summary = pd.DataFrame(results)
    print("-" * 95)
    print(f"AVERAGE  | "
          f"BnH: Sh {df_summary['bnh_sharpe'].mean():4.2f}, CAGR {df_summary['bnh_cagr'].mean():5.1f}%, MDD {df_summary['bnh_mdd'].mean():4.1f}% | "
          f"KNN-LF: Sh {df_summary['knn_sharpe'].mean():4.2f}, CAGR {df_summary['knn_cagr'].mean():5.1f}%, MDD {df_summary['knn_mdd'].mean():4.1f}% | "
          f"ENV-Gate: Sh {df_summary['env_sharpe'].mean():4.2f}, CAGR {df_summary['env_cagr'].mean():5.1f}%, MDD {df_summary['env_mdd'].mean():4.1f}% (Exp {df_summary['env_exposure'].mean():4.1f}%)")
    print("=" * 95)
    print(f"Run completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
