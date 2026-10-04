# Research script: Idea 11 - TimesFM AI Consensus Confirmation & Conflict Sizing
# Evaluates whether requiring Google TimesFM 3.0 (512-bar context) agreement
# or halving position size on conflict improves the Long/Flat Sharpe ratio and CAGR.

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.timesfm_backtest import ASSETS, load_closes, parse_dates, MATLAB_DATA_DIR

H = 21           # 21-bar forecast horizon
L = 28           # 28-bar lookback window
K = 10           # top 10 analogs
SEP = 14         # 14-bar separation
ROUNDTRIP_COST = 0.0016


def run_timesfm_experiment_for_asset(aid: str):
    s = load_closes(aid)
    dates = s.index
    p = s.values.astype(float)
    N = len(p)

    # Load TimesFM OOS predictions
    tfm_path = Path(MATLAB_DATA_DIR) / f"{aid}_timesfm_oos.csv"
    if not tfm_path.exists():
        return None

    df_tfm = pd.read_csv(tfm_path)
    df_tfm["date"] = parse_dates(df_tfm["date"])
    # Filter to 512 context (the institutional benchmark recommended in playbook)
    df_tfm_512 = df_tfm[df_tfm["context"] == 512].set_index("date").sort_index()
    if df_tfm_512.empty:
        df_tfm_512 = df_tfm[df_tfm["context"] == 128].set_index("date").sort_index()

    # Rank-normalized price windows
    lp = np.log(p)
    W = np.lib.stride_tricks.sliding_window_view(lp, L)
    R = rankdata(W, axis=1).astype(np.float32)
    R -= R.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(R, axis=1, keepdims=True) + 1e-9
    R /= norm

    fwd = np.full(N, np.nan)
    fwd[: N - H] = (p[H:] - p[:-H]) / p[:-H]

    common_dates = df_tfm_512.index.intersection(dates)
    if len(common_dates) < 50:
        return None

    signals_knn = []
    signals_tfm = []
    fwd_rets = []
    trade_dates = []

    for d in common_dates:
        t = dates.get_loc(d)
        if isinstance(t, slice): t = t.start
        if t < L + 252 or t >= N - H:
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

        med_fwd = np.median(fwd[chosen])
        knn_call = 1 if med_fwd >= 0 else 0

        # TimesFM call
        tfm_ret = float(df_tfm_512.loc[d, "tfm_ret_pct"])
        tfm_call = 1 if tfm_ret > 0 else 0

        signals_knn.append(knn_call)
        signals_tfm.append(tfm_call)
        fwd_rets.append(fwd[t])
        trade_dates.append(d)

    df = pd.DataFrame({
        "date": trade_dates,
        "knn": signals_knn,
        "tfm": signals_tfm,
        "ret_21": fwd_rets,
    })

    # Strategy exposures:
    # 1. Base Long/Flat: 1 if knn==1 else 0
    df["pos_base"] = df["knn"]
    # 2. Strict Agreement (Gated): 1 if knn==1 and tfm==1 else 0
    df["pos_strict"] = np.where((df["knn"] == 1) & (df["tfm"] == 1), 1.0, 0.0)
    # 3. Soft Conflict Sizing: 1.0 if both agree, 0.5 if conflict, 0 if knn says flat
    df["pos_soft"] = np.where(df["knn"] == 1, np.where(df["tfm"] == 1, 1.0, 0.5), 0.0)

    def eval_col(col):
        sharpes, cagrs, mdds, expos = [], [], [], []
        # Stride of 3 because TimesFM OOS was generated every 3rd bar
        # Group into non-overlapping 21-bar windows (7 strides per 21 bars)
        for off in range(7):
            sub = df.iloc[off::7]
            if len(sub) < 10:
                continue
            pos = sub[col].values
            raw_ret = pos * sub["ret_21"].values
            costs = np.where(pos != 0, ROUNDTRIP_COST, 0.0)
            net_ret = raw_ret - costs

            eq = np.cumprod(1.0 + net_ret)
            years = (sub["date"].iloc[-1] - sub["date"].iloc[0]).days / 365.25
            cagr = (eq[-1] ** (1.0 / max(1e-3, years)) - 1.0) * 100.0 if eq[-1] > 0 else -100.0

            peak = np.maximum.accumulate(eq)
            dd = (eq - peak) / peak
            mdd = abs(np.min(dd)) * 100.0

            trades_per_year = 252.0 / H
            sharpe = (np.mean(net_ret) / (np.std(net_ret) + 1e-9)) * np.sqrt(trades_per_year)

            sharpes.append(sharpe)
            cagrs.append(cagr)
            mdds.append(mdd)
            expos.append(np.mean(pos) * 100.0)

        return {
            "sharpe": float(np.mean(sharpes)),
            "cagr": float(np.mean(cagrs)),
            "mdd": float(np.mean(mdds)),
            "expo": float(np.mean(expos)),
        }

    m_base = eval_col("pos_base")
    m_strict = eval_col("pos_strict")
    m_soft = eval_col("pos_soft")

    return {
        "asset": aid,
        "base_sh": round(m_base["sharpe"], 2), "base_cagr": round(m_base["cagr"], 1), "base_mdd": round(m_base["mdd"], 1),
        "strict_sh": round(m_strict["sharpe"], 2), "strict_cagr": round(m_strict["cagr"], 1), "strict_mdd": round(m_strict["mdd"], 1),
        "soft_sh": round(m_soft["sharpe"], 2), "soft_cagr": round(m_soft["cagr"], 1), "soft_mdd": round(m_soft["mdd"], 1),
    }


def main():
    print("=" * 105)
    print("IDEA 11: TIMESFM AI CONSENSUS CONFIRMATION & CONFLICT SIZING BENCHMARK")
    print("Evaluating TimesFM 512-context walk-forward agreement across all assets")
    print("=" * 105)

    t0 = time.time()
    results = []
    for aid in ASSETS:
        res = run_timesfm_experiment_for_asset(aid)
        if res:
            results.append(res)
            print(f"Asset: {aid:8s} | "
                  f"Base L/F: Sh {res['base_sh']:+4.2f}, CAGR {res['base_cagr']:+5.1f}%, MDD {res['base_mdd']:4.1f}% | "
                  f"Strict Agree: Sh {res['strict_sh']:+4.2f}, CAGR {res['strict_cagr']:+5.1f}%, MDD {res['strict_mdd']:4.1f}% | "
                  f"Soft Conflict: Sh {res['soft_sh']:+4.2f}, CAGR {res['soft_cagr']:+5.1f}%, MDD {res['soft_mdd']:4.1f}%")

    df_sum = pd.DataFrame(results)
    print("-" * 105)
    print(f"AVERAGE  | "
          f"Base L/F: Sh {df_sum['base_sh'].mean():+4.2f}, CAGR {df_sum['base_cagr'].mean():+5.1f}%, MDD {df_sum['base_mdd'].mean():4.1f}% | "
          f"Strict Agree: Sh {df_sum['strict_sh'].mean():+4.2f}, CAGR {df_sum['strict_cagr'].mean():+5.1f}%, MDD {df_sum['strict_mdd'].mean():4.1f}% | "
          f"Soft Conflict: Sh {df_sum['soft_sh'].mean():+4.2f}, CAGR {df_sum['soft_cagr'].mean():+5.1f}%, MDD {df_sum['soft_mdd'].mean():4.1f}%")
    print("=" * 105)
    print(f"Run completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
