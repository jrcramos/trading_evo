# Economic evaluation of PCA Blend vs Base KNN vs Buy & Hold across all 9 assets
# Evaluates Long/Flat compounding, Sharpe ratio, CAGR, and Max Drawdown (2016-present).

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.timesfm_backtest import ASSETS, parse_dates, MATLAB_DATA_DIR
from scripts.research.test_idea26_pca_cluster_knn import load_ohlc, compute_full_feature_matrix, H, K, SEP, N_CLUSTERS, N_COMPONENTS, TEST_START


def compute_metrics(ret_series: np.ndarray, dates: pd.DatetimeIndex):
    c = np.cumprod(1.0 + ret_series)
    peak = np.maximum.accumulate(c)
    dd = (c - peak) / peak
    mdd = float(np.min(dd)) * 100.0

    n_years = (dates[-1] - dates[0]).days / 365.25
    cagr = float((c[-1] ** (1.0 / max(n_years, 0.5)) - 1.0) * 100.0) if c[-1] > 0 else -100.0

    trades_per_yr = 252.0 / H
    mean_r = np.mean(ret_series)
    std_r = np.std(ret_series) + 1e-9
    sharpe = float((mean_r / std_r) * np.sqrt(trades_per_yr))

    return {
        "cagr": round(cagr, 1),
        "sharpe": round(sharpe, 2),
        "mdd": round(mdd, 1),
        "final_mult": round(float(c[-1]), 2),
    }


def evaluate_asset(aid: str):
    df = load_ohlc(aid)
    dates = df.index
    p = df["Close"].values.astype(float)
    N = len(p)

    lp = np.log(p)
    W = np.lib.stride_tricks.sliding_window_view(lp, 28)
    R = rankdata(W, axis=1).astype(np.float32)
    R -= R.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(R, axis=1, keepdims=True) + 1e-9
    R /= norm

    X_full = compute_full_feature_matrix(df)

    fwd = np.full(N, np.nan)
    fwd[: N - H] = (p[H:] - p[:-H]) / p[:-H]

    test_mask = (dates >= TEST_START) & (np.arange(N) >= 252) & (np.arange(N) < N - H)
    test_indices = np.where(test_mask)[0]

    # Non-overlapping 21-bar sequence
    step_indices = test_indices[::H]

    ret_hold = []
    ret_base = []
    ret_blend = []
    trade_dates = []

    refit_step = 63
    current_model_bar = -1
    pca_model = None
    kmeans_model = None
    scaler_mean = None
    scaler_std = None
    P_cache = None
    clusters_cache = None

    for t in step_indices:
        max_cand_end = t - H
        if max_cand_end < 150:
            continue

        cand_ends = np.arange(27, max_cand_end + 1)
        realized_ret = fwd[t]

        # 1. Base 28D Spearman KNN
        q_norm = R[t - 27]
        cand_R = R[: max_cand_end - 27 + 1]
        sims_28d = cand_R @ q_norm
        order_28d = np.argsort(-sims_28d)
        chosen_28d = []
        for o in order_28d:
            idx = cand_ends[o]
            if all(abs(idx - ex) >= SEP for ex in chosen_28d):
                chosen_28d.append(idx)
                if len(chosen_28d) == K:
                    break
        pred_base = 1 if np.median(fwd[chosen_28d]) >= 0 else 0  # Long / Flat

        # 2. PCA Blend
        if current_model_bar < 0 or (t - current_model_bar >= refit_step):
            current_model_bar = t
            X_train = X_full[cand_ends]
            scaler_mean = np.mean(X_train, axis=0)
            scaler_std = np.std(X_train, axis=0) + 1e-6
            X_train_norm = (X_train - scaler_mean) / scaler_std

            pca_model = PCA(n_components=N_COMPONENTS, random_state=42)
            P_train = pca_model.fit_transform(X_train_norm)
            kmeans_model = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=5)
            clusters_train = kmeans_model.fit_predict(P_train)

            P_cache = P_train
            clusters_cache = clusters_train

        n_avail = min(len(cand_ends), len(P_cache))
        sub_cands = cand_ends[:n_avail]
        sub_P = P_cache[:n_avail]
        sub_clusters = clusters_cache[:n_avail]
        sub_fwds = fwd[sub_cands]

        q_norm_feat = (X_full[t] - scaler_mean) / scaler_std
        q_P = pca_model.transform(q_norm_feat.reshape(1, -1))[0]
        q_cluster = kmeans_model.predict(q_P.reshape(1, -1))[0]

        dists_pca = np.sum((sub_P - q_P) ** 2, axis=1)
        order_global = np.argsort(dists_pca)
        chosen_global = []
        for o in order_global:
            idx = sub_cands[o]
            if all(abs(idx - ex) >= SEP for ex in chosen_global):
                chosen_global.append(idx)
                if len(chosen_global) == K:
                    break

        same_cluster_mask = (sub_clusters == q_cluster)
        cl_fwds = sub_fwds[same_cluster_mask] if np.sum(same_cluster_mask) >= 10 else sub_fwds
        cl_mean = np.mean(cl_fwds) if len(cl_fwds) > 0 else 0.0
        knn_mean = np.mean(fwd[chosen_global])
        blended_exp = 0.5 * cl_mean + 0.5 * knn_mean
        pred_blend = 1 if blended_exp >= 0 else 0  # Long / Flat

        # Returns (0 if Flat, realized_ret if Long)
        ret_hold.append(realized_ret)
        ret_base.append(realized_ret if pred_base == 1 else 0.0)
        ret_blend.append(realized_ret if pred_blend == 1 else 0.0)
        trade_dates.append(dates[t])

    dates_idx = pd.DatetimeIndex(trade_dates)
    m_hold = compute_metrics(np.array(ret_hold), dates_idx)
    m_base = compute_metrics(np.array(ret_base), dates_idx)
    m_blend = compute_metrics(np.array(ret_blend), dates_idx)

    exp_base = round(float(np.mean([1 if r != 0.0 else 0 for r in ret_base])) * 100.0, 1)
    exp_blend = round(float(np.mean([1 if r != 0.0 else 0 for r in ret_blend])) * 100.0, 1)

    return {
        "asset": aid,
        "hold_cagr": m_hold["cagr"],
        "hold_sharpe": m_hold["sharpe"],
        "hold_mdd": m_hold["mdd"],
        "base_cagr": m_base["cagr"],
        "base_sharpe": m_base["sharpe"],
        "base_mdd": m_base["mdd"],
        "base_exp": exp_base,
        "blend_cagr": m_blend["cagr"],
        "blend_sharpe": m_blend["sharpe"],
        "blend_mdd": m_blend["mdd"],
        "blend_exp": exp_blend,
    }


def main():
    print("=" * 115)
    print("ECONOMIC EVALUATION: PCA CLUSTER BLEND vs BASE KNN vs BUY & HOLD (LONG/FLAT)")
    print("Walk-forward 2016-present across all 9 canonical assets")
    print("=" * 115)

    t0 = time.time()
    results = []
    for aid in ASSETS:
        r = evaluate_asset(aid)
        results.append(r)
        print(f"Asset: {aid:8s} | "
              f"Hold: Sh {r['hold_sharpe']:4.2f}, CAGR {r['hold_cagr']:5.1f}%, MDD {r['hold_mdd']:5.1f}% | "
              f"Base: Sh {r['base_sharpe']:4.2f}, CAGR {r['base_cagr']:5.1f}%, MDD {r['base_mdd']:5.1f}% (Exp {r['base_exp']}%) | "
              f"PCA Blend: Sh {r['blend_sharpe']:4.2f}, CAGR {r['blend_cagr']:5.1f}%, MDD {r['blend_mdd']:5.1f}% (Exp {r['blend_exp']}%)")

    df = pd.DataFrame(results)
    print("-" * 115)
    print(f"AVERAGE  | "
          f"Hold: Sh {df['hold_sharpe'].mean():4.2f}, CAGR {df['hold_cagr'].mean():5.1f}%, MDD {df['hold_mdd'].mean():5.1f}% | "
          f"Base: Sh {df['base_sharpe'].mean():4.2f}, CAGR {df['base_cagr'].mean():5.1f}%, MDD {df['base_mdd'].mean():5.1f}% | "
          f"PCA Blend: Sh {df['blend_sharpe'].mean():4.2f}, CAGR {df['blend_cagr'].mean():5.1f}%, MDD {df['blend_mdd'].mean():5.1f}% (Exp {df['blend_exp'].mean():.1f}%)")
    print("=" * 115)
    print(f"Completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
