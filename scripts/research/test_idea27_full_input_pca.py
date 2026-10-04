# Research script: Idea 27 - PCA on ALL 214 Inputs vs Optimal Features Subset
# Tests whether applying PCA to the entire raw feature matrix (214 dimensions from make_inputs:
# multi-scale EMAs, ROCs, MACD, Stochastics, Williams, CCI, Volatility, Macro yields, DXY, etc.)
# outperforms restricting to the 12 hand-selected "optimal" indicators.
# Evaluated walk-forward 2016-present across all assets with available features.

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.timesfm_backtest import ASSETS, parse_dates, MATLAB_DATA_DIR

FEAT_DIR = ROOT / "scripts" / "research" / "_work" / "feat"
H = 21
K = 15
SEP = 14
TEST_START = pd.Timestamp("2016-01-01")

# MATLAB 1-based indices: [22, 24, 39, 52, 56, 67, 70, 74, 78, 87, 140, 149]
OPT_INDICES_0BASED = [21, 23, 38, 51, 55, 66, 69, 73, 77, 86, 139, 148]


def run_full_pca_for_asset(aid: str):
    feat_path = FEAT_DIR / f"{aid}_feat.mat"
    if not feat_path.exists():
        return None

    mat = sio.loadmat(str(feat_path))
    X_raw = mat["X_raw"].astype(np.float32)       # (Nr, 214)
    close_px = mat["close_px"].flatten().astype(float)
    start_price = int(mat["start_price"][0][0])
    Nr, n_feats = X_raw.shape

    # Load dates from CSV
    csv_path = Path(MATLAB_DATA_DIR) / f"{aid}_1d.csv"
    if aid in ("BTC", "BTCUSDT") and (Path(MATLAB_DATA_DIR) / "BTCUSDT_1d.csv").exists():
        csv_path = Path(MATLAB_DATA_DIR) / "BTCUSDT_1d.csv"
    df_raw = pd.read_csv(csv_path)
    all_dates = pd.DatetimeIndex(parse_dates(df_raw.iloc[:, 0]))
    # The last MAXBARS if truncated
    if len(all_dates) > len(close_px):
        all_dates = all_dates[-len(close_px):]

    # Map row r of X_raw to bar start_price + r
    dates_X = all_dates[start_price : start_price + Nr]

    # 1. Base 28D Spearman Rank Price Windows
    lp = np.log(np.maximum(close_px, 1e-9))
    W = np.lib.stride_tricks.sliding_window_view(lp, 28)
    R = rankdata(W, axis=1).astype(np.float32)
    R -= R.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(R, axis=1, keepdims=True) + 1e-9
    R /= norm

    # Forward 21-bar return from close_px
    N_close = len(close_px)
    fwd_close = np.full(N_close, np.nan)
    fwd_close[: N_close - H] = (close_px[H:] - close_px[:-H]) / np.maximum(close_px[:-H], 1e-9)

    # Clean X_raw from any invalid values
    X_raw = np.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0)

    # 12 Optimal features
    valid_opt_idx = [i for i in OPT_INDICES_0BASED if i < n_feats]
    X_opt = X_raw[:, valid_opt_idx]

    # Test indices in X_raw rows
    test_mask = (dates_X >= TEST_START) & (np.arange(Nr) >= 252) & (np.arange(Nr) < Nr - H)
    test_rows = np.where(test_mask)[0]

    preds_base_28d = []
    preds_pca_opt = []
    preds_pca_all = []
    preds_pca_all_blend = []
    actual_dir = []
    actual_ret = []
    trade_dates = []

    # Refit every 63 bars causally
    refit_step = 63
    curr_refit_row = -1
    pca_opt_model = None
    pca_all_model = None
    kmeans_all_model = None
    scaler_opt_mu = None; scaler_opt_std = None
    scaler_all_mu = None; scaler_all_std = None
    P_opt_cache = None
    P_all_cache = None
    clusters_all_cache = None

    for r in test_rows:
        bar_idx = start_price + r
        max_cand_row = r - H  # causal embargo
        if max_cand_row < 150:
            continue

        cand_rows = np.arange(27, max_cand_row + 1)
        cand_bars = start_price + cand_rows
        cand_fwds = fwd_close[cand_bars]

        # 1. Base 28D Spearman KNN
        q_norm = R[bar_idx - 27]
        cand_R = R[cand_bars - 27]
        sims_28d = cand_R @ q_norm
        order_28d = np.argsort(-sims_28d)
        chosen_28d = []
        for o in order_28d:
            b = cand_bars[o]
            if all(abs(b - ex) >= SEP for ex in chosen_28d):
                chosen_28d.append(b)
                if len(chosen_28d) == K:
                    break
        fwd_28d = fwd_close[chosen_28d]
        preds_base_28d.append(1 if np.median(fwd_28d) >= 0 else -1)

        # 2. Causal refit check
        if curr_refit_row < 0 or (r - curr_refit_row >= refit_step):
            curr_refit_row = r
            
            # --- Model A: 12 Optimal Features ---
            X_tr_opt = X_opt[cand_rows]
            scaler_opt_mu = np.mean(X_tr_opt, axis=0)
            scaler_opt_std = np.std(X_tr_opt, axis=0) + 1e-6
            X_tr_opt_n = (X_tr_opt - scaler_opt_mu) / scaler_opt_std
            pca_opt_model = PCA(n_components=min(6, X_tr_opt.shape[1]), random_state=42)
            P_opt_cache = pca_opt_model.fit_transform(X_tr_opt_n)

            # --- Model B: ALL 214 Features ---
            X_tr_all = X_raw[cand_rows]
            scaler_all_mu = np.mean(X_tr_all, axis=0)
            scaler_all_std = np.std(X_tr_all, axis=0) + 1e-6
            X_tr_all_n = (X_tr_all - scaler_all_mu) / scaler_all_std
            # Keep 12 principal components for 214 dimensions (~80-85% variance)
            n_comps_all = min(12, X_tr_all.shape[1], len(cand_rows) - 1)
            pca_all_model = PCA(n_components=n_comps_all, random_state=42)
            P_all_cache = pca_all_model.fit_transform(X_tr_all_n)

            kmeans_all_model = KMeans(n_clusters=4, random_state=42, n_init=3)
            clusters_all_cache = kmeans_all_model.fit_predict(P_all_cache)

        n_avail = min(len(cand_rows), len(P_all_cache))
        sub_cand_rows = cand_rows[:n_avail]
        sub_cand_bars = cand_bars[:n_avail]
        sub_fwds = fwd_close[sub_cand_bars]

        # Query projections
        q_opt_n = (X_opt[r] - scaler_opt_mu) / scaler_opt_std
        q_P_opt = pca_opt_model.transform(q_opt_n.reshape(1, -1))[0]

        q_all_n = (X_raw[r] - scaler_all_mu) / scaler_all_std
        q_P_all = pca_all_model.transform(q_all_n.reshape(1, -1))[0]
        q_cluster_all = int(kmeans_all_model.predict(q_P_all.reshape(1, -1))[0])

        # 2a. PCA Optimal KNN (Euclidean in 6D PCA space of 12 features)
        dists_opt = np.sum((P_opt_cache[:n_avail] - q_P_opt) ** 2, axis=1)
        order_opt = np.argsort(dists_opt)
        chosen_opt = []
        for o in order_opt:
            b = sub_cand_bars[o]
            if all(abs(b - ex) >= SEP for ex in chosen_opt):
                chosen_opt.append(b)
                if len(chosen_opt) == K:
                    break
        fwd_opt = fwd_close[chosen_opt]
        preds_pca_opt.append(1 if np.median(fwd_opt) >= 0 else -1)

        # 2b. PCA All 214 KNN (Euclidean in 12D PCA space of ALL 214 features)
        dists_all = np.sum((P_all_cache[:n_avail] - q_P_all) ** 2, axis=1)
        order_all = np.argsort(dists_all)
        chosen_all = []
        for o in order_all:
            b = sub_cand_bars[o]
            if all(abs(b - ex) >= SEP for ex in chosen_all):
                chosen_all.append(b)
                if len(chosen_all) == K:
                    break
        fwd_all = fwd_close[chosen_all]
        preds_pca_all.append(1 if np.median(fwd_all) >= 0 else -1)

        # 2c. PCA All 214 + Macro Cluster Blend
        same_cl_mask = (clusters_all_cache[:n_avail] == q_cluster_all)
        cl_fwds = sub_fwds[same_cl_mask] if np.sum(same_cl_mask) >= 5 else sub_fwds
        cl_mean = np.mean(cl_fwds) if len(cl_fwds) > 0 else 0.0
        knn_all_mean = np.mean(fwd_all)
        blended_exp_all = 0.5 * cl_mean + 0.5 * knn_all_mean
        preds_pca_all_blend.append(1 if blended_exp_all >= 0 else -1)

        realized_ret = fwd_close[bar_idx]
        actual_ret.append(realized_ret)
        actual_dir.append(1 if realized_ret >= 0 else -1)
        trade_dates.append(dates_X[r])

    df_res = pd.DataFrame({
        "date": trade_dates,
        "base_28d": preds_base_28d,
        "pca_opt": preds_pca_opt,
        "pca_all": preds_pca_all,
        "pca_all_blend": preds_pca_all_blend,
        "actual": actual_dir,
        "actual_ret": actual_ret,
        "always_long": 1,
    })

    def get_thin_acc(col):
        accs = []
        for off in range(H):
            sub = df_res.iloc[off::H]
            if len(sub) > 0:
                accs.append((sub[col] == sub["actual"]).mean() * 100.0)
        return float(np.mean(accs)) if accs else 0.0

    acc_28d = get_thin_acc("base_28d")
    acc_opt = get_thin_acc("pca_opt")
    acc_all = get_thin_acc("pca_all")
    acc_all_blend = get_thin_acc("pca_all_blend")
    acc_long = get_thin_acc("always_long")
    n_indep = len(df_res) / H

    return {
        "asset": aid,
        "n_indep": round(n_indep, 1),
        "acc_28d": round(acc_28d, 2),
        "acc_opt": round(acc_opt, 2),
        "acc_all": round(acc_all, 2),
        "acc_all_blend": round(acc_all_blend, 2),
        "acc_long": round(acc_long, 2),
        "gain_all_vs_base": round(acc_all_blend - acc_28d, 2),
        "gain_all_vs_opt": round(acc_all_blend - acc_opt, 2),
    }


def main():
    print("=" * 115)
    print("IDEA 27: PCA ON ALL 214 INPUTS vs OPTIMAL INDICATORS SUBSET BENCHMARK")
    print("Comparing: Base 28D vs PCA(12 Optimal) vs PCA(All 214) vs PCA(All 214 + Macro Cluster Blend)")
    print("Walk-forward 2016-present across all assets with exported feature matrices")
    print("=" * 115)

    t0 = time.time()
    results = []
    for aid in ASSETS:
        res = run_full_pca_for_asset(aid)
        if res is None:
            continue
        results.append(res)
        print(f"Asset: {aid:8s} | "
              f"Base 28D: {res['acc_28d']:5.1f}% | "
              f"PCA Opt(12): {res['acc_opt']:5.1f}% | "
              f"PCA All(214): {res['acc_all']:5.1f}% | "
              f"PCA All Blend: {res['acc_all_blend']:5.1f}% ({res['gain_all_vs_base']:+4.1f} vs Base, {res['gain_all_vs_opt']:+4.1f} vs Opt) | "
              f"Always-Long: {res['acc_long']:5.1f}%")

    if results:
        df_summary = pd.DataFrame(results)
        print("-" * 115)
        print(f"AVERAGE  | "
              f"Base 28D: {df_summary['acc_28d'].mean():5.1f}% | "
              f"PCA Opt(12): {df_summary['acc_opt'].mean():5.1f}% | "
              f"PCA All(214): {df_summary['acc_all'].mean():5.1f}% | "
              f"PCA All Blend: {df_summary['acc_all_blend'].mean():5.1f}% ({df_summary['gain_all_vs_base'].mean():+4.1f} vs Base, {df_summary['gain_all_vs_opt'].mean():+4.1f} vs Opt) | "
              f"Always-Long: {df_summary['acc_long'].mean():5.1f}%")
        print("=" * 115)
    print(f"Run completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
