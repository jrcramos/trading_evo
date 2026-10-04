# Research script: Idea 26 - PCA Dimensionality Reduction + Unsupervised Macro Clustering + Cluster-Conditioned KNN
# Reduces 20D multi-scale market state feature matrix via causal PCA to 6 principal components.
# Clusters analogs in the 6D PCA space (K-Means, C=4 regimes).
# Compares:
# 1. Base 28D Spearman KNN
# 2. Global 6D PCA Euclidean KNN
# 3. Cluster-Restricted PCA KNN (analogs selected strictly from query's assigned cluster)
# 4. Cluster-Prior + KNN Blend (empirical cluster drift + neighbor vote)
# Evaluated walk-forward 2016-present across all 9 canonical assets on non-overlapping 21-bar trades.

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

H = 21           # 21-bar forecast horizon
K = 15           # top 15 analogs
SEP = 14         # 14-bar separation
N_CLUSTERS = 4   # 4 market regime clusters
N_COMPONENTS = 6 # 6 principal components (~85% variance)
TEST_START = pd.Timestamp("2016-01-01")


def load_ohlc(aid: str) -> pd.DataFrame:
    path = Path(MATLAB_DATA_DIR) / f"{aid}_1d.csv"
    if aid in ("BTC", "BTCUSDT") and (Path(MATLAB_DATA_DIR) / "BTCUSDT_1d.csv").exists():
        path = Path(MATLAB_DATA_DIR) / "BTCUSDT_1d.csv"
    df = pd.read_csv(path)
    df.index = parse_dates(df.iloc[:, 0])
    df = df[~df.index.isna()].sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df


def compute_full_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    p = df["Close"].values.astype(float)
    h = df["High"].values.astype(float) if "High" in df.columns else p
    l = df["Low"].values.astype(float) if "Low" in df.columns else p
    v = df["Volume"].values.astype(float) if "Volume" in df.columns else np.ones_like(p)
    N = len(p)
    ps = pd.Series(p)

    # 1. Multi-scale log returns
    lp = np.log(p)
    ret1 = np.zeros(N); ret1[1:] = np.diff(lp)
    ret3 = np.zeros(N); ret3[3:] = lp[3:] - lp[:-3]
    ret5 = np.zeros(N); ret5[5:] = lp[5:] - lp[:-5]
    ret10 = np.zeros(N); ret10[10:] = lp[10:] - lp[:-10]
    ret21 = np.zeros(N); ret21[21:] = lp[21:] - lp[:-21]
    ret63 = np.zeros(N); ret63[63:] = lp[63:] - lp[:-63]

    # 2. Multi-scale volatility
    s_ret1 = pd.Series(ret1)
    vol5 = s_ret1.rolling(5, min_periods=5).std().fillna(0.01).values
    vol14 = s_ret1.rolling(14, min_periods=14).std().fillna(0.01).values
    vol21 = s_ret1.rolling(21, min_periods=21).std().fillna(0.01).values
    vol63 = s_ret1.rolling(63, min_periods=63).std().fillna(0.01).values
    vol_ratio = vol14 / np.maximum(vol63, 1e-6)

    # 3. Moving averages and trend distance
    sma20 = ps.rolling(20, min_periods=20).mean().values
    sma50 = ps.rolling(50, min_periods=50).mean().values
    sma200 = ps.rolling(200, min_periods=200).mean().values
    dist_sma20 = (p - sma20) / np.maximum(sma20, 1e-6)
    dist_sma50 = (p - sma50) / np.maximum(sma50, 1e-6)
    dist_sma200 = (p - sma200) / np.maximum(sma200, 1e-6)
    slope_20_50 = (sma20 - sma50) / np.maximum(sma50, 1e-6)

    # 4. True Range / ATR
    prev_close = np.roll(p, 1); prev_close[0] = p[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_close), np.abs(l - prev_close)))
    atr14 = pd.Series(tr).rolling(14, min_periods=14).mean().values
    norm_atr = atr14 / np.maximum(p, 1e-6)

    # 5. Oscillators (Bollinger %B, RSI14, Range position)
    std20 = ps.rolling(20, min_periods=20).std().values
    bw = 4.0 * std20
    bb_pct = (p - (sma20 - 2.0 * std20)) / np.maximum(bw, 1e-6)

    diff = np.diff(p)
    gains = np.maximum(diff, 0.0); losses = np.maximum(-diff, 0.0)
    ag = pd.Series(gains).rolling(14, min_periods=14).mean().values
    al = pd.Series(losses).rolling(14, min_periods=14).mean().values
    rs = ag / np.maximum(al, 1e-9)
    rsi14 = np.full(N, 0.5)
    rsi14[1:] = (100.0 - (100.0 / (1.0 + rs))) / 100.0

    roll_max10 = ps.rolling(10, min_periods=10).max().values
    roll_min10 = ps.rolling(10, min_periods=10).min().values
    hl_pos10 = (p - roll_min10) / np.maximum(roll_max10 - roll_min10, 1e-6)

    # 6. Volume trends
    sv = pd.Series(v)
    vol_sma20 = sv.rolling(20, min_periods=20).mean().values
    v_ratio = v / np.maximum(vol_sma20, 1e-6)

    feats = np.column_stack([
        ret1, ret3, ret5, ret10, ret21, ret63,
        vol5, vol14, vol21, vol63, vol_ratio,
        dist_sma20, dist_sma50, dist_sma200, slope_20_50,
        norm_atr, bb_pct, rsi14, hl_pos10, v_ratio
    ])
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    return feats.astype(np.float32)


def run_pca_cluster_knn_for_asset(aid: str):
    df = load_ohlc(aid)
    dates = df.index
    p = df["Close"].values.astype(float)
    N = len(p)

    # 1. 28D Spearman Rank Price Windows (Base)
    lp = np.log(p)
    W = np.lib.stride_tricks.sliding_window_view(lp, 28)
    R = rankdata(W, axis=1).astype(np.float32)
    R -= R.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(R, axis=1, keepdims=True) + 1e-9
    R /= norm

    # 2. 20D Full Feature Matrix
    X_full = compute_full_feature_matrix(df)

    fwd = np.full(N, np.nan)
    fwd[: N - H] = (p[H:] - p[:-H]) / p[:-H]

    test_mask = (dates >= TEST_START) & (np.arange(N) >= 252) & (np.arange(N) < N - H)
    test_indices = np.where(test_mask)[0]

    preds_base_28d = []
    preds_pca_global = []
    preds_pca_cluster = []
    preds_pca_blend = []
    actual_dir = []
    actual_ret = []
    trade_dates = []

    # Walk forward with annual/quarterly causal PCA and Cluster refit
    # Every 63 bars (quarterly), refit PCA and KMeans on causal training history
    refit_step = 63
    current_model_bar = -1
    pca_model = None
    kmeans_model = None
    scaler_mean = None
    scaler_std = None
    P_cache = None
    clusters_cache = None

    for t in test_indices:
        max_cand_end = t - H  # causal embargo
        if max_cand_end < 150:
            continue

        cand_ends = np.arange(27, max_cand_end + 1)
        cand_fwds = fwd[cand_ends]

        # 1. Base 28D Price Spearman KNN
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
        fwd_28d = fwd[chosen_28d]
        preds_base_28d.append(1 if np.median(fwd_28d) >= 0 else -1)

        # 2. Check if we need to refit PCA and KMeans causally
        if current_model_bar < 0 or (t - current_model_bar >= refit_step):
            current_model_bar = t
            # Train only on data up to max_cand_end
            X_train = X_full[cand_ends]
            scaler_mean = np.mean(X_train, axis=0)
            scaler_std = np.std(X_train, axis=0) + 1e-6
            X_train_norm = (X_train - scaler_mean) / scaler_std

            pca_model = PCA(n_components=N_COMPONENTS, random_state=42)
            P_train = pca_model.fit_transform(X_train_norm)

            kmeans_model = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=5)
            clusters_train = kmeans_model.fit_predict(P_train)

            # Store P and clusters for cand_ends
            P_cache = P_train
            clusters_cache = clusters_train
        else:
            # Recompute projections for newly added candidates since refit
            pass

        # Candidate pool features in PCA space
        # Take all cand_ends that were in P_cache
        n_avail = min(len(cand_ends), len(P_cache))
        sub_cands = cand_ends[:n_avail]
        sub_P = P_cache[:n_avail]
        sub_clusters = clusters_cache[:n_avail]
        sub_fwds = fwd[sub_cands]

        # Query projection in PCA space
        q_norm_feat = (X_full[t] - scaler_mean) / scaler_std
        q_P = pca_model.transform(q_norm_feat.reshape(1, -1))[0]
        q_cluster = kmeans_model.predict(q_P.reshape(1, -1))[0]

        # Euclidean distances in 6D PCA space
        dists_pca = np.sum((sub_P - q_P) ** 2, axis=1)

        # 2a. Global PCA KNN (unconstrained)
        order_global = np.argsort(dists_pca)
        chosen_global = []
        for o in order_global:
            idx = sub_cands[o]
            if all(abs(idx - ex) >= SEP for ex in chosen_global):
                chosen_global.append(idx)
                if len(chosen_global) == K:
                    break
        fwd_global = fwd[chosen_global]
        preds_pca_global.append(1 if np.median(fwd_global) >= 0 else -1)

        # 2b. Cluster-Restricted PCA KNN (strictly candidates in q_cluster)
        same_cluster_mask = (sub_clusters == q_cluster)
        if np.sum(same_cluster_mask) >= K * 2:
            sub_cands_cl = sub_cands[same_cluster_mask]
            dists_pca_cl = dists_pca[same_cluster_mask]
            order_cl = np.argsort(dists_pca_cl)
            chosen_cl = []
            for o in order_cl:
                idx = sub_cands_cl[o]
                if all(abs(idx - ex) >= SEP for ex in chosen_cl):
                    chosen_cl.append(idx)
                    if len(chosen_cl) == K:
                        break
            fwd_cl = fwd[chosen_cl]
            pred_cl = 1 if np.median(fwd_cl) >= 0 else -1
        else:
            # Fallback to global if cluster too sparse
            pred_cl = 1 if np.median(fwd_global) >= 0 else -1
        preds_pca_cluster.append(pred_cl)

        # 2c. Cluster-Prior + KNN Blend
        # Empirical forward win rate in this cluster
        cl_fwds = sub_fwds[same_cluster_mask] if np.sum(same_cluster_mask) >= 10 else sub_fwds
        cl_mean = np.mean(cl_fwds) if len(cl_fwds) > 0 else 0.0
        knn_mean = np.mean(fwd_global)
        # 50/50 blend of cluster prior drift and local KNN consensus
        blended_exp = 0.5 * cl_mean + 0.5 * knn_mean
        preds_pca_blend.append(1 if blended_exp >= 0 else -1)

        realized_ret = fwd[t]
        actual_ret.append(realized_ret)
        actual_dir.append(1 if realized_ret >= 0 else -1)
        trade_dates.append(dates[t])

    df_res = pd.DataFrame({
        "date": trade_dates,
        "base_28d": preds_base_28d,
        "pca_global": preds_pca_global,
        "pca_cluster": preds_pca_cluster,
        "pca_blend": preds_pca_blend,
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
    acc_global = get_thin_acc("pca_global")
    acc_cluster = get_thin_acc("pca_cluster")
    acc_blend = get_thin_acc("pca_blend")
    acc_long = get_thin_acc("always_long")
    n_indep = len(df_res) / H

    return {
        "asset": aid,
        "n_indep": round(n_indep, 1),
        "acc_28d": round(acc_28d, 2),
        "acc_global": round(acc_global, 2),
        "acc_cluster": round(acc_cluster, 2),
        "acc_blend": round(acc_blend, 2),
        "acc_long": round(acc_long, 2),
    }


def main():
    print("=" * 105)
    print("IDEA 26: PCA DIMENSIONALITY REDUCTION + UNSUPERVISED MACRO CLUSTERING KNN")
    print("20D Feature Matrix -> 6D PCA -> 4 K-Means Clusters -> Cluster-Conditioned Analog Retrieval")
    print("Walk-forward 2016-present across all 9 assets, 21-bar non-overlapping trade evaluation")
    print("=" * 105)

    t0 = time.time()
    results = []
    for aid in ASSETS:
        res = run_pca_cluster_knn_for_asset(aid)
        results.append(res)
        print(f"Asset: {aid:8s} | "
              f"Base 28D: {res['acc_28d']:5.1f}% | "
              f"PCA Glob: {res['acc_global']:5.1f}% | "
              f"PCA Clust: {res['acc_cluster']:5.1f}% | "
              f"PCA Blend: {res['acc_blend']:5.1f}% | "
              f"Always-Long: {res['acc_long']:5.1f}%")

    df_summary = pd.DataFrame(results)
    print("-" * 105)
    m_28d = df_summary["acc_28d"].mean()
    m_glob = df_summary["acc_global"].mean()
    m_clust = df_summary["acc_cluster"].mean()
    m_blend = df_summary["acc_blend"].mean()
    m_long = df_summary["acc_long"].mean()

    print(f"AVERAGE  | "
          f"Base 28D: {m_28d:5.1f}% | "
          f"PCA Glob: {m_glob:5.1f}% ({m_glob - m_28d:+4.1f}) | "
          f"PCA Clust: {m_clust:5.1f}% ({m_clust - m_28d:+4.1f}) | "
          f"PCA Blend: {m_blend:5.1f}% ({m_blend - m_28d:+4.1f}) | "
          f"Always-Long: {m_long:5.1f}%")
    print("=" * 105)
    print(f"Run completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
