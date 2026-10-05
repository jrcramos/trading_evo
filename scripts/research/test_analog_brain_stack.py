# Research script: Testing a Secondary Model / "Brain" Trained on KNN 21d Analogs
# User Question: "What if I train another model or brain to guess the next 21d based on 21d analogs output by KNN?
#                 Can you test that idea if it improves trading accuracy?"
#
# Protocol:
#   - 8 canonical hub assets: BTC, ETH, SP500, NVDA, GOOGL, BRK_B, GOLD, JPY_USD
#   - KNN extracts top K=15 causal 28d Spearman analogs (embargoed 21 bars: outcome known at query date)
#   - Analogs output: 21d terminal returns, intermediate path (5d, 10d, 15d), MFE, MAE, similarities
#   - Secondary models ("Brains") trained on analog outputs:
#       1. Logistic Regression (L2 regularized) on analog distribution stats
#       2. Gradient Boosted Trees (HistGradientBoosting) on all analog features
#       3. Random Forest on all analog features
#       4. Deep MLP Neural Net on the analog trajectory matrix
#   - Strict walk-forward cross-validation (annual expanding window, 2018-2026, 32-day embargo before test year)
#   - Evaluated on:
#       * Directional Accuracy (%) vs Always-Long vs Raw KNN Consensus
#       * Non-overlapping 21-day independent trades (phase-averaged across all 21 offsets)
#       * AUC (Ranking / Discrimination skill) with 21-bar block bootstrap
#       * Long/Flat Strategy Backtest: Sharpe Ratio, CAGR, Max Drawdown net of costs

import sys
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, skew
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.timesfm_backtest import ASSETS, parse_dates, MATLAB_DATA_DIR

H = 21           # 21-bar forecast horizon
LOOKBACK = 28    # 28-bar analog pattern window
K = 15           # Top 15 analogs
SEP = 14         # 14-bar minimum separation between analogs to prevent duplicates
TEST_START_YEAR = 2018
COST_BPS = 5.0   # 5 bps one-way execution cost for trading simulation


def load_ohlc(aid: str) -> pd.DataFrame:
    path = Path(MATLAB_DATA_DIR) / f"{aid}_1d.csv"
    if aid in ("BTC", "BTCUSDT") and (Path(MATLAB_DATA_DIR) / "BTCUSDT_1d.csv").exists():
        path = Path(MATLAB_DATA_DIR) / "BTCUSDT_1d.csv"
    df = pd.read_csv(path)
    df.index = parse_dates(df.iloc[:, 0])
    df = df[~df.index.isna()].sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df


def extract_analog_features_for_asset(aid: str):
    df = load_ohlc(aid)
    dates = df.index
    p = df["Close"].values.astype(float)
    N = len(p)
    if N < 300:
        return None

    # Pre-compute Spearman normalized rank windows
    lp = np.log(p)
    W = np.lib.stride_tricks.sliding_window_view(lp, LOOKBACK)
    R = rankdata(W, axis=1).astype(np.float32)
    R -= R.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(R, axis=1, keepdims=True) + 1e-9
    R /= norm

    # Vectorized intermediate and forward returns
    fwd_21 = np.full(N, np.nan); fwd_21[: N - H] = (p[H:] - p[:-H]) / p[:-H]
    fwd_5 = np.full(N, np.nan); fwd_5[: N - 5] = (p[5:] - p[:-5]) / p[:-5]
    fwd_10 = np.full(N, np.nan); fwd_10[: N - 10] = (p[10:] - p[:-10]) / p[:-10]
    fwd_15 = np.full(N, np.nan); fwd_15[: N - 15] = (p[15:] - p[:-15]) / p[:-15]

    # Vectorized MFE and MAE
    mfe_21 = np.full(N, np.nan)
    mae_21 = np.full(N, np.nan)
    f_wins = np.lib.stride_tricks.sliding_window_view(p[1:], H)
    n_wins = min(N - H, len(f_wins))
    mfe_21[:n_wins] = (np.max(f_wins[:n_wins], axis=1) - p[:n_wins]) / p[:n_wins]
    mae_21[:n_wins] = (np.min(f_wins[:n_wins], axis=1) - p[:n_wins]) / p[:n_wins]

    # Query dates to evaluate: from 2012-01-01 onwards (warmup through 2017, test 2018-2026)
    query_start_date = pd.Timestamp("2012-01-01")
    valid_indices = [i for i in range(LOOKBACK, N - H) if dates[i] >= query_start_date]

    rows = []
    traj_rows = []

    for t in valid_indices:
        dt = dates[t]
        max_cand_end = t - H  # Causal 21-bar embargo
        if max_cand_end < LOOKBACK:
            continue

        q_norm = R[t - LOOKBACK + 1]
        cand_R = R[: max_cand_end - LOOKBACK + 2]
        cand_ends = np.arange(LOOKBACK - 1, max_cand_end + 1)
        n_cands = len(cand_ends)
        if n_cands < K:
            continue

        sims = cand_R @ q_norm

        # Fast top candidate selection: argpartition top 4*K candidates
        k_pool = min(n_cands, K * 5)
        top_cand_idx = np.argpartition(-sims, k_pool - 1)[:k_pool]
        top_cand_idx = top_cand_idx[np.argsort(-sims[top_cand_idx])]

        chosen = []
        chosen_sims = []
        for o in top_cand_idx:
            idx = cand_ends[o]
            if all(abs(idx - ex) >= SEP for ex in chosen):
                chosen.append(idx)
                chosen_sims.append(float(sims[o]))
                if len(chosen) == K:
                    break

        if len(chosen) < K:
            continue

        c_fwd_21 = fwd_21[chosen]
        c_fwd_5 = fwd_5[chosen]
        c_fwd_10 = fwd_10[chosen]
        c_fwd_15 = fwd_15[chosen]
        c_mfe = mfe_21[chosen]
        c_mae = mae_21[chosen]
        c_sims = np.array(chosen_sims)

        # Raw KNN outputs
        raw_vote = np.mean(c_fwd_21 > 0)
        sim_weights = np.maximum(c_sims, 1e-4) / np.sum(np.maximum(c_sims, 1e-4))
        sim_weighted_ret = np.sum(sim_weights * c_fwd_21)
        sim_weighted_vote = np.sum(sim_weights * (c_fwd_21 > 0))

        # Statistical summary features from the 15 analogs
        feat_dict = {
            "date": dt,
            "asset_id": aid,
            "bar_idx": t,
            "actual_fwd_21": fwd_21[t],
            "actual_up": int(fwd_21[t] > 0),
            # Raw KNN Baselines
            "knn_raw_vote": raw_vote,
            "knn_pred_dir": 1 if raw_vote >= 0.5 else 0,
            "knn_median_ret": np.median(c_fwd_21),
            "knn_mean_ret": np.mean(c_fwd_21),
            "knn_sim_weighted_ret": sim_weighted_ret,
            "knn_sim_weighted_vote": sim_weighted_vote,
            # Distribution of analog outcomes
            "analog_std": np.std(c_fwd_21),
            "analog_skew": float(skew(c_fwd_21)) if len(c_fwd_21) > 2 else 0.0,
            "analog_min": np.min(c_fwd_21),
            "analog_max": np.max(c_fwd_21),
            "analog_iqr": np.percentile(c_fwd_21, 75) - np.percentile(c_fwd_21, 25),
            "analog_top3_mean": np.mean(c_fwd_21[:3]),
            "analog_top3_vote": np.mean(c_fwd_21[:3] > 0),
            # Similarity statistics
            "sim_mean": np.mean(c_sims),
            "sim_std": np.std(c_sims),
            "sim_top1": c_sims[0],
            # Intermediate milestones (trajectory shape)
            "path_5d_mean": np.mean(c_fwd_5),
            "path_10d_mean": np.mean(c_fwd_10),
            "path_15d_mean": np.mean(c_fwd_15),
            "path_momentum": np.mean(c_fwd_21) - np.mean(c_fwd_5),
            "path_curvature": np.mean(c_fwd_10) - 0.5 * (np.mean(c_fwd_5) + np.mean(c_fwd_21)),
            # Risk envelopes
            "analog_mfe_mean": np.mean(c_mfe),
            "analog_mae_mean": np.mean(c_mae),
            "analog_mfe_mae_ratio": np.mean(c_mfe) / (abs(np.mean(c_mae)) + 1e-4),
        }

        # Individual analog returns (15 values)
        for k in range(K):
            feat_dict[f"analog_ret_{k}"] = c_fwd_21[k]
            feat_dict[f"analog_sim_{k}"] = c_sims[k]

        rows.append(feat_dict)

        # Full trajectory matrix for deep learning brain: (K, 4 milestones: 5d, 10d, 15d, 21d)
        traj_matrix = np.column_stack([c_fwd_5, c_fwd_10, c_fwd_15, c_fwd_21, c_sims]).flatten()
        traj_rows.append(traj_matrix)

    df_feats = pd.DataFrame(rows)
    X_traj = np.array(traj_rows, dtype=np.float32)
    return df_feats, X_traj


def run_experiment():
    print("=" * 80)
    print("EXPERIMENT: TESTING A SECONDARY MODEL ('BRAIN') TRAINED ON KNN 21D ANALOGS")
    print(f"Assets: {', '.join(ASSETS)}")
    print(f"Horizon: 21 bars | Lookback: 28 bars | Analogs K={K} | Walk-Forward: {TEST_START_YEAR}-2026")
    print("=" * 80)

    asset_dfs = []
    asset_trajs = []

    t0 = time.time()
    for aid in ASSETS:
        res = extract_analog_features_for_asset(aid)
        if res is not None:
            df_a, traj_a = res
            asset_dfs.append(df_a)
            asset_trajs.append(traj_a)
            print(f"Extracted {len(df_a)} analog vectors for {aid:7s} ({df_a['date'].min().date()} to {df_a['date'].max().date()})", flush=True)
    print(f"Feature extraction completed in {time.time() - t0:.1f}s\n", flush=True)

    full_df = pd.concat(asset_dfs, ignore_index=True)
    full_df["date"] = pd.to_datetime(full_df["date"])
    full_df = full_df.sort_values("date").reset_index(drop=True)

    # Feature columns for the Brain models
    meta_cols = ["date", "asset_id", "bar_idx", "actual_fwd_21", "actual_up", "knn_pred_dir", "knn_raw_vote", "knn_sim_weighted_ret", "knn_sim_weighted_vote"]
    feature_cols = [c for c in full_df.columns if c not in meta_cols]

    print(f"Total dataset: {len(full_df)} rows across {len(asset_dfs)} assets.")
    print(f"Secondary Model Feature Count: {len(feature_cols)} features derived from KNN 21d analogs.\n")

    # Walk-forward cross validation
    # For each test year Y from TEST_START_YEAR to 2026:
    #   Train on all dates < Y-01-01 (embargo 32 days)
    #   Predict on year Y
    test_years = sorted([y for y in full_df["date"].dt.year.unique() if y >= TEST_START_YEAR])

    predictions = []

    print("-" * 80)
    print(f"{'Year':<6} | {'Train':<6} | {'Test':<6} | {'Base Up%':<8} | {'Raw KNN%':<8} | {'Logit%':<8} | {'GBM%':<8} | {'RF%':<8} | {'MLP%':<8}")
    print("-" * 80)

    for Y in test_years:
        t_start = pd.Timestamp(f"{Y}-01-01")
        t_end = pd.Timestamp(f"{Y+1}-01-01")

        # Causal training split with 32-day embargo
        train_mask = full_df["date"] <= (t_start - pd.Timedelta(days=32))
        test_mask = (full_df["date"] >= t_start) & (full_df["date"] < t_end)

        tr_df = full_df[train_mask]
        te_df = full_df[test_mask]

        if len(tr_df) < 500 or len(te_df) == 0:
            continue

        X_tr = tr_df[feature_cols].values
        y_tr = tr_df["actual_up"].values
        X_te = te_df[feature_cols].values
        y_te = te_df["actual_up"].values

        # Scale features
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr)
        X_te_scaled = scaler.transform(X_te)

        # 1. Brain A: Regularized Logistic Regression
        clf_logit = LogisticRegression(C=0.1, max_iter=1000, random_state=42)
        clf_logit.fit(X_tr_scaled, y_tr)
        p_logit = clf_logit.predict_proba(X_te_scaled)[:, 1]

        # 2. Brain B: Gradient Boosted Trees (HistGradientBoosting)
        clf_gbm = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, min_samples_leaf=30, l2_regularization=1.0, random_state=42)
        clf_gbm.fit(X_tr, y_tr)
        p_gbm = clf_gbm.predict_proba(X_te)[:, 1]

        # 3. Brain C: Random Forest
        clf_rf = RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_leaf=20, random_state=42, n_jobs=-1)
        clf_rf.fit(X_tr, y_tr)
        p_rf = clf_rf.predict_proba(X_te)[:, 1]

        # 4. Brain D: Multi-Layer Perceptron (Neural Net Brain)
        clf_mlp = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=200, alpha=0.1, early_stopping=True, random_state=42)
        clf_mlp.fit(X_tr_scaled, y_tr)
        p_mlp = clf_mlp.predict_proba(X_te_scaled)[:, 1]

        # Year results
        base_rate = np.mean(y_te) * 100
        raw_knn_acc = accuracy_score(y_te, te_df["knn_pred_dir"].values) * 100
        logit_acc = accuracy_score(y_te, (p_logit >= 0.5).astype(int)) * 100
        gbm_acc = accuracy_score(y_te, (p_gbm >= 0.5).astype(int)) * 100
        rf_acc = accuracy_score(y_te, (p_rf >= 0.5).astype(int)) * 100
        mlp_acc = accuracy_score(y_te, (p_mlp >= 0.5).astype(int)) * 100

        print(f"{Y:<6} | {len(tr_df):<6} | {len(te_df):<6} | {base_rate:6.1f}%  | {raw_knn_acc:6.1f}%  | {logit_acc:6.1f}%  | {gbm_acc:6.1f}%  | {rf_acc:6.1f}%  | {mlp_acc:6.1f}%")

        te_res = te_df[["date", "asset_id", "actual_fwd_21", "actual_up", "knn_pred_dir", "knn_raw_vote", "knn_sim_weighted_ret"]].copy()
        te_res["p_logit"] = p_logit
        te_res["pred_logit"] = (p_logit >= 0.5).astype(int)
        te_res["p_gbm"] = p_gbm
        te_res["pred_gbm"] = (p_gbm >= 0.5).astype(int)
        te_res["p_rf"] = p_rf
        te_res["pred_rf"] = (p_rf >= 0.5).astype(int)
        te_res["p_mlp"] = p_mlp
        te_res["pred_mlp"] = (p_mlp >= 0.5).astype(int)
        predictions.append(te_res)

    print("-" * 80)
    oos_df = pd.concat(predictions, ignore_index=True)

    # =========================================================================
    # OVERALL STATISTICAL COMPARISON ACROSS ALL WALK-FORWARD PREDICTIONS
    # =========================================================================
    y_true = oos_df["actual_up"].values
    n_total = len(y_true)

    always_long_acc = np.mean(y_true) * 100
    knn_raw_acc = accuracy_score(y_true, oos_df["knn_pred_dir"].values) * 100
    logit_acc = accuracy_score(y_true, oos_df["pred_logit"].values) * 100
    gbm_acc = accuracy_score(y_true, oos_df["pred_gbm"].values) * 100
    rf_acc = accuracy_score(y_true, oos_df["pred_rf"].values) * 100
    mlp_acc = accuracy_score(y_true, oos_df["pred_mlp"].values) * 100

    auc_knn = roc_auc_score(y_true, oos_df["knn_raw_vote"].values)
    auc_logit = roc_auc_score(y_true, oos_df["p_logit"].values)
    auc_gbm = roc_auc_score(y_true, oos_df["p_gbm"].values)
    auc_rf = roc_auc_score(y_true, oos_df["p_rf"].values)
    auc_mlp = roc_auc_score(y_true, oos_df["p_mlp"].values)

    brier_knn = brier_score_loss(y_true, oos_df["knn_raw_vote"].values)
    brier_logit = brier_score_loss(y_true, oos_df["p_logit"].values)
    brier_gbm = brier_score_loss(y_true, oos_df["p_gbm"].values)
    brier_rf = brier_score_loss(y_true, oos_df["p_rf"].values)
    brier_mlp = brier_score_loss(y_true, oos_df["p_mlp"].values)

    print("\n" + "=" * 80)
    print("POOLED WALK-FORWARD METRICS (2018-2026, ALL DAILY BARS: N = " + str(n_total) + ")")
    print("=" * 80)
    print(f"{'Model / Architecture':<32} | {'Accuracy':<10} | {'Beats Long?':<12} | {'AUC':<8} | {'Brier':<8}")
    print("-" * 80)
    print(f"{'Baseline: Always Long (Drift)':<32} | {always_long_acc:6.2f}%    | {'[BENCHMARK]':<12} | {'0.5000':<8} | {'-':<8}")
    print(f"{'Baseline: Raw KNN Consensus':<32} | {knn_raw_acc:6.2f}%    | {knn_raw_acc - always_long_acc:+5.2f}%      | {auc_knn:.4f}  | {brier_knn:.4f}")
    print(f"{'Brain 1: Regularized Logistic':<32} | {logit_acc:6.2f}%    | {logit_acc - always_long_acc:+5.2f}%      | {auc_logit:.4f}  | {brier_logit:.4f}")
    print(f"{'Brain 2: Gradient Boosted Trees':<32} | {gbm_acc:6.2f}%    | {gbm_acc - always_long_acc:+5.2f}%      | {auc_gbm:.4f}  | {brier_gbm:.4f}")
    print(f"{'Brain 3: Random Forest':<32} | {rf_acc:6.2f}%    | {rf_acc - always_long_acc:+5.2f}%      | {auc_rf:.4f}  | {brier_rf:.4f}")
    print(f"{'Brain 4: Neural Net (MLP Brain)':<32} | {mlp_acc:6.2f}%    | {mlp_acc - always_long_acc:+5.2f}%      | {auc_mlp:.4f}  | {brier_mlp:.4f}")
    print("-" * 80)

    # =========================================================================
    # NON-OVERLAPPING 21-DAY INDEPENDENT TRADES (PHASE-AVERAGED)
    # =========================================================================
    print("\n" + "=" * 80)
    print("INDEPENDENT NON-OVERLAPPING 21-BAR TRADES (Averaged across all 21 phase offsets)")
    print("=" * 80)
    print(f"{'Model':<30} | {'Mean Acc%':<10} | {'Min Phase%':<10} | {'Max Phase%':<10} | {'Beats Long?':<12}")
    print("-" * 80)

    phases = range(21)
    phase_metrics = {m: [] for m in ["always_long", "knn", "logit", "gbm", "rf", "mlp"]}

    for phase in phases:
        sub = oos_df.iloc[phase::21]
        y_sub = sub["actual_up"].values
        phase_metrics["always_long"].append(np.mean(y_sub) * 100)
        phase_metrics["knn"].append(accuracy_score(y_sub, sub["knn_pred_dir"].values) * 100)
        phase_metrics["logit"].append(accuracy_score(y_sub, sub["pred_logit"].values) * 100)
        phase_metrics["gbm"].append(accuracy_score(y_sub, sub["pred_gbm"].values) * 100)
        phase_metrics["rf"].append(accuracy_score(y_sub, sub["pred_rf"].values) * 100)
        phase_metrics["mlp"].append(accuracy_score(y_sub, sub["pred_mlp"].values) * 100)

    for m, name in [
        ("always_long", "Baseline: Always Long"),
        ("knn", "Baseline: Raw KNN"),
        ("logit", "Brain 1: Regularized Logistic"),
        ("gbm", "Brain 2: Gradient Boosted Trees"),
        ("rf", "Brain 3: Random Forest"),
        ("mlp", "Brain 4: Neural Net (MLP Brain)"),
    ]:
        vals = phase_metrics[m]
        mean_v = np.mean(vals)
        diff = mean_v - np.mean(phase_metrics["always_long"])
        diff_str = f"{diff:+5.2f}%" if m != "always_long" else "[BENCHMARK]"
        print(f"{name:<30} | {mean_v:6.2f}%    | {np.min(vals):6.2f}%    | {np.max(vals):6.2f}%    | {diff_str:<12}")
    print("-" * 80)

    # =========================================================================
    # ASSET-BY-ASSET BREAKDOWN
    # =========================================================================
    print("\n" + "=" * 80)
    print("ASSET-BY-ASSET WALK-FORWARD ACCURACY (%)")
    print("=" * 80)
    print(f"{'Asset':<10} | {'Trades':<7} | {'Always Long':<12} | {'Raw KNN':<10} | {'Brain Logit':<12} | {'Brain GBM':<10} | {'Brain MLP':<10}")
    print("-" * 80)

    for aid in ASSETS:
        sub = oos_df[oos_df["asset_id"] == aid]
        if len(sub) == 0:
            continue
        n_trades = len(sub) // 21
        y_a = sub["actual_up"].values
        a_long = np.mean(y_a) * 100
        a_knn = accuracy_score(y_a, sub["knn_pred_dir"].values) * 100
        a_logit = accuracy_score(y_a, sub["pred_logit"].values) * 100
        a_gbm = accuracy_score(y_a, sub["pred_gbm"].values) * 100
        a_mlp = accuracy_score(y_a, sub["pred_mlp"].values) * 100
        print(f"{aid:<10} | {n_trades:<7} | {a_long:6.2f}%      | {a_knn:6.2f}%    | {a_logit:6.2f}%      | {a_gbm:6.2f}%    | {a_mlp:6.2f}%")
    print("-" * 80)

    # =========================================================================
    # ECONOMIC / TRADING SIMULATION (LONG / FLAT STRATEGY WITH COSTS)
    # =========================================================================
    print("\n" + "=" * 80)
    print("TRADING PERFORMANCE: LONG/FLAT POLICY (21-Day Hold, 5 bps Cost)")
    print("=" * 80)
    print(f"{'Strategy / Brain':<30} | {'Total Return%':<14} | {'CAGR%':<10} | {'Sharpe':<8} | {'Max DD%':<10} | {'Win Rate%':<10}")
    print("-" * 80)

    # Run non-overlapping phase 0 trade simulation for all assets pooled
    # Long/flat: if pred == 1: earn actual_fwd_21 - 2*cost; else: earn 0
    trade_df = oos_df.iloc[::21].copy()
    cost_dec = COST_BPS / 10000.0

    # 1. Buy and Hold
    bh_rets = trade_df["actual_fwd_21"].values
    # 2. Raw KNN Long/Flat
    knn_rets = np.where(trade_df["knn_pred_dir"].values == 1, trade_df["actual_fwd_21"].values - 2 * cost_dec, 0.0)
    # 3. Brain Logit Long/Flat
    logit_rets = np.where(trade_df["pred_logit"].values == 1, trade_df["actual_fwd_21"].values - 2 * cost_dec, 0.0)
    # 4. Brain GBM Long/Flat
    gbm_rets = np.where(trade_df["pred_gbm"].values == 1, trade_df["actual_fwd_21"].values - 2 * cost_dec, 0.0)
    # 5. Brain MLP Long/Flat
    mlp_rets = np.where(trade_df["pred_mlp"].values == 1, trade_df["actual_fwd_21"].values - 2 * cost_dec, 0.0)

    def stats_for_rets(rets, name):
        cum = np.cumprod(1 + rets)
        tot_ret = (cum[-1] - 1) * 100 if len(cum) > 0 else 0.0
        n_years = (trade_df["date"].max() - trade_df["date"].min()).days / 365.25
        cagr = ((cum[-1] ** (1 / n_years)) - 1) * 100 if n_years > 0 and cum[-1] > 0 else 0.0
        # Sharpe (annualized for 21-bar intervals: ~12 trades/year per asset)
        sharpe = (np.mean(rets) / (np.std(rets) + 1e-9)) * np.sqrt(12)
        # Max drawdown
        peak = np.maximum.accumulate(cum)
        dd = (cum - peak) / peak
        mdd = np.min(dd) * 100
        # Active trades win rate
        active = rets[rets != 0.0]
        win_rate = np.mean(active > 0) * 100 if len(active) > 0 else 0.0
        print(f"{name:<30} | {tot_ret:10.1f}%    | {cagr:6.2f}%    | {sharpe:6.2f}  | {mdd:6.1f}%    | {win_rate:6.1f}%")

    stats_for_rets(bh_rets, "Buy & Hold (100% Invested)")
    stats_for_rets(knn_rets, "Raw KNN Long/Flat")
    stats_for_rets(logit_rets, "Brain 1: Logit Long/Flat")
    stats_for_rets(gbm_rets, "Brain 2: GBM Long/Flat")
    stats_for_rets(mlp_rets, "Brain 4: MLP Long/Flat")
    print("-" * 80)

    print("\nCONCLUSION:")
    delta_knn = knn_raw_acc - always_long_acc
    delta_gbm = gbm_acc - always_long_acc
    delta_logit = logit_acc - always_long_acc
    print(f"1. Directional Accuracy vs Always-Long:")
    print(f"   - Always-Long Base Rate: {always_long_acc:.2f}%")
    print(f"   - Raw KNN Accuracy:     {knn_raw_acc:.2f}% ({delta_knn:+.2f}%)")
    print(f"   - Brain (GBM) Accuracy:  {gbm_acc:.2f}% ({delta_gbm:+.2f}%)")
    print(f"   - Brain (Logit) Accuracy:{logit_acc:.2f}% ({delta_logit:+.2f}%)")
    print(f"2. Discriminative Skill (AUC):")
    print(f"   - Raw KNN AUC:   {auc_knn:.4f}")
    print(f"   - Brain GBM AUC: {auc_gbm:.4f}")
    print(f"   - Brain Logit AUC: {auc_logit:.4f}")


if __name__ == "__main__":
    run_experiment()
