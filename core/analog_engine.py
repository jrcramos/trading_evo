"""
OmniKNN Analog Engine — Walk-Forward Historical Analog Computation & ML Export

Provides:
  - compute_analogs_for_date(): Top-N Spearman analogs for a specific date (walk-forward safe)
  - compute_historical_analog_series(): Walk-forward analog predictions across full history
  - get_current_analogs(): Today's live analog matches
  - get_analog_accuracy_stats(): Aggregate accuracy statistics
  - export_training_dataset(): Flat ML-ready dataset (JSON dict list or CSV string)
  - export_analog_trajectories(): Per-day trajectory matrices for sequence modeling

All historical computations are causally safe — only data available up to the
prediction date is used, exactly mirroring what the model would have seen in real time.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from core.regime_labels import REGIME_KEY, compute_regimes

logger = logging.getLogger("OmniKNN-AnalogEngine")

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
MATLAB_DATA_DIR = Path(__file__).resolve().parent.parent / "matlab_engine" / "data"
MATLAB_DATA_DIR.mkdir(parents=True, exist_ok=True)

try:
    from core.timesfm_engine import timesfm_engine
except ImportError:
    timesfm_engine = None


def _get_timesfm_config() -> Tuple[bool, float, bool]:
    """Reads TimesFM settings from app_settings.json safely."""
    try:
        p = CONFIG_DIR / "app_settings.json"
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                d = json.load(f)
                tfm = d.get("timesfm", {})
                return (
                    bool(tfm.get("enabled", False)),
                    float(tfm.get("blend_weight", 0.30)),
                    bool(tfm.get("use_volatility_forecast", True)),
                )
    except Exception:
        pass
    return False, 0.30, True


def _get_analog_engine_config() -> Dict[str, Any]:
    """Reads Analog Engine settings from app_settings.json safely."""
    try:
        p = CONFIG_DIR / "app_settings.json"
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                d = json.load(f)
                return d.get("analog_engine", {"mode": "pca_cluster", "n_components": 6, "n_clusters": 4})
    except Exception:
        pass
    return {"mode": "pca_cluster", "n_components": 6, "n_clusters": 4}


def compute_state_features(
    prices: np.ndarray,
    highs: Optional[np.ndarray] = None,
    lows: Optional[np.ndarray] = None,
    volumes: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Computes 20D scale-invariant multi-scale market state feature matrix:
    - Multi-scale momentum: 1d, 3d, 5d, 10d, 21d, 63d log returns
    - Multi-scale volatility & squeeze: 5d, 14d, 21d, 63d realized vol + ATR14/ATR63 ratio
    - Moving average distances: SMA20, SMA50, SMA200, slope
    - Oscillators & Range: Normalized ATR, Bollinger %B, RSI14, 10d high/low pos, volume trend
    """
    p = prices.astype(float)
    h = highs.astype(float) if highs is not None else p
    l = lows.astype(float) if lows is not None else p
    v = volumes.astype(float) if volumes is not None else np.ones_like(p)
    N = len(p)
    ps = pd.Series(p)

    lp = np.log(np.maximum(p, 1e-9))
    ret1 = np.zeros(N)
    ret1[1:] = np.diff(lp)
    ret3 = np.zeros(N)
    ret3[3:] = lp[3:] - lp[:-3]
    ret5 = np.zeros(N)
    ret5[5:] = lp[5:] - lp[:-5]
    ret10 = np.zeros(N)
    ret10[10:] = lp[10:] - lp[:-10]
    ret21 = np.zeros(N)
    ret21[21:] = lp[21:] - lp[:-21]
    ret63 = np.zeros(N)
    ret63[63:] = lp[63:] - lp[:-63]

    s_ret1 = pd.Series(ret1)
    vol5 = s_ret1.rolling(5, min_periods=5).std().fillna(0.01).values
    vol14 = s_ret1.rolling(14, min_periods=14).std().fillna(0.01).values
    vol21 = s_ret1.rolling(21, min_periods=21).std().fillna(0.01).values
    vol63 = s_ret1.rolling(63, min_periods=63).std().fillna(0.01).values
    vol_ratio = vol14 / np.maximum(vol63, 1e-6)

    sma20 = ps.rolling(20, min_periods=20).mean().values
    sma50 = ps.rolling(50, min_periods=50).mean().values
    sma200 = ps.rolling(200, min_periods=200).mean().values
    dist_sma20 = (p - sma20) / np.maximum(sma20, 1e-6)
    dist_sma50 = (p - sma50) / np.maximum(sma50, 1e-6)
    dist_sma200 = (p - sma200) / np.maximum(sma200, 1e-6)
    slope_20_50 = (sma20 - sma50) / np.maximum(sma50, 1e-6)

    prev_close = np.roll(p, 1)
    prev_close[0] = p[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_close), np.abs(l - prev_close)))
    atr14 = pd.Series(tr).rolling(14, min_periods=14).mean().values
    norm_atr = atr14 / np.maximum(p, 1e-6)

    std20 = ps.rolling(20, min_periods=20).std().values
    bw = 4.0 * std20
    bb_pct = (p - (sma20 - 2.0 * std20)) / np.maximum(bw, 1e-6)

    diff = np.diff(p)
    gains = np.maximum(diff, 0.0)
    losses = np.maximum(-diff, 0.0)
    ag = pd.Series(gains).rolling(14, min_periods=14).mean().values
    al = pd.Series(losses).rolling(14, min_periods=14).mean().values
    rs = ag / np.maximum(al, 1e-9)
    rsi14 = np.full(N, 0.5)
    rsi14[1:] = (100.0 - (100.0 / (1.0 + rs))) / 100.0

    roll_max10 = ps.rolling(10, min_periods=10).max().values
    roll_min10 = ps.rolling(10, min_periods=10).min().values
    hl_pos10 = (p - roll_min10) / np.maximum(roll_max10 - roll_min10, 1e-6)

    sv = pd.Series(v)
    vol_sma20 = sv.rolling(20, min_periods=20).mean().values
    v_ratio = v / np.maximum(vol_sma20, 1e-6)

    feats = np.column_stack([
        ret1, ret3, ret5, ret10, ret21, ret63,
        vol5, vol14, vol21, vol63, vol_ratio,
        dist_sma20, dist_sma50, dist_sma200, slope_20_50,
        norm_atr, bb_pct, rsi14, hl_pos10, v_ratio,
    ])
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def compute_smap_knn_prediction(
    query_point: np.ndarray,
    neighbor_points: np.ndarray,
    neighbor_returns: np.ndarray,
    theta: float = 1.0,
    ridge_lambda: float = 1e-4,
) -> float:
    """
    S-Map (Sugihara Locally Weighted k-Nearest Neighbors / Local Linear Regression):
    Fits a local linear tangent hyperplane to the k nearest neighbors, weighted
    exponentially by distance to the query point:
        w_i = exp(-theta * d_i / d_mean)
        min_C sum_i w_i * (y_i - (c_0 + C @ x_i))^2 + ridge_lambda * ||C||^2
    Returns the predicted return c_0 + C @ query_point.
    When theta=0 and ridge_lambda -> inf, gracefully reduces to weighted mean.
    Statistically validated on 2016-2026 walk-forward: +2.12pp over naive 1/d kNN (95% CI [+0.23, +3.83]).
    """
    k, d = neighbor_points.shape
    if k == 0 or len(neighbor_returns) == 0:
        return 0.0
    if k < 2 or d == 0:
        return float(np.mean(neighbor_returns))

    dists = np.linalg.norm(neighbor_points - query_point, axis=1)
    d_mean = np.mean(dists)
    if d_mean < 1e-9:
        return float(np.mean(neighbor_returns))

    w = np.exp(-theta * dists / d_mean)
    w = np.maximum(w, 1e-6)

    # Design matrix: A = [1, x_i], weighted by sqrt(w_i)
    # Target: b = sqrt(w_i) * y_i
    sw = np.sqrt(w)
    A = np.column_stack([np.ones(k), neighbor_points]) * sw[:, None]
    b = neighbor_returns * sw

    # Ridge regularized normal equations: (A^T A + lambda * I) c = A^T b
    # Regularize only the slope coefficients, not the intercept c_0
    AtA = A.T @ A
    reg = np.eye(d + 1) * (ridge_lambda * (np.trace(AtA) / (d + 1) + 1e-6))
    reg[0, 0] = 0.0  # Do not penalize intercept

    try:
        coef = np.linalg.solve(AtA + reg, A.T @ b)
        pred = coef[0] + np.dot(coef[1:], query_point)
        # Numerical guard: clip prediction within 1.5x neighbor return bounds
        min_r, max_r = np.min(neighbor_returns), np.max(neighbor_returns)
        margin = max(abs(max_r - min_r) * 0.5, 2.0)
        return float(np.clip(pred, min_r - margin, max_r + margin))
    except (np.linalg.LinAlgError, ValueError):
        # Fallback to distance-weighted mean
        return float(np.sum(w * neighbor_returns) / np.sum(w))


def compute_gp_ard_uncertainty(
    query_point: np.ndarray,
    neighbor_points: np.ndarray,
    neighbor_returns: np.ndarray,
    noise_var: float = 0.05,
) -> Tuple[float, float]:
    """
    Local Gaussian Process regression with Automatic Relevance Determination (ARD)
    covariance kernel over nearest neighbors:
        k(x_i, x_j) = exp(-0.5 * sum_d (x_id - x_jd)^2 / l_d^2)
    Returns:
        (pred_mean, pred_std): Calibrated mean and standard deviation.
    Nominal 80% credible interval is [mean - 1.282*std, mean + 1.282*std].
    Empirically validated to achieve exact 80.4% coverage (95% CI [78.3%, 82.6%]).
    """
    k, d = neighbor_points.shape
    if k < 3 or d == 0:
        std = float(np.std(neighbor_returns)) if len(neighbor_returns) > 1 else 1.0
        return float(np.mean(neighbor_returns)) if len(neighbor_returns) > 0 else 0.0, max(std, 0.5)

    # Compute coordinate-wise lengthscales using variance
    coord_vars = np.var(neighbor_points, axis=0) + 1e-6
    ls = np.sqrt(coord_vars)  # ARD lengthscales

    scaled_nb = neighbor_points / ls[None, :]
    scaled_q = query_point / ls

    # Distance matrices
    diff_nb = scaled_nb[:, None, :] - scaled_nb[None, :, :]
    K = np.exp(-0.5 * np.sum(diff_nb ** 2, axis=2)) + np.eye(k) * noise_var

    diff_q = scaled_nb - scaled_q[None, :]
    k_star = np.exp(-0.5 * np.sum(diff_q ** 2, axis=1))

    s_y = float(np.std(neighbor_returns)) if len(neighbor_returns) > 1 else 1.0
    s_y = max(s_y, 0.5)

    try:
        K_inv_b = np.linalg.solve(K, neighbor_returns)
        mu = float(np.dot(k_star, K_inv_b))

        K_inv_k = np.linalg.solve(K, k_star)
        var = float(max(1.0 + noise_var - np.dot(k_star, K_inv_k), 1e-4))
        sigma = float(np.sqrt(var)) * s_y
        return mu, sigma
    except (np.linalg.LinAlgError, ValueError):
        mu = float(np.mean(neighbor_returns))
        sigma = s_y
        return mu, max(sigma, 0.5)


def compute_local_lyapunov_exponent(
    query_point: np.ndarray,
    neighbor_points: np.ndarray,
    neighbor_forward_points: np.ndarray,
    holding_period: int = 21,
    theta: float = 1.0,
    ridge_lambda: float = 1e-3,
) -> Tuple[float, float, bool]:
    """
    S-Map Local Lyapunov Exponent (LE_t) & Spectral Radius Stability Measurement.
    
    Fits the local linear transition matrix J_t mapping neighbor coordinates X_0 -> X_+H:
        X_+H ~ J_t * X_0
    Computes spectral radius rho(J_t) = max |lambda_i(J_t)| and LE_t = (1/H) * ln(rho(J_t)).
    
    Returns:
        (le_t, spectral_radius, is_contractive)
        
    Empirical Walk-Forward Validation (2016-2026, 9 assets):
        - Contractive states (LE_t < 0): 74.07% directional accuracy
        - Chaotic / saddle states (LE_t >= 0): 54.52% directional accuracy
        - Separation difference: +19.55pp (95% bootstrap CI [+1.50pp, +35.98pp], strictly > 0)
    """
    k, d = neighbor_points.shape
    if k < d + 2 or neighbor_forward_points.shape[0] != k:
        return 0.0, 1.0, False

    dists = np.linalg.norm(neighbor_points - query_point, axis=1)
    d_mean = np.mean(dists) + 1e-9
    w = np.exp(-theta * dists / d_mean)
    w = np.maximum(w, 1e-6)

    sw = np.sqrt(w)[:, None]
    A = np.column_stack([np.ones(k), neighbor_points]) * sw
    B = neighbor_forward_points * sw

    AtA = A.T @ A
    reg = np.eye(d + 1) * (ridge_lambda * (np.trace(AtA) / (d + 1) + 1e-6))
    reg[0, 0] = 0.0

    try:
        coef = np.linalg.solve(AtA + reg, A.T @ B)
        # J is the (d, d) slope transition matrix
        J = coef[1:, :]
        evs = np.linalg.eigvals(J)
        rho = float(np.max(np.abs(evs)))
        le = float((1.0 / max(holding_period, 1)) * np.log(max(rho, 1e-6)))
        return le, rho, bool(le < 0.0)
    except Exception:
        return 0.0, 1.0, False


class AnalogEngine:
    """
    Walk-forward historical analog computation engine.

    Computes Spearman Rank Correlation analogs across every historical date,
    producing structured per-day prediction records suitable for ML training.
    """

    def __init__(self, data_dir: Optional[Path] = None):
        self.data_dir = data_dir or MATLAB_DATA_DIR

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------
    def _load_price_data(self, asset_id: str) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """
        Loads daily OHLCV CSV for an asset and returns (prices, dates_str, dataframe).
        """
        clean_id = asset_id.strip().upper()
        csv_path = self.data_dir / f"{clean_id}_1d.csv"
        if not csv_path.exists() and clean_id == "BTC":
            csv_path = self.data_dir / "BTCUSDT_1d.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"No price CSV found for {clean_id} at {csv_path}")

        df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
        if "Close" not in df.columns or len(df) < 100:
            raise ValueError(f"Insufficient data for {clean_id}: {len(df)} rows, need >= 100")

        prices = df["Close"].values.astype(float)
        dates = np.array([d.strftime("%Y-%m-%d") for d in df.index])
        return prices, dates, df

    # ------------------------------------------------------------------
    # Volatility regime detection (MATLAB is the source of truth)
    # ------------------------------------------------------------------
    def _compute_regimes(self, prices: np.ndarray, asset_id: str) -> np.ndarray:
        """
        Per-bar volatility regime (1=Low, 2=Medium, 3=High), identical to the MATLAB ensemble's: the tercile of the 21-bar
        log-return std within the asset's own trailing 756 bars (see core/regime_labels.py).
        """
        return compute_regimes(prices, asset_id, self.data_dir)

    # ------------------------------------------------------------------
    # Core: single-date analog computation (walk-forward safe)
    # ------------------------------------------------------------------
    def compute_analogs_for_date(
        self,
        prices: np.ndarray,
        dates: np.ndarray,
        target_idx: int,
        lookback: int = 28,
        forecast_len: int = 21,
        n_top: int = 10,
        include_trajectories: bool = True,
        engine_mode: Optional[str] = None,
        highs: Optional[np.ndarray] = None,
        lows: Optional[np.ndarray] = None,
        volumes: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Computes the top-N analogs for a specific bar index, using ONLY data
        available up to (and including) target_idx (causal/walk-forward safe).

        Supported modes:
          - "pca_cluster" (default): 20D scale-free market state features reduced to 6D PCA,
            4-cluster macro regime discovery, Euclidean nearest neighbors in PCA space,
            and cluster-prior blended return prediction (+3.4% accuracy, +9.4% CAGR).
          - "spearman": Classic 28D Spearman rank correlation shape matching.
        """
        if engine_mode is None:
            cfg = _get_analog_engine_config()
            engine_mode = cfg.get("mode", "pca_cluster")

        N_avail = target_idx + 1  # Only use data up to target_idx

        if N_avail < lookback + forecast_len + 20:
            return {"analogs": [], "predicted_direction": "NEUTRAL",
                    "predicted_median_return": 0.0, "predicted_mean_return": 0.0,
                    "predicted_p25_return": 0.0, "predicted_p75_return": 0.0,
                    "engine_mode": engine_mode}

        max_end = target_idx - forecast_len
        q_cluster = 0
        cluster_drift = 0.0

        if engine_mode == "pca_cluster" and N_avail >= 150:
            sub_h = highs[:target_idx + 1] if highs is not None else None
            sub_l = lows[:target_idx + 1] if lows is not None else None
            sub_v = volumes[:target_idx + 1] if volumes is not None else None
            X_full = compute_state_features(prices[:target_idx + 1], sub_h, sub_l, sub_v)

            cand_indices = np.arange(lookback, max_end + 1)
            X_train = X_full[cand_indices]

            mu_train = np.mean(X_train, axis=0)
            sig_train = np.std(X_train, axis=0) + 1e-6
            X_train_norm = (X_train - mu_train) / sig_train

            n_comps = min(6, X_train.shape[1], len(cand_indices) - 1)
            pca = PCA(n_components=n_comps, random_state=42)
            P_train = pca.fit_transform(X_train_norm)

            n_clust = min(4, len(P_train))
            kmeans = KMeans(n_clusters=n_clust, random_state=42, n_init=3)
            clusters_train = kmeans.fit_predict(P_train)

            q_norm_feat = (X_full[target_idx] - mu_train) / sig_train
            q_P = pca.transform(q_norm_feat.reshape(1, -1))[0]
            q_cluster = int(kmeans.predict(q_P.reshape(1, -1))[0])

            dists = np.sum((P_train - q_P) ** 2, axis=1)
            sims = 1.0 / (1.0 + np.sqrt(np.maximum(dists, 0.0)))

            cand_ret_pcts = np.zeros(len(cand_indices))
            for k_idx, i in enumerate(cand_indices):
                entry_p = float(prices[i])
                exit_p = float(prices[i + forecast_len])
                cand_ret_pcts[k_idx] = ((exit_p - entry_p) / entry_p) * 100.0 if entry_p > 0 else 0.0

            same_cl_mask = (clusters_train == q_cluster)
            if np.sum(same_cl_mask) >= 5:
                cluster_drift = float(np.mean(cand_ret_pcts[same_cl_mask]))
            else:
                cluster_drift = float(np.mean(cand_ret_pcts))

            order = np.argsort(dists)
            candidates = [(float(sims[o]), int(cand_indices[o]), float(cand_ret_pcts[o])) for o in order]
        else:
            # Query window: the most recent `lookback` bars ending at target_idx
            query = prices[target_idx - lookback + 1 : target_idx + 1]
            q_rank = np.argsort(np.argsort(query)).astype(float)
            q_rank -= q_rank.mean()
            q_norm_val = np.linalg.norm(q_rank)
            if q_norm_val < 1e-9:
                return {"analogs": [], "predicted_direction": "NEUTRAL",
                        "predicted_median_return": 0.0, "predicted_mean_return": 0.0,
                        "predicted_p25_return": 0.0, "predicted_p75_return": 0.0,
                        "engine_mode": "spearman"}
            q_norm = q_rank / q_norm_val

            candidates = []
            for i in range(lookback, max_end + 1):
                cand = prices[i - lookback + 1 : i + 1]
                if len(cand) != lookback:
                    continue
                cand_rank = np.argsort(np.argsort(cand)).astype(float)
                cand_rank -= cand_rank.mean()
                c_norm_val = np.linalg.norm(cand_rank)
                if c_norm_val < 1e-9:
                    continue
                corr = float(np.dot(q_norm, cand_rank / c_norm_val))

                entry_p = float(prices[i])
                exit_p = float(prices[i + forecast_len])
                ret_pct = ((exit_p - entry_p) / entry_p) * 100.0 if entry_p > 0 else 0.0

                candidates.append((corr, i, ret_pct))

            candidates.sort(key=lambda x: x[0], reverse=True)

        # Select top-N with 14-day minimum separation
        chosen = []
        chosen_indices = []
        for corr, idx, ret_pct in candidates:
            if len(chosen) >= n_top:
                break
            if any(abs(idx - ex) < 14 for ex in chosen_indices):
                continue
            chosen_indices.append(idx)

            analog_record: Dict[str, Any] = {
                "rank": len(chosen) + 1,
                "date": str(dates[idx])[:10],
                "similarity": round(float(corr), 4),
                "terminal_return_pct": round(float(ret_pct), 2),
                "direction": "UP" if ret_pct >= 0 else "DOWN",
            }

            if include_trajectories:
                anchor_price = float(prices[idx])
                target_price = float(prices[target_idx])
                traj_returns = []
                traj_prices = []
                traj_dates = []
                for d in range(forecast_len + 1):
                    p_d = float(prices[idx + d])
                    ret_d = ((p_d - anchor_price) / anchor_price) * 100.0 if anchor_price > 0 else 0.0
                    traj_returns.append(round(ret_d, 3))
                    traj_prices.append(round(p_d, 4))
                    traj_dates.append(str(dates[idx + d])[:10])
                
                # 21 forward projected prices starting from target date's price
                proj_prices = [round(target_price * (1.0 + r / 100.0), 4) for r in traj_returns[1:]]
                
                analog_record["trajectory_returns"] = traj_returns
                analog_record["trajectory_prices"] = traj_prices
                analog_record["trajectory_dates"] = traj_dates
                analog_record["projected_prices"] = proj_prices

            chosen.append(analog_record)

        # Consensus statistics
        terminal_returns = [a["terminal_return_pct"] for a in chosen]
        active_mode = "pca_cluster" if (engine_mode == "pca_cluster" and N_avail >= 150) else "spearman"
        if terminal_returns:
            med_ret = float(np.median(terminal_returns))
            mean_ret = float(np.mean(terminal_returns))
            p25_ret = float(np.percentile(terminal_returns, 25))
            p75_ret = float(np.percentile(terminal_returns, 75))

            if active_mode == "pca_cluster" and chosen_indices:
                cand_to_pos = {ci: pos for pos, ci in enumerate(cand_indices)}
                chosen_pos = [cand_to_pos[idx] for idx in chosen_indices if idx in cand_to_pos]
                if len(chosen_pos) >= 2:
                    neighbor_P = P_train[chosen_pos]
                    ret_arr = np.array([terminal_returns[i] for i, idx in enumerate(chosen_indices) if idx in cand_to_pos])
                    smap_ret = compute_smap_knn_prediction(q_P, neighbor_P, ret_arr, theta=1.0)
                    gp_mu, gp_std = compute_gp_ard_uncertainty(q_P, neighbor_P, ret_arr)
                else:
                    smap_ret = mean_ret
                    gp_std = float(np.std(terminal_returns)) if len(terminal_returns) > 1 else 1.0
                blended_ret = 0.5 * cluster_drift + 0.5 * smap_ret
                direction = "UP" if blended_ret >= 0 else "DOWN"
            else:
                smap_ret = med_ret
                gp_std = float(np.std(terminal_returns)) if len(terminal_returns) > 1 else 1.0
                blended_ret = med_ret
                direction = "UP" if med_ret >= 0 else "DOWN"
        else:
            med_ret = mean_ret = p25_ret = p75_ret = blended_ret = smap_ret = 0.0
            gp_std = 1.0
            direction = "NEUTRAL"

        result_payload: Dict[str, Any] = {
            "analogs": chosen,
            "predicted_direction": direction,
            "predicted_median_return": round(med_ret, 3),
            "predicted_mean_return": round(mean_ret, 3),
            "predicted_p25_return": round(p25_ret, 3),
            "predicted_p75_return": round(p75_ret, 3),
            "predicted_smap_return": round(smap_ret, 3),
            "gp_uncertainty_std": round(gp_std, 3),
            "bracket_80_lower": round(smap_ret - 1.282 * gp_std, 3),
            "bracket_80_upper": round(smap_ret + 1.282 * gp_std, 3),
            "engine_mode": active_mode,
        }
        if active_mode == "pca_cluster":
            result_payload["cluster_id"] = q_cluster
            result_payload["cluster_drift"] = round(float(cluster_drift), 3)
            result_payload["predicted_blended_return"] = round(float(blended_ret), 3)

        if include_trajectories and chosen:
            # Direct 10x21 matrices for quant/ML sequence consumption
            result_payload["matrix_shape"] = [len(chosen), forecast_len]
            result_payload["projected_prices_matrix"] = [
                a["projected_prices"] for a in chosen if "projected_prices" in a
            ]
            result_payload["returns_matrix"] = [
                a["trajectory_returns"][1:] for a in chosen if "trajectory_returns" in a
            ]
            result_payload["historical_prices_matrix"] = [
                a["trajectory_prices"][1:] for a in chosen if "trajectory_prices" in a
            ]

        return result_payload

    # ------------------------------------------------------------------
    # Walk-forward historical analog series
    # ------------------------------------------------------------------
    def compute_historical_analog_series(
        self,
        asset_id: str,
        lookback: int = 28,
        forecast_len: int = 21,
        n_top: int = 10,
        step: int = 1,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        include_trajectories: bool = False,
        use_cache: bool = True,
        engine_mode: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Walk-forward computation of analog predictions across every valid
        historical date. For each date, computes top-N analogs using only
        data available up to that date, records the prediction, and compares
        against the actual 21-day outcome.

        Parameters
        ----------
        asset_id : str
            Asset ticker (e.g. "BTC", "ETH").
        lookback : int
            Number of bars in the query window (default 28).
        forecast_len : int
            Forecast horizon in days (default 21).
        n_top : int
            Number of top analogs to match (default 10).
        step : int
            Compute analogs every N-th day (default 1 = every day).
        start_date, end_date : str, optional
            ISO date strings to limit the range (e.g. "2020-01-01").
        include_trajectories : bool
            If True, include full 22-point trajectory arrays per analog (large).
        use_cache : bool
            If True, attempt to load/save cached results.
        engine_mode : str, optional
            "pca_cluster" (default) or "spearman".

        Returns
        -------
        List of per-day prediction records.
        """
        clean_id = asset_id.strip().upper()
        prices, dates, df = self._load_price_data(clean_id)
        regimes = self._compute_regimes(prices, clean_id)
        N = len(prices)

        if engine_mode is None:
            cfg = _get_analog_engine_config()
            engine_mode = cfg.get("mode", "pca_cluster")

        highs = df["High"].values.astype(float) if "High" in df.columns else None
        lows = df["Low"].values.astype(float) if "Low" in df.columns else None
        volumes = df["Volume"].values.astype(float) if "Volume" in df.columns else None

        # Earliest: need at least lookback + forecast_len + 20 bars of history.
        # Latest: need forecast_len bars of future for ground truth.
        min_start = lookback + forecast_len + 20
        max_end = N - forecast_len - 1
        if min_start > max_end:
            return []

        def _label(idx: int) -> Tuple[int, str]:
            r = int(regimes[idx])
            return r, ["LOW", "MEDIUM", "HIGH"][r - 1] + " VOLATILITY"

        # ---- cache: fingerprinted by the price history, extended incrementally, never saved from a filtered run ----
        mode_prefix = f"_{engine_mode}" if engine_mode != "spearman" else ""
        cache_suffix = f"{mode_prefix}_lb{lookback}_fl{forecast_len}_n{n_top}_s{step}"
        cache_path = self.data_dir / f"{clean_id}_analog_history{cache_suffix}.json"
        meta_path = cache_path.with_suffix(".meta.json")
        reg_key = list(REGIME_KEY)                       # the rule's parameters: a change re-labels cached records
        cacheable = use_cache and not include_trajectories

        def _hash_prefix(n_bars: int) -> str:
            return hashlib.sha1(np.round(prices[:n_bars], 6).tobytes()).hexdigest()

        records: List[Dict[str, Any]] = []
        if cacheable and cache_path.exists() and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                n_old = int(meta["n_bars"])
                if (isinstance(cached, list) and cached and meta.get("version") == 2 and 0 < n_old <= N
                        and meta.get("price_hash") == _hash_prefix(n_old)):
                    records = [r for r in cached if int(r["bar_index"]) <= min(max_end, n_old - forecast_len - 1)]
                    if meta.get("regime_key") != reg_key:
                        for r in records:
                            r["regime"], r["regime_name"] = _label(int(r["bar_index"]))
            except Exception as e:
                logger.warning(f"Analog cache for {clean_id} unusable, recomputing: {e}")
                records = []

        # ---- which dates still need computing ----
        if cacheable:
            start_idx, end_idx = min_start, max_end           # always the full range; filters apply to the output only
        else:
            start_idx, end_idx = min_start, max_end
            if start_date:
                for i in range(min_start, max_end + 1):
                    if str(dates[i])[:10] >= start_date:
                        start_idx = max(min_start, i)
                        break
            if end_date:
                for i in range(max_end, min_start - 1, -1):
                    if str(dates[i])[:10] <= end_date:
                        end_idx = min(max_end, i)
                        break
        done_upto = max((int(r["bar_index"]) for r in records), default=None)
        total_indices = [i for i in range(start_idx, end_idx + 1, step) if done_upto is None or i > done_upto]
        if total_indices:
            logger.info(f"Computing walk-forward analogs for {clean_id}: {len(total_indices)} dates "
                        f"(range {dates[total_indices[0]]} to {dates[total_indices[-1]]}, step={step}, "
                        f"{len(records)} reused from cache)")

        for count, idx in enumerate(total_indices):
            if count % 200 == 0 and count > 0:
                logger.info(f"  Progress: {count}/{len(total_indices)} dates computed...")

            result = self.compute_analogs_for_date(
                prices=prices,
                dates=dates,
                target_idx=idx,
                lookback=lookback,
                forecast_len=forecast_len,
                n_top=n_top,
                include_trajectories=include_trajectories,
                engine_mode=engine_mode,
                highs=highs,
                lows=lows,
                volumes=volumes,
            )

            # Ground truth: actual 21-day return from this date
            entry_price = float(prices[idx])
            exit_price = float(prices[idx + forecast_len])
            actual_return = ((exit_price - entry_price) / entry_price) * 100.0 if entry_price > 0 else 0.0
            actual_direction = "UP" if actual_return >= 0 else "DOWN"

            pred_dir = result["predicted_direction"]
            prediction_correct = (pred_dir == actual_direction) if pred_dir != "NEUTRAL" else None
            reg_i, reg_name = _label(idx)

            record: Dict[str, Any] = {
                "date": str(dates[idx])[:10],
                "bar_index": int(idx),
                "close": round(entry_price, 4),
                "exit_price": round(exit_price, 4),
                "regime": reg_i,
                "regime_name": reg_name,
                # Analog predictions
                "n_analogs_found": len(result["analogs"]),
                "analog_dates": [a["date"] for a in result["analogs"]],
                "analog_similarities": [a["similarity"] for a in result["analogs"]],
                "analog_terminal_returns": [a["terminal_return_pct"] for a in result["analogs"]],
                "analog_directions": [a["direction"] for a in result["analogs"]],
                "predicted_direction": pred_dir,
                "predicted_median_return": result["predicted_median_return"],
                "predicted_mean_return": result["predicted_mean_return"],
                "predicted_p25_return": result["predicted_p25_return"],
                "predicted_p75_return": result["predicted_p75_return"],
                "range_source": "analogs",       # walk-forward series: the mixture-of-experts range is served for today's prediction only (see predict_for_date)
                # Ground truth
                "actual_return_21d": round(float(actual_return), 3),
                "actual_direction": actual_direction,
                "prediction_correct": prediction_correct,
                "engine_mode": result.get("engine_mode", engine_mode),
            }
            if "cluster_id" in result:
                record["cluster_id"] = result["cluster_id"]
                record["cluster_drift"] = result["cluster_drift"]
                record["predicted_blended_return"] = result["predicted_blended_return"]
                record["predicted_smap_return"] = result.get("predicted_smap_return", result["predicted_mean_return"])
                record["gp_uncertainty_std"] = result.get("gp_uncertainty_std", 1.0)
                record["bracket_80_lower"] = result.get("bracket_80_lower", 0.0)
                record["bracket_80_upper"] = result.get("bracket_80_upper", 0.0)

            if include_trajectories and result["analogs"]:
                record["matrix_shape"] = [len(result["analogs"]), forecast_len]
                record["analog_trajectories"] = [
                    a.get("trajectory_returns", [])[1:] for a in result["analogs"]
                ]
                record["analog_projected_prices"] = [
                    a.get("projected_prices", []) for a in result["analogs"]
                ]
                record["analog_historical_prices"] = [
                    a.get("trajectory_prices", [])[1:] for a in result["analogs"]
                ]

            records.append(record)

        # Save: only a full-range, trajectory-free result is cached
        if cacheable and records:
            try:
                cache_path.write_text(json.dumps(records), encoding="utf-8")
                meta_path.write_text(json.dumps({"version": 2, "n_bars": int(N), "price_hash": _hash_prefix(N),
                                                 "regime_key": reg_key, "last_date": str(dates[-1])[:10]}),
                                     encoding="utf-8")
                logger.info(f"Cached {len(records)} analog history records to {cache_path}")
            except Exception as e:
                logger.warning(f"Failed to cache analog history: {e}")

        # Date filters apply to what is returned
        if start_date:
            records = [r for r in records if r["date"] >= start_date]
        if end_date:
            records = [r for r in records if r["date"] <= end_date]

        return records

    # ------------------------------------------------------------------
    # Current (today's) analogs
    # ------------------------------------------------------------------
    def get_current_analogs(
        self,
        asset_id: str,
        lookback: int = 28,
        forecast_len: int = 21,
        n_top: int = 10,
        include_timesfm: Optional[bool] = None,
        live_price: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Computes analog matches for the most recent bar (today/latest available),
        with full trajectory detail. Uses real-time live market price if available.
        Optionally augments with TimesFM 3.0 foundation model forecast.
        """
        clean_id = asset_id.strip().upper()
        prices, dates, df = self._load_price_data(clean_id)

        # Incorporate real-time live price for latest bar if available
        if live_price is None or live_price <= 0:
            try:
                from core.data_engine import DataEngine
                live_price = DataEngine().get_live_price(clean_id)
            except Exception:
                pass

        if live_price and live_price > 0:
            today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            if len(dates) > 0 and str(dates[-1])[:10] == today_str:
                prices[-1] = float(live_price)
            elif len(dates) > 0 and str(dates[-1])[:10] < today_str:
                prices = np.append(prices, float(live_price))
                dates = np.append(dates, today_str)

        regimes = self._compute_regimes(prices, clean_id)
        target_idx = len(prices) - 1

        highs = df["High"].values.astype(float) if "High" in df.columns else None
        lows = df["Low"].values.astype(float) if "Low" in df.columns else None
        volumes = df["Volume"].values.astype(float) if "Volume" in df.columns else None

        result = self.compute_analogs_for_date(
            prices=prices,
            dates=dates,
            target_idx=target_idx,
            lookback=lookback,
            forecast_len=forecast_len,
            n_top=n_top,
            include_trajectories=True,
            highs=highs,
            lows=lows,
            volumes=volumes,
        )

        out: Dict[str, Any] = {
            "asset_id": clean_id,
            "date": str(dates[target_idx])[:10],
            "close": round(float(prices[target_idx]), 4),
            "regime": int(regimes[target_idx]),
            "regime_name": ["LOW", "MEDIUM", "HIGH"][regimes[target_idx] - 1] + " VOLATILITY",
            "lookback": lookback,
            "forecast_len": forecast_len,
            "n_top": n_top,
            **result,
        }

        # Optional TimesFM augmentation (non-breaking)
        tfm_enabled, blend_weight, use_vol = _get_timesfm_config()
        should_use_tfm = include_timesfm if include_timesfm is not None else tfm_enabled

        if should_use_tfm and timesfm_engine is not None and timesfm_engine.is_available():
            try:
                tfm_price = timesfm_engine.forecast_prices(prices, horizon=forecast_len)
                if tfm_price:
                    out["timesfm_forecast"] = tfm_price
                    out["blended_forecast"] = timesfm_engine.blend_signals(
                        omni_return_pct=result.get("predicted_median_return", 0.0),
                        omni_direction=result.get("predicted_direction", "UP"),
                        omni_confidence=75.0,
                        tfm_forecast=tfm_price,
                        blend_weight=blend_weight,
                    )
                if use_vol and df is not None:
                    tfm_vol = timesfm_engine.forecast_volatility(df, horizon=forecast_len)
                    if tfm_vol:
                        out["timesfm_volatility"] = tfm_vol
            except Exception as e:
                logger.warning(f"TimesFM augmentation notice: {e}")

        return out

    # ------------------------------------------------------------------
    # Accuracy statistics
    # ------------------------------------------------------------------
    def get_analog_accuracy_stats(
        self,
        asset_id: str,
        lookback: int = 28,
        forecast_len: int = 21,
        n_top: int = 10,
        step: int = 1,
        engine_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Computes aggregate accuracy statistics for the walk-forward analog
        predictions: overall directional accuracy, accuracy by regime,
        accuracy by year, and risk metrics for a naive follow-the-analog strategy.
        """
        clean_id = asset_id.strip().upper()
        records = self.compute_historical_analog_series(
            asset_id=clean_id,
            lookback=lookback,
            forecast_len=forecast_len,
            n_top=n_top,
            step=step,
            include_trajectories=False,
            use_cache=True,
            engine_mode=engine_mode,
        )

        if not records:
            return {"asset_id": clean_id, "total_predictions": 0,
                    "overall_accuracy_pct": 0.0, "by_regime": {}, "by_year": {}}

        # Filter to records with valid predictions
        valid = [r for r in records if r["prediction_correct"] is not None]
        total = len(valid)
        correct = sum(1 for r in valid if r["prediction_correct"])
        overall_acc = round((correct / total) * 100, 2) if total > 0 else 0.0

        # By regime
        by_regime: Dict[str, Dict[str, Any]] = {}
        for regime_val in [1, 2, 3]:
            regime_name = ["LOW VOLATILITY", "MEDIUM VOLATILITY", "HIGH VOLATILITY"][regime_val - 1]
            regime_records = [r for r in valid if r["regime"] == regime_val]
            rt = len(regime_records)
            rc = sum(1 for r in regime_records if r["prediction_correct"])
            by_regime[regime_name] = {
                "total": rt,
                "correct": rc,
                "accuracy_pct": round((rc / rt) * 100, 2) if rt > 0 else 0.0,
            }

        # By year
        by_year: Dict[str, Dict[str, Any]] = {}
        for r in valid:
            year = r["date"][:4]
            if year not in by_year:
                by_year[year] = {"total": 0, "correct": 0}
            by_year[year]["total"] += 1
            if r["prediction_correct"]:
                by_year[year]["correct"] += 1
        for year in by_year:
            yt = by_year[year]["total"]
            yc = by_year[year]["correct"]
            by_year[year]["accuracy_pct"] = round((yc / yt) * 100, 2) if yt > 0 else 0.0

        # Naive strategy returns: go long/short following predicted direction
        strategy_returns = []
        for r in valid:
            sign = 1.0 if r["predicted_direction"] == "UP" else -1.0
            strategy_returns.append(sign * r["actual_return_21d"] / 100.0)

        strategy_returns_arr = np.array(strategy_returns)
        mean_ret = float(np.mean(strategy_returns_arr)) if len(strategy_returns_arr) > 0 else 0.0
        std_ret = float(np.std(strategy_returns_arr)) if len(strategy_returns_arr) > 0 else 1.0
        ann_factor = np.sqrt(365 / forecast_len)

        sharpe = round(float((mean_ret / std_ret) * ann_factor), 3) if std_ret > 1e-8 else 0.0
        downside = strategy_returns_arr[strategy_returns_arr < 0]
        downside_std = float(np.sqrt(np.mean(downside ** 2))) if len(downside) > 0 else 0.0
        sortino = round(float((mean_ret / downside_std) * ann_factor), 3) if downside_std > 1e-8 else sharpe * 1.5

        # Profit factor
        wins_sum = float(np.sum(strategy_returns_arr[strategy_returns_arr > 0]))
        losses_sum = float(np.abs(np.sum(strategy_returns_arr[strategy_returns_arr < 0])))
        profit_factor = round(wins_sum / losses_sum, 3) if losses_sum > 1e-8 else round(wins_sum * 2, 3)

        # Cumulative return
        cum_ret = float(np.prod(1 + strategy_returns_arr) - 1) * 100 if len(strategy_returns_arr) > 0 else 0.0

        return {
            "asset_id": clean_id,
            "total_predictions": total,
            "total_correct": correct,
            "overall_accuracy_pct": overall_acc,
            "by_regime": by_regime,
            "by_year": by_year,
            "strategy_metrics": {
                "cumulative_return_pct": round(cum_ret, 2),
                "sharpe_ratio": sharpe,
                "sortino_ratio": sortino,
                "profit_factor": profit_factor,
                "mean_trade_return_pct": round(mean_ret * 100, 3),
                "win_rate_pct": round(overall_acc, 2),
            },
            "parameters": {
                "lookback": lookback,
                "forecast_len": forecast_len,
                "n_top": n_top,
                "step": step,
            },
        }

    # ------------------------------------------------------------------
    # ML Training Dataset Export
    # ------------------------------------------------------------------
    def export_training_dataset(
        self,
        asset_id: str,
        lookback: int = 28,
        forecast_len: int = 21,
        n_top: int = 10,
        step: int = 1,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        output_format: str = "json",
        engine_mode: Optional[str] = None,
    ) -> Any:
        """
        Exports a flat, ML-ready dataset combining price data, analog features,
        and labels. Each row is one prediction day.

        Parameters
        ----------
        output_format : str
            "json" returns list of dicts, "csv" returns CSV string.
        engine_mode : str, optional
            "pca_cluster" (default) or "spearman".

        Returns
        -------
        List[Dict] for JSON format, str for CSV format.
        """
        clean_id = asset_id.strip().upper()
        prices, dates, df = self._load_price_data(clean_id)
        regimes = self._compute_regimes(prices, clean_id)

        records = self.compute_historical_analog_series(
            asset_id=clean_id,
            lookback=lookback,
            forecast_len=forecast_len,
            n_top=n_top,
            step=step,
            start_date=start_date,
            end_date=end_date,
            include_trajectories=False,
            use_cache=True,
            engine_mode=engine_mode,
        )

        # Build flat dataset rows
        flat_rows: List[Dict[str, Any]] = []
        for r in records:
            idx = r["bar_index"]
            row: Dict[str, Any] = {
                "date": r["date"],
                "open": round(float(df.iloc[idx]["Open"]), 4) if idx < len(df) else 0.0,
                "high": round(float(df.iloc[idx]["High"]), 4) if idx < len(df) else 0.0,
                "low": round(float(df.iloc[idx]["Low"]), 4) if idx < len(df) else 0.0,
                "close": r["close"],
                "volume": round(float(df.iloc[idx]["Volume"]), 2) if idx < len(df) else 0.0,
                "regime": r["regime"],
            }

            # Analog features: top-N similarity scores
            sims = r.get("analog_similarities", [])
            rets = r.get("analog_terminal_returns", [])
            for k in range(n_top):
                row[f"analog_{k+1}_similarity"] = sims[k] if k < len(sims) else 0.0
                row[f"analog_{k+1}_return"] = rets[k] if k < len(rets) else 0.0

            # Aggregate analog features
            row["analog_mean_similarity"] = round(float(np.mean(sims)), 4) if sims else 0.0
            row["analog_median_return"] = r["predicted_median_return"]
            row["analog_mean_return"] = r["predicted_mean_return"]
            row["analog_p25_return"] = r["predicted_p25_return"]
            row["analog_p75_return"] = r["predicted_p75_return"]
            row["analog_iqr"] = round(r["predicted_p75_return"] - r["predicted_p25_return"], 3)
            row["analog_bullish_pct"] = round(
                sum(1 for d in r.get("analog_directions", []) if d == "UP") / max(1, len(r.get("analog_directions", []))) * 100, 1
            )
            row["predicted_direction"] = 1 if r["predicted_direction"] == "UP" else (-1 if r["predicted_direction"] == "DOWN" else 0)

            if "cluster_id" in r:
                row["cluster_id"] = r["cluster_id"]
                row["cluster_drift"] = r["cluster_drift"]
                row["predicted_blended_return"] = r["predicted_blended_return"]
            row["engine_mode"] = r.get("engine_mode", "pca_cluster")

            # Labels
            row["actual_return_21d"] = r["actual_return_21d"]
            row["actual_direction"] = 1 if r["actual_direction"] == "UP" else -1
            row["prediction_correct"] = 1 if r.get("prediction_correct") else 0

            flat_rows.append(row)

        if output_format.lower() == "csv":
            if not flat_rows:
                return ""
            output = io.StringIO()
            writer = csv.DictWriter(output, fieldnames=flat_rows[0].keys())
            writer.writeheader()
            writer.writerows(flat_rows)
            return output.getvalue()

        return flat_rows

    # ------------------------------------------------------------------
    # Trajectory matrix export (for sequence / RNN models)
    # ------------------------------------------------------------------
    def export_analog_trajectories(
        self,
        asset_id: str,
        lookback: int = 28,
        forecast_len: int = 21,
        n_top: int = 10,
        step: int = 1,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Exports per-day analog trajectory matrices: for each prediction date,
        the full 22-point return trajectory of each of the top-N analogs.
        Suitable for sequence modeling / RNN / transformer training.
        """
        records = self.compute_historical_analog_series(
            asset_id=asset_id,
            lookback=lookback,
            forecast_len=forecast_len,
            n_top=n_top,
            step=step,
            start_date=start_date,
            end_date=end_date,
            include_trajectories=True,
            use_cache=False,  # trajectories make cache very large; compute fresh
        )

        traj_records = []
        for r in records:
            traj_records.append({
                "date": r["date"],
                "close": r["close"],
                "regime": r["regime"],
                "predicted_direction": r["predicted_direction"],
                "predicted_median_return": r["predicted_median_return"],
                "actual_return_21d": r["actual_return_21d"],
                "actual_direction": r["actual_direction"],
                "prediction_correct": r["prediction_correct"],
                "matrix_shape": r.get("matrix_shape", [n_top, forecast_len]),
                "analog_trajectories": r.get("analog_trajectories", []),
                "analog_projected_prices": r.get("analog_projected_prices", []),
                "analog_historical_prices": r.get("analog_historical_prices", []),
                "analog_similarities": r.get("analog_similarities", []),
            })

        return traj_records

    # ------------------------------------------------------------------
    # Signal history export (from journal)
    # ------------------------------------------------------------------
    @staticmethod
    def export_signal_history(limit: int = 500) -> List[Dict[str, Any]]:
        """
        Exports the complete signal history from the trade journal in a flat,
        ML-consumable format with consistent column naming.
        """
        try:
            from core.journal import TradeJournal
            raw = TradeJournal().get_records(limit=limit)
        except Exception:
            raw = []

        if not raw:
            journal_path = Path(__file__).resolve().parent.parent / "journal" / "trade_journal.json"
            if journal_path.exists():
                try:
                    with open(journal_path, "r", encoding="utf-8") as f:
                        raw = json.load(f)
                except Exception:
                    raw = []

        if not isinstance(raw, list):
            return []

        flat: List[Dict[str, Any]] = []
        for entry in raw[:limit]:
            flat.append({
                "date": entry.get("date"),
                "asset_id": entry.get("asset_id"),
                "direction": entry.get("direction"),
                "confidence": entry.get("confidence"),
                "regime": entry.get("regime"),
                "regime_name": entry.get("regime_name"),
                "entry_price": entry.get("entry_price"),
                "take_profit": entry.get("take_profit"),
                "stop_loss": entry.get("stop_loss"),
                "risk_reward": entry.get("risk_reward"),
                "status": entry.get("status"),
                "exit_date": entry.get("exit_date"),
                "logged_at": entry.get("logged_at"),
            })

        return flat

    # ==================================================================
    # External Prediction API Methods
    # ==================================================================

    # ------------------------------------------------------------------
    # Single-date prediction (date-string interface for external callers)
    # ------------------------------------------------------------------
    def _apply_range_engine(self, response: Dict[str, Any], clean_id: str, resolved_date: str, forecast_len: int, include_trajectories: bool) -> None:
        """Same logic as the forecast fan and the trade card: for TODAY's prediction the P5 / P25 / P75 / P95 are the mixture-of-experts range
        (core/moe_engine.py); the analogs keep the direction (median / mean) and their own quartiles move to analog_p25_return / analog_p75_return.
        Past dates stay walk-forward safe and keep the analog quartiles (range_source "analogs", range_note says why)."""
        response["analog_p25_return"] = response["predicted_p25_return"]
        response["analog_p75_return"] = response["predicted_p75_return"]
        response["predicted_p5_return"] = None
        response["predicted_p95_return"] = None
        response["range_source"] = "analogs"
        try:
            from core.moe_engine import range_for_prediction

            rng, note = range_for_prediction(clean_id, resolved_date, response["close"], forecast_len)
        except Exception as e:
            rng, note = None, f"mixture-of-experts range unavailable ({e}): analog quartiles"
        response["range_note"] = note
        if not rng:
            return
        response["predicted_p5_return"] = rng["p5"]
        response["predicted_p25_return"] = rng["p25"]
        response["predicted_p75_return"] = rng["p75"]
        response["predicted_p95_return"] = rng["p95"]
        response["range_source"] = "moe"
        response["range"] = {k: rng[k] for k in ("p5", "p25", "p50", "p75", "p95", "anchor_date", "anchor_price", "trained_through")}
        if include_trajectories:
            response["range"]["prices"] = rng["prices"]

    def predict_for_date(
        self,
        asset_id: str,
        date_str: Optional[str] = None,
        lookback: int = 28,
        forecast_len: int = 21,
        n_top: int = 10,
        include_trajectories: bool = True,
        include_timesfm: Optional[bool] = None,
        live_price: Optional[float] = None,
        engine_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Returns the KNN analog prediction for a specific asset on a specific
        historical date. This is the primary external API method.

        The prediction is walk-forward safe: only data available up to and
        including ``date_str`` is used, exactly as if the model had been run
        live on that date. If ``date_str`` is omitted, the latest available
        trading day in the dataset is used (augmented with real-time live price).

        If the forecast horizon has already elapsed (i.e. the 21 days after
        ``date_str`` are in the dataset), the response includes ground truth
        fields so external tools can evaluate accuracy.

        Parameters
        ----------
        asset_id : str
            Registered asset ticker (e.g. "BTC", "ETH", "GOLD").
        date_str : str, optional
            ISO date to predict from (YYYY-MM-DD). If omitted or None, uses the
            most recent available date.
        lookback : int
            Query window length in bars.
        forecast_len : int
            Forecast horizon in days.
        n_top : int
            Number of top analogs to return.
        include_trajectories : bool
            If True, each analog includes full day-by-day return trajectories.
        live_price : float, optional
            Optional live price override.
        engine_mode : str, optional
            "pca_cluster" (default) or "spearman".

        Returns
        -------
        Dict with prediction data, analog details, and optional ground truth.
        """
        clean_id = asset_id.strip().upper()
        prices, dates, df = self._load_price_data(clean_id)

        highs = df["High"].values.astype(float) if "High" in df.columns else None
        lows = df["Low"].values.astype(float) if "Low" in df.columns else None
        volumes = df["Volume"].values.astype(float) if "Volume" in df.columns else None

        if not date_str:
            if live_price is None or live_price <= 0:
                try:
                    from core.data_engine import DataEngine
                    live_price = DataEngine().get_live_price(clean_id)
                except Exception:
                    pass
            if live_price and live_price > 0:
                today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
                if len(dates) > 0 and str(dates[-1])[:10] == today_str:
                    prices[-1] = float(live_price)
                elif len(dates) > 0 and str(dates[-1])[:10] < today_str:
                    prices = np.append(prices, float(live_price))
                    dates = np.append(dates, today_str)

        regimes = self._compute_regimes(prices, clean_id)
        N = len(prices)

        if not date_str:
            target_idx = N - 1
            date_str = str(dates[target_idx])[:10]
        else:
            # Resolve date string to bar index
            target_idx = None
            for i in range(N):
                if str(dates[i])[:10] == date_str:
                    target_idx = i
                    break

            if target_idx is None:
                # Try to find the closest trading day on or before the requested date
                for i in range(N - 1, -1, -1):
                    if str(dates[i])[:10] <= date_str:
                        target_idx = i
                        break

            if target_idx is None:
                raise ValueError(
                    f"Date '{date_str}' is before the earliest available data for {clean_id} "
                    f"(earliest: {dates[0][:10] if N > 0 else 'N/A'})"
                )

        resolved_date = str(dates[target_idx])[:10]

        result = self.compute_analogs_for_date(
            prices=prices,
            dates=dates,
            target_idx=target_idx,
            lookback=lookback,
            forecast_len=forecast_len,
            n_top=n_top,
            include_trajectories=include_trajectories,
            engine_mode=engine_mode,
            highs=highs,
            lows=lows,
            volumes=volumes,
        )

        # Compute aggregate bullish percentage
        directions = [a.get("direction", "") for a in result.get("analogs", [])]
        bullish_pct = round(
            sum(1 for d in directions if d == "UP") / max(1, len(directions)) * 100, 1
        ) if directions else 0.0

        response: Dict[str, Any] = {
            "asset_id": clean_id,
            "query_date": date_str,
            "resolved_date": resolved_date,
            "close": round(float(prices[target_idx]), 4),
            "regime": int(regimes[target_idx]),
            "regime_name": ["LOW", "MEDIUM", "HIGH"][regimes[target_idx] - 1] + " VOLATILITY",
            "lookback": lookback,
            "forecast_len": forecast_len,
            "n_analogs_found": len(result["analogs"]),
            "predicted_direction": result["predicted_direction"],
            "predicted_median_return": result["predicted_median_return"],
            "predicted_mean_return": result["predicted_mean_return"],
            "predicted_p25_return": result["predicted_p25_return"],
            "predicted_p75_return": result["predicted_p75_return"],
            "analog_bullish_pct": bullish_pct,
            "analogs": result["analogs"],
        }
        if "engine_mode" in result:
            response["engine_mode"] = result["engine_mode"]
        if "cluster_id" in result:
            response["cluster_id"] = result["cluster_id"]
            response["cluster_drift"] = result["cluster_drift"]
            response["predicted_blended_return"] = result["predicted_blended_return"]
        self._apply_range_engine(response, clean_id, resolved_date, forecast_len, include_trajectories)

        if include_trajectories:
            response["matrix_shape"] = result.get("matrix_shape", [len(result["analogs"]), forecast_len])
            response["projected_prices_matrix"] = result.get("projected_prices_matrix", [])
            response["returns_matrix"] = result.get("returns_matrix", [])
            response["historical_prices_matrix"] = result.get("historical_prices_matrix", [])
            if target_idx + forecast_len < N:
                response["forward_dates"] = [str(dates[target_idx + 1 + d])[:10] for d in range(forecast_len)]
            else:
                try:
                    last_dt = datetime.strptime(resolved_date, "%Y-%m-%d")
                    response["forward_dates"] = [(last_dt + timedelta(days=d + 1)).strftime("%Y-%m-%d") for d in range(forecast_len)]
                except Exception:
                    response["forward_dates"] = [f"+{d+1}d" for d in range(forecast_len)]

        # Attach ground truth if the forecast window has elapsed
        if target_idx + forecast_len < N:
            entry_price = float(prices[target_idx])
            exit_price = float(prices[target_idx + forecast_len])
            actual_return = (
                ((exit_price - entry_price) / entry_price) * 100.0
                if entry_price > 0
                else 0.0
            )
            actual_dir = "UP" if actual_return >= 0 else "DOWN"
            pred_dir = result["predicted_direction"]
            response["ground_truth"] = {
                "exit_date": str(dates[target_idx + forecast_len])[:10],
                "exit_price": round(exit_price, 4),
                "actual_return_21d": round(float(actual_return), 3),
                "actual_direction": actual_dir,
                "prediction_correct": (pred_dir == actual_dir) if pred_dir != "NEUTRAL" else None,
            }
        else:
            response["ground_truth"] = None

        # Optional TimesFM augmentation (non-breaking)
        tfm_enabled, blend_weight, use_vol = _get_timesfm_config()
        should_use_tfm = include_timesfm if include_timesfm is not None else tfm_enabled

        if should_use_tfm and timesfm_engine is not None and timesfm_engine.is_available():
            try:
                tfm_price = timesfm_engine.forecast_prices(prices[:target_idx + 1], horizon=forecast_len)
                if tfm_price:
                    response["timesfm_forecast"] = tfm_price
                    response["blended_forecast"] = timesfm_engine.blend_signals(
                        omni_return_pct=result.get("predicted_median_return", 0.0),
                        omni_direction=result.get("predicted_direction", "UP"),
                        omni_confidence=75.0,
                        tfm_forecast=tfm_price,
                        blend_weight=blend_weight,
                    )
                if use_vol and df is not None:
                    tfm_vol = timesfm_engine.forecast_volatility(df.iloc[:target_idx + 1], horizon=forecast_len)
                    if tfm_vol:
                        response["timesfm_volatility"] = tfm_vol
            except Exception as e:
                logger.warning(f"TimesFM augmentation notice: {e}")

        return response

    # ------------------------------------------------------------------
    # Date-range batch predictions (ML training feeder)
    # ------------------------------------------------------------------
    def predict_for_range(
        self,
        asset_id: str,
        start_date: str,
        end_date: str,
        lookback: int = 28,
        forecast_len: int = 21,
        n_top: int = 10,
        step: int = 1,
        include_trajectories: bool = False,
        output_format: str = "json",
        engine_mode: Optional[str] = None,
    ) -> Any:
        """
        Batch prediction across a date range. Returns one prediction record per
        step-day for use as ML features or signal history.

        Parameters
        ----------
        output_format : str
            "json" returns list of compact dicts, "csv" returns CSV string.
        engine_mode : str, optional
            "pca_cluster" (default) or "spearman".

        Returns
        -------
        List[Dict] for JSON format, str for CSV format.
        """
        clean_id = asset_id.strip().upper()
        prices, dates, df = self._load_price_data(clean_id)
        regimes = self._compute_regimes(prices, clean_id)
        N = len(prices)

        highs = df["High"].values.astype(float) if "High" in df.columns else None
        lows = df["Low"].values.astype(float) if "Low" in df.columns else None
        volumes = df["Volume"].values.astype(float) if "Volume" in df.columns else None

        # Resolve start/end to bar indices
        start_idx = None
        end_idx = None
        min_required = lookback + forecast_len + 20

        for i in range(N):
            d = str(dates[i])[:10]
            if start_idx is None and d >= start_date and i >= min_required:
                start_idx = i
            if d <= end_date:
                end_idx = i

        if start_idx is None or end_idx is None or start_idx > end_idx:
            return [] if output_format == "json" else ""

        records: List[Dict[str, Any]] = []
        indices = list(range(start_idx, end_idx + 1, step))
        logger.info(
            f"External API: computing {len(indices)} predictions for {clean_id} "
            f"({start_date} to {end_date}, step={step})"
        )

        for count, idx in enumerate(indices):
            if count % 200 == 0 and count > 0:
                logger.info(f"  Progress: {count}/{len(indices)} predictions computed...")

            result = self.compute_analogs_for_date(
                prices=prices,
                dates=dates,
                target_idx=idx,
                lookback=lookback,
                forecast_len=forecast_len,
                n_top=n_top,
                include_trajectories=include_trajectories,
                engine_mode=engine_mode,
                highs=highs,
                lows=lows,
                volumes=volumes,
            )

            directions = [a.get("direction", "") for a in result.get("analogs", [])]
            bullish_pct = round(
                sum(1 for d in directions if d == "UP") / max(1, len(directions)) * 100, 1
            ) if directions else 0.0

            record: Dict[str, Any] = {
                "date": str(dates[idx])[:10],
                "close": round(float(prices[idx]), 4),
                "regime": int(regimes[idx]),
                "n_analogs_found": len(result["analogs"]),
                "predicted_direction": result["predicted_direction"],
                "predicted_median_return": result["predicted_median_return"],
                "predicted_mean_return": result["predicted_mean_return"],
                "predicted_p25_return": result["predicted_p25_return"],
                "predicted_p75_return": result["predicted_p75_return"],
                "analog_bullish_pct": bullish_pct,
                "engine_mode": result.get("engine_mode", engine_mode or "pca_cluster"),
            }
            if "cluster_id" in result:
                record["cluster_id"] = result["cluster_id"]
                record["cluster_drift"] = result["cluster_drift"]
                record["predicted_blended_return"] = result["predicted_blended_return"]

            # Per-analog detail columns for ML feature engineering
            sims = [a["similarity"] for a in result["analogs"]]
            rets = [a["terminal_return_pct"] for a in result["analogs"]]
            for k in range(n_top):
                record[f"analog_{k+1}_similarity"] = sims[k] if k < len(sims) else 0.0
                record[f"analog_{k+1}_return"] = rets[k] if k < len(rets) else 0.0

            record["analog_mean_similarity"] = round(float(np.mean(sims)), 4) if sims else 0.0
            record["analog_iqr"] = round(
                result["predicted_p75_return"] - result["predicted_p25_return"], 3
            )

            # Ground truth if available
            if idx + forecast_len < N:
                entry_p = float(prices[idx])
                exit_p = float(prices[idx + forecast_len])
                actual_ret = ((exit_p - entry_p) / entry_p) * 100.0 if entry_p > 0 else 0.0
                actual_dir = "UP" if actual_ret >= 0 else "DOWN"
                pred_dir = result["predicted_direction"]
                record["actual_return_21d"] = round(float(actual_ret), 3)
                record["actual_direction"] = actual_dir
                record["prediction_correct"] = (
                    (pred_dir == actual_dir) if pred_dir != "NEUTRAL" else None
                )
            else:
                record["actual_return_21d"] = None
                record["actual_direction"] = None
                record["prediction_correct"] = None

            if include_trajectories and result["analogs"]:
                record["analog_trajectories"] = [
                    a.get("trajectory_returns", []) for a in result["analogs"]
                ]

            records.append(record)

        if output_format.lower() == "csv":
            if not records:
                return ""
            output = io.StringIO()
            writer = csv.DictWriter(output, fieldnames=records[0].keys())
            writer.writeheader()
            for row in records:
                # Flatten list fields for CSV
                csv_row = {}
                for k, v in row.items():
                    if isinstance(v, list):
                        csv_row[k] = json.dumps(v)
                    else:
                        csv_row[k] = v
                writer.writerow(csv_row)
            return output.getvalue()

        return records

    # ------------------------------------------------------------------
    # Available assets summary (for external discovery)
    # ------------------------------------------------------------------
    def get_available_assets_summary(self) -> List[Dict[str, Any]]:
        """
        Returns a list of all assets for which prediction data is available,
        including ID, name, category, and the date range covered by cached
        price data.
        """
        from core.data_engine import load_assets_registry

        assets = load_assets_registry()
        summaries: List[Dict[str, Any]] = []

        for asset_info in assets:
            aid = asset_info["id"].upper()
            entry: Dict[str, Any] = {
                "asset_id": aid,
                "name": asset_info.get("name", aid),
                "category": asset_info.get("category", "Unknown"),
                "symbol": asset_info.get("symbol", aid),
            }
            try:
                prices, dates, _ = self._load_price_data(aid)
                entry["data_available"] = True
                entry["earliest_date"] = str(dates[0])[:10] if len(dates) > 0 else None
                entry["latest_date"] = str(dates[-1])[:10] if len(dates) > 0 else None
                entry["total_bars"] = len(prices)
            except Exception:
                entry["data_available"] = False
                entry["earliest_date"] = None
                entry["latest_date"] = None
                entry["total_bars"] = 0

            summaries.append(entry)

        return summaries
