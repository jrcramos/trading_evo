"""
Research Workstream: S-Map Extensions & Attractor Operators (2026-10-17)
Evaluates 5 core extensions to the validated S-Map baseline across 9 assets:
  1. smap_base:   Standard 1st-order local linear kNN on 20D PCA space (our validated winner)
  2. smap_ard:    Idea 1 - ARD-metric Riemannian warped distance S-Map
  3. smap_mve:    Idea 1 - Multiview Embedding S-Map across top ARD coordinate subsets
  4. smap_ngrc:   Idea 2 - Locally weighted Next-Generation Reservoir Computing (quadratic/Chebyshev lift)
  5. smap_macro:  Idea 3 - Joint Asset-Macro Elastic-Net S-Map with SHREC/CCS causal drivers
  6. smap_mscp:   Idea 5 - S-Map Mean + GP-ARD Variance with online signed Split Conformal Prediction
  7. smap_rerank: Idea 6 - Future-supervised predictive retrieval reranker r*(q, i)

Evaluation Protocol:
  - Causal features only, historical analogs strictly preceding t - 21.
  - Non-overlapping 21-day test bars from 2016-01-01 to 2026.
  - Acceptance Rule: Pooled difference > 0, 95% 21-day calendar block bootstrap CI > 0,
    and outperformance in both 2016-2020 and 2021-2026.
"""

import argparse
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.analog_engine import compute_state_features, compute_smap_knn_prediction, compute_gp_ard_uncertainty
from core.market_context import load_panel, get_screened_drivers
from scripts.research._novel_common import (
    ASSETS, H, TEST_START, WORK, AssetData, load_asset, load_ohlc,
    test_indices, verdict, stamp, block_boot
)


# -----------------------------------------------------------------------------
# Mathematical Core Functions
# -----------------------------------------------------------------------------

def estimate_ard_metric(X_tr: np.ndarray, y_tr: np.ndarray) -> np.ndarray:
    """
    Estimates diagonal metric tensor Lambda = diag(l_1^-2, ..., l_D^-2)
    normalized by geometric mean for scale invariance.
    Uses inverse lengthscales based on supervised correlation to 21-day target.
    """
    D = X_tr.shape[1]
    y_std = np.std(y_tr) + 1e-9
    y_norm = (y_tr - np.mean(y_tr)) / y_std

    corrs = np.zeros(D)
    for d in range(D):
        col = X_tr[:, d]
        col_std = np.std(col) + 1e-9
        if col_std > 1e-6:
            c = np.mean(((col - np.mean(col)) / col_std) * y_norm)
            corrs[d] = abs(c)

    # Convert correlation to inverse lengthscales: higher correlation -> shorter lengthscale -> higher weight
    weights = np.maximum(corrs ** 2, 0.01)
    # Normalize by geometric mean
    geo_mean = np.exp(np.mean(np.log(weights)))
    return weights / (geo_mean + 1e-9)


def smap_ard_predict(
    q: np.ndarray,
    X_nb: np.ndarray,
    y_nb: np.ndarray,
    inv_sq_len: np.ndarray,
    theta: float = 1.0,
    ridge_lambda: float = 1e-4,
) -> float:
    """Idea 1: ARD-Metric Warped S-Map."""
    k, D = X_nb.shape
    if k < 2:
        return float(np.mean(y_nb)) if k > 0 else 0.0

    diff = X_nb - q[None, :]
    dists = np.sqrt(np.sum(diff ** 2 * inv_sq_len[None, :], axis=1))
    d_mean = np.mean(dists)
    if d_mean < 1e-9:
        return float(np.mean(y_nb))

    w = np.exp(-theta * dists / d_mean)
    w = np.maximum(w, 1e-6)

    sw = np.sqrt(w)
    A = np.column_stack([np.ones(k), X_nb]) * sw[:, None]
    b = y_nb * sw

    AtA = A.T @ A
    reg = np.eye(D + 1) * (ridge_lambda * (np.trace(AtA) / (D + 1) + 1e-6))
    reg[0, 0] = 0.0

    try:
        coef = np.linalg.solve(AtA + reg, A.T @ b)
        pred = coef[0] + np.dot(coef[1:], q)
        min_r, max_r = np.min(y_nb), np.max(y_nb)
        margin = max(abs(max_r - min_r) * 0.5, 2.0)
        return float(np.clip(pred, min_r - margin, max_r + margin))
    except (np.linalg.LinAlgError, ValueError):
        return float(np.sum(w * y_nb) / np.sum(w))


def smap_mve_predict(
    q: np.ndarray,
    X_nb: np.ndarray,
    y_nb: np.ndarray,
    inv_sq_len: np.ndarray,
    E: int = 3,
    top_coords: int = 6,
    top_views: int = 10,
) -> float:
    """Idea 1: Multiview Embedding (MVE) S-Map over coordinate subsets."""
    k, D = X_nb.shape
    if k < 3 or D < E:
        return float(np.mean(y_nb))

    ranked_dims = np.argsort(-inv_sq_len)[:min(top_coords, D)]
    if len(ranked_dims) < E:
        return float(np.mean(y_nb))

    all_views = list(combinations(ranked_dims, E))
    if len(all_views) > 20:
        all_views = all_views[:20]

    preds = []
    for dims in all_views:
        idx_dims = list(dims)
        p = compute_smap_knn_prediction(q[idx_dims], X_nb[:, idx_dims], y_nb, theta=1.0)
        preds.append(p)

    return float(np.median(preds)) if preds else float(np.mean(y_nb))


def smap_ngrc_predict(
    q: np.ndarray,
    X_nb: np.ndarray,
    y_nb: np.ndarray,
    inv_sq_len: np.ndarray,
    D_top: int = 3,
    theta: float = 1.0,
    ridge_lambda: float = 1e-4,
    quad_lambda: float = 1e-2,
) -> float:
    """Idea 2: Locally Weighted Next-Generation Reservoir Computing (NGRC / NVAR)."""
    k, D = X_nb.shape
    if k < 4:
        return float(np.mean(y_nb))

    top_dims = np.argsort(-inv_sq_len)[:min(D_top, D)]

    def make_features(X_mat):
        n_rows = len(X_mat)
        X_sub = X_mat[:, top_dims]
        quad_terms = []
        for i in range(len(top_dims)):
            for j in range(i, len(top_dims)):
                quad_terms.append(X_sub[:, i] * X_sub[:, j])
        O_quad = np.column_stack(quad_terms) if quad_terms else np.empty((n_rows, 0))
        return np.column_stack([X_mat, O_quad])

    O_nb = make_features(X_nb)
    O_q = make_features(q[None, :])[0]
    n_lin = D
    n_quad = O_nb.shape[1] - D

    dists = np.linalg.norm(X_nb - q[None, :], axis=1)
    d_mean = np.mean(dists)
    if d_mean < 1e-9:
        return float(np.mean(y_nb))

    w = np.exp(-theta * dists / d_mean)
    w = np.maximum(w, 1e-6)

    sw = np.sqrt(w)
    A = np.column_stack([np.ones(k), O_nb]) * sw[:, None]
    b = y_nb * sw

    AtA = A.T @ A
    total_dim = A.shape[1]
    reg = np.zeros((total_dim, total_dim))
    for idx in range(1, 1 + n_lin):
        reg[idx, idx] = ridge_lambda * (np.trace(AtA) / total_dim + 1e-6)
    for idx in range(1 + n_lin, total_dim):
        reg[idx, idx] = quad_lambda * (np.trace(AtA) / total_dim + 1e-6)

    try:
        coef = np.linalg.solve(AtA + reg, A.T @ b)
        pred = coef[0] + np.dot(coef[1:], O_q)
        min_r, max_r = np.min(y_nb), np.max(y_nb)
        margin = max(abs(max_r - min_r) * 0.5, 2.0)
        return float(np.clip(pred, min_r - margin, max_r + margin))
    except (np.linalg.LinAlgError, ValueError):
        return float(np.sum(w * y_nb) / np.sum(w))


def smap_macro_predict(
    q: np.ndarray,
    q_macro: np.ndarray,
    X_nb: np.ndarray,
    X_nb_macro: np.ndarray,
    y_nb: np.ndarray,
    theta: float = 1.0,
    ridge_lambda: float = 1e-4,
) -> Tuple[float, np.ndarray]:
    """Idea 3: Joint Asset-Macro S-Map (State-Dependent Macro Jacobians)."""
    k = len(y_nb)
    if k < 4:
        return float(np.mean(y_nb)), np.zeros(len(q_macro))

    q_joint = np.r_[q, q_macro]
    X_joint = np.column_stack([X_nb, X_nb_macro])
    D_joint = X_joint.shape[1]

    dists = np.linalg.norm(X_nb - q[None, :], axis=1)
    d_mean = np.mean(dists)
    if d_mean < 1e-9:
        return float(np.mean(y_nb)), np.zeros(len(q_macro))

    w = np.exp(-theta * dists / d_mean)
    w = np.maximum(w, 1e-6)

    sw = np.sqrt(w)
    A = np.column_stack([np.ones(k), X_joint]) * sw[:, None]
    b = y_nb * sw

    AtA = A.T @ A
    reg = np.eye(D_joint + 1) * (ridge_lambda * (np.trace(AtA) / (D_joint + 1) + 1e-6))
    reg[0, 0] = 0.0

    try:
        coef = np.linalg.solve(AtA + reg, A.T @ b)
        pred = coef[0] + np.dot(coef[1:], q_joint)
        macro_jacobians = coef[1 + len(q):]
        min_r, max_r = np.min(y_nb), np.max(y_nb)
        margin = max(abs(max_r - min_r) * 0.5, 2.0)
        return float(np.clip(pred, min_r - margin, max_r + margin)), macro_jacobians
    except (np.linalg.LinAlgError, ValueError):
        return float(np.sum(w * y_nb) / np.sum(w)), np.zeros(len(q_macro))


class OnlineConformalBracket:
    """Idea 5: Signed Online Multi-Step Split Conformal Prediction (MSCP / CSP-Adaptive)."""

    def __init__(self, alpha: float = 0.20, window: int = 126):
        self.alpha = alpha
        self.window = window
        self.res_pos = []
        self.res_neg = []

    def update(self, y_true: float, mu_hat: float, sigma_hat: float):
        sig = max(sigma_hat, 1e-4)
        e_pos = max(0.0, (y_true - mu_hat) / sig)
        e_neg = max(0.0, (mu_hat - y_true) / sig)
        self.res_pos.append(e_pos)
        self.res_neg.append(e_neg)
        if len(self.res_pos) > self.window:
            self.res_pos.pop(0)
            self.res_neg.pop(0)

    def get_bracket(self, mu_hat: float, sigma_hat: float) -> Tuple[float, float, float, float]:
        sig = max(sigma_hat, 1e-4)
        if len(self.res_pos) < 20:
            return mu_hat - 1.282 * sig, mu_hat + 1.282 * sig, 1.282, 1.282

        target_q = 1.0 - self.alpha
        n = len(self.res_pos)
        idx = int(np.ceil(target_q * (n + 1))) - 1
        idx = max(0, min(n - 1, idx))

        q_pos = float(np.sort(self.res_pos)[idx])
        q_neg = float(np.sort(self.res_neg)[idx])
        q_pos = max(q_pos, 0.5)
        q_neg = max(q_neg, 0.5)

        lo = mu_hat - q_neg * sig
        hi = mu_hat + q_pos * sig
        return lo, hi, q_neg, q_pos


class PredictiveRetrievalReranker:
    """Idea 6: Future-Supervised Predictive Retrieval Reranker r*(o_q, o_i)."""

    def __init__(self):
        self.model = None

    def fit(self, X_hist: np.ndarray, y_hist: np.ndarray, max_pairs: int = 2000):
        n = len(X_hist)
        if n < 40:
            return
        rng = np.random.default_rng(42)
        pairs_q = rng.integers(0, n, size=max_pairs)
        pairs_i = rng.integers(0, n, size=max_pairs)
        mask = pairs_q != pairs_i
        pairs_q, pairs_i = pairs_q[mask], pairs_i[mask]

        feat_diff = np.abs(X_hist[pairs_q] - X_hist[pairs_i])
        y_diff = -np.abs(y_hist[pairs_q] - y_hist[pairs_i])
        y_std = np.std(y_diff) + 1e-9
        y_scaled = (y_diff - np.mean(y_diff)) / y_std

        clf = Ridge(alpha=1.0)
        clf.fit(feat_diff, y_scaled)
        self.model = clf

    def score_pairs(self, q: np.ndarray, X_nb: np.ndarray) -> np.ndarray:
        if self.model is None or len(X_nb) == 0:
            return np.zeros(len(X_nb))
        feat_diff = np.abs(X_nb - q[None, :])
        return self.model.predict(feat_diff)


# -----------------------------------------------------------------------------
# Main Evaluation Harness
# -----------------------------------------------------------------------------

def run_smap_extensions(assets: List[str]):
    print("=" * 120)
    print("WORKSTREAM 1: S-Map Extensions & Attractor Operators (Ideas 1, 2, 3, 5, 6)")
    print(f"Assets: {assets} | Out-of-Time Window: 2016-2026 | Non-Overlapping 21-bar holding periods")
    print("=" * 120)

    panel = load_panel(refresh=False)
    if panel is None:
        raise RuntimeError("Macroeconomic panel (market_context_1d.csv) not available in data_cache/")

    t_start = time.time()
    rows = []

    for aid in assets:
        a = load_asset(aid)
        df_ohlc = load_ohlc(aid)
        highs = df_ohlc["High"].reindex(a.dates).values.astype(float) if "High" in df_ohlc.columns else None
        lows = df_ohlc["Low"].reindex(a.dates).values.astype(float) if "Low" in df_ohlc.columns else None
        vols = df_ohlc["Volume"].reindex(a.dates).values.astype(float) if "Volume" in df_ohlc.columns else None

        X_full = compute_state_features(a.p, highs, lows, vols)

        screened_macro = get_screened_drivers(aid)
        macro_cols = [c for c in screened_macro if c in panel.columns]
        if not macro_cols:
            macro_cols = ["vix_chg21", "tnx_chg21"]
        Z_macro = panel[macro_cols].reindex(a.dates).ffill().fillna(0.0).values.astype(float)

        te_indices = test_indices(a, warm=504)
        te_thin = te_indices[::H]

        train_end_idx = te_indices[0] if len(te_indices) > 0 else len(a.p) - H
        valid_pre = np.arange(100, train_end_idx - H)
        reranker = PredictiveRetrievalReranker()
        if len(valid_pre) > 100:
            reranker.fit(X_full[valid_pre], a.fwd[valid_pre] * 100.0)

        conformal = OnlineConformalBracket(alpha=0.20, window=126)

        n_queries = 0
        for t in te_thin:
            cand_indices = np.arange(28, t - H + 1)
            if len(cand_indices) < 150:
                continue

            X_tr = X_full[cand_indices]
            mu_tr = np.mean(X_tr, axis=0)
            sig_tr = np.std(X_tr, axis=0) + 1e-6
            X_tr_norm = (X_tr - mu_tr) / sig_tr

            q_norm = (X_full[t] - mu_tr) / sig_tr

            pca = PCA(n_components=min(6, X_tr.shape[1], len(cand_indices) - 1), random_state=42)
            P_tr = pca.fit_transform(X_tr_norm)
            q_P = pca.transform(q_norm.reshape(1, -1))[0]

            y_cand = ((a.p[cand_indices + H] - a.p[cand_indices]) / a.p[cand_indices]) * 100.0

            dists = np.sum((P_tr - q_P) ** 2, axis=1)
            order = np.argsort(dists)

            chosen_pos = []
            chosen_indices = []
            for o in order:
                ci = cand_indices[o]
                if any(abs(ci - ex) < 14 for ex in chosen_indices):
                    continue
                chosen_pos.append(o)
                chosen_indices.append(ci)
                if len(chosen_pos) >= 15:
                    break

            if len(chosen_pos) < 5:
                continue

            P_nb = P_tr[chosen_pos]
            y_nb = y_cand[chosen_pos]
            Z_nb = Z_macro[chosen_indices]
            q_Z = Z_macro[t]

            # 1. Base S-Map & GP-ARD
            p_base = compute_smap_knn_prediction(q_P, P_nb, y_nb, theta=1.0)
            mu_gp, sig_gp = compute_gp_ard_uncertainty(q_P, P_nb, y_nb)

            # 2. Idea 1: ARD-Metric Warped S-Map & MVE
            inv_sq_len = estimate_ard_metric(P_tr, y_cand)
            p_ard = smap_ard_predict(q_P, P_nb, y_nb, inv_sq_len, theta=1.0)
            p_mve = smap_mve_predict(q_P, P_nb, y_nb, inv_sq_len, E=3, top_coords=6)

            # 3. Idea 2: NGRC 2nd-order Reservoir S-Map
            p_ngrc = smap_ngrc_predict(q_P, P_nb, y_nb, inv_sq_len, D_top=3, theta=1.0)

            # 4. Idea 3: Joint Asset-Macro Elastic-Net S-Map
            p_macro, _ = smap_macro_predict(q_P, q_Z, P_nb, Z_nb, y_nb, theta=1.0)

            # 5. Idea 6: Future-Supervised Retrieval Reranker
            r_scores = reranker.score_pairs(X_full[t], X_full[chosen_indices])
            d_raw = np.linalg.norm(P_nb - q_P[None, :], axis=1)
            d_mean = np.mean(d_raw) + 1e-9
            w_rerank = np.exp(-1.0 * d_raw / d_mean + 0.3 * np.clip(r_scores, -2.0, 2.0))
            w_rerank = np.maximum(w_rerank, 1e-6)
            A_rr = np.column_stack([np.ones(len(y_nb)), P_nb]) * np.sqrt(w_rerank)[:, None]
            b_rr = y_nb * np.sqrt(w_rerank)
            try:
                coef_rr = np.linalg.solve(A_rr.T @ A_rr + 1e-4 * np.eye(P_nb.shape[1] + 1), A_rr.T @ b_rr)
                p_rerank = float(coef_rr[0] + np.dot(coef_rr[1:], q_P))
            except Exception:
                p_rerank = p_base

            # 6. Idea 5: Conformal Bracket
            lo_conf, hi_conf, q_neg, q_pos = conformal.get_bracket(p_base, sig_gp)
            actual_ret = float(a.fwd[t] * 100.0)
            conformal.update(actual_ret, p_base, sig_gp)

            in_conformal = float(lo_conf <= actual_ret <= hi_conf)
            in_gp = float(p_base - 1.282 * sig_gp <= actual_ret <= p_base + 1.282 * sig_gp)

            rows.append({
                "date": a.dates[t],
                "asset": aid,
                "actual": 1 if a.fwd[t] >= 0 else -1,
                "actual_ret": actual_ret,
                "smap_base_dir": 1 if p_base >= 0 else -1,
                "smap_ard_dir": 1 if p_ard >= 0 else -1,
                "smap_mve_dir": 1 if p_mve >= 0 else -1,
                "smap_ngrc_dir": 1 if p_ngrc >= 0 else -1,
                "smap_macro_dir": 1 if p_macro >= 0 else -1,
                "smap_rerank_dir": 1 if p_rerank >= 0 else -1,
                "p_base": p_base,
                "p_ard": p_ard,
                "p_mve": p_mve,
                "p_ngrc": p_ngrc,
                "p_macro": p_macro,
                "p_rerank": p_rerank,
                "sig_gp": sig_gp,
                "conf_lo": lo_conf,
                "conf_hi": hi_conf,
                "conf_width": hi_conf - lo_conf,
                "gp_width": 2 * 1.282 * sig_gp,
                "conf_covered": in_conformal,
                "gp_covered": in_gp,
            })
            n_queries += 1

        print(f"  {aid:8s}: {n_queries} queries processed ({time.time() - t_start:.0f}s elapsed)", flush=True)

    df_res = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    stamp("smap_extensions_rows.csv", df_res)

    print("-" * 120)
    print("POOLED VERDICTS VS ALWAYS LONG (21-day calendar block bootstrap CI):")
    long_ok = (df_res.actual == 1).astype(float)
    base_ok = (df_res.smap_base_dir == df_res.actual).astype(float)

    v_list = []
    v_list.append(verdict("always-long", df_res.date, long_ok, long_ok))
    v_list.append(verdict("smap_base", df_res.date, base_ok, long_ok))

    methods = ["smap_ard", "smap_mve", "smap_ngrc", "smap_macro", "smap_rerank"]
    for m in methods:
        cand_ok = (df_res[f"{m}_dir"] == df_res.actual).astype(float)
        v_list.append(verdict(m, df_res.date, cand_ok, long_ok))

    print("-" * 120)
    print("POOLED VERDICTS VS BASE S-MAP:")
    for m in methods:
        cand_ok = (df_res[f"{m}_dir"] == df_res.actual).astype(float)
        v_list.append(verdict(m, df_res.date, cand_ok, base_ok, ref_name="smap_base"))

    print("-" * 120)
    print("CONFORMAL VS GP-ARD CALIBRATION & BRACKET METRICS (Idea 5):")
    conf_cov, conf_lo, conf_hi = block_boot(df_res.date, df_res.conf_covered.values)
    gp_cov, gp_lo, gp_hi = block_boot(df_res.date, df_res.gp_covered.values)
    mean_conf_w = df_res.conf_width.mean()
    mean_gp_w = df_res.gp_width.mean()

    cal_rows = [
        {"method": "smap_conformal_80", "cov80": conf_cov * 100, "ci_lo": conf_lo * 100, "ci_hi": conf_hi * 100,
         "calibrated": conf_lo <= 0.80 <= conf_hi, "mean_width": mean_conf_w},
        {"method": "smap_gp_ard_80", "cov80": gp_cov * 100, "ci_lo": gp_lo * 100, "ci_hi": gp_hi * 100,
         "calibrated": gp_lo <= 0.80 <= gp_hi, "mean_width": mean_gp_w},
    ]
    df_cal = pd.DataFrame(cal_rows)
    stamp("smap_conformal_calibration.csv", df_cal)
    print(f"  Conformal 80% Coverage: {conf_cov*100:.1f}% CI [{conf_lo*100:.1f}%, {conf_hi*100:.1f}%] | Mean Width: {mean_conf_w:.2f}")
    print(f"  GP-ARD 80% Coverage:    {gp_cov*100:.1f}% CI [{gp_lo*100:.1f}%, {gp_hi*100:.1f}%] | Mean Width: {mean_gp_w:.2f}")

    df_verdicts = pd.DataFrame(v_list)
    stamp("smap_extensions_verdicts.csv", df_verdicts)
    print(f"Done in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test S-Map extensions across assets.")
    parser.add_argument("--assets", type=str, default="", help="Comma-separated asset list")
    args = parser.parse_args()
    selected_assets = [a.strip().upper() for a in args.assets.split(",") if a.strip()] if args.assets else list(ASSETS)
    run_smap_extensions(selected_assets)
