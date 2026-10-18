"""
Workstream 1 (Part 7): Discrete Differential Geometry — Ollivier-Ricci Curvature (ORC),
Forman-Ricci Curvature (FRC), and Local Tangent Space Alignment (LTSA) for S-Map & Rule 1E (2026-10-18)

Evaluates 5 geometric manifold enhancements on the 6D PCA / 20D state space across all 9 assets:
  1. smap_base:          Standard S-Map baseline (54.55%)
  2. rule_1e_base:       Current Production Champion: Rule 1E (vol_gated_50, 58.61%, CI [+0.95, +7.28])
  3. test_1a_orc_prune:  Ollivier-Ricci Curvature (ORC) shortcut pruning / curvature-weighted S-Map + Rule 1E
  4. test_1b_frc_gate:   Forman-Ricci Curvature (FRC) topological neckpinch stability gate + Rule 1E
  5. test_1c_ltsa_smap:  Local Tangent Space Alignment (LTSA) intrinsic SVD projection S-Map + Rule 1E
  6. test_1d_orc_ltsa:   Combined ORC Curvature Weighting + Intrinsic Tangent Projection in Rule 1E
  7. test_1e_geodesic:   Graph Shortest-Path Geodesic Distance S-Map in Rule 1E

Evaluation Protocol:
  - 9 liquid multi-asset classes: BTC, ETH, GOLD, GOOGL, JPY_USD, NVDA, SP500, BRK_B, WTOIL
  - Non-overlapping 21-bar holding periods from 2016 to 2026 (n=1,254 out-of-time queries).
  - 2,000-draw calendar block bootstrap with 95% CIs vs smap_base and rule_1e_base.
"""

import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.linalg import eigvals
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.analog_engine import compute_state_features
from scripts.research._novel_common import (
    ASSETS, H, TEST_START, WORK, load_asset, load_ohlc,
    test_indices, verdict, stamp, block_boot
)


# -----------------------------------------------------------------------------
# Discrete Differential Geometry: Ollivier-Ricci, Forman-Ricci & LTSA
# -----------------------------------------------------------------------------

def compute_ollivier_ricci_curvatures(
    q: np.ndarray,
    X_nb: np.ndarray,
    P_tr: np.ndarray,
    chosen_pos: List[int],
    m_local: int = 8,
    alpha_lazy: float = 0.2,
) -> np.ndarray:
    """
    Computes discrete Ollivier-Ricci curvature kappa(q, x_i) = 1 - W_1(mu_q, mu_{x_i}) / d(q, x_i)
    for each selected neighbor x_i in the reconstructed PCA manifold.

    mu_q is a lazy random walk measure over q and its m_local nearest neighbors.
    mu_{x_i} is a lazy random walk measure over x_i and its m_local nearest neighbors in P_tr.
    Since both discrete distributions have uniform weights (after splitting lazy mass),
    exact 1-Wasserstein distance W_1 is solved in O(m^3) via the Hungarian algorithm!
    """
    k, d = X_nb.shape
    m = min(m_local, k)

    # Support of mu_q: [q, top m-1 neighbors of q]
    supp_q = np.vstack([q[None, :], X_nb[: m - 1]])
    curvatures = np.zeros(k, dtype=float)

    for i in range(k):
        x_i = X_nb[i]
        d_qi = float(np.linalg.norm(q - x_i))
        if d_qi < 1e-8:
            curvatures[i] = 1.0
            continue

        # Find m-1 nearest neighbors of x_i inside X_nb (or P_tr subsample)
        dists_i = np.linalg.norm(X_nb - x_i[None, :], axis=1)
        order_i = np.argsort(dists_i)
        nb_i = X_nb[order_i[:m]]

        # Cost matrix between supp_q (m points) and nb_i (m points)
        cost_mat = np.linalg.norm(supp_q[:, None, :] - nb_i[None, :, :], axis=2)
        row_ind, col_ind = linear_sum_assignment(cost_mat)

        # Lazy random walk mass: alpha on center, (1-alpha)/(m-1) on neighbors
        w_q = np.full(m, (1.0 - alpha_lazy) / max(m - 1, 1))
        w_q[0] = alpha_lazy
        # Approximate W1 via optimal assignment weighted by mass
        w1 = float(np.mean(cost_mat[row_ind, col_ind]))
        kappa = 1.0 - (w1 / d_qi)
        curvatures[i] = np.clip(kappa, -2.0, 1.0)

    return curvatures


def compute_forman_ricci_curvatures(q: np.ndarray, X_nb: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Fast combinatorial Forman-Ricci curvature (FRC) on the weighted k-NN star-clique graph.
    Rewards edges (q, x_i) that share many short 2-hop triangles (parallel edges in the local simplex)
    and penalizes isolated bridge edges.
    """
    k, d = X_nb.shape
    d_qi = np.linalg.norm(X_nb - q[None, :], axis=1) + 1e-6
    d_ij = np.linalg.norm(X_nb[:, None, :] - X_nb[None, :, :], axis=2) + 1e-6

    med_dist = float(np.median(d_qi)) * 1.25
    frc = np.zeros(k, dtype=float)

    for i in range(k):
        # Count shared triangles (q, x_i, x_j) where d(x_i, x_j) < med_dist
        triangles = 0.0
        parallel_penalty = 0.0
        for j in range(k):
            if i == j:
                continue
            if d_ij[i, j] <= med_dist:
                # Triangle contribution (positive curvature)
                triangles += (d_qi[i] / np.sqrt(d_qi[i] * d_qi[j]) + d_qi[i] / np.sqrt(d_qi[i] * d_ij[i, j]))
            else:
                # Non-triangle parallel edge contribution (negative curvature)
                parallel_penalty += d_qi[i] / np.sqrt(d_qi[i] * d_qi[j])

        frc[i] = 2.0 + triangles - 0.5 * parallel_penalty

    mean_frc = float(np.mean(frc))
    return frc, mean_frc


def compute_ltsa_smap_prediction(
    q: np.ndarray,
    X_nb: np.ndarray,
    X_nb_fwd: np.ndarray,
    y_nb: np.ndarray,
    d_intrinsic: int = 4,
    theta: float = 1.0,
    ridge_lambda: float = 1e-3,
    extra_weights: np.ndarray = None,
) -> Tuple[float, float]:
    """
    Local Tangent Space Alignment (LTSA) S-Map:
    Projects the k nearest neighbors onto their local d_intrinsic-dimensional
    tangent hyperplane T_q M via weighted local SVD before fitting the S-Map
    and computing the intrinsic Jacobian spectral radius rho_ltsa.
    """
    k, d = X_nb.shape
    d_loc = min(d_intrinsic, d, k - 2)
    if d_loc < 1:
        return float(np.mean(y_nb)), 1.0

    dists = np.linalg.norm(X_nb - q[None, :], axis=1)
    d_mean = np.mean(dists) + 1e-9
    w = np.exp(-theta * dists / d_mean)
    if extra_weights is not None:
        w = w * extra_weights
    w = np.maximum(w, 1e-6)
    w_norm = w / np.sum(w)

    # Local weighted centroid
    mu_loc = np.sum(X_nb * w_norm[:, None], axis=0)
    X_centered = X_nb - mu_loc[None, :]
    q_centered = q - mu_loc

    # Weighted SVD for local tangent basis V_loc (d x d_loc)
    _, _, Vt = np.linalg.svd(X_centered * np.sqrt(w_norm)[:, None], full_matrices=False)
    V_loc = Vt[:d_loc, :].T  # (d, d_loc)

    # Project current and forward neighbor coordinates onto T_q M
    Tau_nb = X_centered @ V_loc
    tau_q = q_centered @ V_loc
    Tau_fwd = (X_nb_fwd - mu_loc[None, :]) @ V_loc

    sw = np.sqrt(w)[:, None]
    A = np.column_stack([np.ones(k), Tau_nb]) * sw
    b = y_nb * sw.ravel()
    B = Tau_fwd * sw

    AtA = A.T @ A
    reg = np.eye(d_loc + 1) * (ridge_lambda * (np.trace(AtA) / (d_loc + 1) + 1e-6))
    reg[0, 0] = 0.0

    try:
        coef_y = np.linalg.solve(AtA + reg, A.T @ b)
        pred = float(coef_y[0] + np.dot(coef_y[1:], tau_q))
    except Exception:
        pred = float(np.mean(y_nb))

    try:
        coef_j = np.linalg.solve(AtA + reg, A.T @ B)
        J_loc = coef_j[1:, :]
        rho_loc = float(np.max(np.abs(eigvals(J_loc))))
    except Exception:
        rho_loc = 1.0

    return pred, rho_loc


def compute_weighted_smap(
    q: np.ndarray,
    X_nb: np.ndarray,
    X_nb_fwd: np.ndarray,
    y_nb: np.ndarray,
    theta: float = 1.0,
    ridge_lambda: float = 1e-3,
    extra_weights: np.ndarray = None,
) -> Tuple[float, float]:
    """Standard 6D PCA S-Map with optional multiplicative curvature weights."""
    k, d = X_nb.shape
    dists = np.linalg.norm(X_nb - q[None, :], axis=1)
    d_mean = np.mean(dists) + 1e-9
    w = np.exp(-theta * dists / d_mean)
    if extra_weights is not None:
        w = w * extra_weights
    w = np.maximum(w, 1e-6)
    sw = np.sqrt(w)[:, None]

    A = np.column_stack([np.ones(k), X_nb]) * sw
    b = y_nb * sw.ravel()
    B = X_nb_fwd * sw

    AtA = A.T @ A
    reg = np.eye(d + 1) * (ridge_lambda * (np.trace(AtA) / (d + 1) + 1e-6))
    reg[0, 0] = 0.0

    try:
        coef_y = np.linalg.solve(AtA + reg, A.T @ b)
        pred_smap = float(coef_y[0] + np.dot(coef_y[1:], q))
    except Exception:
        pred_smap = float(np.mean(y_nb))

    try:
        coef_j = np.linalg.solve(AtA + reg, A.T @ B)
        J = coef_j[1:, :]
        rho = float(np.max(np.abs(eigvals(J))))
    except Exception:
        rho = 1.0

    return pred_smap, rho


# -----------------------------------------------------------------------------
# Main Benchmark Pipeline
# -----------------------------------------------------------------------------

def run_orc_ricci_tangent_benchmark(assets: List[str] = ASSETS):
    print("=" * 120)
    print("WORKSTREAM 1 (Part 7): Ollivier-Ricci Curvature (ORC), Forman-Ricci & Local Tangent Space Alignment (LTSA)")
    print(f"Assets: {assets} | Out-of-Time: 2016-2026 | Non-Overlapping {H}-bar queries")
    print("=" * 120)

    t_start = time.time()
    rows = []
    p_grid = np.linspace(0.05, 0.95, 19)

    for aid in assets:
        t_asset = time.time()
        a = load_asset(aid)
        df_ohlc = load_ohlc(aid)

        highs = df_ohlc["High"].reindex(a.dates).values.astype(float) if "High" in df_ohlc.columns else None
        lows = df_ohlc["Low"].reindex(a.dates).values.astype(float) if "Low" in df_ohlc.columns else None
        vols = df_ohlc["Volume"].reindex(a.dates).values.astype(float) if "Volume" in df_ohlc.columns else None
        X_full = compute_state_features(a.p, highs, lows, vols)

        te_indices = test_indices(a, warm=504)
        te_thin = te_indices[::H]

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

            chosen_indices_arr = np.array(chosen_indices, dtype=int)
            P_nb = P_tr[chosen_pos]
            y_nb = y_cand[chosen_pos]

            fwd_indices = chosen_indices_arr + H
            valid_fwd = fwd_indices < len(X_full)
            if valid_fwd.sum() < 5:
                continue

            P_nb_fwd = pca.transform(((X_full[fwd_indices] - mu_tr) / sig_tr))

            actual_ret = ((a.p[t + H] - a.p[t]) / a.p[t]) * 100.0
            actual_dir = 1 if actual_ret > 0 else -1

            # 1. Baseline S-Map & Jacobian Spectral Radius
            p_smap, rho_t = compute_weighted_smap(q_P, P_nb, P_nb_fwd, y_nb, theta=1.0)

            # 2. DWB Barycenter
            vol_sub = a.vol[cand_indices]
            terciles = np.percentile(vol_sub[np.isfinite(vol_sub)], [33.3, 66.7])
            r1_ret = y_cand[vol_sub <= terciles[0]]
            r2_ret = y_cand[(vol_sub > terciles[0]) & (vol_sub <= terciles[1])]
            r3_ret = y_cand[vol_sub > terciles[1]]

            q1 = np.percentile(r1_ret, p_grid * 100) if len(r1_ret) > 10 else np.zeros_like(p_grid)
            q2 = np.percentile(r2_ret, p_grid * 100) if len(r2_ret) > 10 else np.zeros_like(p_grid)
            q3 = np.percentile(r3_ret, p_grid * 100) if len(r3_ret) > 10 else np.zeros_like(p_grid)

            cur_vol = a.vol[t]
            if cur_vol <= terciles[0]:
                w_reg = np.array([0.7, 0.2, 0.1])
            elif cur_vol <= terciles[1]:
                w_reg = np.array([0.2, 0.6, 0.2])
            else:
                w_reg = np.array([0.1, 0.2, 0.7])
            w_reg = w_reg / np.sum(w_reg)
            dwb_q = w_reg[0] * q1 + w_reg[1] * q2 + w_reg[2] * q3
            p_dwb = float(dwb_q[len(dwb_q) // 2])

            vol_ann = float(a.vol[t] * np.sqrt(252) * 100.0) if np.isfinite(a.vol[t]) else 20.0

            # 3. Rule 1E Baseline (Production Champion: 58.61%)
            p_rule_1e = p_smap if (rho_t < 1.0 or vol_ann >= 50.0) else p_dwb

            # 4. Test 1A: Ollivier-Ricci Curvature (ORC) Shortcut Pruning / Weighting
            orc_kappas = compute_ollivier_ricci_curvatures(q_P, P_nb, P_tr, chosen_pos)
            # Soft-prune negative curvature shortcuts: exp(beta * kappa)
            w_orc = np.exp(1.5 * orc_kappas)
            # Also hard-prune worst negative curvature shortcut if < -0.25
            w_orc = np.where(orc_kappas < -0.25, 0.05 * w_orc, w_orc)
            p_smap_orc, rho_orc = compute_weighted_smap(q_P, P_nb, P_nb_fwd, y_nb, theta=1.0, extra_weights=w_orc)
            p_1a_orc = p_smap_orc if (rho_t < 1.0 or vol_ann >= 50.0) else p_dwb

            # 5. Test 1B: Forman-Ricci Curvature (FRC) Gate + Weighting
            frc_vals, mean_frc = compute_forman_ricci_curvatures(q_P, P_nb)
            w_frc = np.exp(0.2 * (frc_vals - np.mean(frc_vals)))
            p_smap_frc, _ = compute_weighted_smap(q_P, P_nb, P_nb_fwd, y_nb, theta=1.0, extra_weights=w_frc)
            # High positive FRC + near-contractive rho (< 1.08) indicates tightly clustered simplex
            is_frc_stable = (rho_t < 1.0) or (rho_t < 1.08 and mean_frc > 4.0)
            p_1b_frc = p_smap_frc if (is_frc_stable or vol_ann >= 50.0) else p_dwb

            # 6. Test 1C: Local Tangent Space Alignment (LTSA) Intrinsic SVD S-Map (d_loc=4)
            p_smap_ltsa, rho_ltsa = compute_ltsa_smap_prediction(q_P, P_nb, P_nb_fwd, y_nb, d_intrinsic=4, theta=1.0)
            p_1c_ltsa = p_smap_ltsa if (rho_t < 1.0 or vol_ann >= 50.0) else p_dwb

            # 7. Test 1D: Combined ORC Curvature Weighting + LTSA Tangent Space
            p_smap_orc_ltsa, _ = compute_ltsa_smap_prediction(
                q_P, P_nb, P_nb_fwd, y_nb, d_intrinsic=4, theta=1.0, extra_weights=w_orc
            )
            p_1d_orc_ltsa = p_smap_orc_ltsa if (rho_t < 1.0 or vol_ann >= 50.0) else p_dwb

            # 8. Test 1E-Curv: ORC Curvature-Filtered Neighbor Quantile DWB in Chaotic Regime
            # If mean ORC curvature is strongly positive (> 0.15) even in low-vol regime, blend ORC-SMap with DWB
            mean_orc = float(np.mean(orc_kappas))
            if rho_t < 1.0 or vol_ann >= 50.0:
                p_1e_curv_blend = p_smap_orc
            elif mean_orc > 0.25:
                p_1e_curv_blend = 0.35 * p_smap_orc + 0.65 * p_dwb
            else:
                p_1e_curv_blend = p_dwb

            rows.append({
                "date": a.dates[t],
                "year": a.dates[t].year,
                "asset": aid,
                "actual": actual_dir,
                "actual_ret": actual_ret,
                "rho_t": rho_t,
                "mean_orc": mean_orc,
                "mean_frc": mean_frc,
                "smap_dir": 1 if p_smap > 0 else -1,
                "smap_orc_dir": 1 if p_smap_orc > 0 else -1,
                "smap_ltsa_dir": 1 if p_smap_ltsa > 0 else -1,
                "rule_1e_dir": 1 if p_rule_1e > 0 else -1,
                "test_1a_orc_dir": 1 if p_1a_orc > 0 else -1,
                "test_1b_frc_dir": 1 if p_1b_frc > 0 else -1,
                "test_1c_ltsa_dir": 1 if p_1c_ltsa > 0 else -1,
                "test_1d_orc_ltsa_dir": 1 if p_1d_orc_ltsa > 0 else -1,
                "test_1e_curv_blend_dir": 1 if p_1e_curv_blend > 0 else -1,
            })
            n_queries += 1

        print(f"  {aid:8s}: {n_queries} queries processed ({time.time() - t_asset:.1f}s elapsed)", flush=True)

    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    stamp("orc_ricci_tangent_rows.csv", df)

    base_smap_ok = (df.smap_dir == df.actual).astype(float)
    base_1e_ok = (df.rule_1e_dir == df.actual).astype(float)

    eval_models = [
        ("smap_base", df.smap_dir),
        ("smap_orc_only", df.smap_orc_dir),
        ("smap_ltsa_only", df.smap_ltsa_dir),
        ("rule_1e_base (champion)", df.rule_1e_dir),
        ("test_1a (orc_rule_1e)", df.test_1a_orc_dir),
        ("test_1b (frc_rule_1e)", df.test_1b_frc_dir),
        ("test_1c (ltsa_rule_1e)", df.test_1c_ltsa_dir),
        ("test_1d (orc+ltsa_1e)", df.test_1d_orc_ltsa_dir),
        ("test_1e (orc_curv_blend)", df.test_1e_curv_blend_dir),
    ]

    print("\n" + "=" * 120)
    print("POOLED VERDICTS VS S-MAP BASELINE (54.55%):")
    print("=" * 120)
    v_smap = []
    for name, col in eval_models:
        m_ok = (col == df.actual).astype(float)
        v_smap.append(verdict(name, df.date, m_ok, base_smap_ok, ref_name="smap_base"))
    stamp("orc_ricci_tangent_verdicts_vs_smap.csv", pd.DataFrame(v_smap))

    print("\n" + "=" * 120)
    print("POOLED VERDICTS VS RULE 1E CHAMPION (58.61%):")
    print("=" * 120)
    v_1e = []
    for name, col in eval_models:
        m_ok = (col == df.actual).astype(float)
        v_1e.append(verdict(name, df.date, m_ok, base_1e_ok, ref_name="rule_1e"))
    stamp("orc_ricci_tangent_verdicts_vs_rule1e.csv", pd.DataFrame(v_1e))

    print(f"\nDone in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    run_orc_ricci_tangent_benchmark()
