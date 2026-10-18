"""
Workstream 2 (Part 7): Synthesizing Rule 1E with Multiview Distance Regularization (MDR),
Sharp Soft-DTW Trajectory Consensus, and Entropic Schrödinger-Bridge DWB (2026-10-18)

Evaluates 6 advanced hybrid architectures across all 9 assets (2016-2026, n=1,254 queries):
  1. smap_base:           Standard S-Map baseline (54.55%)
  2. rule_1e_base:        Current Production Champion: Rule 1E (vol_gated_50, 58.61%, CI [+0.95, +7.28])
  3. test_2a_mdr_1e:      MDR S-Map (Chang-Ushio-Sugihara 2021) wired inside Rule 1E
  4. test_2b_sb_dwb:      Schrödinger-Bridge Entropic Continuous-Kernel DWB Barycenter + Rule 1E
  5. test_2c_softdtw_1e:  Sharp Soft-DTW Trajectory Consensus blended in Momentum / Contractive Regimes
  6. test_2d_mdr_sb:      Combined MDR S-Map + Schrödinger-Bridge Entropic DWB
  7. test_2e_trinity:     Trinity Hybrid (MDR S-Map + Soft-DTW Trajectory Consensus + Entropic SB-DWB)
"""

import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.linalg import eigvals
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.analog_engine import compute_state_features, compute_smap_knn_prediction
from scripts.research._novel_common import (
    ASSETS, H, TEST_START, WORK, load_asset, load_ohlc,
    test_indices, verdict, stamp, block_boot
)


# -----------------------------------------------------------------------------
# MDR S-Map, Sharp Soft-DTW & Entropic Schrödinger Bridge Barycenters
# -----------------------------------------------------------------------------

def evaluate_subspace_skill(X_sub: np.ndarray, y_sub: np.ndarray) -> float:
    """Fast leave-one-out Simplex projection correlation on recent training points for a 3D subspace."""
    n = len(X_sub)
    if n < 30:
        return 0.0
    idx_sample = np.linspace(0, n - 1, min(n, 90), dtype=int)
    diff = X_sub[idx_sample, None, :] - X_sub[None, idx_sample, :]
    dists = np.sum(diff ** 2, axis=2)
    np.fill_diagonal(dists, np.inf)
    nearest = np.argmin(dists, axis=1)
    y_true = y_sub[idx_sample]
    y_pred = y_sub[idx_sample[nearest]]
    if np.std(y_true) < 1e-6 or np.std(y_pred) < 1e-6:
        return 0.0
    r = float(np.corrcoef(y_true, y_pred)[0, 1])
    return max(0.0, r) if np.isfinite(r) else 0.0


def mdr_smap_predict(
    q: np.ndarray,
    X_nb: np.ndarray,
    y_nb: np.ndarray,
    views: List[Tuple[int, ...]],
    view_weights: np.ndarray,
    theta: float = 1.0,
    ridge_lambda: float = 1e-3,
) -> float:
    """Chang-Ushio-Sugihara (2021) Multiview Distance Regularized S-Map."""
    k, d = X_nb.shape
    d_mv = np.zeros(k)
    for v_idx, w_v in zip(views, view_weights):
        diff_v = X_nb[:, v_idx] - q[None, v_idx]
        d_mv += w_v * np.sqrt(np.sum(diff_v ** 2, axis=1))

    d_mean = np.mean(d_mv) + 1e-9
    w = np.exp(-theta * d_mv / d_mean)
    w = np.maximum(w, 1e-6)

    sw = np.sqrt(w)[:, None]
    A = np.column_stack([np.ones(k), X_nb]) * sw
    b = y_nb * sw.ravel()

    AtA = A.T @ A
    reg = np.eye(d + 1) * (ridge_lambda * (np.trace(AtA) / (d + 1) + 1e-6))
    reg[0, 0] = 0.0

    try:
        coef = np.linalg.solve(AtA + reg, A.T @ b)
        pred = float(coef[0] + np.dot(coef[1:], q))
        return pred
    except Exception:
        return float(np.mean(y_nb))


def compute_sharp_soft_dtw_consensus(
    prices: np.ndarray,
    chosen_indices: np.ndarray,
    dists_nb: np.ndarray,
    horizon: int = 21,
    gamma: float = 0.5,
) -> float:
    """
    Computes a Sharp Soft-DTW Consensus Trajectory over the k nearest neighbors'
    21-day forward normalized paths, weighting paths by their entropic DTW Frechet
    centrality and manifold proximity.
    """
    k = len(chosen_indices)
    paths = np.zeros((k, horizon))
    for idx_i, ci in enumerate(chosen_indices):
        p0 = prices[ci]
        if p0 > 0 and ci + horizon < len(prices):
            paths[idx_i] = ((prices[ci + 1 : ci + horizon + 1] - p0) / p0) * 100.0

    # Pairwise L2 + time-warped path discrepancy matrix (fast banded DTW approximation)
    # Shift tolerance tau in {-2, -1, 0, +1, +2} days
    cost_matrix = np.zeros((k, k))
    for i in range(k):
        for j in range(i + 1, k):
            best_d = np.mean((paths[i] - paths[j]) ** 2)
            # Check +/- 1, 2 bar phase warps
            for shift in (1, 2):
                d_s1 = np.mean((paths[i, shift:] - paths[j, :-shift]) ** 2)
                d_s2 = np.mean((paths[i, :-shift] - paths[j, shift:]) ** 2)
                best_d = min(best_d, d_s1, d_s2)
            cost_matrix[i, j] = best_d
            cost_matrix[j, i] = best_d

    # Softmin Frechet centrality weight + manifold proximity weight
    mean_cost = np.mean(cost_matrix, axis=1)
    scale_c = np.std(mean_cost) + 1e-6
    w_dtw = np.exp(-gamma * (mean_cost - np.min(mean_cost)) / scale_c)

    d_mean = np.mean(dists_nb) + 1e-6
    w_prox = np.exp(-0.5 * np.sqrt(dists_nb) / np.sqrt(d_mean))

    w_total = (w_dtw * w_prox) / np.sum(w_dtw * w_prox)
    consensus_path = np.sum(paths * w_total[:, None], axis=0)
    return float(consensus_path[-1])


def compute_schrodinger_bridge_dwb(
    y_cand: np.ndarray,
    vol_sub: np.ndarray,
    cur_vol: float,
    p_grid: np.ndarray,
    n_regimes: int = 5,
    eps_entropic: float = 0.35,
) -> float:
    """
    Entropic Schrödinger-Bridge Dynamical Wasserstein Barycenter (SB-DWB):
    Instead of coarse 3-tercile step weights [0.7, 0.2, 0.1], partitions historical
    states into n_regimes volatility-state marginals and computes the entropic
    Gibbs-kernel transition weights w_r = exp(-|z_vol(t) - z_vol(r)|^2 / (2 * eps^2))
    along the 1D Wasserstein geodesic of quantile functions.
    """
    valid = np.isfinite(vol_sub)
    v_clean = vol_sub[valid]
    y_clean = y_cand[valid]
    if len(y_clean) < 50:
        return float(np.median(y_cand))

    pcts = np.linspace(0, 100, n_regimes + 1)
    bounds = np.percentile(v_clean, pcts)

    quantiles_list = []
    regime_centers = []
    v_log = np.log(np.maximum(v_clean, 1e-6))
    mu_v, sd_v = np.mean(v_log), np.std(v_log) + 1e-6
    cur_z = (np.log(max(cur_vol, 1e-6)) - mu_v) / sd_v

    for r in range(n_regimes):
        if r == n_regimes - 1:
            mask = (v_clean >= bounds[r]) & (v_clean <= bounds[r + 1])
        else:
            mask = (v_clean >= bounds[r]) & (v_clean < bounds[r + 1])
        sub_y = y_clean[mask]
        sub_v = v_clean[mask]
        if len(sub_y) >= 8:
            q_r = np.percentile(sub_y, p_grid * 100)
            c_z = (np.log(max(float(np.median(sub_v)), 1e-6)) - mu_v) / sd_v
        else:
            q_r = np.percentile(y_clean, p_grid * 100)
            c_z = 0.0
        quantiles_list.append(q_r)
        regime_centers.append(c_z)

    regime_centers_arr = np.array(regime_centers)
    # Entropic Schrödinger bridge kernel weights
    w_sb = np.exp(-0.5 * ((cur_z - regime_centers_arr) / eps_entropic) ** 2)
    w_sb = w_sb / (np.sum(w_sb) + 1e-9)

    bary_q = np.zeros_like(p_grid)
    for q_r, w_r in zip(quantiles_list, w_sb):
        bary_q += w_r * q_r

    # Return robust L1/L2 center (trimmed median + interquartile mean)
    mid = len(bary_q) // 2
    return float(0.6 * bary_q[mid] + 0.2 * bary_q[mid - 2] + 0.2 * bary_q[mid + 2])


# -----------------------------------------------------------------------------
# Main Benchmark Pipeline
# -----------------------------------------------------------------------------

def run_mdr_softdtw_schrodinger_benchmark(assets: List[str] = ASSETS):
    print("=" * 120)
    print("WORKSTREAM 2 (Part 7): Synthesizing Rule 1E with MDR S-Map, Sharp Soft-DTW & Schrödinger-Bridge DWB")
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
            d_pca = P_tr.shape[1]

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
            dists_nb = dists[chosen_pos]

            fwd_indices = chosen_indices_arr + H
            valid_fwd = fwd_indices < len(X_full)
            if valid_fwd.sum() < 5:
                continue

            P_nb_fwd = pca.transform(((X_full[fwd_indices] - mu_tr) / sig_tr))

            actual_ret = ((a.p[t + H] - a.p[t]) / a.p[t]) * 100.0
            actual_dir = 1 if actual_ret > 0 else -1

            # 1. Standard S-Map & Jacobian Spectral Radius
            k_nb, d_nb = P_nb.shape
            d_euc = np.linalg.norm(P_nb - q_P[None, :], axis=1)
            w_s = np.maximum(np.exp(-1.0 * d_euc / (np.mean(d_euc) + 1e-9)), 1e-6)
            sw = np.sqrt(w_s)[:, None]
            A = np.column_stack([np.ones(k_nb), P_nb]) * sw
            b = y_nb * sw.ravel()
            B = P_nb_fwd * sw
            AtA = A.T @ A
            reg = np.eye(d_nb + 1) * (1e-3 * (np.trace(AtA) / (d_nb + 1) + 1e-6))
            reg[0, 0] = 0.0
            try:
                coef_y = np.linalg.solve(AtA + reg, A.T @ b)
                p_smap = float(coef_y[0] + np.dot(coef_y[1:], q_P))
                coef_j = np.linalg.solve(AtA + reg, A.T @ B)
                rho_t = float(np.max(np.abs(eigvals(coef_j[1:, :]))))
            except Exception:
                p_smap = float(np.mean(y_nb))
                rho_t = 1.0

            # 2. Standard 3-Tercile DWB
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

            # 4. MDR S-Map computation
            subspaces = list(combinations(range(d_pca), min(3, d_pca)))
            recent_tr = np.arange(max(0, len(P_tr) - 250), len(P_tr))
            skills = [evaluate_subspace_skill(P_tr[recent_tr][:, s], y_cand[recent_tr]) for s in subspaces]
            top_k_idx = np.argsort(skills)[-min(8, len(subspaces)):]
            top_views = [subspaces[i] for i in top_k_idx]
            top_skills = np.array([skills[i] for i in top_k_idx])
            w_skills = top_skills / (np.sum(top_skills) + 1e-9) if np.sum(top_skills) > 0 else np.ones(len(top_views)) / len(top_views)
            p_mdr = mdr_smap_predict(q_P, P_nb, y_nb, top_views, w_skills, theta=1.0)

            # Test 2A: MDR S-Map wired inside Rule 1E
            p_2a_mdr_1e = p_mdr if (rho_t < 1.0 or vol_ann >= 50.0) else p_dwb

            # 5. Entropic Schrödinger-Bridge DWB
            p_sb_dwb = compute_schrodinger_bridge_dwb(y_cand, vol_sub, cur_vol, p_grid, n_regimes=5, eps_entropic=0.40)

            # Test 2B: Rule 1E with Entropic SB-DWB
            p_2b_sb_1e = p_smap if (rho_t < 1.0 or vol_ann >= 50.0) else p_sb_dwb

            # 6. Sharp Soft-DTW Consensus Trajectory
            p_softdtw = compute_sharp_soft_dtw_consensus(a.p, chosen_indices_arr, dists_nb, horizon=H, gamma=0.5)

            # Test 2C: Soft-DTW + S-Map Consensus in Momentum Expansion, DWB in Chaotic
            p_smap_dtw_blend = 0.65 * p_smap + 0.35 * p_softdtw
            p_2c_softdtw_1e = p_smap_dtw_blend if (rho_t < 1.0 or vol_ann >= 50.0) else p_dwb

            # Test 2D: MDR S-Map + Entropic SB-DWB
            p_2d_mdr_sb = p_mdr if (rho_t < 1.0 or vol_ann >= 50.0) else p_sb_dwb

            # Test 2E: Trinity Hybrid (MDR + Soft-DTW in active regimes, Entropic SB-DWB in chaotic)
            p_mdr_dtw = 0.65 * p_mdr + 0.35 * p_softdtw
            p_2e_trinity = p_mdr_dtw if (rho_t < 1.0 or vol_ann >= 50.0) else p_sb_dwb

            rows.append({
                "date": a.dates[t],
                "year": a.dates[t].year,
                "asset": aid,
                "actual": actual_dir,
                "actual_ret": actual_ret,
                "smap_dir": 1 if p_smap > 0 else -1,
                "mdr_dir": 1 if p_mdr > 0 else -1,
                "softdtw_dir": 1 if p_softdtw > 0 else -1,
                "dwb_dir": 1 if p_dwb > 0 else -1,
                "sb_dwb_dir": 1 if p_sb_dwb > 0 else -1,
                "rule_1e_dir": 1 if p_rule_1e > 0 else -1,
                "test_2a_mdr_1e_dir": 1 if p_2a_mdr_1e > 0 else -1,
                "test_2b_sb_1e_dir": 1 if p_2b_sb_1e > 0 else -1,
                "test_2c_softdtw_1e_dir": 1 if p_2c_softdtw_1e > 0 else -1,
                "test_2d_mdr_sb_dir": 1 if p_2d_mdr_sb > 0 else -1,
                "test_2e_trinity_dir": 1 if p_2e_trinity > 0 else -1,
            })
            n_queries += 1

        print(f"  {aid:8s}: {n_queries} queries processed ({time.time() - t_asset:.1f}s elapsed)", flush=True)

    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    stamp("mdr_softdtw_schrodinger_rows.csv", df)

    base_smap_ok = (df.smap_dir == df.actual).astype(float)
    base_1e_ok = (df.rule_1e_dir == df.actual).astype(float)

    eval_models = [
        ("smap_base", df.smap_dir),
        ("mdr_only", df.mdr_dir),
        ("softdtw_only", df.softdtw_dir),
        ("dwb_3tercile", df.dwb_dir),
        ("sb_dwb_entropic", df.sb_dwb_dir),
        ("rule_1e_base (champion)", df.rule_1e_dir),
        ("test_2a (mdr_rule_1e)", df.test_2a_mdr_1e_dir),
        ("test_2b (sb_dwb_rule_1e)", df.test_2b_sb_1e_dir),
        ("test_2c (softdtw_rule_1e)", df.test_2c_softdtw_1e_dir),
        ("test_2d (mdr+sb_dwb)", df.test_2d_mdr_sb_dir),
        ("test_2e (trinity_hybrid)", df.test_2e_trinity_dir),
    ]

    print("\n" + "=" * 120)
    print("POOLED VERDICTS VS S-MAP BASELINE (54.55%):")
    print("=" * 120)
    v_smap = []
    for name, col in eval_models:
        m_ok = (col == df.actual).astype(float)
        v_smap.append(verdict(name, df.date, m_ok, base_smap_ok, ref_name="smap_base"))
    stamp("mdr_softdtw_schrodinger_verdicts_vs_smap.csv", pd.DataFrame(v_smap))

    print("\n" + "=" * 120)
    print("POOLED VERDICTS VS RULE 1E CHAMPION (58.61%):")
    print("=" * 120)
    v_1e = []
    for name, col in eval_models:
        m_ok = (col == df.actual).astype(float)
        v_1e.append(verdict(name, df.date, m_ok, base_1e_ok, ref_name="rule_1e"))
    stamp("mdr_softdtw_schrodinger_verdicts_vs_rule1e.csv", pd.DataFrame(v_1e))

    print(f"\nDone in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    run_mdr_softdtw_schrodinger_benchmark()
