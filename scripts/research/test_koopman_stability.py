"""
Research Workstream: Koopman Operators, Dynamical Stability & Barycenters (2026-10-17)
Evaluates Ideas 4, 7, 8, 12, 13 across all 9 assets:
  1. smap_lyapunov: Idea 4 - Local S-Map Lyapunov Exponent (LE_t) & spectral radius stability gate
  2. hdmdc:          Idea 7 - Hankel Dynamic Mode Decomposition with Control (forced Koopman operator)
  3. iw_edmd:        Idea 8 - Locally Importance-Weighted Extended DMD (RBF + Casimir Koopman observables)
  4. dwb_quantiles:  Idea 12 - Dynamical Wasserstein Barycenters for regime-transition quantile mixing
  5. soft_dtw_smap:  Idea 13 - Sharp Soft-DTW consensus trajectory alignment inside S-Map

Evaluation Protocol:
  - Causal features only, historical analogs strictly preceding t - 21.
  - Non-overlapping 21-day test bars from 2016-01-01 to 2026.
  - Acceptance Rule: Pooled difference > 0, 95% 21-day calendar block bootstrap CI > 0,
    and outperformance in both 2016-2020 and 2021-2026.
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.linalg import eigvals
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.analog_engine import compute_state_features, compute_smap_knn_prediction
from core.market_context import load_panel, get_screened_drivers
from scripts.research._novel_common import (
    ASSETS, H, TEST_START, WORK, AssetData, load_asset, load_ohlc,
    test_indices, verdict, stamp, block_boot, block_boot_groups
)


# -----------------------------------------------------------------------------
# Mathematical Core Functions
# -----------------------------------------------------------------------------

def compute_local_lyapunov_exponent(
    q: np.ndarray,
    X_nb: np.ndarray,
    X_nb_fwd: np.ndarray,
    theta: float = 1.0,
    ridge_lambda: float = 1e-3,
) -> Tuple[float, float]:
    """
    Idea 4: Local S-Map Jacobian & Lyapunov Exponent.
    Fits local linear transition matrix J_t mapping X_0 -> X_+H:
        X_+H ~ J_t * X_0
    Computes spectral radius rho(J_t) = max |lambda_i(J_t)| and LE_t = (1/H) * ln(rho(J_t)).
    LE_t < 0 indicates a contractive stable basin; LE_t > 0 indicates chaotic saddle divergence.
    """
    k, D = X_nb.shape
    if k < D + 2:
        return 0.0, 1.0

    dists = np.linalg.norm(X_nb - q[None, :], axis=1)
    d_mean = np.mean(dists) + 1e-9
    w = np.exp(-theta * dists / d_mean)
    w = np.maximum(w, 1e-6)

    sw = np.sqrt(w)[:, None]
    A = np.column_stack([np.ones(k), X_nb]) * sw
    B = X_nb_fwd * sw

    AtA = A.T @ A
    reg = np.eye(D + 1) * (ridge_lambda * (np.trace(AtA) / (D + 1) + 1e-6))
    reg[0, 0] = 0.0

    try:
        coef = np.linalg.solve(AtA + reg, A.T @ B)
        # J is the (D, D) slope matrix
        J = coef[1:, :]
        evs = eigvals(J)
        rho = float(np.max(np.abs(evs)))
        le = float((1.0 / H) * np.log(max(rho, 1e-6)))
        return le, rho
    except Exception:
        return 0.0, 1.0


def hdmdc_predict(
    H_x_past: np.ndarray,
    H_u_past: np.ndarray,
    H_x_fwd: np.ndarray,
    q_x: np.ndarray,
    q_u: np.ndarray,
    rank: int = 4,
    gamma: float = 1e-3,
) -> float:
    """
    Idea 7: Hankel Dynamic Mode Decomposition with Control (HDMDc).
    Stacks delay-embedded Hankel states and macro control inputs:
        x_{j+H} = A * x_j + B * u_j
    Solves for [A, B] via truncated SVD of Omega = [H_x; H_u].
    """
    n_samples = H_x_past.shape[0]
    if n_samples < rank + 2:
        return float(np.mean(H_x_fwd[:, 0]))

    Omega = np.column_stack([H_x_past, H_u_past])
    D_omega = Omega.shape[1]

    try:
        U, s, Vt = np.linalg.svd(Omega, full_matrices=False)
        r = min(rank, len(s))
        Ur = U[:, :r]
        sr = s[:r]
        Vtr = Vt[:r, :]

        # Pseudo-inverse of Omega: V_r * diag(1/s_r) * U_r^T
        Omega_pinv = (Vtr.T / sr[None, :]) @ Ur.T
        AB = H_x_fwd.T @ Omega_pinv

        q_joint = np.r_[q_x, q_u]
        pred_vec = AB @ q_joint
        return float(pred_vec[0])
    except Exception:
        return float(np.mean(H_x_fwd[:, 0]))


def iw_edmd_predict(
    q: np.ndarray,
    X_nb: np.ndarray,
    y_nb: np.ndarray,
    n_rbf: int = 4,
    theta: float = 1.0,
    ridge_lambda: float = 1e-3,
) -> float:
    """
    Idea 8: Locally Importance-Weighted Extended DMD (IW-EDMD).
    Lifts state into dictionary of nonlinear observables: psi(x) = [x, exp(-||x - c_k||^2 / 2sigma^2)].
    Weighted by S-Map localization kernel w_i(theta).
    """
    k, D = X_nb.shape
    if k < n_rbf + D + 2:
        return float(np.mean(y_nb))

    # Centers for RBF observables from neighbor spread
    centers = X_nb[np.linspace(0, k - 1, n_rbf).astype(int)]
    sig2 = float(np.median(np.sum((X_nb - np.mean(X_nb, axis=0)) ** 2, axis=1))) + 1e-6

    def lift(X_mat):
        # Linear + RBF observables
        diffs = X_mat[:, None, :] - centers[None, :, :]
        rbfs = np.exp(-0.5 * np.sum(diffs ** 2, axis=2) / sig2)
        return np.column_stack([X_mat, rbfs])

    Psi_nb = lift(X_nb)
    Psi_q = lift(q[None, :])[0]
    D_psi = Psi_nb.shape[1]

    dists = np.linalg.norm(X_nb - q[None, :], axis=1)
    d_mean = np.mean(dists) + 1e-9
    w = np.exp(-theta * dists / d_mean)
    w = np.maximum(w, 1e-6)

    sw = np.sqrt(w)[:, None]
    A = np.column_stack([np.ones(k), Psi_nb]) * sw
    b = y_nb * np.sqrt(w)

    AtA = A.T @ A
    reg = np.eye(D_psi + 1) * (ridge_lambda * (np.trace(AtA) / (D_psi + 1) + 1e-6))
    reg[0, 0] = 0.0

    try:
        coef = np.linalg.solve(AtA + reg, A.T @ b)
        pred = coef[0] + np.dot(coef[1:], Psi_q)
        min_r, max_r = np.min(y_nb), np.max(y_nb)
        margin = max(abs(max_r - min_r) * 0.5, 2.0)
        return float(np.clip(pred, min_r - margin, max_r + margin))
    except Exception:
        return float(np.sum(w * y_nb) / np.sum(w))


def dwb_quantile_barycenter(
    regime_quantiles: List[np.ndarray],
    weights: np.ndarray,
) -> np.ndarray:
    """
    Idea 12: Dynamical Wasserstein Barycenters for 1D quantile mixing.
    Exact closed form in 1D: Q_bary(p) = sum_r w_r * Q_r(p).
    """
    W = np.asarray(weights) / (np.sum(weights) + 1e-9)
    res = np.zeros_like(regime_quantiles[0])
    for r, q_r in enumerate(regime_quantiles):
        res += W[r] * q_r
    return res


def soft_dtw_align_trajectories(
    trajectories: np.ndarray,
    gamma: float = 0.1,
) -> np.ndarray:
    """
    Idea 13: Phase-aligned consensus trajectory via Soft-DTW barycentric warping.
    Takes (k, H) neighbor trajectories and returns (k, H) warped aligned trajectories.
    """
    k, length = trajectories.shape
    if k < 2:
        return trajectories

    # Initial consensus: median trajectory
    bary = np.median(trajectories, axis=0)
    aligned = np.zeros_like(trajectories)

    for i in range(k):
        traj = trajectories[i]
        # Soft alignment matrix approximation using Gaussian pairwise cost
        cost = (traj[:, None] - bary[None, :]) ** 2
        # Softmin alignment weights
        W_align = np.exp(-cost / max(gamma, 1e-3))
        W_align /= (W_align.sum(axis=0, keepdims=True) + 1e-9)
        aligned[i] = traj @ W_align

    return aligned


# -----------------------------------------------------------------------------
# Main Evaluation Harness
# -----------------------------------------------------------------------------

def run_koopman_stability(assets: List[str]):
    print("=" * 120)
    print("WORKSTREAM 2: Koopman Operators, Dynamical Stability & Barycenters (Ideas 4, 7, 8, 12, 13)")
    print(f"Assets: {assets} | Out-of-Time Window: 2016-2026 | Non-Overlapping 21-bar holding periods")
    print("=" * 120)

    panel = load_panel(refresh=False)
    if panel is None:
        raise RuntimeError("Macro panel not found")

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
        macro_cols = [c for c in screened_macro if c in panel.columns] or ["vix_chg21", "tnx_chg21"]
        Z_macro = panel[macro_cols].reindex(a.dates).ffill().fillna(0.0).values.astype(float)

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

            # Future PCA coordinates for neighbors
            fwd_indices = chosen_indices_arr + H
            # Ensure fwd_indices are within bounds
            valid_fwd = fwd_indices < len(X_full)
            if valid_fwd.sum() < 5:
                continue

            P_nb_fwd = pca.transform(((X_full[fwd_indices] - mu_tr) / sig_tr))

            # 1. Base S-Map
            p_base = compute_smap_knn_prediction(q_P, P_nb, y_nb, theta=1.0)

            # 2. Idea 4: Local S-Map Lyapunov Exponent (LE_t)
            le_t, rho_t = compute_local_lyapunov_exponent(q_P, P_nb, P_nb_fwd, theta=1.0)
            is_contractive = bool(le_t < 0.0)

            # 3. Idea 7: HDMDc (Hankel DMD with Control)
            H_x_past = P_nb
            H_u_past = Z_macro[chosen_indices_arr]
            H_x_fwd = P_nb_fwd
            q_x = q_P
            q_u = Z_macro[t]
            p_hdmdc_pca0 = hdmdc_predict(H_x_past, H_u_past, H_x_fwd, q_x, q_u, rank=3)
            # Project PCA 0 change to return direction
            p_hdmdc = p_base + 0.5 * (p_hdmdc_pca0 - q_P[0])

            # 4. Idea 8: IW-EDMD
            p_edmd = iw_edmd_predict(q_P, P_nb, y_nb, n_rbf=4, theta=1.0)

            # 5. Idea 13: Sharp Soft-DTW Trajectory S-Map
            # Build 21-bar forward trajectories for neighbors
            trajs = []
            for ci in chosen_indices:
                p_seg = a.p[ci : ci + H + 1]
                if len(p_seg) == H + 1 and p_seg[0] > 0:
                    trajs.append((p_seg[1:] - p_seg[0]) / p_seg[0] * 100.0)
                else:
                    trajs.append(np.full(H, 0.0))
            trajs_mat = np.array(trajs)
            aligned_trajs = soft_dtw_align_trajectories(trajs_mat, gamma=0.1)
            y_aligned_terminal = aligned_trajs[:, -1]
            p_dtw_smap = compute_smap_knn_prediction(q_P, P_nb, y_aligned_terminal, theta=1.0)

            # 6. Idea 12: Dynamical Wasserstein Barycenter (DWB) 1D Quantiles
            # Build quantiles for low, medium, high vol terciles
            vol_sub = a.vol[cand_indices]
            terciles = np.percentile(vol_sub[np.isfinite(vol_sub)], [33.3, 66.7])
            r1_ret = y_cand[vol_sub <= terciles[0]]
            r2_ret = y_cand[(vol_sub > terciles[0]) & (vol_sub <= terciles[1])]
            r3_ret = y_cand[vol_sub > terciles[1]]

            p_grid = np.linspace(0.05, 0.95, 19)
            q1 = np.percentile(r1_ret, p_grid * 100) if len(r1_ret) > 10 else np.zeros_like(p_grid)
            q2 = np.percentile(r2_ret, p_grid * 100) if len(r2_ret) > 10 else np.zeros_like(p_grid)
            q3 = np.percentile(r3_ret, p_grid * 100) if len(r3_ret) > 10 else np.zeros_like(p_grid)

            # Continuous weights from current volatility
            cur_vol = a.vol[t]
            if cur_vol <= terciles[0]:
                w_reg = np.array([0.7, 0.2, 0.1])
            elif cur_vol <= terciles[1]:
                w_reg = np.array([0.2, 0.6, 0.2])
            else:
                w_reg = np.array([0.1, 0.2, 0.7])

            dwb_q = dwb_quantile_barycenter([q1, q2, q3], w_reg)
            dwb_median = float(dwb_q[len(dwb_q) // 2])
            # S-Map shifted by DWB regime expectation
            p_dwb_smap = 0.5 * p_base + 0.5 * dwb_median

            actual_dir = 1 if a.fwd[t] >= 0 else -1
            actual_ret = float(a.fwd[t] * 100.0)

            rows.append({
                "date": a.dates[t],
                "asset": aid,
                "actual": actual_dir,
                "actual_ret": actual_ret,
                "smap_base_dir": 1 if p_base >= 0 else -1,
                "hdmdc_dir": 1 if p_hdmdc >= 0 else -1,
                "edmd_dir": 1 if p_edmd >= 0 else -1,
                "dtw_dir": 1 if p_dtw_smap >= 0 else -1,
                "dwb_dir": 1 if p_dwb_smap >= 0 else -1,
                "le_t": le_t,
                "rho_t": rho_t,
                "contractive": is_contractive,
                "p_base": p_base,
                "p_hdmdc": p_hdmdc,
                "p_edmd": p_edmd,
                "p_dtw": p_dtw_smap,
                "p_dwb": p_dwb_smap,
            })
            n_queries += 1

        print(f"  {aid:8s}: {n_queries} queries processed ({time.time() - t_start:.0f}s elapsed)", flush=True)

    df_res = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    stamp("koopman_stability_rows.csv", df_res)

    print("-" * 120)
    print("POOLED VERDICTS VS ALWAYS LONG (21-day calendar block bootstrap CI):")
    long_ok = (df_res.actual == 1).astype(float)
    base_ok = (df_res.smap_base_dir == df_res.actual).astype(float)

    v_list = []
    v_list.append(verdict("always-long", df_res.date, long_ok, long_ok))
    v_list.append(verdict("smap_base", df_res.date, base_ok, long_ok))

    methods = ["hdmdc", "edmd", "dtw", "dwb"]
    for m in methods:
        cand_ok = (df_res[f"{m}_dir"] == df_res.actual).astype(float)
        v_list.append(verdict(m, df_res.date, cand_ok, long_ok))

    print("-" * 120)
    print("POOLED VERDICTS VS BASE S-MAP:")
    for m in methods:
        cand_ok = (df_res[f"{m}_dir"] == df_res.actual).astype(float)
        v_list.append(verdict(m, df_res.date, cand_ok, base_ok, ref_name="smap_base"))

    print("-" * 120)
    print("LYAPUNOV STABILITY GATING TEST (Idea 4 - Contractive LE_t < 0 vs Chaotic LE_t >= 0):")
    mask_contractive = df_res.contractive.values
    obs_diff, ci_lo, ci_hi = block_boot_groups(df_res.date, base_ok.values, mask_contractive)
    acc_contractive = base_ok[mask_contractive].mean() * 100.0 if mask_contractive.sum() > 0 else 0.0
    acc_chaotic = base_ok[~mask_contractive].mean() * 100.0 if (~mask_contractive).sum() > 0 else 0.0
    share_contractive = mask_contractive.mean() * 100.0

    print(f"  Contractive Share (LE_t < 0): {share_contractive:.1f}%")
    print(f"  Contractive Acc: {acc_contractive:.2f}% | Chaotic Acc: {acc_chaotic:.2f}% | "
          f"Separation Diff: {obs_diff * 100:+.2f}pp CI [{ci_lo * 100:+.2f}pp, {ci_hi * 100:+.2f}pp] | "
          f"Gate Validated: {ci_lo > 0}")

    df_lyapunov = pd.DataFrame([{
        "share_contractive_pct": share_contractive,
        "acc_contractive_pct": acc_contractive,
        "acc_chaotic_pct": acc_chaotic,
        "separation_diff_pp": obs_diff * 100,
        "ci_lo": ci_lo * 100,
        "ci_hi": ci_hi * 100,
        "gate_validated": ci_lo > 0,
    }])
    stamp("lyapunov_stability_gate.csv", df_lyapunov)

    df_verdicts = pd.DataFrame(v_list)
    stamp("koopman_stability_verdicts.csv", df_verdicts)
    print(f"Done in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test Koopman operators & Lyapunov stability across assets.")
    parser.add_argument("--assets", type=str, default="", help="Comma-separated asset list")
    args = parser.parse_args()
    selected_assets = [a.strip().upper() for a in args.assets.split(",") if a.strip()] if args.assets else list(ASSETS)
    run_koopman_stability(selected_assets)
