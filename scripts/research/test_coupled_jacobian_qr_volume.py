"""
Workstream 2: Full-Matrix 20x20 Coupled Jacobian Invariants (2026-10-17)

Evaluates exact dynamical invariants of the full coupled S-Map Jacobian J_t
(respecting the Coupled-Matrix Law: off-diagonal coupling blocks J_ij cannot be reduced to 1D slices):
  1. Test 2A: QR-Decomposed k-Volume Lyapunov Spectrum (Lambda_t^(k) < 0) for k in {1, 2, 3, 5, 10, 20}
  2. Test 2B: Medeiros & Saavedra (2023) Propagated Covariance Contraction Ratio:
              R_t = Tr(J_t Sigma_t J_t^T) / Tr(Sigma_t) < 1.0
  3. Evaluates on both the 20D raw state feature space and the 6D orthogonal PCA subspace.

Evaluation Protocol:
  - 9 liquid multi-asset classes: BTC, ETH, GOLD, GOOGL, JPY_USD, NVDA, SP500, BRK_B, WTOIL
  - Non-overlapping 21-bar holding periods from 2016 to 2026 (n=1,254 queries).
  - 2,000-draw calendar block bootstrap with 95% CIs on Active vs Inactive separation.
  - Acceptance Rule: Active-Inactive separation >= +6.0pp, 95% CI > 0, coverage in [10%, 40%].
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.linalg import eigvals, qr, svd
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.analog_engine import compute_state_features, compute_smap_knn_prediction
from scripts.research._novel_common import (
    ASSETS, H, TEST_START, WORK, AssetData, load_asset, load_ohlc,
    test_indices, verdict, stamp, block_boot, block_boot_groups
)


# -----------------------------------------------------------------------------
# Coupled Jacobian Invariant Mathematics
# -----------------------------------------------------------------------------

def fit_coupled_jacobian(
    q: np.ndarray,
    X_nb: np.ndarray,
    X_nb_fwd: np.ndarray,
    y_nb: np.ndarray,
    theta: float = 1.0,
    ridge_lambda: float = 1e-3,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Fits local coupled S-Map Jacobian J_t mapping X_0 -> X_+H.
    Returns:
        (pred_smap, J_t, c_vec)
    """
    k, d = X_nb.shape
    dists = np.linalg.norm(X_nb - q[None, :], axis=1)
    d_mean = np.mean(dists) + 1e-9
    w = np.exp(-theta * dists / d_mean)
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
        pred_smap = coef_y[0] + float(np.dot(coef_y[1:], q))
        c_vec = coef_y[1:]
    except Exception:
        pred_smap = float(np.mean(y_nb))
        c_vec = np.zeros(d)

    try:
        coef_j = np.linalg.solve(AtA + reg, A.T @ B)
        J = coef_j[1:, :]  # (d, d)
    except Exception:
        J = np.eye(d)

    return pred_smap, J, c_vec


def compute_coupled_jacobian_invariants(
    J: np.ndarray,
    X_nb: np.ndarray,
) -> Dict[str, float]:
    """
    Computes invariant metrics of the full coupled matrix J:
      1. rho: Spectral radius max |lambda_i|
      2. QR k-volume Lyapunov exponents:
         Lambda^(k) = (1/21) * sum_{m=1}^k ln(sigma_m(J))
      3. Medeiros-Saavedra (2023) covariance contraction:
         R = Tr(J Sigma J^T) / Tr(Sigma)
    """
    d = J.shape[0]

    # 1. Spectral radius
    try:
        evs = eigvals(J)
        rho = float(np.max(np.abs(evs)))
    except Exception:
        rho = 1.0

    # 2. Singular Value Spectrum & QR k-volume exponents
    try:
        U, s, Vt = svd(J)
    except Exception:
        s = np.ones(d)

    # Singular values are sorted in descending order: s[0] >= s[1] >= ...
    s_safe = np.maximum(s, 1e-6)
    cum_log_s = np.cumsum(np.log(s_safe)) / float(H)

    # 3. Medeiros & Saavedra Covariance Contraction
    try:
        Sigma = np.cov(X_nb, rowvar=False)  # (d, d)
        tr_sigma = float(np.trace(Sigma))
        if tr_sigma > 1e-8:
            Sigma_fwd = J @ Sigma @ J.T
            tr_fwd = float(np.trace(Sigma_fwd))
            cov_ratio = tr_fwd / tr_sigma
        else:
            cov_ratio = 1.0
    except Exception:
        cov_ratio = 1.0

    res = {
        "rho": rho,
        "cov_ratio": cov_ratio,
        "lambda_1": float(cum_log_s[0]),
        "lambda_2": float(cum_log_s[min(1, d - 1)]),
        "lambda_3": float(cum_log_s[min(2, d - 1)]),
        "lambda_5": float(cum_log_s[min(4, d - 1)]),
        "lambda_all": float(cum_log_s[-1]),
    }
    return res


# -----------------------------------------------------------------------------
# Main Benchmark Pipeline
# -----------------------------------------------------------------------------

def run_coupled_jacobian_qr_volume(assets: List[str] = ASSETS):
    print("=" * 120)
    print("WORKSTREAM 2: Full-Matrix Coupled Jacobian Invariants (QR k-Volume & Covariance Contraction)")
    print(f"Assets: {assets} | Out-of-Time: 2016-2026 | Non-Overlapping {H}-bar queries")
    print("=" * 120)

    rows = []
    t_start = time.time()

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

            # 6D PCA Subspace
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
            X_nb_raw = X_tr_norm[chosen_pos]
            X_nb_raw_fwd = (X_full[fwd_indices] - mu_tr) / sig_tr

            # Actual 21-day forward return
            actual_ret = ((a.p[t + H] - a.p[t]) / a.p[t]) * 100.0
            actual_dir = 1 if actual_ret > 0 else -1

            # 1. 6D Coupled Jacobian
            p_smap_6d, J_6d, _ = fit_coupled_jacobian(q_P, P_nb, P_nb_fwd, y_nb, theta=1.0)
            inv_6d = compute_coupled_jacobian_invariants(J_6d, P_nb)

            # 2. 20D Raw Feature Coupled Jacobian (ridge regularized)
            p_smap_20d, J_20d, _ = fit_coupled_jacobian(q_norm, X_nb_raw, X_nb_raw_fwd, y_nb, theta=1.0, ridge_lambda=1e-2)
            inv_20d = compute_coupled_jacobian_invariants(J_20d, X_nb_raw)

            smap_hit = 1 if (1 if p_smap_6d > 0 else -1) == actual_dir else 0

            rows.append({
                "date": a.dates[t],
                "year": a.dates[t].year,
                "asset": aid,
                "actual": actual_dir,
                "actual_ret": actual_ret,
                "smap_hit": smap_hit,
                # 6D invariants
                "rho_6d": inv_6d["rho"],
                "cov_ratio_6d": inv_6d["cov_ratio"],
                "lambda1_6d": inv_6d["lambda_1"],
                "lambda2_6d": inv_6d["lambda_2"],
                "lambda3_6d": inv_6d["lambda_3"],
                "lambda_all_6d": inv_6d["lambda_all"],
                # 20D invariants
                "rho_20d": inv_20d["rho"],
                "cov_ratio_20d": inv_20d["cov_ratio"],
                "lambda1_20d": inv_20d["lambda_1"],
                "lambda2_20d": inv_20d["lambda_2"],
                "lambda3_20d": inv_20d["lambda_3"],
                "lambda5_20d": inv_20d["lambda_5"],
                "lambda_all_20d": inv_20d["lambda_all"],
            })
            n_queries += 1

        print(f"  {aid:8s}: {n_queries} queries processed ({time.time() - t_asset:.0f}s elapsed)", flush=True)

    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    stamp("coupled_jacobian_qr_volume_rows.csv", df)

    print("\n" + "=" * 120)
    print("STABILITY GATE SEPARATION EVALUATION (Active vs Inactive Block Bootstrap):")
    print("=" * 120)

    # Evaluate candidate gates
    candidate_gates = [
        ("Idea 4: rho_6d < 1.0 (Baseline)", df.rho_6d < 1.0),
        ("Idea 4 (20D): rho_20d < 1.0", df.rho_20d < 1.0),
        ("Test 2A: Lambda_6d^(1) < 0 (1D expansion)", df.lambda1_6d < 0.0),
        ("Test 2A: Lambda_6d^(2) < 0 (2D volume contraction)", df.lambda2_6d < 0.0),
        ("Test 2A: Lambda_6d^(3) < 0 (3D volume contraction)", df.lambda3_6d < 0.0),
        ("Test 2A: Lambda_6d^(all) < 0 (Full 6D phase volume)", df.lambda_all_6d < 0.0),
        ("Test 2A (20D): Lambda_20d^(3) < 0", df.lambda3_20d < 0.0),
        ("Test 2A (20D): Lambda_20d^(5) < 0", df.lambda5_20d < 0.0),
        ("Test 2A (20D): Lambda_20d^(all) < 0", df.lambda_all_20d < 0.0),
        ("Test 2B: Medeiros Covariance Contraction (6D, R < 1.0)", df.cov_ratio_6d < 1.0),
        ("Test 2B: Medeiros Covariance Contraction (6D, R < 0.8)", df.cov_ratio_6d < 0.8),
        ("Test 2B (20D): Medeiros Covariance (20D, R < 1.0)", df.cov_ratio_20d < 1.0),
        ("Test 2B (20D): Medeiros Covariance (20D, R < 0.8)", df.cov_ratio_20d < 0.8),
    ]

    results = []
    val = df.smap_hit.values.astype(float)
    dates = df.date.values

    for name, mask_s in candidate_gates:
        mask = mask_s.values.astype(bool)
        cov = float(np.mean(mask)) * 100.0
        n_act = int(np.sum(mask))

        if n_act < 5 or n_act > len(df) - 5:
            print(f"  {name:50s} Coverage: {cov:5.1f}% (n={n_act:4d}) - Unusable coverage")
            continue

        acc_act = float(np.mean(val[mask])) * 100.0
        acc_inact = float(np.mean(val[~mask])) * 100.0
        sep, lo, hi = block_boot_groups(dates, val, mask)

        early = dates < pd.Timestamp("2021-01-01")
        late = dates >= pd.Timestamp("2021-01-01")
        sep_e = (val[mask & early].mean() - val[~mask & early].mean()) * 100.0 if (mask & early).sum() > 2 else np.nan
        sep_l = (val[mask & late].mean() - val[~mask & late].mean()) * 100.0 if (mask & late).sum() > 2 else np.nan

        accept = bool(sep * 100.0 >= 6.0 and lo * 100.0 > 0.0 and sep_e > 0.0 and sep_l > 0.0 and 10.0 <= cov <= 40.0)

        r_dict = {
            "name": name,
            "cov_pct": cov,
            "n_active": n_act,
            "acc_active": acc_act,
            "acc_inactive": acc_inact,
            "separation_pp": sep * 100.0,
            "ci_lo": lo * 100.0,
            "ci_hi": hi * 100.0,
            "sep_16_20": sep_e,
            "sep_21_26": sep_l,
            "ACCEPT": accept,
        }
        results.append(r_dict)
        print(f"  {name:52s} Cov: {cov:5.1f}% (n={n_act:4d}) | Act: {acc_act:5.2f}% Inact: {acc_inact:5.2f}% | "
              f"Sep: {r_dict['separation_pp']:+5.2f}pp CI [{r_dict['ci_lo']:+5.2f}, {r_dict['ci_hi']:+5.2f}] | "
              f"16-20: {sep_e:+5.2f} 21-26: {sep_l:+5.2f} | ACCEPT={accept}", flush=True)

    stamp("coupled_jacobian_qr_volume_verdicts.csv", pd.DataFrame(results))
    print(f"\nDone in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    run_coupled_jacobian_qr_volume()
