"""
Workstream 2: Pushing Idea 12 (DWB) Across the Unconditional Acceptance Rule via Jacobian Shrinkage (2026-10-17)
Evaluates combining S-Map tangent extrapolation in contractive regimes with
Dynamical Wasserstein Barycenter (DWB) quantile averaging in chaotic saddle regimes:
  1. smap_base:   Standard 1st-order local linear kNN on 20D PCA space (54.94%)
  2. dwb_base:    Standalone Dynamical Wasserstein Barycenter quantiles (56.46%)
  3. rule_2a:     Hard Switch: S-Map when rho(J_t) < 1.0, DWB when rho(J_t) >= 1.0
  4. rule_2b:     Sigmoid Shrinkage: gamma_t = sigmoid(3 * (rho_t - 1.0)), y = (1-gamma)*SMap + gamma*DWB
  5. rule_2c:     Contractive-Gated DWB Consensus

Evaluation Protocol:
  - 9 liquid multi-asset classes: BTC, ETH, GOLD, GOOGL, JPY_USD, NVDA, SP500, BRK_B, WTOIL
  - Non-overlapping 21-bar holding periods from 2016 to 2026 (n=1,254 queries).
  - 2,000-draw calendar block bootstrap with 95% CIs.
  - Acceptance Rule: Pooled acc > 56.50%, 95% CI lower bound > +0.10pp vs S-Map, positive in both eras.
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
from scripts.research._novel_common import (
    ASSETS, H, TEST_START, WORK, AssetData, load_asset, load_ohlc,
    test_indices, verdict, stamp, block_boot
)


# -----------------------------------------------------------------------------
# DWB & Jacobian Mathematics
# -----------------------------------------------------------------------------

def dwb_quantile_barycenter(quantiles_list: List[np.ndarray], weights: np.ndarray) -> np.ndarray:
    """Exact 1D L2 Wasserstein barycenter of quantile functions."""
    w = np.array(weights) / np.sum(weights)
    bary = np.zeros_like(quantiles_list[0])
    for q_arr, weight in zip(quantiles_list, w):
        bary += weight * q_arr
    return bary


def compute_smap_and_stability(
    q: np.ndarray,
    X_nb: np.ndarray,
    X_nb_fwd: np.ndarray,
    y_nb: np.ndarray,
    theta: float = 1.0,
    ridge_lambda: float = 1e-3,
) -> Tuple[float, float]:
    """Computes S-Map prediction and local Jacobian spectral radius rho."""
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

def run_smap_dwb_shrinkage(assets: List[str] = ASSETS):
    print("=" * 120)
    print("WORKSTREAM 2: Pushing Idea 12 (DWB) Across the Unconditional Acceptance Rule via Jacobian Shrinkage")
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

            # Actual 21-day forward return
            actual_ret = ((a.p[t + H] - a.p[t]) / a.p[t]) * 100.0
            actual_dir = 1 if actual_ret > 0 else -1

            # 1. S-Map and Local Jacobian
            p_smap, rho_t = compute_smap_and_stability(q_P, P_nb, P_nb_fwd, y_nb, theta=1.0)

            # 2. DWB 1D Quantiles across volatility terciles
            vol_sub = a.vol[cand_indices]
            terciles = np.percentile(vol_sub[np.isfinite(vol_sub)], [33.3, 66.7])
            r1_ret = y_cand[vol_sub <= terciles[0]]
            r2_ret = y_cand[(vol_sub > terciles[0]) & (vol_sub <= terciles[1])]
            r3_ret = y_cand[vol_sub > terciles[1]]

            p_grid = np.linspace(0.05, 0.95, 19)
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

            dwb_q = dwb_quantile_barycenter([q1, q2, q3], w_reg)
            p_dwb = float(dwb_q[len(dwb_q) // 2])

            # 3. Rule 2A: Hard Switch (S-Map if rho < 1, else DWB)
            p_rule_2a = p_smap if rho_t < 1.0 else p_dwb

            # 4. Rule 2B: Sigmoid Shrinkage
            gamma_t = 1.0 / (1.0 + np.exp(-3.0 * (rho_t - 1.0)))
            p_rule_2b = (1.0 - gamma_t) * p_smap + gamma_t * p_dwb

            # 5. Rule 2C: Consensus with Contractive Priority
            if rho_t < 1.0:
                p_rule_2c = p_smap
            else:
                # If both agree, high conviction; else default to DWB
                dir_smap = 1 if p_smap > 0 else -1
                dir_dwb = 1 if p_dwb > 0 else -1
                p_rule_2c = p_dwb if dir_smap != dir_dwb else 0.5 * (p_smap + p_dwb)

            rows.append({
                "date": a.dates[t],
                "year": a.dates[t].year,
                "asset": aid,
                "actual": actual_dir,
                "actual_ret": actual_ret,
                "rho_t": rho_t,
                "smap_dir": 1 if p_smap > 0 else -1,
                "dwb_dir": 1 if p_dwb > 0 else -1,
                "rule_2a_dir": 1 if p_rule_2a > 0 else -1,
                "rule_2b_dir": 1 if p_rule_2b > 0 else -1,
                "rule_2c_dir": 1 if p_rule_2c > 0 else -1,
            })
            n_queries += 1

        print(f"  {aid:8s}: {n_queries} queries processed ({time.time() - t_asset:.0f}s elapsed)", flush=True)

    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    stamp("smap_dwb_shrinkage_rows.csv", df)

    print("\n" + "=" * 120)
    print("POOLED VERDICTS VS ALWAYS LONG (21-day calendar block bootstrap CI):")
    print("=" * 120)
    long_ok = (df.actual == 1).astype(float)
    base_ok = (df.smap_dir == df.actual).astype(float)

    v_list = []
    v_list.append(verdict("always-long", df.date, long_ok, long_ok))
    v_list.append(verdict("smap_base", df.date, base_ok, long_ok))
    for m in ["dwb_dir", "rule_2a_dir", "rule_2b_dir", "rule_2c_dir"]:
        m_ok = (df[m] == df.actual).astype(float)
        v_list.append(verdict(m.replace("_dir", ""), df.date, m_ok, long_ok))

    print("\n" + "=" * 120)
    print("POOLED VERDICTS VS S-MAP BASELINE (Does it beat S-Map with 95% CI > 0?):")
    print("=" * 120)
    v_smap = []
    for m in ["dwb_dir", "rule_2a_dir", "rule_2b_dir", "rule_2c_dir"]:
        m_ok = (df[m] == df.actual).astype(float)
        v_smap.append(verdict(m.replace("_dir", ""), df.date, m_ok, base_ok, ref_name="smap_base"))

    stamp("smap_dwb_shrinkage_verdicts.csv", pd.DataFrame(v_smap))

    # Print Per-Asset Breakdown table
    print("\n" + "=" * 120)
    print("PER-ASSET BREAKDOWN TABLE (ACCURACY %)")
    print("=" * 120)
    for m in ["always_long", "smap", "dwb", "rule_2a", "rule_2b", "rule_2c"]:
        if m == "always_long":
            df[f"{m}_hit"] = (df.actual == 1).astype(int)
        elif m == "smap":
            df[f"{m}_hit"] = (df.smap_dir == df.actual).astype(int)
        else:
            df[f"{m}_hit"] = (df[f"{m}_dir"] == df.actual).astype(int)

    cols = [f"{m}_hit" for m in ["always_long", "smap", "dwb", "rule_2a", "rule_2b", "rule_2c"]]
    tbl = df.groupby("asset")[cols].mean() * 100.0
    tbl["n_bars"] = df.groupby("asset").size()
    print(tbl.round(2).to_string())

    print(f"\nDone in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    run_smap_dwb_shrinkage()
