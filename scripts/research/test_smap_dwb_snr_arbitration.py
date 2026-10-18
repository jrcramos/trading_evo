"""
Test Plan from Google Argon: Studentized Signal-to-Noise Ratio (SNR) Disagreement Arbitration
Between S-Map and Dynamical Wasserstein Barycenter (DWB).

Context:
Rule 2A achieved 58.29% pooled accuracy (+3.75pp vs S-Map, beating S-Map on 7 of 9 assets),
positive in both sub-eras (+2.99pp and +4.38pp), but its 95% calendar block bootstrap CI
narrowly grazed zero at [-0.09pp, +7.67pp] because it blindly deferred to DWB 100% of the time
on chaotic bars (rho >= 1), which hurt crypto performance (BTC: 55.6% vs 61.5%; ETH: 47.5% vs 53.1%).

Google Argon's Proposed Mechanism:
On disagreement bars where rho_t >= 1 and sign(y_smap) != sign(y_dwb),
instead of letting DWB win 100% of the time, compare each model's Studentized SNR:
    z_{S-Map, t} = |y_hat_{S-Map, t}| / sigma_{S-Map, resid}
    vs.
    z_{DWB, t}   = |y_hat_{DWB, t}|   / IQR_{DWB, t}

If z_{S-Map} > z_{DWB}, S-Map wins the tiebreak (its local tangent fit is crisp and high-conviction).
Otherwise, DWB wins (its quantile distribution is concentrated with clear directional skew).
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

from core.analog_engine import compute_state_features
from scripts.research._novel_common import (
    ASSETS, H, TEST_START, WORK, AssetData, load_asset, load_ohlc,
    test_indices, verdict, stamp, block_boot
)


def dwb_quantile_barycenter(quantiles_list: List[np.ndarray], weights: np.ndarray) -> np.ndarray:
    """Exact 1D L2 Wasserstein barycenter of quantile functions."""
    w = np.array(weights) / np.sum(weights)
    bary = np.zeros_like(quantiles_list[0])
    for q_arr, weight in zip(quantiles_list, w):
        bary += weight * q_arr
    return bary


def compute_smap_stability_and_snr(
    q: np.ndarray,
    X_nb: np.ndarray,
    X_nb_fwd: np.ndarray,
    y_nb: np.ndarray,
    theta: float = 1.0,
    ridge_lambda: float = 1e-3,
) -> Tuple[float, float, float, float]:
    """
    Computes S-Map prediction, Jacobian spectral radius rho,
    and weighted residual standard deviation sigma_resid.
    Returns: (pred_smap, rho, sigma_resid, z_smap)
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

    # Fit S-Map hyperplane
    try:
        coef_y = np.linalg.solve(AtA + reg, A.T @ b)
        pred_smap = float(coef_y[0] + np.dot(coef_y[1:], q))
        # Weighted residuals
        y_hat_nb = coef_y[0] + X_nb @ coef_y[1:]
        resids = y_nb - y_hat_nb
        weighted_var = np.sum(w * (resids ** 2)) / (np.sum(w) + 1e-9)
        sigma_resid = float(np.sqrt(max(1e-6, weighted_var)))
    except Exception:
        pred_smap = float(np.mean(y_nb))
        sigma_resid = float(np.std(y_nb) + 1e-6)

    # Fit Jacobian for stability
    try:
        coef_j = np.linalg.solve(AtA + reg, A.T @ B)
        J = coef_j[1:, :]
        rho = float(np.max(np.abs(eigvals(J))))
    except Exception:
        rho = 1.0

    z_smap = abs(pred_smap) / (sigma_resid + 1e-6)
    return pred_smap, rho, sigma_resid, z_smap


def compute_dwb_and_snr(
    y_cand: np.ndarray,
    vol_sub: np.ndarray,
    cur_vol: float,
    terciles: np.ndarray,
    p_grid: np.ndarray,
) -> Tuple[float, float, float]:
    """
    Computes DWB median return, interquartile range (IQR), and Studentized SNR z_dwb.
    Returns: (p_dwb, iqr_dwb, z_dwb)
    """
    r1_ret = y_cand[vol_sub <= terciles[0]]
    r2_ret = y_cand[(vol_sub > terciles[0]) & (vol_sub <= terciles[1])]
    r3_ret = y_cand[vol_sub > terciles[1]]

    q1 = np.percentile(r1_ret, p_grid * 100) if len(r1_ret) > 10 else np.zeros_like(p_grid)
    q2 = np.percentile(r2_ret, p_grid * 100) if len(r2_ret) > 10 else np.zeros_like(p_grid)
    q3 = np.percentile(r3_ret, p_grid * 100) if len(r3_ret) > 10 else np.zeros_like(p_grid)

    if cur_vol <= terciles[0]:
        w_reg = np.array([0.7, 0.2, 0.1])
    elif cur_vol <= terciles[1]:
        w_reg = np.array([0.2, 0.6, 0.2])
    else:
        w_reg = np.array([0.1, 0.2, 0.7])

    dwb_q = dwb_quantile_barycenter([q1, q2, q3], w_reg)
    
    # Median is at p=0.50
    p_dwb = float(np.interp(0.50, p_grid, dwb_q))
    
    # Interquartile range (IQR = Q75 - Q25)
    q75 = float(np.interp(0.75, p_grid, dwb_q))
    q25 = float(np.interp(0.25, p_grid, dwb_q))
    iqr_dwb = float(max(1e-4, q75 - q25))
    
    z_dwb = abs(p_dwb) / iqr_dwb
    return p_dwb, iqr_dwb, z_dwb


def run_argon_snr_arbitration(assets: List[str] = ASSETS):
    print("=" * 120)
    print("GOOGLE ARGON TEST: Studentized SNR Disagreement Arbitration (S-Map vs DWB)")
    print(f"Assets: {assets} | Out-of-Time: 2016-2026 | Non-Overlapping {H}-bar queries")
    print("=" * 120)

    rows = []
    t_start = time.time()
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

            # 1. S-Map + Local Jacobian + Residual Standard Error
            p_smap, rho_t, sig_smap, z_smap = compute_smap_stability_and_snr(
                q_P, P_nb, P_nb_fwd, y_nb, theta=1.0
            )

            # 2. DWB Quantiles + IQR + SNR
            vol_sub = a.vol[cand_indices]
            terciles = np.percentile(vol_sub[np.isfinite(vol_sub)], [33.3, 66.7])
            p_dwb, iqr_dwb, z_dwb = compute_dwb_and_snr(
                y_cand, vol_sub, a.vol[t], terciles, p_grid
            )

            dir_smap = 1 if p_smap > 0 else -1
            dir_dwb = 1 if p_dwb > 0 else -1
            disagreement = (dir_smap != dir_dwb)

            # Baseline Rule 2A: Hard Switch (S-Map if rho < 1, else DWB 100%)
            dir_rule_2a = dir_smap if rho_t < 1.0 else dir_dwb

            # Argon Proposal 1: Direct SNR Arbitration on Disagreement Bars
            # If rho < 1.0: S-Map (contractive)
            # If rho >= 1.0 and agreement: consensus direction
            # If rho >= 1.0 and disagreement: choose model with higher studentized SNR
            if rho_t < 1.0:
                dir_argon_snr = dir_smap
                chosen_model = "smap_contractive"
            else:
                if not disagreement:
                    dir_argon_snr = dir_smap  # They agree
                    chosen_model = "consensus"
                else:
                    if z_smap > z_dwb:
                        dir_argon_snr = dir_smap
                        chosen_model = "smap_snr_win"
                    else:
                        dir_argon_snr = dir_dwb
                        chosen_model = "dwb_snr_win"

            # Argon Proposal 2: Ratio/Threshold Margin (z_smap > 1.25 * z_dwb)
            # Gives DWB a slight edge on chaotic bars unless S-Map SNR is substantially higher
            if rho_t < 1.0:
                dir_argon_snr_125 = dir_smap
            else:
                if not disagreement:
                    dir_argon_snr_125 = dir_smap
                else:
                    dir_argon_snr_125 = dir_smap if z_smap > 1.25 * z_dwb else dir_dwb

            # Argon Proposal 3: S-Map SNR Threshold (z_smap > 0.50 retains S-Map)
            if rho_t < 1.0:
                dir_argon_smap_thresh = dir_smap
            else:
                if not disagreement:
                    dir_argon_smap_thresh = dir_smap
                else:
                    dir_argon_smap_thresh = dir_smap if z_smap >= 0.50 else dir_dwb

            rows.append({
                "date": a.dates[t],
                "year": a.dates[t].year,
                "asset": aid,
                "actual": actual_dir,
                "actual_ret": actual_ret,
                "rho_t": rho_t,
                "smap_ret": p_smap,
                "dwb_ret": p_dwb,
                "sig_smap": sig_smap,
                "iqr_dwb": iqr_dwb,
                "z_smap": z_smap,
                "z_dwb": z_dwb,
                "disagreement": int(disagreement),
                "chosen_model": chosen_model,
                "smap_dir": dir_smap,
                "dwb_dir": dir_dwb,
                "rule_2a_dir": dir_rule_2a,
                "argon_snr_dir": dir_argon_snr,
                "argon_snr_125_dir": dir_argon_snr_125,
                "argon_smap_thresh_dir": dir_argon_smap_thresh,
            })
            n_queries += 1

        print(f"  {aid:8s}: {n_queries} queries processed ({time.time() - t_asset:.0f}s elapsed)", flush=True)

    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    stamp("argon_snr_arbitration_rows.csv", df)

    print("\n" + "=" * 120)
    print("DISAGREEMENT BAR STATISTICS:")
    print("=" * 120)
    dis_df = df[df.disagreement == 1]
    print(f"Total bars: {len(df)}")
    print(f"Disagreement bars: {len(dis_df)} ({len(dis_df)/len(df)*100:.1f}%)")
    print(f"  When S-Map was right on disagreement bars: {(dis_df.smap_dir == dis_df.actual).mean()*100:.1f}%")
    print(f"  When DWB was right on disagreement bars:   {(dis_df.dwb_dir == dis_df.actual).mean()*100:.1f}%")
    print(f"  S-Map wins by SNR: {(df.chosen_model == 'smap_snr_win').sum()} bars")
    print(f"  DWB wins by SNR:   {(df.chosen_model == 'dwb_snr_win').sum()} bars")

    print("\n" + "=" * 120)
    print("POOLED VERDICTS VS S-MAP BASELINE (Does it beat S-Map with 95% CI > 0?):")
    print("=" * 120)
    base_ok = (df.smap_dir == df.actual).astype(float)
    long_ok = (df.actual == 1).astype(float)

    v_list = []
    v_list.append(verdict("smap_base", df.date, base_ok, long_ok))
    for m in ["dwb_dir", "rule_2a_dir", "argon_snr_dir", "argon_snr_125_dir", "argon_smap_thresh_dir"]:
        m_ok = (df[m] == df.actual).astype(float)
        v_list.append(verdict(m.replace("_dir", ""), df.date, m_ok, base_ok, ref_name="smap_base"))

    res_df = pd.DataFrame(v_list)
    stamp("argon_snr_arbitration_verdicts.csv", res_df)

    print("\n" + "=" * 120)
    print("PER-ASSET BREAKDOWN TABLE (ACCURACY %)")
    print("=" * 120)
    for m in ["smap", "dwb", "rule_2a", "argon_snr", "argon_snr_125", "argon_smap_thresh"]:
        df[f"{m}_hit"] = (df[f"{m}_dir"] == df.actual).astype(int)

    cols = [f"{m}_hit" for m in ["smap", "dwb", "rule_2a", "argon_snr", "argon_snr_125", "argon_smap_thresh"]]
    tbl = df.groupby("asset")[cols].mean() * 100.0
    tbl["n_bars"] = df.groupby("asset").size()
    print(tbl.round(2).to_string())

    print(f"\nDone in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    run_argon_snr_arbitration()
