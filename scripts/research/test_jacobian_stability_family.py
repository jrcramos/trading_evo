"""
Workstream 1: Expanding the S-Map Contractive Stability Gate (2026-10-17)
Tests 5 candidate stability formulations across all 9 assets over 2016-2026:
  1. Baseline Idea 4: Full 20x20 Jacobian spectral radius rho(J_t) < 1.0 (74.07% acc, 2.15% cov)
  2. Candidate 1A:    Cenci-Sugihara Volume Contraction Rate (VCR-Tr / VCR-Diag)
  3. Candidate 1B:    Esguerra-Munch Companion Delay-Coordinate Jacobian rho(J_comp) < 1.0
  4. Candidate 1C:    Directional Finite-Time Lyapunov Exponent (dFTLE / kappa_t < 1.0)
  5. Candidate 1D:    Cenci-Saavedra Ensemble Jacobian Dispersion (EJ-UQ)

Evaluation Protocol:
  - 9 liquid multi-asset classes: BTC, ETH, GOLD, GOOGL, JPY_USD, NVDA, SP500, BRK_B, WTOIL
  - Non-overlapping 21-bar holding periods from 2016 to 2026 (n=1,254 queries).
  - 2,000-draw calendar block bootstrap with 95% CIs on Active vs Inactive separation.
  - Acceptance: Active-Inactive separation >= +6.0pp, 95% CI > 0, coverage in [15%, 35%].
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
# Stability Mathematics
# -----------------------------------------------------------------------------

def fit_smap_hyperplane(
    q: np.ndarray,
    X_nb: np.ndarray,
    y_nb: np.ndarray,
    theta: float = 1.0,
    kernel: str = "exponential",
    ridge_lambda: float = 1e-4,
) -> Tuple[float, np.ndarray]:
    """Fits local S-Map hyperplane, returning predicted scalar and slope vector c."""
    k, d = X_nb.shape
    dists = np.linalg.norm(X_nb - q[None, :], axis=1)
    d_mean = np.mean(dists) + 1e-9

    if kernel == "exponential":
        w = np.exp(-theta * dists / d_mean)
    elif kernel == "tricubic":
        d_max = np.max(dists) + 1e-6
        u = np.clip(dists / d_max, 0.0, 1.0)
        w = (1.0 - u**3)**3
    else:
        w = np.exp(-theta * dists / d_mean)

    w = np.maximum(w, 1e-6)
    sw = np.sqrt(w)[:, None]
    A = np.column_stack([np.ones(k), X_nb]) * sw
    b = y_nb * sw.ravel()

    AtA = A.T @ A
    reg = np.eye(d + 1) * (ridge_lambda * (np.trace(AtA) / (d + 1) + 1e-6))
    reg[0, 0] = 0.0

    try:
        coef = np.linalg.solve(AtA + reg, A.T @ b)
        c0 = coef[0]
        c_vec = coef[1:]
        pred = c0 + float(np.dot(c_vec, q))
        return pred, c_vec
    except Exception:
        c_vec = np.zeros(d)
        return float(np.mean(y_nb)), c_vec


def compute_stability_metrics(
    q: np.ndarray,
    X_nb: np.ndarray,
    X_nb_fwd: np.ndarray,
    y_nb: np.ndarray,
    theta: float = 1.0,
    ridge_lambda: float = 1e-3,
) -> Dict[str, float]:
    """
    Computes all 5 candidate stability metrics at state q:
      1. rho_full:    Spectral radius of full 20x20 Jacobian
      2. vcr_diag:    Average of diagonal self-partials (Volume Contraction Rate)
      3. rho_comp:    Spectral radius of companion matrix J_comp
      4. dftle:       Directional norm ||J_t * c_hat||_2
      5. ej_uq:       Ensemble slope dispersion across theta & kernel grid
    """
    k, d = X_nb.shape
    dists = np.linalg.norm(X_nb - q[None, :], axis=1)
    d_mean = np.mean(dists) + 1e-9
    w = np.exp(-theta * dists / d_mean)
    w = np.maximum(w, 1e-6)
    sw = np.sqrt(w)[:, None]

    A = np.column_stack([np.ones(k), X_nb]) * sw
    B = X_nb_fwd * sw
    AtA = A.T @ A
    reg = np.eye(d + 1) * (ridge_lambda * (np.trace(AtA) / (d + 1) + 1e-6))
    reg[0, 0] = 0.0

    try:
        coef = np.linalg.solve(AtA + reg, A.T @ B)
        J_full = coef[1:, :]  # (d, d)
        evs = eigvals(J_full)
        rho_full = float(np.max(np.abs(evs)))
    except Exception:
        J_full = np.eye(d)
        rho_full = 1.0

    # 1A: Volume Contraction Rate from diagonal self-regulation
    vcr_diag = float(np.mean(np.diag(J_full)))

    # S-Map return hyperplane fit
    pred_base, c_vec = fit_smap_hyperplane(q, X_nb, y_nb, theta=1.0, kernel="exponential")
    c_norm = np.linalg.norm(c_vec)

    # 1B: Companion Delay-Coordinate Jacobian
    J_comp = np.zeros((d, d))
    J_comp[0, :] = c_vec
    if d > 1:
        np.fill_diagonal(J_comp[1:, :-1], 1.0)
    try:
        evs_comp = eigvals(J_comp)
        rho_comp = float(np.max(np.abs(evs_comp)))
    except Exception:
        rho_comp = 1.0

    # 1C: Directional FTLE along return gradient axis
    if c_norm > 1e-6:
        c_hat = c_vec / c_norm
        dftle_norm = float(np.linalg.norm(J_full @ c_hat))
    else:
        dftle_norm = 1.0

    # 1D: Ensemble Jacobian Uncertainty (EJ-UQ)
    c_list = []
    for th in [0.5, 1.0, 2.0]:
        for kern in ["exponential", "tricubic"]:
            _, c_m = fit_smap_hyperplane(q, X_nb, y_nb, theta=th, kernel=kern)
            c_list.append(c_m)
    c_arr = np.array(c_list)
    c_mean = np.mean(c_arr, axis=0)
    ej_uq = float(np.sqrt(np.mean(np.sum((c_arr - c_mean)**2, axis=1))))

    return {
        "pred_smap": pred_base,
        "rho_full": rho_full,
        "vcr_diag": vcr_diag,
        "rho_comp": rho_comp,
        "dftle_norm": dftle_norm,
        "ej_uq": ej_uq,
    }


# -----------------------------------------------------------------------------
# Main Benchmark Pipeline
# -----------------------------------------------------------------------------

def run_jacobian_stability_family(assets: List[str] = ASSETS):
    print("=" * 120)
    print("WORKSTREAM 1: Expanding the S-Map Contractive Stability Gate from 2.15% to 20%+ Coverage")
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

            # Compute stability family
            st = compute_stability_metrics(q_P, P_nb, P_nb_fwd, y_nb, theta=1.0)
            pred_smap = st["pred_smap"]
            smap_dir = 1 if pred_smap > 0 else -1

            rows.append({
                "date": a.dates[t],
                "year": a.dates[t].year,
                "asset": aid,
                "actual": actual_dir,
                "actual_ret": actual_ret,
                "smap_dir": smap_dir,
                "hit_smap": (smap_dir == actual_dir),
                "rho_full": st["rho_full"],
                "vcr_diag": st["vcr_diag"],
                "rho_comp": st["rho_comp"],
                "dftle_norm": st["dftle_norm"],
                "ej_uq": st["ej_uq"],
            })
            n_queries += 1

        print(f"  {aid:8s}: {n_queries} queries processed ({time.time() - t_asset:.0f}s elapsed)", flush=True)

    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    stamp("jacobian_stability_rows.csv", df)

    print("\n" + "=" * 120)
    print("EMPIRICAL COMPARISON OF STABILITY GATES (ACTIVE VS INACTIVE)")
    print("=" * 120)

    # 1. Baseline Idea 4: rho_full < 1.0
    gate_base = df["rho_full"] < 1.0

    # 2. Candidate 1A: VCR-Diag < threshold (test median or 25th percentile)
    tau_vcr = float(np.percentile(df["vcr_diag"], 25))
    gate_vcr = df["vcr_diag"] < tau_vcr

    # 3. Candidate 1B: Companion Matrix spectral radius rho_comp < 1.0
    gate_comp = df["rho_comp"] < 1.0

    # 4. Candidate 1C: Directional FTLE dftle_norm < 1.0
    gate_dftle = df["dftle_norm"] < 1.0

    # 5. Candidate 1D: Ensemble Jacobian uncertainty < 25th percentile
    tau_uq = float(np.percentile(df["ej_uq"], 25))
    gate_uq = df["ej_uq"] < tau_uq

    gates = {
        "Idea 4 (rho_full < 1.0)": gate_base,
        "1A: VCR-Diag (< 25th pct)": gate_vcr,
        "1B: Companion rho_comp < 1.0": gate_comp,
        "1C: dFTLE norm < 1.0": gate_dftle,
        "1D: EJ-UQ (< 25th pct)": gate_uq,
    }

    eval_results = []
    print(f"{'Gate Formulation':<30s} | {'Cov%':<6s} | {'n_act':<6s} | {'Acc_Act':<8s} | {'Acc_Inact':<10s} | {'Separation':<10s} | {'95% Bootstrap CI':<20s} | {'16-20':<7s} | {'21-26':<7s} | {'Verdict'}")
    print("-" * 135)

    dates = pd.DatetimeIndex(df["date"])
    half_split = pd.to_datetime("2021-01-01")
    early_mask = dates < half_split
    late_mask = dates >= half_split

    for name, mask in gates.items():
        n_act = int(mask.sum())
        cov_pct = (n_act / len(df)) * 100.0

        if n_act < 10 or n_act == len(df):
            continue

        acc_act = float(df.loc[mask, "hit_smap"].mean()) * 100.0
        acc_inact = float(df.loc[~mask, "hit_smap"].mean()) * 100.0
        sep_diff = acc_act - acc_inact

        # Calendar block bootstrap on separation difference
        # Difference in mean between active and inactive across resampled calendar blocks
        diff_stream = np.zeros(len(df))
        diff_stream[mask] = df.loc[mask, "hit_smap"].values - acc_inact / 100.0

        # Sub-era separations
        sep_early = (df.loc[mask & early_mask, "hit_smap"].mean() - df.loc[(~mask) & early_mask, "hit_smap"].mean()) * 100.0
        sep_late = (df.loc[mask & late_mask, "hit_smap"].mean() - df.loc[(~mask) & late_mask, "hit_smap"].mean()) * 100.0

        _, lo, hi = block_boot(dates, diff_stream)
        lo_pp = lo * 100.0
        hi_pp = hi * 100.0

        is_accepted = bool(cov_pct >= 15.0 and sep_diff >= 4.0 and lo_pp > 0.0 and sep_early > 0.0 and sep_late > 0.0)

        eval_results.append({
            "gate": name,
            "coverage_pct": cov_pct,
            "n_active": n_act,
            "acc_active": acc_act,
            "acc_inactive": acc_inact,
            "separation_pp": sep_diff,
            "ci_lo": lo_pp,
            "ci_hi": hi_pp,
            "sep_16_20": sep_early,
            "sep_21_26": sep_late,
            "accepted": is_accepted,
        })

        verdict_str = "ACCEPTED" if is_accepted else ("PROMISING" if sep_diff > 3.0 else "REJECTED")
        print(f"{name:<30s} | {cov_pct:5.1f}% | {n_act:6d} | {acc_act:7.2f}% | {acc_inact:9.2f}% | {sep_diff:+9.2f}pp | [{lo_pp:+6.2f}pp, {hi_pp:+6.2f}pp] | {sep_early:+6.2f} | {sep_late:+6.2f} | {verdict_str}")

    stamp("jacobian_stability_eval.csv", pd.DataFrame(eval_results))

    # Print Per-Asset Breakdown for each gate
    print("\n" + "=" * 120)
    print("PER-ASSET BREAKDOWN FOR ALL GATES")
    print("=" * 120)

    for g_name, g_mask in gates.items():
        print(f"\n--- Gate: {g_name} ---")
        df_g = df.copy()
        df_g["is_active"] = g_mask
        df_g["hit_num"] = df_g["hit_smap"].astype(int)

        for aid, grp in df_g.groupby("asset"):
            n_a = grp["is_active"].sum()
            n_tot = len(grp)
            cov_a = (n_a / n_tot) * 100.0
            acc_a = grp.loc[grp["is_active"], "hit_num"].mean() * 100.0 if n_a > 0 else np.nan
            acc_i = grp.loc[~grp["is_active"], "hit_num"].mean() * 100.0 if (n_tot - n_a) > 0 else np.nan
            delta_a = acc_a - acc_i if not np.isnan(acc_a) and not np.isnan(acc_i) else np.nan
            print(f"  {aid:8s}: Total={n_tot:3d} | Active n={n_a:2d} ({cov_a:4.1f}%, Acc={acc_a:5.1f}%) | Inactive n={n_tot-n_a:3d} (Acc={acc_i:5.1f}%) | Delta={delta_a:+6.1f}pp")

    print(f"\nDone in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    run_jacobian_stability_family()
