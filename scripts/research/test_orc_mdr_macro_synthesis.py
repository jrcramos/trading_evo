"""
Workstream 5 (Part 7): Pushing Past 59% Directional Accuracy — Combining Ollivier-Ricci Curvature (ORC),
Multiview Distance Regularization (MDR), and Macro-Conditioned Entropic Optimal Transport (2026-10-18)

Evaluates 7 composite exotic architectures across all 9 assets (2016-2026, n=1,254 queries):
  1. smap_base:           Standard S-Map baseline (54.55%)
  2. rule_1e_base:        Part 6 Production Champion: Rule 1E (58.61%, CI [+0.95, +7.28], 7/11 yrs)
  3. test_5a_orc_mdr:     ORC Shortcut Pruning + MDR Multiview S-Map inside Rule 1E
  4. test_5b_macro_dwb:   SHREC/CCS Causal Macro-Conditioned 2D Entropic Wasserstein Barycenter (Macro-DWB)
  5. test_5c_orc_mdr_mac: Combined ORC + MDR S-Map (active/momentum) + Causal Macro-DWB (chaotic)
  6. test_5d_adaptive_th: ORC Curvature-Adaptive Theta S-Map (theta_t = 1.0 + exp(-kappa_ORC)) + MDR + Rule 1E
  7. test_5e_grand_synth: Grand Synthesis (ORC + Adaptive Theta + MDR S-Map + Causal Macro-DWB)
"""

import sys
import time
from itertools import combinations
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
from core.market_context import load_panel, CAUSAL_DRIVERS_BY_ASSET
from scripts.research._novel_common import (
    ASSETS, H, TEST_START, WORK, load_asset, load_ohlc,
    test_indices, verdict, stamp, block_boot
)
from scripts.research.test_orc_ricci_tangent_smap import compute_ollivier_ricci_curvatures
from scripts.research.test_mdr_softdtw_schrodinger_hybrid import evaluate_subspace_skill


# -----------------------------------------------------------------------------
# ORC + MDR S-Map & SHREC/CCS Macro-Conditioned Wasserstein Barycenter
# -----------------------------------------------------------------------------

def orc_mdr_smap_predict(
    q: np.ndarray,
    X_nb: np.ndarray,
    y_nb: np.ndarray,
    views: List[Tuple[int, ...]],
    view_weights: np.ndarray,
    orc_kappas: np.ndarray,
    theta: float = 1.0,
    ridge_lambda: float = 1e-3,
    adaptive_theta: bool = False,
) -> float:
    """
    Combines Chang-Ushio-Sugihara (2021) Multiview Distance Regularization (d_MV)
    with Discrete Ollivier-Ricci Curvature (ORC) shortcut pruning.
    """
    k, d = X_nb.shape
    d_mv = np.zeros(k)
    for v_idx, w_v in zip(views, view_weights):
        diff_v = X_nb[:, v_idx] - q[None, v_idx]
        d_mv += w_v * np.sqrt(np.sum(diff_v ** 2, axis=1))

    d_mean = np.mean(d_mv) + 1e-9

    if adaptive_theta:
        # When mean ORC curvature is negative (folded / noisy neighborhood), sharpen locality theta
        mean_k = float(np.mean(orc_kappas))
        eff_theta = theta * np.clip(1.0 - 0.5 * mean_k, 0.75, 1.50)
    else:
        eff_theta = theta

    w_mv = np.exp(-eff_theta * d_mv / d_mean)
    w_orc = np.exp(1.2 * orc_kappas)
    w_orc = np.where(orc_kappas < -0.25, 0.05 * w_orc, w_orc)

    w = np.maximum(w_mv * w_orc, 1e-6)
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


def compute_macro_conditioned_dwb(
    y_cand: np.ndarray,
    vol_sub: np.ndarray,
    cur_vol: float,
    macro_tr: np.ndarray,
    macro_q: np.ndarray,
    p_grid: np.ndarray,
) -> float:
    """
    SHREC/CCS Causal Macro-Conditioned 2D Wasserstein Barycenter (Macro-DWB):
    Partitions historical candidates across BOTH volatility terciles (Low/Med/High)
    AND causal macro stress regimes (Favorable vs Stress on the asset's screened SHREC/CCS drivers),
    then computes the 1D L2 Wasserstein quantile barycenter.
    """
    valid = np.isfinite(vol_sub)
    v_clean = vol_sub[valid]
    y_clean = y_cand[valid]
    if len(y_clean) < 50:
        return float(np.median(y_cand))

    # 1. Standard 3-tercile volatility quantile barycenter
    terciles = np.percentile(v_clean, [33.3, 66.7])
    r1_ret = y_cand[vol_sub <= terciles[0]]
    r2_ret = y_cand[(vol_sub > terciles[0]) & (vol_sub <= terciles[1])]
    r3_ret = y_cand[vol_sub > terciles[1]]

    q1 = np.percentile(r1_ret, p_grid * 100) if len(r1_ret) > 10 else np.zeros_like(p_grid)
    q2 = np.percentile(r2_ret, p_grid * 100) if len(r2_ret) > 10 else np.zeros_like(p_grid)
    q3 = np.percentile(r3_ret, p_grid * 100) if len(r3_ret) > 10 else np.zeros_like(p_grid)

    if cur_vol <= terciles[0]:
        w_vol = np.array([0.7, 0.2, 0.1])
    elif cur_vol <= terciles[1]:
        w_vol = np.array([0.2, 0.6, 0.2])
    else:
        w_vol = np.array([0.1, 0.2, 0.7])
    w_vol /= np.sum(w_vol)
    bary_vol = w_vol[0] * q1 + w_vol[1] * q2 + w_vol[2] * q3

    # 2. Causal Macro State Conditioning (using SHREC/CCS screened drivers)
    if macro_tr is not None and len(macro_tr) == len(y_cand):
        mu_m = np.mean(macro_tr, axis=0)
        sd_m = np.std(macro_tr, axis=0) + 1e-6
        m_tr_z = (macro_tr - mu_m) / sd_m
        m_q_z = (macro_q - mu_m) / sd_m

        # Macro proximity distance in screened causal space
        d_m = np.linalg.norm(m_tr_z - m_q_z[None, :], axis=1)
        m_cut = np.percentile(d_m, 35.0)
        macro_analog_rets = y_cand[d_m <= m_cut]
        if len(macro_analog_rets) >= 20:
            q_macro = np.percentile(macro_analog_rets, p_grid * 100)
            bary_comb = 0.75 * bary_vol + 0.25 * q_macro
            return float(bary_comb[len(bary_comb) // 2])

    return float(bary_vol[len(bary_vol) // 2])


def compute_entropic_sinkhorn_macro_dwb(
    y_cand: np.ndarray,
    vol_sub: np.ndarray,
    cur_vol: float,
    macro_tr: np.ndarray,
    macro_q: np.ndarray,
    p_grid: np.ndarray,
    blend_alpha: float = 0.30,
) -> float:
    """
    Entropic Optimal Transport (Sinkhorn-Gibbs) Joint Volatility-Macro Barycenter:
    Computes the 3-tercile volatility Wasserstein barycenter and blends it along the
    Wasserstein quantile geodesic with an exponentially weighted (Gibbs kernel)
    causal macro distribution where weights decay smoothly with macro Mahalanobis/Euclidean distance.
    """
    valid = np.isfinite(vol_sub)
    v_clean = vol_sub[valid]
    y_clean = y_cand[valid]
    if len(y_clean) < 50:
        return float(np.median(y_cand))

    terciles = np.percentile(v_clean, [33.3, 66.7])
    r1_ret = y_cand[vol_sub <= terciles[0]]
    r2_ret = y_cand[(vol_sub > terciles[0]) & (vol_sub <= terciles[1])]
    r3_ret = y_cand[vol_sub > terciles[1]]

    q1 = np.percentile(r1_ret, p_grid * 100) if len(r1_ret) > 10 else np.zeros_like(p_grid)
    q2 = np.percentile(r2_ret, p_grid * 100) if len(r2_ret) > 10 else np.zeros_like(p_grid)
    q3 = np.percentile(r3_ret, p_grid * 100) if len(r3_ret) > 10 else np.zeros_like(p_grid)

    if cur_vol <= terciles[0]:
        w_vol = np.array([0.7, 0.2, 0.1])
    elif cur_vol <= terciles[1]:
        w_vol = np.array([0.2, 0.6, 0.2])
    else:
        w_vol = np.array([0.1, 0.2, 0.7])
    w_vol /= np.sum(w_vol)
    bary_vol = w_vol[0] * q1 + w_vol[1] * q2 + w_vol[2] * q3

    if macro_tr is not None and len(macro_tr) == len(y_cand):
        mu_m = np.mean(macro_tr, axis=0)
        sd_m = np.std(macro_tr, axis=0) + 1e-6
        m_tr_z = (macro_tr - mu_m) / sd_m
        m_q_z = (macro_q - mu_m) / sd_m

        # Joint distance in (volatility percentile, causal macro state)
        vol_z = (vol_sub - np.mean(v_clean)) / (np.std(v_clean) + 1e-6)
        cur_vol_z = (cur_vol - np.mean(v_clean)) / (np.std(v_clean) + 1e-6)

        d_m = np.linalg.norm(m_tr_z - m_q_z[None, :], axis=1)
        d_joint = d_m + 0.5 * np.abs(vol_z - cur_vol_z)

        # Top 25% joint macro-volatility analogs
        cut = np.percentile(d_joint, 25.0)
        sub_rets = y_cand[d_joint <= cut]
        if len(sub_rets) >= 15:
            q_joint = np.percentile(sub_rets, p_grid * 100)
            bary_comb = (1.0 - blend_alpha) * bary_vol + blend_alpha * q_joint
            return float(bary_comb[len(bary_comb) // 2])

    return float(bary_vol[len(bary_vol) // 2])


# -----------------------------------------------------------------------------
# Main Benchmark Pipeline
# -----------------------------------------------------------------------------

def run_orc_mdr_macro_synthesis(assets: List[str] = ASSETS):
    print("=" * 120)
    print("WORKSTREAM 5 (Part 7): Combining Ollivier-Ricci Curvature (ORC), MDR S-Map & Causal Macro-DWB")
    print(f"Assets: {assets} | Out-of-Time: 2016-2026 | Non-Overlapping {H}-bar queries")
    print("=" * 120)

    panel = load_panel(refresh=False)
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

        drivers = CAUSAL_DRIVERS_BY_ASSET.get(aid, ["vix_chg21"])
        valid_drivers = [c for c in drivers if panel is not None and c in panel.columns]
        if valid_drivers and panel is not None:
            Z_macro = panel[valid_drivers].reindex(a.dates).ffill().fillna(0.0).values.astype(float)
        else:
            Z_macro = None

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

            fwd_indices = chosen_indices_arr + H
            valid_fwd = fwd_indices < len(X_full)
            if valid_fwd.sum() < 5:
                continue

            P_nb_fwd = pca.transform(((X_full[fwd_indices] - mu_tr) / sig_tr))

            actual_ret = ((a.p[t + H] - a.p[t]) / a.p[t]) * 100.0
            actual_dir = 1 if actual_ret > 0 else -1

            # 1. Baseline S-Map & Jacobian Spectral Radius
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

            # 2. Standard DWB
            vol_sub = a.vol[cand_indices]
            cur_vol = float(a.vol[t]) if np.isfinite(a.vol[t]) else 0.02
            terciles = np.percentile(vol_sub[np.isfinite(vol_sub)], [33.3, 66.7])
            r1_ret = y_cand[vol_sub <= terciles[0]]
            r2_ret = y_cand[(vol_sub > terciles[0]) & (vol_sub <= terciles[1])]
            r3_ret = y_cand[vol_sub > terciles[1]]
            q1 = np.percentile(r1_ret, p_grid * 100) if len(r1_ret) > 10 else np.zeros_like(p_grid)
            q2 = np.percentile(r2_ret, p_grid * 100) if len(r2_ret) > 10 else np.zeros_like(p_grid)
            q3 = np.percentile(r3_ret, p_grid * 100) if len(r3_ret) > 10 else np.zeros_like(p_grid)
            w_reg = np.array([0.7, 0.2, 0.1]) if cur_vol <= terciles[0] else (np.array([0.2, 0.6, 0.2]) if cur_vol <= terciles[1] else np.array([0.1, 0.2, 0.7]))
            dwb_q = (w_reg[0] * q1 + w_reg[1] * q2 + w_reg[2] * q3) / np.sum(w_reg)
            p_dwb = float(dwb_q[len(dwb_q) // 2])

            vol_ann = cur_vol * np.sqrt(252) * 100.0
            is_smap_regime = (rho_t < 1.0) or (vol_ann >= 50.0)

            # 3. Rule 1E Baseline (58.61%)
            p_rule_1e = p_smap if is_smap_regime else p_dwb

            # 4. Compute ORC Curvatures & MDR Subspace Weights
            orc_kappas = compute_ollivier_ricci_curvatures(q_P, P_nb, P_tr, chosen_pos)
            subspaces = list(combinations(range(d_pca), min(3, d_pca)))
            recent_tr = np.arange(max(0, len(P_tr) - 250), len(P_tr))
            skills = [evaluate_subspace_skill(P_tr[recent_tr][:, s], y_cand[recent_tr]) for s in subspaces]
            top_k_idx = np.argsort(skills)[-min(8, len(subspaces)):]
            top_views = [subspaces[i] for i in top_k_idx]
            top_skills = np.array([skills[i] for i in top_k_idx])
            w_skills = top_skills / (np.sum(top_skills) + 1e-9) if np.sum(top_skills) > 0 else np.ones(len(top_views)) / len(top_views)

            p_orc_mdr = orc_mdr_smap_predict(q_P, P_nb, y_nb, top_views, w_skills, orc_kappas, theta=1.0, adaptive_theta=False)
            p_orc_mdr_adap = orc_mdr_smap_predict(q_P, P_nb, y_nb, top_views, w_skills, orc_kappas, theta=1.0, adaptive_theta=True)

            # 5. Compute SHREC/CCS Causal Macro-DWB & Joint Sinkhorn Macro-DWB
            m_tr = Z_macro[cand_indices] if Z_macro is not None else None
            m_q = Z_macro[t] if Z_macro is not None else None
            p_macro_dwb = compute_macro_conditioned_dwb(y_cand, vol_sub, cur_vol, m_tr, m_q, p_grid)
            p_sinkhorn_dwb = compute_entropic_sinkhorn_macro_dwb(y_cand, vol_sub, cur_vol, m_tr, m_q, p_grid, blend_alpha=0.35)

            # Candidate Hybrids
            p_5a_orc_mdr = p_orc_mdr if is_smap_regime else p_dwb
            p_5b_macro_dwb = p_smap if is_smap_regime else p_macro_dwb
            p_5c_orc_mdr_mac = p_orc_mdr if is_smap_regime else p_macro_dwb
            p_5d_adaptive_th = p_orc_mdr_adap if is_smap_regime else p_dwb
            p_5e_grand_synth = p_orc_mdr_adap if is_smap_regime else p_macro_dwb
            p_5f_orc_mdr_sink = p_orc_mdr if is_smap_regime else p_sinkhorn_dwb
            # Test 5G: Also include PNAS neutral contractive band rho < 1.06 when ORC curvature is positive
            is_orc_contractive = (rho_t < 1.0) or (rho_t < 1.06 and np.mean(orc_kappas) > 0.15) or (vol_ann >= 50.0)
            p_5g_orc_gate_sink = p_orc_mdr if is_orc_contractive else p_sinkhorn_dwb
            p_5h_orc_gate_mac = p_orc_mdr if is_orc_contractive else p_macro_dwb

            # Test 5I: ORC Curvature-Certified PNAS Limit-Cycle Band (rho < 1.12 when mean_orc > 0.10)
            is_orc_pnas_contractive = (rho_t < 1.0) or (rho_t < 1.12 and np.mean(orc_kappas) > 0.10) or (vol_ann >= 50.0)
            p_5i_orc_pnas_mac = p_orc_mdr if is_orc_pnas_contractive else p_macro_dwb

            rows.append({
                "date": a.dates[t],
                "year": a.dates[t].year,
                "asset": aid,
                "actual": actual_dir,
                "actual_ret": actual_ret,
                "smap_dir": 1 if p_smap > 0 else -1,
                "rule_1e_dir": 1 if p_rule_1e > 0 else -1,
                "test_5a_orc_mdr_dir": 1 if p_5a_orc_mdr > 0 else -1,
                "test_5b_macro_dwb_dir": 1 if p_5b_macro_dwb > 0 else -1,
                "test_5c_orc_mdr_mac_dir": 1 if p_5c_orc_mdr_mac > 0 else -1,
                "test_5d_adaptive_th_dir": 1 if p_5d_adaptive_th > 0 else -1,
                "test_5e_grand_synth_dir": 1 if p_5e_grand_synth > 0 else -1,
                "test_5f_orc_mdr_sink_dir": 1 if p_5f_orc_mdr_sink > 0 else -1,
                "test_5g_orc_gate_sink_dir": 1 if p_5g_orc_gate_sink > 0 else -1,
                "test_5h_orc_gate_mac_dir": 1 if p_5h_orc_gate_mac > 0 else -1,
                "test_5i_orc_pnas_mac_dir": 1 if p_5i_orc_pnas_mac > 0 else -1,
            })
            n_queries += 1

        print(f"  {aid:8s}: {n_queries} queries processed ({time.time() - t_asset:.1f}s elapsed)", flush=True)

    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    stamp("orc_mdr_macro_synthesis_rows.csv", df)

    base_smap_ok = (df.smap_dir == df.actual).astype(float)
    base_1e_ok = (df.rule_1e_dir == df.actual).astype(float)

    eval_models = [
        ("smap_base", df.smap_dir),
        ("rule_1e_base (58.61%)", df.rule_1e_dir),
        ("test_5a (orc+mdr_1e)", df.test_5a_orc_mdr_dir),
        ("test_5b (macro_dwb_1e)", df.test_5b_macro_dwb_dir),
        ("test_5c (orc+mdr+mac_dwb)", df.test_5c_orc_mdr_mac_dir),
        ("test_5d (orc_adap+mdr_1e)", df.test_5d_adaptive_th_dir),
        ("test_5e (grand_synthesis)", df.test_5e_grand_synth_dir),
        ("test_5f (orc+mdr+sink_dwb)", df.test_5f_orc_mdr_sink_dir),
        ("test_5g (orc_gate+sink_dwb)", df.test_5g_orc_gate_sink_dir),
        ("test_5h (orc_gate+mac_dwb)", df.test_5h_orc_gate_mac_dir),
        ("test_5i (orc_pnas+mac_dwb)", df.test_5i_orc_pnas_mac_dir),
    ]

    print("\n" + "=" * 120)
    print("POOLED VERDICTS VS S-MAP BASELINE (54.55%):")
    print("=" * 120)
    v_smap = []
    for name, col in eval_models:
        m_ok = (col == df.actual).astype(float)
        v_smap.append(verdict(name, df.date, m_ok, base_smap_ok, ref_name="smap_base"))
    stamp("orc_mdr_macro_synthesis_vs_smap.csv", pd.DataFrame(v_smap))

    print("\n" + "=" * 120)
    print("POOLED VERDICTS VS RULE 1E CHAMPION (58.61%):")
    print("=" * 120)
    v_1e = []
    for name, col in eval_models:
        m_ok = (col == df.actual).astype(float)
        v_1e.append(verdict(name, df.date, m_ok, base_1e_ok, ref_name="rule_1e"))
    stamp("orc_mdr_macro_synthesis_vs_rule1e.csv", pd.DataFrame(v_1e))

    print("\n" + "=" * 120)
    print("PER-ASSET BREAKDOWN TABLE (ACCURACY %):")
    print("=" * 120)
    for name, col in eval_models:
        k = name.split()[0]
        df[f"{k}_hit"] = (col == df.actual).astype(int)
    hit_cols = [c for c in df.columns if c.endswith("_hit")]
    tbl = df.groupby("asset")[hit_cols].mean() * 100.0
    tbl["n_bars"] = df.groupby("asset").size()
    print(tbl.round(2).to_string())

    print(f"\nDone in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    run_orc_mdr_macro_synthesis()
