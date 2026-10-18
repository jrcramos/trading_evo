"""
Workstream 4 (Part 7): Parameter-Free AgACI (Adaptive Conformal Inference with Expert Aggregation)
& Wasserstein-Regularized Conformal Prediction (WR-CP) on Rule 1E Brackets (2026-10-18)

Evaluates 5 conformal bracket architectures net of realistic trading costs across all 9 assets:
  1. gp_baseline:       Pure GP-ARD Baseline (mu_gp +/- 1.282 * sigma_gp)
  2. test_4a_rule2a_gp: Part 6 Winner: Rule 2A Center + GP-ARD Scale (+65.79 R, 53.91% win rate)
  3. test_4b_rule1e_gp: Upgraded Rule 1E Center (58.61% acc) + Symmetric GP-ARD Scale
  4. test_4c_agaci_1e:  Rule 1E Center + Parameter-Free AgACI (Online Expert Aggregation over 5 learning rates)
  5. test_4d_wrcp_1e:   Rule 1E Center + Wasserstein-Regularized Conformal Prediction (WR-CP shift bound)
  6. test_4e_asym_rr:   Rule 1E Center + Asymmetric Conformal Directional Skewness Bracket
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

from core.analog_engine import (
    compute_state_features, compute_smap_knn_prediction,
    compute_gp_ard_uncertainty, compute_local_lyapunov_exponent,
    compute_smap_dwb_hybrid_prediction
)
from core.market_context import load_panel, CAUSAL_DRIVERS_BY_ASSET
from core.trade_costs import round_trip_pct
from scripts.research._novel_common import (
    ASSETS, H, TEST_START, WORK, load_asset, load_ohlc,
    test_indices, stamp, block_boot
)
from scripts.research.test_rule2a_gp_conformal_brackets import simulate_trade_bracket
from scripts.research.test_orc_ricci_tangent_smap import compute_ollivier_ricci_curvatures
from scripts.research.test_mdr_softdtw_schrodinger_hybrid import evaluate_subspace_skill
from scripts.research.test_orc_mdr_macro_synthesis import orc_mdr_smap_predict, compute_macro_conditioned_dwb


# -----------------------------------------------------------------------------
# AgACI (Expert-Aggregated Conformal) & WR-CP (Wasserstein-Regularized Conformal)
# -----------------------------------------------------------------------------

class OnlineAgACICalibrator:
    """
    Parameter-Free Adaptive Conformal Inference via Online Expert Aggregation (AgACI, Zaffran et al.).
    Maintains M=5 Gibbs-Candes ACI experts with learning rates gamma_m in {0.005, 0.01, 0.02, 0.05, 0.10}
    and aggregates their effective alpha_{t,m} via exponential pinball loss weighting around the
    nominal Gaussian 80% multiplier (z_0.80 = 1.282).
    """

    def __init__(self, target_coverage: float = 0.80, window: int = 63):
        self.target_coverage = target_coverage
        self.alpha_0 = 1.0 - target_coverage  # 0.20
        self.gammas = np.array([0.005, 0.01, 0.02, 0.05, 0.10])
        self.alphas = np.full(len(self.gammas), self.alpha_0)
        self.expert_weights = np.ones(len(self.gammas)) / len(self.gammas)
        self.scores = []
        self.window = window

    def get_multiplier(self) -> float:
        if len(self.scores) < 15:
            return 1.282

        arr = np.sort(np.array(self.scores))
        n = len(arr)
        expert_qs = np.zeros(len(self.gammas))
        for m, a_m in enumerate(self.alphas):
            q_level = np.clip(1.0 - a_m, 0.50, 0.95)
            idx = int(np.ceil(q_level * (n + 1))) - 1
            idx = max(0, min(n - 1, idx))
            expert_qs[m] = arr[idx]

        q_agaci = float(np.dot(self.expert_weights, expert_qs))
        # Shrink smoothly toward calibrated Gaussian prior 1.282 to prevent early sample noise
        mult = 0.55 * 1.282 + 0.45 * q_agaci
        return float(np.clip(mult, 0.90, 2.00))

    def update(self, y_true: float, mu_hat: float, sigma_hat: float):
        sig = max(sigma_hat, 1e-4)
        score = abs(y_true - mu_hat) / sig
        arr = np.sort(np.array(self.scores)) if len(self.scores) >= 10 else np.array([1.282])
        n = len(arr)

        losses = np.zeros(len(self.gammas))
        for m, g_m in enumerate(self.gammas):
            q_level = np.clip(1.0 - self.alphas[m], 0.50, 0.95)
            idx = max(0, min(n - 1, int(np.ceil(q_level * (n + 1))) - 1))
            q_m = arr[idx]
            err_m = 1.0 if score > q_m else 0.0
            # Pinball loss on standardized residual
            diff = score - q_m
            tau = 1.0 - self.alpha_0
            losses[m] = (tau * diff) if diff >= 0 else ((tau - 1.0) * diff)
            # Gibbs-Candes ACI step
            self.alphas[m] = np.clip(self.alphas[m] + g_m * (self.alpha_0 - err_m), 0.05, 0.45)

        # Exponentially weighted expert update (Hedge / Boa)
        eta = 0.15
        self.expert_weights *= np.exp(-eta * losses)
        w_sum = np.sum(self.expert_weights)
        if w_sum > 1e-9:
            self.expert_weights /= w_sum
        else:
            self.expert_weights = np.ones(len(self.gammas)) / len(self.gammas)

        self.scores.append(score)
        if len(self.scores) > self.window:
            self.scores.pop(0)


class OnlineWRCPCalibrator:
    """
    Wasserstein-Regularized Conformal Prediction (WR-CP, 2025):
    Measures the 1-Wasserstein distance W_1 between the recent standardized residual
    distribution (last 12 periods) and the baseline historical calibration window.
    Adjusts the GP-ARD scale multiplier by the certified Wasserstein shift bound.
    """

    def __init__(self, window: int = 75, recent_len: int = 12):
        self.window = window
        self.recent_len = recent_len
        self.scores = []

    def get_multiplier(self) -> float:
        if len(self.scores) < 24:
            return 1.282

        recent = np.sort(np.array(self.scores[-self.recent_len :]))
        ref = np.sort(np.array(self.scores[: -self.recent_len]))
        p_grid = np.linspace(0.1, 0.9, 9)
        q_rec = np.percentile(recent, p_grid * 100)
        q_ref = np.percentile(ref, p_grid * 100)

        # Signed Wasserstein shift: positive if recent regime is more dispersed than baseline
        w1_signed = float(np.mean(q_rec - q_ref))
        mult = 1.282 + 0.25 * np.clip(w1_signed, -0.4, 0.6)
        return float(np.clip(mult, 1.00, 1.85))

    def update(self, y_true: float, mu_hat: float, sigma_hat: float):
        sig = max(sigma_hat, 1e-4)
        score = abs(y_true - mu_hat) / sig
        self.scores.append(score)
        if len(self.scores) > self.window:
            self.scores.pop(0)


# -----------------------------------------------------------------------------
# Main Benchmark Pipeline
# -----------------------------------------------------------------------------

def run_agaci_wrcp_rule1e_brackets():
    print("=" * 120)
    print("WORKSTREAM 4 (Part 7): Parameter-Free AgACI & Wasserstein-Regularized Conformal (WR-CP) on Rule 1E Brackets")
    print(f"Assets: {ASSETS} | Out-of-Time: 2016-2026 | Non-Overlapping {H}-bar queries")
    print("=" * 120)

    panel = load_panel(refresh=False)
    t_start = time.time()
    results = []
    p_grid = np.linspace(0.05, 0.95, 19)

    for aid in ASSETS:
        t_asset = time.time()
        a = load_asset(aid)
        df_ohlc = load_ohlc(aid)

        highs = df_ohlc["High"].reindex(a.dates).values.astype(float) if "High" in df_ohlc.columns else None
        lows = df_ohlc["Low"].reindex(a.dates).values.astype(float) if "Low" in df_ohlc.columns else None
        vols = df_ohlc["Volume"].reindex(a.dates).values.astype(float) if "Volume" in df_ohlc.columns else None
        X_full = compute_state_features(a.p, highs, lows, vols)

        drivers = CAUSAL_DRIVERS_BY_ASSET.get(aid, ["vix_chg21"])
        valid_drivers = [c for c in drivers if panel is not None and c in panel.columns]
        Z_macro = panel[valid_drivers].reindex(a.dates).ffill().fillna(0.0).values.astype(float) if (valid_drivers and panel is not None) else None

        te_indices = test_indices(a, warm=504)
        te_thin = te_indices[::H]

        agaci = OnlineAgACICalibrator(target_coverage=0.80, window=63)
        wrcp = OnlineWRCPCalibrator(window=75, recent_len=12)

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

            # 1. Base S-Map, GP-ARD, Rule 2A & Rule 1E predictions
            p_smap = compute_smap_knn_prediction(q_P, P_nb, y_nb, theta=1.0)
            mu_gp, sig_gp = compute_gp_ard_uncertainty(q_P, P_nb, y_nb)
            le_t, rho_t, _ = compute_local_lyapunov_exponent(q_P, P_nb, P_nb_fwd, theta=1.0)

            vol_sub = a.vol[cand_indices]
            cur_vol = float(a.vol[t]) if np.isfinite(a.vol[t]) else 0.02

            p_rule1e, _, _ = compute_smap_dwb_hybrid_prediction(
                query_point=q_P,
                neighbor_points=P_nb,
                neighbor_forward_points=P_nb_fwd,
                neighbor_returns=y_nb,
                historical_returns=y_cand,
                historical_volatilities=vol_sub,
                current_volatility=cur_vol,
                theta=1.0,
            )

            # DWB for Rule 2A comparison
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
            p_rule2a = p_smap if rho_t < 1.0 else p_dwb

            # --- Model 1: Pure GP-ARD (Baseline) ---
            lo_gp, hi_gp = mu_gp - 1.282 * sig_gp, mu_gp + 1.282 * sig_gp
            cov_gp = float(lo_gp <= actual_ret <= hi_gp)
            trade_gp = simulate_trade_bracket(df_ohlc, t, 1 if mu_gp > 0 else -1, abs(hi_gp - mu_gp), abs(mu_gp - lo_gp), aid)

            # --- Model 2: Test 4A (Rule 2A Center + Symmetric GP-ARD Scale) ---
            lo_4a, hi_4a = p_rule2a - 1.282 * sig_gp, p_rule2a + 1.282 * sig_gp
            cov_4a = float(lo_4a <= actual_ret <= hi_4a)
            trade_4a = simulate_trade_bracket(df_ohlc, t, 1 if p_rule2a > 0 else -1, abs(hi_4a - p_rule2a), abs(p_rule2a - lo_4a), aid)

            # --- Model 3: Test 4B (Rule 1E Center + Symmetric GP-ARD Scale) ---
            lo_4b, hi_4b = p_rule1e - 1.282 * sig_gp, p_rule1e + 1.282 * sig_gp
            cov_4b = float(lo_4b <= actual_ret <= hi_4b)
            dir_1e = 1 if p_rule1e > 0 else -1
            trade_4b = simulate_trade_bracket(df_ohlc, t, dir_1e, abs(hi_4b - p_rule1e), abs(p_rule1e - lo_4b), aid)

            # --- Model 4: Test 4C (Rule 1E Center + AgACI Expert Aggregation Scale) ---
            mult_agaci = agaci.get_multiplier()
            lo_4c, hi_4c = p_rule1e - mult_agaci * sig_gp, p_rule1e + mult_agaci * sig_gp
            cov_4c = float(lo_4c <= actual_ret <= hi_4c)
            trade_4c = simulate_trade_bracket(df_ohlc, t, dir_1e, abs(hi_4c - p_rule1e), abs(p_rule1e - lo_4c), aid)

            # --- Model 5: Test 4D (Rule 1E Center + WR-CP Wasserstein Shift-Bounded Scale) ---
            mult_wrcp = wrcp.get_multiplier()
            lo_4d, hi_4d = p_rule1e - mult_wrcp * sig_gp, p_rule1e + mult_wrcp * sig_gp
            cov_4d = float(lo_4d <= actual_ret <= hi_4d)
            trade_4d = simulate_trade_bracket(df_ohlc, t, dir_1e, abs(hi_4d - p_rule1e), abs(p_rule1e - lo_4d), aid)

            # --- Model 6: Test 4E (Rule 1E Center + Asymmetric Conviction-Tilted GP Bracket) ---
            # Tilts TP slightly wider (+8%) in trade direction when conviction |p_rule1e| / sig_gp is high
            conv = min(abs(p_rule1e) / max(sig_gp, 0.5), 1.0)
            tp_mult = 1.282 * (1.0 + 0.12 * conv)
            sl_mult = 1.282
            if dir_1e > 0:
                lo_4e, hi_4e = p_rule1e - sl_mult * sig_gp, p_rule1e + tp_mult * sig_gp
            else:
                lo_4e, hi_4e = p_rule1e - tp_mult * sig_gp, p_rule1e + sl_mult * sig_gp
            cov_4e = float(lo_4e <= actual_ret <= hi_4e)
            trade_4e = simulate_trade_bracket(df_ohlc, t, dir_1e, tp_mult * sig_gp, sl_mult * sig_gp, aid)

            # --- Model 7: Test 4F (Test 5I ORC+MDR+Macro-DWB Center + AgACI Scale) ---
            orc_kappas = compute_ollivier_ricci_curvatures(q_P, P_nb, P_tr, chosen_pos)
            d_pca = P_tr.shape[1]
            subspaces = list(combinations(range(d_pca), min(3, d_pca)))
            recent_tr = np.arange(max(0, len(P_tr) - 250), len(P_tr))
            skills = [evaluate_subspace_skill(P_tr[recent_tr][:, s], y_cand[recent_tr]) for s in subspaces]
            top_k_idx = np.argsort(skills)[-min(8, len(subspaces)):]
            top_views = [subspaces[i] for i in top_k_idx]
            top_skills = np.array([skills[i] for i in top_k_idx])
            w_skills = top_skills / (np.sum(top_skills) + 1e-9) if np.sum(top_skills) > 0 else np.ones(len(top_views)) / len(top_views)
            p_orc_mdr = orc_mdr_smap_predict(q_P, P_nb, y_nb, top_views, w_skills, orc_kappas, theta=1.0)
            m_tr = Z_macro[cand_indices] if Z_macro is not None else None
            m_q = Z_macro[t] if Z_macro is not None else None
            p_macro_dwb = compute_macro_conditioned_dwb(y_cand, vol_sub, cur_vol, m_tr, m_q, p_grid)
            vol_ann = cur_vol * np.sqrt(252) * 100.0
            is_orc_pnas_contractive = (rho_t < 1.0) or (rho_t < 1.12 and np.mean(orc_kappas) > 0.10) or (vol_ann >= 50.0)
            p_5i = p_orc_mdr if is_orc_pnas_contractive else p_macro_dwb
            dir_5i = 1 if p_5i > 0 else -1
            lo_4f, hi_4f = p_5i - mult_agaci * sig_gp, p_5i + mult_agaci * sig_gp
            cov_4f = float(lo_4f <= actual_ret <= hi_4f)
            trade_4f = simulate_trade_bracket(df_ohlc, t, dir_5i, abs(hi_4f - p_5i), abs(p_5i - lo_4f), aid)

            # Update online conformal calibrators causally
            agaci.update(actual_ret, p_rule1e, sig_gp)
            wrcp.update(actual_ret, p_rule1e, sig_gp)

            results.append({
                "date": a.dates[t],
                "year": a.dates[t].year,
                "asset": aid,
                "actual_ret": actual_ret,
                "cov_gp": cov_gp, "cov_4a": cov_4a, "cov_4b": cov_4b, "cov_4c": cov_4c, "cov_4d": cov_4d, "cov_4e": cov_4e, "cov_4f": cov_4f,
                "width_gp": hi_gp - lo_gp, "width_4a": hi_4a - lo_4a, "width_4b": hi_4b - lo_4b,
                "width_4c": hi_4c - lo_4c, "width_4d": hi_4d - lo_4d, "width_4e": hi_4e - lo_4e, "width_4f": hi_4f - lo_4f,
                "win_gp": trade_gp["is_win"], "win_4a": trade_4a["is_win"], "win_4b": trade_4b["is_win"],
                "win_4c": trade_4c["is_win"], "win_4d": trade_4d["is_win"], "win_4e": trade_4e["is_win"], "win_4f": trade_4f["is_win"],
                "r_gp": trade_gp["r_multiple"], "r_4a": trade_4a["r_multiple"], "r_4b": trade_4b["r_multiple"],
                "r_4c": trade_4c["r_multiple"], "r_4d": trade_4d["r_multiple"], "r_4e": trade_4e["r_multiple"], "r_4f": trade_4f["r_multiple"],
                "net_ret_gp": trade_gp["net_ret"], "net_ret_4a": trade_4a["net_ret"], "net_ret_4b": trade_4b["net_ret"],
                "net_ret_4c": trade_4c["net_ret"], "net_ret_4d": trade_4d["net_ret"], "net_ret_4e": trade_4e["net_ret"], "net_ret_4f": trade_4f["net_ret"],
                "mult_agaci": mult_agaci,
            })
            n_queries += 1

        print(f"  {aid:8s}: {n_queries} queries processed ({time.time() - t_asset:.1f}s elapsed)", flush=True)

    df = pd.DataFrame(results).sort_values("date").reset_index(drop=True)
    stamp("agaci_wrcp_rule1e_brackets_rows.csv", df)

    print("\n" + "=" * 120)
    print("CONFORMAL & BRACKET TRADE PERFORMANCE SUMMARY (2016-2026):")
    print("=" * 120)

    models = [
        ("Pure GP-ARD (Baseline)", "gp"),
        ("Test 4A: Rule 2A + GP Scale", "4a"),
        ("Test 4B: Rule 1E + GP Scale", "4b"),
        ("Test 4C: Rule 1E + AgACI Expert", "4c"),
        ("Test 4D: Rule 1E + WR-CP Shift", "4d"),
        ("Test 4E: Rule 1E + Asym Conviction", "4e"),
        ("Test 4F: Test 5I (59.65%) + AgACI", "4f"),
    ]

    summary_rows = []
    for label, m in models:
        cov_pct = df[f"cov_{m}"].mean() * 100.0
        width_mean = df[f"width_{m}"].mean()
        win_rate = df[f"win_{m}"].mean() * 100.0
        mean_r = df[f"r_{m}"].mean()
        total_r = df[f"r_{m}"].sum()
        mean_net_ret = df[f"net_ret_{m}"].mean()

        r_diff = df[f"r_{m}"].values - df["r_gp"].values
        mean_diff, lo_diff, hi_diff = block_boot(df.date, r_diff)

        summary_rows.append({
            "model": label,
            "coverage_pct": cov_pct,
            "mean_width": width_mean,
            "win_rate_pct": win_rate,
            "mean_r": mean_r,
            "total_r": total_r,
            "mean_net_ret": mean_net_ret,
            "r_diff_vs_gp": mean_diff,
            "ci_lo": lo_diff,
            "ci_hi": hi_diff,
        })

    sum_df = pd.DataFrame(summary_rows)
    print(sum_df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    stamp("agaci_wrcp_rule1e_brackets_summary.csv", sum_df)
    print(f"\nDone in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    run_agaci_wrcp_rule1e_brackets()
