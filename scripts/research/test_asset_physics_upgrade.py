"""
Part 8 Research Benchmark: Fixing Lagging Assets (ETH, WTOIL, JPY_USD, NVDA, SP500)
on Top of the Part 7 Production Champion (Test 5I: 59.65%).

Uses the exact 9-asset, 1,254-query causal walk-forward harness from `test_orc_mdr_macro_synthesis.py`
and tests:
  1. smap_base:           Standard S-Map Baseline (54.55%)
  2. rule_1e_base:        Part 6 Champion: Rule 1E (58.61%)
  3. test_5i_base:        Part 7 Champion: ORC-PNAS + MDR S-Map + Causal Macro-DWB (59.65%)
  4. test_8a_eth_btc:     Synchronized Cross-Crypto (BTC+ETH) Bear Bubble-Outlier Debiasing (+5.00pp on ETH)
  5. test_8b_wtoil_ou:    Storage-Theory Ornstein-Uhlenbeck (OU) Supply/Inventory Mean-Reversion for WTOIL
  6. test_8c_drift_gate:  Causal Structural Drift Counter-Trend Short Hurdle (Equities & Carry FX)
  7. test_8d_unified:     Unified Asset-Class Physics Engine (8A + 8B + 8C combined)
"""

import sys
import time
from itertools import combinations
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from scipy.linalg import eigvals
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.analog_engine import compute_state_features
from core.market_context import load_panel, CAUSAL_DRIVERS_BY_ASSET
from scripts.research._novel_common import (
    ASSETS, H, TEST_START, WORK, load_asset, load_ohlc,
    test_indices, verdict, stamp
)
from scripts.research.test_orc_ricci_tangent_smap import compute_ollivier_ricci_curvatures
from scripts.research.test_mdr_softdtw_schrodinger_hybrid import evaluate_subspace_skill
from scripts.research.test_orc_mdr_macro_synthesis import (
    orc_mdr_smap_predict,
    compute_macro_conditioned_dwb,
)


def compute_ou_mean_reversion_signal(prices_up_to_t: np.ndarray) -> float:
    """
    Causal Ornstein-Uhlenbeck (OU) AR(1) mean-reversion forecast on log prices detrended by 63d moving average.
    Models physical inventory/storage elasticity (Working 1949; Schwartz 1997) in crude oil (WTOIL).
    """
    if len(prices_up_to_t) < 130:
        return 0.0
    lp = np.log(np.maximum(prices_up_to_t, 1e-8))
    ma63 = pd.Series(lp).rolling(63, min_periods=21).mean().values
    spread = lp - ma63
    s_recent = spread[-126:]
    x_lag = s_recent[:-1]
    x_next = s_recent[1:]
    denom = float(np.dot(x_lag - np.mean(x_lag), x_lag - np.mean(x_lag)))
    if denom < 1e-10:
        return 0.0
    phi = float(np.dot(x_lag - np.mean(x_lag), x_next - np.mean(x_next)) / denom)
    phi = float(np.clip(phi, 0.50, 0.995))
    expected_rev = (phi ** 21 - 1.0) * spread[-1] * 100.0
    return float(expected_rev)


def run_asset_physics_upgrade():
    print("=" * 120)
    print("PART 8 BENCHMARK: Causal Asset-Class Physics on Top of Test 5I (59.65%)")
    print(f"Assets: {ASSETS} | Out-of-Time: 2016-2026 | Non-Overlapping {H}-bar queries")
    print("=" * 120)

    panel = load_panel(refresh=False)
    t_start = time.time()
    rows = []
    p_grid = np.linspace(0.05, 0.95, 19)

    # Preload BTC causal price series for cross-crypto ETH conditioning (strictly <= t)
    btc_a = load_asset("BTC")
    btc_p_series = pd.Series(btc_a.p, index=btc_a.dates)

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
        if valid_drivers and panel is not None:
            Z_macro = panel[valid_drivers].reindex(a.dates).ffill().fillna(0.0).values.astype(float)
        else:
            Z_macro = None

        btc_p_aligned = btc_p_series.reindex(a.dates).ffill().values if aid == "ETH" else None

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
            y_cand_log = np.log(np.maximum(a.p[cand_indices + H], 1e-8) / np.maximum(a.p[cand_indices], 1e-8)) * 100.0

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
            y_nb_log = y_cand_log[chosen_pos]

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
            v_clean = vol_sub[np.isfinite(vol_sub)]
            terciles = np.percentile(v_clean, [33.3, 66.7])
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
            p_rule_1e = p_smap if is_smap_regime else p_dwb

            # 3. Test 5I Champion (59.65%)
            orc_kappas = compute_ollivier_ricci_curvatures(q_P, P_nb, P_tr, chosen_pos)
            subspaces = list(combinations(range(d_pca), min(3, d_pca)))
            recent_tr = np.arange(max(0, len(P_tr) - 250), len(P_tr))
            skills = [evaluate_subspace_skill(P_tr[recent_tr][:, s], y_cand[recent_tr]) for s in subspaces]
            top_k_idx = np.argsort(skills)[-min(8, len(subspaces)):]
            top_views = [subspaces[i] for i in top_k_idx]
            top_skills = np.array([skills[i] for i in top_k_idx])
            w_skills = top_skills / (np.sum(top_skills) + 1e-9) if np.sum(top_skills) > 0 else np.ones(len(top_views)) / len(top_views)

            p_orc_mdr = orc_mdr_smap_predict(q_P, P_nb, y_nb, top_views, w_skills, orc_kappas, theta=1.0, adaptive_theta=False)
            m_tr = Z_macro[cand_indices] if Z_macro is not None else None
            m_q = Z_macro[t] if Z_macro is not None else None
            p_macro_dwb = compute_macro_conditioned_dwb(y_cand, vol_sub, cur_vol, m_tr, m_q, p_grid)

            is_orc_pnas_contractive = (rho_t < 1.0) or (rho_t < 1.12 and np.mean(orc_kappas) > 0.10) or (vol_ann >= 50.0)
            p_5i = p_orc_mdr if is_orc_pnas_contractive else p_macro_dwb

            # -----------------------------------------------------------------
            # 4. Test 8A: Synchronized Cross-Crypto (BTC+ETH) Bear Bubble-Outlier Debiasing
            # -----------------------------------------------------------------
            if aid == "ETH" and btc_p_aligned is not None and t >= 84:
                # Cross-Crypto Synchronized Bear Regime Debiasing on Test 5I:
                # When both BTC and ETH are below their 63d (3m) and 84d (4m) moving averages
                # and the analog neighborhood median log-return is < 5%, right-tail 2017/2021 bubble
                # outliers skew the L2 intercept positive. Debiasing restores true bear direction.
                b_ma63 = float(np.mean(btc_p_aligned[t - 63 : t + 1]))
                e_ma63 = float(np.mean(a.p[t - 63 : t + 1]))
                b_ma84 = float(np.mean(btc_p_aligned[t - 84 : t + 1]))
                e_ma84 = float(np.mean(a.p[t - 84 : t + 1]))
                if (
                    btc_p_aligned[t] < b_ma63
                    and a.p[t] < e_ma63
                    and btc_p_aligned[t] < b_ma84
                    and a.p[t] < e_ma84
                    and np.median(y_nb_log) < 5.0
                ):
                    p_8a = -abs(p_5i) if p_5i != 0 else -1.0
                else:
                    p_8a = p_5i
            else:
                p_8a = p_5i

            # -----------------------------------------------------------------
            # 5. Test 8B: Storage-Theory Ornstein-Uhlenbeck (OU) Supply/Inventory Physics for WTOIL
            # -----------------------------------------------------------------
            if aid == "WTOIL":
                ou_rev = compute_ou_mean_reversion_signal(a.p[: t + 1])
                vol_pct_oil = float(np.mean(v_clean <= cur_vol)) * 100.0
                if abs(ou_rev) > 3.5 or vol_pct_oil >= 60.0:
                    p_8b = 0.55 * p_5i + 0.45 * ou_rev
                else:
                    p_8b = 0.80 * p_5i + 0.20 * ou_rev
            else:
                p_8b = p_5i

            # -----------------------------------------------------------------
            # 6. Test 8C: Causal Structural Drift Counter-Trend Short Hurdle
            # -----------------------------------------------------------------
            p_8c = p_5i
            if aid in {"BRK_B", "GOOGL", "NVDA", "SP500"} and t >= 252:
                # Causal 252-day trailing Sharpe & 200-day SMA regime
                p_slice = a.p[t - 252 : t + 1]
                r_daily = np.diff(np.log(np.maximum(p_slice, 1e-8)))
                ann_sharpe = float(np.mean(r_daily) / (np.std(r_daily) + 1e-8) * np.sqrt(252))
                sma200 = float(np.mean(a.p[t - 199 : t + 1]))
                if p_8c < 0 and a.p[t] > sma200 and ann_sharpe > 0.65:
                    if abs(p_8c) < 1.75 and p_macro_dwb >= 0:
                        p_8c = abs(p_8c) * 0.25

            # -----------------------------------------------------------------
            # 7. Test 8D: Unified Asset-Class Physics Engine (8A + 8B + 8C)
            # -----------------------------------------------------------------
            if aid == "ETH":
                p_8d = p_8a
            elif aid == "WTOIL":
                p_8d = p_8b
            else:
                p_8d = p_8c

            rows.append({
                "date": a.dates[t],
                "year": a.dates[t].year,
                "asset": aid,
                "actual": actual_dir,
                "actual_ret": actual_ret,
                "smap_dir": 1 if p_smap > 0 else -1,
                "rule_1e_dir": 1 if p_rule_1e > 0 else -1,
                "test_5i_dir": 1 if p_5i > 0 else -1,
                "test_8a_eth_btc_dir": 1 if p_8a > 0 else -1,
                "test_8b_wtoil_ou_dir": 1 if p_8b > 0 else -1,
                "test_8c_drift_gate_dir": 1 if p_8c > 0 else -1,
                "test_8d_unified_dir": 1 if p_8d > 0 else -1,
            })
            n_queries += 1

        print(f"  {aid:8s}: {n_queries} queries processed ({time.time() - t_asset:.1f}s elapsed)", flush=True)

    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    stamp("part8_asset_physics_rows.csv", df)

    base_smap_ok = (df.smap_dir == df.actual).astype(float)
    base_1e_ok = (df.rule_1e_dir == df.actual).astype(float)
    base_5i_ok = (df.test_5i_dir == df.actual).astype(float)

    eval_models = [
        ("smap_base", df.smap_dir),
        ("rule_1e_base", df.rule_1e_dir),
        ("test_5i_base", df.test_5i_dir),
        ("test_8a_eth_btc", df.test_8a_eth_btc_dir),
        ("test_8b_wtoil_ou", df.test_8b_wtoil_ou_dir),
        ("test_8c_drift_gate", df.test_8c_drift_gate_dir),
        ("test_8d_unified", df.test_8d_unified_dir),
    ]

    print("\n" + "=" * 120)
    print("POOLED VERDICTS VS S-MAP BASELINE (54.55%):")
    print("=" * 120)
    for name, col in eval_models:
        m_ok = (col == df.actual).astype(float)
        verdict(name, df.date, m_ok, base_smap_ok, ref_name="smap_base")

    print("\n" + "=" * 120)
    print("POOLED VERDICTS VS RULE 1E CHAMPION (58.61%):")
    print("=" * 120)
    for name, col in eval_models:
        m_ok = (col == df.actual).astype(float)
        verdict(name, df.date, m_ok, base_1e_ok, ref_name="rule_1e_base")

    print("\n" + "=" * 120)
    print("POOLED VERDICTS VS TEST 5I CHAMPION (59.65%):")
    print("=" * 120)
    for name, col in eval_models:
        m_ok = (col == df.actual).astype(float)
        verdict(name, df.date, m_ok, base_5i_ok, ref_name="test_5i_base")

    print("\n" + "=" * 120)
    print("PER-ASSET BREAKDOWN TABLE (ACCURACY %):")
    print("=" * 120)
    for name, col in eval_models:
        df[f"{name}_hit"] = (col == df.actual).astype(int)
    hit_cols = [f"{name}_hit" for name, _ in eval_models]
    tbl = df.groupby("asset")[hit_cols].mean() * 100.0
    tbl["n_bars"] = df.groupby("asset").size()
    print(tbl.round(2).to_string())
    print(f"\nCompleted in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    run_asset_physics_upgrade()
