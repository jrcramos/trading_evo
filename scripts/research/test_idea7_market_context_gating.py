# Research script: Idea 7 - Market Context Regime Gating on Long/Flat Strategy
# Tests whether gating KNN Long signals with cross-asset macro context (favorable or non-toxic)
# improves Sharpe ratio and drawdown across all 9 assets.

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.timesfm_backtest import ASSETS, load_closes
from core import market_context, regime_model as rm

H = 21           # 21-bar forecast horizon
L = 28           # 28-bar lookback window
K = 10           # top 10 analogs
SEP = 14         # 14-bar separation
TEST_START = pd.Timestamp("2016-01-01")
ROUNDTRIP_COST = 0.0016


def run_gating_experiment():
    print("=" * 95)
    print("IDEA 7: MARKET CONTEXT REGIME GATING BENCHMARK")
    print("Testing 2016-present causal walk-forward: Long/Flat vs. Favorable Only vs. Skip Worst 30%")
    print("=" * 95)

    t0 = time.time()

    # Load market context predictions
    # Build causal walk-forward panel
    df_panel = rm.build_dataset(ASSETS)
    wf_scored = rm.walk_forward(df_panel, ASSETS, first_year=2015)
    
    # Add favorable (top 30%) and non-toxic (not bottom 30%) flags causally
    wf_scored = rm.add_favorable(wf_scored, q=0.70)
    wf_30 = rm.add_favorable(wf_scored[["date", "asset_id", "p_up", "y"]], q=0.30).rename(columns={"favorable": "not_bottom"})
    wf_scored = wf_scored.merge(wf_30[["date", "asset_id", "not_bottom"]], on=["date", "asset_id"])

    results = []

    for aid in ASSETS:
        s = load_closes(aid)
        dates = s.index
        p = s.values.astype(float)
        N = len(p)

        # Rank-normalized price windows
        lp = np.log(p)
        W = np.lib.stride_tricks.sliding_window_view(lp, L)
        R = rankdata(W, axis=1).astype(np.float32)
        R -= R.mean(axis=1, keepdims=True)
        norm = np.linalg.norm(R, axis=1, keepdims=True) + 1e-9
        R /= norm

        fwd = np.full(N, np.nan)
        fwd[: N - H] = (p[H:] - p[:-H]) / p[:-H]

        test_mask = (dates >= TEST_START) & (np.arange(N) >= L + 252) & (np.arange(N) < N - H)
        test_indices = np.where(test_mask)[0]

        ctx_asset = wf_scored[wf_scored["asset_id"] == aid].set_index("date")

        signals_knn = []
        is_fav = []
        is_not_bottom = []
        valid_indices = []

        for t in test_indices:
            d = dates[t]
            if d not in ctx_asset.index:
                continue

            q_norm = R[t - L + 1]
            max_cand_end = t - H

            cand_R = R[: max_cand_end - L + 2]
            cand_ends = np.arange(L - 1, max_cand_end + 1)
            sims = cand_R @ q_norm

            order = np.argsort(-sims)
            chosen = []
            for o in order:
                end_idx = cand_ends[o]
                if all(abs(end_idx - ex) >= SEP for ex in chosen):
                    chosen.append(end_idx)
                    if len(chosen) == K:
                        break

            med_ret = np.median(fwd[chosen])
            signals_knn.append(1 if med_ret >= 0 else 0)
            is_fav.append(bool(ctx_asset.loc[d, "favorable"]))
            is_not_bottom.append(bool(ctx_asset.loc[d, "not_bottom"]))
            valid_indices.append(t)

        df_trades = pd.DataFrame({
            "date": dates[valid_indices],
            "ret_21": fwd[valid_indices],
            "knn_long": signals_knn,
            "favorable": is_fav,
            "not_bottom": is_not_bottom,
        })

        # Policies
        # 1. Base Long/Flat: Long when KNN is long
        df_trades["pos_base"] = df_trades["knn_long"]
        # 2. Favorable Only: Long when KNN is long AND market context favorable (top 30%)
        df_trades["pos_fav"] = np.where(df_trades["knn_long"] & df_trades["favorable"], 1, 0)
        # 3. Skip Worst 30%: Long when KNN is long AND market context is NOT in worst 30%
        df_trades["pos_nb"] = np.where(df_trades["knn_long"] & df_trades["not_bottom"], 1, 0)

        def eval_curve(pos_col):
            sharpes, cagrs, mdds, expos = [], [], [], []
            for off in range(H):
                sub = df_trades.iloc[off::H]
                if len(sub) < 10:
                    continue
                pos = sub[pos_col].values
                raw_ret = pos * sub["ret_21"].values
                costs = np.where(pos != 0, ROUNDTRIP_COST, 0.0)
                net_ret = raw_ret - costs

                eq = np.cumprod(1.0 + net_ret)
                years = (sub["date"].iloc[-1] - sub["date"].iloc[0]).days / 365.25
                cagr = (eq[-1] ** (1.0 / max(1e-3, years)) - 1.0) * 100.0 if eq[-1] > 0 else -100.0

                peak = np.maximum.accumulate(eq)
                dd = (eq - peak) / peak
                mdd = abs(np.min(dd)) * 100.0

                trades_per_year = 252.0 / H
                sharpe = (np.mean(net_ret) / (np.std(net_ret) + 1e-9)) * np.sqrt(trades_per_year)

                sharpes.append(sharpe)
                cagrs.append(cagr)
                mdds.append(mdd)
                expos.append(np.mean(pos) * 100.0)

            return {
                "sharpe": float(np.mean(sharpes)),
                "cagr": float(np.mean(cagrs)),
                "mdd": float(np.mean(mdds)),
                "expo": float(np.mean(expos)),
            }

        res_base = eval_curve("pos_base")
        res_fav = eval_curve("pos_fav")
        res_nb = eval_curve("pos_nb")

        print(f"Asset: {aid:8s} | "
              f"Base L/F: Sh {res_base['sharpe']:+4.2f}, CAGR {res_base['cagr']:+5.1f}%, MDD {res_base['mdd']:4.1f}% | "
              f"Fav Only: Sh {res_fav['sharpe']:+4.2f}, CAGR {res_fav['cagr']:+5.1f}%, MDD {res_fav['mdd']:4.1f}% | "
              f"Skip Worst: Sh {res_nb['sharpe']:+4.2f}, CAGR {res_nb['cagr']:+5.1f}%, MDD {res_nb['mdd']:4.1f}%")

        results.append({
            "asset": aid,
            "base_sh": res_base["sharpe"], "base_cagr": res_base["cagr"], "base_mdd": res_base["mdd"],
            "fav_sh": res_fav["sharpe"], "fav_cagr": res_fav["cagr"], "fav_mdd": res_fav["mdd"],
            "nb_sh": res_nb["sharpe"], "nb_cagr": res_nb["cagr"], "nb_mdd": res_nb["mdd"],
        })

    df_sum = pd.DataFrame(results)
    print("-" * 95)
    print(f"AVERAGE  | Base L/F: Sh {df_sum['base_sh'].mean():+4.2f}, CAGR {df_sum['base_cagr'].mean():+5.1f}%, MDD {df_sum['base_mdd'].mean():4.1f}% | "
          f"Fav Only: Sh {df_sum['fav_sh'].mean():+4.2f}, CAGR {df_sum['fav_cagr'].mean():+5.1f}%, MDD {df_sum['fav_mdd'].mean():4.1f}% | "
          f"Skip Worst: Sh {df_sum['nb_sh'].mean():+4.2f}, CAGR {df_sum['nb_cagr'].mean():+5.1f}%, MDD {df_sum['nb_mdd'].mean():4.1f}%")
    print("=" * 95)
    print(f"Run completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    run_gating_experiment()
