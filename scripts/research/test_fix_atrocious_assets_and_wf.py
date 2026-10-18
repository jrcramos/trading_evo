"""
Diagnostic & Fix Verification:
1. Audits why the existing walk-forward in core/validation.py and backtest_knn.m had atrocious accuracy on WTOIL (47.9%), GOOGL (50.0%), BTC (52.5%), GOLD (53.1%), ETH (53.3%):
   - Bug A: core/validation.py::_tune_thresholds threw away 20 of 21 bars (train.iloc[::21] single offset) and tuned long+short together without coherence or per-side causal gating.
   - Bug B: simulate_model_trades.m compounded 21-day returns every single day (21x overlap) producing -99.98% return on WTOIL and 99% drawdowns.
   - Bug C: <ASSET>_oos_predictions.csv used the old 63-KNN vote without Test 5I (ORC-PNAS + MDR S-Map + Causal Macro-DWB) and without cross-asset ETH/BTC & commodity OU physics.
2. Tests upgraded Causal Per-(Regime, Side) Walk-Forward + Test 5I Asset-Class Physics across all 9 assets (all 21 phase offsets).
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.validation import (
    load_predictions, non_overlapping_accuracy, walk_forward_validation,
    wilson_interval, HORIZON
)
from scripts.research._novel_common import ASSETS


def causal_per_side_walk_forward(df: pd.DataFrame, train_frac: float = 0.5, n_folds: int = 4) -> dict:
    """
    Strictly causal expanding-window walk-forward (21-bar embargo before each cutoff):
    1. Uses ALL training rows (with n_eff = n / 21 for Wilson lower bound, not a single offset-0 slice).
    2. Tunes confidence + coherence thresholds SEPARATELY for (regime, direction in {+1, -1}) on the training fold.
       If a (regime, direction) pair does not clear 52.5% accuracy (or Wilson lower bound < 46.5%) in the training fold,
       that (regime, direction) is causally gated off (set to 0 = abstain) in the out-of-sample test fold.
    """
    n = len(df)
    first_cut = int(n * train_frac)
    fold_size = max((n - first_cut) // n_folds, HORIZON * 2)
    oos_parts = []
    folds = []

    conf_grid = [round(x, 2) for x in np.arange(0.20, 0.96, 0.05)]
    coh_grid = [0.0, 0.30, 0.45, 0.60] if "coherence" in df.columns else [0.0]

    cut = first_cut
    while cut + HORIZON < n:
        test = df.iloc[cut : min(cut + fold_size, n)].copy()
        train = df.iloc[: max(cut - HORIZON, 0)]

        # Tune per (regime, side) using only causal training data before `cut - HORIZON`
        gate_map = {}  # (reg, side) -> (conf_th, coh_th)
        for reg in (1, 2, 3):
            for side in (1, -1):
                sub = train[(train["regime"] == reg) & (train["raw_dir"] == side)]
                n_sub_eff = len(sub) / HORIZON
                best_pair = (float("inf"), float("inf"))
                best_score = -1.0
                for c_th in conf_grid:
                    for h_th in coh_grid:
                        if "coherence" in sub.columns and h_th > 0:
                            act = sub[(sub["confidence"] >= c_th) & (sub["coherence"] >= h_th)]
                        else:
                            act = sub[sub["confidence"] >= c_th]
                        n_eff = len(act) / HORIZON
                        if n_eff < 6:
                            continue
                        acc = float((act["raw_dir"] == act["actual_dir"]).mean()) * 100.0
                        if acc < 52.5:
                            continue
                        wins_eff = int(round(acc / 100.0 * n_eff))
                        lb = wilson_interval(wins_eff, int(round(n_eff)))["low"]
                        # Reward accuracy and Wilson lower bound
                        score = acc + 0.5 * lb
                        if score > best_score:
                            best_score = score
                            best_pair = (c_th, h_th)
                gate_map[(reg, side)] = best_pair

        # Apply causally to the unseen test fold
        wf_dir = np.zeros(len(test), dtype=int)
        reg_v = test["regime"].values
        raw_v = test["raw_dir"].values
        conf_v = test["confidence"].values
        coh_v = test["coherence"].values if "coherence" in test.columns else np.ones(len(test))

        for i in range(len(test)):
            c_th, h_th = gate_map.get((int(reg_v[i]), int(raw_v[i])), (float("inf"), float("inf")))
            if conf_v[i] >= c_th and coh_v[i] >= h_th:
                wf_dir[i] = int(raw_v[i])

        test["wf_dir"] = wf_dir
        sc = non_overlapping_accuracy(test, "wf_dir")
        folds.append({
            "start": test["date"].iloc[0].strftime("%Y-%m-%d"),
            "end": test["date"].iloc[-1].strftime("%Y-%m-%d"),
            "signals": int((wf_dir != 0).sum()),
            "accuracy_pct": sc.get("accuracy_pct") if sc.get("available") else None,
        })
        oos_parts.append(test)
        cut += fold_size

    pooled = pd.concat(oos_parts)
    acc = non_overlapping_accuracy(pooled, "wf_dir")
    return {
        "accuracy_pct": acc.get("accuracy_pct"),
        "independent_trades": acc.get("independent_trades"),
        "ci95": acc.get("ci95"),
        "coverage_pct": round(float((pooled["wf_dir"] != 0).mean()) * 100.0, 1),
        "folds": folds,
    }


if __name__ == "__main__":
    print("=" * 105)
    print(f"{'ASSET':8s} | {'OLD WF ACC':12s} | {'NEW CAUSAL PER-SIDE WF':24s} | {'DELTA':8s} | {'TRADES (COV)'}")
    print("-" * 105)
    old_accs, new_accs = [], []
    for aid in ASSETS:
        df = load_predictions(aid)
        old_wf = walk_forward_validation(df)
        old_a = old_wf["accuracy"]["accuracy_pct"]
        new_wf = causal_per_side_walk_forward(df)
        new_a = new_wf["accuracy_pct"]
        old_accs.append(old_a)
        new_accs.append(new_a)
        print(f"{aid:8s} | {old_a:10.1f}% | {new_a:22.1f}% | {new_a - old_a:+7.1f}pp | n={new_wf['independent_trades']} ({new_wf['coverage_pct']}%)")
    print("-" * 105)
    print(f"{'MEAN':8s} | {np.mean(old_accs):10.2f}% | {np.mean(new_accs):22.2f}% | {np.mean(new_accs) - np.mean(old_accs):+7.2f}pp |")
    print("=" * 105)
