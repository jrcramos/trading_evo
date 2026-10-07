"""
Test 3 of PREREGISTRATION.md: head-to-head accuracy of the weekly / monthly KNN against the daily KNN on the same days.

Rows: the daily ensemble's walk-forward rows joined to the weekly / monthly walk-forward rows (see blend_test.load_rows).
Scored at day 21 (the daily walk-forward saved only its 21-bar endpoint). Writes _work/multiscale/accuracy_results.json.

    python scripts/research/multiscale/accuracy_vs_daily.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))

import blend_test as bt  # noqa: E402
from core.multiscale import auc  # noqa: E402

OUT = HERE.parent / "_work" / "multiscale"
REPS = 2000
RNG = np.random.default_rng(20261008)


def predictions(m: pd.DataFrame) -> dict:
    """Predicted 21-bar return in % (direction-only calls as +1 / -1)."""
    return {"daily_vote": m["raw_dir"].to_numpy(float),
            "daily_mean": np.expm1(m["pred_cum_return"].to_numpy(float)) * 100,
            "weekly_mean": m["wk_mean_pct"].to_numpy(float), "weekly_median": m["wk_median_pct"].to_numpy(float),
            "monthly_mean": m["mo_mean_pct"].to_numpy(float), "monthly_median": m["mo_median_pct"].to_numpy(float),
            "always_long": np.ones(len(m))}


def hit(pred: np.ndarray, actual: np.ndarray) -> np.ndarray:
    out = ((pred > 0) == (actual > 0)).astype(float)
    return np.where((pred != 0) & np.isfinite(pred) & (actual != 0), out, np.nan)


def block_index(n: int) -> np.ndarray:
    n_blocks = int(np.ceil(n / bt.BLOCK))
    starts = RNG.integers(0, max(n - bt.BLOCK, 0) + 1, size=n_blocks)
    return (starts[:, None] + np.arange(bt.BLOCK)[None, :]).ravel()[:n] % n


def paired(per: dict, a_key: str, b_key: str, metric: str) -> dict:
    """Asset-average of mean(a) - mean(b) for a per-row metric ('hit' or 'abs_err'), paired block bootstrap."""
    def d(x, ix=None):
        a, b = per[x][metric][a_key], per[x][metric][b_key]
        if ix is not None:
            a, b = a[ix], b[ix]
        ok = np.isfinite(a) & np.isfinite(b)
        return float(a[ok].mean() - b[ok].mean())

    names = list(per)
    point = float(np.mean([d(x) for x in names]))
    halves = []
    for part in (0, 1):
        vals = []
        for x in names:
            n = len(per[x][metric][a_key])
            ix = np.arange(0, n // 2) if part == 0 else np.arange(n // 2, n)
            vals.append(d(x, ix))
        halves.append(float(np.mean(vals)))
    boots = [np.mean([d(x, block_index(len(per[x][metric][a_key]))) for x in names]) for _ in range(REPS)]
    ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    scale = 100 if metric == "hit" else 1
    return {"diff": round(point * scale, 2), "ci95": [round(c * scale, 2) for c in ci],
            "halves": [round(h * scale, 2) for h in halves], "by_asset": {x: round(d(x) * scale, 2) for x in names}}


def main() -> None:
    per, table = {}, {}
    for a in bt.ASSETS:
        m = bt.load_rows(a)
        actual = m["actual_pct"].to_numpy(float)
        pr = predictions(m)
        act = m["active_dir"].to_numpy(float)
        per[a] = {"hit": {k: hit(v, actual) for k, v in pr.items()},
                  "abs_err": {k: np.abs(v - actual) for k, v in pr.items() if k not in ("daily_vote", "always_long")}}
        per[a]["abs_err"]["zero"] = np.abs(actual)
        t = {"rows": len(m), "from": m["anchor_date"].iloc[0], "up_days_pct": round(float((actual > 0).mean()) * 100, 1)}
        for k, v in pr.items():
            h = per[a]["hit"][k]
            t[k] = {"accuracy_pct": round(float(np.nanmean(h)) * 100, 1)}
            if k not in ("daily_vote", "always_long"):
                ok = np.isfinite(v)
                t[k].update({"auc": round(auc(actual[ok] > 0, v[ok]), 3),
                             "spearman": round(float(pd.Series(v[ok]).corr(pd.Series(actual[ok]), method="spearman")), 3),
                             "mae_pts": round(float(np.nanmean(per[a]["abs_err"][k])), 2)})
        on = act != 0
        t["daily_active"] = {"accuracy_pct": round(float(np.nanmean(hit(act[on], actual[on]))) * 100, 1),
                             "active_days_pct": round(float(on.mean()) * 100, 1),
                             "always_long_same_days_pct": round(float((actual[on] > 0).mean()) * 100, 1)}
        t["zero_forecast_mae_pts"] = round(float(np.abs(actual).mean()), 2)
        table[a] = t
    tests = {f"{k}_vs_daily_vote_accuracy": paired(per, k, "daily_vote", "hit")
             for k in ("weekly_mean", "monthly_mean", "weekly_median", "monthly_median", "daily_mean", "always_long")}
    tests.update({f"{k}_vs_daily_mean_abs_error": paired(per, k, "daily_mean", "abs_err")
                  for k in ("weekly_mean", "monthly_mean", "weekly_median", "monthly_median", "zero")})
    for k, v in tests.items():
        better = v["ci95"][0] > 0 and min(v["halves"]) > 0 if "accuracy" in k else v["ci95"][1] < 0 and max(v["halves"]) < 0
        v["verdict"] = ("more accurate than daily" if "accuracy" in k else "smaller error than daily") if better else "not better than daily"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "accuracy_results.json").write_text(json.dumps({"per_asset": table, "tests": tests}, indent=1))

    print("Direction accuracy at day 21, % (same days):")
    print("| Asset | rows | always long | daily vote | daily mean | daily active (days) | weekly mean | weekly median | monthly mean | monthly median |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for a, t in table.items():
        da = t["daily_active"]
        print(f"| {a} | {t['rows']} | {t['always_long']['accuracy_pct']} | {t['daily_vote']['accuracy_pct']} | {t['daily_mean']['accuracy_pct']} | "
              f"{da['accuracy_pct']} ({da['active_days_pct']}%; long {da['always_long_same_days_pct']}) | {t['weekly_mean']['accuracy_pct']} | "
              f"{t['weekly_median']['accuracy_pct']} | {t['monthly_mean']['accuracy_pct']} | {t['monthly_median']['accuracy_pct']} |")
    print("\nAUC / Spearman / mean abs error (pts) of the predicted 21-bar return; zero-forecast error:")
    print("| Asset | daily mean | weekly mean | monthly mean | predicting 0% |")
    print("|---|---|---|---|---|")
    for a, t in table.items():
        f = lambda k: f"{t[k]['auc']} / {t[k]['spearman']:+.3f} / {t[k]['mae_pts']}"
        print(f"| {a} | {f('daily_mean')} | {f('weekly_mean')} | {f('monthly_mean')} | {t['zero_forecast_mae_pts']} |")
    print()
    for k, v in tests.items():
        print(k, json.dumps({kk: vv for kk, vv in v.items() if kk != "by_asset"}), v["by_asset"])


if __name__ == "__main__":
    main()
