"""
Test 6 of PREREGISTRATION.md: what the past says about the fan as the bar-by-bar average of the KNNs' lines.

Band part: the weekly + 2- to 6-bar KNNs' P5 / P25 / P50 / P75 / P95 at day 21, averaged level by level, against a plain
volatility band and each KNN's own band (the daily ensemble's band was never saved historically). Mean part: the average of the
seven KNN means (daily mean on its 2018+ walk-forward days) against the daily mean. Writes _work/multiscale/fan_results.json.

    python scripts/research/multiscale/fan_average_test.py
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
from core.multiscale import load_oos, load_stride_oos  # noqa: E402

OUT = HERE.parent / "_work" / "multiscale"
KNNS = ["wk"] + [f"s{k}" for k in (2, 3, 4, 5, 6)]
LEVELS = {5: "p5", 25: "p25", 50: "median", 75: "p75", 95: "p95"}
Z = {5: -1.6448536, 25: -0.6744898, 50: 0.0, 75: 0.6744898, 95: 1.6448536}


def pinball(pred: np.ndarray, y: np.ndarray, q: float) -> np.ndarray:
    e = y - pred
    return np.maximum(q * e, (q - 1) * e)


def score_band(band: dict, y: np.ndarray) -> dict:
    pb = np.mean([pinball(band[q], y, q / 100) for q in LEVELS], axis=0)
    return {"cov90_pct": round(float(((y >= band[5]) & (y <= band[95])).mean()) * 100, 1),
            "cov50_pct": round(float(((y >= band[25]) & (y <= band[75])).mean()) * 100, 1),
            "below_p5_pct": round(float((y < band[5]).mean()) * 100, 1), "above_p95_pct": round(float((y > band[95]).mean()) * 100, 1),
            "pinball": float(pb.mean())}


def main() -> None:
    res = {"band": {}, "mean": {}}
    for a in bt.ASSETS:
        w = load_oos(a)[["anchor_date"] + [f"wk_{LEVELS[q]}_pct" for q in LEVELS] + ["wk_mean_pct", "actual_pct"]]
        s = load_stride_oos(a).drop(columns=["actual_pct"])
        d = w.merge(s, on="anchor_date").dropna().reset_index(drop=True)
        y = d["actual_pct"].to_numpy(float)
        px = pd.read_csv(bt.DATA / ("BTCUSDT_1d.csv" if a == "BTC" else f"{a}_1d.csv"), usecols=["Date", "Close"])
        sig = pd.Series((np.log(px["Close"]).diff().rolling(63).std() * np.sqrt(21)).to_numpy(), index=px["Date"].str[:10])
        sg = sig.reindex(d["anchor_date"]).to_numpy()
        ok = np.isfinite(sg)
        d, y, sg = d[ok].reset_index(drop=True), y[ok], sg[ok]
        avg = {q: np.mean([d[f"{k}_{LEVELS[q]}_pct"].to_numpy(float) for k in KNNS], axis=0) for q in LEVELS}
        vol = {q: np.expm1(Z[q] * sg) * 100 for q in LEVELS}
        own = {k: score_band({q: d[f"{k}_{LEVELS[q]}_pct"].to_numpy(float) for q in LEVELS}, y) for k in KNNS}
        r = {"rows": len(d), "from": str(d["anchor_date"].iloc[0]), "average_of_6": score_band(avg, y), "volatility_band": score_band(vol, y),
             "own_bands": own}
        r["pinball_vs_vol_pct"] = round((r["average_of_6"]["pinball"] / r["volatility_band"]["pinball"] - 1) * 100, 1)
        r["pinball_vs_best_single_pct"] = round((r["average_of_6"]["pinball"] / min(v["pinball"] for v in own.values()) - 1) * 100, 1)
        res["band"][a] = r

        m = bt.load_rows(a).merge(s, on="anchor_date")
        m = m.dropna(subset=["wk_mean_pct"] + [f"s{k}_mean_pct" for k in (2, 3, 4, 5, 6)]).reset_index(drop=True)
        yy = m["actual_pct"].to_numpy(float)
        daily = np.expm1(m["pred_cum_return"].to_numpy(float)) * 100
        avg7 = np.mean([daily, m["wk_mean_pct"].to_numpy(float)] + [m[f"s{k}_mean_pct"].to_numpy(float) for k in (2, 3, 4, 5, 6)], axis=0)
        hit = lambda p: float((((p > 0) == (yy > 0)) & (yy != 0)).sum() / max((yy != 0).sum(), 1)) * 100
        res["mean"][a] = {"rows": len(m), "acc_daily_mean": round(hit(daily), 1), "acc_avg7_mean": round(hit(avg7), 1),
                          "acc_always_long": round(float((yy > 0).mean()) * 100, 1),
                          "mae_daily_mean": round(float(np.abs(daily - yy).mean()), 2), "mae_avg7_mean": round(float(np.abs(avg7 - yy).mean()), 2),
                          "mae_zero": round(float(np.abs(yy).mean()), 2)}

    b = res["band"]
    summ = {"cov90_avg_pct": round(float(np.mean([v["average_of_6"]["cov90_pct"] for v in b.values()])), 1),
            "cov50_avg_pct": round(float(np.mean([v["average_of_6"]["cov50_pct"] for v in b.values()])), 1),
            "vol_cov90_pct": round(float(np.mean([v["volatility_band"]["cov90_pct"] for v in b.values()])), 1),
            "pinball_vs_vol_pct": round(float(np.mean([v["pinball_vs_vol_pct"] for v in b.values()])), 1),
            "pinball_vs_best_single_pct": round(float(np.mean([v["pinball_vs_best_single_pct"] for v in b.values()])), 1)}
    summ["recommend_switch_back"] = bool(summ["cov90_avg_pct"] < 85 or summ["pinball_vs_vol_pct"] > 10)
    mm = res["mean"]
    summ["mean_acc_daily"] = round(float(np.mean([v["acc_daily_mean"] for v in mm.values()])), 1)
    summ["mean_acc_avg7"] = round(float(np.mean([v["acc_avg7_mean"] for v in mm.values()])), 1)
    summ["mean_acc_long"] = round(float(np.mean([v["acc_always_long"] for v in mm.values()])), 1)
    summ["mae_daily"] = round(float(np.mean([v["mae_daily_mean"] for v in mm.values()])), 2)
    summ["mae_avg7"] = round(float(np.mean([v["mae_avg7_mean"] for v in mm.values()])), 2)
    summ["mae_zero"] = round(float(np.mean([v["mae_zero"] for v in mm.values()])), 2)
    res["summary"] = summ
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fan_results.json").write_text(json.dumps(res, indent=1))

    print("| Asset | rows (from) | averaged band: 90% / 50% held, below P5 / above P95 | volatility band 90% held | pinball vs vol band | vs best single KNN band |")
    print("|---|---|---|---|---|---|")
    for a, r in b.items():
        av = r["average_of_6"]
        print(f"| {a} | {r['rows']} ({r['from']}) | {av['cov90_pct']} / {av['cov50_pct']}, {av['below_p5_pct']} / {av['above_p95_pct']} | "
              f"{r['volatility_band']['cov90_pct']} | {r['pinball_vs_vol_pct']:+.1f}% | {r['pinball_vs_best_single_pct']:+.1f}% |")
    print("\n| Asset | rows | daily mean acc. | 7-KNN average mean acc. | always long | MAE daily / 7-KNN avg / predicting 0 |")
    print("|---|---|---|---|---|---|")
    for a, r in mm.items():
        print(f"| {a} | {r['rows']} | {r['acc_daily_mean']} | {r['acc_avg7_mean']} | {r['acc_always_long']} | {r['mae_daily_mean']} / {r['mae_avg7_mean']} / {r['mae_zero']} |")
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
