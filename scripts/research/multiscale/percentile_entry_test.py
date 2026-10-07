"""
Test 10 of PREREGISTRATION.md: entry (long / short / none) and stop chosen from the averaged fan's percentiles, against the app's
gated calls, with three exits. Writes _work/multiscale/percentile_entry_results.json.

    python scripts/research/multiscale/percentile_entry_test.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))

import blend_test as bt  # noqa: E402
import stride_test as st  # noqa: E402
from bracket_rules_test import FLOOR, SLOW, nm, walk  # noqa: E402
from knn_weights_test import closes_by_anchor  # noqa: E402

OUT = HERE.parent / "_work" / "multiscale"


def levels(m) -> dict:
    daily_mean = np.expm1(m["pred_cum_return"].to_numpy(float)) * 100
    q = {"p50": np.mean([daily_mean] + [m[f"{k}_median_pct"].to_numpy(float) for k in SLOW], axis=0)}
    for lv in ("p5", "p25", "p75", "p95"):
        q[lv] = np.mean([m[f"{k}_{lv}_pct"].to_numpy(float) for k in SLOW], axis=0)
    q["p10"] = q["p5"] + (q["p25"] - q["p5"]) * (10 - 5) / (25 - 5)      # interpolated (not stored historically)
    q["p90"] = q["p75"] + (q["p95"] - q["p75"]) * (90 - 75) / (95 - 75)
    return q


def run_asset(asset: str) -> dict:
    m = st.load(asset)
    q = levels(m)
    paths = closes_by_anchor(asset, m["anchor_date"])
    path_pct = (paths / paths[:, :1] - 1) * 100
    ok = np.isfinite(path_pct).all(axis=1)
    act = m["active_dir"].to_numpy(float)
    gate = np.all(st.voices(m)[1:] == act, axis=0) & (act != 0)
    entries = {"E50": np.sign(q["p50"]),
               "E25": np.where(q["p25"] > 0, 1.0, np.where(q["p75"] < 0, -1.0, 0.0)),
               "E10": np.where(q["p10"] > 0, 1.0, np.where(q["p90"] < 0, -1.0, 0.0)),
               "APP": np.where(gate, act, 0.0)}
    cl, cs = m["cost_long"].to_numpy(float), m["cost_short"].to_numpy(float)
    res = {"y": m["actual_pct"].to_numpy(float)}
    for en, d_all in entries.items():
        for ex in ("D", "S10", "H"):
            net = np.where(ok, 0.0, np.nan)
            n_tr, n_short = 0, 0
            for i in np.where(ok & (d_all != 0))[0]:
                d = d_all[i]
                if ex == "H":
                    net[i] = d * path_pct[i, -1] - (cl[i] if d > 0 else cs[i])
                else:
                    tp_lv, sl_lv = ("p95", "p5") if ex == "D" else ("p75", "p10")
                    if d > 0:
                        tp, sl = max(q[tp_lv][i], FLOOR), min(q[sl_lv][i], -FLOOR)
                    else:
                        mir = {"p95": "p5", "p5": "p95", "p75": "p25", "p10": "p90"}
                        tp, sl = min(q[mir[tp_lv]][i], -FLOOR), max(q[mir[sl_lv]][i], FLOOR)
                    if ex == "D" and abs(tp) / abs(sl) < 1.0:
                        continue
                    net[i] = d * walk(d, tp, sl, path_pct[i]) - (cl[i] if d > 0 else cs[i])
                n_tr += 1
                n_short += int(d < 0)
            res[f"{en}_{ex}"] = net
            res[f"{en}_{ex}_n"] = (n_tr, n_short)
    lng = np.where(ok, path_pct[:, -1] - cl, np.nan)
    res["LONG"] = lng
    res["days"] = int(ok.sum())
    return res


def main() -> None:
    per = {a: run_asset(a) for a in bt.ASSETS}
    tests = {}
    for ex in ("D", "S10", "H"):
        for en in ("E50", "E25", "E10", "APP"):
            tests[f"{en}_{ex}"] = st.boot(per, lambda r, ix, k=f"{en}_{ex}": nm(r[k], ix))
        for en in ("E50", "E25", "E10"):
            t = st.boot(per, lambda r, ix, a=f"{en}_{ex}", b=f"APP_{ex}": nm(r[a], ix) - nm(r[b], ix))
            t["PASS"] = bool(t["diff"] > 0 and t["ci95"][0] > 0 and min(t["halves"]) > 0)
            tests[f"{en}_minus_APP_{ex}"] = t
    tests["LONG_every_day"] = st.boot(per, lambda r, ix: nm(r["LONG"], ix))

    print("Net % per day (no trade = 0), asset average [95% interval]; trades (shorts) summed over the nine assets")
    print("| Entry | exit D (TP P95 / SL P5, R:R >= 1) | exit S10 (TP P75 / SL P10) | exit H (hold 21 bars) | trades (shorts) |")
    print("|---|---|---|---|---|")
    for en in ("E50", "E25", "E10", "APP"):
        cells = [f"{tests[f'{en}_{ex}']['diff']:+.3f} [{tests[f'{en}_{ex}']['ci95'][0]:+.2f}, {tests[f'{en}_{ex}']['ci95'][1]:+.2f}]" for ex in ("D", "S10", "H")]
        n = sum(per[a][f"{en}_H_n"][0] for a in per)
        s = sum(per[a][f"{en}_H_n"][1] for a in per)
        print(f"| {en} | " + " | ".join(cells) + f" | {n} ({s}) |")
    print(f"| always long, every day | | | {tests['LONG_every_day']['diff']:+.3f} [{tests['LONG_every_day']['ci95'][0]:+.2f}, {tests['LONG_every_day']['ci95'][1]:+.2f}] | |")
    print()
    for k, v in tests.items():
        if "minus" in k:
            print(k, json.dumps({kk: vv for kk, vv in v.items() if kk != "by_asset"}), v["by_asset"])
    print("\nPer asset, exit H (hold 21 bars): net % per day for E50 / E25 / E10 / APP / always long; trades E25 (shorts)")
    for a, r in per.items():
        ix = np.arange(len(r["y"]))
        print(f"  {a}: " + " / ".join(f"{nm(r[k], ix):+.3f}" for k in ("E50_H", "E25_H", "E10_H", "APP_H", "LONG")) + f" | E25 trades {r['E25_H_n']}, E10 {r['E10_H_n']}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "percentile_entry_results.json").write_text(json.dumps({"tests": tests, "trades": {a: {k: per[a][k] for k in per[a] if k.endswith("_n")} for a in per}}, indent=1))


if __name__ == "__main__":
    main()
