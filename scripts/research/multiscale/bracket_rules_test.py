"""
Test 9 of PREREGISTRATION.md: take-profit / stop rules built on the averaged fan of the 7 KNNs, replayed on the app's active
calls (with and without the all-7 agreement gate) over the real daily closes. Writes _work/multiscale/bracket_results.json.

    python scripts/research/multiscale/bracket_rules_test.py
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
from knn_weights_test import closes_by_anchor  # noqa: E402

OUT = HERE.parent / "_work" / "multiscale"
SLOW = ["wk"] + [f"s{k}" for k in (2, 3, 4, 5, 6)]
FLOOR = 1.0                      # the app keeps take-profit and stop at least 1% from the entry
RULES = {"A": ("p50", "p5", 1.2, False), "B": ("p75", "p25", 1.0, False), "C": ("p75", "p25", None, True),
         "D": ("p95", "p5", 1.0, False), "E": ("p75", "p5", None, False)}
MIRROR = {"p50": "p50", "p75": "p25", "p95": "p5", "p25": "p75", "p5": "p95"}


def walk(direction, tp, sl, path):
    """Net-of-nothing % move of one trade: first close beyond take-profit or stop, else bar 21."""
    for r in path[1:]:
        if (direction > 0 and r >= tp) or (direction < 0 and r <= tp):
            return tp
        if (direction > 0 and r <= sl) or (direction < 0 and r >= sl):
            return sl
    return path[-1]


def run_asset(asset: str) -> dict:
    m = st.load(asset)
    daily_mean = np.expm1(m["pred_cum_return"].to_numpy(float)) * 100
    q = {"p50": np.mean([daily_mean] + [m[f"{k}_median_pct"].to_numpy(float) for k in SLOW], axis=0)}
    for lv in ("p5", "p25", "p75", "p95"):
        q[lv] = np.mean([m[f"{k}_{lv}_pct"].to_numpy(float) for k in SLOW], axis=0)
    paths = closes_by_anchor(asset, m["anchor_date"])
    path_pct = (paths / paths[:, :1] - 1) * 100
    ok_path = np.isfinite(path_pct).all(axis=1)
    act = m["active_dir"].to_numpy(float)
    gate = np.all(st.voices(m)[1:] == act, axis=0) & (act != 0)
    cl, cs = m["cost_long"].to_numpy(float), m["cost_short"].to_numpy(float)
    res = {"rows": int(ok_path.sum()), "active": int(((act != 0) & ok_path).sum()), "gated": int((gate & ok_path).sum())}
    for gated in (True, False):
        use = (gate if gated else (act != 0)) & ok_path
        tag = "gate" if gated else "nogate"
        for name, (tp_lv, sl_lv, min_rr, need_side) in RULES.items():
            net = np.where(ok_path, 0.0, np.nan)
            trade = np.zeros(len(m), bool)
            for i in np.where(use)[0]:
                d = act[i]
                if d > 0:
                    tp, sl = max(q[tp_lv][i], FLOOR), min(q[sl_lv][i], -FLOOR)
                else:
                    tp, sl = min(q[MIRROR[tp_lv]][i], -FLOOR), max(q[MIRROR[sl_lv]][i], FLOOR)
                rr = abs(tp) / abs(sl)
                if min_rr is not None and rr < min_rr:
                    continue
                if need_side and np.sign(q["p50"][i]) != d:
                    continue
                trade[i] = True
                net[i] = d * walk(d, tp, sl, path_pct[i]) - (cl[i] if d > 0 else cs[i])
            res[f"{tag}_{name}_net"] = net
            res[f"{tag}_{name}_trade"] = trade
        hold = np.where(ok_path, 0.0, np.nan)
        hold[use] = act[use] * path_pct[use, -1] - np.where(act[use] > 0, cl[use], cs[use])
        res[f"{tag}_F_net"] = hold
        res[f"{tag}_F_trade"] = use.copy()
        lng = np.where(ok_path, 0.0, np.nan)
        lng[use] = path_pct[use, -1] - cl[use]
        res[f"{tag}_LONG_net"] = lng
        res[f"{tag}_LONG_trade"] = use.copy()
    res["y"] = m["actual_pct"].to_numpy(float)
    return res


def nm(a, ix):
    v = a[ix]
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else np.nan


def main() -> None:
    per = {a: run_asset(a) for a in bt.ASSETS}
    names = list(RULES) + ["F", "LONG"]
    tests, table = {}, {}
    for tag in ("gate", "nogate"):
        for n in names:
            tests[f"{tag}_{n}"] = st.boot(per, lambda r, ix, k=f"{tag}_{n}_net": nm(r[k], ix))
        best = max("BCDE", key=lambda n: tests[f"{tag}_{n}"]["diff"])
        t = tests[f"{tag}_{best}"]
        tests[f"{tag}_recommended"] = best if (t["diff"] > 0 and t["ci95"][0] > 0 and min(t["halves"]) > 0) else None
        tests[f"{tag}_best_vs_hold"] = st.boot(per, lambda r, ix, b=best: nm(r[f"{tag}_{b}_net"], ix) - nm(r[f"{tag}_F_net"], ix))
        tests[f"{tag}_best_vs_long"] = st.boot(per, lambda r, ix, b=best: nm(r[f"{tag}_{b}_net"], ix) - nm(r[f"{tag}_LONG_net"], ix))
        tests[f"{tag}_best"] = best

    for tag, label in (("gate", "with the all-7 gate (today's setting)"), ("nogate", "without the gate (all active calls)")):
        print(f"\n{label}: net % per active-call day (no trade = 0) | trades | win rate % | net % per trade")
        print("| Asset | calls | " + " | ".join(f"{n}" for n in names) + " |")
        print("|---|---|" + "---|" * len(names))
        for a, r in per.items():
            ix = np.arange(len(r["y"]))
            cells = []
            for n in names:
                net, tr = r[f"{tag}_{n}_net"], r[f"{tag}_{n}_trade"]
                k = int(tr.sum())
                w = float((net[tr] > 0).mean()) * 100 if k else float("nan")
                pt = float(net[tr].mean()) if k else float("nan")
                cells.append(f"{nm(net, ix):+.3f} ({k}, {w:.0f}%, {pt:+.2f})")
                table.setdefault(a, {})[f"{tag}_{n}"] = {"net_per_day": round(nm(net, ix), 4), "trades": k,
                                                         "win_pct": None if k == 0 else round(w, 1), "net_per_trade": None if k == 0 else round(pt, 3)}
            calls = r["gated"] if tag == "gate" else r["active"]
            print(f"| {a} | {calls} | " + " | ".join(cells) + " |")
        for n in names:
            t = tests[f"{tag}_{n}"]
            print(f"  {tag} {n}: asset-average net % per day {t['diff']:+.3f} (95% {t['ci95'][0]:+.3f} to {t['ci95'][1]:+.3f}), halves {t['halves']}, assets > 0: {t['assets_better']}")
        print(f"  best of B-E: {tests[tag + '_best']} -> recommended: {tests[tag + '_recommended']}; vs hold-21 {tests[tag + '_best_vs_hold']['diff']:+.3f} "
              f"({tests[tag + '_best_vs_hold']['ci95']}), vs always long same days {tests[tag + '_best_vs_long']['diff']:+.3f} ({tests[tag + '_best_vs_long']['ci95']})")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "bracket_results.json").write_text(json.dumps({"per_asset": table, "tests": tests}, indent=1, default=str))


if __name__ == "__main__":
    main()
