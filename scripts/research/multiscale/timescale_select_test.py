"""
Test 4 of PREREGISTRATION.md.
  A. Per asset, rely on the KNN timescale (daily vote / weekly mean / monthly mean) whose PAST accuracy is best, chosen each
     day from outcomes already known (walk-forward), and compare with the daily vote alone.
  B. Are the weekly / monthly P5 / P25 / P75 / P95 bands calibrated, and as good as a plain volatility band?
Writes _work/multiscale/select_results.json and prints the tables.

    python scripts/research/multiscale/timescale_select_test.py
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
from core.multiscale import load_oos  # noqa: E402

OUT = HERE.parent / "_work" / "multiscale"
BURN_IN = 252
REPS = 2000
RNG = np.random.default_rng(20261009)
CANDS = ("daily", "weekly", "monthly")
Z = {5: -1.6448536, 25: -0.6744898, 50: 0.0, 75: 0.6744898, 95: 1.6448536}


def hit(direction: np.ndarray, actual: np.ndarray) -> np.ndarray:
    h = ((direction > 0) == (actual > 0)).astype(float)
    return np.where((direction != 0) & np.isfinite(direction) & (actual != 0), h, np.nan)


def past_accuracy(h: np.ndarray, n_resolved: np.ndarray) -> tuple:
    """Accuracy over the first n_resolved[t] rows (those whose outcome is known on day t), and how many were scored."""
    ok = np.isfinite(h)
    cs_hit = np.r_[0.0, np.cumsum(np.where(ok, h, 0.0))]
    cs_n = np.r_[0.0, np.cumsum(ok.astype(float))]
    n = cs_n[n_resolved]
    return np.where(n > 0, cs_hit[n_resolved] / np.maximum(n, 1), np.nan), n


def select(m: pd.DataFrame) -> dict:
    actual = m["actual_pct"].to_numpy(float)
    dirs = {"daily": m["raw_dir"].to_numpy(float), "weekly": np.sign(m["wk_mean_pct"].to_numpy(float)),
            "monthly": np.sign(m["mo_mean_pct"].to_numpy(float)), "always_long": np.ones(len(m))}
    # rows whose 21-bar outcome is known on day t: exit date on or before t's anchor date
    n_resolved = np.searchsorted(m["exit_date"].to_numpy(str), m["anchor_date"].to_numpy(str), side="right")
    acc = {k: past_accuracy(hit(v, actual), n_resolved)[0] for k, v in dirs.items()}
    scored = past_accuracy(hit(dirs["daily"], actual), n_resolved)[1] >= BURN_IN

    A = np.vstack([np.nan_to_num(acc[k], nan=-1.0) for k in CANDS])
    pick = A.argmax(axis=0)                                      # ties -> first = daily
    s1 = np.choose(pick, [dirs[k] for k in CANDS])
    W = np.vstack([np.maximum(np.nan_to_num(acc[k], nan=0.5) - 0.5, 0.0) for k in CANDS])
    vote = (W * np.vstack([dirs[k] for k in CANDS])).sum(axis=0)
    s2 = np.where(W.sum(axis=0) > 0, np.sign(vote), dirs["daily"])
    s2 = np.where(s2 == 0, dirs["daily"], s2)
    A3 = np.vstack([np.nan_to_num(acc[k], nan=-1.0) for k in CANDS + ("always_long",)])
    pick3 = A3.argmax(axis=0)
    s3 = np.choose(pick3, [dirs[k] for k in CANDS + ("always_long",)])

    strat = {"daily_vote": dirs["daily"], "S1_best_past": s1, "S2_weighted": s2, "S3_best_incl_long": s3,
             "weekly": dirs["weekly"], "monthly": dirs["monthly"], "always_long": dirs["always_long"]}
    mm = m[scored].reset_index(drop=True)
    out = {"rows": int(scored.sum()), "from": str(mm["anchor_date"].iloc[0]) if len(mm) else None,
           "hit": {k: hit(v[scored], actual[scored]) for k, v in strat.items()},
           "net": {k: bt.net(mm, v[scored]) for k, v in strat.items()},
           "picked_pct": {k: round(float((pick[scored] == i).mean()) * 100, 1) for i, k in enumerate(CANDS)},
           "picked3_long_pct": round(float((pick3[scored] == 3).mean()) * 100, 1),
           "last_pick": CANDS[int(pick[-1])]}
    return out


def block_index(n: int) -> np.ndarray:
    n_blocks = int(np.ceil(n / bt.BLOCK))
    starts = RNG.integers(0, max(n - bt.BLOCK, 0) + 1, size=n_blocks)
    return (starts[:, None] + np.arange(bt.BLOCK)[None, :]).ravel()[:n] % n


def paired(per: dict, field: str, a: str, b: str) -> dict:
    def d(x, ix=None):
        va, vb = per[x][field][a], per[x][field][b]
        if ix is not None:
            va, vb = va[ix], vb[ix]
        ok = np.isfinite(va) & np.isfinite(vb)
        return float(va[ok].mean() - vb[ok].mean())

    names = [x for x in per if per[x]["rows"] > 2 * bt.BLOCK]
    scale = 100 if field == "hit" else 1
    by = {x: d(x) * scale for x in names}
    halves = [float(np.mean([d(x, np.arange(0, per[x]["rows"] // 2) if p == 0 else np.arange(per[x]["rows"] // 2, per[x]["rows"]))
                             for x in names])) * scale for p in (0, 1)]
    boots = [np.mean([d(x, block_index(per[x]["rows"])) for x in names]) * scale for _ in range(REPS)]
    return {"diff": round(float(np.mean(list(by.values()))), 2), "ci95": [round(float(np.percentile(boots, q)), 2) for q in (2.5, 97.5)],
            "halves": [round(h, 2) for h in halves], "assets_better": f"{sum(v > 0 for v in by.values())}/{len(names)}",
            "by_asset": {x: round(v, 2) for x, v in by.items()}}


def pinball(pred: np.ndarray, y: np.ndarray, q: float) -> np.ndarray:
    e = y - pred
    return np.maximum(q * e, (q - 1) * e)


def bands(asset: str) -> dict:
    df = load_oos(asset)
    f = bt.DATA / ("BTCUSDT_1d.csv" if asset == "BTC" else f"{asset}_1d.csv")
    px = pd.read_csv(f, usecols=["Date", "Close"])
    px["d"] = px["Date"].str[:10]
    sig = np.log(px["Close"]).diff().rolling(63).std() * np.sqrt(21)
    sig = pd.Series(sig.to_numpy(), index=px["d"])
    out = {}
    for p, name in (("wk", "weekly"), ("mo", "monthly")):
        d = df.dropna(subset=[f"{p}_p5_pct"]).reset_index(drop=True)
        s = sig.reindex(d["anchor_date"]).to_numpy()
        ok = np.isfinite(s)
        d, s = d[ok].reset_index(drop=True), s[ok]
        y = d["actual_pct"].to_numpy(float)
        knn = {5: d[f"{p}_p5_pct"], 25: d[f"{p}_p25_pct"], 50: d[f"{p}_median_pct"], 75: d[f"{p}_p75_pct"], 95: d[f"{p}_p95_pct"]}
        vol = {q: np.expm1(Z[q] * s) * 100 for q in Z}
        in90 = ((y >= knn[5]) & (y <= knn[95])).to_numpy(float)
        in50 = ((y >= knn[25]) & (y <= knn[75])).to_numpy(float)
        v90 = ((y >= vol[5]) & (y <= vol[95])).astype(float)
        pb_k = np.mean([pinball(knn[q].to_numpy(float), y, q / 100) for q in Z], axis=0)
        pb_v = np.mean([pinball(vol[q], y, q / 100) for q in Z], axis=0)
        n = len(y)
        h = n // 2
        out[name] = {"rows": n, "cov90": in90, "cov50": in50, "vol_cov90": v90, "pb_knn": pb_k, "pb_vol": pb_v,
                     "summary": {"rows": n, "cov90_pct": round(in90.mean() * 100, 1), "cov50_pct": round(in50.mean() * 100, 1),
                                 "cov90_halves": [round(in90[:h].mean() * 100, 1), round(in90[h:].mean() * 100, 1)],
                                 "cov50_halves": [round(in50[:h].mean() * 100, 1), round(in50[h:].mean() * 100, 1)],
                                 "below_p5_pct": round(float((y < knn[5]).mean()) * 100, 1), "above_p95_pct": round(float((y > knn[95]).mean()) * 100, 1),
                                 "vol_cov90_pct": round(v90.mean() * 100, 1), "pinball_knn": round(float(pb_k.mean()), 3),
                                 "pinball_vol": round(float(pb_v.mean()), 3),
                                 "pinball_vs_vol_pct": round(float(pb_k.mean() / pb_v.mean() - 1) * 100, 1)}}
    return out


def main() -> None:
    per = {a: select(bt.load_rows(a)) for a in bt.ASSETS}
    tests = {}
    for s in ("S1_best_past", "S2_weighted", "S3_best_incl_long", "always_long"):
        acc = paired(per, "hit", s, "daily_vote")
        net = paired(per, "net", s, "daily_vote")
        tests[s] = {"accuracy_vs_daily_vote": acc, "net_per_trade_vs_daily_vote": net}
        if s in ("S1_best_past", "S2_weighted"):
            n_better = int(acc["assets_better"].split("/")[0])
            tests[s]["PASS"] = bool(acc["diff"] > 0 and acc["ci95"][0] > 0 and min(acc["halves"]) > 0 and n_better >= 6 and net["diff"] > 0)

    print("A. Direction accuracy % on the scored days (after 252 resolved rows) and net % per 21-bar long/short trade")
    print("| Asset | rows from | daily vote | S1 best past | S2 weighted | S3 incl. long | always long | S1 picked daily / weekly / monthly % | pick today |")
    print("|---|---|---|---|---|---|---|---|---|")
    for a, r in per.items():
        f = lambda k: f"{np.nanmean(r['hit'][k]) * 100:.1f} ({np.nanmean(r['net'][k]):+.2f})"
        pk = r["picked_pct"]
        print(f"| {a} | {r['from']} | {f('daily_vote')} | {f('S1_best_past')} | {f('S2_weighted')} | {f('S3_best_incl_long')} | {f('always_long')} | "
              f"{pk['daily']} / {pk['weekly']} / {pk['monthly']} | {r['last_pick']} |")
    for k, v in tests.items():
        print(k, json.dumps({kk: ({k2: v2 for k2, v2 in vv.items() if k2 != 'by_asset'} if isinstance(vv, dict) else vv) for kk, vv in v.items()}))
        print("   accuracy by asset", v["accuracy_vs_daily_vote"]["by_asset"])

    print("\nB. Weekly / monthly bands at day 21 (nominal: 90% band 90, 50% band 50, 5% below, 5% above)")
    print("| Asset | scale | rows | 90% band held | halves | 50% band held | halves | below P5 | above P95 | vol band 90% | pinball vs vol band |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    bres = {a: bands(a) for a in bt.ASSETS}
    band_tests = {}
    for name in ("weekly", "monthly"):
        for a in bt.ASSETS:
            s = bres[a][name]["summary"]
            print(f"| {a} | {name} | {s['rows']} | {s['cov90_pct']} | {s['cov90_halves']} | {s['cov50_pct']} | {s['cov50_halves']} | "
                  f"{s['below_p5_pct']} | {s['above_p95_pct']} | {s['vol_cov90_pct']} | {s['pinball_vs_vol_pct']:+.1f}% |")
        c90 = np.mean([bres[a][name]["summary"]["cov90_pct"] for a in bt.ASSETS])
        c50 = np.mean([bres[a][name]["summary"]["cov50_pct"] for a in bt.ASSETS])
        h90 = [np.mean([bres[a][name]["summary"]["cov90_halves"][i] for a in bt.ASSETS]) for i in (0, 1)]
        h50 = [np.mean([bres[a][name]["summary"]["cov50_halves"][i] for a in bt.ASSETS]) for i in (0, 1)]
        pbd = np.mean([bres[a][name]["summary"]["pinball_vs_vol_pct"] for a in bt.ASSETS])
        ok = all(87 <= x <= 93 for x in [c90] + h90) and all(45 <= x <= 55 for x in [c50] + h50) and pbd <= 0
        band_tests[name] = {"cov90_pct": round(c90, 1), "cov90_halves": [round(x, 1) for x in h90], "cov50_pct": round(c50, 1),
                            "cov50_halves": [round(x, 1) for x in h50], "pinball_vs_vol_pct": round(pbd, 1), "PASS": bool(ok)}
        print(name, json.dumps(band_tests[name]))

    OUT.mkdir(parents=True, exist_ok=True)
    summary = {a: {"rows": r["rows"], "from": r["from"], "picked_pct": r["picked_pct"], "picked3_long_pct": r["picked3_long_pct"],
                   "last_pick": r["last_pick"], **{f"acc_{k}": round(float(np.nanmean(v)) * 100, 1) for k, v in r["hit"].items()},
                   **{f"net_{k}": round(float(np.nanmean(v)), 3) for k, v in r["net"].items()}} for a, r in per.items()}
    (OUT / "select_results.json").write_text(json.dumps({"per_asset": summary, "tests": tests, "bands": band_tests,
                                                          "bands_per_asset": {a: {n: bres[a][n]["summary"] for n in bres[a]} for a in bres}}, indent=1))


if __name__ == "__main__":
    main()
