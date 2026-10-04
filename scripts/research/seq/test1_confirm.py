# Research script (2026-10-04): Test 1 of the sequential study - frozen Long/Flat + SMA200 rule on the UNSEEN 2000-2015 period.
import json

import pandas as pd

from common import ASSETS, WORK, block_boot_mean_diff, frame, metrics, pooled, simulate

WINDOWS = {"UNSEEN 2000-2015": ("2000-01-01", "2015-12-31"), "SEEN 2016-2026": ("2016-01-01", "2026-12-31")}
POL = {
    "BH": lambda d: pd.Series(1.0, index=d.index),
    "TREND": lambda d: d["trend_ok"],
    "KNN": lambda d: d["knn_long"],
    "R": lambda d: d["knn_long"] * d["trend_ok"],
}


def line(row):
    return " | ".join(f"{p} Sh {row[p]['sharpe']:+.2f} CAGR {row[p]['cagr']:+6.1f} MDD {row[p]['mdd']:5.1f}" for p in POL)


out = {}
frames = {a: frame(a) for a in ASSETS}
for wname, (a0, a1) in WINDOWS.items():
    print("=" * 100, f"\n{wname}")
    per, rets = {}, {p: {} for p in POL}
    for a, d in frames.items():
        d = d.loc[a0:a1].dropna(subset=["knn_long", "trend_ok", "ret_next"])
        if len(d) < 750:
            continue
        row = {}
        for p, fn in POL.items():
            r = simulate(fn(d), d["ret_next"])
            rets[p][a] = r
            row[p] = metrics(r)
        per[a] = row
        print(f"{a:8s} yrs {row['BH']['years']:4.1f} | " + line(row))
    pool = {p: metrics(pooled(rets[p])) for p in POL}
    print("POOLED   | " + line(pool))
    m, lo, hi = block_boot_mean_diff(pooled(rets["R"]) - pooled(rets["TREND"]))
    print(f"KNN adds over trend-only? pooled daily mean diff {m*1e4:+.2f} bp (95% {lo*1e4:+.2f}..{hi*1e4:+.2f})")
    n_mdd = sum(per[a]["R"]["mdd"] < per[a]["BH"]["mdd"] for a in per)
    print(f"P1 R drawdown below B&H in {n_mdd}/{len(per)} assets")
    out[wname] = {"per": per, "pool": pool, "knn_over_trend": [m, lo, hi], "p1": [n_mdd, len(per)]}
    if wname.startswith("UNSEEN"):
        P1 = n_mdd / len(per) >= 0.7
        P2 = pool["R"]["sharpe"] >= 0.9 * pool["BH"]["sharpe"] and pool["R"]["mdd"] < pool["BH"]["mdd"]
        P3 = pool["R"]["cagr"] >= pool["BH"]["cagr"] - 3
        print(f"P1 {P1}  P2 {P2}  P3 {P3}  -> {'PASS' if P1 and P2 and P3 else 'FAIL'}")
        out[wname]["verdict"] = bool(P1 and P2 and P3)
d = frames["SP500"].loc["1930-01-01":"2015-12-31"].dropna(subset=["knn_long", "trend_ok", "ret_next"])
x = {p: metrics(simulate(fn(d), d["ret_next"])) for p, fn in POL.items()}
print("=" * 100, "\nEXTRA SP500 1930-2015: " + line(x))
out["sp500_1930_2015"] = x
json.dump(out, open(WORK / "test1.json", "w"), indent=1)
