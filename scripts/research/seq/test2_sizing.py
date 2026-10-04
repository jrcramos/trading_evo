# Research script (2026-10-04): Test 2 of the sequential study - volatility-scaled and soft-ramp sizing vs hard SMA200 on/off.
import json

import numpy as np
import pandas as pd

from common import ASSETS, WORK, frame, metrics, pooled, simulate

WINDOWS = {"2000-2015": ("2000-01-01", "2015-12-31", 750), "2016-2026": ("2016-01-01", "2026-12-31", 750)}
TARGET_VOL = 0.15


def policies(d):
    ppy = len(d) / ((d.index[-1] - d.index[0]).days / 365.25)
    rv = d["close"].pct_change().rolling(20).std() * np.sqrt(ppy)
    volscale = (TARGET_VOL / rv).clip(upper=1.0)
    ramp = ((d["close"] / d["sma200"] - 0.95) / 0.10).clip(0, 1)
    return {
        "BH": pd.Series(1.0, index=d.index),
        "R": d["knn_long"] * d["trend_ok"],
        "TREND": d["trend_ok"],
        "V": d["trend_ok"] * volscale,
        "S": ramp,
        "SV": ramp * volscale,
    }


def line(row, keys):
    return " | ".join(f"{p} Sh {row[p]['sharpe']:+.2f} C {row[p]['cagr']:+6.1f} DD {row[p]['mdd']:5.1f}" for p in keys)


KEYS = ["BH", "R", "TREND", "V", "S", "SV"]
frames = {a: frame(a) for a in ASSETS}
out, ok = {}, {}
for wname, (a0, a1, minbars) in WINDOWS.items():
    print("=" * 110, f"\n{wname}")
    rets = {k: {} for k in KEYS}
    for a, f in frames.items():
        f = f.loc[a0:a1].dropna(subset=["knn_long", "trend_ok", "ret_next"])
        if len(f) < minbars:
            continue
        pol = policies(f)
        row = {}
        for k in KEYS:
            r = simulate(pol[k], f["ret_next"])
            rets[k][a] = r
            row[k] = metrics(r)
        print(f"{a:8s} " + line(row, ["BH", "TREND", "SV"]))
    pool = {k: metrics(pooled(rets[k])) for k in KEYS}
    print("POOLED   " + line(pool, KEYS))
    t, sv = pool["TREND"], pool["SV"]
    ok[wname] = sv["sharpe"] >= t["sharpe"] + 0.05 and sv["mdd"] < t["mdd"] and sv["cagr"] >= t["cagr"] - 2
    print(f"SV vs TREND: dSharpe {sv['sharpe']-t['sharpe']:+.2f}, dMDD {sv['mdd']-t['mdd']:+.1f}, dCAGR {sv['cagr']-t['cagr']:+.1f} -> {'ok' if ok[wname] else 'no'}")
    out[wname] = pool
print("VERDICT:", "PASS" if all(ok.values()) else "FAIL")
out["verdict"] = bool(all(ok.values()))
json.dump(out, open(WORK / "test2.json", "w"), indent=1)
