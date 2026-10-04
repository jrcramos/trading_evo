# Research script (2026-10-04): Test 3 of the sequential study - hysteresis band and multi-length average for the SMA trend filter.
import json

import numpy as np
import pandas as pd

from common import ASSETS, WORK, frame, hysteresis, metrics, pooled, simulate

WINDOWS = {"2000-2015": ("2000-01-01", "2015-12-31"), "2016-2026": ("2016-01-01", "2026-12-31")}
KEYS = ["BH", "TREND", "HY", "ML"]


def policies(d):
    c = d["close"]
    flags = [(c > c.rolling(n, min_periods=n).mean()).astype(float) for n in (100, 150, 200)]
    return {
        "BH": pd.Series(1.0, index=d.index),
        "TREND": d["trend_ok"],
        "HY": hysteresis(c, d["sma200"]),
        "ML": sum(flags) / 3.0,
    }


def turnover(w, d):
    ppy = len(d) / ((d.index[-1] - d.index[0]).days / 365.25)
    return float(w.fillna(0).diff().abs().sum() / len(d) * ppy)


def line(row, keys):
    return " | ".join(f"{p} Sh {row[p]['sharpe']:+.2f} C {row[p]['cagr']:+6.1f} DD {row[p]['mdd']:5.1f}" for p in keys)


frames = {a: frame(a) for a in ASSETS}
out, okc = {}, {"HY": [], "ML": []}
for wname, (a0, a1) in WINDOWS.items():
    print("=" * 110, f"\n{wname}")
    rets = {k: {} for k in KEYS}
    turn = {k: [] for k in KEYS}
    wins = {"HY": 0, "ML": 0}
    n = 0
    for a, f in frames.items():
        f = f.loc[a0:a1].dropna(subset=["trend_ok", "ret_next"])
        if len(f) < 750:
            continue
        n += 1
        pol = policies(f)
        row = {}
        for k in KEYS:
            r = simulate(pol[k], f["ret_next"])
            rets[k][a] = r
            row[k] = metrics(r)
            turn[k].append(turnover(pol[k], f))
        for k in wins:
            wins[k] += row[k]["sharpe"] > row["TREND"]["sharpe"]
        print(f"{a:8s} " + line(row, KEYS))
    pool = {k: metrics(pooled(rets[k])) for k in KEYS}
    tpool = {k: float(np.mean(turn[k])) for k in KEYS}
    print("POOLED   " + line(pool, KEYS))
    print("turnover/yr (mean of assets): " + ", ".join(f"{k} {tpool[k]:.1f}" for k in KEYS))
    t = pool["TREND"]
    for k in ("HY", "ML"):
        c = pool[k]
        ok = (c["sharpe"] >= t["sharpe"] + 0.05 and c["mdd"] <= t["mdd"] and c["cagr"] >= t["cagr"] - 1
              and tpool[k] < tpool["TREND"] and wins[k] / n >= 0.6)
        okc[k].append(ok)
        print(f"{k}: dSharpe {c['sharpe']-t['sharpe']:+.2f} dMDD {c['mdd']-t['mdd']:+.1f} dCAGR {c['cagr']-t['cagr']:+.1f} "
              f"beats TREND Sharpe in {wins[k]}/{n} assets -> {'ok' if ok else 'no'}")
    out[wname] = {"pool": pool, "turnover": tpool, "wins": wins, "n": n}
for k in okc:
    print(f"VERDICT {k}:", "PASS" if all(okc[k]) else "FAIL")
    out["verdict_" + k] = bool(all(okc[k]))
json.dump(out, open(WORK / "test3.json", "w"), indent=1)
