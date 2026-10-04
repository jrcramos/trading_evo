# Research script (2026-10-04): Test 6 of the sequential study - inverse-volatility (risk-budgeted) weights across the assets.
import json

import numpy as np
import pandas as pd

from common import ASSETS, SIDE_COST, WORK, frame, metrics

WINDOWS = {"2000-2015": ("2000-01-01", "2015-12-31"), "2016-2026": ("2016-01-01", "2026-12-31")}

frames = {a: frame(a) for a in ASSETS}
ret = pd.DataFrame({a: f["ret_next"] for a, f in frames.items()})
trend = pd.DataFrame({a: f["trend_ok"] for a, f in frames.items()})
vol = pd.DataFrame({a: f["close"].pct_change().rolling(63).std() for a, f in frames.items()})
ppy = {a: len(f) / ((f.index[-1] - f.index[0]).days / 365.25) for a, f in frames.items()}
vol = vol * pd.Series({a: np.sqrt(ppy[a]) for a in ASSETS})


def portfolio(w, r):
    w = w.fillna(0.0)
    turn = w.diff().abs().sum(axis=1)
    gross = (w * r.fillna(0.0)).sum(axis=1)
    return (gross - SIDE_COST * turn).iloc[:-1]


out, oks = {}, []
for wname, (a0, a1) in WINDOWS.items():
    r, t, v = ret.loc[a0:a1], trend.loc[a0:a1], vol.loc[a0:a1]
    avail = t.notna() & v.notna() & r.notna()
    n = avail.sum(axis=1).replace(0, np.nan)
    ew = t.where(avail, 0.0).div(n, axis=0)
    inv = (1 / v).where(avail, 0.0)
    rb = (t.where(avail, 0.0) * inv).div(inv.sum(axis=1).replace(0, np.nan), axis=0)
    bh = avail.astype(float).div(n, axis=0)
    res = {"BH": metrics(portfolio(bh, r).dropna()), "EW-TREND": metrics(portfolio(ew, r).dropna()),
           "RB-TREND": metrics(portfolio(rb, r).dropna())}
    print("=" * 100, f"\n{wname}  (avg assets available {n.mean():.1f})")
    for k, m in res.items():
        print(f"{k:9s} Sh {m['sharpe']:+.2f}  CAGR {m['cagr']:+6.1f}  MDD {m['mdd']:5.1f}")
    e, c = res["EW-TREND"], res["RB-TREND"]
    ok = c["sharpe"] >= e["sharpe"] + 0.05 and c["mdd"] <= e["mdd"] and c["cagr"] >= e["cagr"] - 1
    oks.append(ok)
    print(f"RB vs EW: dSharpe {c['sharpe']-e['sharpe']:+.2f} dMDD {c['mdd']-e['mdd']:+.1f} dCAGR {c['cagr']-e['cagr']:+.1f} -> {'ok' if ok else 'no'}")
    out[wname] = res
print("VERDICT:", "PASS" if all(oks) else "FAIL")
out["verdict"] = bool(all(oks))
json.dump(out, open(WORK / "test6.json", "w"), indent=1)
