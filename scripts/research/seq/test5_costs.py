# Research script (2026-10-04): Test 5 of the sequential study - cost stress, perpetual funding and next-open fills.
import json

import numpy as np
import pandas as pd

import common
from common import ASSETS, WORK, frame, metrics, pooled
from common import hysteresis

WINDOWS = {"2000-2015": ("2000-01-01", "2015-12-31"), "2016-2026": ("2016-01-01", "2026-12-31")}
KEYS = ["BH", "TREND", "HY"]


def opens(aid):
    from core.timesfm_backtest import MATLAB_DATA_DIR, parse_dates
    from pathlib import Path
    path = Path(MATLAB_DATA_DIR) / f"{aid}_1d.csv"
    if aid == "BTC" and (Path(MATLAB_DATA_DIR) / "BTCUSDT_1d.csv").exists():
        path = Path(MATLAB_DATA_DIR) / "BTCUSDT_1d.csv"
    df = pd.read_csv(path)
    s = pd.Series(df["Open"].astype(float).values, index=parse_dates(df.iloc[:, 0]))
    return s[~s.index.isna()][~s.index[~s.index.isna()].duplicated(keep="last")].sort_index()


def sim(w, d, side_cost, funding_per_day=0.0, next_open=False):
    w = w.fillna(0.0)
    turn = w.diff().abs().fillna(w.abs())
    close = d["close"]
    if next_open:
        o = d["open"]
        # old weight earns close_t -> open_{t+1}; new weight earns open_{t+1} -> close_{t+1}
        gap = o.shift(-1) / close - 1
        intra = close.shift(-1) / o.shift(-1) - 1
        gross = w.shift(1).fillna(0.0) * gap.fillna(0.0) + w * intra.fillna(0.0)
    else:
        gross = w * d["ret_next"].fillna(0.0)
    days = pd.Series(d.index, index=d.index).diff().dt.days.shift(-1).fillna(1.0)   # calendar days the position is held
    r = gross - side_cost * turn - funding_per_day * w * days
    return r.iloc[:-1]


SCEN = {
    "i base": dict(side_cost=0.0008),
    "ii stress 0.5%": dict(side_cost=0.0025),
    "iii app funding": dict(side_cost=0.0008, funding_per_day=0.0003),
    "iv next open": dict(side_cost=0.0008, next_open=True),
}

frames = {}
for a in ASSETS:
    f = frame(a)
    f["open"] = opens(a).reindex(f.index)
    frames[a] = f

out, allok = {}, []
for wname, (a0, a1) in WINDOWS.items():
    print("=" * 100, f"\n{wname}")
    out[wname] = {}
    for sname, kw in SCEN.items():
        rets = {k: {} for k in KEYS}
        for a, f in frames.items():
            f = f.loc[a0:a1].dropna(subset=["trend_ok", "ret_next"])
            if len(f) < 750:
                continue
            pol = {"BH": pd.Series(1.0, index=f.index), "TREND": f["trend_ok"], "HY": hysteresis(f["close"], f["sma200"])}
            for k in KEYS:
                rets[k][a] = sim(pol[k], f, **kw)
        pool = {k: metrics(pooled(rets[k])) for k in KEYS}
        ok = pool["TREND"]["sharpe"] > pool["BH"]["sharpe"] and pool["TREND"]["mdd"] < pool["BH"]["mdd"]
        allok.append(ok)
        out[wname][sname] = pool
        print(f"{sname:16s} " + " | ".join(f"{k} Sh {pool[k]['sharpe']:+.2f} C {pool[k]['cagr']:+6.1f} DD {pool[k]['mdd']:5.1f}" for k in KEYS)
              + f"  => TREND beats BH: {ok}  HY-TREND dSh {pool['HY']['sharpe']-pool['TREND']['sharpe']:+.2f}")
print("VERDICT (TREND beats BH on Sharpe and drawdown in all 8 cells):", "PASS" if all(allok) else "FAIL")
out["verdict"] = bool(all(allok))
json.dump(out, open(WORK / "test5.json", "w"), indent=1)
