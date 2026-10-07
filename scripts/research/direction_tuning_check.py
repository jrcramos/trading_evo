"""
Per-asset direction tuning, checked the way Scenario 2 uses it (2026-10-07).

Each January (target year Y with >= 2 earlier years), core.gate_tuner picks LONG+SHORT / LONG only / SHORT only per asset from the
years before Y (best summed yearly log growth, >= MIN_TRADES trades, else LONG+SHORT) and trades year Y with the global gates
(confidence check on, fan min R:R and take-profit cap from the settings, all-7 agreement). Compared on the same target years with:
  defaults    LONG and SHORT as the KNN calls them (no tuning)
  long only   every asset takes only the KNN's LONG calls
  hold        buy and hold the asset at 1x
Reports pooled log growth, $100 per asset, trades and win rate.

    python scripts/research/direction_tuning_check.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from core import gate_tuner as gt  # noqa: E402

base = gt.base_params()
rows = []
for asset in gt.ASSETS:
    p = gt.prepare(asset, caps=[base["tp_cap_pct"]])
    years = pd.to_datetime(p["dates"]).year.to_numpy()
    ys = sorted(set(years))
    res = {dr: [gt.evaluate(p, dict(base, directions=dr), years == y) for y in ys] for dr in gt.DIRECTIONS}
    c, j = p["close"], p["j"]
    for yi in range(2, len(ys)):
        past = {dr: (sum(r["log_growth"] for r in res[dr][:yi]), sum(r["trades"] for r in res[dr][:yi])) for dr in gt.DIRECTIONS}
        ok = [dr for dr in gt.DIRECTIONS if past[dr][1] >= gt.MIN_TRADES]
        pick = max(ok, key=lambda dr: past[dr][0]) if ok else "both"
        in_y = np.flatnonzero(years == ys[yi])
        end = j[in_y[-1] + 1] if in_y[-1] + 1 < len(j) else min(j[in_y[-1]] + gt.H, len(c) - 1)
        hold = float(np.log(c[end] / c[j[in_y[0]]]))
        for name, r in (("tuned", res[pick][yi]), ("defaults", res["both"][yi]), ("long only", res["long"][yi])):
            rows.append(dict(asset=asset, year=ys[yi], rule=name, growth=r["log_growth"], trades=r["trades"], wins=r["wins"],
                             pick=pick if name == "tuned" else ""))
        rows.append(dict(asset=asset, year=ys[yi], rule="hold", growth=hold, trades=0, wins=0, pick=""))
    print(asset, "done", flush=True)

df = pd.DataFrame(rows)
pd.set_option("display.width", 250)
g = df.groupby("rule")[["growth", "trades", "wins"]].sum()
g["win_rate_pct"] = (100 * g.wins / g.trades.where(g.trades > 0)).round(1)
print("\nPooled over the nine assets, unseen years only:")
print(g[["growth", "trades", "win_rate_pct"]].round(3).to_string())
print("\n$100 -> per asset (unseen years):")
print((100 * np.exp(df.pivot_table(index="asset", columns="rule", values="growth", aggfunc="sum"))).round(0).to_string())
print("\nWin rate % per asset (unseen years):")
w = df[df.rule != "hold"].groupby(["asset", "rule"])[["wins", "trades"]].sum()
print((100 * w.wins / w.trades.where(w.trades > 0)).unstack("rule").round(1).to_string())
print("\nDirection picked each year:")
print(df[df.rule == "tuned"].pivot_table(index="asset", columns="year", values="pick", aggfunc="first").fillna("").to_string())
