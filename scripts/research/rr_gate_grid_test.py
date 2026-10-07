"""
R:R gate grid with a +5% take-profit cap, global and per asset (2026-10-07).

User: "test the R:R gate at 0.1 0.2 0.25 0.35 0.5 0.6 0.75 0.8 and 1, maybe per asset; stable assets like SP500 maybe even 0.05",
after "5% profit is already nice for auto close".

Fixed before results:
  Trades    the app's walk-forward calls with the all-7 agreement gate, LONG and SHORT as called (stride window).
  Levels    stop = averaged fan P5 (LONG) / P95 (SHORT), >= 1% from entry; take-profit = min(fan P95 / P5 distance, +5%).
  Gate      R:R = take-profit distance / stop distance (on the CAPPED take-profit) >= m,
            m in {0, 0.05, 0.1, 0.2, 0.25, 0.35, 0.5, 0.6, 0.75, 0.8, 1.0}.
            Reference "B": the gate judged on the uncapped fan take-profit (fan R:R >= 1.0), same +5% cap on the exit.
  Leverage  4x auto-reduced to the highest safe whole leverage (mmr 0.5%); 50% of equity as margin; compounding.
  Fills     daily highs/lows, first touch, else close of bar 21; gap -> open; both on a bar -> stop first; one position per asset.
  Costs     Hyperliquid 0.045% + 0.01% slippage per side; long funding 0.03%/day crypto, 0.02 others, 0.01 JPY.
  Honesty   each asset's history is split at its middle call date. Per-asset m is chosen on the first half (highest log growth;
            ties -> the higher m) and scored only on the second half. Same for one global m (pooled first-half log growth).
            Per-asset beats global if its pooled second-half log growth is higher. Full-history per-asset bests are printed
            for information only (in-sample).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "multiscale"))
sys.path.insert(0, str(HERE.parents[1]))
import stride_test as st  # noqa: E402

DATA = HERE.parents[1] / "matlab_engine" / "data"
OUT = HERE / "_work" / "rr_gate_grid"
OUT.mkdir(parents=True, exist_ok=True)
ASSETS = ["BTC", "ETH", "SP500", "GOLD", "JPY_USD", "NVDA", "GOOGL", "BRK_B", "WTOIL"]
SLOW = ["wk", "s2", "s3", "s4", "s5", "s6"]
H, LEV, MMR, MARGIN, CAP = 21, 4, 0.005, 0.5, 5.0
SIDE = 0.045 + 0.01
FUND = {"BTC": 0.03, "ETH": 0.03, "JPY_USD": 0.01}
GRID = [0.0, 0.05, 0.1, 0.2, 0.25, 0.35, 0.5, 0.6, 0.75, 0.8, 1.0]


def max_safe(sl_frac, d):
    for L in range(LEV, 0, -1):
        liq = (1 - 1 / L) / (1 - MMR) - 1 if d > 0 else (1 + 1 / L) / (1 + MMR) - 1
        if (d > 0 and sl_frac > liq) or (d < 0 and sl_frac < liq) or L == 1:
            return L
    return 1


def walk(o, h, l, c, j, d, tp, sl):
    e = c[j]
    tp_px, sl_px = e * (1 + tp / 100), e * (1 + sl / 100)
    last = min(j + H, len(c) - 1)
    for k in range(j + 1, last + 1):
        if d > 0:
            if l[k] <= sl_px:
                return k, (min(o[k], sl_px) / e - 1) * 100
            if h[k] >= tp_px:
                return k, (max(o[k], tp_px) / e - 1) * 100
        else:
            if h[k] >= sl_px:
                return k, -(max(o[k], sl_px) / e - 1) * 100
            if l[k] <= tp_px:
                return k, -(min(o[k], tp_px) / e - 1) * 100
    return last, d * (c[last] / e - 1) * 100


def chain(elig, jj, act, tp_cap, sl, L, o, h, l, c, fund):
    """Sequential trades over the eligible calls; returns log growth, trades, wins."""
    busy, lg, n, w = -1, 0.0, 0, 0
    for i in np.where(elig)[0]:
        j, d = int(jj[i]), int(act[i])
        if j < busy or j + 1 >= len(c):
            continue
        x, move = walk(o, h, l, c, j, d, tp_cap[i], sl[i])
        net = move - 2 * SIDE - (fund * (x - j) if d > 0 else 0.0)
        lg += np.log(max(1 + MARGIN * L[i] * net / 100, 1e-9))
        n, w, busy = n + 1, w + (net > 0), x
    return lg, n, w


rows = []
for asset in ASSETS:
    m = st.load(asset)
    px = pd.read_csv(DATA / f"{asset}_1d.csv")
    px["d"] = px["Date"].astype(str).str[:10]
    px = px.dropna(subset=["Open", "High", "Low", "Close"]).drop_duplicates("d", keep="last").reset_index(drop=True)
    o, h, l, c = (px[k].to_numpy(float) for k in ["Open", "High", "Low", "Close"])
    jj = pd.Series(np.arange(len(px)), index=px["d"].values).reindex(m["anchor_date"].values).to_numpy()
    act = m["active_dir"].to_numpy(int)
    gate = np.all(st.voices(m)[1:] == act, axis=0) & (act != 0) & np.isfinite(jj)
    p5 = np.mean([m[f"{k}_p5_pct"].to_numpy(float) for k in SLOW], axis=0)
    p95 = np.mean([m[f"{k}_p95_pct"].to_numpy(float) for k in SLOW], axis=0)
    tp = np.where(act > 0, np.maximum(p95, 1.0), np.minimum(p5, -1.0))
    sl = np.where(act > 0, np.minimum(p5, -1.0), np.maximum(p95, 1.0))
    tp_cap = np.sign(tp) * np.minimum(np.abs(tp), CAP)
    rr_fan = np.abs(tp) / np.abs(sl)
    rr_cap = np.abs(tp_cap) / np.abs(sl)
    L = np.array([max_safe(sl[i] / 100, act[i]) if act[i] != 0 else LEV for i in range(len(m))])
    fund = FUND.get(asset, 0.02)
    dates = m["anchor_date"].to_numpy()
    mid = np.sort(dates[gate])[gate.sum() // 2] if gate.any() else dates[len(dates) // 2]
    halves = {"h1": dates < mid, "h2": dates >= mid, "full": np.ones(len(m), bool)}
    for hname, hm in halves.items():
        for g in GRID:
            lg, n, w = chain(gate & hm & (rr_cap >= g - 1e-12), jj, act, tp_cap, sl, L, o, h, l, c, fund)
            rows.append(dict(asset=asset, half=hname, gate=g, log_growth=lg, trades=n, wins=w))
        lg, n, w = chain(gate & hm & (rr_fan >= 1.0), jj, act, tp_cap, sl, L, o, h, l, c, fund)
        rows.append(dict(asset=asset, half=hname, gate="B", log_growth=lg, trades=n, wins=w))
    j0, j1 = int(np.nanmin(jj)), int(np.nanmax(jj))
    rows.append(dict(asset=asset, half="hold", gate="hold", log_growth=np.log(c[min(j1 + H, len(c) - 1)] / c[j0]), trades=0, wins=0))
    print(asset, "done; split at", mid, flush=True)

df = pd.DataFrame(rows)
df.to_csv(OUT / "grid.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 40)

full = df[df.half == "full"].copy()
full["final_from_100"] = (100 * np.exp(full.log_growth)).round(1)
print("\nFull history, $100 -> (in-sample view; 50% margin, auto leverage, +5% cap):")
tab = full.pivot_table(index="asset", columns="gate", values="final_from_100", aggfunc="first")
tab["hold"] = (100 * np.exp(df[df.half == "hold"].set_index("asset").log_growth)).round(1)
print(tab.to_string())
print("\nTrades (full history):")
print(full.pivot_table(index="asset", columns="gate", values="trades", aggfunc="first").to_string())

pooled = df[df.half.isin(["h1", "h2", "full"])].groupby(["half", "gate"]).log_growth.sum().unstack("half")
print("\nPooled log growth (sum over the nine assets):")
print(pooled.round(3).to_string())

num = lambda g: isinstance(g, float)
h1 = df[(df.half == "h1") & df.gate.map(num)]
h2 = df[(df.half == "h2") & df.gate.map(num)]
g_glob = h1.groupby("gate").log_growth.sum()
g_star = max(g_glob.index, key=lambda g: (round(g_glob[g], 9), g))
glob_h2 = h2[h2.gate == g_star].log_growth.sum()
per, per_h2 = {}, 0.0
for a in ASSETS:
    s1 = h1[h1.asset == a].set_index("gate").log_growth
    best = max(s1.index, key=lambda g: (round(s1[g], 9), g))
    per[a] = best
    per_h2 += h2[(h2.asset == a) & (h2.gate == best)].log_growth.iloc[0]
b_h2 = df[(df.half == "h2") & (df.gate == "B")].log_growth.sum()
print(f"\nChosen on the first half -> scored on the second half (pooled log growth):")
print(f"  one global gate m = {g_star}: {glob_h2:.3f}")
print(f"  per-asset gates {per}: {per_h2:.3f}")
print(f"  reference B (fan R:R >= 1, +5% cap): {b_h2:.3f}")
print(f"  verdict: {'per-asset' if per_h2 > glob_h2 else 'one global gate'} wins on the unseen half")
