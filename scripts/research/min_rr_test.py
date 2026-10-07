"""
Minimum risk:reward for the fan bracket (2026-10-07), before committing the gate change.
Also (same day, user: "5% profit is already nice for auto close"): --tp-cap 5 closes at min(fan P95, +5%) with the R:R gate judged on the
fan's own take-profit (variant B, same trades as A) or with no R:R gate (variant C).

Pre-registered (fixed before results, run once):
  Trades    the app's walk-forward calls (stride window) with the all-7 agreement gate; LONG and SHORT as called.
  Levels    take-profit = averaged fan P95 (LONG) / P5 (SHORT), stop = fan P5 / P95, each at least 1% from the entry
            (the app's fan_p95_p5 rule; fan = average of the 6 slower KNNs' 21-bar quantiles, the daily band is not in the
            walk-forward files, as in Test 9).
  Gate      R:R = |TP| / |SL| >= m, m in {0.5, 0.75, 0.85, 1.0}.
  Leverage  NEW rule: 4x, auto-reduced to the highest whole leverage whose liquidation (mmr 0.5%) lies beyond the stop
            (min 1x). OLD rule for reference: skip the call when 4x liquidates before the stop.
  Fills     daily highs/lows from the entry close; first touch of TP or stop, else the close of bar 21; gap -> open;
            both on one bar -> stop first. One position per asset at a time.
  Costs     Hyperliquid 0.045% + 0.01% slippage per side; long funding 0.03%/day crypto, 0.02 others, 0.01 JPY.
  Account   $100, 50% of equity as margin at the trade's leverage, compounding; buy-and-hold 1x for scale.
  Decision  a lower minimum is acceptable if, pooled over the nine assets, (a) its net % per trade (unleveraged) has a
            95% bootstrap interval above 0 and (b) its summed log account growth is >= that of m = 1.0 (new leverage rule).
            Among acceptable values the lowest m wins (more trades). Otherwise keep 1.0.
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
OUT = HERE / "_work" / ("tp_cap" if "--tp-cap" in sys.argv else "min_rr")
OUT.mkdir(parents=True, exist_ok=True)
ASSETS = ["BTC", "ETH", "SP500", "GOLD", "JPY_USD", "NVDA", "GOOGL", "BRK_B", "WTOIL"]
SLOW = ["wk", "s2", "s3", "s4", "s5", "s6"]
H, LEV, MMR, MARGIN = 21, 4, 0.005, 0.5
SIDE = (0.045 + 0.01) / 100 * 100      # in %
FUND = {"BTC": 0.03, "ETH": 0.03, "JPY_USD": 0.01}
MINS = [0.5, 0.75, 0.85, 1.0]
TP_CAP = float(sys.argv[sys.argv.index("--tp-cap") + 1]) if "--tp-cap" in sys.argv else None
RNG = np.random.default_rng(20261007)


def max_safe(sl_frac, d):
    """Highest whole leverage (1..4) whose isolated-margin liquidation lies beyond the stop."""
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


rows, pooled = [], {}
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
    rr = np.abs(tp) / np.abs(sl)
    fund = FUND.get(asset, 0.02)
    j0, j1 = int(np.nanmin(jj)), int(np.nanmax(jj))
    hold = c[min(j1 + H, len(c) - 1)] / c[j0]
    variants = [(mn, "auto") for mn in MINS] + [(1.0, "skip")]
    if TP_CAP:
        variants = [(1.0, "auto"), (1.0, "capB"), (0.0, "capC")]
    for mn, levrule in variants:
        busy, nets, accs, levs = -1, [], [], []
        for i in np.where(gate & (rr >= mn))[0]:
            j, d = int(jj[i]), int(act[i])
            if j < busy or j + 1 >= len(c):
                continue
            L = max_safe(sl[i] / 100, d)
            if levrule == "skip" and L < LEV:
                continue
            tp_i = tp[i]
            if levrule in ("capB", "capC"):
                tp_i = d * min(abs(tp[i]), TP_CAP)
            x, move = walk(o, h, l, c, j, d, tp_i, sl[i])
            net = move - 2 * SIDE - (fund * (x - j) if d > 0 else 0.0)
            nets.append(net)
            accs.append(MARGIN * L * net / 100)
            levs.append(L)
            busy = x
        nets, accs = np.array(nets), np.array(accs)
        eq = np.prod(1 + accs) if len(accs) else 1.0
        key = (mn, levrule)
        pooled.setdefault(key, {"nets": [], "loggrowth": 0.0})
        pooled[key]["nets"] += list(nets)
        pooled[key]["loggrowth"] += np.log(max(eq, 1e-9))
        rows.append(dict(asset=asset, min_rr=mn, leverage_rule=levrule, trades=len(nets),
                         win_rate=round(100 * np.mean(nets > 0), 1) if len(nets) else np.nan,
                         net_per_trade=round(nets.mean(), 2) if len(nets) else np.nan,
                         avg_lev=round(np.mean(levs), 2) if levs else np.nan,
                         worst_account=round(100 * accs.min(), 1) if len(accs) else np.nan,
                         final_from_100=round(100 * eq, 1), hold_from_100=round(100 * hold, 1)))
    print(asset, "done", flush=True)

df = pd.DataFrame(rows)
df.to_csv(OUT / "summary.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 200)
print("\nPer asset ($100, 50% margin, compounding):")
print(df.pivot_table(index="asset", columns=["min_rr", "leverage_rule"],
                     values=["trades", "final_from_100"], aggfunc="first").to_string())
print(df[["asset", "hold_from_100"]].drop_duplicates().to_string(index=False))

print("\nPooled over the nine assets:")
summ = []
for key, v in pooled.items():
    n = np.array(v["nets"])
    boots = [RNG.choice(n, len(n)).mean() for _ in range(5000)] if len(n) else [np.nan]
    summ.append(dict(min_rr=key[0], leverage_rule=key[1], trades=len(n), win_rate=round(100 * np.mean(n > 0), 1),
                     net_per_trade=round(n.mean(), 3), ci_lo=round(np.percentile(boots, 2.5), 3),
                     ci_hi=round(np.percentile(boots, 97.5), 3), sum_log_growth=round(v["loggrowth"], 3),
                     assets_up=int((df[(df.min_rr == key[0]) & (df.leverage_rule == key[1])].final_from_100 > 100).sum())))
summ = pd.DataFrame(summ)
print(summ.to_string(index=False))
base = summ[(summ.min_rr == 1.0) & (summ.leverage_rule == "auto")].iloc[0]
ok = summ[(summ.leverage_rule == "auto") & (summ.ci_lo > 0) & (summ.sum_log_growth >= base.sum_log_growth)]
choice = ok.min_rr.min() if len(ok) else 1.0
print(f"\nDecision (pre-registered): minimum R:R = {choice}")
summ.to_csv(OUT / "pooled.csv", index=False)
