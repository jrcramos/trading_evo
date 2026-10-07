"""
Swing-to-target, the user's real setup (2026-10-07): $100, 4x leverage, whole account in every trade (100 -> 104 -> 108.16),
take profit at a small ROI, auto-close after 21 bars, Hyperliquid fees.

  Trade rule   LONG, 4x, all equity as margin each trade, compounding. Entry at the daily close (or a limit 2% below,
               next day only). Exit at the first of: take-profit, stop, liquidation, or the close of bar 21 (time limit).
  Grid         TP as account ROI {2, 4, 8, 20} % (= price +0.5 / 1 / 2 / 5 % at 4x);
               stop as account ROI {-20, -40} % (price -5 / -10 %) or none (liquidation only, price -23.75 %:
               Hyperliquid maintenance margin 1.25 % at 4x).
               Liquidation loses the whole margin = the whole account (the user puts it all in).
  Same bar     stop first if both touched (conservative); the TP-first result is printed too.
  Costs        Hyperliquid taker 0.045 % per side + 0.01 % slippage, on notional (x4 on the account);
               funding 0.03 %/day of notional (0.01 % per 8 h baseline) and a zero-funding variant.
  Days         every day (re-enter at the exit day's close) and KNN-up days (walk-forward raw_dir == +1).
  Report       (1) whole walk-forward window from $100 vs holding 1x and 4x-from-day-one;
               (2) every rolling 30-day window from $100: share of windows above $100, beating 1x hold,
                   median and worst outcome.
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "matlab_engine" / "data"
OUT = ROOT / "scripts" / "research" / "_work" / "swing_21d_4x"
OUT.mkdir(parents=True, exist_ok=True)

ASSETS = ["BTC", "ETH", "GOLD", "GOOGL", "NVDA", "SP500", "BRK_B", "JPY_USD", "WTOIL"]
LEV, H = 4.0, 21
LIQ_MOVE = 1 / LEV - 0.0125           # price drop that liquidates at 4x
SIDE_COST = (0.045 + 0.01) / 100
TP_ROI = [2, 4, 8, 20]
SL_ROI = [20, 40, None]
DIPS = [0, 2]
FUNDS = [0.03, 0.0]
WINDOW = 30


def load(asset):
    px = pd.read_csv(DATA / f"{asset}_1d.csv")
    px["Date"] = pd.to_datetime(px["Date"].astype(str).str[:10])
    px = px.dropna(subset=["Open", "High", "Low", "Close"]).drop_duplicates("Date", keep="last").set_index("Date")
    oos = pd.read_csv(DATA / f"{asset}_oos_predictions.csv", parse_dates=["date"]).set_index("date")
    px = px.loc[oos.index.min():oos.index.max()]
    return px, oos["raw_dir"].reindex(px.index).fillna(0).to_numpy() == 1


def exit_table(o, h, l, c, tp_move, sl_move, dip, tp_first):
    """Per signal day: filled, entry price, exit day, account return (leveraged, before funding), liquidated flag."""
    n = len(c)
    filled = np.zeros(n, bool)
    xday = np.zeros(n, int)
    acc = np.zeros(n)
    liq = np.zeros(n, bool)
    stop_move = min(sl_move, LIQ_MOVE) if sl_move is not None else LIQ_MOVE
    for i in range(n - 1):
        if dip == 0:
            e, first = c[i], i + 1
        else:
            lim = c[i] * (1 - dip / 100)
            if l[i + 1] > lim:
                continue
            e, first = min(o[i + 1], lim), i + 1
        filled[i] = True
        tp_px, sl_px = e * (1 + tp_move), e * (1 - stop_move)
        last = min(i + H, n - 1)
        done = False
        for d in range(first, last + 1):
            fill_day = dip != 0 and d == i + 1
            dn = l[d] <= sl_px
            up = (h[d] >= tp_px) and not fill_day
            if dn and (not up or not tp_first):
                x = sl_px if fill_day else min(o[d], sl_px)
                xday[i], done = d, True
                liq[i] = stop_move == LIQ_MOVE
                acc[i] = -1.0 if liq[i] else LEV * (x / e - 1)
                break
            if up:
                x = max(o[d], tp_px)
                xday[i], acc[i], done = d, LEV * (x / e - 1), True
                break
        if not done:
            xday[i], acc[i] = last, LEV * (c[last] / e - 1)
    return filled, xday, acc, liq


def chain(tab, elig, fund, s, end):
    filled, xday, acc, liq = tab
    cur, i, nt, nw, nliq = 1.0, s, 0, 0, 0
    while i < end:
        if not (elig[i] and filled[i]) or xday[i] > end:
            i += 1
            continue
        d = xday[i]
        r = -1.0 if liq[i] else acc[i] - LEV * (2 * SIDE_COST + fund / 100 * (d - i))
        cur *= max(1 + r, 0.0)
        nt, nw, nliq = nt + 1, nw + (r > 0), nliq + liq[i]
        if cur <= 0:
            break
        i = d
    return cur, nt, nw, nliq


rows = []
for asset in ASSETS:
    px, knn_up = load(asset)
    o, h, l, c = (px[k].to_numpy(float) for k in ["Open", "High", "Low", "Close"])
    n = len(c)
    always = np.ones(n, bool)
    bh = c[-1] / c[0]
    # 4x buy-and-hold from day one (liquidates if price ever drops 23.75% below entry)
    bh4 = 0.0 if (l[1:] <= c[0] * (1 - LIQ_MOVE)).any() else 1 + LEV * (bh - 1)
    starts = range(0, n - WINDOW)
    hold30 = np.array([c[s + WINDOW] / c[s] for s in starts])
    for tp, sl, dip, fund, tpf in itertools.product(TP_ROI, SL_ROI, DIPS, FUNDS, [False, True]):
        tab = exit_table(o, h, l, c, tp / 100 / LEV, None if sl is None else sl / 100 / LEV, dip, tpf)
        for name, elig in [("always", always), ("knn_up", knn_up)]:
            fin, nt, nw, nliq = chain(tab, elig, fund, 0, n - 1)
            w = np.array([chain(tab, elig, fund, s, s + WINDOW)[0] for s in starts])
            rows.append(dict(
                asset=asset, tp_roi=tp, sl_roi=sl if sl is not None else "liq", dip=dip, funding=fund,
                same_bar=("tp_first" if tpf else "stop_first"), entry=name,
                trades=nt, win_rate=round(100 * nw / max(nt, 1), 1), liquidations=nliq,
                final_from_100=round(100 * fin, 2), hold1x_from_100=round(100 * bh, 2),
                hold4x_from_100=round(100 * bh4, 2),
                w30_above_100=round(100 * np.mean(w > 1), 1),
                w30_beats_hold1x=round(100 * np.mean(w > hold30), 1),
                w30_median=round(100 * np.median(w), 1), w30_worst=round(100 * w.min(), 1),
                hold30_median=round(100 * np.median(hold30), 1),
            ))
    print(asset, "done", flush=True)

df = pd.DataFrame(rows)
df.to_csv(OUT / "summary.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 500)
base = df.query("dip==0 and funding==0.03 and entry=='always'")
cols = ["asset", "same_bar", "trades", "win_rate", "liquidations", "final_from_100", "hold1x_from_100",
        "hold4x_from_100", "w30_above_100", "w30_beats_hold1x", "w30_median", "w30_worst", "hold30_median"]
for tp, sl in [(4, "liq"), (4, 20), (4, 40), (8, 20), (2, "liq")]:
    print(f"\n=== TP {tp}% ROI, stop {sl}, 4x, 21-bar close, every day, funding 0.03%/day ===")
    print(base.query("tp_roi==@tp and sl_roi==@sl")[cols].to_string(index=False))
print("\n=== Assets where the strategy ends above 1x hold over the whole window (of 9) ===")
g = df.groupby(["entry", "dip", "funding", "same_bar", "tp_roi", "sl_roi"], sort=False)
t = g.apply(lambda x: pd.Series(dict(
    beats_1x=int((x.final_from_100 > x.hold1x_from_100).sum()),
    med_w30_beats_hold=x.w30_beats_hold1x.median()))).reset_index()
print(t.to_string(index=False))
