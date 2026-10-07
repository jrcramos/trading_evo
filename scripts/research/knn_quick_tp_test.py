"""
KNN trades with a quick take-profit (2026-10-07), the user's exact rule:

  "The KNN trade always has a stop loss; I just wait for +1-5% and close. Never without a stop. 50% of my capital
   each trade, so it compounds."

  Trades       ONLY the app's walk-forward calls (stride walk-forward window, 2021-2026): direction = active_dir
               (LONG and SHORT as the app says), with the all-7 agreement gate (today's setting) and without it.
  Stop         the app's fan stop: average P5 (long) / P95 (short) of the slower KNNs, at least 1% away, the app's
               risk gate: the call is skipped if the stop sits beyond the liquidation price at the leverage used.
  Take-profit  fixed price move TP in {0.5, 1, 2, 3, 4, 5} % (x4 = account ROI at 4x). Every fixed level in the
               user's 1-5 % range is shown; closing anywhere inside the range lands between these rows.
  Time         auto-close at the close of bar 21.
  Sizing       50 % of equity as margin at 4x (= 2x on the account), compounding; also 25 % and 100 %.
               One position per asset; the next call is taken on the first call day at/after the exit day.
  Fills        daily highs/lows; a gap through a level fills at the open; if one bar touches both, the stop first
               (and the TP-first result is printed as a sensitivity).
  Costs        Hyperliquid taker 0.045 % + 0.01 % slippage per side; long funding 0.03 %/day crypto, 0.02 others,
               0.01 JPY; shorts get no funding credit.
  Compare      buy-and-hold 1x over the same dates; the app's own exit (stop or bar 21, no quick TP).
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "multiscale"))
sys.path.insert(0, str(HERE.parents[1]))
import stride_test as st  # noqa: E402

DATA = HERE.parents[1] / "matlab_engine" / "data"
OUT = HERE / "_work" / "knn_quick_tp"
OUT.mkdir(parents=True, exist_ok=True)
ASSETS = ["BTC", "ETH", "SP500", "GOLD", "JPY_USD", "NVDA", "GOOGL", "BRK_B", "WTOIL"]
SLOW = ["wk", "s2", "s3", "s4", "s5", "s6"]
H, LEV, MMR = 21, 4.0, 0.005
SIDE = (0.045 + 0.01) / 100
FUND = {"BTC": 0.03, "ETH": 0.03, "JPY_USD": 0.01}
TPS = [0.5, 1, 2, 3, 4, 5, None]
SIZES = [0.25, 0.5, 1.0]


def prices(asset):
    px = pd.read_csv(DATA / f"{asset}_1d.csv")
    px["d"] = px["Date"].astype(str).str[:10]
    px = px.dropna(subset=["Open", "High", "Low", "Close"]).drop_duplicates("d", keep="last").reset_index(drop=True)
    return px


def simulate(o, h, l, c, j, d, sl_pct, tp_pct, tp_first):
    """One trade from the close of bar j. Returns (exit bar, price move % in the trade's favour, liquidated)."""
    e = c[j]
    last = min(j + H, len(c) - 1)
    sl_px = e * (1 + sl_pct / 100)              # sl_pct negative for longs, positive for shorts
    tp_px = None if tp_pct is None else e * (1 + d * tp_pct / 100)
    for k in range(j + 1, last + 1):
        if d > 0:
            hit_sl, hit_tp = l[k] <= sl_px, tp_px is not None and h[k] >= tp_px
            sl_fill, tp_fill = min(o[k], sl_px), (max(o[k], tp_px) if tp_px else None)
        else:
            hit_sl, hit_tp = h[k] >= sl_px, tp_px is not None and l[k] <= tp_px
            sl_fill, tp_fill = max(o[k], sl_px), (min(o[k], tp_px) if tp_px else None)
        if hit_sl and (not hit_tp or not tp_first):
            return k, d * (sl_fill / e - 1) * 100
        if hit_tp:
            return k, d * (tp_fill / e - 1) * 100
    return last, d * (c[last] / e - 1) * 100


rows, trades_out = [], []
for asset in ASSETS:
    m = st.load(asset)
    px = prices(asset)
    pos = pd.Series(np.arange(len(px)), index=px["d"].values)
    jj = pos.reindex(m["anchor_date"].values).to_numpy()
    o, h, l, c = (px[k].to_numpy(float) for k in ["Open", "High", "Low", "Close"])
    act = m["active_dir"].to_numpy(int)
    gate7 = np.all(st.voices(m)[1:] == act, axis=0) & (act != 0)
    p5 = np.mean([m[f"{k}_p5_pct"].to_numpy(float) for k in SLOW], axis=0)
    p95 = np.mean([m[f"{k}_p95_pct"].to_numpy(float) for k in SLOW], axis=0)
    sl = np.where(act > 0, np.minimum(p5, -1.0), np.maximum(p95, 1.0))
    liq_move = (1 / LEV - MMR) * 100
    risk_ok = np.abs(sl) < liq_move
    fund = FUND.get(asset, 0.02)
    ok = np.isfinite(jj)
    j0, j1 = int(np.nanmin(jj)), int(np.nanmax(jj))
    hold = c[min(j1 + H, len(c) - 1)] / c[j0]
    for gate_name, use in [("all7_gate", gate7), ("no_gate", act != 0)]:
        elig = use & risk_ok & ok
        for tp, tpf in itertools.product(TPS, [False, True]):
            if tp is None and tpf:
                continue
            # trade list (one position at a time)
            tl, i, busy_until = [], 0, -1
            for i in np.where(elig)[0]:
                j = int(jj[i])
                if j < busy_until or j + 1 >= len(c):
                    continue
                d = int(act[i])
                x, move = simulate(o, h, l, c, j, d, sl[i], tp, tpf)
                cost = 2 * SIDE * 100 + (fund * (x - j) if d > 0 else 0.0)
                tl.append((j, x, d, move - cost))
                busy_until = x
            net = np.array([t[3] for t in tl]) if tl else np.zeros(0)
            for f in SIZES:
                eq, curve = 1.0, []
                for t in tl:
                    eq *= max(1 + f * LEV * t[3] / 100, 0.0)
                    curve.append((t[1], eq))
                # equity by day for rolling 30-day windows (flat between trades; value booked at exit)
                daily = np.ones(j1 + H + 1 - j0)
                for xd, v in curve:
                    daily[min(xd, j1 + H) - j0:] = v
                w = daily[30:] / daily[:-30]
                pk = np.maximum.accumulate(daily)
                rows.append(dict(
                    asset=asset, gate=gate_name, tp=("app_exit" if tp is None else tp),
                    same_bar=("tp_first" if tpf else "stop_first"), size=f, trades=len(tl),
                    longs=sum(t[2] > 0 for t in tl),
                    win_rate=round(100 * np.mean(net > 0), 1) if len(net) else np.nan,
                    avg_win=round(net[net > 0].mean(), 2) if (net > 0).any() else 0,
                    avg_loss=round(net[net <= 0].mean(), 2) if (net <= 0).any() else 0,
                    worst=round(net.min(), 2) if len(net) else 0,
                    final_from_100=round(100 * eq, 1), hold_from_100=round(100 * hold, 1),
                    max_dd=round(100 * (daily / pk - 1).min(), 1),
                    months_up=round(100 * np.mean(w > 1.0001), 1), months_down=round(100 * np.mean(w < 0.9999), 1),
                    worst_month=round(100 * (w.min() - 1), 1),
                ))
                if (gate_name, tp, tpf, f) == ("all7_gate", 2, False, 0.5):
                    for t in tl:
                        trades_out.append(dict(asset=asset, entry=px["d"][t[0]], exit=px["d"][t[1]],
                                               side="LONG" if t[2] > 0 else "SHORT", days=t[1] - t[0],
                                               net_move_pct=round(t[3], 2), account_pct=round(2 * t[3], 2)))
    print(asset, "done", m["anchor_date"].min(), "->", m["anchor_date"].max(),
          f"calls {int((act != 0).sum())}, 7/7 {int(gate7.sum())}, risk-ok 7/7 {int((gate7 & risk_ok).sum())}", flush=True)

df = pd.DataFrame(rows)
df.to_csv(OUT / "summary.csv", index=False)
pd.DataFrame(trades_out).to_csv(OUT / "trades_gate_tp2_half.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 500)
cols = ["asset", "tp", "trades", "longs", "win_rate", "avg_win", "avg_loss", "worst", "final_from_100",
        "hold_from_100", "max_dd", "months_up", "worst_month"]
for gate in ["all7_gate", "no_gate"]:
    print(f"\n===== {gate}, 50% of capital at 4x, stop first =====")
    sub = df.query("gate==@gate and size==0.5 and same_bar=='stop_first'")
    print(sub[cols].to_string(index=False))
print("\n===== assets ending above buy-and-hold (of 9) =====")
print(df.groupby(["gate", "size", "same_bar", "tp"]).apply(
    lambda x: int((x.final_from_100 > x.hold_from_100).sum()), include_groups=False).unstack("tp").to_string())
print("\n===== assets ending above $100 (of 9) =====")
print(df.groupby(["gate", "size", "same_bar", "tp"]).apply(
    lambda x: int((x.final_from_100 > 100).sum()), include_groups=False).unstack("tp").to_string())
