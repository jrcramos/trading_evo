"""
Swing-to-target test (2026-10-07): "as long as the stop is not hit, the market will swing my way at some point, so I can
always close with +1-5%; many small wins compound and beat buy-and-hold."

Pre-registered before results (rules fixed here, run once):

  Trade rule   LONG only, 1x, one position per asset, compounding. Entry at the daily close (or a limit order
               d% below the close, valid for the next day only). Exit at the FIRST touch of take-profit +T% or
               stop-loss -S% measured on daily highs/lows. NO time limit (the user can hold as long as needed).
               A gap through a level fills at the open. If one bar touches both levels, the stop is assumed
               first (conservative); the TP-first count is reported as a sensitivity.
  Grid         T in {1, 2, 3, 5} %, S in {5, 10, 20, none} %, limit dip d in {0, 2} %.
  Entry filter (a) always: re-enter at the close of the exit day (every day eligible);
               (b) KNN up: walk-forward daily KNN raw_dir == +1 that day (the app's own *_oos_predictions.csv);
               (c) random: same number of eligible days as (b), drawn at random (200 draws) = the null for (b).
  Costs        0.16 % round trip (2 x (0.05 fee + 0.03 slippage)) + funding per day held (crypto 0.03 %,
               stocks/index/gold/oil 0.02 %, JPY 0.01 %) = the app's core/trade_costs.py. Spot variant: no funding.
  Window       per asset, the walk-forward window of its oos file (first to last oos date), all strategies on the
               same days; a trade still open at the end is marked to the last close.
  Pass         the rule "beats buy-and-hold" on an asset if its final equity > buy-and-hold's over the same window.
               The idea passes if some ONE (T, S, d) setting, chosen in advance as the user's own (T=2, S=none,
               always) or any fixed setting, beats buy-and-hold on >= 6 of 9 assets WITH funding.
               KNN filter adds value if (b) beats >= 95 % of the random draws (c) on >= 6 of 9 assets.

Outputs: scripts/research/_work/swing_target/summary.csv, trades for the user's setting, console tables.
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "matlab_engine" / "data"
OUT = ROOT / "scripts" / "research" / "_work" / "swing_target"
OUT.mkdir(parents=True, exist_ok=True)

ASSETS = ["BTC", "ETH", "GOLD", "GOOGL", "NVDA", "SP500", "BRK_B", "JPY_USD", "WTOIL"]
FUNDING = {"BTC": 0.03, "ETH": 0.03, "JPY_USD": 0.01}  # others 0.02 %/day
ROUND_TRIP = 0.16 / 100
TPS = [1, 2, 3, 5]
SLS = [5, 10, 20, None]
DIPS = [0, 2]
N_RANDOM = 200
RNG = np.random.default_rng(20261007)


def load(asset):
    px = pd.read_csv(DATA / f"{asset}_1d.csv")
    px["Date"] = pd.to_datetime(px["Date"].astype(str).str[:10])
    px = px.dropna(subset=["Open", "High", "Low", "Close"]).drop_duplicates("Date", keep="last").set_index("Date")
    oos = pd.read_csv(DATA / f"{asset}_oos_predictions.csv", parse_dates=["date"]).set_index("date")
    px = px.loc[oos.index.min():oos.index.max()]
    knn_up = oos["raw_dir"].reindex(px.index).fillna(0).to_numpy() == 1
    return px, knn_up


def exit_table(o, h, l, c, tp, sl, dip):
    """For each signal day i: (filled, entry_px, exit_day, exit_px, both_touched_flag)."""
    n = len(c)
    filled = np.zeros(n, bool)
    entry = np.full(n, np.nan)
    xday = np.full(n, n - 1)
    xpx = np.full(n, np.nan)
    amb = np.zeros(n, bool)
    for i in range(n - 1):
        if dip == 0:
            e, start, sl_only_day = c[i], i + 1, None
        else:
            lim = c[i] * (1 - dip / 100)
            if l[i + 1] > lim:
                continue
            e = min(o[i + 1], lim)
            start, sl_only_day = i + 2, i + 1  # fill day: stop may hit after the fill, TP unknowable -> stop only
        filled[i], entry[i] = True, e
        tp_px = e * (1 + tp / 100)
        sl_px = e * (1 - sl / 100) if sl is not None else -np.inf
        if sl_only_day is not None and l[sl_only_day] <= sl_px:
            xday[i], xpx[i] = sl_only_day, sl_px
            continue
        if start >= n:
            xday[i], xpx[i] = n - 1, c[n - 1]
            continue
        hh, ll = h[start:], l[start:]
        hit = (hh >= tp_px) | (ll <= sl_px)
        if not hit.any():
            xday[i], xpx[i] = n - 1, c[n - 1]  # open at the end, marked to market
            continue
        j = int(np.argmax(hit))
        d = start + j
        xday[i] = d
        up, dn = hh[j] >= tp_px, ll[j] <= sl_px
        if dn:  # stop first if both (conservative)
            amb[i] = up
            xpx[i] = min(o[d], sl_px)
        else:
            xpx[i] = max(o[d], tp_px)
    return filled, entry, xday, xpx, amb


def run_chain(tab, eligible, c, fund_pct, start=0):
    """Sequential one-position strategy. Returns final equity, daily equity curve, trade list."""
    filled, entry, xday, xpx, amb = tab
    n = len(c)
    eq = np.ones(n)
    cur, i, trades = 1.0, start, []
    while i < n - 1:
        if not (eligible[i] and filled[i]):
            eq[i] = cur
            i += 1
            continue
        e, d, x = entry[i], int(xday[i]), xpx[i]
        days = max(d - i, 1)
        gross = x / e - 1
        net = gross - ROUND_TRIP - fund_pct / 100 * days
        path = c[i + 1:d] / e  # mark to market inside the trade
        eq[i] = cur
        eq[i + 1:d] = cur * (path - fund_pct / 100 * np.arange(1, d - i))
        cur *= 1 + net
        eq[d] = cur
        trades.append((i, d, days, gross, net, bool(amb[i])))
        i = d  # re-entry possible at the exit day's close
    eq[i:] = cur if i < n else eq[i:]
    return cur, eq, trades


def max_dd(eq):
    peak = np.maximum.accumulate(eq)
    return float((eq / peak - 1).min())


rows, user_trades = [], []
for asset in ASSETS:
    px, knn_up = load(asset)
    o, h, l, c = (px[k].to_numpy(float) for k in ["Open", "High", "Low", "Close"])
    n = len(c)
    years = (px.index[-1] - px.index[0]).days / 365.25
    bh = c[-1] / c[0]
    bh_eq = c / c[0]
    always = np.ones(n, bool)
    k_share = knn_up[:-1].mean()
    for tp, sl, dip in itertools.product(TPS, SLS, DIPS):
        tab = exit_table(o, h, l, c, tp, sl, dip)
        for fund_label, fund in [("perp", FUNDING.get(asset, 0.02)), ("spot", 0.0)]:
            res = {}
            for name, elig in [("always", always), ("knn_up", knn_up)]:
                fin, eq, tr = run_chain(tab, elig, c, fund)
                nets = np.array([t[4] for t in tr]) if tr else np.array([0.0])
                wins = nets[nets > 0]
                losses = nets[nets <= 0]
                res[name] = fin
                rows.append(dict(
                    asset=asset, tp=tp, sl=sl if sl is not None else "none", dip=dip, costs=fund_label,
                    entry=name, years=round(years, 1), trades=len(tr),
                    win_rate=round(100 * len(wins) / max(len(tr), 1), 1),
                    avg_win=round(100 * wins.mean(), 2) if len(wins) else 0,
                    avg_loss=round(100 * losses.mean(), 2) if len(losses) else 0,
                    exp_per_trade=round(100 * nets.mean(), 3),
                    max_days=max((t[2] for t in tr), default=0),
                    in_market=round(100 * sum(t[2] for t in tr) / n, 1),
                    final=round(fin, 3), buy_hold=round(bh, 3), beats_bh=fin > bh,
                    max_dd=round(100 * max_dd(eq), 1), bh_max_dd=round(100 * max_dd(bh_eq), 1),
                    amb_share=round(100 * np.mean([t[5] for t in tr]), 1) if tr else 0,
                ))
                if (asset, tp, sl, dip, fund_label, name) == (asset, 2, None, 0, "perp", "always"):
                    for t in tr:
                        user_trades.append(dict(asset=asset, entry_date=px.index[t[0]].date(),
                                                exit_date=px.index[t[1]].date(), days=t[2],
                                                gross_pct=round(100 * t[3], 2), net_pct=round(100 * t[4], 2)))
            # random-day null for the KNN filter (perp costs, dip 0 only, to keep it cheap)
            if dip == 0 and fund_label == "perp":
                null = []
                for _ in range(N_RANDOM):
                    elig = RNG.random(n) < k_share
                    null.append(run_chain(tab, elig, c, fund)[0])
                rows[-1]["knn_vs_random_pct"] = round(100 * np.mean(np.array(null) < res["knn_up"]), 1)
    print(f"{asset}: done ({n} days, {years:.1f} y, KNN-up share {100 * k_share:.0f}%)", flush=True)

df = pd.DataFrame(rows)
df.to_csv(OUT / "summary.csv", index=False)
pd.DataFrame(user_trades).to_csv(OUT / "trades_tp2_nostop_always.csv", index=False)

pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 400)
cols = ["asset", "trades", "win_rate", "avg_win", "avg_loss", "exp_per_trade", "max_days", "in_market",
        "final", "buy_hold", "max_dd", "bh_max_dd"]
print("\n=== User's setting: TP +2%, no stop, always re-enter, perp costs ===")
print(df.query("tp==2 and sl=='none' and dip==0 and costs=='perp' and entry=='always'")[cols].to_string(index=False))
print("\n=== Same, spot (no funding) ===")
print(df.query("tp==2 and sl=='none' and dip==0 and costs=='spot' and entry=='always'")[cols].to_string(index=False))

print("\n=== Assets beating buy-and-hold (of 9), per setting, perp costs ===")
g = df[df.costs == "perp"].groupby(["entry", "dip", "tp", "sl"], sort=False)
tbl = g.agg(beats=("beats_bh", "sum"), med_win=("win_rate", "median"),
            med_ratio=("final", lambda s: np.nan)).reset_index()
tbl["med_final_vs_bh"] = g.apply(lambda x: np.median(x.final / x.buy_hold)).values.round(2)
print(tbl.drop(columns="med_ratio").to_string(index=False))

print("\n=== Spot (no funding): assets beating buy-and-hold ===")
g2 = df[df.costs == "spot"].groupby(["entry", "dip", "tp", "sl"], sort=False)
t2 = g2.agg(beats=("beats_bh", "sum")).reset_index()
t2["med_final_vs_bh"] = g2.apply(lambda x: np.median(x.final / x.buy_hold)).values.round(2)
print(t2.to_string(index=False))

kn = df.query("entry=='knn_up' and dip==0 and costs=='perp'")
print("\n=== KNN-up filter vs random days (share of 200 random draws beaten; >=95 = real) ===")
print(kn.pivot_table(index=["tp", "sl"], columns="asset", values="knn_vs_random_pct").to_string())
