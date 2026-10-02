# Research script (2026-10-01, night): "a 2x long beats buy-and-hold in every asset" - is that true?  And what do 2-5x leverage and long/short add?
# Run from the repo root:  python scripts/research/leverage_test.py        (writes scripts/research/_work/leverage.json)
"""
The claim, from the user, stated before any result: a 2x long position beats buying and holding in EVERY asset, and long/short with a 2-5x
multiplier is a safe way to profit from knowing when to buy and sell.

The test is built to FAVOUR the claim, so that a failure cannot be blamed on harsh assumptions:
  * borrowing costs only the US risk-free rate plus 0.5% a year (cheaper than a retail broker or a perpetual-futures funding rate);
  * the constant-leverage test rebalances to exactly Lx at every close and never gets liquidated intraday (the best case for leverage);
  * survivors are in the sample (today's S&P 500/400 members, bitcoin, NVIDIA ...), which flatters holding AND levering them.
Four tests:
  1. THE CLAIM. Every series in the project's price universe (1,086 series from 1926: US industries, stocks, indices, ETFs, commodities, FX,
     crypto) with at least 5 years of data: constant 2x, 3x and 5x long against buy-and-hold. How many series does 2x beat? How many does it
     lose money in? (Series with a one-day fall of 100/L% or more are wiped out on that day.)
  2. THE ARITHMETIC. Growth of a constant-leverage position is  g(L) = L*(mu - f) + f - 0.5*L^2*sigma^2  (mu = mean return, f = financing, sigma = volatility).
     So 2x beats 1x only if (mu - f) > 1.5 * sigma^2, i.e. only if the asset's own optimal ("Kelly") leverage  (mu - f) / sigma^2  is above 1.5.
     Printed per asset together with 1 / worst drawdown, the largest leverage that would have survived the worst fall from a peak.
  3. THE REAL MECHANICS on the hub's nine assets: open a 2x/3x/5x position at 50 or more start dates in each asset's own history and hold it for 3
     years (or to the end of the data), liquidating it if the intraday low takes the equity to the 0.5% maintenance margin. How often does it beat holding,
     and how often is it liquidated?
  4. LONG/SHORT AND LEVERAGE WITH A "WHEN TO BUY AND SELL" RULE: the 200-day trend rule, long/flat and long/short, at 1x, 2x, 3x, 5x on the hub's nine assets and the
     31 world indices (shorts pay 1% a year borrow and earn the risk-free rate on their proceeds, 5 bps per unit traded).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "research"))
from better_brain_test import french_factors, signals, world_indices                       # noqa: E402
from build_universe import WORK                                                           # noqa: E402  (via better_brain_test's sys.path)
from core.journal import TradeJournal                                                      # noqa: E402
from core.timesfm_backtest import ASSETS                                                   # noqa: E402

OUT = ROOT / "scripts" / "research" / "_work" / "leverage.json"
SPREAD = 0.005          # borrowing cost above the risk-free rate, a year
BORROW_FEE = 0.01       # a year, on the notional of a short
COST = 5e-4             # per unit of exposure traded (long/short test)
MM = 0.005              # maintenance margin, as a fraction of the notional (the app's card uses 0.5%)


# ------------------------------------------------------------------------------------------------ helpers
def rf_daily(rf, index):
    """US risk-free return per bar on this index (French's daily RF, carried forward)."""
    return rf.reindex(rf.index.union(index)).ffill().reindex(index).fillna(0.0)


def bars_per_year(index):
    years = max((index[-1] - index[0]).days / 365.25, 1e-9)
    return len(index) / years


def financing(rf, index, spread=SPREAD):
    bpy = bars_per_year(index)
    rfd = rf_daily(rf, index)
    return (rfd * 252.0 + spread) / bpy, bpy               # French's RF is per trading day; annual rate = RF x 252


def levered(r, L, fin):
    ret = L * r - (L - 1) * fin
    return ret.clip(lower=-1.0)                              # a fall of 100/L % in one bar wipes the account out


def summarize(ret, bpy):
    eq = (1 + ret).cumprod()
    years = len(ret) / bpy
    final = float(eq.iloc[-1])
    cagr = final ** (1 / years) - 1 if final > 0 else -1.0
    dd = float((eq / eq.cummax() - 1).min())
    return {"cagr": cagr, "final": final, "max_dd": dd, "vol": float(ret.std() * np.sqrt(bpy))}


# ------------------------------------------------------------------------------------------------ 1. the claim, over the whole universe
def universe_series():
    d = np.load(WORK / "universe.npz", allow_pickle=True)
    names, kinds, off, dates, rets = d["names"], d["kinds"], d["offsets"], d["dates"], d["rets"]
    for i in range(len(names)):
        s, e = off[i], off[i + 1]
        idx = pd.to_datetime(dates[s:e].astype("datetime64[D]"))
        simple = pd.Series(np.expm1(rets[s:e].astype(float)), index=idx)
        simple = simple[~simple.index.duplicated()].sort_index()
        yield str(names[i]), str(kinds[i]), simple


def test_claim(rf):
    rows = []
    for name, kind, simple in universe_series():
        if len(simple) < 5 * 250:
            continue
        if kind == "index":
            simple = simple + 0.02 / 252                      # price indices: a flat 2% a year dividend proxy
        fin, bpy = financing(rf, simple.index)
        row = {"name": name, "kind": kind, "years": round(len(simple) / bpy, 1), "bh": summarize(simple, bpy)}
        mu, var, f = float(simple.mean()), float(simple.var()), float(fin.mean() - SPREAD / bpy)
        row["kelly"] = (mu - f) / var if var > 0 else float("nan")
        for L in (2, 3, 5):
            row[f"x{L}"] = summarize(levered(simple, L, fin), bpy)
        rows.append(row)
    return rows


def claim_table(rows):
    out = {}
    kinds = ["ALL"] + sorted({r["kind"] for r in rows})
    print(f"\n1. THE CLAIM: constant leverage against buy-and-hold, every series with at least 5 years (financing = risk-free + {SPREAD*100:.1f}%)")
    print(f"{'class':10} {'N':>5} | {'2x beats BH':>11} {'2x lost money':>14} {'2x worst DD>90%':>16} | {'3x beats':>9} {'3x lost':>8} | {'5x beats':>9} {'5x lost':>8} | {'median Kelly L*':>15}")
    for k in kinds:
        sel = [r for r in rows if k == "ALL" or r["kind"] == k]
        n = len(sel)
        def share(f):
            return 100.0 * sum(1 for r in sel if f(r)) / n
        res = {"n": n,
               "x2_beats": share(lambda r: r["x2"]["cagr"] > r["bh"]["cagr"]), "x2_lost": share(lambda r: r["x2"]["final"] < 1.0),
               "x2_dd90": share(lambda r: r["x2"]["max_dd"] < -0.90),
               "x3_beats": share(lambda r: r["x3"]["cagr"] > r["bh"]["cagr"]), "x3_lost": share(lambda r: r["x3"]["final"] < 1.0),
               "x5_beats": share(lambda r: r["x5"]["cagr"] > r["bh"]["cagr"]), "x5_lost": share(lambda r: r["x5"]["final"] < 1.0),
               "median_kelly": float(np.nanmedian([r["kelly"] for r in sel])),
               "bh_lost": share(lambda r: r["bh"]["final"] < 1.0)}
        out[k] = res
        print(f"{k:10} {n:5d} | {res['x2_beats']:10.0f}% {res['x2_lost']:13.0f}% {res['x2_dd90']:15.0f}% | {res['x3_beats']:8.0f}% {res['x3_lost']:7.0f}% | {res['x5_beats']:8.0f}% {res['x5_lost']:7.0f}% | {res['median_kelly']:15.2f}")
    return out


# ------------------------------------------------------------------------------------------------ hub assets
def hub_frames():
    out = {}
    for aid in ASSETS:
        df = TradeJournal._load_prices(aid)
        if df is None or len(df) < 3 * 250:
            continue
        df = df.copy()
        df["dt"] = pd.to_datetime(df["_DateStr"])
        df = df.set_index("dt").sort_index()
        out[aid] = df[["Open", "High", "Low", "Close"]].astype(float).dropna()
    return out


def test_arithmetic_and_assets(frames, rf):
    print("\n2. THE ARITHMETIC AND THE NINE ASSETS (each since its first bar; constant leverage rebalanced at every close, never liquidated intraday)")
    print(f"{'asset':8} {'from':10} {'yrs':>4} | {'BH CAGR':>8} {'BH maxDD':>9} | {'2x CAGR':>8} {'2x maxDD':>9} | {'3x CAGR':>8} {'3x maxDD':>9} | {'5x CAGR':>8} {'5x maxDD':>9} | {'Kelly L*':>8} {'1/maxDD':>8} {'2x beats?':>10}")
    res = {}
    for aid, df in frames.items():
        r = df["Close"].pct_change().dropna()
        fin, bpy = financing(rf, r.index)
        bh = summarize(r, bpy)
        row = {"from": str(r.index[0].date()), "years": round(len(r) / bpy, 1), "bh": bh}
        for L in (2, 3, 5):
            row[f"x{L}"] = summarize(levered(r, L, fin), bpy)
        mu, var, f = float(r.mean()), float(r.var()), float(fin.mean() - SPREAD / bpy)
        row["kelly"] = (mu - f) / var
        row["survivable_leverage"] = 1.0 / abs(bh["max_dd"])
        res[aid] = row
        print(f"{aid:8} {row['from']:10} {row['years']:4.1f} | {bh['cagr']*100:7.1f}% {bh['max_dd']*100:8.1f}% | {row['x2']['cagr']*100:7.1f}% {row['x2']['max_dd']*100:8.1f}% | "
              f"{row['x3']['cagr']*100:7.1f}% {row['x3']['max_dd']*100:8.1f}% | {row['x5']['cagr']*100:7.1f}% {row['x5']['max_dd']*100:8.1f}% | {row['kelly']:8.2f} {row['survivable_leverage']:8.2f} "
              f"{'yes' if row['x2']['cagr'] > bh['cagr'] else 'NO':>10}")
    return res


def fixed_margin_windows(df, rf, L, horizon_years=3.0, step=21, mm=MM):
    """Open an Lx position (equity 1, notional L) at each start date and hold for `horizon_years` or to the end of the data.
    Liquidated the first time the intraday low takes equity to the maintenance margin. Returns arrays over start dates."""
    close, low = df["Close"].values, df["Low"].values
    idx = df.index
    n = len(close)
    fin, bpy = financing(rf, idx)
    cum_fin = np.cumsum(fin.values)
    h = int(round(horizon_years * bpy))
    wins, liq, rel, ends = [], [], [], []
    for i in range(0, n - 2, step):
        j = min(i + h, n - 1)
        if j - i < h * 0.5 and j == n - 1 and (n - 1 - i) < 250:
            continue                                              # too short a window to say anything
        p0 = close[i]
        fcost = (L - 1) * (cum_fin[i + 1:j + 1] - cum_fin[i])
        eq_close = 1 + L * (close[i + 1:j + 1] / p0 - 1) - fcost
        eq_low = 1 + L * (low[i + 1:j + 1] / p0 - 1) - fcost
        dead = np.where(eq_low <= mm * L)[0]
        bh = close[j] / p0
        if len(dead):
            liq.append(True); end_eq = 0.0
        else:
            liq.append(False); end_eq = float(eq_close[-1])
        wins.append(end_eq > bh); rel.append(end_eq / bh); ends.append(j - i)
    return np.array(wins), np.array(liq), np.array(rel)


def test_real_mechanics(frames, rf):
    print("\n3. THE REAL MECHANICS: open an Lx position, hold it 3 years (or to the end of the data), liquidate on the intraday low at 0.5% maintenance margin")
    print(f"{'asset':8} {'windows':>8} | " + " | ".join(f"{L}x beats BH / liquidated" for L in (2, 3, 5)))
    res = {}
    for aid, df in frames.items():
        row = {}
        parts = []
        for L in (2, 3, 5):
            w, q, rel = fixed_margin_windows(df, rf, L)
            row[f"x{L}"] = {"windows": int(len(w)), "beats_pct": float(100 * w.mean()), "liquidated_pct": float(100 * q.mean()), "median_vs_bh": float(np.median(rel))}
            parts.append(f"{row[f'x{L}']['beats_pct']:6.0f}% / {row[f'x{L}']['liquidated_pct']:5.0f}%      ")
        res[aid] = row
        print(f"{aid:8} {row['x2']['windows']:8d} | " + " | ".join(parts))
    return res


# ------------------------------------------------------------------------------------------------ 4. long/short with a trend rule
def run_ls(flag, r, rf, L, mode):
    """flag: 1 = in uptrend, 0 = not. mode 'LF' (long / flat) or 'LS' (long / short). Weekly decision, next close, earning from the one after."""
    fin, bpy = financing(rf, r.index)
    rfd = rf_daily(rf, r.index)
    week_end = r.groupby(r.index.to_period("W-FRI")).tail(1).index
    f = flag.where(flag.index.isin(week_end)).ffill()
    e = (L * f) if mode == "LF" else (L * (2 * f - 1))
    pos = e.shift(2)
    valid = pos.notna()
    pos = pos.fillna(0.0)
    long_part, short_part = pos.clip(lower=0), (-pos).clip(lower=0)
    rf_bar = rfd * 252.0 / bpy
    cash = (1 - long_part.clip(upper=1)) * rf_bar + short_part * rf_bar                 # idle cash and the proceeds of a short earn the risk-free rate (generous to shorts)
    ret = pos * r + cash - (long_part - 1).clip(lower=0) * ((rfd * 252.0 + SPREAD) / bpy) - short_part * BORROW_FEE / bpy - pos.diff().abs().fillna(0.0) * COST
    return ret.clip(lower=-1.0).where(valid), bpy


def test_long_short(frames, rf):
    series = {a: df["Close"].pct_change().dropna() for a, df in frames.items()}
    for name, simple in world_indices().items():
        simple = simple.sort_index()
        simple = simple[~simple.index.duplicated()] + 0.02 / 252
        if len(simple) >= 12 * 252:
            series["^" + name.lstrip("^")] = simple
    print(f"\n4. A 'WHEN TO BUY AND SELL' RULE WITH LEVERAGE: 200-day trend rule on {len(series)} series (9 hub assets + world indices), against buying and holding")
    labels = [("LF x1", "LF", 1), ("LF x2", "LF", 2), ("LF x3", "LF", 3), ("LF x5", "LF", 5), ("LS x1", "LS", 1), ("LS x2", "LS", 2), ("LS x3", "LS", 3), ("LS x5", "LS", 5)]
    table = {l[0]: [] for l in labels}
    bh_rows = []
    for name, r in series.items():
        sg = signals(r)["SMA200"]
        ok = sg.dropna()
        if len(ok) < 5 * 250:
            continue
        first = ok.index[0] + pd.Timedelta(days=5)
        r2 = r.loc[first:]
        fin, bpy = financing(rf, r2.index)
        bh = summarize(r2, bpy)
        bh_rows.append(bh)
        for label, mode, L in labels:
            ret, bpy2 = run_ls(sg.loc[first:], r2, rf, L, mode)
            ret = ret.dropna()
            m = summarize(ret, bpy2)
            m["bh_cagr"], m["bh_dd"] = bh["cagr"], bh["max_dd"]
            m["name"] = name
            table[label].append(m)
    n = len(bh_rows)
    print(f"({n} series with at least 5 years after the 200-day warm-up; LF = long/flat, LS = long/short; financing risk-free + {SPREAD*100:.1f}%, shorts pay {BORROW_FEE*100:.0f}% borrow)")
    print(f"{'rule':7} {'beats BH CAGR':>14} {'lost money':>11} {'worse DD than BH':>17} {'median CAGR':>12} {'median maxDD':>13} {'median BH CAGR':>15} {'median BH maxDD':>16}")
    out = {}
    for label, _, _ in labels:
        rows = table[label]
        beats = 100 * np.mean([m["cagr"] > m["bh_cagr"] for m in rows])
        lost = 100 * np.mean([m["final"] < 1.0 for m in rows])
        worse = 100 * np.mean([abs(m["max_dd"]) > abs(m["bh_dd"]) for m in rows])
        out[label] = {"n": len(rows), "beats_bh_pct": float(beats), "lost_money_pct": float(lost), "worse_dd_pct": float(worse),
                      "median_cagr": float(np.median([m["cagr"] for m in rows])), "median_dd": float(np.median([m["max_dd"] for m in rows])),
                      "median_bh_cagr": float(np.median([m["bh_cagr"] for m in rows])), "median_bh_dd": float(np.median([m["bh_dd"] for m in rows]))}
        o = out[label]
        print(f"{label:7} {beats:13.0f}% {lost:10.0f}% {worse:16.0f}% {o['median_cagr']*100:11.1f}% {o['median_dd']*100:12.1f}% {o['median_bh_cagr']*100:14.1f}% {o['median_bh_dd']*100:15.1f}%")
    # the nine hub assets alone, long/short x2 and long/flat x2
    print("\n   the nine hub assets alone (CAGR / worst drawdown):")
    print(f"{'asset':8} {'buy&hold':>16} {'LF x2':>16} {'LS x1':>16} {'LS x2':>16} {'LS x3':>16} {'LS x5':>16}")
    hub = {}
    for a in frames:
        cells = []
        rowd = {}
        for label in ("LF x2", "LS x1", "LS x2", "LS x3", "LS x5"):
            m = next((x for x in table[label] if x["name"] == a), None)
            rowd[label] = m
        base = next((x for x in table["LF x2"] if x["name"] == a), None)
        if base is None:
            continue
        line = f"{a:8} {base['bh_cagr']*100:7.1f}% /{base['bh_dd']*100:6.0f}%"
        for label in ("LF x2", "LS x1", "LS x2", "LS x3", "LS x5"):
            m = rowd[label]
            line += f" {m['cagr']*100:7.1f}% /{m['max_dd']*100:6.0f}%"
        print(line)
        hub[a] = {k: ({"cagr": v["cagr"], "max_dd": v["max_dd"], "final": v["final"]} if v else None) for k, v in rowd.items()}
        hub[a]["bh"] = {"cagr": base["bh_cagr"], "max_dd": base["bh_dd"]}
    out["hub_assets"] = hub
    return out


def main():
    fac = french_factors()
    rf = fac["RF"].dropna()
    results = {}
    rows = test_claim(rf)
    results["claim"] = claim_table(rows)
    results["claim_rows"] = [{"name": r["name"], "kind": r["kind"], "years": r["years"], "bh_cagr": round(r["bh"]["cagr"], 4), "x2_cagr": round(r["x2"]["cagr"], 4),
                              "x2_final": round(r["x2"]["final"], 4), "x2_max_dd": round(r["x2"]["max_dd"], 4), "kelly": round(r["kelly"], 3)} for r in rows]
    # which are the series where 2x beats holding, by what kind of asset
    frames = hub_frames()
    results["assets"] = test_arithmetic_and_assets(frames, rf)
    results["fixed_margin"] = test_real_mechanics(frames, rf)
    results["long_short"] = test_long_short(frames, rf)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
    print("\nsaved", OUT)


if __name__ == "__main__":
    main()
