# Verification (2026-10-01, night): re-compute "the tools' direction on the 0.25/2.0 bracket: 79% winners, -0.37% per trade, always-long better"
# with an INDEPENDENT trade-by-trade loop (not the vectorised code in bracket_longshort_test.py), break it down, and export every trade.
# Run from the repo root:  python scripts/research/verify_tools_brackets.py
#   writes scripts/research/_work/tools_trades_0.25_2.0.csv  (one row per trade: asset, date, the four votes, direction, prices, outcome, result)
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "research"))
sys.path.insert(0, str(ROOT / "scripts" / "research" / "global_nn"))

import numpy as np                    # noqa: E402
import pandas as pd                   # noqa: E402

import all_tools_longshort_test as AT                     # noqa: E402
from bracket_longshort_test import entries_for, load, prepare   # noqa: E402  (data loading and the entry calendar only)
from core.timesfm_backtest import ASSETS                  # noqa: E402

K_TP, K_SL, H = 0.25, 2.0, 21
FEE_SLIP_RT = 2 * (0.05 + 0.03) / 100.0      # 0.05% fee + 0.03% slippage, each side
FUND_DAY = 0.03 / 100.0                      # funding per calendar day, longs only (as in the app)
OUT_CSV = ROOT / "scripts" / "research" / "_work" / "tools_trades_0.25_2.0.csv"


def one_trade(d, i, direction):
    """Plain loop: enter at the close of bar i, walk forward bar by bar."""
    p0, s = d["C"][i], d["sig"][i]
    if direction == 1:
        tp, sl = p0 * (1 + K_TP * s), p0 * (1 - K_SL * s)
    else:
        tp, sl = p0 * (1 - K_TP * s), p0 * (1 + K_SL * s)
    for j in range(1, H + 1):
        o, hi, lo = d["O"][i + j], d["H"][i + j], d["L"][i + j]
        if direction == 1:
            stop, target = lo <= sl, hi >= tp
        else:
            stop, target = hi >= sl, lo <= tp
        if stop:                                  # checked first: if both are touched in one bar, the stop is assumed first
            px = (min(sl, o) if direction == 1 else max(sl, o))
            return "stop", j, px, tp, sl
        if target:
            px = (max(tp, o) if direction == 1 else min(tp, o))
            return "target", j, px, tp, sl
    return "expired", H, d["C"][i + H], tp, sl


def main():
    rets = AT.calendar_returns()
    sig = AT.raw_signals(rets)
    rows = []
    for a in ASSETS:
        d = prepare(load(a), a)
        votes = AT.weekly_votes(sig[a], rets[a])
        score = AT.combine(votes)[0].dropna()
        pos = entries_for(d, weekly=True, since=score.index[0])
        for i in pos:
            day = d["idx"][i]
            sc = score.get(day, np.nan)
            if not np.isfinite(sc) or sc == 0:
                continue
            direction = 1 if sc > 0 else -1
            v = votes.loc[day] if day in votes.index else pd.Series(dtype=float)
            for side, label in ((direction, "tools"), (1, "always_long")):
                outcome, held, px, tp, sl = one_trade(d, i, side)
                gross = side * (px / d["C"][i] - 1)
                cal = 1.0 if a in ("BTC", "ETH") else 7.0 / 5.0
                net = gross - FEE_SLIP_RT - (FUND_DAY * held * cal if side == 1 else 0.0)
                rows.append({"strategy": label, "asset": a, "date": day.date(), "vote_ctx": v.get("ctx"), "vote_nn": v.get("nn"), "vote_tfm": v.get("tfm"),
                             "vote_knn": v.get("knn"), "score": round(float(sc), 3), "direction": "LONG" if side == 1 else "SHORT",
                             "entry": round(float(d["C"][i]), 4), "target": round(float(tp), 4), "stop": round(float(sl), 4), "outcome": outcome,
                             "bars_held": int(held), "exit": round(float(px), 4), "result_pct": round(float(net * 100), 3)})
    df = pd.DataFrame(rows)
    tools = df[df["strategy"] == "tools"]
    along = df[df["strategy"] == "always_long"]

    def show(label, t):
        w = t[t["result_pct"] > 0]
        l = t[t["result_pct"] <= 0]
        print(f"{label:32} trades {len(t):5d} | winners {len(w)/len(t)*100:5.1f}% avg {w['result_pct'].mean():+6.2f}% | losers {len(l)/len(t)*100:5.1f}% avg {l['result_pct'].mean():+7.2f}% "
              f"| target {(t['outcome']=='target').mean()*100:5.1f}% stop {(t['outcome']=='stop').mean()*100:4.1f}% expired {(t['outcome']=='expired').mean()*100:4.1f}% | per trade {t['result_pct'].mean():+6.2f}%  sum {t['result_pct'].sum():+9.1f}%")

    print("0.25 sigma target / 2 sigma stop, weekly entries, independent loop:")
    show("tools' direction", tools)
    show("  of which the tools said LONG", tools[tools["direction"] == "LONG"])
    show("  of which the tools said SHORT", tools[tools["direction"] == "SHORT"])
    show("always long, same entries", along)
    show("  always long, on the tools' LONG weeks", along[tools["direction"].values == "LONG"])
    show("  always long, on the tools' SHORT weeks", along[tools["direction"].values == "SHORT"])

    ref = json.loads((ROOT / "scripts" / "research" / "_work" / "bracket_longshort.json").read_text())["tools"]["0.25/2.0"]
    print(f"\ncross-check against the vectorised run: trades {ref['n']} vs {len(tools)}, winners {ref['win_pct']:.1f}% vs {(tools['result_pct']>0).mean()*100:.1f}%, "
          f"per trade {ref['expectancy']:+.2f}% vs {tools['result_pct'].mean():+.2f}%, always long {ref['always_long']:+.2f}% vs {along['result_pct'].mean():+.2f}%")

    print("\nby asset (tools' direction): trades, share LONG, winners, per trade | always long per trade")
    for a in ASSETS:
        t = tools[tools["asset"] == a]
        if t.empty:
            continue
        al = along[along["asset"] == a]
        print(f"  {a:8} {len(t):4d}  long {(t['direction']=='LONG').mean()*100:4.0f}%  winners {(t['result_pct']>0).mean()*100:4.0f}%  per trade {t['result_pct'].mean():+6.2f}% | always long {al['result_pct'].mean():+6.2f}%")

    print("\nthe ten worst tools' trades:")
    print(tools.nsmallest(10, "result_pct")[["asset", "date", "direction", "entry", "target", "stop", "outcome", "bars_held", "exit", "result_pct"]].to_string(index=False))
    print("\nten typical winners (the median winner and its neighbours):")
    w = tools[tools["result_pct"] > 0].sort_values("result_pct")
    mid = len(w) // 2
    print(w.iloc[mid - 5: mid + 5][["asset", "date", "direction", "entry", "target", "stop", "outcome", "bars_held", "exit", "result_pct"]].to_string(index=False))

    # ---- per asset: the tools used to SHORT (long/short) or only to STAND ASIDE (long/flat), against always long on the same weeks
    print("\nper asset, sum of trade results over the period (one position per week):  always long | tools long/short | tools long/flat (stand aside when SHORT)")
    rng = np.random.default_rng(3)
    tot = {"always": 0.0, "ls": 0.0, "lf": 0.0}
    per = []
    for a in ASSETS:
        t = tools[tools["asset"] == a]
        if t.empty:
            continue
        al = along[along["asset"] == a]
        is_long = (t["direction"] == "LONG").values
        s_always, s_ls, s_lf = al["result_pct"].sum(), t["result_pct"].sum(), al["result_pct"].values[is_long].sum()
        tot["always"] += s_always
        tot["ls"] += s_ls
        tot["lf"] += s_lf
        alv = al["result_pct"].values                       # null for "stand aside": the same number of weeks set aside, chosen at random
        k = int((~is_long).sum())
        null = np.array([alv.sum() - alv[rng.choice(len(alv), k, replace=False)].sum() for _ in range(2000)])
        pct = float((null < s_lf).mean() * 100)
        per.append((a, s_always, s_ls, s_lf, pct))
        print(f"  {a:8} {s_always:+9.1f}% | {s_ls:+9.1f}% | {s_lf:+9.1f}%   (standing aside on the tools' SHORT weeks beats {pct:3.0f}% of random choices of the same number of weeks)")
    print(f"  {'total':8} {tot['always']:+9.1f}% | {tot['ls']:+9.1f}% | {tot['lf']:+9.1f}%")
    pooled_null = []
    for _ in range(2000):
        sm = 0.0
        for a in ASSETS:
            t = tools[tools["asset"] == a]
            if t.empty:
                continue
            alv = along[along["asset"] == a]["result_pct"].values
            k = int((t["direction"] != "LONG").sum())
            sm += alv.sum() - alv[rng.choice(len(alv), k, replace=False)].sum()
        pooled_null.append(sm)
    pooled_null = np.array(pooled_null)
    print(f"  pooled: standing aside on the tools' SHORT weeks gave {tot['lf']:+.1f}%; random weeks of the same number gave a median {np.median(pooled_null):+.1f}% "
          f"(5-95%: {np.percentile(pooled_null, 5):+.1f} to {np.percentile(pooled_null, 95):+.1f}) -> beats {(pooled_null < tot['lf']).mean() * 100:.0f}% of them")
    lf_x = sum(p[3] for p in per if p[0] != "MSTR")
    al_x = sum(p[1] for p in per if p[0] != "MSTR")
    print(f"  without MSTR: always long {al_x:+.1f}%, tools long/flat {lf_x:+.1f}%")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print("\nsaved every trade (the tools' direction and always long, same weeks) to", OUT_CSV)


if __name__ == "__main__":
    main()
