"""
Failed break at Fibonacci trend-extension levels (2026-11-09, the user's rule): price trades above a level and a DAILY close comes back
under it = a failed break -> SHORT, stop above the top of the attempt; mirrored for LONG (trades below a level, closes back above).
The user's NVDA example (levels = trend extension of Oct 2022 low 10.81 -> Mar 2024 high 97.40 from the Apr 2024 low 75.61, short
after the closes back under 230.26 in May and Oct 2026) held up: -4.7% then +22.8% open, one position at a time.

Mechanical version, everything causal:
  Levels    the trend-based extension the user draws: C + k * (B - A), k in LEVELS_K (the user's NVDA set). Drawn from WEEKLY swing
            points (fractal of n weeks each side, known n weeks after the swing): B = the latest swing high, C = the swing low after it,
            A = the lowest weekly low in the W weeks before B; valid when A < C < B (an up-trend). Mirrored for a down-trend (B = swing
            low, C = the swing high after it, A = the highest high in the W weeks before B, levels C - k * (A - B)). The more recent
            valid drawing is used; it is redrawn whenever the swing points change.
  Signal    per level, on daily bars: once the High goes above the level, the first daily close back under it is a SHORT signal
            (optionally only when price was above for at most `max_above` bars: a "failed" break, not a lost support); the stop is
            the highest High since it went above. Mirrored for LONG. Several levels on one day: the outermost; LONG and SHORT on the
            same day: no trade.
  Entry     at that daily close; one position per asset at a time.
  Exits     stop        hold until the stop (the user's "in a short from the previous two tops until now")
            next_level  stop, or take-profit at the next level in the trade's direction
            reverse     stop, or the close of the next opposite signal (then that signal is taken)
            bar21       stop, or close of the 21st bar (the app's horizon)
            Stops on daily highs / lows; a gap fills at the open.
  Setup     the user's (as scripts/research/fib_backtest.py): 4x auto-reduced to the highest leverage whose liquidation lies beyond the
            stop; margin = Settings 30% (crypto 10%) x trend sizing 1.5 with / 0.5 against the 200-day average at the entry close;
            Hyperliquid fee + slippage both sides; funding on longs per bar held; compounding per asset.

Years: each asset's picked permutation (core.year_splits.split_years); a trade belongs to the year it is entered. One variant for all
assets is picked on TRAIN years per direction mode; validation and test years are reported. Also reported, fixed in advance: "your rule"
(n = 4 weeks, W = 104 weeks, any time above, hold until the stop, both directions).
Pre-registered pass rule: the picked variant beats the app's KNN calls (same directions, same setup) on BOTH validation and test years
(summed log growth over the assets). The KNN's held-out numbers are optimistic (its permutation was picked on validation + test error).

Scoring: every position is marked to market at each close and each day's change of the account is credited to that day's year (a trade
held for years must not book later years to its entry year); the KNN side is scored the same way.

RESULT 2026-11-09 (14 assets, per-asset geometric average growth of $100; hold = 1x buy-and-hold over the same years):
                                         train     validation   test
  hold                                   $953.0    $315.9       $127.7
  KNN calls, long only                   $166.3    $178.6       $108.0
  KNN calls, both directions             $113.0    $191.5       $99.2
  your rule, long only (hold until stop) $637.5    $280.2       $120.7
  your rule, both directions             $101.4    $272.5       $110.8
  picked on train, both (n2 W52 max10 stop)  $477.4  $279.5     $109.7
  The pass rule is met by the hold-until-stop versions, but they are buy-and-hold in disguise: the long trades that never got
  stopped are SP500 from 1932, NVDA from 1999, BTC from 2012, ... still open (12 winners in 101 long trades, median hold 16 bars),
  and they still trail plain buy-and-hold on both held-out sets.
  Exits that take profits (next level, 21 bars, opposite signal; 36 variants per mode): no variant beats the KNN on both held-out sets.
  Best on train, long only (n2 W104 any-time next_level): validation $154.6 / test $121.1. Both directions picked on train: $24.7 / $27.6.
  SHORTS LOSE IN EVERY VERSION: 0 of 48 short-only variants end above $100 on both held-out sets (hold-until-stop: validation $64.8,
  test $84.7). On the user's own fixed NVDA levels (2024-05 drawing): 8 shorts since 2024, 7 stopped, 1 open winner (the current one).
  FAILS as a trading rule. Separate check the same day: NVDA's 2-week swing points since 2024-05 sit closer to the user's levels than
  2.5% of randomly shifted copies (3-week swings: 39%, chance level) - the levels attract turning points there, the mechanical
  failed-break trade does not make money across assets.

    python -m scripts.research.failed_break_test
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core import app_settings, gate_tuner                     # noqa: E402
from core.risk_limits import CLUSTERS                         # noqa: E402
from core.trade_costs import daily_funding_pct, get_costs     # noqa: E402
from scripts.research.fib_backtest import hold_score, roles_of, trend_side   # noqa: E402

OUT = ROOT / "scripts" / "research" / "_work" / "failed_break"
ROLES = ("train", "validation", "test")
LEVELS_K = np.array([-0.618, -0.382, 0, 0.236, 0.382, 0.5, 0.618, 1, 1.382, 1.618, 1.786, 2.618, 2.786, 3.272, 3.382, 3.786, 4.764])
GRID = {"n": [2, 4, 8], "W": [52, 104], "max_above": [10, None], "exit": ["stop", "next_level", "reverse", "bar21"]}
YOUR_RULE = {"n": 4, "W": 104, "max_above": None, "exit": "stop"}
MODES = ("both", "long", "short")


# ------------------------------------------------------------------------------------------------------------------- levels
def level_sets(dates: pd.Series, h: np.ndarray, l: np.ndarray, n: int, W: int) -> list:
    """[(first daily index the drawing is usable, levels array, +1 up / -1 down, description, C, leg)], in time order;
    level k = C + k * leg (leg = B - A, negative for a down-trend drawing)."""
    wk = pd.to_datetime(dates).dt.to_period("W-FRI")
    g = pd.DataFrame({"wk": wk, "h": h, "l": l, "i": np.arange(len(h))}).groupby("wk", sort=True)
    WH, WL, last_i = g["h"].max().to_numpy(), g["l"].min().to_numpy(), g["i"].max().to_numpy()
    wk_lbl = [str(p.end_time.date()) for p in g["h"].max().index]
    NW = len(WH)
    hi = pd.Series(WH).rolling(2 * n + 1, center=True).max().to_numpy() == WH
    lo = pd.Series(WL).rolling(2 * n + 1, center=True).min().to_numpy() == WL
    piv, events, current = [], [], None
    for tw in range(2 * n, NW):
        i = tw - n
        changed = False
        for typ, flag, price in ((-1, lo[i], WL[i]), (1, hi[i], WH[i])):
            if not flag or (piv and piv[-1][1] == i):
                continue
            if piv and piv[-1][0] == typ:
                if (typ == 1 and price > piv[-1][2]) or (typ == -1 and price < piv[-1][2]):
                    piv[-1] = [typ, i, price]
                    changed = True
            else:
                piv.append([typ, i, price])
                changed = True
        if not changed:
            continue
        best = None
        for d in (1, -1):                   # up: high B then low C; down: low B then high C
            for k in range(len(piv) - 1, 0, -1):
                if piv[k][0] == -d and piv[k - 1][0] == d:
                    (_, iB, B), (_, iC, C) = piv[k - 1], piv[k]
                    if iB == 0:
                        break
                    if d == 1:
                        A = WL[max(0, iB - W):iB].min()
                        ok = A < C < B
                        lv = C + LEVELS_K * (B - A)
                    else:
                        A = WH[max(0, iB - W):iB].max()
                        ok = B < C < A
                        lv = C - LEVELS_K * (A - B)
                    if ok and (best is None or iC > best[0]):
                        best = (iC, d, np.sort(lv[lv > 0]), f"{'up' if d == 1 else 'down'} A {A:.4g} B {B:.4g} ({wk_lbl[iB]}) "
                                                             f"C {C:.4g} ({wk_lbl[iC]})", C, B - A)
                    break
        if best is not None and (current is None or best[3] != current):
            current = best[3]
            events.append((int(last_i[tw]) + 1, best[2], best[1], best[3], best[4], best[5]))   # + 0-level C, signed leg B - A
    return events


def signals(c: np.ndarray, h: np.ndarray, l: np.ndarray, events: list, max_above) -> list:
    """[(t, dir, level, stop, levels)]: failed breaks at the close of bar t."""
    N, out, ev, levels = len(c), [], 0, None
    cap = np.inf if max_above is None else max_above
    for t in range(N):
        while ev < len(events) and events[ev][0] <= t:
            levels = events[ev][1]
            m = len(levels)
            prev = c[t - 1] if t >= 1 else c[t]
            above = prev > levels                     # price already above a fresh level: an old excursion, not a new attempt
            top = np.where(above, h[t - 1] if t >= 1 else h[t], 0.0)
            cnt_a = np.where(above, np.inf, 0.0)
            below = prev < levels
            bot = np.where(below, l[t - 1] if t >= 1 else l[t], np.inf)
            cnt_b = np.where(below, np.inf, 0.0)
            ev += 1
        if levels is None:
            continue
        shorts, longs = [], []
        for j in range(m):
            Lv = levels[j]
            if not above[j] and h[t] > Lv:
                above[j], top[j], cnt_a[j] = True, h[t], 0
            elif above[j]:
                top[j] = max(top[j], h[t])
                cnt_a[j] += 1
            if above[j] and c[t] < Lv:
                if cnt_a[j] <= cap:
                    shorts.append((Lv, top[j]))
                above[j] = False
            if not below[j] and l[t] < Lv:
                below[j], bot[j], cnt_b[j] = True, l[t], 0
            elif below[j]:
                bot[j] = min(bot[j], l[t])
                cnt_b[j] += 1
            if below[j] and c[t] > Lv:
                if cnt_b[j] <= cap:
                    longs.append((Lv, bot[j]))
                below[j] = False
        if shorts and not longs:
            Lv, stop = max(shorts)
            out.append((t, -1, Lv, stop, levels))
        elif longs and not shorts:
            Lv, stop = min(longs)
            out.append((t, 1, Lv, stop, levels))
    return out


# ------------------------------------------------------------------------------------------------------------------- trades
def run(px: dict, sigs: list, exit_rule: str, mode: str, ctx: dict) -> list:
    """[(entry_bar, dir, net %, leverage, exit_bar, entry, exit_price, why)]"""
    o, h, l, c = px["o"], px["h"], px["l"], px["c"]
    N = len(c)
    st = np.array([s[0] for s in sigs], int)
    sd = np.array([s[1] for s in sigs], int)
    trades, busy = [], -1
    for idx, (t, d, Lv, stop, levels) in enumerate(sigs):
        if t <= busy or t >= N - 1 or (mode == "long" and d < 0) or (mode == "short" and d > 0):
            continue
        e = c[t]
        tp = None
        if exit_rule == "next_level":
            nxt = levels[levels < e] if d < 0 else levels[levels > e]
            tp = (nxt.max() if d < 0 else nxt.min()) if len(nxt) else None
        last = min(t + 21, N - 1) if exit_rule == "bar21" else N - 1
        opp_t = None
        if exit_rule == "reverse":
            later = np.flatnonzero((st > t) & (sd == -d))
            if len(later):
                opp_t = int(st[later[0]])
                last = min(last, opp_t)
        lev = gate_tuner._max_safe_leverage(stop / e - 1, d, ctx["lev"])
        x, px_out, why = last, c[last], "end" if last == N - 1 else ("opposite" if last == opp_t else "time")
        for k in range(t + 1, last + 1):
            if (d == 1 and l[k] <= stop) or (d == -1 and h[k] >= stop):
                x, px_out, why = k, (min(o[k], stop) if d == 1 else max(o[k], stop)), "stop"
                break
            if tp is not None and ((d == 1 and h[k] >= tp) or (d == -1 and l[k] <= tp)):
                x, px_out, why = k, (max(o[k], tp) if d == 1 else min(o[k], tp)), "target"
                break
        move = d * (px_out / e - 1) * 100
        net = move - 2 * ctx["side_cost"] - (ctx["fund"] * (x - t) if d == 1 else 0.0)
        trades.append((t, d, net, lev, x, e, px_out, why))
        busy = x - 1 if (why == "opposite" and mode == "both") else x       # reverse: the opposite signal is taken next
    return trades


def mtm_add(out: dict, role: np.ndarray, c: np.ndarray, t: int, x: int, d: int, e: float, net: float, f: float,
            side_cost: float, fund: float) -> None:
    """Mark a trade to market at every close and credit each bar's log change of the account to THAT bar's year role (a position
    held for years must not book later years' gains to the year it was entered). The changes add up to the trade's own log growth."""
    prev = 1.0
    for k in range(t, x + 1):
        if k == x:
            v = 1.0 + f * net / 100.0
        else:
            mv = d * (c[k] / e - 1) * 100 - side_cost - (fund * (k - t) if d == 1 else 0.0)
            v = 1.0 + f * mv / 100.0
        v = max(v, 1e-9)
        out[role[k]]["log_growth"] += np.log(v / prev)
        prev = v


def score(trades: list, px: dict, ctx: dict) -> dict:
    out = {r: {"log_growth": 0.0, "trades": 0, "wins": 0} for r in ROLES}
    for t, d, net, lev, x, e, *_ in trades:
        side = px["trend"][t]
        mult = 1.0 if (side == 0 or not ctx["trend_sizing"]) else (ctx["up"] if side == d else ctx["down"])
        mtm_add(out, px["role"], px["c"], t, x, d, e, net, ctx["margin"] * mult * lev, ctx["side_cost"], ctx["fund"])
        r = px["role"][t]
        out[r]["trades"] += 1
        out[r]["wins"] += int(net > 0)
    return out


def knn_score(asset: str, s: dict, ctx: dict, mode: str, px: dict) -> dict:
    p = gate_tuner.prepare(asset, caps=[0.0], leverage=int(s["default_leverage"]))
    base = gate_tuner.base_params(s)
    gate_on = np.asarray(base["conf_gate_by_regime"], bool)
    reg = np.clip(p["regime"], 1, 3) - 1
    elig = (p["active"] | ~gate_on[reg]) & (p["rr"] >= base["min_rr"] - 1e-12) & (p["agree"] >= base["min_agree"])
    if mode == "long":
        elig &= p["dir"] > 0
    elif mode == "short":
        elig &= p["dir"] < 0
    # The same price rows as px (both from gate_tuner._prices). The running hub can rewrite the still-forming last bar (crypto) between
    # the two reads, so that bar is not compared; the KNN's closes are used for its own trades.
    c = p["close"]
    nn = min(len(c), len(px["c"]))
    assert np.allclose(c[:nn - 1], px["c"][:nn - 1]), f"{asset}: price rows differ between the two reads"
    if len(px["role"]) < len(c):
        raise RuntimeError(f"{asset}: a bar was added between the two reads; run again")
    side = trend_side(c)
    out = {r: {"log_growth": 0.0, "trades": 0, "wins": 0} for r in ROLES}
    ex, net, j, lev, d = p["exit"][0], p["net"][0], p["j"], p["lev"], p["dir"]
    busy = -1
    for i in np.flatnonzero(elig):
        if j[i] < busy:
            continue
        sdd = side[j[i]]
        mult = 1.0 if (sdd == 0 or not ctx["trend_sizing"]) else (ctx["up"] if sdd == d[i] else ctx["down"])
        mtm_add(out, px["role"], c, int(j[i]), int(ex[i]), int(d[i]), c[j[i]], net[i], ctx["margin"] * mult * lev[i],
                ctx["side_cost"], ctx["fund"])
        r = px["role"][j[i]]
        out[r]["trades"] += 1
        out[r]["wins"] += int(net[i] > 0)
        busy = ex[i]
    return out


def load_px(asset: str) -> dict:
    df = gate_tuner._prices(asset, gate_tuner.DATA_DIR)
    px = {"o": df["Open"].to_numpy(float), "h": df["High"].to_numpy(float), "l": df["Low"].to_numpy(float),
          "c": df["Close"].to_numpy(float), "dates": df["d"].to_numpy()}
    px["trend"] = trend_side(px["c"])
    px["role"] = roles_of(px["dates"], asset)
    return px


def context(asset: str, s: dict, costs: dict) -> dict:
    return {"lev": int(s["default_leverage"]), "side_cost": costs["fee_pct_per_side"] + costs["slippage_pct_per_side"],
            "fund": daily_funding_pct(asset),
            "margin": (s["crypto_margin_pct_per_trade"] if asset in CLUSTERS["crypto"] else s["margin_pct_per_trade"]) / 100,
            "trend_sizing": bool(s["trend_sizing_enabled"]), "up": float(s["trend_size_up"]), "down": float(s["trend_size_down"])}


# --------------------------------------------------------------------------------------------------------------------- main
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    s = app_settings.load()
    costs = get_costs()
    variants = [dict(zip(GRID, vals)) for vals in itertools.product(*GRID.values())]
    vkey = lambda v: f"n{v['n']}_W{v['W']}_max{v['max_above']}_{v['exit']}"   # noqa: E731
    res = {m: {vkey(v): {} for v in variants} for m in MODES}
    knn = {m: {} for m in MODES}
    hold = {}
    assets = app_settings.asset_ids()
    for a in assets:
        px = load_px(a)
        ctx = context(a, s, costs)
        cache = {}
        for v in variants:
            key = (v["n"], v["W"], v["max_above"])
            if key not in cache:
                ev = level_sets(pd.Series(px["dates"]), px["h"], px["l"], v["n"], v["W"])
                cache[key] = signals(px["c"], px["h"], px["l"], ev, v["max_above"])
            for m in MODES:
                res[m][vkey(v)][a] = score(run(px, cache[key], v["exit"], m, ctx), px, ctx)
        for m in MODES:
            knn[m][a] = knn_score(a, s, ctx, m, px)
        hold[a] = hold_score(px)
        print(f"{a}: {len(px['c'])} bars, signals per (n, W, max_above): {[len(x) for x in cache.values()]}", flush=True)

    def total(per: dict, r: str) -> float:
        return float(sum(per[a][r]["log_growth"] for a in per))

    def summ(per: dict) -> dict:
        return {r: {"avg_from_100": round(100 * float(np.exp(total(per, r) / len(assets))), 1),
                    "trades": int(sum(per[a][r]["trades"] for a in per)),
                    "win_pct": round(100 * sum(per[a][r]["wins"] for a in per) / max(1, sum(per[a][r]["trades"] for a in per)), 1)}
                for r in ROLES}

    verdict = {"assets": assets, "hold": {r: round(100 * float(np.exp(sum(hold[a][r] for a in assets) / len(assets))), 1) for r in ROLES}}
    rows = []
    for m in MODES:
        best = max(res[m], key=lambda k: total(res[m][k], "train"))
        yr = vkey(YOUR_RULE)
        verdict[m] = {"picked_variant": best, "picked": summ(res[m][best]), "your_rule": summ(res[m][yr]), "knn": summ(knn[m]),
                      "picked_beats_knn": bool(all(total(res[m][best], r) > total(knn[m], r) for r in ("validation", "test"))),
                      "your_rule_beats_knn": bool(all(total(res[m][yr], r) > total(knn[m], r) for r in ("validation", "test"))),
                      "variants_beating_knn_on_val_and_test": int(sum(
                          all(total(res[m][k], r) > total(knn[m], r) for r in ("validation", "test")) for k in res[m])),
                      "variants_above_100_on_val_and_test": int(sum(
                          all(total(res[m][k], r) > 0 for r in ("validation", "test")) for k in res[m]))}
        for a in assets:
            row = {"mode": m, "asset": a}
            for name, per in (("picked", res[m][best]), ("your_rule", res[m][yr]), ("knn", knn[m])):
                for r in ("validation", "test"):
                    row[f"{name}_{r}"] = round(100 * float(np.exp(per[a][r]["log_growth"])), 1)
                    row[f"{name}_{r}_trades"] = per[a][r]["trades"]
            for r in ("validation", "test"):
                row[f"hold_{r}"] = round(100 * float(np.exp(hold[a][r])), 1)
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "per_asset.csv", index=False)
    pd.DataFrame([{"mode": m, "variant": k, **{f"{r}_avg_from_100": summ(res[m][k])[r]["avg_from_100"] for r in ROLES}}
                  for m in MODES for k in res[m]]).to_csv(OUT / "grid.csv", index=False)
    (OUT / "verdict.json").write_text(json.dumps(verdict, indent=2, default=str), encoding="utf-8")
    print(json.dumps(verdict, indent=2, default=str))


if __name__ == "__main__":
    main()
