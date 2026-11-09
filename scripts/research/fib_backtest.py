"""
Fibonacci retracement / extension trading vs the app's KNN calls (2026-11-09, user request: "test fibonacci").

The user trades Fibonacci by eye (swing highs / lows from a fractal indicator, retracement levels of the last swing, extension levels as
targets, no fixed rules). A by-eye method cannot be replayed, so this tests a mechanical version of it - drawn only with what was known at
each bar (a swing point counts only once its fractal is confirmed, n bars after it):

  Leg       the last two confirmed swing points: swing low A then swing high B = an up leg (high A then low B = a down leg).
            Swing high: the bar's High is the highest of the n bars on each side (fractal size n); swing low likewise on Lows.
  Entry     limit order at the retracement level E = B - r_entry * (B - A) (up leg; mirrored for a down leg), placed on the bar after B
            is confirmed and kept until the next swing point is confirmed. If the bar opens past E (but not past the stop) it fills at the
            open. If it opens past the stop, or trades past B (a new high / low: the leg gets redrawn), the setup is dropped; it is also
            dropped when price already passed the stop between B and B's confirmation.
  Stop      the retracement level S = B - r_stop * (B - A) (r_stop = 1.0 is swing A itself).
  Target    the extension T = A + k * (B - A) (k = 1.0 is a retest of B).
  Trend     optional: an up leg counts only when B is above the previous swing high (higher high); a down leg only below the previous low.

The user's setup, the same for both systems (as scripts/research/trend_filter_test.py): stop first, then target, on daily highs / lows
(a gap fills at the open; on the fill bar the stop is checked, the target is not); else close of the 21st bar after the entry;
Hyperliquid fee + slippage both sides, funding on longs (core/trade_costs.py); 4x leverage, auto-reduced to the highest leverage whose
liquidation lies beyond the stop; margin = Settings 30% of capital (crypto 10%) x trend sizing 1.5 with / 0.5 against the 200-day average
of closes up to the bar before the entry; one position per asset at a time; compounding per asset.
The KNN side is the app's own calls replayed by core/gate_tuner.prepare (the bracket the card uses since 2026-11-09: P95 / P5 of the 6
slower KNNs at bar 21, global gates from Settings: confidence check, min R:R, 6-of-7 agreement, no take-profit cap).

Years: each asset's picked permutation (core.year_splits.split_years). The Fibonacci variant (one rule for all assets) is picked on TRAIN
years only (highest summed log growth over the assets); validation and test years are reported. The KNN permutation was itself picked on
validation + test error, so its held-out numbers are optimistic: the comparison is tilted in the KNN's favour.

Pre-registered pass rule: Fibonacci beats the KNN, for the same directions, only if its summed log growth over the assets is higher on BOTH
the validation and the test years. Also reported: a textbook variant fixed before running (n = 10, entry 0.618, stop at swing A, target
1.618, trend confirmation), and buy-and-hold (1x) over the same years.

RESULT 2026-11-09 (14 assets, per-asset geometric average growth of $100; LONG only = the app's current shorts-off setting):
  Fibonacci, picked on train years (n=20, entry 0.5, stop at swing A, target 1.618, trend confirmation):
      train $105.0 (287 trades) | validation $107.1 (82) | test $106.6 (49)
  Fibonacci textbook (fixed in advance):      train $89.4 (441) | validation $112.0 (97) | test $96.8 (81)
  KNN calls, same sizing and costs:            train $181.4 (1906) | validation $166.1 (478) | test $106.5 (332)
  Buy-and-hold 1x, same years:                 train $953.5 | validation $315.9 | test $127.7
  Both directions: Fibonacci validation $103.0 / test $99.7; KNN $172.8 / $101.0.
  FAILS the pass rule: Fibonacci does not beat the KNN on validation years (ties it on test), and none of the 108 variants beats it on
  both. 54 of 108 LONG variants end above $100 on both held-out sets; median variant validation $104.7, test $100.1. Neither system
  comes near buy-and-hold. This is a mechanical version: it says nothing about the user's own by-eye Fibonacci trading.

    python -m scripts.research.fib_backtest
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
from core.year_splits import split_years                      # noqa: E402

OUT = ROOT / "scripts" / "research" / "_work" / "fib"
H = 21
ROLES = ("train", "validation", "test")
GRID = {"n": [5, 10, 20], "r_entry": [0.382, 0.5, 0.618], "r_stop": [0.786, 1.0], "k": [1.0, 1.272, 1.618], "trend": [False, True]}
TEXTBOOK = {"n": 10, "r_entry": 0.618, "r_stop": 1.0, "k": 1.618, "trend": True}


# ----------------------------------------------------------------------------------------------------------------------- helpers
def trend_side(close: np.ndarray) -> np.ndarray:
    """+1 / -1 when the close is above / below its 200-day average (closes up to and including that bar), 0 before 200 bars."""
    sma = pd.Series(close).rolling(200).mean().to_numpy()
    return np.where(np.isfinite(sma), np.sign(close - sma), 0).astype(int)


def roles_of(dates: np.ndarray, asset: str) -> np.ndarray:
    yrs = split_years(asset)
    y = pd.to_datetime(pd.Series(dates)).dt.year.to_numpy()
    return np.where(np.isin(y, yrs["test"]), "test", np.where(np.isin(y, yrs["validation"]), "validation", "train"))


def legs(h: np.ndarray, l: np.ndarray, n: int) -> list:
    """Confirmed legs in time order: (t_confirm, dir, A, B, prev_same_side_extreme). dir +1 = low A -> high B."""
    N = len(h)
    hi = pd.Series(h).rolling(2 * n + 1, center=True).max().to_numpy() == h
    lo = pd.Series(l).rolling(2 * n + 1, center=True).min().to_numpy() == l
    piv = []                                 # alternating [type(+1 high / -1 low), index, price]
    out = []
    for t in range(2 * n, N):
        i = t - n                            # the bar whose fractal is confirmed at the close of bar t
        changed = False
        for typ, flag, price in ((-1, lo[i], l[i]), (1, hi[i], h[i])):
            if not flag:
                continue
            if piv and piv[-1][1] == i:
                continue                     # outside bar: keep the first swing point found on it
            if piv and piv[-1][0] == typ:
                if (typ == 1 and price > piv[-1][2]) or (typ == -1 and price < piv[-1][2]):
                    piv[-1] = [typ, i, price]
                    changed = True
            else:
                piv.append([typ, i, price])
                changed = True
        if changed and len(piv) >= 2:
            a, b = piv[-2], piv[-1]
            prev = piv[-3][2] if len(piv) >= 3 else np.nan      # the previous swing on B's side
            d = 1 if b[0] == 1 else -1
            if (d == 1 and b[2] > a[2]) or (d == -1 and b[2] < a[2]):
                out.append((t, d, a[2], b[2], prev, b[1]))
    return out


def simulate(px: dict, lg: list, v: dict, longs_only: bool, ctx: dict) -> list:
    """Trades of one Fibonacci variant: (entry_bar, dir, net %, leverage, exit_bar)."""
    o, h, l, c = px["o"], px["h"], px["l"], px["c"]
    N = len(c)
    trades, busy = [], -1
    for e_i, (t, d, A, B, prev, ib) in enumerate(lg):
        if longs_only and d < 0:
            continue
        if v["trend"] and not (np.isfinite(prev) and ((d == 1 and B > prev) or (d == -1 and B < prev))):
            continue
        leg = B - A                                              # negative for a down leg
        E, S, T = B - v["r_entry"] * leg, B - v["r_stop"] * leg, A + v["k"] * leg
        if T <= 0 or S <= 0:
            continue
        # Already past the stop between swing point B and its confirmation: the setup broke before it could be drawn.
        if (d == 1 and l[ib + 1:t + 1].min(initial=np.inf) <= S) or (d == -1 and h[ib + 1:t + 1].max(initial=-np.inf) >= S):
            continue
        t_end = lg[e_i + 1][0] if e_i + 1 < len(lg) else N - 1   # the order lives until the next swing point is confirmed
        k0 = max(t + 1, busy + 1)
        fill, entry = -1, np.nan
        for k in range(k0, min(t_end, N - 2) + 1):
            if (d == 1 and o[k] <= S) or (d == -1 and o[k] >= S):
                break                                            # opened past the stop: setup dropped
            if (d == 1 and h[k] > B) or (d == -1 and l[k] < B):
                break                                            # a new extreme past B: the leg is redrawn at the next swing point
            if d == 1 and l[k] <= E:
                fill, entry = k, min(o[k], E)
                break
            if d == -1 and h[k] >= E:
                fill, entry = k, max(o[k], E)
                break
        if fill < 0:
            continue
        stop_frac = S / entry - 1
        lev = gate_tuner._max_safe_leverage(stop_frac, d, ctx["lev"])
        last = min(fill + H, N - 1)
        x, move = last, d * (c[last] / entry - 1) * 100
        if (d == 1 and l[fill] <= S) or (d == -1 and h[fill] >= S):
            x, move = fill, d * (S / entry - 1) * 100            # stop on the fill bar (target not counted there)
        else:
            for k in range(fill + 1, last + 1):
                if d == 1:
                    if l[k] <= S:
                        x, move = k, (min(o[k], S) / entry - 1) * 100
                        break
                    if h[k] >= T:
                        x, move = k, (max(o[k], T) / entry - 1) * 100
                        break
                else:
                    if h[k] >= S:
                        x, move = k, -(max(o[k], S) / entry - 1) * 100
                        break
                    if l[k] <= T:
                        x, move = k, -(min(o[k], T) / entry - 1) * 100
                        break
        net = move - 2 * ctx["side_cost"] - (ctx["fund"] * (x - fill) if d == 1 else 0.0)
        trades.append((fill, d, net, lev, x))
        busy = x
    return trades


def score(trades: list, px: dict, ctx: dict) -> dict:
    """Summed log growth, trades and wins per year role; margin from Settings x trend sizing at the bar before the entry."""
    out = {r: {"log_growth": 0.0, "trades": 0, "wins": 0} for r in ROLES}
    for fill, d, net, lev, _x in trades:
        side = px["trend"][fill - 1] if fill >= 1 else 0
        mult = 1.0 if (side == 0 or not ctx["trend_sizing"]) else (ctx["up"] if side == d else ctx["down"])
        r = px["role"][fill]
        out[r]["log_growth"] += np.log(max(1.0 + ctx["margin"] * mult * lev * net / 100.0, 1e-9))
        out[r]["trades"] += 1
        out[r]["wins"] += int(net > 0)
    return out


def knn_score(asset: str, s: dict, ctx: dict, longs_only: bool) -> dict:
    p = gate_tuner.prepare(asset, caps=[0.0], leverage=int(s["default_leverage"]))
    base = gate_tuner.base_params(s)
    gate_on = np.asarray(base["conf_gate_by_regime"], bool)
    reg = np.clip(p["regime"], 1, 3) - 1
    elig = (p["active"] | ~gate_on[reg]) & (p["rr"] >= base["min_rr"] - 1e-12) & (p["agree"] >= base["min_agree"])
    if longs_only:
        elig &= p["dir"] > 0
    side = trend_side(p["close"])
    role = roles_of(p["dates"], asset)
    out = {r: {"log_growth": 0.0, "trades": 0, "wins": 0} for r in ROLES}
    ex, net, j, lev, d = p["exit"][0], p["net"][0], p["j"], p["lev"], p["dir"]
    busy = -1
    for i in np.flatnonzero(elig):
        if j[i] < busy:
            continue
        sd = side[j[i]]
        mult = 1.0 if (sd == 0 or not ctx["trend_sizing"]) else (ctx["up"] if sd == d[i] else ctx["down"])
        out[role[i]]["log_growth"] += np.log(max(1.0 + ctx["margin"] * mult * lev[i] * net[i] / 100.0, 1e-9))
        out[role[i]]["trades"] += 1
        out[role[i]]["wins"] += int(net[i] > 0)
        busy = ex[i]
    return out


def hold_score(px: dict) -> dict:
    """Buy-and-hold (1x, no costs) over the years of each role: the product of those calendar years' returns."""
    df = pd.DataFrame({"y": pd.to_datetime(pd.Series(px["dates"])).dt.year.to_numpy(), "c": px["c"], "role": px["role"]})
    last = df.groupby("y")["c"].last()
    first = df.groupby("y")["c"].first()
    role = df.groupby("y")["role"].first()
    out = {r: 0.0 for r in ROLES}
    prev = None
    for y in last.index:
        start = last[prev] if prev is not None else first[y]
        out[role[y]] += float(np.log(last[y] / start))
        prev = y
    return out


# -------------------------------------------------------------------------------------------------------------------------- main
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    s = app_settings.load()
    costs = get_costs()
    variants = [dict(zip(GRID, vals)) for vals in itertools.product(*GRID.values())]
    vkey = lambda v: f"n{v['n']}_e{v['r_entry']}_s{v['r_stop']}_k{v['k']}_t{int(v['trend'])}"   # noqa: E731
    fib = {mode: {vkey(v): {} for v in variants} for mode in ("long", "both")}
    knn = {mode: {} for mode in ("long", "both")}
    hold = {}
    assets = app_settings.asset_ids()
    for a in assets:
        px_df = gate_tuner._prices(a, gate_tuner.DATA_DIR)
        px = {"o": px_df["Open"].to_numpy(float), "h": px_df["High"].to_numpy(float), "l": px_df["Low"].to_numpy(float),
              "c": px_df["Close"].to_numpy(float), "dates": px_df["d"].to_numpy()}
        px["trend"] = trend_side(px["c"])
        px["role"] = roles_of(px["dates"], a)
        ctx = {"lev": int(s["default_leverage"]), "side_cost": costs["fee_pct_per_side"] + costs["slippage_pct_per_side"],
               "fund": daily_funding_pct(a),
               "margin": (s["crypto_margin_pct_per_trade"] if a in CLUSTERS["crypto"] else s["margin_pct_per_trade"]) / 100,
               "trend_sizing": bool(s["trend_sizing_enabled"]), "up": float(s["trend_size_up"]), "down": float(s["trend_size_down"])}
        legs_by_n = {n: legs(px["h"], px["l"], n) for n in GRID["n"]}
        for v in variants:
            for mode in ("long", "both"):
                fib[mode][vkey(v)][a] = score(simulate(px, legs_by_n[v["n"]], v, mode == "long", ctx), px, ctx)
        for mode in ("long", "both"):
            knn[mode][a] = knn_score(a, s, ctx, mode == "long")
        hold[a] = hold_score(px)
        print(f"{a}: {len(px['c'])} bars, legs n=5/10/20: {[len(legs_by_n[n]) for n in GRID['n']]}", flush=True)

    def total(per_asset: dict, role: str) -> float:
        return float(sum(per_asset[a][role]["log_growth"] for a in per_asset))

    def avg100(lg_sum: float) -> float:              # per-asset average growth of $100 (geometric)
        return round(100 * float(np.exp(lg_sum / len(assets))), 1)

    verdict = {"assets": assets, "setup": {"leverage": int(s["default_leverage"]), "margin_pct": s["margin_pct_per_trade"],
                                            "crypto_margin_pct": s["crypto_margin_pct_per_trade"], "trend_sizing": s["trend_sizing_enabled"],
                                            "hold_bars": H, "costs": costs}}
    rows = []
    for mode in ("long", "both"):
        best = max(fib[mode], key=lambda k: total(fib[mode][k], "train"))
        tb = vkey(TEXTBOOK)
        res = {"picked_variant": best}
        for name, per in (("fib_picked", fib[mode][best]), ("fib_textbook", fib[mode][tb]), ("knn", knn[mode])):
            res[name] = {r: {"avg_from_100": avg100(total(per, r)), "trades": int(sum(per[a][r]["trades"] for a in per)),
                             "win_pct": round(100 * sum(per[a][r]["wins"] for a in per) / max(1, sum(per[a][r]["trades"] for a in per)), 1)}
                         for r in ROLES}
        res["fib_beats_knn"] = bool(all(total(fib[mode][best], r) > total(knn[mode], r) for r in ("validation", "test")))
        # how many of the 108 variants beat the KNN on both held-out sets (robustness, not a selection)
        res["variants_beating_knn_on_val_and_test"] = int(sum(
            all(total(fib[mode][k], r) > total(knn[mode], r) for r in ("validation", "test")) for k in fib[mode]))
        verdict[mode] = res
        for a in assets:
            row = {"mode": mode, "asset": a}
            for name, per in (("fib", fib[mode][best]), ("knn", knn[mode])):
                for r in ("validation", "test"):
                    row[f"{name}_{r}"] = round(100 * float(np.exp(per[a][r]["log_growth"])), 1)
                    row[f"{name}_{r}_trades"] = per[a][r]["trades"]
            for r in ("validation", "test"):
                row[f"hold_{r}"] = round(100 * float(np.exp(hold[a][r])), 1)
            rows.append(row)
    verdict["hold"] = {r: avg100(sum(hold[a][r] for a in assets)) for r in ROLES}
    pd.DataFrame(rows).to_csv(OUT / "per_asset.csv", index=False)
    grid_rows = [{"mode": m, "variant": k, **{f"{r}_avg_from_100": avg100(total(fib[m][k], r)) for r in ROLES}}
                 for m in fib for k in fib[m]]
    pd.DataFrame(grid_rows).to_csv(OUT / "grid.csv", index=False)
    (OUT / "verdict.json").write_text(json.dumps(verdict, indent=2, default=str), encoding="utf-8")
    print(json.dumps(verdict, indent=2, default=str))


if __name__ == "__main__":
    main()
