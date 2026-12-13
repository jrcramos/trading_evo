"""
The inputs of the strategies, evolved and network alike (both read the same inputs), without the KNN (trading_evo, 2026-12-03: the KNN was stripped from this app).

    feature_frame(asset)  one row per price date: the make_inputs.m features (MATLAB export, FEATURE files), the 16 Fibonacci readings
                          and the extra groups of core/evo_extra_inputs.py (astral, calendar, other markets)

The Fibonacci part is the research code it was trained on (scripts/research/failed_break_test.py level_sets / signals / run and
prep_evo_data.fib_features), copied unchanged. The hold-state inputs use only the exit bar of each trade, which depends on prices and the
stop alone; the leverage and cost numbers in FIB_CTX only fill the trade tuple and cannot change an input. Checked 2026-12-03: every
input equal to the research builder's on all 21 assets. 2026-12-13: the newest row's hold-state inputs now read as the same bar reads
once later bars exist (see fib_features). Checked by replaying 11 dates over the last 45 bars of all 21 assets with the later bars
removed: every input of every strategy, and every position, equal to the full history's (before, a reading with no bar after its own
was off by up to 1.9x: US10Y; AMD 0.16x).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import scipy.io as sio

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "matlab_engine" / "data"
FEATURE_DIR = DATA_DIR / "evo_features"
EXTRA_GROUPS = ("ast", "cal", "xm")
LEVELS_K = np.array([-0.618, -0.382, 0, 0.236, 0.382, 0.5, 0.618, 1, 1.382, 1.618, 1.786, 2.618, 2.786, 3.272, 3.382, 3.786, 4.764])
MMR = 0.005
FIB_CTX = {"lev": 4, "side_cost": 0.08, "fund": 0.0}       # fills the trade tuple only (see above)


def _prices(asset: str, data_dir: Path) -> pd.DataFrame:
    px = pd.read_csv(data_dir / f"{asset}_1d.csv")
    px["d"] = px["Date"].astype(str).str[:10]
    return px.dropna(subset=["Open", "High", "Low", "Close"]).drop_duplicates("d", keep="last").reset_index(drop=True)


def _max_safe_leverage(stop_frac: float, d: int, lev: int) -> int:
    for L in range(lev, 0, -1):
        liq = (1 - 1 / L) / (1 - MMR) - 1 if d > 0 else (1 + 1 / L) / (1 + MMR) - 1
        if (d > 0 and stop_frac > liq) or (d < 0 and stop_frac < liq) or L == 1:
            return L
    return 1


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
        lev = _max_safe_leverage(stop / e - 1, d, ctx["lev"])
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


def fib_features(asset: str, px: dict, ctx: dict) -> pd.DataFrame:
    N = len(px["c"])
    c, h, l = px["c"], px["h"], px["l"]
    cols = {}
    for tag, n, W, mx in (("u", 4, 104, None), ("p", 2, 52, 10)):          # u = the user's rule, p = picked on train in the test
        ev = level_sets(pd.Series(px["dates"]), h, l, n, W)
        sig = signals(c, h, l, ev, mx)
        side = np.zeros(N); kpos = np.full(N, np.nan); up = np.full(N, np.nan); dn = np.full(N, np.nan)
        e_i, cur = 0, None
        for t in range(N):
            while e_i < len(ev) and ev[e_i][0] <= t:
                cur = ev[e_i]
                e_i += 1
            if cur is None:
                continue
            _, levels, d, _, C, leg = cur
            side[t] = d
            kpos[t] = (c[t] - C) / leg if leg != 0 else np.nan
            above, below = levels[levels > c[t]], levels[levels < c[t]]
            up[t] = np.log(above.min() / c[t]) * 100 if len(above) else np.nan
            dn[t] = np.log(c[t] / below.max()) * 100 if len(below) else np.nan
        s_now = np.zeros(N)
        for t, d, *_ in sig:
            s_now[t] = d
        decay = pd.Series(s_now).ewm(halflife=10, adjust=False).mean().to_numpy()
        states = {}
        for mode in ("long", "both"):
            st = np.zeros(N)
            busy = -1
            for t, d, _net, _lev, x, _e, _px_out, why in run(px, sig, "stop", mode, ctx):
                st[t:x] = d                                   # held from the close of t until the exit during bar x
                if why == "end":
                    st[x] = d                                 # not stopped by the newest bar: held at its close too
                busy = x
            # The newest bar as every earlier bar reads it (2026-12-13): run() leaves a trade still open at the end off the newest
            # bar and skips a signal ON it (no later bar to trade), so a reading made with no bar after its own (US stocks before
            # their session) said "no trade held" where the backtest, with the next bars known, says held. Only the newest row
            # changes, and the training data never has it (no next-day return), so the strategies' inputs are as trained.
            if sig and sig[-1][0] == N - 1 and N - 1 > busy and (mode == "both" or sig[-1][1] > 0):
                st[N - 1] = sig[-1][1]
            states[mode] = st
        cols.update({f"fib{tag}_side": side, f"fib{tag}_kpos": kpos, f"fib{tag}_up_pct": up, f"fib{tag}_dn_pct": dn,
                     f"fib{tag}_signal": s_now, f"fib{tag}_signal_decay": decay, f"fib{tag}_hold_long": states["long"],
                     f"fib{tag}_hold_both": states["both"]})
    return pd.DataFrame(cols, index=px["dates"])


def load_px(asset: str, data_dir: Optional[Path] = None) -> dict:
    df = _prices(asset, Path(data_dir or DATA_DIR))
    return {"o": df["Open"].to_numpy(float), "h": df["High"].to_numpy(float), "l": df["Low"].to_numpy(float),
            "c": df["Close"].to_numpy(float), "dates": df["d"].to_numpy()}


def feature_frame(asset: str, feat_dir: Optional[Path] = None, groups: tuple = EXTRA_GROUPS, data_dir: Optional[Path] = None):
    """Every input of every price date that has make_inputs features, INCLUDING the newest bar. Returns (frame, px)."""
    m = sio.loadmat(Path(feat_dir or FEATURE_DIR) / f"{asset}_features.mat")
    names = [str(x[0]).strip() for x in np.ravel(m["feature_names"])]
    xdates = [str(x).strip() for x in m["dates"]]
    px = load_px(asset, data_dir)
    base = pd.DataFrame(m["X"].astype(float), index=xdates, columns=names)
    base = base[~base.index.duplicated(keep="last")]
    df = base.loc[base.index.isin(np.asarray(px["dates"]))]
    df = df.join(fib_features(asset, px, FIB_CTX), how="left")
    if groups:
        from core import evo_extra_inputs
        df = df.join(evo_extra_inputs.extra_frame(asset, list(df.index), groups), how="left")
    return df, px
