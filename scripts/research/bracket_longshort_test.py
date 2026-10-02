# Research script (2026-10-01, night): "long/short trades have an expiry date and volatility lets them hit their targets often - I don't see the problem."
# Run from the repo root:  python scripts/research/bracket_longshort_test.py        (writes scripts/research/_work/bracket_longshort.json)
"""
The user's point, taken seriously: a long or short trade with an expiry date (21 bars) and a take-profit / stop sized by volatility will hit its
target OFTEN, because prices move. That is true. The question is what the stop, the expiry and the costs do to the money. So:

  1. Random direction. Every bar of every one of the nine assets since 2012, both a long and a short (so the direction is a coin flip), exited at the
     first of +k_tp sigma, -k_sl sigma (sigma = trailing 63-day volatility scaled to 21 bars, known at entry; touches judged on the DAILY HIGH AND LOW;
     the stop first when both are touched in the same bar; gaps fill at the open) or the 21st close. Costs as in the app (0.05% fee + 0.03% slippage
     per side, 0.03%/day funding on longs, none credited to shorts). Hit rate, stop rate, expiry rate, average win, average loss, expectancy.
  2. Volatility. A FIXED +-3% bracket, random direction, split by how volatile the asset was: volatility does make targets hit more often. Does it make money?
  3. Leverage and ruin. Trades taken one after another with all the equity at 1x, 2x, 3x, 5x (loss capped at 100%), bootstrapped from the trade results above.
  4. The tools' direction. The combined vote of the KNN, TimesFM, the network and the market-context model (all out of time, see all_tools_longshort_test.py)
     chooses long or short on weekly entries; compared with always long, always short, and 500 random re-assignments of the same long/short mix.

Pre-registered reading: a bracket "works" only if its expectancy is above zero for random direction (no skill needed) or, for the tools, above the
random re-assignments' 95th percentile. A high hit rate is reported but is not a pass criterion.
"""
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

from core.journal import TradeJournal   # noqa: E402
from core.timesfm_backtest import ASSETS  # noqa: E402

OUT = ROOT / "scripts" / "research" / "_work" / "bracket_longshort.json"
H, VOLW = 21, 63
FEE_SLIP_RT = 2 * (0.05 + 0.03) / 100.0
FUND_DAY = 0.03 / 100.0
BRACKETS = [(0.25, 2.0), (0.5, 2.0), (0.5, 0.5), (1.0, 1.0), (2.0, 1.0), (2.0, 0.5)]
SINCE = pd.Timestamp("2012-01-01")


def load(aid):
    df = TradeJournal._load_prices(aid)
    df = df.copy()
    df["dt"] = pd.to_datetime(df["_DateStr"])
    df = df.set_index("dt").sort_index()
    df = df[~df.index.duplicated()][["Open", "High", "Low", "Close"]].astype(float).dropna()
    return df


def prepare(df, aid):
    c = df["Close"].values
    r = np.r_[np.nan, np.diff(np.log(c))]
    sig = pd.Series(r).rolling(VOLW, min_periods=VOLW).std().values * np.sqrt(H)
    cal = 1.0 if aid in ("BTC", "ETH") else 7.0 / 5.0
    return {"O": df["Open"].values, "H": df["High"].values, "L": df["Low"].values, "C": c, "sig": sig, "cal": cal, "idx": df.index}


def simulate(d, entries, direction, k_tp=None, k_sl=None, fixed=None):
    """Vectorised bracket trades. direction +1 long / -1 short. Distances are k * sigma (known at entry) or a fixed fraction."""
    n = len(entries)
    J = entries[:, None] + np.arange(1, H + 1)[None, :]
    o, hi, lo, cl = d["O"][J], d["H"][J], d["L"][J], d["C"][J]
    p0 = d["C"][entries][:, None]
    if fixed is not None:
        up_tp = up_sl = np.full((n, 1), fixed)
    else:
        s = d["sig"][entries][:, None]
        up_tp, up_sl = k_tp * s, k_sl * s
    if direction == 1:
        tp, sl = p0 * (1 + up_tp), p0 * (1 - up_sl)
        sl_hit, tp_hit = lo <= sl, hi >= tp
        fill_sl, fill_tp = np.minimum(sl, o), np.maximum(tp, o)
    else:
        tp, sl = p0 * (1 - up_tp), p0 * (1 + up_sl)
        sl_hit, tp_hit = hi >= sl, lo <= tp
        fill_sl, fill_tp = np.maximum(sl, o), np.minimum(tp, o)
    big = 99
    i_sl = np.where(sl_hit.any(1), sl_hit.argmax(1), big)
    i_tp = np.where(tp_hit.any(1), tp_hit.argmax(1), big)
    stop_first = (i_sl <= i_tp) & (i_sl < big)            # the stop first, or the same bar: the pessimistic order
    tp_first = (~stop_first) & (i_tp < big)
    rows = np.arange(n)
    exit_px = np.where(stop_first, fill_sl[rows, np.minimum(i_sl, H - 1)], np.where(tp_first, fill_tp[rows, np.minimum(i_tp, H - 1)], cl[:, -1]))
    held = np.where(stop_first, i_sl + 1, np.where(tp_first, i_tp + 1, H))
    gross = direction * (exit_px / p0[:, 0] - 1)
    cost = FEE_SLIP_RT + (FUND_DAY * held * d["cal"] if direction == 1 else 0.0)
    net = gross - cost
    code = np.where(stop_first, 2, np.where(tp_first, 1, 0))      # 0 expired, 1 target, 2 stop
    dist_sl = (up_sl[:, 0] if fixed is None else np.full(n, fixed))
    return net, code, dist_sl


def entries_for(d, weekly=False, since=SINCE):
    n = len(d["C"])
    ok = np.isfinite(d["sig"]) & (d["sig"] > 0)
    ok[:VOLW] = False
    ok[max(n - H, 0):] = False
    ok &= (d["idx"] >= since)
    ids = np.nonzero(ok)[0]
    if weekly:
        wk = pd.Series(d["idx"][ids]).dt.to_period("W-FRI").values
        keep = np.r_[wk[1:] != wk[:-1], True]
        ids = ids[keep]
    return ids


def summarise(net, code):
    n = len(net)
    wins = net > 0
    return {"n": int(n), "target_pct": float((code == 1).mean() * 100), "stop_pct": float((code == 2).mean() * 100), "expired_pct": float((code == 0).mean() * 100),
            "win_pct": float(wins.mean() * 100), "avg_win": float(net[wins].mean() * 100) if wins.any() else 0.0,
            "avg_loss": float(net[~wins].mean() * 100) if (~wins).any() else 0.0, "expectancy": float(net.mean() * 100)}


def main():
    data = {a: prepare(load(a), a) for a in ASSETS}
    results = {}

    # ------------------------------------------------------------------ 1. random direction, every bar, nine assets
    print("1. RANDOM DIRECTION: every bar since 2012 on the nine assets, a long AND a short each time (so the direction is a coin flip)")
    print(f"   target / stop in 21-day sigmas, touches on daily highs and lows, 21-bar expiry, costs as in the app")
    print(f"{'target/stop':>11} {'target hit':>11} {'stop hit':>9} {'expired':>8} {'win rate':>9} {'avg win':>8} {'avg loss':>9} {'expectancy/trade':>17}  | {'long only':>10} {'short only':>11}")
    results["random"] = {}
    pool = {}
    for k_tp, k_sl in BRACKETS:
        nets, codes, nl, ns = [], [], [], []
        for a, d in data.items():
            e = entries_for(d)
            for direction in (1, -1):
                net, code, _ = simulate(d, e, direction, k_tp, k_sl)
                nets.append(net); codes.append(code)
                (nl if direction == 1 else ns).append(net)
        net, code = np.concatenate(nets), np.concatenate(codes)
        s = summarise(net, code)
        s["long_expectancy"], s["short_expectancy"] = float(np.concatenate(nl).mean() * 100), float(np.concatenate(ns).mean() * 100)
        results["random"][f"{k_tp}/{k_sl}"] = s
        pool[(k_tp, k_sl)] = net
        print(f"{k_tp:>5}/{k_sl:<5} {s['target_pct']:10.1f}% {s['stop_pct']:8.1f}% {s['expired_pct']:7.1f}% {s['win_pct']:8.1f}% {s['avg_win']:+7.2f}% {s['avg_loss']:+8.2f}% {s['expectancy']:+16.2f}%  | {s['long_expectancy']:+9.2f}% {s['short_expectancy']:+10.2f}%")
    # typical sizes of the sigma bracket
    sig_all = np.concatenate([d["sig"][entries_for(d)] for d in data.values()])
    print(f"   one 21-day sigma on these assets: median {np.median(sig_all)*100:.1f}% of the price (10th-90th percentile {np.percentile(sig_all,10)*100:.1f}% to {np.percentile(sig_all,90)*100:.1f}%)")
    results["sigma_median_pct"] = float(np.median(sig_all) * 100)

    # ------------------------------------------------------------------ 2. volatility: a FIXED +-3% bracket by how volatile the asset was
    print("\n2. VOLATILITY: a fixed +3% / -3% bracket, random direction, split by the asset's volatility at entry (21-day sigma terciles over all entries)")
    rows = []
    for a, d in data.items():
        e = entries_for(d)
        for direction in (1, -1):
            net, code, _ = simulate(d, e, direction, fixed=0.03)
            rows.append(pd.DataFrame({"net": net, "code": code, "sig": d["sig"][e]}))
    df = pd.concat(rows)
    q1, q2 = df["sig"].quantile([1 / 3, 2 / 3])
    results["fixed3"] = {}
    print(f"{'volatility (21-day sigma)':28} {'target hit':>11} {'stop hit':>9} {'expired':>8} {'expectancy/trade':>17}")
    for label, m in (("low (below %.1f%%)" % (q1 * 100), df["sig"] <= q1), ("medium", (df["sig"] > q1) & (df["sig"] <= q2)), ("high (above %.1f%%)" % (q2 * 100), df["sig"] > q2)):
        s = summarise(df.loc[m, "net"].values, df.loc[m, "code"].values)
        results["fixed3"][label] = s
        print(f"{label:28} {s['target_pct']:10.1f}% {s['stop_pct']:8.1f}% {s['expired_pct']:7.1f}% {s['expectancy']:+16.2f}%")

    # ------------------------------------------------------------------ 3. leverage and ruin
    print("\n3. LEVERAGE AND RUIN: trades one after another, all the equity, bootstrapped from the random-direction results above (100 trades, 20,000 runs)")
    rng = np.random.default_rng(5)
    results["ruin"] = {}
    print(f"{'bracket':>11} {'leverage':>9} {'median equity after 100 trades':>32} {'runs that fell below 20% of the start':>38} {'runs that ended above the start':>32}")
    for br in ((0.25, 2.0), (1.0, 1.0)):
        net = pool[br]
        for L in (1, 2, 3, 5):
            idx = rng.integers(0, len(net), size=(20000, 100))
            step = np.clip(1 + L * net[idx], 0.0, None)
            eq = np.cumprod(step, axis=1)
            final = eq[:, -1]
            ruin = (eq.min(axis=1) < 0.2).mean() * 100
            up = (final > 1).mean() * 100
            results["ruin"][f"{br[0]}/{br[1]} x{L}"] = {"median_final": float(np.median(final)), "ruin_pct": float(ruin), "above_start_pct": float(up)}
            print(f"{br[0]:>5}/{br[1]:<5} {L:>8}x {np.median(final):32.2f} {ruin:37.1f}% {up:31.1f}%")

    # ------------------------------------------------------------------ 4. the tools' direction
    print("\n4. THE TOOLS' DIRECTION: weekly entries, direction from the combined vote of KNN + TimesFM + network + market context (out of time)")
    import all_tools_longshort_test as AT            # noqa: E402
    rets = AT.calendar_returns()
    sig = AT.raw_signals(rets)
    comb = {}
    for a in ASSETS:
        comb[a] = AT.combine(AT.weekly_votes(sig[a], rets[a]))[0]
    results["tools"] = {}
    rng = np.random.default_rng(9)
    print(f"{'target/stop':>11} | {'tools: target hit':>17} {'win rate':>9} {'expectancy':>11} | {'always long':>12} {'always short':>13} {'random 50/50':>13} | {'tools vs 500 random assignments':>40}")
    for k_tp, k_sl in BRACKETS:
        tools_net, tools_code, long_net, short_net = [], [], [], []
        per_asset = []
        for a, d in data.items():
            score = comb[a].dropna()
            if score.empty:
                continue
            pos = entries_for(d, weekly=True, since=score.index[0])         # the last trading day of each week, from the first week with a combined vote
            dates = d["idx"][pos]                                           # the decision date is the week-end itself
            sc = score.reindex(dates).values
            ok = np.isfinite(sc) & (sc != 0)
            pos, sc = pos[ok], sc[ok]
            if len(pos) < 30:
                continue
            nl, cl_, _ = simulate(d, pos, 1, k_tp, k_sl)
            ns, cs_, _ = simulate(d, pos, -1, k_tp, k_sl)
            direction = np.sign(sc)
            tools_net.append(np.where(direction > 0, nl, ns)); tools_code.append(np.where(direction > 0, cl_, cs_))
            long_net.append(nl); short_net.append(ns)
            per_asset.append((nl, ns, direction))
        tn, tc = np.concatenate(tools_net), np.concatenate(tools_code)
        ln, sn = np.concatenate(long_net), np.concatenate(short_net)
        s = summarise(tn, tc)
        rand = []
        for _ in range(500):
            tot = []
            for nl, ns, direction in per_asset:
                perm = rng.permutation(direction)             # the same long/short mix, re-assigned at random
                tot.append(np.where(perm > 0, nl, ns))
            rand.append(np.concatenate(tot).mean() * 100)
        rand = np.array(rand)
        pct = float((rand < s["expectancy"]).mean() * 100)
        results["tools"][f"{k_tp}/{k_sl}"] = {**s, "always_long": float(ln.mean() * 100), "always_short": float(sn.mean() * 100), "random_5050": float((ln.mean() + sn.mean()) * 50),
                                              "null_p5_p95": [float(np.percentile(rand, 5)), float(np.percentile(rand, 95))], "tools_beat_random_pct": pct, "n": int(len(tn))}
        print(f"{k_tp:>5}/{k_sl:<5} | {s['target_pct']:16.1f}% {s['win_pct']:8.1f}% {s['expectancy']:+10.2f}% | {ln.mean()*100:+11.2f}% {sn.mean()*100:+12.2f}% {(ln.mean()+sn.mean())*50:+12.2f}% | beats {pct:4.0f}% of random (random 5-95%: {np.percentile(rand,5):+.2f} to {np.percentile(rand,95):+.2f}); n={len(tn)}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
    print("\nsaved", OUT)


if __name__ == "__main__":
    main()
