# Research script (2026-10-05): a per-asset bot that LEARNS from the past only how fast to follow the trend and whether shorts are allowed.
# Read-only on shipped code / data; frozen price snapshot in scripts/research/_work/learned_trend/data (git-ignored); outputs there too.
"""
PREREGISTRATION (written 2026-10-05 before any walk-forward number was computed; the run stage refuses to run twice)

User's hypothesis: tops and bottoms do not need to be predicted; a bot can learn per asset that SP500 works long-only while volatile assets like crypto
work as long/short trend combos. Disclosure: before writing this, an IN-SAMPLE check (2017-2026, fixed lookbacks 50/100/200, BTC / ETH / SP500) was shown
to the user: crypto short legs earned money at the 50-day average (BTC 4.6x, ETH 4.2x), SP500 short legs lost half; BTC long/short 243x at 50 days but
2.0x at 200 days. That is why the selection below is walk-forward; the menu was proposed to the user before any walk-forward result existed.

Data: frozen copies (2026-10-05) of the app's daily files for the nine assets + WTOIL (BTC = BTCUSDT_1d.csv, from 2014-09; ETH from 2017-11), cut at
2026-10-02 (the last common close; later crypto bars partly unfinished). Close-to-close, every row of each file (crypto 7 days a week).
Menu (9 options): BH (hold spot) and, for L in {20, 50, 100, 200} bars, LF-L (long when close > its L-bar simple average, else flat) and LS-L (long above,
short below). Decision at the close of day t with data up to t; held from t to t+1.
Costs (the app's model, core/trade_costs.py): 0.08% per side per unit of position change (0.16% round trip, long->short 0.16%); a derivative LONG pays
funding per calendar day held (BTC, ETH 0.03%/day; MSTR, NVDA, GOOGL, BRK_B, SP500, GOLD, WTOIL 0.02%; JPY_USD 0.01%); shorts pay and earn no funding;
BH is spot (no funding, no fees). Flat cash earns 0. Switching between BH and an LF/LS long costs nothing (position unchanged).
Bot (primary W = 2): every January 1 of year Y, per asset, each option's net daily returns over the previous W full calendar years are compounded; LS-L is
ELIGIBLE only if its short legs alone (short below the average, flat above, fees, no funding) made money over the same window; the eligible option with
the best compounded return is run for year Y (ties: menu order BH, LF20..LF200, LS20..LS200). The bot's own positions carry the fees across option changes.
First traded year per asset: the first Y >= 2018 for which every option has valid signals over the whole window (BTC 2018, ETH 2021, others 2018).
Baseline: buy and hold spot over exactly the same days, no costs.
PASS (both): P1 BTC AND ETH: bot final value > hold AND bot worst drawdown (daily equity) shallower than hold's. P2 SP500: no year with a short option AND
bot final value >= hold.
Reported (not gated): all ten assets; per-year choices; CAGR; 63-day-block bootstrap 95% interval of the annualised excess log return (bot - hold);
percentile of the bot among 2,000 bots choosing a uniformly random menu option each year; sensitivity W = 3; spot variant (no funding on longs).
With one or two crypto cycles in the sample, a pass whose bootstrap interval includes 0 is called WEAK (not statistically established).
Controls: truncation test (scrambling every close after Dec 31 of Y-1 leaves the choice for Y unchanged, every asset and year); BH option == hold;
cost unit test. If (and only if) this passes, a trained top/bottom model is preregistered separately and judged against this bot.
"""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "scripts" / "research" / "_work" / "learned_trend"
SNAP = WORK / "data"
FILES = {"BTC": "BTCUSDT_1d.csv", "ETH": "ETH_1d.csv", "GOLD": "GOLD_1d.csv", "GOOGL": "GOOGL_1d.csv", "JPY_USD": "JPY_USD_1d.csv",
         "MSTR": "MSTR_1d.csv", "NVDA": "NVDA_1d.csv", "SP500": "SP500_1d.csv", "BRK_B": "BRK_B_1d.csv", "WTOIL": "WTOIL_1d.csv"}
FUND = {"BTC": 0.0003, "ETH": 0.0003, "MSTR": 0.0002, "NVDA": 0.0002, "GOOGL": 0.0002, "BRK_B": 0.0002, "SP500": 0.0002, "GOLD": 0.0002,
        "WTOIL": 0.0002, "JPY_USD": 0.0001}
SIDE = 0.0008
END = pd.Timestamp("2026-10-02")
LOOKS = [20, 50, 100, 200]
OPTIONS = [("BH", None, False)] + [(f"LF{L}", L, False) for L in LOOKS] + [(f"LS{L}", L, True) for L in LOOKS]
FIRST_YEAR = 2018


def load(asset):
    df = pd.read_csv(SNAP / FILES[asset])
    d = pd.to_datetime(df["Date"].astype(str).str[:10])
    s = pd.Series(df["Close"].astype(float).values, index=d)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    s = s[s.index <= END]
    assert s.notna().all() and (s > 0).all(), f"{asset}: bad closes"
    return s


def positions(close, L, shorts):
    """Position decided at the close of each day (NaN until the L-bar average exists)."""
    sma = pd.Series(close).rolling(L).mean().to_numpy()
    p = np.where(close > sma, 1.0, -1.0 if shorts else 0.0)
    p[np.isnan(sma)] = np.nan
    return p


def pnl(pos, spot, close, days, fund):
    """Daily net simple returns realised on day t+1 for the position decided at t; index aligned to the decision day t (last day NaN).
    spot[t] True = the long is spot (no funding)."""
    n = len(close)
    ret = np.full(n, np.nan); ret[:-1] = close[1:] / close[:-1] - 1
    dd = np.full(n, np.nan); dd[:-1] = days[1:] - days[:-1]
    prev = np.r_[0.0, pos[:-1]]
    prev = np.where(np.isnan(prev), 0.0, prev)
    out = pos * ret - SIDE * np.abs(pos - prev) - np.where((pos > 0) & ~spot, fund * dd, 0.0)
    return out


def option_series(close, days, fund, long_funding=True):
    n = len(close)
    out, short_legs = {}, {}
    for name, L, sh in OPTIONS:
        if name == "BH":                               # spot hold: the plain daily return, no fees, no funding
            ret = np.full(n, np.nan); ret[:-1] = close[1:] / close[:-1] - 1
            out[name] = (np.ones(n), ret)
            continue
        p = positions(close, L, sh)
        out[name] = (p, pnl(p, np.zeros(n, bool) if long_funding else np.ones(n, bool), close, days, fund))
        if sh:
            ps = np.where(np.isnan(p), np.nan, np.minimum(p, 0.0))
            short_legs[name] = pnl(ps, np.ones(n, bool), close, days, 0.0)
    return out, short_legs


def choose(series, short_legs, years, Y, W):
    nxt = np.r_[years[1:], 10 ** 6]                    # the return of decision day t is realised on day t+1: it must also fall before Jan 1 of Y
    win = (years >= Y - W) & (nxt <= Y - 1)
    best, bestv = None, -np.inf
    for name, L, sh in OPTIONS:
        r = series[name][1][win]
        if len(r) == 0 or np.isnan(r).any():
            return None                                # menu incomplete for this window
        v = np.log1p(r).sum()
        if sh and not (np.log1p(short_legs[name][win]).sum() > 0):
            continue
        if v > bestv + 1e-15:
            best, bestv = name, v
    return best


def run_bot(close, dates, fund, W, long_funding=True, picks=None):
    days = dates.values.astype("datetime64[D]").astype(np.int64)
    years = dates.year.values
    series, short_legs = option_series(close, days, fund, long_funding)
    Y0 = next(Y for Y in range(FIRST_YEAR, END.year + 1) if choose(series, short_legs, years, Y, W) is not None) if picks is None else min(picks)
    if picks is None:
        picks = {Y: choose(series, short_legs, years, Y, W) for Y in range(Y0, END.year + 1)}
    n = len(close)
    pos = np.full(n, np.nan); spot = np.zeros(n, bool)
    for Y, name in picks.items():
        m = years == Y
        pos[m] = series[name][0][m]
        spot[m] = (name == "BH") or not long_funding
    ev = (years >= Y0) & (np.arange(n) < n - 1)
    assert None not in picks.values() and not np.isnan(pos[ev]).any()
    r_bot = pnl(np.where(ev, pos, 0.0), spot, close, days, fund)[ev]     # previous position 0 before the first traded day -> entry fee charged
    r_hold = series["BH"][1][ev]
    return dict(Y0=Y0, picks=picks, r_bot=r_bot, r_hold=r_hold, dates=dates[ev], series=series, short_legs=short_legs, years=years)


def stats(r):
    eq = np.cumprod(1 + r)
    return float(eq[-1]), float((eq / np.maximum.accumulate(eq) - 1).min())


def boot_excess(rb, rh, per_year, n=2000, block=63, seed=0):
    x = np.log1p(rb) - np.log1p(rh)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(len(x) / block))
    starts = rng.integers(0, len(x) - block + 1, size=(n, nb))
    m = np.array([np.concatenate([x[s:s + block] for s in row])[:len(x)].mean() for row in starts])
    return float(x.mean() * per_year), float(np.percentile(m, 2.5) * per_year), float(np.percentile(m, 97.5) * per_year)


def random_null(res, close, dates, fund, n=2000, seed=1):
    rng = np.random.default_rng(seed)
    Ys = sorted(res["picks"])
    names = [o[0] for o in OPTIONS]
    finals = []
    for _ in range(n):
        picks = {Y: names[rng.integers(len(names))] for Y in Ys}
        finals.append(stats(run_bot(close, dates, fund, 2, picks=picks)["r_bot"])[0])
    return np.array(finals)


def controls(data):
    # cost unit test: long 1 day then flat, 1 calendar day, price +1%: 0.01 - 0.0008 (entry) - fund; next day exit fee 0.0008
    c = np.array([100.0, 101.0, 101.0]); dd = np.array([0, 1, 2])
    r = pnl(np.array([1.0, 0.0, np.nan]), np.zeros(3, bool), c, dd, 0.0003)
    assert abs(r[0] - (0.01 - 0.0008 - 0.0003)) < 1e-12 and abs(r[1] - (-0.0008)) < 1e-12, r
    # truncation test: scrambling every close after Dec 31 of Y-1 leaves the choice for Y unchanged
    rng = np.random.default_rng(7)
    checked = 0
    for a, s in data.items():
        close, dates = s.to_numpy(), s.index
        days = dates.values.astype("datetime64[D]").astype(np.int64); years = dates.year.values
        ser, sl = option_series(close, days, FUND[a])
        for Y in range(FIRST_YEAR, END.year + 1):
            ch = choose(ser, sl, years, Y, 2)
            if ch is None:
                continue
            c2 = close.copy(); fut = years >= Y
            c2[fut] = c2[fut] * np.exp(rng.normal(0, 0.2, fut.sum()))
            ser2, sl2 = option_series(c2, days, FUND[a])
            assert choose(ser2, sl2, years, Y, 2) == ch, f"LEAK {a} {Y}"
            checked += 1
    s = data["SP500"]; res = run_bot(s.to_numpy(), s.index, FUND["SP500"], 2)
    bh = run_bot(s.to_numpy(), s.index, FUND["SP500"], 2, picks={Y: "BH" for Y in res["picks"]})
    assert np.allclose(bh["r_bot"][1:], bh["r_hold"][1:], atol=1e-15) and abs(bh["r_bot"][0] - (bh["r_hold"][0] - SIDE)) < 1e-15
    print(f"controls: cost unit test ok; truncation test ok on {checked} asset-years; BH option == hold (after the entry fee)", flush=True)


def main():
    out_f = WORK / "learned_trend_results.json"
    assert not out_f.exists(), "already run once"
    data = {a: load(a) for a in FILES}
    controls(data)
    results = {}
    for a, s in data.items():
        close, dates = s.to_numpy(), s.index
        per_year = len(s[s.index >= pd.Timestamp("2019-01-01")]) / ((END - pd.Timestamp("2019-01-01")).days / 365.25)
        row = {}
        for tag, W, lf in (("primary_W2", 2, True), ("W3", 3, True), ("spot_W2", 2, False)):
            res = run_bot(close, dates, FUND[a], W, lf)
            fb, db = stats(res["r_bot"]); fh, dh = stats(res["r_hold"])
            yrs = len(res["r_bot"]) / per_year
            row[tag] = dict(start=str(res["dates"][0].date()), end=str(res["dates"][-1].date()), picks={int(k): v for k, v in res["picks"].items()},
                            bot_final=fb, hold_final=fh, bot_dd=db, hold_dd=dh, bot_cagr=fb ** (1 / yrs) - 1, hold_cagr=fh ** (1 / yrs) - 1,
                            short_years=sum(v.startswith("LS") for v in res["picks"].values()), excess=boot_excess(res["r_bot"], res["r_hold"], per_year))
            if tag == "primary_W2":
                null = random_null(res, close, dates, FUND[a])
                row[tag]["random_pct"] = float((null < fb).mean())
                row[tag]["random_median"] = float(np.median(null))
        results[a] = row
    p = results
    P1 = all(p[a]["primary_W2"]["bot_final"] > p[a]["primary_W2"]["hold_final"] and p[a]["primary_W2"]["bot_dd"] > p[a]["primary_W2"]["hold_dd"] for a in ("BTC", "ETH"))
    P2 = p["SP500"]["primary_W2"]["short_years"] == 0 and p["SP500"]["primary_W2"]["bot_final"] >= p["SP500"]["primary_W2"]["hold_final"]
    weak = any(p[a]["primary_W2"]["excess"][1] <= 0 for a in ("BTC", "ETH"))
    verdict = {"P1": P1, "P2": P2, "PASS": P1 and P2, "weak": bool(P1 and P2 and weak)}
    out_f.write_text(json.dumps({"results": results, "verdict": verdict}, indent=1))
    for tag in ("primary_W2", "W3", "spot_W2"):
        print(f"\n=== {tag} ===  (final value of $1 / worst drawdown / CAGR; excess = annualised log excess with 95% interval)")
        for a, row in results.items():
            r = row[tag]
            extra = f" | beats {r['random_pct']:.0%} of random-choice bots (median {r['random_median']:.2f})" if "random_pct" in r else ""
            print(f"{a:8s} {r['start']}..{r['end']}  bot {r['bot_final']:7.2f} ({r['bot_dd']:+.0%}, {r['bot_cagr']:+.1%})  hold {r['hold_final']:7.2f} "
                  f"({r['hold_dd']:+.0%}, {r['hold_cagr']:+.1%})  excess {r['excess'][0]:+.1%} [{r['excess'][1]:+.1%},{r['excess'][2]:+.1%}]  "
                  f"short years {r['short_years']}{extra}")
            print(f"           picks: {r['picks']}")
    print("\nVERDICT:", verdict)


if __name__ == "__main__":
    main()
