# Research script (2026-10-01): can a RULE beat buy-and-hold where it matters (crashes) without giving up the return?
# Run from the repo root:  python scripts/research/better_brain_test.py        (writes scripts/research/_work/better_brain.json)
"""
PRE-REGISTRATION (written before any result was seen)

Question (from the user): "buying and holding in crashes cannot be better than a good strategy; can we build a better brain?"
So the test is whether a simple, standard rule matches or beats buy-and-hold on RISK-ADJUSTED terms and in crashes, and what it costs.

Data, all survivor-free or independent of the hub's assets:
  * Ken French's US market (value-weighted, all listed US stocks incl. delisted), daily total return, 1926-07 .. 2026, plus the daily
    risk-free rate. Cash earns the risk-free rate; money borrowed above 100% pays risk-free + 0.5% a year.
  * Ken French's 49 industry portfolios (for the multi-asset Trade Brain variants).
  * 31 world stock indices (1965-2026, price indices: a flat 2% a year is added as a dividend proxy; US risk-free as cash).

Candidates, fixed here with textbook parameters, NOT tuned (12 in all; every one is reported, none is dropped):
  single series:  SMA200      hold when the close is above its 200-day average (Faber 2007), else cash
                  TSMOM12     hold when the 12-month return is positive (Moskowitz-Ooi-Pedersen 2012), else cash
                  TREND3      the average of three trend flags (50/200 cross, close above the 200-day, 12-month return > 0)
                  VM10, VM15  exposure = target volatility / trailing 63-day volatility, never above 100% (10% or 15% a year)
                  VM15x1.5    the same with leverage up to 150% (the only candidate that can add return)
                  TREND3xVM15 trend flags multiplied by the 15% volatility rule
                  DD15        hold unless the close is more than 15% below its 252-day high (a "stop-loss" rule)
  multi-asset:    TB10, TB15, TB10+trend, TB15+trend   the hub's Trade Brain on the 49 industries (10% / 15% target, with and without
                  the per-asset trend filter), cash earning the risk-free rate
Timing is the Trade Brain's: decided at the close of the last trading day of the week, traded at the next close, earning from the one
after. Costs: 5 bps per unit of exposure traded (single series), the Trade Brain's own 3 bps on the industries.

Pass rule (fixed now). A candidate "beats buy-and-hold on a risk-adjusted basis" only if ALL of:
  1. Sharpe ratio (excess of cash) above the market's over the whole history AND in at least 3 of the 4 eras
     (1927-49, 1950-89, 1990-2009, 2010-26);
  2. whole-history maximum drawdown at most 60% of the market's (the market's is about -84%, so -50% or better);
  3. whole-history CAGR no more than 1.5 points below the market's;
  4. on the 31 world indices (rule vs that index bought and held): higher Sharpe in at least 70% of them AND smaller maximum drawdown in at least 70%.
It "beats buy-and-hold outright" only if it also has a higher whole-history CAGR. The multi-asset variants are judged on 1-3 against the
market and are also shown against equal-weighted industries with no risk control.
"""
import io
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "research" / "global_nn"))
from build_universe import RAW, WORK, french                      # noqa: E402
from core.trade_brain import BrainConfig, TradeBrain                # noqa: E402

OUT = ROOT / "scripts" / "research" / "_work" / "better_brain.json"
START = pd.Timestamp("1927-07-01")
ERAS = [("1927-1949", "1927-07-01", "1949-12-31"), ("1950-1989", "1950-01-01", "1989-12-31"),
        ("1990-2009", "1990-01-01", "2009-12-31"), ("2010-2026", "2010-01-01", None)]
STRESS = [("1929-32 crash", "1929-09-01", "1932-06-30"), ("1973-74 bear", "1973-01-01", "1974-12-31"),
          ("2000-02 dot-com", "2000-03-01", "2002-10-31"), ("2008-09 crisis", "2007-10-01", "2009-03-31"),
          ("Feb-Mar 2020", "2020-02-19", "2020-03-23"), ("2022 bear", "2022-01-03", "2022-10-12")]
COST = 5e-4
LEV_SPREAD = 0.005
SINGLE = ["SMA200", "TSMOM12", "TREND3", "VM10", "VM15", "VM15x1.5", "TREND3xVM15", "DD15"]
UNLEVERED = [s for s in SINGLE if s != "VM15x1.5"]


# --------------------------------------------------------------------------------------------- data
def french_factors():
    z = zipfile.ZipFile(RAW / "french_fac.zip")
    lines = z.read(z.namelist()[0]).decode("latin-1").splitlines()
    start = next(i for i, l in enumerate(lines) if re.match(r"^\s*,", l))
    rows = []
    for l in lines[start + 1:]:
        if not re.match(r"^\s*\d{8}", l):
            break
        rows.append(l)
    cols = [c.strip() for c in lines[start].split(",")][1:]
    df = pd.read_csv(io.StringIO("\n".join(rows)), header=None, names=["date"] + cols)
    df["date"] = pd.to_datetime(df["date"].astype(str).str.strip(), format="%Y%m%d")
    return df.set_index("date").replace([-99.99, -999], np.nan) / 100.0


def world_indices():
    d = np.load(WORK / "universe.npz", allow_pickle=True)
    names, kinds, off, dates, rets = d["names"], d["kinds"], d["offsets"], d["dates"], d["rets"]
    out = {}
    for i, k in enumerate(kinds):
        if k != "index":
            continue
        s, e = off[i], off[i + 1]
        idx = pd.to_datetime(dates[s:e].astype("datetime64[D]"))
        out[str(names[i]).replace("Y_", "")] = pd.Series(np.expm1(rets[s:e].astype(float)), index=idx)
    return out


# --------------------------------------------------------------------------------------------- metrics
def stats(r, rf, start=None, end=None):
    r = r.loc[start:end].dropna()
    if len(r) < 60 or r.std() == 0:
        return None
    years = (r.index[-1] - r.index[0]).days / 365.25
    ppy = len(r) / years
    eq = (1 + r).cumprod()
    ex = r - rf.reindex(r.index).fillna(0.0)
    dd = eq / eq.cummax() - 1
    cagr = float(eq.iloc[-1] ** (1 / years) - 1)
    mdd = float(dd.min())
    yearly = (1 + r).groupby(r.index.year).prod() - 1
    return {"years": round(years, 1), "cagr": cagr, "vol": float(r.std() * np.sqrt(ppy)), "sharpe": float(ex.mean() / ex.std() * np.sqrt(ppy)),
            "max_dd": mdd, "calmar": cagr / abs(mdd) if mdd < 0 else None, "worst_year": float(yearly.min())}


def window_return(r, a, b):
    rr = r.loc[a:b]
    eq = (1 + rr).cumprod()
    return float(eq.iloc[-1] - 1), float((eq / eq.cummax() - 1).min())


# --------------------------------------------------------------------------------------------- rules
def ppy_series(r):
    return r.rolling("365D").count().clip(lower=200)          # about 252 after 1952, about 300 before (Saturdays traded)


def signals(r):
    px = (1 + r).cumprod()
    ppy = ppy_series(r)
    sma200 = px.rolling(200, min_periods=200).mean()
    sma50 = px.rolling(50, min_periods=50).mean()
    ok = sma200.notna() & px.shift(252).notna()
    f_sma = (px > sma200).astype(float)
    f_cross = (sma50 > sma200).astype(float)
    f_mom = (px / px.shift(252) - 1 > 0).astype(float)
    vol = r.rolling(63, min_periods=63).std() * np.sqrt(ppy)
    vm15 = (0.15 / vol).clip(upper=1.0)
    trend3 = (f_sma + f_cross + f_mom) / 3
    high = px.rolling(252, min_periods=252).max()
    s = {"SMA200": f_sma, "TSMOM12": f_mom, "TREND3": trend3, "VM10": (0.10 / vol).clip(upper=1.0), "VM15": vm15,
         "VM15x1.5": (0.15 / vol).clip(upper=1.5), "TREND3xVM15": trend3 * vm15, "DD15": ((px / high - 1) > -0.15).astype(float)}
    return {k: v.where(ok & vol.notna()) for k, v in s.items()}


def run_rule(exposure, r, rf):
    """Weekly decision, traded at the next close, earning from the one after (the Trade Brain's timing); cash earns the risk-free rate."""
    ppy = ppy_series(r)
    week_end = r.groupby(r.index.to_period("W-FRI")).tail(1).index
    e = exposure.where(exposure.index.isin(week_end)).ffill()
    pos = e.shift(2)
    valid = pos.notna()
    pos = pos.fillna(0.0)
    rf_d = rf.reindex(r.index).ffill().fillna(0.0)
    ret = pos * r + (1 - pos) * rf_d - (pos - 1).clip(lower=0) * LEV_SPREAD / ppy - pos.diff().abs().fillna(0.0) * COST
    return ret.where(valid), pos


def scale_to_vol(ret, target_vol, rf, cap=2.0):
    """Hypothetical: lever the strategy up (or down) so that its volatility equals the market's, borrowing at risk-free + 0.5%."""
    ppy = ppy_series(ret.dropna())
    L = min(cap, target_vol / max(float(ret.std() * np.sqrt(252)), 1e-9))
    rf_d = rf.reindex(ret.index).ffill().fillna(0.0)
    return ret * L + (1 - L) * rf_d - max(L - 1, 0) * LEV_SPREAD / 252, L


def paired_bootstrap(a, b, n=2000, block=26, seed=7):
    """95% interval for Sharpe(a) - Sharpe(b) on weekly returns, moving-block bootstrap, paired."""
    wa = (1 + a).groupby(a.index.to_period("W-FRI")).prod() - 1
    wb = (1 + b).groupby(b.index.to_period("W-FRI")).prod() - 1
    wa, wb = wa.align(wb, join="inner")
    x, y = wa.values, wb.values
    m = len(x)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(m / block))
    diffs = []
    for _ in range(n):
        starts = rng.integers(0, m - block, nb)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:m]
        xa, yb = x[idx], y[idx]
        diffs.append(xa.mean() / xa.std() - yb.mean() / yb.std())
    d = np.array(diffs) * np.sqrt(52)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def fmt(m):
    return f"CAGR {m['cagr']*100:5.1f}%  vol {m['vol']*100:5.1f}%  Sharpe {m['sharpe']:5.2f}  maxDD {m['max_dd']*100:6.1f}%  Calmar {m['calmar']:5.2f}"


# --------------------------------------------------------------------------------------------- post-hoc robustness
def tb_variants(close, classes, rf, label_prefix=""):
    """The four Trade Brain variants plus equal weights (no risk control) on any close-price panel; cash earns the risk-free rate."""
    rf_d = rf.reindex(close.index).ffill().fillna(0.0)
    out = {}
    brain0 = TradeBrain(classes, BrainConfig(target_vol=0.10))
    out["EW (no risk control)"] = brain0.equal_weight(close)
    for label, tv, tf in (("TB10", 0.10, False), ("TB15", 0.15, False), ("TB10+trend", 0.10, True), ("TB15+trend", 0.15, True)):
        b = TradeBrain(classes, BrainConfig(target_vol=tv, trend_filter=tf))
        r, held = b.backtest(close)
        out[label] = r + (1 - held.sum(axis=1)).clip(lower=0) * rf_d
    return out


def posthoc_checks(rf):
    """Run AFTER the pre-registered result, to see whether the best multi-asset variant survives on data it was not looked at on."""
    out = {}
    print("=" * 100 + "\nPOST-HOC ROBUSTNESS (not part of the pre-registered rule)\n" + "=" * 100)

    # A. the 31 world indices as one Trade Brain portfolio (independent markets, 1995-2026)
    wi = world_indices()
    px = {}
    for name, simple in wi.items():
        simple = simple.sort_index()
        simple = simple[~simple.index.duplicated()] + 0.02 / 252
        px[name] = (1 + simple).cumprod()
    master = px["^GSPC"].index
    close = pd.DataFrame({k: v.reindex(master).ffill(limit=5) for k, v in px.items()}).loc["1990-01-01":]
    close = close.loc[:, close.notna().sum() > 252 * 3]
    classes = {c: "index" for c in close.columns}
    res = tb_variants(close, classes, rf)
    sp = close["^GSPC"].pct_change().fillna(0.0)
    res["S&P 500 buy & hold"] = sp
    print(f"\nA. {close.shape[1]} world indices as one portfolio, {close.index[0].date()} .. {close.index[-1].date()} (weights only among indices that already exist)")
    out["A_world_indices"] = {}
    for n, r in res.items():
        m = stats(r, rf, "1996-01-01", None)
        out["A_world_indices"][n] = {k: (None if v is None else round(v, 4)) for k, v in m.items()}
        print(f"  {n:24} {fmt(m)}")
    for label, a, b in (("2000-02 dot-com", "2000-03-01", "2002-10-31"), ("2008-09 crisis", "2007-10-01", "2009-03-31"), ("Feb-Mar 2020", "2020-02-19", "2020-03-23")):
        line = f"  {label:16}"
        for n in ("EW (no risk control)", "TB10", "TB10+trend", "S&P 500 buy & hold"):
            ret, dd = window_return(res[n], a, b)
            line += f"  {n.split(' (')[0]} {ret*100:6.1f}%/{dd*100:6.1f}%"
        print(line)

    # B. the hub's own assets (survivors, so buy-and-hold is flattered): does the trend filter still cut the drawdowns?
    from core.trade_brain import _asset_registry, classify, load_app_closes
    assets = _asset_registry()
    cl = load_app_closes(assets)
    cls = {a["id"]: classify(a) for a in assets}
    held_ok = [c for c in cl.columns if cls.get(c) not in ("fx", "future")]
    cl = cl[held_ok]
    res2 = tb_variants(cl, {c: cls[c] for c in held_ok}, rf)
    print(f"\nB. the hub's own {len(held_ok)} held assets ({', '.join(held_ok)}), {cl.index[0].date()} .. {cl.index[-1].date()}  (survivors: buy-and-hold is flattered)")
    out["B_hub_assets"] = {}
    for per, a in (("since 2010", "2010-01-01"), ("since 2018", "2018-01-01")):
        print(f"  {per}")
        out["B_hub_assets"][per] = {}
        for n, r in res2.items():
            m = stats(r, rf, a, None)
            if m is None:
                continue
            out["B_hub_assets"][per][n] = {k: (None if v is None else round(v, 4)) for k, v in m.items()}
            print(f"    {n:24} {fmt(m)}")
    return out


# --------------------------------------------------------------------------------------------- main
def main():
    fac = french_factors()
    rf = fac["RF"].dropna()
    mkt = (fac["Mkt-RF"] + fac["RF"]).dropna()
    mkt = mkt.loc[START - pd.Timedelta(days=400):]
    sig = signals(mkt)
    results = {"series": {}, "eras": {}, "stress": {}, "indices": {}, "preregistered_pass": {}}

    rets = {"BH": mkt.copy()}
    pos_by = {}
    for name in SINGLE:
        rets[name], pos_by[name] = run_rule(sig[name], mkt, rf)

    # multi-asset Trade Brain variants on the 49 industries
    fr = french()
    ind = {k: v[0] for k, v in fr.items() if k.startswith("FF49_")}
    close = pd.DataFrame({k: np.exp(s.cumsum()) for k, s in ind.items()}).sort_index().ffill()
    classes = {c: "index" for c in close.columns}
    rf_d = rf.reindex(close.index).ffill().fillna(0.0)
    brain0 = TradeBrain(classes, BrainConfig(target_vol=0.10))
    ew = brain0.equal_weight(close)
    rets["EW49"] = ew
    for label, tv, tf in (("TB10", 0.10, False), ("TB15", 0.15, False), ("TB10+trend", 0.10, True), ("TB15+trend", 0.15, True)):
        b = TradeBrain(classes, BrainConfig(target_vol=tv, trend_filter=tf))
        r, held = b.backtest(close)
        rets[label] = r + (1 - held.sum(axis=1)).clip(lower=0) * rf_d          # idle cash earns the risk-free rate
        pos_by[label] = held.sum(axis=1)

    names = ["BH"] + SINGLE + ["TB10", "TB15", "TB10+trend", "TB15+trend", "EW49"]
    print(f"\nWHOLE HISTORY {START.date()} .. {mkt.index[-1].date()}  (cash earns the risk-free rate; benchmark = French US market, total return)\n")
    whole = {}
    for n in names:
        m = stats(rets[n], rf, START, None)
        whole[n] = m
        inv = float(pos_by[n].loc[START:].mean()) if n in pos_by else 1.0
        print(f"{n:12} {fmt(m)}   worst year {m['worst_year']*100:6.1f}%   avg invested {inv*100:5.1f}%")
    results["series"] = {n: {k: (None if v is None else round(v, 4)) for k, v in whole[n].items()} for n in names}

    print("\nBY ERA  (Sharpe / maxDD / CAGR)")
    results["eras"] = {}
    for era, a, b in ERAS:
        results["eras"][era] = {}
        print(f"\n{era}")
        for n in names:
            m = stats(rets[n], rf, a, b)
            results["eras"][era][n] = {k: (None if v is None else round(v, 4)) for k, v in m.items()}
            print(f"  {n:12} Sharpe {m['sharpe']:5.2f}  maxDD {m['max_dd']*100:6.1f}%  CAGR {m['cagr']*100:5.1f}%")

    print("\nSTRESS WINDOWS  (return in window / worst peak-to-trough inside it)")
    results["stress"] = {}
    for label, a, b in STRESS:
        results["stress"][label] = {}
        line = f"{label:16}"
        for n in ["BH", "SMA200", "TREND3", "VM15", "TREND3xVM15", "DD15", "TB10", "TB10+trend"]:
            ret, dd = window_return(rets[n], a, b)
            results["stress"][label][n] = {"return": round(ret, 4), "max_dd": round(dd, 4)}
            line += f"  {n} {ret*100:6.1f}%/{dd*100:6.1f}%"
        print(line)

    # hypothetical: levered to the market's volatility
    print("\nIf lever-adjusted to the market's own volatility (hypothetical, borrowing at risk-free + 0.5%, cap 2x):")
    mvol = whole["BH"]["vol"]
    results["equal_vol"] = {}
    for n in ["SMA200", "TSMOM12", "TREND3", "VM10", "VM15", "TREND3xVM15", "DD15", "TB10", "TB15", "TB10+trend", "TB15+trend"]:
        r_all = rets[n].loc[START:].dropna()
        lev, L = scale_to_vol(r_all, mvol, rf)
        m = stats(lev, rf, START, None)
        results["equal_vol"][n] = {"leverage": round(L, 2), "cagr": round(m["cagr"], 4), "sharpe": round(m["sharpe"], 3), "max_dd": round(m["max_dd"], 4)}
        print(f"  {n:12} x{L:4.2f}  CAGR {m['cagr']*100:5.1f}%  maxDD {m['max_dd']*100:6.1f}%   (market: CAGR {whole['BH']['cagr']*100:.1f}%  maxDD {whole['BH']['max_dd']*100:.1f}%)")

    # uncertainty of the Sharpe difference on the whole history
    print("\nSharpe(rule) - Sharpe(market), whole history, 95% block-bootstrap interval:")
    results["sharpe_diff_ci"] = {}
    for n in ["SMA200", "TSMOM12", "TREND3", "VM10", "VM15", "TREND3xVM15", "DD15", "TB10", "TB10+trend"]:
        a = rets[n].loc[START:].dropna()
        lo, hi = paired_bootstrap(a, rets["BH"].loc[a.index])
        d = whole[n]["sharpe"] - whole["BH"]["sharpe"]
        results["sharpe_diff_ci"][n] = {"diff": round(d, 3), "lo": round(lo, 3), "hi": round(hi, 3)}
        print(f"  {n:12} {d:+.2f}  [{lo:+.2f}, {hi:+.2f}]")

    # 31 world indices
    print("\nWORLD INDICES: each rule against that index bought and held (price index + 2%/yr dividend proxy; US risk-free as cash)")
    idx_res = {n: [] for n in UNLEVERED}
    for iname, simple in world_indices().items():
        simple = simple.sort_index()
        simple = simple[~simple.index.duplicated()] + 0.02 / 252
        if len(simple) < 252 * 12:
            continue
        sg = signals(simple)
        first = max(simple.index[0] + pd.Timedelta(days=400), pd.Timestamp("1966-01-01"))
        bh = stats(simple, rf, first, None)
        row = {"index": iname, "years": bh["years"], "bh": {k: round(v, 4) for k, v in bh.items() if v is not None}}
        for n in UNLEVERED:
            ret, _ = run_rule(sg[n], simple, rf)
            m = stats(ret, rf, first, None)
            if m is None:
                continue
            idx_res[n].append({"index": iname, "d_sharpe": m["sharpe"] - bh["sharpe"], "dd_ratio": m["max_dd"] / bh["max_dd"], "d_cagr": m["cagr"] - bh["cagr"],
                               "better_sharpe": m["sharpe"] > bh["sharpe"], "smaller_dd": abs(m["max_dd"]) < abs(bh["max_dd"])})
    results["indices"] = {}
    n_idx = len(idx_res["SMA200"])
    print(f"({n_idx} indices with at least 12 years)")
    print(f"{'rule':12} {'Sharpe up':>10} {'smaller DD':>11} {'median dSharpe':>15} {'median DD ratio':>16} {'median dCAGR':>13}")
    for n in UNLEVERED:
        rows = idx_res[n]
        up = np.mean([r["better_sharpe"] for r in rows]) * 100
        sd = np.mean([r["smaller_dd"] for r in rows]) * 100
        results["indices"][n] = {"n": len(rows), "pct_sharpe_up": round(up, 1), "pct_smaller_dd": round(sd, 1),
                                 "median_d_sharpe": round(float(np.median([r["d_sharpe"] for r in rows])), 3),
                                 "median_dd_ratio": round(float(np.median([r["dd_ratio"] for r in rows])), 3),
                                 "median_d_cagr": round(float(np.median([r["d_cagr"] for r in rows])), 4)}
        j = results["indices"][n]
        print(f"{n:12} {up:9.0f}% {sd:10.0f}% {j['median_d_sharpe']:+15.2f} {j['median_dd_ratio']:16.2f} {j['median_d_cagr']*100:+12.1f}%")

    # pre-registered verdicts
    print("\nPRE-REGISTERED PASS RULE")
    bh = whole["BH"]
    for n in SINGLE + ["TB10", "TB15", "TB10+trend", "TB15+trend"]:
        w = whole[n]
        eras_ok = sum(results["eras"][e][n]["sharpe"] > results["eras"][e]["BH"]["sharpe"] for e, _, _ in ERAS)
        c1 = w["sharpe"] > bh["sharpe"] and eras_ok >= 3
        c2 = abs(w["max_dd"]) <= 0.6 * abs(bh["max_dd"])
        c3 = w["cagr"] >= bh["cagr"] - 0.015
        ix = results["indices"].get(n)
        c4 = None if ix is None else bool(ix["pct_sharpe_up"] >= 70 and ix["pct_smaller_dd"] >= 70)
        passed = bool(c1 and c2 and c3 and (c4 is not False))
        outright = passed and w["cagr"] > bh["cagr"]
        results["preregistered_pass"][n] = {"sharpe_whole_and_3_of_4_eras": bool(c1), "eras_sharpe_up": int(eras_ok), "dd_at_most_60pct_of_market": bool(c2),
                                            "cagr_within_1_5pts": bool(c3), "indices_70pct": c4, "PASS": bool(passed), "beats_outright": bool(outright)}
        print(f"  {n:12} Sharpe+eras {'yes' if c1 else 'NO '} ({eras_ok}/4)  DD<=60% {'yes' if c2 else 'NO '}  CAGR gap<=1.5 {'yes' if c3 else 'NO '}  "
              f"indices>=70% {'n/a' if c4 is None else ('yes' if c4 else 'NO ')}   => {'PASS' if passed else 'fail'}{' (outright)' if outright else ''}")

    results["posthoc"] = posthoc_checks(rf)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
    print("\nsaved", OUT)


if __name__ == "__main__":
    main()
