# Research script (2026-10-01, night): put EVERY tool together as long/short votes. Can the combined vote beat buying and holding?
# Run from the repo root:  python scripts/research/all_tools_longshort_test.py        (writes scripts/research/_work/all_tools.json)
"""
The user's question: "is it impossible to improve buy and hold with the right longs and shorts, using every one of those tools?"
So: the KNN, TimesFM, the pretrained network and the market-context model each cast a LONG or SHORT vote per asset per week, the
votes are combined, and the combination is traded for real (weekly, next-close execution, costs, borrow fees, financing for leverage)
on the nine assets, then compared with buying and holding.

Honest inputs only. Every signal below is out of time: the market-context model is the walk-forward one (refit yearly on earlier data), the
network is the frozen-before-2010 research network, TimesFM is zero-shot with a 512-bar context, the KNN is its walk-forward export.

PRE-REGISTERED (before any result). Votes: KNN = sign(raw vote); TimesFM = sign(predicted 21-day return); market context and network =
+1 if the asset's P(up) is above the median of that asset's earlier readings (needs two years of them), else -1. Combined score = the
mean of the votes available that week (needs at least three of the four). Rules, weekly, decided at the close, traded at the next close:
  LF   long when score > 0, else flat            LS   long when score > 0, short when score < 0, flat at 0
  LSu  long/short only when every available voice agrees (unanimous), else flat
each at 1x and 2x. Costs: 5 bps per unit traded; shorts pay 1% a year borrow and earn the risk-free rate on their proceeds; money borrowed above 100% pays risk-free + 0.5%.
Portfolio results are the equal-weight weekly portfolio of the nine assets.
The combined vote "improves buy and hold" only if, on that pooled portfolio, it beats buy-and-hold on CAGR AND Sharpe AND beats at least 95% of
300 random-vote strategies that have the same long/short mix (circular time shifts of the same score series, independent per asset), AND has a higher
Sharpe than buy-and-hold in at least six of the nine assets.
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
from scipy.stats import rankdata      # noqa: E402

from better_brain_test import french_factors, stats   # noqa: E402
from core import market_context as mc, regime_model as rm   # noqa: E402
from core.timesfm_backtest import load_closes          # noqa: E402
from core.validation import load_predictions           # noqa: E402
from train_eval import APP, Universe, WORK             # noqa: E402

DATA = ROOT / "matlab_engine" / "data"
OUT = ROOT / "scripts" / "research" / "_work" / "all_tools.json"
BORROW_FEE, SPREAD, COST = 0.01, 0.005, 5e-4
NN_FILES = ("preds_A_gru_s0.npz", "preds_A_gru_s1.npz", "preds_A_transformer_s0.npz", "preds_A_transformer_s1.npz")
VOICES = ("ctx", "nn", "tfm", "knn")
N_NULL = 300


# ------------------------------------------------------------------------------------------------ signals
def calendar_returns():
    out = {}
    for a in APP:
        c = load_closes(a)
        c.index = pd.DatetimeIndex(c.index).tz_localize(None) if pd.DatetimeIndex(c.index).tz is not None else pd.DatetimeIndex(c.index)
        c = c[~c.index.duplicated()].sort_index()
        out[a] = c.pct_change().dropna()
    return out


def raw_signals(rets):
    """asset -> DataFrame indexed by the information date with columns ctx, nn, tfm, knn (raw values, NaN where a voice has no reading)."""
    U = Universe()
    parts = [np.load(WORK / f) for f in NN_FILES]
    idx = parts[0]["idx"]
    assert all((q["idx"] == idx).all() for q in parts)
    p_nn = np.mean([rankdata(q["p"]) / len(idx) for q in parts], axis=0)
    inv = {v: k for k, v in APP.items()}
    nn = pd.DataFrame({"asset": [inv.get(str(U.names[s])) for s in U.sid[idx]], "date": pd.to_datetime(U.dates[idx], unit="D").normalize(), "nn": p_nn}).dropna(subset=["asset"])
    D = rm.build_dataset(panel=mc.load_panel(refresh=False))
    wf = rm.walk_forward(D).rename(columns={"asset_id": "asset", "p_up": "ctx"})[["date", "asset", "ctx"]]
    wf["date"] = pd.to_datetime(wf["date"]).dt.normalize()
    sig = {}
    for a in APP:
        cols = []
        g = nn[nn["asset"] == a].drop_duplicates("date")
        cols.append(pd.Series(g["nn"].values, index=pd.DatetimeIndex(g["date"]), name="nn"))
        g = wf[wf["asset"] == a].drop_duplicates("date")
        cols.append(pd.Series(g["ctx"].values, index=pd.DatetimeIndex(g["date"]), name="ctx"))
        f = DATA / f"{a}_timesfm_oos.csv"
        if f.exists():
            t = pd.read_csv(f, parse_dates=["date"])
            t = t[t["context"] == 512].drop_duplicates("date")
            cols.append(pd.Series(t["tfm_ret_pct"].values, index=pd.DatetimeIndex(pd.to_datetime(t["date"]).dt.normalize()), name="tfm"))
        kdf = load_predictions(a)
        if kdf is not None and not kdf.empty:
            kdf = kdf[kdf["raw_dir"] != 0].copy()
            kdf["knn"] = kdf["raw_dir"] * kdf["confidence"]
            cal = pd.Series(sorted(rets[a].index))
            mp = dict(zip(cal, cal.shift(1)))                      # the export's date is the bar AFTER the one its features describe
            kdf["date"] = pd.to_datetime(kdf["date"]).dt.normalize().map(mp)
            kdf = kdf.dropna(subset=["date"]).drop_duplicates("date")
            cols.append(pd.Series(kdf["knn"].values, index=pd.DatetimeIndex(kdf["date"]), name="knn"))
        sig[a] = pd.concat(cols, axis=1).sort_index()
    return sig


def asof(series, dates, max_age_days=10):
    """Latest reading at or before each date, no older than max_age_days."""
    s = series.dropna().sort_index()
    left = pd.DataFrame({"we": pd.DatetimeIndex(dates)})
    right = pd.DataFrame({"sdate": s.index, "x": s.values})
    m = pd.merge_asof(left.sort_values("we"), right.sort_values("sdate"), left_on="we", right_on="sdate", tolerance=pd.Timedelta(days=max_age_days), direction="backward")
    return pd.Series(m["x"].values, index=m["we"].values)


def weekly_votes(sig, r):
    """Votes at each week-end of the asset's own calendar, using only information dated on or before that day."""
    week_end = r.groupby(r.index.to_period("W-FRI")).tail(1).index
    out = pd.DataFrame(index=week_end, columns=list(VOICES), dtype=float)
    for v in VOICES:
        if v not in sig.columns or sig[v].dropna().empty:
            continue
        aligned = asof(sig[v], week_end).reindex(week_end)
        if v in ("tfm", "knn"):
            out[v] = np.sign(aligned.values)
        else:                                                       # P(up) readings: above the median of the asset's EARLIER readings (at least two years of weeks)
            vals = aligned.values
            vote = np.full(len(vals), np.nan)
            for i in range(len(vals)):
                if np.isnan(vals[i]):
                    continue
                past = vals[:max(i - 5, 0)]
                past = past[~np.isnan(past)]
                if len(past) >= 104:
                    vote[i] = 1.0 if vals[i] > np.median(past) else -1.0
            out[v] = vote
    return out


def combine(votes, min_voices=3):
    n = votes.notna().sum(axis=1)
    mean = votes.mean(axis=1).where(n >= min_voices)
    unanimous = mean.where(mean.abs() == 1.0)                       # every available voice agrees
    return mean, unanimous


# ------------------------------------------------------------------------------------------------ trading
def run_positions(weekly_pos, r, rf, shift=2):
    """weekly_pos: exposure decided at week-ends (fraction of equity, negative = short). Returns daily strategy returns."""
    years = (r.index[-1] - r.index[0]).days / 365.25
    bpy = len(r) / years
    rfd = rf.reindex(rf.index.union(r.index)).ffill().reindex(r.index).fillna(0.0)
    rf_bar = rfd * 252.0 / bpy
    e = weekly_pos.reindex(r.index).ffill()
    pos = e.shift(shift)
    valid = pos.notna()
    pos = pos.fillna(0.0)
    longp, shortp = pos.clip(lower=0), (-pos).clip(lower=0)
    cash = (1 - longp.clip(upper=1)) * rf_bar + shortp * rf_bar
    ret = pos * r + cash - (longp - 1).clip(lower=0) * (rf_bar + SPREAD / bpy) - shortp * BORROW_FEE / bpy - pos.diff().abs().fillna(0.0) * COST
    return ret.clip(lower=-1.0).where(valid)


def positions(score, unanimous, rule, L):
    if rule == "LF":
        return (score > 0).astype(float).where(score.notna()) * L
    if rule == "LS":
        return np.sign(score) * L
    if rule == "LSu":
        return unanimous.fillna(0.0).where(score.notna()) * L
    raise ValueError(rule)


def weekly(r):
    w = (1 + r.dropna()).groupby(r.dropna().index.to_period("W-FRI")).prod() - 1
    w.index = w.index.to_timestamp(how="end").normalize()
    return w


def pooled(rets, start=None):
    """Equal-weight WEEKLY portfolio (weeks in which every asset has a return): crypto trades 7 days, the rest 5, so daily pooling would mix calendars."""
    df = pd.DataFrame({k: weekly(v) for k, v in rets.items()})
    if start is not None:
        df = df.loc[start:]
    return df.dropna().mean(axis=1)


def line(label, m):
    return f"{label:26} CAGR {m['cagr']*100:6.1f}%  Sharpe {m['sharpe']:5.2f}  maxDD {m['max_dd']*100:6.1f}%"


def main():
    fac = french_factors()
    rf = fac["RF"].dropna()
    rets = calendar_returns()
    sig = raw_signals(rets)
    votes, comb = {}, {}
    print("voice availability (weekly votes):")
    for a in APP:
        v = weekly_votes(sig[a], rets[a])
        votes[a] = v
        comb[a] = combine(v)
        have = {k: (str(v[k].dropna().index[0].date()) if v[k].notna().any() else "-") for k in VOICES}
        print(f"  {a:8} first vote: ctx {have['ctx']}  nn {have['nn']}  tfm {have['tfm']}  knn {have['knn']} | weeks with >=3 voices: {int(comb[a][0].notna().sum())}")

    results = {"per_asset": {}, "pooled": {}, "voices_alone": {}, "null": {}}
    rules = [("LF", 1), ("LS", 1), ("LSu", 1), ("LF", 2), ("LS", 2)]
    strat = {f"{rule}x{L}": {} for rule, L in rules}
    bh, bh2, first_valid = {}, {}, {}
    for a in APP:
        s, u = comb[a]
        first = s.dropna().index[0] + pd.Timedelta(days=3)
        first_valid[a] = first
        r = rets[a].loc[first:]
        bh[a] = r
        yrs = (r.index[-1] - r.index[0]).days / 365.25
        bpy = len(r) / yrs
        rfd = rf.reindex(rf.index.union(r.index)).ffill().reindex(r.index).fillna(0.0)
        bh2[a] = (2 * r - (rfd * 252.0 + SPREAD) / bpy).clip(lower=-1.0)
        for rule, L in rules:
            strat[f"{rule}x{L}"][a] = run_positions(positions(s, u, rule, L), rets[a], rf).loc[first:].dropna()

    print("\nPER ASSET, from the first week with at least three voices:  CAGR / Sharpe (excess of cash) / worst drawdown")
    print(f"{'asset':8} {'from':10} {'buy&hold':>22} {'LF x1':>22} {'LS x1':>22} {'LSu x1':>22} {'LS x2':>22}")
    beat = {k: {"cagr": 0, "sharpe": 0, "dd": 0} for k in strat}
    for a in APP:
        m0 = stats(bh[a], rf)
        row = {"from": str(bh[a].index[0].date()), "bh": m0}
        txt = f"{a:8} {row['from']:10} {m0['cagr']*100:6.1f}%/{m0['sharpe']:5.2f}/{m0['max_dd']*100:5.0f}%"
        for k in ("LFx1", "LSx1", "LSux1", "LSx2"):
            m = stats(strat[k][a], rf)
            row[k] = m
            txt += f" {m['cagr']*100:6.1f}%/{m['sharpe']:5.2f}/{m['max_dd']*100:5.0f}%"
        for k in strat:
            m = stats(strat[k][a], rf)
            beat[k]["cagr"] += int(m["cagr"] > m0["cagr"])
            beat[k]["sharpe"] += int(m["sharpe"] > m0["sharpe"])
            beat[k]["dd"] += int(abs(m["max_dd"]) < abs(m0["max_dd"]))
        results["per_asset"][a] = {k: ({kk: round(float(vv), 4) for kk, vv in v.items()} if isinstance(v, dict) else v) for k, v in row.items()}
        print(txt)
    n_assets = len(APP)
    print("\nIn how many of the nine assets does each rule beat buy-and-hold?  (CAGR / Sharpe / smaller drawdown)")
    for k in strat:
        print(f"  {k:7} {beat[k]['cagr']}/{n_assets}   {beat[k]['sharpe']}/{n_assets}   {beat[k]['dd']}/{n_assets}")
    results["beat_counts"] = beat

    start = max(first_valid.values()) + pd.Timedelta(days=14)
    print(f"\nPOOLED equal-weight weekly portfolio of the nine assets from {start.date()} (every asset has a combined vote from then on)")
    pm = {"buy & hold": stats(pooled(bh, start), rf), "buy & hold 2x": stats(pooled(bh2, start), rf)}
    for k in strat:
        pm[k] = stats(pooled(strat[k], start), rf)
    for k, m in pm.items():
        print("  " + line(k, m))
    results["pooled"] = {k: {kk: round(float(vv), 4) for kk, vv in m.items()} for k, m in pm.items()}

    print(f"\nNULL: {N_NULL} random-vote strategies (the same score series circularly shifted by a random time, independently per asset), LS x1 and LF x1")
    rng = np.random.default_rng(11)
    null = {"LS": [], "LF": []}
    base_scores = {a: comb[a][0].dropna() for a in APP}
    for _ in range(N_NULL):
        shifted = {}
        for a in APP:
            s = base_scores[a]
            k = int(rng.integers(26, max(len(s) - 26, 27)))
            shifted[a] = pd.Series(np.roll(s.values, k), index=s.index)
        for rule in ("LS", "LF"):
            rr = {a: run_positions(positions(shifted[a], None, rule, 1), rets[a], rf).loc[first_valid[a]:].dropna() for a in APP}
            m = stats(pooled(rr, start), rf)
            null[rule].append((m["cagr"], m["sharpe"], m["max_dd"]))
    for rule in ("LS", "LF"):
        arr = np.array(null[rule])
        actual = pm[f"{rule}x1"]
        pct_sharpe = float((arr[:, 1] < actual["sharpe"]).mean() * 100)
        pct_cagr = float((arr[:, 0] < actual["cagr"]).mean() * 100)
        print(f"  {rule}x1: actual CAGR {actual['cagr']*100:5.1f}% Sharpe {actual['sharpe']:.2f} | random-vote CAGR median {np.median(arr[:,0])*100:5.1f}% (5-95%: {np.percentile(arr[:,0],5)*100:5.1f} to {np.percentile(arr[:,0],95)*100:5.1f}), "
              f"Sharpe median {np.median(arr[:,1]):.2f} (5-95%: {np.percentile(arr[:,1],5):.2f} to {np.percentile(arr[:,1],95):.2f}) -> actual Sharpe beats {pct_sharpe:.0f}% of random, CAGR {pct_cagr:.0f}%")
        results["null"][rule] = {"actual": {k: round(float(v), 4) for k, v in actual.items()}, "null_sharpe_pct_beaten": pct_sharpe, "null_cagr_pct_beaten": pct_cagr,
                                 "null_sharpe_median": float(np.median(arr[:, 1])), "null_sharpe_p5_p95": [float(np.percentile(arr[:, 1], 5)), float(np.percentile(arr[:, 1], 95))],
                                 "null_cagr_median": float(np.median(arr[:, 0]))}

    print("\nEACH VOICE ALONE as a long/short x1 rule (pooled equal-weight weekly, the same window), against buy and hold on the same assets:")
    for v in VOICES:
        rr, bb = {}, {}
        for a in APP:
            vv = votes[a][v]
            if vv.notna().sum() < 52:
                continue
            rr[a] = run_positions(vv, rets[a], rf).loc[first_valid[a]:].dropna()
            bb[a] = rets[a].loc[first_valid[a]:]
        if len(rr) < 5:
            print(f"  {v:4} (too few assets with votes)")
            continue
        m = stats(pooled(rr, start), rf)
        bhm = stats(pooled(bb, start), rf)
        results["voices_alone"][v] = {"n_assets": len(rr), **{k: round(float(x), 4) for k, x in m.items()}, "bh_cagr": round(float(bhm["cagr"]), 4), "bh_sharpe": round(float(bhm["sharpe"]), 4)}
        print(f"  {v:4} ({len(rr)} assets)  LS x1 CAGR {m['cagr']*100:6.1f}% Sharpe {m['sharpe']:5.2f} maxDD {m['max_dd']*100:6.1f}%   | buy and hold: CAGR {bhm['cagr']*100:6.1f}% Sharpe {bhm['sharpe']:5.2f}")

    cond = {}
    for k in ("LSx1", "LFx1", "LSux1"):
        cond[k] = bool(pm[k]["cagr"] > pm["buy & hold"]["cagr"] and pm[k]["sharpe"] > pm["buy & hold"]["sharpe"] and beat[k]["sharpe"] >= 6)
    cond["null_ls_95"] = bool(results["null"]["LS"]["null_sharpe_pct_beaten"] >= 95)
    cond["null_lf_95"] = bool(results["null"]["LF"]["null_sharpe_pct_beaten"] >= 95)
    print("\nPRE-REGISTERED RULE (pooled CAGR and Sharpe above buy-and-hold, at least 6 of 9 assets on Sharpe, and above 95% of random votes):")
    for k, name in (("LSx1", "ls"), ("LFx1", "lf")):
        ok = cond[k] and cond[f"null_{name}_95"]
        print(f"  {k:6} pooled beats BH on CAGR and Sharpe and >=6/9 assets: {'yes' if cond[k] else 'NO '};  beats 95% of random votes: {'yes' if cond['null_' + name + '_95'] else 'NO '}   => {'PASS' if ok else 'fail'}")
    results["rule"] = cond
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    main()
