# 2026-10-02: the user's challenge: "a strategy built on data should beat always-long ON that data, every one of them". This runs EVERY strategy family
# we discussed on each of the nine assets over its WHOLE history, with all parameters picked WITH HINDSIGHT on that same history (the best a tuner could do
# in-sample), so a rule that cannot beat buy-and-hold here has no hope out of sample. Run from the repo root: python scripts/research/in_sample_all_strategies.py
#   BH                      buy and hold
#   fixed rules             SMA200, TSMOM12, VM15, TREND3xVM15 (no parameters fitted; the whole history is its sample)
#   TREND-LF / TREND-LS     trend rule long/flat or long/short with the SMA length (20..300) chosen in hindsight by CAGR
#   LEV                     constant leverage L in {1, 1.5, 2, 3, 5} chosen in hindsight by CAGR (financing at risk-free + 0.5%, no liquidation: generous)
#   LEV-TREND              trend long/flat at leverage 1/2/3 with the best SMA length in hindsight
#   TOOLS-LF / TOOLS-LS     the four voices' weekly votes (these exist only from 2017-2021 and are themselves out-of-sample votes)
# Scored on CAGR and worst drawdown; "beats BH" = higher CAGR over the same dates.
import json, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts" / "research", ROOT / "scripts" / "research" / "global_nn"):
    sys.path.insert(0, str(p))
import numpy as np, pandas as pd
import all_tools_longshort_test as AT
import leverage_test as LV
from better_brain_test import french_factors, run_rule, signals, stats
from bracket_longshort_test import load, prepare
from core.timesfm_backtest import ASSETS

fac = french_factors(); rf = fac["RF"].dropna()
rets_cal = AT.calendar_returns(); sig = AT.raw_signals(rets_cal)
SMA_GRID = (20, 50, 100, 150, 200, 250, 300)
LEVS = (1.0, 1.5, 2.0, 3.0, 5.0)


def cagr_dd(ret, start=None):
    s = stats(ret.dropna(), rf, start=start)
    return (s["cagr"], s["max_dd"]) if s else (np.nan, np.nan)


def best(cands):
    """cands: {name: ret series}; the hindsight winner by CAGR."""
    sc = {k: cagr_dd(v)[0] for k, v in cands.items()}
    k = max(sc, key=lambda x: (sc[x] if np.isfinite(sc[x]) else -9))
    return k, cands[k]


rows, out = [], {}
for a in ASSETS:
    d = prepare(load(a), a)
    px = pd.Series(d["C"], index=d["idx"]).astype(float)
    r = px.pct_change().dropna()
    fin, bpy = LV.financing(rf, r.index)
    R = {"BH": r}
    sg = signals(r)
    for nme in ("SMA200", "TSMOM12", "VM15", "TREND3xVM15"):
        R[nme] = run_rule(sg[nme], r, rf)[0]
    lf, ls, lev3 = {}, {}, {}
    for n in SMA_GRID:
        flag = (px > px.rolling(n).mean()).astype(float).reindex(r.index)
        flag[px.rolling(n).mean().reindex(r.index).isna()] = np.nan
        lf[n] = LV.run_ls(flag, r, rf, 1.0, "LF")[0]
        ls[n] = LV.run_ls(flag, r, rf, 1.0, "LS")[0]
    k, R["TREND-LF"] = best(lf); k1 = k
    k, R["TREND-LS"] = best(ls); k2 = k
    ks = {}
    for L in (2.0, 3.0):
        c = {n: LV.run_ls((px > px.rolling(n).mean()).astype(float).reindex(r.index).where(px.rolling(n).mean().reindex(r.index).notna()), r, rf, L, "LF")[0] for n in SMA_GRID}
        ks[L], R[f"TREND-LF x{int(L)}"] = best(c)
    lev = {L: LV.levered(r, L, fin) for L in LEVS}
    kL, R["LEV best"] = best(lev)
    R["LEV 2x"] = lev[2.0]; R["LEV 3x"] = lev[3.0]
    # tools: only from their first vote
    votes = AT.weekly_votes(sig[a], rets_cal[a]); score, _ = AT.combine(votes); score = score.dropna()
    t0 = score.index[0]
    T = {"TOOLS-LF": AT.run_positions(AT.positions(score, None, "LF", 1), r, rf), "TOOLS-LS": AT.run_positions(AT.positions(score, None, "LS", 1), r, rf)}
    print(f"\n{a}: history {r.index[0].date()}..{r.index[-1].date()} ({len(r)} bars); hindsight picks: trend-LF SMA{k1}, trend-LS SMA{k2}, best leverage {kL}x, x2 trend SMA{ks[2.0]}, x3 trend SMA{ks[3.0]}")
    bh_c, bh_dd = cagr_dd(r)
    res = {}
    for name, ret in R.items():
        c, dd = cagr_dd(ret)
        fv = float((1 + ret.dropna()).prod() * 1000)
        res[name] = {"cagr": c, "dd": dd, "final": fv}
        print(f"  {name:14s} CAGR {c*100:+7.1f}%  worst DD {dd*100:6.1f}%  $1000 -> {fv:>14,.0f}   {'BEATS BH' if (name != 'BH' and c > bh_c) else ''}")
    bh_t, _ = cagr_dd(r, start=t0)
    print(f"  --- tools period only (from {t0.date()}): BH CAGR {bh_t*100:+.1f}%")
    for name, ret in T.items():
        c, dd = cagr_dd(ret, start=t0)
        res[name] = {"cagr": c, "dd": dd, "bh_same_period": bh_t}
        print(f"  {name:14s} CAGR {c*100:+7.1f}%  worst DD {dd*100:6.1f}%   {'BEATS BH' if c > bh_t else ''}")
    out[a] = res
names = [k for k in next(iter(out.values())) if k != "BH"]
print("\nASSETS (of 9) WHERE EACH STRATEGY BEATS BUY AND HOLD ON CAGR, IN-SAMPLE, PARAMETERS TUNED WITH HINDSIGHT:")
for nme in names:
    w = sum(1 for a in out if out[a][nme]["cagr"] > (out[a][nme].get("bh_same_period", out[a]["BH"]["cagr"])))
    print(f"  {nme:14s} {w} of 9")
(ROOT / "scripts/research/_work/in_sample_all.json").write_text(json.dumps(out, indent=1, default=float))
