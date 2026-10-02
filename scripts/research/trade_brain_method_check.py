# Research script (2026-10-01, rebuilt the same evening): does the Trade Brain's risk control help on SURVIVOR-FREE data, 1927-2026?
# Run from the repo root:  python scripts/research/trade_brain_method_check.py     (writes matlab_engine/data/trade_brain_method_check.json)
"""
The hub's own assets are survivors, so a backtest on them cannot say whether the method works. Ken French's 49 industry portfolios
hold every stock listed on NYSE/AMEX/NASDAQ on each day (delisted ones included) and run from 1926 through the 1929 crash, the 1970s,
the dot-com bust, 2008 and 2020. Two Trade Brain variants are run on them (inverse-volatility weights, 10% volatility target, never above
100% invested, weekly rebalance, 3 bps one way) and compared with
  * "same assets, no risk control": equal weights among the 49 industries, weekly rebalance, same costs
  * the market: French's value-weighted market return, buy and hold
The two variants: standard, and defensive (an industry is held only while it is above its 200-day average and up over 12 months).

Corrections made on 2026-10-01 evening (the first version of this check was wrong in two small ways):
  * annualisation: the first version divided the number of bars by 252, but French's data trade six days a week until 1952 (about 300 bars
    a year), so the years were overstated and the CAGR understated (the market's came out 9.8% instead of 10.2%). Now by the calendar.
  * cash: the first version let idle cash earn nothing and reported Sharpe not excess of cash. Idle cash now earns the risk-free rate
    (French's daily RF) and the Sharpe ratio is excess of it, as in scripts/research/better_brain_test.py.
The variant comparison itself is in better_brain_test.py (12 rules, pre-registered pass rule, 31 world indices as a robustness check).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "research"))
sys.path.insert(0, str(ROOT / "scripts" / "research" / "global_nn"))
from better_brain_test import french_factors                   # noqa: E402
from build_universe import french                              # noqa: E402
from core.trade_brain import BrainConfig, TradeBrain, performance   # noqa: E402

OUT = ROOT / "matlab_engine" / "data" / "trade_brain_method_check.json"
PERIODS = [("1927-1949", "1927-07-01", "1949-12-31"), ("1950-1989", "1950-01-01", "1989-12-31"),
           ("1990-2009", "1990-01-01", "2009-12-31"), ("2010-2026", "2010-01-01", None), ("Whole history 1927-2026", "1927-07-01", None)]
STRESS = [("1929-32 crash", "1929-09-01", "1932-06-30"), ("1973-74 bear", "1973-01-01", "1974-12-31"), ("2000-02 dot-com", "2000-03-01", "2002-10-31"),
          ("2008-09 crisis", "2007-10-01", "2009-03-31"), ("Feb-Mar 2020", "2020-02-19", "2020-03-23"), ("2022 bear", "2022-01-03", "2022-10-12")]
KEYS = ("trade_brain", "trade_brain_defensive", "equal_weight_industries", "market")


def clean(m):
    return {k: (None if v is None or not np.isfinite(v) else round(float(v), 4)) for k, v in m.items()}


def main():
    fr = french()
    fac = french_factors()
    rf = fac["RF"].dropna()
    ind = {k: v[0] for k, v in fr.items() if k.startswith("FF49_")}
    close = pd.DataFrame({k: np.exp(s.cumsum()) for k, s in ind.items()}).sort_index()
    close = close.ffill()
    rf_d = rf.reindex(close.index).ffill().fillna(0.0)
    mkt_r = (fac["Mkt-RF"] + fac["RF"]).dropna().reindex(close.index).fillna(0.0)
    classes = {c: "index" for c in close.columns}
    print(f"{close.shape[1]} industry portfolios, {close.index[0].date()} .. {close.index[-1].date()}")

    out = {"universe": "Ken French 49 industry portfolios (value-weighted, daily) + market, 1926-2026; survivor-free", "built": pd.Timestamp.now().strftime("%Y-%m-%d"),
           "assumptions": "3 bps one way on turnover; idle cash earns the risk-free rate and the Sharpe ratio is excess of it; CAGR and volatility are annualised by the calendar "
                          "(the data trade six days a week before 1953); weights decided at the weekly close, traded at the next close; "
                          "defensive = an industry is held only while above its 200-day average and up over 12 months",
           "periods": [], "stress": [], "target_vol_sweep": [], "target_vol_sweep_defensive": []}

    def run(target, trend):
        brain = TradeBrain(classes, BrainConfig(target_vol=target, trend_filter=trend))
        r, held = brain.backtest(close)
        return brain, r + (1 - held.sum(axis=1)).clip(lower=0) * rf_d, held      # idle cash earns the risk-free rate

    brain, std_r, held_std = run(0.10, False)
    _, def_r, held_def = run(0.10, True)
    ew_r = brain.equal_weight(close)
    series = {"trade_brain": std_r, "trade_brain_defensive": def_r, "equal_weight_industries": ew_r, "market": mkt_r}
    labels = {"trade_brain": "Trade Brain (10% vol)", "trade_brain_defensive": "Trade Brain, defensive", "equal_weight_industries": "49 industries, no risk control",
              "market": "Market buy and hold"}
    print(f"\n{'period':26} {'':26} {'CAGR':>7} {'vol':>7} {'Sharpe':>7} {'max DD':>8}")
    for name, a, b in PERIODS:
        row = {"period": name}
        for k, r in series.items():
            row[k] = clean(performance(r, a, b, rf=rf))
        out["periods"].append(row)
        for k in KEYS:
            m = row[k]
            print(f"{name if k == 'trade_brain' else '':26} {labels[k]:26} {m['cagr']*100:6.1f}% {m['volatility']*100:6.1f}% {m['sharpe']:7.2f} {m['max_drawdown']*100:7.1f}%")
    print("\nStress windows (return inside the window, worst peak-to-trough inside it):")
    for name, a, b in STRESS:
        row = {"window": name}
        for k, r in series.items():
            rr = r.loc[a:b]
            eq = (1 + rr).cumprod()
            row[k] = {"return": round(float(eq.iloc[-1] - 1), 4), "max_drawdown": round(float((eq / eq.cummax() - 1).min()), 4)}
        out["stress"].append(row)
        print(f"{name:18} " + "   ".join(f"{labels[k].split(' (')[0]} {row[k]['return']*100:6.1f}% (DD {row[k]['max_drawdown']*100:6.1f}%)" for k in KEYS))
    print("\nTarget-volatility sweep, whole history 1927-2026:")
    for tv in (0.06, 0.08, 0.10, 0.12, 0.15):
        for trend, key in ((False, "target_vol_sweep"), (True, "target_vol_sweep_defensive")):
            _, r, _ = run(tv, trend)
            m = clean(performance(r, "1927-07-01", None, rf=rf))
            out[key].append({"target_vol": tv, **m})
            print(f"  {'defensive' if trend else 'standard ':9} target {tv*100:4.0f}%  CAGR {m['cagr']*100:5.1f}%  vol {m['volatility']*100:5.1f}%  Sharpe {m['sharpe']:.2f}  max DD {m['max_drawdown']*100:6.1f}%")
    for held, suffix in ((held_std, ""), (held_def, "_defensive")):
        g = held.sum(axis=1).loc["1927-07-01":]
        out[f"average_invested_pct{suffix}"] = round(float(g.mean()) * 100, 1)
        out[f"share_of_days_fully_invested{suffix}"] = round(float((g > 0.995).mean()) * 100, 1)
    print(f"\naverage invested: standard {out['average_invested_pct']}% (fully invested {out['share_of_days_fully_invested']}% of days), "
          f"defensive {out['average_invested_pct_defensive']}% (fully invested {out['share_of_days_fully_invested_defensive']}% of days)")
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    main()
