# Research script (2026-10-01, post-hoc): the same fixed rules as better_brain_test.py on each of the hub's own assets, one at a time.
# Run from the repo root:  python scripts/research/hub_assets_rules_test.py
"""Post-hoc (run after the pre-registered verdict, so it is a look, not a test): each rule against buying and holding each asset, since the asset's
first bar plus about a year of warm-up (the S&P 500 price index from 1929). Cash earns the risk-free rate; eight years of bitcoin hold two crashes, so
read the crypto rows as an illustration, not as evidence. All nine assets and all five rules are printed, the unflattering ones included."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "research"))
from better_brain_test import french_factors, run_rule, signals, stats      # noqa: E402
from core.timesfm_backtest import ASSETS, load_closes                          # noqa: E402

fac = french_factors()
rf = fac["RF"].dropna()
RULES = ["SMA200", "TSMOM12", "TREND3", "VM15", "TREND3xVM15"]
rows = []
for aid in ASSETS:
    c = load_closes(aid)
    c.index = pd.DatetimeIndex(c.index).tz_localize(None) if pd.DatetimeIndex(c.index).tz is not None else pd.DatetimeIndex(c.index)
    c = c[~c.index.duplicated()].sort_index()
    r = c.pct_change().dropna()
    if len(r) < 252 * 3:
        continue
    sg = signals(r)
    first = r.index[0] + pd.Timedelta(days=420)
    bh = stats(r, rf, first, None)
    line = {"asset": aid, "from": first.date(), "years": bh["years"], "BH": bh}
    for n in RULES:
        ret, _ = run_rule(sg[n], r, rf)
        line[n] = stats(ret, rf, first, None)
    rows.append(line)

print(f"{'asset':8} {'from':11} {'yrs':>4} | {'':11} {'CAGR':>7} {'Sharpe':>7} {'maxDD':>8}")
for L in rows:
    for n in ["BH"] + RULES:
        m = L[n]
        tag = L["asset"] if n == "BH" else ""
        frm = str(L["from"]) if n == "BH" else ""
        yrs = f"{L['years']:.1f}" if n == "BH" else ""
        print(f"{tag:8} {frm:11} {yrs:>4} | {n:11} {m['cagr']*100:6.1f}% {m['sharpe']:7.2f} {m['max_dd']*100:7.1f}%")
    print()

print("Summary over the assets: rule vs buy-and-hold (Sharpe up / smaller drawdown / median change in CAGR)")
for n in RULES:
    up = np.mean([L[n]["sharpe"] > L["BH"]["sharpe"] for L in rows]) * 100
    dd = np.mean([abs(L[n]["max_dd"]) < abs(L["BH"]["max_dd"]) for L in rows]) * 100
    dc = np.median([L[n]["cagr"] - L["BH"]["cagr"] for L in rows]) * 100
    ratio = np.median([L[n]["max_dd"] / L["BH"]["max_dd"] for L in rows])
    print(f"  {n:12} Sharpe up in {up:3.0f}% of assets, smaller drawdown in {dd:3.0f}%, median drawdown ratio {ratio:.2f}, median CAGR change {dc:+.1f} pts")
