# Research script (2026-10-01): win rate vs selectivity for the market-context model (the only honest signal found).
# Run from the repo root: python scripts/research/selectivity_curve.py
"""
How high does the honest long-only win rate go if we trade only the days the context model likes most, and what does that do to
the number of trades? Walk-forward predictions (core/regime_model.py: refit every January, 32-day embargo); each asset's
threshold is the q-th quantile of ITS OWN EARLIER predictions only (core.regime_model.add_favorable). Independent trades =
rows / 21. 95% Wilson interval on that count.
"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "research"))

import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402
from core import market_context as mc, regime_model as rm   # noqa: E402
from core.validation import wilson_interval                 # noqa: E402

H = 21


def main():
    D = rm.build_dataset(panel=mc.load_panel(refresh=False))
    wf = rm.walk_forward(D)
    print(f"walk-forward rows {len(wf)}, {wf['date'].min().date()} .. {wf['date'].max().date()}, base up-rate {wf['y'].mean() * 100:.1f}%\n")
    print(f"{'trade only the top':>20} {'rows':>7} {'indep. trades':>14} {'trades / yr / asset':>20} {'win rate':>9} {'95% interval':>14}  {'lift vs base':>12}")
    base = None
    for q in (0.0, 0.5, 0.7, 0.8, 0.9, 0.95):
        sc = rm.add_favorable(wf, q=q) if q > 0 else rm.add_favorable(wf, q=0.0)
        sel = sc if q == 0.0 else sc[sc["favorable"]]
        n = len(sel)
        ind = max(1, round(n / H))
        up = sel["y"].mean() * 100
        ci = wilson_interval(round(up / 100 * ind), ind)
        yrs = (sc["date"].max() - sc["date"].min()).days / 365.25
        if q == 0.0:
            base = up
        label = "all days (always long)" if q == 0.0 else f"{(1 - q) * 100:.0f}% of days"
        print(f"{label:>20} {n:7d} {ind:14d} {n / H / yrs / sc['asset_id'].nunique():20.1f} {up:8.1f}% {ci['low']:6.1f}-{ci['high']:5.1f}  {up - base:+11.1f}")


if __name__ == "__main__":
    main()
