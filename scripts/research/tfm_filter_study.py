"""
Does the TimesFM "contrarian short" filter help? (2026-10-01: no, so it only informs, see core/pipeline._tfm_governs)

For every asset the walk-forward KNN decisions (core.validation) are joined to the TimesFM forecast of the same date
(512-bar context, as in core.asset_lab). The filter blocks a KNN SHORT when TimesFM forecasts a rise; this prints the hit
rate of the blocked shorts against the allowed ones, the same for longs TimesFM disagrees with, and how well TimesFM's
direction separates market up-rates at all.

    python scripts/research/tfm_filter_study.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from core.asset_lab import _frame                      # noqa: E402
from core.timesfm_backtest import ASSETS               # noqa: E402
from core.validation import wilson_interval            # noqa: E402


def main() -> None:
    parts = []
    for a in ASSETS:
        try:
            got = _frame(a)
        except Exception as e:
            print(a, "skipped:", e)
            continue
        if got and got[2]:
            fr, h, _ = got
            parts.append(fr.assign(asset=a, h=h))
    df = pd.concat(parts)

    def rate(sub: pd.DataFrame, label: str) -> None:
        n = len(sub)
        if not n:
            print(f"{label:46s} n=0")
            return
        wins = int((sub["wf_dir"] == sub["actual_dir"]).sum())
        ind = max(1, round(n / sub.groupby("asset")["h"].first().mean()))
        ci = wilson_interval(round(wins / n * ind), ind)
        print(f"{label:46s} rows={n:5d} hit={wins / n * 100:5.1f}% ~independent={ind:4d} 95% CI {ci['low']}-{ci['high']}")

    sh, lg = df[df["wf_dir"] == -1], df[df["wf_dir"] == 1]
    rate(sh, "KNN shorts (all)")
    rate(sh[sh["tfm_dir"] == 1], "  TimesFM UP   -> filter blocks")
    rate(sh[sh["tfm_dir"] != 1], "  TimesFM down -> allowed")
    rate(lg, "KNN longs (all)")
    rate(lg[lg["tfm_dir"] == -1], "  TimesFM DOWN -> size x0.7")
    rate(lg[lg["tfm_dir"] != -1], "  TimesFM up")
    for d in (1, -1):
        s = df[df["tfm_dir"] == d]
        print(f"TimesFM {d:+d} -> market up-rate {(s['actual_dir'] == 1).mean() * 100:.1f}% ({len(s)} rows)")


if __name__ == "__main__":
    main()
