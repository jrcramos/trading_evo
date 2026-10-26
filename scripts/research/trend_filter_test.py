"""
200-day trend filter test (2026-10-26). The saved setting `trend_filter_enabled` (core/pipeline.py::_apply_trend_filter, adopted
2026-10-04 on a study deleted at the 2026-10-19 research reset, never re-tested on the year permutations) turns every LONG whose close is
below its 200-day average into ABSTAIN. Does it beat trading those LONGs (at the trend-sizing x0.5 margin) on held-out years?

Setup (the user's, shorts off so LONG only): the app's own calls replayed by core/gate_tuner.prepare (entry at the anchor close, fan TP
P95 / SL P5, first touch on daily highs / lows, else close of bar 21; Hyperliquid fee + slippage, funding; global gates from Settings:
confidence check, fan min R:R, 6-of-7 agreement, no take-profit cap); 4x auto-reduced to the highest leverage whose liquidation lies beyond
the stop; one position per asset at a time (a skipped call frees the asset for the next one); margin = Settings 30% (crypto 10%) x trend
sizing 1.5 with / 0.5 against the 200-day average of closes up to the anchor; compounding per asset.

Pre-registered rule: keep the filter only if its summed log growth over the assets beats no filter on BOTH the validation and the TEST
years of each asset's picked permutation. Anything else: switch it off.

RESULT 2026-10-26: 13 assets, per-asset average from $100: validation $180.0 -> $180.8, test $115.0 -> $116.0 (passes by a hair). But
NIKKEI's prices were dated one day early with every Monday missing (core/data_engine.py, fixed the same day); without NIKKEI validation
$186.6 -> $183.9 (worse) and test $111.1 -> $113.2 (fails the rule), better on 5 and 6 of 12 assets. Left to the user (Settings switch);
re-run after NIKKEI's Full Reset on the corrected prices.
RE-RUN 2026-10-26 evening (NIKKEI corrected and fully reset, NASDAQ added, 14 assets): validation $167.4 -> $157.8, test
$107.2 -> $108.0: FAILS (worse on validation). The user had already switched the filter off that day; it stays off.

    python -m scripts.research.trend_filter_test
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core import app_settings, gate_tuner                     # noqa: E402
from core.risk_limits import CLUSTERS                         # noqa: E402
from core.year_splits import split_years                      # noqa: E402

OUT = ROOT / "scripts" / "research" / "_work" / "trend_filter"


def trend_side_at(close: np.ndarray, j: np.ndarray) -> np.ndarray:
    cs = np.concatenate([[0.0], np.cumsum(close)])
    out = np.zeros(len(j), int)
    for i, jj in enumerate(j):
        if jj + 1 >= 200:
            out[i] = int(np.sign(close[jj] - (cs[jj + 1] - cs[jj + 1 - 200]) / 200))
    return out


def replay(p: dict, elig: np.ndarray, margin: np.ndarray, role: np.ndarray, which: str) -> dict:
    ex, net, j, lev = p["exit"][0], p["net"][0], p["j"], p["lev"]
    busy, lg, n, w = -1, 0.0, 0, 0
    for i in np.flatnonzero(elig & (role == which)):
        if j[i] < busy:
            continue
        lg += np.log(max(1.0 + margin[i] * lev[i] * net[i] / 100.0, 1e-9))
        n += 1
        w += net[i] > 0
        busy = ex[i]
    return {"log_growth": lg, "trades": n, "wins": int(w)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    s = app_settings.load()
    base = gate_tuner.base_params(s)
    rows, tot = [], {r: {"no_filter": 0.0, "filter": 0.0} for r in ("validation", "test")}
    for a in app_settings.asset_ids():
        try:
            p = gate_tuner.prepare(a, caps=[0.0], leverage=int(s["default_leverage"]))
        except Exception as e:
            print(f"{a}: skipped ({type(e).__name__}: {e})")
            continue
        gate_on = np.asarray(base["conf_gate_by_regime"], bool)
        reg = np.clip(p["regime"], 1, 3) - 1
        elig = ((p["active"] | ~gate_on[reg]) & (p["rr"] >= base["min_rr"] - 1e-12) & (p["agree"] >= base["min_agree"])
                & (p["dir"] > 0))
        side = trend_side_at(p["close"], p["j"])
        m_base = (s["crypto_margin_pct_per_trade"] if a in CLUSTERS["crypto"] else s["margin_pct_per_trade"]) / 100
        mult = np.where(side == 0, 1.0, np.where(side > 0, s["trend_size_up"], s["trend_size_down"])) if s["trend_sizing_enabled"] \
            else np.ones(len(side))
        margin = m_base * mult
        yrs = split_years(a)
        y = pd.to_datetime(pd.Series(p["dates"])).dt.year.to_numpy()
        role = np.where(np.isin(y, yrs["test"]), "test", np.where(np.isin(y, yrs["validation"]), "validation", "train"))
        row = {"asset": a}
        for r in ("validation", "test"):
            off = replay(p, elig, margin, role, r)
            on = replay(p, elig & (side >= 0), margin, role, r)
            tot[r]["no_filter"] += off["log_growth"]
            tot[r]["filter"] += on["log_growth"]
            row.update({f"{r}_no_filter": round(100 * np.exp(off["log_growth"]), 1), f"{r}_no_filter_trades": off["trades"],
                        f"{r}_filter": round(100 * np.exp(on["log_growth"]), 1), f"{r}_filter_trades": on["trades"]})
        rows.append(row)
        print(f"{a:8s} val ${row['validation_no_filter']:7.1f} ({row['validation_no_filter_trades']:3d}) -> ${row['validation_filter']:7.1f} "
              f"({row['validation_filter_trades']:3d}) | test ${row['test_no_filter']:7.1f} ({row['test_no_filter_trades']:3d}) -> "
              f"${row['test_filter']:7.1f} ({row['test_filter_trades']:3d})")
    n = len(rows)
    verdict = {"assets": n,
               **{r: {k: round(100 * np.exp(v / n), 1) for k, v in tot[r].items()} for r in tot},
               "keep_filter": bool(tot["validation"]["filter"] > tot["validation"]["no_filter"]
                                   and tot["test"]["filter"] > tot["test"]["no_filter"])}
    pd.DataFrame(rows).to_csv(OUT / "per_asset.csv", index=False)
    (OUT / "verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
