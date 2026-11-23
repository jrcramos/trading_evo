"""
Which trade module does better on each asset: its evolved strategy (models/evo/<ASSET>.json) or the KNN's calls (2026-11-13, user: "did
not know which assets evo beats knn so its on on all of them").

Both on the asset's own year split (core.year_splits.split_years), as growth a year of the money given to that asset:
  - evolved strategy: the stats saved with the strategy file (scripts/research/evo/report_evo_assets.py: costs, funding, its own sizing);
  - KNN: the app's own calls replayed exactly as scripts/research/fib_backtest.knn_score does (core/gate_tuner.prepare: the card's
    bracket, the global gates from Settings, one position per asset at a time, 21 bars or the stop / target) with YOUR setup: Settings
    leverage, margin 30% / crypto 10% x trend sizing, Hyperliquid fees, slippage and funding, and longs only while Settings has shorts
    off (as the live KNN trades).
  - buy-and-hold 1x for reference (from the strategy file).

Verdict per asset (the user's rule: decide on held-out years): "evo" when the strategy grows more than the KNN on BOTH the validation and
the test years, "knn" when the KNN grows more on both, else "mixed". Caveats shown with the table: the strategy's validation years were in
its fitness (test years never were); the KNN's year split was itself picked on validation + test error. Test years are the cleanest.

Saved to models/evo/compare.json; build() takes ~8 s an asset (no MATLAB).
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from core import app_settings, evo_strategy

logger = logging.getLogger("OmniKNN-EvoCompare")

COMPARE_FILE = evo_strategy.STRATEGY_DIR / "compare.json"
ROLES = ("train", "validation", "test")


def knn_longs_only(s: Dict[str, Any]) -> bool:
    """The live KNN takes no shorts while Settings has shorts off (pipeline._apply_short_policy)."""
    return str(s.get("shorts_mode", "probe")).strip().lower() == "off"


def knn_growth(asset: str, s: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Growth a year of the KNN's replayed calls per year set, with the user's live setup (see the module docstring)."""
    from core import gate_tuner
    from core.risk_limits import CLUSTERS
    from core.trade_costs import daily_funding_pct, get_costs
    from scripts.research import fib_backtest as fb

    costs = get_costs()
    ctx = {"lev": int(s["default_leverage"]), "side_cost": costs["fee_pct_per_side"] + costs["slippage_pct_per_side"],
           "fund": daily_funding_pct(asset),
           "margin": (s["crypto_margin_pct_per_trade"] if asset in CLUSTERS["crypto"] else s["margin_pct_per_trade"]) / 100,
           "trend_sizing": bool(s["trend_sizing_enabled"]), "up": float(s["trend_size_up"]), "down": float(s["trend_size_down"])}
    sc = fb.knn_score(asset, s, ctx, knn_longs_only(s))
    # years each set covers in the KNN's replay rows (calendar days between rows, booked to the later row's set, as the strategy's)
    p_dates = pd.to_datetime(pd.Series(gate_tuner._prices(asset, gate_tuner.DATA_DIR)["d"]))
    rows = gate_tuner.prepare(asset, caps=[0.0], leverage=int(s["default_leverage"]))["dates"]
    d = pd.to_datetime(pd.Series(rows)).sort_values().reset_index(drop=True)
    d = d[d >= p_dates.min()]
    gaps = d.diff().dt.days.fillna(0).to_numpy(float)
    role = fb.roles_of(d.dt.strftime("%Y-%m-%d").to_numpy(), asset)
    out = {}
    for r in ROLES:
        yrs = float(gaps[role == r].sum() / 365.25)
        lg = float(sc[r]["log_growth"])
        out[r] = {"growth": round(100.0 * (np.exp(lg / yrs) - 1.0), 2) if yrs > 0.25 else None, "years": round(yrs, 2),
                  "trades": int(sc[r]["trades"]), "wins": int(sc[r]["wins"])}
    return out


def verdict(evo: Optional[Dict[str, Any]], knn: Dict[str, Any]) -> str:
    if not evo:
        return "knn"                              # no strategy file: the KNN is the only module
    wins = []
    for r in ("validation", "test"):
        e, k = (evo.get(r) or {}).get("growth"), (knn.get(r) or {}).get("growth")
        if e is None or k is None:
            return "mixed"
        wins.append(e > k)
    return "evo" if all(wins) else "knn" if not any(wins) else "mixed"


def passes_fair_bar(strat: Optional[Dict[str, Any]]) -> Optional[bool]:
    """None = no strategy file; False = the asset's best so far, which fails the fair bar (evo_choose.m since 2026-11-23); files
    without the key were exported only because they passed it."""
    if not strat:
        return None
    return bool(strat.get("passes_fair_bar", True))


def build(assets: Optional[List[str]] = None, settings: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    s = settings if settings is not None else app_settings.load()
    assets = [a.upper() for a in (assets or app_settings.asset_ids())]
    rows = {}
    for a in assets:
        strat = evo_strategy.load_strategy(a)
        st = (strat or {}).get("stats") or {}
        try:
            k = knn_growth(a, s)
        except Exception as e:
            logger.warning(f"KNN replay for {a} failed: {e}")
            k = {r: {"growth": None} for r in ROLES}
        evo = {r: {"growth": (st.get(r) or {}).get("growth"), "drawdown": (st.get(r) or {}).get("drawdown"),
                   "flat_pct": (st.get(r) or {}).get("flat_pct")} for r in ROLES} if strat else None
        hold = {r: (st.get(r) or {}).get("hold") for r in ROLES} if strat else None
        rows[a] = {"has_strategy": strat is not None, "strategy_id": evo_strategy.strategy_id(strat) if strat else None,
                   "passes_fair_bar": passes_fair_bar(strat), "evo": evo, "knn": k, "hold": hold, "verdict": verdict(evo, k)}
    out = {"built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "knn_setup": {"leverage": s.get("default_leverage"), "margin_pct": s.get("margin_pct_per_trade"),
                         "crypto_margin_pct": s.get("crypto_margin_pct_per_trade"), "trend_sizing": bool(s.get("trend_sizing_enabled")),
                         "longs_only": knn_longs_only(s)},
           "rule": "evo = the evolved strategy grows more than the KNN on both the validation and the test years",
           "assets": rows}
    COMPARE_FILE.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def load() -> Optional[Dict[str, Any]]:
    try:
        return json.loads(COMPARE_FILE.read_text(encoding="utf-8")) if COMPARE_FILE.exists() else None
    except Exception as e:
        logger.warning(f"Cannot read {COMPARE_FILE.name} ({e})")
        return None


def stale(cmp: Optional[Dict[str, Any]]) -> bool:
    """True when a strategy file changed (or appeared) since the table was built."""
    if not cmp:
        return True
    for a in app_settings.asset_ids():
        strat = evo_strategy.load_strategy(a)
        sid = evo_strategy.strategy_id(strat) if strat else None
        if (cmp.get("assets", {}).get(a) or {}).get("strategy_id") != sid:
            return True
    return False


def recommended(cmp: Optional[Dict[str, Any]] = None) -> List[str]:
    """Strategy better than the KNN on both held-out sets AND passing the fair bar (a best-so-far file that fails it is never
    recommended; the user can still switch it on by hand)."""
    cmp = cmp if cmp is not None else load()
    return [a for a, r in ((cmp or {}).get("assets") or {}).items() if r.get("verdict") == "evo" and r.get("passes_fair_bar", True)]


if __name__ == "__main__":
    res = build()
    for a, r in res["assets"].items():
        e = r["evo"] or {}
        print(f"{a:8s} {r['verdict']:5s} | evo val {(e.get('validation') or {}).get('growth')} test {(e.get('test') or {}).get('growth')} | "
              f"knn val {r['knn']['validation']['growth']} test {r['knn']['test']['growth']} | hold {r['hold']}")
