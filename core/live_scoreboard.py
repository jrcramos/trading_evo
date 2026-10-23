"""
Honest live scoreboard: what the real forward trades have done, next to what doing nothing clever would have done.

Only real journal trades count (never the synthetic replay cards). Each closed trade is compared with the same window
in the same market, so a run of wins in a rising market is not mistaken for skill:

  * always long     - the share of these trade windows in which the asset simply rose (and its mean return);
  * blind same mix  - a caller that ignores the model but makes the same long/short mix of calls;
  * 50%             - a coin flip.

Trades overlap (each day's signal opens a new 21-day trade and assets move together), so the count that matters is the
number of INDEPENDENT trades: overlapping windows on the same asset are merged into one. The verdict is withheld until
MIN_INDEPENDENT independent closed trades exist, the same bar the forward ledger uses.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd

from core import trade_costs

from core.validation import wilson_interval

logger = logging.getLogger("OmniKNN-LiveScoreboard")

MIN_INDEPENDENT = 30


def _closes(asset_id: str, cache: Dict[str, Optional[pd.Series]]) -> Optional[pd.Series]:
    aid = asset_id.upper()
    if aid not in cache:
        try:
            from core.timesfm_backtest import load_closes

            cache[aid] = load_closes(aid)
        except Exception as e:
            logger.info(f"Scoreboard: no price history for {aid} ({e})")
            cache[aid] = None
    return cache[aid]


def _market_move_pct(rec: Dict[str, Any], cache: Dict[str, Optional[pd.Series]]) -> Optional[float]:
    """Return of simply holding the asset over the trade's own window, in percent (entry price to the exit-date close)."""
    entry = float(rec.get("entry_price") or 0.0)
    if entry <= 0:
        return None
    exit_d = pd.to_datetime(str(rec.get("exit_date") or "")[:10], errors="coerce")
    series = _closes(str(rec.get("asset_id") or ""), cache)
    if series is not None and not pd.isna(exit_d) and len(series) and exit_d >= series.index.min():
        last = series.asof(exit_d)
        if pd.notna(last):
            return (float(last) / entry - 1.0) * 100.0
    exit_p = rec.get("exit_price")
    if exit_p:
        return (float(exit_p) / entry - 1.0) * 100.0
    return None


def independent_windows(trades: List[Dict[str, Any]]) -> int:
    """Number of non-overlapping holding windows, per asset (opposite calls on one asset share the same market move)."""
    by_asset: Dict[str, List[tuple]] = {}
    for t in trades:
        a = pd.to_datetime(str(t.get("date") or "")[:10], errors="coerce")
        b = pd.to_datetime(str(t.get("exit_date") or "")[:10], errors="coerce")
        if pd.isna(a) or pd.isna(b):
            continue
        by_asset.setdefault(str(t.get("asset_id") or "").upper(), []).append((a, max(a, b)))
    total = 0
    for spans in by_asset.values():
        spans.sort()
        cur_end = None
        for a, b in spans:
            if cur_end is None or a > cur_end:
                total += 1
                cur_end = b
            else:
                cur_end = max(cur_end, b)
    return total


def _rate(wins: int, n: int) -> Optional[float]:
    return round(wins / n * 100.0, 1) if n else None


def _verdict(win_rate: Optional[float], ci_low: Optional[float], bar: Optional[float], n_ind: int, n_closed: int) -> Dict[str, Any]:
    need = MIN_INDEPENDENT
    if n_closed == 0:
        return {"level": "too_early", "label": "No closed trades yet",
                "reason": f"No real trade has closed. Judging needs {need} independent closed trades; there are 0."}
    if n_ind < need:
        return {"level": "too_early", "label": "Too early to judge",
                "reason": f"{n_closed} closed trade{'s' if n_closed != 1 else ''} ({n_ind} independent). "
                          f"Below {need} independent trades any win rate, good or bad, is mostly luck."}
    if win_rate is None or bar is None or ci_low is None:
        return {"level": "too_early", "label": "Too early to judge", "reason": "No comparable price history for the closed trades."}
    if win_rate <= bar:
        return {"level": "no_edge", "label": "No edge",
                "reason": f"Win rate {win_rate}% does not beat the best trivial caller ({bar}%) over {n_ind} independent trades."}
    if ci_low <= bar:
        return {"level": "unproven", "label": "Unproven",
                "reason": f"Win rate {win_rate}% beats {bar}%, but its 95% lower bound ({ci_low}%) does not."}
    return {"level": "supported", "label": "Edge supported",
            "reason": f"Win rate {win_rate}% with 95% lower bound {ci_low}% above the best trivial caller ({bar}%)."}


def build_scoreboard(
    records: List[Dict[str, Any]],
    open_positions: Optional[List[Dict[str, Any]]] = None,
    ledger: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """`records`: real journal records already evaluated (WIN/LOSS closed, ACTIVE open). """
    real = list(records)
    closed = [r for r in real if str(r.get("outcome") or "").upper() in ("WIN", "LOSS")
              and str(r.get("direction") or "").upper() in ("LONG", "SHORT")]
    cache: Dict[str, Optional[pd.Series]] = {}

    rows: List[Dict[str, Any]] = []
    for r in sorted(closed, key=lambda x: str(x.get("exit_date") or x.get("date") or "")):
        move = _market_move_pct(r, cache)
        pnl = float(r.get("pnl_pct") or 0.0)
        d = str(r.get("direction")).upper()
        # The trade's pnl is NET of costs, so the baselines it is compared with must pay the same costs over the same window:
        # a long holder pays fees, slippage and funding; a short holder pays fees and slippage.
        held = trade_costs.days_between(str(r.get("date") or "")[:10], str(r.get("exit_date") or "")[:10])
        hold_long = None if move is None else move - trade_costs.round_trip_pct("LONG", held, asset_id=r.get("asset_id"))
        hold_short = None if move is None else -move - trade_costs.round_trip_pct("SHORT", held, asset_id=r.get("asset_id"))
        rows.append({
            "id": r.get("id"), "asset_id": str(r.get("asset_id") or "").upper(), "direction": d,
            "entry_date": str(r.get("date") or "")[:10], "exit_date": str(r.get("exit_date") or "")[:10],
            "outcome": r.get("outcome"), "pnl_pct": round(pnl, 2),
            "market_move_pct": None if move is None else round(move, 2),
            "hold_long_net_pct": None if hold_long is None else round(hold_long, 2),
            "hold_short_net_pct": None if hold_short is None else round(hold_short, 2),
            # A long holder over the same window made `hold_long` after costs; the trade made `pnl` after costs.
            "vs_always_long_pct": None if hold_long is None else round(pnl - hold_long, 2),
        })

    n = len(rows)
    wins = sum(1 for x in rows if x["outcome"] == "WIN")
    n_ind = independent_windows(closed)
    with_move = [x for x in rows if x["market_move_pct"] is not None]
    up_flags = [x["hold_long_net_pct"] > 0 for x in with_move]
    up_rate = _rate(sum(up_flags), len(up_flags))
    longs = [x for x in rows if x["direction"] == "LONG"]
    shorts = [x for x in rows if x["direction"] == "SHORT"]

    blind = None
    if up_rate is not None and n:
        share_long = len(longs) / n
        blind = round(share_long * up_rate + (1 - share_long) * (100.0 - up_rate), 1)
    win_rate = _rate(wins, n)
    ci = wilson_interval(round((win_rate or 0) / 100.0 * max(n_ind, 1)), max(n_ind, 1)) if n else None
    bar = max([v for v in (blind, up_rate, 50.0) if v is not None]) if n else None

    def side(block: List[Dict[str, Any]], is_long: bool) -> Dict[str, Any]:
        w = sum(1 for x in block if x["outcome"] == "WIN")
        key = "hold_long_net_pct" if is_long else "hold_short_net_pct"
        moved = [x[key] for x in block if x[key] is not None]
        same_dir = None
        if moved:
            same_dir = _rate(sum(m > 0 for m in moved), len(moved))
        return {"n": len(block), "wins": w, "win_rate_pct": _rate(w, len(block)),
                "market_moved_that_way_pct": same_dir,
                "mean_pnl_pct": round(sum(x["pnl_pct"] for x in block) / len(block), 2) if block else None}

    mean_pnl = round(sum(x["pnl_pct"] for x in rows) / n, 2) if n else None
    mean_mkt = round(sum(x["market_move_pct"] for x in with_move) / len(with_move), 2) if with_move else None

    open_list = open_positions or []
    clusters: Dict[str, int] = {}
    try:
        from core.risk_limits import cluster_of

        for p in open_list:
            key = f"{cluster_of(p.get('asset_id'))}/{str(p.get('direction')).upper()}"
            clusters[key] = clusters.get(key, 0) + 1
    except Exception as e:
        logger.debug(f"best-effort step skipped ({type(e).__name__}: {e})")
    open_assets = sorted({str(p.get("asset_id")).upper() for p in open_list})

    return {
        "success": True,
        "as_of": datetime.now(timezone.utc).isoformat(),
        "closed": {
            "n": n, "independent": n_ind, "wins": wins, "losses": n - wins, "win_rate_pct": win_rate,
            "ci95": ci, "mean_pnl_pct": mean_pnl,
            "dollar_pnl": round(sum(float(r.get("dollar_pnl") or 0.0) for r in closed), 2),
        },
        "baselines": {
            "always_long_win_pct": up_rate, "blind_same_mix_win_pct": blind, "coin_flip_pct": 50.0, "bar_pct": bar,
            "always_long_mean_pct": mean_mkt,
            "note": "Same windows, same markets: the share of trades whose market simply rose, and the mean return of "
                    "holding it through each window.",
        },
        "by_direction": {"long": side(longs, True), "short": side(shorts, False)},
        "verdict": {**_verdict(win_rate, None if not ci else ci["low"], bar, n_ind, n),
                    "needed_independent": MIN_INDEPENDENT, "have_independent": n_ind},
        "open": {
            "count": len(open_list), "assets": open_assets, "distinct_assets": len(open_assets),
            "by_cluster": clusters,
            "floating_dollar_pnl": round(sum(float(p.get("unrealized_dollar") or 0.0) for p in open_list), 2),
            "note": "Open trades are unresolved: they are not wins or losses yet and are not in the numbers above.",
        },
        "trades": rows,
        "forward_ledger": ledger,
    }
