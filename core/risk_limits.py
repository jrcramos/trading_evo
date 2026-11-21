"""
Position-stacking limits.

The per-signal sizing and the joint allocation in core/allocation.py both treat every signal as a fresh bet, so the
same idea could be opened again on the next run (three GOOGL longs within four days, three GOLD shorts, three crypto
shorts). Those are one bet each, held at three times the size. Two rules stop that at the source, before a signal is
logged or posted:

  1. One open position per asset. A second signal in the same direction is a HOLD; one in the opposite direction is
     refused as a conflict (the running trade decides, not the newest reading).
  2. Correlated assets share a cluster (BTC/ETH, the US equities, ...). At most `max_per_cluster` positions may be
     open in the same direction inside one cluster.

Rule 2 is a rule of the KNN's calls. It does not apply to an asset traded by its evolved strategy (core/evo_strategy.py, 2026-11-13):
each strategy was tested alone on its own share of the capital, so it opens whenever it holds a position, and its trades do not use up
the KNN's cluster places either.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

DEFAULT_MAX_PER_CLUSTER = 2

# Assets that move together closely enough to count as one bet.
CLUSTERS: Dict[str, tuple] = {
    "crypto": ("BTC", "ETH", "SOL", "XMR"),
    "us_equity": ("SP500", "NVDA", "GOOGL", "BRK_B", "NASDAQ", "INTEL", "AAPL", "AMD", "META"),
    "metals": ("GOLD",),
    "energy": ("WTOIL",),
    "fx": ("JPY_USD", "EUR_USD"),
    "rates": ("US10Y",),
    "industrial_metals": ("COPPER",),
    "intl_equity": ("NIKKEI", "KR200", "SAMSUNG"),
}
_CATEGORY_CLUSTER = {"CRYPTO": "crypto", "EQUITY": "us_equity", "INDEX": "us_equity", "COMMODITY": "metals",
                     "FOREX": "fx"}


def cluster_of(asset_id: str, category: Optional[str] = None) -> str:
    aid = str(asset_id or "").strip().upper()
    for name, members in CLUSTERS.items():
        if aid in members:
            return name
    if category:
        hit = _CATEGORY_CLUSTER.get(str(category).strip().upper())
        if hit:
            return hit
    return aid or "unknown"


def _registry_category(asset_id: str) -> Optional[str]:
    try:
        from core.data_engine import get_asset_by_id

        meta = get_asset_by_id(asset_id)
        return (meta or {}).get("category")
    except Exception:
        return None


def _rec_cluster(rec: Dict[str, Any]) -> str:
    aid = str(rec.get("asset_id") or "")
    return cluster_of(aid, None if any(aid.strip().upper() in m for m in CLUSTERS.values()) else _registry_category(aid))


def check_new_position(
    open_records: Iterable[Dict[str, Any]],
    asset_id: str,
    direction: str,
    max_per_cluster: int = DEFAULT_MAX_PER_CLUSTER,
    cluster_cap: bool = True,
) -> Dict[str, Any]:
    """
    Decide whether a new LONG/SHORT on `asset_id` may be opened given the currently open trades.
    Returns {allowed, code, reason, existing, cluster, cluster_open}; `code` is one of
    already_open | opposite_open | cluster_cap when not allowed.
    """
    aid = str(asset_id or "").strip().upper()
    d = str(direction or "").strip().upper()
    cluster = cluster_of(aid, _registry_category(aid))
    open_list = [r for r in open_records if str(r.get("direction") or "").strip().upper() in ("LONG", "SHORT")]

    for r in sorted(open_list, key=lambda x: str(x.get("date") or ""), reverse=True):
        if str(r.get("asset_id") or "").strip().upper() != aid:
            continue
        rd = str(r.get("direction") or "").strip().upper()
        if rd == d:
            return {"allowed": False, "code": "already_open", "existing": r, "cluster": cluster,
                    "cluster_open": None,
                    "reason": f"{d} already open since {r.get('date')} (entry {r.get('entry_price')}); not re-signalled."}
        return {"allowed": False, "code": "opposite_open", "existing": r, "cluster": cluster, "cluster_open": None,
                "reason": f"{rd} already open since {r.get('date')}; the opposite {d} reading is not opened while it "
                          f"runs (no hedging the model against itself)."}

    if not cluster_cap:                     # an evolved-strategy signal: rule 1 only
        return {"allowed": True, "code": None, "reason": "", "existing": None, "cluster": cluster, "cluster_open": None}
    same_side = [r for r in open_list
                 if str(r.get("direction") or "").strip().upper() == d and _rec_cluster(r) == cluster
                 and str(r.get("trade_module") or "").lower() != "evo"]
    if len(same_side) >= max(int(max_per_cluster), 1):
        held = ", ".join(sorted({str(r.get("asset_id")).upper() for r in same_side}))
        return {"allowed": False, "code": "cluster_cap", "existing": same_side[0], "cluster": cluster,
                "cluster_open": len(same_side),
                "reason": f"{len(same_side)} {d} positions already open in the {cluster} cluster ({held}); they move "
                          f"together, so a further one would be the same bet again (limit {max_per_cluster})."}
    return {"allowed": True, "code": None, "reason": "", "existing": None, "cluster": cluster,
            "cluster_open": len(same_side)}
