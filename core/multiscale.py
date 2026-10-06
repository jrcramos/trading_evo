"""
Weekly and monthly KNN (multi-timescale analogs): the MATLAB reading and its walk-forward evidence.

MATLAB is the engine. On every run future_forecast_knn.m calls matlab_engine/multiscale_knn.m twice (Friday closes and
month-end closes, full price history) and stores both readings in signal.multiscale of <ASSET>_last_signal.json: the
weighted mean and median analog prices at the next weekly / monthly closes ("knots") and a spline through them for each of
the 21 forecast bars. Scenario 2 also refreshes <ASSET>_multiscale_oos.csv (multiscale_walkforward.m: the same function on
the history cut at every past daily bar). This module cleans the reading for the web, scores the walk-forward file, and
gives the forward ledger its columns.

Information only: these two KNNs never change the LONG / SHORT call, the stop-loss or the gates. Design and pass rules:
scripts/research/multiscale/PREREGISTRATION.md; results: scripts/research/multiscale/RESULTS.md.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from core.validation import HORIZON, wilson_interval

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "matlab_engine" / "data"
SCALES = {"weekly": "wk", "monthly": "mo"}
RECENT_FROM = "2018-01-01"          # the daily ensemble's own walk-forward starts in mid-2018: same era, comparable
_CACHE: Dict[str, Any] = {}


def oos_path(asset_id: str, data_dir: Optional[Path] = None) -> Path:
    return Path(data_dir or DATA_DIR) / f"{asset_id.strip().upper()}_multiscale_oos.csv"


def load_oos(asset_id: str, data_dir: Optional[Path] = None) -> Optional[pd.DataFrame]:
    path = oos_path(asset_id, data_dir)
    if not path.exists():
        return None
    df = pd.read_csv(path)
    return df if {"anchor_date", "actual_pct"}.issubset(df.columns) and len(df) else None


def auc(y: np.ndarray, s: np.ndarray) -> Optional[float]:
    """Probability that a random rise got a higher score than a random fall (0.5 = no information); ties count half."""
    y = np.asarray(y, dtype=bool)
    s = np.asarray(s, dtype=float)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = pd.Series(s).rank(method="average").to_numpy()
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def score_rows(pred: np.ndarray, actual: np.ndarray) -> Dict[str, Any]:
    """Direction accuracy of a predicted 21-bar return against the realised one, next to always-long on the same rows.
    Every daily bar is a row; independent trades = rows / 21 (the average over the 21 non-overlapping phases)."""
    pred = np.asarray(pred, dtype=float)
    actual = np.asarray(actual, dtype=float)
    m = np.isfinite(pred) & np.isfinite(actual) & (pred != 0) & (actual != 0)
    pred, actual = pred[m], actual[m]
    n = int(len(pred))
    if n < HORIZON:
        return {"rows": n, "available": False}
    up = actual > 0
    hit = (pred > 0) == up
    n_ind = max(int(round(n / HORIZON)), 1)
    acc, base = float(hit.mean()), float(up.mean())
    a = auc(up, pred)
    return {"available": True, "rows": n, "independent_trades": n_ind,
            "accuracy_pct": round(acc * 100, 1), "ci95": wilson_interval(round(acc * n_ind), n_ind),
            "always_long_pct": round(base * 100, 1), "edge_pts": round((acc - base) * 100, 1),
            "called_up_pct": round(float((pred > 0).mean()) * 100, 1),
            "auc": None if a is None else round(a, 3)}


def evidence(asset_id: str, data_dir: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Walk-forward scores of the weekly and monthly KNN for one asset (full history and since 2018), cached by file time."""
    path = oos_path(asset_id, data_dir)
    if not path.exists():
        return None
    key = f"{path}:{path.stat().st_mtime_ns}"
    if key in _CACHE:
        return _CACHE[key]
    df = load_oos(asset_id, data_dir)
    if df is None:
        return None
    out: Dict[str, Any] = {"first_date": str(df["anchor_date"].iloc[0]), "last_date": str(df["anchor_date"].iloc[-1])}
    recent = df[df["anchor_date"] >= RECENT_FROM]
    for scale, p in SCALES.items():
        entry: Dict[str, Any] = {}
        for name, col in (("mean", f"{p}_mean_pct"), ("median", f"{p}_median_pct")):
            if col in df.columns:
                entry[name] = score_rows(df[col].values, df["actual_pct"].values)
                entry[f"{name}_since_2018"] = score_rows(recent[col].values, recent["actual_pct"].values)
        sc = df[f"{p}_mean_pct"] if f"{p}_mean_pct" in df.columns else pd.Series(dtype=float)
        first = df.loc[sc.notna(), "anchor_date"]
        entry["scored_from"] = str(first.iloc[0]) if len(first) else None
        out[scale] = entry
    _CACHE.clear()
    _CACHE[key] = out
    return out


def _as_list(x: Any) -> List[Any]:
    """jsonencode writes a one-element MATLAB vector as a scalar; the web always wants a list."""
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return list(x)
    return [x]


def _num(x: Any, nd: int = 4) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if math.isfinite(v) else None


def reading(s: Dict[str, Any], asset_id: str, data_dir: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Clean signal.multiscale (MATLAB) for the web and the ledger, with each scale's walk-forward evidence attached."""
    ms = (s or {}).get("multiscale")
    if not isinstance(ms, dict):
        return None
    ev = evidence(asset_id, data_dir) or {}
    out: Dict[str, Any] = {"information_only": True}
    for scale in SCALES:
        r = ms.get(scale)
        if not isinstance(r, dict):
            continue
        item: Dict[str, Any] = {"available": bool(r.get("available")), "note": r.get("note") or ""}
        if item["available"]:
            item.update({
                "lookback_bars": int(r.get("L") or 0), "k": int(r.get("K") or 0), "knots_ahead": int(r.get("H") or 0),
                "library": int(r.get("n_library") or 0), "last_bar_date": r.get("last_bar_date"),
                "last_bar_close": _num(r.get("last_bar_close")), "anchor_date": r.get("anchor_date"),
                "anchor_price": _num(r.get("anchor_price")),
                "knot_dates": [str(d) for d in _as_list(r.get("knot_dates"))],
                "knot_mean": [_num(v) for v in _as_list(r.get("knot_mean"))],
                "knot_median": [_num(v) for v in _as_list(r.get("knot_median"))],
                "dates": [str(d) for d in _as_list(r.get("dates"))],
                "path_mean": [_num(v) for v in _as_list(r.get("path_mean"))],
                "path_median": [_num(v) for v in _as_list(r.get("path_median"))],
                "ret_mean_pct": _num(r.get("ret_mean_pct"), 2), "ret_median_pct": _num(r.get("ret_median_pct"), 2),
                "direction": r.get("direction"), "analogs_up_pct": _num(r.get("analogs_up_pct"), 1),
                "vol_scale_median": _num(r.get("vol_scale_median"), 2),
                "top": [{"date": a.get("date"), "correlation": _num(a.get("correlation"), 3),
                         "weight_pct": _num(a.get("weight_pct"), 1), "next_ret_pct": _num(a.get("next_ret_pct"), 2)}
                        for a in _as_list(r.get("top")) if isinstance(a, dict)],
            })
        if ev.get(scale):
            item["evidence"] = ev[scale]
        out[scale] = item
    return out if any(k in out for k in SCALES) else None


def ledger_extras(ms: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Forward-ledger columns: predicted 21-bar return (%) of the weekly / monthly mean and median paths."""
    out: Dict[str, Any] = {}
    for scale, p in SCALES.items():
        r = (ms or {}).get(scale) or {}
        if r.get("available"):
            out[f"{p}_ret_pct"] = r.get("ret_mean_pct")
            out[f"{p}_med_ret_pct"] = r.get("ret_median_pct")
    return out
