"""
Timescale KNNs (weekly + 2- to 6-bar stride analogs): the MATLAB reading and its walk-forward evidence.

MATLAB is the engine. On every run future_forecast_knn.m calls, over the full price history,
  * matlab_engine/multiscale_knn.m on weekly closes ending on the anchor's weekday (weighted mean / median / 5-95% analog closes 1, 2, ... weeks later,
    splined to the 21 forecast bars), and
  * matlab_engine/stride_knn.m on every 2nd, 3rd, 4th, 5th and 6th daily close (the analogs' next 21 daily bars directly),
and stores them in signal.multiscale of <ASSET>_last_signal.json (fields weekly, s2 ... s6) together with `agreement`: how many
of the seven voices (daily vote, weekly, 2- to 6-bar) point up. Scenario 2 also refreshes <ASSET>_multiscale_oos.csv and
<ASSET>_stride_oos.csv (the same functions on the history cut at every past daily bar). This module cleans the reading for
the web, scores the walk-forward files, and gives the forward ledger its columns.

The averaged fan (take-profit / stop) and the all-7 agreement gate in trade_signal.m use these readings; switches in the app settings.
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
SCALES = {"weekly": "wk"}                      # scales in <ASSET>_multiscale_oos.csv the app uses (the file also keeps monthly)
STRIDES = (2, 3, 4, 5, 6)                       # bars between the closes of the stride KNNs (<ASSET>_stride_oos.csv)
RECENT_FROM = "2018-01-01"          # the daily ensemble's own walk-forward starts in mid-2018: same era, comparable
_CACHE: Dict[str, Any] = {}


def oos_path(asset_id: str, data_dir: Optional[Path] = None) -> Path:
    return Path(data_dir or DATA_DIR) / f"{asset_id.strip().upper()}_multiscale_oos.csv"


def stride_oos_path(asset_id: str, data_dir: Optional[Path] = None) -> Path:
    return Path(data_dir or DATA_DIR) / f"{asset_id.strip().upper()}_stride_oos.csv"


def _read(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    return df if {"anchor_date", "actual_pct"}.issubset(df.columns) and len(df) else None


def load_oos(asset_id: str, data_dir: Optional[Path] = None) -> Optional[pd.DataFrame]:
    return _read(oos_path(asset_id, data_dir))


def load_stride_oos(asset_id: str, data_dir: Optional[Path] = None) -> Optional[pd.DataFrame]:
    return _read(stride_oos_path(asset_id, data_dir))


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


def _band_cover(df: pd.DataFrame, p: str) -> Dict[str, Any]:
    if f"{p}_p5_pct" not in df.columns:
        return {}
    d = df.dropna(subset=[f"{p}_p5_pct"])
    y = d["actual_pct"]
    if len(d) < HORIZON:
        return {}
    return {"band90_held_pct": round(float(((y >= d[f"{p}_p5_pct"]) & (y <= d[f"{p}_p95_pct"])).mean()) * 100, 1),
            "band50_held_pct": round(float(((y >= d[f"{p}_p25_pct"]) & (y <= d[f"{p}_p75_pct"])).mean()) * 100, 1)}


def _scale_evidence(df: pd.DataFrame, p: str) -> Dict[str, Any]:
    recent = df[df["anchor_date"] >= RECENT_FROM]
    entry: Dict[str, Any] = {}
    for name, col in (("mean", f"{p}_mean_pct"), ("median", f"{p}_median_pct")):
        if col in df.columns:
            entry[name] = score_rows(df[col].values, df["actual_pct"].values)
            entry[f"{name}_since_2018"] = score_rows(recent[col].values, recent["actual_pct"].values)
    first = df.loc[df[f"{p}_mean_pct"].notna(), "anchor_date"] if f"{p}_mean_pct" in df.columns else pd.Series(dtype=str)
    entry["scored_from"] = str(first.iloc[0]) if len(first) else None
    entry.update(_band_cover(df, p))
    return entry


def evidence(asset_id: str, data_dir: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Walk-forward scores of the weekly and stride KNNs for one asset (full history and since 2018), cached by file time."""
    paths = [oos_path(asset_id, data_dir), stride_oos_path(asset_id, data_dir)]
    if not any(p.exists() for p in paths):
        return None
    key = "|".join(f"{p}:{p.stat().st_mtime_ns if p.exists() else 0}" for p in paths)
    if key in _CACHE:
        return _CACHE[key]
    out: Dict[str, Any] = {}
    df = load_oos(asset_id, data_dir)
    if df is not None:
        for scale, p in SCALES.items():
            out[scale] = _scale_evidence(df, p)
    sd = load_stride_oos(asset_id, data_dir)
    if sd is not None:
        for k in STRIDES:
            if f"s{k}_mean_pct" in sd.columns:
                out[f"s{k}"] = _scale_evidence(sd, f"s{k}")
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


def _clean(r: Dict[str, Any]) -> Dict[str, Any]:
    """One timescale KNN reading (weekly or stride) for the web."""
    item: Dict[str, Any] = {"available": bool(r.get("available")), "note": r.get("note") or ""}
    if not item["available"]:
        return item
    item.update({
        "lookback_bars": int(r.get("L") or 0), "k": int(r.get("K") or 0), "library": int(r.get("n_library") or 0),
        "ret_mean_pct": _num(r.get("ret_mean_pct"), 2), "ret_median_pct": _num(r.get("ret_median_pct"), 2),
        **{f"ret_{q}_pct": _num(r.get(f"ret_{q}_pct"), 2) for q in ("p5", "p25", "p75", "p95")},
        "direction": r.get("direction"), "analogs_up_pct": _num(r.get("analogs_up_pct"), 1),
        "vol_scale_median": _num(r.get("vol_scale_median"), 2),
        "path_mean": [_num(v) for v in _as_list(r.get("path_mean"))],
        "path_median": [_num(v) for v in _as_list(r.get("path_median"))],
        "top": [{"date": a.get("date"), "correlation": _num(a.get("correlation"), 3),
                 "weight_pct": _num(a.get("weight_pct"), 1), "next_ret_pct": _num(a.get("next_ret_pct"), 2)}
                for a in _as_list(r.get("top")) if isinstance(a, dict)],
    })
    if "H" in r:                                   # weekly: predicted weekly closes
        item.update({"knots_ahead": int(r.get("H") or 0), "last_bar_date": r.get("last_bar_date"),
                     "last_bar_close": _num(r.get("last_bar_close")), "anchor_date": r.get("anchor_date"),
                     "anchor_price": _num(r.get("anchor_price")),
                     "knot_dates": [str(d) for d in _as_list(r.get("knot_dates"))],
                     "knot_mean": [_num(v) for v in _as_list(r.get("knot_mean"))],
                     "knot_median": [_num(v) for v in _as_list(r.get("knot_median"))],
                     "dates": [str(d) for d in _as_list(r.get("dates"))]})
    if "k" in r and "H" not in r:                  # stride KNN: bars between the closes it matches
        item["stride_bars"] = int(r.get("k") or 0)
    return item


def reading(s: Dict[str, Any], asset_id: str, data_dir: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Clean signal.multiscale (MATLAB) for the web and the ledger, with each KNN's walk-forward evidence attached."""
    ms = (s or {}).get("multiscale")
    if not isinstance(ms, dict):
        return None
    ev = evidence(asset_id, data_dir) or {}
    out: Dict[str, Any] = {"information_only": True}
    for name in list(SCALES) + [f"s{k}" for k in STRIDES]:
        r = ms.get(name)
        if not isinstance(r, dict):
            continue
        item = _clean(r)
        if ev.get(name):
            item["evidence"] = ev[name]
        out[name] = item
    ag = ms.get("agreement")
    if isinstance(ag, dict) and ag.get("n_voices"):
        out["agreement"] = {"voices": [str(v) for v in _as_list(ag.get("voices"))],
                            "votes": [int(v) for v in _as_list(ag.get("votes"))],
                            "n_voices": int(ag.get("n_voices")), "n_up": int(ag.get("n_up") or 0),
                            "n_down": int(ag.get("n_down") or 0), "all_agree": bool(ag.get("all_agree"))}
    return out if len(out) > 1 else None


def fan_settings_path(data_dir: Optional[Path] = None) -> Path:
    return Path(data_dir or DATA_DIR) / "fan_settings.json"


def write_fan_settings(enabled: bool, data_dir: Optional[Path] = None, agreement_gate: bool = True, min_rr: float = 1.0,
                       tp_cap_pct: float = 5.0, tuned_gates: bool = True) -> Path:
    """Tell MATLAB whether the fan is the average of the KNNs (future_forecast_knn.m, `timescale_fan_enabled`) and whether a LONG / SHORT needs
    all seven KNNs to agree (trade_signal.m, `timescale_agreement_gate`); both default on, and a missing file means on. `min_rr` is the
    minimum risk:reward of a fan-bracket trade (`fan_min_risk_reward`, default 1.0), `tp_cap_pct` its take-profit cap in % from
    the entry (`take_profit_cap_pct`, default 5, 0 = off), `tuned_gates` whether the per-asset tuned gates of core/gate_tuner.py are
    used (`tuned_gates_enabled`, default on)."""
    import json
    from datetime import datetime, timezone

    path = fan_settings_path(data_dir)
    payload = {"timescale_fan": bool(enabled), "agreement_gate": bool(agreement_gate), "min_rr": float(min_rr), "tp_cap_pct": float(tp_cap_pct), "tuned_gates": bool(tuned_gates),
               "written": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(path)
    return path


def fan_terminal_pct(s: Dict[str, Any]) -> Dict[str, Any]:
    """The averaged fan's 21-bar quantiles in % from the last closed bar, for the forward ledger (empty unless range_source is 'timescales')."""
    if (s or {}).get("range_source") != "timescales":
        return {}
    try:
        anchor = float(s.get("anchor_price") or s.get("entry_price"))
        return {f"avg_{lv}_pct": round((float(_as_list(s[f"predicted_{k}"])[-1]) / anchor - 1.0) * 100.0, 3)
                for lv, k in (("p05", "p5"), ("p25", "p25"), ("p50", "p50"), ("p75", "p75"), ("p95", "p95"))}
    except (KeyError, TypeError, ValueError, ZeroDivisionError, IndexError):
        return {}


def ledger_extras(ms: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Forward-ledger columns: predicted 21-bar return (%) of the weekly mean / median and of each stride KNN's mean, and
    the share of the seven KNN voices pointing up."""
    out: Dict[str, Any] = {}
    ms = ms or {}
    wk = ms.get("weekly") or {}
    if wk.get("available"):
        out["wk_ret_pct"] = wk.get("ret_mean_pct")
        out["wk_med_ret_pct"] = wk.get("ret_median_pct")
    for k in STRIDES:
        r = ms.get(f"s{k}") or {}
        if r.get("available"):
            out[f"s{k}_ret_pct"] = r.get("ret_mean_pct")
    ag = ms.get("agreement") or {}
    if ag.get("n_voices"):
        out["knn_up_share"] = round(float(ag.get("n_up") or 0) / float(ag["n_voices"]), 4)
    return out
