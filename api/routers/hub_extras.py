"""
OmniKNN API - Hub Pro Tools Router
Provides Custom Price Alerts, Cross-Asset Correlation & Regime Matrix,
and Trade Journal CSV/JSON Export & Custom Execution Fill Recording.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import math
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import numpy as np
import pandas as pd
import requests
from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import BaseModel, Field, field_validator

from api.context import pipeline
from core.data_engine import get_asset_by_id, is_24x7_asset, load_assets_registry

logger = logging.getLogger("OmniKNN-HubExtrasRouter")

router = APIRouter(prefix="/api", tags=["Hub Pro Tools & Analytics"])

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
JOURNAL_DIR = PROJECT_ROOT / "journal"
PRICE_ALERTS_FILE = CONFIG_DIR / "price_alerts.json"
USER_FILLS_FILE = JOURNAL_DIR / "user_fills.json"

_DEFAULT_PRICE_ALERTS_FILE = PRICE_ALERTS_FILE
_DEFAULT_USER_FILLS_FILE = USER_FILLS_FILE

_alerts_lock = threading.Lock()
_fills_lock = threading.Lock()

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.\-:@]{1,128}$")


def _ensure_contained(target: Path, base_dir: Path) -> Path:
    """Verify `target` resolves inside `base_dir` to prevent path traversal."""
    resolved_target = target.resolve()
    resolved_base = base_dir.resolve()
    if not resolved_target.is_relative_to(resolved_base):
        raise HTTPException(status_code=400, detail="Invalid file path outside permitted directory.")
    return resolved_target


def _get_alerts_path() -> Path:
    if PRICE_ALERTS_FILE != _DEFAULT_PRICE_ALERTS_FILE:
        p = Path(PRICE_ALERTS_FILE)
        return _ensure_contained(p, p.parent)
    return _ensure_contained(Path(CONFIG_DIR) / "price_alerts.json", Path(CONFIG_DIR))


def _get_fills_path() -> Path:
    if USER_FILLS_FILE != _DEFAULT_USER_FILLS_FILE:
        p = Path(USER_FILLS_FILE)
        return _ensure_contained(p, p.parent)
    return _ensure_contained(Path(JOURNAL_DIR) / "user_fills.json", Path(JOURNAL_DIR))


def _validate_safe_id(raw_id: str, label: str = "ID") -> str:
    clean = (raw_id or "").strip()
    if not clean or ".." in clean or "/" in clean or "\\" in clean or not _SAFE_ID_RE.match(clean):
        raise HTTPException(status_code=400, detail=f"Invalid {label}.")
    return clean


def _read_json_safe(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        raw = path.read_text(encoding="utf-8")
        if not raw.strip():
            return default
        return json.loads(raw)
    except Exception as exc:
        logger.warning(f"Failed reading JSON file {path}: {exc}")
        return default


def _write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ensure_contained(path, path.parent)
    tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass


def _load_alerts_list() -> List[Dict[str, Any]]:
    data = _read_json_safe(_get_alerts_path(), {"alerts": []})
    if isinstance(data, list):
        return [a for a in data if isinstance(a, dict)]
    if isinstance(data, dict) and isinstance(data.get("alerts"), list):
        return [a for a in data["alerts"] if isinstance(a, dict)]
    return []


def _save_alerts_list(alerts: List[Dict[str, Any]]) -> None:
    _write_json_atomic(_get_alerts_path(), {"alerts": alerts})


def _load_fills_dict() -> Dict[str, Dict[str, Any]]:
    data = _read_json_safe(_get_fills_path(), {})
    if isinstance(data, dict):
        return {str(k): v for k, v in data.items() if isinstance(v, dict)}
    return {}


def _save_fills_dict(fills: Dict[str, Dict[str, Any]]) -> None:
    _write_json_atomic(_get_fills_path(), fills)


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------

class PriceAlertCreateRequest(BaseModel):
    asset_id: str = Field(..., min_length=1, max_length=32)
    target_price: float = Field(..., gt=0)
    condition: Literal["above", "below"]
    note: str = Field("", max_length=300)
    notify_discord: bool = False
    source: Optional[str] = Field("manual", max_length=64)

    @field_validator("condition", mode="before")
    @classmethod
    def _norm_condition(cls, v: Any) -> Any:
        if isinstance(v, str):
            return v.strip().lower()
        return v

    @field_validator("target_price")
    @classmethod
    def _finite_price(cls, v: float) -> float:
        if not math.isfinite(v) or v <= 0:
            raise ValueError("target_price must be a positive finite number.")
        return float(v)


class JournalFillUpdateRequest(BaseModel):
    user_fill_price: Optional[float] = Field(None, gt=0)
    user_exit_fill_price: Optional[float] = Field(None, gt=0)
    user_notes: Optional[str] = Field(None, max_length=1000)

    @field_validator("user_fill_price", "user_exit_fill_price")
    @classmethod
    def _finite_optional_price(cls, v: Optional[float]) -> Optional[float]:
        if v is None:
            return None
        if not math.isfinite(v) or v <= 0:
            raise ValueError("Fill price must be a positive finite number.")
        return float(v)


# ---------------------------------------------------------------------------
# Price Alerts Endpoints
# ---------------------------------------------------------------------------

def _evaluate_alert(alert: Dict[str, Any], summaries: Dict[str, Optional[float]]) -> Dict[str, Any]:
    asset_id = str(alert.get("asset_id") or "").strip().upper()
    if asset_id not in summaries:
        curr_price: Optional[float] = None
        if asset_id and ".." not in asset_id and "/" not in asset_id and "\\" not in asset_id and _SAFE_ID_RE.match(asset_id):
            try:
                summary = pipeline.data_engine.get_market_summary(asset_id)
                raw_p = summary.get("current_price") if isinstance(summary, dict) else None
                if raw_p is not None and math.isfinite(float(raw_p)) and float(raw_p) > 0:
                    curr_price = float(raw_p)
            except Exception as exc:
                logger.debug(f"Price alert summary lookup failed for {asset_id}: {exc}")
        summaries[asset_id] = curr_price

    current_price = summaries.get(asset_id)
    target_price = float(alert.get("target_price") or 0.0)
    condition = str(alert.get("condition") or "above").lower()

    triggered = False
    distance_pct: Optional[float] = None
    if current_price is not None and current_price > 0 and target_price > 0:
        if condition == "above":
            triggered = current_price >= target_price
        elif condition == "below":
            triggered = current_price <= target_price
        distance_pct = round(((target_price - current_price) / current_price) * 100.0, 3)

    return {
        **alert,
        "asset_id": asset_id,
        "target_price": target_price,
        "condition": condition,
        "current_price": round(current_price, 6) if current_price is not None else None,
        "triggered": bool(triggered),
        "distance_pct": distance_pct,
    }


def _dispatch_price_alert_discord(alert: Dict[str, Any]) -> None:
    """Best-effort asynchronous Discord notification when a price alert triggers."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return
    try:
        notifier = getattr(pipeline, "notifier", None)
        if not notifier:
            return
        targets = notifier._targets(["active_signals", "all_signals"])
        if not targets:
            return
        asset_id = alert["asset_id"]
        cond = "Crossed Above" if alert["condition"] == "above" else "Crossed Below"
        target_p = alert["target_price"]
        curr_p = alert.get("current_price")
        note = alert.get("note") or "Custom Price Alert"
        embed = {
            "title": f"🔔 Price Alert Triggered — {asset_id}",
            "description": f"**{asset_id}** {cond} `${target_p:,.4f}` (Current: `${curr_p:,.4f}`)" if curr_p else f"**{asset_id}** {cond} `${target_p:,.4f}`",
            "color": 0x00E676 if alert["condition"] == "above" else 0xFF1744,
            "fields": [
                {"name": "Note", "value": note, "inline": False},
                {"name": "Source", "value": str(alert.get("source") or "manual"), "inline": True},
            ],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        payload = {"username": notifier.bot_name, "avatar_url": notifier.avatar_url, "embeds": [embed]}
        for ch in targets:
            url = ch.get("webhook_url", "")
            if not url or "webhooks/test/" in url:
                continue
            try:
                requests.post(url, json=payload, headers={"Content-Type": "application/json"}, timeout=4)
            except Exception as exc:
                logger.debug(f"Price alert Discord post failed for {ch.get('name')}: {exc}")
    except Exception as exc:
        logger.debug(f"Price alert Discord dispatch skipped: {exc}")


@router.get("/alerts")
def list_price_alerts() -> Dict[str, Any]:
    """Lists all custom price alerts evaluated against current market prices."""
    with _alerts_lock:
        alerts = _load_alerts_list()

    summaries: Dict[str, Optional[float]] = {}
    evaluated = [_evaluate_alert(a, summaries) for a in alerts]

    newly_notified: List[Dict[str, Any]] = []
    if not os.environ.get("PYTEST_CURRENT_TEST"):
        for ev in evaluated:
            if ev["triggered"] and ev.get("notify_discord") and not ev.get("discord_notified"):
                newly_notified.append(ev)

    if newly_notified:
        notified_ids = {x["id"] for x in newly_notified}
        with _alerts_lock:
            latest = _load_alerts_list()
            changed = False
            for item in latest:
                if item.get("id") in notified_ids and not item.get("discord_notified"):
                    item["discord_notified"] = True
                    changed = True
            if changed:
                _save_alerts_list(latest)
        for ev in newly_notified:
            ev["discord_notified"] = True
            threading.Thread(target=_dispatch_price_alert_discord, args=(ev,), daemon=True).start()

    return {
        "success": True,
        "alerts": evaluated,
        "count": len(evaluated),
        "triggered_count": sum(1 for a in evaluated if a["triggered"]),
    }


@router.post("/alerts")
def create_price_alert(req: PriceAlertCreateRequest) -> Dict[str, Any]:
    """Creates and persists a custom price alert in config/price_alerts.json."""
    asset = get_asset_by_id(req.asset_id)
    if not asset:
        raise HTTPException(status_code=404, detail=f"Asset '{req.asset_id}' not found.")
    clean_asset_id = str(asset["id"]).upper()

    alert_record: Dict[str, Any] = {
        "id": uuid.uuid4().hex[:12],
        "asset_id": clean_asset_id,
        "target_price": float(req.target_price),
        "condition": req.condition,
        "note": (req.note or "").strip(),
        "notify_discord": bool(req.notify_discord),
        "source": (req.source or "manual").strip() or "manual",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "discord_notified": False,
    }

    with _alerts_lock:
        alerts = _load_alerts_list()
        alerts.insert(0, alert_record)
        _save_alerts_list(alerts)

    evaluated = _evaluate_alert(alert_record, {})
    return {"success": True, "alert": evaluated}


@router.delete("/alerts/{alert_id}")
def delete_price_alert(alert_id: str) -> Dict[str, Any]:
    """Deletes a custom price alert by ID."""
    clean_id = _validate_safe_id(alert_id, label="alert_id")
    with _alerts_lock:
        alerts = _load_alerts_list()
        remaining = [a for a in alerts if str(a.get("id")) != clean_id]
        if len(remaining) == len(alerts):
            raise HTTPException(status_code=404, detail=f"Alert '{clean_id}' not found.")
        _save_alerts_list(remaining)
    return {"success": True, "deleted": clean_id}


# ---------------------------------------------------------------------------
# Cross-Asset Correlation & Regime Matrix Endpoint
# ---------------------------------------------------------------------------

def _safe_round(val: Any, ndigits: int = 4, default: Optional[float] = None) -> Optional[float]:
    try:
        f = float(val)
        if math.isfinite(f):
            return round(f, ndigits)
    except (TypeError, ValueError):
        pass
    return default


def _normalize_close_series(df: pd.DataFrame) -> pd.Series:
    if df is None or df.empty or "Close" not in df.columns:
        return pd.Series(dtype=float)
    idx = pd.to_datetime(df.index, utc=True, errors="coerce")
    valid = ~idx.isna()
    if not valid.any():
        return pd.Series(dtype=float)
    clean_idx = pd.DatetimeIndex(idx[valid]).tz_localize(None).normalize()
    closes = pd.to_numeric(df["Close"].iloc[valid], errors="coerce").values
    s = pd.Series(closes, index=clean_idx).dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


@router.get("/analytics/correlation-matrix")
def get_correlation_matrix(
    window: int = Query(90, ge=14, le=730, description="Lookback window of aligned trading dates (14..730)"),
) -> Dict[str, Any]:
    """
    Computes pairwise Pearson correlation of daily percentage returns over the last `window`
    aligned dates across enabled assets, along with annualized volatility, 21-day return,
    and current volatility regime.
    """
    enabled_assets = [a for a in load_assets_registry() if a.get("enabled", True)]
    returns_map: Dict[str, pd.Series] = {}
    asset_meta_by_id: Dict[str, Dict[str, Any]] = {}

    for asset in enabled_assets:
        aid = str(asset["id"]).strip().upper()
        try:
            df, _ = pipeline.data_engine.get_asset_data(aid, allow_stale=True)
        except Exception as exc:
            logger.warning(f"Correlation matrix skipping {aid}: {exc}")
            continue

        close_s = _normalize_close_series(df)
        if len(close_s) < 3:
            continue

        ret_s = close_s.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
        if len(ret_s) < 2:
            continue

        returns_map[aid] = ret_s

        recent_rets = ret_s.tail(window)
        ann_factor = math.sqrt(365.0 if is_24x7_asset(aid) else 252.0)
        std_val = float(recent_rets.std(ddof=1)) if len(recent_rets) >= 2 else 0.0
        ann_vol = _safe_round(std_val * ann_factor * 100.0, 2, 0.0)

        if len(close_s) >= 22 and float(close_s.iloc[-22]) > 0:
            ret_21d = _safe_round(((float(close_s.iloc[-1]) / float(close_s.iloc[-22])) - 1.0) * 100.0, 2)
        elif len(close_s) >= 2 and float(close_s.iloc[0]) > 0:
            ret_21d = _safe_round(((float(close_s.iloc[-1]) / float(close_s.iloc[0])) - 1.0) * 100.0, 2)
        else:
            ret_21d = None

        regime_name = "UNKNOWN"
        regime_idx: Optional[int] = None
        try:
            sig = pipeline.load_matlab_signal(aid, refresh=False)
            if isinstance(sig, dict):
                regime_name = str(sig.get("regime_name") or "UNKNOWN")
                if sig.get("regime") is not None:
                    regime_idx = int(sig["regime"])
        except Exception as exc:
            logger.debug(f"Regime lookup unavailable for {aid}: {exc}")

        asset_meta_by_id[aid] = {
            "id": aid,
            "name": asset.get("name", aid),
            "category": asset.get("category", "Custom"),
            "ann_vol_pct": ann_vol,
            "return_21d_pct": ret_21d,
            "regime_name": regime_name,
            "regime": regime_idx,
            "bars": int(len(recent_rets)),
        }

    asset_ids = list(returns_map.keys())
    n = len(asset_ids)
    matrix: List[List[float]] = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    aligned_dates_count = 0
    start_date: Optional[str] = None
    end_date: Optional[str] = None

    if n >= 2:
        joined = pd.concat(returns_map, axis=1, join="inner").sort_index()
        if len(joined) >= min(window, 14):
            aligned = joined.tail(window)
            aligned_dates_count = int(len(aligned))
            start_date = aligned.index[0].strftime("%Y-%m-%d")
            end_date = aligned.index[-1].strftime("%Y-%m-%d")
            corr_df = aligned.corr(method="pearson")
            for i, ai in enumerate(asset_ids):
                for j, aj in enumerate(asset_ids):
                    if i == j:
                        matrix[i][j] = 1.0
                    else:
                        val = corr_df.loc[ai, aj] if (ai in corr_df.index and aj in corr_df.columns) else np.nan
                        matrix[i][j] = _safe_round(val, 4, 0.0) if (val is not None and pd.notna(val)) else 0.0
        else:
            # Sparse / staggered date fallback: compute pairwise inner alignment
            max_pair_dates = 0
            all_dates: List[pd.Timestamp] = []
            for i, ai in enumerate(asset_ids):
                for j in range(i + 1, n):
                    aj = asset_ids[j]
                    pair = pd.concat([returns_map[ai], returns_map[aj]], axis=1, join="inner").sort_index().tail(window)
                    if len(pair) >= 2:
                        max_pair_dates = max(max_pair_dates, len(pair))
                        all_dates.extend([pair.index[0], pair.index[-1]])
                        val = pair.iloc[:, 0].corr(pair.iloc[:, 1], method="pearson")
                        c_val = _safe_round(val, 4, 0.0) if pd.notna(val) else 0.0
                        matrix[i][j] = c_val
                        matrix[j][i] = c_val
            aligned_dates_count = max_pair_dates
            if all_dates:
                start_date = min(all_dates).strftime("%Y-%m-%d")
                end_date = max(all_dates).strftime("%Y-%m-%d")
    elif n == 1:
        tail_s = returns_map[asset_ids[0]].tail(window)
        aligned_dates_count = int(len(tail_s))
        if len(tail_s) > 0:
            start_date = tail_s.index[0].strftime("%Y-%m-%d")
            end_date = tail_s.index[-1].strftime("%Y-%m-%d")

    return {
        "success": True,
        "window": window,
        "aligned_dates": aligned_dates_count,
        "start_date": start_date,
        "end_date": end_date,
        "asset_ids": asset_ids,
        "matrix": matrix,
        "assets": [asset_meta_by_id[aid] for aid in asset_ids],
    }


# ---------------------------------------------------------------------------
# Journal Export & Custom Execution Fill Recording Endpoints
# ---------------------------------------------------------------------------

_EXPORT_COLUMNS = [
    "id",
    "date",
    "exit_date",
    "asset_id",
    "asset_name",
    "direction",
    "confidence",
    "regime",
    "regime_name",
    "entry_price",
    "take_profit",
    "stop_loss",
    "risk_reward",
    "exit_price",
    "pnl_pct",
    "gross_pnl_pct",
    "cost_pct",
    "dollar_pnl",
    "outcome",
    "status",
    "era",
    "trade_module",
    "user_fill_price",
    "user_exit_fill_price",
    "slippage_pct",
    "exit_slippage_pct",
    "user_notes",
]


@router.get("/journal/export")
def export_journal(
    format: str = Query("csv", description="Export format: csv or json"),
    filter_type: str = Query("all", description="Filter type: all, closed, active, abstain"),
    asset_id: Optional[str] = Query("ALL", description="Filter by asset ticker or ALL"),
    direction: Optional[str] = Query("ALL", description="Filter by LONG, SHORT, ABSTAIN, or ALL"),
    limit: int = Query(5000, ge=1, le=50000),
) -> Response:
    """Exports enriched trade journal records as downloadable CSV or JSON."""
    fmt = (format or "csv").strip().lower()
    if fmt not in ("csv", "json"):
        raise HTTPException(status_code=422, detail="Invalid export format. Use 'csv' or 'json'.")

    clean_asset = None if (not asset_id or asset_id.strip().upper() == "ALL") else asset_id.strip().upper()
    clean_dir = None if (not direction or direction.strip().upper() == "ALL") else direction.strip().upper()
    clean_filter = (filter_type or "all").strip().lower()
    if clean_filter not in ("all", "closed", "active", "abstain"):
        clean_filter = "all"

    data = pipeline.journal.get_enriched_records(
        limit=limit,
        asset_id=clean_asset,
        filter_type=clean_filter,
        direction=clean_dir,
    )
    records = data.get("records", [])

    with _fills_lock:
        fills = _load_fills_dict()

    export_rows: List[Dict[str, Any]] = []
    for rec in records:
        rec_id = str(rec.get("id") or "")
        fill = fills.get(rec_id, {})
        row = {col: rec.get(col) for col in _EXPORT_COLUMNS}
        if fill:
            row["user_fill_price"] = fill.get("user_fill_price")
            row["user_exit_fill_price"] = fill.get("user_exit_fill_price")
            row["slippage_pct"] = fill.get("slippage_pct")
            row["exit_slippage_pct"] = fill.get("exit_slippage_pct")
            row["user_notes"] = fill.get("user_notes")
        export_rows.append(row)

    if fmt == "json":
        payload = {
            "success": True,
            "filter_type": clean_filter,
            "asset_id": clean_asset or "ALL",
            "direction": clean_dir or "ALL",
            "count": len(export_rows),
            "summary": data.get("summary", {}),
            "records": export_rows,
        }
        return Response(
            content=json.dumps(payload, indent=2, default=str),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="omniknn_journal_{clean_filter}.json"'},
        )

    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=_EXPORT_COLUMNS, extrasaction="ignore")
    writer.writeheader()
    for row in export_rows:
        writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in _EXPORT_COLUMNS})

    return Response(
        content=output.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="omniknn_journal_{clean_filter}.csv"'},
    )


@router.get("/journal/fills")
def get_journal_fills() -> Dict[str, Any]:
    """Returns the saved journal/user_fills.json dictionary keyed by trade_id."""
    with _fills_lock:
        return _load_fills_dict()


def _compute_slippage_pct(
    actual_price: Optional[float],
    recorded_price: Optional[float],
    direction: str,
    is_exit: bool = False,
) -> Optional[float]:
    if actual_price is None or recorded_price is None:
        return None
    if recorded_price <= 0 or actual_price <= 0:
        return None
    dir_up = (direction or "").strip().upper()
    raw_pct = ((actual_price - recorded_price) / recorded_price) * 100.0
    if dir_up == "SHORT":
        signed = raw_pct if is_exit else -raw_pct
    else:
        signed = -raw_pct if is_exit else raw_pct
    return round(signed, 4)


@router.patch("/journal/{trade_id}/fill")
def update_journal_fill(trade_id: str, req: JournalFillUpdateRequest) -> Dict[str, Any]:
    """Persists custom execution fill price(s) and notes for a journal trade and computes slippage %."""
    clean_trade_id = _validate_safe_id(trade_id, label="trade_id")

    recorded_entry: Optional[float] = None
    recorded_exit: Optional[float] = None
    direction = ""
    try:
        rec = next(
            (r for r in pipeline.journal.get_records(limit=None) if str(r.get("id")) == clean_trade_id),
            None,
        )
        if rec:
            direction = str(rec.get("direction") or "").upper()
            raw_entry = rec.get("entry_price")
            raw_exit = rec.get("exit_price")
            if raw_entry is not None and float(raw_entry) > 0:
                recorded_entry = float(raw_entry)
            if raw_exit is not None and float(raw_exit) > 0:
                recorded_exit = float(raw_exit)
    except Exception as exc:
        logger.debug(f"Journal lookup during fill update skipped for {clean_trade_id}: {exc}")

    updates = req.model_dump(exclude_unset=True)

    with _fills_lock:
        fills = _load_fills_dict()
        existing = dict(fills.get(clean_trade_id, {}))

        if "user_fill_price" in updates:
            existing["user_fill_price"] = updates["user_fill_price"]
        if "user_exit_fill_price" in updates:
            existing["user_exit_fill_price"] = updates["user_exit_fill_price"]
        if "user_notes" in updates:
            existing["user_notes"] = (updates["user_notes"] or "").strip()

        u_entry = existing.get("user_fill_price")
        u_exit = existing.get("user_exit_fill_price")

        existing["trade_id"] = clean_trade_id
        existing["recorded_entry_price"] = recorded_entry
        existing["recorded_exit_price"] = recorded_exit
        existing["slippage_pct"] = _compute_slippage_pct(u_entry, recorded_entry, direction, is_exit=False)
        existing["exit_slippage_pct"] = _compute_slippage_pct(u_exit, recorded_exit, direction, is_exit=True)
        existing["updated_at"] = datetime.now(timezone.utc).isoformat()

        fills[clean_trade_id] = existing
        _save_fills_dict(fills)

    return {"success": True, "trade_id": clean_trade_id, "fill": existing}
