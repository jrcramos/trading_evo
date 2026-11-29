"""
Trade Journal & Historical Signal Audit Log
Persists every generated trade signal in SQLite database and human-readable text format
for ongoing performance verification, compliance, and member tracking.
Prevents OOM and file corruption by using indexed SQLite instead of full JSON rewrites.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional

from core import price_settled, trade_costs
from core.horizon import horizon_exit_date, trades_every_day

logger = logging.getLogger(__name__)

JOURNAL_DIR = Path(__file__).resolve().parent.parent / "journal"
JOURNAL_DIR.mkdir(parents=True, exist_ok=True)
JOURNAL_DB = JOURNAL_DIR / "trade_journal.db"
JOURNAL_FILE = JOURNAL_DIR / "trade_journal.json"
JOURNAL_TXT = JOURNAL_DIR / "trade_journal.txt"
DATA_DIR = Path(__file__).resolve().parent.parent / "matlab_engine" / "data"  # price CSVs (tests point this elsewhere)


def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def _safe_int(val: Any) -> Optional[int]:
    if val is None:
        return None
    try:
        return int(val)
    except (ValueError, TypeError):
        return None


def evo_share_liq(share_usd: float) -> float:
    """Loss ($) that takes an evolved-strategy trade's share: LIQ_SHARE of it (core/evo_strategy.py; the research run's liquidation)."""
    return 0.95 * float(share_usd)


class TradeJournal:
    """Manages appending and retrieving historical trade cards using SQLite."""

    # Closure hooks are process-wide so EVERY reconcile path (scheduler monitor, manual trigger,
    # GET /api/journal, GET /api/performance, POST /api/journal/reconcile) sends the same alert.
    _closure_hooks: List[Callable[[Dict[str, Any]], bool]] = []
    # Give up retrying an undelivered closure alert after this many days.
    ALERT_RETRY_DAYS = 3
    # Opt-in for tests that exercise the alert path against a temporary database with a fake hook.
    force_alerts: bool = False

    @classmethod
    def register_closure_hook(cls, hook: Callable[[Dict[str, Any]], bool]) -> None:
        """Registers a callable(trade)->bool invoked once per closed trade (True = delivered)."""
        name = getattr(hook, "__qualname__", None)
        # Newest registration wins per hook name, so a re-created pipeline can never cause double alerts.
        cls._closure_hooks[:] = [h for h in cls._closure_hooks if getattr(h, "__qualname__", None) != name]
        cls._closure_hooks.append(hook)

    def __init__(
        self,
        journal_path: Optional[Path] = None,
        db_path: Optional[Path] = None,
        txt_path: Optional[Path] = None,
        legacy_json_path: Optional[Path] = None,
    ):
        if db_path:
            self.db_path = Path(db_path)
            self.legacy_json_path = Path(legacy_json_path) if legacy_json_path else None
        elif journal_path:
            p = Path(journal_path)
            if p.suffix == ".json":
                self.db_path = p.with_suffix(".db")
                self.legacy_json_path = p
            else:
                self.db_path = p
                self.legacy_json_path = Path(legacy_json_path) if legacy_json_path else None
        else:
            self.db_path = JOURNAL_DB
            self.legacy_json_path = legacy_json_path or JOURNAL_FILE

        self.journal_path = self.db_path  # Backward compatibility alias
        self.txt_path = Path(txt_path) if txt_path else JOURNAL_TXT
        self._init_db()

    @contextmanager
    def _get_connection(self) -> Generator[sqlite3.Connection, None, None]:
        """Yields a configured SQLite connection and guarantees closure on exit."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            conn.execute("PRAGMA busy_timeout = 5000;")
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        """Initializes database schema and auto-migrates legacy JSON records if necessary."""
        try:
            with self._get_connection() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS signals (
                        id TEXT PRIMARY KEY,
                        logged_at TEXT,
                        asset_id TEXT,
                        asset_name TEXT,
                        date TEXT,
                        exit_date TEXT,
                        direction TEXT,
                        confidence REAL,
                        regime INTEGER,
                        regime_name TEXT,
                        entry_price REAL,
                        take_profit REAL,
                        stop_loss REAL,
                        risk_reward REAL,
                        status TEXT,
                        outcome TEXT,
                        exit_price REAL,
                        pnl_pct REAL,
                        dollar_pnl REAL,
                        card_text TEXT,
                        extra_json TEXT
                    );
                    """
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_signals_date ON signals(date DESC);")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_signals_asset ON signals(asset_id);")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_signals_direction ON signals(direction);")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_signals_outcome ON signals(outcome);")
                conn.commit()

                # Migration: track whether the closure alert was delivered (0 = pending, 1 = sent, 2 = in flight).
                cols = {row[1] for row in conn.execute("PRAGMA table_info(signals);").fetchall()}
                if "alert_sent" not in cols:
                    conn.execute("ALTER TABLE signals ADD COLUMN alert_sent INTEGER DEFAULT 0;")
                    # Trades already closed before this migration must not trigger a burst of old alerts.
                    conn.execute("UPDATE signals SET alert_sent = 1 WHERE outcome IN ('WIN', 'LOSS');")
                    conn.commit()

                # Check if table is empty and legacy JSON exists to auto-migrate
                cursor = conn.execute("SELECT COUNT(*) FROM signals;")
                count = cursor.fetchone()[0]
                if count == 0 and self.legacy_json_path and self.legacy_json_path.exists():
                    self._migrate_from_json(conn, self.legacy_json_path)
        except Exception as e:
            logger.error(f"Failed to initialize trade journal SQLite database: {e}")

    def _migrate_from_json(self, conn: sqlite3.Connection, json_path: Path) -> int:
        """Auto-migrates records from a legacy JSON journal file into SQLite."""
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, list) or not data:
                return 0

            # Insert in chronological order (legacy JSON had newest first at index 0)
            rows = []
            known_keys = {
                "id", "logged_at", "asset_id", "asset_name", "date", "exit_date",
                "direction", "confidence", "regime", "regime_name", "entry_price",
                "take_profit", "stop_loss", "risk_reward", "status", "outcome",
                "exit_price", "pnl_pct", "dollar_pnl", "card_text"
            }
            for item in reversed(data):
                if not isinstance(item, dict):
                    continue
                rec_id = item.get("id") or f"{item.get('asset_id')}_{item.get('date')}_{uuid.uuid4().hex[:8]}"
                logged_at = item.get("logged_at") or datetime.now(timezone.utc).isoformat()
                extra_keys = {k: v for k, v in item.items() if k not in known_keys}
                extra_json = json.dumps(extra_keys) if extra_keys else None

                rows.append((
                    rec_id,
                    logged_at,
                    item.get("asset_id"),
                    item.get("asset_name"),
                    item.get("date"),
                    item.get("exit_date"),
                    item.get("direction"),
                    _safe_float(item.get("confidence")),
                    _safe_int(item.get("regime")),
                    item.get("regime_name"),
                    _safe_float(item.get("entry_price")),
                    _safe_float(item.get("take_profit")),
                    _safe_float(item.get("stop_loss")),
                    _safe_float(item.get("risk_reward")),
                    item.get("status"),
                    item.get("outcome"),
                    _safe_float(item.get("exit_price")),
                    _safe_float(item.get("pnl_pct")),
                    _safe_float(item.get("dollar_pnl")),
                    item.get("card_text"),
                    extra_json,
                ))

            if rows:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO signals (
                        id, logged_at, asset_id, asset_name, date, exit_date,
                        direction, confidence, regime, regime_name, entry_price,
                        take_profit, stop_loss, risk_reward, status, outcome,
                        exit_price, pnl_pct, dollar_pnl, card_text, extra_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    rows
                )
                conn.commit()
                logger.info(f"Successfully migrated {len(rows)} records from {json_path.name} to {self.db_path.name}.")
                return len(rows)
        except Exception as e:
            logger.warning(f"Could not migrate legacy JSON journal from {json_path}: {e}")
        return 0

    def log_signal(self, signal_data: Dict[str, Any]) -> None:
        """Appends signal record to trade journal in SQLite and human-readable TXT."""
        now_utc = datetime.now(timezone.utc)
        now_ts = now_utc.timestamp()
        asset_id = signal_data.get("asset_id")
        date_str = signal_data.get("date")
        rec_id = signal_data.get("id")
        if not rec_id:
            rec_id = f"{asset_id}_{date_str}_{now_ts:.6f}_{uuid.uuid4().hex[:6]}"
        logged_at = signal_data.get("logged_at") or now_utc.isoformat()

        entry = {
            "id": rec_id,
            "logged_at": logged_at,
            "asset_id": asset_id,
            "asset_name": signal_data.get("asset_name"),
            "date": date_str,
            "exit_date": signal_data.get("exit_date"),
            "direction": signal_data.get("direction"),
            "confidence": _safe_float(signal_data.get("confidence")),
            "regime": _safe_int(signal_data.get("regime")),
            "regime_name": signal_data.get("regime_name"),
            "entry_price": _safe_float(signal_data.get("entry_price")),
            "take_profit": _safe_float(signal_data.get("take_profit")),
            "stop_loss": _safe_float(signal_data.get("stop_loss")),
            "risk_reward": _safe_float(signal_data.get("risk_reward")),
            "status": signal_data.get("status"),
            "outcome": signal_data.get("outcome"),
            "exit_price": _safe_float(signal_data.get("exit_price")),
            "pnl_pct": _safe_float(signal_data.get("pnl_pct")),
            "dollar_pnl": _safe_float(signal_data.get("dollar_pnl")),
            "card_text": signal_data.get("card_text"),
        }

        extra_keys = {k: v for k, v in signal_data.items() if k not in entry}
        extra_json = json.dumps(extra_keys) if extra_keys else None

        # O(1) single-record SQLite insert
        try:
            with self._get_connection() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO signals (
                        id, logged_at, asset_id, asset_name, date, exit_date,
                        direction, confidence, regime, regime_name, entry_price,
                        take_profit, stop_loss, risk_reward, status, outcome,
                        exit_price, pnl_pct, dollar_pnl, card_text, extra_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        entry["id"], entry["logged_at"], entry["asset_id"], entry["asset_name"],
                        entry["date"], entry["exit_date"], entry["direction"], entry["confidence"],
                        entry["regime"], entry["regime_name"], entry["entry_price"],
                        entry["take_profit"], entry["stop_loss"], entry["risk_reward"],
                        entry["status"], entry["outcome"], entry["exit_price"],
                        entry["pnl_pct"], entry["dollar_pnl"], entry["card_text"],
                        extra_json
                    )
                )
                conn.commit()
        except Exception as e:
            logger.error(f"Failed to insert signal into SQLite journal: {e}")

        # Append to human-readable TXT
        if self.txt_path:
            try:
                self.txt_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.txt_path, "a", encoding="utf-8") as f:
                    f.write(f"\n\n[LOGGED {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]\n")
                    f.write(str(signal_data.get("card_text", "")) + "\n")
            except Exception as e:
                logger.error(f"Failed to append journal TXT: {e}")

    # Rows that can still be an open trade (columns only: no extra_json is parsed for the others). Every row parsed costs ~2 ms
    # (the card's full signal is in extra_json), and open_positions() is called many times per page load.
    OPEN_ROWS_SQL = ("direction IN ('LONG', 'SHORT') AND (outcome IS NULL OR outcome NOT IN ('WIN', 'LOSS')) "
                     "AND (status IS NULL OR UPPER(status) NOT LIKE 'CLOSED%')")

    def get_records(self, limit: Optional[int] = 100, where: Optional[str] = None, params: tuple = ()) -> List[Dict[str, Any]]:
        """Retrieves historical journal records from SQLite, newest first. `where` = an optional SQL filter on the table's own
        columns (with `params`), so callers that need a few rows do not parse every row's extra fields."""
        if not self.db_path.exists():
            return []
        try:
            with self._get_connection() as conn:
                cond = f" WHERE {where}" if where else ""
                if limit is not None and limit > 0:
                    cursor = conn.execute(f"SELECT * FROM signals{cond} ORDER BY rowid DESC LIMIT ?;", (*params, limit))
                else:
                    cursor = conn.execute(f"SELECT * FROM signals{cond} ORDER BY rowid DESC;", params)
                rows = cursor.fetchall()

            records = []
            for row in rows:
                rec = dict(row)
                extra = rec.pop("extra_json", None)
                if extra:
                    try:
                        extra_dict = json.loads(extra)
                        if isinstance(extra_dict, dict):
                            for k, v in extra_dict.items():
                                if k not in rec:
                                    rec[k] = v
                    except Exception as e:
                        logger.warning(f"journal record field not parsed ({type(e).__name__}: {e})")
                records.append(rec)
            return records
        except Exception as e:
            logger.error(f"Failed to load journal records: {e}")
            return []

    def performance_breakdown(self, min_trades: int = 5, alert_win_rate: float = 45.0) -> Dict[str, Any]:
        """
        Live results grouped by asset and by (asset, regime), from closed trades only.
        A group with at least `min_trades` closed trades and a win rate below `alert_win_rate`
        is flagged, so an asset/regime that underperforms its backtest is caught early
        instead of judged on a few days of noise.
        """
        groups: Dict[str, Dict[str, Any]] = {}
        for r in self.get_records(limit=None):
            if r.get("outcome") not in ("WIN", "LOSS"):
                continue
            asset = str(r.get("asset_id") or "?").upper()
            regime = r.get("regime")
            for key in (asset, f"{asset}/R{regime}" if regime is not None else None):
                if not key:
                    continue
                g = groups.setdefault(key, {"key": key, "trades": 0, "wins": 0, "pnl_pct": 0.0, "dollar_pnl": 0.0})
                g["trades"] += 1
                g["wins"] += 1 if r.get("outcome") == "WIN" else 0
                g["pnl_pct"] += float(r.get("pnl_pct") or 0)
                g["dollar_pnl"] += float(r.get("dollar_pnl") or 0)
        rows = []
        for g in groups.values():
            g["win_rate"] = round(g["wins"] / g["trades"] * 100, 1)
            g["pnl_pct"] = round(g["pnl_pct"], 2)
            g["dollar_pnl"] = round(g["dollar_pnl"], 2)
            g["sample_ok"] = g["trades"] >= min_trades
            g["underperforming"] = g["sample_ok"] and g["win_rate"] < alert_win_rate
            rows.append(g)
        rows.sort(key=lambda x: x["key"])
        return {
            "groups": rows,
            "flagged": [g["key"] for g in rows if g["underperforming"]],
            "min_trades": min_trades,
        }

    def open_positions(self, reconcile: bool = True) -> List[Dict[str, Any]]:
        """All still-open LONG/SHORT journal trades (raw rows, newest first) after settling any that have closed."""
        if reconcile:
            try:
                self.reconcile_and_persist_trades()
            except Exception as e:
                logger.warning(f"Open-position check: reconcile skipped ({e})")

        today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        out: List[Dict[str, Any]] = []
        for r in self.get_records(limit=None, where=self.OPEN_ROWS_SQL):
            if not self._is_trade(r):
                continue
            if r.get("outcome") in ("WIN", "LOSS"):
                continue
            if str(r.get("status") or "").upper().startswith("CLOSED"):
                continue
            if r.get("trade_module") != "evo":
                exit_d = self._scheduled_exit(r)
                if exit_d and exit_d[0].isdigit() and exit_d < today_str:
                    continue  # holding horizon already elapsed; reconcile closes it
            out.append(r)
        return out

    def find_open_position(
        self, asset_id: str, direction: Optional[str] = None, reconcile: bool = True
    ) -> Optional[Dict[str, Any]]:
        """
        Newest still-open journal trade for this asset (in `direction` if given, else in either direction), else None.
        Used to stop the pipeline from re-signalling (and re-posting) a trade that is already running.
        """
        clean_asset = str(asset_id or "").strip().upper()
        clean_dir = str(direction or "").strip().upper() or None
        if not clean_asset or (clean_dir is not None and clean_dir not in ("LONG", "SHORT")):
            return None
        for r in self.open_positions(reconcile=reconcile):
            if str(r.get("asset_id") or "").strip().upper() != clean_asset:
                continue
            if clean_dir and str(r.get("direction") or "").strip().upper() != clean_dir:
                continue
            return r
        return None

    # ------------------------------------------------------------------
    # Closure alert delivery (single source of truth for every reconcile path)
    # ------------------------------------------------------------------
    def _claim_alert(self, trade_id: Any) -> bool:
        """Atomically claims a pending alert so concurrent reconcilers cannot double-send."""
        try:
            with self._get_connection() as conn:
                cur = conn.execute(
                    "UPDATE signals SET alert_sent = 2 WHERE id = ? AND COALESCE(alert_sent, 0) = 0;",
                    (trade_id,),
                )
                conn.commit()
                return cur.rowcount == 1
        except Exception as e:
            logger.warning(f"Could not claim closure alert for {trade_id}: {e}")
            return False

    def _finish_alert(self, trade_id: Any, delivered: bool) -> None:
        try:
            with self._get_connection() as conn:
                conn.execute("UPDATE signals SET alert_sent = ? WHERE id = ?;", (1 if delivered else 0, trade_id))
                conn.commit()
        except Exception as e:
            logger.warning(f"Could not update closure alert state for {trade_id}: {e}")

    def _pending_alert_records(self) -> List[Dict[str, Any]]:
        """Closed trades whose alert was never delivered (failed send / UI-closed), within the retry window."""
        cutoff = (datetime.now(timezone.utc) - timedelta(days=self.ALERT_RETRY_DAYS)).strftime("%Y-%m-%d")
        pending: List[Dict[str, Any]] = []
        try:
            with self._get_connection() as conn:
                rows = conn.execute(
                    "SELECT * FROM signals WHERE outcome IN ('WIN', 'LOSS') "
                    "AND COALESCE(alert_sent, 0) = 0 AND COALESCE(exit_date, '') >= ?;",
                    (cutoff,),
                ).fetchall()
            for row in rows:
                rec = dict(row)
                extra = rec.pop("extra_json", None)
                if extra:
                    try:
                        for k, v in json.loads(extra).items():
                            rec.setdefault(k, v)
                    except Exception as e:
                        logger.warning(f"journal record field not parsed ({type(e).__name__}: {e})")
                pending.append(rec)
        except Exception as e:
            logger.warning(f"Could not load pending closure alerts: {e}")
        return pending

    def _dispatch_closure_alerts(self, trades: List[Dict[str, Any]]) -> None:
        """Sends closure alerts off-thread (so a GET request never blocks on Discord) with retry bookkeeping."""
        hooks = list(TradeJournal._closure_hooks)
        if not hooks or not trades:
            return
        # Only the real journal may alert. Any other database (tests, scratch copies, backups) holds fixture or
        # historical trades; alerting for those is what flooded the live #closed channel with the same fake trades.
        if not self.force_alerts:
            try:
                is_real = Path(self.db_path).resolve() == Path(JOURNAL_DB).resolve()
            except Exception:
                is_real = False
            if not is_real or "PYTEST_CURRENT_TEST" in os.environ:
                return

        def _worker() -> None:
            for t in trades:
                tid = t.get("id")
                if not tid or not self._claim_alert(tid):
                    continue
                delivered = False
                try:
                    delivered = all(bool(h(t)) for h in hooks)
                except Exception as e:
                    logger.warning(f"Closure alert hook failed for {tid}: {e}")
                self._finish_alert(tid, delivered)

        threading.Thread(target=_worker, name="OmniKNN-ClosureAlerts", daemon=True).start()

    @staticmethod
    def _load_prices(asset_id: str):
        """
        Daily OHLC for trade evaluation with an ISO `_DateStr` column, sorted, or None when there is no price file.
        The Yahoo-sourced crypto files lose whole bars now and then (BTC_1d.csv and ETH_1d.csv had no 2026-09-29 row), and a
        missing bar means a TP/SL touch that day is never seen and the bar count is one short. For 24/7 assets the gaps
        are filled from the exchange file the model itself reads (<ASSET>USDT_1d.csv). Dates are parsed with the same
        routine as the model's loader, so the exchange file's '29-Sep-2026' style works too.
        """
        import pandas as pd
        from core.timesfm_backtest import parse_dates

        aid = str(asset_id or "").strip().upper()
        main = DATA_DIR / f"{aid}_1d.csv"
        alt = DATA_DIR / f"{aid}USDT_1d.csv"
        if not main.exists():
            main, alt = (alt, main) if alt.exists() else (main, alt)
        if not main.exists():
            return None

        def _read(path):
            frame = pd.read_csv(path)
            col = next((c for c in ("Date", "OpenTime") if c in frame.columns), None)
            if col is None or "Close" not in frame.columns:
                return None
            iso = parse_dates(frame[col]).dt.strftime("%Y-%m-%d")
            frame = frame.assign(_DateStr=iso).dropna(subset=["_DateStr"])
            return frame.drop_duplicates("_DateStr", keep="last")

        df = _read(main)
        if df is None:
            return None
        if trades_every_day(aid) and alt.exists() and alt != main:
            try:
                other = _read(alt)
                if other is not None:
                    cutoff = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
                    fill = other[(~other["_DateStr"].isin(df["_DateStr"])) & (other["_DateStr"] >= cutoff)]
                    if len(fill):
                        keep = [c for c in ("Open", "High", "Low", "Close", "_DateStr") if c in fill.columns]
                        df = pd.concat([df, fill[keep]], ignore_index=True)
            except Exception as e:
                logger.info(f"Journal price gap-fill skipped for {aid}: {e}")
        return df.sort_values("_DateStr").reset_index(drop=True)

    @staticmethod
    def _has_recorded_size(rec: Dict[str, Any]) -> bool:
        ps = rec.get("position_size")
        if isinstance(ps, dict) and (_safe_float(ps.get("margin_usd")) or 0) > 0 and (_safe_float(ps.get("leverage")) or 0) > 0:
            return True
        ks = rec.get("kelly_sizing")
        return isinstance(ks, dict) and (_safe_float(ks.get("recommended_position_usd")) or 0) > 0 \
            and (_safe_float(ks.get("effective_leverage")) or 0) > 0

    @classmethod
    def _normalise_dollars(cls, rec: Dict[str, Any]) -> None:
        """
        Put every trade's dollar P&L on ONE basis. Trades logged after position sizing was recorded use that size
        (margin x leverage). The first rows of the journal were logged without one and carry dollars on a flat $10,000
        notional, which is ten times the account: a single stop-out could show about -$2,000 on a $1,000 account. For those
        the dollars are recomputed at the standard size (a stop-out costs DEFAULT_RISK_PCT of DEFAULT_CAPITAL), the same
        rule used for open trades. Display only: the stored row is not changed.
        """
        if not cls._is_trade(rec) or rec.get("pnl_pct") is None:
            return
        if cls._has_recorded_size(rec):
            rec["dollar_basis"] = "recorded position size"
            return
        rec["dollar_pnl"] = round(cls._position_notional(rec) * float(rec["pnl_pct"]) / 100.0, 2)
        rec["dollar_basis"] = (f"standard size: a stop-out costs {cls.DEFAULT_RISK_PCT:g}% of "
                               f"${cls.DEFAULT_CAPITAL:,.0f} (no size was recorded)")

    @staticmethod
    def _scheduled_exit(rec: Dict[str, Any]) -> str:
        """
        Last day of the holding period. Equities, indices, gold and FX run to the 21st BAR (core/horizon.py), not the
        21st calendar day; crypto trades every day, so its recorded exit date already is 21 bars.
        """
        aid = str(rec.get("asset_id") or "").strip().upper()
        start = str(rec.get("date") or "")[:10]
        if aid and start and not trades_every_day(aid):
            bar_exit = horizon_exit_date(aid, start)
            if bar_exit:
                return bar_exit
        return str(rec.get("exit_date") or "").strip()[:10]

    # Fallbacks for legacy rows that carry no recorded position size: mirror the live sizing rule
    # (loss at the stop-loss == risk_pct of capital) instead of an arbitrary flat notional.
    DEFAULT_CAPITAL = 1000.0
    DEFAULT_RISK_PCT = 2.0

    @classmethod
    def _position_notional(cls, signal: Dict[str, Any]) -> float:
        """
        USD notional the trade was actually sized at, so dollar P&L reflects leverage and capital
        rather than a fixed $10k. Prefers the size recorded with the signal (margin x leverage);
        otherwise derives it from entry/stop so the stop-out loses DEFAULT_RISK_PCT of capital.
        """
        ps = signal.get("position_size")                     # the card's position size (margin % of capital, 2026-10-12 on)
        if isinstance(ps, dict):
            margin = _safe_float(ps.get("margin_usd"))
            lev = _safe_float(ps.get("leverage"))
            if margin and lev and margin > 0 and lev > 0:
                return margin * lev
        ks = signal.get("kelly_sizing")                      # older signals: the Kelly size they were logged with
        if isinstance(ks, dict):
            margin = _safe_float(ks.get("recommended_position_usd"))
            lev = _safe_float(ks.get("effective_leverage"))
            if margin and lev and margin > 0 and lev > 0:
                return margin * lev
        entry = _safe_float(signal.get("entry_price")) or 0.0
        stop = _safe_float(signal.get("stop_loss")) or 0.0
        if entry > 0 and stop > 0 and abs(entry - stop) > 1e-9:
            return cls.DEFAULT_CAPITAL * (cls.DEFAULT_RISK_PCT / 100.0) / (abs(entry - stop) / entry)
        return cls.DEFAULT_CAPITAL

    def _evaluate_live_signal(self, signal: Dict[str, Any], live_prices: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """
        Evaluates an active or logged signal against actual historical price bars
        and real-time live prices if exit date has passed or price touched TP/SL.
        """
        import pandas as pd

        direction = signal.get("direction", "ABSTAIN")
        if direction == "ABSTAIN":
            signal["outcome"] = "ABSTAIN"
            signal["pnl_pct"] = 0.0
            signal["dollar_pnl"] = 0.0
            return signal

        # If already closed with realized pnl, return as is
        if signal.get("pnl_pct") is not None and signal.get("outcome") in ("WIN", "LOSS"):
            return signal

        if str(signal.get("trade_module") or "").lower() == "evo":
            return self._evaluate_evo_trade(signal, live_prices)

        asset_id = (signal.get("asset_id") or "").strip().upper()
        entry_price = float(signal.get("entry_price") or 0)
        tp_price = float(signal.get("take_profit") or 0)
        sl_price = float(signal.get("stop_loss") or 0)
        signal_date = str(signal.get("date") or "")[:10]
        # Resolve target scheduled horizon date (e.g. 21 days from entry)
        exit_date_target = None
        card_text = signal.get("card_text") or ""
        m_target = re.search(r"Exit by\s+(\d{4}-\d{2}-\d{2})", card_text)
        if m_target:
            exit_date_target = m_target.group(1)
        if not exit_date_target:
            raw_exit = str(signal.get("exit_date") or "").strip()
            if len(raw_exit) >= 10 and raw_exit[0].isdigit() and "-" in raw_exit[:10]:
                exit_date_target = raw_exit[:10]

        # Guard: If target exit date was mistakenly recorded as <= signal_date, default to 21 days forward
        if exit_date_target and signal_date and exit_date_target <= signal_date:
            try:
                exit_date_target = (pd.to_datetime(signal_date) + pd.Timedelta(days=21)).strftime("%Y-%m-%d")
            except Exception as e:
                logger.warning(f"exit date not derived from the signal date ({type(e).__name__}: {e})")

        # The holding period is 21 BARS (the horizon the model is validated on), so non-crypto assets run past the 21st
        # calendar day; see core/horizon.py. The exit date printed on older cards was 21 calendar days.
        if asset_id and signal_date and not trades_every_day(asset_id):
            bar_exit = horizon_exit_date(asset_id, signal_date)
            if bar_exit:
                exit_date_target = bar_exit

        if not asset_id or entry_price <= 0 or not signal_date:
            return signal

        # Look for price history
        try:
            df = self._load_prices(asset_id)
            if df is None:
                return signal
            # Bars dated on/after `settled` may still carry an intraday price (the live board's row, not yet downloaded again):
            # a level touch on them counts, but the trade is never closed at their close (core/price_settled.py).
            settled = price_settled.settled_before(asset_id, DATA_DIR)
            wait_close = False

            match_idx = df.index[df["_DateStr"] == signal_date].tolist()
            if not match_idx:
                # A signal dated on a non-trading day (a weekend) carries the last completed bar's price, so the
                # trade starts from THAT bar and the first real bar after it is checked against TP/SL. (Starting at
                # the next bar skipped it.) A signal newer than the data starts from the latest bar and is marked
                # to the live price.
                before = df.index[df["_DateStr"] < signal_date].tolist()
                match_idx = before[-1:] or df.index[df["_DateStr"] >= signal_date].tolist()
            if not match_idx:
                return signal

            start_idx = match_idx[0]
            sub_df = df.iloc[start_idx:start_idx + 22]
            if len(sub_df) <= 1:
                curr_c = float(sub_df.iloc[0]["Close"]) if len(sub_df) == 1 else entry_price
                if live_prices and asset_id in live_prices and live_prices[asset_id] > 0:
                    curr_c = float(live_prices[asset_id])
                elif live_prices and asset_id == "BTC" and "BTCUSDT" in live_prices and live_prices["BTCUSDT"] > 0:
                    curr_c = float(live_prices["BTCUSDT"])

                if entry_price > 10.0 and (curr_c < 0.60 * entry_price or curr_c > 1.80 * entry_price):
                    logger.warning(f"Journal evaluation: ignoring anomalous live price {curr_c} for {asset_id} (entry was {entry_price})")
                    curr_c = entry_price

                today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
                outcome = None
                exit_price = None
                exit_date = None
                if direction == "LONG":
                    if tp_price > 0 and curr_c >= tp_price:
                        outcome = "WIN"
                        exit_price = tp_price
                        exit_date = today_str
                    elif sl_price > 0 and curr_c <= sl_price:
                        outcome = "LOSS"
                        exit_price = min(sl_price, curr_c)
                        exit_date = today_str
                elif direction == "SHORT":
                    if tp_price > 0 and curr_c <= tp_price:
                        outcome = "WIN"
                        exit_price = tp_price
                        exit_date = today_str
                    elif sl_price > 0 and curr_c >= sl_price:
                        outcome = "LOSS"
                        exit_price = max(sl_price, curr_c)
                        exit_date = today_str

                if outcome is None:
                    if direction == "LONG":
                        unrealized_pct = ((curr_c - entry_price) / entry_price) * 100
                    else:
                        unrealized_pct = ((entry_price - curr_c) / entry_price) * 100
                    # Mark to market NET of costs: entry + exit fees and slippage, plus funding accrued so far
                    unrealized_pct -= trade_costs.round_trip_pct(direction, trade_costs.days_between(signal_date, today_str), asset_id=asset_id)
                    signal["outcome"] = "ACTIVE"
                    signal["exit_price"] = round(curr_c, 4)
                    signal["pnl_pct"] = round(unrealized_pct, 2)
                    signal["dollar_pnl"] = round(self._position_notional(signal) * (unrealized_pct / 100.0), 2)
                    signal["status"] = f"ACTIVE ({'+' if unrealized_pct >= 0 else ''}{unrealized_pct:.2f}%)"
                    signal["exit_date"] = exit_date_target
                    return signal

            outcome = None
            exit_price = None
            exit_date = None
            today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            live_p = (live_prices.get(asset_id) if live_prices else None) or (live_prices.get("BTCUSDT") if live_prices and asset_id == "BTC" else None)

            for _, row in sub_df.iloc[1:].iterrows():
                curr_h = float(row.get("High", row["Close"]))
                curr_l = float(row.get("Low", row["Close"]))
                row_date = str(row["_DateStr"])
                bar_c = float(row.get("Close", entry_price))

                # Outlier / bad tick guard: ignore corrupt wicks or scale mismatches
                if entry_price > 10.0:
                    if curr_l <= 0 or curr_l < 0.60 * entry_price:
                        logger.warning(f"Journal evaluation: ignoring anomalous bar Low {curr_l} for {asset_id} on {row_date} (entry was {entry_price})")
                        curr_l = min(float(row.get("Open", entry_price)), bar_c, entry_price)
                        if curr_l < 0.60 * entry_price:
                            curr_l = entry_price
                    if curr_h > 1.80 * entry_price or curr_h <= 0:
                        logger.warning(f"Journal evaluation: ignoring anomalous bar High {curr_h} for {asset_id} on {row_date} (entry was {entry_price})")
                        curr_h = max(float(row.get("Open", entry_price)), bar_c, entry_price)
                        if curr_h > 1.80 * entry_price:
                            curr_h = entry_price

                # A daily bar does not say which level was touched first. When ONE bar touches both the take-profit and the
                # stop the trade is booked as a LOSS (the pessimistic order), and a stop that the bar gaps through fills
                # at the bar's open, not at the stop price. Both used to favour the trade (TP was tested first and the
                # stop always filled at its own price), which inflated the win rate of every real trade.
                bar_open = float(row.get("Open", bar_c))
                if entry_price > 10.0 and (bar_open < 0.60 * entry_price or bar_open > 1.80 * entry_price):
                    bar_open = entry_price   # bad tick: do not let it set a fill price
                is_today = row_date == today_str
                if direction == "LONG":
                    tp_hit = tp_price > 0 and curr_h >= tp_price
                    sl_hit = sl_price > 0 and curr_l <= sl_price
                    both_touched = tp_hit and sl_hit
                    if tp_hit and is_today and live_p and live_p < 0.95 * tp_price:
                        logger.info(f"Journal evaluation: suppressing false LONG TP on current bar for {asset_id} (live price {live_p} < TP {tp_price})")
                        tp_hit = False
                    if sl_hit and is_today and live_p and live_p > 1.05 * sl_price:
                        logger.info(f"Journal evaluation: suppressing false LONG SL on current bar for {asset_id} (live price {live_p} > SL {sl_price})")
                        sl_hit = False
                    if both_touched and is_today:
                        # Today's bar touched both levels and a tick filter discarded one of them: the order is unknowable and
                        # the bar is still forming, so decide nothing yet instead of booking the flattering side.
                        tp_hit = sl_hit = False
                    if sl_hit:
                        outcome, exit_date = "LOSS", row_date
                        exit_price = min(sl_price, bar_open) if bar_open > 0 else sl_price
                        break
                    if tp_hit:
                        outcome, exit_price, exit_date = "WIN", tp_price, row_date
                        break
                elif direction == "SHORT":
                    tp_hit = tp_price > 0 and curr_l <= tp_price
                    sl_hit = sl_price > 0 and curr_h >= sl_price
                    both_touched = tp_hit and sl_hit
                    if tp_hit and is_today and live_p and live_p > 1.05 * tp_price:
                        logger.info(f"Journal evaluation: suppressing false SHORT TP on current bar for {asset_id} (live price {live_p} > TP {tp_price})")
                        tp_hit = False
                    if sl_hit and is_today and live_p and live_p < 0.95 * sl_price:
                        logger.info(f"Journal evaluation: suppressing false SHORT SL on current bar for {asset_id} (live price {live_p} < SL {sl_price})")
                        sl_hit = False
                    if both_touched and is_today:
                        # Today's bar touched both levels and a tick filter discarded one of them: the order is unknowable and
                        # the bar is still forming, so decide nothing yet instead of booking the flattering side.
                        tp_hit = sl_hit = False
                    if sl_hit:
                        outcome, exit_date = "LOSS", row_date
                        exit_price = max(sl_price, bar_open) if bar_open > 0 else sl_price
                        break
                    if tp_hit:
                        outcome, exit_price, exit_date = "WIN", tp_price, row_date
                        break

                # If bar reached or passed scheduled exit date, close trade on expiration
                if exit_date_target and row_date >= exit_date_target:
                    if row_date >= settled:
                        wait_close = True               # the horizon bar's close is not final yet: closed after the download
                        break
                    last_c = float(row["Close"])
                    exit_price = last_c
                    exit_date = row_date
                    if direction == "LONG":
                        outcome = "WIN" if exit_price >= entry_price else "LOSS"
                    else:
                        outcome = "WIN" if exit_price <= entry_price else "LOSS"
                    break

            if outcome is None:
                has_reached_horizon = len(sub_df) >= 22
                today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
                is_past_exit_date = bool(exit_date_target and today_str > exit_date_target)

                if (has_reached_horizon or is_past_exit_date) and not wait_close and str(sub_df.iloc[-1]["_DateStr"]) < settled:
                    last_row = sub_df.iloc[-1]
                    exit_price = float(last_row["Close"])
                    exit_date = str(last_row["_DateStr"])
                    if direction == "LONG":
                        outcome = "WIN" if exit_price >= entry_price else "LOSS"
                    else:
                        outcome = "WIN" if exit_price <= entry_price else "LOSS"
                else:
                    curr_c = float(sub_df.iloc[-1]["Close"])
                    if live_prices and asset_id in live_prices and live_prices[asset_id] > 0:
                        curr_c = float(live_prices[asset_id])
                    elif live_prices and asset_id == "BTC" and "BTCUSDT" in live_prices and live_prices["BTCUSDT"] > 0:
                        curr_c = float(live_prices["BTCUSDT"])

                    if entry_price > 10.0 and (curr_c < 0.60 * entry_price or curr_c > 1.80 * entry_price):
                        logger.warning(f"Journal evaluation: ignoring anomalous live price {curr_c} for {asset_id} (entry was {entry_price})")
                        curr_c = entry_price

                    # Check if live quote crossed TP or SL
                    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
                    if direction == "LONG":
                        if tp_price > 0 and curr_c >= tp_price:
                            outcome = "WIN"
                            exit_price = tp_price
                            exit_date = today_str
                        elif sl_price > 0 and curr_c <= sl_price:
                            outcome = "LOSS"
                            exit_price = min(sl_price, curr_c)
                            exit_date = today_str
                    elif direction == "SHORT":
                        if tp_price > 0 and curr_c <= tp_price:
                            outcome = "WIN"
                            exit_price = tp_price
                            exit_date = today_str
                        elif sl_price > 0 and curr_c >= sl_price:
                            outcome = "LOSS"
                            exit_price = max(sl_price, curr_c)
                            exit_date = today_str

                    if outcome is None:
                        if direction == "LONG":
                            unrealized_pct = ((curr_c - entry_price) / entry_price) * 100
                        else:
                            unrealized_pct = ((entry_price - curr_c) / entry_price) * 100
                        unrealized_pct -= trade_costs.round_trip_pct(direction, trade_costs.days_between(signal_date, today_str), asset_id=asset_id)
                        signal["outcome"] = "ACTIVE"
                        signal["exit_price"] = round(curr_c, 4)
                        signal["pnl_pct"] = round(unrealized_pct, 2)
                        signal["dollar_pnl"] = round(self._position_notional(signal) * (unrealized_pct / 100.0), 2)
                        signal["status"] = f"ACTIVE ({'+' if unrealized_pct >= 0 else ''}{unrealized_pct:.2f}%)"
                        signal["exit_date"] = exit_date_target
                        return signal

            # Realized exit
            if direction == "LONG":
                pnl_pct = ((exit_price - entry_price) / entry_price) * 100
            else:
                pnl_pct = ((entry_price - exit_price) / entry_price) * 100

            # Realised P&L is NET of costs (fees and slippage both ways, funding for longs): a trade that closes a hair
            # above its entry is a loss once it has paid for itself, so the outcome follows the net result.
            gross_pct = pnl_pct
            cost_pct = trade_costs.round_trip_pct(direction, trade_costs.days_between(signal_date, exit_date), asset_id=asset_id)
            pnl_pct = gross_pct - cost_pct
            outcome = "WIN" if pnl_pct > 0 else "LOSS"
            signal["gross_pnl_pct"] = round(gross_pct, 2)
            signal["cost_pct"] = round(cost_pct, 2)
            dollar_pnl = round(self._position_notional(signal) * (pnl_pct / 100.0), 2)
            signal["outcome"] = outcome
            signal["exit_price"] = round(exit_price, 4)
            signal["exit_date"] = exit_date
            signal["pnl_pct"] = round(pnl_pct, 2)
            signal["dollar_pnl"] = dollar_pnl
            signal["status"] = f"{outcome} ({'+' if pnl_pct >= 0 else ''}{pnl_pct:.2f}%)"
        except Exception as e:
            logger.warning(f"Error evaluating live signal: {e}")

        return signal

    def _evaluate_evo_trade(self, signal: Dict[str, Any], live_prices: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """
        A trade of the evolved-strategy module (trade_module 'evo'). The rule the strategy was tested on (evo_returns.m): the
        position read after the close of bar t is held to the close of t + 1, and a flat reading is position 0. So the WHOLE trade
        ends at the close of the first bar after its entry bar where the strategy reads flat or the other side (exit_reason
        strategy_flat / strategy_flip), or earlier if a bar touches the stop (the move that takes the asset's whole share; the
        research run books that day as liquidated). No take-profit and no 21-bar horizon. Without a usable reading the trade stays
        open, marked to the market: it is never closed on a guess.

        Size changes (user 2026-11-24: "part of the trade is closed which is never recorded anywhere"): while the trade is open, a
        bar where the strategy's size differs from the held size by evo_strategy.SIZE_STEP or more is the card's ADD / REDUCE, done
        at that bar's close. An ADD is a new lot at that close (the average entry moves); a REDUCE closes the same fraction of every
        lot at that close and is booked as its own closed row (exit_reason strategy_reduce, see _book_evo_resizes), so it counts in
        the wins / losses and the dollars. This row then carries what is left: P&L on the lots still held, each paying its own costs.
        The stop follows the size (the move that takes the share at the size held). Resizes already booked (evo_size_events) are kept
        as booked, so a later recomputed history cannot rewrite them.
        """
        direction = str(signal.get("direction") or "").upper()
        asset_id = (signal.get("asset_id") or "").strip().upper()
        entry_price = float(signal.get("entry_price") or 0)
        sl_price = float(signal.get("stop_loss") or 0)
        signal_date = str(signal.get("date") or "")[:10]
        snap = signal.get("evo_strategy") if isinstance(signal.get("evo_strategy"), dict) else {}
        entry_bar = str(snap.get("bar_date") or signal.get("feature_date") or signal_date)[:10]
        if direction not in ("LONG", "SHORT") or not asset_id or entry_price <= 0 or not signal_date:
            return signal
        try:
            df = self._load_prices(asset_id)
            if df is None:
                return signal
            reading = None
            try:
                from core import evo_strategy
                reading = evo_strategy.reading(asset_id)
                ex = evo_strategy.exit_signal(reading, direction, entry_bar, snap)
            except Exception as e:
                logger.warning(f"Evolved strategy reading for the {asset_id} trade not usable ({e}); the trade stays open")
                ex = None

            settled = price_settled.settled_before(asset_id, DATA_DIR)   # see core/price_settled.py
            events = self._evo_size_events(signal, snap, entry_bar, direction, reading, df, ex, settled)
            notional0 = self._position_notional(signal)

            def state(until: Optional[str]) -> Dict[str, Any]:
                """The lots after the size changes of the bars BEFORE `until` (all when None)."""
                return self._evo_lots(signal, events, notional0, entry_price, signal_date, until)

            today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            live_p = (live_prices.get(asset_id) if live_prices else None) or (
                live_prices.get("BTCUSDT") if live_prices and asset_id == "BTC" else None)
            outcome_reason, exit_price, exit_date = None, None, None
            for _, row in df[df["_DateStr"] > entry_bar].iterrows():
                row_date = str(row["_DateStr"])
                if ex and row_date > ex["bar_date"]:
                    break                                   # the exit bar is missing from the price file: booked below
                bar_c = float(row.get("Close", entry_price))
                stop_now = state(row_date)["stop"] if events else sl_price
                if stop_now > 0:
                    hi, lo = float(row.get("High", bar_c)), float(row.get("Low", bar_c))
                    bar_open = float(row.get("Open", bar_c))
                    if entry_price > 10.0:                  # bad tick guard, as for the KNN trades
                        if lo <= 0 or lo < 0.60 * entry_price:
                            lo = min(bar_open, bar_c, entry_price)
                        if hi <= 0 or hi > 1.80 * entry_price:
                            hi = max(bar_open, bar_c, entry_price)
                        if bar_open < 0.60 * entry_price or bar_open > 1.80 * entry_price:
                            bar_open = entry_price
                    hit = lo <= stop_now if direction == "LONG" else hi >= stop_now
                    if hit and row_date == today_str and live_p and (
                            live_p > 1.05 * stop_now if direction == "LONG" else live_p < 0.95 * stop_now):
                        hit = False                         # today's forming bar: a wick the live price does not confirm
                    if hit:
                        exit_price = min(stop_now, bar_open) if direction == "LONG" else max(stop_now, bar_open)
                        outcome_reason, exit_date = "stop", row_date
                        break
                if ex and row_date == ex["bar_date"]:
                    if row_date < settled:              # the exit bar's close is final: the whole trade goes at it
                        outcome_reason, exit_price, exit_date = ex["reason"], bar_c, row_date
                    break                               # else it stays open, marked, until the price download
            if outcome_reason is None and ex and str(ex["bar_date"]) < settled and not (df["_DateStr"] == ex["bar_date"]).any():
                prior = df[df["_DateStr"] <= ex["bar_date"]]
                if len(prior):
                    outcome_reason, exit_date = ex["reason"], ex["bar_date"]
                    exit_price = float(prior["Close"].iloc[-1])   # the last close on or before the exit bar

            if outcome_reason is None:
                curr_c = float(df["Close"].iloc[-1])
                if live_p and live_p > 0 and not (entry_price > 10.0 and (live_p < 0.60 * entry_price or live_p > 1.80 * entry_price)):
                    curr_c = float(live_p)
                st = state(None)
                stop_now = st["stop"] if events else sl_price
                if stop_now > 0 and (curr_c <= stop_now if direction == "LONG" else curr_c >= stop_now):
                    outcome_reason, exit_date = "stop", today_str
                    exit_price = min(stop_now, curr_c) if direction == "LONG" else max(stop_now, curr_c)
                else:
                    gross_usd, cost_usd, basis = self._evo_close_lots(st["lots"], direction, curr_c, today_str, asset_id)
                    unrealized = (gross_usd - cost_usd) / basis * 100 if basis > 0 else 0.0
                    self._evo_mark_state(signal, st, events)
                    signal["outcome"] = "ACTIVE"
                    signal["exit_price"] = round(curr_c, 4)
                    signal["pnl_pct"] = round(unrealized, 2)
                    signal["dollar_pnl"] = round(gross_usd - cost_usd, 2)
                    signal["status"] = f"ACTIVE ({'+' if unrealized >= 0 else ''}{unrealized:.2f}%)"
                    signal["exit_date"] = None              # no date of its own: it ends when the strategy goes flat or turns
                    return signal

            st = state(exit_date)
            gross_usd, cost_usd, basis = self._evo_close_lots(st["lots"], direction, exit_price, exit_date, asset_id)
            gross = gross_usd / basis * 100 if basis > 0 else 0.0
            cost = cost_usd / basis * 100 if basis > 0 else 0.0
            pnl = gross - cost
            outcome = "WIN" if pnl > 0 else "LOSS"
            self._evo_mark_state(signal, st, [e for e in events if e["bar_date"] < exit_date])
            signal["gross_pnl_pct"] = round(gross, 2)
            signal["cost_pct"] = round(cost, 2)
            signal["outcome"] = outcome
            signal["exit_price"] = round(exit_price, 4)
            signal["exit_date"] = exit_date
            signal["exit_reason"] = outcome_reason
            signal["pnl_pct"] = round(pnl, 2)
            signal["dollar_pnl"] = round(gross_usd - cost_usd, 2)
            signal["status"] = f"{outcome} ({'+' if pnl >= 0 else ''}{pnl:.2f}%)"
        except Exception as e:
            logger.warning(f"Error evaluating evolved-strategy trade: {e}")
        return signal

    def _evo_size_events(self, signal: Dict[str, Any], snap: Dict[str, Any], entry_bar: str, direction: str,
                         reading: Optional[Dict[str, Any]], df: Any, ex: Optional[Dict[str, Any]],
                         settled: Optional[str] = None) -> List[Dict[str, Any]]:
        """The trade's size changes, oldest first: the ones booked on the row (evo_size_events, kept as booked), then the new ones from
        the strategy's readings after them, before the exit bar, each at its bar's close. [] for a trade with no strategy size of its
        own (a KNN trade handed to the strategy keeps the KNN's size)."""
        from core import evo_strategy
        if snap.get("adopted") or snap.get("position") is None:
            return []
        events = [dict(e, booked=True) for e in (signal.get("evo_size_events") or []) if isinstance(e, dict) and e.get("bar_date")]
        held = float(events[-1]["to_x"]) if events else abs(float(snap["position"]))
        last = max([entry_bar] + [str(e["bar_date"])[:10] for e in events])
        pos = evo_strategy.trusted_positions(reading, last, snap)
        if ex:
            pos = [(b, p) for b, p in pos if b < ex["bar_date"]]
        for bar, a, x in evo_strategy.size_changes(direction, held, pos):
            if settled and bar >= settled:
                break                                   # its close is not final yet: booked after the price download
            prior = df[df["_DateStr"] <= bar]
            if not len(prior):
                break
            events.append({"bar_date": bar, "from_x": round(a, 4), "to_x": round(x, 4), "price": float(prior["Close"].iloc[-1]),
                           "kind": "add" if x > a else "reduce", "booked": False})
        return events

    def _evo_lots(self, signal: Dict[str, Any], events: List[Dict[str, Any]], notional0: float, entry_price: float, signal_date: str,
                  until: Optional[str]) -> Dict[str, Any]:
        """Lots [qty, price, date] after the size changes before `until`, the partial closes they made and the stop at the size held.
        The share (the isolated margin the strategy sizes on) = margin_usd; x of the share -> notional = share * x at the bar's close."""
        direction = str(signal.get("direction") or "").upper()
        asset_id = str(signal.get("asset_id") or "").upper()
        ps = signal.get("position_size") if isinstance(signal.get("position_size"), dict) else {}
        share = _safe_float(ps.get("margin_usd")) or 0.0
        lots = [[notional0 / entry_price, entry_price, signal_date]]
        partials = []
        for e in events:
            if until is not None and e["bar_date"] >= until:
                break
            price, a, x = float(e["price"]), float(e["from_x"]), float(e["to_x"])
            if price <= 0 or a <= 0:
                continue
            if x > a:
                lots.append([share * (x - a) / price, price, e["bar_date"]])
            else:
                f = 1.0 - x / a
                closed = [[q * f, px, d] for q, px, d in lots]
                gross_usd, cost_usd, basis = self._evo_close_lots(closed, direction, price, e["bar_date"], asset_id)
                partials.append({**e, "closed_fraction": f, "gross_usd": gross_usd, "cost_usd": cost_usd, "basis_usd": basis,
                                 "avg_entry": sum(q * px for q, px, _ in closed) / max(sum(q for q, _, _ in closed), 1e-300)})
                lots = [[q * (1.0 - f), px, d] for q, px, d in lots]
        qty = sum(q for q, _, _ in lots)
        basis = sum(q * px for q, px, _ in lots)
        avg = basis / qty if qty > 0 else entry_price
        stop = 0.0
        if share > 0 and qty > 0 and basis > evo_share_liq(share):
            stop = avg - evo_share_liq(share) / qty if direction == "LONG" else avg + evo_share_liq(share) / qty
            stop = max(stop, 0.0)
        return {"lots": lots, "partials": partials, "qty": qty, "basis": basis, "avg": avg, "stop": stop,
                "held_x": basis / share if share > 0 else None}

    @staticmethod
    def _evo_close_lots(lots: List[List[Any]], direction: str, price: float, date: str, asset_id: str):
        """(gross $, costs $, entry notional $) of closing these lots at `price` on `date`: each lot pays the round trip and the funding
        of its own days held."""
        gross = cost = basis = 0.0
        for q, px, d in lots:
            n = q * px
            gross += q * ((price - px) if direction == "LONG" else (px - price))
            cost += n * trade_costs.round_trip_pct(direction, trade_costs.days_between(d, date), asset_id=asset_id) / 100.0
            basis += n
        return gross, cost, basis

    @staticmethod
    def _evo_mark_state(signal: Dict[str, Any], st: Dict[str, Any], events: List[Dict[str, Any]]) -> None:
        """Fields the journal page shows for a strategy trade that changed size."""
        signal["evo_size_events"] = events
        signal["evo_partial_closes"] = st["partials"]
        if events:
            signal["avg_entry_price"] = round(st["avg"], 6)
            signal["held_notional_usd"] = round(st["basis"], 2)
            if st.get("held_x") is not None:
                signal["held_position_x"] = round(st["held_x"], 4)
            signal["stop_loss_now"] = round(st["stop"], 6)

    def _book_evo_resizes(self, rec: Dict[str, Any], evaluated: Dict[str, Any]) -> int:
        """Saves the size changes the evaluation found that are not booked yet: each REDUCE as its own closed row (it counts in the
        wins / losses and the dollars; the closed-trades channel is told), and every change on the trade's row (evo_size_events), so
        later evaluations start from them. Idempotent: the partial row's id is the trade's id + the bar. Returns rows added."""
        events = [e for e in (evaluated.get("evo_size_events") or []) if isinstance(e, dict)]
        if not events or all(e.get("booked") for e in events):
            return 0
        partials = {p["bar_date"]: p for p in (evaluated.get("evo_partial_closes") or [])}
        now = datetime.now(timezone.utc).isoformat()
        direction = str(rec.get("direction") or "").upper()
        aid = str(rec.get("asset_id") or "").upper()
        added = 0
        try:
            with self._get_connection() as conn:
                for e in events:
                    if e.get("booked") or e.get("kind") != "reduce" or e["bar_date"] not in partials:
                        continue
                    p = partials[e["bar_date"]]
                    basis = float(p["basis_usd"] or 0.0)
                    if basis <= 0:
                        continue
                    gross, cost = 100 * p["gross_usd"] / basis, 100 * p["cost_usd"] / basis
                    pnl = gross - cost
                    usd = p["gross_usd"] - p["cost_usd"]
                    outcome = "WIN" if pnl > 0 else "LOSS"
                    frac = 100.0 * float(p["closed_fraction"])
                    text = (f"PARTIAL CLOSE — {aid} {direction}: the evolved strategy cut the position from {float(e['from_x']):.4f}x to "
                            f"{float(e['to_x']):.4f}x of the share after the close of {e['bar_date']}, so {frac:.1f}% of it was closed "
                            f"at that close (average entry {p['avg_entry']:.6g} -> {float(e['price']):.6g}: {pnl:+.2f}% after costs, "
                            f"{'+' if usd >= 0 else '-'}${abs(usd):,.2f} on ${basis:,.2f}). Trade {rec.get('id')}, opened {rec.get('date')}.")
                    extra = {"trade_module": "evo", "exit_reason": "strategy_reduce", "partial_close": True,
                             "parent_trade_id": rec.get("id"), "closed_fraction_pct": round(frac, 2), "from_x": e["from_x"],
                             "to_x": e["to_x"], "gross_pnl_pct": round(gross, 2), "cost_pct": round(cost, 2),
                             "feature_date": rec.get("feature_date"),
                             # dollars = this row's notional x its P&L (margin_usd x leverage = the closed notional)
                             "position_size": {"margin_usd": round(basis, 2), "leverage": 1.0, "notional_usd": round(basis, 2),
                                               "rule": "part of an evolved-strategy trade closed by a REDUCE"}}
                    cur = conn.execute(
                        """
                        INSERT OR IGNORE INTO signals (
                            id, logged_at, asset_id, asset_name, date, exit_date, direction, confidence, regime, regime_name,
                            entry_price, take_profit, stop_loss, risk_reward, status, outcome, exit_price, pnl_pct, dollar_pnl,
                            card_text, extra_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (f"{rec.get('id')}__reduce_{e['bar_date']}", now, rec.get("asset_id"), rec.get("asset_name"), rec.get("date"),
                         e["bar_date"], direction, _safe_float(rec.get("confidence")), _safe_int(rec.get("regime")),
                         rec.get("regime_name"), round(float(p["avg_entry"]), 6), 0.0, 0.0, 0.0,
                         f"CLOSED_{outcome} ({'+' if pnl >= 0 else ''}{pnl:.2f}%)", outcome, round(float(e["price"]), 6),
                         round(pnl, 2), round(usd, 2), text, json.dumps(extra)))
                    added += cur.rowcount
                keep = [{k: e[k] for k in ("bar_date", "from_x", "to_x", "price", "kind")} for e in events]
                conn.execute("UPDATE signals SET extra_json = json_set(COALESCE(NULLIF(extra_json, ''), '{}'), '$.evo_size_events', "
                             "json(?)) WHERE id = ?;", (json.dumps(keep), rec["id"]))
                conn.commit()
            for e in events:
                if not e.get("booked"):
                    logger.info(f"{aid} {direction} {rec.get('id')}: size {float(e['from_x']):.4f}x -> {float(e['to_x']):.4f}x booked "
                                f"at the close of {e['bar_date']} ({float(e['price']):.6g}).")
        except Exception as ex:
            logger.warning(f"Could not book the size changes of trade {rec.get('id')}: {ex}")
        return added

    def close_trade_manually(
        self,
        trade_id: str,
        exit_price: Optional[float] = None,
        live_prices: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """
        Closes one open trade on the user's say-so, before its target, stop or 21-bar horizon is reached. Booked exactly
        like a natural close (net of fees, slippage and funding for the days held) at `exit_price`, or at the current
        mark when none is given. A trade that already ended by TP/SL/horizon is settled normally and refused here.
        """
        rec = next((r for r in self.get_records(limit=None) if str(r.get("id")) == str(trade_id)), None)
        if rec is None:
            raise ValueError(f"Trade {trade_id} not found.")
        if not self._is_trade(rec):
            raise ValueError("Only LONG/SHORT trades can be closed.")
        if rec.get("outcome") in ("WIN", "LOSS") or str(rec.get("status") or "").upper().startswith("CLOSED"):
            raise ValueError("Trade is already closed.")

        evaluated = self._evaluate_live_signal(dict(rec), live_prices=live_prices or {})
        if evaluated.get("outcome") in ("WIN", "LOSS"):
            self.reconcile_and_persist_trades(live_prices=live_prices or {})
            raise ValueError("Trade already ended by its target, stop or horizon; it has been settled automatically.")

        direction = str(rec.get("direction")).upper()
        asset_id = str(rec.get("asset_id") or "").upper()
        entry = float(rec.get("entry_price") or 0)
        px = float(exit_price) if exit_price else float(evaluated.get("exit_price") or 0)
        if entry <= 0 or px <= 0:
            raise ValueError("No usable entry/exit price to close this trade.")

        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if str(rec.get("trade_module") or "").lower() == "evo" and evaluated.get("evo_size_events"):
            # a strategy trade that changed size: book its partial closes, then close the lots still held
            self._book_evo_resizes(rec, evaluated)
            st = self._evo_lots(rec, evaluated["evo_size_events"], self._position_notional(rec), entry, str(rec.get("date"))[:10], None)
            gross_usd, cost_usd, basis = self._evo_close_lots(st["lots"], direction, px, today, asset_id)
            gross, cost = 100 * gross_usd / basis, 100 * cost_usd / basis
            usd_now = gross_usd - cost_usd
        else:
            gross = (px - entry) / entry * 100 if direction == "LONG" else (entry - px) / entry * 100
            cost = trade_costs.round_trip_pct(direction, trade_costs.days_between(str(rec.get("date"))[:10], today), asset_id=asset_id)
            usd_now = None
        pnl = gross - cost
        outcome = "WIN" if pnl > 0 else "LOSS"
        closed = dict(rec)
        closed.update({
            "outcome": outcome, "exit_price": round(px, 4), "exit_date": today, "pnl_pct": round(pnl, 2),
            "gross_pnl_pct": round(gross, 2), "cost_pct": round(cost, 2),
            "dollar_pnl": round(usd_now if usd_now is not None else self._position_notional(rec) * (pnl / 100.0), 2),
            "status": f"CLOSED_{outcome} ({'+' if pnl >= 0 else ''}{pnl:.2f}%)", "manual_close": True, "exit_reason": "manual",
        })
        with self._get_connection() as conn:
            conn.execute(
                """
                UPDATE signals SET outcome = ?, exit_price = ?, exit_date = ?, pnl_pct = ?, dollar_pnl = ?, status = ?,
                    extra_json = json_set(COALESCE(NULLIF(extra_json, ''), '{}'), '$.gross_pnl_pct', ?, '$.cost_pct', ?,
                                          '$.manual_close', json('true'), '$.exit_reason', 'manual')
                WHERE id = ?;
                """,
                (outcome, closed["exit_price"], today, closed["pnl_pct"], closed["dollar_pnl"], closed["status"],
                 closed["gross_pnl_pct"], closed["cost_pct"], rec["id"]),
            )
            conn.commit()
        try:
            self._dispatch_closure_alerts([closed])
        except Exception as e:
            logger.warning(f"Manual-close alert dispatch skipped: {e}")
        return closed

    def adopt_into_evo(self, asset_id: str, from_bar: Optional[str] = None) -> List[str]:
        """
        The asset is now traded by its evolved strategy (user 2026-11-13: "it should replace knn in the stocks i choose"): an open trade
        the KNN opened on it is handed to the strategy. From the handover on it ends like a strategy trade, at the close of the first
        bar where the strategy is flat or on the other side (or at its stop); the KNN's target and 21-bar horizon no longer apply.
        `from_bar` = the last bar BEFORE the strategy's first reading of the asset: bars up to it were the KNN's, so the strategy's
        readings of them never close the trade (only bars after it count). The trade itself (entry, size, stop) is not changed.
        Returns the ids handed over.
        """
        clean = str(asset_id or "").strip().upper()
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        ids = []
        for r in self.open_positions(reconcile=False):
            if str(r.get("asset_id") or "").strip().upper() != clean or str(r.get("trade_module") or "").lower() == "evo":
                continue
            entry_bar = max(str(r.get("feature_date") or r.get("date") or "")[:10], str(from_bar or "")[:10])
            try:
                with self._get_connection() as conn:
                    conn.execute(
                        "UPDATE signals SET extra_json = json_set(COALESCE(NULLIF(extra_json, ''), '{}'), '$.trade_module', 'evo', "
                        "'$.evo_adopted_on', ?, '$.evo_strategy', json(?)) WHERE id = ?;",
                        (today, json.dumps({"bar_date": entry_bar, "adopted": True}), r["id"]))
                    conn.commit()
                ids.append(r["id"])
                logger.info(f"Open KNN {r.get('direction')} {clean} ({r['id']}) handed to the evolved strategy (entry bar {entry_bar}).")
            except Exception as e:
                logger.warning(f"Could not hand trade {r.get('id')} to the evolved strategy: {e}")
        return ids

    def strategy_closes(self, asset_id: str, since: str) -> List[Dict[str, Any]]:
        """Strategy trades of the asset closed on or after `since` (a date) for flat / flip, newest first (the card's close note)."""
        return [r for r in self.get_records(limit=None, where="UPPER(asset_id) = ? AND outcome IN ('WIN', 'LOSS') AND exit_date >= ?",
                                            params=(str(asset_id or "").strip().upper(), str(since or "")[:10]))
                if r.get("trade_module") == "evo" and r.get("exit_reason") in ("strategy_flat", "strategy_flip")]

    def update_open_evo_trade(self, trade_id: str, sig: Dict[str, Any]) -> None:
        """
        Notes today's strategy position on an open evolved-strategy trade (extra field `evo_latest`), for display only. The trade's
        own size, stop and entry snapshot stay as they were when it opened: its P&L is booked at the size it was opened at, and a
        stop recomputed from today's close must not be tested against the bars before today.
        """
        if not trade_id or not isinstance(sig, dict):
            return
        evo = sig.get("evo_strategy") if isinstance(sig.get("evo_strategy"), dict) else {}
        ps = sig.get("position_size") if isinstance(sig.get("position_size"), dict) else {}
        latest = {"bar_date": evo.get("bar_date"), "position": evo.get("position"), "notional_pct": ps.get("notional_pct"),
                  "margin_pct": ps.get("margin_pct"), "leverage": ps.get("leverage"), "stop_price": _safe_float(sig.get("stop_loss"))}
        try:
            with self._get_connection() as conn:
                conn.execute(
                    "UPDATE signals SET extra_json = json_set(COALESCE(NULLIF(extra_json, ''), '{}'), '$.evo_latest', json(?)) "
                    "WHERE id = ?;", (json.dumps(latest), trade_id))
                conn.commit()
        except Exception as e:
            logger.warning(f"Failed to note today's strategy position on trade {trade_id}: {e}")

    def reconcile_and_persist_trades(self, live_prices: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """
        Scans all journal entries in SQLite.
        For active signals, evaluates historical bars and live prices.
        If a trade reached its 21-day horizon or hit TP/SL, updates its
        outcome (WIN/LOSS), exit_price, exit_date, pnl_pct, dollar_pnl, and status,
        and saves updates back to SQLite.
        """
        if live_prices is None:
            try:
                from core.data_engine import DataEngine
                live_prices = DataEngine.recent_live_prices()
                if not live_prices:
                    DataEngine().get_live_ticker_board(force_refresh=True)
                    live_prices = DataEngine.recent_live_prices()
            except Exception:
                live_prices = {}

        # Only rows that can still settle (the skip rule below, in SQL): NO TRADE cards and settled trades are ~95% of the table and
        # each carries the card's whole signal (~40 KB of JSON), so parsing them all made every reconcile take ~1 s.
        records = self.get_records(limit=None, where=(
            "COALESCE(UPPER(direction), '') <> 'ABSTAIN' AND NOT (outcome IN ('WIN', 'LOSS', 'ABSTAIN') AND pnl_pct IS NOT NULL "
            "AND (status LIKE 'WIN%' OR status LIKE 'LOSS%' OR status LIKE 'ABSTAIN%' OR status LIKE 'CLOSED%'))"))
        # (no early return when nothing is open: an earlier closure whose alert failed is still re-sent below)

        reconciled = 0
        still_active = 0
        updates_to_persist = []
        closed_trades = []

        for r in records:
            # Skip if already closed and settled
            if r.get("outcome") in ("WIN", "LOSS", "ABSTAIN") and r.get("pnl_pct") is not None and str(r.get("status", "")).startswith(("WIN", "LOSS", "ABSTAIN", "CLOSED")):
                continue

            evaluated = self._evaluate_live_signal(dict(r), live_prices=live_prices)
            if str(r.get("trade_module") or "").lower() == "evo":
                self._book_evo_resizes(r, evaluated)        # a REDUCE is its own closed row; every size change is kept on the trade
            if evaluated.get("outcome") in ("WIN", "LOSS") and evaluated.get("status") != "ACTIVE_TRADE":
                status_str = f"CLOSED_{evaluated['outcome']} ({'+' if evaluated.get('pnl_pct', 0) >= 0 else ''}{evaluated.get('pnl_pct', 0):.2f}%)"
                updates_to_persist.append((
                    evaluated["outcome"],
                    evaluated.get("exit_price"),
                    evaluated.get("exit_date"),
                    evaluated.get("pnl_pct"),
                    evaluated.get("dollar_pnl"),
                    status_str,
                    evaluated.get("gross_pnl_pct"),
                    evaluated.get("cost_pct"),
                    evaluated.get("exit_reason"),
                    r["id"]
                ))
                reconciled += 1
                closed_trades.append(evaluated)
            elif evaluated.get("outcome") == "ACTIVE":
                still_active += 1

        if updates_to_persist:
            try:
                with self._get_connection() as conn:
                    conn.executemany(
                        """
                        UPDATE signals SET
                            outcome = ?,
                            exit_price = ?,
                            exit_date = ?,
                            pnl_pct = ?,
                            dollar_pnl = ?,
                            status = ?,
                            extra_json = json_set(COALESCE(NULLIF(extra_json, ''), '{}'), '$.gross_pnl_pct', ?, '$.cost_pct', ?,
                                                  '$.exit_reason', ?)
                        WHERE id = ?;
                        """,
                        updates_to_persist
                    )
                    conn.commit()
                logger.info(f"Reconciled and persisted {reconciled} completed trade(s) to {self.db_path.name}.")
            except Exception as e:
                logger.error(f"Failed to persist reconciled trades: {e}")

        # Alert for the trades closed just now PLUS any earlier closure whose alert never went out.
        # Runs on every reconcile path, so a closure is announced no matter who detected it first.
        try:
            newly_closed_ids = {t.get("id") for t in closed_trades}
            to_alert = list(closed_trades) + [
                p for p in self._pending_alert_records() if p.get("id") not in newly_closed_ids
            ]
            self._dispatch_closure_alerts(to_alert)
        except Exception as e:
            logger.warning(f"Closure alert dispatch skipped: {e}")

        return {"reconciled_count": reconciled, "active_count": still_active, "closed_trades": closed_trades}

    @staticmethod
    def _is_trade(rec: Dict[str, Any]) -> bool:
        return str(rec.get("direction") or "").strip().upper() in ("LONG", "SHORT")

    @classmethod
    def _is_realized(cls, rec: Dict[str, Any]) -> bool:
        """A trade that has actually closed (WIN/LOSS). Floating mark-to-market results are NOT realized."""
        return cls._is_trade(rec) and str(rec.get("outcome") or "").strip().upper() in ("WIN", "LOSS")

    @classmethod
    def _is_active(cls, rec: Dict[str, Any]) -> bool:
        if not cls._is_trade(rec) or cls._is_realized(rec):
            return False
        status = str(rec.get("status") or "").upper()
        return str(rec.get("outcome") or "").strip().upper() == "ACTIVE" or (
            "ACTIVE" in status and "WIN" not in status and "LOSS" not in status
        )

    @staticmethod
    def _abstain_reason(rec: Dict[str, Any]) -> str:
        """A readable, groupable reason for a no-trade reading (the status column only says NO_TRADE / ABSTAIN)."""
        text = " ".join(
            str(x) for x in (
                rec.get("governance_note"),
                (re.search(r"Advice Reason:\s*(.*)", rec.get("card_text") or "") or [None, None])[1],
                rec.get("status_badge"),
                rec.get("status"),
                (re.search(r"ACTIONABLE ADVICE:\s*(.*)", rec.get("card_text") or "") or [None, None])[1],
            ) if x
        )
        low = text.lower()
        if "asset policy" in low:
            return "Asset policy veto (direction switched off for this asset)"
        if "contrarian" in low or "short blocked" in low or "protected by timesfm" in low:
            return "Contrarian filter (TimesFM disagrees with the KNN call)"
        if "risk management" in low or "risk:reward" in low or ("reward" in low and "minimum" in low):
            return "Risk gate: reward/risk below the minimum"
        if "liquidation" in low:
            return "Risk gate: stop-loss beyond the liquidation price"
        if "shorts off" in low:
            return "Shorts switched off in settings"
        if "regime off" in low:
            return "Regime switched off for this asset (no edge in this volatility regime)"
        if "low coherence" in low:
            return "Analogs split (coherence below the regime's minimum)"
        if "timescale gate" in low:
            return "Timescale gate: too few of the 7 KNNs agree"
        if "low model consensus" in low or "confidence below" in low or "threshold" in low:
            return "Model confidence below the abstention threshold"
        return "Model chose not to trade (no reason recorded)"

    @classmethod
    def _summarize(cls, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Win/loss/P&L statistics over the given trade rows (whatever their outcome column says)."""
        n = len(rows)
        pnl_pcts = [float(r.get("pnl_pct") or 0.0) for r in rows]
        wins = sum(1 for r in rows if str(r.get("outcome") or "").upper() == "WIN" or
                   (str(r.get("outcome") or "").upper() == "ACTIVE" and (r.get("pnl_pct") or 0) > 0))
        return {
            "total_trades": n,
            "wins": wins,
            "losses": n - wins,
            "win_rate": round(wins / n * 100.0, 1) if n else 0.0,
            "total_dollar_pnl": round(sum(float(r.get("dollar_pnl") or 0.0) for r in rows), 2),
            "avg_pnl_pct": round(sum(pnl_pcts) / n, 2) if n else 0.0,
            "best_pnl_pct": round(max(pnl_pcts), 2) if pnl_pcts else 0.0,
            "worst_pnl_pct": round(min(pnl_pcts), 2) if pnl_pcts else 0.0,
            "long_trades": sum(1 for r in rows if str(r.get("direction")).upper() == "LONG"),
            "short_trades": sum(1 for r in rows if str(r.get("direction")).upper() == "SHORT"),
        }

    def get_enriched_records(
        self,
        limit: Optional[int] = 100,
        asset_id: Optional[str] = None,
        filter_type: Optional[str] = "all",
        direction: Optional[str] = None,
        live_prices: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """
        Journal records with realized / floating results evaluated against the price history.

        Only REAL forward trades are returned; there are no simulated or replayed trades anywhere in the system.
        """
        if live_prices is None:
            # The live quotes this process fetched (shared by every DataEngine). Before 2026-11-23 this read a NEW engine's empty
            # cache, so the journal's mark was the price file's last close (Friday's close for stocks all Monday).
            try:
                from core.data_engine import DataEngine
                live_prices = DataEngine.recent_live_prices()
            except Exception:
                live_prices = {}

        # Automatically reconcile any completed trades before returning
        try:
            self.reconcile_and_persist_trades(live_prices=live_prices)
        except Exception as e:
            logger.warning(f"Trade reconciliation skipped: {e}")

        all_records: List[Dict[str, Any]] = []
        seen_ids = set()

        # 1. Live audit records from SQLite (newest first). Every real trade is kept: each has its own id and is a
        #    separate position. Only repeated NO-TRADE readings for the same asset and day collapse into one (the
        #    newest); the old rule keyed on (asset, date) alone, so a later ABSTAIN reading silently hid an open
        #    trade opened earlier that day, and the position vanished from the journal and from mark-to-market.
        seen_abstain_keys = set()
        for r in self.get_records(limit=None):
            eval_r = self._evaluate_live_signal(dict(r), live_prices=live_prices)
            eval_r["is_historical"] = False
            eval_r["era"] = eval_r.get("era") or "LIVE FORWARD"
            self._normalise_dollars(eval_r)

            rec_id = eval_r.get("id")
            if not rec_id or rec_id in seen_ids:
                continue
            if not self._is_trade(eval_r):
                a_key = (eval_r.get("asset_id"), str(eval_r.get("date") or eval_r.get("logged_at"))[:10])
                if a_key in seen_abstain_keys:
                    continue
                seen_abstain_keys.add(a_key)
            seen_ids.add(rec_id)
            all_records.append(eval_r)

        # 2. Apply Filtering: asset / direction scope first (the counts of realized and open trades in the banner
        #    describe that scope), then the view (closed / active / abstain / all).
        scoped: List[Dict[str, Any]] = []
        for r in all_records:
            r_asset = (r.get("asset_id") or "").strip().upper()
            if asset_id and r_asset != asset_id.strip().upper():
                continue
            r_dir = (r.get("direction") or "").strip().upper()
            if direction and r_dir != direction.strip().upper():
                continue
            scoped.append(r)

        filtered: List[Dict[str, Any]] = []
        for r in scoped:
            r_dir = (r.get("direction") or "").strip().upper()
            if filter_type == "closed":
                if not self._is_realized(r):
                    continue
            elif filter_type == "active":
                if not self._is_active(r):
                    continue
            elif filter_type == "abstain":
                if r_dir != "ABSTAIN":
                    continue

            filtered.append(r)

        # 4. Sort by Date descending (newest first)
        def parse_date_key(rec):
            d = rec.get("date") or rec.get("logged_at") or "1970-01-01"
            return str(d)[:10]

        filtered.sort(key=parse_date_key, reverse=True)

        # 5. Summary. Realized statistics count ONLY closed trades; a floating mark-to-market gain is not a win.
        #    In the "active" view the same fields describe the open trades (basis says which).
        realized = [r for r in filtered if self._is_realized(r)]
        active = [r for r in filtered if self._is_active(r)]
        abstained = [r for r in filtered if str(r.get("direction") or "").upper() == "ABSTAIN"]
        basis = "active_mtm" if filter_type == "active" else "realized"
        summary = self._summarize(active if filter_type == "active" else realized)
        summary["basis"] = basis
        summary["active_count"] = len(active)
        summary["floating_dollar_pnl"] = round(sum(float(r.get("dollar_pnl") or 0.0) for r in active), 2)
        summary["realized_count"] = len(realized)
        summary["realized_count_all"] = sum(1 for r in scoped if self._is_realized(r))
        summary["active_count_all"] = sum(1 for r in scoped if self._is_active(r))
        summary["abstained_count"] = len(abstained)
        summary["logged_readings"] = len(all_records)
        reasons: Dict[str, int] = {}
        for r in abstained:
            why = self._abstain_reason(r)
            reasons[why] = reasons.get(why, 0) + 1
        summary["abstain_reasons"] = sorted(
            ({"reason": k, "count": v} for k, v in reasons.items()), key=lambda x: -x["count"]
        )[:3]

        # Apply limit to records
        paginated = filtered[:limit] if limit is not None else filtered

        return {
            "records": paginated,
            "count": len(filtered),
            "total_available": len(all_records),
            "summary": summary,
        }
