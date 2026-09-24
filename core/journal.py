"""
Trade Journal & Historical Signal Audit Log
Persists every generated trade signal in JSON and CSV/text format
for ongoing performance verification, compliance, and member tracking.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

JOURNAL_DIR = Path(__file__).resolve().parent.parent / "journal"
JOURNAL_DIR.mkdir(parents=True, exist_ok=True)
JOURNAL_FILE = JOURNAL_DIR / "trade_journal.json"
JOURNAL_TXT = JOURNAL_DIR / "trade_journal.txt"


class TradeJournal:
    """Manages appending and retrieving historical trade cards."""

    def __init__(self, journal_path: Optional[Path] = None):
        self.journal_path = journal_path or JOURNAL_FILE
        self.txt_path = JOURNAL_TXT

    def log_signal(self, signal_data: Dict[str, Any]) -> None:
        """Appends signal record to trade journal."""
        records = self.get_records(limit=None)

        entry = {
            "id": f"{signal_data.get('asset_id')}_{signal_data.get('date')}_{int(datetime.now().timestamp())}",
            "logged_at": datetime.now(timezone.utc).isoformat(),
            "asset_id": signal_data.get("asset_id"),
            "asset_name": signal_data.get("asset_name"),
            "date": signal_data.get("date"),
            "exit_date": signal_data.get("exit_date"),
            "direction": signal_data.get("direction"),
            "confidence": signal_data.get("confidence"),
            "regime": signal_data.get("regime"),
            "regime_name": signal_data.get("regime_name"),
            "entry_price": signal_data.get("entry_price"),
            "take_profit": signal_data.get("take_profit"),
            "stop_loss": signal_data.get("stop_loss"),
            "risk_reward": signal_data.get("risk_reward"),
            "status": signal_data.get("status"),
            "card_text": signal_data.get("card_text"),
        }

        records.insert(0, entry)  # Prepend latest

        # Save to JSON
        try:
            with open(self.journal_path, "w", encoding="utf-8") as f:
                json.dump(records, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to write journal JSON: {e}")

        # Append to human-readable TXT
        try:
            with open(self.txt_path, "a", encoding="utf-8") as f:
                f.write(f"\n\n[LOGGED {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]\n")
                f.write(signal_data.get("card_text", "") + "\n")
        except Exception as e:
            logger.error(f"Failed to append journal TXT: {e}")

    def get_records(self, limit: Optional[int] = 100) -> List[Dict[str, Any]]:
        """Retrieves historical journal records."""
        if not self.journal_path.exists():
            return []
        try:
            with open(self.journal_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, list):
                return []
            return data[:limit] if limit is not None else data
        except Exception as e:
            logger.error(f"Failed to load journal records: {e}")
            return []

    def _evaluate_live_signal(self, signal: Dict[str, Any], live_prices: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """
        Evaluates an active or logged signal against actual historical price bars
        and real-time live prices if exit date has passed or price touched TP/SL.
        """
        import pandas as pd
        DATA_DIR = Path(__file__).resolve().parent.parent / "matlab_engine" / "data"

        direction = signal.get("direction", "ABSTAIN")
        if direction == "ABSTAIN":
            signal["outcome"] = "ABSTAIN"
            signal["pnl_pct"] = 0.0
            signal["dollar_pnl"] = 0.0
            return signal

        # If already closed with realized pnl, return as is
        if signal.get("pnl_pct") is not None and signal.get("outcome") in ("WIN", "LOSS"):
            return signal

        asset_id = (signal.get("asset_id") or "").strip().upper()
        entry_price = float(signal.get("entry_price") or 0)
        tp_price = float(signal.get("take_profit") or 0)
        sl_price = float(signal.get("stop_loss") or 0)
        signal_date = str(signal.get("date") or "")[:10]

        if not asset_id or entry_price <= 0 or not signal_date:
            return signal

        # Look for price history
        csv_file = DATA_DIR / f"{asset_id}_1d.csv"
        if not csv_file.exists() and asset_id == "BTC":
            csv_file = DATA_DIR / "BTCUSDT_1d.csv"
        if not csv_file.exists():
            return signal

        try:
            df = pd.read_csv(csv_file)
            date_col = "Date" if "Date" in df.columns else ("OpenTime" if "OpenTime" in df.columns else None)
            if not date_col or "Close" not in df.columns:
                return signal

            df["_DateStr"] = df[date_col].astype(str).str[:10]
            match_idx = df.index[df["_DateStr"] == signal_date].tolist()
            if not match_idx:
                match_idx = df.index[df["_DateStr"] >= signal_date].tolist()
            if not match_idx:
                return signal

            start_idx = match_idx[0]
            sub_df = df.iloc[start_idx:start_idx + 22]
            if len(sub_df) <= 1:
                signal["outcome"] = "ACTIVE"
                signal["status"] = "ACTIVE_TRADE"
                return signal

            outcome = None
            exit_price = None
            exit_date = None

            for _, row in sub_df.iloc[1:].iterrows():
                curr_h = float(row.get("High", row["Close"]))
                curr_l = float(row.get("Low", row["Close"]))
                row_date = str(row["_DateStr"])

                if direction == "LONG":
                    if tp_price > 0 and curr_h >= tp_price:
                        outcome = "WIN"
                        exit_price = tp_price
                        exit_date = row_date
                        break
                    elif sl_price > 0 and curr_l <= sl_price:
                        outcome = "LOSS"
                        exit_price = sl_price
                        exit_date = row_date
                        break
                elif direction == "SHORT":
                    if tp_price > 0 and curr_l <= tp_price:
                        outcome = "WIN"
                        exit_price = tp_price
                        exit_date = row_date
                        break
                    elif sl_price > 0 and curr_h >= sl_price:
                        outcome = "LOSS"
                        exit_price = sl_price
                        exit_date = row_date
                        break

            if outcome is None:
                if len(sub_df) >= 22:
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

                    if direction == "LONG":
                        unrealized_pct = ((curr_c - entry_price) / entry_price) * 100
                    else:
                        unrealized_pct = ((entry_price - curr_c) / entry_price) * 100
                    signal["outcome"] = "ACTIVE"
                    signal["exit_price"] = round(curr_c, 4)
                    signal["pnl_pct"] = round(unrealized_pct, 2)
                    signal["dollar_pnl"] = round(10000.0 * (unrealized_pct / 100.0), 2)
                    signal["status"] = f"ACTIVE ({'+' if unrealized_pct >= 0 else ''}{unrealized_pct:.2f}%)"
                    return signal

            # Realized exit
            if direction == "LONG":
                pnl_pct = ((exit_price - entry_price) / entry_price) * 100
            else:
                pnl_pct = ((entry_price - exit_price) / entry_price) * 100

            dollar_pnl = round(10000.0 * (pnl_pct / 100.0), 2)
            signal["outcome"] = outcome
            signal["exit_price"] = round(exit_price, 4)
            signal["exit_date"] = exit_date
            signal["pnl_pct"] = round(pnl_pct, 2)
            signal["dollar_pnl"] = dollar_pnl
            signal["status"] = f"{outcome} ({'+' if pnl_pct >= 0 else ''}{pnl_pct:.2f}%)"
        except Exception as e:
            logger.warning(f"Error evaluating live signal: {e}")

        return signal

    def reconcile_and_persist_trades(self, live_prices: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """
        Scans all journal entries in trade_journal.json.
        For active signals, evaluates historical bars and live prices.
        If a trade reached its 21-day horizon or hit TP/SL, updates its
        outcome (WIN/LOSS), exit_price, exit_date, pnl_pct, dollar_pnl, and status,
        and saves trade_journal.json back to disk.
        """
        records = self.get_records(limit=None)
        if not records:
            return {"reconciled_count": 0, "active_count": 0}

        reconciled = 0
        still_active = 0
        modified = False

        for r in records:
            # Skip if already closed and settled
            if r.get("outcome") in ("WIN", "LOSS", "ABSTAIN") and r.get("pnl_pct") is not None and str(r.get("status", "")).startswith(("WIN", "LOSS", "ABSTAIN", "CLOSED")):
                continue

            evaluated = self._evaluate_live_signal(dict(r), live_prices=live_prices)
            if evaluated.get("outcome") in ("WIN", "LOSS") and evaluated.get("status") != "ACTIVE_TRADE":
                r.update({
                    "outcome": evaluated["outcome"],
                    "exit_price": evaluated.get("exit_price"),
                    "exit_date": evaluated.get("exit_date"),
                    "pnl_pct": evaluated.get("pnl_pct"),
                    "dollar_pnl": evaluated.get("dollar_pnl"),
                    "status": f"CLOSED_{evaluated['outcome']} ({'+' if evaluated.get('pnl_pct', 0) >= 0 else ''}{evaluated.get('pnl_pct', 0):.2f}%)",
                })
                reconciled += 1
                modified = True
            elif evaluated.get("outcome") == "ACTIVE":
                still_active += 1

        if modified:
            try:
                with open(self.journal_path, "w", encoding="utf-8") as f:
                    json.dump(records, f, indent=2)
                logger.info(f"Reconciled and persisted {reconciled} completed trade(s) to {self.journal_path.name}.")
            except Exception as e:
                logger.error(f"Failed to persist reconciled trades: {e}")

        return {"reconciled_count": reconciled, "active_count": still_active}

    def get_enriched_records(
        self,
        limit: Optional[int] = 100,
        asset_id: Optional[str] = None,
        filter_type: Optional[str] = "all",
        direction: Optional[str] = None,
        live_prices: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """
        Retrieves all journal records enriched with authentic historical closed trade cards
        (showing exit price, realized return %, dollar PnL, and WIN/LOSS outcome).
        """
        if live_prices is None:
            try:
                from core.data_engine import DataEngine
                de = DataEngine()
                live_prices = de._live_price_cache or {}
            except Exception:
                live_prices = {}

        # Automatically reconcile any completed trades before returning
        try:
            self.reconcile_and_persist_trades(live_prices=live_prices)
        except Exception as e:
            logger.warning(f"Trade reconciliation skipped: {e}")

        DATA_DIR = Path(__file__).resolve().parent.parent / "matlab_engine" / "data"
        all_records: List[Dict[str, Any]] = []
        seen_ids = set()

        # 1. Load live audit records from trade_journal.json
        live_records = self.get_records(limit=None)
        for r in live_records:
            eval_r = dict(r)
            eval_r = self._evaluate_live_signal(eval_r, live_prices=live_prices)
            eval_r["is_historical"] = False
            eval_r["era"] = eval_r.get("era") or "LIVE FORWARD"
            rec_id = eval_r.get("id")
            if rec_id and rec_id not in seen_ids:
                seen_ids.add(rec_id)
                all_records.append(eval_r)

        # 2. Load historical closed trade cards from matlab_engine/data/*_trade_cards.json
        try:
            from core.historical_trades import generate_asset_historical_cards
            from core.data_engine import load_assets_registry
            assets = load_assets_registry()
            target_assets = [a["id"].strip().upper() for a in assets]
        except Exception:
            target_assets = ["BTC", "ETH", "NVDA", "MSTR", "SP500", "GOLD", "JPY_USD", "GOOGL", "BRK_B"]

        if asset_id:
            target_assets = [asset_id.strip().upper()]

        for aid in target_assets:
            cards_file = DATA_DIR / f"{aid}_trade_cards.json"
            if not cards_file.exists():
                try:
                    from core.historical_trades import generate_asset_historical_cards
                    generate_asset_historical_cards(aid)
                except Exception as e:
                    logger.warning(f"Failed to generate historical cards for {aid}: {e}")
                    continue

            if cards_file.exists():
                try:
                    with open(cards_file, "r", encoding="utf-8") as f:
                        cards = json.load(f)
                    if isinstance(cards, list):
                        for c in cards:
                            cid = c.get("id")
                            if cid and cid not in seen_ids:
                                seen_ids.add(cid)
                                c["is_historical"] = True
                                all_records.append(c)
                except Exception as e:
                    logger.warning(f"Error loading trade cards for {aid}: {e}")

        # 3. Apply Filtering
        filtered: List[Dict[str, Any]] = []
        for r in all_records:
            r_asset = (r.get("asset_id") or "").strip().upper()
            if asset_id and r_asset != asset_id.strip().upper():
                continue

            r_dir = (r.get("direction") or "").strip().upper()
            if direction and r_dir != direction.strip().upper():
                continue

            r_outcome = (r.get("outcome") or "").strip().upper()
            r_status = (r.get("status") or "").strip().upper()

            if filter_type == "closed":
                if r_dir not in ("LONG", "SHORT"):
                    continue
                if r_outcome not in ("WIN", "LOSS") and "WIN" not in r_status and "LOSS" not in r_status:
                    continue
            elif filter_type == "active":
                if "ACTIVE" not in r_status and r_outcome != "ACTIVE":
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

        # 5. Calculate Summary Statistics across closed trades in this selection
        closed_trades = [r for r in filtered if r.get("outcome") in ("WIN", "LOSS") or (r.get("pnl_pct") is not None and r.get("direction") in ("LONG", "SHORT"))]
        total_closed = len(closed_trades)
        wins = sum(1 for r in closed_trades if r.get("outcome") == "WIN" or (r.get("pnl_pct") or 0) >= 0)
        losses = total_closed - wins
        win_rate = round((wins / total_closed * 100.0), 1) if total_closed > 0 else 0.0

        total_dollar_pnl = sum(float(r.get("dollar_pnl") or 0) for r in closed_trades)
        pnl_pcts = [float(r.get("pnl_pct") or 0) for r in closed_trades]
        avg_pnl_pct = round(sum(pnl_pcts) / total_closed, 2) if total_closed > 0 else 0.0
        best_pnl = max(pnl_pcts) if pnl_pcts else 0.0
        worst_pnl = min(pnl_pcts) if pnl_pcts else 0.0

        longs = sum(1 for r in closed_trades if r.get("direction") == "LONG")
        shorts = sum(1 for r in closed_trades if r.get("direction") == "SHORT")

        summary = {
            "total_trades": total_closed,
            "wins": wins,
            "losses": losses,
            "win_rate": win_rate,
            "total_dollar_pnl": round(total_dollar_pnl, 2),
            "avg_pnl_pct": avg_pnl_pct,
            "best_pnl_pct": round(best_pnl, 2),
            "worst_pnl_pct": round(worst_pnl, 2),
            "long_trades": longs,
            "short_trades": shorts,
        }

        # Apply limit to records
        paginated = filtered[:limit] if limit is not None else filtered

        return {
            "records": paginated,
            "count": len(filtered),
            "total_available": len(all_records),
            "summary": summary,
        }

