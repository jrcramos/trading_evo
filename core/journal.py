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
from typing import Any, Dict, List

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

