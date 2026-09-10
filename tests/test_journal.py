"""
Unit and integration tests for TradeJournal.
Tests log creation, retrieval, file persistence, formatting, and recovery.
"""

from pathlib import Path
import sys
import tempfile
import json
import pytest

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from core.journal import TradeJournal


def test_journal_logging_and_retrieval():
    with tempfile.TemporaryDirectory() as tmpdir:
        json_path = Path(tmpdir) / "test_journal.json"
        journal = TradeJournal(journal_path=json_path)
        journal.txt_path = Path(tmpdir) / "test_journal.txt"

        assert journal.get_records() == []

        test_signal = {
            "asset_id": "BTC",
            "asset_name": "Bitcoin",
            "date": "2026-09-10",
            "exit_date": "2026-10-01",
            "direction": "LONG",
            "confidence": 88.9,
            "regime": 3,
            "regime_name": "HIGH VOLATILITY",
            "entry_price": 77054.07,
            "take_profit": 79569.06,
            "stop_loss": 72183.66,
            "risk_reward": 0.52,
            "status": "ACTIVE_TRADE_FOUND",
            "card_text": "SAMPLE TRADE CARD CONTENT FOR BTC"
        }

        journal.log_signal(test_signal)

        records = journal.get_records(limit=10)
        assert len(records) == 1
        r = records[0]
        assert r["asset_id"] == "BTC"
        assert r["direction"] == "LONG"
        assert r["confidence"] == 88.9
        assert r["entry_price"] == 77054.07
        assert json_path.exists()
        assert journal.txt_path.exists()
        assert "SAMPLE TRADE CARD" in journal.txt_path.read_text(encoding="utf-8")


def test_journal_multi_records_no_truncation():
    with tempfile.TemporaryDirectory() as tmpdir:
        json_path = Path(tmpdir) / "test_journal.json"
        journal = TradeJournal(journal_path=json_path)
        journal.txt_path = Path(tmpdir) / "test_journal.txt"

        for i in range(120):
            journal.log_signal({
                "asset_id": "BTC",
                "date": f"2026-01-{(i%28)+1:02d}",
                "direction": "LONG" if i % 2 == 0 else "SHORT",
                "confidence": 75.0 + (i % 20),
                "entry_price": 70000.0 + i * 10
            })

        all_records = journal.get_records(limit=None)
        assert len(all_records) == 120, "Should preserve all 120 records without truncation"

        limited = journal.get_records(limit=25)
        assert len(limited) == 25


def test_journal_corrupt_file_recovery():
    with tempfile.TemporaryDirectory() as tmpdir:
        json_path = Path(tmpdir) / "corrupt_journal.json"
        json_path.write_text("INVALID JSON DATA {{{", encoding="utf-8")

        journal = TradeJournal(journal_path=json_path)
        records = journal.get_records()
        assert records == [], "Should handle corrupt file gracefully without crash"
