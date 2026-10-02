"""
Unit and integration tests for TradeJournal.
Tests log creation, retrieval, SQLite persistence, formatting, legacy migration, and recovery.
"""

from pathlib import Path
import sys
import tempfile
import json
import pytest
from datetime import datetime, timezone

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from core.journal import TradeJournal


def test_journal_logging_and_retrieval():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_journal.db"
        journal = TradeJournal(db_path=db_path, txt_path=Path(tmpdir) / "test_journal.txt")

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
        assert db_path.exists()
        assert journal.txt_path.exists()
        assert "SAMPLE TRADE CARD" in journal.txt_path.read_text(encoding="utf-8")


def test_journal_multi_records_no_truncation():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_journal.db"
        journal = TradeJournal(db_path=db_path, txt_path=Path(tmpdir) / "test_journal.txt")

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
        # 1. Corrupt legacy JSON recovery
        json_path = Path(tmpdir) / "corrupt_journal.json"
        json_path.write_text("INVALID JSON DATA {{{", encoding="utf-8")

        journal = TradeJournal(journal_path=json_path, txt_path=Path(tmpdir) / "corrupt_journal.txt")
        records = journal.get_records()
        assert records == [], "Should handle corrupt legacy JSON gracefully without crash"

        # 2. Corrupt SQLite DB recovery
        db_path = Path(tmpdir) / "corrupt_journal.db"
        db_path.write_text("NOT A REAL SQLITE DATABASE HEADER", encoding="utf-8")

        journal2 = TradeJournal(db_path=db_path, txt_path=Path(tmpdir) / "corrupt_journal2.txt")
        records2 = journal2.get_records()
        assert records2 == [], "Should handle corrupt DB file gracefully without crash"


def test_journal_legacy_json_migration():
    with tempfile.TemporaryDirectory() as tmpdir:
        json_path = Path(tmpdir) / "legacy_journal.json"
        legacy_data = [
            {
                "id": "ETH_2026-09-20_100",
                "asset_id": "ETH",
                "date": "2026-09-20",
                "direction": "LONG",
                "confidence": 92.5,
                "entry_price": 2600.0,
                "status": "WIN",
                "outcome": "WIN",
                "pnl_pct": 5.2,
                "dollar_pnl": 520.0,
            },
            {
                "id": "BTC_2026-09-19_200",
                "asset_id": "BTC",
                "date": "2026-09-19",
                "direction": "SHORT",
                "confidence": 84.1,
                "entry_price": 82000.0,
                "status": "ACTIVE_TRADE",
                "outcome": "ACTIVE",
            }
        ]
        json_path.write_text(json.dumps(legacy_data), encoding="utf-8")

        db_path = Path(tmpdir) / "migrated.db"
        journal = TradeJournal(db_path=db_path, legacy_json_path=json_path, txt_path=Path(tmpdir) / "migrated.txt")

        records = journal.get_records(limit=None)
        assert len(records) == 2
        # Records should be retrieved with newest first
        asset_ids = [r["asset_id"] for r in records]
        assert "ETH" in asset_ids
        assert "BTC" in asset_ids
        eth_rec = next(r for r in records if r["asset_id"] == "ETH")
        assert eth_rec["pnl_pct"] == 5.2
        assert eth_rec["outcome"] == "WIN"


def test_journal_reconciliation():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_reconcile.db"
        # Always pass txt_path: log_signal appends to it, and the default is the REAL journal/trade_journal.txt.
        journal = TradeJournal(db_path=db_path, txt_path=Path(tmpdir) / "test_reconcile.txt")

        # Log an ABSTAIN signal (should not need evaluation)
        journal.log_signal({
            "id": "ABSTAIN_1",
            "asset_id": "GOLD",
            "date": "2026-09-20",
            "direction": "ABSTAIN",
            "confidence": 50.0,
            "entry_price": 2500.0,
            "status": "NO_TRADE",
        })

        res = journal.reconcile_and_persist_trades()
        assert "reconciled_count" in res
        assert "active_count" in res


def test_journal_concurrent_writes():
    import threading

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "test_concurrent.db"
        journal = TradeJournal(db_path=db_path, txt_path=Path(tmpdir) / "test_concurrent.txt")

        errors = []

        def worker(w_id):
            try:
                for j in range(20):
                    journal.log_signal({
                        "asset_id": "BTC",
                        "date": f"2026-01-{(j%28)+1:02d}",
                        "direction": "LONG",
                        "confidence": 80.0,
                        "entry_price": 70000.0 + w_id * 100 + j,
                    })
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0, f"Concurrent writes had errors: {errors}"
        records = journal.get_records(limit=None)
        assert len(records) == 100, f"Expected 100 records from 5 workers x 20 writes, got {len(records)}"


def test_journal_evaluate_tp_sl_and_expiry_logic(tmp_path):
    journal = TradeJournal(db_path=tmp_path / "eval.db", txt_path=tmp_path / "eval.txt")

    # 1. Short trade with SL above entry and TP below entry (should stay ACTIVE if price between TP and SL)
    active_short = {
        "asset_id": "BTC",
        "date": "2026-09-22",
        "exit_date": "2026-10-13",
        "direction": "SHORT",
        "entry_price": 85728.81,
        "take_profit": 78338.64,
        "stop_loss": 95506.27,
        "status": "ACTIVE_TRADE"
    }
    eval_short = journal._evaluate_live_signal(dict(active_short), live_prices={"BTC": 83500.0})
    assert eval_short["outcome"] == "ACTIVE"
    assert "ACTIVE" in eval_short["status"]
    assert eval_short["pnl_pct"] > 0  # In profit since BTC fell below entry

    # 2. Trade that expired because exit_date has passed (e.g. historical date)
    expired_trade = {
        "asset_id": "BTC",
        "date": "2026-01-01",
        "exit_date": "2026-01-22",
        "direction": "LONG",
        "entry_price": 70000.0,
        "take_profit": 999999.0,  # Unreachable TP
        "stop_loss": 1.0,         # Unreachable SL
        "status": "ACTIVE_TRADE"
    }
    eval_expired = journal._evaluate_live_signal(dict(expired_trade))
    assert eval_expired["outcome"] in ("WIN", "LOSS")
    assert eval_expired["exit_date"] == "2026-01-22"

    # 3. Active trade hitting live Take-Profit price
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    tp_live_trade = {
        "asset_id": "BTC",
        "date": today_str,
        "exit_date": "2099-01-01",
        "direction": "LONG",
        "entry_price": 60000.0,
        "take_profit": 66000.0,
        "stop_loss": 57000.0,
        "status": "ACTIVE_TRADE",
    }
    eval_tp = journal._evaluate_live_signal(dict(tp_live_trade), live_prices={"BTC": 66500.0})
    assert eval_tp["outcome"] == "WIN"
    assert eval_tp["exit_price"] == 66000.0

    # 4. Active trade hitting live Stop-Loss price
    sl_live_trade = {
        "asset_id": "BTC",
        "date": today_str,
        "exit_date": "2099-01-01",
        "direction": "LONG",
        "entry_price": 60000.0,
        "take_profit": 66000.0,
        "stop_loss": 57000.0,
        "status": "ACTIVE_TRADE",
    }
    eval_sl = journal._evaluate_live_signal(dict(sl_live_trade), live_prices={"BTC": 56000.0})
    assert eval_sl["outcome"] == "LOSS"
    assert eval_sl["exit_price"] == 56000.0   # the live price had already gapped past the 57000 stop: it fills there, not at the stop


