"""
Shared pytest guard: the test suite must never modify the user's real trade journal.

Every test that builds a TradeJournal has to pass its own temporary `db_path` AND `txt_path`; `log_signal` appends to the
txt file, and its default is the real journal/trade_journal.txt. Before this guard existed, tests/test_journal.py
appended hundreds of blank "[LOGGED ...]" entries to that file on every run.

If the guard fires while the live app is also logging signals, that is a false alarm: set
OMNIKNN_ALLOW_JOURNAL_WRITES=1 to skip it.
"""

import hashlib
import os
from pathlib import Path

import pytest

JOURNAL_DIR = Path(__file__).resolve().parent.parent / "journal"


def _snapshot():
    """Byte-level fingerprint of the real journal. Never opens the database: even a read-only SQLite connection
    creates -wal/-shm side files next to a WAL-mode database."""
    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None

    wal = JOURNAL_DIR / "trade_journal.db-wal"
    return (
        sha(JOURNAL_DIR / "trade_journal.txt"),
        sha(JOURNAL_DIR / "trade_journal.db"),
        wal.stat().st_size if wal.exists() else 0,          # a test writing to the real DB shows up here first
    )


@pytest.fixture(scope="session", autouse=True)
def _real_journal_must_not_change():
    before = _snapshot()
    yield
    if os.environ.get("OMNIKNN_ALLOW_JOURNAL_WRITES") == "1":
        return
    after = _snapshot()
    if after != before:
        pytest.fail(
            "The test run modified the REAL trade journal (journal/trade_journal.txt or trade_journal.db). "
            "A test constructed TradeJournal without its own temporary db_path and txt_path. "
            "Restore the file with `git checkout -- journal/trade_journal.txt` and fix the offending test.",
            pytrace=False,
        )


@pytest.fixture(autouse=True)
def _no_trading_costs_unless_a_test_asks(monkeypatch):
    """Tests assert raw price moves; the cost model (core/trade_costs.py) has its own tests that switch it back on."""
    from core import trade_costs

    monkeypatch.setattr(trade_costs, "OVERRIDE", {"fee_pct_per_side": 0.0, "slippage_pct_per_side": 0.0, "daily_funding_pct": 0.0})
