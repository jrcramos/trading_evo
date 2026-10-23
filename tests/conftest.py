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


ROOT = JOURNAL_DIR.parent
# Real files that tests were found writing on 2026-10-23 (the API, websocket, journal, TimesFM, security and settings tests go through
# the live pipeline and data engine): price files refreshed from the network, signal / card / gate / validation files, the forward
# ledger, the saved settings, the year split. They are snapshotted before the session and put back after it.
PROTECTED = {
    ROOT / "data_cache": ["*_1d.csv"],
    ROOT / "matlab_engine" / "data": ["*_1d.csv", "*_last_signal.json", "*_last_card_text.txt", "*_backtest.json", "*_gate_params.json",
                                      "*_honest_validation.json", "*_policy.json", "*_analog_history*.json", "app_settings.txt",
                                      "yearsplit.txt", "fan_settings.json", "last_signal.json", "last_card_text.txt"],
    ROOT / "journal": ["forward_ledger.csv"],
    ROOT / "config": ["app_settings.json", "jobs_state.json"],
}


def _protected_files():
    return {p for d, pats in PROTECTED.items() for pat in pats for p in d.glob(pat) if p.is_file()}


@pytest.fixture(scope="session", autouse=True)
def _real_data_is_put_back(tmp_path_factory):
    """Snapshot the real data files the tests are known to write and restore them after the session (set OMNIKNN_KEEP_TEST_WRITES=1 to
    keep whatever the tests wrote, e.g. while the live app is writing at the same time)."""
    import shutil
    import sys

    keep = os.environ.get("OMNIKNN_KEEP_TEST_WRITES") == "1"
    store = tmp_path_factory.mktemp("real_data_snapshot")
    before = {}
    for i, p in enumerate(sorted(_protected_files())):
        copy = store / f"{i}_{p.name}"
        shutil.copy2(p, copy)
        before[p] = copy
    yield
    if keep:
        return
    undone = []
    for p, copy in before.items():
        if not p.exists() or p.read_bytes() != copy.read_bytes():
            shutil.copy2(copy, p)
            undone.append(str(p.relative_to(ROOT)))
    for p in sorted(_protected_files() - set(before)):
        p.unlink()
        undone.append(f"{p.relative_to(ROOT)} (created, removed)")
    if undone:
        print(f"\n[conftest] the tests wrote {len(undone)} real data file(s); put back: " + ", ".join(undone), file=sys.stderr)


@pytest.fixture(autouse=True)
def _no_trading_costs_unless_a_test_asks(monkeypatch):
    """Tests assert raw price moves; the cost model (core/trade_costs.py) has its own tests that switch it back on."""
    from core import trade_costs

    monkeypatch.setattr(trade_costs, "OVERRIDE", {"fee_pct_per_side": 0.0, "slippage_pct_per_side": 0.0, "daily_funding_pct": 0.0})
