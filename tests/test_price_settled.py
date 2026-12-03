"""A trade is never closed at the close of a bar that has not been downloaded again since it ended (core/price_settled.py)."""
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from core import evo_strategy as evo
from core import journal as journal_mod
from core import price_settled
from core.journal import TradeJournal

UTC = timezone.utc


def _day(n):
    return (datetime.now(UTC) + timedelta(days=n)).strftime("%Y-%m-%d")


def test_settled_before_follows_the_last_download(tmp_path):
    now = datetime(2026, 11, 27, 9, 0, tzinfo=UTC)
    assert price_settled.settled_before("BTC", tmp_path, now) == "2026-11-27"          # never stamped: the old rule (before today)
    price_settled.record_download("BTC", tmp_path, datetime(2026, 11, 26, 20, 0, tzinfo=UTC))
    assert price_settled.settled_before("BTC", tmp_path, now) == "2026-11-26"          # 11-26 still had an intraday close
    price_settled.record_download("BTC", tmp_path, datetime(2026, 11, 27, 0, 10, tzinfo=UTC))
    assert price_settled.settled_before("BTC", tmp_path, now) == "2026-11-26"          # inside the 30-minute margin
    price_settled.record_download("BTC", tmp_path, datetime(2026, 11, 27, 0, 45, tzinfo=UTC))
    assert price_settled.settled_before("BTC", tmp_path, now) == "2026-11-27"
    assert price_settled.settled_before("ETH", tmp_path, now) == "2026-11-27"          # per asset


def _prices(n_days, close=100.0, last=None):
    days = [_day(-n_days + 1 + i) for i in range(n_days)]            # ... yesterday, today
    closes = [close] * n_days
    if last is not None:
        closes[-2] = last                                            # yesterday's close as the live board left it
    return pd.DataFrame({"_DateStr": days, "Open": closes, "High": closes, "Low": closes, "Close": closes}), days


def _journal(tmp_path, monkeypatch, df):
    monkeypatch.setattr(journal_mod, "DATA_DIR", tmp_path)
    monkeypatch.setattr(TradeJournal, "_load_prices", staticmethod(lambda aid: df))
    return TradeJournal(db_path=tmp_path / "j.db", txt_path=tmp_path / "j.txt")


def test_evo_flip_close_waits_for_the_download(tmp_path, monkeypatch):
    df, days = _prices(6, last=95.0)
    j = _journal(tmp_path, monkeypatch, df)
    j.log_signal({"id": "e1", "asset_id": "BTC", "date": days[0], "direction": "LONG", "entry_price": 100.0,
                  "take_profit": 0.0, "stop_loss": 0.0, "exit_date": days[-1], "status": "ACTIVE_TRADE",
                  "trade_module": "evo", "evo_strategy": {"bar_date": days[0], "strategy_id": "s1"},
                  "position_size": {"margin_usd": 50.0, "leverage": 2.0, "notional_pct": 10.0}})
    reading = {"asset": "BTC", "bar_date": days[-2], "position": -0.5, "strategy_id": "s1",
               "history": {"dates": days[:-1], "position": [1.0, 1.0, 1.0, 1.0, -0.5]}}
    monkeypatch.setattr(evo, "reading", lambda a: reading)
    price_settled.record_download("BTC", tmp_path, datetime.now(UTC) - timedelta(days=1))
    assert j.reconcile_and_persist_trades(live_prices={})["reconciled_count"] == 0     # flip bar = yesterday, not downloaded since

    df.loc[len(df) - 2, "Close"] = 102.0
    price_settled.record_download("BTC", tmp_path, datetime.now(UTC) - timedelta(minutes=31))
    if price_settled.settled_before("BTC", tmp_path) <= days[-2]:
        pytest.skip("within 31 minutes of midnight UTC")
    assert j.reconcile_and_persist_trades(live_prices={})["reconciled_count"] == 1
    t = j.get_records()[0]
    assert t["exit_reason"] == "strategy_flip" and t["exit_price"] == 102.0 and t["exit_date"] == days[-2]
