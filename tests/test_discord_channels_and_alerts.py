"""
Tests for Discord channel routing (by purpose, with on/off) and once-only closure alerts.
"""
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import pytest

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from core.notifier import SignalNotifier, legacy_channels, normalize_channels

GENERAL = "https://discord.com/api/webhooks/1/general"
VIP = "https://discord.com/api/webhooks/2/vip"
CLOSED = "https://discord.com/api/webhooks/3/closed"

CHANNELS = [
    {"name": "General", "webhook_url": GENERAL, "purposes": ["all_signals"], "enabled": True},
    {"name": "VIP", "webhook_url": VIP, "purposes": ["active_signals"], "enabled": True},
    {"name": "Closed", "webhook_url": CLOSED, "purposes": ["closed_trades"], "enabled": True},
]
LONG = {"asset_id": "BTC", "direction": "LONG", "status": "ACTIVE_TRADE", "entry_price": 100, "take_profit": 110, "stop_loss": 95, "date": "2026-09-29"}
ABSTAIN = {"asset_id": "BTC", "direction": "ABSTAIN", "status": "NO_TRADE", "entry_price": 100, "date": "2026-09-29"}
CLOSED_TRADE = {"asset_id": "BTC", "direction": "LONG", "outcome": "WIN", "entry_price": 100, "exit_price": 110,
                "take_profit": 110, "pnl_pct": 10, "dollar_pnl": 1000, "exit_date": "2026-09-30"}


class _Resp:
    status_code = 204
    text = ""


def _posted(notifier, fn, payload):
    urls = []

    def fake_post(url, **kw):
        urls.append(url)
        return _Resp()

    with mock.patch("core.notifier.requests.post", fake_post):
        res = fn(payload)
    return urls, res


def test_active_trade_goes_to_all_and_active_channels():
    urls, res = _posted(SignalNotifier(channels=CHANNELS), SignalNotifier(channels=CHANNELS).send_discord_signal, LONG)
    assert set(urls) == {GENERAL, VIP} and res["success"] is True


def test_abstain_only_goes_to_all_signals_channel():
    n = SignalNotifier(channels=CHANNELS)
    urls, _ = _posted(n, n.send_discord_signal, ABSTAIN)
    assert urls == [GENERAL]


def test_closed_trade_only_goes_to_closed_channel():
    n = SignalNotifier(channels=CHANNELS)
    urls, res = _posted(n, n.send_trade_closure_alert, CLOSED_TRADE)
    assert urls == [CLOSED] and res["success"] is True


def test_switched_off_channels_receive_nothing():
    off = [dict(c, enabled=False) for c in CHANNELS]
    n = SignalNotifier(channels=off)
    assert n.has_signal_targets() is False
    urls, res = _posted(n, n.send_discord_signal, LONG)
    assert urls == [] and res["success"] is False
    urls, res = _posted(n, n.send_trade_closure_alert, CLOSED_TRADE)
    assert urls == [] and res["success"] is False


def test_legacy_three_urls_migrate_to_channels():
    ch = legacy_channels(GENERAL, "", CLOSED)
    assert [(c["name"], c["purposes"]) for c in ch] == [("General Feed", ["all_signals"]), ("Closed Trades", ["closed_trades"])]


def test_bad_webhook_url_is_rejected_when_saving():
    with pytest.raises(ValueError):
        normalize_channels([{"name": "x", "webhook_url": "javascript:alert(1)", "purposes": ["all_signals"]}], strict=True)


def test_closure_alert_sent_once_and_retried_after_failure(tmp_path):
    import pandas as pd
    from core import journal as J

    data_dir = Path(J.__file__).resolve().parent.parent / "matlab_engine" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    csv = data_dir / "ZZALERT_1d.csv"
    d0 = datetime.now(timezone.utc).date() - timedelta(days=3)
    rows = [((d0 + timedelta(days=i)).isoformat(), o, h, l, c, 1000)
            for i, (o, h, l, c) in enumerate([(100, 101, 99, 100), (100, 106, 99, 104), (104, 105, 103, 104)])]
    pd.DataFrame(rows, columns=["Date", "Open", "High", "Low", "Close", "Volume"]).to_csv(csv, index=False)
    old_hooks = list(J.TradeJournal._closure_hooks)
    try:
        journal = J.TradeJournal(db_path=tmp_path / "t.db", txt_path=tmp_path / "t.txt")
        journal.force_alerts = True
        sent, fail = [], {"n": 1}

        def hook(trade):
            sent.append(trade["id"])
            if fail["n"] > 0:
                fail["n"] -= 1
                return False
            return True

        J.TradeJournal._closure_hooks[:] = [hook]
        journal.log_signal({"asset_id": "ZZALERT", "date": d0.isoformat(), "direction": "SHORT", "entry_price": 100.0,
                            "take_profit": 0.0, "stop_loss": 105.0, "status": "ACTIVE_TRADE", "trade_module": "evo",
                            "card_text": ""})          # the second bar's high (106) takes the stop
        journal.reconcile_and_persist_trades(live_prices={}); time.sleep(0.5)   # closes + first (failed) send
        assert len(sent) == 1
        journal.reconcile_and_persist_trades(live_prices={}); time.sleep(0.5)   # retry succeeds
        assert len(sent) == 2
        journal.reconcile_and_persist_trades(live_prices={}); journal.reconcile_and_persist_trades(live_prices={}); time.sleep(0.5)
        assert len(sent) == 2                                     # never announced twice
    finally:
        J.TradeJournal._closure_hooks[:] = old_hooks
        csv.unlink(missing_ok=True)


def test_open_position_detection(tmp_path):
    from core import journal as J
    journal = J.TradeJournal(db_path=tmp_path / "o.db", txt_path=tmp_path / "o.txt")
    today = datetime.now(timezone.utc).date()
    journal.log_signal({"asset_id": "OPENX", "date": today.isoformat(), "direction": "LONG", "entry_price": 50.0,
                        "take_profit": 55.0, "stop_loss": 45.0, "status": "ACTIVE_TRADE",
                        "exit_date": (today + timedelta(days=21)).isoformat(), "card_text": ""})
    assert journal.find_open_position("OPENX", "LONG", reconcile=False) is not None
    assert journal.find_open_position("OPENX", "SHORT", reconcile=False) is None
    assert journal.find_open_position("OTHER", "LONG", reconcile=False) is None


def test_non_real_journal_never_alerts(tmp_path):
    """A scratch/test database must never fire the process-wide closure hooks (they hit the live Discord channel)."""
    from core import journal as J
    calls = []
    J.TradeJournal.register_closure_hook(lambda t: calls.append(t) or True)
    try:
        j = J.TradeJournal(db_path=tmp_path / "x.db", txt_path=tmp_path / "x.txt")
        j._dispatch_closure_alerts([{"id": "ETH_fake", "asset_id": "ETH"}])
        import time; time.sleep(0.3)
        assert calls == []
    finally:
        J.TradeJournal._closure_hooks[:] = [h for h in J.TradeJournal._closure_hooks if h.__qualname__ != "test_non_real_journal_never_alerts.<locals>.<lambda>"]
