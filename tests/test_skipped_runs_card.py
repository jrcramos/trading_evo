"""The first card after days with no run (2026-12-13 recheck: no run from Dec 8 to Dec 12). The journal books the strategy's resizes and
exits on those unpublished bars from its recomputed history, but nothing told the user: they hold what the LAST PUBLISHED card said,
so today's order starts from that. The network strategy of tests/test_network_trades.py reads position = input a exactly."""

import pandas as pd
import pytest

from core import evo_strategy as evo
from tests.test_network_trades import _today_reading


class _Journal:
    def __init__(self, open_trade=None, closes=()):
        self.open_trade, self.closes = open_trade, list(closes)

    def open_positions(self, reconcile=False):
        return [self.open_trade] if self.open_trade else []

    def find_open_position(self, *a, **k):
        return self.open_trade

    def get_records(self, limit=None):
        return []

    def strategy_closes(self, *a, **k):
        return self.closes


def _card(monkeypatch, reading, journal, day):
    from core import pipeline as pl
    p = pl.TradingPipeline.__new__(pl.TradingPipeline)
    p.settings = {"capital": 1000.0, "trade_module": "evo"}
    p.journal = journal
    monkeypatch.setattr(evo, "reading", lambda asset: reading)
    sig = {"asset_id": "GOLD", "date": day, "feature_date": day, "direction": "ABSTAIN", "entry_price": 4000.0, "take_profit": 0.0,
           "stop_loss": 0.0}
    p._apply_evo_module(sig, "GOLD")
    return sig


def _trade(direction, bar, size, events=()):
    return {"asset_id": "GOLD", "trade_module": "evo", "direction": direction, "date": bar, "feature_date": bar,
            "entry_price": 4000.0, "evo_strategy": {"bar_date": bar, "position": size},
            "evo_size_events": [{"bar_date": b, "from_x": f, "to_x": t} for b, f, t in events]}


def test_a_resize_after_days_with_no_run_starts_from_the_last_card(tmp_path, monkeypatch):
    """BTC on 2026-12-13: the Dec 7 card opened LONG 1.52x; no run until today, while the journal booked 1.69x, 0.97x, 1.33x, 1.64x
    on the unpublished bars. Today 1.45x: REDUCE from 1.52x (what the user holds), not from 1.64x."""
    days = list(pd.bdate_range("2026-11-02", periods=8).strftime("%Y-%m-%d"))
    a = [0.0, 1.0, 1.5196, 1.6889, 0.9744, 1.3307, 1.6446, 1.4518]
    r = _today_reading(tmp_path, monkeypatch, a, days)
    sid = r["strategy_id"]
    booked = [(days[3], 1.5196, 1.6889), (days[4], 1.6889, 0.9744), (days[5], 0.9744, 1.3307), (days[6], 1.3307, 1.6446),
              (days[7], 1.6446, 1.4518)]
    trade = _trade("LONG", days[2], 1.5196, booked)
    skipped = {**r, "published": {"dates": [days[2], days[7]], "position": [1.5196, 1.4518], "strategy_id": [sid, sid]}}
    sig = _card(monkeypatch, skipped, _Journal(trade), days[7])
    e = sig["evo_strategy"]
    assert e["previous_position"] == pytest.approx(1.5196) and e["previous_bar"] == days[2]
    assert e["today"]["code"] == "resize" and "REDUCE your open LONG" in e["today"]["text"]
    share = float(e["sizing"]["share_pct"])
    assert e["sizing"]["prev_order_pct"] == pytest.approx(share * 1.5196, abs=0.01)
    assert f"no run since the card of {days[2]}" in sig["card_text"] and "the bar before +1.64x" in sig["card_text"]

    # a run every day: the bar before was published, the order starts from what the trade holds after it (unchanged rule)
    daily = {**r, "published": {"dates": days[2:], "position": a[2:], "strategy_id": [sid] * 6}}
    e = _card(monkeypatch, daily, _Journal(trade), days[7])["evo_strategy"]
    assert e["previous_position"] == pytest.approx(1.6446) and not e.get("previous_bar")


def test_after_days_with_no_run_a_trade_the_journal_closed_is_not_resized(tmp_path, monkeypatch):
    """AMD on 2026-12-13: the Dec 7 card opened LONG; on an unpublished bar the strategy went SHORT (the journal closed the LONG
    there), and today it reads LONG again, a new trade. The card closes the old LONG and OPENS the new one; it never names the short
    nobody was told to hold. The run builds the card BEFORE it opens the new trade (no open trade then); the app rebuilds the card
    afterwards (the new trade opened on this bar): both say the same."""
    days = list(pd.bdate_range("2026-11-02", periods=8).strftime("%Y-%m-%d"))
    a = [0.0, 0.0, 0.5, 0.6, -0.2, -0.1, -0.05, 0.3]
    r = _today_reading(tmp_path, monkeypatch, a, days)
    sid = r["strategy_id"]
    closed = {"asset_id": "GOLD", "trade_module": "evo", "direction": "LONG", "date": days[2], "entry_price": 4000.0,
              "exit_date": days[4], "exit_price": 3900.0, "pnl_pct": -2.6, "dollar_pnl": -1.3, "exit_reason": "strategy_flip"}
    pub = {"dates": [days[2], days[7]], "position": [0.5, 0.3], "strategy_id": [sid, sid]}
    for open_trade in (None, _trade("LONG", days[7], 0.3)):
        sig = _card(monkeypatch, {**r, "published": pub}, _Journal(open_trade, [closed]), days[7])
        e = sig["evo_strategy"]
        assert e["previous_position"] == 0.0 and e["today"]["code"] == "open" and "OPEN a LONG" in e["today"]["text"]
        assert "CLOSE YOUR WHOLE LONG" in sig["card_text"] and "SHORT" not in e["today"]["text"]

    # the card before had opened a SHORT, closed by the journal at the flip: CLOSE the SHORT, then OPEN the LONG
    pub_short = {"dates": [days[2], days[7]], "position": [-0.5, 0.3], "strategy_id": [sid, sid]}
    for open_trade in (None, _trade("LONG", days[7], 0.3)):
        e = _card(monkeypatch, {**r, "published": pub_short}, _Journal(open_trade, [{**closed, "direction": "SHORT"}]),
                  days[7])["evo_strategy"]
        assert e["previous_position"] == pytest.approx(-0.5) and e["today"]["code"] == "flip"
        assert "CLOSE your whole SHORT, then OPEN a LONG" in e["today"]["text"]

    # an asset with no journal trade (not ticked under Trading): the order starts from what its last card said
    e = _card(monkeypatch, {**r, "published": pub}, _Journal(None, []), days[7])["evo_strategy"]
    assert e["previous_position"] == pytest.approx(0.5) and e["today"]["code"] == "resize" and "REDUCE your open LONG" in e["today"]["text"]

    # a run every day: unchanged (the bar before was published, the order starts from it)
    daily = {**r, "published": {"dates": days[2:], "position": a[2:], "strategy_id": [sid] * 6}}
    e = _card(monkeypatch, daily, _Journal(None, [closed]), days[7])["evo_strategy"]
    assert e["previous_position"] == pytest.approx(-0.05) and not e.get("previous_bar") and e["today"]["code"] == "flip"


def test_last_published_names_the_first_bar_no_run_published():
    r = {"bar_date": "2026-12-12", "history": {"dates": ["2026-12-06", "2026-12-07", "2026-12-08", "2026-12-11", "2026-12-12"]},
         "published": {"dates": ["2026-12-04", "2026-12-06", "2026-12-12"], "position": [1.0, 1.52, 1.45]}}
    assert evo.last_published(r) == ("2026-12-06", 1.52, "2026-12-07")
    r["published"] = {"dates": ["2026-12-11", "2026-12-12"], "position": [1.6, 1.45]}
    assert evo.last_published(r) == ("2026-12-11", 1.6, None)
    assert evo.last_published({"bar_date": "2026-12-12"}) == (None, None, None)
    assert evo.prev_label({"previous_bar": "2026-12-06"}) == "your last card (2026-12-06)" and evo.prev_label({}) == "the bar before"
