"""
Real-trades-only journal, the honest live scoreboard, position-stacking limits, open-risk-aware allocation, the
short-side probe policy and the TP/SL gauge maths.

Every TradeJournal here gets its own temporary db AND txt path (see tests/conftest.py).
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import journal as journal_mod, risk_limits
from core.journal import TradeJournal
from core.pipeline import TradingPipeline
from core.portfolio_analytics import evaluate_active_positions


@pytest.fixture()
def journal(tmp_path, monkeypatch):
    monkeypatch.setattr(journal_mod, "DATA_DIR", tmp_path)  # no price CSVs: trades keep their recorded state
    return TradeJournal(db_path=tmp_path / "j.db", txt_path=tmp_path / "j.txt")


def _trade(asset="ETH", direction="LONG", date="2026-09-20", entry=100.0, tp=110.0, sl=95.0, **extra):
    return {"asset_id": asset, "date": date, "direction": direction, "entry_price": entry, "take_profit": tp,
            "stop_loss": sl, "status": "ACTIVE_TRADE", "exit_date": "2099-12-31", **extra}


# ---- journal: real trades only, nothing hidden, nothing mislabelled --------------------------------------------------

def test_an_open_trade_is_not_hidden_by_a_later_abstain_on_the_same_day(journal):
    journal.log_signal(_trade("GOLD", "SHORT", "2026-09-29", entry=4173.8, tp=3842.0, sl=4328.0))
    journal.log_signal({"asset_id": "GOLD", "date": "2026-09-29", "direction": "ABSTAIN", "status": "NO_TRADE"})
    journal.log_signal({"asset_id": "GOLD", "date": "2026-09-29", "direction": "ABSTAIN", "status": "NO_TRADE"})
    out = journal.get_enriched_records(limit=None, live_prices={}, filter_type="active")
    assert [r["asset_id"] for r in out["records"]] == ["GOLD"]
    assert out["summary"]["active_count"] == 1
    # the two identical abstain readings still collapse into one
    assert journal.get_enriched_records(limit=None, live_prices={}, filter_type="abstain")["count"] == 1


def test_floating_gains_are_not_counted_as_realized_wins(journal, tmp_path):
    rows = ["Date,Open,High,Low,Close,Volume", "2026-09-20,100,101,99,100,1", "2026-09-21,100,101,99,100,1"]
    (tmp_path / "ETH_1d.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    journal.log_signal(_trade("ETH", "LONG", entry=100.0))
    journal.log_signal(_trade("BTC", "LONG", entry=100.0, outcome="WIN", pnl_pct=5.0, dollar_pnl=50.0,
                              status="CLOSED_WIN (+5.00%)", exit_date="2026-09-25", exit_price=105.0))
    out = journal.get_enriched_records(limit=None, live_prices={"ETH": 105.0}, filter_type="all")
    s = out["summary"]
    assert (s["total_trades"], s["wins"], s["losses"]) == (1, 1, 0)   # only the closed BTC trade
    assert s["active_count"] == 1 and s["floating_dollar_pnl"] != 0
    assert s["basis"] == "realized"
    act = journal.get_enriched_records(limit=None, live_prices={"ETH": 105.0}, filter_type="active")["summary"]
    assert act["basis"] == "active_mtm" and act["total_trades"] == 1


def test_no_simulated_trades_exist_in_the_journal(journal, tmp_path):
    journal.log_signal(_trade("ETH", "LONG"))
    out = journal.get_enriched_records(limit=None, live_prices={}, asset_id="ETH")
    assert "simulated_excluded" not in out["summary"]
    assert all(not r.get("simulated") and not r.get("is_historical") for r in out["records"])
    assert out["summary"]["realized_count"] == 0
    assert not list(tmp_path.glob("*_trade_cards.json"))


def test_abstain_reasons_are_readable(journal):
    for i, txt in enumerate(["  ACTIONABLE ADVICE:   NO TRADE\n  Advice Reason:       The strategy is flat.\n",
                             "  ACTIONABLE ADVICE:   NO TRADE\n  Advice Reason:       The strategy reading is older than the last closed bar.\n"]):
        journal.log_signal({"asset_id": f"A{i}", "date": "2026-09-29", "direction": "ABSTAIN", "status": "NO_TRADE", "card_text": txt})
    reasons = {x["reason"] for x in journal.get_enriched_records(limit=None, live_prices={}, filter_type="abstain")["summary"]["abstain_reasons"]}
    assert reasons == {"Strategy is flat", "Strategy reading missing or out of date"}


# ---- position limits ------------------------------------------------------------------------------------------------

def test_one_open_position_per_asset_and_cluster_cap():
    opens = [{"asset_id": "ETH", "direction": "SHORT", "date": "2026-09-20", "entry_price": 1},
             {"asset_id": "BTC", "direction": "SHORT", "date": "2026-09-22", "entry_price": 1}]
    same = risk_limits.check_new_position(opens, "ETH", "SHORT")
    assert (same["allowed"], same["code"]) == (False, "already_open")
    opp = risk_limits.check_new_position(opens, "ETH", "LONG")
    assert (opp["allowed"], opp["code"]) == (False, "opposite_open")
    capped = risk_limits.check_new_position(opens, "SOL", "SHORT")           # crypto cluster already holds 2 shorts
    assert (capped["allowed"], capped["code"]) == (False, "cluster_cap") and capped["cluster_open"] == 2
    assert risk_limits.check_new_position(opens, "SOL", "LONG")["allowed"]   # other direction: a different bet
    assert risk_limits.check_new_position(opens, "GOLD", "SHORT")["allowed"]  # another cluster
    assert risk_limits.check_new_position(opens, "SOL", "SHORT", max_per_cluster=3)["allowed"]


def test_pipeline_gate_marks_and_refuses_blocked_signals():
    fake_journal = SimpleNamespace(open_positions=lambda **kw: [{"asset_id": "GOOGL", "direction": "LONG", "date": "2026-09-25",
                                                                 "entry_price": 345.5, "id": "g1"}])
    pl = SimpleNamespace(journal=fake_journal, settings={"max_open_per_cluster": 2},
                         _mark_position_blocked=TradingPipeline._mark_position_blocked)
    sig = {"asset_id": "GOOGL", "direction": "LONG"}
    assert TradingPipeline._flag_if_already_open(pl, sig) is True
    assert sig["position_blocked"] and sig["already_open"] and sig["position_block_code"] == "already_open"
    assert sig["existing_trade_id"] == "g1"
    fresh = {"asset_id": "GOLD", "direction": "SHORT"}
    assert TradingPipeline._flag_if_already_open(pl, fresh) is False and "position_blocked" not in fresh


def test_a_refused_signal_says_so_on_the_card_and_its_own_trade_is_not_a_conflict():
    opens = [{"asset_id": "GOOGL", "direction": "LONG", "date": "2026-09-25", "entry_price": 345.5, "id": "g1"}]
    pl = SimpleNamespace(journal=SimpleNamespace(open_positions=lambda **kw: opens), settings={},
                         _mark_position_blocked=TradingPipeline._mark_position_blocked)
    card = "TOP\n  ACTIONABLE ADVICE:   LONG\nREST"

    later = {"asset_id": "GOOGL", "direction": "LONG", "date": "2026-09-29", "card_text": card}
    TradingPipeline._annotate_position_limits(pl, later)
    lines = later["card_text"].split("\n")
    assert later["position_blocked"] and later["status_badge"].startswith("HOLD")
    assert "INCREASE ADVICE:" in lines[2] and lines[3] == "REST"                    # right under the advice line
    TradingPipeline._annotate_position_limits(pl, later)                            # idempotent
    assert later["card_text"].count("INCREASE ADVICE:") == 1 and later["increase_recommendation"]

    flip = {"asset_id": "GOOGL", "direction": "SHORT", "date": "2026-09-29", "card_text": card}   # opposite of the open LONG
    TradingPipeline._annotate_position_limits(pl, flip)
    assert flip["position_block_code"] == "opposite_open" and flip["status_badge"] == "CLOSE LONG RECOMMENDED"
    assert "recommends closing the open LONG" in flip["close_recommendation"] and "CLOSE ADVICE:" in flip["card_text"]

    own = {"asset_id": "GOOGL", "direction": "LONG", "date": "2026-09-25", "card_text": card}   # the signal that opened g1
    TradingPipeline._annotate_position_limits(pl, own)
    assert own.get("position_open_from_this_signal") and not own.get("position_blocked")
    assert "INCREASE ADVICE" not in own["card_text"] and "CLOSE ADVICE" not in own["card_text"]

    abstain = {"asset_id": "GOOGL", "direction": "ABSTAIN", "card_text": card}
    TradingPipeline._annotate_position_limits(pl, abstain)
    assert "position_blocked" not in abstain


def test_find_open_position_without_direction_finds_either_side(journal):
    journal.log_signal(_trade("ETH", "SHORT"))
    assert journal.find_open_position("ETH", reconcile=False)["direction"] == "SHORT"
    assert journal.find_open_position("ETH", "LONG", reconcile=False) is None
    assert len(journal.open_positions(reconcile=False)) == 1


# ---- allocation counts risk that is already open ---------------------------------------------------------------------

def _corr(ids, data_dir=None):
    n = len(ids)
    return np.full((n, n), 0.6) + np.eye(n) * 0.4


def _alloc_signal(aid="X"):
    return {"asset_id": aid, "direction": "LONG", "entry_price": 100.0, "take_profit": 112.0, "stop_loss": 96.0}


def _validation():
    side = {"p_win": 0.62, "edge_proven": True, "independent_trades": 60}
    return {"sizing_inputs": {"p_win": 0.62, "edge_proven": True, "long": side, "short": side, "source": "test"}}


def _open_trade(aid="Y", notional=4000.0):
    return {"asset_id": aid, "direction": "LONG", "entry_price": 100.0, "take_profit": 112.0, "stop_loss": 96.0,
            "kelly_sizing": {"recommended_position_usd": notional / 4, "effective_leverage": 4}}


def _short_signal():
    return {"direction": "SHORT", "card_text": "  ACTIONABLE ADVICE:   SHORT\n",
            "kelly_sizing": {"recommended_position_usd": 200.0, "recommended_position_pct": 20.0, "max_dollar_risk": 20.0,
                             "account_risk_pct": 2.0, "quarter_size": 1.0, "half_size": 2.0, "full_size": 4.0,
                             "effective_leverage": 3}}


def _pl(mode="probe", proven=False, scale=0.5):
    return SimpleNamespace(settings={"shorts_mode": mode, "short_probe_scale": scale}, _short_edge_proven=lambda a: proven)


def test_gauge_reports_progress_from_entry_not_position_on_the_band():
    rec = {"id": "e1", "asset_id": "ETH", "direction": "SHORT", "outcome": "ACTIVE", "entry_price": 2574.12,
           "take_profit": 2254.47, "stop_loss": 3034.43, "date": "2026-09-20", "status": "ACTIVE_TRADE",
           "kelly_sizing": {"recommended_position_usd": 100.0, "effective_leverage": 4}}
    p = evaluate_active_positions([rec], {"ETH": 2707.12})[0]
    assert p["unrealized_pct"] == pytest.approx(-5.17, abs=0.01)
    assert p["gauge_pct"] == pytest.approx(42.0, abs=0.1)              # position on the SL->TP band (the old label)
    assert p["progress_to_tp_pct"] == pytest.approx(-41.6, abs=0.2)    # a losing trade is moving AWAY from the target
    assert p["r_multiple"] == pytest.approx(-0.29, abs=0.01)           # 5.17% loss / 17.9% stop distance
    assert p["entry_gauge_pct"] > p["gauge_pct"]                        # short: price above entry sits closer to the stop
    assert p["position_size_usd"] == 400.0 and p["margin_usd"] == 100.0
    assert p["unrealized_dollar"] == pytest.approx(-20.68, abs=0.01)    # notional, the basis realized P&L uses


# ---- live scoreboard -----------------------------------------------------------------------------------------------

def _closed(asset, direction, entry_date, exit_date, outcome, pnl, entry=100.0, exit_price=105.0):
    return {"id": f"{asset}{entry_date}", "asset_id": asset, "direction": direction, "date": entry_date,
            "exit_date": exit_date, "outcome": outcome, "pnl_pct": pnl, "dollar_pnl": pnl * 10,
            "entry_price": entry, "exit_price": exit_price}


def _write_bars(path, dates, close=100.0, overrides=None):
    rows = ["Date,Open,High,Low,Close,Volume"]
    for d in dates:
        low, high = (overrides or {}).get(d, (close - 1, close + 1))
        rows.append(f"{d},{close},{high},{low},{close},1")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _pin_journal_today(monkeypatch, day):
    """The journal reads 'today' from datetime.now(timezone.utc); pin it so a test does not depend on the wall clock."""
    from datetime import datetime as real_datetime

    fixed = real_datetime.fromisoformat(f"{day}T12:00:00+00:00")

    class _PinnedDatetime(real_datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed.astimezone(tz) if tz is not None else fixed.replace(tzinfo=None)

    monkeypatch.setattr(journal_mod, "datetime", _PinnedDatetime)


def test_legacy_rows_without_a_recorded_size_are_put_on_the_standard_dollar_basis(journal):
    # Logged before sizing was recorded: dollars were on a flat $10k notional (-$1,957.66 for a -19.58% stop-out).
    journal.log_signal({"asset_id": "NVDA", "date": "2026-09-17", "direction": "SHORT", "entry_price": 132.25,
                        "take_profit": 99.33, "stop_loss": 158.14, "outcome": "LOSS", "pnl_pct": -19.58,
                        "dollar_pnl": -1957.66, "status": "CLOSED_LOSS (-19.58%)", "exit_date": "2026-09-21",
                        "exit_price": 158.14})
    journal.log_signal(_trade("ETH", "LONG", "2026-09-10", outcome="WIN", pnl_pct=5.0, dollar_pnl=30.0,
                              status="CLOSED_WIN (+5.00%)", exit_date="2026-09-15", exit_price=105.0,
                              kelly_sizing={"recommended_position_usd": 100.0, "effective_leverage": 3}))
    recs = {r["asset_id"]: r for r in journal.get_enriched_records(limit=None, live_prices={}, filter_type="closed")["records"]}
    assert recs["NVDA"]["dollar_pnl"] == pytest.approx(-20.0, abs=0.05)       # a stop-out costs 2% of $1,000
    assert recs["NVDA"]["dollar_basis"].startswith("standard size")
    assert recs["ETH"]["dollar_pnl"] == 30.0 and recs["ETH"]["dollar_basis"] == "recorded position size"
    with journal._get_connection() as c:                                       # display only: the stored row is untouched
        assert c.execute("select dollar_pnl from signals where asset_id='NVDA'").fetchone()[0] == -1957.66


# ---- pessimistic fills in the journal --------------------------------------------------------------------------------

def _bars(tmp_path, rows):
    head = "Date,Open,High,Low,Close,Volume"
    body = [f"{d},{o},{h},{l},{c},1" for d, o, h, l, c in rows]
    (tmp_path / "ETH_1d.csv").write_text("\n".join([head] + body) + "\n", encoding="utf-8")


def test_round_trip_cost_model():
    from core import trade_costs

    c = {"fee_pct_per_side": 0.05, "slippage_pct_per_side": 0.03, "daily_funding_pct": 0.03}
    assert trade_costs.round_trip_pct("LONG", 10, c) == pytest.approx(0.16 + 0.30)
    assert trade_costs.round_trip_pct("SHORT", 10, c) == pytest.approx(0.16)      # a short is never credited funding
    assert trade_costs.days_between("2026-09-01", "2026-09-22") == 21


def test_funding_differs_by_asset_class_and_can_be_overridden(monkeypatch):
    from core import trade_costs
    monkeypatch.setattr(trade_costs, "OVERRIDE", None)
    monkeypatch.setattr(trade_costs, "_settings", lambda: {"daily_funding_rate": 0.03})
    assert trade_costs.daily_funding_pct("BTC") == pytest.approx(0.03)        # crypto = the settings rate
    assert trade_costs.daily_funding_pct("GOLD") == pytest.approx(0.02)
    assert trade_costs.daily_funding_pct("JPY_USD") == pytest.approx(0.01)
    assert trade_costs.round_trip_pct("LONG", 10, asset_id="GOLD") == pytest.approx(0.16 + 0.20)
    assert trade_costs.round_trip_pct("SHORT", 10, asset_id="GOLD") == pytest.approx(0.16)
    monkeypatch.setattr(trade_costs, "_settings", lambda: {"trade_costs": {"daily_funding_pct_by_asset": {"GOLD": 0}}})
    assert trade_costs.daily_funding_pct("GOLD") == 0.0


def test_manual_close_books_the_trade_net_of_costs_and_frees_the_position(journal, monkeypatch):
    from core import trade_costs
    monkeypatch.setattr(trade_costs, "OVERRIDE", {"fee_pct_per_side": 0.05, "slippage_pct_per_side": 0.0, "daily_funding_pct": 0.0})
    journal.log_signal({"asset_id": "BTC", "direction": "SHORT", "date": "2026-09-22", "entry_price": 100.0,
                        "take_profit": 80.0, "stop_loss": 120.0, "capital": 10000, "card_text": ""})
    tid = journal.open_positions(reconcile=False)[0]["id"]
    closed = journal.close_trade_manually(tid, exit_price=90.0)
    assert closed["outcome"] == "WIN" and closed["manual_close"] and closed["gross_pnl_pct"] == 10.0
    assert closed["pnl_pct"] < 10.0                                    # net of costs
    assert journal.open_positions(reconcile=False) == []
    assert next(r for r in journal.get_records(limit=None) if r["id"] == tid)["status"].startswith("CLOSED_WIN")
    with pytest.raises(ValueError):
        journal.close_trade_manually(tid, exit_price=90.0)             # already closed


def test_price_levels_keep_fx_precision():
    from core.pipeline import round_price
    assert round_price(1.118623) == 1.11862          # EUR_USD: round(x, 2) made it 1.12
    assert round_price(157.39412) == 157.394
    assert round_price(4381.2634) == 4381.26 and round_price(80296.0123) == 80296.01
    assert round_price(0) == 0.0 and round_price(None) == 0.0


