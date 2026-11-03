"""
Real-trades-only journal, the honest live scoreboard, position-stacking limits, open-risk-aware allocation, the
short-side probe policy and the TP/SL gauge maths.

Every TradeJournal here gets its own temporary db AND txt path (see tests/conftest.py).
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import allocation, journal as journal_mod, risk_limits
from core.journal import TradeJournal
from core.live_scoreboard import MIN_INDEPENDENT, build_scoreboard, independent_windows
from core.pipeline import OmniKNNPipeline
from core.portfolio_analytics import evaluate_active_positions, get_full_performance_dashboard_data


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
    for i, txt in enumerate(["  ACTIONABLE ADVICE:   ABSTAIN / SKIP\n  Advice Reason:       Low model consensus / confidence below trading threshold.\n",
                             "  ACTIONABLE ADVICE:   ABSTAIN\n  Advice Reason:       RISK GATE: Risk:Reward 1:0.74 is below the minimum 1:1.20.\n"]):
        journal.log_signal({"asset_id": f"A{i}", "date": "2026-09-29", "direction": "ABSTAIN", "status": "NO_TRADE", "card_text": txt})
    reasons = {x["reason"] for x in journal.get_enriched_records(limit=None, live_prices={}, filter_type="abstain")["summary"]["abstain_reasons"]}
    assert reasons == {"Model confidence below the abstention threshold", "Risk gate: reward/risk below the minimum"}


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
                         _mark_position_blocked=OmniKNNPipeline._mark_position_blocked)
    sig = {"asset_id": "GOOGL", "direction": "LONG"}
    assert OmniKNNPipeline._flag_if_already_open(pl, sig) is True
    assert sig["position_blocked"] and sig["already_open"] and sig["position_block_code"] == "already_open"
    assert sig["existing_trade_id"] == "g1"
    fresh = {"asset_id": "GOLD", "direction": "SHORT"}
    assert OmniKNNPipeline._flag_if_already_open(pl, fresh) is False and "position_blocked" not in fresh


def test_a_refused_signal_says_so_on_the_card_and_its_own_trade_is_not_a_conflict():
    opens = [{"asset_id": "GOOGL", "direction": "LONG", "date": "2026-09-25", "entry_price": 345.5, "id": "g1"}]
    pl = SimpleNamespace(journal=SimpleNamespace(open_positions=lambda **kw: opens), settings={},
                         _mark_position_blocked=OmniKNNPipeline._mark_position_blocked)
    card = "TOP\n  ACTIONABLE ADVICE:   LONG\nREST"

    later = {"asset_id": "GOOGL", "direction": "LONG", "date": "2026-09-29", "card_text": card}
    OmniKNNPipeline._annotate_position_limits(pl, later)
    lines = later["card_text"].split("\n")
    assert later["position_blocked"] and later["status_badge"].startswith("HOLD")
    assert "INCREASE ADVICE:" in lines[2] and lines[3] == "REST"                    # right under the advice line
    OmniKNNPipeline._annotate_position_limits(pl, later)                            # idempotent
    assert later["card_text"].count("INCREASE ADVICE:") == 1 and later["increase_recommendation"]

    flip = {"asset_id": "GOOGL", "direction": "SHORT", "date": "2026-09-29", "card_text": card}   # opposite of the open LONG
    OmniKNNPipeline._annotate_position_limits(pl, flip)
    assert flip["position_block_code"] == "opposite_open" and flip["status_badge"] == "CLOSE LONG RECOMMENDED"
    assert "recommends closing the open LONG" in flip["close_recommendation"] and "CLOSE ADVICE:" in flip["card_text"]

    own = {"asset_id": "GOOGL", "direction": "LONG", "date": "2026-09-25", "card_text": card}   # the signal that opened g1
    OmniKNNPipeline._annotate_position_limits(pl, own)
    assert own.get("position_open_from_this_signal") and not own.get("position_blocked")
    assert "INCREASE ADVICE" not in own["card_text"] and "CLOSE ADVICE" not in own["card_text"]

    abstain = {"asset_id": "GOOGL", "direction": "ABSTAIN", "card_text": card}
    OmniKNNPipeline._annotate_position_limits(pl, abstain)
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


def test_open_positions_use_up_the_heat_budget():
    kw = dict(capital=1000.0, leverage=4, max_risk_pct=2.0, heat_budget_pct=6.0, kelly_fraction=1.0, corr_fn=_corr)
    fresh = allocation.build_allocation({"X": _alloc_signal()}, {"X": _validation()}, **kw)
    with_open = allocation.build_allocation({"X": _alloc_signal()}, {"X": _validation()}, open_positions=[_open_trade()], **kw)
    heat_fresh = fresh["summary"]["portfolio_heat_usd"]
    assert heat_fresh > 0
    assert with_open["summary"]["open_positions"] == 1 and with_open["summary"]["open_heat_usd"] == pytest.approx(160.0)
    assert with_open["summary"]["portfolio_heat_usd"] < heat_fresh   # part of the 6% budget is already spent
    # a book that already exhausts the budget leaves nothing for a new correlated position
    full = allocation.build_allocation({"X": _alloc_signal()}, {"X": _validation()},
                                       open_positions=[_open_trade("Y", 20_000.0)], **kw)
    assert full["allocations"] == [] and full["summary"]["open_heat_usd"] > 60.0


# ---- short-side probe policy ---------------------------------------------------------------------------------------

def _short_signal():
    return {"direction": "SHORT", "card_text": "  ACTIONABLE ADVICE:   SHORT\n",
            "kelly_sizing": {"recommended_position_usd": 200.0, "recommended_position_pct": 20.0, "max_dollar_risk": 20.0,
                             "account_risk_pct": 2.0, "quarter_size": 1.0, "half_size": 2.0, "full_size": 4.0,
                             "effective_leverage": 3}}


def _pl(mode="probe", proven=False, scale=0.5):
    return SimpleNamespace(settings={"shorts_mode": mode, "short_probe_scale": scale}, _short_edge_proven=lambda a: proven)


def test_unproven_shorts_are_probe_sized_once():
    sig = _short_signal()
    OmniKNNPipeline._apply_short_policy(_pl(), sig, "ETH")
    assert sig["kelly_sizing"]["recommended_position_usd"] == 100.0 and sig["kelly_sizing"]["max_dollar_risk"] == 10.0
    assert sig["short_probe"] is True and "SHORT PROBE" in sig["card_text"]
    OmniKNNPipeline._apply_short_policy(_pl(), sig, "ETH")               # idempotent: never halves twice
    assert sig["kelly_sizing"]["recommended_position_usd"] == 100.0


def test_short_policy_modes():
    proven = _short_signal()
    OmniKNNPipeline._apply_short_policy(_pl(proven=True), proven, "ETH")
    assert proven["kelly_sizing"]["recommended_position_usd"] == 200.0    # earned its full size

    normal = _short_signal()
    OmniKNNPipeline._apply_short_policy(_pl("normal"), normal, "ETH")
    assert normal["kelly_sizing"]["recommended_position_usd"] == 200.0

    off = _short_signal()
    OmniKNNPipeline._apply_short_policy(_pl("off"), off, "ETH")
    assert off["direction"] == "ABSTAIN" and off["status"] == "NO_TRADE" and off["raw_matlab_direction"] == "SHORT"

    long_sig = {"direction": "LONG", "kelly_sizing": {"recommended_position_usd": 200.0}}
    OmniKNNPipeline._apply_short_policy(_pl("off"), long_sig, "ETH")
    assert long_sig["direction"] == "LONG" and long_sig["kelly_sizing"]["recommended_position_usd"] == 200.0


# ---- gauge maths and position size ---------------------------------------------------------------------------------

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


def test_scoreboard_withholds_a_verdict_until_enough_independent_trades():
    recs = [_closed("ZZZ", "LONG", "2026-01-01", "2026-01-22", "WIN", 5.0),
            _closed("ZZZ", "LONG", "2026-01-05", "2026-01-26", "WIN", 4.0),          # overlaps the first: same window
            ]
    sb = build_scoreboard(recs)
    assert sb["closed"]["n"] == 2 and sb["closed"]["independent"] == 1
    assert sb["verdict"]["level"] == "too_early" and sb["verdict"]["needed_independent"] == MIN_INDEPENDENT


def test_independent_windows_merge_overlaps_per_asset():
    t = lambda a, s, e: {"asset_id": a, "date": s, "exit_date": e}
    assert independent_windows([t("A", "2026-01-01", "2026-01-22"), t("A", "2026-01-10", "2026-01-31"),
                                t("A", "2026-03-01", "2026-03-22"), t("B", "2026-01-01", "2026-01-22")]) == 3


def test_scoreboard_baselines_use_the_same_windows():
    # ZZZ has no price file, so the market move falls back to exit/entry: +5% in every window.
    recs = [_closed("ZZZ", "LONG", f"2026-0{m}-01", f"2026-0{m}-22", "WIN", 5.0) for m in range(1, 6)]
    recs += [_closed("ZZZ", "SHORT", "2026-07-01", "2026-07-22", "LOSS", -5.0)]
    sb = build_scoreboard(recs)
    assert sb["closed"]["n"] == 6 and sb["closed"]["wins"] == 5
    assert sb["baselines"]["always_long_win_pct"] == 100.0        # the market rose in every window
    assert sb["baselines"]["blind_same_mix_win_pct"] == pytest.approx(83.3, abs=0.1)
    assert sb["by_direction"]["short"]["market_moved_that_way_pct"] == 0.0
    assert sb["baselines"]["bar_pct"] == 100.0                    # a 5/6 win rate does not beat "always long" here


# ---- horizon in bars ------------------------------------------------------------------------------------------------

def _write_bars(path, dates, close=100.0, overrides=None):
    rows = ["Date,Open,High,Low,Close,Volume"]
    for d in dates:
        low, high = (overrides or {}).get(d, (close - 1, close + 1))
        rows.append(f"{d},{close},{high},{low},{close},1")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_horizon_is_21_bars_not_21_calendar_days():
    from core import horizon

    assert horizon.horizon_exit_date("BTC", "2026-09-22") == "2026-10-13"       # crypto trades every day
    assert horizon.horizon_exit_date("GOOGL", "2026-09-25") == "2026-10-26"     # Friday + 21 trading days
    assert horizon.horizon_exit_date("GOOGL", "2026-09-27") == "2026-10-26"     # a Sunday signal is Friday's bar
    assert horizon.forecast_dates("GOLD", "2026-09-25", 3) == ["2026-09-28", "2026-09-29", "2026-09-30"]
    assert horizon.forecast_dates("BTC", "2026-09-25", 2) == ["2026-09-26", "2026-09-27"]
    assert horizon.bars_elapsed("GOOGL", "2026-09-25", "2026-09-30") == 3
    assert horizon.bars_elapsed("BTC", "2026-09-25", "2026-09-30") == 5
    assert horizon.bars_elapsed("GOOGL", "2026-01-01", "2026-09-30") == 21      # capped at the horizon


def _pin_journal_today(monkeypatch, day):
    """The journal reads 'today' from datetime.now(timezone.utc); pin it so a test does not depend on the wall clock."""
    from datetime import datetime as real_datetime

    fixed = real_datetime.fromisoformat(f"{day}T12:00:00+00:00")

    class _PinnedDatetime(real_datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed.astimezone(tz) if tz is not None else fixed.replace(tzinfo=None)

    monkeypatch.setattr(journal_mod, "datetime", _PinnedDatetime)


def test_equity_trade_is_held_to_the_21st_bar(journal, tmp_path, monkeypatch):
    import numpy as np

    def bdays(a, b):
        return [str(d) for d in np.arange(np.datetime64(a), np.datetime64(b) + 1) if np.is_busday(d)]

    rec = _trade("GOOGL", "LONG", "2026-09-25", entry=100.0, tp=130.0, sl=80.0, exit_date="2026-10-16")  # calendar +21
    journal.log_signal(rec)
    _pin_journal_today(monkeypatch, "2026-10-21")                               # bar 18 of 21: still open
    _write_bars(tmp_path / "GOOGL_1d.csv", bdays("2026-09-25", "2026-10-20"))
    out = journal.get_enriched_records(limit=None, live_prices={"GOOGL": 100.0}, filter_type="all")
    assert [r["outcome"] for r in out["records"]] == ["ACTIVE"]                # the old rule closed it at 10-16
    assert out["records"][0]["exit_date"] == "2026-10-26"

    _pin_journal_today(monkeypatch, "2026-10-29")                               # past the bar-21 exit
    _write_bars(tmp_path / "GOOGL_1d.csv", bdays("2026-09-25", "2026-10-28"))
    closed = journal.get_enriched_records(limit=None, live_prices={"GOOGL": 100.0}, filter_type="closed")["records"]
    assert len(closed) == 1 and closed[0]["exit_date"] == "2026-10-26"


def test_signal_dated_on_a_weekend_checks_the_first_trading_day(journal, tmp_path):
    journal.log_signal(_trade("GOOGL", "LONG", "2026-09-27", entry=100.0, tp=130.0, sl=95.0))
    _write_bars(tmp_path / "GOOGL_1d.csv", ["2026-09-25", "2026-09-28", "2026-09-29"],
                overrides={"2026-09-28": (90.0, 101.0)})                       # Monday's low breaches the stop
    out = journal.get_enriched_records(limit=None, live_prices={"GOOGL": 100.0}, filter_type="closed")["records"]
    assert len(out) == 1 and out[0]["outcome"] == "LOSS" and out[0]["exit_date"] == "2026-09-28"


# ---- holidays and crypto price gaps ----------------------------------------------------------------------------------

def test_horizon_skips_exchange_holidays():
    from core import horizon

    # 2026-09-07 (Labor Day) and 2026-11-26 (Thanksgiving) are not bars; 21 trading days after Fri 2026-11-20 is
    # 12-21 without the two holidays in between (Thanksgiving) -> one day later than a plain weekday count.
    assert horizon.horizon_exit_date("GOOGL", "2026-08-31") == "2026-09-30"      # Labor Day inside the window (09-29 without it)
    assert horizon.horizon_exit_date("GOOGL", "2026-11-20") == "2026-12-22"      # Thanksgiving + Christmas eve window
    assert horizon.horizon_exit_date("BTC", "2026-08-31") == "2026-09-21"        # crypto trades through holidays
    dates = horizon.forecast_dates("SP500", "2026-09-04", 2)
    assert dates == ["2026-09-08", "2026-09-09"]                                 # 09-07 is skipped
    assert horizon.bars_elapsed("SP500", "2026-09-04", "2026-09-09") == 2        # Fri 09-04 and Tue 09-08; Mon 09-07 is a holiday


def test_a_missing_crypto_bar_is_filled_from_the_exchange_file(journal, tmp_path):
    # Yahoo-style file is missing 2026-09-29 (as BTC_1d.csv and ETH_1d.csv really were); the exchange file has it,
    # and its stop-level low is the bar that should close this short.
    yahoo = ["Date,Open,High,Low,Close,Volume"] + [f"2026-09-{d:02d} 00:00:00+00:00,100,101,99,100,1" for d in (26, 27, 28, 30)]
    (tmp_path / "BTC_1d.csv").write_text("\n".join(yahoo) + "\n", encoding="utf-8")
    exch = ["OpenTime,Open,High,Low,Close,Volume"] + [
        f"{d:02d}-Sep-2026,100,{high},99,100,1" for d, high in ((26, 101), (27, 101), (28, 101), (29, 120), (30, 101))]
    (tmp_path / "BTCUSDT_1d.csv").write_text("\n".join(exch) + "\n", encoding="utf-8")
    journal.log_signal(_trade("BTC", "SHORT", "2026-09-26", entry=100.0, tp=80.0, sl=110.0, exit_date="2026-10-17"))
    out = journal.get_enriched_records(limit=None, live_prices={"BTC": 100.0}, filter_type="closed")["records"]
    assert len(out) == 1 and out[0]["outcome"] == "LOSS" and out[0]["exit_date"] == "2026-09-29"   # the missing bar's high hit the stop

    df = TradeJournal._load_prices("BTC")
    assert list(df["_DateStr"]) == ["2026-09-26", "2026-09-27", "2026-09-28", "2026-09-29", "2026-09-30"]


def test_exchange_file_alone_is_readable_when_the_primary_is_missing(journal, tmp_path):
    exch = ["OpenTime,Open,High,Low,Close,Volume", "29-Sep-2026,100,101,99,100,1", "30-Sep-2026,100,101,99,100,1"]
    (tmp_path / "BTCUSDT_1d.csv").write_text("\n".join(exch) + "\n", encoding="utf-8")
    assert list(TradeJournal._load_prices("BTC")["_DateStr"]) == ["2026-09-29", "2026-09-30"]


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


def test_a_bar_that_touches_both_target_and_stop_is_booked_as_a_loss(journal, tmp_path):
    _bars(tmp_path, [("2026-09-20", 100, 101, 99, 100), ("2026-09-21", 100, 112, 94, 105)])   # TP 110 and SL 95 both hit
    journal.log_signal(_trade("ETH", "LONG", "2026-09-20", entry=100.0, tp=110.0, sl=95.0))
    rec = journal.get_enriched_records(limit=None, live_prices={}, asset_id="ETH")["records"][0]
    assert rec["outcome"] == "LOSS" and rec["exit_price"] == 95.0


def test_a_stop_that_gaps_is_filled_at_the_open_not_at_the_stop(journal, tmp_path):
    _bars(tmp_path, [("2026-09-20", 100, 101, 99, 100), ("2026-09-21", 90, 92, 88, 91)])     # opens below SL 95
    journal.log_signal(_trade("ETH", "LONG", "2026-09-20", entry=100.0, tp=110.0, sl=95.0))
    rec = journal.get_enriched_records(limit=None, live_prices={}, asset_id="ETH")["records"][0]
    assert rec["outcome"] == "LOSS" and rec["exit_price"] == 90.0 and rec["pnl_pct"] == -10.0


# ---- trading costs ---------------------------------------------------------------------------------------------------

def test_round_trip_cost_model():
    from core import trade_costs

    c = {"fee_pct_per_side": 0.05, "slippage_pct_per_side": 0.03, "daily_funding_pct": 0.03}
    assert trade_costs.round_trip_pct("LONG", 10, c) == pytest.approx(0.16 + 0.30)
    assert trade_costs.round_trip_pct("SHORT", 10, c) == pytest.approx(0.16)      # a short is never credited funding
    assert trade_costs.days_between("2026-09-01", "2026-09-22") == 21


def test_realised_pnl_is_net_of_costs_and_a_hair_of_profit_is_a_loss(journal, tmp_path, monkeypatch):
    from core import trade_costs

    monkeypatch.setattr(trade_costs, "OVERRIDE", {"fee_pct_per_side": 0.05, "slippage_pct_per_side": 0.03, "daily_funding_pct": 0.03})
    # 21 days later the price is +0.20% above entry: gross win, but costs are 0.16% + 21 x 0.03% funding = 0.79%
    rows = [("2026-09-01", 100, 100.5, 99.5, 100)] + [(f"2026-09-{d:02d}", 100, 100.5, 99.5, 100.2) for d in range(2, 23)]
    _bars(tmp_path, rows)
    journal.log_signal(_trade("ETH", "LONG", "2026-09-01", entry=100.0, tp=110.0, sl=90.0, exit_date="2026-09-22"))
    rec = journal.get_enriched_records(limit=None, live_prices={}, asset_id="ETH")["records"][0]
    assert rec["gross_pnl_pct"] == 0.2 and rec["cost_pct"] == pytest.approx(0.79, abs=0.01)
    assert rec["pnl_pct"] == pytest.approx(-0.59, abs=0.01) and rec["outcome"] == "LOSS"


def test_todays_bar_touching_both_levels_is_not_booked_as_a_win(journal, tmp_path):
    from datetime import datetime, timedelta, timezone

    today = datetime.now(timezone.utc).date()
    prev = today - timedelta(days=1)
    # LONG 100, TP 110, SL 95. Today's bar ranged 94..112 (both levels), the live price is 109, so the tick filter would
    # discard the stop hit; the trade must stay open instead of being booked as a win at 110.
    _bars(tmp_path, [(prev.isoformat(), 100, 101, 99, 100), (today.isoformat(), 100, 112, 94, 109)])
    journal.log_signal(_trade("ETH", "LONG", prev.isoformat(), entry=100.0, tp=110.0, sl=95.0))
    rec = journal.get_enriched_records(limit=None, live_prices={"ETH": 109.0}, asset_id="ETH")["records"][0]
    assert rec["outcome"] == "ACTIVE"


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


def test_swap_advice_handles_the_real_card_spacing():
    from core.pipeline import swap_advice
    card = "x\n  ACTIONABLE ADVICE:   SHORT ▼\n  y"                       # MATLAB pads the colon with three spaces
    out = swap_advice(card, "SHORT", "ABSTAIN (Shorts Off)")
    assert "ACTIONABLE ADVICE:   ABSTAIN (Shorts Off) ▼" in out or "ACTIONABLE ADVICE:   ABSTAIN (Shorts Off)" in out
    assert "SHORT" not in out.split("ACTIONABLE ADVICE:")[1].split("\n")[0]
    assert swap_advice("ACTIONABLE ADVICE: LONG", "LONG", "ABSTAIN (Below 200d SMA)") == "ACTIONABLE ADVICE: ABSTAIN (Below 200d SMA)"
    assert swap_advice(card, "LONG", "ABSTAIN") == card                   # other direction: unchanged


def test_override_card_rewrites_advice_reason_and_status_together():
    """GOLD 2026-10-26: the trend filter rewrote only the advice word, so the card read "ABSTAIN (Below 200d SMA) ▲" above
    "Meets all risk management ..." and "STATUS: MARGINAL"."""
    from core.pipeline import override_card
    card = ("  ACTIONABLE ADVICE:   LONG ▲\n  Advice Reason:       Meets all risk management and trend alignment parameters.\n"
            "  Entry Price:     $4,033.80\n  STATUS:          MARGINAL — Risk/reward is acceptable but not ideal\n")
    out = override_card(card, "LONG", "ABSTAIN (Below 200d SMA)", "TREND FILTER: below the 200-day average.")
    assert "ACTIONABLE ADVICE:   ABSTAIN (Below 200d SMA) ⊘" in out and "▲" not in out
    assert "Advice Reason:       TREND FILTER: below the 200-day average. (MATLAB's call: LONG)" in out
    assert "STATUS:          NO TRADE — TREND FILTER: below the 200-day average." in out
    assert "Meets all" not in out and "MARGINAL" not in out and "$4,033.80" in out
    assert override_card(card, "SHORT", "ABSTAIN (Shorts Off)", "x") == card   # other direction: unchanged


def test_shorts_off_card_and_reason_agree():
    off = _short_signal()
    off["card_text"] = "  ACTIONABLE ADVICE:   SHORT ▼\n  Advice Reason:       ok\n  STATUS:          GOOD TRADE\n"
    OmniKNNPipeline._apply_short_policy(_pl("off"), off, "ETH")
    assert off["actionable_reason"].startswith("SHORTS OFF") and off["status_badge"] == "ABSTAIN (Shorts Off)"
    assert "ABSTAIN (Shorts Off) ⊘" in off["card_text"] and "GOOD TRADE" not in off["card_text"]


def test_trend_filter_uses_the_closed_bar_side_and_says_why(monkeypatch):
    from core import pipeline as pl
    monkeypatch.setattr(pl.trend_sizing, "trend_side",
                        lambda a: {"side": -1, "dist_pct": -11.6, "sma": 4563.2, "close": 4033.8, "date": "2026-10-23"})
    sig = {"direction": "LONG", "card_text": "  ACTIONABLE ADVICE:   LONG ▲\n  Advice Reason:       ok\n"}
    OmniKNNPipeline._apply_trend_filter(SimpleNamespace(settings={"trend_filter_enabled": True}), sig, "GOLD")
    assert sig["direction"] == "ABSTAIN" and sig["raw_matlab_direction"] == "LONG"
    assert "11.6% below its 200-day average" in sig["actionable_reason"] and "(2026-10-23)" in sig["actionable_reason"]
    above = {"direction": "LONG", "card_text": ""}
    monkeypatch.setattr(pl.trend_sizing, "trend_side", lambda a: {"side": 1, "dist_pct": 3.0, "sma": 1.0, "close": 1.03, "date": "d"})
    OmniKNNPipeline._apply_trend_filter(SimpleNamespace(settings={"trend_filter_enabled": True}), above, "GOLD")
    assert above["direction"] == "LONG"
    OmniKNNPipeline._apply_trend_filter(SimpleNamespace(settings={}), sig, "GOLD")   # off by default: no-op


def test_price_levels_keep_fx_precision():
    from core.pipeline import round_price
    assert round_price(1.118623) == 1.11862          # EUR_USD: round(x, 2) made it 1.12
    assert round_price(157.39412) == 157.394
    assert round_price(4381.2634) == 4381.26 and round_price(80296.0123) == 80296.01
    assert round_price(0) == 0.0 and round_price(None) == 0.0


def test_conformal_reading_scores_the_cards_closed_bar_and_never_changes_the_call():
    """2026-10-19 bug: the reading re-scored today's still-forming bar. Since 2026-10-23 it is information only (gate removed)."""
    import numpy as np
    from core.analog_engine import AnalogEngine
    from core.pipeline import OmniKNNPipeline
    eng = AnalogEngine()
    p, d, df = eng._load_price_data("GOLD")
    n = len(p) - 1                                                      # pretend the last bar is still forming
    want = eng.compute_analogs_for_date(prices=p[:n], dates=d[:n], target_idx=n - 1, lookback=28, forecast_len=21, n_top=10,
                                        include_trajectories=False, engine_mode="pca_cluster", highs=df["High"].values[:n],
                                        lows=df["Low"].values[:n], volumes=df["Volume"].values[:n], asset_id="GOLD")
    sig = {"direction": "LONG", "status": "ACTIVE_TRADE", "feature_date": str(d[n - 1]), "card_text": "  ACTIONABLE ADVICE:   LONG\n"}
    OmniKNNPipeline._annotate_conformal(SimpleNamespace(), sig, "GOLD")
    assert sig["conformal_bar_date"] == str(d[n - 1])
    assert abs(sig["conformal_nonconformity"] - round(float(want["conformal_nonconformity"]), 3)) < 1e-9
    assert sig["conformal_in_distribution"] == want["conformal_in_distribution"]
    assert sig["direction"] == "LONG" and sig["status"] == "ACTIVE_TRADE"          # never gated, in or out of distribution
