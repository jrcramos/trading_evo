"""
A NETWORK strategy (2026-12-11: the Retrain trains networks and evolved strategies and keeps the best) must trade through the app
exactly as an evolved one: today's reading, the trade card and its order, the Discord post, and the journal's exits, ADD / REDUCE
and partial closes, each naming the kind of strategy. The network here is built so that its score IS input `a`
(GELU(a) - GELU(-a) = a), so the positions it reads are known exactly. Temporary folders only.
"""

import json

import numpy as np
import pandas as pd
import pytest

from core import evo_strategy as evo
from tests.test_evo_strategy import _journal_with_trade

CHANNELS = [{"name": "All", "webhook_url": "https://discord.com/api/webhooks/1/all", "purposes": ["all_signals", "active_signals"],
             "enabled": True},
            {"name": "Closed", "webhook_url": "https://discord.com/api/webhooks/3/closed", "purposes": ["closed_trades"], "enabled": True}]


def _posted_payloads(send):
    """What the notifier would post to Discord (nothing leaves the machine): every payload, json or multipart."""
    from unittest import mock

    from core.notifier import SignalNotifier
    out = []

    class _Resp:
        status_code = 204
        text = ""

    def fake_post(url, **kw):
        out.append(kw.get("json") if kw.get("json") is not None else json.loads((kw.get("data") or {}).get("payload_json", "{}")))
        return _Resp()

    with mock.patch("core.notifier.requests.post", fake_post):
        send(SignalNotifier(channels=CHANNELS))
    assert out, "nothing was posted"
    return out


def _network_strategy(**over):
    """Raw score = a exactly; dead-band 0, gain 1, lev 1, no smoothing: position = a (capped at 4)."""
    net = {"W1": [[1.0, -1.0], [0.0, 0.0]], "b1": [0.0, 0.0], "W2": [1.0, -1.0], "b": 0.0}
    s = {"asset": "GOLD", "kind": "network", "candidate": "nn mlp_all_d80 avg_all", "feature_names": ["a", "b"], "emax": 4.0,
         "lev": 1.0, "max_leverage": 4.0, "mu": [0.0, 0.0], "sd": [1.0, 1.0], "good": [True, True], "passes_fair_bar": True,
         "members": [{"net": net, "effect": [1.0, 0.0], "dead_band": 0.0, "gain": 1.0, "smoothing": 0.0}]}
    s.update(over)
    return s


def test_the_network_reads_its_input_exactly():
    a = np.array([2.0, 0.5, -1.25, 0.0, 6.0])
    f = pd.DataFrame({"a": a, "b": np.zeros(5)})
    out = evo.positions(_network_strategy(), f)
    z = np.clip(a, -5, 5)                                                       # inputs are clipped at 5 sd
    assert np.allclose(out["score"], z, atol=1e-12) and np.allclose(out["position"], np.clip(z, -4, 4), atol=1e-12)
    assert evo.kind_of(_network_strategy()) == "network" and evo.strategy_label(_network_strategy()) == "network strategy"
    lin = {"asset": "X", "kind": "network", "w": [1.0], "bias": 0.0}           # a linear network: ordinary members, still a network
    assert evo.kind_of(lin) == "network" and evo.kind_of({"w": [1.0], "bias": 0.0}) == "evolved"
    assert evo.strategy_label({"position": 1.0}) == "evolved strategy"         # a reading made before the networks
    assert evo.strategy_label(None) == "strategy"


def _today_reading(tmp_path, monkeypatch, a_values, days):
    """The app's own reading of the network strategy (core/evo_strategy.compute) on a frame where input a = the positions wanted."""
    monkeypatch.setattr(evo, "STRATEGY_DIR", tmp_path)
    (tmp_path / "GOLD.json").write_text(json.dumps(_network_strategy()), encoding="utf-8")
    frame = pd.DataFrame({"a": a_values, "b": [0.0] * len(a_values)}, index=list(days))
    monkeypatch.setattr(evo, "feature_frame", lambda asset, settings: frame)
    nxt = (pd.Timestamp(days[-1]) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    return evo.compute("GOLD", settings={}, today=nxt)


def test_reading_card_and_post_name_the_network(tmp_path, monkeypatch):
    days = pd.bdate_range("2026-11-02", periods=4).strftime("%Y-%m-%d")
    r = _today_reading(tmp_path, monkeypatch, [0.0, 1.0, 1.0, 1.5], days)
    assert r["strategy_kind"] == "network" and r["strategy_candidate"] == "nn mlp_all_d80 avg_all"
    assert r["direction"] == "LONG" and r["position"] == pytest.approx(1.5) and r["previous_position"] == pytest.approx(1.0)
    assert r["drivers"]["network"] and r["drivers"]["top"][0]["input"] == "a"
    assert abs(r["drivers"]["score"] - (r["drivers"]["lean"] + sum(x["part"] for x in r["drivers"]["top"]))) < 1e-4

    sz = evo.sizing(r["position"], 4000.0, 1, 1000.0, r["previous_position"])
    txt = evo.card_text("GOLD", days[-1], 4000.0, r, sz, None)
    assert "[trade module: NETWORK STRATEGY]" in txt and "Network strategy for GOLD after the close of" in txt
    assert "ACTIONABLE ADVICE:   LONG" in txt and "ADD" in txt                  # 1.0x -> 1.5x of the share: an ADD

    # the pipeline's card from the saved reading, then the Discord post
    from core import pipeline as pl

    class J:
        def find_open_position(self, *a, **k):
            return None

        def get_records(self, limit=None):
            return []

        def strategy_closes(self, *a, **k):
            return []

    p = pl.TradingPipeline.__new__(pl.TradingPipeline)
    p.settings = {"capital": 1000.0, "trade_module": "evo"}
    p.journal = J()
    monkeypatch.setattr(evo, "reading", lambda asset: r)
    sig = {"asset_id": "GOLD", "date": days[-1], "feature_date": days[-1], "direction": "LONG", "entry_price": 4000.0,
           "take_profit": 0.0, "stop_loss": 0.0, "card_text": txt}
    p._apply_evo_module(sig, "GOLD")
    assert sig["direction"] == "LONG" and sig["engine"] == "Network strategy (per asset)"
    assert sig["actionable_reason"].startswith("Network strategy reads LONG")
    assert sig["evo_strategy"]["strategy_kind"] == "network" and sig["position_size"]["rule"].startswith("network strategy")
    assert sig["evo_strategy"]["today"]["code"] == "resize"

    emb = json.dumps(_posted_payloads(lambda n: n.send_discord_signal(sig)))
    assert "Network Strategy" in emb and "Evolved Strategy" not in emb and "one strategy per asset, evolved or network" in emb


def test_journal_reduce_partial_close_and_exit_follow_the_network(tmp_path, monkeypatch):
    """A trade opened at 2.0x by the network: the network reads 0.5x (REDUCE: 75% closed as its own row), then flat (the rest
    closes at that close). The rows name the network."""
    closes = [100.0, 110.0, 120.0, 90.0, 95.0]
    j, days = _journal_with_trade(tmp_path, monkeypatch, closes)
    with j._get_connection() as conn:          # the trade as the network's card opened it: 2.0x of a $100 share
        conn.execute("UPDATE signals SET extra_json = json_set(extra_json, '$.evo_strategy.position', 2.0, "
                     "'$.evo_strategy.strategy_kind', 'network', '$.position_size', json(?)) WHERE id = 't1';",
                     (json.dumps({"margin_usd": 100.0, "leverage": 2.0, "notional_pct": 200.0}),))
        conn.commit()
    monkeypatch.setattr("core.trade_costs.round_trip_pct", lambda *a, **k: 0.0)

    sdir = tmp_path / "models"
    sdir.mkdir()
    r = _today_reading(sdir, monkeypatch, [2.0, 0.5, 0.5, 0.5, 0.5], days)     # the network's own reading of these bars
    sid = r["strategy_id"]
    with j._get_connection() as conn:          # opened by this very strategy file
        conn.execute("UPDATE signals SET extra_json = json_set(extra_json, '$.evo_strategy.strategy_id', ?) WHERE id = 't1';", (sid,))
        conn.commit()
    r = {**r, "bar_date": days[-1], "position": 0.5, "direction": "LONG"}
    monkeypatch.setattr(evo, "reading", lambda a: r)
    j.reconcile_and_persist_trades(live_prices={})
    rows = {x["id"]: x for x in j.get_records(limit=None)}
    part = rows[f"t1__reduce_{days[1]}"]
    assert part["exit_reason"] == "strategy_reduce" and part["closed_fraction_pct"] == 75.0
    assert part["pnl_pct"] == pytest.approx(10.0) and part["dollar_pnl"] == pytest.approx(15.0)
    assert part["exit_strategy"] == "network strategy"

    # the network goes flat on days[3]: the rest of the trade ($50 at 100) closes at 90
    r2 = _today_reading(sdir, monkeypatch, [2.0, 0.5, 0.5, 0.0, 0.0], days)
    monkeypatch.setattr(evo, "reading", lambda a: {**r2, "bar_date": days[-1]})
    j.reconcile_and_persist_trades(live_prices={})
    t = {x["id"]: x for x in j.get_records(limit=None)}["t1"]
    assert t["exit_reason"] == "strategy_flat" and t["exit_date"] == days[3] and t["dollar_pnl"] == pytest.approx(-5.0)
    assert t["exit_strategy"] == "network strategy"

    post = json.dumps(_posted_payloads(lambda n: n.send_trade_closure_alert(part)))
    assert "STRATEGY REDUCED" in post and "The network strategy for" in post
    post = json.dumps(_posted_payloads(lambda n: n.send_trade_closure_alert(t)))
    assert "STRATEGY WENT FLAT" in post and "The network strategy for" in post


def test_a_reading_from_the_replaced_strategy_takes_no_trade(tmp_path, monkeypatch):
    """After a Retrain replaces the file, the saved reading is still the old strategy's until the asset is run: the card must not
    trade on it or show it as the new strategy's, and says to run the asset. A run reads the new file and the card trades again."""
    from core import pipeline as pl

    days = pd.bdate_range("2026-11-02", periods=4).strftime("%Y-%m-%d")
    r = _today_reading(tmp_path, monkeypatch, [0.0, 1.0, 1.0, 1.5], days)        # made by the file in tmp_path

    class J:
        def find_open_position(self, *a, **k):
            return None

        def get_records(self, limit=None):
            return []

        def strategy_closes(self, *a, **k):
            return []

    p = pl.TradingPipeline.__new__(pl.TradingPipeline)
    p.settings = {"capital": 1000.0, "trade_module": "evo"}
    p.journal = J()

    def card(reading):
        monkeypatch.setattr(evo, "reading", lambda asset: reading)
        sig = {"asset_id": "GOLD", "date": days[-1], "feature_date": days[-1], "direction": "ABSTAIN", "entry_price": 4000.0,
               "take_profit": 0.0, "stop_loss": 0.0}
        p._apply_evo_module(sig, "GOLD")
        return sig

    assert card(r)["direction"] == "LONG"                                        # the file's own reading trades
    old = {**r, "strategy_id": "0123456789ab", "strategy_kind": None, "position": -2.0, "direction": "SHORT"}
    sig = card(old)
    assert sig["direction"] == "ABSTAIN" and sig["status"] == "NO_TRADE" and sig["position_size"] is None
    assert "before its last Retrain" in sig["evo_strategy"]["problem"] and "run the asset" in sig["actionable_reason"]
    assert "SHORT" not in sig["card_text"].split("ACTIONABLE ADVICE:")[-1].splitlines()[0]
    legacy = {k: v for k, v in r.items() if k != "strategy_id"}                 # readings without a fingerprint are not judged
    assert card(legacy)["direction"] == "LONG"


def test_strategies_tab_and_chart_do_not_show_the_replaced_strategys_reading(tmp_path, monkeypatch):
    from core import evo_explain

    days = pd.bdate_range("2026-11-02", periods=8).strftime("%Y-%m-%d")
    r = _today_reading(tmp_path, monkeypatch, [0.0, 1.0, 1.0, 1.5, 1.5, 1.0, -0.5, -1.0], days)
    assert evo.reading_is_current("GOLD", r) and evo.reading_is_current("GOLD", None)
    old = {**r, "strategy_id": "0123456789ab"}
    assert not evo.reading_is_current("GOLD", old)

    monkeypatch.setattr(evo, "reading", lambda asset: old)
    e = evo_explain.explain("GOLD")
    assert e["structure"]["kind"] == "network"                                   # the new file is shown...
    assert e["reading"] is None and e["history"] is None and e["drivers"] is None  # ...without the old file's reading
    assert "before its last Retrain" in e["reading_note"]
    assert evo.chart_png("GOLD") is None

    monkeypatch.setattr(evo, "reading", lambda asset: r)
    e = evo_explain.explain("GOLD")
    assert e["reading"]["direction"] == "SHORT" and e["reading_note"] is None


def test_first_card_after_a_retrain_starts_from_what_was_published(tmp_path, monkeypatch):
    """The first reading of a new strategy file: the bar before was published by the old file (SHORT 1.36x, held and closed by the
    flip), while the new file's recomputed history says LONG 1.55x. Today's order must be CLOSE the SHORT, then OPEN the LONG, not
    ADD to a LONG the user never held. From the second reading on, the new file's own published bar is the reference again."""
    from core import pipeline as pl

    days = pd.bdate_range("2026-11-02", periods=4).strftime("%Y-%m-%d")
    r = _today_reading(tmp_path, monkeypatch, [0.0, 1.0, 1.55, 1.61], days)
    assert r["previous_position"] == pytest.approx(1.55)

    class J:
        def find_open_position(self, *a, **k):
            return None

        def get_records(self, limit=None):
            return []

        def strategy_closes(self, *a, **k):
            return []

    p = pl.TradingPipeline.__new__(pl.TradingPipeline)
    p.settings = {"capital": 1000.0, "trade_module": "evo"}
    p.journal = J()

    def today(reading):
        monkeypatch.setattr(evo, "reading", lambda asset: reading)
        sig = {"asset_id": "GOLD", "date": days[-1], "feature_date": days[-1], "direction": "ABSTAIN", "entry_price": 4000.0,
               "take_profit": 0.0, "stop_loss": 0.0}
        p._apply_evo_module(sig, "GOLD")
        return sig["evo_strategy"]["today"]

    first = {**r, "published": {"dates": [days[-2], days[-1]], "position": [-1.36, 1.61], "strategy_id": ["0123456789ab", r["strategy_id"]]}}
    t = today(first)
    assert t["code"] == "flip" and "CLOSE your whole SHORT" in t["text"] and "OPEN a LONG" in t["text"]
    second = {**r, "published": {"dates": [days[-2], days[-1]], "position": [1.55, 1.61], "strategy_id": [r["strategy_id"]] * 2}}
    assert today(second)["code"] in ("resize", "hold")
