"""The card's position size: margin as % of capital (Settings, crypto separately), shown on the card, in Discord, and used by the
journal's dollar P&L."""

from core import pipeline as pl
from core.journal import TradeJournal
from core.notifier import SignalNotifier


def _pipe(**settings):
    p = pl.OmniKNNPipeline.__new__(pl.OmniKNNPipeline)
    p.settings = {"capital": 1000.0, "margin_pct_per_trade": 30.0, "crypto_margin_pct_per_trade": 10.0,
                  "trend_sizing_enabled": False, **settings}
    return p


def test_rule_from_settings_when_the_signal_file_has_none():
    p = _pipe()
    eq = p._position_size("SP500", {}, "LONG", 4, tp_pct=3.0, sl_pct=2.0)
    assert eq["margin_pct"] == 30.0 and eq["notional_pct"] == 120.0 and eq["margin_usd"] == 30.0      # dollars on the asset's own $100 (capital_per_asset, 2026-11-21)
    assert eq["loss_at_stop_pct"] == -2.4 and eq["gain_at_tp_pct"] == 3.6   # 30% x 4x x 2% / 3%
    btc = p._position_size("BTC", {}, "SHORT", 2, tp_pct=5.0, sl_pct=8.0)
    assert btc["crypto"] and btc["margin_pct"] == 10.0 and btc["margin_usd"] == 10.0 and btc["notional_pct"] == 20.0
    assert p._position_size("BTC", {}, "ABSTAIN", 4, 5.0, 5.0) is None


def test_matlab_numbers_win_and_a_loss_never_exceeds_the_margin():
    p = _pipe()
    s = {"position_margin_pct": 10.0, "position_is_crypto": True, "position_loss_at_sl_pct": -3.9, "position_gain_at_tp_pct": 1.7}
    got = p._position_size("ETH", s, "LONG", 4, tp_pct=99.0, sl_pct=99.0)
    assert got["loss_at_stop_pct"] == -3.9 and got["gain_at_tp_pct"] == 1.7
    wide = p._position_size("NVDA", {}, "LONG", 4, tp_pct=5.0, sl_pct=40.0)      # 4x a 40% stop would be -160% of the margin
    assert wide["loss_at_stop_pct"] == -30.0


def test_short_probe_scales_the_position_and_says_so_on_the_card(monkeypatch):
    p = _pipe(shorts_mode="probe", short_probe_scale=0.5)
    monkeypatch.setattr(pl.OmniKNNPipeline, "_short_edge_proven", lambda self, a: False)
    sig = {"direction": "SHORT", "card_text": "card", "kelly_sizing": {"recommended_position_usd": 50.0},
           "position_size": p._position_size("SP500", {}, "SHORT", 4, 3.0, 2.0)}
    p._apply_short_policy(sig, "SP500")
    assert sig["position_size"]["margin_pct"] == 15.0 and sig["position_size"]["margin_usd"] == 15.0
    assert "margin 15% of capital" in sig["card_text"]
    p._apply_short_policy(sig, "SP500")                                          # idempotent
    assert sig["position_size"]["margin_pct"] == 15.0


def test_journal_dollars_follow_the_card_size():
    rec = {"position_size": {"margin_usd": 300.0, "leverage": 4}, "kelly_sizing": {"recommended_position_usd": 50.0, "effective_leverage": 4}}
    assert TradeJournal._position_notional(rec) == 1200.0
    assert TradeJournal._has_recorded_size(rec)
    old = {"kelly_sizing": {"recommended_position_usd": 50.0, "effective_leverage": 4}}   # logged before 2026-10-12
    assert TradeJournal._position_notional(old) == 200.0


def test_discord_card_shows_the_percentage(monkeypatch):
    n = SignalNotifier(webhook_url="https://example.invalid/hook")
    sent = []
    monkeypatch.setattr(n, "_targets", lambda purposes: [{"name": "t", "webhook_url": "https://example.invalid/hook", "purposes": purposes}])
    monkeypatch.setattr(n, "_post_embed", lambda url, payload, files, label: sent.append(payload) or {"success": True})
    sig = {"asset_id": "ETH", "direction": "LONG", "status": "ACTIVE_TRADE", "entry_price": 2500.0, "take_profit": 2625.0,
           "stop_loss": 2400.0, "risk_reward": 1.25, "date": "2026-10-12", "card_text": "",
           "position_size": {"margin_pct": 10.0, "notional_pct": 40.0, "leverage": 4.0, "loss_at_stop_pct": -1.6,
                             "gain_at_tp_pct": 2.0, "rule": "30% per trade, 10% for crypto"}}
    n.send_discord_signal(sig)
    fields = [f for p in sent for e in p.get("embeds", []) for f in e.get("fields", [])]
    size = [f for f in fields if f["name"].startswith("💼 Position Size")]
    assert size and "`10%` ($100.00) of capital" in size[0]["value"] and "-1.6%" in size[0]["value"]
    # % of capital with its dollars on the $1,000 capital next to it (user 2026-11-17; was % only since 2026-10-12)
    assert "$1,000.00" in size[0]["name"]
