"""
Unit and integration tests for SignalNotifier.
Tests color coding, embed schema, error handling, and payload construction.
"""

from pathlib import Path
import sys
import pytest
from unittest.mock import patch, MagicMock

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import json
from core.notifier import SignalNotifier, COLOR_LONG, COLOR_SHORT, COLOR_ABSTAIN


def _extract_payload(kwargs):
    if "json" in kwargs and kwargs["json"] is not None:
        return kwargs["json"]
    if "data" in kwargs and "payload_json" in kwargs["data"]:
        return json.loads(kwargs["data"]["payload_json"])
    raise KeyError("Neither json nor payload_json found in requests.post call args")


def test_notifier_init_defaults():
    notifier = SignalNotifier()
    assert notifier.webhook_url is None
    assert notifier.active_signals_webhook_url is None
    assert notifier.bot_name == "OmniKNN Trading Hub"
    assert "btc.png" in notifier.avatar_url


def test_notifier_no_url_returns_error():
    notifier = SignalNotifier()
    res = notifier.send_discord_signal({"direction": "LONG", "asset_id": "BTC"})
    assert res["success"] is False
    assert "No Discord webhook URL" in res["error"]


def test_notifier_long_signal_embed_formatting():
    notifier = SignalNotifier(webhook_url="https://discord.com/api/webhooks/dummy/123")
    signal_data = {
        "direction": "LONG",
        "asset_id": "BTC",
        "asset_name": "Bitcoin",
        "date": "2026-09-10",
        "entry_price": 77054.07,
        "take_profit": 79569.06,
        "stop_loss": 72183.66,
        "tp_pct": 3.3,
        "sl_pct": 6.3,
        "risk_reward": 0.52,
        "confidence": 88.9,
        "abstention_threshold": 0.60,
        "regime_name": "HIGH VOLATILITY",
        "agreement_models": "14/21",
        "agreement_pct": 66.7,
        "status": "ACTIVE_TRADE_FOUND",
        "exit_date": "2026-10-01",
        "kelly_sizing": {
            "recommended_position_usd": 168.60,
            "recommended_position_pct": 16.9,
            "max_dollar_risk": 20.00,
            "account_risk_pct": 2.0,
            "effective_leverage": 4.0
        },
        "position_size": {"margin_pct": 10.0, "notional_pct": 40.0, "leverage": 4.0, "loss_at_stop_pct": -3.2,
                          "gain_at_tp_pct": 1.6, "rule": "30% per trade, 10% for crypto"},
    }

    with patch("requests.post") as mock_post:
        mock_resp = MagicMock()
        mock_resp.status_code = 204
        mock_post.return_value = mock_resp

        res = notifier.send_discord_signal(signal_data)
        assert res["success"] is True
        assert res["status_code"] == 204

        mock_post.assert_called_once()
        args, kwargs = mock_post.call_args
        payload = _extract_payload(kwargs)
        assert payload["username"] == "OmniKNN Trading Hub"
        embed = payload["embeds"][0]
        assert embed["color"] == COLOR_LONG
        assert "BTC" in embed["title"]
        assert "LONG" in embed["fields"][0]["value"]
        assert len(embed["fields"]) >= 4  # includes the position size
        size = [f for f in embed["fields"] if f["name"].startswith("💼 Position Size")]
        assert size and "`10%` ($100.00) of capital" in size[0]["value"]           # % of capital with its dollars on $1,000


def test_notifier_short_signal_color():
    notifier = SignalNotifier(webhook_url="https://discord.com/api/webhooks/dummy/123")
    signal_data = {
        "direction": "SHORT",
        "asset_id": "NVDA",
        "asset_name": "NVIDIA Corporation",
        "date": "2026-09-10",
        "entry_price": 129.44,
        "take_profit": 97.78,
        "stop_loss": 145.44,
        "confidence": 100.0,
        "status": "ACTIVE_TRADE_FOUND"
    }

    with patch("requests.post") as mock_post:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_post.return_value = mock_resp

        res = notifier.send_discord_signal(signal_data)
        assert res["success"] is True

        args, kwargs = mock_post.call_args
        payload = _extract_payload(kwargs)
        embed = payload["embeds"][0]
        assert embed["color"] == COLOR_SHORT


def test_notifier_abstain_color():
    notifier = SignalNotifier(webhook_url="https://discord.com/api/webhooks/dummy/123")
    signal_data = {
        "direction": "ABSTAIN",
        "asset_id": "SP500",
        "confidence": 33.4,
        "status": "ABSTAIN"
    }

    with patch("requests.post") as mock_post:
        mock_resp = MagicMock()
        mock_resp.status_code = 204
        mock_post.return_value = mock_resp

        res = notifier.send_discord_signal(signal_data)
        assert res["success"] is True

        args, kwargs = mock_post.call_args
        payload = _extract_payload(kwargs)
        embed = payload["embeds"][0]
        assert embed["color"] == COLOR_ABSTAIN


def test_notifier_network_failure_handling():
    notifier = SignalNotifier(webhook_url="https://discord.com/api/webhooks/dummy/123")
    with patch("requests.post", side_effect=Exception("Connection reset by peer")):
        res = notifier.send_discord_signal({"direction": "LONG", "asset_id": "BTC"})
        assert res["success"] is False
        assert "Connection reset by peer" in res["error"]


def test_notifier_test_connection():
    notifier = SignalNotifier()
    with patch("requests.post") as mock_post:
        mock_resp = MagicMock()
        mock_resp.status_code = 204
        mock_post.return_value = mock_resp

        res = notifier.test_connection("https://discord.com/api/webhooks/dummy/123")
        assert res["success"] is True
        assert "verified successfully" in res["message"]


def test_notifier_long_signal_crossposts_to_active_signals():
    """Non-ABSTAIN signals should be crossposted to the active signals webhook."""
    notifier = SignalNotifier(
        webhook_url="https://discord.com/api/webhooks/dummy/general",
        active_signals_webhook_url="https://discord.com/api/webhooks/dummy/active",
    )
    signal_data = {
        "direction": "LONG",
        "asset_id": "BTC",
        "asset_name": "Bitcoin",
        "date": "2026-09-10",
        "entry_price": 77054.07,
        "confidence": 88.9,
        "status": "ACTIVE_TRADE_FOUND",
    }

    with patch("requests.post") as mock_post:
        mock_resp = MagicMock()
        mock_resp.status_code = 204
        mock_post.return_value = mock_resp

        res = notifier.send_discord_signal(signal_data)
        assert res["success"] is True

        # Should have been called at least twice: general + active signals
        assert mock_post.call_count >= 2
        called_urls = [call.args[0] if call.args else call.kwargs.get("url") for call in mock_post.call_args_list]
        # First call to general, second to active
        assert called_urls[0] == "https://discord.com/api/webhooks/dummy/general"
        assert called_urls[1] == "https://discord.com/api/webhooks/dummy/active"


def test_notifier_abstain_does_not_crosspost():
    """ABSTAIN signals should NOT be crossposted to the active signals webhook."""
    notifier = SignalNotifier(
        webhook_url="https://discord.com/api/webhooks/dummy/general",
        active_signals_webhook_url="https://discord.com/api/webhooks/dummy/active",
    )
    signal_data = {
        "direction": "ABSTAIN",
        "asset_id": "SP500",
        "confidence": 33.4,
        "status": "ABSTAIN",
    }

    with patch("requests.post") as mock_post:
        mock_resp = MagicMock()
        mock_resp.status_code = 204
        mock_post.return_value = mock_resp

        res = notifier.send_discord_signal(signal_data)
        assert res["success"] is True

        # Only one call — to the general channel. No crosspost for ABSTAIN.
        assert mock_post.call_count == 1
        called_url = mock_post.call_args_list[0].args[0] if mock_post.call_args_list[0].args else mock_post.call_args_list[0].kwargs.get("url")
        assert called_url == "https://discord.com/api/webhooks/dummy/general"


def test_notifier_contrarian_short_blocked_does_not_crosspost():
    """Signals with actionable_recommendation ABSTAIN or status NO_TRADE should NEVER crosspost."""
    notifier = SignalNotifier(
        webhook_url="https://discord.com/api/webhooks/dummy/general",
        active_signals_webhook_url="https://discord.com/api/webhooks/dummy/active",
    )
    signal_data = {
        "direction": "SHORT",
        "asset_id": "GOLD",
        "actionable_recommendation": "ABSTAIN / SHORT BLOCKED",
        "status": "NO_TRADE",
        "status_badge": "ABSTAIN",
    }

    with patch("requests.post") as mock_post:
        mock_resp = MagicMock()
        mock_resp.status_code = 204
        mock_post.return_value = mock_resp

        res = notifier.send_discord_signal(signal_data)
        assert res["success"] is True

        # Only one call to general, NEVER crosspost to active channel
        assert mock_post.call_count == 1
        called_url = mock_post.call_args_list[0].args[0] if mock_post.call_args_list[0].args else mock_post.call_args_list[0].kwargs.get("url")
        assert called_url == "https://discord.com/api/webhooks/dummy/general"



def test_abstain_embed_carries_the_cards_reason_details_and_the_whole_card():
    """2026-10-26: every no-trade embed said "The model abstains." and none had the card's leverage, forecast or agreement lines."""
    notifier = SignalNotifier(webhook_url="https://discord.com/api/webhooks/dummy/general")
    card = "  TRADE SIGNAL CARD — 2026-10-26\n  ACTIONABLE ADVICE:   ABSTAIN / SKIP ⊘\n  STATUS:          NO TRADE — RISK GATE\n"
    signal_data = {
        "direction": "ABSTAIN", "asset_id": "EUR_USD", "date": "2026-10-26", "entry_price": 1.118623, "status": "NO_TRADE",
        "card_text": card,
        "actionable_reason": "RISK GATE: Risk:Reward 1:0.36 is below the minimum 1:1.00.",
        "card_details": {"raw_consensus": "LONG ▲", "expected_move_pct": -0.6, "range_p5": 1.0951, "range_p95": 1.1302,
                         "timescale_agreement": {"n_up": 1, "n_down": 6, "n_voices": 7, "all_agree": False}, "min_agree": 6,
                         "analog_n": 154, "analog_n_days": 57, "analog_n_months": 14, "analog_up_weight_pct": 72.0},
    }
    with patch("requests.post") as mock_post:
        mock_post.return_value = MagicMock(status_code=204)
        assert notifier.send_discord_signal(signal_data)["success"] is True
        kwargs = mock_post.call_args.kwargs
        fields = {f["name"]: f["value"] for f in _extract_payload(kwargs)["embeds"][0]["fields"]}
        assert "RISK GATE: Risk:Reward 1:0.36" in fields["🛡️ Why No Trade"] and "LONG ▲" in fields["🛡️ Why No Trade"]
        assert "`$1.11862`" in fields["🎯 Execution Levels"]                       # not $1.12
        fc = fields["🔭 21-Bar Forecast"]
        assert "`-0.6%`" in fc and "`$1.09510` (P5)" in fc and "`1 up / 6 down` of 7" in fc
        txt = [f for f in kwargs["files"].values() if f[0].endswith("_card.txt")]   # next to the chart when there is one
        assert len(txt) == 1
        name, body, mime = txt[0]
        assert name == "EUR_USD_2026-10-26_card.txt" and body.decode("utf-8") == card and mime == "text/plain"


def test_fmt_price_keeps_significant_digits():
    from core.notifier import fmt_price
    assert fmt_price(1.118623) == "$1.11862" and fmt_price(4381.2634) == "$4,381.26" and fmt_price(157.39412) == "$157.394"
    assert fmt_price(0) == "N/A" and fmt_price(None) == "N/A"
