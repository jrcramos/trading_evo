"""
Discord & Webhook Signal Dispatcher
Sends institutional-grade color-coded Rich Embeds with metrics,
trade cards, and alerts directly to Discord channels.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Optional

import requests

logger = logging.getLogger(__name__)

COLOR_LONG = 0x00E676    # Vibrant Emerald Green
COLOR_SHORT = 0xFF1744   # Razor Crimson Red
COLOR_ABSTAIN = 0x90A4AE # Neutral Slate Blue


class SignalNotifier:
    """Dispatches formatted trade signals and alerts to Discord or Webhooks."""

    def __init__(
        self,
        webhook_url: Optional[str] = None,
        bot_name: str = "OmniKNN Trading Hub",
        avatar_url: Optional[str] = None,
    ):
        self.webhook_url = webhook_url
        self.bot_name = bot_name
        self.avatar_url = avatar_url or "https://raw.githubusercontent.com/spothq/cryptocurrency-icons/master/128/color/btc.png"

    def send_discord_signal(
        self,
        signal_data: Dict[str, Any],
        webhook_url_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Sends a Discord Rich Embed formatted trade signal card.
        """
        url = webhook_url_override or self.webhook_url
        if not url:
            return {"success": False, "error": "No Discord webhook URL configured."}

        direction = signal_data.get("direction", "ABSTAIN")
        asset_id = signal_data.get("asset_id", "ASSET")
        asset_name = signal_data.get("asset_name", asset_id)
        signal_date = signal_data.get("date", "")
        entry = signal_data.get("entry_price", 0.0)
        tp = signal_data.get("take_profit", 0.0)
        sl = signal_data.get("stop_loss", 0.0)
        tp_pct = signal_data.get("tp_pct", 0.0)
        sl_pct = signal_data.get("sl_pct", 0.0)
        rr = signal_data.get("risk_reward", 0.0)
        conf = signal_data.get("confidence", 0.0)
        th = signal_data.get("abstention_threshold", 0.0)
        regime_name = signal_data.get("regime_name", "UNKNOWN")
        models_agree = signal_data.get("agreement_models", "")
        models_pct = signal_data.get("agreement_pct", 0.0)
        status = signal_data.get("status", "")
        exit_date = signal_data.get("exit_date", "")

        # Embed color
        if direction == "LONG":
            color = COLOR_LONG
            icon_emoji = "🟢"
        elif direction == "SHORT":
            color = COLOR_SHORT
            icon_emoji = "🔴"
        else:
            color = COLOR_ABSTAIN
            icon_emoji = "⚪"

        # Construct embed fields
        fields = [
            {
                "name": "📊 Signal & Regime",
                "value": f"**{direction}** {icon_emoji}\n**Regime:** {regime_name}\n**Confidence:** {conf:.1f}% *(Threshold: {th*100:.1f}%)*",
                "inline": True,
            },
            {
                "name": "🎯 Execution Levels",
                "value": f"**Entry:** `${entry:,.2f}`\n**TP (P50):** `${tp:,.2f}` *(+{tp_pct:.1f}%)*\n**SL (Tail):** `${sl:,.2f}` *(-{sl_pct:.1f}%)*",
                "inline": True,
            },
            {
                "name": "⚖️ Risk : Reward",
                "value": f"**Ratio:** `1 : {rr:.2f}`\n**Consensus:** `{models_agree}` ({models_pct:.1f}%)\n**Horizon:** `{exit_date}`",
                "inline": True,
            },
        ]

        # Sizing recommendations
        kelly = signal_data.get("kelly_sizing", {})
        if kelly:
            fields.append({
                "name": "💼 Position Sizing (Half-Kelly)",
                "value": (
                    f"**Rec. Allocation:** `${kelly.get('recommended_position_usd', 0):,.2f}` "
                    f"(*{kelly.get('recommended_position_pct', 0)}% of capital*)\n"
                    f"**Max Risk:** `${kelly.get('max_dollar_risk', 0):,.2f}` "
                    f"(*{kelly.get('account_risk_pct', 0)}%*)\n"
                    f"**Leverage:** `{kelly.get('effective_leverage', 1)}x`"
                ),
                "inline": False,
            })

        # Fakeout warning if active
        fakeout = signal_data.get("fakeout_analysis", {})
        if fakeout.get("active"):
            fields.append({
                "name": "⚠️ Fakeout / Liquidity Radar",
                "value": fakeout.get("description", "Potential sweep trap detected."),
                "inline": False,
            })

        embed = {
            "title": f"🚀 {icon_emoji} {asset_id} Trade Signal Card — {signal_date}",
            "description": f"**Asset:** {asset_name} | **Status:** `{status}`",
            "color": color,
            "fields": fields,
            "footer": {
                "text": "OmniKNN Trading Prediction Hub • Institutional Quantitative Intelligence",
            },
            "timestamp": f"{signal_date}T18:00:00.000Z",
        }

        payload = {
            "username": self.bot_name,
            "avatar_url": self.avatar_url,
            "embeds": [embed],
        }

        try:
            resp = requests.post(url, json=payload, headers={"Content-Type": "application/json"}, timeout=10)
            if resp.status_code in [200, 204]:
                return {"success": True, "status_code": resp.status_code}
            else:
                return {"success": False, "status_code": resp.status_code, "error": resp.text}
        except Exception as e:
            logger.error(f"Failed to post to Discord webhook: {e}")
            return {"success": False, "error": str(e)}

    def test_connection(self, webhook_url: str) -> Dict[str, Any]:
        """Tests webhook validity by sending a ping message."""
        payload = {
            "username": self.bot_name,
            "avatar_url": self.avatar_url,
            "embeds": [
                {
                    "title": "✅ OmniKNN Webhook Connection Verified",
                    "description": "Your Discord webhook is successfully connected and ready to broadcast signals to your paying members!",
                    "color": COLOR_LONG,
                }
            ],
        }
        try:
            resp = requests.post(webhook_url, json=payload, headers={"Content-Type": "application/json"}, timeout=10)
            if resp.status_code in [200, 204]:
                return {"success": True, "message": "Webhook verified successfully."}
            return {"success": False, "error": f"Discord returned status {resp.status_code}: {resp.text}"}
        except Exception as e:
            return {"success": False, "error": str(e)}
