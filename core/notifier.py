"""
Discord & Webhook Signal Dispatcher
Sends institutional-grade color-coded Rich Embeds with metrics,
trade cards, and alerts directly to Discord channels.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import requests

from pathlib import Path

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
        active_signals_webhook_url: Optional[str] = None,
        closed_signals_webhook_url: Optional[str] = None,
    ):
        self.webhook_url = webhook_url
        self.bot_name = bot_name
        self.avatar_url = avatar_url or "https://raw.githubusercontent.com/spothq/cryptocurrency-icons/master/128/color/btc.png"
        self.active_signals_webhook_url = active_signals_webhook_url
        self.closed_signals_webhook_url = closed_signals_webhook_url

    def send_discord_signal(
        self,
        signal_data: Dict[str, Any],
        webhook_url_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Sends an institutional-grade Discord Rich Embed trade signal card
        with embedded native MATLAB forecast chart image and comprehensive metrics.
        """
        url = webhook_url_override or self.webhook_url
        if not url:
            return {"success": False, "error": "No Discord webhook URL configured."}

        raw_dir = str(signal_data.get("direction", "ABSTAIN")).upper()
        asset_id = str(signal_data.get("asset_id", "ASSET")).upper().strip()
        asset_name = signal_data.get("asset_name", asset_id)
        signal_date = signal_data.get("date", "")
        entry = float(signal_data.get("entry_price", 0.0))
        tp = float(signal_data.get("take_profit", 0.0))
        sl = float(signal_data.get("stop_loss", 0.0))

        # Percentage moves with rock-solid mathematical calculation
        tp_pct = float(signal_data.get("tp_pct", 0.0))
        if tp_pct == 0.0 and entry > 0 and tp > 0:
            tp_pct = round(abs(tp - entry) / entry * 100, 1)

        sl_pct = float(signal_data.get("sl_pct", 0.0))
        if sl_pct == 0.0 and entry > 0 and sl > 0:
            sl_pct = round(abs(entry - sl) / entry * 100, 1)

        rr = float(signal_data.get("risk_reward", 1.0))
        conf = float(signal_data.get("confidence", 0.0))

        card_text = signal_data.get("card_text", "")

        # Abstention threshold calculation
        th = float(signal_data.get("abstention_threshold", 0.0))
        if th == 0.0 and "Threshold =" in card_text:
            try:
                th_part = card_text.split("Threshold =")[1].split(")")[0].strip()
                th = float(th_part)
            except Exception:
                pass
        th_pct = th * 100 if 0 < th <= 1.0 else th

        regime_name = signal_data.get("regime_name", "UNKNOWN")

        # Consensus & Agreement
        models_agree = str(signal_data.get("agreement_models", ""))
        models_pct = float(signal_data.get("agreement_pct", 0.0))
        if not models_agree or models_pct == 0.0:
            if "Model Agreement:" in card_text:
                try:
                    models_agree = card_text.split("Model Agreement:")[1].split("\n")[0].strip()
                except Exception:
                    pass
            if not models_agree:
                models_agree = signal_data.get("consensus_str", f"{conf:.1f}% Agreement")
            if models_pct == 0.0:
                models_pct = conf

        status = signal_data.get("status", "")

        # Horizon
        exit_date = signal_data.get("exit_date", "")
        if not exit_date:
            dates = signal_data.get("dates", [])
            if dates and len(dates) > 0:
                exit_date = dates[-1]
            elif "Exit by" in card_text:
                try:
                    exit_date = card_text.split("Exit by")[1].split()[0].strip()
                except Exception:
                    exit_date = "+21 Days"
            else:
                exit_date = "+21 Days"
        horizon_str = f"21 Days ({exit_date})" if exit_date and "21" not in exit_date else (exit_date or "21 Days")

        # Embed color & Icon
        if "LONG" in raw_dir:
            color = COLOR_LONG
            icon_emoji = "🟢"
            direction_label = "LONG ▲"
        elif "SHORT" in raw_dir:
            color = COLOR_SHORT
            icon_emoji = "🔴"
            direction_label = "SHORT ▼"
        else:
            color = COLOR_ABSTAIN
            icon_emoji = "⚪"
            direction_label = "ABSTAIN ⊘"

        consensus_field_val = f"`{models_agree}`" if "(" in models_agree else f"`{models_agree}` ({models_pct:.1f}%)"

        if "ABSTAIN" in raw_dir:
            exec_levels_val = f"**Entry:** `${entry:,.2f}`\n**TP (P50):** `N/A (Abstaining)`\n**SL (Tail):** `N/A (Abstaining)`"
            rr_field_val = f"**Ratio:** `N/A`\n**Consensus:** {consensus_field_val}\n**Horizon:** `{horizon_str}`"
        else:
            exec_levels_val = f"**Entry:** `${entry:,.2f}`\n**TP (P50):** `${tp:,.2f}` *(+{tp_pct:.1f}%)*\n**SL (Tail):** `${sl:,.2f}` *(-{sl_pct:.1f}%)*"
            rr_field_val = f"**Ratio:** `1 : {rr:.2f}`\n**Consensus:** {consensus_field_val}\n**Horizon:** `{horizon_str}`"

        # Construct embed fields
        fields = [
            {
                "name": "📊 Signal & Regime",
                "value": f"**{direction_label}**\n**Regime:** {regime_name}\n**Confidence:** {conf:.1f}% *(Threshold: {th_pct:.1f}%)*",
                "inline": True,
            },
            {
                "name": "🎯 Execution Levels",
                "value": exec_levels_val,
                "inline": True,
            },
            {
                "name": "⚖️ Risk : Reward",
                "value": rr_field_val,
                "inline": True,
            },
        ]

        # Sizing recommendations
        kelly = signal_data.get("kelly_sizing", {})
        if kelly and kelly.get("recommended_position_usd", 0) > 0 and "ABSTAIN" not in raw_dir:
            rec_usd = kelly.get("recommended_position_usd", 0)
            rec_pct = kelly.get("recommended_position_pct", 0)
            half_usd = rec_usd * 2
            half_pct = round(rec_pct * 2, 1)
            fields.append({
                "name": "💼 Position Sizing (Kelly Allocation)",
                "value": (
                    f"• **Quarter Kelly (Conservative):** `${rec_usd:,.2f}` (*{rec_pct}% capital*)\n"
                    f"• **Half Kelly (Standard):** `${half_usd:,.2f}` (*{half_pct}% capital*)\n"
                    f"• **Effective Leverage:** `{kelly.get('effective_leverage', 1)}x` | **Max Account Risk:** `${kelly.get('max_dollar_risk', 0):,.2f}`"
                ),
                "inline": False,
            })
        elif "ABSTAIN" in raw_dir:
            fields.append({
                "name": "🛡️ Risk Management Note",
                "value": "Model abstains from trade entry due to low directional consensus or noisy regime. Capital preserved at 100% in collateral.",
                "inline": False,
            })

        # Historical Accuracy validation badge if available
        acc = signal_data.get("historical_accuracy", {})
        if acc and acc.get("available") and acc.get("directional_accuracy_pct", 0) > 0:
            fields.append({
                "name": "🎯 Causal Walk-Forward Validation",
                "value": f"**Accuracy:** `{acc['directional_accuracy_pct']:.1f}%` | **Profit Factor:** `{acc['profit_factor']:.2f}` | **Sharpe:** `{acc['sharpe']:.2f}` ({acc.get('active_trades', 0)} trades)",
                "inline": False,
            })

        # TimesFM 3.0 Foundation AI Validation Badge
        tfm_val = signal_data.get("timesfm_validation")
        tfm_fc = signal_data.get("timesfm_forecast")
        if tfm_val and tfm_fc:
            agree = tfm_val.get("agreement", "")
            blend_ret = tfm_val.get("blended_return_pct", 0.0)
            tfm_ret = tfm_fc.get("predicted_return_pct", 0.0)
            tfm_dir = tfm_fc.get("predicted_direction", "UP")
            agree_icon = "🟢" if "AGREE" in agree else "⚠️"
            vol_info = ""
            if "timesfm_volatility" in signal_data:
                vol_d = signal_data["timesfm_volatility"]
                vol_info = f"\n📊 **Forecast 21d Volatility:** `{vol_d.get('predicted_avg_volatility', 'N/A')}%` ({vol_d.get('regime_name', '')})"

            fields.append({
                "name": f"{agree_icon} TimesFM 3.0 Foundation AI (70/30 Hybrid)",
                "value": (
                    f"🤖 **Foundation Model 21d:** `{tfm_ret:+.2f}%` [{tfm_dir}] *(80% Band: {tfm_fc.get('lower_bound_return_pct', 0):+.1f}% to {tfm_fc.get('upper_bound_return_pct', 0):+.1f}%)*\n"
                    f"⚖️ **Blended 70/30 Signal:** `{blend_ret:+.2f}%` ({agree})\n"
                    f"🎯 **Model Agreement:** `{agree}` (Conviction Multiplier: `{tfm_val.get('confidence_multiplier', 1.0)}x`)"
                    f"{vol_info}"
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

        # Locate forecast chart image on disk
        matlab_dir = Path(__file__).resolve().parent.parent / "matlab_engine"
        image_candidates = [
            matlab_dir / "data" / f"{asset_id}_forecast.png",
            matlab_dir / "data" / f"{asset_id}USDT_forecast.png",
            matlab_dir / f"{asset_id}_forecast.png",
            matlab_dir / "future_forecast.png",
        ]
        image_path = None
        for cand in image_candidates:
            if cand.exists() and cand.stat().st_size > 1000:
                image_path = cand
                break

        files = {}
        if image_path:
            img_filename = f"{asset_id}_forecast.png"
            embed["image"] = {"url": f"attachment://{img_filename}"}
            try:
                with open(image_path, "rb") as f:
                    img_bytes = f.read()
                files = {
                    "files[0]": (img_filename, img_bytes, "image/png")
                }
                logger.info(f"Attaching forecast chart image from {image_path} ({len(img_bytes)} bytes)")
            except Exception as e:
                logger.warning(f"Could not read image file {image_path}: {e}")

        payload = {
            "username": self.bot_name,
            "avatar_url": self.avatar_url,
            "embeds": [embed],
        }

        try:
            if files:
                resp = requests.post(
                    url,
                    data={"payload_json": json.dumps(payload)},
                    files=files,
                    timeout=20,
                )
            else:
                resp = requests.post(
                    url,
                    json=payload,
                    headers={"Content-Type": "application/json"},
                    timeout=10,
                )

            if resp.status_code in [200, 204]:
                result = {"success": True, "status_code": resp.status_code, "crosspost_sent": False}
                # Strictly crosspost ONLY genuine active trades (LONG or SHORT) to the active signals channel
                active_url = self.active_signals_webhook_url
                is_abstain = (
                    "ABSTAIN" in raw_dir
                    or raw_dir in ("0", "NO_TRADE", "NONE", "NEUTRAL", "")
                    or "NO_TRADE" in str(signal_data.get("status", "")).upper()
                    or "ABSTAIN" in str(signal_data.get("actionable_recommendation", "")).upper()
                    or "ABSTAIN" in str(signal_data.get("status_badge", "")).upper()
                    or "SKIP" in str(signal_data.get("actionable_recommendation", "")).upper()
                )
                if active_url and not is_abstain and raw_dir in ("LONG", "SHORT"):
                    try:
                        if files:
                            # Re-open image bytes for the second post
                            active_files = {}
                            if image_path and image_path.exists():
                                with open(image_path, "rb") as f:
                                    active_files = {
                                        "files[0]": (f"{asset_id}_forecast.png", f.read(), "image/png")
                                    }
                            if active_files:
                                cp_resp = requests.post(
                                    active_url,
                                    data={"payload_json": json.dumps(payload)},
                                    files=active_files,
                                    timeout=20,
                                )
                            else:
                                cp_resp = requests.post(
                                    active_url,
                                    json=payload,
                                    headers={"Content-Type": "application/json"},
                                    timeout=10,
                                )
                        else:
                            cp_resp = requests.post(
                                active_url,
                                json=payload,
                                headers={"Content-Type": "application/json"},
                                timeout=10,
                            )
                        if cp_resp.status_code in [200, 204]:
                            result["crosspost_sent"] = True
                            logger.info(f"Active signal crossposted to active-signals channel for {asset_id}")
                        else:
                            result["crosspost_error"] = f"HTTP {cp_resp.status_code}: {cp_resp.text}"
                            logger.warning(f"Active signal crosspost rejected for {asset_id}: HTTP {cp_resp.status_code}")
                    except Exception as e_active:
                        result["crosspost_error"] = str(e_active)
                        logger.warning(f"Failed to crosspost active signal for {asset_id}: {e_active}")
                return result
            else:
                logger.error(f"Discord rejected payload (HTTP {resp.status_code}): {resp.text}")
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

    def send_trade_closure_alert(
        self,
        trade_data: Dict[str, Any],
        webhook_url_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Sends an institutional-grade Discord alert when an active position concludes
        by hitting Take-Profit, Stop-Loss, or the 21-day holding horizon.
        """
        url = webhook_url_override or self.closed_signals_webhook_url or self.active_signals_webhook_url or self.webhook_url
        if not url:
            return {"success": False, "error": "No Discord webhook URL configured for closed signals."}

        asset_id = str(trade_data.get("asset_id", "ASSET")).upper().strip()
        asset_name = trade_data.get("asset_name", asset_id)
        direction = str(trade_data.get("direction", "LONG")).upper().strip()
        outcome = str(trade_data.get("outcome", "WIN")).upper().strip()
        entry_price = float(trade_data.get("entry_price", 0.0))
        exit_price = float(trade_data.get("exit_price", 0.0))
        tp_price = float(trade_data.get("take_profit", 0.0))
        sl_price = float(trade_data.get("stop_loss", 0.0))
        pnl_pct = float(trade_data.get("pnl_pct", 0.0))
        dollar_pnl = float(trade_data.get("dollar_pnl", 0.0))
        exit_date = trade_data.get("exit_date", "")

        is_win = outcome == "WIN" or pnl_pct >= 0
        color = COLOR_LONG if is_win else COLOR_SHORT

        # Determine trigger reason
        if tp_price > 0 and abs(exit_price - tp_price) / tp_price < 0.001:
            title = f"🎯 TAKE-PROFIT TARGET HIT — {direction} {asset_id}"
            desc = f"**{asset_name}** ({asset_id}) has reached its quantitative **Take-Profit** target."
        elif sl_price > 0 and abs(exit_price - sl_price) / sl_price < 0.001:
            title = f"🛑 STOP-LOSS TRIGGERED — {direction} {asset_id}"
            desc = f"**{asset_name}** ({asset_id}) touched its adverse tail **Stop-Loss** and was safely closed."
        else:
            title = f"⏳ 21-DAY HORIZON REACHED — {direction} {asset_id}"
            desc = f"**{asset_name}** ({asset_id}) reached the maximum 21-day holding period and was closed at the market price."

        pnl_prefix = "+" if pnl_pct >= 0 else ""
        dollar_prefix = "+" if dollar_pnl >= 0 else ""

        fields = [
            {"name": "Direction", "value": f"**{direction}**", "inline": True},
            {"name": "Outcome", "value": f"**{'✅ WIN' if is_win else '❌ LOSS'}**", "inline": True},
            {"name": "Settlement Date", "value": f"`{exit_date}`", "inline": True},
            {"name": "Entry Price", "value": f"${entry_price:,.2f}" if entry_price >= 1 else f"${entry_price:,.4f}", "inline": True},
            {"name": "Exit Price", "value": f"${exit_price:,.2f}" if exit_price >= 1 else f"${exit_price:,.4f}", "inline": True},
            {"name": "Realized Return", "value": f"**{pnl_prefix}{pnl_pct:.2f}%**", "inline": True},
            {"name": "Net Dollar P&L", "value": f"**{dollar_prefix}${dollar_pnl:,.2f}**\n*(on $10k notional)*", "inline": True},
        ]

        embed = {
            "title": title,
            "description": desc,
            "color": color,
            "fields": fields,
            "footer": {
                "text": "OmniKNN™ Automated Trade Lifecycle Monitor • 30-min Recurring Daemon",
                "icon_url": self.avatar_url,
            },
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        payload = {
            "username": self.bot_name,
            "avatar_url": self.avatar_url,
            "embeds": [embed],
        }

        try:
            resp = requests.post(url, json=payload, headers={"Content-Type": "application/json"}, timeout=12)
            if resp.status_code in [200, 204]:
                logger.info(f"Dispatched trade closure alert to Discord for {asset_id} ({outcome})")
                return {"success": True}
            else:
                logger.warning(f"Discord rejected trade closure alert: HTTP {resp.status_code}: {resp.text}")
                return {"success": False, "status_code": resp.status_code, "error": resp.text}
        except Exception as e:
            logger.error(f"Failed to post trade closure alert to Discord: {e}")
            return {"success": False, "error": str(e)}

