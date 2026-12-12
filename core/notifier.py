"""
Discord & Webhook Signal Dispatcher
Sends institutional-grade color-coded Rich Embeds with metrics,
trade cards, and alerts directly to Discord channels.
"""

from __future__ import annotations

import json
import logging
import math
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import requests


logger = logging.getLogger(__name__)

COLOR_LONG = 0x00E676    # Vibrant Emerald Green
COLOR_SHORT = 0xFF1744   # Razor Crimson Red
COLOR_ABSTAIN = 0x90A4AE # Neutral Slate Blue

# --- Discord channel routing -------------------------------------------------
PURPOSE_ALL_SIGNALS = "all_signals"        # every trade card, including ABSTAIN / no-trade updates
PURPOSE_ACTIVE_SIGNALS = "active_signals"  # only actionable LONG / SHORT entries
PURPOSE_CLOSED_TRADES = "closed_trades"    # take-profit / stop-loss / horizon settlements
VALID_PURPOSES = (PURPOSE_ALL_SIGNALS, PURPOSE_ACTIVE_SIGNALS, PURPOSE_CLOSED_TRADES)


def fmt_price(x: Any) -> str:
    """$4,381.26 / $157.394 / $1.11862: 6 significant digits, at least 2 decimals (EUR_USD used to show $1.12)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "N/A"
    if not math.isfinite(v) or v <= 0:
        return "N/A"
    return f"${v:,.{max(2, 5 - int(math.floor(math.log10(v))))}f}"


def _num(d: Dict[str, Any], key: str) -> Optional[float]:
    try:
        v = float(d.get(key))
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def normalize_channels(raw: Any, strict: bool = False) -> List[Dict[str, Any]]:
    """
    Cleans a list of channel dicts: {id, name, webhook_url, purposes[], enabled}.
    strict=True raises ValueError on a malformed webhook URL (used when the user saves settings);
    strict=False silently blanks it (used when loading a hand-edited settings file).
    """
    out: List[Dict[str, Any]] = []
    if not isinstance(raw, list):
        return out
    for i, ch in enumerate(raw):
        if not isinstance(ch, dict):
            continue
        url = str(ch.get("webhook_url") or "").strip()
        if url and not url.startswith("https://"):
            if strict:
                raise ValueError(f"Channel '{ch.get('name') or i + 1}': webhook URL must start with https://")
            url = ""
        purposes = [p for p in (ch.get("purposes") or []) if p in VALID_PURPOSES]
        out.append({
            "id": str(ch.get("id") or uuid.uuid4().hex[:8]),
            "name": (str(ch.get("name") or "").strip() or f"Channel {i + 1}")[:40],
            "webhook_url": url,
            "purposes": list(dict.fromkeys(purposes)),
            "enabled": bool(ch.get("enabled", True)),
        })
    return out


def legacy_channels(webhook_url: Optional[str], active_url: Optional[str], closed_url: Optional[str]) -> List[Dict[str, Any]]:
    """Builds the channel list equivalent to the old three-URL settings (used for migration)."""
    spec = [
        ("General Feed", webhook_url, [PURPOSE_ALL_SIGNALS]),
        ("Actionable Trades", active_url, [PURPOSE_ACTIVE_SIGNALS]),
        ("Closed Trades", closed_url, [PURPOSE_CLOSED_TRADES]),
    ]
    return normalize_channels([
        {"name": n, "webhook_url": u, "purposes": p, "enabled": True} for n, u, p in spec if u
    ])


class SignalNotifier:
    """Dispatches formatted trade signals and alerts to Discord or Webhooks."""

    def __init__(
        self,
        webhook_url: Optional[str] = None,
        bot_name: str = "Evo Trading Hub",
        avatar_url: Optional[str] = None,
        active_signals_webhook_url: Optional[str] = None,
        closed_signals_webhook_url: Optional[str] = None,
        channels: Optional[List[Dict[str, Any]]] = None,
    ):
        self.webhook_url = webhook_url
        self.bot_name = bot_name
        self.avatar_url = avatar_url or "https://raw.githubusercontent.com/spothq/cryptocurrency-icons/master/128/color/btc.png"
        self.active_signals_webhook_url = active_signals_webhook_url
        self.closed_signals_webhook_url = closed_signals_webhook_url
        # None = derive from the three legacy URL attributes; a list (even empty) is authoritative.
        self._channels: Optional[List[Dict[str, Any]]] = normalize_channels(channels) if channels is not None else None

    @property
    def channels(self) -> List[Dict[str, Any]]:
        if self._channels is not None:
            return self._channels
        return legacy_channels(self.webhook_url, self.active_signals_webhook_url, self.closed_signals_webhook_url)

    @channels.setter
    def channels(self, value: Optional[List[Dict[str, Any]]]) -> None:
        self._channels = normalize_channels(value) if value is not None else None

    def _targets(self, purposes: List[str]) -> List[Dict[str, Any]]:
        """Enabled channels (with a URL) that carry ANY of the given purposes, de-duplicated by URL."""
        seen, out = set(), []
        for ch in self.channels:
            url = ch.get("webhook_url")
            if not ch.get("enabled", True) or not url or url in seen:
                continue
            if any(p in ch.get("purposes", []) for p in purposes):
                seen.add(url)
                out.append(ch)
        return out

    def has_signal_targets(self) -> bool:
        """True if at least one enabled channel receives trade signals."""
        return bool(self._targets([PURPOSE_ALL_SIGNALS, PURPOSE_ACTIVE_SIGNALS]))

    def _post_embed(self, url: str, payload: Dict[str, Any], files: Dict[str, Any], label: str) -> Dict[str, Any]:
        """Posts one embed (optionally with the chart image) to one webhook."""
        try:
            if files:
                resp = requests.post(url, data={"payload_json": json.dumps(payload)}, files=files, timeout=20)
            else:
                resp = requests.post(url, json=payload, headers={"Content-Type": "application/json"}, timeout=10)
            if resp.status_code in (200, 204):
                return {"channel": label, "success": True, "status_code": resp.status_code}
            logger.error(f"Discord rejected payload for '{label}' (HTTP {resp.status_code}): {resp.text}")
            return {"channel": label, "success": False, "status_code": resp.status_code, "error": resp.text}
        except Exception as e:
            logger.error(f"Failed to post to Discord channel '{label}': {e}")
            return {"channel": label, "success": False, "error": str(e)}

    def send_discord_signal(
        self,
        signal_data: Dict[str, Any],
        webhook_url_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Posts the asset's strategy card to Discord: what the strategy does, the order, its record, its chart and the card text."""
        # Channel routing (by purpose) is resolved once the card is built, below.

        raw_dir = str(signal_data.get("direction", "ABSTAIN")).upper()
        asset_id = str(signal_data.get("asset_id", "ASSET")).upper().strip()
        asset_name = signal_data.get("asset_name") or asset_id
        signal_date = signal_data.get("date", "")
        entry = float(signal_data.get("entry_price", 0.0))
        sl = float(signal_data.get("stop_loss", 0.0))
        sl_pct = float(signal_data.get("sl_pct", 0.0))
        if sl_pct == 0.0 and entry > 0 and sl > 0:
            sl_pct = round(abs(entry - sl) / entry * 100, 1)
        card_text = signal_data.get("card_text", "")

        if "LONG" in raw_dir:
            color, icon_emoji, direction_label = COLOR_LONG, "🟢", "LONG ▲"
        elif "SHORT" in raw_dir:
            color, icon_emoji, direction_label = COLOR_SHORT, "🔴", "SHORT ▼"
        else:
            color, icon_emoji, direction_label = COLOR_ABSTAIN, "⚪", "FLAT ⊘"

        # The asset's strategy (core/evo_strategy.py; evolved or network, named in the post) decides direction and size.
        evo = signal_data.get("evo_strategy") or {"problem": "no strategy reading"}
        fields: List[Dict[str, Any]] = [{}, {}, {}]
        ps_e = signal_data.get("position_size") or {}
        from core import evo_strategy
        kind_title = evo_strategy.strategy_label(None if evo.get("problem") else evo).title()    # Evolved / Network Strategy
        if evo.get("problem"):
            what = f"**NO TRADE ⊘**\nReading unavailable: {evo['problem']}"
        else:
            share = float(ps_e.get("share_pct") or (evo.get("sizing") or {}).get("share_pct") or 0.0)
            pos_txt = (f"`{float(evo.get('position') or 0):+.2f}x` of its `{share:.2f}%` share" if share else
                       f"`{float(evo.get('position') or 0):+.2f}x` of the asset's share")
            what = (f"**{direction_label if 'ABSTAIN' not in raw_dir else 'FLAT ⊘'}**\n**Reading:** {pos_txt}\n"
                    f"**Since:** {evo.get('since')} ({evo.get('bars_in_side')} bars) | bar {evo.get('bar_date')}")
        if "ABSTAIN" in raw_dir:
            levels = f"**Entry:** `{fmt_price(entry)}`\nNo position: the strategy is flat."
            size = "`none`"
        else:
            stop_txt = f"`{fmt_price(sl)}` *({'+' if 'SHORT' in raw_dir else '-'}{sl_pct:.1f}%, takes the asset's whole share)*" if sl > 0 else "`none`"
            levels = (f"**Entry:** `{fmt_price(entry)}`\n**Take-profit:** `none`\n**Stop:** {stop_txt}\n"
                      f"**Exit:** when the strategy goes flat or changes side")
            if ps_e.get("order_pct") is not None:
                # The order exactly as placed (2026-11-16): size, leverage to set, margin to add, what changed since the bar before
                side = "SHORT" if "SHORT" in raw_dir else "LONG"
                lev_set, add = float(ps_e.get("exchange_leverage") or 1), float(ps_e.get("add_margin_pct") or 0)
                # every % of capital with its dollars on the capital ($1,000: 8.33% = $83.33; user 2026-11-17)
                cap = float(ps_e.get("capital") or evo_strategy.CAPITAL)
                pu = lambda x: f"`{float(x or 0):.2f}%` ({evo_strategy.usd(x, cap)})"          # noqa: E731
                ch = evo_strategy.order_change(evo, {**(evo.get("sizing") or {}), **ps_e})
                held = ch["code"] in ("resize", "hold") and float(ps_e.get("prev_order_pct") or 0) > 0
                if held:   # an open position that changes size already holds its margin: the total it should hold
                    margin = (f"**Margin:** {pu(ps_e.get('total_margin_pct'))} in the position in total"
                              + ("" if ch["code"] == "hold" else "; after the change of size add or remove margin to that"))
                elif add > 0.005:
                    margin = (f"**Margin:** order takes {pu(ps_e.get('order_margin_pct'))}, **add** {pu(add)} → "
                              f"{pu(ps_e.get('total_margin_pct'))} in total")
                else:
                    margin = f"**Margin:** {pu(ps_e.get('total_margin_pct'))} (the order itself, nothing to add)"
                size = (f"**Today:** {ch['text']}\n**Order:** {side} {pu(ps_e['order_pct'])} of capital\n"
                        f"**Leverage:** set `{lev_set:g}x` isolated\n{margin}")
            elif ps_e.get("whole_share_margin"):
                size = (f"**Notional:** `{ps_e.get('notional_pct', 0):g}%` of capital\n**Margin:** `{ps_e.get('margin_pct', 0):g}%` = the "
                        f"asset's whole share\n**Exchange:** set `{ps_e.get('exchange_leverage', 1):g}x`, add margin up to the share "
                        f"(effective `{float(ps_e.get('leverage') or 0):.2f}x`)\n*{ps_e.get('rule', '')}*")
            else:
                size = (f"**Notional:** `{ps_e.get('notional_pct', 0):g}%` of capital\n**Margin:** `{ps_e.get('margin_pct', 0):g}%` at "
                        f"`{ps_e.get('leverage', 1):g}x`\n*{ps_e.get('rule', '')}*")
        fields[:3] = [
            {"name": f"🧬 {kind_title}", "value": what[:1024], "inline": True},
            {"name": "🎯 Execution", "value": levels[:1024], "inline": True},
            {"name": "💼 Position Size", "value": size[:1024], "inline": True},
        ]
        st = (evo.get("stats") or {}).get("test") or {}
        if st.get("growth") is not None:
            fields.append({"name": "📜 Strategy Record (test years, never used in the fit)",
                           "value": (f"`{st['growth']:+.1f}%` a year vs hold `{st['hold']:+.1f}%` | largest fall `{st['drawdown']:.0f}%` "
                                     f"(hold `{st['hold_drawdown']:.0f}%`)")[:1024], "inline": False})
        if evo.get("passes_fair_bar") is False:
            fields.insert(0, {"name": "⚠️ Strategy did NOT pass the fair bar",
                              "value": "It is the best one found so far; it did not beat holding the asset (and its own average size) on "
                                       "every year set. Trade it only if you accept that.", "inline": False})

        close_rec = signal_data.get("close_recommendation")
        if close_rec:
            fields.insert(0, {
                "name": (f"⚠️ CLOSE YOUR WHOLE {signal_data.get('close_recommended_direction', '')}: THE STRATEGY CLOSED IT"
                         if signal_data.get("closed_trade_id") else
                         f"⚠️ RECOMMENDATION: CLOSE THE OPEN {signal_data.get('close_recommended_direction', '')}"),
                "value": str(close_rec)[:1000],
                "inline": False,
            })
        inc_rec = signal_data.get("increase_recommendation")
        if inc_rec:
            fields.insert(0, {"name": f"📈 OPEN {raw_dir}: ADJUST TO TODAY'S STRATEGY POSITION", "value": str(inc_rec)[:1000], "inline": False})

        # The title says what the newest closed bar changed (open / hold / resize / side change / flat): a strategy position is held
        # for many days and must not read like a new trade each morning.
        act = evo_strategy.action(evo)
        head = {"open": "🚀", "flip": "⚠️", "close": "⚠️", "resize": "📐", "hold": "⏸️", "flat": "⏸️", "none": "⛔"}[act["code"]]
        embed = {
            "title": f"{head} {icon_emoji} {asset_id} {kind_title} — {act['text']} — {signal_date}",
            "description": f"**Asset:** {asset_name}",
            "color": color,
            "fields": fields,
            "footer": {"text": "Evo Trading Hub • one strategy per asset, evolved or network"},
            "timestamp": datetime.now(timezone.utc).isoformat(),   # when the card was made
        }

        files: Dict[str, Any] = {}
        png = evo_strategy.chart_png(asset_id, evo)
        if png:
            files["files[0]"] = (f"{asset_id}_strategy.png", png, "image/png")
            embed["image"] = {"url": f"attachment://{asset_id}_strategy.png"}
        if card_text.strip():
            # The whole card as saved in the trade journal, as a text attachment: the embed carries the main lines only.
            files[f"files[{len(files)}]"] = (f"{asset_id}_{signal_date}_card.txt", card_text.encode("utf-8"), "text/plain")
        extra_embeds: List[Dict[str, Any]] = []

        payload = {
            "username": self.bot_name,
            "avatar_url": self.avatar_url,
            "embeds": [embed] + extra_embeds,
        }

        # Route by channel purpose: "all_signals" channels get every card; "active_signals"
        # channels get only genuine LONG/SHORT entries (never ABSTAIN / no-trade updates).
        is_abstain = (
            "ABSTAIN" in raw_dir
            or raw_dir in ("0", "NO_TRADE", "NONE", "NEUTRAL", "")
            or "NO_TRADE" in str(signal_data.get("status", "")).upper()
            or "ABSTAIN" in str(signal_data.get("actionable_recommendation", "")).upper()
            or "ABSTAIN" in str(signal_data.get("status_badge", "")).upper()
            or "SKIP" in str(signal_data.get("actionable_recommendation", "")).upper()
        )
        is_active_trade = (
            (raw_dir in ("LONG", "SHORT") and not is_abstain)
            or bool(signal_data.get("close_recommendation"))
            or bool(signal_data.get("closed_trade_id"))
        )

        if webhook_url_override:
            targets = [{"name": "override", "webhook_url": webhook_url_override, "purposes": []}]
        else:
            wanted = [PURPOSE_ALL_SIGNALS] + ([PURPOSE_ACTIVE_SIGNALS] if is_active_trade else [])
            targets = self._targets(wanted)
        if not targets:
            return {"success": False, "error": "No Discord webhook URL configured: no enabled channel is set up to receive trade signals."}

        results = [self._post_embed(ch["webhook_url"], payload, files, ch.get("name", "channel")) for ch in targets]
        delivered = [r for r in results if r["success"]]
        result: Dict[str, Any] = {
            "success": bool(delivered),
            "channels": results,
            "crosspost_sent": any(
                PURPOSE_ACTIVE_SIGNALS in ch.get("purposes", []) and r["success"] for ch, r in zip(targets, results)
            ),
        }
        if delivered:
            result["status_code"] = delivered[0].get("status_code")
        else:
            result["error"] = "; ".join(f"{r['channel']}: {r.get('error', 'failed')}" for r in results)
        return result

    def test_connection(self, webhook_url: str) -> Dict[str, Any]:
        """Tests webhook validity by sending a ping message."""
        payload = {
            "username": self.bot_name,
            "avatar_url": self.avatar_url,
            "embeds": [
                {
                    "title": "✅ Evo Trading Hub Webhook Connection Verified",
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
        """Discord alert when a trade ends: the strategy went flat / changed side / reduced, its stop was touched, or it was closed by hand."""
        if webhook_url_override:
            urls = [webhook_url_override]
        else:
            urls = [ch["webhook_url"] for ch in self._targets([PURPOSE_CLOSED_TRADES])]
        if not urls:
            return {"success": False, "error": "No Discord webhook URL configured for closed signals (no enabled 'Closed trades' channel)."}

        asset_id = str(trade_data.get("asset_id", "ASSET")).upper().strip()
        asset_name = trade_data.get("asset_name") or asset_id
        direction = str(trade_data.get("direction", "LONG")).upper().strip()
        outcome = str(trade_data.get("outcome", "WIN")).upper().strip()
        entry_price = float(trade_data.get("entry_price", 0.0))
        exit_price = float(trade_data.get("exit_price", 0.0))
        pnl_pct = float(trade_data.get("pnl_pct", 0.0))
        dollar_pnl = float(trade_data.get("dollar_pnl", 0.0))
        exit_date = trade_data.get("exit_date", "")

        is_win = outcome == "WIN" or pnl_pct >= 0
        color = COLOR_LONG if is_win else COLOR_SHORT

        # Determine trigger reason (exit_reason is set by the journal for strategy and manual closes); exit_strategy names the kind of
        # strategy that ended it (evolved / network), else the one that opened it
        reason = str(trade_data.get("exit_reason") or "")
        from core import evo_strategy
        label = trade_data.get("exit_strategy") or evo_strategy.strategy_label(trade_data.get("evo_strategy"))
        if reason in ("strategy_flat", "strategy_flip"):
            what = "went flat" if reason == "strategy_flat" else "changed side"
            title = f"🧬 STRATEGY {'WENT FLAT' if reason == 'strategy_flat' else 'CHANGED SIDE'} — CLOSE THE WHOLE {direction} {asset_id}"
            desc = (f"The {label} for **{asset_name}** ({asset_id}) {what} after the close of `{exit_date}`. The journal "
                    f"closed the whole {direction} at that close, as the strategy was tested. Close your whole position.")
        elif reason == "strategy_reduce":
            frac = float(trade_data.get("closed_fraction_pct") or 0.0)
            title = f"🧬 STRATEGY REDUCED — {frac:.0f}% OF THE {direction} {asset_id} CLOSED"
            desc = (f"The {label} for **{asset_name}** ({asset_id}) cut the position from "
                    f"`{float(trade_data.get('from_x') or 0):.2f}x` to `{float(trade_data.get('to_x') or 0):.2f}x` of the share after the "
                    f"close of `{exit_date}`. The journal booked the {frac:.1f}% closed at that close as its own result (entry = the "
                    f"average entry of the position); the rest of the {direction} stays open.")
        elif reason == "manual":
            title = f"✋ CLOSED BY YOU — {direction} {asset_id}"
            desc = f"**{asset_name}** ({asset_id}) was closed by hand before its own exit."
        elif reason == "stop":
            title = f"🛑 STOP TOUCHED — {direction} {asset_id}"
            desc = f"**{asset_name}** ({asset_id}) moved far enough against the position to take the asset's whole share."
        else:
            title = f"🏁 TRADE CLOSED — {direction} {asset_id}"
            desc = f"**{asset_name}** ({asset_id}) was closed ({reason or 'no reason recorded'})."

        pnl_prefix = "+" if pnl_pct >= 0 else ""
        dollar_sign = "+" if dollar_pnl >= 0 else "-"

        fields = [
            {"name": "Direction", "value": f"**{direction}**", "inline": True},
            {"name": "Outcome", "value": f"**{'✅ WIN' if is_win else '❌ LOSS'}**", "inline": True},
            {"name": "Settlement Date", "value": f"`{exit_date}`", "inline": True},
            {"name": "Entry Price", "value": f"${entry_price:,.2f}" if entry_price >= 1 else f"${entry_price:,.4f}", "inline": True},
            {"name": "Exit Price", "value": f"${exit_price:,.2f}" if exit_price >= 1 else f"${exit_price:,.4f}", "inline": True},
            {"name": "Realized Return", "value": f"**{pnl_prefix}{pnl_pct:.2f}%**", "inline": True},
            {"name": "Net Dollar P&L", "value": f"**{dollar_sign}${abs(dollar_pnl):,.2f}**\n*(at the recorded position size)*", "inline": True},
        ]

        embed = {
            "title": title,
            "description": desc,
            "color": color,
            "fields": fields,
            "footer": {
                "text": "Evo Trading Hub • trade lifecycle monitor",
                "icon_url": self.avatar_url,
            },
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        payload = {
            "username": self.bot_name,
            "avatar_url": self.avatar_url,
            "embeds": [embed],
        }

        delivered, errors = 0, []
        for url in urls:
            try:
                resp = requests.post(url, json=payload, headers={"Content-Type": "application/json"}, timeout=12)
                if resp.status_code in [200, 204]:
                    delivered += 1
                else:
                    logger.warning(f"Discord rejected trade closure alert: HTTP {resp.status_code}: {resp.text}")
                    errors.append(f"HTTP {resp.status_code}: {resp.text}")
            except Exception as e:
                logger.error(f"Failed to post trade closure alert to Discord: {e}")
                errors.append(str(e))
        if delivered:
            logger.info(f"Dispatched trade closure alert to {delivered} Discord channel(s) for {asset_id} ({outcome})")
            return {"success": True, "delivered": delivered}
        return {"success": False, "error": "; ".join(errors)}
