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

from pathlib import Path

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
        bot_name: str = "OmniKNN Trading Hub",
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
        """
        Sends an institutional-grade Discord Rich Embed trade signal card
        with embedded native MATLAB forecast chart image and comprehensive metrics.
        """
        # Channel routing (by purpose) is resolved once the card is built, below.

        raw_dir = str(signal_data.get("direction", "ABSTAIN")).upper()
        asset_id = str(signal_data.get("asset_id", "ASSET")).upper().strip()
        asset_name = signal_data.get("asset_name") or asset_id
        signal_date = signal_data.get("date", "")
        entry = float(signal_data.get("entry_price", 0.0))
        tp = float(signal_data.get("take_profit", 0.0))
        sl = float(signal_data.get("stop_loss", 0.0))
        # Which fan line the take-profit is: fan P95 / P5 in the averaged-fan bracket, otherwise the median.
        if signal_data.get("tp_capped") and signal_data.get("tp_cap_pct"):
            tp_tag = f"TP ({'-' if 'SHORT' in str(signal_data.get('direction', '')).upper() else '+'}{float(signal_data['tp_cap_pct']):g}% cap)"
        elif signal_data.get("bracket_rule") == "fan_p95_p5":
            tp_tag = "TP (P5)" if "SHORT" in str(signal_data.get("direction", "")).upper() else "TP (P95)"
        else:
            tp_tag = "TP (P50)"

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
            except Exception as e:
                logger.debug(f"best-effort step skipped ({type(e).__name__}: {e})")
        th_pct = th * 100 if 0 < th <= 1.0 else th

        regime_name = signal_data.get("regime_name", "UNKNOWN")

        # Consensus & Agreement
        models_agree = str(signal_data.get("agreement_models", ""))
        models_pct = float(signal_data.get("agreement_pct", 0.0))
        if not models_agree or models_pct == 0.0:
            if "Model Agreement:" in card_text:
                try:
                    models_agree = card_text.split("Model Agreement:")[1].split("\n")[0].strip()
                except Exception as e:
                    logger.debug(f"best-effort step skipped ({type(e).__name__}: {e})")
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
        vw = (signal_data.get("card_details") or {}).get("vote_weight_pct")
        if vw is not None:   # the confidence weighs each model by its vote weight: 11 of 21 models can carry 97% of the vote
            consensus_field_val += f", {vw:.1f}% of the vote weight"

        if "ABSTAIN" in raw_dir:
            exec_levels_val = f"**Entry:** `{fmt_price(entry)}`\n**{tp_tag}:** `N/A (Abstaining)`\n**SL (Tail):** `N/A (Abstaining)`"
            rr_field_val = f"**Ratio:** `N/A`\n**Consensus:** {consensus_field_val}\n**Horizon:** `{horizon_str}`"
        else:
            tp_sign, sl_sign = ("-", "+") if "SHORT" in raw_dir else ("+", "-")   # asset moves: a SHORT's target lies below its entry
            exec_levels_val = (f"**Entry:** `{fmt_price(entry)}`\n**{tp_tag}:** `{fmt_price(tp)}` *({tp_sign}{tp_pct:.1f}%)*\n"
                               f"**SL (Tail):** `{fmt_price(sl)}` *({sl_sign}{sl_pct:.1f}%)*")
            rr_field_val = f"**Ratio:** `1 : {rr:.2f}`\n**Consensus:** {consensus_field_val}\n**Horizon:** `{horizon_str}`"
        cd = signal_data.get("card_details") or {}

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

        # Trade module "evo" (core/evo_strategy.py): the asset's evolved strategy decides; the KNN only gives the ranges below.
        evo = signal_data.get("evo_strategy") if signal_data.get("trade_module") == "evo" else None
        if evo is not None:
            ps_e = signal_data.get("position_size") or {}
            from core import evo_strategy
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
                {"name": "🧬 Evolved Strategy", "value": what[:1024], "inline": True},
                {"name": "🎯 Execution", "value": levels[:1024], "inline": True},
                {"name": "💼 Position Size", "value": size[:1024], "inline": True},
            ]
            st = (evo.get("stats") or {}).get("test") or {}
            if st.get("growth") is not None:
                fields.append({"name": "📜 Strategy Record (test years, never used in the fit)",
                               "value": (f"`{st['growth']:+.1f}%` a year vs hold `{st['hold']:+.1f}%` | largest fall `{st['drawdown']:.0f}%` "
                                         f"(hold `{st['hold_drawdown']:.0f}%`)")[:1024], "inline": False})
            fields.append({"name": "📐 KNN (ranges only)", "value": f"The KNN's own call was `{signal_data.get('knn_direction') or 'n/a'}`; "
                           "it does not decide this trade.", "inline": False})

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
            fields.insert(0, {"name": (f"📈 OPEN {raw_dir}: ADJUST TO TODAY'S STRATEGY POSITION" if evo is not None
                                       else f"📈 RECOMMENDATION: CONSIDER INCREASING THE OPEN {raw_dir}"),
                              "value": str(inc_rec)[:1000], "inline": False})

        # Position size: the % of capital to put in as margin (Settings), and what the stop and the target do to the capital
        ps = signal_data.get("position_size") or {}
        if ps.get("margin_pct", 0) > 0 and "ABSTAIN" not in raw_dir and evo is None:
            probe = f" (short probe: {ps['short_probe_scale']:.0%} of normal)" if ps.get("short_probe_scale") else ""
            from core.evo_strategy import usd
            cap = float(ps.get("capital") or 1000.0)      # dollars on the capital next to every % (user 2026-11-17)
            fields.append({
                "name": f"💼 Position Size (% of your capital, {usd(100, cap)})",
                "value": (
                    f"• **Margin:** `{ps['margin_pct']:g}%` ({usd(ps['margin_pct'], cap)}) of capital{probe} | notional "
                    f"`{ps.get('notional_pct', 0):g}%` ({usd(ps.get('notional_pct', 0), cap)}) at `{ps.get('leverage', 1):g}x`\n"
                    f"• **At the stop-loss:** `{ps.get('loss_at_stop_pct', 0):+.1f}%` ({usd(ps.get('loss_at_stop_pct', 0), cap)}) of capital | "
                    f"**At the take-profit:** `{ps.get('gain_at_tp_pct', 0):+.1f}%` ({usd(ps.get('gain_at_tp_pct', 0), cap)}) of capital\n"
                    + (f"• **Trend sizing:** {ps['trend_label']} (base `{ps.get('base_margin_pct', 0):g}%` → `{ps['margin_pct']:g}%`)\n"
                       if ps.get("trend_label") else "")
                    + f"• *Settings: {ps.get('rule', '')}*"
                ),
                "inline": False,
            })
        if evo is not None:
            pass          # the three fields above already say what the strategy does and why
        elif "ABSTAIN" in raw_dir:
            # The card's own reason (MATLAB's gate, or the rule that overrode MATLAB's call); it used to say "The model abstains." always.
            why = (signal_data.get("actionable_reason") or signal_data.get("governance_note") or signal_data.get("risk_gate")
                   or "The model abstains.")
            vote = cd.get("raw_consensus") or ""
            fields.append({
                "name": "🛡️ Why No Trade",
                "value": ((f"**Daily vote:** {vote}\n" if vote else "") + f"{why}\nNo position: capital stays in cash.")[:1024],
                "inline": False,
            })
        elif cd.get("status_str"):
            fields.append({"name": "🧭 Status", "value": str(cd["status_str"])[:1024], "inline": False})

        if "ABSTAIN" not in raw_dir and cd.get("liq_price") and evo is None:
            lev_txt = f"`{cd.get('leverage')}x`" + (f" (auto-reduced from {cd.get('leverage_requested')}x: liquidation lay before the stop)"
                                                    if cd.get("leverage_auto_reduced") else "")
            lines = [f"• **Leverage:** {lev_txt} | **max safe** `{cd.get('max_safe_leverage')}x` (above it liquidation comes before the stop)",
                     f"• **Liquidation:** `{fmt_price(cd['liq_price'])}` ({_num(cd, 'liq_dist_pct') or 0:+.1f}% from entry"
                     + (f", {cd['mmr_pct']:g}% MMR)" if cd.get("mmr_pct") is not None else ")")]
            if _num(cd, "net_leveraged_tp_pct") is not None and _num(cd, "net_leveraged_sl_pct") is not None:
                lines.append(f"• **Net of 21-day funding ({_num(cd, 'funding_acc_pct') or 0:.2f}%):** TP `{cd['net_leveraged_tp_pct']:+.1f}%` | "
                             f"SL `{cd['net_leveraged_sl_pct']:+.1f}%` of the margin")
            fields.append({"name": "⚙️ Leverage & Liquidation", "value": "\n".join(lines)[:1024], "inline": False})

        fc_lines = []
        if _num(cd, "expected_move_pct") is not None:
            fc_lines.append(f"• **Expected move:** `{cd['expected_move_pct']:+.1f}%` over 21 bars (fan mean"
                            + (f", {cd['range_note']})" if cd.get("range_note") else ")"))
        if cd.get("range_p5") and cd.get("range_p95"):
            fc_lines.append(f"• **Range:** `{fmt_price(cd['range_p5'])}` (P5) → `{fmt_price(cd['range_p95'])}` (P95)")
        ag = cd.get("timescale_agreement") or {}
        if ag.get("n_voices"):
            need = f"; a LONG needs {cd['min_agree']} of 7 up, a SHORT {cd['min_agree']} of 7 down" if cd.get("min_agree") else ""
            fc_lines.append(f"• **Timescale KNNs:** `{ag.get('n_up')} up / {ag.get('n_down')} down` of {ag['n_voices']}{need}")
        if cd.get("analog_n_days"):
            fc_lines.append(f"• **Daily analogs:** {cd.get('analog_n')} from {cd['analog_n_days']} distinct days in "
                            f"{cd.get('analog_n_months')} months; {cd.get('analog_up_weight_pct')}% of their weight ends higher")
        if cd.get("regime_no_edge"):
            fc_lines.append("• **Regime note:** this regime showed no edge on its training years; it trades anyway")
        if fc_lines:
            fields.append({"name": "🔭 21-Bar Forecast", "value": "\n".join(fc_lines)[:1024], "inline": False})

        # Historical Accuracy validation badge if available
        acc = signal_data.get("historical_accuracy", {})
        if evo is not None:
            acc = {}          # the KNN's accuracy says nothing about a trade the evolved strategy decides
        if acc and acc.get("available") and (acc.get("walk_forward_accuracy_pct") is not None or acc.get("directional_accuracy_pct", 0) > 0):
            wf_acc = acc.get("walk_forward_accuracy_pct")
            ci = acc.get("walk_forward_ci95") or {}
            ci_str = f" [95% CI {ci.get('low')}-{ci.get('high')}%]" if ci.get("low") is not None else ""
            trades_str = f" on {acc.get('walk_forward_independent_trades')} trades" if acc.get("walk_forward_independent_trades") is not None else ""
            base_str = f" (blind guess {acc.get('walk_forward_baseline_pct')}%)" if acc.get("walk_forward_baseline_pct") is not None else ""
            lines = []
            if wf_acc is not None:
                lines.append(f"**Held-out years:** `{wf_acc:.1f}%`{ci_str}{trades_str}{base_str}")
            if acc.get("directional_accuracy_pct", 0) > 0:
                lines.append(f"**Realistic Backtest:** `{acc['directional_accuracy_pct']:.1f}%` Win | **PF:** `{acc['profit_factor']:.2f}` | **Sharpe:** `{acc['sharpe']:.2f}` ({acc.get('active_trades', 0)} trades)")
            fields.append({
                "name": "🎯 Accuracy on Held-Out Years",
                "value": "\n".join(lines),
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

        embed = {
            "title": (f"⚠️ {icon_emoji} {asset_id} Signal Flip — Close Advice — {signal_date}" if close_rec
                      else f"📈 {icon_emoji} {asset_id} Signal Confirmed — Consider Adding — {signal_date}" if inc_rec
                      else f"🚀 {icon_emoji} {asset_id} Trade Signal Card — {signal_date}"),
            "description": (f"**Asset:** {asset_name} | **Module:** evolved strategy (the KNN draws the ranges only)" if evo is not None
                            else f"**Asset:** {asset_name} | **Status:** `{status}`"),
            "color": color,
            "fields": fields,
            "footer": {
                "text": "OmniKNN Trading Prediction Hub • Institutional Quantitative Intelligence",
            },
            "timestamp": datetime.now(timezone.utc).isoformat(),   # when the card was made (was a fixed 18:00 UTC: Discord showed 7 PM)
        }

        if evo is not None:
            # The title says what the newest closed bar changed (open / hold / resize / side change / flat), not "Trade Signal Card":
            # a strategy position is held for many days and must not read like a new trade each morning.
            act = evo_strategy.action(evo)
            head = {"open": "🚀", "flip": "⚠️", "close": "⚠️", "resize": "📐", "hold": "⏸️", "flat": "⏸️", "none": "⛔"}[act["code"]]
            embed["title"] = f"{head} {icon_emoji} {asset_id} Evolved Strategy — {act['text']} — {signal_date}"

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
        extra_embeds = []
        if evo is not None:
            # The strategy's own chart leads; the KNN's forecast chart (its target and stop are NOT this trade's) follows in a second
            # embed that says so.
            png = evo_strategy.chart_png(asset_id, evo)
            if png:
                knn_file = files.get("files[0]")
                files = {"files[0]": (f"{asset_id}_strategy.png", png, "image/png")}
                embed["image"] = {"url": f"attachment://{asset_id}_strategy.png"}
                if knn_file:
                    files["files[1]"] = knn_file
                    extra_embeds.append({"title": f"📐 {asset_id} KNN ranges (not deciding this trade)", "color": COLOR_ABSTAIN,
                                         "description": "The KNN's forecast range. Any target / stop drawn on it is the KNN's own, not the strategy's.",
                                         "image": {"url": f"attachment://{knn_file[0]}"}})
            elif "image" in embed:
                embed["footer"] = {"text": "Chart: the KNN's forecast range; its target / stop are not this trade's."}
        if card_text.strip():
            # The whole card as saved in the trade journal, as a text attachment: the embed carries the main lines only.
            files[f"files[{len(files)}]"] = (f"{asset_id}_{signal_date}_card.txt", card_text.encode("utf-8"), "text/plain")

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
        tp_price = float(trade_data.get("take_profit", 0.0))
        sl_price = float(trade_data.get("stop_loss", 0.0))
        pnl_pct = float(trade_data.get("pnl_pct", 0.0))
        dollar_pnl = float(trade_data.get("dollar_pnl", 0.0))
        exit_date = trade_data.get("exit_date", "")

        is_win = outcome == "WIN" or pnl_pct >= 0
        color = COLOR_LONG if is_win else COLOR_SHORT

        # Determine trigger reason (exit_reason is set by the journal for evolved-strategy and manual closes)
        reason = str(trade_data.get("exit_reason") or "")
        if reason in ("strategy_flat", "strategy_flip"):
            what = "went flat" if reason == "strategy_flat" else "changed side"
            title = f"🧬 STRATEGY {'WENT FLAT' if reason == 'strategy_flat' else 'CHANGED SIDE'} — CLOSE THE WHOLE {direction} {asset_id}"
            desc = (f"The evolved strategy for **{asset_name}** ({asset_id}) {what} after the close of `{exit_date}`. The journal "
                    f"closed the whole {direction} at that close, as the strategy was tested. Close your whole position.")
        elif reason == "strategy_reduce":
            frac = float(trade_data.get("closed_fraction_pct") or 0.0)
            title = f"🧬 STRATEGY REDUCED — {frac:.0f}% OF THE {direction} {asset_id} CLOSED"
            desc = (f"The evolved strategy for **{asset_name}** ({asset_id}) cut the position from "
                    f"`{float(trade_data.get('from_x') or 0):.2f}x` to `{float(trade_data.get('to_x') or 0):.2f}x` of the share after the "
                    f"close of `{exit_date}`. The journal booked the {frac:.1f}% closed at that close as its own result (entry = the "
                    f"average entry of the position); the rest of the {direction} stays open.")
        elif reason == "manual":
            title = f"✋ CLOSED BY YOU — {direction} {asset_id}"
            desc = f"**{asset_name}** ({asset_id}) was closed by hand before its own exit."
        elif reason == "stop" and str(trade_data.get("trade_module") or "") == "evo":
            title = f"🛑 STOP TOUCHED — {direction} {asset_id}"
            desc = f"**{asset_name}** ({asset_id}) moved far enough against the position to take the asset's whole share."
        elif tp_price > 0 and abs(exit_price - tp_price) / tp_price < 0.001:
            title = f"🎯 TAKE-PROFIT TARGET HIT — {direction} {asset_id}"
            desc = f"**{asset_name}** ({asset_id}) has reached its quantitative **Take-Profit** target."
        elif sl_price > 0 and abs(exit_price - sl_price) / sl_price < 0.001:
            title = f"🛑 STOP-LOSS TRIGGERED — {direction} {asset_id}"
            desc = f"**{asset_name}** ({asset_id}) touched its adverse tail **Stop-Loss** and was safely closed."
        else:
            title = f"⏳ 21-BAR HORIZON REACHED — {direction} {asset_id}"
            desc = f"**{asset_name}** ({asset_id}) reached the maximum holding period (21 daily bars) and was closed at the market price."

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
                "text": "OmniKNN™ Automated Trade Lifecycle Monitor",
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
