"""
Trading hub pipeline (trading_evo: one strategy per asset, evolved or a network, whichever its last training picked; the KNN was
stripped from this app on 2026-12-03).

One asset's run: fresh prices -> the asset's strategy reads the last closed bar (MATLAB make_inputs, ~20 s; core/evo_strategy.py)
-> the journal books what the reading ends -> the card (direction, size, leverage, stop) -> journal + Discord for the assets ticked under
Settings 'Trading'. Page loads build the card from the saved reading (load_matlab_signal: the name is kept for the API).
"""

from __future__ import annotations

import json
import logging
import math
import os
import subprocess
import threading
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except Exception:  # python-dotenv is optional
    pass

import pandas as pd

from core import app_settings
from core import evo_strategy
from core.data_engine import DataEngine, data_is_current, get_asset_by_id, load_assets_registry
from core.journal import TradeJournal
from core.notifier import SignalNotifier, legacy_channels, normalize_channels
from core.risk_limits import DEFAULT_MAX_PER_CLUSTER, check_new_position, cluster_of

# One MATLAB batch job at a time: every job spins up a parfor pool sized to the CPU, and two at once
# (e.g. a scheduled run plus a manual backtest) exhaust RAM/CPU and can hang the whole machine.
_MATLAB_RUN_LOCK = threading.Lock()


class RunCancelled(RuntimeError):
    """A scenario run stopped by Cancel in the web front: from that point nothing is journaled or posted."""


# Cancel stops EVERY scenario run in flight, not only the job whose banner was clicked (a cancelled job's asset that
# was still finishing once posted its card next to the new job's). Each run takes the epoch when it starts; Cancel bumps
# it and kills the runs' child processes, and a run from an older epoch stops at its next checkpoint.
_RUNS_LOCK = threading.Lock()
_cancel_epoch = 0
_live_runs = 0
_live_children: set = set()


def current_run_epoch() -> int:
    with _RUNS_LOCK:
        return _cancel_epoch


def _check_not_cancelled(epoch: int, asset_id: str) -> None:
    if epoch != _cancel_epoch:
        raise RunCancelled(f"{asset_id} run cancelled: nothing journaled or posted.")


def _kill_tree(pid: int) -> None:
    try:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
    except Exception as e:
        logger.warning(f"Could not kill process tree {pid}: {e}")


def _track_child(pid: int, epoch: int) -> bool:
    """Register a run's child process so Cancel can kill it. False (and the process is killed) if Cancel came first."""
    with _RUNS_LOCK:
        if epoch == _cancel_epoch:
            _live_children.add(pid)
            return True
    _kill_tree(pid)
    return False


def _untrack_child(pid: int) -> None:
    with _RUNS_LOCK:
        _live_children.discard(pid)


def cancel_all_runs() -> int:
    """Stop every scenario run in flight (background jobs and single-asset runs alike) and kill their MATLAB / research
    processes. Returns how many runs were in flight."""
    global _cancel_epoch
    with _RUNS_LOCK:
        _cancel_epoch += 1
        runs = _live_runs
        pids = list(_live_children)
        _live_children.clear()
    for pid in pids:
        _kill_tree(pid)
    logger.info(f"Cancel: stopping {runs} run(s) in flight, killed {len(pids)} process tree(s).")
    return runs


logger = logging.getLogger("Evo-Pipeline")

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
MATLAB_DIR = Path(__file__).resolve().parent.parent / "matlab_engine"
MATLAB_DATA_DIR = MATLAB_DIR / "data"
CONFIG_DIR.mkdir(parents=True, exist_ok=True)
MATLAB_DATA_DIR.mkdir(parents=True, exist_ok=True)


def _to_float_or_none(val: Any) -> Optional[float]:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if f == f and abs(f) != float("inf") else None


def round_price(x: Any) -> float:
    """A price level kept to 6 significant digits, at least 2 decimals: 4381.26, 157.394, 1.11862. round(x, 2) turned EUR_USD's
    1.1186 entry into 1.12 and its take-profit / stop into the same few cents, which the trade monitor then checked."""
    v = _to_float_or_none(x)
    if v is None or not math.isfinite(v) or v == 0:
        return 0.0
    return round(v, max(2, 5 - int(math.floor(math.log10(abs(v))))))


class TradingPipeline:
    """Runs each asset's strategy (evolved or network), builds its card, journals and posts it."""

    # A built card is reused while no input file changed and for at most _SIGNAL_CACHE_TTL seconds (one folder scan per request,
    # _STAMP_MEMO_S); the hub's background warmer rebuilds the cards once the files settle, so a page load finds them ready.
    _SIGNAL_CACHE_TTL = 3 * 3600.0
    _STAMP_MEMO_S = 1.0
    CARD_WARM_EVERY_S = 30.0
    CARD_SETTLE_S = 20.0
    READINGS_REFRESH_EVERY_S = 1800

    def __init__(self):
        self.data_engine = DataEngine()
        self.journal = TradeJournal()
        self.settings = self._load_settings()
        self.notifier = SignalNotifier(
            webhook_url=self.settings.get("discord_webhook_url"),
            bot_name=self.settings.get("discord_bot_name", "Evo Trading Hub"),
            avatar_url=self.settings.get("discord_avatar_url"),
            active_signals_webhook_url=self.settings.get("discord_active_signals_webhook_url"),
            closed_signals_webhook_url=self.settings.get("discord_closed_signals_webhook_url"),
            channels=self.settings.get("discord_channels"),
        )
        # Every trade closure (whichever code path detects it) is announced through this hook.
        TradeJournal.register_closure_hook(self._send_closure_alert)
        try:
            from core.scheduler import get_scheduler
            self.scheduler = get_scheduler(pipeline=self)
        except Exception as e:
            logger.warning(f"Could not initialize DailyAutoRunScheduler: {e}")
            self.scheduler = None
        # Background refresh of the day's prices (see start_readings_refresh); switched on by the hub launcher only.
        self.readings_refresh_enabled = False
        self._readings_lock = threading.Lock()
        self._readings_state: Dict[str, Any] = {"running": False, "run_id": 0, "started_at": None, "finished_at": None,
                                                "updated": False, "updated_assets": [], "message": ""}

    def _send_closure_alert(self, trade: Dict[str, Any]) -> bool:
        """Closure-alert hook. Returns True when delivered (or when no webhook is configured)."""
        res = self.notifier.send_trade_closure_alert(trade)
        if res.get("success"):
            return True
        # Nothing configured is not a delivery failure worth retrying for days.
        return str(res.get("error", "")).startswith("No Discord webhook URL")

    def _load_settings(self) -> Dict[str, Any]:
        p = CONFIG_DIR / "app_settings.json"
        data: Dict[str, Any] = {}
        if p.exists():
            try:
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception as e:
                logger.warning(f"Error loading app_settings.json: {e}")

        # Ensure API key exists (check env, then settings, or generate secure key)
        env_key = os.getenv("OMNIKNN_API_KEY", "").strip()
        if env_key:
            data["api_key"] = env_key
        elif not data.get("api_key"):
            data["api_key"] = f"omniknn_{secrets.token_hex(20)}"
            try:
                with open(p, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2)
            except Exception as e:
                logger.warning(f"Failed to persist generated api_key to {p}: {e}")

        defaults = dict(app_settings.DEFAULTS)   # core/app_settings.py: every default in one place
        for k, v in defaults.items():
            if k not in data:
                data[k] = v

        # Discord channels: {id, name, webhook_url, purposes[], enabled}. Older installs only had the
        # three fixed URLs, so migrate them once into the channel list.
        if "discord_channels" in data:
            data["discord_channels"] = normalize_channels(data["discord_channels"])
        else:
            data["discord_channels"] = legacy_channels(
                data.get("discord_webhook_url"),
                data.get("discord_active_signals_webhook_url"),
                data.get("discord_closed_signals_webhook_url"),
            )
        return data

    def get_api_key(self) -> str:
        """Returns the active API key (from environment or settings)."""
        return os.getenv("OMNIKNN_API_KEY", "").strip() or self.settings.get("api_key", "")

    def verify_api_key(self, provided_key: Optional[str]) -> bool:
        """Securely verifies a provided API key using constant-time comparison."""
        active_key = self.get_api_key()
        if not active_key or not provided_key:
            return False
        return secrets.compare_digest(provided_key.strip(), active_key.strip())

    def regenerate_api_key(self) -> str:
        """Generates a new secure API key and persists it to settings."""
        new_key = f"omniknn_{secrets.token_hex(20)}"
        self.settings["api_key"] = new_key
        self.save_settings({"api_key": new_key})
        logger.info("API key was regenerated successfully.")
        return new_key

    def save_settings(self, new_settings: Dict[str, Any]) -> None:
        """Saves settings to config/app_settings.json."""
        new_settings = dict(new_settings)
        if "discord_channels" in new_settings:
            # strict: a malformed webhook URL raises ValueError (the API turns it into HTTP 400)
            new_settings["discord_channels"] = normalize_channels(new_settings["discord_channels"], strict=True)
        if isinstance(new_settings.get("traded_assets"), list):
            new_settings["traded_assets"] = sorted({str(a).strip().upper() for a in new_settings["traded_assets"] if str(a).strip()})
        self.settings.update(new_settings)
        p = CONFIG_DIR / "app_settings.json"
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.settings, f, indent=2)

        # Update notifier instance
        self.notifier.webhook_url = self.settings.get("discord_webhook_url")
        self.notifier.bot_name = self.settings.get("discord_bot_name", "Evo Trading Hub")
        self.notifier.avatar_url = self.settings.get("discord_avatar_url")
        self.notifier.active_signals_webhook_url = self.settings.get("discord_active_signals_webhook_url")
        self.notifier.closed_signals_webhook_url = self.settings.get("discord_closed_signals_webhook_url")
        self.notifier.channels = self.settings.get("discord_channels")

    def _inputs_stamp_memo(self, fresh: bool = False) -> Tuple[int, ...]:
        """_signal_inputs_stamp, reused for _STAMP_MEMO_S (one scan serves every asset of a page load); fresh=True rescans."""
        import time as _time
        memo = self.__dict__.get("_stamp_memo")
        now = _time.time()
        if not fresh and memo and now - memo[0] < self._STAMP_MEMO_S:
            return memo[1]
        st = self._signal_inputs_stamp()
        self.__dict__["_stamp_memo"] = (now, st)
        return st

    @staticmethod
    def _price_file_tail(path: str) -> str:
        """The date of a price file's last row (its first field), read from the end of the file only."""
        try:
            with open(path, "rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - 512))
                lines = [ln for ln in f.read().splitlines() if ln.strip()]
            return lines[-1].split(b",", 1)[0].decode("ascii", "replace")[:10] if lines else ""
        except OSError:
            return ""

    @classmethod
    def _signal_inputs_stamp(cls) -> Tuple[int, int, int]:
        """(newest modification time, file count, last dates of the price files) of the data, model, config and journal folders.
        A price file (<ID>_1d.csv) counts only by its LAST DATE: the live price board writes the live quote into today's bar about
        once a minute while a page is open (data_engine._update_csv_latest_price), and the cards are built from closed bars, so that
        must not throw every card away each minute (2026-11-23: it did, and the Market Matrix took a minute to load). A new bar, a
        run or a refresh still changes the stamp (new last date, new signal / reading files)."""
        root = Path(__file__).resolve().parent.parent
        newest, count, tails = 0, 0, []
        for d, nested in ((root / "matlab_engine" / "data", False), (root / "data_cache", False), (root / "config", False),
                          (root / "journal", False), (root / "models", True)):
            if not d.exists():
                continue
            walker = os.walk(d) if nested else [(str(d), [], [e.name for e in os.scandir(d) if e.is_file()])]
            for base, _dirs, files in walker:
                for name in files:
                    fp = os.path.join(base, name)
                    count += 1
                    if name.endswith("_1d.csv"):
                        tails.append(f"{name}:{cls._price_file_tail(fp)}")
                        continue
                    try:
                        m = os.stat(fp).st_mtime_ns
                    except OSError:
                        continue
                    newest = max(newest, m)
        return newest, count, hash(tuple(sorted(tails)))

    def load_matlab_signal(self, asset_id: str, df: Optional[pd.DataFrame] = None, refresh: bool = True) -> Optional[Dict[str, Any]]:
        """The asset's card from its strategy's saved reading. refresh=False (page loads): the cached card when nothing changed."""
        if refresh or df is not None:
            return self._load_matlab_signal_built(asset_id, df=df, refresh=refresh)
        import copy
        import time as _time
        key = asset_id.strip().upper()
        try:
            settings_key = json.dumps(self.settings, sort_keys=True, default=str)
        except Exception:
            settings_key = repr(sorted(self.settings.items()))
        stamp = (self._inputs_stamp_memo(), settings_key)
        lock = self.__dict__.setdefault("_signal_cache_lock", threading.Lock())
        with lock:
            cache = self.__dict__.setdefault("_signal_cache", {})
            hit = cache.get(key)
            if hit and hit[0] == stamp and _time.time() - hit[1] < self._SIGNAL_CACHE_TTL:
                return copy.deepcopy(hit[2])
        sig = self._load_matlab_signal_built(asset_id, df=None, refresh=False)
        with lock:
            # Store only if nothing changed while the card was built (a run writing files meanwhile)
            if self._inputs_stamp_memo(fresh=True) == stamp[0]:
                cache[key] = (stamp, _time.time(), copy.deepcopy(sig))
        return sig

    def _load_matlab_signal_built(self, asset_id: str, df: Optional[pd.DataFrame] = None, refresh: bool = True) -> Optional[Dict[str, Any]]:
        """The asset's card from the prices and its strategy's saved reading (None when it has no strategy file)."""
        clean_id = asset_id.strip().upper()
        if evo_strategy.load_strategy(clean_id) is None:
            return None
        return self._evo_only_signal(clean_id, df)

    def _evo_only_signal(self, asset_id: str, df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """
        The asset's card: prices from the price file (or `df`), the decision from the strategy's saved reading (_apply_evo_module).
        """
        clean = asset_id.strip().upper()
        info = get_asset_by_id(clean) or {"id": clean, "name": clean, "symbol": clean}
        if df is None:
            try:
                px = pd.read_csv(MATLAB_DATA_DIR / f"{clean}_1d.csv")
                px["Date"] = pd.to_datetime(px["Date"].astype(str).str[:10])
                df = px.drop_duplicates("Date", keep="last").set_index("Date").sort_index()
            except Exception as e:
                logger.warning(f"{clean}: price file not read for the strategy card ({e})")
                df = None
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        dates = [d.strftime("%Y-%m-%d") for d in df.index] if df is not None and len(df) else []
        closed = [d for d in dates if d < today]           # a bar dated today (UTC) is still forming
        entry = float(df["Close"].iloc[-1]) if dates else 0.0
        signal: Dict[str, Any] = {
            "asset_id": clean, "asset_name": info.get("name", clean), "symbol": info.get("symbol", clean),
            "date": today, "feature_date": closed[-1] if closed else None,
            "last_bar_partial": bool(dates) and dates[-1] >= today,
            "entry_price": entry, "direction": "ABSTAIN", "status_badge": "ABSTAIN", "status": "NO_TRADE",
            "take_profit": 0.0, "stop_loss": 0.0, "tp_pct": 0.0, "sl_pct": 0.0, "risk_reward": 0.0,
            "exit_date": None, "dates": [], "forecast_prices": None, "range_source": "none",
            "confidence": None, "agreement_models": "", "agreement_pct": None, "num_agree": 0, "num_active": 0,
            "regime": None, "regime_name": "", "card_text": "", "discord_dispatched": False,
            "historical_accuracy": {"available": False},
        }
        if df is not None and len(df):
            tail = df.tail(60)
            signal["chart_history"] = {
                "dates": [d.strftime("%Y-%m-%d") for d in tail.index],
                **{k.lower(): [round(float(x), 4 if k != "Volume" else 2) for x in tail[k]] for k in ("Open", "High", "Low", "Close", "Volume")
                   if k in tail.columns},
            }
        self._apply_evo_module(signal, clean)
        self._annotate_position_limits(signal)
        return signal

    def _apply_evo_module(self, signal: Dict[str, Any], asset_id: str) -> None:
        """
        The asset's strategy (core/evo_strategy.py; evolved or network, the card names which) sets the card's direction and size from
        its reading of the last closed bar.
        No take-profit; the stop is the move that takes the asset's whole share. A missing or out-of-date reading is NO TRADE with the
        reason, and so is a reading made by a strategy file the Retrain has since replaced (its position is not the new strategy's; a
        run of the asset reads the new one). A strategy that failed the fair bar still makes the card, flagged.
        """
        clean = asset_id.strip().upper()
        r = evo_strategy.reading(clean)
        strat_now = evo_strategy.load_strategy(clean)
        bar = str(signal.get("feature_date") or "")[:10]
        problem = None
        if r is None:
            problem = "no reading yet (run the asset)"
        elif not evo_strategy.reading_is_current(clean, r, strat_now):
            problem = (f"its saved reading ({r.get('bar_date')}) was made by the strategy it had before its last Retrain "
                       "(run the asset to read the new one)")
            r = None
        elif bar and str(r.get("bar_date") or "") < bar:
            problem = f"its reading is from {r.get('bar_date')}, older than the last closed bar {bar} (run the asset)"
        if r is not None and not problem:
            r = self._evo_from_held_size(clean, r)
        entry = float(signal.get("entry_price") or 0.0)
        # every traded asset is sized on its own capital (Settings capital_per_asset, $100; 2026-11-21), not a split of the total
        capital = app_settings.asset_capital(self.settings)
        sz = None if problem else evo_strategy.sizing(float(r["position"]), entry, 1, capital, r.get("previous_position"),
                                                      min_leverage=app_settings.min_leverage(self.settings))
        d = "ABSTAIN" if problem else {"LONG": "LONG", "SHORT": "SHORT"}.get(str(r["direction"]).upper(), "ABSTAIN")
        trade = d in ("LONG", "SHORT")
        signal["trade_module"] = "evo"
        signal["direction"] = d
        signal["status"] = "ACTIVE_TRADE" if trade else "NO_TRADE"
        # 'evolved strategy' / 'network strategy': the reading's kind, or the file's when there is no usable reading
        label = evo_strategy.strategy_label(r if r is not None else strat_now)
        signal["status_badge"] = d if trade else ("NO TRADE (strategy reading missing)" if problem else f"FLAT ({label})")
        signal["engine"] = f"{label.capitalize()} (per asset)"
        signal["take_profit"], signal["tp_pct"], signal["risk_reward"] = 0.0, 0.0, 0.0
        signal["stop_loss"] = round_price(sz["stop_price"]) if trade and sz.get("stop_price") else 0.0
        signal["sl_pct"] = round(float(sz["liq_move_pct"]), 2) if signal["stop_loss"] else 0.0
        if problem:
            reason = f"{label.capitalize()}: {problem}."
        else:
            reason = (f"{label.capitalize()} reads {r['direction']} after the close of {r['bar_date']} "
                      f"(position {float(r['position']):+.2f}x of the asset's share).")
        signal["actionable_reason"] = reason
        signal["governance_note"] = reason
        signal.pop("risk_gate", None)
        if trade:
            # At the stop the position loses ~0.95 of the share; with no stop (position under the share) the most it can lose is the
            # isolated margin it holds (the order itself at 1x), not the whole share
            cut = (-min(sz["notional_pct"] * signal["sl_pct"] / 100.0, sz["share_pct"]) if signal["stop_loss"]
                   else -float(sz.get("total_margin_pct", sz["share_pct"])))
            signal["position_size"] = {
                "margin_pct": round(sz["margin_pct"], 2), "notional_pct": round(sz["notional_pct"], 2),
                "leverage": round(sz["leverage"], 4), "exchange_leverage": sz["exchange_leverage"], "whole_share_margin": True,
                "loss_at_stop_pct": round(cut, 2), "gain_at_tp_pct": 0.0, "crypto": cluster_of(clean) == "crypto",
                "capital": capital, "margin_usd": round(sz["margin_usd"], 2), "base_margin_pct": round(sz["margin_pct"], 2),
                "trend_mult": 1.0, "trend_side": 0, "trend_label": "",
                # the order as placed on the exchange (card / Discord / web 'On the exchange'), all in % of capital
                "order_pct": round(sz["order_pct"], 2), "order_margin_pct": round(sz["order_margin_pct"], 2),
                "add_margin_pct": round(sz["add_margin_pct"], 2), "total_margin_pct": round(sz["total_margin_pct"], 2),
                "prev_order_pct": round(sz["prev_order_pct"], 2), "share_pct": round(sz["share_pct"], 2),
                # the open order of the bar before (same side) and how far it changes in % of itself (+80 = add 80% to it)
                "prev_exchange_leverage": sz["prev_exchange_leverage"], "prev_total_margin_pct": round(sz["prev_total_margin_pct"], 2),
                "scale_pct": None if sz["scale_pct"] is None else round(sz["scale_pct"], 1),
                "rule": f"{label}: sized on this asset's own {evo_strategy.usd(100, capital)}"}
        else:
            signal["position_size"] = None
        if r is None:
            signal["evo_strategy"] = {"problem": problem}
        else:
            keep = ("bar_date", "direction", "position", "previous_position", "previous_bar", "score", "since", "bars_in_side", "max_leverage",
                    "strategy_created", "strategy_id", "strategy_kind", "strategy_candidate", "stats", "history")
            # today: what to trade on the exchange after this bar (open / add / reduce / flip / keep), for the matrix card
            signal["evo_strategy"] = {**{k: r.get(k) for k in keep}, "problem": problem, "sizing": sz,
                                      "today": None if problem else evo_strategy.order_change(r, sz)}
        fair = bool((strat_now or {}).get("passes_fair_bar", True) is not False)
        signal["evo_strategy"]["passes_fair_bar"] = fair
        signal["card_text"] = evo_strategy.card_text(clean, str(signal.get("date") or ""), entry, r, sz, problem, fair)
        if not problem:
            self._evo_close_note(signal, clean, r, d)

    def _evo_from_held_size(self, clean: str, r: Dict[str, Any]) -> Dict[str, Any]:
        """
        The reading with previous_position = the size the open strategy trade HOLDS (journal: its opening size and every ADD / REDUCE
        booked since), so the card's "from X to Y" and the % to add or close start from what the user holds. Before 2026-11-24 it was
        the recomputed history's value of the bar before, which can differ from what the app published that day (GOLD 2026-11-23:
        published 2.5363x, recomputed 1.8865x: the card said REDUCE 61% from 188.65% where the trade held 253.63%). Unchanged when no
        strategy trade is open on the reading's side, or the trade was opened on this very bar (its opening card keeps saying OPEN).
        Before that: when the bar before was PUBLISHED by another strategy file (the first reading after a Retrain), it starts from that
        published position, not from the new file's recomputed history, which says what the new strategy would have held, not what the
        user was told to hold (a test run of 2026-12-13: ETH's new network had LONG 1.55x on the bar before, the old strategy's SHORT was
        held and closed by the flip, and the card said ADD to an open LONG instead of CLOSE the SHORT, then OPEN the LONG).
        After bars no run published (2026-12-13 recheck: no run from Dec 8 to Dec 12), the journal has booked the strategy's resizes
        and exits on those bars from its recomputed history (evo_strategy.trusted_positions), but nothing told the user: they hold
        what the LAST PUBLISHED card said. The order starts from that: the open trade's size at that card (BTC: REDUCE from 151.96%,
        not from the 164.46% booked for Dec 11), or, when the journal has closed that trade since and this run opened a new one, from
        nothing (AMD: OPEN a LONG, not "CLOSE your whole SHORT": that short was never published, and the card's close line closes the
        old LONG) or from the published other side (a flip). previous_bar names that card's bar for the card's wording.
        """
        r = self._evo_prev_as_published(r)
        try:
            d = str(r.get("direction") or "").upper()
            if d not in ("LONG", "SHORT"):
                return r
            trade = self._open_evo_trade(clean)
            if trade and str(trade.get("direction") or "").upper() != d:
                return r
            snap = trade.get("evo_strategy") if trade and isinstance(trade.get("evo_strategy"), dict) else {}
            bar = str(r.get("bar_date") or "")[:10]
            last_bar, last_pos, first_skipped = evo_strategy.last_published(r)
            sign = 1.0 if d == "LONG" else -1.0
            recomputed = r.get("recomputed_previous_position", r.get("previous_position"))
            if not trade or str(snap.get("bar_date") or "")[:10] >= bar:
                # no trade held from before this bar: the run opens one after this card (or the card is rebuilt once it has)
                if not first_skipped:
                    return r
                prev = float(last_pos or 0.0)
                if prev * sign > 0 and (trade or any(last_bar < str(t.get("exit_date") or "")[:10] <= bar
                                                     for t in self.journal.strategy_closes(clean, first_skipped))):
                    prev = 0.0      # the journal closed what that card held (the card's close line says so): a new trade
                return {**r, "previous_position": round(prev, 4), "previous_bar": last_bar,
                        "previous_from": "the last published card", "recomputed_previous_position": recomputed}
            held = evo_strategy.held_size(trade, r, before_bar=first_skipped or bar)
            if held is None:
                return r
            out = {**r, "previous_position": round(sign * held, 4), "previous_from": "open trade",
                   "recomputed_previous_position": recomputed}
            if first_skipped:
                out.update(previous_bar=last_bar, previous_from="open trade at the last published card")
            return out
        except Exception as e:
            logger.info(f"Held size of the open {clean} strategy trade not read ({e}); the card uses the bar before")
            return r

    @staticmethod
    def _evo_prev_as_published(r: Dict[str, Any]) -> Dict[str, Any]:
        """The reading with previous_position = the last position published before its bar, when ANOTHER strategy file published it
        (r['published'], evo_strategy.with_published); unchanged otherwise."""
        pub = r.get("published") or {}
        bar = str(r.get("bar_date") or "")[:10]
        before = [(str(d)[:10], p, s) for d, p, s in zip(pub.get("dates") or [], pub.get("position") or [], pub.get("strategy_id") or [])
                  if str(d)[:10] < bar and p is not None]
        if not before or not r.get("strategy_id"):
            return r
        _, p, sid = max(before)
        if not sid or sid == r.get("strategy_id"):
            return r
        return {**r, "previous_position": round(float(p), 4), "previous_from": "published by the strategy before the Retrain",
                "recomputed_previous_position": r.get("previous_position")}

    def _evo_close_note(self, signal: Dict[str, Any], clean: str, r: Dict[str, Any], d: str) -> None:
        """
        The card's line when this bar ends a position. A strategy trade is closed WHOLE by the journal at the close of the bar where the strategy reads flat or the other side
        (core/journal.py _evaluate_evo_trade; the run books it right after the reading, so it is already booked here): the card says so
        and tells the user to close the whole position. Read-only.
        """
        bar = str(r.get("bar_date") or "")[:10]
        # A trade the strategy ended since the previous published reading (several bars when a day's run was skipped)
        prev_bar = max([str(x)[:10] for x in ((r.get("published") or {}).get("dates") or []) if str(x)[:10] < bar], default=bar)
        msg, old, closed = None, None, None
        try:
            closed = next((t for t in self.journal.strategy_closes(clean, min(prev_bar, bar))
                           if (str(t.get("exit_date") or "")[:10] == bar or prev_bar < str(t.get("exit_date") or "")[:10] <= bar)), None)
            existing = None if closed else self.journal.find_open_position(clean, reconcile=False)
        except Exception as e:
            logger.info(f"Open-position lookup skipped ({e})")
            existing = None
        what = "is flat" if d == "ABSTAIN" else f"reads {d}"
        if closed:
            old = str(closed.get("direction") or "").upper()
            pnl, usd = float(closed.get("pnl_pct") or 0.0), float(closed.get("dollar_pnl") or 0.0)
            ended = "went flat" if closed.get("exit_reason") == "strategy_flat" else "changed side"
            msg = (f"The {evo_strategy.strategy_label(r)} for {clean} {ended} after the close of {str(closed.get('exit_date'))[:10]}: CLOSE YOUR WHOLE "
                   f"{old} (opened {closed.get('date')}, "
                   f"entry {evo_strategy.fmt_price(closed.get('entry_price'))}). The journal closed all of it at that close, "
                   f"{evo_strategy.fmt_price(closed.get('exit_price'))} ({pnl:+.2f}% after costs, {'+' if usd >= 0 else '-'}${abs(usd):,.2f}).")
            signal["closed_trade_id"] = closed.get("id")
            signal["closed_trade"] = {k: closed.get(k) for k in ("id", "direction", "date", "entry_price", "exit_price", "exit_date",
                                                                  "pnl_pct", "dollar_pnl", "outcome", "exit_reason")}
        elif existing:
            old = str(existing.get("direction") or "").upper()
            ends = d == "ABSTAIN" or d != old
            if not ends:
                return
            # Not booked yet (the run books the close before the card; this is a card built before that run): the advice is the same.
            msg = (f"The {evo_strategy.strategy_label(r)} for {clean} {what} after the close of {bar}: CLOSE YOUR WHOLE {old} (opened "
                   f"{existing.get('date')}, entry {evo_strategy.fmt_price(existing.get('entry_price'))}). The journal closes all of "
                   f"it at that close when the asset is run.")
        if not msg:
            return
        signal["close_recommendation"] = msg
        signal["close_recommended_direction"] = old
        if d == "ABSTAIN":
            signal["status_badge"] = f"CLOSED {old} (strategy flat)" if closed else f"CLOSE {old} RECOMMENDED"
        signal["card_text"] = signal["card_text"].replace("\n  Advice Reason:", f"\n  CLOSE ADVICE:        {msg}\n  Advice Reason:", 1)

    def _flag_if_already_open(self, sig: Dict[str, Any]) -> bool:
        """
        True when this signal must NOT become a new trade (it is then not logged and not posted): the asset already has
        an open position (same direction = HOLD, opposite = conflict), or the asset's correlated cluster is already at
        its limit in that direction. Marks the signal so the UI can show why (position_blocked / position_block_code).
        """
        direction = str(sig.get("direction", "")).upper()
        if direction not in ("LONG", "SHORT"):
            return False
        try:
            cap = int(self.settings.get("max_open_per_cluster", DEFAULT_MAX_PER_CLUSTER))
            verdict = check_new_position(self.journal.open_positions(), sig.get("asset_id"), direction, cap,
                                         cluster_cap=False)
        except Exception as e:
            logger.warning(f"Open-position check failed (treating as not open): {e}")
            return False
        if verdict["allowed"]:
            return False
        self._mark_position_blocked(sig, verdict)
        return True

    @staticmethod
    def _mark_position_blocked(sig: Dict[str, Any], verdict: Dict[str, Any]) -> None:
        """Flag a signal the position limits refuse, and say so ON THE CARD (the web front does not render the flags)."""
        existing = verdict.get("existing") or {}
        sig["position_blocked"] = True
        sig["position_block_code"] = verdict["code"]
        if verdict["code"] == "already_open":
            sig["already_open"] = True
        sig["existing_trade_id"] = existing.get("id")
        sig["existing_trade_date"] = existing.get("date")
        sig["governance_note"] = verdict["reason"]
        sig["status_badge"] = "HOLD (position already open)" if verdict["code"] == "already_open" else "NOT OPENED (position limit)"
        line = f"  POSITION LIMIT:      {verdict['reason']} Not opened, not posted."
        if verdict["code"] == "opposite_open":
            # The model now reads the other way: advise closing the open trade. Closing is the user's call; nothing is
            # closed or opened here and no trade is journaled for the new reading.
            old_dir = str(existing.get("direction") or "").upper()
            new_dir = str(sig.get("direction") or "").upper()
            msg = (f"The {evo_strategy.strategy_label(sig.get('evo_strategy'))} now reads {new_dir} on {sig.get('asset_id')} and recommends closing the open {old_dir} "
                   f"(opened {existing.get('date')}, entry {existing.get('entry_price')}). Closing is your decision; "
                   f"the {new_dir} below is NOT opened as a trade while the {old_dir} is still open.")
            sig["close_recommendation"] = msg
            sig["close_recommended_direction"] = old_dir
            sig["governance_note"] = msg
            sig["status_badge"] = f"CLOSE {old_dir} RECOMMENDED"
            line = f"  CLOSE ADVICE:        {msg}"
        elif verdict["code"] == "already_open":
            # Same reading as the open trade: the model still agrees, so say it may be worth adding. Never opened here.
            d = str(sig.get("direction") or "").upper()
            msg = (f"The {evo_strategy.strategy_label(sig.get('evo_strategy'))} still reads {d} on {sig.get('asset_id')}, in line with your open {d} "
                   f"(opened {existing.get('date')}, entry {existing.get('entry_price')}). No new trade is journaled.")
            if sig.get("position_size"):
                ps = sig.get("position_size") or {}
                cap = ps.get("capital") or app_settings.asset_capital(app_settings.load())
                order = float(ps.get("order_pct", ps.get("notional_pct", 0)) or 0)
                total = float(ps.get("total_margin_pct", ps.get("margin_pct", 0)) or 0)
                today = ((sig.get("evo_strategy") or {}).get("today") or {}).get("text")
                msg = (f"The {evo_strategy.strategy_label(sig.get('evo_strategy'))} still reads {d} on {sig.get('asset_id')}, in line with your open {d} "
                       f"(opened {existing.get('date')}, entry {existing.get('entry_price')}). "
                       + (f"Today: {today}. " if today else "")
                       + f"The position after it: {d} {order:.2f}% ({evo_strategy.usd(order, cap)}) of capital at "
                       f"{float(ps.get('exchange_leverage', 1) or 1):g}x isolated, {total:.2f}% ({evo_strategy.usd(total, cap)}) margin in "
                       f"total. No new trade is journaled.")
            sig["increase_recommendation"] = msg
            sig["governance_note"] = msg
            line = f"  INCREASE ADVICE:     {msg}"
        card = sig.get("card_text", "")
        if "POSITION LIMIT:" not in card and "CLOSE ADVICE:" not in card and "INCREASE ADVICE:" not in card and card:
            lines = card.split("\n")
            at = next((i for i, l in enumerate(lines) if "ACTIONABLE ADVICE:" in l), None)
            if at is None:
                lines.append(line)
            else:
                lines.insert(at + 1, line)
            sig["card_text"] = "\n".join(lines)

    def _annotate_position_limits(self, signal: Dict[str, Any]) -> None:
        """
        Same check as the run-time gate, applied whenever a stored signal is loaded (reload, assets matrix), so a signal
        the limits would refuse never reads as a normal actionable card. Read-only: no reconcile, nothing is logged. The
        trade that this very signal opened is not a conflict with itself.
        """
        direction = str(signal.get("direction", "")).upper()
        if direction not in ("LONG", "SHORT"):
            return
        try:
            cap = int(self.settings.get("max_open_per_cluster", DEFAULT_MAX_PER_CLUSTER))
            verdict = check_new_position(self.journal.open_positions(reconcile=False), signal.get("asset_id"), direction, cap,
                                         cluster_cap=False)
        except Exception as e:
            logger.info(f"Position-limit annotation skipped ({e})")
            return
        if verdict["allowed"]:
            return
        existing = verdict.get("existing") or {}
        if verdict["code"] == "already_open" and str(existing.get("date") or "")[:10] == str(signal.get("date") or "")[:10]:
            signal["existing_trade_id"] = existing.get("id")
            signal["position_open_from_this_signal"] = True
            return
        self._mark_position_blocked(signal, verdict)

    def run_pipeline(
        self,
        asset_id: str,
        force_refresh: bool = False,
        force_rebuild_model: bool = False,
        dispatch_discord: bool = False,
        scenario: int = 1,
        job_id: Optional[str] = None,
        step_callback: Optional[Callable[[str, float, Optional[str]], None]] = None,
        epoch: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        One run for an asset: prices, the strategy reading (MATLAB make_inputs), the card, the journal and Discord.
        scenario: 1 (today's reading on the newest bars) or 2 (full reset: every price bar downloaded again)
        epoch: the cancel epoch the run belongs to (a job passes the one it started under); raises RunCancelled after
        Cancel, before anything is journaled or posted.
        """
        global _live_runs
        with _RUNS_LOCK:
            _live_runs += 1
            if epoch is None:
                epoch = _cancel_epoch
        try:
            return self._run_pipeline(asset_id, force_refresh, force_rebuild_model, dispatch_discord, scenario, job_id,
                                      step_callback, epoch)
        finally:
            with _RUNS_LOCK:
                _live_runs -= 1

    def _run_pipeline(
        self,
        asset_id: str,
        force_refresh: bool,
        force_rebuild_model: bool,
        dispatch_discord: bool,
        scenario: int,
        job_id: Optional[str],
        step_callback: Optional[Callable[[str, float, Optional[str]], None]],
        epoch: int,
    ) -> Dict[str, Any]:
        clean_id = asset_id.strip().upper()
        if not get_asset_by_id(clean_id):
            raise ValueError(f"Asset '{clean_id}' not found in registry.")
        if evo_strategy.load_strategy(clean_id) is None:
            raise RuntimeError(f"{clean_id} has no strategy (models/evo/{clean_id}.json). Train one first: Strategies tab -> Retrain "
                               "(evolution and networks, EVO_STRATEGY_PLAYBOOK.md).")

        if step_callback:
            step_callback("Step 1/4: Prices", 0.15, f"Fetching prices for {clean_id}...")
        # Scenario 2 (full reset) re-downloads every bar; otherwise only the recent bars are fetched and appended.
        df, _info = self.data_engine.get_asset_data(clean_id, force_refresh=force_refresh or (scenario > 1), full_history=scenario > 1)
        current, why = data_is_current(df, clean_id)
        if not current:
            # Never trade on a stale / gapped history (an asset once ran on years-old prices unnoticed).
            raise RuntimeError(f"Price data for {clean_id} is not current ({why}). Refresh the data before trading it.")
        try:
            self.data_engine.sync_macro_indicators(force_refresh=force_refresh or (scenario > 1), full_history=scenario > 1)
        except Exception as e:
            logger.warning(f"Macro indicators sync notice: {e}")
        _check_not_cancelled(epoch, clean_id)
        self._refresh_reference_markets(clean_id, force_refresh or (scenario > 1))
        _check_not_cancelled(epoch, clean_id)

        # Today's reading of the strategy from the fresh prices (MATLAB make_inputs, ~20 s), then the journal books what it ends.
        # A failure leaves the old reading in place; the card then says the reading is out of date and takes no trade.
        if step_callback:
            step_callback("Step 2/4: Strategy", 0.4, f"Reading the {evo_strategy.strategy_label(evo_strategy.load_strategy(clean_id))} for {clean_id}...")
        self._refresh_evo_reading(clean_id)
        _check_not_cancelled(epoch, clean_id)

        if step_callback:
            step_callback("Step 3/4: Card", 0.7, f"Building the {clean_id} card...")
        mat_sig = self._evo_only_signal(clean_id, df)
        mat_sig = self._heal_stale_evo_reading(clean_id, mat_sig, epoch)

        if step_callback:
            step_callback("Step 4/4: Journal & Discord", 0.85, f"Journal and Discord for {clean_id}...")
        # A signal blocked by the position limits is NOT logged / re-posted as a new trade. A strategy trade that this bar ends was
        # already closed by the journal check after the reading.
        already_open = self._flag_if_already_open(mat_sig)
        _check_not_cancelled(epoch, clean_id)  # last checkpoint: past it the run journals and posts
        # An asset the user does not trade (Settings 'Trading') gets its card, but no journal trade and no post
        traded = app_settings.is_traded(clean_id, self.settings)
        mat_sig["traded"] = traded
        if not traded:
            logger.info(f"{clean_id} is not in 'Currently trading': card only, nothing journaled or posted.")
            return mat_sig
        if not already_open:
            self.journal.log_signal(mat_sig)
        elif (mat_sig.get("position_block_code") == "already_open" and mat_sig.get("existing_trade_id")
              and (self._open_evo_trade(clean_id) or {}).get("id") == mat_sig["existing_trade_id"]):
            self.journal.update_open_evo_trade(mat_sig["existing_trade_id"], mat_sig)

        if dispatch_discord and self.notifier.has_signal_targets():
            if already_open and mat_sig.get("position_block_code") in ("opposite_open", "already_open"):
                # Advise instead of staying silent: close the open trade (opposite) or the size change (same). Never journaled.
                res = self.notifier.send_discord_signal(mat_sig)
                mat_sig["discord_dispatched"] = res.get("success", False)
            elif already_open:
                logger.info(f"Skipping Discord post for {clean_id} {mat_sig.get('direction')}: "
                            f"{mat_sig.get('position_block_code')} ({mat_sig.get('governance_note')}).")
            else:
                res = self.notifier.send_discord_signal(mat_sig)
                mat_sig["discord_dispatched"] = res.get("success", False)
        return mat_sig

    REFERENCE_FRESH_S = 600.0         # a reference market downloaded this recently (by another asset's run) is not downloaded again
    _reference_refreshed: Dict[str, float] = {}

    def _refresh_reference_markets(self, clean_id: str, force: bool) -> None:
        """Download the other markets the strategy reads (its xm_ inputs, core/evo_extra_inputs.XM_REFS) as the asset's own prices
        are: they come from those markets' price files, which a run of this asset did not refresh before. Recheck 2026-12-13: with
        the files left from Dec 4-7, NVDA read 1.17x instead of 1.45x, BTC 1.21x instead of 1.45x and AMD the other side. A
        reference that is not current stops the run: a reading from stale inputs is not what the strategy was tested on."""
        import time as _time
        from core.evo_extra_inputs import XM_REFS
        names = (evo_strategy.load_strategy(clean_id) or {}).get("feature_names") or []
        refs = [r for r in XM_REFS if r != clean_id and any(str(n).startswith(f"xm_{r.lower()}_") for n in names)]
        for ref in refs:
            if force and _time.time() - self._reference_refreshed.get(ref, 0.0) < self.REFERENCE_FRESH_S:
                continue
            df, _info = self.data_engine.get_asset_data(ref, force_refresh=force)
            ok, why = data_is_current(df, ref)
            if not ok:
                raise RuntimeError(f"{clean_id}'s strategy reads {ref}'s prices and they are not current ({why}). Refresh the data "
                                   "before trading it.")
            if force:
                self._reference_refreshed[ref] = _time.time()

    def _open_evo_trade(self, clean_id: str) -> Optional[Dict[str, Any]]:
        try:
            return next((r for r in self.journal.open_positions(reconcile=False)
                         if str(r.get("asset_id") or "").upper() == clean_id and str(r.get("trade_module") or "").lower() == "evo"), None)
        except Exception as e:
            logger.info(f"Open strategy-trade lookup skipped ({e})")
            return None

    def _refresh_evo_reading(self, clean_id: str) -> None:
        """New strategy reading, then the journal: every strategy trade the new reading ends (flat or the other side) is closed whole at that bar's close BEFORE the card is built, so the card can say
        so and a side change opens the new side in this same run."""
        try:
            with _MATLAB_RUN_LOCK:
                res = evo_strategy.refresh([clean_id], self.settings)
            if res.get(clean_id, {}).get("error"):
                logger.warning(f"Strategy reading for {clean_id}: {res[clean_id]['error']}")
        except Exception as e:
            logger.warning(f"Strategy reading for {clean_id} failed: {e}")
        try:
            self.journal.reconcile_and_persist_trades()
        except Exception as e:
            logger.warning(f"Journal check after the {clean_id} strategy reading skipped: {e}")

    def _heal_stale_evo_reading(self, clean_id: str, sig: Dict[str, Any], epoch: Optional[int] = None) -> Dict[str, Any]:
        """
        Safety net for a strategy reading older than the last closed bar of the prices. Cause found 2026-11-13: make_inputs.m never gives the newest
        price row a feature row, so the reading was the SECOND-to-last row. Crypto / FX / futures files carry a forming row for today, so
        that was yesterday's closed bar; US stocks and indices before their session have none, so it was two bars ago (SP500, NVDA,
        GOOGL, BRK_B, NASDAQ were all NO TRADE on 2026-11-12 while the strategy held positions). export_evo_features.m now pads the last
        row. If a reading is still behind (the price file changed between the two reads), read the strategy again and rebuild the card
        from the saved outputs. If it is still behind, the card keeps saying why there is no trade.
        """
        problem = str((sig.get("evo_strategy") or {}).get("problem") or "")
        if "older than the last closed bar" not in problem:
            return sig
        logger.info(f"{clean_id}: the strategy reading was a bar behind the prices ({problem}); reading it again.")
        self._refresh_evo_reading(clean_id)
        if epoch is not None:
            _check_not_cancelled(epoch, clean_id)
        fresh = self._load_matlab_signal_built(clean_id, df=None, refresh=False)
        if not fresh:
            return sig
        for k in ("chart_history",):
            if k in sig and k not in fresh:
                fresh[k] = sig[k]
        still = str((fresh.get("evo_strategy") or {}).get("problem") or "")
        if still:
            logger.warning(f"{clean_id}: the strategy reading is still behind after a second read ({still}).")
        return fresh

    def run_all_pipelines(
        self,
        force_refresh: bool = False,
        dispatch_discord: bool = False,
        scenario: int = 1,
    ) -> List[Dict[str, Any]]:
        """Runs the MATLAB forecasting pipeline across all enabled assets in the registry (Scenario 1: only the traded ones)."""
        assets = load_assets_registry()
        traded = set(app_settings.traded_assets(self.settings))
        results = []
        for a in assets:
            if not a.get("enabled", True):
                continue
            if scenario == 1 and str(a["id"]).upper() not in traded:
                continue
            try:
                sig = self.run_pipeline(
                    asset_id=a["id"],
                    force_refresh=force_refresh or (scenario > 1),
                    dispatch_discord=dispatch_discord,
                    scenario=scenario,
                )
                results.append(sig)
            except Exception as e:
                logger.error(f"Pipeline error for asset {a['id']}: {e}")
                results.append({
                    "asset_id": a["id"],
                    "asset_name": a["name"],
                    "symbol": a["symbol"],
                    "direction": "ERROR",
                    "status_badge": "ERROR",
                    "status": f"Error: {str(e)}",
                    "error": str(e),
                })
        return results

    def start_readings_refresh(self) -> Dict[str, Any]:
        """
        Refresh the day's readings in the background: prices, the market-context panel (a download, every 12 h), the
        mixture-of-experts range and the forward-ledger rows. Page loads used to do this themselves and took minutes on
        the first load of a day; they now show the saved readings and poll readings_refresh_status(),
        which says when newer ones are in. One refresh at a time, at most every READINGS_REFRESH_EVERY_S, and only when
        the hub launcher switched it on (tests never do). Returns the status.
        """
        with self._readings_lock:
            st = self._readings_state
            if not self.readings_refresh_enabled or st["running"]:
                return dict(st)
            if st["started_at"] and (datetime.now(timezone.utc) - datetime.fromisoformat(st["started_at"])).total_seconds() < self.READINGS_REFRESH_EVERY_S:
                return dict(st)
            st.update(running=True, run_id=st["run_id"] + 1, started_at=datetime.now(timezone.utc).isoformat(), finished_at=None,
                      updated=False, updated_assets=[], message="")
            status = dict(st)
        threading.Thread(target=self._refresh_readings, daemon=True, name="ReadingsRefresh").start()
        return status

    def _settings_key(self) -> str:
        try:
            return json.dumps(self.settings, sort_keys=True, default=str)
        except Exception:
            return repr(sorted(self.settings.items()))

    def warm_card_cache(self, settle: bool = True) -> List[str]:
        """Build the saved card (load_matlab_signal, refresh=False) of every asset whose cached one is missing, out of date or within
        10 minutes of expiry, so page loads find them ready. Skipped while a job runs, and (settle=True) while files are still being
        written (newest input file younger than CARD_SETTLE_S). Returns the assets rebuilt."""
        import time as _time
        try:
            from core.job_manager import get_job_manager
            if get_job_manager().is_running():
                return []
        except Exception:
            pass
        stamp = self._inputs_stamp_memo(fresh=True)
        if settle and _time.time() - stamp[0] / 1e9 < self.CARD_SETTLE_S:
            return []
        key = (stamp, self._settings_key())
        lock = self.__dict__.setdefault("_signal_cache_lock", threading.Lock())
        built = []
        for a in load_assets_registry():
            aid = str(a.get("id") or "").strip().upper()
            if not aid or not a.get("enabled", True):
                continue
            with lock:
                hit = (self.__dict__.get("_signal_cache") or {}).get(aid)
            if hit and hit[0] == key and _time.time() - hit[1] < self._SIGNAL_CACHE_TTL - 600:
                continue
            try:
                self.load_matlab_signal(aid, refresh=False)
                built.append(aid)
            except Exception as e:
                logger.debug(f"Card warm-up of {aid} skipped ({e})")
        for a in load_assets_registry():                          # the Market Matrix's price line, from the live bar
            try:
                self.data_engine.get_market_summary(str(a.get("id") or ""))
            except Exception:
                pass
        if built:
            logger.info(f"Card cache warmed: {', '.join(built)}")
        return built

    def _warm_studio_indicator_cache(self) -> None:
        """Rebuild the binary copy of every make_inputs studio indicator file MATLAB rewrote (core.data_engine
        load_studio_indicator_matrix), one at a time, so the first Studio open after a run does not parse ~100 MB of JSON."""
        try:
            from core.data_engine import MATLAB_DATA_DIR, load_studio_indicator_matrix, studio_indicator_cache_fresh
        except Exception:
            return
        for a in load_assets_registry():
            aid = str(a.get("id") or "").strip().upper()
            path = MATLAB_DATA_DIR / f"{aid}_studio_indicators.json"
            if not aid or not path.exists() or studio_indicator_cache_fresh(path):
                continue
            try:
                from core.job_manager import get_job_manager
                if get_job_manager().is_running():
                    return
            except Exception:
                pass
            try:
                load_studio_indicator_matrix(path)
                logger.info(f"Studio indicator cache rebuilt: {aid}")
            except Exception as e:
                logger.debug(f"Studio indicator cache of {aid} skipped ({e})")

    def start_card_warmer(self) -> None:
        """Hub only (api/app.py): keep every asset's card built in the background (warm_card_cache every CARD_WARM_EVERY_S)."""
        if self.__dict__.get("_card_warmer"):
            return
        import time as _time

        def loop() -> None:
            while True:
                try:
                    if not self.readings_refresh_status().get("running"):
                        self.warm_card_cache()
                        if _time.time() - self._inputs_stamp_memo()[0] / 1e9 >= self.CARD_SETTLE_S:
                            self._warm_studio_indicator_cache()  # only once the run's files have settled
                except Exception as e:
                    logger.debug(f"Card warmer pass failed: {e}")
                _time.sleep(self.CARD_WARM_EVERY_S)

        t = threading.Thread(target=loop, daemon=True, name="CardWarmer")
        self.__dict__["_card_warmer"] = t
        t.start()

    def readings_refresh_status(self) -> Dict[str, Any]:
        with self._readings_lock:
            return dict(self._readings_state)

    def _refresh_readings(self) -> None:
        """Background price refresh (hub only): every asset's latest bars, then the cards are rebuilt. No strategy reading here: a
        reading is made by a run of the asset (Scenario 1), which also books the journal."""
        assets: List[str] = []
        try:
            ids = [a["id"].strip().upper() for a in load_assets_registry() if a.get("enabled", True)]
            before = self._readings_fingerprint(ids)
            for aid in ids:
                try:
                    self.data_engine.get_asset_data(aid)
                except Exception as e:
                    logger.warning(f"Price refresh for {aid} failed: {e}")
            after = self._readings_fingerprint(ids)
            assets = [a for a in ids if before.get(a) != after.get(a)]
            try:
                self.warm_card_cache(settle=False)
            except Exception as wm_e:
                logger.warning(f"Card warm-up after the price refresh failed: {wm_e}")
            if self.scheduler is not None and bool(self.settings.get("auto_backup_enabled", True)):
                try:
                    self.scheduler.ensure_daily_backup(reason=f"Daily price refresh ({', '.join(assets[:4]) or 'scheduled'})")
                except Exception as bk_e:
                    logger.warning(f"Daily auto-backup after the price refresh failed: {bk_e}")
        except Exception as e:
            logger.warning(f"Price refresh failed: {e}")
        finally:
            msg = f"new data for {', '.join(assets)}" if assets else ""
            with self._readings_lock:
                self._readings_state.update(running=False, finished_at=datetime.now(timezone.utc).isoformat(),
                                            updated=bool(assets), updated_assets=assets, message=msg)
            logger.info(f"Price refresh finished: {msg or 'nothing new'}.")

    def _readings_fingerprint(self, ids: List[str]) -> Dict[str, Any]:
        """Each asset's latest bar date (what the refresh can change)."""
        fp: Dict[str, Any] = {}
        for aid in ids:
            try:
                fp[aid] = self.data_engine.get_market_summary(aid).get("latest_date")
            except Exception:
                fp[aid] = None
        return fp


_pipeline_instance: Optional[TradingPipeline] = None


def get_pipeline() -> TradingPipeline:
    """Singleton getter for TradingPipeline."""
    global _pipeline_instance
    if _pipeline_instance is None:
        _pipeline_instance = TradingPipeline()
    return _pipeline_instance
