"""
OmniKNN Trading Hub — Native MATLAB Quantitative Pipeline Coordinator
Coordinates data ingestion, synchronization with MATLAB R2025b,
live 21-day forecasting, causal backtesting, trade card generation,
trade journaling, and Discord notifications.
"""

from __future__ import annotations

import json
import re
import logging
import math
import os
import subprocess
import sys
import threading
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except Exception:  # python-dotenv is optional; the module logger does not exist yet at this point
    pass

import numpy as np
import pandas as pd

from core import app_settings
from core import evo_strategy
from core.data_engine import DataEngine, data_is_current, get_asset_by_id, load_assets_registry
from core import trade_costs
from core.journal import TradeJournal
from core.notifier import SignalNotifier, legacy_channels, normalize_channels
from core.asset_lab import load_policy, policy_veto
from core.validation import edge_status, write_sizing_inputs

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


from core.horizon import forecast_dates, horizon_exit_date, trades_every_day
from core.risk_limits import CLUSTERS, DEFAULT_MAX_PER_CLUSTER, check_new_position, cluster_of
from core import trend_sizing
from core import training_split, year_splits, permutation_search
logger = logging.getLogger("OmniKNN-Pipeline")

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
MATLAB_DIR = Path(__file__).resolve().parent.parent / "matlab_engine"
MATLAB_DATA_DIR = MATLAB_DIR / "data"
CONFIG_DIR.mkdir(parents=True, exist_ok=True)
MATLAB_DATA_DIR.mkdir(parents=True, exist_ok=True)


def _to_int_or_none(val: Any) -> Optional[int]:
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _tfm_governs(tfm_cfg: Dict[str, Any]) -> bool:
    """
    Whether TimesFM may veto or resize a trade. Off unless BOTH `govern_signals` and `governance_validated` are true.
    The contrarian-short veto was back-tested on all nine assets (2026-10-01): the shorts it blocks hit 39.1%, the ones it
    allows 39.6%, and TimesFM's direction barely separates market up-rates (59.5% vs 57.4%). Until a test shows it helps it
    only informs (the per-asset policy lab, which IS validated on unseen data, still decides TimesFM agreement requirements).
    """
    return bool(tfm_cfg.get("govern_signals", False)) and bool(tfm_cfg.get("governance_validated", False))


def _to_float_or_none(val: Any) -> Optional[float]:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if f == f and abs(f) != float("inf") else None


def swap_advice(card_text: str, from_dir: str, new_text: str) -> str:
    """Rewrite the card's ACTIONABLE ADVICE line from `from_dir` to `new_text`. The MATLAB card pads the colon with three spaces
    ("ACTIONABLE ADVICE:   LONG"), so match any run of spaces; a plain str.replace with one space silently did nothing."""
    return re.sub(r"(ACTIONABLE ADVICE:[ ]+)" + re.escape(from_dir) + r"(?![A-Za-z_])", lambda m: m.group(1) + new_text, card_text or "")


TFM_SHORT_NOTE = "TimesFM PROTECTION: TimesFM forecasts a rise against this SHORT (contrarian short trap), so it is not taken."


def override_card(card_text: str, from_dir: str, badge: str, reason: str) -> str:
    """
    A rule applied here after MATLAB (shorts off, the 200-day trend filter, TimesFM protection) turns the card's LONG / SHORT into
    no trade: rewrite the ACTIONABLE ADVICE, Advice Reason and STATUS lines together. Rewriting only the advice word left cards that
    read "ABSTAIN (Below 200d SMA) ▲" above "Meets all risk management ..." and "STATUS: MARGINAL" (GOLD 2026-10-26).
    """
    text = card_text or ""
    if not re.search(r"ACTIONABLE ADVICE:[ ]+" + re.escape(from_dir) + r"(?![A-Za-z_])", text):
        return text
    why = f"{reason} (MATLAB's call: {from_dir})"
    text = re.sub(r"(ACTIONABLE ADVICE:[ ]+)" + re.escape(from_dir) + r"(?![A-Za-z_])[^\n]*", lambda m: m.group(1) + f"{badge} ⊘", text, count=1)
    if re.search(r"Advice Reason:[ ]+[^\n]*", text):
        text = re.sub(r"(Advice Reason:[ ]+)[^\n]*", lambda m: m.group(1) + why, text, count=1)
    else:
        text = re.sub(r"(ACTIONABLE ADVICE:[^\n]*\n)", lambda m: m.group(1) + f"  Advice Reason:       {why}\n", text, count=1)
    return re.sub(r"(STATUS:[ ]+)[^\n]*", lambda m: m.group(1) + f"NO TRADE — {reason}", text, count=1)


def block_call(signal: Dict[str, Any], badge: str, note: str) -> None:
    """A rule applied after MATLAB turns the card's LONG / SHORT into no trade: the record, the reason and the card all say so."""
    from_dir = str(signal.get("direction", "")).upper()
    signal["raw_matlab_direction"] = from_dir
    signal["direction"] = "ABSTAIN"
    signal["status"] = "NO_TRADE"
    signal["status_badge"] = badge
    signal["governance_note"] = note
    signal["actionable_reason"] = note
    signal["card_text"] = override_card(signal.get("card_text", ""), from_dir, badge, note)


def round_price(x: Any) -> float:
    """A price level kept to 6 significant digits, at least 2 decimals: 4381.26, 157.394, 1.11862. round(x, 2) turned EUR_USD's
    1.1186 entry into 1.12 and its take-profit / stop into the same few cents, which the trade monitor then checked."""
    v = _to_float_or_none(x)
    if v is None or not math.isfinite(v) or v == 0:
        return 0.0
    return round(v, max(2, 5 - int(math.floor(math.log10(abs(v))))))


class OmniKNNPipeline:
    """
    100% Native MATLAB Quantitative Pipeline Orchestrator.
    All KNN modeling, 63-model regime ensembles, analog forecasting,
    selective thresholding, and backtesting run natively in MATLAB R2025b.
    """

    def __init__(self):
        self.data_engine = DataEngine()
        self.journal = TradeJournal()
        self.settings = self._load_settings()
        self.notifier = SignalNotifier(
            webhook_url=self.settings.get("discord_webhook_url"),
            bot_name=self.settings.get("discord_bot_name", "OmniKNN Trading Hub"),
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
        # Background refresh of the day's readings (see start_readings_refresh); switched on by the hub launcher only.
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
        """Saves settings to config/app_settings.json and synchronizes with MATLAB data/app_settings.txt."""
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
        self.notifier.bot_name = self.settings.get("discord_bot_name", "OmniKNN Trading Hub")
        self.notifier.avatar_url = self.settings.get("discord_avatar_url")
        self.notifier.active_signals_webhook_url = self.settings.get("discord_active_signals_webhook_url")
        self.notifier.closed_signals_webhook_url = self.settings.get("discord_closed_signals_webhook_url")
        self.notifier.channels = self.settings.get("discord_channels")

        # Synchronize settings directly to MATLAB's app_settings.txt
        txt_path = MATLAB_DATA_DIR / "app_settings.txt"
        try:
            with open(txt_path, "w", encoding="utf-8") as f:
                # the card's dollars are on one asset's own capital ($100, Settings capital_per_asset; 2026-11-21)
                f.write(f"capital={app_settings.asset_capital(self.settings):.2f}\n")
                f.write(f"leverage={int(self.settings.get('default_leverage', 3))}\n")
                f.write(f"daily_funding={trade_costs.get_costs()['daily_funding_pct']:.4f}\n")   # one funding rate for the card and the journal
                f.write("scenario=1\n")
                # Webhook URLs are intentionally NOT written here: this file is git-tracked and MATLAB no
                # longer posts to Discord (the Python hub is the only sender).
                f.write(f"discord_bot_name={self.settings.get('discord_bot_name', 'OmniKNN Trading Hub')}\n")
                f.write(f"discord_avatar_url={self.settings.get('discord_avatar_url', '')}\n")
                f.write("discord_rich_embed=true\n")
                f.write(f"min_risk_reward={float(self.settings.get('min_risk_reward', 1.2)):.2f}\n")
                f.write(f"risk_per_trade_pct={float(self.settings.get('risk_per_trade_pct', 2.0)):.2f}\n")
                f.write(f"margin_pct={float(self.settings.get('margin_pct_per_trade', 30.0)):.2f}\n")
                f.write(f"crypto_margin_pct={float(self.settings.get('crypto_margin_pct_per_trade', 10.0)):.2f}\n")
                f.write(f"crypto_assets={','.join(CLUSTERS['crypto'])}\n")
                f.write(f"trend_sizing={'true' if self.settings.get('trend_sizing_enabled', True) else 'false'}\n")
                f.write(f"trend_size_up={float(self.settings.get('trend_size_up', 1.5)):g}\n")
                f.write(f"trend_size_down={float(self.settings.get('trend_size_down', 0.5)):g}\n")
                f.write(f"auto_run_time={self.settings.get('auto_run_time', '18:00')}\n")
                f.write(f"auto_run_enabled={'true' if self.settings.get('auto_run_enabled') else 'false'}\n")
        except Exception as e:
            logger.warning(f"Failed to sync settings to {txt_path}: {e}")

    def get_asset_accuracy(self, asset_id: str) -> Dict[str, Any]:
        """
        Returns the historical out-of-sample backtest accuracy and metrics for an asset.
        """
        clean_id = asset_id.strip().upper()
        try:
            bt = self.load_matlab_backtest(clean_id)
            honest: Dict[str, Any] = {}
            try:
                hv = json.loads((MATLAB_DATA_DIR / f"{clean_id}_honest_validation.json").read_text(encoding="utf-8"))
                wf = hv.get("walk_forward") or {}
                acc = wf.get("accuracy") or {}
                honest = {
                    "walk_forward_accuracy_pct": acc.get("accuracy_pct"),
                    "walk_forward_long_accuracy_pct": (wf.get("long_calls") or {}).get("accuracy_pct"),
                    "walk_forward_short_accuracy_pct": (wf.get("short_calls") or {}).get("accuracy_pct"),
                    "walk_forward_ci95": acc.get("ci95"),
                    "walk_forward_independent_trades": acc.get("independent_trades"),
                    "walk_forward_baseline_pct": wf.get("baseline_same_mix_pct"),
                    "always_long_pct": wf.get("always_long_pct"),
                    "sizing_p_win": (hv.get("sizing_inputs") or {}).get("p_win"),
                    "sizing_p_win_long": (hv.get("sizing_inputs") or {}).get("p_win_long"),
                    "sizing_p_win_short": (hv.get("sizing_inputs") or {}).get("p_win_short"),
                    "edge_proven": (hv.get("sizing_inputs") or {}).get("edge_proven", False),
                    "edge_status": hv.get("edge_status") or edge_status(hv),
                }
            except Exception as e:
                logger.debug(f"best-effort step skipped ({type(e).__name__}: {e})")
            tuned = None
            if self.settings.get("tuned_gates_enabled", True):
                from core.gate_tuner import load_params

                tuned = load_params(clean_id)
            return {
                **honest,
                "tuned_gates": tuned,
                "available": True,
                "directional_accuracy_pct": float(bt.get("directional_accuracy_pct", 0.0)),
                "win_rate_pct": float(bt.get("win_rate_pct", 0.0)),
                "profit_factor": float(bt.get("profit_factor", 0.0)),
                "sharpe": float(bt.get("sharpe", 0.0)),
                "sortino": float(bt.get("sortino", 0.0)),
                "total_tested_cycles": int(bt.get("total_tested_cycles", 0)),
                "active_trades": int(bt.get("active_trades", 0)),
                "abstain_trades": int(bt.get("abstain_trades", 0)),
                "coverage_pct": float(bt.get("coverage_pct", 0.0)),
            }
        except Exception:
            return {
                "available": False,
                "directional_accuracy_pct": 0.0,
                "win_rate_pct": 0.0,
                "profit_factor": 0.0,
                "sharpe": 0.0,
                "sortino": 0.0,
                "total_tested_cycles": 0,
                "active_trades": 0,
                "abstain_trades": 0,
                "coverage_pct": 0.0,
            }

    def compute_spearman_analogs(
        self,
        asset_id: str,
        df: Optional[pd.DataFrame] = None,
        lookback: int = 28,
        forecast_len: int = 21,
        n_top: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Calculates genuine top historical analogs using Spearman Rank Correlation
        over the asset's real historical price action.
        """
        if df is None:
            csv_path = MATLAB_DATA_DIR / f"{asset_id.upper()}_1d.csv"
            if not csv_path.exists() and asset_id.upper() == "BTC":
                csv_path = MATLAB_DATA_DIR / "BTCUSDT_1d.csv"
            if csv_path.exists():
                try:
                    df = pd.read_csv(csv_path)
                except Exception:
                    df = None

        if df is None or len(df) < lookback + forecast_len + 10:
            return []

        if "Close" not in df.columns:
            return []

        prices = df["Close"].values.astype(float)
        date_col = "Date" if "Date" in df.columns else ("OpenTime" if "OpenTime" in df.columns else None)
        if date_col:
            dates = df[date_col].astype(str).values
        else:
            dates = [f"Bar-{i}" for i in range(len(prices))]

        N = len(prices)
        query = prices[-lookback:]
        q_rank = np.argsort(np.argsort(query)).astype(float)
        q_rank -= q_rank.mean()
        q_norm_val = np.linalg.norm(q_rank)
        if q_norm_val < 1e-9:
            return []
        q_norm = q_rank / q_norm_val

        candidates = []
        max_start = N - forecast_len - 1
        min_start = max(lookback, max_start - 2500)
        for i in range(min_start, max_start):
            cand = prices[i - lookback : i]
            cand_rank = np.argsort(np.argsort(cand)).astype(float)
            cand_rank -= cand_rank.mean()
            c_norm_val = np.linalg.norm(cand_rank)
            if c_norm_val < 1e-9:
                continue
            cand_norm = cand_rank / c_norm_val
            corr = float(np.dot(q_norm, cand_norm))

            entry_p = cand[-1]
            exit_p = prices[i + forecast_len - 1]
            ret_pct = float(((exit_p - entry_p) / entry_p) * 100) if entry_p > 0 else 0.0

            candidates.append((corr, i, ret_pct))

        candidates.sort(key=lambda x: x[0], reverse=True)

        chosen = []
        chosen_indices = []
        for corr, idx, ret_pct in candidates:
            if len(chosen) >= n_top:
                break
            # Enforce 14-day separation between analog windows
            if any(abs(idx - ex) < 14 for ex in chosen_indices):
                continue
            chosen_indices.append(idx)
            raw_date = str(dates[idx - 1])[:10]

            # Extract 22-point trajectory (Day 0 anchor to Day 21 exit)
            anchor_price = float(prices[idx - 1])
            traj_returns = []
            hist_prices = []
            date_series = []
            for d in range(forecast_len + 1):
                p_d = float(prices[idx - 1 + d])
                ret_d = float(((p_d - anchor_price) / anchor_price) * 100.0) if anchor_price > 0 else 0.0
                traj_returns.append(round(ret_d, 2))
                hist_prices.append(round(p_d, 2))
                date_series.append(str(dates[idx - 1 + d])[:10])

            chosen.append({
                "rank": len(chosen) + 1,
                "date": raw_date,
                "similarity": round(float(corr), 3),
                "terminal_return_pct": round(ret_pct, 2),
                "direction": "UP ↗" if ret_pct >= 0 else "DOWN ↘",
                "trajectory_returns": traj_returns,
                "historical_prices": hist_prices,
                "dates_series": date_series,
            })

        return chosen

    # Page loads (refresh=False) rebuild every card from the saved files: about 1 s per asset (7 CSV reads, the conformal
    # analog search, the multiscale reading, the regime / network / meta models), so the Market Matrix and the allocation
    # took 15-40 s per call. A built card is reused while NO input file has changed (newest modification time and file
    # count of the data, model, config and journal folders) and for at most _SIGNAL_CACHE_TTL seconds; callers get a copy.
    # 2026-11-23 (user: the Market Matrix "takes one minute"): with 21 assets a cold load took ~60 s, and the cache went cold every
    # 10 minutes and after every price write. Now: 3 h expiry (a card uses the clock only as a fallback date; any input change still
    # clears it), one folder scan per request instead of two per asset (_STAMP_MEMO_S), and a background warmer
    # (start_card_warmer, hub only) that rebuilds the cards once the files settle, so a page load finds them ready.
    _SIGNAL_CACHE_TTL = 3 * 3600.0
    _STAMP_MEMO_S = 1.0
    CARD_WARM_EVERY_S = 30.0
    CARD_SETTLE_S = 20.0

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
        """Loads and formats signal produced natively by MATLAB engine.
        refresh=False (page loads): saved readings only. No mixture-of-experts computation, no market-context
        download, no TimesFM computation and no forward-ledger row; the background refresh (start_readings_refresh) does those."""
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
        """Builds the card from the saved MATLAB signal (see load_matlab_signal)."""
        clean_id = asset_id.strip().upper()
        matlab_dir = Path(__file__).resolve().parent.parent / "matlab_engine" / "data"
        json_path = matlab_dir / f"{clean_id}_last_signal.json"
        if not json_path.exists() and clean_id == "BTC":
            json_path = matlab_dir / "last_signal.json"
        if not json_path.exists() and clean_id == "BTC":
            json_path = matlab_dir / "BTC_last_signal.json"

        if not json_path.exists():
            return None

        try:
            with open(json_path, "r", encoding="utf-8", errors="replace") as f:
                s = json.load(f)
        except Exception as e:
            logger.warning(f"Failed to read MATLAB signal JSON for {asset_id}: {e}")
            return None

        asset_info = get_asset_by_id(asset_id) or {"id": asset_id, "name": asset_id, "symbol": asset_id}

        dir_val = int(s.get("direction_final", 0))
        card_text = s.get("card_text", "")
        accuracy_info = self.get_asset_accuracy(asset_id)
        if accuracy_info.get("available"):
            wf_acc = accuracy_info.get("walk_forward_accuracy_pct")
            bt_acc = accuracy_info.get("directional_accuracy_pct", 0.0)
            pf = accuracy_info.get("profit_factor", 0.0)
            sharpe = accuracy_info.get("sharpe", 0.0)
            trades = accuracy_info.get("active_trades", 0)
            if wf_acc is not None:
                ci = accuracy_info.get("walk_forward_ci95") or {}
                ci_str = f"95% CI {ci.get('low')}-{ci.get('high')}%" if ci.get("low") is not None else ""
                n_tr = accuracy_info.get("walk_forward_independent_trades")
                base = accuracy_info.get("walk_forward_baseline_pct")
                edge_note = "" if accuracy_info.get("edge_proven") else ", edge not statistically proven"
                acc_line = (
                    f"  Historical Accuracy: {wf_acc:.1f}% on held-out years ({ci_str}, {n_tr} independent trades; "
                    f"blind guess {base}%{edge_note}) | Backtest: {bt_acc:.1f}% (PF: {pf:.2f}, Sharpe: {sharpe:.2f})\n"
                )
            else:
                acc_line = f"  Historical Accuracy: {bt_acc:.1f}% (PF: {pf:.2f}, Sharpe: {sharpe:.2f} | {trades} trades)\n"

            if "Historical Accuracy:" in card_text:
                card_text = re.sub(r"[ \t]*Historical Accuracy:[^\n]*\n?", acc_line, card_text)
            elif "Model Agreement:" in card_text:
                parts = card_text.split("Model Agreement:")
                first_line = parts[1].split("\n")[0]
                rest = "\n".join(parts[1].split("\n")[1:])
                card_text = parts[0] + "Model Agreement:" + first_line + "\n" + acc_line + rest
            elif "ACTIONABLE ADVICE:" in card_text:
                parts = card_text.split("ACTIONABLE ADVICE:")
                card_text = parts[0] + acc_line + "\n  ACTIONABLE ADVICE:" + parts[1]

        # The "Tuned Gates" line stays MATLAB's (trade_signal.m tuned_card_line reads the same gate file): a rewrite here printed
        # "BOTH only" and dropped the agreement count.
        if card_text != s.get("card_text", ""):
            s["card_text"] = card_text
            try:
                json_path.write_text(json.dumps(s, indent=2), encoding="utf-8")
                txt_path = MATLAB_DATA_DIR / f"{clean_id}_last_card_text.txt"
                txt_path.write_text(card_text, encoding="utf-8")
            except Exception as e:
                logger.debug(f"Could not persist updated card text for {clean_id}: {e}")

        # Dynamic advice resolution: inspect card_text for explicit ACTIONABLE ADVICE
        actionable_advice = ""
        for line in card_text.splitlines():
            if "ACTIONABLE ADVICE:" in line:
                actionable_advice = line.split("ACTIONABLE ADVICE:")[-1].strip().upper()
                break

        if "ABSTAIN" in actionable_advice or "NO_TRADE" in actionable_advice or "SKIP" in actionable_advice or dir_val == 0:
            direction_str = "ABSTAIN"
        elif "LONG" in actionable_advice or dir_val == 1:
            direction_str = "LONG"
        elif "SHORT" in actionable_advice or dir_val == -1:
            direction_str = "SHORT"
        else:
            direction_str = "ABSTAIN"

        regime_idx = int(s.get("current_regime", 1))
        regime_names = ["LOW VOLATILITY", "MEDIUM VOLATILITY", "HIGH VOLATILITY"]
        regime_name = regime_names[regime_idx - 1] if 1 <= regime_idx <= 3 else "UNKNOWN"

        start_d_str = s.get("date", datetime.now(timezone.utc).strftime("%Y-%m-%d"))
        try:
            start_dt = datetime.strptime(start_d_str, "%Y-%m-%d")
        except Exception:
            start_dt = datetime.now(timezone.utc)
        # 21 BARS ahead (core/horizon.py): weekends are skipped for equities, indices, gold and FX.
        fc_dates = forecast_dates(asset_id, start_dt) or [(start_dt + timedelta(days=i + 1)).strftime("%Y-%m-%d") for i in range(21)]

        entry_pr = float(s.get("entry_price", 0.0))
        p5 = [float(x) for x in s.get("predicted_p5", [])]
        p25 = [float(x) for x in s.get("predicted_p25", [])]
        p50 = [float(x) for x in s.get("predicted_p50", [])]
        p75 = [float(x) for x in s.get("predicted_p75", [])]
        p95 = [float(x) for x in s.get("predicted_p95", [])]
        mean_p = [float(x) for x in s.get("predicted_mean", [])]

        margin_q = float(s.get("margin_quarter", 0.0))
        kelly_q = float(s.get("kelly_quarter", 0.0))
        sl_pct = abs(float(s.get("net_leveraged_sl", 10.0)))
        lev = int(s.get("leverage", 5))

        # Target levels. MATLAB's trade_signal.m exports the exact levels its card and risk gate used (tp_price /
        # sl_price); use those so the card, the gate and the journal judge the same trade. Older JSON files lack them and
        # fall back to the forecast bands.
        tp_val = p50[-1] if p50 else 0.0
        p5_worst = min(p5) if p5 else 0.0
        p95_worst = max(p95) if p95 else 0.0
        sl_val = p5_worst if direction_str == "LONG" else (p95_worst if direction_str == "SHORT" else 0.0)
        m_tp, m_sl = _to_float_or_none(s.get("tp_price")), _to_float_or_none(s.get("sl_price"))
        if direction_str in ("LONG", "SHORT") and m_tp and m_sl and m_tp > 0 and m_sl > 0:
            tp_val, sl_val = m_tp, m_sl

        # Risk reward
        rr_ratio = 1.0
        if direction_str == "LONG" and abs(entry_pr - sl_val) > 1e-4:
            rr_ratio = round(abs(tp_val - entry_pr) / abs(entry_pr - sl_val), 2)
        elif direction_str == "SHORT" and abs(sl_val - entry_pr) > 1e-4:
            rr_ratio = round(abs(entry_pr - tp_val) / abs(sl_val - entry_pr), 2)
        # With the take-profit cap (averaged-fan mode) the exit sits closer than the fan's P95 / P5; the gate still judges the
        # fan's own reward:risk, which MATLAB exports as risk_reward. rr_ratio stays the reward:risk of the exit actually used.
        # (2026-10-09: judging the capped exit instead blocked every BTC, ETH, NVDA, GOOGL and WTOIL call in the 2020-26
        # walk-forward - 47 trades instead of 356, pooled log growth 0.30 instead of 7.58 - so the 10-07 decision stands.)
        gate_rr = rr_ratio
        if s.get("tp_capped") and _to_float_or_none(s.get("risk_reward")) is not None:
            gate_rr = round(float(s["risk_reward"]), 2)

        # A trade's target must lie on the profit side of its entry and its stop on the loss side. Anything else (for
        # example a LONG whose median forecast sits below the entry) would be booked as an instant "win" at a loss.
        levels_ok = True
        if direction_str == "LONG":
            levels_ok = tp_val > entry_pr > sl_val > 0
        elif direction_str == "SHORT":
            levels_ok = 0 < tp_val < entry_pr < sl_val

        # --- Risk gates (enforced here too, so cached / older MATLAB JSON can never publish a bad trade) ---
        lev_hazard = bool(s.get("leverage_hazard", False))
        max_safe_lev = _to_int_or_none(s.get("max_safe_leverage"))
        try:
            min_rr = float(self.settings.get("min_risk_reward", 1.2))
        except (TypeError, ValueError):
            min_rr = 1.2
        if s.get("bracket_rule") == "fan_p95_p5" and _to_float_or_none(s.get("min_rr_gate")) is not None:
            # Averaged-fan mode: take-profit = fan P95 / P5, stop = fan P5 / P95, judged at the card's own minimum (fan_min_risk_reward).
            min_rr = float(s["min_rr_gate"])
        risk_gate_note = ""
        if direction_str in ("LONG", "SHORT"):
            if not levels_ok:
                risk_gate_note = (f"RISK GATE: target {tp_val:,.2f} / stop {sl_val:,.2f} are not on the correct sides of "
                                  f"the {entry_pr:,.2f} entry for a {direction_str}.")
            elif lev_hazard:
                risk_gate_note = (
                    f"RISK GATE: Stop-Loss lies beyond the liquidation price at {lev}x leverage"
                    + (f" (max safe leverage {max_safe_lev}x)." if max_safe_lev else ".")
                )
            elif gate_rr < min_rr:
                risk_gate_note = f"RISK GATE: Risk:Reward 1:{gate_rr:.2f} is below the minimum 1:{min_rr:.2f}."
        gate_badge = "ABSTAIN (Risk Gate)"
        asset_policy = load_policy(asset_id)
        tuned = s.get("tuned_gates") if isinstance(s.get("tuned_gates"), dict) else None
        if not risk_gate_note and not tuned:
            # (With per-asset tuned gates the card already applied the tuned directions; the policy lab does not veto on top.)
            # Per-asset policy from core/asset_lab.py: switches off directions that lose in walk-forward and,
            # where confirmed on unseen data, requires TimesFM agreement.
            tfm_dir = (s.get("timesfm_forecast") or {}).get("predicted_direction")
            policy_note = policy_veto(asset_policy, direction_str, tfm_dir)
            if policy_note:
                risk_gate_note, gate_badge = policy_note, "ABSTAIN (Asset Policy)"
        raw_direction_before_gate = None
        if risk_gate_note:
            raw_direction_before_gate = direction_str
            direction_str = "ABSTAIN"
            sl_val = 0.0
            if "ACTIONABLE ADVICE:" in card_text:
                card_text = override_card(card_text, raw_direction_before_gate, gate_badge, risk_gate_note)
            else:
                card_text = card_text.rstrip() + f"\n  ACTIONABLE ADVICE: ABSTAIN — {risk_gate_note}\n"

        conf_val = round(float(s.get("confidence", 0.5)) * 100, 1)

        # Thresholds & model agreement
        raw_th = float(s.get("abstention_threshold", 0.0))
        if raw_th == 0.0 and "Threshold =" in card_text:
            try:
                raw_th = float(card_text.split("Threshold =")[1].split(")")[0].strip())
            except Exception as e:
                logger.warning(f"abstention threshold not parsed from the card ({type(e).__name__}: {e})")

        num_agree = int(s.get("num_agree", 0))
        num_active = int(s.get("num_active", 0))
        if num_active > 0:
            agree_pct = round((num_agree / num_active) * 100, 1)
            agree_str = f"{num_agree}/{num_active} models"
        else:
            agree_pct = conf_val
            agree_str = s.get("consensus_str", f"{conf_val}% Agree")

        tp_pct_val = round(abs(tp_val - entry_pr) / max(1e-4, entry_pr) * 100, 1) if entry_pr > 0 else 0.0
        sl_pct_val = round(abs(entry_pr - sl_val) / max(1e-4, entry_pr) * 100, 1) if entry_pr > 0 else 0.0
        exit_d_val = s.get("exit_date") or (fc_dates[-1] if fc_dates else "+21 Days")
        if not trades_every_day(asset_id):
            bar_exit = horizon_exit_date(asset_id, start_d_str)
            if bar_exit and bar_exit != exit_d_val:
                # MATLAB printed 21 calendar days; the validated horizon is 21 bars. Keep the card and the record in step.
                card_text = re.sub(r"(Exit by\s+)\d{4}-\d{2}-\d{2}", lambda m: m.group(1) + bar_exit, card_text)
                exit_d_val = bar_exit

        signal = {
            "asset_id": asset_id.upper(),
            "asset_name": asset_info.get("name", asset_id),
            "symbol": asset_info.get("symbol", asset_id),
            "date": start_d_str,
            # The closed bar the card was computed from: the conformal / agreement gates score exactly this bar (not a later one).
            "feature_date": s.get("feature_date"),
            "last_bar_partial": s.get("last_bar_partial"),
            "entry_price": entry_pr,
            "take_profit": round_price(tp_val),
            "stop_loss": round_price(sl_val),
            "tp_pct": tp_pct_val,
            "sl_pct": sl_pct_val,
            "abstention_threshold": raw_th,
            "exit_date": exit_d_val,
            "num_agree": num_agree,
            "num_active": num_active,
            "agreement_models": agree_str,
            "agreement_pct": agree_pct,
            "risk_reward": rr_ratio,
            "confidence": conf_val,
            "direction": direction_str,
            "status_badge": direction_str,
            "regime": regime_idx,
            "regime_name": regime_name,
            "consensus_score": round(float(s.get("confidence", 0.5)), 3),
            "consensus_str": s.get("consensus_str", ""),
            "status": "ACTIVE_TRADE" if direction_str in ("LONG", "SHORT") else "NO_TRADE",
            "card_text": card_text,
            "engine": "MATLAB R2025b (Native)",
            "dates": fc_dates,
            "range_source": s.get("range_source", "knn"),
            "bracket_rule": s.get("bracket_rule", ""),
            "bracket_source": s.get("bracket_source", ""),          # slow6_bar21 = stop / take-profit / R:R of the 6 slower KNNs at bar 21 (the replayed rule)
            "tp_capped": bool(s.get("tp_capped", False)),               # take-profit capped at take_profit_cap_pct from the entry
            "tp_cap_pct": _to_float_or_none(s.get("tp_cap_pct")),
            "tp_fan_price": _to_float_or_none(s.get("tp_fan_price")),   # the uncapped fan take-profit
            "risk_reward_fan": gate_rr,                                 # what the R:R gate judged
            "tuned_gates": tuned,                                       # per-asset tuned gates used by this card (None = global settings)   # fan_p95_p5: take-profit = fan P95 (LONG) / P5 (SHORT), not the median
            "range_note": s.get("range_note", ""),
            "knn_fan": ({k: [float(x) for x in s.get(f"knn_predicted_{k}", [])] for k in ("p5", "p25", "p75", "p95")}
                        if s.get("range_source") in ("moe", "timescales") and s.get("knn_predicted_p5") else None),
            # The fan is the average of these KNNs when range_source == 'timescales'; the daily KNN's own mean / median stay visible for comparison.
            "fan_knns": [str(x) for x in (s.get("fan_knns") or [])] if isinstance(s.get("fan_knns"), list) else ([str(s["fan_knns"])] if s.get("fan_knns") else []),
            "knn_daily_paths": ({"mean": [float(x) for x in s.get("knn_predicted_mean", [])], "p50": [float(x) for x in s.get("knn_predicted_p50", [])]}
                                if s.get("range_source") == "timescales" and s.get("knn_predicted_p50") else None),
            "forecast_prices": {
                "p5": p5,
                "p25": p25,
                "p50": p50,
                "p75": p75,
                "p95": p95,
                "mean": mean_p,
            },
            "position_size": self._position_size(asset_id, s, direction_str, lev, tp_pct_val, sl_pct_val),
            "kelly_sizing": {
                "recommended_position_usd": round(margin_q, 2),
                "recommended_position_pct": round(kelly_q * 100, 1),
                "max_dollar_risk": round(margin_q * sl_pct / 100, 2),
                "account_risk_pct": round(kelly_q * sl_pct, 2),
                "effective_leverage": lev,
                "quarter_size": round(float(s.get("btc_size_quarter", 0.0)), 4),
                "half_size": round(float(s.get("btc_size_half", 0.0)), 4),
                "full_size": round(float(s.get("btc_size_full", 0.0)), 4),
            },
            "historical_accuracy": accuracy_info,
            "discord_dispatched": False,
            "leverage_hazard": lev_hazard,
            "max_safe_leverage": max_safe_lev,
            "min_risk_reward": min_rr,
            # Why the card says what it says (MATLAB's reason; a rule applied below replaces it with its own) and the rest of the
            # card that the Discord message shows (it used to show "The model abstains." for every no-trade card).
            "actionable_reason": risk_gate_note or str(s.get("actionable_reason") or ""),
            "card_details": self._card_details(s, card_text, entry_pr, mean_p, p5, p95, tuned),
        }
        if accuracy_info.get("sizing_p_win") is not None:
            signal["p_win"] = accuracy_info["sizing_p_win"]
            signal["edge_proven"] = accuracy_info.get("edge_proven", False)
        if risk_gate_note:
            signal["risk_gate"] = risk_gate_note
            signal["raw_matlab_direction"] = raw_direction_before_gate
            signal["status_badge"] = gate_badge
            signal["governance_note"] = risk_gate_note
        if asset_policy:
            signal["asset_policy"] = {k: asset_policy.get(k) for k in (
                "chosen_policy", "confirmed", "enabled_long", "enabled_short", "require_timesfm_agreement",
                "breakeven_pct", "generated")}

        meta = self._meta_prediction(asset_id.strip().upper(), s)
        if meta:
            signal["meta_model"] = meta

        nn = self._nn_prediction(asset_id.strip().upper())
        if nn:
            signal["nn_forecast"] = nn

        moe =self._moe_prediction(asset_id.strip().upper(), s, refresh=refresh)
        if moe:
            signal["moe_forecast"] = moe

        ms = self._multiscale_reading(asset_id.strip().upper(), s)
        if ms:
            signal["multiscale_knn"] = ms

        regime = self._regime_prediction(asset_id.strip().upper(), s, nn=nn, moe=moe, refresh=refresh)
        if regime:
            signal["regime_context"] = regime

        # Primary analogs resolution
        cached_analogs = s.get("primary_analogs")
        if (
            cached_analogs
            and isinstance(cached_analogs, list)
            and not any("Top Analog" in str(a.get("date", "")) for a in cached_analogs)
            and any(isinstance(a, dict) and a.get("trajectory_returns") for a in cached_analogs)
        ):
            signal["primary_analogs"] = cached_analogs
        else:
            computed_analogs = self.compute_spearman_analogs(asset_id, df=df, n_top=10)
            signal["primary_analogs"] = computed_analogs
            if json_path.exists() and computed_analogs:
                try:
                    s["primary_analogs"] = computed_analogs
                    with open(json_path, "w", encoding="utf-8") as f:
                        json.dump(s, f, indent=2)
                except Exception as e:
                    logger.warning(f"signal cache not written ({type(e).__name__}: {e})")

        if df is not None:
            tail_df = df.tail(60)
            signal["chart_history"] = {
                "dates": [d.strftime("%Y-%m-%d") for d in tail_df.index],
                "open": [round(float(x), 4) for x in tail_df["Open"]],
                "high": [round(float(x), 4) for x in tail_df["High"]],
                "low": [round(float(x), 4) for x in tail_df["Low"]],
                "close": [round(float(x), 4) for x in tail_df["Close"]],
                "volume": [round(float(x), 2) for x in tail_df["Volume"]],
            }

        # TimesFM 3.0 Foundation AI Validation (purely additive & fail-safe)
        tfm_cfg = self.settings.get("timesfm", {})
        if tfm_cfg.get("enabled", False):
            # 1. Reuse existing cached TimesFM predictions if already present in JSON
            if s.get("timesfm_forecast") and s.get("timesfm_validation"):
                tfm_price = s["timesfm_forecast"]
                blend_res = s["timesfm_validation"]
                signal["timesfm_forecast"] = tfm_price
                signal["timesfm_validation"] = blend_res
                if "timesfm_volatility" in s:
                    signal["timesfm_volatility"] = s["timesfm_volatility"]

                if _tfm_governs(tfm_cfg):
                    if blend_res.get("filter_contrarian_short") and direction_str == "SHORT":
                        block_call(signal, "ABSTAIN (TimesFM Protected)", TFM_SHORT_NOTE)
                    elif direction_str == "LONG" and blend_res.get("agreement") == "CONTRARIAN_LONG_CONFLICT":
                        if "kelly_sizing" in signal and tfm_cfg.get("adjust_sizing_on_conflict", False):
                            orig_usd = signal["kelly_sizing"].get("recommended_position_usd", 0.0)
                            signal["kelly_sizing"]["recommended_position_usd"] = round(orig_usd * 0.70, 2)
                            signal["kelly_sizing"]["governance_adjustment"] = "Position size reduced 30% due to conflicting TimesFM macro signal."
            elif refresh:
                try:
                    from core.timesfm_engine import timesfm_engine
                    if timesfm_engine is not None and timesfm_engine.is_available():
                        if df is None:
                            df, _ = self.data_engine.get_asset_data(asset_id)
                        if df is not None and "Close" in df.columns:
                            tfm_price = timesfm_engine.forecast_prices(df["Close"].values, horizon=21)
                            if tfm_price:
                                signal["timesfm_forecast"] = tfm_price
                                knn_dir = "UP" if direction_str == "LONG" else ("DOWN" if direction_str == "SHORT" else "NEUTRAL")
                                knn_ret = ((tp_val - entry_pr) / max(entry_pr, 1e-4) * 100.0) if direction_str in ("LONG", "SHORT") else 0.0   # expected move to the target (negative for a short)
                                blend_res = timesfm_engine.blend_signals(
                                    omni_return_pct=knn_ret,
                                    omni_direction=knn_dir if knn_dir != "NEUTRAL" else tfm_price["predicted_direction"],
                                    omni_confidence=conf_val,
                                    tfm_forecast=tfm_price,
                                    blend_weight=float(tfm_cfg.get("blend_weight", 0.30)),
                                )
                                signal["timesfm_validation"] = blend_res

                                if _tfm_governs(tfm_cfg):
                                    if blend_res.get("filter_contrarian_short") and direction_str == "SHORT":
                                        block_call(signal, "ABSTAIN (TimesFM Protected)", TFM_SHORT_NOTE)
                                    elif direction_str == "LONG" and blend_res.get("agreement") == "CONTRARIAN_LONG_CONFLICT":
                                        if "kelly_sizing" in signal and tfm_cfg.get("adjust_sizing_on_conflict", False):
                                            orig_usd = signal["kelly_sizing"].get("recommended_position_usd", 0.0)
                                            signal["kelly_sizing"]["recommended_position_usd"] = round(orig_usd * 0.70, 2)
                                            signal["kelly_sizing"]["governance_adjustment"] = "Position size reduced 30% due to conflicting TimesFM macro signal."

                                if tfm_cfg.get("use_volatility_forecast", True):
                                    tfm_vol = timesfm_engine.forecast_volatility(df, horizon=21)
                                    if tfm_vol:
                                        signal["timesfm_volatility"] = tfm_vol

                                if tfm_cfg.get("include_in_discord_card", True) and "TIMESFM 3.0 FOUNDATION AI" not in signal.get("card_text", ""):
                                    tfm_dir_tag = f"[{tfm_price['predicted_direction']}]"
                                    agree_tag = "CONFIRMATION (High Conviction)" if "AGREE" in blend_res["agreement"] else "CONTRARIAN WARNING (Reduce Risk)"
                                    vol_line = f"  Forecast 21d Volatility: {signal.get('timesfm_volatility', {}).get('predicted_avg_volatility', 'N/A')}% ({signal.get('timesfm_volatility', {}).get('regime_name', 'N/A')})\n" if 'timesfm_volatility' in signal else ""
                                    ai_block = (
                                        "\n------------------------------------------------------------------------\n"
                                        "  TIMESFM 3.0 FOUNDATION AI VALIDATION\n"
                                        f"  TimesFM Forecast (21d):  {tfm_price['predicted_return_pct']:+.2f}% {tfm_dir_tag} (80% Band: {tfm_price['lower_bound_return_pct']:+.1f}% to {tfm_price['upper_bound_return_pct']:+.1f}%)\n"
                                        f"  Foundation Alignment:    {blend_res['agreement']} — {agree_tag}\n"
                                        f"  Blended 70/30 Return:    {blend_res['blended_return_pct']:+.2f}%\n"
                                        f"{vol_line}"
                                        "------------------------------------------------------------------------\n"
                                    )
                                    signal["card_text"] = signal.get("card_text", "").rstrip() + "\n" + ai_block

                                # Cache TimesFM back to disk JSON
                                if json_path.exists():
                                    try:
                                        s["timesfm_forecast"] = signal.get("timesfm_forecast")
                                        s["timesfm_validation"] = signal.get("timesfm_validation")
                                        if "timesfm_volatility" in signal:
                                            s["timesfm_volatility"] = signal.get("timesfm_volatility")
                                        with open(json_path, "w", encoding="utf-8") as f:
                                            json.dump(s, f, indent=2)
                                    except Exception as e:
                                        logger.warning(f"signal cache not written ({type(e).__name__}: {e})")
                except Exception as e:
                    logger.warning(f"TimesFM signal validation notice: {e}")

        if evo_strategy.is_enabled(asset_id, self.settings):
            # Trade module = evolved strategy for this asset: it decides direction and size; the KNN's call, the short policy and the
            # trend filter (rules for the KNN's calls) do not apply. The KNN's ranges stay on the card and the chart.
            self._apply_evo_module(signal, asset_id)
        else:
            self._apply_short_policy(signal, asset_id)
            self._apply_trend_filter(signal, asset_id)
        self._annotate_conformal(signal, asset_id, df=df)
        self._annotate_position_limits(signal)
        return signal

    def _apply_evo_module(self, signal: Dict[str, Any], asset_id: str) -> None:
        """
        Trade module "evo" (Settings: trade_module, evo_assets; core/evo_strategy.py): the asset's evolved strategy sets the card's
        direction and size from its reading of the last closed bar. No take-profit; the stop is the move that takes the asset's
        whole share. A missing or out-of-date reading is NO TRADE with the reason, never a silent fall back to the KNN's call.
        """
        clean = asset_id.strip().upper()
        r = evo_strategy.reading(clean)
        knn_dir = str(signal.get("direction", "")).upper()
        bar = str(signal.get("feature_date") or "")[:10]
        problem = None
        if r is None:
            problem = "no reading yet (run the asset)"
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
        signal["knn_direction"] = knn_dir
        signal["raw_matlab_direction"] = knn_dir
        signal["direction"] = d
        signal["status"] = "ACTIVE_TRADE" if trade else "NO_TRADE"
        signal["status_badge"] = d if trade else ("NO TRADE (strategy reading missing)" if problem else "FLAT (evolved strategy)")
        signal["engine"] = "Evolved strategy (per asset)"
        signal["take_profit"], signal["tp_pct"], signal["risk_reward"] = 0.0, 0.0, 0.0
        signal["stop_loss"] = round_price(sz["stop_price"]) if trade and sz.get("stop_price") else 0.0
        signal["sl_pct"] = round(float(sz["liq_move_pct"]), 2) if signal["stop_loss"] else 0.0
        if problem:
            reason = f"Evolved strategy: {problem}."
        else:
            reason = (f"Evolved strategy reads {r['direction']} after the close of {r['bar_date']} "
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
                "rule": f"evolved strategy: sized on this asset's own {evo_strategy.usd(100, capital)}"}
        else:
            signal["position_size"] = None
        if r is None:
            signal["evo_strategy"] = {"problem": problem}
        else:
            keep = ("bar_date", "direction", "position", "previous_position", "score", "since", "bars_in_side", "max_leverage",
                    "strategy_created", "strategy_id", "stats", "history")
            # today: what to trade on the exchange after this bar (open / add / reduce / flip / keep), for the matrix card
            signal["evo_strategy"] = {**{k: r.get(k) for k in keep}, "problem": problem, "sizing": sz,
                                      "today": None if problem else evo_strategy.order_change(r, sz)}
        signal["card_text"] = evo_strategy.card_text(clean, str(signal.get("date") or ""), entry, r, sz, problem,
                                                     signal.get("card_text", ""))
        if not problem:
            self._evo_close_note(signal, clean, r, d)

    def _evo_from_held_size(self, clean: str, r: Dict[str, Any]) -> Dict[str, Any]:
        """
        The reading with previous_position = the size the open strategy trade HOLDS (journal: its opening size and every ADD / REDUCE
        booked since), so the card's "from X to Y" and the % to add or close start from what the user holds. Before 2026-11-24 it was
        the recomputed history's value of the bar before, which can differ from what the app published that day (GOLD 2026-11-23:
        published 2.5363x, recomputed 1.8865x: the card said REDUCE 61% from 188.65% where the trade held 253.63%). Unchanged when no
        strategy trade is open on the reading's side, or the trade was opened on this very bar (its opening card keeps saying OPEN).
        """
        try:
            trade = self._open_evo_trade(clean)
            if not trade or str(trade.get("direction") or "").upper() != str(r.get("direction") or "").upper():
                return r
            snap = trade.get("evo_strategy") if isinstance(trade.get("evo_strategy"), dict) else {}
            bar = str(r.get("bar_date") or "")[:10]
            if str(snap.get("bar_date") or "")[:10] >= bar:
                return r
            held = evo_strategy.held_size(trade, r, before_bar=bar)
            if held is None:
                return r
            sign = 1.0 if str(r.get("direction")).upper() == "LONG" else -1.0
            return {**r, "previous_position": round(sign * held, 4), "previous_from": "open trade",
                    "recomputed_previous_position": r.get("previous_position")}
        except Exception as e:
            logger.info(f"Held size of the open {clean} strategy trade not read ({e}); the card uses the bar before")
            return r

    def _evo_close_note(self, signal: Dict[str, Any], clean: str, r: Dict[str, Any], d: str) -> None:
        """
        The card's line when this bar ends a position. A strategy trade (trade_module 'evo'; a KNN trade on a module asset is handed to
        the strategy by the run) is closed WHOLE by the journal at the close of the bar where the strategy reads flat or the other side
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
            msg = (f"The evolved strategy for {clean} {ended} after the close of {str(closed.get('exit_date'))[:10]}: CLOSE YOUR WHOLE "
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
            # Not booked yet (the run hands KNN trades to the strategy and books the close before the card; this is a card built
            # before that run): the strategy owns every trade on a module asset, so the advice is the same.
            msg = (f"The evolved strategy for {clean} {what} after the close of {bar}: CLOSE YOUR WHOLE {old} (opened "
                   f"{existing.get('date')}, entry {evo_strategy.fmt_price(existing.get('entry_price'))}). The journal closes all of "
                   f"it at that close when the asset is run.")
        if not msg:
            return
        signal["close_recommendation"] = msg
        signal["close_recommended_direction"] = old
        if d == "ABSTAIN":
            signal["status_badge"] = f"CLOSED {old} (strategy flat)" if closed else f"CLOSE {old} RECOMMENDED"
        signal["card_text"] = signal["card_text"].replace("\n  Advice Reason:", f"\n  CLOSE ADVICE:        {msg}\n  Advice Reason:", 1)

    def _short_edge_proven(self, asset_id: str) -> bool:
        """True only when this asset's SHORT calls beat their own base rate with 95% confidence in walk-forward."""
        try:
            from core.validation import direction_inputs, validate_asset

            res = validate_asset(asset_id.strip().upper())
            return bool(direction_inputs((res or {}).get("sizing_inputs") or {}, "SHORT").get("edge_proven"))
        except Exception as e:
            logger.info(f"Short edge check unavailable for {asset_id} ({e}); treating as unproven")
            return False

    @staticmethod
    def _card_details(s: Dict[str, Any], card_text: str, entry: float, mean_p: List[float], p5: List[float], p95: List[float],
                      tuned: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """The parts of MATLAB's card (trade_signal.m) that the Discord message repeats: the raw vote, the status line, leverage and
        liquidation, funding, the fan's expected move and range, the timescale agreement and how independent the daily analogs are."""
        raw = ""
        m = re.search(r"Raw Model Consensus:[ ]+([^\n]*)", card_text or "")
        if m:
            raw = m.group(1).strip()
        ag = (s.get("multiscale") or {}).get("agreement") if isinstance(s.get("multiscale"), dict) else None
        min_agree = ((tuned or {}).get("params") or {}).get("min_agree")
        num = lambda k: _to_float_or_none(s.get(k))
        # The fan in the signal file starts at the anchor close; the card rescales it to the live entry (trade_signal.m fan_scale), so
        # its expected move is the fan's own % move and its range the rescaled P5 / P95.
        anchor = num("anchor_price")
        scale = num("fan_scale") or (entry / anchor if anchor and entry > 0 else 1.0)
        return {
            "raw_consensus": raw,
            "status_str": str(s.get("status_str") or ""),
            "confidence_name": s.get("conf_name"),
            "vote_weight_pct": round(100 * float(s["agree_weight"]), 1) if _to_float_or_none(s.get("agree_weight")) is not None else None,
            "regime_no_edge": bool(s.get("regime_no_edge", False)),
            "leverage": _to_int_or_none(s.get("leverage")),
            "leverage_requested": _to_int_or_none(s.get("leverage_requested")),
            "leverage_auto_reduced": bool(s.get("leverage_auto_reduced", False)),
            "max_safe_leverage": _to_int_or_none(s.get("max_safe_leverage")),
            "liq_price": num("liq_price"),
            "liq_dist_pct": num("liq_dist_pct"),
            "mmr_pct": round(100 * num("mmr"), 2) if num("mmr") is not None else None,
            "funding_acc_pct": num("funding_acc_pct"),
            "net_leveraged_tp_pct": num("net_leveraged_tp"),
            "net_leveraged_sl_pct": num("net_leveraged_sl"),
            "expected_move_pct": round((mean_p[-1] * scale / entry - 1) * 100, 2) if mean_p and entry > 0 else None,
            "range_p5": p5[-1] * scale if p5 else None,
            "range_p95": p95[-1] * scale if p95 else None,
            "range_note": s.get("range_note", ""),
            "timescale_agreement": ({k: ag.get(k) for k in ("n_up", "n_down", "n_voices", "all_agree")} if isinstance(ag, dict) else None),
            "min_agree": min_agree,
            "analog_n": _to_int_or_none(s.get("analog_n")),
            "analog_n_days": _to_int_or_none(s.get("analog_n_days")),
            "analog_n_months": _to_int_or_none(s.get("analog_n_months")),
            "analog_up_weight_pct": round(100 * num("analog_up_weight"), 1) if num("analog_up_weight") is not None else None,
        }

    def _position_size(self, asset_id: str, s: Dict[str, Any], direction: str, leverage: Any,
                       tp_pct: float, sl_pct: float) -> Optional[Dict[str, Any]]:
        """
        The card's position size: margin as % of capital (Settings: margin_pct_per_trade, crypto_margin_pct_per_trade), what the
        stop-loss and the take-profit then do to the capital, and the dollar margin on the configured capital (the journal sizes its
        dollar P&L with it). MATLAB computes it (trade_signal.m, position_*); a signal file written before that gets the same rule here.
        """
        if str(direction).upper() not in ("LONG", "SHORT"):
            return None
        capital = app_settings.asset_capital(self.settings)       # the asset's own $100 (2026-11-21)
        crypto = bool(s.get("position_is_crypto")) if "position_is_crypto" in s else cluster_of(asset_id) == "crypto"
        pct = _to_float_or_none(s.get("position_margin_pct"))
        if pct is None or pct <= 0:
            pct = float(self.settings.get("crypto_margin_pct_per_trade" if crypto else "margin_pct_per_trade", 10.0 if crypto else 30.0))
        lev = float(leverage or 1)
        loss = _to_float_or_none(s.get("position_loss_at_sl_pct"))
        gain = _to_float_or_none(s.get("position_gain_at_tp_pct"))
        base_pct = _to_float_or_none(s.get("position_margin_base_pct")) or pct
        mult = _to_float_or_none(s.get("position_trend_mult"))
        trend_txt = str(s.get("position_trend_label") or "")
        side = _to_float_or_none(s.get("position_trend_side"))
        if mult is None and self.settings.get("trend_sizing_enabled", True):
            # signal file written before trend sizing existed: apply the same rule here (trade_signal.m did it on newer files)
            try:
                ts = trend_sizing.trend_side(asset_id)
                mult = trend_sizing.multiplier(direction, ts["side"], float(self.settings.get("trend_size_up", 1.5)),
                                               float(self.settings.get("trend_size_down", 0.5)))
                trend_txt, side = trend_sizing.label(direction, ts, mult), ts["side"]
                base_pct = pct
                pct = min(pct * mult, 100.0)
                if loss is not None:
                    loss *= mult
                if gain is not None:
                    gain *= mult
            except Exception as e:  # sizing must never break a card
                logger.info(f"Trend sizing unavailable for {asset_id} ({e}); base size")
        if loss is None:
            loss = -pct * min(lev * abs(sl_pct), 100.0) / 100.0
        if gain is None:
            gain = pct * lev * abs(tp_pct) / 100.0
        return {"margin_pct": round(pct, 2), "notional_pct": round(pct * lev, 2), "leverage": lev,
                "loss_at_stop_pct": round(loss, 2), "gain_at_tp_pct": round(gain, 2), "crypto": crypto,
                "capital": capital, "margin_usd": round(capital * pct / 100.0, 2),
                "base_margin_pct": round(float(base_pct), 2), "trend_mult": float(mult) if mult is not None else 1.0,
                "trend_side": int(side) if side is not None else 0, "trend_label": trend_txt,
                "rule": (f"{float(self.settings.get('margin_pct_per_trade', 30.0)):g}% per trade, "
                         f"{float(self.settings.get('crypto_margin_pct_per_trade', 10.0)):g}% for crypto"
                         + (f", x{float(self.settings.get('trend_size_up', 1.5)):g} with / x{float(self.settings.get('trend_size_down', 0.5)):g} "
                            f"against the 200-day trend" if self.settings.get("trend_sizing_enabled", True) else ""))}

    def _apply_short_policy(self, signal: Dict[str, Any], asset_id: str) -> None:
        """
        Shorts are held to a stricter standard than longs until they earn it: no asset's short calls have a proven edge
        over "always short", and pooled they hit less often than the market simply fell. `shorts_mode`:
          probe   - size a SHORT whose edge is unproven at `short_probe_scale` (default 50%) of its normal size;
          off     - turn every SHORT into an ABSTAIN;
          normal  - no change.
        Idempotent: it only ever rewrites the freshly built signal, never the stored MATLAB JSON.
        """
        if str(signal.get("direction", "")).upper() != "SHORT":
            return
        mode = str(self.settings.get("shorts_mode", "probe")).strip().lower()
        if mode == "normal" or mode not in ("probe", "off"):
            return
        if mode == "probe" and self._short_edge_proven(asset_id):
            return
        if mode == "off":
            block_call(signal, "ABSTAIN (Shorts Off)",
                             "SHORTS OFF: shorts are switched off (Settings > shorts policy): no asset has a proven short-side edge.")
            return
        try:
            scale = min(max(float(self.settings.get("short_probe_scale", 0.5)), 0.05), 1.0)
        except (TypeError, ValueError):
            scale = 0.5
        ks = signal.get("kelly_sizing")
        if not isinstance(ks, dict) or scale >= 1.0 or ks.get("short_probe_scale"):
            return
        for key in ("recommended_position_usd", "recommended_position_pct", "max_dollar_risk", "account_risk_pct",
                    "quarter_size", "half_size", "full_size"):
            if isinstance(ks.get(key), (int, float)):
                ks[key] = round(ks[key] * scale, 4 if key.endswith("_size") else 2)
        ks["short_probe_scale"] = scale
        prior = str(ks.get("governance_adjustment") or "").strip()
        ks["governance_adjustment"] = (
            f"{prior} SHORT probe: size cut to {scale:.0%} because this asset's short calls have no proven edge "
            f"over the market's own drift."
        ).strip()
        ps = signal.get("position_size")
        if isinstance(ps, dict) and not ps.get("short_probe_scale"):
            for key in ("margin_pct", "notional_pct", "loss_at_stop_pct", "gain_at_tp_pct", "margin_usd"):
                if isinstance(ps.get(key), (int, float)):
                    ps[key] = round(ps[key] * scale, 2)
            ps["short_probe_scale"] = scale
        signal["short_probe"] = True
        if "SHORT PROBE" not in signal.get("card_text", ""):
            margin_txt = f": margin {ps['margin_pct']:g}% of capital" if isinstance(ps, dict) else ""
            signal["card_text"] = signal.get("card_text", "").rstrip() + (
                f"\n  SHORT PROBE: position size cut to {scale:.0%} of the size above{margin_txt} (no proven short-side edge).\n"
            )

    def _apply_trend_filter(self, signal: Dict[str, Any], asset_id: str) -> None:
        """
        200-day trend filter (Settings `trend_filter_enabled`, web Settings "Block LONGs below the 200-day average"): a LONG whose last
        CLOSED daily close is below its 200-day average becomes no trade. Same side as the trend sizing on the card (core/trend_sizing.py,
        trade_signal.m read_trend_side); it used to read the still-forming bar of today. Replayed on the held-out years on 2026-10-26
        (scripts/research/trend_filter_test.py, long only): validation $180.0 -> $180.8 and test $115.0 -> $116.0 per $100 per asset
        with NIKKEI, whose prices were dated one day early then; without NIKKEI validation $186.6 -> $183.9, test $111.1 -> $113.2.
        """
        if not self.settings.get("trend_filter_enabled", False):
            return
        if str(signal.get("direction", "")).upper() != "LONG":
            return
        try:
            ts = trend_sizing.trend_side(asset_id)
            if ts.get("side", 0) < 0:
                block_call(signal, "ABSTAIN (Below 200d SMA)", (
                    f"TREND FILTER: the last closed close {ts['close']:,.6g} ({ts['date']}) is {abs(ts['dist_pct']):.1f}% below its "
                    f"200-day average {ts['sma']:,.6g}; Settings block LONGs below the 200-day average."))
                logger.info(f"Trend filter activated for {asset_id}: close {ts['close']:.6g} < SMA200 {ts['sma']:.6g} -> ABSTAIN")
        except Exception as e:
            logger.warning(f"Trend filter check failed for {asset_id} ({e}); ignoring")

    def _annotate_conformal(self, signal: Dict[str, Any], asset_id: str, df: Optional[pd.DataFrame] = None) -> None:
        """
        The Python analog engine's reading of the card's bar, information only: the inductive conformal non-conformity of the
        current 20D state on the 6D PCA manifold, alpha_t = mean(||q_P - P_(i)||) / (median_{i < j}(||P_(i) - P_(j)||) + 1e-6),
        and its S-Map / analog median returns.
        Until 2026-10-23 alpha_t > 0.88 turned a LONG / SHORT into ABSTAIN (conformal gate) and a SHORT whose S-Map and analog median
        returns had opposite signs became ABSTAIN (S-Map agreement gate). Replayed on each asset's validation and test years, the
        conformal gate blocked 17-53% of the eligible trades and was not better on both (long only, no take-profit cap: validation
        $257 -> $188 per $100, test $119 -> $118); the S-Map gate was mixed (shorts: validation $97 -> $96, test $81 -> $88). Both
        were removed (user decision 2026-10-23).
        """
        clean_id = asset_id.strip().upper()
        try:
            from core.analog_engine import AnalogEngine
            eng = AnalogEngine()

            if df is None or "Close" not in df.columns:
                p, d, df_loaded = eng._load_price_data(clean_id)
                df_use = df_loaded
            else:
                p = df["Close"].values.astype(float)
                d = df["Date"].values if "Date" in df.columns else np.arange(len(p))
                df_use = df

            # Score the same CLOSED bar the card was made from (its feature_date), never today's still-forming bar: the forming bar
            # moves with the live price, so the gate flipped during the day (BTC 2026-10-19: alpha 0.77 on the card's bar, 2.61 on the
            # forming bar -> the LONG card showed as ABSTAIN after a page reload).
            # Same rule as the KNN and the Trade Brain: a bar dated today (UTC) is still forming and is never scored.
            d = np.array([str(x)[:10] for x in d])
            fd = str(signal.get("feature_date") or "")[:10]
            today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            if fd and (d <= fd).any():
                n_keep = int(np.where(d <= fd)[0][-1]) + 1
            elif signal.get("last_bar_partial") or (len(d) and d[-1] >= today_utc):
                n_keep = len(p) - 1
            else:
                n_keep = len(p)
            p, d, df_use = p[:n_keep], d[:n_keep], df_use.iloc[:n_keep]
            signal["conformal_bar_date"] = str(d[-1]) if len(d) else None

            if len(p) < 150:
                return

            sub_h = df_use["High"].values.astype(float) if "High" in df_use.columns else None
            sub_l = df_use["Low"].values.astype(float) if "Low" in df_use.columns else None
            sub_v = df_use["Volume"].values.astype(float) if "Volume" in df_use.columns else None

            res = eng.compute_analogs_for_date(
                prices=p,
                dates=d,
                target_idx=len(p) - 1,
                lookback=28,
                forecast_len=21,
                n_top=10,
                include_trajectories=False,
                engine_mode="pca_cluster",
                highs=sub_h,
                lows=sub_l,
                volumes=sub_v,
                asset_id=clean_id,
            )

            alpha_nc = float(res.get("conformal_nonconformity", 0.70))
            in_dist = bool(res.get("conformal_in_distribution", True))
            regime = str(res.get("conformal_regime", "in_distribution"))

            signal["conformal_nonconformity"] = round(alpha_nc, 3)
            signal["conformal_in_distribution"] = in_dist
            signal["conformal_regime"] = regime
            signal["spectral_radius"] = res.get("spectral_radius", 1.0)
            signal["hybrid_mode"] = res.get("hybrid_mode", "unknown")
            signal["analog_smap_return"] = res.get("predicted_smap_return")
            signal["analog_median_return"] = res.get("predicted_median_return")

            # Format conformal diagnosis line for trade card
            if in_dist:
                conf_line = f"  Conformal Manifold:  alpha_t = {alpha_nc:.2f} <= 0.88 (In-Distribution, information only)\n"
            else:
                conf_line = f"  Conformal Manifold:  alpha_t = {alpha_nc:.2f} > 0.88 (Out-of-Distribution, information only)\n"

            card_text = signal.get("card_text", "")
            if "Conformal Manifold:" in card_text:
                card_text = re.sub(r"[ \t]*Conformal Manifold:[^\n]*\n?", conf_line, card_text)
            elif "Historical Accuracy:" in card_text:
                parts = card_text.split("Historical Accuracy:")
                first_line = parts[1].split("\n")[0]
                rest = "\n".join(parts[1].split("\n")[1:])
                card_text = parts[0] + "Historical Accuracy:" + first_line + "\n" + conf_line + rest
            elif "ACTIONABLE ADVICE:" in card_text:
                parts = card_text.split("ACTIONABLE ADVICE:")
                card_text = parts[0] + conf_line + "  ACTIONABLE ADVICE:" + parts[1]
            else:
                card_text = card_text.rstrip() + "\n" + conf_line

            signal["card_text"] = card_text
        except Exception as e:
            logger.warning(f"Conformal reading failed for {asset_id} ({e}); card unchanged")

    def _write_daily_funding(self, asset_id: str) -> None:
        """Point MATLAB's card at this asset's funding rate (it reads one value from data/app_settings.txt per run)."""
        txt_path = MATLAB_DATA_DIR / "app_settings.txt"
        try:
            lines = txt_path.read_text(encoding="utf-8").splitlines()
            new = f"daily_funding={trade_costs.daily_funding_pct(asset_id):.4f}"
            out = [new if ln.startswith("daily_funding=") else ln for ln in lines]
            if new not in out:
                out.append(new)
            txt_path.write_text("\n".join(out) + "\n", encoding="utf-8")
        except Exception as e:
            logger.warning(f"Could not set the funding rate for {asset_id} in app_settings.txt ({e}); MATLAB keeps the previous value")

    def run_matlab_pipeline(
        self,
        asset_id: str,
        scenario: int = 1,
        test_fraction: float = 0.20,
        job_id: Optional[str] = None,
        step_callback: Optional[Callable[[str, float, Optional[str]], None]] = None,
        epoch: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        """Runs one MATLAB batch job at a time (see _MATLAB_RUN_LOCK)."""
        if epoch is None:
            epoch = current_run_epoch()
        if not _MATLAB_RUN_LOCK.acquire(blocking=False):
            logger.info(f"Another MATLAB job is running; {asset_id.upper()} is waiting for it to finish...")
            if step_callback:
                step_callback("Step 2/5: Queued", 0.30, "Waiting for the running MATLAB job to finish...")
            _MATLAB_RUN_LOCK.acquire()
        try:
            _check_not_cancelled(epoch, asset_id.strip().upper())  # cancelled while queued behind another run
            sig = self._run_matlab_pipeline_locked(asset_id, scenario, test_fraction, job_id, step_callback, epoch=epoch)
            if scenario > 1:
                # Still inside the lock: TimesFM (GPU + ~1.5 GB RAM) must not overlap the next MATLAB job.
                self._run_research_refresh(asset_id.strip().upper(), step_callback)
                _check_not_cancelled(epoch, asset_id.strip().upper())
                sig = self.load_matlab_signal(asset_id.strip().upper()) or sig  # re-read with fresh numbers
            return sig
        finally:
            _MATLAB_RUN_LOCK.release()

    def _run_research_refresh(
        self, clean_id: str, step_callback: Optional[Callable[[str, float, Optional[str]], None]] = None
    ) -> None:
        """
        After a Scenario 2 (full reset) re-exported the KNN predictions: re-score them (walk-forward validation),
        extend the TimesFM backtest to any new dates and refit the pooled meta-model. Runs as a separate
        process so the TimesFM weights are released afterwards. Never fails the job: on error the
        previous research files stay in place.
        """
        if step_callback:
            step_callback("Step 3/5: Research Refresh", 0.78, f"Re-scoring {clean_id}, TimesFM backtest, meta-model...")
        proc = None
        try:
            proc = subprocess.Popen(
                [sys.executable, "-m", "core.research_refresh", clean_id],
                cwd=str(Path(__file__).resolve().parent.parent),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            with _RUNS_LOCK:  # Cancel kills it with the MATLAB processes
                _live_children.add(proc.pid)
            out, err = proc.communicate(timeout=1800)
            if proc.returncode != 0:
                logger.warning(f"Research refresh for {clean_id} failed:\n{(err or out)[-2000:]}")
            else:
                logger.info(f"Research refresh for {clean_id} completed.")
        except subprocess.TimeoutExpired:
            _kill_tree(proc.pid)
            logger.warning(f"Research refresh for {clean_id} timed out after 1800s; previous research files kept.")
        except Exception as e:
            logger.warning(f"Research refresh for {clean_id} could not start: {e}")
        finally:
            if proc is not None:
                _untrack_child(proc.pid)

    def _run_matlab_pipeline_locked(
        self,
        asset_id: str,
        scenario: int = 1,
        test_fraction: float = 0.20,
        job_id: Optional[str] = None,
        step_callback: Optional[Callable[[str, float, Optional[str]], None]] = None,
        epoch: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Executes native MATLAB script for the asset via batch command line.
        Scenario 1 (today's prediction): future_forecast_knn + trade_signal on the trained model.
        Scenario 2 (full reset): run_pipeline(asset, 2) - rebuild, recalibrate, backtest, then predict.
        """
        asset_clean = asset_id.strip().upper()
        if epoch is None:
            epoch = current_run_epoch()
        logger.info(f"Triggering Native MATLAB Engine (R2025b) for {asset_clean} (Scenario {scenario})...")

        m_dir_str = str(MATLAB_DIR).replace("\\", "/")

        if scenario == 1:
            batch_cmd = f"cd('{m_dir_str}'); future_forecast_knn('{asset_clean}'); trade_signal('{asset_clean}', 1); exit;"
        elif scenario == 2:
            batch_cmd = f"cd('{m_dir_str}'); run_pipeline('{asset_clean}', 2); exit;"
        else:
            raise ValueError(f"Unknown scenario {scenario}: use 1 (today's prediction) or 2 (full reset).")

        timeout_sec = 1200 if scenario == 1 else 6 * 3600   # Full Reset on the whole history (SP500 since 1927) takes far longer than the old 10-year window
        proc = None
        self._write_daily_funding(asset_clean)
        self._prepare_range_override(asset_clean, step_callback)
        # Training years (the user's method, core/year_splits.py): a Full Reset of an asset without a picked permutation first trains
        # once per permutation (10 runs) and picks the lowest validation + test error; every training then uses the picked one.
        if scenario == 2 and year_splits.picked(asset_clean, MATLAB_DATA_DIR) is None:
            permutation_search.run(asset_clean, MATLAB_DIR, step_callback=step_callback)
        try:
            training_split.write_for_asset(asset_clean, MATLAB_DATA_DIR)
        except Exception as e:   # no price file yet (e.g. a brand-new asset before its first download): MATLAB runs without a split
            logger.warning(f"Year split for {asset_clean} not written: {e}")
            training_split.write_perm(None, MATLAB_DATA_DIR)
        try:
            if step_callback:
                step_callback("Step 2/5: Executing MATLAB Engine", 0.35, f"Launched MATLAB R2025b batch worker for {asset_clean}...")
            
            proc = subprocess.Popen(
                ["matlab", "-batch", batch_cmd],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            if not _track_child(proc.pid, epoch):
                raise RunCancelled(f"{asset_clean} run cancelled: nothing journaled or posted.")

            stdout_lines = []
            stderr_lines = []

            def _stream_pipe(pipe, accum, is_err=False):
                try:
                    for line in iter(pipe.readline, ""):
                        clean_l = line.strip()
                        if clean_l:
                            accum.append(clean_l)
                            if not is_err and step_callback:
                                if "--- Step 1/" in clean_l:
                                    step_callback("Step 2/5: Syncing Market Data", 0.30, clean_l)
                                elif "--- Step 2/" in clean_l:
                                    step_callback("Step 2/5: Rebuilding 63-Model Ensemble", 0.45, clean_l)
                                elif "--- Step 3/" in clean_l:
                                    step_callback("Step 2/5: Compiling Memory Banks", 0.55, clean_l)
                                elif "--- Step 4/" in clean_l:
                                    step_callback("Step 2/5: Calibrating Thresholds & Backtest", 0.65, clean_l)
                                elif "--- Step 5/" in clean_l:
                                    step_callback("Step 2/5: Generating 21-Day Forecast", 0.70, clean_l)
                                elif "--- Step 6/" in clean_l:
                                    step_callback("Step 2/5: Generating Trade Signal", 0.75, clean_l)
                                elif "SCENARIO" in clean_l:
                                    step_callback("Step 2/5: MATLAB Completed", 0.80, clean_l)
                                else:
                                    step_callback("Step 2/5: Executing MATLAB Engine", 0.40, clean_l)
                except Exception as e:
                    logger.debug(f"best-effort step skipped ({type(e).__name__}: {e})")
                finally:
                    try:
                        pipe.close()
                    except Exception as e:
                        logger.debug(f"best-effort step skipped ({type(e).__name__}: {e})")

            t_out = threading.Thread(target=_stream_pipe, args=(proc.stdout, stdout_lines, False), daemon=True)
            t_err = threading.Thread(target=_stream_pipe, args=(proc.stderr, stderr_lines, True), daemon=True)
            t_out.start()
            t_err.start()

            try:
                proc.wait(timeout=timeout_sec)
                t_out.join(timeout=5)
                t_err.join(timeout=5)
            except subprocess.TimeoutExpired:
                raise

            _check_not_cancelled(epoch, asset_clean)  # killed by Cancel: not a MATLAB failure
            logger.info(f"MATLAB run completed with return code {proc.returncode}")
            if proc.returncode != 0:
                err_text = "\n".join(stderr_lines).strip()
                if not err_text:
                    err_lines = [l for l in stdout_lines if "Error" in l or "error" in l]
                    err_text = "\n".join(err_lines[-10:]) if err_lines else "\n".join(stdout_lines[-15:])
                logger.error(f"MATLAB process failed for {asset_clean} (exit code {proc.returncode}):\n{err_text}")
                raise RuntimeError(f"MATLAB pipeline failed for {asset_clean} (exit code {proc.returncode}):\n{err_text}")
        except subprocess.TimeoutExpired:
            logger.error(f"MATLAB process timed out after {timeout_sec}s for {asset_clean} (Scenario {scenario})")
            if proc:
                try:
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
                except Exception:
                    proc.kill()
            raise RuntimeError(f"MATLAB pipeline execution timed out after {timeout_sec}s for {asset_clean} (Scenario {scenario}).")
        except RunCancelled:
            logger.info(f"MATLAB run for {asset_clean} stopped by Cancel.")
            raise
        except Exception as e:
            logger.error(f"Failed to execute MATLAB batch process for {asset_clean}: {e}")
            if proc:
                try:
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
                except Exception as e:
                    logger.debug(f"best-effort step skipped ({type(e).__name__}: {e})")
            raise
        finally:
            if proc:
                _untrack_child(proc.pid)

        if step_callback:
            step_callback("Step 3/5: Loading Signal Output", 0.75, f"Reading generated trade signal for {asset_clean}...")

        sig = self.load_matlab_signal(asset_clean)
        if not sig:
            raise RuntimeError(f"MATLAB pipeline finished but did not produce a signal file for {asset_clean}.")
        return sig

    def load_matlab_backtest(self, asset_id: str) -> Dict[str, Any]:
        """Loads structured backtest output exported by MATLAB backtest_knn.m."""
        clean_id = asset_id.strip().upper()
        json_path = MATLAB_DATA_DIR / f"{clean_id}_backtest.json"
        if not json_path.exists() and clean_id == "BTC":
            json_path = MATLAB_DATA_DIR / "BTC_backtest.json"

        if json_path.exists():
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    bt_data = json.load(f)
                    asset_info = get_asset_by_id(clean_id) or {"name": clean_id}
                    bt_data["asset_name"] = asset_info.get("name", clean_id)
                    return bt_data
            except Exception as e:
                logger.error(f"Failed to load backtest JSON from {json_path}: {e}")

        raise RuntimeError(f"No MATLAB backtest results found for {clean_id}.")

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
        Executes forecasting pipeline for an asset natively via MATLAB R2025b.
        scenario: 1 (today's prediction with new data and current volatility) or 2 (full reset)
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
        asset_info = get_asset_by_id(clean_id)
        if not asset_info:
            raise ValueError(f"Asset '{clean_id}' not found in registry.")

        if step_callback:
            step_callback("Step 1/5: Ingesting Market Data", 0.15, f"Fetching OHLCV & macro data for {clean_id}...")

        # Step 1: Ensure latest sanitized OHLCV data & macro indicators are synced to MATLAB data directory
        # Scenario 2 (full reset) re-downloads every bar; otherwise only the recent bars are fetched and appended.
        df, asset_info = self.data_engine.get_asset_data(clean_id, force_refresh=force_refresh or (scenario > 1), full_history=scenario > 1)
        current, why = data_is_current(df, clean_id)
        if not current:
            # Never forecast or trade on a stale / gapped history (an asset once ran on years-old prices unnoticed).
            raise RuntimeError(f"Price data for {clean_id} is not current ({why}). Refresh the data before trading it.")
        try:
            self.data_engine.sync_macro_indicators(force_refresh=force_refresh or (scenario > 1), full_history=scenario > 1)
        except Exception as e:
            logger.warning(f"Macro indicators sync notice: {e}")
        _check_not_cancelled(epoch, clean_id)

        # Check if asset has a dedicated trained model and backtest file; if not, auto-rebuild from scratch
        model_mat = MATLAB_DATA_DIR / f"{clean_id}_knn_model.mat"
        bt_file = MATLAB_DATA_DIR / f"{clean_id}_backtest.json"
        if clean_id == "BTC" and not model_mat.exists():
            model_mat = MATLAB_DIR / "knn_model.mat"
        if not model_mat.exists() or not bt_file.exists():
            logger.info(f"Asset '{clean_id}' lacks calibrated model/backtest. Auto-optimizing features from scratch...")
            force_rebuild_model = True

        # Check existing cached signal if refresh not requested and scenario == 1
        if not force_refresh and not force_rebuild_model and scenario == 1:
            cached_sig = self.load_matlab_signal(clean_id, df)
            if cached_sig:
                # Mark signal as stale if it's not from today
                sig_date = cached_sig.get("date", "")
                today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
                if sig_date and sig_date != today_str:
                    cached_sig["stale"] = True
                    cached_sig["stale_note"] = f"Signal from {sig_date} (cached). Run pipeline to refresh."
                if dispatch_discord:
                    res = self.notifier.send_discord_signal(cached_sig)
                    cached_sig["discord_dispatched"] = res.get("success", False)
                return cached_sig

        # Trade module "evo": today's reading of the asset's evolved strategy from the fresh prices (MATLAB make_inputs, ~20 s).
        # Only on a real run (the saved-card shortcut above returns first, so opening an asset in the web never starts MATLAB or
        # touches the journal). A failure leaves the old reading in place; the card then says the reading is out of date and takes no
        # trade. An asset taken off the module keeps getting its reading while a strategy trade on it is still open, so the strategy
        # that opened it closes it.
        evo_on = evo_strategy.is_enabled(clean_id, self.settings)
        if evo_on or self._open_evo_trade(clean_id):
            if step_callback:
                step_callback("Step 1/5: Evolved strategy", 0.2, f"Reading the evolved strategy for {clean_id}...")
            self._refresh_evo_reading(clean_id, evo_on)
            _check_not_cancelled(epoch, clean_id)

        # Refresh the walk-forward sizing inputs from the latest per-bar export before MATLAB sizes the trade
        self._refresh_validation(clean_id)

        # Step 2: Execute Native MATLAB Engine with chosen scenario
        eff_scenario = scenario
        if force_rebuild_model:
            eff_scenario = 2
        mat_sig = self.run_matlab_pipeline(
            clean_id,
            scenario=eff_scenario,
            job_id=job_id,
            step_callback=step_callback,
            epoch=epoch,
        )
        if not mat_sig:
            raise RuntimeError(f"Native MATLAB engine execution did not produce a signal for {clean_id}.")
        mat_sig = self._heal_stale_evo_reading(clean_id, mat_sig, epoch)

        if step_callback:
            step_callback("Step 4/5: Chart History & Journal", 0.85, f"Populating trajectory data and journal for {clean_id}...")

        # Step 3: Populate chart history if missing
        if df is not None and "chart_history" not in mat_sig:
            tail_df = df.tail(60)
            mat_sig["chart_history"] = {
                "dates": [d.strftime("%Y-%m-%d") for d in tail_df.index],
                "open": [round(float(x), 4) for x in tail_df["Open"]],
                "high": [round(float(x), 4) for x in tail_df["High"]],
                "low": [round(float(x), 4) for x in tail_df["Low"]],
                "close": [round(float(x), 4) for x in tail_df["Close"]],
                "volume": [round(float(x), 2) for x in tail_df["Volume"]],
            }

        # Step 4: Log to SQLite Trade Journal (a signal blocked by the position limits is NOT logged / re-posted as a new trade).
        # A strategy trade that this bar ends was already closed by the journal check after the reading (see above).
        already_open = self._flag_if_already_open(mat_sig)
        _check_not_cancelled(epoch, clean_id)  # last checkpoint: past it the run journals and posts
        # An asset the user does not trade (Settings 'Currently trading', 2026-11-21) gets its card, but no journal trade and no post
        traded = app_settings.is_traded(clean_id, self.settings)
        mat_sig["traded"] = traded
        if not traded:
            logger.info(f"{clean_id} is not in 'Currently trading': card only, nothing journaled or posted.")
            return mat_sig
        if not already_open:
            self.journal.log_signal(mat_sig)
        elif mat_sig.get("position_block_code") == "already_open" and mat_sig.get("trade_module") == "evo" and mat_sig.get("existing_trade_id"):
            self.journal.update_open_evo_trade(mat_sig["existing_trade_id"], mat_sig)

        # Step 5: Optional Discord Broadcast
        if dispatch_discord and self.notifier.has_signal_targets():
            if already_open and mat_sig.get("position_block_code") in ("opposite_open", "already_open"):
                # Advise instead of staying silent: close the open trade (opposite) or consider adding (same). Never journaled.
                res = self.notifier.send_discord_signal(mat_sig)
                mat_sig["discord_dispatched"] = res.get("success", False)
            elif already_open:
                logger.info(
                    f"Skipping Discord post for {clean_id} {mat_sig.get('direction')}: "
                    f"{mat_sig.get('position_block_code')} ({mat_sig.get('governance_note')})."
                )
            else:
                res = self.notifier.send_discord_signal(mat_sig)
                mat_sig["discord_dispatched"] = res.get("success", False)

        return mat_sig

    def _open_evo_trade(self, clean_id: str) -> Optional[Dict[str, Any]]:
        try:
            return next((r for r in self.journal.open_positions(reconcile=False)
                         if str(r.get("asset_id") or "").upper() == clean_id and str(r.get("trade_module") or "").lower() == "evo"), None)
        except Exception as e:
            logger.info(f"Open strategy-trade lookup skipped ({e})")
            return None

    def _refresh_evo_reading(self, clean_id: str, evo_on: bool) -> None:
        """New strategy reading, then the journal: an open KNN trade on a module asset is handed to the strategy, and every strategy trade
        the new reading ends (flat or the other side) is closed whole at that bar's close BEFORE the card is built, so the card can say
        so and a side change opens the new side in this same run."""
        try:
            with _MATLAB_RUN_LOCK:
                res = evo_strategy.refresh([clean_id], self.settings)
            if res.get(clean_id, {}).get("error"):
                logger.warning(f"Evolved strategy reading for {clean_id}: {res[clean_id]['error']}")
        except Exception as e:
            logger.warning(f"Evolved strategy reading for {clean_id} failed: {e}")
        if evo_on:
            try:
                # the strategy takes over from its newest reading: bars before it were the KNN's (no retroactive close)
                r = evo_strategy.reading(clean_id) or {}
                dates = [str(d)[:10] for d in ((r.get("history") or {}).get("dates") or [])]
                bar = str(r.get("bar_date") or "")[:10]
                before = [d for d in dates if d < bar]
                self.journal.adopt_into_evo(clean_id, from_bar=before[-1] if before else bar)
            except Exception as e:
                logger.warning(f"Handing open {clean_id} trades to the strategy skipped: {e}")
        try:
            self.journal.reconcile_and_persist_trades()
        except Exception as e:
            logger.warning(f"Journal check after the {clean_id} strategy reading skipped: {e}")

    def _heal_stale_evo_reading(self, clean_id: str, sig: Dict[str, Any], epoch: Optional[int] = None) -> Dict[str, Any]:
        """
        Safety net for a strategy reading older than the bar the KNN used. Cause found 2026-11-13: make_inputs.m never gives the newest
        price row a feature row, so the reading was the SECOND-to-last row. Crypto / FX / futures files carry a forming row for today, so
        that was yesterday's closed bar; US stocks and indices before their session have none, so it was two bars ago (SP500, NVDA,
        GOOGL, BRK_B, NASDAQ were all NO TRADE on 2026-11-12 while the strategy held positions). export_evo_features.m now pads the last
        row. If a reading is still behind (the price file changed between the two reads), read the strategy again and rebuild the card
        from the saved outputs (no second MATLAB KNN run). If it is still behind, the card keeps saying why there is no trade.
        """
        problem = str((sig.get("evo_strategy") or {}).get("problem") or "") if sig.get("trade_module") == "evo" else ""
        if "older than the last closed bar" not in problem:
            return sig
        logger.info(f"{clean_id}: the strategy reading was a bar behind the KNN's ({problem}); reading it again.")
        self._refresh_evo_reading(clean_id, evo_strategy.is_enabled(clean_id, self.settings))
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
                                         cluster_cap=sig.get("trade_module") != "evo")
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
            who = "The evolved strategy" if sig.get("trade_module") == "evo" else "OmniKNN"
            msg = (f"{who} now reads {new_dir} on {sig.get('asset_id')} and recommends closing the open {old_dir} "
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
            msg = (f"OmniKNN still reads {d} on {sig.get('asset_id')}, in line with your open {d} "
                   f"(opened {existing.get('date')}, entry {existing.get('entry_price')}). It recommends considering "
                   f"an INCREASE in that position. Sizing is your decision; no new trade is journaled.")
            if sig.get("trade_module") == "evo":
                ps = sig.get("position_size") or {}
                cap = ps.get("capital") or app_settings.asset_capital(self.settings)
                order = float(ps.get("order_pct", ps.get("notional_pct", 0)) or 0)
                total = float(ps.get("total_margin_pct", ps.get("margin_pct", 0)) or 0)
                today = ((sig.get("evo_strategy") or {}).get("today") or {}).get("text")
                msg = (f"The evolved strategy still reads {d} on {sig.get('asset_id')}, in line with your open {d} "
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
                                         cluster_cap=signal.get("trade_module") != "evo")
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

    def ensure_asset_optimized(self, asset_id: str, min_accuracy: float = 70.0) -> Dict[str, Any]:
        """
        Checks whether an asset has a calibrated model and out-of-sample backtest.
        If missing or underperforming, triggers a Scenario 2 full reset automatically.
        """
        clean_id = asset_id.strip().upper()
        model_mat = MATLAB_DATA_DIR / f"{clean_id}_knn_model.mat"
        bt_file = MATLAB_DATA_DIR / f"{clean_id}_backtest.json"
        if clean_id == "BTC" and not model_mat.exists():
            model_mat = MATLAB_DIR / "knn_model.mat"

        needs_opt = False
        if not model_mat.exists() or not bt_file.exists():
            needs_opt = True
        else:
            acc_info = self.get_asset_accuracy(clean_id)
            if not acc_info.get("available") or acc_info.get("directional_accuracy_pct", 0) < min_accuracy:
                needs_opt = True

        if needs_opt:
            logger.info(f"Asset '{clean_id}' requires calibration. Triggering feature optimization...")
            return self.optimize_asset(clean_id)

        return {
            "success": True,
            "asset_id": clean_id,
            "calibrated": True,
            "historical_accuracy": self.get_asset_accuracy(clean_id),
        }

    def optimize_asset(self, asset_id: str) -> Dict[str, Any]:
        """
        Executes the native Scenario 2 (full reset) optimization for this asset:
        - Information Coefficient (IC) feature screening across ~196 transforms
        - Volatility regime boundaries calibrated to the asset
        - Causal BLAS architecture search (seq_len & K)
        - 3D selective abstention threshold tuning (T1, T2, T3)
        - Walk-forward causal out-of-sample backtest update
        """
        clean_id = asset_id.strip().upper()
        sig = self.run_pipeline(clean_id, force_refresh=True, force_rebuild_model=True)
        acc = self.get_asset_accuracy(clean_id)
        bt = {}
        try:
            bt = self.load_matlab_backtest(clean_id)
        except Exception as e:
            logger.warning(f"Could not load updated backtest for {clean_id}: {e}")
        return {
            "success": True,
            "asset_id": clean_id,
            "historical_accuracy": acc,
            "backtest": bt,
            "latest_signal": sig,
        }

    def optimize_all_assets(self) -> List[Dict[str, Any]]:
        """
        Runs full feature screening and threshold optimization across all registered assets.
        Ensures each asset's out-of-sample directional accuracy matches or exceeds BTC standards.
        """
        assets = load_assets_registry()
        results = []
        for a in assets:
            if not a.get("enabled", True):
                continue
            clean_id = a["id"].strip().upper()
            try:
                logger.info(f"Optimizing features and thresholds for asset '{clean_id}'...")
                res = self.optimize_asset(clean_id)
                results.append(res)
            except Exception as e:
                logger.error(f"Optimization error for asset '{clean_id}': {e}", exc_info=True)
                results.append({"success": False, "asset_id": clean_id, "error": str(e)})
        return results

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

    def run_backtest(
        self, asset_id: str, test_fraction: float = 0.20, force_rerun: bool = False
    ) -> Dict[str, Any]:
        """
        Executes causal walk-forward backtest natively in MATLAB R2025b via backtest_knn.m.
        """
        clean_id = asset_id.strip().upper()
        asset_info = get_asset_by_id(clean_id)
        if not asset_info:
            raise ValueError(f"Asset '{clean_id}' not found in registry.")

        # Ensure latest data exists in matlab_engine/data
        self.data_engine.get_asset_data(clean_id)

        # Check existing backtest cache or execute MATLAB backtest
        json_path = MATLAB_DATA_DIR / f"{clean_id}_backtest.json"
        if force_rerun or not json_path.exists():
            m_dir_str = str(MATLAB_DIR).replace("\\", "/")
            batch_cmd = f"cd('{m_dir_str}'); backtest_knn('{clean_id}', {test_fraction}); exit;"
            proc = None
            _MATLAB_RUN_LOCK.acquire()  # each MATLAB job opens an 8-worker parfor pool: never run two at once
            try:
                logger.info(f"Running dedicated backtest_knn for {clean_id} (test_fraction={test_fraction})...")
                proc = subprocess.Popen(
                    ["matlab", "-batch", batch_cmd],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                stdout, stderr = proc.communicate(timeout=1800)
                if proc.returncode != 0:
                    logger.warning(f"Backtest batch command warning:\n{stdout}\n{stderr}")
            except subprocess.TimeoutExpired:
                logger.error(f"Backtest timed out after 1800s for {clean_id}")
                if proc:
                    try:
                        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
                    except Exception:
                        proc.kill()
                raise RuntimeError(f"Backtest timed out for {clean_id}.")
            except Exception as e:
                logger.error(f"Direct backtest execution failed for {clean_id}: {e}")
                if proc:
                    try:
                        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
                    except Exception as e:
                        logger.debug(f"best-effort step skipped ({type(e).__name__}: {e})")
                raise
            finally:
                _MATLAB_RUN_LOCK.release()

        self._refresh_validation(clean_id)
        return self.load_matlab_backtest(clean_id)

    def _meta_prediction(self, clean_id: str, s: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Pooled meta-model view of today's MATLAB signal (None until `python -m core.meta_model` has run)."""
        try:
            from core.meta_model import predict_live

            entry = float(s.get("entry_price") or 0.0)
            path = s.get("predicted_mean") or []
            pred = float(np.log(float(path[-1]) / entry)) if entry > 0 and path and float(path[-1]) > 0 else None
            knn = {
                "raw_dir": float(np.sign(float(s.get("v_sum", 0.0)))),
                "confidence": float(s.get("confidence", 0.0)),
                "regime": int(s.get("current_regime", 1)),
                "coherence": float(s.get("analog_coherence", 0.0)),
                "pred_cum_return": pred,
            }
            return predict_live(clean_id, knn, s.get("timesfm_forecast"))
        except Exception as e:
            logger.warning(f"Meta-model prediction unavailable for {clean_id}: {e}")
            return None

    def _nn_prediction(self, clean_id: str) -> Optional[Dict[str, Any]]:
        """Pretrained global network (core/nn_engine.py): P(up over 21 bars) from the last 256 CLOSED bars. Informational only."""
        try:
            from core.nn_engine import get_engine

            eng = get_engine()
            if not eng.available():
                return None
            from core.timesfm_backtest import load_closes

            c = load_closes(clean_id)
            if c.empty:
                return None
            idx = pd.DatetimeIndex(c.index)
            idx = idx.tz_convert(None) if idx.tz is not None else idx
            # a bar dated today is still forming (the data engine writes the live price into it): leave it out, like the KNN
            if idx[-1].normalize() >= pd.Timestamp.now(tz="UTC").tz_localize(None).normalize():
                c = c.iloc[:-1]
            return eng.predict(c.values, as_of=str(c.index[-1])[:10])
        except Exception as e:
            logger.warning(f"Pretrained network unavailable for {clean_id}: {e}")
            return None

    def _prepare_range_override(self, clean_id: str, step_callback: Optional[Callable[[str, float, Optional[str]], None]] = None) -> None:
        """Write (or delete) matlab_engine/data/<ASSET>_range_override.json: the mixture-of-experts range that MATLAB's future_forecast_knn.m swaps
        into the fan's P5 / P25 / P75 / P95, and with it the card's stop-loss and "Forecast Range". Never fails a run: without models, data
        or a matching bar MATLAB keeps the KNN band. Switch off with `moe_range_enabled: false` in config/app_settings.json. Also writes
        matlab_engine/data/fan_settings.json: with `timescale_fan_enabled` (default true) the fan's mean, median and band are the average of the
        KNNs (daily, weekly, 2- to 6-bar) and the mixture's range is shown for comparison only; with `timescale_agreement_gate` (default true)
        a LONG / SHORT needs all seven KNNs to point the same way."""
        try:
            from core.moe_engine import write_range_override

            if step_callback:
                step_callback("Step 2/5: Preparing the forecast range", 0.33, f"Computing the volatility-routed range for {clean_id}...")
            settings = getattr(self, "settings", None) or {}
            enabled = bool(settings.get("moe_range_enabled", True))
            path = write_range_override(clean_id, enabled=enabled)
            try:  # the fan as the average of the KNNs (MATLAB reads this; on unless timescale_fan_enabled is false)
                from core.multiscale import write_fan_settings

                write_fan_settings(bool(settings.get("timescale_fan_enabled", True)),
                                   agreement_gate=bool(settings.get("timescale_agreement_gate", True)),
                                   min_rr=float(settings.get("fan_min_risk_reward", 1.0)),
                                   tp_cap_pct=float(settings.get("take_profit_cap_pct", 0.0)),
                                   tuned_gates=bool(settings.get("tuned_gates_enabled", True)))
            except Exception as e:
                logger.warning(f"Fan setting could not be written: {e}")
            logger.info(f"Forecast range for {clean_id}: {'mixture of experts' if path else 'KNN analog band (no override)'}")
        except Exception as e:
            logger.warning(f"Range override for {clean_id} could not be prepared: {e}")

    @staticmethod
    def _knn_band_pct(s: Dict[str, Any]) -> Optional[Dict[str, float]]:
        """The KNN analogs' own 21-day band as % moves from the last closed bar, None if the signal lacks it. Since the fan's P5 / P25 / P75 / P95 can be
        the mixture-of-experts range (signal range_source == 'moe'), the KNN band is read from knn_predicted_p* when present."""
        try:
            anchor = float(s.get("anchor_price") or s.get("entry_price"))
            out = {}
            for k in ("p5", "p25", "p50", "p75", "p95"):
                arr = s.get(f"knn_predicted_{k}") or (s.get(f"predicted_{k}") if k == "p50" or s.get("range_source") != "moe" else None)
                if not arr:
                    return None
                out[f"{k}_pct"] = round((float(arr[-1]) / anchor - 1.0) * 100.0, 2)
            return out
        except (TypeError, ValueError, ZeroDivisionError):
            return None

    def _multiscale_reading(self, clean_id: str, s: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Weekly and 2- to 6-bar KNNs that MATLAB wrote into the signal, their agreement, and their walk-forward evidence."""
        try:
            from core.multiscale import reading

            return reading(s, clean_id, MATLAB_DATA_DIR)
        except Exception as e:
            logger.warning(f"Multiscale KNN reading unavailable for {clean_id}: {e}")
            return None

    def _moe_prediction(self, clean_id: str, s: Dict[str, Any], refresh: bool = True) -> Optional[Dict[str, Any]]:
        """Mixture-of-experts range (core/moe_engine.py): calibrated 21-bar band from volatility-routed experts. Information only; logged to the forward ledger.
        refresh=False: the saved readings only (never recomputed while a page waits)."""
        try:
            from core.moe_engine import get_engine

            eng = get_engine()
            if not eng.available():
                return None
            return eng.reading(clean_id, self._knn_band_pct(s), saved_only=not refresh)
        except Exception as e:
            logger.warning(f"Mixture of experts unavailable for {clean_id}: {e}")
            return None

    def _regime_prediction(self, clean_id: str, s: Dict[str, Any], nn: Optional[Dict[str, Any]] = None,
                           moe: Optional[Dict[str, Any]] = None, refresh: bool = True) -> Optional[Dict[str, Any]]:
        """Market-context view (core/regime_model.py); None until `python -m core.regime_model` has run.
        refresh=False: the saved market-context panel, and no forward-ledger row (a page load must not log a reading
        made from yesterday's panel; the background refresh logs it with fresh data)."""
        try:
            from core.regime_model import predict_live

            raw_dir = int(np.sign(float(s.get("v_sum", 0.0))))
            active = int(s.get("direction_final", 0)) == 1
            ctx = predict_live(clean_id, raw_dir, active, refresh_panel=refresh)
            if ctx:
                try:  # forward test: log today's reading once per bar; outcomes resolve 21 bars later
                    from core import forward_ledger
                    from core.multiscale import fan_terminal_pct, ledger_extras as multiscale_ledger_extras

                    if refresh:
                        tfm = (s.get("timesfm_forecast") or {}).get("predicted_return_pct")
                        rng = {}
                        for lv, k in (("p05", "p5"), ("p25", "p25"), ("p50", "p50"), ("p75", "p75"), ("p95", "p95")):
                            rng[f"moe_{lv}_pct"] = ((moe or {}).get("terminal_pct") or {}).get(k)
                            rng[f"knn_{lv}_pct"] = ((moe or {}).get("knn_band") or {}).get(f"{k}_pct")
                        forward_ledger.record(clean_id, ctx, raw_dir, active, extras={
                            "p_up_nn": (nn or {}).get("p_up"), "nn_trained_through": (nn or {}).get("trained_through"),
                            "tfm_ret_pct": tfm, "knn_conf": s.get("confidence"),
                            "moe_trained_through": (moe or {}).get("trained_through"), **rng,
                            **multiscale_ledger_extras(s.get("multiscale")), **fan_terminal_pct(s)})
                    rep = forward_ledger.report()
                    ctx["live_track"] = {k: rep.get(k) for k in ("logged_rows", "resolved_rows", "first_logged", "first_resolved_expected",
                                                                 "status", "all_rows", "favorable", "range_scorecard")}
                except Exception as e:
                    logger.warning(f"Forward ledger unavailable: {e}")
            return ctx
        except Exception as e:
            logger.warning(f"Regime context unavailable for {clean_id}: {e}")
            return None

    def _refresh_validation(self, clean_id: str) -> None:
        """Recompute the honest (walk-forward) validation file that trade_signal.m sizes from."""
        try:
            from core.honest_refresh import refresh_single_asset_wf_and_backtest
            from core.gate_tuner import tune_asset
            refresh_single_asset_wf_and_backtest(clean_id)
            tune_asset(clean_id)
        except Exception as e_full:
            logger.debug(f"Full refresh attempt notice for {clean_id}: {e_full}")
            try:
                write_sizing_inputs(clean_id, MATLAB_DATA_DIR)
            except Exception as e:  # never block a run; sizing falls back to the shrunk backtest accuracy
                logger.warning(f"Honest validation refresh failed for {clean_id}: {e}")

    READINGS_REFRESH_EVERY_S = 1800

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
        assets, panel = [], False
        try:
            ids = [a["id"].strip().upper() for a in load_assets_registry() if a.get("enabled", True)]
            before = self._readings_fingerprint(ids)
            from core.market_context import load_panel

            load_panel(refresh=True)
            for aid in ids:
                try:
                    self.data_engine.get_asset_data(aid)  # prices first: the readings use the closed bars from the CSV
                    self.load_matlab_signal(aid)  # range for a new bar, forward-ledger row, TimesFM if missing
                except Exception as e:
                    logger.warning(f"Readings refresh for {aid} failed: {e}")
            after = self._readings_fingerprint(ids)
            assets = [a for a in ids if before.get(a) != after.get(a)]
            panel = before.get("panel") != after.get("panel")
            # the page reloads every card when told newer readings are in: build them first, so that reload is not cold
            try:
                self.warm_card_cache(settle=False)
            except Exception as wm_e:
                logger.warning(f"Card warm-up after the readings refresh failed: {wm_e}")
            if self.scheduler is not None and bool(self.settings.get("auto_backup_enabled", True)):
                try:
                    self.scheduler.ensure_daily_backup(
                        reason=f"Daily readings refresh ({', '.join(assets[:4]) or 'scheduled'})"
                    )
                except Exception as bk_e:
                    logger.warning(f"Daily auto-backup after readings refresh failed: {bk_e}")
        except Exception as e:
            logger.warning(f"Readings refresh failed: {e}")
        finally:
            parts = ([f"new data for {', '.join(assets)}"] if assets else []) + (["market context refreshed"] if panel else [])
            with self._readings_lock:
                self._readings_state.update(running=False, finished_at=datetime.now(timezone.utc).isoformat(),
                                            updated=bool(parts), updated_assets=assets, message="; ".join(parts))
            logger.info(f"Readings refresh finished: {'; '.join(parts) or 'nothing new'}.")

    def _readings_fingerprint(self, ids: List[str]) -> Dict[str, Any]:
        """What a page shows that the refresh can change: each asset's latest bar and range bar, and the panel file."""
        from core.market_context import PANEL_PATH

        try:
            from core.moe_engine import get_engine

            ranges = get_engine().readings(saved_only=True)
        except Exception:
            ranges = {}
        fp: Dict[str, Any] = {"panel": PANEL_PATH.stat().st_mtime if PANEL_PATH.exists() else None}
        for aid in ids:
            try:
                last_bar = self.data_engine.get_market_summary(aid).get("latest_date")
            except Exception:
                last_bar = None
            fp[aid] = ((ranges.get(aid) or {}).get("as_of"), last_bar)
        return fp


_pipeline_instance: Optional[OmniKNNPipeline] = None


def get_pipeline() -> OmniKNNPipeline:
    """Singleton getter for OmniKNNPipeline."""
    global _pipeline_instance
    if _pipeline_instance is None:
        _pipeline_instance = OmniKNNPipeline()
    return _pipeline_instance
