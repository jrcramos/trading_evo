"""
Evolved strategy module (2026-11-10, user: "let KNN be only to plot the ranges it currently does and switch strategy to this one,
let it be like modules. for trading i want this module on").

One evolved strategy per asset (scripts/research/evo: REvo over the 214 make_inputs signals + 16 Fibonacci readings, no KNN reading;
picked per asset on train + validation years against the asset's own buy-and-hold with drawdown in the score, test years never in
the fit). A strategy is a file models/evo/<ASSET>.json:

    score(t)    = EMA_smoothing( z(t) . w / sqrt(F) + bias ),   z = (input - train mean) / train sd, clipped to +/-5, missing = 0
    position(t) = sign(score) * min(emax, gain * max(0, |score| - dead_band)) * lev

position is in units of the capital given to the asset (2 = a long worth twice it), decided at the close of bar t and held to the
close of bar t+1. No take-profit and no stop: the position is whatever the strategy says after each closed bar.

Daily use: refresh(assets) recomputes the inputs from the price files (MATLAB make_inputs through
scripts/research/evo/export_evo_features.m, about 5 s an asset, then the Fibonacci readings in Python) and writes
matlab_engine/data/<ASSET>_evo_signal.json; reading(asset) returns it. The KNN is not involved: it keeps drawing the ranges.

Settings (core/app_settings.py): trade_module "knn" | "evo", evo_assets = the assets the module trades.
"""

from __future__ import annotations

import json
import logging
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from core import app_settings

logger = logging.getLogger("OmniKNN-Evo")

ROOT = Path(__file__).resolve().parent.parent
STRATEGY_DIR = ROOT / "models" / "evo"
DATA_DIR = ROOT / "matlab_engine" / "data"
FEATURE_DIR = DATA_DIR / "evo_features"
MATLAB_SRC = ROOT / "scripts" / "research" / "evo"
HISTORY_BARS = 120


def strategy_path(asset: str) -> Path:
    return STRATEGY_DIR / f"{asset.strip().upper()}.json"


def load_strategy(asset: str) -> Optional[Dict[str, Any]]:
    p = strategy_path(asset)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        logger.warning(f"Cannot read the evolved strategy of {asset} ({e})")
        return None


def available_assets() -> List[str]:
    """Assets that have an evolved strategy file."""
    if not STRATEGY_DIR.exists():
        return []
    have = {p.stem.upper() for p in STRATEGY_DIR.glob("*.json")}
    return [a for a in app_settings.asset_ids() if a in have]


def enabled_assets(settings: Optional[Dict[str, Any]] = None) -> List[str]:
    """Assets the module trades now: trade_module is 'evo', the asset is switched on and it has a strategy."""
    s = settings if settings is not None else app_settings.load()
    if str(s.get("trade_module", "knn")).lower() != "evo":
        return []
    on = {str(a).upper() for a in (s.get("evo_assets") or [])}
    return [a for a in available_assets() if a in on]


def is_enabled(asset: str, settings: Optional[Dict[str, Any]] = None) -> bool:
    return asset.strip().upper() in enabled_assets(settings)


def positions(strategy: Dict[str, Any], frame: pd.DataFrame) -> pd.DataFrame:
    """Score and position of the strategy on every row of `frame` (one row per bar, columns = raw inputs by name). A strategy with
    "members" (scripts/research/evo/evo_choose.m) trades the AVERAGE of its members' positions; its score is their average score."""
    names = list(strategy["feature_names"])
    missing = [n for n in names if n not in frame.columns]
    if missing:
        raise ValueError(f"{strategy['asset']}: {len(missing)} strategy inputs are not in today's features (first: {missing[0]})")
    F = frame[names].to_numpy(float)
    mu, sd = np.asarray(strategy["mu"], float), np.asarray(strategy["sd"], float)
    good = np.asarray(strategy["good"], bool)
    Z = np.zeros_like(F)
    Z[:, good] = np.clip((F[:, good] - mu[good]) / sd[good], -5, 5)
    Z = np.nan_to_num(Z, nan=0.0)
    members = strategy.get("members") or [strategy]
    score_sum = np.zeros(len(frame))
    pos_sum = np.zeros(len(frame))
    for m in members:
        raw = Z @ np.asarray(m["w"], float) / np.sqrt(len(names)) + float(m["bias"])
        al = float(m["smoothing"])
        score = raw.copy()
        if al > 0:
            prev = 0.0
            for t in range(len(raw)):                  # MATLAB filter(1 - al, [1, -al], raw): starts from 0
                prev = (1 - al) * raw[t] + al * prev
                score[t] = prev
        size = np.minimum(float(strategy["emax"]), float(m["gain"]) * np.maximum(0.0, np.abs(score) - float(m["dead_band"])))
        pos_sum += np.sign(score) * size * float(strategy["lev"])
        score_sum += score
    k = float(len(members))
    return pd.DataFrame({"score": score_sum / k, "position": pos_sum / k}, index=frame.index)


def export_features(assets: List[str], timeout_sec: int = 900) -> None:
    """make_inputs' features of the given assets from the current price files, to FEATURE_DIR (MATLAB, about 5 s an asset)."""
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    cell = "{" + ",".join(f"'{a}'" for a in assets) + "}"
    cmd = (f"addpath('{MATLAB_SRC.as_posix()}'); export_evo_features({cell}, '{FEATURE_DIR.as_posix()}');")
    res = subprocess.run(["matlab", "-batch", cmd], capture_output=True, text=True, timeout=timeout_sec)
    if res.returncode != 0:
        raise RuntimeError(f"MATLAB feature export failed: {(res.stderr or res.stdout)[-400:]}")


def feature_frame(asset: str, settings: Dict[str, Any]) -> pd.DataFrame:
    """Raw inputs per bar from the exported features and the price file (no KNN reading)."""
    from scripts.research.evo import prep_evo_data          # the research builder, so the live inputs are the researched ones
    df, _px = prep_evo_data.feature_frame(asset, settings, with_knn=False, feat_dir=FEATURE_DIR)
    return df


def _direction(p: float) -> str:
    return "LONG" if p > 0 else "SHORT" if p < 0 else "FLAT"


STRATEGY_ID_KEYS = ("feature_names", "w", "bias", "dead_band", "gain", "smoothing", "members", "emax", "lev", "mu", "sd", "good")


def strategy_id(strategy: Dict[str, Any]) -> str:
    """Short fingerprint of the numbers that make the strategy's positions: a retrained file gets a new one (the 'created'
    stamp is only a date, and two strategies of one asset were made on the same day)."""
    import hashlib
    body = json.dumps({k: strategy.get(k) for k in STRATEGY_ID_KEYS if k in strategy}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(body.encode("utf-8")).hexdigest()[:12]


def compute(asset: str, settings: Optional[Dict[str, Any]] = None, today: Optional[str] = None) -> Dict[str, Any]:
    """Today's reading of the asset's strategy from the exported features: the position after the last CLOSED bar."""
    asset = asset.strip().upper()
    strat = load_strategy(asset)
    if strat is None:
        raise FileNotFoundError(f"No evolved strategy for {asset}")
    s = settings if settings is not None else app_settings.load()
    frame = feature_frame(asset, s)
    out = positions(strat, frame)
    today = today or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    closed = out[out.index < today]                 # a bar dated today (UTC) is still forming
    if closed.empty:
        raise RuntimeError(f"{asset}: no closed bar with features")
    p = float(closed["position"].iloc[-1]) + 0.0            # + 0.0: a flat position is 0.0, never -0.0
    prev = (float(closed["position"].iloc[-2]) if len(closed) > 1 else 0.0) + 0.0
    d = _direction(p)
    dirs = np.sign(closed["position"].to_numpy())
    k = len(dirs) - 1
    while k > 0 and dirs[k - 1] == dirs[-1]:
        k -= 1
    tail = closed.tail(HISTORY_BARS)
    return {
        "asset": asset,
        "bar_date": str(closed.index[-1]),
        "computed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "direction": d,
        "position": round(p, 4),                    # x of the capital given to the asset, signed
        "previous_position": round(prev, 4),
        "score": round(float(closed["score"].iloc[-1]), 5),
        "since": str(closed.index[k]),              # first bar of the current side
        "bars_in_side": int(len(dirs) - k),
        "max_leverage": round(float(strat["max_leverage"]), 2),
        "strategy_created": strat.get("created"),
        "strategy_id": strategy_id(strat),
        "stats": strat.get("stats"),
        "history": {"dates": [str(x) for x in tail.index], "position": [round(float(x), 4) for x in tail["position"]]},
    }


def signal_path(asset: str) -> Path:
    return DATA_DIR / f"{asset.strip().upper()}_evo_signal.json"


def refresh(assets: Optional[List[str]] = None, settings: Optional[Dict[str, Any]] = None, export: bool = True) -> Dict[str, Any]:
    """Recompute and save the reading of each asset (default: the enabled ones). Returns {asset: reading or {'error': ...}}."""
    s = settings if settings is not None else app_settings.load()
    assets = [a.strip().upper() for a in (assets if assets is not None else enabled_assets(s))]
    assets = [a for a in assets if load_strategy(a) is not None]
    out: Dict[str, Any] = {}
    if not assets:
        return out
    if export:
        export_features(assets)
    for a in assets:
        try:
            r = with_published(compute(a, s), reading(a))
            signal_path(a).write_text(json.dumps(r, indent=1), encoding="utf-8")
            out[a] = r
        except Exception as e:
            logger.warning(f"Evolved strategy reading failed for {a}: {e}")
            out[a] = {"error": str(e)}
    return out


def reading(asset: str) -> Optional[Dict[str, Any]]:
    """The saved reading of the asset, or None."""
    p = signal_path(asset)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        logger.warning(f"Cannot read {p.name} ({e})")
        return None


PUBLISHED_BARS = 400      # readings the app has published, kept per asset (well past any position's life)


def with_published(new: Dict[str, Any], old: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The new reading plus the log of the readings the app has PUBLISHED (bar date -> position, strategy id), carried over from
    the previous reading file. The journal closes trades on this log first: the 120-bar history is recomputed every day with the
    current strategy file and the current prices, so after a retrain or a data repair it can say things the app never said.
    strategy_since = first bar this strategy file read live (history before it was made by another file)."""
    pub = (old or {}).get("published") or {}
    rows = {str(d)[:10]: (float(p), str(sid or "")) for d, p, sid in
            zip(pub.get("dates") or [], pub.get("position") or [], pub.get("strategy_id") or [])}
    rows[str(new["bar_date"])[:10]] = (float(new["position"]), str(new.get("strategy_id") or ""))
    keep = sorted(rows)[-PUBLISHED_BARS:]
    new["published"] = {"dates": keep, "position": [rows[d][0] for d in keep], "strategy_id": [rows[d][1] for d in keep]}
    same = bool(old) and old.get("strategy_id") and old.get("strategy_id") == new.get("strategy_id")
    new["strategy_since"] = str((old or {}).get("strategy_since") or old.get("bar_date")) if same else str(new["bar_date"])
    return new


def _same_strategy(trade_evo: Dict[str, Any], r: Dict[str, Any]) -> bool:
    """Was the trade opened by the strategy file that made this reading? Trades logged before the fingerprint existed are matched on
    the file's 'created' date; with neither stamp the reading's file is taken as the trade's."""
    a, b = trade_evo.get("strategy_id"), r.get("strategy_id")
    if a and b:
        return a == b
    a, b = trade_evo.get("strategy_created"), r.get("strategy_created")
    return a == b if (a and b) else True


def trusted_positions(r: Optional[Dict[str, Any]], entry_bar: str, trade_evo: Optional[Dict[str, Any]] = None) -> List[Any]:
    """[(bar_date, position)] of the bars after `entry_bar` that may decide an open trade, oldest first. A published reading always
    counts (it is what the app said). A bar the app never published (no run that day) is filled from the recomputed history, but only
    from the strategy file that opened the trade, or from the bars the current file has read live since it replaced it."""
    if not r or r.get("error"):
        return []
    entry_bar = str(entry_bar or "")[:10]
    trade_evo = trade_evo or {}
    from_bar = entry_bar if _same_strategy(trade_evo, r) else max(entry_bar, str(r.get("strategy_since") or r.get("bar_date") or ""))
    pos: Dict[str, float] = {}
    h = r.get("history") or {}
    for d, p in zip(h.get("dates") or [], h.get("position") or []):
        d = str(d)[:10]
        if d > entry_bar and d >= from_bar:
            pos[d] = float(p)
    if r.get("bar_date") and r.get("position") is not None and str(r["bar_date"])[:10] > entry_bar and str(r["bar_date"])[:10] >= from_bar:
        pos[str(r["bar_date"])[:10]] = float(r["position"])
    pub = r.get("published") or {}
    for d, p in zip(pub.get("dates") or [], pub.get("position") or []):
        d = str(d)[:10]
        if d > entry_bar:
            pos[d] = float(p)
    return sorted(pos.items())


def exit_signal(r: Optional[Dict[str, Any]], direction: str, entry_bar: str,
                trade_evo: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """The first closed bar after the trade's entry bar where the strategy no longer holds the trade's side: position 0 ('flat') or
    the other side ('flip'). The whole position goes at that bar's close, as in the research run (evo_returns.m: position(t) is held
    from the close of t to the close of t + 1, so a flat reading earns nothing from that close on). None = still held."""
    d = str(direction or "").upper()
    if d not in ("LONG", "SHORT"):
        return None
    for bar, p in trusted_positions(r, entry_bar, trade_evo):
        if (d == "LONG" and p <= 0) or (d == "SHORT" and p >= 0):
            return {"bar_date": bar, "position": p, "reason": "strategy_flat" if p == 0 else "strategy_flip"}
    return None


# ------------------------------------------------------------------------------------------------ Discord (core/notifier.py)

SIZE_STEP = 0.05          # a change of the position smaller than this (x of the share) is reported as a plain hold


def action(r: Optional[Dict[str, Any]]) -> Dict[str, str]:
    """What the newest closed bar changed, from the reading's previous and current position: the Discord title says this, so a
    held position does not read like a new trade. code: open | flip | close | flat | resize | hold | none."""
    if not r or r.get("problem") or r.get("position") is None:
        return {"code": "none", "text": "No reading: no trade"}
    p, q = float(r.get("position") or 0.0), float(r.get("previous_position") or 0.0)
    side = _direction(p)
    if p == 0 and q == 0:
        return {"code": "flat", "text": "Flat: no position"}
    if p == 0:
        return {"code": "close", "text": f"Went flat: close the {_direction(q)}"}
    if q == 0:
        return {"code": "open", "text": f"Open {side} {abs(p):.2f}x"}
    if (p > 0) != (q > 0):
        return {"code": "flip", "text": f"Changed side: close the {_direction(q)}, open {side} {abs(p):.2f}x"}
    if abs(abs(p) - abs(q)) >= SIZE_STEP:
        return {"code": "resize", "text": f"Hold {side}, size {abs(q):.2f}x -> {abs(p):.2f}x"}
    return {"code": "hold", "text": f"Hold {side} {abs(p):.2f}x"}


def chart_png(asset: str, r: Optional[Dict[str, Any]] = None) -> Optional[bytes]:
    """The strategy's own picture for Discord: the asset's close over the reading's history with the bars it was long / short
    shaded, and the position after each closed bar below. None when there is nothing to draw (never raises)."""
    try:
        r = r if r is not None else reading(asset)
        h = (r or {}).get("history") or {}
        dates, pos = list(h.get("dates") or []), np.asarray(h.get("position") or [], float)
        if len(dates) < 5 or len(dates) != len(pos):
            return None
        px = pd.read_csv(DATA_DIR / f"{asset.strip().upper()}_1d.csv", usecols=["Date", "Close"])
        px["d"] = px["Date"].astype(str).str[:10]
        close = px.drop_duplicates("d", keep="last").set_index("d")["Close"].reindex(dates).astype(float).ffill()
        if close.isna().all():
            return None
        import io
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        LONG, SHORT, INK, GRID = "#15803d", "#b91c1c", "#1f2937", "#e5e7eb"
        x = np.arange(len(dates))
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5.2), dpi=110, sharex=True, gridspec_kw={"height_ratios": [3, 1.3], "hspace": 0.08})
        for ax in (a1, a2):
            ax.grid(True, color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        # the position decided at the close of bar t is held over the next bar: shade from t to t + 1
        for side, col in ((1, LONG), (-1, SHORT)):
            on = np.sign(pos) == side
            k = 0
            while k < len(x):
                if on[k]:
                    j = k
                    while j + 1 < len(x) and on[j + 1]:
                        j += 1
                    a1.axvspan(k, j + 1 if j + 1 < len(x) else j + 0.5, color=col, alpha=0.13, linewidth=0)
                    k = j + 1
                else:
                    k += 1
        a1.plot(x, close.to_numpy(), color=INK, linewidth=1.6)
        a1.set_ylabel("Close", color=INK)
        a1.set_title(f"{asset.upper()} evolved strategy: {action(r)['text']}  (closed bar {r.get('bar_date')})", loc="left", fontsize=11, color=INK)
        a1.text(0.995, 0.03, "green = long, red = short, white = flat", transform=a1.transAxes, ha="right", va="bottom", fontsize=8, color="#6b7280")
        a2.bar(x, pos, width=0.9, color=[LONG if v > 0 else SHORT for v in pos], linewidth=0)
        a2.axhline(0, color=INK, linewidth=0.8)
        a2.set_ylabel("Position (x of share)", color=INK, fontsize=8)
        step = max(1, len(x) // 6)
        a2.set_xticks(x[::step])
        a2.set_xticklabels([dates[i] for i in x[::step]], fontsize=8)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
        plt.close(fig)
        return buf.getvalue()
    except Exception as e:
        logger.warning(f"Evolved strategy chart of {asset} not drawn ({e})")
        return None


# ------------------------------------------------------------------------------------------------ card (core/pipeline.py)

LIQ_SHARE = 0.95          # the research run books a day as liquidated when the move against the position reaches 95% of the share


def sizing(position: float, entry: float, n_assets_on: int, capital: float) -> Dict[str, Any]:
    """What the strategy's position means in the app's terms. The capital is split evenly over the assets the module trades; the
    position is in units of the asset's share.

    Margin = the asset's WHOLE share (user 2026-11-13), as the strategy was tested: evo_returns.m books a day as liquidated only when the
    move against the position takes 95% of the share, i.e. the whole share backs the position. With less margin (the old rule: notional
    / the next whole leverage, e.g. 1.29x -> 2x -> about half the share) an isolated position is liquidated at about a 50% move, before
    the strategy's stop at 0.95 / 1.29 = 74%. leverage = notional / margin = the position itself (what P&L and the journal use);
    exchange_leverage = the whole number to set on the exchange, with the rest of the share added as margin."""
    p = abs(float(position))
    n = max(1, int(n_assets_on))
    share_pct = 100.0 / n
    notional_pct = share_pct * p
    margin_pct = share_pct if p > 0 else 0.0
    lev = notional_pct / margin_pct if margin_pct > 0 else 0.0              # effective leverage on the share = the position
    lev_set = float(max(1, int(np.ceil(p - 1e-9))))
    liq_move = LIQ_SHARE / p if p > 0 else None                     # adverse move (fraction) that takes the whole share
    stop = None
    if liq_move is not None and liq_move < 1 and entry > 0:
        stop = entry * (1 - liq_move) if position > 0 else entry * (1 + liq_move)
    return {"position": float(position), "share_pct": share_pct, "n_assets_on": n, "notional_pct": notional_pct, "leverage": lev,
            "exchange_leverage": lev_set, "margin_pct": margin_pct, "margin_usd": capital * margin_pct / 100.0, "capital": capital,
            "liq_move_pct": None if liq_move is None else 100.0 * liq_move, "stop_price": stop}


def fmt_price(x: Any) -> str:
    """$4,102.70, $1.1186: at least 2 decimals, about 6 significant digits."""
    v = float(x or 0.0)
    if v == 0:
        return "$0.00"
    dec = max(2, 5 - int(np.floor(np.log10(abs(v)))))
    return f"${v:,.{dec}f}"


def _fmt_stats(stats: Optional[Dict[str, Any]]) -> List[str]:
    if not isinstance(stats, dict):
        return []
    out = []
    for k, label in (("train", "train years"), ("validation", "validation years"), ("test", "test years")):
        v = stats.get(k)
        if not isinstance(v, dict) or v.get("growth") is None:
            continue
        out.append(f"  - {label + ':':18s} strategy {v['growth']:+.1f}% a year, hold {v['hold']:+.1f}% | largest fall "
                   f"{v['drawdown']:.0f}% (hold {v['hold_drawdown']:.0f}%) | long {v['long_pct']:.0f}% / short {v['short_pct']:.0f}% / "
                   f"flat {v['flat_pct']:.0f}% of days")
    return out


KNN_LABELS = (("ACTIONABLE ADVICE:", "KNN's own call:   "), ("Advice Reason:", "KNN's reason: "), ("STATUS:", "KNN status:"),
              ("HORIZON:", "KNN horizon:"), ("TRADE SIGNAL CARD", "KNN CARD (ranges; not deciding this trade)"))


def card_text(asset: str, date: str, entry: float, r: Optional[Dict[str, Any]], sz: Optional[Dict[str, Any]], problem: Optional[str],
              knn_card: str) -> str:
    """The card of an asset traded by the evolved strategy: its own section on top, the KNN's card (ranges) below with its
    advice / status labels renamed, so nothing that reads 'ACTIONABLE ADVICE:' or 'STATUS:' picks up the KNN's call."""
    bar = "=" * 72
    L = [bar, f"  TRADE SIGNAL CARD — {date}   [trade module: EVOLVED STRATEGY]", bar]
    if problem or r is None or sz is None:
        why = problem or "no reading"
        L += ["  ACTIONABLE ADVICE:   NO TRADE ⊘", f"  Advice Reason:       Evolved strategy for {asset}: {why}.", "",
              "  STATUS:          NO TRADE — evolved strategy reading unavailable"]
    else:
        d = r["direction"]
        arrow = {"LONG": "LONG ▲", "SHORT": "SHORT ▼"}.get(d, "NO TRADE ⊘ (strategy is flat)")
        prev = float(r.get("previous_position") or 0.0)
        p = float(r["position"])
        if abs(p - prev) < 1e-4:
            change = "unchanged"
        elif p != 0 and np.sign(p) == np.sign(prev):
            change = "larger" if abs(p) > abs(prev) else "smaller"
        else:
            change = "new side"
        L += [f"  ACTIONABLE ADVICE:   {arrow}",
              f"  Advice Reason:       Evolved strategy for {asset} after the close of {r['bar_date']}: position {p:+.2f}x of the asset's "
              f"share (score {r['score']:+.3f}; {d} since {r['since']}, {r['bars_in_side']} bars; the bar before {prev:+.2f}x, {change}).",
              "", f"  Entry Price:     {fmt_price(entry)}  (current close)"]
        if d in ("LONG", "SHORT"):
            if sz.get("stop_price"):
                stop_line = (f"  Stop-Loss:       {fmt_price(sz['stop_price'])}  ({'-' if d == 'LONG' else '+'}{sz['liq_move_pct']:.1f}%: a move this "
                             f"far takes the asset's whole share)")
            else:
                stop_line = "  Stop-Loss:       none (the position is smaller than the asset's share)"
            L += ["  Take-Profit:     none (the strategy has no target)",
                  "  Exit:            when the strategy goes flat or changes side, read after every daily close",
                  stop_line, "",
                  f"  POSITION SIZE (% of your capital; {sz['n_assets_on']} asset(s) on the strategy module, {sz['share_pct']:.1f}% of capital each):",
                  f"  - Strategy position: {abs(p):.2f}x of the asset's share (top position of this strategy {r['max_leverage']:g}x)",
                  f"  - Notional:          {sz['notional_pct']:.1f}% of capital",
                  f"  - Margin:            {sz['margin_pct']:.1f}% of capital = the asset's whole share, as the strategy was tested",
                  f"  - On the exchange:   set {sz.get('exchange_leverage', sz['leverage']):g}x and put the whole share behind it (isolated: add "
                  f"margin up to {sz['margin_pct']:.1f}%; effective {sz['leverage']:.2f}x), so the stop comes before liquidation"]
        st = _fmt_stats(r.get("stats"))
        if st:
            L += ["", "  STRATEGY RECORD (yearly growth with costs and funding; test years never used in the fit):"] + st
        status = ("ACTIVE — strategy position " + d) if d in ("LONG", "SHORT") else "NO TRADE — the strategy is flat"
        L += ["", f"  STATUS:          {status}",
              "  HORIZON:         none: held until the strategy reads flat or the other side after a daily close; then the WHOLE",
              "                   position is closed at that close (the journal books it there), as the strategy was tested"]
    L += [bar, ""]
    knn = knn_card or ""
    for old, new in KNN_LABELS:
        knn = knn.replace(old, new)
    return "\n".join(L) + knn
