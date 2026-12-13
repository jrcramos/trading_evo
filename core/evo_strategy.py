"""
One strategy per asset, evolved or a network (trading_evo: the only trading model of this app; the KNN was stripped on 2026-12-03).

Each asset trades the strategy its last training picked: an EVOLVED strategy (scripts/research/evo: REvo over the make_inputs signals,
the 16 Fibonacci readings and, per asset, the extra groups) or, since 2026-12-11, a NETWORK trained by Adam on the same rule
(scripts/research/nn/retrain_nn.py). Both are fitted on train years against the asset's own buy-and-hold with drawdown in the score,
picked on train + validation (+ test, by the chooser) and never fitted on test years; the Retrain trains both and keeps the best. A
strategy is a file models/evo/<ASSET>.json:

    score(t)    = EMA_smoothing( z(t) . w / sqrt(F) + bias ),   z = (input - train mean) / train sd, clipped to +/-5, missing = 0
    position(t) = sign(score) * min(emax, gain * max(0, |score| - dead_band)) * lev

(a strategy with "members" trades the average of its members' positions). position is in units of the capital given to the asset
(2 = a long worth twice it), decided at the close of bar t and held to the close of bar t+1.

Network strategies (2026-12-11, user: "When an asset is trained then it should train network and evolved and pick the best"): the
Retrain also trains networks with Adam (scripts/research/nn/retrain_nn.py) on the same rule, and the chooser takes the best of both. A
network file has "kind": "network" and members with "net" in place of "w" / "bias":

    raw(t) = W2 . GELU(z(t) W1 + b1) + b          (one hidden layer; dead-band, gain and smoothing as above)

or ordinary "w" / "bias" members when the winning network was linear (then it IS an evolved strategy). member_raw() is the one place
that turns a member and the standardised inputs into its raw score.

Daily use: refresh(assets) recomputes the inputs from the price files (MATLAB make_inputs through
scripts/research/evo/export_evo_features.m, about 5 s an asset, then core/evo_inputs.py) and writes
matlab_engine/data/<ASSET>_evo_signal.json; reading(asset) returns it. Every asset with a strategy file is on it; Settings 'Trading'
ticks decide which ones are journaled and posted.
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

logger = logging.getLogger("Evo-Strategy")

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
        logger.warning(f"Cannot read the strategy of {asset} ({e})")
        return None


def available_assets() -> List[str]:
    """Assets that have a strategy file (evolved or network)."""
    if not STRATEGY_DIR.exists():
        return []
    have = {p.stem.upper() for p in STRATEGY_DIR.glob("*.json")}
    return [a for a in app_settings.asset_ids() if a in have]


def enabled_assets(settings: Optional[Dict[str, Any]] = None) -> List[str]:
    """Assets with a strategy file (every one is on its strategy; settings kept for the callers' signature)."""
    return available_assets()


def is_enabled(asset: str, settings: Optional[Dict[str, Any]] = None) -> bool:
    return asset.strip().upper() in enabled_assets(settings)


def _gelu(x: np.ndarray) -> np.ndarray:
    """GELU, the exact (erf) form torch uses by default."""
    from scipy.special import erf
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


def _gelu_slope(x: np.ndarray) -> np.ndarray:
    from scipy.special import erf
    return 0.5 * (1.0 + erf(x / np.sqrt(2.0))) + x * np.exp(-0.5 * x * x) / np.sqrt(2.0 * np.pi)


def is_network(strategy: Dict[str, Any]) -> bool:
    """Does the strategy have network members (a hidden layer)? A linear network has ordinary w / bias members: see kind_of."""
    return any("net" in m for m in (strategy.get("members") or [strategy]))


def kind_of(strategy: Optional[Dict[str, Any]]) -> str:
    """How the strategy was trained: 'network' (Adam, scripts/research/nn/retrain_nn.py; also a linear one) or 'evolved' (REvo).
    Files written before the networks have no 'kind': they are evolved."""
    st = strategy or {}
    return "network" if st.get("kind") == "network" or is_network(st) else "evolved"


def strategy_label(r: Optional[Dict[str, Any]] = None) -> str:
    """'network strategy' or 'evolved strategy' for a reading, a trade's strategy snapshot or a strategy file; 'strategy' when it
    cannot tell (no reading). Readings and snapshots made before 2026-12-11 carry no kind: every strategy was evolved then."""
    if not isinstance(r, dict) or not r:
        return "strategy"
    k = r.get("strategy_kind") or (kind_of(r) if ("members" in r or "w" in r or "kind" in r) else "evolved")
    return f"{k} strategy"


def member_raw(m: Dict[str, Any], Z: np.ndarray) -> np.ndarray:
    """A member's unsmoothed score on every row of the standardised inputs Z (T x F, the strategy's feature_names in order)."""
    if "net" in m:
        n = m["net"]
        h = _gelu(Z @ np.asarray(n["W1"], float) + np.asarray(n["b1"], float))
        return h @ np.asarray(n["W2"], float) + float(n["b"])
    return Z @ np.asarray(m["w"], float) / np.sqrt(Z.shape[1]) + float(m["bias"])


def member_baseline(m: Dict[str, Any]) -> float:
    """The raw score of a day with every input at its train-year mean (z = 0): the member's lean."""
    if "net" in m:
        n = m["net"]
        return float(_gelu(np.asarray(n["b1"], float)) @ np.asarray(n["W2"], float) + float(n["b"]))
    return float(m["bias"])


def _net_parts(m: Dict[str, Any], Z: np.ndarray, steps: int = 64) -> np.ndarray:
    """Each input's share of a network member's raw score on every row of Z, minus the baseline (integrated gradients from z = 0,
    midpoint rule): the rows' parts add up to raw(z) - raw(0) up to the quadrature error."""
    n = m["net"]
    W1, b1, W2 = (np.asarray(n[k], float) for k in ("W1", "b1", "W2"))
    A = Z @ W1                                                          # (T, H)
    S = np.zeros_like(A)
    for k in range(steps):
        S += _gelu_slope((k + 0.5) / steps * A + b1)
    return Z * (((S / steps) * W2) @ W1.T)                             # z_i x average slope along the path


def standardise(strategy: Dict[str, Any], frame: pd.DataFrame) -> np.ndarray:
    """The strategy's inputs from `frame` as z: (input - train mean) / train sd, clipped to +/-5, missing = 0."""
    names = list(strategy["feature_names"])
    missing = [n for n in names if n not in frame.columns]
    if missing:
        raise ValueError(f"{strategy['asset']}: {len(missing)} strategy inputs are not in today's features (first: {missing[0]})")
    F = frame[names].to_numpy(float)
    mu, sd = np.asarray(strategy["mu"], float), np.asarray(strategy["sd"], float)
    good = np.asarray(strategy["good"], bool)
    Z = np.zeros_like(F)
    Z[:, good] = np.clip((F[:, good] - mu[good]) / sd[good], -5, 5)
    return np.nan_to_num(Z, nan=0.0)


def positions(strategy: Dict[str, Any], frame: pd.DataFrame) -> pd.DataFrame:
    """Score and position of the strategy on every row of `frame` (one row per bar, columns = raw inputs by name). A strategy with
    "members" (scripts/research/evo/evo_choose.m) trades the AVERAGE of its members' positions; its score is their average score.
    A network member's raw score comes from its network (member_raw); the rest of the rule is the same."""
    Z = standardise(strategy, frame)
    members = strategy.get("members") or [strategy]
    score_sum = np.zeros(len(frame))
    pos_sum = np.zeros(len(frame))
    for m in members:
        raw = member_raw(m, Z)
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


def drivers(strategy: Dict[str, Any], frame: pd.DataFrame, row: int = -1, top: int = 15) -> Dict[str, Any]:
    """Why the strategy reads what it reads on one bar (default the last row of `frame`): its score split EXACTLY into one part per
    input plus the lean (bias). The smoothing is linear, so the smoothed score is the sum of each input's own smoothed part; with
    members, each part is the members' average (as the score is). Positive parts push towards LONG, negative towards SHORT.
    Returns the parts that matter most, the total per input family and the check that the parts add up to the score.
    A network member is not a sum of one part per input: its parts are integrated gradients from a day with every input at its
    train-year mean (whose score is the lean), smoothed the same way; they add up to the score up to a small 'residual'."""
    from scipy.signal import lfilter
    names = list(strategy["feature_names"])
    Z = standardise(strategy, frame)
    n = row if row >= 0 else len(frame) + row
    members = strategy.get("members") or [strategy]
    part = np.zeros(len(names))
    lean = 0.0
    score = 0.0
    for m in members:
        al = float(m["smoothing"])
        b = np.full(n + 1, member_baseline(m))
        if "net" in m:
            # only the bars whose weight in today's smoothed score is not negligible (al^L < 1e-12)
            L = n + 1 if al <= 0 else min(n + 1, int(np.ceil(np.log(1e-12) / np.log(al))) + 1)
            C = _net_parts(m, Z[n + 1 - L: n + 1])
            if al > 0:
                C = lfilter([1 - al], [1, -al], C, axis=0)
        else:
            C = Z[: n + 1] * (np.asarray(m["w"], float) / np.sqrt(len(names)))
            if al > 0:
                C = lfilter([1 - al], [1, -al], C, axis=0)
        if al > 0:
            b = lfilter([1 - al], [1, -al], b)
        raw = member_raw(m, Z[: n + 1])
        score += float(lfilter([1 - al], [1, -al], raw)[-1] if al > 0 else raw[-1])
        part += C[-1]
        lean += float(b[-1])
    k = float(len(members))
    part, lean, score = part / k, lean / k, score / k
    z_now = Z[n]
    order = np.argsort(-np.abs(part))
    from core import evo_explain
    rows = [{"input": names[i], "part": round(float(part[i]), 5), "z": round(float(z_now[i]), 2),
             "family": evo_explain.family_of(names[i])} for i in order[:top]]
    fam: Dict[str, float] = {}
    for i, nm in enumerate(names):
        f = evo_explain.family_of(nm)
        fam[f] = fam.get(f, 0.0) + float(part[i])
    return {"bar_date": str(frame.index[n]), "score": round(score, 5), "lean": round(lean, 5),
            "residual": round(float(score - part.sum() - lean), 6), "network": is_network(strategy),
            "top": rows, "families": {f: round(v, 5) for f, v in sorted(fam.items(), key=lambda kv: -abs(kv[1]))},
            "members": [{"score": round(sc, 4), "position": round(ps, 4)} for sc, ps in _member_positions(strategy, Z[: n + 1])]}


def _member_positions(strategy: Dict[str, Any], Z: np.ndarray) -> List[Any]:
    """Each member's (score, position) on the last row of Z (the strategy trades the average position)."""
    out = []
    for m in strategy.get("members") or [strategy]:
        raw = member_raw(m, Z)
        al = float(m["smoothing"])
        if al > 0:
            from scipy.signal import lfilter
            raw = lfilter([1 - al], [1, -al], raw)
        sc = float(raw[-1])
        size = min(float(strategy["emax"]), float(m["gain"]) * max(0.0, abs(sc) - float(m["dead_band"])))
        out.append((sc, float(np.sign(sc) * size * float(strategy["lev"]))))
    return out


def export_features(assets: List[str], timeout_sec: int = 900) -> None:
    """make_inputs' features of the given assets from the current price files, to FEATURE_DIR (MATLAB, about 5 s an asset)."""
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    cell = "{" + ",".join(f"'{a}'" for a in assets) + "}"
    cmd = (f"addpath('{MATLAB_SRC.as_posix()}'); export_evo_features({cell}, '{FEATURE_DIR.as_posix()}');")
    res = subprocess.run(["matlab", "-batch", cmd], capture_output=True, text=True, timeout=timeout_sec)
    if res.returncode != 0:
        raise RuntimeError(f"MATLAB feature export failed: {(res.stderr or res.stdout)[-400:]}")


def feature_frame(asset: str, settings: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    """Raw inputs per bar from the exported features and the price file (core/evo_inputs.py)."""
    from core import evo_inputs
    df, _px = evo_inputs.feature_frame(asset, feat_dir=FEATURE_DIR)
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


def reading_is_current(asset: str, r: Optional[Dict[str, Any]], strategy: Optional[Dict[str, Any]] = None) -> bool:
    """Was the saved reading made by the asset's strategy file as it is now? A Retrain replaces the file, not the reading: until the
    asset is run, the reading is the OLD strategy's position, history and drivers, so the card, the Strategies tab and the chart must
    not show it as the new one's. Readings without a fingerprint, and assets without a file, are not judged. (The journal keeps using
    every saved reading: its published log is what the app said, whichever file said it.)"""
    if not r or not r.get("strategy_id"):
        return True
    s = strategy if strategy is not None else load_strategy(asset)
    return s is None or r["strategy_id"] == strategy_id(s)


def compute(asset: str, settings: Optional[Dict[str, Any]] = None, today: Optional[str] = None) -> Dict[str, Any]:
    """Today's reading of the asset's strategy from the exported features: the position after the last CLOSED bar."""
    asset = asset.strip().upper()
    strat = load_strategy(asset)
    if strat is None:
        raise FileNotFoundError(f"No strategy for {asset} (models/evo/{asset}.json)")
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
        # how it was trained (the card, the post and the journal name it): 'evolved' or 'network', and the chooser's candidate
        "strategy_kind": kind_of(strat),
        "strategy_candidate": strat.get("candidate"),
        "stats": strat.get("stats"),
        "history": {"dates": [str(x) for x in tail.index], "position": [round(float(x), 4) for x in tail["position"]]},
        "drivers": _safe_drivers(strat, frame.loc[closed.index], asset),
    }


def _safe_drivers(strat: Dict[str, Any], frame: pd.DataFrame, asset: str) -> Optional[Dict[str, Any]]:
    try:
        return drivers(strat, frame)
    except Exception as e:                       # the explanation must never cost the reading
        logger.warning(f"{asset}: strategy drivers not computed ({e})")
        return None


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
            logger.warning(f"Strategy reading failed for {a}: {e}")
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


def size_changes(direction: str, held: float, positions: List[Any]) -> List[Any]:
    """[(bar_date, from_x, to_x)] the open trade goes through (user 2026-11-24: a reduce closed part of the trade and nothing recorded
    it). `held` = the size held now (x of the share, unsigned); `positions` = [(bar, signed position)] oldest first. A bar on the
    trade's side whose size differs from the HELD size by SIZE_STEP or more is a resize (the card says ADD / REDUCE); a smaller change
    is a hold, the held size stays. Stops at the first bar off the side (the exit, booked by exit_signal)."""
    s = 1 if str(direction or "").upper() == "LONG" else -1
    held = abs(float(held))
    out = []
    for bar, p in positions:
        if float(p) * s <= 0:
            break
        x = abs(float(p))
        if abs(x - held) >= SIZE_STEP - 1e-9:
            out.append((str(bar)[:10], held, x))
            held = x
    return out


def held_size(trade: Dict[str, Any], r: Optional[Dict[str, Any]], before_bar: Optional[str] = None) -> Optional[float]:
    """The size (x of the share, unsigned) an open strategy trade holds after the bars before `before_bar`: the size it opened at, the
    resizes the journal booked (evo_size_events) and the ones not booked yet. None for a trade with no strategy size of its own."""
    snap = trade.get("evo_strategy") if isinstance(trade.get("evo_strategy"), dict) else {}
    if snap.get("adopted") or snap.get("position") is None:
        return None
    held = abs(float(snap["position"]))
    last = str(snap.get("bar_date") or trade.get("feature_date") or trade.get("date") or "")[:10]
    for e in trade.get("evo_size_events") or []:
        if isinstance(e, dict) and e.get("to_x") is not None and (before_bar is None or str(e.get("bar_date"))[:10] < before_bar):
            held, last = float(e["to_x"]), max(last, str(e.get("bar_date"))[:10])
    pos = [(b, p) for b, p in trusted_positions(r, last, snap) if before_bar is None or b < before_bar]
    for _b, _a, x in size_changes(str(trade.get("direction") or ""), held, pos):
        held = x
    return held


def last_published(r: Optional[Dict[str, Any]]) -> tuple:
    """(bar, position) of the last reading PUBLISHED before the reading's own bar, and the first closed bar after it that no run
    published: None when that card was the bar before (2026-12-13: no run from Dec 8 to Dec 12, so nothing told the user what the
    strategy did on those bars). (None, None, None) without a published bar before."""
    r = r or {}
    bar = str(r.get("bar_date") or "")[:10]
    pub = r.get("published") or {}
    before = sorted((str(d)[:10], p) for d, p in zip(pub.get("dates") or [], pub.get("position") or [])
                    if str(d)[:10] < bar and p is not None)
    if not before:
        return None, None, None
    last, pos = before[-1]
    skipped = sorted(str(d)[:10] for d in ((r.get("history") or {}).get("dates") or []) if last < str(d)[:10] < bar)
    return last, float(pos), (skipped[0] if skipped else None)


def prev_label(r: Optional[Dict[str, Any]]) -> str:
    """What the order's 'from' is: the bar before, or after bars no run published, the last card (what the user was told to hold)."""
    b = (r or {}).get("previous_bar")
    return f"your last card ({b})" if b else "the bar before"


# ------------------------------------------------------------------------------------------------ Discord (core/notifier.py)

SIZE_STEP = 0.05          # a change of the position smaller than this (x of the share) is reported as a plain hold


def action(r: Optional[Dict[str, Any]]) -> Dict[str, str]:
    """What the newest closed bar changed, from the reading's previous and current position: the Discord title says this, so a
    held position does not read like a new trade. code: open | flip | close | flat | resize | hold | none."""
    if not r or r.get("problem") or r.get("position") is None:
        return {"code": "none", "text": "No reading: no trade"}
    p, q = float(r.get("position") or 0.0), float(r.get("previous_position") or 0.0)
    side = _direction(p)
    # Sizes in % of capital when the reading carries its sizing (the card's signal does): "1.18x" read like a leverage to set.
    sz = r.get("sizing") if isinstance(r.get("sizing"), dict) else {}
    share = float(sz.get("share_pct") or 0.0)
    cap = float(sz.get("capital") or CAPITAL)
    lev = f" at {float(sz.get('exchange_leverage') or 1):g}x" if share else ""
    # % of capital with the dollars on the capital ($1,000: 17.73% = $177.30; user 2026-11-17)
    size = (lambda x: f"{share * abs(x):.2f}% ({usd(share * abs(x), cap)}) of capital") if share else (lambda x: f"{abs(x):.2f}x of the share")
    if p == 0 and q == 0:
        return {"code": "flat", "text": "Flat: no position"}
    if p == 0:
        return {"code": "close", "text": f"Went flat: close the {_direction(q)}"}
    if q == 0:
        return {"code": "open", "text": f"Open {side} {size(p)}{lev}"}
    if (p > 0) != (q > 0):
        return {"code": "flip", "text": f"Changed side: close the {_direction(q)}, open {side} {size(p)}{lev}"}
    if abs(abs(p) - abs(q)) >= SIZE_STEP:
        old = f"{share * abs(q):.2f}% ({usd(share * abs(q), cap)})" if share else f"{abs(q):.2f}x"
        return {"code": "resize", "text": f"Hold {side}, size {scale_txt(abs(p) / abs(q))}: {old} -> {size(p)}{lev}"}
    return {"code": "hold", "text": f"Hold {side} {size(p)}{lev}"}


CAPITAL = 100.0           # the capital the dollar figures are on when a sizing carries none (one asset's own $100, Settings capital_per_asset)


def usd(pct: Any, capital: Any = CAPITAL) -> str:
    """A % of capital in dollars on the capital: 17.73 -> '$177.30' on $1,000 (cards give both, user 2026-11-17). The % is rounded
    to the 2 decimals the card shows first, so the dollars are exactly that % of the capital (17.7317% -> $177.30, not $177.32)."""
    v = float(capital or CAPITAL) * round(float(pct or 0.0), 2) / 100.0
    return f"{'-' if v < -0.005 else ''}${abs(v):,.2f}"


def scale_txt(ratio: float) -> str:
    """How much the open position changes, in % of itself: 1.80 -> '+80%', 0.675 -> '-33%' (one decimal under 10%)."""
    x = 100.0 * (float(ratio) - 1.0)
    return f"{x:+.0f}%" if abs(x) >= 9.95 else f"{x:+.1f}%"


def chart_png(asset: str, r: Optional[Dict[str, Any]] = None) -> Optional[bytes]:
    """The strategy's own picture for Discord: the asset's close over the reading's history with the bars it was long / short
    shaded, and the position after each closed bar below. None when there is nothing to draw (never raises)."""
    try:
        if r is None:
            r = reading(asset)
            if not reading_is_current(asset, r):            # the old strategy's history: nothing of the new one to draw yet
                return None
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
        from matplotlib.figure import Figure                  # no pyplot: no global state, safe when two runs draw at once
        from matplotlib.collections import LineCollection
        from matplotlib.patches import Patch
        # Strong colours (user 2026-11-24: the faint shading was invisible on a gaming screen and white = flat was the background)
        LONG, SHORT, FLAT, INK, GRID = "#16a34a", "#dc2626", "#6b7280", "#111827", "#e5e7eb"
        x = np.arange(len(dates))
        side = np.sign(pos).astype(int)
        col_of = {1: LONG, -1: SHORT, 0: FLAT}
        fig = Figure(figsize=(9, 5.8), dpi=110)
        a1, a0, a2 = fig.subplots(3, 1, sharex=True, gridspec_kw={"height_ratios": [3, 0.42, 1.3], "hspace": 0.06})
        for ax in (a1, a2):
            ax.grid(True, color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        # runs of one side: the position decided at the close of bar t is held from t to t + 1
        runs, k = [], 0
        while k < len(x):
            j = k
            while j + 1 < len(x) and side[j + 1] == side[k]:
                j += 1
            runs.append((k, j, int(side[k])))
            k = j + 1
        # price line coloured by the side held over each bar (segment t -> t + 1 takes the position read at t)
        c = close.to_numpy()
        segs = np.stack([np.column_stack([x[:-1], c[:-1]]), np.column_stack([x[1:], c[1:]])], axis=1)
        a1.add_collection(LineCollection(segs, colors=[col_of[int(s)] for s in side[:-1]], linewidths=2.4, capstyle="round"))
        a1.set_xlim(-0.5, len(x) - 0.5)
        lo, hi = np.nanmin(c), np.nanmax(c)
        pad = 0.06 * (hi - lo if hi > lo else abs(hi) or 1.0)
        a1.set_ylim(lo - pad, hi + pad)
        a1.set_ylabel("Close", color=INK)
        # a dashed line and the date at every change of side, so where each position starts and ends is plain
        for k0, _j, s in runs[1:]:
            a1.axvline(k0, color=col_of[s], linewidth=1.1, linestyle=(0, (4, 3)), alpha=0.9)
            a1.text(k0, hi + pad * 0.9, dates[k0][5:], color=col_of[s], fontsize=7, ha="center", va="top", rotation=90,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5}, parse_math=False)
        # parse_math=False: "($188.65) -> 73.36% ($73.36)" is not a formula (matplotlib read it as one and the chart was not sent)
        a1.set_title(f"{asset.upper()} {strategy_label(r)} (closed bar {r.get('bar_date')})\n{action(r)['text']}", loc="left",
                     fontsize=10.5, color=INK, parse_math=False)
        # the position ribbon: one thick bar per run, labelled when wide enough
        for k0, j, s in runs:
            right = j + 1 if j + 1 < len(x) else j + 0.5
            a0.barh(0, right - k0, left=k0 - 0.5 if k0 == 0 else k0, height=1.0, color=col_of[s], edgecolor="white", linewidth=1.2)
            if right - k0 >= 6:
                a0.text((k0 + right) / 2, 0, {1: "LONG", -1: "SHORT", 0: "FLAT"}[s], color="white", fontsize=8, fontweight="bold",
                        ha="center", va="center", parse_math=False)
        a0.set_ylim(-0.5, 0.5)
        a0.set_yticks([])
        for sp in a0.spines.values():
            sp.set_visible(False)
        share = float(((r or {}).get("sizing") or {}).get("share_pct") or 0.0)
        a2.bar(x, pos * share if share else pos, width=0.9, color=[col_of[int(s)] for s in side], linewidth=0)
        a2.axhline(0, color=INK, linewidth=0.8)
        a2.set_ylabel("Order, % of capital" if share else "Position (x of share)", color=INK, fontsize=8)
        step = max(1, len(x) // 6)
        a2.set_xticks(x[::step])
        a2.set_xticklabels([dates[i] for i in x[::step]], fontsize=8)
        a2.legend(handles=[Patch(color=LONG, label="long"), Patch(color=SHORT, label="short"), Patch(color=FLAT, label="flat (no position)")],
                  loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=8, ncol=3, frameon=False)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
        return buf.getvalue()
    except Exception as e:
        logger.warning(f"Strategy chart of {asset} not drawn ({e})")
        return None


# ------------------------------------------------------------------------------------------------ card (core/pipeline.py)

LIQ_SHARE = 0.95          # the research run books a day as liquidated when the move against the position reaches 95% of the share


def sizing(position: float, entry: float, n_assets_on: int, capital: float,
           previous_position: Optional[float] = None, min_leverage: int = 2) -> Dict[str, Any]:
    """What the strategy's position means in the app's terms. The capital is split evenly over the assets the module trades; the
    position is in units of the asset's share.

    Margin = the asset's WHOLE share (user 2026-11-13), as the strategy was tested: evo_returns.m books a day as liquidated only when the
    move against the position takes 95% of the share, i.e. the whole share backs the position. With less margin (the old rule: notional
    / the next whole leverage, e.g. 1.29x -> 2x -> about half the share) an isolated position is liquidated at about a 50% move, before
    the strategy's stop at 0.95 / 1.29 = 74%. leverage = notional / margin = the position itself (what P&L and the journal use);
    exchange_leverage = the whole number to set on the exchange, with the rest of the share added as margin.

    The order as the user places it (2026-11-16, the card was found confusing): order_pct = the order size (notional) as % of capital;
    set exchange_leverage (isolated); the order then takes order_margin_pct; add add_margin_pct so total_margin_pct backs it. Above 1x
    the total is the whole share (the stop then comes before liquidation); at 1x or less the order itself is the margin (a long cannot
    lose more than it, and a short is liquidated only near a doubling of the price), so nothing is added. prev_order_pct = the order of
    the bar before on the same side (0 when it was flat or the other side), with its leverage and total margin (prev_exchange_leverage,
    prev_total_margin_pct) and scale_pct = how much the open order changes in % of itself (+80 = make it 1.8 times as large; user
    2026-11-17: "ADD 7.88% of capital" did not say how far to scale the open order).

    min_leverage (2026-11-21, Settings min_exchange_leverage): the exchange accepts no leverage under 2x (Hyperliquid), so a position
    of 1x or less is set at min_leverage and the rest of its value is ADDED as isolated margin: total margin = the order's whole value,
    exactly as the tested 1x (a long then cannot be liquidated). The app passes n_assets_on = 1 and capital = the asset's own $100
    (Settings capital_per_asset) since 2026-11-21, so share_pct = 100 and every % is % of that asset's $100."""
    p = abs(float(position))
    n = max(1, int(n_assets_on))
    share_pct = 100.0 / n
    notional_pct = share_pct * p
    margin_pct = share_pct if p > 0 else 0.0
    lev = notional_pct / margin_pct if margin_pct > 0 else 0.0              # effective leverage on the share = the position
    lo = max(1, int(min_leverage or 1))
    lev_set = float(max(lo, int(np.ceil(p - 1e-9))))
    liq_move = LIQ_SHARE / p if p > 0 else None                     # adverse move (fraction) that takes the whole share
    stop = None
    if liq_move is not None and liq_move < 1 and entry > 0:
        stop = entry * (1 - liq_move) if position > 0 else entry * (1 + liq_move)
    order_margin = notional_pct / lev_set if p > 0 else 0.0
    # backing as tested: the whole share above 1x, the order's whole value at or under 1x
    target_margin = share_pct * min(p, 1.0)
    add_margin = max(0.0, target_margin - order_margin) if p > 0 else 0.0
    q = float(previous_position or 0.0)
    same = q != 0 and p > 0 and np.sign(q) == np.sign(position)
    prev_order = share_pct * abs(q) if same else 0.0
    prev_lev = float(max(lo, int(np.ceil(abs(q) - 1e-9)))) if same else None
    prev_total = share_pct * min(abs(q), 1.0) if same else 0.0
    return {"position": float(position), "share_pct": share_pct, "n_assets_on": n, "notional_pct": notional_pct, "leverage": lev,
            "exchange_leverage": lev_set, "margin_pct": margin_pct, "margin_usd": capital * margin_pct / 100.0, "capital": capital,
            "liq_move_pct": None if liq_move is None else 100.0 * liq_move, "stop_price": stop,
            "order_pct": notional_pct, "order_margin_pct": order_margin, "add_margin_pct": add_margin,
            "total_margin_pct": order_margin + add_margin, "prev_order_pct": prev_order,
            "prev_exchange_leverage": prev_lev, "prev_total_margin_pct": prev_total,
            "scale_pct": 100.0 * (p / abs(q) - 1.0) if same else None}


def order_change(r: Optional[Dict[str, Any]], sz: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """What to do on the exchange after this closed bar: code (open | flip | resize | hold | close | flat | none), a short `text` for
    the card / Discord, the signed change of the order in % of capital (`delta_pct`, + = add to the position) and, for an open
    position that changes size, `scale_pct` = that change in % of the open order itself (+80 = ADD 80% to it, -33 = close 33% of it).
    Every % of capital carries its dollars on the capital (Settings, $1,000)."""
    act = action(r)
    if not sz or act["code"] in ("none", "flat", "close"):
        return {"code": act["code"], "text": act["text"], "delta_pct": 0.0, "scale_pct": None}
    side = _direction(float(r.get("position") or 0.0))
    old = _direction(float(r.get("previous_position") or 0.0))
    cap = float(sz.get("capital") or CAPITAL)
    # the sizes as the card shows them (2 decimals), so before / after / difference add up on the card
    now, prev = round(float(sz.get("order_pct") or 0.0), 2), round(float(sz.get("prev_order_pct") or 0.0), 2)
    lev = float(sz.get("exchange_leverage") or 1.0)
    order = f"{now:.2f}% ({usd(now, cap)}) of capital at {lev:g}x"
    if act["code"] == "open":
        return {"code": "open", "text": f"new position: OPEN a {side} of {order}", "delta_pct": now, "scale_pct": None}
    if act["code"] == "flip":
        return {"code": "flip", "text": f"the strategy changed side: CLOSE your whole {old}, then OPEN a {side} of {order}",
                "delta_pct": now, "scale_pct": None}
    d = now - prev
    if prev <= 0:          # a sizing made without the bar before: only the target is known
        return {"code": act["code"], "text": f"set your {side} to {order}", "delta_pct": d, "scale_pct": None}
    ratio = now / prev
    scale = 100.0 * (ratio - 1.0)
    span = f"from {prev:.2f}% ({usd(prev, cap)}) to {now:.2f}% ({usd(now, cap)}) of capital"
    if act["code"] == "resize":
        if d > 0:
            what = f"ADD {scale_txt(ratio)[1:]} to your open {side} (x{ratio:.2f}): {span} = {usd(d, cap)} ({d:.2f}%) more"
        else:
            what = f"REDUCE your open {side} by {scale_txt(ratio)[1:]} (close {scale_txt(ratio)[1:]} of it): {span} = {usd(-d, cap)} ({-d:.2f}%) less"
        return {"code": "resize", "text": what, "delta_pct": d, "scale_pct": scale}
    return {"code": "hold", "text": f"nothing: keep your {side} at {now:.2f}% ({usd(now, cap)}) of capital ({prev_label(r)}: {prev:.2f}%, "
            f"{scale_txt(ratio)}, too small a change to trade)", "delta_pct": d, "scale_pct": scale}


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


def card_text(asset: str, date: str, entry: float, r: Optional[Dict[str, Any]], sz: Optional[Dict[str, Any]], problem: Optional[str],
              fair: bool = True) -> str:
    """The asset's trade card (text): the strategy's call, the order on the exchange, its record, the status. fair=False adds the
    warning that the strategy did not pass the fair bar (exported as the best found)."""
    bar = "=" * 72
    label = strategy_label(r)                                   # 'evolved strategy' / 'network strategy' (how it was trained)
    L = [bar, f"  TRADE SIGNAL CARD — {date}   [trade module: {label.upper()}]", bar]
    if problem or r is None or sz is None:
        why = problem or "no reading"
        L += ["  ACTIONABLE ADVICE:   NO TRADE ⊘", f"  Advice Reason:       {label.capitalize()} for {asset}: {why}.", "",
              f"  STATUS:          NO TRADE — {label} reading unavailable"]
    else:
        d = r["direction"]
        arrow = {"LONG": "LONG ▲", "SHORT": "SHORT ▼"}.get(d, "NO TRADE ⊘ (strategy is flat)")
        prev = float(r.get("previous_position") or 0.0)
        if r.get("previous_bar") and r.get("recomputed_previous_position") is not None:
            prev = float(r["recomputed_previous_position"])     # the strategy's own bar before; the order starts from the last card
        p = float(r["position"])
        if abs(p - prev) < 1e-4:
            change = "unchanged"
        elif p != 0 and np.sign(p) == np.sign(prev):
            change = "larger" if abs(p) > abs(prev) else "smaller"
        else:
            change = "new side"
        share = float(sz["share_pct"])
        of_what = "the asset's capital" if share >= 99.995 else f"the asset's {share:.2f}% share"
        size_now = (f"{d} {share * abs(p):.2f}% ({usd(share * abs(p), sz.get('capital'))}) of capital" if d in ("LONG", "SHORT")
                    else "flat")
        L += [f"  ACTIONABLE ADVICE:   {arrow}",
              f"  Advice Reason:       {label.capitalize()} for {asset} after the close of {r['bar_date']}: {size_now} (position {p:+.2f}x of "
              f"{of_what}; score {r['score']:+.3f}; {d} since {r['since']}, {r['bars_in_side']} bars; the bar "
              f"before {prev:+.2f}x, {change}"
              + (f"; no run since the card of {r['previous_bar']}: today's order starts from what it said" if r.get("previous_bar") else "")
              + ").",
              "", f"  Entry Price:     {fmt_price(entry)}  (current close)"]
        if d in ("LONG", "SHORT"):
            if sz.get("stop_price"):
                stop_line = (f"  Stop-Loss:       {fmt_price(sz['stop_price'])}  ({'-' if d == 'LONG' else '+'}{sz['liq_move_pct']:.1f}%: a move this "
                             f"far takes the asset's whole share)")
            else:
                stop_line = "  Stop-Loss:       none (the position is smaller than the asset's share)"
            lev = float(sz.get("exchange_leverage") or 1.0)
            cap = float(sz.get("capital") or CAPITAL)
            u = lambda x: usd(x, cap)                                               # noqa: E731
            order, add = float(sz.get("order_pct", sz["notional_pct"])), float(sz.get("add_margin_pct") or 0.0)
            total = float(sz.get("total_margin_pct", order))
            today = order_change(r, sz)
            # An open position that only changes size (or stays) already holds its margin: say the total it should hold, not the
            # margin a fresh order takes (the exchange adds margin with every size added: top it up or take it out to the total)
            held = today["code"] in ("resize", "hold") and float(sz.get("prev_order_pct") or 0.0) > 0
            prev_total = float(sz.get("prev_total_margin_pct") or 0.0)
            was = "unchanged" if abs(prev_total - total) < 0.005 else f"was {prev_total:.2f}% ({u(prev_total)})"
            backed = ("the asset's whole capital, as tested, so the stop comes before liquidation" if abs(p) > 1 + 1e-9 else
                      "the order's whole value, as tested at 1x" + (": a long cannot be liquidated" if d == "LONG" else
                                                                     ": liquidated only near a doubling of the price"))
            if held and add > 0.005:
                margin = [f"  - Margin:            {total:.2f}% ({u(total)}) in the position in total, {was} ({backed})"
                          + (": nothing to change" if today["code"] == "hold" and was == "unchanged" else
                             f": after the change of size, add or remove margin until it holds {u(total)}")]
            elif held:
                margin = [f"  - Margin:            {total:.2f}% ({u(total)}) = the order's own margin, {was}; nothing to add"]
            elif add > 0.005:
                margin = [f"  - Margin:            the {lev:g}x order takes {float(sz['order_margin_pct']):.2f}% ({u(sz['order_margin_pct'])}); "
                          f"ADD {add:.2f}% ({u(add)}) to the position's margin",
                          f"                       -> {total:.2f}% ({u(total)}) in total ({backed})"]
            else:
                margin = [f"  - Margin:            {total:.2f}% ({u(total)}) = the order's own margin; nothing to add"]
            prev_lev = sz.get("prev_exchange_leverage")
            lev_was = f" ({prev_label(r)}: {float(prev_lev):g}x)" if held and prev_lev and float(prev_lev) != lev else ""
            L += ["  Take-Profit:     none (the strategy has no target)",
                  "  Exit:            when the strategy goes flat or changes side, read after every daily close",
                  stop_line, "",
                  (f"  ON THE EXCHANGE (this asset's capital: {u(100)}; every % is % of it, scale it to your own size):" if share >= 99.995 else
                   f"  ON THE EXCHANGE (capital {u(100)}; {sz['n_assets_on']} asset(s) on the strategy, {share:.2f}% = {u(share)} of capital each):"),
                  f"  - Today:             {today['text']}",
                  f"  - Order size:        {d} {order:.2f}% of capital = {u(order)} (the position's value: the size you type in)",
                  f"  - Leverage to set:   {lev:g}x, isolated margin{lev_was}"] + margin
        st = _fmt_stats(r.get("stats"))
        if st:
            L += ["", "  STRATEGY RECORD (yearly growth with costs and funding; test years never used in the fit):"] + st
        status = ("ACTIVE — strategy position " + d) if d in ("LONG", "SHORT") else "NO TRADE — the strategy is flat"
        L += ["", f"  STATUS:          {status}",
              "  HORIZON:         none: held until the strategy reads flat or the other side after a daily close; then the WHOLE",
              "                   position is closed at that close (the journal books it there), as the strategy was tested"]
    if not fair:
        L += ["", "  WARNING:         this strategy did NOT pass the fair bar (beat hold and its own average size on train, validation",
              "                   AND test years); it is the best one found so far. Trade it only if you accept that."]
    L += [bar, ""]
    return "\n".join(L)
