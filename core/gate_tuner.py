"""
Per-asset tuned gates (2026-10-07, user decision): every Scenario 2 (full reset) picks, for each asset, the gate settings that made the
most money on that asset's own walk-forward history, and trade_signal.m uses them on every card.

Tuned per asset (11,520 combinations):
  * KNN confidence check on / off, separately in each volatility regime (1 calm, 2 medium, 3 volatile)
  * minimum risk:reward of the fan (take-profit fan P95 / P5 vs stop fan P5 / P95): 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0, 1.25, 1.5
  * take-profit cap in % from the entry: 0.5 to 5 in 0.5 steps, 6, 7, 8, 9, 10, or none (the fan's P95 / P5)
  * how many of the 7 KNNs (daily vote + weekly + 2- to 6-bar) must point the trade's way: 7, 6 or 5
  * directions: LONG and SHORT, LONG only, or SHORT only

Each combination is replayed on the asset's walk-forward rows (<ASSET>_oos_predictions.csv joined to the weekly and stride
walk-forward files): the daily KNN vote, its gated call, its confidence and regime, the six slower KNNs' 21-bar bands (the fan
P5 / P95 is their average; the live fan also averages the daily band, which the walk-forward files do not store). Trades: entry at
the anchor close, first touch of the take-profit or the stop on daily highs / lows (stop first when one bar touches both, gaps fill
at the open), else the close of bar 21; one position at a time; costs from core/trade_costs.py (fees, slippage, long funding);
leverage = the default leverage, reduced to the highest whole leverage whose liquidation lies beyond the stop; MARGIN_FRACTION of
equity per trade, compounded. The objective is the account's log growth; a combination needs MIN_TRADES trades. If no combination
grows the account, the asset is set to not trade.

The pick is the best on the PAST: the file also records how a pick made on the first half of the history did on the second half
(`check`), next to the defaults on the same half, so the evidence travels with the setting. Writes
matlab_engine/data/<ASSET>_gate_params.json; switch: app setting `tuned_gates_enabled` (fan_settings.json `tuned_gates`).

    python -m core.gate_tuner              # all assets
    python -m core.gate_tuner BTC GOLD     # some
"""

from __future__ import annotations

import itertools
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from core.trade_costs import daily_funding_pct, get_costs

logger = logging.getLogger("OmniKNN-GateTuner")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "matlab_engine" / "data"
SETTINGS_PATH = ROOT / "config" / "app_settings.json"
ASSETS = ["BTC", "ETH", "SP500", "GOLD", "JPY_USD", "NVDA", "GOOGL", "BRK_B", "WTOIL"]
SLOW = ["wk", "s2", "s3", "s4", "s5", "s6"]
H = 21
MMR = 0.005
MARGIN_FRACTION = 0.5
MIN_TRADES = 10

CONF_GATES = list(itertools.product([True, False], repeat=3))       # confidence check on (True) per regime 1, 2, 3
MIN_RR = [0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0, 1.25, 1.5]
TP_CAP = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 0.0]   # 0 = no cap
MIN_AGREE = [7, 6, 5]
DIRECTIONS = ["both", "long", "short"]
DEFAULT = {"conf_gate_by_regime": [True, True, True], "min_rr": 1.0, "tp_cap_pct": 5.0, "min_agree": 7, "directions": "both"}


def _settings() -> Dict[str, Any]:
    try:
        return json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _prices(asset: str, data_dir: Path) -> pd.DataFrame:
    px = pd.read_csv(data_dir / f"{asset}_1d.csv")
    px["d"] = px["Date"].astype(str).str[:10]
    return px.dropna(subset=["Open", "High", "Low", "Close"]).drop_duplicates("d", keep="last").reset_index(drop=True)


def load_rows(asset: str, data_dir: Optional[Path] = None) -> pd.DataFrame:
    """Walk-forward rows: one per anchor bar (the last closed bar of the call), with the daily KNN and the six slower KNNs."""
    data_dir = Path(data_dir or DATA_DIR)
    o = pd.read_csv(data_dir / f"{asset}_oos_predictions.csv")
    dates = pd.read_csv(data_dir / ("BTCUSDT_1d.csv" if asset == "BTC" and (data_dir / "BTCUSDT_1d.csv").exists()
                                    else f"{asset}_1d.csv"), usecols=["Date"])["Date"].astype(str).str[:10].reset_index(drop=True)
    pos = pd.Series(np.arange(len(dates)), index=dates.values)
    idx = pos.reindex(o["date"].astype(str).str[:10]).to_numpy()
    keep = np.isfinite(idx) & (idx >= 1)
    o = o[keep].copy()
    o["anchor_date"] = dates.iloc[(idx[keep] - 1).astype(int)].values   # the export dates a row by the bar after its last closed bar
    wk = pd.read_csv(data_dir / f"{asset}_multiscale_oos.csv")[["anchor_date", "wk_mean_pct", "wk_p5_pct", "wk_p95_pct"]]
    s_cols = ["anchor_date"] + [f"s{k}_{c}" for k in range(2, 7) for c in ("mean_pct", "p5_pct", "p95_pct")]
    sd = pd.read_csv(data_dir / f"{asset}_stride_oos.csv")[s_cols]
    m = o.merge(wk, on="anchor_date", how="inner").merge(sd, on="anchor_date", how="inner")
    need = [f"{k}_{c}" for k in SLOW for c in ("mean_pct", "p5_pct", "p95_pct")]
    m = m[m[need].notna().all(axis=1) & (m["raw_dir"] != 0)]
    return m.sort_values("anchor_date").reset_index(drop=True)


def _max_safe_leverage(stop_frac: float, d: int, lev: int) -> int:
    for L in range(lev, 0, -1):
        liq = (1 - 1 / L) / (1 - MMR) - 1 if d > 0 else (1 + 1 / L) / (1 + MMR) - 1
        if (d > 0 and stop_frac > liq) or (d < 0 and stop_frac < liq) or L == 1:
            return L
    return 1


def _walk(o, h, l, c, j, d, tp, sl):
    e = c[j]
    tp_px, sl_px = e * (1 + tp / 100), e * (1 + sl / 100)
    last = min(j + H, len(c) - 1)
    for k in range(j + 1, last + 1):
        if d > 0:
            if l[k] <= sl_px:
                return k, (min(o[k], sl_px) / e - 1) * 100
            if h[k] >= tp_px:
                return k, (max(o[k], tp_px) / e - 1) * 100
        else:
            if h[k] >= sl_px:
                return k, -(max(o[k], sl_px) / e - 1) * 100
            if l[k] <= tp_px:
                return k, -(min(o[k], tp_px) / e - 1) * 100
    return last, d * (c[last] / e - 1) * 100


def prepare(asset: str, data_dir: Optional[Path] = None, leverage: Optional[int] = None) -> Dict[str, Any]:
    """Everything a combination needs, precomputed once: per row its direction, gates, and the trade's outcome for every cap."""
    data_dir = Path(data_dir or DATA_DIR)
    m = load_rows(asset, data_dir)
    px = _prices(asset, data_dir)
    o, h, l, c = (px[k].to_numpy(float) for k in ["Open", "High", "Low", "Close"])
    jj = pd.Series(np.arange(len(px)), index=px["d"].values).reindex(m["anchor_date"].values).to_numpy()
    ok = np.isfinite(jj) & (jj + 1 < len(c))
    m, jj = m[ok].reset_index(drop=True), jj[ok].astype(int)
    d = m["raw_dir"].to_numpy(int)
    slow = np.vstack([np.sign(m[f"{k}_mean_pct"].to_numpy(float)) for k in SLOW])
    agree = 1 + (slow == d).sum(axis=0)                                  # the daily vote always agrees with itself
    p5 = np.mean([m[f"{k}_p5_pct"].to_numpy(float) for k in SLOW], axis=0)
    p95 = np.mean([m[f"{k}_p95_pct"].to_numpy(float) for k in SLOW], axis=0)
    tp_fan = np.where(d > 0, np.maximum(p95, 1.0), np.minimum(p5, -1.0))
    sl = np.where(d > 0, np.minimum(p5, -1.0), np.maximum(p95, 1.0))
    rr = np.abs(tp_fan) / np.abs(sl)
    lev = int(leverage or float(_settings().get("default_leverage", 4) or 4))
    L = np.array([_max_safe_leverage(sl[i] / 100, d[i], lev) for i in range(len(m))])
    costs = get_costs()
    side = costs["fee_pct_per_side"] + costs["slippage_pct_per_side"]
    fund = daily_funding_pct(asset)
    exit_bar = np.zeros((len(TP_CAP), len(m)), int)
    net = np.zeros((len(TP_CAP), len(m)))
    for a, cap in enumerate(TP_CAP):
        for i in range(len(m)):
            tp = tp_fan[i] if cap == 0 else np.sign(tp_fan[i]) * min(abs(tp_fan[i]), cap)
            x, move = _walk(o, h, l, c, jj[i], d[i], tp, sl[i])
            exit_bar[a, i] = x
            net[a, i] = move - 2 * side - (fund * (x - jj[i]) if d[i] > 0 else 0.0)
    dates = m["anchor_date"].to_numpy()
    return {"asset": asset, "n": len(m), "dates": dates, "j": jj, "dir": d, "active": m["active_dir"].to_numpy(int) != 0,
            "regime": m["regime"].to_numpy(int), "agree": agree, "rr": rr, "lev": L, "exit": exit_bar, "net": net,
            "hold": float(c[min(jj.max() + H, len(c) - 1)] / c[jj.min()]), "leverage": lev,
            "first": str(dates[0]), "last": str(dates[-1])}


def evaluate(p: Dict[str, Any], combo: Dict[str, Any], mask: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Replay one combination (optionally on a subset of rows); returns log growth, trades and wins."""
    gate_on = np.asarray(combo["conf_gate_by_regime"], bool)
    reg = np.clip(p["regime"], 1, 3) - 1
    elig = (p["active"] | ~gate_on[reg]) & (p["rr"] >= combo["min_rr"] - 1e-12) & (p["agree"] >= combo["min_agree"])
    if combo["directions"] == "long":
        elig &= p["dir"] > 0
    elif combo["directions"] == "short":
        elig &= p["dir"] < 0
    if mask is not None:
        elig &= mask
    a = TP_CAP.index(float(combo["tp_cap_pct"]))
    ex, net, j, lev = p["exit"][a], p["net"][a], p["j"], p["lev"]
    busy, lg, n, w = -1, 0.0, 0, 0
    for i in np.flatnonzero(elig):
        if j[i] < busy:
            continue
        lg += np.log(max(1.0 + MARGIN_FRACTION * lev[i] * net[i] / 100.0, 1e-9))
        n += 1
        w += net[i] > 0
        busy = ex[i]
    return {"log_growth": lg, "trades": n, "wins": int(w)}


def all_combos() -> List[Dict[str, Any]]:
    return [{"conf_gate_by_regime": list(g), "min_rr": r, "tp_cap_pct": t, "min_agree": a, "directions": dr}
            for g, r, t, a, dr in itertools.product(CONF_GATES, MIN_RR, TP_CAP, MIN_AGREE, DIRECTIONS)]


def _best(p: Dict[str, Any], mask: Optional[np.ndarray] = None) -> tuple:
    best, best_res = None, None
    for combo in all_combos():
        r = evaluate(p, combo, mask)
        if r["trades"] < MIN_TRADES:
            continue
        if best_res is None or r["log_growth"] > best_res["log_growth"] + 1e-12:
            best, best_res = combo, r
    return best, best_res


def _summary(r: Dict[str, Any], hold: Optional[float] = None) -> Dict[str, Any]:
    out = {"final_from_100": round(100 * float(np.exp(r["log_growth"])), 1), "trades": r["trades"],
           "win_rate_pct": round(100 * r["wins"] / r["trades"], 1) if r["trades"] else None}
    if hold is not None:
        out["hold_from_100"] = round(100 * hold, 1)
    return out


def tune_asset(asset: str, data_dir: Optional[Path] = None, write: bool = True) -> Dict[str, Any]:
    data_dir = Path(data_dir or DATA_DIR)
    p = prepare(asset, data_dir)
    best, res = _best(p)
    default_res = evaluate(p, DEFAULT)
    trade = best is not None and res["log_growth"] > 0
    mid = np.sort(p["dates"])[p["n"] // 2]
    h1, h2 = p["dates"] < mid, p["dates"] >= mid
    b1, _ = _best(p, h1)
    check = {"split_date": str(mid),
             "first_half_pick": b1,
             "pick_on_second_half": _summary(evaluate(p, b1, h2)) if b1 else None,
             "defaults_on_second_half": _summary(evaluate(p, DEFAULT, h2))}
    out = {
        "asset": asset,
        "tuned_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "window": [p["first"], p["last"]],
        "rows": p["n"],
        "leverage": p["leverage"],
        "margin_fraction": MARGIN_FRACTION,
        "trade": bool(trade),
        "params": best if trade else None,
        "backtest": _summary(res, p["hold"]) if best else None,
        "defaults_backtest": _summary(default_res, p["hold"]),
        "check": check,
        "note": (f"Best of {len(all_combos()):,} gate combinations on this asset's walk-forward history (in-sample pick); 'check' shows a "
                 "pick made on the first half, scored on the second half."),
    }
    if write:
        path = data_dir / f"{asset}_gate_params.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x)), encoding="utf-8")
        tmp.replace(path)
    return out


def load_params(asset: str, data_dir: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    path = Path(data_dir or DATA_DIR) / f"{asset.upper()}_gate_params.json"
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    except Exception:
        return None


def run_all(assets: Optional[List[str]] = None, data_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    results = []
    for a in assets or ASSETS:
        try:
            r = tune_asset(a.upper(), data_dir)
            results.append(r)
            if r["trade"]:
                logger.info(f"{a}: tuned {r['params']} -> {r['backtest']} (defaults {r['defaults_backtest']})")
            else:
                logger.info(f"{a}: no gate combination grew the account; tuned to not trade")
        except FileNotFoundError as e:
            logger.warning(f"{a}: walk-forward files missing, not tuned ({e})")
        except Exception as e:  # one broken asset must not stop the others
            logger.warning(f"{a}: gate tuning failed: {e}")
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run_all([a.upper() for a in sys.argv[1:]] or None)
