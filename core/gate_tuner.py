"""
Per-asset tuned direction (2026-10-07, user decision): every Scenario 2 (full reset) picks, for each asset, which directions to trade -
LONG and SHORT, LONG only, or SHORT only - by which made the most money on that asset's own walk-forward history, and
trade_signal.m uses it on every card. Every other gate stays at the app's global settings (KNN confidence check, the fan's minimum
R:R, the take-profit cap, the all-7 agreement gate).

Why only the direction: the same day the tuner also chose the confidence check per volatility regime, the minimum R:R, the take-profit
cap and the KNN agreement count (11,520 combinations). Re-picked each January from the years before and traded the next year (2020-2026,
nine assets), that full tuner lost to the defaults (pooled log growth -0.28 vs +6.73) under every picking rule tried; tuning one
setting at a time, only the direction beat the defaults (+7.65; confidence +5.86, take-profit cap +5.58, agreement +5.52, min R:R
+5.32). scripts/research/direction_tuning_check.py repeats that check.

Replay: the asset's walk-forward rows (<ASSET>_oos_predictions.csv joined to the weekly and stride walk-forward files): the daily KNN
vote, its gated call, the six slower KNNs' 21-bar bands (the fan P5 / P95 is their average; the live fan also averages the daily
band, which the walk-forward files do not store). Trades: entry at the anchor close, first touch of the take-profit or the stop on
daily highs / lows (stop first when one bar touches both, gaps fill at the open), else the close of bar 21; one position at a time;
costs from core/trade_costs.py; leverage = the default leverage, reduced to the highest whole leverage whose liquidation lies beyond
the stop; MARGIN_FRACTION of equity per trade, compounded. The pick maximises log growth among choices with MIN_TRADES trades,
otherwise LONG and SHORT. The file also records a pick made on the first half of the history scored on the second half (`check`).

Writes matlab_engine/data/<ASSET>_gate_params.json; switch: app setting `tuned_gates_enabled` (fan_settings.json `tuned_gates`).

    python -m core.gate_tuner              # all assets
    python -m core.gate_tuner BTC GOLD     # some
"""

from __future__ import annotations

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
DIRECTIONS = ["both", "long", "short"]


def _settings() -> Dict[str, Any]:
    try:
        return json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def base_params(settings: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The global gates every direction is replayed with (the app's current settings)."""
    s = _settings() if settings is None else settings
    return {"conf_gate_by_regime": [True, True, True],
            "min_rr": float(s.get("fan_min_risk_reward", 1.0) or 1.0),
            "tp_cap_pct": float(s.get("take_profit_cap_pct", 5.0) or 0.0),
            "min_agree": min(max(int(s.get("timescale_min_agree", 6) or 6), 4), 7) if s.get("timescale_agreement_gate", True) else 1,
            "directions": "both"}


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


def prepare(asset: str, data_dir: Optional[Path] = None, leverage: Optional[int] = None,
            caps: Optional[List[float]] = None) -> Dict[str, Any]:
    """Per row: direction, gates, and the trade's outcome for each take-profit cap in `caps` (default: the global cap)."""
    data_dir = Path(data_dir or DATA_DIR)
    caps = [float(x) for x in (caps if caps is not None else [base_params()["tp_cap_pct"]])]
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
    exit_bar = np.zeros((len(caps), len(m)), int)
    net = np.zeros((len(caps), len(m)))
    for a, cap in enumerate(caps):
        for i in range(len(m)):
            tp = tp_fan[i] if cap == 0 else np.sign(tp_fan[i]) * min(abs(tp_fan[i]), cap)
            x, move = _walk(o, h, l, c, jj[i], d[i], tp, sl[i])
            exit_bar[a, i] = x
            net[a, i] = move - 2 * side - (fund * (x - jj[i]) if d[i] > 0 else 0.0)
    dates = m["anchor_date"].to_numpy()
    return {"asset": asset, "n": len(m), "dates": dates, "j": jj, "dir": d, "active": m["active_dir"].to_numpy(int) != 0,
            "regime": m["regime"].to_numpy(int), "agree": agree, "rr": rr, "lev": L, "caps": caps, "exit": exit_bar, "net": net,
            "hold": float(c[min(jj.max() + H, len(c) - 1)] / c[jj.min()]), "leverage": lev,
            "first": str(dates[0]), "last": str(dates[-1]), "close": c}


def evaluate(p: Dict[str, Any], combo: Dict[str, Any], mask: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Replay one gate setting (optionally on a subset of rows); returns log growth, trades and wins."""
    gate_on = np.asarray(combo["conf_gate_by_regime"], bool)
    reg = np.clip(p["regime"], 1, 3) - 1
    elig = (p["active"] | ~gate_on[reg]) & (p["rr"] >= combo["min_rr"] - 1e-12) & (p["agree"] >= combo["min_agree"])
    if combo["directions"] == "long":
        elig &= p["dir"] > 0
    elif combo["directions"] == "short":
        elig &= p["dir"] < 0
    if mask is not None:
        elig &= mask
    a = p["caps"].index(float(combo["tp_cap_pct"]))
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


def best_direction(p: Dict[str, Any], base: Dict[str, Any], mask: Optional[np.ndarray] = None) -> tuple:
    """The direction with the highest log growth among those with MIN_TRADES trades; LONG and SHORT if none qualifies."""
    best, best_res = None, None
    for dr in DIRECTIONS:
        r = evaluate(p, dict(base, directions=dr), mask)
        if r["trades"] < MIN_TRADES:
            continue
        if best_res is None or r["log_growth"] > best_res["log_growth"] + 1e-12:
            best, best_res = dr, r
    if best is None:
        best, best_res = "both", evaluate(p, dict(base, directions="both"), mask)
    return best, best_res


def _summary(r: Dict[str, Any], hold: Optional[float] = None) -> Dict[str, Any]:
    out = {"final_from_100": round(100 * float(np.exp(r["log_growth"])), 1), "trades": r["trades"],
           "win_rate_pct": round(100 * r["wins"] / r["trades"], 1) if r["trades"] else None}
    if hold is not None:
        out["hold_from_100"] = round(100 * hold, 1)
    return out


def tune_asset(asset: str, data_dir: Optional[Path] = None, write: bool = True) -> Dict[str, Any]:
    data_dir = Path(data_dir or DATA_DIR)
    base = base_params()
    p = prepare(asset, data_dir, caps=[base["tp_cap_pct"]])
    # The user's method (core/year_splits.py): the directions are picked on the VALIDATION + TEST years of the asset's picked year
    # permutation (lowest error there), never on its own blocks; all rows only when those years hold too few trades or no pick exists.
    held, pick_on = None, "all walk-forward rows (no picked year permutation)"
    try:
        from core import year_splits
        perm = year_splits.picked(asset, data_dir)
    except Exception as e:                      # a changed permutation file must stop the tuning, not be silently ignored
        if type(e).__name__ == "SplitMismatch":
            raise
        perm = None
    if perm is not None:
        yrs = pd.to_datetime(pd.Series(p["dates"])).dt.year.to_numpy()
        held = np.isin(yrs, list(perm["validation"]) + list(perm["test"]))
        if any(evaluate(p, dict(base, directions=dr), held)["trades"] >= MIN_TRADES for dr in DIRECTIONS):
            pick_on = f"validation + test years of permutation {perm['index']} ({int(held.sum())} rows)"
        else:
            held, pick_on = None, f"all walk-forward rows (the held-out years of permutation {perm['index']} have too few trades)"
    best, _ = best_direction(p, base, held)
    res = evaluate(p, dict(base, directions=best))
    default_res = evaluate(p, base)
    mid = np.sort(p["dates"])[p["n"] // 2]
    h1, h2 = p["dates"] < mid, p["dates"] >= mid
    b1, _ = best_direction(p, base, h1)
    check = {"split_date": str(mid),
             "first_half_pick": {"directions": b1},
             "pick_on_second_half": _summary(evaluate(p, dict(base, directions=b1), h2)),
             "defaults_on_second_half": _summary(evaluate(p, base, h2))}
    out = {
        "asset": asset,
        "mode": "directions",
        "tuned_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "window": [p["first"], p["last"]],
        "rows": p["n"],
        "leverage": p["leverage"],
        "margin_fraction": MARGIN_FRACTION,
        "trade": True,
        "params": {"directions": best, "min_agree": base["min_agree"]},
        "global_gates": base,
        "backtest": _summary(res, p["hold"]),
        "defaults_backtest": _summary(default_res, p["hold"]),
        "check": check,
        "picked_on": pick_on,
        "note": ("Directions traded, picked on the validation + test years of the asset's picked year permutation (see picked_on) with "
                 "the global gates; backtest = all walk-forward rows; 'check' shows a pick made on the first half, scored on the second half."),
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
            logger.info(f"{a}: trades {r['params']['directions']} -> {r['backtest']} (long and short {r['defaults_backtest']})")
        except FileNotFoundError as e:
            logger.warning(f"{a}: walk-forward files missing, not tuned ({e})")
        except Exception as e:  # one broken asset must not stop the others
            logger.warning(f"{a}: direction tuning failed: {e}")
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run_all([a.upper() for a in sys.argv[1:]] or None)
