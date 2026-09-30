"""
Forward ledger: the only truly clean out-of-sample test is the future.

Every time a signal is built, one row per (asset, latest bar) is recorded with the market-context reading of that
moment (probability, threshold, favorable flag, KNN vote, tier). 21 bars later the row is resolved from the price CSVs:
did the asset rise, and how did two fixed take-profit / stop-loss brackets (sized by the asset's own volatility)
turn out. Nothing here is tuned on the ledger; it only counts.

Pre-registered before any row existed (2026-09-30), to be judged only after enough independent trades:
  H1  rows flagged FAVORABLE rose more often than all rows (up-rate lift > 0, 95% lower bound > 0).
  H2  on the asymmetric bracket (take-profit +1.0 sigma, stop -0.5 sigma) favorable rows have a higher mean R-multiple
      than all rows (a lead from the research study, NOT yet confirmed).
  Verdict is withheld until MIN_INDEPENDENT_FAVORABLE independent favorable trades (rows / 21) have resolved.

    python -m core.forward_ledger          # resolve what can be resolved and print the report
"""

from __future__ import annotations

import logging
import math
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.timesfm_backtest import load_closes  # noqa: E402
from core.validation import HORIZON, wilson_interval  # noqa: E402

logger = logging.getLogger("OmniKNN-ForwardLedger")

LEDGER_PATH = ROOT_DIR / "journal" / "forward_ledger.csv"
MIN_INDEPENDENT_FAVORABLE = 30
BRACKETS = {"b05": (0.5, 0.5), "b10_05": (1.0, 0.5)}       # (take-profit, stop) in units of the asset's 21-day sigma
_LOCK = threading.Lock()

RECORD_COLUMNS = ["as_of", "asset_id", "p_up_context", "threshold", "favorable", "knn_dir", "knn_active", "tier",
                  "model_trained_through", "logged_at"]
RESULT_COLUMNS = ["resolved", "entry_close", "sigma21", "fwd21", "up"] + \
    [f"{k}_{s}" for k in BRACKETS for s in ("R", "tp_first")]
COLUMNS = RECORD_COLUMNS + RESULT_COLUMNS


def _load(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(path)
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    return df[COLUMNS]


def _save(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def record(asset_id: str, ctx: Optional[Dict[str, Any]], knn_dir: int = 0, knn_active: bool = False,
           path: Path = LEDGER_PATH) -> bool:
    """Log today's reading once per (asset, latest bar). Returns True if a new row was written."""
    if not ctx:
        return False
    aid = asset_id.strip().upper()
    try:
        as_of = load_closes(aid).index.max().strftime("%Y-%m-%d")
    except Exception as e:
        logger.warning(f"Forward ledger: no price history for {aid} ({e})")
        return False
    with _LOCK:
        df = _load(path)
        if ((df["asset_id"] == aid) & (df["as_of"] == as_of)).any():
            return False
        row = {"as_of": as_of, "asset_id": aid, "p_up_context": ctx.get("p_up_context"),
               "threshold": ctx.get("favorable_threshold"), "favorable": int(ctx.get("context") == "FAVORABLE"),
               "knn_dir": int(knn_dir), "knn_active": int(bool(knn_active)), "tier": ctx.get("tier"),
               "model_trained_through": ctx.get("trained_through"),
               "logged_at": pd.Timestamp.now(tz="UTC").isoformat(), "resolved": 0}
        new = pd.DataFrame([row]).reindex(columns=COLUMNS)
        _save(new if df.empty else pd.concat([df, new], ignore_index=True), path)
    return True


def bracket_outcome(path_returns: np.ndarray, sigma21: float, k_tp: float, k_sl: float) -> Dict[str, float]:
    """
    Long entered at the close, exit at the first of +k_tp*sigma, -k_sl*sigma, or the last bar. `path_returns` are the
    simple returns of bars 1..21 versus the entry. R is measured in stop units; a timeout is scored by its realised
    return, clipped to [-1, k_tp/k_sl].
    """
    tp, sl = path_returns >= k_tp * sigma21, path_returns <= -k_sl * sigma21
    big = len(path_returns) + 5
    i_tp = int(tp.argmax()) if tp.any() else big
    i_sl = int(sl.argmax()) if sl.any() else big
    if i_tp < i_sl:
        return {"R": k_tp / k_sl, "tp_first": 1.0}
    if i_sl < i_tp:
        return {"R": -1.0, "tp_first": 0.0}
    return {"R": float(np.clip(path_returns[-1] / (k_sl * sigma21), -1.0, k_tp / k_sl)), "tp_first": 0.0}


def resolve(path: Path = LEDGER_PATH) -> int:
    """Fill in outcomes for every row that has 21 completed bars after its as-of date. Returns rows resolved."""
    with _LOCK:
        df = _load(path)
        if df.empty:
            return 0
        n_done = 0
        for aid, idx in df[df["resolved"] != 1].groupby("asset_id").groups.items():
            try:
                c = load_closes(aid)
            except Exception:
                continue
            lr = np.log(c).diff()
            sig = (lr.rolling(63, min_periods=40).std() * math.sqrt(HORIZON)).values
            vals = c.values
            for i in idx:
                d = pd.Timestamp(df.at[i, "as_of"])
                if d not in c.index:
                    continue
                pos = c.index.get_loc(d)
                if pos + HORIZON >= len(vals) or not np.isfinite(sig[pos]) or sig[pos] <= 0:
                    continue
                pr = vals[pos + 1: pos + HORIZON + 1] / vals[pos] - 1.0
                df.at[i, "entry_close"] = vals[pos]
                df.at[i, "sigma21"] = sig[pos]
                df.at[i, "fwd21"] = pr[-1]
                df.at[i, "up"] = float(pr[-1] > 0)
                for k, (ktp, ksl) in BRACKETS.items():
                    o = bracket_outcome(pr, sig[pos], ktp, ksl)
                    df.at[i, f"{k}_R"], df.at[i, f"{k}_tp_first"] = o["R"], o["tp_first"]
                df.at[i, "resolved"] = 1
                n_done += 1
        if n_done:
            _save(df, path)
    return n_done


def _rate(s: pd.Series, n_indep: float) -> Dict[str, Any]:
    if len(s) == 0:
        return {"rows": 0, "independent_trades": 0}
    up = float(s.mean())
    ni = max(int(round(n_indep)), 1)
    return {"rows": int(len(s)), "independent_trades": ni, "up_rate_pct": round(up * 100, 1),
            "ci95": wilson_interval(round(up * ni), ni)}


def report(path: Path = LEDGER_PATH) -> Dict[str, Any]:
    df = _load(path)
    res = df[df["resolved"] == 1].copy()
    out: Dict[str, Any] = {
        "logged_rows": int(len(df)), "resolved_rows": int(len(res)),
        "first_logged": None if df.empty else str(df["as_of"].min()),
        "first_resolved_expected": None if df.empty else str((pd.Timestamp(df["as_of"].min()) + pd.Timedelta(days=32)).date()),
        "min_independent_favorable": MIN_INDEPENDENT_FAVORABLE,
    }
    if res.empty:
        out["status"] = "waiting for the first 21-bar outcomes"
        return out
    fav = res[res["favorable"] == 1]
    out["all_rows"] = _rate(res["up"], len(res) / HORIZON)
    out["favorable"] = _rate(fav["up"], len(fav) / HORIZON)
    out["not_favorable"] = _rate(res.loc[res["favorable"] != 1, "up"], (len(res) - len(fav)) / HORIZON)
    hi = res[(res["tier"] == "HIGH")]
    out["tier_high"] = _rate(hi["up"], len(hi) / HORIZON)
    for k in BRACKETS:
        out[k] = {"all_R": None if res.empty else round(float(res[f"{k}_R"].mean()), 3),
                  "favorable_R": None if fav.empty else round(float(fav[f"{k}_R"].mean()), 3),
                  "all_tp_first_pct": round(float(res[f"{k}_tp_first"].mean()) * 100, 1),
                  "favorable_tp_first_pct": None if fav.empty else round(float(fav[f"{k}_tp_first"].mean()) * 100, 1)}
    indep = len(fav) / HORIZON
    if indep < MIN_INDEPENDENT_FAVORABLE:
        out["status"] = f"verdict withheld: {indep:.0f}/{MIN_INDEPENDENT_FAVORABLE} independent favorable trades resolved"
    else:
        f, a = out["favorable"], out["all_rows"]
        out["H1_supported"] = bool(f["ci95"]["low"] > a["up_rate_pct"])
        out["H2_supported"] = bool(out["b10_05"]["favorable_R"] > out["b10_05"]["all_R"])
        out["status"] = "verdict available (see H1/H2)"
    return out


def main(argv: List[str]) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    n = resolve()
    rep = report()
    print(f"resolved {n} new rows")
    for k, v in rep.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main(sys.argv[1:])
