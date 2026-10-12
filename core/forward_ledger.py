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

RANGE_LEVELS = ("p05", "p25", "p50", "p75", "p95")
RANGE_COLUMNS = [f"{src}_{lv}_pct" for src in ("moe", "knn") for lv in RANGE_LEVELS]     # 21-bar return quantiles in % (mixture of experts, app KNN)
# p_up_kronos / kronos_ret_pct: the Kronos-small voice, logged 2026-10-01..10-12 and then removed (no out-of-time skill);
# the columns stay so those rows keep their readings, and are empty from then on.
RECORD_COLUMNS = ["as_of", "asset_id", "p_up_context", "threshold", "favorable", "knn_dir", "knn_active", "tier",
                  "model_trained_through", "p_up_nn", "nn_trained_through", "tfm_ret_pct", "knn_conf", "p_up_kronos", "kronos_ret_pct"] + \
    RANGE_COLUMNS + ["moe_trained_through", "logged_at"]
EXTRA_KEYS = ("p_up_nn", "nn_trained_through", "tfm_ret_pct", "knn_conf") + tuple(RANGE_COLUMNS) + \
    ("moe_trained_through",)      # the other voices, logged for a fair forward comparison
# Timescale KNNs (core/multiscale.py): predicted 21-bar return in % of the weekly mean / median and of each 2- to 6-bar stride
# KNN's mean, and the share of the seven KNN voices pointing up. Appended at the end of COLUMNS so the older columns keep
# their positions.
MULTISCALE_COLUMNS = ["wk_ret_pct", "wk_med_ret_pct"] + [f"s{k}_ret_pct" for k in (2, 3, 4, 5, 6)] + ["knn_up_share"]
# The forecast fan as the average of the KNNs (range_source 'timescales', 2026-10-06): its 21-bar quantiles, scored like the other two bands.
AVG_RANGE_COLUMNS = [f"avg_{lv}_pct" for lv in RANGE_LEVELS]
AVG_RESULT_COLUMNS = [f"avg_{m}" for m in ("in90", "in50", "pinball")]
RANGE_SOURCES = ("moe", "knn", "avg")
EXTRA_KEYS = EXTRA_KEYS + tuple(MULTISCALE_COLUMNS) + tuple(AVG_RANGE_COLUMNS)
RESULT_COLUMNS = ["resolved", "entry_close", "sigma21", "fwd21", "up"] + \
    [f"{k}_{s}" for k in BRACKETS for s in ("R", "tp_first")] + [f"{src}_{m}" for src in ("moe", "knn") for m in ("in90", "in50", "pinball")]
COLUMNS = RECORD_COLUMNS + RESULT_COLUMNS + MULTISCALE_COLUMNS + AVG_RANGE_COLUMNS + AVG_RESULT_COLUMNS


def _load(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(path)
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    for c in ("tier", "model_trained_through", "nn_trained_through", "moe_trained_through", "logged_at"):
        df[c] = df[c].astype(object)           # text columns: an all-empty column reads back as float and rejects strings
    return df[COLUMNS]


def _save(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def record(asset_id: str, ctx: Optional[Dict[str, Any]], knn_dir: int = 0, knn_active: bool = False,
           path: Path = LEDGER_PATH, extras: Optional[Dict[str, Any]] = None) -> bool:
    """Log today's reading once per (asset, latest bar). Returns True if a new row was written.
    `extras` carries the other voices (pretrained network P(up), TimesFM predicted return %, KNN confidence)."""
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
        have = (df["asset_id"] == aid) & (df["as_of"] == as_of)
        if have.any():
            # the row exists (an earlier run today): fill in voices that were not available then, never overwrite
            changed = False
            for k in EXTRA_KEYS:
                v = (extras or {}).get(k)
                if v is not None and pd.isna(df.loc[have, k]).all():
                    df.loc[have, k] = v
                    changed = True
            if changed:
                _save(df, path)
            return False
        row = {"as_of": as_of, "asset_id": aid, "p_up_context": ctx.get("p_up_context"),
               "threshold": ctx.get("favorable_threshold"), "favorable": int(ctx.get("context") == "FAVORABLE"),
               "knn_dir": int(knn_dir), "knn_active": int(bool(knn_active)), "tier": ctx.get("tier"),
               "model_trained_through": ctx.get("trained_through"),
               **{k: (extras or {}).get(k) for k in EXTRA_KEYS},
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


PIN_TAUS = {"p05": 0.05, "p25": 0.25, "p50": 0.50, "p75": 0.75, "p95": 0.95}


def _score_ranges(df: pd.DataFrame, i: Any, realised_pct: float) -> None:
    """Coverage of the logged 90% / 50% bands and the mean pinball loss over the five logged quantiles, for the mixture of experts, the daily KNN's
    own band and the averaged fan of the KNNs."""
    for src in RANGE_SOURCES:
        if any(f"{src}_{lv}_pct" not in df.columns for lv in RANGE_LEVELS):
            continue
        q = {lv: df.at[i, f"{src}_{lv}_pct"] for lv in RANGE_LEVELS}
        if any(pd.isna(v) for v in q.values()):
            continue
        df.at[i, f"{src}_in90"] = float(q["p05"] <= realised_pct <= q["p95"])
        df.at[i, f"{src}_in50"] = float(q["p25"] <= realised_pct <= q["p75"])
        pin = [max(t * (realised_pct - float(q[lv])), (t - 1) * (realised_pct - float(q[lv]))) for lv, t in PIN_TAUS.items()]
        df.at[i, f"{src}_pinball"] = float(np.mean(pin))


def range_scorecard(res: pd.DataFrame) -> Dict[str, Any]:
    """The mixture-of-experts band, the daily KNN's own band and the averaged fan of the KNNs ('avg') on the resolved rows: how often the 21-bar
    return landed inside the 90% and 50% bands (nominal 0.90 / 0.50) and the mean pinball loss (lower is better); the pairwise pinball gains use
    only rows that have both bands. Verdict withheld until MIN_INDEPENDENT_SCORECARD windows."""
    have = [f"{src}_in90" for src in RANGE_SOURCES if f"{src}_in90" in res.columns]
    d = res[res[have].notna().any(axis=1)] if have else res.iloc[0:0]
    out: Dict[str, Any] = {"rows": int(len(d)), "independent_windows": round(len(d) / HORIZON, 1)}
    if d.empty:
        out["verdict"] = "waiting for resolved readings"
        return out
    for src in RANGE_SOURCES:
        if f"{src}_in90" not in d.columns:
            continue
        e = d.dropna(subset=[f"{src}_in90"])
        if e.empty:
            continue
        ni = max(int(round(len(e) / HORIZON)), 1)
        c90, c50 = float(e[f"{src}_in90"].mean()), float(e[f"{src}_in50"].mean())
        out[src] = {"rows": int(len(e)), "coverage90_pct": round(c90 * 100, 1), "ci95": wilson_interval(round(c90 * ni), ni),
                    "coverage50_pct": round(c50 * 100, 1), "mean_pinball_pct": round(float(e[f"{src}_pinball"].mean()), 3)}
    for a, b, key in (("moe", "knn", "pinball_gain_vs_knn_pct"), ("avg", "knn", "avg_pinball_gain_vs_knn_pct"),
                      ("avg", "moe", "avg_pinball_gain_vs_moe_pct")):
        if f"{a}_pinball" not in d.columns or f"{b}_pinball" not in d.columns:
            continue
        both = d.dropna(subset=[f"{a}_pinball", f"{b}_pinball"])
        if len(both) and float(both[f"{b}_pinball"].mean()) > 0:
            out[key] = round((1 - float(both[f"{a}_pinball"].mean()) / float(both[f"{b}_pinball"].mean())) * 100, 1)
    out["verdict"] = ("withheld: fewer than %d independent windows" % MIN_INDEPENDENT_SCORECARD if len(d) / HORIZON < MIN_INDEPENDENT_SCORECARD
                      else "judge on coverage near 90% and a lower pinball than the KNN band")
    return out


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
                _score_ranges(df, i, pr[-1] * 100.0)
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


MIN_INDEPENDENT_SCORECARD = 100


def _auc_with_ci(y: np.ndarray, s: np.ndarray, n_indep: float) -> Dict[str, Any]:
    """AUC with a Hanley-McNeil interval, using the number of INDEPENDENT windows (rows / 21) as the sample size."""
    from sklearn.metrics import roc_auc_score

    auc = float(roc_auc_score(y, s))
    scale = n_indep / max(len(y), 1)
    nP, nN = max(y.sum() * scale, 2.0), max((len(y) - y.sum()) * scale, 2.0)
    q1, q2 = auc / (2 - auc), 2 * auc ** 2 / (1 + auc)
    se = float(np.sqrt(max((auc * (1 - auc) + (nP - 1) * (q1 - auc ** 2) + (nN - 1) * (q2 - auc ** 2)) / (nP * nN), 1e-12)))
    return {"auc": round(auc, 4), "ci95": [round(auc - 1.96 * se, 4), round(auc + 1.96 * se, 4)]}


def signal_scorecard(res: pd.DataFrame) -> Dict[str, Any]:
    """Every voice on the SAME resolved rows: AUC for "rose over 21 bars" (0.5 = no information)."""
    res = res.copy()
    res["knn_score"] = res["knn_dir"].astype(float) * res["knn_conf"].astype(float)
    out: Dict[str, Any] = {}
    for name, col in (("market_context", "p_up_context"), ("pretrained_network", "p_up_nn"), ("timesfm", "tfm_ret_pct"),
                      ("knn", "knn_score"), ("knn_weekly", "wk_ret_pct"),
                      *((f"knn_{k}bar", f"s{k}_ret_pct") for k in (2, 3, 4, 5, 6)), ("knn_timescales_up_share", "knn_up_share")):
        if col not in res.columns:              # a voice added after these rows were written
            out[name] = {"rows": 0, "independent_windows": 0.0, "verdict": "waiting for resolved readings"}
            continue
        d = res.dropna(subset=[col])
        d = d[d[col].map(np.isfinite)] if len(d) else d
        ind = len(d) / HORIZON
        entry: Dict[str, Any] = {"rows": int(len(d)), "independent_windows": round(ind, 1)}
        if len(d) >= 50 and d["up"].nunique() > 1:
            entry.update(_auc_with_ci(d["up"].values.astype(int), d[col].values.astype(float), ind))
            lo = entry["ci95"][0]
            entry["verdict"] = ("withheld: fewer than %d independent windows" % MIN_INDEPENDENT_SCORECARD if ind < MIN_INDEPENDENT_SCORECARD
                                else ("beats chance" if lo > 0.5 else "no evidence of skill"))
        else:
            entry["verdict"] = "waiting for resolved readings"
        out[name] = entry
    return out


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
    try:
        out["scorecard"] = signal_scorecard(res)
    except Exception as e:                      # never let the extra scorecard break the original ledger report
        logger.warning(f"Signal scorecard unavailable: {e}")
    try:
        out["range_scorecard"] = range_scorecard(res)
    except Exception as e:
        logger.warning(f"Range scorecard unavailable: {e}")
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
