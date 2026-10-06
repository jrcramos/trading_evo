"""
Pooled meta-model on top of the MATLAB KNN (step 3 of the accuracy plan).

The MATLAB KNN stays the core engine. This layer replaces the hand-set per-asset thresholds and the
hand-set TimesFM blend weights with ONE small, regularised logistic regression shared by all assets:

    P(asset is up 21 days later | KNN vote, KNN confidence/coherence/regime, TimesFM forecast and its
                                  uncertainty, trend, momentum, volatility, the asset's up-rate so far)

Why pooled: one asset has only ~30-60 independent 21-day outcomes, far too few to fit or even to
measure an improvement. Nine assets together give several hundred, and the up-rate feature lets the
model respect each asset's own drift (so it no longer confuses "stocks go up" with skill).

Everything is walk-forward: refit every quarter on rows whose 21-day outcome was already known
(32-day embargo), predict the next quarter, score only those predictions. The output probability is
the win probability for a long (P(up)) or a short (1 - P(up)) and feeds sizing directly.

Rows used: from each asset's `start_frac` mark onward, because after the rebuild_ensemble.m fix the
KNN features were chosen on the first 45% of history only; earlier rows would make the KNN look better
than it is. (Until a Scenario 2 full reset is re-run with that fix, KNN features still saw later data too.)

    python -m core.meta_model            # walk-forward evaluation + fit the live model
"""

from __future__ import annotations

import json
import logging
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.timesfm_backtest import ASSETS, STRIDE, load_closes, tfm_oos_path  # noqa: E402
from core.validation import HORIZON, MATLAB_DATA_DIR, load_predictions, wilson_interval  # noqa: E402

logger = logging.getLogger("OmniKNN-MetaModel")

MODEL_PATH = MATLAB_DATA_DIR / "meta_model.json"
REPORT_PATH = MATLAB_DATA_DIR / "meta_model_report.json"
EMBARGO_DAYS = 32          # > 21 trading days in calendar days, so no training label overlaps a test row
REFIT_EVERY = "QS"         # quarterly refits
MIN_TRAIN_ROWS = 600
DECISION_MARGIN = 0.03     # trade only if P(up) >= 0.5 + margin (long) or <= 0.5 - margin (short)
TFM_CONTEXT = 512          # the context length the live bridge uses (timesfm_engine.forecast_prices)

# Default: three inputs, strong regularisation. First walk-forward (2023-10..2026-09, 8 assets pooled):
#   12-feature model 57.2%, this 3-feature model 60.3%, KNN raw vote 60.7%, always long 59.7%.
# Neither beat always-long, so the live model stays "not validated" and sizing ignores it.
FEATURES = ["knn_vote", "tfm_z", "base_up"]
DEFAULT_C = 0.1

# Everything build_dataset computes; swap into FEATURES to experiment (then judge ONLY by walk-forward).
EXTENDED_FEATURES = [
    "knn_vote",        # raw_dir * confidence (signed)
    "knn_coh",         # raw_dir * coherence (signed; 0 when the export has no coherence column)
    "knn_pred_z",      # KNN predicted 21d return / 21d vol (signed; 0 when not exported)
    "knn_x_r3",        # knn_vote in the high-volatility regime (lets the model trust the KNN less there)
    "regime_2", "regime_3",
    "tfm_z",           # TimesFM median 21d return / its q10-q90 spread (signal-to-noise, signed)
    "tfm_dir",
    "trend_200",       # log(price / 200d SMA)
    "mom_63",          # 63d log return
    "vol_21",          # 21d realised vol of daily log returns (annualised)
    "base_up",         # asset's up-rate over 21d windows whose outcome is already known, minus 0.5
]


# ---------------------------------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------------------------------
def _price_features(closes: pd.Series) -> pd.DataFrame:
    """Causal per-date features from closes only (value at date d uses closes up to d)."""
    lp = np.log(closes)
    r = lp.diff()
    out = pd.DataFrame(index=closes.index)
    out["trend_200"] = lp - np.log(closes.rolling(200, min_periods=120).mean())
    out["mom_63"] = lp - lp.shift(63)
    out["vol_21"] = r.rolling(21, min_periods=15).std() * math.sqrt(252)
    # Up-rate of 21-bar windows that had ENDED by date d: window k..k+21 is known at k+21 <= d.
    fwd_up = (lp.shift(-HORIZON) > lp).astype(float).where(lp.shift(-HORIZON).notna())
    known = fwd_up.shift(HORIZON)          # at date d only windows starting <= d-21 are resolved
    out["base_up"] = known.expanding(min_periods=100).mean() - 0.5
    return out


def build_dataset(
    assets: Sequence[str] = ASSETS,
    start_frac: float = 0.5,
    data_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """One row per (asset, forecast date) that has a KNN prediction, a TimesFM forecast and a label."""
    frames = []
    for aid in assets:
        knn = load_predictions(aid, data_dir)
        tp = tfm_oos_path(aid, data_dir)
        if knn is None or knn.empty or not tp.exists():
            logger.warning(f"{aid}: missing KNN export or TimesFM backtest; skipped")
            continue
        # The export's last row is ~21 bars before the last price bar; far older means the KNN was built
        # on a stale history (an asset once ran on prices that had stopped years earlier) and must not train the model.
        closes_end = load_closes(aid, data_dir).index.max()
        if knn["date"].max() < closes_end - pd.Timedelta(days=60):
            logger.warning(f"{aid}: KNN export ends {knn['date'].max().date()} but prices run to "
                           f"{closes_end.date()}; stale export (re-run its backtest). Skipped.")
            continue
        knn = knn.iloc[int(len(knn) * start_frac):]
        tfm = pd.read_csv(tp, parse_dates=["date"])
        tfm = tfm[tfm["context"] == TFM_CONTEXT].drop(columns=["context"])
        px = _price_features(load_closes(aid, data_dir))
        d = knn.merge(tfm, on="date", how="inner").merge(px, left_on="date", right_index=True, how="left")
        d["asset_id"] = aid
        frames.append(d)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    conf = df["confidence"].astype(float)
    df["knn_vote"] = df["raw_dir"] * conf
    # Older exports lack these columns; when assets are mixed, missing values mean "not available" (0),
    # never a reason to drop the whole asset's rows.
    coh = df["coherence"].fillna(0.0) if "coherence" in df else 0.0
    df["knn_coh"] = df["raw_dir"] * coh
    if "pred_cum_return" in df:
        daily_vol = (df["vol_21"] / math.sqrt(252)).clip(lower=1e-4)
        df["knn_pred_z"] = (df["pred_cum_return"] / (daily_vol * math.sqrt(HORIZON))).clip(-5, 5).fillna(0.0)
    else:
        df["knn_pred_z"] = 0.0
    df["regime_2"] = (df["regime"] == 2).astype(float)
    df["regime_3"] = (df["regime"] == 3).astype(float)
    df["knn_x_r3"] = df["knn_vote"] * df["regime_3"]
    spread = (df["tfm_q90_pct"] - df["tfm_q10_pct"]).abs().clip(lower=0.25) if "tfm_q90_pct" in df else 1.0
    df["tfm_z"] = (df["tfm_ret_pct"] / spread).clip(-3, 3)
    df["tfm_dir"] = np.sign(df["tfm_ret_pct"])
    df["y"] = (df["actual_cum_return"] > 0).astype(int)
    # Same rows whatever FEATURES is set to, so every comparison (incl. trend baseline) uses identical dates.
    df = df.dropna(subset=EXTENDED_FEATURES + ["y"]).sort_values(["date", "asset_id"]).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------------------------------
class _Logit:
    """Standardised L2 logistic regression (sklearn), serialisable to plain JSON."""

    def __init__(self, C: float = DEFAULT_C):
        self.C = C
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_Logit":
        from sklearn.linear_model import LogisticRegression

        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ < 1e-9] = 1.0
        m = LogisticRegression(C=self.C, max_iter=2000)
        m.fit((X - self.mean_) / self.std_, y)
        self.coef_ = m.coef_[0]
        self.intercept_ = float(m.intercept_[0])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = ((X - self.mean_) / self.std_) @ self.coef_ + self.intercept_
        return 1.0 / (1.0 + np.exp(-z))

    def to_dict(self) -> Dict[str, Any]:
        return {"C": self.C, "features": FEATURES, "mean": self.mean_.tolist(), "std": self.std_.tolist(),
                "coef": self.coef_.tolist(), "intercept": self.intercept_}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "_Logit":
        m = cls(d.get("C", DEFAULT_C))
        m.mean_, m.std_ = np.array(d["mean"]), np.array(d["std"])
        m.coef_, m.intercept_ = np.array(d["coef"]), float(d["intercept"])
        return m


def decide(p_up: np.ndarray, margin: float = DECISION_MARGIN) -> np.ndarray:
    return np.where(p_up >= 0.5 + margin, 1, np.where(p_up <= 0.5 - margin, -1, 0))


# ---------------------------------------------------------------------------------------------------
# Walk-forward evaluation
# ---------------------------------------------------------------------------------------------------
def walk_forward(df: pd.DataFrame, C: float = DEFAULT_C, margin: float = DECISION_MARGIN) -> pd.DataFrame:
    """Quarterly expanding-window refits; returns the test rows with p_up and meta_dir attached."""
    starts = pd.date_range(df["date"].min(), df["date"].max(), freq=REFIT_EVERY)
    parts = []
    for i, s in enumerate(starts):
        e = starts[i + 1] if i + 1 < len(starts) else df["date"].max() + pd.Timedelta(days=1)
        train = df[df["date"] <= s - pd.Timedelta(days=EMBARGO_DAYS)]
        test = df[(df["date"] >= s) & (df["date"] < e)]
        if len(train) < MIN_TRAIN_ROWS or test.empty or train["y"].nunique() < 2:
            continue
        m = _Logit(C).fit(train[FEATURES].values, train["y"].values)
        p = m.predict_proba(test[FEATURES].values)
        parts.append(test.assign(p_up=p, meta_dir=decide(p, margin), fold_start=s))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _nonoverlap(df: pd.DataFrame, dir_col: str, h: int) -> Dict[str, int]:
    """Wins / trades summed over assets, averaged over phase offsets (one row per h rows per asset)."""
    wins, n = [], []
    for off in range(h):
        w = k = 0
        for _, g in df.groupby("asset_id"):
            s = g.iloc[off::h]
            s = s[s[dir_col] != 0]
            k += len(s)
            w += int((np.sign(s[dir_col]) == np.where(s["y"] == 1, 1, -1)).sum())
        wins.append(w)
        n.append(k)
    n_eff = int(round(np.mean(n)))
    acc = float(np.mean([w / k for w, k in zip(wins, n) if k])) if any(n) else float("nan")
    return {"n": n_eff, "acc": acc}


def _summary(df: pd.DataFrame, dir_col: str, h: int) -> Dict[str, Any]:
    r = _nonoverlap(df, dir_col, h)
    if not r["n"]:
        return {"accuracy_pct": None, "independent_trades": 0}
    ci = wilson_interval(round(r["acc"] * r["n"]), r["n"])
    return {"accuracy_pct": round(r["acc"] * 100, 1), "independent_trades": r["n"], "ci95": ci}


def evaluate(wf: pd.DataFrame, stride: int = STRIDE) -> Dict[str, Any]:
    h = max(HORIZON // stride, 1)
    wf = wf.assign(all_long=1, trend_dir=np.sign(wf["trend_200"]).replace(0, 1))
    variants = {
        "meta_model": "meta_dir",
        "knn_raw_vote": "raw_dir",
        "timesfm_alone": "tfm_dir",
        "trend_following": "trend_dir",
        "always_long": "all_long",
    }
    pooled = {k: _summary(wf, c, h) for k, c in variants.items()}
    per_asset = {}
    for aid, g in wf.groupby("asset_id"):
        per_asset[aid] = {k: _summary(g, c, h) for k, c in variants.items()}
    # Calibration: does P(up)=0.6 really come true ~60% of the time? (thinned to one row per h)
    thin = pd.concat([g.iloc[::h] for _, g in wf.groupby("asset_id")])
    bins = pd.cut(thin["p_up"], [0, 0.4, 0.45, 0.5, 0.55, 0.6, 1.0])
    calib = [{"p_up_bin": str(b), "n": int(len(g)), "observed_up_pct": round(g["y"].mean() * 100, 1),
              "mean_p_up_pct": round(g["p_up"].mean() * 100, 1)} for b, g in thin.groupby(bins, observed=True)]
    brier = float(((thin["p_up"] - thin["y"]) ** 2).mean())
    brier_base = float(((thin["y"].mean() - thin["y"]) ** 2).mean())
    return {
        "period": [wf["date"].min().strftime("%Y-%m-%d"), wf["date"].max().strftime("%Y-%m-%d")],
        "rows": int(len(wf)),
        "pooled": pooled,
        "per_asset": per_asset,
        "calibration": calib,
        "brier": round(brier, 4),
        "brier_constant_baseline": round(brier_base, 4),
        "beats_always_long": bool(
            pooled["meta_model"]["accuracy_pct"] is not None
            and pooled["meta_model"]["ci95"]["low"] > pooled["always_long"]["accuracy_pct"]
        ),
    }


# ---------------------------------------------------------------------------------------------------
# Live use
# ---------------------------------------------------------------------------------------------------
def fit_final(df: pd.DataFrame, C: float = DEFAULT_C, report: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    m = _Logit(C).fit(df[FEATURES].values, df["y"].values)
    payload = {**m.to_dict(), "decision_margin": DECISION_MARGIN, "tfm_context": TFM_CONTEXT,
               "trained_through": df["date"].max().strftime("%Y-%m-%d"), "rows": int(len(df)),
               "walk_forward": (report or {}).get("pooled"),
               "beats_always_long": (report or {}).get("beats_always_long", False)}
    MODEL_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def load_model(path: Path = MODEL_PATH) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        logger.warning(f"meta_model.json unreadable: {e}")
        return None


def live_features(asset_id: str, knn: Dict[str, Any], tfm: Optional[Dict[str, Any]], data_dir: Optional[Path] = None) -> Optional[Dict[str, float]]:
    """
    Features for today from the live signal. `knn` needs raw_dir (+1/-1/0), confidence (0..1), regime;
    optional coherence and pred_cum_return. `tfm` is the TimesFM bridge forecast dict (may be None).
    """
    px = _price_features(load_closes(asset_id, data_dir)).iloc[-1]
    if px.isna().any():
        return None
    raw_dir = float(knn.get("raw_dir", 0))
    conf = float(knn.get("confidence", 0.0))
    regime = int(knn.get("regime", 1))
    f = {
        "knn_vote": raw_dir * conf,
        "knn_coh": raw_dir * float(knn.get("coherence", 0.0)),
        "knn_pred_z": 0.0,
        "regime_2": float(regime == 2),
        "regime_3": float(regime == 3),
        "trend_200": float(px["trend_200"]),
        "mom_63": float(px["mom_63"]),
        "vol_21": float(px["vol_21"]),
        "base_up": float(px["base_up"]),
        "tfm_z": 0.0,
        "tfm_dir": 0.0,
    }
    if knn.get("pred_cum_return") is not None:
        dv = max(f["vol_21"] / math.sqrt(252), 1e-4)
        f["knn_pred_z"] = float(np.clip(float(knn["pred_cum_return"]) / (dv * math.sqrt(HORIZON)), -5, 5))
    f["knn_x_r3"] = f["knn_vote"] * f["regime_3"]
    if tfm and tfm.get("status") == "SUCCESS":
        ret = float(tfm.get("predicted_return_pct", 0.0))
        spread = abs(float(tfm.get("upper_bound_return_pct", ret)) - float(tfm.get("lower_bound_return_pct", ret)))
        f["tfm_z"] = float(np.clip(ret / max(spread, 0.25), -3, 3))
        f["tfm_dir"] = float(np.sign(ret))
    return f


def predict_live(asset_id: str, knn: Dict[str, Any], tfm: Optional[Dict[str, Any]], data_dir: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    model = load_model()
    if not model:
        return None
    f = live_features(asset_id, knn, tfm, data_dir)
    if f is None:
        return None
    m = _Logit.from_dict(model)
    x = np.array([[f[k] for k in model["features"]]])
    p = float(m.predict_proba(x)[0])
    d = int(decide(np.array([p]), model.get("decision_margin", DECISION_MARGIN))[0])
    return {
        "p_up": round(p, 4),
        "direction": {1: "LONG", -1: "SHORT", 0: "ABSTAIN"}[d],
        "p_win_long": round(p, 4),
        "p_win_short": round(1 - p, 4),
        "validated": bool(model.get("beats_always_long")),
        "trained_through": model.get("trained_through"),
    }


def main(argv: List[str]) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    df = build_dataset()
    if df.empty:
        raise SystemExit("No data: run `python -m core.timesfm_backtest` first.")
    wf = walk_forward(df)
    if wf.empty:
        raise SystemExit(f"Only {len(df)} usable rows (need > {MIN_TRAIN_ROWS} before the first test quarter); "
                         "meta-model left unchanged.")
    rep = evaluate(wf)
    REPORT_PATH.write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    fit_final(df, report=rep)
    p = rep["pooled"]
    fmt = lambda k: f"{p[k]['accuracy_pct']}% (n={p[k]['independent_trades']})"  # noqa: E731
    print(f"Walk-forward {rep['period'][0]}..{rep['period'][1]}, {rep['rows']} rows, all assets pooled:")
    for k in p:
        print(f"  {k:18} {fmt(k)}")
    print(f"  Brier {rep['brier']} vs constant {rep['brier_constant_baseline']} | beats always-long: {rep['beats_always_long']}")
    for aid, r in rep["per_asset"].items():
        print(f"  {aid:8} meta {r['meta_model']['accuracy_pct']}% | always-long {r['always_long']['accuracy_pct']}% | "
              f"KNN {r['knn_raw_vote']['accuracy_pct']}% | TimesFM {r['timesfm_alone']['accuracy_pct']}% | "
              f"trend {r['trend_following']['accuracy_pct']}%")


if __name__ == "__main__":
    main(sys.argv[1:])
