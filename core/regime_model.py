"""
Market-context regime model: P(asset is up 21 days later | cross-asset market context).

Why this exists (see core/market_context.py): the price-derived KNN features carry almost no honest
21-day directional information, but volatility / credit / curve / dollar / rotation context does, a little.
One small L2 logistic regression is shared by all assets (each has its own intercept) so it has ~45k rows
instead of a few hundred. Its output is NOT a direction call. It answers "is this a good environment to
be long this asset?" and is used two ways:

  * FAVORABLE  = today's P(up) is in the asset's own top 30% of past predictions;
  * conviction = FAVORABLE and the KNN also votes LONG (measured on the real KNN out-of-sample exports).

Everything reported is walk-forward: refit every January on rows whose 21-day outcome was known
(32-day embargo), predict the next year, and pick each asset's threshold only from EARLIER predictions.
Shorts are deliberately not offered: the model's low-probability calls were right only 40-50% of the time.

    python -m core.regime_model        # evaluate walk-forward, write report, fit live model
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

from core import market_context  # noqa: E402
from core.timesfm_backtest import ASSETS, load_closes  # noqa: E402
from core.validation import HORIZON, MATLAB_DATA_DIR, load_predictions, wilson_interval  # noqa: E402

logger = logging.getLogger("OmniKNN-RegimeModel")

MODEL_PATH = MATLAB_DATA_DIR / "regime_model.json"
REPORT_PATH = MATLAB_DATA_DIR / "regime_model_report.json"
DATA_START = "2003-01-01"
FIRST_TEST_YEAR = 2013
EMBARGO_DAYS = 32                 # > 21 trading days, so no training label overlaps a test row
C_REG = 0.02
FAVORABLE_Q = 0.70                # threshold = this quantile of the asset's own EARLIER predictions
MIN_PAST_PREDS = 250
N_QUANTILES = 200
MIN_TIER_TRADES = 30              # below this many independent trades a tier is reported but not trusted


# ---------------------------------------------------------------------------------------------------
# Model (JSON-serialisable: quantile-normal transform + logistic regression)
# ---------------------------------------------------------------------------------------------------
class _RegimeLogit:
    def __init__(self, features: Sequence[str], assets: Sequence[str], C: float = C_REG):
        self.features, self.assets, self.C = list(features), list(assets), C
        self.quantiles_: Optional[np.ndarray] = None
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0

    def _design(self, ctx: np.ndarray, asset_ids: Sequence[str]) -> np.ndarray:
        from scipy.special import ndtri

        u = np.zeros_like(ctx, dtype=float)
        for j in range(ctx.shape[1]):
            col = ctx[:, j]
            ok = np.isfinite(col)
            z = np.zeros(len(col))
            if ok.any():
                z[ok] = ndtri(np.clip(np.interp(col[ok], self.quantiles_[j], np.linspace(0, 1, N_QUANTILES + 1)), 1e-3, 1 - 1e-3))
            u[:, j] = z  # unknown (NaN) -> 0, i.e. the median
        dummies = np.array([[1.0 if a == k else 0.0 for k in self.assets] for a in asset_ids])
        return np.hstack([u, dummies])

    def fit(self, ctx: np.ndarray, asset_ids: Sequence[str], y: np.ndarray) -> "_RegimeLogit":
        from sklearn.linear_model import LogisticRegression

        self.quantiles_ = np.array([np.nanquantile(ctx[:, j], np.linspace(0, 1, N_QUANTILES + 1))
                                    if np.isfinite(ctx[:, j]).any() else np.zeros(N_QUANTILES + 1)
                                    for j in range(ctx.shape[1])])
        m = LogisticRegression(C=self.C, max_iter=3000)
        m.fit(self._design(ctx, asset_ids), y)
        self.coef_, self.intercept_ = m.coef_[0], float(m.intercept_[0])
        return self

    def predict_proba(self, ctx: np.ndarray, asset_ids: Sequence[str]) -> np.ndarray:
        z = self._design(ctx, asset_ids) @ self.coef_ + self.intercept_
        return 1.0 / (1.0 + np.exp(-z))

    def to_dict(self) -> Dict[str, Any]:
        return {"C": self.C, "features": self.features, "assets": self.assets,
                "quantiles": self.quantiles_.tolist(), "coef": self.coef_.tolist(), "intercept": self.intercept_}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "_RegimeLogit":
        m = cls(d["features"], d["assets"], d.get("C", C_REG))
        m.quantiles_, m.coef_, m.intercept_ = np.array(d["quantiles"]), np.array(d["coef"]), float(d["intercept"])
        return m


# ---------------------------------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------------------------------
def build_dataset(assets: Sequence[str] = ASSETS, panel: Optional[pd.DataFrame] = None,
                  data_dir: Optional[Path] = None) -> pd.DataFrame:
    """One row per (asset, bar): context features as of that date, 21-bar forward direction label."""
    panel = panel if panel is not None else market_context.load_panel(refresh=False)
    if panel is None:
        return pd.DataFrame()
    ctx = panel.rename_axis("date").reset_index().sort_values("date")
    frames = []
    for aid in assets:
        try:
            closes = load_closes(aid, data_dir)
        except Exception as e:
            logger.warning(f"{aid}: no price history ({e}); skipped")
            continue
        closes = closes[closes.index >= DATA_START]
        fwd = closes.shift(-HORIZON) / closes - 1.0
        d = pd.DataFrame({"date": closes.index, "fwd": fwd.values, "asset_id": aid})
        frames.append(d)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True).sort_values("date")
    df = pd.merge_asof(df, ctx, on="date", direction="backward", tolerance=pd.Timedelta(days=7))
    df = df[df["fwd"].notna() & (df["fwd"] != 0)].copy()
    df["y"] = (df["fwd"] > 0).astype(int)
    return df.sort_values(["date", "asset_id"]).reset_index(drop=True)


def walk_forward(df: pd.DataFrame, assets: Sequence[str] = ASSETS, first_year: int = FIRST_TEST_YEAR) -> pd.DataFrame:
    """Yearly expanding-window refits; returns the test rows with p_up attached."""
    feats = market_context.FEATURES
    parts = []
    for year in range(first_year, int(df["date"].dt.year.max()) + 1):
        t0, t1 = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year + 1}-01-01")
        train = df[df["date"] <= t0 - pd.Timedelta(days=EMBARGO_DAYS)]
        test = df[(df["date"] >= t0) & (df["date"] < t1)]
        if len(train) < 5000 or test.empty:
            continue
        m = _RegimeLogit(feats, assets).fit(train[feats].values, train["asset_id"].values, train["y"].values)
        parts.append(test.assign(p_up=m.predict_proba(test[feats].values, test["asset_id"].values)))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def add_favorable(wf: pd.DataFrame, q: float = FAVORABLE_Q, min_past: int = MIN_PAST_PREDS) -> pd.DataFrame:
    """Per-asset threshold from that asset's EARLIER predictions only (32-day embargo). NaN = not enough history yet."""
    out = []
    for aid, g in wf.groupby("asset_id"):
        g = g.sort_values("date").copy()
        dates = g["date"].values
        p = g["p_up"].values
        cut = np.searchsorted(dates, dates - np.timedelta64(EMBARGO_DAYS, "D"), side="right")
        thr = np.full(len(g), np.nan)
        for i in range(len(g)):
            if cut[i] >= min_past:
                thr[i] = np.quantile(p[: cut[i]], q)
        g["thr"] = thr
        out.append(g)
    res = pd.concat(out, ignore_index=True)
    res["favorable"] = (res["p_up"] >= res["thr"]) & res["thr"].notna()
    return res.dropna(subset=["thr"])


# ---------------------------------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------------------------------
def _tier(m: pd.DataFrame) -> Dict[str, Any]:
    """Up-rate of a set of long entries; overlapping daily rows count as rows/21 independent trades."""
    n = int(len(m))
    if n == 0:
        return {"rows": 0, "independent_trades": 0}
    eff = max(n / HORIZON, 1.0)
    up = float(m["y"].mean())
    return {"rows": n, "independent_trades": int(round(eff)), "up_rate_pct": round(up * 100, 1),
            "ci95": wilson_interval(round(up * eff), max(int(round(eff)), 1))}


def evaluate(wf: pd.DataFrame, data_dir: Optional[Path] = None) -> Dict[str, Any]:
    from sklearn.metrics import roc_auc_score

    years = [(y, roc_auc_score(g["y"], g["p_up"])) for y, g in wf.groupby(wf["date"].dt.year) if g["y"].nunique() > 1]
    scored = add_favorable(wf)
    # KNN production exports (real engine, ~2018 onward) joined on date: what does the KNN add?
    knn_frames = []
    for aid in sorted(scored["asset_id"].unique()):
        k = load_predictions(aid, data_dir)
        if k is None or k.empty:
            continue
        knn_frames.append(k[["date", "raw_dir", "active_dir"]].assign(asset_id=aid))
    if knn_frames:
        knn = pd.concat(knn_frames, ignore_index=True)
        joined = scored.merge(knn, on=["date", "asset_id"], how="left")
    else:
        joined = scored.assign(raw_dir=np.nan, active_dir=np.nan)
    has_knn = joined[joined["raw_dir"].notna()]

    def tiers(d: pd.DataFrame, with_knn: bool) -> Dict[str, Any]:
        t = {"base_rate": _tier(d), "favorable": _tier(d[d["favorable"]])}
        if with_knn:
            t["knn_long"] = _tier(d[d["raw_dir"] == 1])
            t["favorable_and_knn_long"] = _tier(d[d["favorable"] & (d["raw_dir"] == 1)])
            t["favorable_and_knn_active_long"] = _tier(d[d["favorable"] & (d["active_dir"] == 1)])
        return t

    per_asset = {aid: tiers(g, True) for aid, g in has_knn.groupby("asset_id")}
    span_years = max((scored["date"].max() - scored["date"].min()).days / 365.25, 1e-9)
    pooled_ctx = tiers(scored, False)
    pooled_knn = tiers(has_knn, True)
    fav = pooled_ctx["favorable"]
    base = pooled_ctx["base_rate"]
    return {
        "period": [scored["date"].min().strftime("%Y-%m-%d"), scored["date"].max().strftime("%Y-%m-%d")],
        "rows": int(len(scored)),
        "auc_pooled": round(float(roc_auc_score(wf["y"], wf["p_up"])), 4),
        "auc_by_year": {int(y): round(float(a), 3) for y, a in years},
        "years_above_0_5": f"{sum(a > 0.5 for _, a in years)}/{len(years)}",
        "pooled_context_only": pooled_ctx,
        "pooled_with_knn": pooled_knn,
        "knn_period": [has_knn["date"].min().strftime("%Y-%m-%d"), has_knn["date"].max().strftime("%Y-%m-%d")] if len(has_knn) else None,
        "per_asset": per_asset,
        "favorable_trades_per_month_per_asset": round(fav["independent_trades"] / span_years / 12 / max(scored["asset_id"].nunique(), 1), 2),
        "beats_base_rate": bool(fav.get("ci95") and fav["ci95"]["low"] > base["up_rate_pct"]),
        "note": ("Walk-forward: model refit each January on rows with known outcomes (32-day embargo); each asset's "
                 "FAVORABLE threshold is the 70th percentile of its own EARLIER predictions. Independent trades = "
                 "daily rows / 21. The KNN tiers use the real MATLAB out-of-sample exports, whose feature selection "
                 "saw the full history, so they are slightly optimistic. Long-only: low-probability calls did not "
                 "predict falls reliably."),
    }


# ---------------------------------------------------------------------------------------------------
# Live use
# ---------------------------------------------------------------------------------------------------
def fit_final(df: pd.DataFrame, wf_scored: pd.DataFrame, report: Dict[str, Any]) -> Dict[str, Any]:
    feats = market_context.FEATURES
    m = _RegimeLogit(feats, ASSETS).fit(df[feats].values, df["asset_id"].values, df["y"].values)
    thr = {aid: float(np.quantile(g["p_up"], FAVORABLE_Q)) for aid, g in wf_scored.groupby("asset_id")}
    payload = {**m.to_dict(), "favorable_threshold": thr, "favorable_quantile": FAVORABLE_Q,
               "pooled_threshold": float(np.quantile(wf_scored["p_up"], FAVORABLE_Q)),
               "trained_through": df["date"].max().strftime("%Y-%m-%d"), "rows": int(len(df))}
    MODEL_PATH.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def load_model(path: Path = MODEL_PATH) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    except Exception as e:
        logger.warning(f"regime_model.json unreadable: {e}")
        return None


def load_report(path: Path = REPORT_PATH) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    except Exception:
        return None


def _stats_for(report: Dict[str, Any], asset_id: str, key: str) -> Optional[Dict[str, Any]]:
    """Tier stats for this asset if it has enough independent trades, otherwise the pooled figure."""
    a = ((report.get("per_asset") or {}).get(asset_id) or {}).get(key)
    if a and a.get("independent_trades", 0) >= MIN_TIER_TRADES:
        return {**a, "scope": asset_id}
    p = (report.get("pooled_with_knn") or {}).get(key)
    return {**p, "scope": "all assets"} if p and p.get("independent_trades") else None


def predict_live(asset_id: str, knn_direction: int = 0, knn_active: bool = False,
                 refresh_panel: bool = True) -> Optional[Dict[str, Any]]:
    """
    Today's market-context view for one asset. `knn_direction` is +1/-1/0 (raw KNN vote), `knn_active`
    whether the KNN's own abstention gates let it trade. None when no model / panel exists yet.
    """
    model, report = load_model(), load_report()
    if not model or not report:
        return None
    panel = market_context.load_panel(refresh=refresh_panel)
    if panel is None or panel.empty:
        return None
    row = panel.iloc[-1]
    aid = asset_id.strip().upper()
    m = _RegimeLogit.from_dict(model)
    ctx = np.array([[float(row.get(f, np.nan)) for f in model["features"]]])
    p = float(m.predict_proba(ctx, [aid])[0])
    thr = float((model.get("favorable_threshold") or {}).get(aid, model["pooled_threshold"]))
    favorable = p >= thr
    knn_long = int(knn_direction) == 1
    if favorable and knn_long and knn_active:
        tier, key = "HIGH", "favorable_and_knn_active_long"
    elif favorable and knn_long:
        tier, key = "HIGH", "favorable_and_knn_long"
    elif favorable:
        tier, key = "CONTEXT_ONLY", "favorable"
    else:
        tier, key = "NONE", "base_rate"
    stats = _stats_for(report, aid, key) or _stats_for(report, aid, "base_rate")
    base = _stats_for(report, aid, "base_rate")
    return {
        "p_up_context": round(p, 4),
        "favorable_threshold": round(thr, 4),
        "context": "FAVORABLE" if favorable else "NEUTRAL",
        "tier": tier,
        "historical_up_rate_pct": stats.get("up_rate_pct") if stats else None,
        "historical_ci95": stats.get("ci95") if stats else None,
        "historical_independent_trades": stats.get("independent_trades") if stats else None,
        "historical_scope": stats.get("scope") if stats else None,
        "base_rate_pct": base.get("up_rate_pct") if base else None,
        "panel_date": panel.index.max().strftime("%Y-%m-%d"),
        "trained_through": model.get("trained_through"),
        "beats_base_rate": bool(report.get("beats_base_rate")),
        "note": "Odds that this asset is up 21 days from now given market context; not a guarantee, long-side only.",
    }


def main(argv: List[str]) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    panel = market_context.load_panel(refresh=True)
    if panel is None:
        raise SystemExit("No market-context panel (no network and no cache).")
    df = build_dataset(panel=panel)
    if df.empty:
        raise SystemExit("No price history found for any asset.")
    wf = walk_forward(df)
    if wf.empty:
        raise SystemExit("Not enough history for the walk-forward evaluation; regime model left unchanged.")
    report = evaluate(wf)
    REPORT_PATH.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    fit_final(df, add_favorable(wf), report)
    print(f"Walk-forward {report['period'][0]}..{report['period'][1]}: AUC {report['auc_pooled']} "
          f"(years above 0.5: {report['years_above_0_5']})")
    for k, v in report["pooled_context_only"].items():
        print(f"  context {k:24} {v.get('up_rate_pct')}% over ~{v.get('independent_trades')} trades {v.get('ci95', '')}")
    for k, v in report["pooled_with_knn"].items():
        print(f"  +KNN    {k:24} {v.get('up_rate_pct')}% over ~{v.get('independent_trades')} trades {v.get('ci95', '')}")


if __name__ == "__main__":
    main(sys.argv[1:])
