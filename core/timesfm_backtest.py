"""
Walk-forward backtest of the TimesFM 3.0 forecasts that the live signal blends with the MATLAB KNN.

Until now TimesFM was only ever used live: the 70/30 return blend, the 1.15x / 0.70x / 0.50x confidence
multipliers and the "contrarian short" filter were hand-set and never checked against history. This
module replays TimesFM on every `stride`-th bar of the same dates the KNN backtest exported
(`<ASSET>_oos_predictions.csv`), giving it ONLY the closes up to that bar, and stores the forecasts in
`<ASSET>_timesfm_oos.csv`. `score_asset` then compares, on identical dates and non-overlapping windows:

    TimesFM alone | KNN walk-forward alone | KNN only when TimesFM agrees | always long

Caveat printed with every result: TimesFM was pretrained on large public corpora that very likely
include these price series, so accuracy on dates before its training cutoff is optimistic. The
per-year breakdown is there so that a suspicious jump in older years is visible.

Run (GPU, no MATLAB/parpool involved; resumable, one asset at a time):
    python -m core.timesfm_backtest            # all assets
    python -m core.timesfm_backtest GOLD ETH   # selected assets
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.validation import HORIZON, MATLAB_DATA_DIR, load_predictions, non_overlapping_accuracy, walk_forward_validation  # noqa: E402

logger = logging.getLogger("OmniKNN-TimesFM-Backtest")

CONTEXTS = (128, 512)     # 128 = what the live bridge uses today; 512 = longer context for comparison
STRIDE = 3                # forecast every 3rd bar -> 7 independent phase offsets per 21-day horizon
BATCH = 64
ASSETS = ["BTC", "ETH", "GOLD", "GOOGL", "JPY_USD", "NVDA", "SP500", "BRK_B", "WTOIL", "US10Y", "EUR_USD", "COPPER", "NIKKEI"]


def tfm_oos_path(asset_id: str, data_dir: Optional[Path] = None) -> Path:
    return Path(data_dir or MATLAB_DATA_DIR) / f"{asset_id.strip().upper()}_timesfm_oos.csv"


def parse_dates(col: pd.Series) -> pd.Series:
    """Dates from the price CSVs: '2024-01-31 00:00:00+00:00' (yfinance) or '31-Jan-2024' (BTCUSDT)."""
    s = col.astype(str).str.strip()
    iso = pd.to_datetime(s.str[:10], format="%Y-%m-%d", errors="coerce")
    dmy = pd.to_datetime(s, format="%d-%b-%Y", errors="coerce")
    return iso.fillna(dmy)


def load_closes(asset_id: str, data_dir: Optional[Path] = None) -> pd.Series:
    """Daily closes indexed by date, from the same CSV the MATLAB backtest reads."""
    d = Path(data_dir or MATLAB_DATA_DIR)
    aid = asset_id.strip().upper()
    path = d / f"{aid}_1d.csv"
    if aid in ("BTC", "BTCUSDT") and (d / "BTCUSDT_1d.csv").exists():
        path = d / "BTCUSDT_1d.csv"
    df = pd.read_csv(path)
    idx = parse_dates(df.iloc[:, 0])
    s = pd.Series(df["Close"].astype(float).values, index=idx)
    s = s[~s.index.isna()]
    return s[~s.index.duplicated(keep="last")].sort_index()


def _to_np(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=float)


def run_asset(
    asset_id: str,
    forecaster: Any,
    contexts: Iterable[int] = CONTEXTS,
    stride: int = STRIDE,
    data_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Forecast every `stride`-th KNN OOS date with each context length. Resumable: dates already in the
    output file are skipped, and progress is flushed to disk after every batch.
    """
    aid = asset_id.strip().upper()
    knn = load_predictions(aid, data_dir)
    if knn is None or knn.empty:
        raise FileNotFoundError(f"No {aid}_oos_predictions.csv; run backtest_knn for {aid} first.")
    closes = load_closes(aid, data_dir)
    pos = pd.Series(np.arange(len(closes)), index=closes.index)
    dates = knn["date"].iloc[::stride]
    dates = dates[dates.isin(closes.index)]

    out_path = tfm_oos_path(aid, data_dir)
    done = pd.read_csv(out_path, parse_dates=["date"]) if out_path.exists() else pd.DataFrame()
    rows: List[Dict[str, Any]] = done.to_dict("records") if not done.empty else []
    done_keys = {(pd.Timestamp(r["date"]), int(r["context"])) for r in rows}

    px = closes.values
    for ctx in contexts:
        todo = [d for d in dates if (d, ctx) not in done_keys and pos[d] + 1 >= min(ctx, 64)]
        logger.info(f"{aid} ctx={ctx}: {len(todo)} forecasts to run ({len(dates)} dates, stride {stride})")
        t0 = time.time()
        for b in range(0, len(todo), BATCH):
            chunk = todo[b : b + BATCH]
            ctxs = [px[max(0, pos[d] + 1 - ctx) : pos[d] + 1] for d in chunk]
            for d, c, res in zip(chunk, ctxs, forecaster.predict_batch(ctxs, horizon=HORIZON, return_quantiles=True)):
                entry = float(c[-1])
                fc = _to_np(res.forecast).flatten()
                q = _to_np(res.quantiles) if getattr(res, "quantiles", None) is not None else None
                row = {"date": d, "context": ctx, "entry": entry,
                       "tfm_ret_pct": (fc[HORIZON - 1] / entry - 1) * 100}
                if q is not None and q.ndim == 2 and q.shape[1] >= 9:
                    row["tfm_q10_pct"] = (q[HORIZON - 1, 0] / entry - 1) * 100
                    row["tfm_q50_pct"] = (q[HORIZON - 1, 4] / entry - 1) * 100
                    row["tfm_q90_pct"] = (q[HORIZON - 1, 8] / entry - 1) * 100
                rows.append(row)
            pd.DataFrame(rows).to_csv(out_path, index=False)
            n_done = min(b + BATCH, len(todo))
            rate = n_done / max(time.time() - t0, 1e-6)
            logger.info(f"  {aid} ctx={ctx}: {n_done}/{len(todo)} ({rate:.1f}/s, ~{(len(todo) - n_done) / max(rate, 1e-6) / 60:.1f} min left)")
    return pd.DataFrame(rows)


def load_joined(asset_id: str, context: int, data_dir: Optional[Path] = None) -> Optional[pd.DataFrame]:
    """KNN OOS rows (with walk-forward decisions) joined to the TimesFM forecasts of one context length."""
    aid = asset_id.strip().upper()
    path = tfm_oos_path(aid, data_dir)
    knn = load_predictions(aid, data_dir)
    if knn is None or not path.exists():
        return None
    tfm = pd.read_csv(path, parse_dates=["date"])
    tfm = tfm[tfm["context"] == context].drop(columns=["context"])
    wf = walk_forward_validation(knn, return_frame=True)
    frame = wf.get("frame")
    if frame is None:
        return None
    j = frame.merge(tfm, on="date", how="inner").sort_values("date").reset_index(drop=True)
    j["tfm_dir"] = np.sign(j["tfm_ret_pct"]).astype(int)
    return j


def _acc(df: pd.DataFrame, col: str, h: int) -> Dict[str, Any]:
    r = non_overlapping_accuracy(df, col, horizon=h)
    if not r.get("available"):
        return {"accuracy_pct": None, "independent_trades": 0}
    return {"accuracy_pct": r["accuracy_pct"], "independent_trades": r["independent_trades"], "ci95": r["ci95"]}


def score_asset(asset_id: str, context: int = 128, stride: int = STRIDE, data_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Accuracy of each variant on identical walk-forward dates; one row per `stride` bars, so the
    non-overlapping step is HORIZON // stride rows."""
    j = load_joined(asset_id, context, data_dir)
    if j is None or j.empty:
        return {"available": False, "asset_id": asset_id.upper(), "reason": "run core.timesfm_backtest first"}
    h = max(HORIZON // stride, 1)
    agree = np.where((j["wf_dir"] != 0) & (j["wf_dir"] == j["tfm_dir"]), j["wf_dir"], 0)
    veto_short = np.where((j["wf_dir"] == -1) & (j["tfm_dir"] == 1), 0, j["wf_dir"])  # live "contrarian short" rule
    j = j.assign(knn_agree=agree, knn_veto_short=veto_short, all_long=1)
    by_year = []
    for yr, g in j.groupby(j["date"].dt.year):
        a = _acc(g, "tfm_dir", h)
        if a["independent_trades"] >= 5:
            by_year.append({"year": int(yr), "tfm_accuracy_pct": a["accuracy_pct"],
                            "always_long_pct": _acc(g, "all_long", h)["accuracy_pct"], "n": a["independent_trades"]})
    return {
        "available": True,
        "asset_id": asset_id.upper(),
        "context": context,
        "period": [j["date"].min().strftime("%Y-%m-%d"), j["date"].max().strftime("%Y-%m-%d")],
        "always_long": _acc(j, "all_long", h),
        "timesfm_alone": _acc(j, "tfm_dir", h),
        "knn_walk_forward": _acc(j, "wf_dir", h),
        "knn_only_when_timesfm_agrees": _acc(j, "knn_agree", h),
        "knn_with_live_short_veto": _acc(j, "knn_veto_short", h),
        "by_year": by_year,
        "caveat": "TimesFM pretraining likely includes these series: older years are optimistic.",
    }


def main(argv: List[str]) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    from core.timesfm_engine import timesfm_engine

    forecaster = timesfm_engine._get_forecaster()
    if forecaster is None:
        raise SystemExit("TimesFM is not available (check torch/CUDA and the local weights cache).")
    for aid in [a.upper() for a in argv] or ASSETS:
        run_asset(aid, forecaster)
    for aid in [a.upper() for a in argv] or ASSETS:
        for ctx in CONTEXTS:
            r = score_asset(aid, ctx)
            if r.get("available"):
                f = lambda k: f"{r[k]['accuracy_pct']}% (n={r[k]['independent_trades']})"  # noqa: E731
                logger.info(f"{aid} ctx={ctx}: always-long {f('always_long')} | TimesFM {f('timesfm_alone')} | "
                            f"KNN {f('knn_walk_forward')} | KNN+agree {f('knn_only_when_timesfm_agrees')} | "
                            f"KNN+short-veto {f('knn_with_live_short_veto')}")


if __name__ == "__main__":
    main(sys.argv[1:])
