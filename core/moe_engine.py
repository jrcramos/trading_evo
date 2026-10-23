"""
Live reading of the mixture-of-experts analog forecaster: a calibrated 5-95% range for the next 21 bars (and the path inside it)
plus the analogs the trust network relied on. Built once per data version for every asset (the pooled analog library needs every
asset's history anyway), cached in memory and on disk.

What it is: a RANGE engine (out-of-time scores in matlab_engine/data/moe_report.json, rewritten by every retrain). It can be the range of the
forecast fan: before every MATLAB run `write_range_override` writes `matlab_engine/data/<ASSET>_range_override.json`, MATLAB's
future_forecast_knn.m swaps the fan's P5 / P25 / P75 / P95 for it (the KNN's own median and mean paths, i.e. the direction call and the
take-profit, are untouched), and trade_signal.m then derives the stop-loss and the "Forecast Range" line from it.
If the models or the data are missing, or the bar does not match MATLAB's, no override is used and the KNN band stays. The KNN band is kept in
the signal as knn_predicted_p5..p95 and every reading is logged to the forward ledger next to it.

Files (written by `python -m core.moe_train`): models/moe/meta.json + models/moe/nets.pt, matlab_engine/data/moe_report.json.
"""

from __future__ import annotations

import io
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from core import moe_data as md

logger = logging.getLogger("OmniKNN-MoE")

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT_DIR / "models" / "moe"
REPORT_PATH = md.DATA_DIR / "moe_report.json"
CACHE_PATH = md.DATA_DIR / "moe_readings.json"
MAX_AGE_DAYS = 400
BAND_TAUS = {"p5": 0, "p25": 4, "p50": 9, "p75": 14, "p95": 18}      # indices on the 19-level grid 0.05 .. 0.95
REGIME_NAMES = {0: "LOW", 1: "MEDIUM", 2: "HIGH"}
_LOCK = threading.RLock()


def regime_name(p: Optional[float]) -> str:
    if p is None or not np.isfinite(p):
        return "n/a"
    return REGIME_NAMES[0 if p < 1 / 3 else (2 if p >= 2 / 3 else 1)]


def path_quantiles(curve: np.ndarray, taus_idx: Sequence[int] = tuple(BAND_TAUS.values())) -> np.ndarray:
    """curve [4, 19] z quantiles at horizons 5/10/15/21 -> [len(taus_idx), 21] z at every bar 1..21.
    Interpolates z / sqrt(h) linearly in h between the anchors (constant before the first), so the band grows like a diffusion."""
    hs = np.array(md.H_GRID, dtype=float)
    out = np.zeros((len(taus_idx), md.HORIZON))
    steps = np.arange(1, md.HORIZON + 1, dtype=float)
    for k, ti in enumerate(taus_idx):
        u = curve[:, ti] / np.sqrt(hs)
        out[k] = np.interp(steps, hs, u) * np.sqrt(steps)
    return out


def prob_up(curve21: np.ndarray) -> float:
    """P(return > 0) read off the 19-level curve (clipped to the 0.05 .. 0.95 grid, so it never says 0 or 1)."""
    taus = np.linspace(0.05, 0.95, 19)
    return float(1.0 - np.interp(0.0, curve21, taus))


_STAT_MEMO: Dict[Any, str] = {}


def _csv_path(a: str) -> Path:
    if a == "BTC" and (md.DATA_DIR / "BTCUSDT_1d.csv").exists():
        return md.DATA_DIR / "BTCUSDT_1d.csv"
    return md.DATA_DIR / f"{a}_1d.csv"


def _closed_bar_tag(a: str) -> str:
    """'date:close' of the asset's newest CLOSED bar, read from the tail of its CSV (the app rewrites the file whenever the live price moves,
    which must not invalidate readings that only depend on closed bars). Memoised on the file's stat."""
    p = _csv_path(a)
    try:
        st = p.stat()
    except OSError:
        return "-"
    key = (str(p), st.st_mtime_ns, st.st_size, pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d"))
    if key in _STAT_MEMO:
        return _STAT_MEMO[key]
    try:
        with open(p, "rb") as f:
            header = f.readline().decode("utf-8", errors="replace")
            f.seek(max(st.st_size - 16384, 0))
            tail = f.read().decode("utf-8", errors="replace").splitlines()
        rows = tail[1:] if st.st_size > 16384 else tail[1:]
        df = pd.read_csv(io.StringIO(header + "\n".join(rows)))
        idx = md._parse_dates(df.iloc[:, 0])
        out = pd.DataFrame({c.lower(): pd.to_numeric(df[c], errors="coerce").values for c in ("Open", "High", "Low", "Close", "Volume")}, index=idx)
        out = out[~out.index.isna()]
        if len(out) and md._is_forming(out, a):
            out = out.iloc[:-1]
        tag = f"{out.index[-1].date()}:{float(out['close'].iloc[-1]):.6f}" if len(out) else "-"
    except Exception:
        tag = f"{st.st_mtime_ns}:{st.st_size}"           # unreadable tail: fall back to the file stat
    if len(_STAT_MEMO) > 64:
        _STAT_MEMO.clear()
    _STAT_MEMO[key] = tag
    return tag


def _signature() -> str:
    """What a reading depends on: every asset's newest closed bar, the market-context file and the trained models."""
    parts = [f"{a}:{_closed_bar_tag(a)}" for a in md.ASSETS]
    for p in (md.CONTEXT_PATH, MODEL_DIR / "meta.json"):
        try:
            parts.append(f"{p.name}:{p.stat().st_mtime_ns}")
        except OSError:
            parts.append(f"{p.name}:-")
    return "|".join(parts)


class MoEEngine:
    def __init__(self, model_dir: Optional[Path] = None):
        self.dir = Path(model_dir) if model_dir else MODEL_DIR
        self._moe = None
        self._moe_mtime: Optional[float] = None
        self._readings: Optional[Dict[str, Any]] = None
        self._sig: Optional[str] = None

    # ------------------------------------------------------------------
    def available(self) -> bool:
        return (self.dir / "meta.json").exists() and (self.dir / "nets.pt").exists()

    def _load(self) -> bool:
        if not self.available():
            return False
        mt = (self.dir / "meta.json").stat().st_mtime
        if self._moe is not None and self._moe_mtime == mt:
            return True
        try:
            from core import moe_train

            self._moe = moe_train.load_moe(self.dir)
            self._moe_mtime = mt
            self._readings = None
            return self._moe is not None
        except Exception as e:
            logger.warning(f"Mixture of experts unavailable: {e}")
            self._moe = None
            return False

    def report(self) -> Dict[str, Any]:
        try:
            return json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}

    # ------------------------------------------------------------------
    def compute_all(self, assets: Optional[List[str]] = None) -> Dict[str, Any]:
        """Readings for every asset that has a valid latest closed bar (builds the pooled library: a few seconds)."""
        from core import moe_dataset as dsm
        from core import moe_pool as mp
        from core import moe_train as mt

        moe = self._moe
        now = pd.Timestamp.now(tz="UTC").tz_localize(None)
        panels = md.build_all(md.ASSETS, drop_last="auto")
        lib = mp.build_library(panels)
        ds = dsm.build_live(panels, lib, assets)
        rows = np.arange(ds.n)
        EQ, trust_w = mt.predict_bundle(moe.bundle, ds, rows, return_trust=True)
        names = moe.gate_experts
        curves, g = mt.mix(moe.gate, ds, EQ, names, rows)
        rep = self.report()
        trained = str(moe.meta.get("trained_through") or "")
        stale = False
        try:
            stale = bool(trained) and (now - pd.Timestamp(trained)).days > MAX_AGE_DAYS
        except Exception as e:
            logger.warning(f"MoE model age unknown (staleness not checked) ({type(e).__name__}: {e})")
        out: Dict[str, Any] = {}
        for i in range(ds.n):
            aid = md.ASSETS[int(ds.asset_id[i])]
            p = panels[aid]
            t = int(ds.t_idx[i])
            P0, s = float(p.close[t]), float(ds.s[i])
            z = path_quantiles(curves[i])
            price = P0 * np.exp(s * z)
            term = {k: round(float(np.expm1(s * curves[i][3, ix]) * 100), 2) for k, ix in BAND_TAUS.items()}
            gw = {nm: float(w) for nm, w in zip(names, g[i])}
            groups: Dict[str, float] = {}
            for nm, w in gw.items():
                key = nm[0]
                groups[key] = groups.get(key, 0.0) + w
            top = sorted(gw.items(), key=lambda kv: -kv[1])[:5]
            out[aid] = {
                "as_of": str(p.dates[t])[:10],
                "anchor_price": round(P0, 6),
                "horizon_bars": md.HORIZON,
                "daily_scale_pct": round(s * 100, 3),
                "regime": {"asset_pct": _r(ds.apct[i]), "asset_regime": regime_name(ds.apct[i]),
                           "global_pct": _r(ds.gpct[i]), "global_regime": regime_name(ds.gpct[i])},
                "bands": {k: [round(float(x), 6) for x in price[j]] for j, k in enumerate(BAND_TAUS)},
                "terminal_pct": term,
                "p_up": round(prob_up(curves[i][3]), 3),
                "experts": {"groups": {k: round(v, 3) for k, v in groups.items()}, "top": [[k, round(v, 3)] for k, v in top]},
                "analogs": _top_analogs(lib, ds, trust_w[i] if trust_w is not None else None, i),
                "trained_through": trained or None,
                "stale": stale,
                "evidence": _evidence_for(rep, aid),
                "note": "Range engine: the fan's P5 / P25 / P75 / P95 and the card's stop-loss; it does not call direction.",
            }
        return out

    def readings(self, force: bool = False, saved_only: bool = False) -> Dict[str, Any]:
        """saved_only (page loads): the last computed readings, possibly for an earlier bar; never computes, never waits."""
        if saved_only:
            if self._readings is not None:
                return self._readings
            return _read_cache().get("readings") or {}
        with _LOCK:
            if not self._load():
                return {}
            sig = _signature()
            if not force and self._readings is not None and self._sig == sig:
                return self._readings
            disk = _read_cache()
            if not force and disk.get("sig") == sig and disk.get("readings"):
                self._readings, self._sig = disk["readings"], sig
                return self._readings
            try:
                res = self.compute_all()
            except Exception as e:
                logger.warning(f"Mixture-of-experts readings failed: {e}", exc_info=True)
                return self._readings or {}
            self._readings, self._sig = res, sig
            _write_cache({"sig": sig, "readings": res})
            return res

    def reading(self, asset_id: str, knn: Optional[Dict[str, Any]] = None, saved_only: bool = False) -> Optional[Dict[str, Any]]:
        r = self.readings(saved_only=saved_only).get(asset_id.strip().upper())
        if r is None:
            return None
        r = dict(r)
        if knn:
            r["knn_band"] = knn
            try:
                w_moe = r["terminal_pct"]["p95"] - r["terminal_pct"]["p5"]
                w_knn = knn["p95_pct"] - knn["p5_pct"]
                r["width_vs_knn"] = round(w_moe / w_knn, 2) if w_knn else None
            except Exception as e:
                logger.warning(f"MoE width vs KNN not computed ({type(e).__name__}: {e})")
        return r


def _r(x: Any) -> Optional[float]:
    try:
        return None if x is None or not np.isfinite(x) else round(float(x), 3)
    except (TypeError, ValueError):
        return None


def _top_analogs(lib: Any, ds: Any, trust_w: Optional[np.ndarray], i: int, k: int = 8) -> List[Dict[str, Any]]:
    if trust_w is None:
        return []
    ok = ds.c_idx[i] >= 0
    w = np.where(ok & np.isfinite(trust_w), trust_w, 0.0)
    order = np.argsort(-w)[:k]
    out = []
    for j in order:
        if w[j] <= 0:
            continue
        g = int(ds.c_idx[i][j])
        fwd = float(lib.zpath[g, md.HORIZON - 1] * lib.s[g])
        out.append({"asset": md.ASSETS[int(lib.row_asset[g])], "date": str(lib.date[g])[:10], "trust_pct": round(float(w[j]) * 100, 1),
                    "sim_shape": _r(ds.rho[i][j][0]), "sim_indicators": _r(ds.rho[i][j][1]), "sim_context": _r(ds.rho[i][j][2]),
                    "fwd21_pct": round(float(np.expm1(fwd) * 100), 2) if np.isfinite(fwd) else None})
    return out


def _evidence_for(rep: Dict[str, Any], aid: str) -> Dict[str, Any]:
    if not rep:
        return {}
    conf = rep.get("confirmation") or {}
    return {"years": conf.get("years"), "pooled": conf.get("pooled"), "asset": (conf.get("by_asset") or {}).get(aid), "verdict": rep.get("verdict")}


def _read_cache() -> Dict[str, Any]:
    try:
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write_cache(c: Dict[str, Any]) -> None:
    try:
        CACHE_PATH.write_text(json.dumps(c), encoding="utf-8")
    except Exception as e:
        logger.warning(f"Could not cache the mixture-of-experts readings: {e}")


def range_for_prediction(asset_id: str, resolved_date: str, close: float, forecast_len: int = md.HORIZON) -> Tuple[Optional[Dict[str, Any]], str]:
    """The mixture-of-experts range for the prediction API (core/analog_engine.py::predict_for_date), as returns in % from `close`.

    Served only for TODAY's prediction (the date resolved is the newest closed bar or the still-forming bar after it) and the 21-bar horizon.
    The shipped models were trained on every row up to `trained_through`, so a range for an earlier date would be in-sample: the endpoints that
    promise walk-forward safety keep the analog quartiles for those, and `note` says why.

    Returns (range dict or None, note)."""
    aid = asset_id.strip().upper()
    if int(forecast_len) != md.HORIZON:
        return None, f"the mixture-of-experts range is for {md.HORIZON} bars; forecast_len={forecast_len} keeps the analog quartiles"
    try:
        eng = get_engine()
        if not eng.available():
            return None, "the mixture-of-experts models are not trained (models/moe is empty): analog quartiles"
        r = eng.readings().get(aid)
    except Exception as e:
        logger.warning(f"Range for the prediction API unavailable for {aid}: {e}")
        return None, "the mixture-of-experts range could not be computed: analog quartiles"
    if not r:
        return None, f"no mixture-of-experts reading for {aid}: analog quartiles"
    if str(resolved_date)[:10] < str(r["as_of"])[:10]:
        return None, (f"a past date: the mixture-of-experts models were trained on data up to {r.get('trained_through')}, so a range for {str(resolved_date)[:10]} would be "
                      "in-sample; analog quartiles (walk-forward safe) are returned instead")
    anchor, close = float(r["anchor_price"]), float(close)
    b = r["bands"]
    px = lambda arr: float(arr[-1])
    to_ret = lambda price: round((price / close - 1.0) * 100.0, 3)
    out = {"source": "moe", "anchor_date": r["as_of"], "anchor_price": anchor, "trained_through": r.get("trained_through"),
           "p5": to_ret(px(b["p5"])), "p25": to_ret(px(b["p25"])), "p50": to_ret(px(b["p50"])), "p75": to_ret(px(b["p75"])), "p95": to_ret(px(b["p95"])),
           "prices": {k: [round(float(x), 6) for x in b[k]] for k in ("p5", "p25", "p50", "p75", "p95")}}
    return out, "mixture-of-experts range"


RANGE_OVERRIDE_SUFFIX = "_range_override.json"


def range_override_path(asset_id: str) -> Path:
    return md.DATA_DIR / f"{asset_id.strip().upper()}{RANGE_OVERRIDE_SUFFIX}"


def write_range_override(asset_id: str, enabled: bool = True) -> Optional[Path]:
    """Write the file future_forecast_knn.m reads to swap the fan's P5 / P25 / P75 / P95 for the mixture's range, or delete a stale one.

    Returns the path when an override was written, None when MATLAB will keep the KNN band (switched off, models missing, no reading)."""
    aid = asset_id.strip().upper()
    path = range_override_path(aid)

    def _remove() -> None:
        try:
            if path.exists():
                path.unlink()
        except OSError:
            pass

    if not enabled:
        _remove()
        return None
    try:
        eng = get_engine()
        r = eng.readings().get(aid) if eng.available() else None
    except Exception as e:
        logger.warning(f"Range override for {aid}: readings unavailable ({e})")
        r = None
    if not r or not r.get("bands"):
        _remove()
        return None
    b = r["bands"]
    payload = {"asset": aid, "source": "moe", "as_of": r["as_of"], "anchor_price": r["anchor_price"], "horizon_bars": r["horizon_bars"],
               "trained_through": r.get("trained_through"), "p5": b["p5"], "p25": b["p25"], "p75": b["p75"], "p95": b["p95"],
               "p50_moe": b["p50"], "terminal_pct": r.get("terminal_pct"), "written": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, path)
    return path


_ENGINE: Optional[MoEEngine] = None


def get_engine() -> MoEEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = MoEEngine()
    return _ENGINE
