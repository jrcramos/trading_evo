"""
Kronos-small (https://github.com/shiyu-coder/Kronos, MIT): a decoder-only model for candlestick (OHLCV) sequences.

It is the fourth voice next to the KNN, TimesFM and the pretrained network and is INFORMATIONAL ONLY: it never vetoes, sizes or selects
a trade. Each day's reading is logged to the forward ledger, which is the only leak-free place to judge it (its pretraining data covers
45 exchanges and almost certainly our assets, so a backtest on old data cannot be trusted; scripts/research/kronos_test.py only
uses windows decided after the model was published).

P(up over 21 bars) = share of N sampled 21-bar futures whose last close is above the last real close.

Files (git-ignored, ~110 MB): models/kronos/src (the authors' code), models/kronos/Kronos-small, models/kronos/Kronos-Tokenizer-base.
Fetch them with:  python -m core.kronos_engine --download
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger("OmniKNN-Kronos")

ROOT_DIR = Path(__file__).resolve().parent.parent
KRONOS_DIR = ROOT_DIR / "models" / "kronos"
CONTEXT = 512               # bars the small model reads
HORIZON = 21                # bars forecast, the app's horizon
SAMPLES = 20                # sampled futures per reading
MIN_BARS = 128


def _ensure_code() -> None:
    src = KRONOS_DIR / "src"
    if not (src / "model" / "kronos.py").exists():
        raise FileNotFoundError(f"Kronos code not found in {src}; run: python -m core.kronos_engine --download")
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))


def download() -> None:
    import subprocess

    from huggingface_hub import snapshot_download

    KRONOS_DIR.mkdir(parents=True, exist_ok=True)
    if not (KRONOS_DIR / "src").exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/shiyu-coder/Kronos.git", str(KRONOS_DIR / "src")], check=True)
    for repo in ("NeoQuasar/Kronos-small", "NeoQuasar/Kronos-Tokenizer-base"):
        snapshot_download(repo, local_dir=str(KRONOS_DIR / repo.split("/")[1]))


class KronosEngine:
    def __init__(self, device: Optional[str] = None):
        self.device = device
        self._predictor: Any = None

    def available(self) -> bool:
        return (KRONOS_DIR / "Kronos-small" / "model.safetensors").exists() and (KRONOS_DIR / "src" / "model" / "kronos.py").exists()

    def _load(self) -> bool:
        if self._predictor is not None:
            return True
        if not self.available():
            return False
        try:
            _ensure_code()
            from model import Kronos, KronosPredictor, KronosTokenizer

            tok = KronosTokenizer.from_pretrained(str(KRONOS_DIR / "Kronos-Tokenizer-base"))
            mdl = Kronos.from_pretrained(str(KRONOS_DIR / "Kronos-small"))
            mdl.eval()
            tok.eval()
            self._predictor = KronosPredictor(mdl, tok, device=self.device, max_context=CONTEXT)
            return True
        except Exception as e:
            logger.warning(f"Kronos unavailable: {e}")
            self._predictor = None
            return False

    @staticmethod
    def _prep(bars: pd.DataFrame):
        """Clean the last CONTEXT closed bars; returns (frame without index, timestamps, last close) or None."""
        if bars is None or len(bars) < MIN_BARS:
            return None
        bars = bars.tail(CONTEXT).copy()
        for c in ("open", "high", "low", "close"):
            if c not in bars.columns or not np.isfinite(bars[c].values).all() or (bars[c].values <= 0).any():
                return None
        if "volume" not in bars.columns:
            bars["volume"] = 0.0
        bars["volume"] = bars["volume"].fillna(0.0).clip(lower=0.0)
        idx = pd.DatetimeIndex(bars.index)
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        return bars[["open", "high", "low", "close", "volume"]].reset_index(drop=True), pd.Series(idx), float(bars["close"].iloc[-1])

    def predict_many(self, windows: List[pd.DataFrame], samples: int = SAMPLES, horizon: int = HORIZON,
                     seed: Optional[int] = 0) -> List[Optional[Dict[str, Any]]]:
        """Readings for several windows at once (all must have the same length after cleaning). Each window gets `samples` independent
        sampled futures (they are batched as separate series, because the predictor averages samples inside one series)."""
        import torch

        out: List[Optional[Dict[str, Any]]] = [None] * len(windows)
        prepped = [(i, self._prep(w)) for i, w in enumerate(windows)]
        prepped = [(i, p) for i, p in prepped if p is not None]
        if not prepped or not self._load():
            return out
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        dfs, xs, ys = [], [], []
        for _, (df, ts, _last) in prepped:
            y_ts = pd.Series(pd.date_range(ts.iloc[-1] + pd.Timedelta(days=1), periods=horizon, freq="D"))
            dfs += [df] * samples
            xs += [ts] * samples
            ys += [y_ts] * samples
        preds = self._predictor.predict_batch(dfs, xs, ys, pred_len=horizon, T=1.0, top_p=0.9, sample_count=1, verbose=False)
        for k, (i, (_df, ts, last)) in enumerate(prepped):
            finals = np.array([float(preds[k * samples + j]["close"].iloc[-1]) for j in range(samples)])
            rets = finals / last - 1.0
            out[i] = {"p_up": float((finals > last).mean()), "median_ret_pct": float(np.median(rets) * 100), "mean_ret_pct": float(rets.mean() * 100),
                      "samples": int(samples), "as_of": str(ts.iloc[-1].date())}
        return out

    def predict(self, bars: pd.DataFrame, samples: int = SAMPLES, horizon: int = HORIZON, seed: Optional[int] = 0) -> Optional[Dict[str, Any]]:
        """bars: CLOSED daily bars, oldest first, DatetimeIndex, columns open/high/low/close[/volume]. None when unavailable or too short."""
        return self.predict_many([bars], samples, horizon, seed)[0]


    # ------------------------------------------------------------------ app integration
    def reading(self, asset_id: str) -> Optional[Dict[str, Any]]:
        """Today's reading for one asset from its CSV (closed bars only), computed once per bar and cached on disk."""
        aid = asset_id.strip().upper()
        bars = load_bars(aid)
        if bars is None or bars.empty:
            return None
        idx = pd.DatetimeIndex(bars.index)
        if idx[-1].normalize() >= pd.Timestamp.now(tz="UTC").tz_localize(None).normalize():
            bars = bars.iloc[:-1]            # a bar dated today is still forming
        if len(bars) < MIN_BARS:
            return None
        as_of = str(bars.index[-1])[:10]
        cache = _read_cache()
        hit = cache.get(aid)
        if hit and hit.get("as_of") == as_of and hit.get("samples") == SAMPLES:
            return hit
        res = self.predict(bars)
        if res is None:
            return None
        res.update({"context_bars": int(min(len(bars), CONTEXT)), "horizon_bars": HORIZON, "model": "Kronos-small",
                    "note": "Informational. Pretrained on 45 exchanges; no demonstrated out-of-time skill on these assets (see the playbook)."})
        cache[aid] = res
        _write_cache(cache)
        return res


CACHE_PATH = KRONOS_DIR / "readings.json"


def _read_cache() -> Dict[str, Any]:
    try:
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write_cache(c: Dict[str, Any]) -> None:
    try:
        CACHE_PATH.write_text(json.dumps(c, indent=1), encoding="utf-8")
    except Exception as e:
        logger.warning(f"Kronos cache not written: {e}")


def load_bars(asset_id: str) -> Optional[pd.DataFrame]:
    """OHLCV daily bars from the same CSV the MATLAB engine reads (UTC dates, oldest first)."""
    d = ROOT_DIR / "matlab_engine" / "data"
    aid = asset_id.strip().upper()
    path = d / ("BTCUSDT_1d.csv" if aid == "BTC" and (d / "BTCUSDT_1d.csv").exists() else f"{aid}_1d.csv")
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df.columns = [c.lower() for c in df.columns]
    from core.timesfm_backtest import parse_dates

    df["date"] = parse_dates(df["date"])
    df = df[df["date"].notna()].drop_duplicates("date", keep="last").set_index("date").sort_index()
    return df[["open", "high", "low", "close", "volume"]].astype(float)


_ENGINE: Optional[KronosEngine] = None


def get_engine() -> KronosEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = KronosEngine()
    return _ENGINE


if __name__ == "__main__":
    if "--download" in sys.argv:
        download()
        print("done")
