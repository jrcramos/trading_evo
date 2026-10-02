"""Kronos voice: no model needed. The predictor is faked; what is tested is our own plumbing (cleaning, sampling, caching, the closed-bar rule)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import core.kronos_engine as ke  # noqa: E402


def _bars(n=300, end="2026-09-01"):
    idx = pd.date_range(end=end, periods=n, freq="D")
    c = 100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.01, n)))
    return pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1e6}, index=idx)


class _FakePredictor:
    """Returns, for each series, a 21-bar frame that ends `step` above the last real close."""
    def __init__(self, up_share):
        self.up_share, self.calls = up_share, 0

    def predict_batch(self, dfs, xs, ys, pred_len, **kw):
        self.calls += 1
        out = []
        for i, df in enumerate(dfs):
            last = float(df["close"].iloc[-1])
            end = last * (1.05 if (i % 10) < self.up_share * 10 else 0.95)
            out.append(pd.DataFrame({"close": np.linspace(last, end, pred_len)}))
        return out


def _engine(up_share):
    e = ke.KronosEngine()
    e._predictor = _FakePredictor(up_share)
    return e


def test_unavailable_engine_returns_none(tmp_path, monkeypatch):
    monkeypatch.setattr(ke, "KRONOS_DIR", tmp_path)
    e = ke.KronosEngine()
    assert e.available() is False and e.predict(_bars()) is None


def test_prediction_counts_the_share_of_sampled_futures_above_the_last_close():
    r = _engine(0.7).predict(_bars(), samples=10)
    assert r["p_up"] == pytest.approx(0.7) and r["samples"] == 10 and r["median_ret_pct"] > 0


def test_short_or_bad_history_is_refused():
    e = _engine(0.5)
    assert e.predict(_bars(n=60)) is None
    bad = _bars()
    bad.iloc[-1, bad.columns.get_loc("close")] = np.nan
    assert e.predict(bad) is None
    bad = _bars()
    bad.iloc[5, bad.columns.get_loc("low")] = -1.0
    assert e.predict(bad) is None


def test_missing_volume_is_filled_not_fatal():
    b = _bars().drop(columns=["volume"])
    assert _engine(0.5).predict(b, samples=10) is not None


def test_reading_leaves_out_a_bar_dated_today_and_is_cached_per_bar(tmp_path, monkeypatch):
    monkeypatch.setattr(ke, "CACHE_PATH", tmp_path / "readings.json")
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    b = _bars(end=str(today.date()))                       # last bar is today's, still forming
    monkeypatch.setattr(ke, "load_bars", lambda a: b)
    e = _engine(0.5)
    r1 = e.reading("XYZ")
    assert r1["as_of"] == str((today - pd.Timedelta(days=1)).date())
    n = e._predictor.calls
    r2 = e.reading("XYZ")                                  # same bar: served from the cache, the model is not run again
    assert r2["as_of"] == r1["as_of"] and e._predictor.calls == n
