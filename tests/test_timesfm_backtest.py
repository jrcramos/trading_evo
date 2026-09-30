import numpy as np
import pandas as pd

from core import timesfm_backtest as tb


class _FakeResult:
    def __init__(self, ctx):
        # "Forecast" = last value * 1.01 (always UP); quantiles spread +-5%
        last = ctx[-1]
        self.forecast = np.full(21, last * 1.01)
        self.quantiles = np.tile(np.linspace(0.95, 1.05, 9) * last, (21, 1))


class _FakeForecaster:
    def __init__(self):
        self.seen_last = []

    def predict_batch(self, contexts, horizon, return_quantiles=True):
        for c in contexts:
            self.seen_last.append(len(c))
            yield _FakeResult(np.asarray(c))


def _files(tmp_path, n=700, seed=5):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2019-01-01", periods=n, freq="D")
    closes = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, n)))
    pd.DataFrame({"Date": [f"{d:%Y-%m-%d} 00:00:00+00:00" for d in dates], "Open": closes, "High": closes,
                  "Low": closes, "Close": closes, "Volume": 1.0}).to_csv(tmp_path / "TST_1d.csv", index=False)
    fwd = np.log(np.roll(closes, -21) / closes)
    rows = [{"date": f"{d:%Y-%m-%d}", "raw_dir": int(rng.choice([-1, 1])), "active_dir": 1,
             "confidence": rng.uniform(0.2, 1), "regime": int(rng.integers(1, 4)), "actual_cum_return": fwd[i]}
            for i, d in enumerate(dates[:-21])]
    pd.DataFrame(rows).to_csv(tmp_path / "TST_oos_predictions.csv", index=False)
    return dates, closes


def test_run_asset_uses_only_past_prices_and_is_resumable(tmp_path):
    dates, closes = _files(tmp_path)
    f = _FakeForecaster()
    out = tb.run_asset("TST", f, contexts=(64,), stride=3, data_dir=tmp_path)
    assert len(out) > 100
    # Context ends at the forecast date itself: entry equals that day's close, never a later one.
    px = pd.Series(closes, index=dates)
    sample = out.sample(20, random_state=0)
    assert np.allclose(sample["entry"].values, px.loc[pd.to_datetime(sample["date"])].values)
    assert max(f.seen_last) <= 64
    n_calls = len(f.seen_last)
    tb.run_asset("TST", f, contexts=(64,), stride=3, data_dir=tmp_path)
    assert len(f.seen_last) == n_calls          # second run: everything cached, nothing re-forecast


def test_score_asset_compares_variants_on_same_dates(tmp_path):
    _files(tmp_path)
    tb.run_asset("TST", _FakeForecaster(), contexts=(64,), stride=3, data_dir=tmp_path)
    r = tb.score_asset("TST", context=64, stride=3, data_dir=tmp_path)
    assert r["available"]
    # The fake TimesFM always says UP, so "TimesFM alone" must equal "always long" exactly.
    assert r["timesfm_alone"]["accuracy_pct"] == r["always_long"]["accuracy_pct"]
    for k in ("knn_walk_forward", "knn_only_when_timesfm_agrees", "knn_with_live_short_veto"):
        assert k in r


def test_parse_dates_handles_both_csv_styles():
    got = tb.parse_dates(pd.Series(["2024-01-31 00:00:00+00:00", "17-Aug-2017"]))
    assert list(got) == [pd.Timestamp("2024-01-31"), pd.Timestamp("2017-08-17")]
