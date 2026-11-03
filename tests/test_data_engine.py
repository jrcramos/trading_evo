"""
Unit and integration tests for DataEngine.
Tests multi-asset data fetching, sanitization, disk caching,
synchronization with matlab_engine/data/, and timeframe slicing.
"""

from pathlib import Path
import sys
import pandas as pd
import numpy as np
import pytest

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from core.data_engine import DataEngine, load_assets_registry, get_asset_by_id


@pytest.fixture()
def tmp_engine(tmp_path, monkeypatch):
    """A data engine that downloads into temporary folders: these tests used to write the REAL data_cache/ and matlab_engine/data/."""
    from core import data_engine as de_mod
    monkeypatch.setattr(de_mod, "MATLAB_DATA_DIR", tmp_path / "matlab")
    (tmp_path / "matlab").mkdir()
    return DataEngine(cache_dir=tmp_path / "cache"), tmp_path / "matlab"


def test_data_engine_caching_and_sync(tmp_engine):
    engine, matlab_dir = tmp_engine
    df, asset_info = engine.get_asset_data("BTC")
    assert not df.empty
    assert len(df) > 100
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]

    # Verify CSV synced to both the cache and the MATLAB data folder
    assert (matlab_dir / "BTC_1d.csv").exists(), "BTC_1d.csv should exist in the MATLAB data folder"
    assert (matlab_dir / "BTCUSDT_1d.csv").exists(), "BTCUSDT_1d.csv should exist in the MATLAB data folder"


def test_market_summary(tmp_engine):
    engine, _ = tmp_engine
    summary = engine.get_market_summary("BTC")
    assert summary["current_price"] > 0
    assert "change_24h_pct" in summary
    assert "high_24h" in summary
    assert "low_24h" in summary
    assert summary["bars_count"] > 100


def test_timeframe_history(tmp_engine):
    engine, _ = tmp_engine
    for tf in ["1d", "7d", "30d", "1y", "all"]:
        h = engine.get_timeframe_history("BTC", timeframe=tf)
        assert h["asset_id"] == "BTC"
        assert h["timeframe"] == tf
        assert len(h["close"]) > 0
        assert len(h["dates"]) == len(h["close"])
        assert h["current_price"] > 0


def test_sanitization_zero_volume():
    engine = DataEngine()
    dates = pd.date_range("2026-01-01", periods=100, freq="D")
    raw_df = pd.DataFrame({
        "Open": np.linspace(100, 110, 100),
        "High": np.linspace(101, 111, 100),
        "Low": np.linspace(99, 109, 100),
        "Close": np.linspace(100.5, 110.5, 100),
        "Volume": np.zeros(100),  # Zero volume test (e.g. Forex)
    }, index=dates)

    sanitized = engine._sanitize_dataframe(raw_df)
    assert not sanitized.empty
    assert (sanitized["Volume"] > 0).all(), "Zero volume should be replaced with pseudo-volume"


def test_data_is_current_catches_stale_and_gapped_history():
    from datetime import datetime, timezone

    import pandas as pd

    from core.data_engine import data_is_current

    now = datetime(2026, 9, 29, tzinfo=timezone.utc)
    daily = pd.date_range("2020-01-01", "2026-09-28", freq="B", tz="UTC")
    ok = pd.DataFrame({"Close": 1.0}, index=daily)
    assert data_is_current(ok, "NVDA", now=now)[0] is True
    # History that stopped years ago plus one filler bar for "today" (a stale-history failure mode)
    gapped = pd.concat([pd.DataFrame({"Close": 1.0}, index=pd.date_range("2015-01-01", "2018-10-18", freq="B", tz="UTC")),
                        pd.DataFrame({"Close": 1.0}, index=[pd.Timestamp("2026-09-29", tz="UTC")])])
    good, why = data_is_current(gapped, "NVDA", now=now)
    assert good is False and "gap" in why
    stale = pd.DataFrame({"Close": 1.0}, index=pd.date_range("2020-01-01", "2026-09-10", freq="B", tz="UTC"))
    assert data_is_current(stale, "NVDA", now=now)[0] is False


def test_sanitizer_keeps_real_crash_but_fixes_one_bar_glitch():
    import numpy as np
    import pandas as pd

    from core.data_engine import DataEngine

    idx = pd.date_range("2024-01-01", periods=6, freq="B", tz="UTC")
    crash = [100, 100, 38, 37, 36, 35]        # real -62% move that persists
    glitch = [100, 100, 10, 101, 102, 103]    # one bad bar that snaps back
    de = DataEngine.__new__(DataEngine)
    for closes, expect_third in ((crash, 38), (glitch, 100)):
        df = pd.DataFrame({"Open": closes, "High": closes, "Low": closes, "Close": closes, "Volume": 1e6}, index=idx)
        out = de._sanitize_dataframe(df.astype(float))
        assert np.isclose(out["Close"].iloc[2], expect_third)


def test_summer_time_fx_monday_bar_is_kept_and_dated_correctly():
    import pandas as pd
    from core.data_engine import drop_non_trading_days

    # Yahoo stamps London-midnight FX bars 23:00 UTC of the previous day in summer: Monday's bar arrives as Sunday 23:00.
    idx = pd.to_datetime(["2026-09-24 23:00:00+00:00", "2026-09-27 23:00:00+00:00", "2026-09-28 23:00:00+00:00",
                          "2026-01-14 00:00:00+00:00", "2026-01-17 00:00:00+00:00"], utc=True)
    out = drop_non_trading_days(pd.DataFrame({"Close": [1, 2, 3, 4, 5]}, index=idx), "JPY_USD")
    assert [d.strftime("%Y-%m-%d") for d in out.index] == ["2026-01-14", "2026-09-25", "2026-09-28", "2026-09-29"]
    assert list(out["Close"]) == [4, 1, 2, 3]          # the Monday bar (2) survives; the Saturday-stamped winter row is dropped


def test_tokyo_midnight_bars_keep_their_trading_day():
    import pandas as pd
    from core.data_engine import drop_non_trading_days

    # ^N225 arrives at Tokyo midnight = 15:00 UTC of the previous day: Monday 2026-10-19 is stamped Sunday 15:00, Friday 10-23
    # Thursday 15:00. Both must keep their own date (until 2026-10-26 Monday was dropped and every other bar was a day early).
    idx = pd.to_datetime(["2026-10-18 15:00:00+00:00", "2026-10-19 15:00:00+00:00", "2026-10-22 15:00:00+00:00"], utc=True)
    out = drop_non_trading_days(pd.DataFrame({"Close": [1, 2, 3]}, index=idx), "NIKKEI")
    assert [d.strftime("%Y-%m-%d") for d in out.index] == ["2026-10-19", "2026-10-20", "2026-10-23"]
    assert list(out["Close"]) == [1, 2, 3]


def test_equity_stamps_are_left_untouched():
    import pandas as pd
    from core.data_engine import drop_non_trading_days

    idx = pd.to_datetime(["2026-09-25 04:00:00+00:00", "2026-09-26 04:00:00+00:00"], utc=True)
    out = drop_non_trading_days(pd.DataFrame({"Close": [1, 2]}, index=idx), "GOOGL")
    assert list(out.index) == [idx[0]]                  # Saturday dropped, Friday's stamp unchanged


def test_sanitizer_repairs_ohlc_envelope_and_negative_futures_ticks():
    import numpy as np
    import pandas as pd

    from core.data_engine import DataEngine

    idx = pd.date_range("2020-04-20", periods=4, freq="B", tz="UTC")
    df = pd.DataFrame({
        "Open":  [18.0, -14.0, 13.12, 157.9],      # WTI 2020-04-21 opened negative
        "High":  [20.0, 13.86, 13.00, 157.5],      # bar 3: High below Close; bar 4: High below Open (Yahoo FX)
        "Low":   [17.0, -16.74, 10.26, 157.0],
        "Close": [18.27, 10.01, 13.78, 157.6],
        "Volume": 1e6,
    }, index=idx)
    out = DataEngine.__new__(DataEngine)._sanitize_dataframe(df)
    o, h, l, c = (out[k].to_numpy() for k in ("Open", "High", "Low", "Close"))
    assert (o > 0).all() and (l > 0).all() and (h > 0).all()
    assert (h >= np.maximum(o, c)).all() and (l <= np.minimum(o, c)).all()
    assert np.allclose(c, df["Close"])                       # closes are never changed
    assert np.isclose(h[0], 20.0) and np.isclose(l[0], 17.0)  # a consistent bar is left alone
    assert np.isclose(o[1], 10.01) and np.isclose(l[1], 10.01) and np.isclose(h[3], 157.9)


def _bars(dates, closes):
    import pandas as pd
    closes = [float(c) for c in closes]
    return pd.DataFrame({"Open": closes, "High": [c * 1.01 for c in closes], "Low": [c * 0.99 for c in closes],
                         "Close": closes, "Volume": 1e6}, index=pd.DatetimeIndex(dates))


def test_merge_recent_appends_and_detects_changed_history():
    import pandas as pd
    from core.data_engine import DataEngine

    days = pd.date_range("2026-01-01", periods=400, freq="D", tz="UTC")
    saved = _bars(days, range(100, 500))
    recent = _bars(pd.date_range(days[-10], periods=13, freq="D", tz="UTC"), range(490, 503))
    recent.loc[recent.index[-4], "Close"] = 499.4                        # the newest saved bars may change (live / forming)
    merged = DataEngine._merge_recent(saved, recent)
    assert merged is not None and len(merged) == 403 and merged.index.is_monotonic_increasing
    assert merged["Close"].iloc[-1] == 502 and merged["Close"].iloc[0] == 100
    split = recent.copy(); split[["Open", "High", "Low", "Close"]] /= 4      # a 4:1 split re-scales the whole history
    assert DataEngine._merge_recent(saved, split) is None
    assert DataEngine._merge_recent(saved, _bars(pd.date_range("2027-06-01", periods=5, freq="D", tz="UTC"), range(5))) is None
    hole = recent.drop(recent.index[2])                                  # a settled day missing from the fresh download is kept
    assert len(DataEngine._merge_recent(saved, hole)) == 403


def test_refresh_downloads_only_recent_bars(tmp_path, monkeypatch):
    from datetime import datetime, timezone
    import pandas as pd
    import core.data_engine as de_mod
    from core.data_engine import DataEngine

    monkeypatch.setattr(de_mod, "MATLAB_DATA_DIR", tmp_path / "matlab")
    (tmp_path / "matlab").mkdir()
    today = pd.Timestamp(datetime.now(timezone.utc).date(), tz="UTC")
    days = pd.date_range(today - pd.Timedelta(days=499), today - pd.Timedelta(days=1), freq="D")
    full = _bars(days, [100 + 0.1 * i for i in range(len(days))])
    calls = []

    def fake_fetch(symbol, max_retries=3, start=None):
        calls.append(start)
        if start is None:
            return full.copy()
        rec = full[full.index >= pd.Timestamp(start, tz="UTC")].copy()
        return pd.concat([rec, _bars([today], [rec["Close"].iloc[-1] + 1])])

    eng = DataEngine(cache_dir=tmp_path / "cache")
    monkeypatch.setattr(eng, "_fetch_yfinance", fake_fetch)
    first = eng.fetch_data("ETH-USD", asset_id="ETH", force_refresh=True)          # no record of a full download yet -> full
    assert calls == [None] and len(first) == len(full)
    second = eng.fetch_data("ETH-USD", asset_id="ETH", force_refresh=True)         # now only the recent weeks
    assert calls[1] is not None and pd.Timestamp(calls[1], tz="UTC") >= today - pd.Timedelta(days=20)
    assert len(second) == len(full) + 1 and second.index[-1].normalize() == today
    assert (tmp_path / "matlab" / "ETH_1d.csv").exists()
    eng.fetch_data("ETH-USD", asset_id="ETH", force_refresh=True, full_history=True)   # Scenario 2: whole history again
    assert calls[-1] is None


def test_jpy_snapshot_closes_take_the_next_open():
    import pandas as pd
    from core.data_sources import fx_snapshot_fix

    idx = pd.to_datetime(["2010-08-02", "2010-08-03", "2026-10-01", "2026-10-02", "2026-10-05"], utc=True)
    df = pd.DataFrame({"Open": [86.0, 86.5, 157.6, 157.9, 157.8], "High": [87.0, 87.0, 158.0, 158.2, 158.3],
                       "Low": [85.5, 86.0, 157.0, 157.4, 157.4], "Close": [86.4, 86.6, 157.6, 157.9, 158.1], "Volume": 1.0}, index=idx)
    out = fx_snapshot_fix(df)
    assert list(out["Close"]) == [86.4, 86.6, 157.9, 157.8, 158.1]       # before 2010-08-04 untouched; newest bar keeps its live close
    assert (out["High"] >= out[["Open", "Close"]].max(axis=1)).all() and (out["Low"] <= out[["Open", "Close"]].min(axis=1)).all()


def test_oil_roll_days_and_adjustment():
    import numpy as np
    import pandas as pd
    from core.data_sources import cl_roll_days, roll_adjust

    days = pd.bdate_range("2020-03-02", "2026-10-05")
    rolls = dict((d.strftime("%Y-%m-%d"), p.strftime("%Y-%m-%d")) for p, d in cl_roll_days(days))
    assert rolls["2026-09-23"] == "2026-09-22"          # 25 Sep 2026 is a Friday: last trading day 3 business days before
    assert rolls["2020-04-22"] == "2020-04-21"          # 25 Apr 2020 is a Saturday: 4 business days before
    assert not any(k.startswith("2026-10") for k in rolls)   # October's roll has not happened by 2026-10-05
    idx = pd.to_datetime(["2026-09-21", "2026-09-22", "2026-09-23", "2026-09-24"], utc=True)
    df = pd.DataFrame({"Open": [95.0, 94.0, 92.0, 94.0], "High": [96.0, 95.0, 93.0, 95.0], "Low": [94.0, 93.0, 91.0, 93.0],
                       "Close": [95.78, 94.59, 92.16, 94.61], "Volume": 1.0}, index=idx)
    out = roll_adjust(df, {pd.Timestamp("2026-09-23"): (90.52 / 94.59, "contract")})
    assert np.isclose(out["Close"].iloc[2] / out["Close"].iloc[1] - 1, 92.16 / 90.52 - 1)   # the roll day shows the new contract's move
    assert np.allclose(out["Close"].iloc[2:], df["Close"].iloc[2:])                          # prices after the roll stay real quotes


def test_btc_source_check():
    import numpy as np
    import pandas as pd
    from core.data_engine import is_binance_btc

    binance = pd.DataFrame({"Close": 1.0, "Volume": 20_000.0}, index=pd.date_range("2017-08-17", periods=900, freq="D", tz="UTC"))
    yahoo = pd.DataFrame({"Close": 1.0, "Volume": 3e10}, index=pd.date_range("2014-09-17", periods=900, freq="D", tz="UTC"))
    assert is_binance_btc(binance) and not is_binance_btc(yahoo)


def test_jpy_fix_leaves_real_closes_alone():
    import numpy as np
    import pandas as pd
    from core.data_sources import fx_snapshot_fix

    idx = pd.bdate_range("2026-06-01", periods=60, tz="UTC")
    o = 150 + np.arange(60) * 0.1
    real = pd.DataFrame({"Open": o, "High": o + 1.0, "Low": o - 1.0, "Close": o + 0.5, "Volume": 1.0}, index=idx)   # closes mid-range
    assert np.allclose(fx_snapshot_fix(real)["Close"], real["Close"])          # if Yahoo publishes real closes again: untouched
    snap = real.assign(Close=o + 0.005)                                          # snapshot bars: close ~ open
    out = fx_snapshot_fix(snap)
    assert np.allclose(out["Close"].iloc[:-1], snap["Open"].iloc[1:]) and out["Close"].iloc[-1] == snap["Close"].iloc[-1]


def _studio_engine(tmp_path, monkeypatch, every_day):
    """get_studio_chart_data on synthetic prices and a stub signal: no network, no real data files."""
    import core.export_make_inputs as emi
    import core.pipeline as pl
    from core import data_engine as de_mod

    monkeypatch.setattr(de_mod, "MATLAB_DATA_DIR", tmp_path)
    monkeypatch.setattr(emi, "export_asset_studio_indicators", lambda *a, **k: None)
    idx = pd.date_range("2024-01-01", "2026-11-02", freq="D" if every_day else "B")
    close = np.linspace(100.0, 200.0, len(idx))
    df = pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close, "Volume": 1000.0}, index=idx)
    sig = {"entry_price": 200.0, "direction": "LONG", "take_profit": 220.0, "stop_loss": 190.0, "confidence": 81.5,
           "exit_date": "2026-12-02", "date": "2026-11-02", "regime_name": "LOW VOLATILITY",
           "forecast_prices": {k: [200.0] * 21 for k in ("p5", "p25", "p50", "p75", "p95")}, "primary_analogs": []}

    class _Pipe:
        def load_matlab_signal(self, asset_id, refresh=False):
            return sig

    monkeypatch.setattr(pl, "get_pipeline", lambda: _Pipe())
    eng = DataEngine(cache_dir=tmp_path / "cache")
    monkeypatch.setattr(eng, "get_asset_data", lambda asset_id: (df, {"id": asset_id}))
    return eng


def test_studio_forecast_bars_skip_weekends_for_stocks(tmp_path, monkeypatch):
    from core.horizon import horizon_exit_date

    out = _studio_engine(tmp_path, monkeypatch, every_day=False).get_studio_chart_data("NVDA", "1y")
    fwd = out["forecast"]["forward_dates"]
    assert len(fwd) == 21
    assert all(pd.Timestamp(d).weekday() < 5 for d in fwd)                    # one date per trading bar
    assert fwd[-1] == horizon_exit_date("NVDA", "2026-11-02") == "2026-12-02"  # the card's exit date
    assert out["forecast"]["confidence_pct"] == 81.5                          # the risk panel's confidence
    assert out["forecast"]["exit_date"] == "2026-12-02"


def test_studio_horizon_is_calendar_span(tmp_path, monkeypatch):
    stock = _studio_engine(tmp_path, monkeypatch, every_day=False).get_studio_chart_data("NVDA", "1y")
    first = pd.Timestamp(stock["dates"][0])
    assert pd.Timestamp("2025-11-02") < first <= pd.Timestamp("2025-11-05")   # one year back, not 365 trading bars (~17 months)
    assert 255 <= stock["bars_count"] <= 265

    crypto = _studio_engine(tmp_path, monkeypatch, every_day=True).get_studio_chart_data("BTC", "1y")
    assert crypto["bars_count"] == 365
    assert crypto["forecast"]["forward_dates"][0] == "2026-11-03"
    assert crypto["forecast"]["forward_dates"][-1] == "2026-11-23"           # crypto: 21 calendar days
