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


def test_a_crypto_history_missing_a_recent_day_is_not_current():
    """2026-12-13: BTC / ETH / XMR files lacked Dec 10 and 12 (live-quote bars, no download since): never read as current."""
    from datetime import datetime, timezone

    import pandas as pd

    from core.data_engine import data_is_current

    now = datetime(2026, 12, 13, 18, tzinfo=timezone.utc)
    every = pd.date_range("2025-01-01", "2026-12-13", freq="D", tz="UTC")
    full = pd.DataFrame({"Close": 1.0}, index=every)
    assert data_is_current(full, "BTC", now=now) == (True, "ok")
    holes = full.drop([pd.Timestamp("2026-12-10", tz="UTC"), pd.Timestamp("2026-12-12", tz="UTC")])
    good, why = data_is_current(holes, "ETH", now=now)
    assert good is False and "2 missing day(s)" in why and "2026-12-10" in why
    old_hole = full.drop([pd.Timestamp("2026-10-01", tz="UTC")])              # older than 30 days: not this check's business
    assert data_is_current(old_hole, "BTC", now=now)[0] is True
    weekdays = pd.DataFrame({"Close": 1.0}, index=pd.date_range("2025-01-01", "2026-12-11", freq="B", tz="UTC"))
    assert data_is_current(weekdays, "NVDA", now=now)[0] is True             # an exchange-traded asset skips weekends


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


def test_eur_usd_downloads_get_the_snapshot_repair_too():
    """EURUSD=X has the same start-of-day closes as JPY=X since 2010-08-04 (found 2026-12-11): a fresh download of either is
    repaired, other assets are not."""
    import pandas as pd
    from core.data_engine import DataEngine

    idx = pd.to_datetime(["2010-08-02", "2010-08-03", "2026-10-01", "2026-10-02", "2026-10-05"], utc=True)
    df = pd.DataFrame({"Open": [1.300, 1.302, 1.170, 1.172, 1.168], "High": [1.31, 1.31, 1.175, 1.176, 1.171],
                       "Low": [1.29, 1.29, 1.166, 1.165, 1.163], "Close": [1.305, 1.3015, 1.170, 1.172, 1.169], "Volume": 1.0}, index=idx)
    eng = DataEngine.__new__(DataEngine)
    for asset in ("EUR_USD", "JPY_USD"):
        assert list(eng._repair_source(df, asset)["Close"]) == [1.305, 1.3015, 1.172, 1.168, 1.169]
    assert eng._repair_source(df, "GOLD") is df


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


def test_studio_horizon_is_calendar_span(tmp_path, monkeypatch):
    stock = _studio_engine(tmp_path, monkeypatch, every_day=False).get_studio_chart_data("NVDA", "1y")
    first = pd.Timestamp(stock["dates"][0])
    assert pd.Timestamp("2025-11-02") < first <= pd.Timestamp("2025-11-05")   # one year back, not 365 trading bars (~17 months)
    assert 255 <= stock["bars_count"] <= 265

    crypto = _studio_engine(tmp_path, monkeypatch, every_day=True).get_studio_chart_data("BTC", "1y")
    assert crypto["bars_count"] == 365
    assert crypto.get("forecast") is None                                    # no forecast fan: the KNN is gone


def _quiet_bars(n=320, price=1.30, seed=3, start="2011-01-03"):
    """n business-day bars of a quiet series (daily moves ~0.6%), wicks 0.2% beyond the body."""
    rng = np.random.default_rng(seed)
    c = price * np.exp(np.cumsum(rng.normal(0, 0.006, n)))
    o = np.r_[c[0], c[:-1]]
    idx = pd.date_range(start, periods=n, freq="B", tz="UTC")
    return pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.002, "Low": np.minimum(o, c) * 0.998, "Close": c, "Volume": 0.0}, index=idx)


def test_bad_low_print_on_an_fx_rate_is_clipped_and_a_real_crash_is_kept():
    """EUR_USD 2012-01-27: Yahoo's Low was 0.7606 on a 1.309 bar. The old check only looked at prices above 10, so the print
    reached the price files and faked stop / liquidation hits. A real crash (the next bar trades at the low) must stay."""
    from core import data_sources

    df = _quiet_bars()
    body_lo = np.minimum(df["Open"], df["Close"])
    df.iloc[200, df.columns.get_loc("Low")] = 0.58 * body_lo.iloc[200]             # stray print, nothing trades near it afterwards
    df.iloc[250, df.columns.get_loc("High")] = 1.30 * max(df["Open"].iloc[250], df["Close"].iloc[250])
    df.iloc[280, df.columns.get_loc("Low")] = 0.80 * body_lo.iloc[280]             # real crash: the next bar trades down there too
    df.iloc[281, df.columns.get_loc("Low")] = 0.82 * body_lo.iloc[280]
    df.iloc[-1, df.columns.get_loc("Low")] = 0.70 * body_lo.iloc[-1]               # newest bar: no next bar yet, clipped for now
    out = DataEngine.__new__(DataEngine)._sanitize_dataframe(df.copy(), "EUR_USD")
    assert np.isclose(out["Low"].iloc[200], body_lo.iloc[200])
    assert np.isclose(out["High"].iloc[250], max(df["Open"].iloc[250], df["Close"].iloc[250]))
    assert np.isclose(out["Low"].iloc[280], df["Low"].iloc[280]) and np.isclose(out["Low"].iloc[281], df["Low"].iloc[281])
    assert np.isclose(out["Low"].iloc[-1], body_lo.iloc[-1])
    assert np.allclose(out["Close"], df["Close"]) and np.allclose(out["Open"], df["Open"])
    assert out["Volume"].iloc[200] < 3 * out["Volume"].median()                    # FX pseudo-volume is built from the repaired range
    untouched = np.ones(len(df), bool)
    untouched[[200, 250, len(df) - 1]] = False
    assert np.allclose(out["Low"][untouched], df["Low"][untouched]) and np.allclose(out["High"][untouched], df["High"][untouched])
    again = data_sources.clip_bad_prints(out, "EUR_USD")
    assert again is out                                                            # nothing left to clip: the frame is returned as is


def test_reviewed_bad_prints_need_the_asset_and_a_wick_that_is_still_there():
    """JPY_USD 2024-12-25 (Low 146.20 on a 157.1 bar) is 11 daily moves long: under the automatic limit, so it is listed in
    data_sources.BAD_PRINTS. Another asset's bar on that day, or a bar the source has corrected, is left alone."""
    from core import data_sources

    df = _quiet_bars(price=157.0, start="2024-01-01")
    i = int(np.flatnonzero(pd.DatetimeIndex(df.index).strftime("%Y-%m-%d") == "2024-12-25")[0])
    body_lo = min(df["Open"].iloc[i], df["Close"].iloc[i])
    df.iloc[i, df.columns.get_loc("Low")] = body_lo * (1 - 0.069)
    assert np.isclose(data_sources.clip_bad_prints(df, "JPY_USD")["Low"].iloc[i], body_lo)
    assert data_sources.clip_bad_prints(df, "GOLD") is df and data_sources.clip_bad_prints(df) is df
    fixed = df.copy()
    fixed.iloc[i, fixed.columns.get_loc("Low")] = body_lo * 0.995                  # the source now shows an ordinary wick
    assert data_sources.clip_bad_prints(fixed, "JPY_USD") is fixed


def test_refresh_does_not_bring_a_bad_print_back(tmp_path, monkeypatch):
    """Yahoo still serves the bad Low: a full download and an incremental refresh must both write the repaired bar."""
    import core.data_engine as de_mod

    monkeypatch.setattr(de_mod, "MATLAB_DATA_DIR", tmp_path / "matlab")
    (tmp_path / "matlab").mkdir()
    end = pd.Timestamp.now(tz="UTC").normalize()
    raw = _quiet_bars(n=400)
    raw.index = pd.bdate_range(end=end, periods=len(raw), tz="UTC")
    bad_day = raw.index[-5]
    raw.loc[bad_day, "Low"] = 0.58 * min(raw.loc[bad_day, "Open"], raw.loc[bad_day, "Close"])
    eng = DataEngine(cache_dir=tmp_path / "cache")
    monkeypatch.setattr(eng, "_fetch_yfinance", lambda symbol, max_retries=3, start=None: raw[raw.index >= pd.Timestamp(start, tz="UTC")].copy() if start else raw.copy())
    for full in (True, False):
        out = eng.fetch_data("EURUSD=X", asset_id="EUR_USD", force_refresh=True, full_history=full)
        saved = pd.read_csv(tmp_path / "matlab" / "EUR_USD_1d.csv", index_col=0, parse_dates=True)
        for frame in (out, saved):
            row = frame.loc[frame.index.normalize() == bad_day].iloc[0]
            assert np.isclose(row["Low"], min(row["Open"], row["Close"])), ("full" if full else "incremental")


def test_island_bar_is_removed_and_real_moves_are_kept():
    """A bar whose whole range sits far outside the bars on both sides carries another day's prices (Yahoo served the EUR_USD
    bar of 2008-08-12, 1.49, as 2008-12-08 between 1.27 and 1.29). A crash, a gap that holds, close-only history and the
    newest bar are not islands."""
    from core import data_sources

    df = _quiet_bars()
    k = [df.columns.get_loc(c) for c in ("Open", "High", "Low", "Close")]
    wrong_day = df.index[200]
    df.iloc[200, k] = df.iloc[200, k].to_numpy() * 1.15                 # island: 15% above both neighbours
    df.iloc[240:, k] = df.iloc[240:, k].to_numpy() * 0.88               # a gap that holds: the next bars trade down there too
    df.iloc[270, k] = [df["Open"].iloc[270], df["Open"].iloc[270] * 1.001, df["Open"].iloc[270] * 0.85, df["Open"].iloc[270] * 0.86]
    df.iloc[271, k] = [df["Close"].iloc[270], df["Close"].iloc[270] * 1.01, df["Close"].iloc[270] * 0.99, df["Close"].iloc[270]]
    df.iloc[272:, k] = df.iloc[272:, k].to_numpy() * 0.86               # a crash day: its range starts at the previous close
    df.iloc[-1, k] = df.iloc[-1, k].to_numpy() * 1.2                    # newest bar: nothing after it yet
    out = data_sources.drop_island_bars(df, "EUR_USD")
    assert len(out) == len(df) - 1 and wrong_day not in out.index
    assert data_sources.drop_island_bars(out, "EUR_USD") is out

    flat = _quiet_bars()                                                # close-only history: Open = High = Low = Close
    for c in ("Open", "High", "Low"):
        flat[c] = flat["Close"]
    flat.iloc[200, k] = flat.iloc[200, k].to_numpy() * 0.85             # 1929-10-29 looks like this in the SP500 file
    assert data_sources.drop_island_bars(flat, "SP500") is flat

    through = DataEngine.__new__(DataEngine)._sanitize_dataframe(df.copy(), "EUR_USD")
    assert wrong_day not in through.index and len(through) == len(df) - 1


def test_reviewed_bars_replace_the_wrong_bar_and_fill_the_missing_day(tmp_path):
    from core import data_sources

    df = _quiet_bars(n=120, start="2008-06-02")
    days = pd.DatetimeIndex(df.index).strftime("%Y-%m-%d")
    wrong, missing = days[40], days[60]
    k = [df.columns.get_loc(c) for c in ("Open", "High", "Low", "Close")]
    right = df.iloc[40, k].to_numpy(float)
    df.iloc[40, k] = right * 1.01                                       # too small for any automatic rule (EUR_USD 2008-04-08: 0.7%)
    served = df.drop(df.index[60])
    table = tmp_path / "price_corrections.csv"
    pd.DataFrame([
        ["EUR_USD", wrong, *right, served["Close"].iloc[40], "test"],
        ["EUR_USD", missing, 1.5, 1.6, 1.4, 1.55, "", "test"],
        ["EUR_USD", "2001-01-02", 1.0, 1.0, 1.0, 1.0, "", "before the frame starts"],
        ["GOLD", days[10], 1.0, 1.0, 1.0, 1.0, served["Close"].iloc[10], "another asset"],
    ], columns=["asset", "date", "open", "high", "low", "close", "replaces_close", "source"]).to_csv(table, index=False)

    out = data_sources.apply_bar_corrections(served, "EUR_USD", path=table)
    assert len(out) == len(df) and out.index.is_monotonic_increasing and str(out.index.tz) == "UTC"
    assert np.allclose(out.iloc[40, k].to_numpy(float), right)
    assert np.allclose(out.iloc[60, k].to_numpy(float), [1.5, 1.6, 1.4, 1.55]) and out.index[60] == df.index[60]
    assert out["Volume"].iloc[40] == 0 and out["Volume"].iloc[60] == 0  # filled by the sanitizer like any missing volume
    assert np.allclose(out.drop(out.index[[40, 60]])[["Open", "High", "Low", "Close"]], served.drop(served.index[40])[["Open", "High", "Low", "Close"]])
    assert data_sources.apply_bar_corrections(out, "EUR_USD", path=table) is out          # nothing left to do
    assert data_sources.apply_bar_corrections(served, "JPY_USD", path=table) is served   # no rows for this asset
    assert data_sources.apply_bar_corrections(served, None, path=table) is served
    fixed_upstream = served.copy()
    fixed_upstream.iloc[40, k] = right * 0.999                          # the source now serves another value: its bar is kept
    assert np.allclose(data_sources.apply_bar_corrections(fixed_upstream, "EUR_USD", path=table).iloc[40, k].to_numpy(float), right * 0.999)
    short = served.iloc[70:]                                            # an incremental download does not reach those days
    assert data_sources.apply_bar_corrections(short, "EUR_USD", path=table) is short


def test_price_corrections_file_is_consistent():
    from core import app_settings, data_sources

    rows = data_sources.load_bar_corrections()
    assert {"EUR_USD", "JPY_USD"} <= set(rows) and set(rows) <= set(app_settings.asset_ids())
    for asset, t in rows.items():
        o, h, l, c = (t[x].to_numpy(float) for x in ("open", "high", "low", "close"))
        assert (h >= np.maximum(o, c) - 1e-12).all() and (l <= np.minimum(o, c) + 1e-12).all() and (l > 0).all(), asset
        assert not t["date"].duplicated().any() and t["source"].str.len().gt(10).all(), asset
        assert pd.to_datetime(t["date"]).dt.dayofweek.lt(5).all(), asset


def test_full_reset_does_not_bring_the_swapped_2008_bars_back(tmp_path, monkeypatch):
    """Yahoo still serves 1-12 August 2008 under the 8th of each month and nothing for 13-25 August. A Full Reset (whole
    history downloaded again) must write the reviewed bars, into temporary folders here."""
    import core.data_engine as de_mod
    from core import data_sources

    monkeypatch.setattr(de_mod, "MATLAB_DATA_DIR", tmp_path / "matlab")
    (tmp_path / "matlab").mkdir()
    table = data_sources.load_bar_corrections()["EUR_USD"]
    wrong = table[table["replaces_close"].notna()]
    raw = pd.read_csv(ROOT_DATA / "EUR_USD_1d.csv", index_col=0, parse_dates=True)        # the real file is only read
    days = pd.DatetimeIndex(raw.index).strftime("%Y-%m-%d")
    raw = raw[~days.isin(table.loc[table["replaces_close"].isna(), "date"])].copy()      # Yahoo has no bar on these days
    raw["Volume"] = 0.0                                                                 # Yahoo's FX volume
    days = pd.DatetimeIndex(raw.index).strftime("%Y-%m-%d")
    k = [raw.columns.get_loc(c) for c in ("Open", "High", "Low", "Close")]
    for r in wrong.itertuples(index=False):                             # the wrong closes Yahoo serves on the 8th of the month
        i = int(np.flatnonzero(days == r.date)[0])
        raw.iloc[i, k] = [r.replaces_close * 1.001, r.replaces_close * 1.002, r.replaces_close * 0.998, r.replaces_close]
    eng = DataEngine(cache_dir=tmp_path / "cache")
    monkeypatch.setattr(eng, "_fetch_yfinance", lambda symbol, max_retries=3, start=None: raw.copy())
    out = eng.fetch_data("EURUSD=X", asset_id="EUR_USD", force_refresh=True, full_history=True)
    saved = pd.read_csv(tmp_path / "matlab" / "EUR_USD_1d.csv", index_col=0, parse_dates=True)
    for frame in (out, saved):
        got = frame.set_axis(pd.DatetimeIndex(frame.index).strftime("%Y-%m-%d"))
        want = table.set_index("date")
        assert set(want.index) <= set(got.index)
        assert np.allclose(got.loc[want.index, ["Open", "High", "Low", "Close"]].to_numpy(float), want[["open", "high", "low", "close"]].to_numpy(float))
        assert (got.loc[want.index, "Volume"] > 0).all()
        assert len(got) == len(raw) + int(table["replaces_close"].isna().sum())
    assert not (ROOT_DATA / "EUR_USD_1d.csv").samefile(tmp_path / "matlab" / "EUR_USD_1d.csv")


ROOT_DATA = root_dir / "matlab_engine" / "data"
