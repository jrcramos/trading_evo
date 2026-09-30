"""
Unit and integration tests for DataEngine.
Tests multi-asset data fetching, sanitization, disk caching,
synchronization with matlab_engine/data/, and timeframe slicing.
"""

from pathlib import Path
import sys
import pandas as pd
import numpy as np

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from core.data_engine import DataEngine, load_assets_registry, get_asset_by_id


def test_data_engine_caching_and_sync():
    engine = DataEngine()
    df, asset_info = engine.get_asset_data("BTC")
    assert not df.empty
    assert len(df) > 100
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]

    # Verify CSV synced to both data_cache and matlab_engine/data
    matlab_csv = Path(__file__).resolve().parent.parent / "matlab_engine" / "data" / "BTC_1d.csv"
    matlab_usdt = Path(__file__).resolve().parent.parent / "matlab_engine" / "data" / "BTCUSDT_1d.csv"
    assert matlab_csv.exists(), "BTC_1d.csv should exist in matlab_engine/data"
    assert matlab_usdt.exists(), "BTCUSDT_1d.csv should exist in matlab_engine/data"


def test_market_summary():
    engine = DataEngine()
    summary = engine.get_market_summary("BTC")
    assert summary["current_price"] > 0
    assert "change_24h_pct" in summary
    assert "high_24h" in summary
    assert "low_24h" in summary
    assert summary["bars_count"] > 100


def test_timeframe_history():
    engine = DataEngine()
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


if __name__ == "__main__":
    test_data_engine_caching_and_sync()
    test_market_summary()
    test_timeframe_history()
    test_sanitization_zero_volume()
    print("ALL DATA ENGINE TESTS PASSED!")


def test_data_is_current_catches_stale_and_gapped_history():
    from datetime import datetime, timezone

    import pandas as pd

    from core.data_engine import data_is_current

    now = datetime(2026, 9, 29, tzinfo=timezone.utc)
    daily = pd.date_range("2020-01-01", "2026-09-28", freq="B", tz="UTC")
    ok = pd.DataFrame({"Close": 1.0}, index=daily)
    assert data_is_current(ok, "NVDA", now=now)[0] is True
    # History that stopped years ago plus one filler bar for "today" (the MSTR failure mode)
    gapped = pd.concat([pd.DataFrame({"Close": 1.0}, index=pd.date_range("2015-01-01", "2018-10-18", freq="B", tz="UTC")),
                        pd.DataFrame({"Close": 1.0}, index=[pd.Timestamp("2026-09-29", tz="UTC")])])
    good, why = data_is_current(gapped, "MSTR", now=now)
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


def test_equity_stamps_are_left_untouched():
    import pandas as pd
    from core.data_engine import drop_non_trading_days

    idx = pd.to_datetime(["2026-09-25 04:00:00+00:00", "2026-09-26 04:00:00+00:00"], utc=True)
    out = drop_non_trading_days(pd.DataFrame({"Close": [1, 2]}, index=idx), "GOOGL")
    assert list(out.index) == [idx[0]]                  # Saturday dropped, Friday's stamp unchanged
