"""Live quotes (2026-11-23): the journal's "Mark Price (Live)" showed the price file's last close (Friday's close for stocks all
Monday) because it read a new DataEngine's empty cache, and the live board dropped any asset whose quote took longer than its 6 s
wait back to the file's close. Quotes are now shared by every DataEngine, and a slow or failed quote keeps the last real one."""
import time

import pytest

import core.data_engine as de_mod
from core.data_engine import DataEngine


@pytest.fixture(autouse=True)
def _clean_shared_quotes():
    DataEngine._LIVE_QUOTES.clear()
    DataEngine._SHARED_LIVE_PRICES.clear()
    yield
    DataEngine._LIVE_QUOTES.clear()
    DataEngine._SHARED_LIVE_PRICES.clear()


def _item(aid, price):
    return {"id": aid, "name": aid, "symbol": aid, "category": "Stocks", "price": price, "bid": price, "ask": price,
            "spread": 0.0, "spread_pct": 0.0, "change_24h_pct": 0.0, "high_24h": price, "low_24h": price,
            "volume_24h": 0.0, "updated_at": "now"}


def test_slow_quote_keeps_last_live_quote_not_the_file_close(tmp_path, monkeypatch):
    assets = [{"id": "FAST", "symbol": "FAST"}, {"id": "SLOW", "symbol": "SLOW"}]
    monkeypatch.setattr(de_mod, "load_assets_registry", lambda: assets)
    de = DataEngine(cache_dir=tmp_path)
    de.BOARD_WAIT_S = 0.3
    monkeypatch.setattr(de, "get_market_summary", lambda aid, allow_stale=True: {"current_price": 1.0})   # the "file close"
    DataEngine._LIVE_QUOTES["SLOW"] = (time.time() - 30, _item("SLOW", 460.5))                         # a quote 30 s old

    def fetch(a, now):
        if a["id"] == "SLOW":
            time.sleep(1.0)
            DataEngine._LIVE_QUOTES["SLOW"] = (time.time(), _item("SLOW", 461.0))
            return _item("SLOW", 461.0)
        return _item("FAST", 10.0)

    monkeypatch.setattr(de, "_fetch_single_live_quote", fetch)
    t0 = time.time()
    board = {x["id"]: x["price"] for x in de.get_live_ticker_board(force_refresh=True)}
    assert time.time() - t0 < 0.9                     # the board does not wait for the straggler
    assert board == {"FAST": 10.0, "SLOW": 460.5}     # the last live quote, not the file's 1.0
    time.sleep(1.0)                                   # the straggler lands and refreshes the shared quote
    assert DataEngine.recent_live_prices()["SLOW"] == 461.0


def test_failed_quote_returns_last_good_quote_while_recent(tmp_path, monkeypatch):
    de = DataEngine(cache_dir=tmp_path)

    class Down:
        def get(self, *a, **k):
            raise OSError("network down")

    de._http_session = Down()
    monkeypatch.setattr(de_mod.yf, "Ticker", lambda *a, **k: (_ for _ in ()).throw(OSError("down")))
    monkeypatch.setattr(de, "get_market_summary", lambda aid, allow_stale=True: {"current_price": 1.0})
    a = {"id": "ZZTEST", "symbol": "ZZTEST", "category": "Stocks"}

    DataEngine._LIVE_QUOTES["ZZTEST"] = (time.time() - 60, _item("ZZTEST", 99.0))
    assert de._fetch_single_live_quote(a, "now")["price"] == 99.0
    DataEngine._LIVE_QUOTES["ZZTEST"] = (time.time() - DataEngine.LIVE_QUOTE_MAX_AGE_S - 1, _item("ZZTEST", 99.0))
    assert de._fetch_single_live_quote(a, "now")["price"] == 1.0     # too old: the file's close


def test_every_engine_sees_the_same_live_quotes(tmp_path):
    DataEngine._LIVE_QUOTES["AMD"] = (time.time(), _item("AMD", 460.49))
    DataEngine._LIVE_QUOTES["OLD"] = (time.time() - DataEngine.LIVE_QUOTE_MAX_AGE_S - 5, _item("OLD", 5.0))
    assert DataEngine.recent_live_prices() == {"AMD": 460.49}
    assert DataEngine(cache_dir=tmp_path).get_live_price("AMD") == 460.49    # a new engine, no network call
