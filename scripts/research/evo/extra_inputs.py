"""
Extra inputs for the evolved strategies of BTC and ETH (2026-11-11, user picked these two ideas to test as an add-on):

  pos_*  crypto positioning: funding rate, the gap between the perpetual and the spot price, perpetual against spot volume, open
         interest. Sources (public, no key): Binance USDT perpetual (funding and daily bars since 2019-09-10 for BTC, 2019-11-27
         for ETH) and Binance spot; Bybit inverse perpetual funding before that (BTC since 2018-11-15, ETH since 2019-01-25);
         Bybit open interest, inverse + USDT contracts (since 2020-08-04). Nothing exists before those dates: the inputs are
         empty there (0 after standardising), so a strategy cannot be judged on them in earlier years.
  mkt_*  market-wide stress: the app's market-context panel (core/market_context.py: VIX and its term structure, MOVE, yields,
         credit, dollar, copper/gold, oil, S&P 500 state, financial conditions; since 2000), without its calendar columns.

Everything on the row of crypto day D (the UTC day; its bar closes at 24:00 UTC) is known at that close:
  - funding: settlements stamped inside day D (00:00, 08:00, 16:00 UTC of D); the one at 24:00 belongs to D+1.
  - perpetual and spot bars: the same UTC day D.
  - open interest: Bybit's daily point stamped D+1 00:00 is a snapshot at that instant (checked against the hourly series), i.e.
    at the close of D.
  - market panel: the panel stores under date B what was known after the close of the business day before B. The row used for
    crypto day D is the one that holds the closes of the last business day <= D (US close 21:00 UTC, before 24:00 UTC).
    NOTE for live use: the cached panel only gets that row once the NEXT business day has a bar, so the app would have to
    compute the newest row itself; this file is research only.
Rolling numbers only look back. check_causal() recomputes with the last 400 days removed and compares every shared date.

    python -m scripts.research.evo.extra_inputs            download / update the raw files and print the coverage
    python -m scripts.research.evo.extra_inputs --check    the causality check
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

RAW = ROOT / "scripts" / "research" / "_work" / "evo" / "positioning"
DAY = 86_400_000
BINANCE_START = {"BTC": "2019-09-10", "ETH": "2019-11-27"}
UA = {"User-Agent": "Mozilla/5.0"}
CALENDAR = ("season_sin", "season_cos", "dom")


def _get(session, url, params):
    for k in range(5):
        r = session.get(url, params=params, timeout=30)
        if r.status_code == 200:
            return r.json()
        time.sleep(1.5 * (k + 1))
    raise RuntimeError(f"{url} {params}: HTTP {r.status_code}")


def _ms(day: str) -> int:
    return int(pd.Timestamp(day, tz="UTC").timestamp() * 1000)


def _binance_funding(s, coin):
    out, start = [], _ms(BINANCE_START[coin]) - DAY
    while True:
        j = _get(s, "https://fapi.binance.com/fapi/v1/fundingRate", {"symbol": f"{coin}USDT", "startTime": start, "limit": 1000})
        if not j:
            break
        out += [(int(x["fundingTime"]), float(x["fundingRate"])) for x in j]
        if len(j) < 1000:
            break
        start = int(j[-1]["fundingTime"]) + 1
    return pd.DataFrame(out, columns=["ms", "rate"])


def _bybit_funding_before(s, coin, end_ms):
    out, end = [], end_ms
    while True:
        j = _get(s, "https://api.bybit.com/v5/market/funding/history",
                 {"category": "inverse", "symbol": f"{coin}USD", "limit": 200, "endTime": end})["result"]["list"]
        if not j:
            break
        out += [(int(x["fundingRateTimestamp"]), float(x["fundingRate"])) for x in j]
        end = int(j[-1]["fundingRateTimestamp"]) - 1
    return pd.DataFrame(out, columns=["ms", "rate"])


def _binance_klines(s, url, coin):
    out, start = [], _ms("2017-01-01")
    while True:
        j = _get(s, url, {"symbol": f"{coin}USDT", "interval": "1d", "startTime": start, "limit": 1000})
        if not j:
            break
        out += [(int(x[0]), float(x[4]), float(x[7])) for x in j]            # open time, close, quote volume
        if len(j) < 1000:
            break
        start = int(j[-1][0]) + DAY
    return pd.DataFrame(out, columns=["ms", "close", "quote_vol"])


def _bybit_oi(s, category, symbol):
    out, end = [], int(time.time() * 1000)
    while True:
        j = _get(s, "https://api.bybit.com/v5/market/open-interest",
                 {"category": category, "symbol": symbol, "intervalTime": "1d", "limit": 200, "endTime": end})["result"]["list"]
        if not j:
            break
        out += [(int(x["timestamp"]), float(x["openInterest"])) for x in j]
        end = int(j[-1]["timestamp"]) - 1
    return pd.DataFrame(out, columns=["ms", "oi"])


def download(coin: str) -> pd.DataFrame:
    """One row per UTC day: funding of the day, perpetual and spot close / volume, open interest at the close (coins)."""
    s = requests.Session()
    s.headers.update(UA)
    fb = _binance_funding(s, coin)
    fy = _bybit_funding_before(s, coin, int(fb["ms"].min()) - 1)
    f = pd.concat([fy, fb]).drop_duplicates("ms").sort_values("ms")
    day = pd.to_datetime(f["ms"] + 60_000, unit="ms").dt.floor("D")           # + 1 min: stamps a few ms early / late stay in their slot
    g = f.groupby(day)["rate"].agg(["sum", "count"])
    fund = g["sum"].where(g["count"] >= 2)                                    # a day needs most of its settlements
    perp = _binance_klines(s, "https://fapi.binance.com/fapi/v1/klines", coin)
    spot = _binance_klines(s, "https://api.binance.com/api/v3/klines", coin)
    for k in (perp, spot):
        k.index = pd.to_datetime(k["ms"], unit="ms")
    oi_inv = _bybit_oi(s, "inverse", f"{coin}USD")
    oi_lin = _bybit_oi(s, "linear", f"{coin}USDT")
    for k in (oi_inv, oi_lin):
        k.index = pd.to_datetime(k["ms"], unit="ms") - pd.Timedelta(days=1)   # the snapshot at D+1 00:00 = the close of day D
    idx = pd.date_range(fund.index.min(), max(fund.index.max(), spot.index.max()), freq="D")
    d = pd.DataFrame(index=idx)
    d["funding"] = fund.reindex(idx)
    d["perp_close"] = perp["close"].reindex(idx)
    d["perp_qvol"] = perp["quote_vol"].reindex(idx)
    d["spot_close"] = spot["close"].reindex(idx)
    d["spot_qvol"] = spot["quote_vol"].reindex(idx)
    d["oi_inverse_usd"] = oi_inv["oi"].reindex(idx)
    d["oi_linear_coins"] = oi_lin["oi"].reindex(idx)
    d = d.iloc[:-1] if d.index[-1] >= pd.Timestamp.utcnow().tz_localize(None).floor("D") else d   # the running day is not closed
    RAW.mkdir(parents=True, exist_ok=True)
    d.to_csv(RAW / f"{coin}_positioning_raw.csv", index_label="date")
    return d


def load_raw(coin: str) -> pd.DataFrame:
    return pd.read_csv(RAW / f"{coin}_positioning_raw.csv", index_col="date", parse_dates=True)


def _z(s: pd.Series, n: int) -> pd.Series:
    return (s - s.rolling(n, min_periods=n // 2).mean()) / s.rolling(n, min_periods=n // 2).std()


def positioning_features(coin: str, raw: pd.DataFrame | None = None) -> pd.DataFrame:
    d = load_raw(coin) if raw is None else raw
    f = pd.DataFrame(index=d.index)
    fu = d["funding"] * 100                                                  # % of the position a day, paid by longs when positive
    f["pos_fund_1d"] = fu
    f["pos_fund_7d"] = fu.rolling(7, min_periods=5).mean()
    f["pos_fund_30d"] = fu.rolling(30, min_periods=20).mean()
    f["pos_fund_7v30"] = f["pos_fund_7d"] - f["pos_fund_30d"]
    f["pos_fund_z90"] = (f["pos_fund_7d"] - fu.rolling(90, min_periods=45).mean()) / fu.rolling(90, min_periods=45).std()
    f["pos_fund_neg30"] = (fu < 0).where(fu.notna()).rolling(30, min_periods=20).mean()
    basis = (d["perp_close"] / d["spot_close"] - 1) * 100
    f["pos_basis_1d"] = basis
    f["pos_basis_7d"] = basis.rolling(7, min_periods=5).mean()
    f["pos_basis_z90"] = _z(f["pos_basis_7d"], 90)
    vr = np.log(d["perp_qvol"] / d["spot_qvol"])
    f["pos_perpvol_7d"] = vr.rolling(7, min_periods=5).mean()
    f["pos_perpvol_z90"] = _z(f["pos_perpvol_7d"], 90)
    oi = d["oi_inverse_usd"] / d["spot_close"] + d["oi_linear_coins"]        # coins; both series needed (no jump when one starts)
    lo = np.log(oi)
    ret7 = np.log(d["spot_close"] / d["spot_close"].shift(7))
    f["pos_oi_chg1"] = lo.diff(1)
    f["pos_oi_chg7"] = lo.diff(7)
    f["pos_oi_chg30"] = lo.diff(30)
    f["pos_oi_z90"] = _z(lo, 90)
    f["pos_oi7_up_price_down"] = f["pos_oi_chg7"] * -np.sign(ret7)           # + : positions grew while the price fell (or shrank while it rose)
    return f


def stress_features(panel: pd.DataFrame | None = None) -> pd.DataFrame:
    """The market panel by calendar day D: the values that hold the closes of the last business day <= D."""
    if panel is None:
        from core import market_context
        panel = market_context.load_panel(refresh=False)
    p = panel.drop(columns=[c for c in CALENDAR if c in panel.columns]).copy()
    p.index = pd.to_datetime(p.index)
    p = p.sort_index().shift(-1)                                             # row B now = known after the close of B
    p = p.iloc[:-1]
    days = pd.date_range(p.index[0], p.index[-1], freq="D")
    p = p.reindex(days).ffill(limit=5)
    return p.rename(columns={c: f"mkt_{c}" for c in p.columns})


def stress_features_strict(panel: pd.DataFrame | None = None) -> pd.DataFrame:
    """The market panel exactly as the app caches it: the row of date D holds what was known after the close of the business
    day BEFORE D. For assets whose bar closes with the US market (SP500, NVDA, GOOGL): the panel's own closes of day D (VIX at
    16:15 New York, futures and FX at 17:00) come minutes to an hour after the stock's close, so day D itself is not used."""
    if panel is None:
        from core import market_context
        panel = market_context.load_panel(refresh=False)
    p = panel.drop(columns=[c for c in CALENDAR if c in panel.columns]).copy()
    p.index = pd.to_datetime(p.index)
    return p.sort_index().rename(columns={c: f"mkt_{c}" for c in p.columns})


def extra_frame(asset: str, strict_stress_only: bool = False) -> pd.DataFrame:
    """mkt_* and pos_* by 'YYYY-MM-DD' for a crypto asset (BTC, ETH); strict_stress_only: mkt_* of stress_features_strict alone
    (the stock test; any asset)."""
    if strict_stress_only:
        out = stress_features_strict()
        out.index = out.index.strftime("%Y-%m-%d")
        return out
    if asset not in BINANCE_START:
        raise ValueError(f"extra inputs are built for BTC and ETH only (their bars close at 24:00 UTC), not {asset}")
    out = stress_features().join(positioning_features(asset), how="outer")
    out.index = out.index.strftime("%Y-%m-%d")
    return out


def check_causal(cut: int = 400) -> bool:
    ok = True
    for coin in BINANCE_START:
        raw = load_raw(coin)
        a, b = positioning_features(coin, raw), positioning_features(coin, raw.iloc[:-cut])
        gap = (a.loc[b.index] - b).abs().max().max()
        same_nan = (a.loc[b.index].isna() == b.isna()).all().all()
        print(f"{coin} positioning: largest change on {len(b)} shared days after removing the last {cut} = {gap:.2e}, same gaps {same_nan}")
        ok &= bool(gap < 1e-9 and same_nan)
    from core import market_context
    panel = market_context.load_panel(refresh=False)
    a, b = stress_features(panel), stress_features(panel.iloc[:-cut])
    gap = (a.loc[b.index] - b).abs().max().max()
    print(f"market panel: largest change on {len(b)} shared days = {gap:.2e}")
    return ok and bool(gap < 1e-9)


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(0 if check_causal() else 1)
    for c in BINANCE_START:
        d = download(c)
        f = positioning_features(c, d)
        print(f"{c}: {len(d)} days {d.index[0].date()} .. {d.index[-1].date()}")
        print("   first day with data: " + ", ".join(f"{k} {d[k].first_valid_index().date()}" for k in d.columns))
        print("   missing days after the first: " + ", ".join(f"{k} {int(d[k].loc[d[k].first_valid_index():].isna().sum())}" for k in d.columns))
        print(f"   {f.shape[1]} inputs: {', '.join(f.columns)}")
