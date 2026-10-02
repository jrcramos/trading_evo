# Research script (2026-10-01): build the largest free daily-price universe for a "pretrain on everything, apply to my assets" test.
# Run from the repo root: python scripts/research/global_nn/build_universe.py     (needs network; cached under scripts/research/_work/global_nn/)
"""
Sources (all public, free):
  * Ken French data library: 49 industry portfolios + the market, daily, 1926 onward. Survivor-free (they hold every listed
    stock of the day), so they are the honest control for "does it generalise", and they supply the 1926-1962 history.
  * Yahoo Finance (adjusted for splits and dividends): world indices (S&P 500 back to 1927), today's S&P 500 and S&P 400
    members (history from 1962 where it exists; SURVIVOR-BIASED: today's winners), sector/asset-class ETFs, crypto, futures.
  * FRED: daily FX rates from 1971 and WTI crude from 1986.
Output: universe.npz = per-series dates and daily log returns (cleaned), plus meta.json with the asset class of each series.
"""
import io
import json
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "scripts" / "research" / "_work" / "global_nn"
RAW = WORK / "raw"
RAW.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0"}
MIN_BARS = 1000
REFRESH = "--refresh" in sys.argv     # re-download everything instead of reusing the cached raw files
CLIP = 0.5            # |daily log return| above this is treated as a data error (a split that Yahoo failed to adjust, a bad tick)

INDICES = ["^GSPC", "^IXIC", "^RUT", "^DJI", "^FTSE", "^N225", "^HSI", "^GDAXI", "^FCHI", "^AXJO", "^BVSP", "^GSPC", "^GSPTSE",
           "^STOXX50E", "^KS11", "^TWII", "^NSEI", "^BSESN", "^STI", "^MXX", "^JKSE", "^NZ50", "^IBEX", "^SSMI", "^AEX", "^BFX",
           "^MID", "^OEX", "^NDX", "^XAX", "^NYA", "^SP600", "^TNX", "^IRX"]   # yields are not prices; dropped below by class
ETFS = ["SPY", "QQQ", "IWM", "DIA", "XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLY", "XLU", "XLB", "SMH", "EEM", "EFA", "VGK",
        "EWJ", "VWO", "TLT", "IEF", "SHY", "HYG", "LQD", "GLD", "SLV", "USO", "UNG", "DBA", "GSG", "IAU", "EWZ", "FXI", "EWG",
        "EWU", "EWY", "EWT", "EWH", "EWC", "EWA", "EWW", "EZA", "INDA", "ARKK", "SOXX", "IYR", "VNQ", "KRE", "XBI", "IBB", "XOP",
        "XME", "ITB", "JNK", "EMB", "BND", "AGG", "TIP", "MDY", "IJR", "IJH", "VTI", "VEA", "VWO", "SCHD", "VIG", "VYM"]
CRYPTO = ["BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD", "ADA-USD", "DOGE-USD", "AVAX-USD", "LINK-USD", "BCH-USD", "LTC-USD",
          "NEAR-USD", "DOT-USD", "ATOM-USD", "XLM-USD", "ETC-USD", "TRX-USD"]
FUTURES = ["GC=F", "SI=F", "CL=F", "NG=F", "HG=F", "ZC=F", "ZS=F", "ZW=F", "PL=F", "PA=F", "KC=F", "SB=F", "CT=F", "HO=F", "RB=F",
           "LE=F", "ES=F", "NQ=F", "YM=F", "RTY=F", "ZN=F", "ZB=F"]
FX = ["EURUSD=X", "JPY=X", "GBPUSD=X", "AUDUSD=X", "CAD=X", "CHF=X", "NZDUSD=X", "EURGBP=X", "EURJPY=X", "GBPJPY=X", "MXN=X", "CNY=X",
      "INR=X", "BRL=X", "ZAR=X", "KRW=X", "SGD=X", "HKD=X", "SEK=X", "NOK=X", "TRY=X"]
EXTRA_STOCKS = ["MSTR", "COIN", "MARA", "RIOT", "BRK-B", "GOOGL", "NVDA"]       # the user's single names, in case they are not index members
FRED_FX = {"DEXJPUS": "JPY", "DEXUSEU": "EUR", "DEXUSUK": "GBP", "DEXCAUS": "CAD", "DEXSZUS": "CHF", "DEXUSAL": "AUD", "DEXUSNZ": "NZD",
           "DEXCHUS": "CNY", "DEXINUS": "INR", "DEXKOUS": "KRW", "DEXMXUS": "MXN", "DEXBZUS": "BRL", "DEXSFUS": "ZAR", "DEXTAUS": "TWD",
           "DEXHKUS": "HKD", "DEXSIUS": "SGD", "DEXSDUS": "SEK", "DEXNOUS": "NOK", "DEXDNUS": "DKK"}
FRED_OTHER = {"DCOILWTICO": "WTI", "DCOILBRENTEU": "BRENT"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def french():
    out = {}
    for name, url, kind in (
        ("49", "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_daily_CSV.zip", "ind"),
        ("fac", "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip", "fac"),
    ):
        path = RAW / f"french_{name}.zip"
        if REFRESH or not path.exists():
            path.write_bytes(requests.get(url, headers=UA, timeout=60).content)
        z = zipfile.ZipFile(path)
        text = z.read(z.namelist()[0]).decode("latin-1")
        lines = text.splitlines()
        # the first table: a header line starting with a comma, then rows 'YYYYMMDD,v,v,...' until a blank line
        start = next(i for i, l in enumerate(lines) if re.match(r"^\s*,", l))
        rows = []
        for l in lines[start + 1:]:
            if not re.match(r"^\s*\d{8}", l):
                break
            rows.append(l)
        cols = [c.strip() for c in lines[start].split(",")][1:]
        df = pd.read_csv(io.StringIO("\n".join(rows)), header=None, names=["date"] + cols)
        df["date"] = pd.to_datetime(df["date"].astype(str).str.strip(), format="%Y%m%d")
        df = df.set_index("date").replace([-99.99, -999], np.nan)
        if kind == "ind":
            for c in df.columns:
                s = np.log1p(df[c].dropna() / 100.0)
                out[f"FF49_{c}"] = (s, "ff")
        else:
            mkt = np.log1p((df["Mkt-RF"] + df["RF"]) / 100.0).dropna()
            out["FF_MKT"] = (mkt, "ff")
    log(f"french: {len(out)} series, {min(v[0].index.min() for v in out.values()).date()} .. {max(v[0].index.max() for v in out.values()).date()}")
    return out


def fred(ids):
    out = {}
    fails = 0
    for sid, label in ids.items():
        path = RAW / f"fred_{sid}.csv"
        if REFRESH or not path.exists():
            if fails >= 3:
                continue                    # FRED is unreachable right now: give up quickly, it is only a nice-to-have
            try:
                r = requests.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}", headers=UA, timeout=10)
            except Exception as e:
                fails += 1
                log(f"  fred {sid} skipped: {type(e).__name__}")
                continue
            if r.status_code != 200:
                continue
            path.write_text(r.text)
        d = pd.read_csv(path)
        d.columns = ["date", "v"]
        d["date"] = pd.to_datetime(d["date"])
        d["v"] = pd.to_numeric(d["v"], errors="coerce")
        s = d.dropna().set_index("date")["v"]
        s = s[s > 0]
        if len(s) > MIN_BARS:
            out[f"FRED_{label}"] = (np.log(s).diff().dropna(), "fx" if sid in FRED_FX else "commodity")
    log(f"fred: {len(out)} series")
    return out


def wiki_tickers(url, col="Symbol"):
    html = requests.get(url, headers=UA, timeout=60).text
    for t in pd.read_html(io.StringIO(html)):
        if col in t.columns:
            return [str(x).replace(".", "-").strip() for x in t[col].dropna().tolist()]
    return []


def yahoo(tickers, kind, batch=40):
    import yfinance as yf
    out = {}
    tickers = list(dict.fromkeys(tickers))
    for i in range(0, len(tickers), batch):
        chunk = tickers[i: i + batch]
        cache = RAW / f"yahoo_{kind}_{i:05d}.parquet"
        if cache.exists() and not REFRESH:
            px = pd.read_parquet(cache)
        else:
            px = None
            for attempt in range(3):
                try:
                    d = yf.download(chunk, start="1925-01-01", progress=False, auto_adjust=True, group_by="column", threads=True)
                    px = d["Close"] if isinstance(d.columns, pd.MultiIndex) else d[["Close"]].rename(columns={"Close": chunk[0]})
                    break
                except Exception as e:
                    log(f"  retry {kind} batch {i}: {e}")
                    time.sleep(3 + 3 * attempt)
            if px is None:
                continue
            px.to_parquet(cache)
        for t in px.columns:
            s = px[t].dropna()
            s = s[s > 0]
            if len(s) >= MIN_BARS:
                out[f"Y_{t}"] = (np.log(s).diff().dropna(), kind)
        log(f"  yahoo {kind}: {min(i + batch, len(tickers))}/{len(tickers)}  kept {len(out)}")
    return out


def clean(series):
    keep, dropped = {}, []
    for name, (s, kind) in series.items():
        s = s[~s.index.duplicated()].sort_index().astype("float64")
        s = s[np.isfinite(s)]
        if len(s) < MIN_BARS:
            continue
        clipped = (s.abs() > CLIP).mean()
        zeros = (s == 0).mean()
        if clipped > 0.005 or zeros > 0.30:
            dropped.append((name, round(clipped, 4), round(zeros, 3)))
            continue
        keep[name] = (s.clip(-CLIP, CLIP), kind)
    log(f"clean: kept {len(keep)}, dropped {len(dropped)} (bad data)  e.g. {dropped[:5]}")
    return keep


def main():
    allv = {}
    allv.update(french())
    allv.update(fred({**FRED_FX, **FRED_OTHER}))
    sp500 = wiki_tickers("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")
    sp400 = wiki_tickers("https://en.wikipedia.org/wiki/List_of_S%26P_400_companies")
    log(f"S&P 500 tickers {len(sp500)}, S&P 400 tickers {len(sp400)}")
    allv.update(yahoo([t for t in INDICES if t not in ("^TNX", "^IRX")], "index"))
    allv.update(yahoo(ETFS, "etf"))
    allv.update(yahoo(CRYPTO, "crypto"))
    allv.update(yahoo(FUTURES, "commodity"))
    allv.update(yahoo(FX, "fx"))
    allv.update(yahoo(sp500 + EXTRA_STOCKS, "stock"))
    allv.update(yahoo(sp400, "stock400"))
    allv = clean(allv)
    names = sorted(allv)
    kinds = [allv[n][1] for n in names]
    dates = [allv[n][0].index.values.astype("datetime64[D]").astype("int32") for n in names]
    rets = [allv[n][0].values.astype("float32") for n in names]
    np.savez_compressed(WORK / "universe.npz", names=np.array(names), kinds=np.array(kinds),
                        offsets=np.cumsum([0] + [len(d) for d in dates]), dates=np.concatenate(dates), rets=np.concatenate(rets))
    by = pd.Series(kinds).value_counts().to_dict()
    first = pd.Series({n: allv[n][0].index.min() for n in names})
    log(f"saved {len(names)} series, {sum(len(d) for d in dates):,} daily returns; by class {by}")
    log(f"history: series starting before 1950: {(first < '1950-01-01').sum()}, before 1970: {(first < '1970-01-01').sum()}, before 1990: {(first < '1990-01-01').sum()}")
    (WORK / "meta.json").write_text(json.dumps({"names": names, "kinds": kinds, "by_class": by}))


if __name__ == "__main__":
    main()
