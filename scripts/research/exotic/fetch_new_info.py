# Lane A idea 6: download the reachable free on-chain / options-implied-vol histories into scripts/research/_work/exotic/ (read-only on the repo).
import requests, pandas as pd, time, json
from pathlib import Path
OUT = Path(__file__).resolve().parents[1] / "_work" / "exotic"
OUT.mkdir(parents=True, exist_ok=True)
METRICS = "CapMVRVCur,FlowInExNtv,FlowOutExNtv,FlowInExUSD,FlowOutExUSD,SplyExNtv,SplyCur,AdrActCnt,TxCnt,TxTfrCnt,HashRate,FeeTotNtv,CapMrktCurUSD,PriceUSD,AdrBalCnt,IssTotNtv"


def coinmetrics(asset):
    url = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
    params = dict(assets=asset, metrics=METRICS, frequency="1d", start_time="2009-01-01", page_size=10000)
    rows = []
    while True:
        r = requests.get(url, params=params, timeout=60)
        r.raise_for_status()
        j = r.json()
        rows += j["data"]
        if "next_page_url" in j and j["next_page_url"]:
            url, params = j["next_page_url"], None
        else:
            break
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"]).dt.tz_localize(None).dt.normalize()
    df = df.drop(columns=["asset"]).set_index("time").apply(pd.to_numeric, errors="coerce")
    return df


def deribit_dvol(cur):
    out = []
    end = int(time.time() * 1000)
    start = 1609459200000      # 2021-01-01
    while start < end:
        r = requests.get("https://www.deribit.com/api/v2/public/get_volatility_index_data",
                         params=dict(currency=cur, start_timestamp=start, end_timestamp=min(end, start + 800 * 86400000), resolution=86400), timeout=60)
        r.raise_for_status()
        d = r.json()["result"]["data"]
        out += d
        start += 800 * 86400000
        time.sleep(0.3)
    df = pd.DataFrame(out, columns=["t", "o", "h", "l", "c"]).drop_duplicates("t")
    df["time"] = pd.to_datetime(df["t"], unit="ms").dt.normalize()
    return df.set_index("time")[["c"]].rename(columns={"c": "dvol"})


if __name__ == "__main__":
    for a in ("btc", "eth"):
        df = coinmetrics(a)
        df.to_csv(OUT / f"cm_{a}.csv")
        print(a, df.shape, df.index.min().date(), df.index.max().date())
        print(df.notna().groupby(df.index.year).mean().round(2).T.to_string()[:1500])
    for c in ("BTC", "ETH"):
        df = deribit_dvol(c)
        df.to_csv(OUT / f"dvol_{c.lower()}.csv")
        print("dvol", c, df.shape, df.index.min().date(), df.index.max().date())
