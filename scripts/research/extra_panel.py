# Research script (2026-09-30 study): asset-specific data panel (funding, Fear&Greed, stablecoins, real yields, rate differentials, relative strength)
# Run from anywhere; outputs go to scripts/research/_work/ (git-ignored).
"""Asset-specific information panels (strictly causal: everything lagged >= 1 business day)."""
import io, warnings, time
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, yfinance as yf, requests
from _common import WORK

START = "2003-01-01"


def yf1(t):
    d = yf.download(t, start=START, progress=False, auto_adjust=True)["Close"]
    d = d.iloc[:, 0] if isinstance(d, pd.DataFrame) else d
    d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
    return d[~d.index.duplicated()].rename(t)


def fred(s):
    r = requests.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}", timeout=30)
    d = pd.read_csv(io.StringIO(r.text)); d.columns = ["date", "v"]
    d["date"] = pd.to_datetime(d["date"]); d["v"] = pd.to_numeric(d["v"], errors="coerce")
    return d.dropna().set_index("date")["v"]


def funding(sym):
    rows, start = [], 1500000000000
    while True:
        r = requests.get("https://fapi.binance.com/fapi/v1/fundingRate", params={"symbol": sym, "limit": 1000, "startTime": start}, timeout=30).json()
        if not r: break
        rows += r
        if len(r) < 1000: break
        start = r[-1]["fundingTime"] + 1
        time.sleep(0.2)
    d = pd.DataFrame(rows)
    d["date"] = pd.to_datetime(d["fundingTime"], unit="ms").dt.normalize()
    d["fundingRate"] = d["fundingRate"].astype(float)
    return d.groupby("date")["fundingRate"].sum()   # daily total funding paid by longs


def pct_rank(s, w=504):
    return s.rolling(w, min_periods=126).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)


def build():
    tk = ["^SOX", "^NDX", "SMH", "RSP", "SPY", "IWD", "IWF", "SI=F", "GDX", "GLD", "GC=F", "^N225", "EWJ", "BTC-USD", "ETH-USD", "^GSPC", "^GVZ"]
    P = pd.concat([yf1(t) for t in tk], axis=1).sort_index()
    idx = pd.date_range(P.index.min(), P.index.max(), freq="D")   # daily incl. weekends (crypto); merge_asof handles the rest
    P = P.reindex(idx).ffill(limit=5)
    ret = lambda s, n: np.log(s / s.shift(n))
    F = pd.DataFrame(index=idx)
    # ---- crypto
    fb, fe = funding("BTCUSDT").reindex(idx), funding("ETHUSDT").reindex(idx)
    fa = pd.concat([fb, fe], axis=1).mean(axis=1)
    F["fund_7d"] = fa.rolling(7, min_periods=5).mean()
    F["fund_30d"] = fa.rolling(30, min_periods=20).mean()
    F["fund_z90"] = (F["fund_7d"] - fa.rolling(90, min_periods=60).mean()) / fa.rolling(90, min_periods=60).std()
    fng = requests.get("https://api.alternative.me/fng/?limit=0&format=json", timeout=30).json()["data"]
    g = pd.Series({pd.to_datetime(int(x["timestamp"]), unit="s").normalize(): float(x["value"]) for x in fng}).sort_index().reindex(idx).ffill(limit=5)
    F["fng"] = g
    F["fng_chg7"] = g - g.shift(7)
    st = requests.get("https://stablecoins.llama.fi/stablecoincharts/all", timeout=30).json()
    sc = pd.Series({pd.to_datetime(int(x["date"]), unit="s").normalize(): float(x["totalCirculatingUSD"]["peggedUSD"]) for x in st}).sort_index().reindex(idx).ffill()
    F["stable_g30"] = ret(sc, 30)
    F["stable_g90"] = ret(sc, 90)
    F["ethbtc_m21"] = ret(P["ETH-USD"] / P["BTC-USD"], 21)
    F["ethbtc_m63"] = ret(P["ETH-USD"] / P["BTC-USD"], 63)
    F["btc_spx_rel63"] = ret(P["BTC-USD"] / P["^GSPC"], 63)
    F["btc_r21"] = ret(P["BTC-USD"], 21)
    F["btc_r63"] = ret(P["BTC-USD"], 63)
    F["btc_dd252"] = P["BTC-USD"] / P["BTC-USD"].rolling(252, min_periods=120).max() - 1
    # ---- gold
    real = fred("DFII10").reindex(idx).ffill(limit=5)
    be = fred("T10YIE").reindex(idx).ffill(limit=5)
    F["real10"] = real
    F["real10_chg21"] = real - real.shift(21)
    F["real10_chg63"] = real - real.shift(63)
    F["be10"] = be
    F["be10_chg63"] = be - be.shift(63)
    F["gsr_m63"] = ret(P["GC=F"] / P["SI=F"], 63)
    F["gdx_gld_m63"] = ret(P["GDX"] / P["GLD"], 63)
    F["gvz"] = P["^GVZ"]
    F["gvz_pct"] = pct_rank(P["^GVZ"])
    # ---- JPY (monthly OECD series published with a lag of about 6-8 weeks)
    jp10 = fred("IRLTLT01JPM156N"); jp10.index = jp10.index + pd.Timedelta(days=60)
    jps = fred("IRSTCI01JPM156N"); jps.index = jps.index + pd.Timedelta(days=60)
    us10 = fred("DGS10").reindex(idx).ffill(limit=5); us2 = fred("DGS2").reindex(idx).ffill(limit=5)
    jp10 = jp10.reindex(idx, method="ffill"); jps = jps.reindex(idx, method="ffill")
    F["us_jp_10y"] = us10 - jp10
    F["us_jp_10y_chg63"] = F["us_jp_10y"] - F["us_jp_10y"].shift(63)
    F["us2_jp_short"] = us2 - jps
    F["n225_spx_m63"] = ret(P["^N225"] / P["^GSPC"], 63)
    F["ewj_spy_m63"] = ret(P["EWJ"] / P["SPY"], 63)
    # ---- equities
    F["sox_spx_m21"] = ret(P["^SOX"] / P["^GSPC"], 21)
    F["sox_spx_m63"] = ret(P["^SOX"] / P["^GSPC"], 63)
    F["smh_r63"] = ret(P["SMH"], 63)
    F["ndx_spx_m21"] = ret(P["^NDX"] / P["^GSPC"], 21)
    F["ndx_spx_m63"] = ret(P["^NDX"] / P["^GSPC"], 63)
    F["gv_m63"] = ret(P["IWF"] / P["IWD"], 63)
    F["gv_m21"] = ret(P["IWF"] / P["IWD"], 21)
    F["rsp_spy_m21"] = ret(P["RSP"] / P["SPY"], 21)
    F["rsp_spy_m63"] = ret(P["RSP"] / P["SPY"], 63)
    return F.shift(1)   # value under date D uses information through D-1


if __name__ == "__main__":
    F = build()
    F.to_csv(WORK / "extra_panel.csv")
    print(F.shape, F.index.min().date(), F.index.max().date())
    print(F.notna().mean().round(2).to_string())
