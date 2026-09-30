# Research script (2026-09-30 study): idea 1 data: full-history credit spread, Fed liquidity, claims, stress, policy uncertainty, Nasdaq/Russell vol, CFTC positioning
# Run from anywhere; outputs go to scripts/research/_work/ (git-ignored).
"""Idea 1: free context data not yet used - full-history credit spread, Fed liquidity, claims, stress, policy uncertainty,
Nasdaq/Russell vol, CFTC positioning. Each series gets its publication lag; everything shifted one more day at the end."""
import io, zipfile, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, requests
from _common import WORK

START = "2000-01-01"
idx = pd.date_range(START, pd.Timestamp.today().normalize(), freq="D")


def fred(s):
    r = requests.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}", timeout=30)
    d = pd.read_csv(io.StringIO(r.text)); d.columns = ["date", "v"]
    d["date"] = pd.to_datetime(d["date"]); d["v"] = pd.to_numeric(d["v"], errors="coerce")
    return d.dropna().set_index("date")["v"]


def avail(s, lag_days, ffill_limit=14):
    """put each observation on the date it became public, then carry forward"""
    s = s.copy(); s.index = s.index + pd.Timedelta(days=lag_days)
    s = s[~s.index.duplicated(keep="last")]
    return s.reindex(idx.union(s.index)).sort_index().ffill(limit=ffill_limit).reindex(idx)


def pct_rank(s, w=504):
    return s.rolling(w, min_periods=126).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)


def cot(year):
    r = requests.get(f"https://www.cftc.gov/files/dea/history/deacot{year}.zip", timeout=60)
    r.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(r.content))
    return pd.read_csv(z.open(z.namelist()[0]), low_memory=False)


MARKETS = {
    "es": "E-MINI S&P 500 STOCK INDEX - CHICAGO MERCANTILE EXCHANGE",
    "nq": "NASDAQ-100 STOCK INDEX (MINI) - CHICAGO MERCANTILE EXCHANGE",
    "gold": "GOLD - COMMODITY EXCHANGE INC.",
    "jpy": "JAPANESE YEN - CHICAGO MERCANTILE EXCHANGE",
    "t10": "10-YEAR U.S. TREASURY NOTES - CHICAGO BOARD OF TRADE",
    "oil": "CRUDE OIL, LIGHT SWEET - NEW YORK MERCANTILE EXCHANGE",
    "vix": "VIX FUTURES - CBOE FUTURES EXCHANGE",
}


def build():
    F = pd.DataFrame(index=idx)
    # ---- credit (full history)
    baa = avail(fred("BAA10Y"), 1)
    F["baa10y"] = baa
    F["baa10y_chg21"] = baa - baa.shift(21)
    F["baa10y_chg63"] = baa - baa.shift(63)
    F["baa10y_pct"] = pct_rank(baa)
    # ---- Fed liquidity
    walcl = avail(fred("WALCL"), 2, 10) / 1000.0            # $bn
    tga = avail(fred("WTREGEN"), 2, 10) / 1000.0
    rrp = avail(fred("RRPONTSYD"), 1, 10).fillna(0.0)       # $bn (0 before the facility existed)
    net = walcl - tga - rrp
    F["netliq_chg4w"] = np.log(net / net.shift(28))
    F["netliq_chg13w"] = np.log(net / net.shift(91))
    F["walcl_chg13w"] = np.log(walcl / walcl.shift(91))
    F["tga_chg4w"] = tga - tga.shift(28)
    F["rrp_lvl"] = rrp
    F["rrp_chg21"] = rrp - rrp.shift(21)
    # ---- labour market / stress / uncertainty
    ic = fred("ICSA"); ic4 = ic.rolling(4).mean()
    ic4a = avail(ic4, 5, 14)
    F["claims_ratio"] = ic4a / ic4a.rolling(364, min_periods=200).min()
    F["claims_chg13w"] = np.log(ic4a / ic4a.shift(91))
    st = avail(fred("STLFSI4"), 6, 14)
    F["stlfsi"] = st
    F["stlfsi_chg13w"] = st - st.shift(91)
    epu = avail(fred("USEPUINDXD"), 2, 7)
    F["epu_ratio"] = np.log(epu.rolling(30, min_periods=20).mean() / epu.rolling(252, min_periods=150).mean())
    vix = avail(fred("VIXCLS"), 0, 5); vxn = avail(fred("VXNCLS"), 0, 5); rvx = avail(fred("RVXCLS"), 0, 5)
    F["vxn_vix"] = vxn / vix
    F["rvx_vix"] = rvx / vix
    # ---- CFTC positioning (as-of Tuesday, released Friday -> usable Saturday)
    frames = [cot(y) for y in range(2003, pd.Timestamp.today().year + 1)]
    C = pd.concat(frames, ignore_index=True)
    C["d"] = pd.to_datetime(C["As of Date in Form YYYY-MM-DD"])
    for k, name in MARKETS.items():
        m = C[C["Market and Exchange Names"] == name].sort_values("d").drop_duplicates("d").set_index("d")
        if len(m) < 300:
            print("COT sparse", k, len(m)); continue
        oi = m["Open Interest (All)"].astype(float)
        nc = (m["Noncommercial Positions-Long (All)"].astype(float) - m["Noncommercial Positions-Short (All)"].astype(float)) / oi
        z = (nc - nc.rolling(156, min_periods=80).mean()) / nc.rolling(156, min_periods=80).std()
        F[f"cot_{k}_nc"] = avail(nc, 4, 14)
        F[f"cot_{k}_z"] = avail(z, 4, 14)
        F[f"cot_{k}_chg4"] = avail(nc - nc.shift(4), 4, 14)
    return F.shift(1)          # value under date D uses information public through D-1


if __name__ == "__main__":
    F = build()
    F.to_csv(WORK / "idea1_panel.csv")
    print(F.shape, F.index.min().date(), F.index.max().date())
    print(F.notna().mean().round(2).to_string())
