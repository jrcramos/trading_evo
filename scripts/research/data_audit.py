# Read-only audit of the app's daily price files (2026-10-05). Prints issues per asset; writes nothing to the data folders.
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
ASSETS = ["BTC", "ETH", "GOLD", "GOOGL", "JPY_USD", "MSTR", "NVDA", "SP500", "BRK_B", "WTOIL"]
CRYPTO = {"BTC", "ETH"}

def load(path):
    df = pd.read_csv(path)
    tcol = df.columns[0]
    raw = df[tcol].astype(str)
    idx = pd.to_datetime(raw, utc=True, errors="coerce")
    df.index = idx
    return df, raw

def audit(a, path):
    df, raw = load(path)
    out = []
    n = len(df)
    if df.index.isna().any(): out.append(f"{df.index.isna().sum()} unparseable dates")
    hours = pd.Series(df.index.hour).value_counts().to_dict()
    days = df.index.normalize()
    dup = days.duplicated().sum()
    if dup: out.append(f"{dup} duplicate calendar days, e.g. {list(days[days.duplicated()][:3].date)}")
    if not df.index.is_monotonic_increasing: out.append("dates not sorted")
    if a not in CRYPTO:
        wk = (df.index.dayofweek >= 5).sum()
        if wk: out.append(f"{wk} weekend rows, e.g. {list(df.index[df.index.dayofweek >= 5][:3])}")
    c = df["Close"].astype(float).values; o = df["Open"].astype(float).values; h = df["High"].astype(float).values; l = df["Low"].astype(float).values
    for nm, v in (("Open", o), ("High", h), ("Low", l), ("Close", c)):
        if np.isnan(v).any(): out.append(f"{np.isnan(v).sum()} NaN {nm}")
        if (v <= 0).any(): out.append(f"{(v <= 0).sum()} non-positive {nm}")
    tol = 1e-9
    badhl = (h + tol < np.maximum(o, c)) | (l - tol > np.minimum(o, c)) | (h + tol < l)
    if badhl.any(): out.append(f"{badhl.sum()} bars with High/Low outside Open/Close, e.g. {list(df.index[badhl][:3].date)}")
    gaps = pd.Series(np.diff(days.values).astype("timedelta64[D]").astype(int), index=days[1:])
    lim = 2 if a in CRYPTO else 5
    big = gaps[gaps > lim]
    recent = big[big.index >= pd.Timestamp("2015-01-01", tz="UTC")]
    if len(big): out.append(f"{len(big)} gaps > {lim} days ({len(recent)} since 2015); largest {big.max()} d ending {big.idxmax().date()}; recent: {[(d.date().isoformat(), int(g)) for d, g in recent.items()][:6]}")
    r = np.diff(np.log(c))
    thr = 0.35 if a in CRYPTO or a in ("MSTR", "WTOIL") else 0.20
    jumps = np.where(np.abs(r) > thr)[0]
    if len(jumps):
        out.append(f"{len(jumps)} daily moves > {thr:.0%}: " + ", ".join(f"{df.index[j+1].date()} {np.exp(r[j])-1:+.0%}" + (" (reverts)" if j + 1 < len(r) and r[j] * r[j+1] < 0 and abs(r[j+1]) > 0.7 * abs(r[j]) else "") for j in jumps[:8]))
    flat = (np.diff(c) == 0)
    runs, cur, worst, wend = 0, 0, 0, None
    for i, f in enumerate(flat):
        cur = cur + 1 if f else 0
        if cur > worst: worst, wend = cur, df.index[i+1]
    nflat = int(flat.sum())
    if worst >= 3: out.append(f"{nflat} unchanged closes; longest run {worst} bars ending {wend.date()}")
    ohlc_same = ((o == h) & (h == l) & (l == c)).sum()
    if ohlc_same > 5: out.append(f"{ohlc_same} bars with Open=High=Low=Close (synthetic/filled)")
    vol = df["Volume"].astype(float).values
    if (vol <= 1.0).mean() > 0.01: out.append(f"{(vol <= 1.0).mean():.0%} bars with volume <= 1 (placeholder)")
    vmed = pd.Series(vol).rolling(250, min_periods=50).median().values
    last = df.index[-1]
    head = f"{a:8s} {path.parent.name}/{path.name}: {n} rows {df.index[0].date()}..{last}  hours {dict(list(hours.items())[:3])}"
    return head, out, df

def main():
    res = {}
    for a in ASSETS:
        for d in ("matlab_engine/data", "data_cache"):
            fn = "BTCUSDT_1d.csv" if (a == "BTC" and d == "matlab_engine/data") else f"{a}_1d.csv"
            p = ROOT / d / fn
            if not p.exists(): print(f"{a}: missing {p}"); continue
            head, out, df = audit(a, p)
            res[(a, d)] = df
            print(head)
            for x in out: print("    -", x)
    print("\n== copies agree? (matlab_engine/data vs data_cache, BTC_1d vs BTCUSDT) ==")
    pairs = [((a, "matlab_engine/data"), (a, "data_cache")) for a in ASSETS]
    for k1, k2 in pairs:
        if k1 in res and k2 in res:
            x, y = res[k1]["Close"], res[k2]["Close"]
            x.index = x.index.normalize(); y.index = y.index.normalize()
            j = pd.concat([x, y], axis=1, join="outer")
            only1, only2 = j.iloc[:, 1].isna().sum(), j.iloc[:, 0].isna().sum()
            both = j.dropna()
            diff = (both.iloc[:, 0] / both.iloc[:, 1] - 1).abs()
            print(f"{k1[0]:8s} rows only in matlab {only1}, only in cache {only2}, close diff > 0.1%: {(diff > 0.001).sum()} (max {diff.max():.2%})")
    b1, _ = load(ROOT / "matlab_engine/data/BTC_1d.csv"); b2, _ = load(ROOT / "matlab_engine/data/BTCUSDT_1d.csv")
    print(f"BTC_1d vs BTCUSDT_1d: rows {len(b1)} vs {len(b2)}, identical closes: {np.allclose(b1['Close'].values, b2['Close'].values) if len(b1)==len(b2) else 'n/a'}")

main()
