# Research script (2026-09-30 study): idea 6: predicted move size (volatility units) as a filter on favorable entries
# Run from anywhere; outputs go to scripts/research/_work/ (git-ignored).
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import QuantileTransformer
import exp_common as E
from core import regime_model as rm
from core.timesfm_backtest import ASSETS, load_closes

D = E.dataset()
fr = []
for a in ASSETS:
    c = load_closes(a); c = c[c.index >= "2002-01-01"]; lr = np.log(c).diff()
    rv21, rv63, rv252 = lr.rolling(21).std(), lr.rolling(63).std(), lr.rolling(252, min_periods=150).std()
    fr.append(pd.DataFrame({"date": c.index, "asset_id": a, "v21_252": np.log(rv21 / rv252), "v63_252": np.log(rv63 / rv252),
                            "lv63": np.log(rv63 * np.sqrt(252)), "sig21": rv63 * np.sqrt(21)}))
D = D.merge(pd.concat(fr), on=["date", "asset_id"], how="left")
D["mag"] = np.abs(np.log1p(D["fwd"])) / D["sig21"]
OWN = ["v21_252", "v63_252", "lv63"]
FEATS = E.CTX + OWN

def walk_mag(first=2013):
    out = []
    for Y in range(first, int(D["date"].dt.year.max()) + 1):
        t0, t1 = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y+1}-01-01")
        tr = D[(D["date"] <= t0 - pd.Timedelta(days=32)) & D["mag"].notna() & np.isfinite(D["mag"])]
        te = D[(D["date"] >= t0) & (D["date"] < t1)]
        if len(tr) < 5000 or te.empty: continue
        qt = QuantileTransformer(n_quantiles=200, output_distribution="normal", subsample=200000, random_state=0)
        Xtr = np.nan_to_num(qt.fit_transform(tr[FEATS].values)); Xte = np.nan_to_num(qt.transform(te[FEATS].values))
        dm = lambda d: np.array([[1.0 if a == k else 0.0 for k in ASSETS] for a in d["asset_id"].values])
        m = Ridge(alpha=300.0).fit(np.hstack([Xtr, dm(tr)]), np.clip(tr["mag"].values, 0, 6))
        out.append(te[["date", "asset_id"]].assign(pmag=m.predict(np.hstack([Xte, dm(te)]))))
    return pd.concat(out, ignore_index=True)

PM = walk_mag()
chk = D.merge(PM, on=["date", "asset_id"]); chk = chk[chk.mag.notna() & np.isfinite(chk.mag)]
print("predicted vs realised magnitude: corr =", round(np.corrcoef(chk.pmag, chk.mag)[0, 1], 3), " (rank corr", round(chk[["pmag", "mag"]].corr(method="spearman").iloc[0, 1], 3), ")", flush=True)

base = E.walk(D, E.CTX)
sc = rm.add_favorable(base.rename(columns={"p": "p_up"})[["date", "asset_id", "p_up", "y"]], q=0.70).merge(PM, on=["date", "asset_id"], how="left").dropna(subset=["pmag"])
# per-asset expanding thresholds for the predicted magnitude (past only, 32-day embargo), tercile split
tert = []
for a, g in sc.groupby("asset_id"):
    g = g.sort_values("date"); dates = g["date"].values; v = g["pmag"].values
    cut = np.searchsorted(dates, dates - np.timedelta64(32, "D"), side="right")
    hi = np.full(len(g), np.nan); lo = np.full(len(g), np.nan)
    for i in range(len(g)):
        if cut[i] >= 250:
            hi[i], lo[i] = np.quantile(v[: cut[i]], 0.667), np.quantile(v[: cut[i]], 0.333)
    tert.append(g.assign(hi=hi, lo=lo))
S = pd.concat(tert).dropna(subset=["hi"])
S["high"] = S.pmag >= S.hi; S["low"] = S.pmag <= S.lo

def blocks(df, sel):
    b = (df["date"].map(pd.Timestamp.toordinal) // 21).values
    ub, inv = np.unique(b, return_inverse=True)
    y = df["y"].values.astype(float); s = sel.values.astype(float); f = df["favorable"].values.astype(float)
    Sy_f, C_f = np.bincount(inv, y * f), np.bincount(inv, f)
    Sy_s, C_s = np.bincount(inv, y * f * s), np.bincount(inv, f * s)
    rng = np.random.default_rng(0); out = []
    for _ in range(1000):
        j = rng.integers(0, len(ub), len(ub))
        out.append(Sy_s[j].sum() / max(C_s[j].sum(), 1) - Sy_f[j].sum() / max(C_f[j].sum(), 1))
    d = Sy_s.sum() / C_s.sum() - Sy_f.sum() / C_f.sum()
    return d * 100, np.percentile(out, 2.5) * 100, np.percentile(out, 97.5) * 100

F = S[S.favorable]
print(f"favorable rows {len(F)}; up-rate all favorable {F.y.mean()*100:.1f}%")
for nm, col in (("HIGH predicted-magnitude tercile", "high"), ("LOW predicted-magnitude tercile", "low")):
    d, lo, hi = blocks(S, S[col])
    halves = []
    for tag, m in (("13-19", S.date.dt.year <= 2019), ("20-26", S.date.dt.year >= 2020)):
        sub = S[m & S.favorable]; halves.append((sub.loc[sub[col], "y"].mean() - sub.y.mean()) * 100)
    acc = (d >= 2 and lo > 0 and all(h > 0 for h in halves)) if col == "high" else None
    print(f"{nm:34s} up-rate {F.loc[F[col],'y'].mean()*100:.1f}%  lift vs all favorable {d:+.1f}pt [{lo:+.1f},{hi:+.1f}]  halves {halves[0]:+.1f}/{halves[1]:+.1f}  n~{int(F[col].sum()/21)}  ACCEPT={acc}")
