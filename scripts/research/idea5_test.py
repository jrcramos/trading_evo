# Research script (2026-09-30 study): idea 5: train on several horizons (10/15/21/30 days), score on 21 days
# Run from anywhere; outputs go to scripts/research/_work/ (git-ignored).
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import exp_common as E
from core import regime_model as rm
from core.timesfm_backtest import ASSETS, load_closes

D = E.dataset()
HS = [10, 15, 21, 30]
cols = {}
for h in HS:
    fr = []
    for a in ASSETS:
        c = load_closes(a); c = c[c.index >= "2003-01-01"]
        f = c.shift(-h) / c - 1.0
        fr.append(pd.DataFrame({"date": c.index, "asset_id": a, f"fwd{h}": f.values}))
    D = D.merge(pd.concat(fr), on=["date", "asset_id"], how="left")
for h in HS:
    D[f"y{h}"] = np.where(D[f"fwd{h}"].isna(), np.nan, (D[f"fwd{h}"] > 0).astype(float))

def walk_multi(hs, weights=None, C=0.02, first=2013, embargo=45):
    out = []
    for Y in range(first, int(D["date"].dt.year.max()) + 1):
        t0, t1 = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y+1}-01-01")
        tr_all = D[D["date"] <= t0 - pd.Timedelta(days=embargo)]
        te = D[(D["date"] >= t0) & (D["date"] < t1)]
        if len(tr_all) < 5000 or te.empty: continue
        zs = []
        for h in hs:
            tr = tr_all[tr_all[f"y{h}"].notna()]
            m = rm._RegimeLogit(E.CTX, ASSETS, C).fit(tr[E.CTX].values, tr["asset_id"].values, tr[f"y{h}"].values.astype(int))
            p = np.clip(m.predict_proba(te[E.CTX].values, te["asset_id"].values), 1e-4, 1 - 1e-4)
            zs.append(np.log(p / (1 - p)))
        z = np.average(zs, axis=0, weights=weights)
        out.append(te[["date", "asset_id", "y", "fwd"]].assign(p=1 / (1 + np.exp(-z))))
    return pd.concat(out, ignore_index=True)

base = walk_multi([21])                                    # the shipped model (same 45-day embargo, so a fair comparison)
E.compare(base, walk_multi(HS), "PRIMARY: avg of h in {10,15,21,30}")
E.compare(base, walk_multi([15, 21, 30]), "robustness: h in {15,21,30}")
E.compare(base, walk_multi([21, 30]), "robustness: h in {21,30}")
E.compare(base, walk_multi([10, 21]), "robustness: h in {10,21}")
