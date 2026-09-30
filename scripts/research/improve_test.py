# Research script (2026-09-30 study): three model ideas (vol-scaled time-series momentum, asset-class interactions, logistic+GBM average) paired against core/regime_model.py
# Run from anywhere; outputs go to scripts/research/_work/ (git-ignored).
"""Paired tests of three ideas against the shipped regime model (walk-forward 2013-2026)."""
import sys, warnings
warnings.filterwarnings("ignore")
from _common import ROOT, WORK
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from scipy.special import ndtri
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from core import regime_model as rm, market_context as mc
from core.timesfm_backtest import ASSETS, load_closes

N_Q = 200
GROUP = {"BTC": "crypto", "ETH": "crypto", "GOLD": "metal", "JPY_USD": "fx"}
GROUPS = ["crypto", "metal", "fx"]          # equities are the reference group


def own_features(aid):
    c = load_closes(aid)
    c = c[c.index >= "2002-01-01"]
    lr = np.log(c).diff()
    vol = lr.rolling(252, min_periods=126).std()
    f = pd.DataFrame(index=c.index)
    for h in (21, 63, 126, 252):
        f[f"mom{h}"] = np.log(c / c.shift(h)) / (vol * np.sqrt(h))
    f["trend200"] = np.log(c / c.rolling(200, min_periods=120).mean()) / (vol * np.sqrt(200))
    f["dd252"] = (c / c.rolling(252, min_periods=126).max() - 1) / (vol * np.sqrt(21))
    f["volratio"] = lr.rolling(21, min_periods=15).std() / vol
    f["asset_id"] = aid
    return f.rename_axis("date").reset_index()


panel = mc.load_panel(refresh=False)
D = rm.build_dataset(panel=panel)
OWN = ["mom21", "mom63", "mom126", "mom252", "trend200", "dd252", "volratio"]
own = pd.concat([own_features(a) for a in ASSETS])
D = D.merge(own, on=["date", "asset_id"], how="left")
CTX = mc.FEATURES


def qt_fit(X):
    return np.array([np.nanquantile(X[:, j], np.linspace(0, 1, N_Q + 1)) if np.isfinite(X[:, j]).any() else np.zeros(N_Q + 1) for j in range(X.shape[1])])


def qt_apply(X, Q):
    U = np.zeros_like(X, dtype=float)
    for j in range(X.shape[1]):
        col = X[:, j]; ok = np.isfinite(col)
        if ok.any():
            U[ok, j] = ndtri(np.clip(np.interp(col[ok], Q[j], np.linspace(0, 1, N_Q + 1)), 1e-3, 1 - 1e-3))
    return U


def design(Z_ctx, Z_own, ids, use_own, use_inter, inter_scale):
    parts = [Z_ctx]
    if use_own:
        parts.append(Z_own)
    parts.append(np.array([[1.0 if a == k else 0.0 for k in ASSETS] for a in ids]))
    if use_inter:
        for g in GROUPS:
            m = np.array([1.0 if GROUP.get(a, "equity") == g else 0.0 for a in ids])[:, None]
            parts.append(Z_ctx * m * inter_scale)
            if use_own:
                parts.append(Z_own * m * inter_scale)
    return np.hstack(parts)


def wf_variant(use_own=False, use_inter=False, inter_scale=0.5, C=0.02, gbm=False, first=2013):
    out = []
    for Y in range(first, int(D["date"].dt.year.max()) + 1):
        t0, t1 = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y+1}-01-01")
        tr = D[D["date"] <= t0 - pd.Timedelta(days=rm.EMBARGO_DAYS)]
        te = D[(D["date"] >= t0) & (D["date"] < t1)]
        if len(tr) < 5000 or te.empty:
            continue
        Qc = qt_fit(tr[CTX].values); Qo = qt_fit(tr[OWN].values)
        Ztr_c, Zte_c = qt_apply(tr[CTX].values, Qc), qt_apply(te[CTX].values, Qc)
        Ztr_o, Zte_o = qt_apply(tr[OWN].values, Qo), qt_apply(te[OWN].values, Qo)
        Xtr = design(Ztr_c, Ztr_o, tr["asset_id"].values, use_own, use_inter, inter_scale)
        Xte = design(Zte_c, Zte_o, te["asset_id"].values, use_own, use_inter, inter_scale)
        lr = LogisticRegression(C=C, max_iter=3000).fit(Xtr, tr["y"].values)
        p = lr.predict_proba(Xte)[:, 1]
        if gbm:
            g = HistGradientBoostingClassifier(max_depth=2, learning_rate=0.03, max_iter=200, min_samples_leaf=800,
                                               l2_regularization=10, random_state=0)
            cols = CTX + (OWN if use_own else [])
            g.fit(np.hstack([tr[cols].values, Xtr[:, -len(ASSETS):]]), tr["y"].values)
            pg = g.predict_proba(np.hstack([te[cols].values, Xte[:, -len(ASSETS):]]))[:, 1]
            p = 0.5 * p + 0.5 * pg
        out.append(te[["date", "asset_id", "y"]].assign(p=p))
    return pd.concat(out)


def boot(df, a, b, n=300, seed=0):
    rng = np.random.default_rng(seed)
    blocks = (df["date"].map(pd.Timestamp.toordinal) // 21).values
    ub = np.unique(blocks); idx = {u: np.where(blocks == u)[0] for u in ub}
    d = []
    for _ in range(n):
        ii = np.concatenate([idx[u] for u in rng.choice(ub, len(ub))])
        d.append(roc_auc_score(df["y"].values[ii], df[a].values[ii]) - roc_auc_score(df["y"].values[ii], df[b].values[ii]))
    d = np.array(d); return d.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)


if __name__ == "__main__":
    variants = {
        "V0 shipped": dict(),
        "V1 +own TSMOM": dict(use_own=True),
        "V2 +group interactions": dict(use_inter=True),
        "V3 +own +interactions": dict(use_own=True, use_inter=True),
        "V4 shipped+GBM avg": dict(gbm=True),
        "V5 own+inter+GBM avg": dict(use_own=True, use_inter=True, gbm=True),
    }
    P = {}
    for name, kw in variants.items():
        P[name] = wf_variant(**kw)
        print(name, "done", flush=True)
    base = P["V0 shipped"].rename(columns={"p": "p0"})
    for name, p in P.items():
        m = base.merge(p.rename(columns={"p": "pv"})[["date", "asset_id", "pv"]], on=["date", "asset_id"])
        y = m["y"]; yr = m["date"].dt.year
        r = {"AUC": round(roc_auc_score(y, m.pv), 4)}
        for tag, sel in (("13-19", yr <= 2019), ("20-26", yr >= 2020)):
            r["AUC" + tag] = round(roc_auc_score(y[sel], m.pv[sel]), 4)
            r["d" + tag] = round(roc_auc_score(y[sel], m.pv[sel]) - roc_auc_score(y[sel], m.p0[sel]), 4)
        if name != "V0 shipped":
            d, lo, hi = boot(m, "pv", "p0")
            r["dAUC[95%]"] = f"{d:+.4f} [{lo:+.4f},{hi:+.4f}]"
        yrs = [roc_auc_score(g.y, g.pv) - roc_auc_score(g.y, g.p0) for _, g in m.groupby(yr) if g.y.nunique() > 1]
        r["yrs_better"] = f"{sum(x > 0 for x in yrs)}/{len(yrs)}"
        print(f"{name:26s}", r)
    pd.concat([p.assign(variant=k) for k, p in P.items()]).to_csv(WORK / "improve_test_preds.csv", index=False)
