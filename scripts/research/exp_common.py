# Research script (2026-09-30 study): shared harness for ideas 1-6: dataset, walk-forward with any feature list, paired AUC test with block bootstrap and the fixed acceptance rule
# Run from anywhere; outputs go to scripts/research/_work/ (git-ignored).
"""Shared harness: dataset, walk-forward with an arbitrary feature list, paired AUC test with block bootstrap.
Acceptance rule (fixed in advance): pooled dAUC >= +0.004, 95% block-bootstrap CI excludes 0, and dAUC > 0 in BOTH
2013-2019 and 2020-2026."""
import sys, warnings
warnings.filterwarnings("ignore")
from _common import ROOT, WORK
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from core import regime_model as rm, market_context as mc
from core.timesfm_backtest import ASSETS

CTX = list(mc.FEATURES)
_D = {}


def dataset(extra_csv=None, extra_cols=None):
    key = (extra_csv,)
    if key in _D:
        return _D[key]
    D = rm.build_dataset(panel=mc.load_panel(refresh=False))
    if extra_csv:
        X = pd.read_csv(extra_csv, index_col=0, parse_dates=True).rename_axis("date").reset_index().sort_values("date")
        D = pd.merge_asof(D.sort_values("date"), X, on="date", direction="backward", tolerance=pd.Timedelta(days=10))
        D = D.sort_values(["date", "asset_id"]).reset_index(drop=True)
    _D[key] = D
    return D


def walk(D, feats, first=2013, C=0.02):
    out = []
    for Y in range(first, int(D["date"].dt.year.max()) + 1):
        t0, t1 = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y+1}-01-01")
        tr = D[D["date"] <= t0 - pd.Timedelta(days=rm.EMBARGO_DAYS)]
        te = D[(D["date"] >= t0) & (D["date"] < t1)]
        if len(tr) < 5000 or te.empty:
            continue
        m = rm._RegimeLogit(feats, ASSETS, C).fit(tr[feats].values, tr["asset_id"].values, tr["y"].values)
        out.append(te[["date", "asset_id", "y", "fwd"]].assign(p=m.predict_proba(te[feats].values, te["asset_id"].values)))
    return pd.concat(out, ignore_index=True)


def boot(df, a, b, n=400, seed=0):
    rng = np.random.default_rng(seed)
    blocks = (df["date"].map(pd.Timestamp.toordinal) // 21).values
    ub = np.unique(blocks); idx = {u: np.where(blocks == u)[0] for u in ub}
    y = df["y"].values; A = df[a].values; B = df[b].values
    d = []
    for _ in range(n):
        ii = np.concatenate([idx[u] for u in rng.choice(ub, len(ub))])
        if y[ii].min() == y[ii].max():
            continue
        d.append(roc_auc_score(y[ii], A[ii]) - roc_auc_score(y[ii], B[ii]))
    d = np.array(d)
    return d.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)


def compare(base, cand, name, verbose=True):
    """base, cand: walk() outputs (same rows). Returns dict with the acceptance verdict."""
    m = base.rename(columns={"p": "p0"}).merge(cand[["date", "asset_id", "p"]].rename(columns={"p": "p1"}), on=["date", "asset_id"])
    yr = m["date"].dt.year
    r = dict(name=name, AUC_base=roc_auc_score(m.y, m.p0), AUC_new=roc_auc_score(m.y, m.p1))
    r["d_all"] = r["AUC_new"] - r["AUC_base"]
    for tag, sel in (("d_13_19", yr <= 2019), ("d_20_26", yr >= 2020)):
        r[tag] = (roc_auc_score(m.y[sel], m.p1[sel]) - roc_auc_score(m.y[sel], m.p0[sel])) if sel.sum() > 200 else np.nan
    mean, lo, hi = boot(m, "p1", "p0")
    r["ci_lo"], r["ci_hi"] = lo, hi
    yrs = [roc_auc_score(g.y, g.p1) - roc_auc_score(g.y, g.p0) for _, g in m.groupby(yr) if g.y.nunique() > 1]
    r["yrs_better"] = f"{sum(x > 0 for x in yrs)}/{len(yrs)}"
    halves_ok = all((v > 0) for v in (r["d_13_19"], r["d_20_26"]) if not np.isnan(v))
    r["ACCEPT"] = bool(r["d_all"] >= 0.004 and lo > 0 and halves_ok)
    if verbose:
        print(f"{name:34s} AUC {r['AUC_base']:.4f}->{r['AUC_new']:.4f} d={r['d_all']:+.4f} [{lo:+.4f},{hi:+.4f}] "
              f"13-19 {r['d_13_19']:+.4f} 20-26 {r['d_20_26']:+.4f} yrs {r['yrs_better']}  ACCEPT={r['ACCEPT']}", flush=True)
    return r
