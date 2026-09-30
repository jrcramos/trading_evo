# Research script (2026-09-30 study): idea 2: fit a stack of KNN statistics + context instead of hand-gating (KNN exports exist from ~2018)
# Run from anywhere; outputs go to scripts/research/_work/ (git-ignored).
import sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import exp_common as E
from _common import ROOT
from core import regime_model as rm
from core.timesfm_backtest import ASSETS, load_closes

D = E.dataset()
base = E.walk(D, E.CTX)                                     # shipped model, out-of-fold, 2013+
# ---- KNN production exports (2018+)
K = []
for a in ASSETS:
    o = pd.read_csv(ROOT / "matlab_engine" / "data" / f"{a}_oos_predictions.csv", parse_dates=["date"])
    c = load_closes(a); lr = np.log(c).diff(); vol = lr.rolling(21, min_periods=15).std()
    o = o.merge(vol.rename("vol21").rename_axis("date").reset_index(), on="date", how="left")
    o["asset_id"] = a
    K.append(o)
K = pd.concat(K, ignore_index=True)
K["knn_vote"] = K.raw_dir * K.confidence
K["knn_coh"] = K.raw_dir * K.coherence.fillna(0.0) if "coherence" in K else 0.0
K["knn_pred_z"] = (K.pred_cum_return / (K.vol21.clip(lower=1e-4) * np.sqrt(21))).clip(-5, 5).fillna(0.0)
K["knn_active"] = K.active_dir
K["r2"] = (K.regime == 2).astype(float); K["r3"] = (K.regime == 3).astype(float)
KF = ["knn_vote", "knn_coh", "knn_pred_z", "knn_active", "r2", "r3"]
M = base.merge(K[["date", "asset_id"] + KF], on=["date", "asset_id"], how="inner")
M["z"] = np.log(np.clip(M.p, 1e-4, 1 - 1e-4) / (1 - np.clip(M.p, 1e-4, 1 - 1e-4)))
print("rows with KNN:", len(M), M.date.min().date(), M.date.max().date(), flush=True)

def stack(feats, C=0.1, first=2021, name=""):
    out = []
    for Y in range(first, int(M.date.dt.year.max()) + 1):
        t0, t1 = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y+1}-01-01")
        tr = M[M.date <= t0 - pd.Timedelta(days=32)]; te = M[(M.date >= t0) & (M.date < t1)]
        if len(tr) < 3000 or te.empty: continue
        mu, sd = tr[feats].mean(), tr[feats].std() + 1e-9
        lr = LogisticRegression(C=C, max_iter=2000).fit(((tr[feats] - mu) / sd).values, tr.y.values)
        out.append(te[["date", "asset_id", "y", "fwd"]].assign(p=lr.predict_proba(((te[feats] - mu) / sd).values)[:, 1]))
    return pd.concat(out, ignore_index=True)

def halves(m, a="p0", b="p1"):
    yr = m.date.dt.year
    return {t: roc_auc_score(m.y[s], m[b][s]) - roc_auc_score(m.y[s], m[a][s]) for t, s in (("21-23", yr <= 2023), ("24-26", yr >= 2024))}

b21 = base[base.date.dt.year >= 2021]
variants = {"S1 stack: ctx logit + KNN stats": ["z"] + KF,
            "S2 stack: ctx logit + KNN vote only": ["z", "knn_vote"],
            "S3 stack: ctx logit + vote + active": ["z", "knn_vote", "knn_active"],
            "S0 KNN stats only (reference)": KF}
for name, feats in variants.items():
    for C in (0.05, 0.5):
        cand = stack(feats, C)
        m = b21.rename(columns={"p": "p0"}).merge(cand[["date", "asset_id", "p"]].rename(columns={"p": "p1"}), on=["date", "asset_id"])
        if name.startswith("S0"):
            print(f"{name:40s} C={C}: AUC KNN-only {roc_auc_score(m.y, m.p1):.4f} vs ctx-only {roc_auc_score(m.y, m.p0):.4f}"); continue
        r = E.compare(b21, cand, f"{name} C={C}", verbose=False)
        h = halves(m)
        ok = r["d_all"] >= 0.004 and r["ci_lo"] > 0 and all(v > 0 for v in h.values())
        print(f"{name:40s} C={C}: AUC {r['AUC_base']:.4f}->{r['AUC_new']:.4f} d={r['d_all']:+.4f} [{r['ci_lo']:+.4f},{r['ci_hi']:+.4f}] halves 21-23 {h['21-23']:+.4f} 24-26 {h['24-26']:+.4f}  ACCEPT={ok}", flush=True)
