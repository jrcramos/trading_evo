# Research script (2026-09-30 study): how much does choosing features on the scored history inflate KNN accuracy? Also tests the BTC 10-feature foundation
# Run from anywhere; outputs go to scripts/research/_work/ (git-ignored).
import sys, warnings
warnings.filterwarnings("ignore")
from _common import ROOT, WORK
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
import feat_sweep as F, knn_grid as G, grid_eval as E
from scipy.stats import rankdata
H = 21
BTC_FOUNDATION = [22, 24, 39, 52, 56, 67, 70, 74, 78, 87]      # 1-based indices from rebuild_ensemble.m

def eval_feats(a, feats, label, L=28, K=10):
    X, names, px, dts, fwd = F.load(a)
    N = len(px); ts = max(int(np.searchsorted(dts, np.datetime64(G.TEST_FROM))), int(N * 0.4))
    rows = np.arange(ts, N - H)
    W = np.hstack([G.windows_1d(X[:, j], L) for j in feats])
    valid = ~np.isnan(W).any(1)
    R = np.zeros_like(W, dtype=np.float32); R[valid] = G.norm_rows(W[valid], False)
    NB, SIM = G.topk(R, valid, rows, sep=14, leak=False)
    O = np.where(NB >= 0, fwd[np.clip(NB, 0, None)], np.nan)
    pred, agree, n = E.aggregate(O, SIM, K, "median")
    y = np.sign(fwd[rows]); ok = y != 0
    part = [dict(y=y[ok], pred=np.where(n >= 5, pred, 0)[ok], agree=agree[ok])]
    out = {}
    for g in (0.0, 0.8, 0.9):
        fn = (lambda p: p["pred"]) if g == 0 else (lambda p, g=g: np.where(p["agree"] >= g, p["pred"], 0))
        out[g] = E.phase_stats(part, fn)
    return out

def oracle_feats(a, nf):
    X, names, px, dts, fwd = F.load(a)
    return F.select_features(X, names, fwd, len(px), nf, a)          # IC measured on ALL history, test period included

rows = []
for a in F.ASSETS:
    X, names, px, dts, fwd = F.load(a); N = len(px)
    ts = max(int(np.searchsorted(dts, np.datetime64(G.TEST_FROM))), int(N * 0.4))
    for kind, feats in (("honest (features from data before test)", F.select_features(X, names, fwd, ts, 16, a)),
                        ("ORACLE features (IC on all history)", oracle_feats(a, 16))):
        r = eval_feats(a, feats, kind)
        rows.append(dict(asset=a, kind=kind, acc=r[0.0][0], base=r[0.0][2], acc80=r[0.8][0], n80=r[0.8][1], base80=r[0.8][2], acc90=r[0.9][0], n90=r[0.9][1]))
        print(rows[-1], flush=True)
    if a == "BTC":
        feats = [i - 1 for i in BTC_FOUNDATION]
        print("  BTC foundation features:", [names[i] for i in feats])
        r = eval_feats(a, feats, "foundation")
        rows.append(dict(asset=a, kind="BTC 10-feature foundation (chosen on full history)", acc=r[0.0][0], base=r[0.0][2], acc80=r[0.8][0], n80=r[0.8][1], base80=r[0.8][2], acc90=r[0.9][0], n90=r[0.9][1]))
        print(rows[-1], flush=True)
D = pd.DataFrame(rows); D.to_csv(WORK / "oracle_test.csv", index=False)
pd.set_option("display.width", 250)
print(D.groupby("kind")[["acc", "base", "acc80", "n80", "base80", "acc90", "n90"]].mean().round(1).to_string())
