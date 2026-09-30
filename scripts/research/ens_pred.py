# Research script (2026-09-30 study): 30-member KNN ensemble votes per asset (saved for gate.py)
# Run from anywhere; outputs go to scripts/research/_work/ (git-ignored).
"""Ensemble of analog-KNN members (flattened indicator windows, Spearman = rank + dot, 21d outcome).
Causal: feature pool chosen from rows < ts-H only; each query only sees analogs with known outcomes.
Saves per-asset member votes for offline gating experiments."""
import sys, os, warnings, zlib
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.stats import rankdata
import feat_sweep as F
from _common import WORK

H, SEP = 21, 14
OUT = str(WORK / "preds")
os.makedirs(OUT, exist_ok=True)
M = int(os.environ.get('ENS_M', 30))
LS = [14, 21, 28, 35]
NFS = [8, 16, 32]
KS = [6, 10]
TRAIN_FRAC = 0.40


def pool_features(X, names, fwd, train_end, a, npool=80):
    rows = np.arange(0, train_end - H)
    ry = rankdata(np.sign(fwd[rows]))
    ok = [i for i, n in enumerate(names)
          if not F.NONDIR.search(n) and np.std(X[:train_end, i]) > 1e-9 and not (a in ("JPY_USD", "SP500") and F.VOLF.search(n))]
    ics = np.array([abs(np.corrcoef(rankdata(X[rows, i]), ry)[0, 1]) for i in ok])
    order = [ok[j] for j in np.argsort(-ics)]
    pool = []
    for i in order:
        if all(not (abs(np.corrcoef(X[rows, i], X[rows, j])[0, 1]) >= 0.9) for j in pool):
            pool.append(i)
            if len(pool) == npool:
                break
    return pool


def member_topk(R, valid, fwd, rows, K):
    """returns (vote, medret) per query row using top-K separated analogs among known-outcome bars."""
    N = len(R)
    idx_all = np.where(valid)[0]
    Rv = R[idx_all]
    votes = np.zeros(len(rows), dtype=np.int8)
    med = np.full(len(rows), np.nan, dtype=np.float32)
    B = 256
    for b0 in range(0, len(rows), B):
        rb = rows[b0:b0 + B]
        qv = valid[rb]
        S = np.nan_to_num(R[rb]) @ Rv.T  # (B, Nc)
        # causal mask: candidate bar must satisfy c <= t-H
        mask = idx_all[None, :] > (rb[:, None] - H)
        S[:, :] = np.where(mask, -np.inf, S)
        S[~qv] = -np.inf
        top = np.argpartition(-S, 200, axis=1)[:, :200] if S.shape[1] > 200 else np.tile(np.arange(S.shape[1]), (len(rb), 1))
        for j in range(len(rb)):
            if not qv[j]:
                continue
            cs = top[j]
            cs = cs[np.argsort(-S[j, cs])]
            chosen = []
            for c in cs:
                if not np.isfinite(S[j, c]):
                    break
                bar = idx_all[c]
                if all(abs(bar - x) >= SEP for x in chosen):
                    chosen.append(bar)
                    if len(chosen) == K:
                        break
            if len(chosen) < 3:
                continue
            r = fwd[np.array(chosen)]
            m = np.median(r)
            votes[b0 + j] = 1 if m > 0 else -1
            med[b0 + j] = m
    return votes, med


def run_asset(a):
    X, names, px, dts, fwd = F.load(a)
    N = len(px)
    ts = int(N * TRAIN_FRAC)
    rows = np.arange(ts, N - H)
    pool = pool_features(X, names, fwd, ts, a)
    rng = np.random.default_rng(zlib.crc32(a.encode()))
    V = np.zeros((M, len(rows)), dtype=np.int8)
    MED = np.zeros((M, len(rows)), dtype=np.float32)
    specs = []
    cache = {}
    for m in range(M):
        L, nf, K = LS[m % 4], NFS[m % 3], KS[m % 2]
        feats = pool[:nf] if m < 6 else list(rng.choice(pool, size=nf, replace=False))
        key = (L, tuple(sorted(feats)))
        R, valid, dim = F.build_windows(X, feats, L, 1)
        V[m], MED[m] = member_topk(R, valid, fwd, rows, K)
        specs.append(dict(L=L, nf=nf, K=K, first6=m < 6, dim=dim))
        print(a, m, specs[-1], flush=True)
    np.savez_compressed(os.path.join(OUT, f"{a}.npz"), rows=rows, V=V, MED=MED, fwd=fwd[rows],
                        dates=np.array(dts[rows]).astype("datetime64[D]").astype(str), pool=np.array(pool))
    return a


if __name__ == "__main__":
    assets = sys.argv[1:] or F.ASSETS
    with Pool(min(3, len(assets))) as p:
        for a in p.imap_unordered(run_asset, assets):
            print("DONE", a, flush=True)
