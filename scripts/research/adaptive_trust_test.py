# Research script (2026-10-01): should the ensemble trust the models that have recently been right?
# Needs <ASSET>_model_votes.mat from a research build of backtest_knn.m that exports each model's vote per bar.
#   python scripts/research/adaptive_trust_test.py <dir with *_model_votes.mat> SP500 NVDA ...
"""
The shipped ensemble gives its 21 active models equal votes. Here each model's weight is set from ITS OWN trailing record,
using only outcomes that were already known (sample s <= t-21), over a 252-sample window:

  hit    : weight ~ exp(eta * (hit rate - 0.5))                -> favours whoever was right, which in a rising market means
                                                                 whoever voted UP (it learns the drift: "always long")
  skill  : weight ~ exp(eta * (hit rate - hit rate a random caller with the SAME long/short mix would have had))
                                                               -> favours genuine skill beyond drift
  top5   : equal vote of the 5 active models with the best trailing hit rate

Scored on the second half of the exported bars, non-overlapping 21-bar trades (mean over phase offsets), against the shipped
equal-weight vote and always-long. A paired 21-bar block bootstrap gives the 95% interval of each difference.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.metrics import roc_auc_score

H = 21
WIN = 252
MIN_VOTES = 20


def load(dirp, asset):
    m = loadmat(Path(dirp) / f"{asset}_model_votes.mat", squeeze_me=True)
    V = np.asarray(m["Model_votes"], dtype=float)
    dates = pd.to_datetime(np.asarray(m["mv_dates"]).astype(str), errors="coerce")
    ev = np.asarray(m["mv_eval"]).astype(int) - 1
    act = np.asarray(m["mv_actual"], dtype=float)
    reg = np.asarray(m["mv_regime"]).astype(int)
    mreg = np.asarray(m["mv_mreg"]).astype(int)
    return V, dates, ev, act, reg, mreg


def weights(V, y, t, eta, mode):
    """Model weights at sample t from samples s <= t - H (outcome known), window WIN."""
    hi = t - H
    lo = max(0, hi - WIN + 1)
    if hi - lo < MIN_VOTES:
        return np.ones(V.shape[1])
    Vw, yw = V[lo: hi + 1], y[lo: hi + 1]
    voted = Vw != 0
    n = voted.sum(0)
    hit = np.where(n >= MIN_VOTES, ((Vw == yw[:, None]) & voted).sum(0) / np.maximum(n, 1), 0.5)
    if mode == "hit":
        score = hit - 0.5
    else:
        up = np.where(n >= MIN_VOTES, ((yw[:, None] == 1) & voted).sum(0) / np.maximum(n, 1), 0.5)   # up-rate while it was active
        pl = np.where(n >= MIN_VOTES, ((Vw == 1) & voted).sum(0) / np.maximum(n, 1), 0.5)            # its long share
        score = np.where(n >= MIN_VOTES, hit - (pl * up + (1 - pl) * (1 - up)), 0.0)
    return np.exp(eta * score)


def run(V, ev, act, reg, mreg, mode, eta=10.0, topk=5):
    y = np.where(act > 0, 1.0, np.where(act < 0, -1.0, 0.0))
    T = V.shape[0]
    out = np.zeros(T)
    sc = np.zeros(T)
    start = ev[len(ev) // 2]
    for t in range(start, T):
        if reg[t] < 1:
            continue
        active = (mreg == reg[t])
        if mode == "equal":
            w = np.ones(V.shape[1])
        elif mode == "top5":
            w = np.zeros(V.shape[1])
            hi = t - H
            lo = max(0, hi - WIN + 1)
            Vw, yw = V[lo: hi + 1], y[lo: hi + 1]
            voted = Vw != 0
            n = voted.sum(0)
            hit = np.where(n >= MIN_VOTES, ((Vw == yw[:, None]) & voted).sum(0) / np.maximum(n, 1), 0.0)
            cand = np.where(active)[0]
            best = cand[np.argsort(-hit[cand])[:topk]]
            w[best] = 1.0
        else:
            w = weights(V, y, t, eta, mode)
        s = (w * V[t] * active).sum() / max((w * active).sum(), 1e-9)
        sc[t] = s
        out[t] = 1.0 if s >= 0 else -1.0
    return out, sc, start


def thin(call, y, idx):
    accs = []
    for off in range(H):
        sel = idx[off::H]
        accs.append(np.mean(call[sel] == y[sel]))
    return float(np.mean(accs) * 100)


def block_ci(a_ok, b_ok, n=400, seed=0):
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(len(a_ok) / H))
    d = []
    for _ in range(n):
        picks = rng.integers(0, nb, nb)
        ii = np.concatenate([np.arange(p * H, min((p + 1) * H, len(a_ok))) for p in picks])
        d.append((a_ok[ii] - b_ok[ii]).mean() * 100)
    return np.percentile(d, 2.5), np.percentile(d, 97.5)


def main(dirp, assets):
    print(f"{'asset':6} {'always long':>11} {'equal vote':>10} | " + " ".join(f"{k:>10}" for k in ("hit e5", "hit e20", "skill e10", "skill e30", "top5")) + "   AUC equal  AUC skill e10")
    allrows = []
    for a in assets:
        V, dates, ev, act, reg, mreg = load(dirp, a)
        y = np.where(act > 0, 1.0, -1.0)
        eq, sc_eq, start = run(V, ev, act, reg, mreg, "equal")
        idx = np.array([t for t in range(start, V.shape[0]) if reg[t] >= 1 and t in set(ev)])
        res = {"equal": eq}
        scores = {}
        for name, mode, eta in (("hit e5", "hit", 5), ("hit e20", "hit", 20), ("skill e10", "skill", 10), ("skill e30", "skill", 30), ("top5", "top5", 0)):
            res[name], scores[name], _ = run(V, ev, act, reg, mreg, mode, eta)
        long_ = np.ones(V.shape[0])
        row = {"asset": a, "always long": thin(long_, y, idx), "equal vote": thin(eq, y, idx)}
        for k in res:
            if k != "equal":
                row[k] = thin(res[k], y, idx)
        auc_eq = roc_auc_score(y[idx] > 0, sc_eq[idx])
        auc_sk = roc_auc_score(y[idx] > 0, scores["skill e10"][idx])
        print(f"{a:6} {row['always long']:10.1f}% {row['equal vote']:9.1f}% | " + " ".join(f"{row[k]:9.1f}%" for k in ("hit e5", "hit e20", "skill e10", "skill e30", "top5")) + f"   {auc_eq:.3f}      {auc_sk:.3f}")
        allrows.append(row)
        for k in ("hit e5", "hit e20", "skill e10"):
            ok_a = (res[k][idx] == y[idx]).astype(float)
            ok_b = (long_[idx] == y[idx]).astype(float)
            lo, hi = block_ci(ok_a, ok_b)
            print(f"        {k} minus always long: {(ok_a - ok_b).mean() * 100:+.1f} pts (95% {lo:+.1f} to {hi:+.1f})")
    df = pd.DataFrame(allrows)
    print("\nmean over assets:", {k: round(float(df[k].mean()), 1) for k in df.columns if k != "asset"})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
