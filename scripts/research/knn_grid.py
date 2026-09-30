# Research script (2026-09-30 study): broad KNN-analog grid: input type x Pearson/Spearman, top-50 causal neighbours per query, plus a leaky positive control
# Run from anywhere; outputs go to scripts/research/_work/ (git-ignored).
"""Broad KNN-analog grid under honest walk-forward (true 21d-ahead label c[t+21]/c[t]-1).
For each (input, similarity) config it stores the top-50 causal neighbours per query; aggregation (mean / median /
similarity-weighted), K and gating are then evaluated offline. A leaky control shows what leakage looks like."""
import sys, os, warnings
warnings.filterwarnings("ignore")
from _common import ROOT, WORK
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.stats import rankdata
from scipy.special import ndtri
import feat_sweep as F
from core import market_context as mc

H, KMAX = 21, 50
OUT = str(WORK / "grid_out")
os.makedirs(OUT, exist_ok=True)
TEST_FROM = pd.Timestamp("2012-01-01")


def norm_rows(W, pearson):
    W = W.astype(np.float64)
    if pearson:
        W = W - W.mean(1, keepdims=True)
        sd = W.std(1, keepdims=True)
        W = W / (sd + 1e-12)
        R = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-12)
    else:
        R = rankdata(W, axis=1).astype(np.float64)
        R -= R.mean(1, keepdims=True)
        R /= np.linalg.norm(R, axis=1, keepdims=True) + 1e-12
    return R.astype(np.float32)


def windows_1d(x, L, stride=1):
    N = len(x)
    offs = np.arange(0, L, stride)
    W = np.full((N, len(offs)), np.nan)
    for k, o in enumerate(offs):
        W[o:, k] = x[: N - o]
    return W


def build_input(kind, a, X, names, px, dts, fwd, ts, ctx_z, params):
    """returns (R normalised rows, valid mask)."""
    N = len(px)
    lp = np.log(px)
    pearson = params["sim"] == "pearson"
    L = params["L"]
    if kind == "price":
        W = windows_1d(lp, L)
    elif kind == "ret":
        r = np.r_[np.nan, np.diff(lp)]
        W = windows_1d(r, L)
    elif kind == "ind":
        feats = F.select_features(X, names, fwd, ts, params["nf"], a)
        mu = X[:ts, feats].mean(0); sd = X[:ts, feats].std(0) + 1e-9
        Z = (X[:, feats] - mu) / sd if pearson else X[:, feats]
        cols = [windows_1d(Z[:, j], L) for j in range(len(feats))]
        W = np.hstack(cols)
    elif kind == "ctx":
        W = ctx_z                                      # one vector per date, no window
    elif kind == "price+ctx":
        Wp = norm_rows(np.nan_to_num(windows_1d(lp, L)), pearson)
        Wc = norm_rows(ctx_z, pearson)
        R = np.hstack([Wp, Wc]) / np.sqrt(2)
        valid = ~np.isnan(windows_1d(lp, L)).any(1)
        return R.astype(np.float32), valid
    valid = ~np.isnan(W).any(1)
    R = np.zeros_like(W, dtype=np.float32)
    R[valid] = norm_rows(W[valid], pearson)
    return R, valid


def topk(R, valid, rows, sep, leak):
    idx_all = np.where(valid)[0]
    Rv = R[idx_all]
    nq = len(rows)
    NB = np.full((nq, KMAX), -1, dtype=np.int32)
    SIM = np.full((nq, KMAX), np.nan, dtype=np.float32)
    B = 256
    for b0 in range(0, nq, B):
        rb = rows[b0:b0 + B]
        S = np.nan_to_num(R[rb]) @ Rv.T
        if leak:
            S[idx_all[None, :] == rb[:, None]] = -np.inf              # only the query itself is excluded
        else:
            S[idx_all[None, :] > (rb[:, None] - H)] = -np.inf         # outcome must be known at query time
        S[~valid[rb]] = -np.inf
        top = np.argpartition(-S, 300, axis=1)[:, :300]
        for j in range(len(rb)):
            if not valid[rb[j]]:
                continue
            cs = top[j][np.argsort(-S[j, top[j]])]
            chosen = []
            for c in cs:
                if not np.isfinite(S[j, c]):
                    break
                bar = idx_all[c]
                if all(abs(bar - x) >= sep for x in chosen):
                    chosen.append(bar); NB[b0 + j, len(chosen) - 1] = bar; SIM[b0 + j, len(chosen) - 1] = S[j, c]
                    if len(chosen) == KMAX:
                        break
    return NB, SIM


def run_one(args):
    a, kind, params, leak = args
    tag = f"{a}__{kind}_{params['sim']}_L{params.get('L', 0)}_nf{params.get('nf', 0)}{'_LEAK' if leak else ''}"
    path = f"{OUT}/{tag}.npz"
    if os.path.exists(path):
        return tag
    X, names, px, dts, fwd = F.load(a)
    N = len(px)
    ts = max(int(np.searchsorted(dts, np.datetime64(TEST_FROM))), int(N * 0.4))
    rows = np.arange(ts, N - H)
    ctx_z = None
    if kind in ("ctx", "price+ctx"):
        panel = mc.load_panel(refresh=False)
        c = pd.merge_asof(pd.DataFrame({"date": pd.to_datetime(dts)}), panel.rename_axis("date").reset_index().sort_values("date"),
                          on="date", direction="backward", tolerance=pd.Timedelta(days=7))[mc.FEATURES].values
        Q = np.array([np.nanquantile(c[:ts, j], np.linspace(0, 1, 201)) if np.isfinite(c[:ts, j]).any() else np.zeros(201) for j in range(c.shape[1])])
        Z = np.zeros_like(c)
        for j in range(c.shape[1]):
            ok = np.isfinite(c[:, j])
            Z[ok, j] = ndtri(np.clip(np.interp(c[ok, j], Q[j], np.linspace(0, 1, 201)), 1e-3, 1 - 1e-3))
        ctx_z = Z
    R, valid = build_input(kind, a, X, names, px, dts, fwd, ts, ctx_z, params)
    NB, SIM = topk(R, valid, rows, sep=3 if leak else 14, leak=leak)
    np.savez_compressed(path, rows=rows, NB=NB, SIM=SIM, fwd=fwd, dates=np.array(dts).astype("datetime64[D]").astype(str))
    return tag


CONFIGS = []
for sim in ("spearman", "pearson"):
    for L in (14, 28, 63, 128):
        CONFIGS.append(("price", dict(sim=sim, L=L)))
    for L in (14, 28):
        CONFIGS.append(("ret", dict(sim=sim, L=L)))
    for nf in (8, 32):
        for L in (14, 28):
            CONFIGS.append(("ind", dict(sim=sim, L=L, nf=nf)))
    CONFIGS.append(("ctx", dict(sim=sim, L=1)))
    CONFIGS.append(("price+ctx", dict(sim=sim, L=28)))

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    jobs = []
    for a in F.ASSETS:
        for kind, p in CONFIGS:
            jobs.append((a, kind, p, False))
    # positive control: leaky search on two configs
    for a in F.ASSETS:
        jobs.append((a, "price", dict(sim="spearman", L=28), True))
        jobs.append((a, "ind", dict(sim="spearman", L=28, nf=32), True))
    print(len(jobs), "jobs", flush=True)
    with Pool(3) as p:
        for i, t in enumerate(p.imap_unordered(run_one, jobs)):
            if i % 20 == 0:
                print(i, t, flush=True)
    print("DONE")
