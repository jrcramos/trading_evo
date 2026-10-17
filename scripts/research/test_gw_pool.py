# Research script (2026-10-16, rev. 2026-10-17): Workstream 2 - Gromov-Wasserstein analog pooling across incomparable assets,
# and the GWAR-style dynamic-graph forecast.
#
# Pooled library: every bar of every asset (z-norm 21-bar log-price window; intra-window distance matrix C_ij = |x_i - x_j|).
# Voices (same queries, 2016+, a query every 21 bars at --phases offsets; library restricted to bars whose 21-bar outcome was known,
# calendar embargo of 31 days). Outcome voted on: 21-bar forward return / (trailing vol * sqrt 21), vote = sign of the median of k = 15.
#   euclid      Euclid on z-norm windows (== Pearson), library pooled over all 9 assets            [baseline]
#   euclid_own  same, library = the query's own asset only                                        [does pooling help at all?]
#   slb         Second Lower Bound of GW: W1 between the sorted pairwise-distance vectors (1-D OT between distance distributions)
#   fgw_a       SLB top-M, entropic Fused-GW (multi-start: uniform / identity / time-reversed) rerank; a = 1 is pure GW
#   lrgw_a      SLB top-M, LOW-RANK (r = 5) mirror-descent FGW with 3 random inits (Scetbon-style factorisation T = Q diag(1/g) R^T,
#               g held uniform - the full algorithm also updates g, a simplification we do not hide)
# Pure GW only sees intra-window distances, so it is invariant to sign flips and time reversal: a = 1 is expected to be direction-blind.
# Every variant gets the pooled block-bootstrap verdict vs always-long and vs the pooled Euclid baseline.
#
# --gwar: dynamic graph forecast. Nodes = assets, graph at each non-overlapping 21-bar window = 1-corr distance matrix with node
# features [mean ret, vol]. The FGW barycenter of the last K = 4 graphs aligns them (3 alternating iterations); the structural AR(K)
# coefficients are least-squares fitted on the TRAIN snapshots over the aligned deviations. Compared (RMSE on edge distances, paired
# bootstrap CI over test snapshots) with persistence, plain mean, the unaligned AR(K) (isolates the value of FGW alignment) and the
# bare barycenter. Run once with the 8 assets that have history before 2016 (train < 2016) and once with all 9 (train < 2021).
# NOT implemented: the inductive attention-parameterised FGW of the paper (IFGW); we use the transport-based FGW with fixed node features.
# Usage: python scripts/research/test_gw_pool.py [--assets ...] [--topm 40] [--phases 2] [--gwar] [--gwar-only]
import argparse
import time
import warnings

import numpy as np
import pandas as pd

from _novel_common import (ASSETS, H, TEST_START, load_asset, parse_assets, stamp, test_indices, verdict, znorm_rows)

warnings.filterwarnings("ignore")
L = 21
K_NN = 15
EMBARGO_DAYS = 31
IU = np.triu_indices(L, 1)
SCALE = 3.0
GWAR_EPS = 0.004      # graph costs are O(0.05): the pool's eps = 0.1 would make the transport plan near-uniform and blur the graphs
GWAR_ALPHA = 0.5


# ----------------------------------------------------------------------------- FGW (batched, entropic proximal point)
def _consts(Cx, Cy, n, m):
    constx = ((Cx ** 2).sum(-1) / n)[..., :, None]
    consty = ((Cy ** 2).sum(-1) / m)[:, None, :]
    return constx + consty


def fgw_batch(Cx, Cy, Mf, alpha, T0, eps=0.1, outer=12, inner=40):
    B, m, _ = Cy.shape
    n = Mf.shape[1]
    p, q = 1.0 / n, 1.0 / m
    constC = _consts(Cx, Cy, n, m)
    T = T0
    CyT = Cy.transpose(0, 2, 1)
    for _ in range(outer):
        cost = (1 - alpha) * Mf + alpha * (constC - 2.0 * (Cx @ T @ CyT))
        cost = cost - cost.min(axis=(1, 2), keepdims=True)
        K = T * np.exp(-cost / eps) + 1e-300
        v = np.ones((B, m))
        for _ in range(inner):
            u = p / np.maximum((K @ v[..., None])[..., 0], 1e-300)
            v = q / np.maximum((K.transpose(0, 2, 1) @ u[..., None])[..., 0], 1e-300)
        T = u[:, :, None] * K * v[:, None, :]
    obj = (((1 - alpha) * Mf + alpha * (constC - 2.0 * (Cx @ T @ CyT))) * T).sum(axis=(1, 2))
    return T, obj


def starts(B, n, m):
    uni = np.full((n, m), 1.0 / (n * m))
    out = [uni]
    if n == m:
        eye = np.eye(n) / n
        out += [0.5 * eye + 0.5 * uni, 0.5 * eye[::-1] + 0.5 * uni]
    return [np.broadcast_to(s, (B, n, m)).copy() for s in out]


def fgw_multistart(Cx, Cy, Mf, alpha, **kw):
    best, bestT = None, None
    B, m, _ = Cy.shape
    for T0 in starts(B, Mf.shape[1], m):
        T, obj = fgw_batch(Cx, Cy, Mf, alpha, T0, **kw)
        if best is None:
            best, bestT = obj, T
        else:
            better = obj < best
            best, bestT = np.where(better, obj, best), np.where(better[:, None, None], T, bestT)
    return bestT, best


# ----------------------------------------------------------------------------- low-rank FGW
def _project(K, a, g, iters=30):
    """Sinkhorn projection of positive K (B,x,r) onto couplings with row marginal a (uniform 1/x) and column marginal g (uniform 1/r)."""
    v = np.ones((K.shape[0], K.shape[2]))
    for _ in range(iters):
        u = a / np.maximum((K @ v[..., None])[..., 0], 1e-300)
        v = g / np.maximum((K.transpose(0, 2, 1) @ u[..., None])[..., 0], 1e-300)
    return u[:, :, None] * K * v[:, None, :]


def lrgw_batch(Cx, Cy, Mf, alpha, rank=5, outer=40, gamma0=3.0, rng=None):
    rng = rng or np.random.default_rng(0)
    B, m, _ = Cy.shape
    n = Mf.shape[1]
    a, b, g = 1.0 / n, 1.0 / m, 1.0 / rank
    constC = _consts(Cx, Cy, n, m)
    Q = _project(np.exp(0.5 * rng.standard_normal((B, n, rank))) * (a * g), a, g)
    R = _project(np.exp(0.5 * rng.standard_normal((B, m, rank))) * (b * g), b, g)
    CyT = Cy.transpose(0, 2, 1)
    for _ in range(outer):
        T = (Q / g) @ R.transpose(0, 2, 1)
        grad = (1 - alpha) * Mf + alpha * (constC - 2.0 * (Cx @ T @ CyT))
        gQ = grad @ R / g
        gR = grad.transpose(0, 2, 1) @ Q / g
        step = gamma0 / np.maximum(np.maximum(np.abs(gQ).max((1, 2)), np.abs(gR).max((1, 2))), 1e-12)
        Q = _project(Q * np.exp(-step[:, None, None] * gQ), a, g)
        R = _project(R * np.exp(-step[:, None, None] * gR), b, g)
    T = (Q / g) @ R.transpose(0, 2, 1)
    obj = (((1 - alpha) * Mf + alpha * (constC - 2.0 * (Cx @ T @ CyT))) * T).sum(axis=(1, 2))
    return T, obj


def lrgw_multistart(Cx, Cy, Mf, alpha, n_starts=3, **kw):
    rng = np.random.default_rng(1)
    best = None
    for _ in range(n_starts):
        T, obj = lrgw_batch(Cx, Cy, Mf, alpha, rng=rng, **kw)
        best = obj if best is None else np.minimum(best, obj)
    return best


# ----------------------------------------------------------------------------- pooled library
def pair_dist(W):
    return np.abs(W[..., :, None] - W[..., None, :])


def build_library(assets):
    parts = []
    for ai, aid in enumerate(assets):
        a = load_asset(aid)
        Wn = znorm_rows(a.lp, L)
        o = a.fwd / (a.vol * np.sqrt(H))
        ok = np.isfinite(Wn).all(1) & np.isfinite(o)
        parts.append(pd.DataFrame({"asset": ai, "date": a.dates.values[ok], "o": o[ok]}).join(
            pd.DataFrame(Wn[ok].astype(np.float32), columns=range(L)).reset_index(drop=True)))
    lib = pd.concat(parts, ignore_index=True).sort_values("date", kind="stable").reset_index(drop=True)
    W = lib[list(range(L))].values.astype(np.float32)
    S = (np.sort(pair_dist(W)[:, IU[0], IU[1]], axis=1) / SCALE).astype(np.float32)
    return lib["date"].values, lib["asset"].values, lib["o"].values, W, S


def vote(o, idx):
    return 1 if np.median(o[idx]) >= 0 else -1


def run_pool(assets, topm, alphas, phases):
    D, AI, O, W, S = build_library(assets)
    own = {i: np.where(AI == i)[0] for i in range(len(assets))}
    print(f"library: {len(D):,} bars from {len(assets)} assets", flush=True)
    names = ["euclid", "euclid_own", "slb"] + [f"fgw_{a:g}" for a in alphas] + [f"lrgw_{a:g}" for a in alphas]
    recs = []
    t_start = time.time()
    for qi, aid in enumerate(assets):
        a = load_asset(aid)
        Wn = znorm_rows(a.lp, L)
        T = test_indices(a)
        T = T[np.isfinite(Wn[T]).all(1)]
        n_before = len(recs)
        for ph in range(phases):
            for t in T[(ph * 7) % H:][::H]:
                cutoff = a.dates.values[t] - np.timedelta64(EMBARGO_DAYS, "D")
                cut = int(np.searchsorted(D, cutoff, side="right"))
                if cut < 1000:
                    continue
                wq = Wn[t].astype(np.float32)
                Cq = pair_dist(wq) / SCALE
                sq = np.sort(Cq[IU[0], IU[1]])
                d_eu = ((W[:cut] - wq) ** 2).sum(1)
                d_slb = np.abs(S[:cut] - sq).sum(1)                    # W1 between distance distributions
                oi = own[qi]
                oi = oi[: int(np.searchsorted(D[oi], cutoff, side="right"))]
                rec = {"date": a.dates[t], "asset": aid, "actual": 1 if a.fwd[t] >= 0 else -1}
                rec["euclid"] = vote(O, np.argpartition(d_eu, K_NN)[:K_NN])
                rec["euclid_own"] = vote(O, oi[np.argpartition(d_eu[oi], K_NN)[:K_NN]]) if len(oi) > 500 else 0
                rec["slb"] = vote(O, np.argpartition(d_slb, K_NN)[:K_NN])
                cand = np.argpartition(d_slb, topm)[:topm]
                Cy = pair_dist(W[cand].astype(np.float64)) / SCALE
                Mf = (wq[None, :, None].astype(np.float64) - W[cand][:, None, :].astype(np.float64)) ** 2 / 4.0
                Cq64 = Cq.astype(np.float64)
                for al in alphas:
                    _, obj = fgw_multistart(Cq64, Cy, Mf, al)
                    rec[f"fgw_{al:g}"] = vote(O, cand[np.argsort(obj)[:K_NN]])
                    obj = lrgw_multistart(Cq64, Cy, Mf, al)
                    rec[f"lrgw_{al:g}"] = vote(O, cand[np.argsort(obj)[:K_NN]])
                recs.append(rec)
        print(f"  {aid}: {len(recs) - n_before} queries ({time.time() - t_start:.0f}s elapsed)", flush=True)
    R = pd.DataFrame(recs).sort_values("date").reset_index(drop=True)
    stamp("gw_pool_rows.csv", R)
    print("-" * 110)
    long_ok = (R.actual == 1).astype(float)
    out = [verdict("always-long", R.date, long_ok, long_ok)]
    for n in names:
        out.append(verdict(n, R.date, (R[n] == R.actual).astype(float), long_ok))
    print("vs pooled Euclid baseline:")
    base = (R["euclid"] == R.actual).astype(float)
    for n in names[1:]:
        out.append(verdict(n, R.date, (R[n] == R.actual).astype(float), base, ref_name="euclid"))
    stamp("gw_pool_verdicts.csv", pd.DataFrame(out))


# ----------------------------------------------------------------------------- GWAR-style forecast
def run_gwar(assets, split, K=4, win=H, tag=""):
    R = None
    for aid in assets:
        a = load_asset(aid)
        s = pd.Series(a.lr, index=a.dates, name=aid)
        R = s.to_frame() if R is None else R.join(s, how="inner")
    R = R.iloc[1:]
    n = R.shape[1]
    snaps, dates = [], []
    for e in range(win, len(R) + 1, win):
        w = R.iloc[e - win:e]
        V = np.c_[w.mean().values, w.std().values]
        snaps.append(((1.0 - np.nan_to_num(np.corrcoef(w.values.T))) / 2.0, (V - V.mean(0)) / (V.std(0) + 1e-12)))
        dates.append(w.index[-1])
    print(f"[GWAR {tag}] {n} nodes ({','.join(assets)}), {len(snaps)} snapshots {dates[0].date()}..{dates[-1].date()}, train < {split.date()}", flush=True)
    iu = np.triu_indices(n, 1)

    def barycenter(Cs, Vs, iters=3):
        B = np.mean(Cs, axis=0)
        Vb = np.mean(Vs, axis=0)
        Cy = np.array(Cs)
        Mf = np.array([((Vb[:, None, :] - v[None, :, :]) ** 2).sum(-1) for v in Vs]) * 0.02    # same order as the structure term
        for _ in range(iters):
            Ts, _ = fgw_multistart(B, Cy, Mf, GWAR_ALPHA, eps=GWAR_EPS, outer=30, inner=60)
            B = np.mean([n * n * Ts[i] @ Cy[i] @ Ts[i].T for i in range(len(Cs))], axis=0)
        return B, [n * n * Ts[i] @ Cy[i] @ Ts[i].T for i in range(len(Cs))]

    recs = []
    for k in range(K, len(snaps)):
        Cs, Vs = [h[0] for h in snaps[k - K:k]], [h[1] for h in snaps[k - K:k]]
        B, al = barycenter(Cs, Vs)
        recs.append({"date": dates[k], "B": B, "al": al, "raw": Cs, "true": snaps[k][0]})
    tr = [r for r in recs if r["date"] < split]
    te = [r for r in recs if r["date"] >= split]
    if len(tr) < 15 or len(te) < 15:
        print(f"[GWAR {tag}] not enough train/test snapshots ({len(tr)}/{len(te)})")
        return

    def fit(feat_fn):
        Xm = np.array([[x[iu] for x in feat_fn(r)] for r in tr])               # (N, K, E)
        y = np.array([(r["true"] - r["B"])[iu] for r in tr])
        A = Xm.transpose(0, 2, 1).reshape(-1, K)
        return np.linalg.lstsq(A, y.reshape(-1), rcond=None)[0]

    phi_al = fit(lambda r: [x - r["B"] for x in r["al"]])
    mean_raw = lambda r: np.mean(r["raw"], axis=0)  # noqa: E731
    phi_raw = np.linalg.lstsq(
        np.array([[(x - mean_raw(r))[iu] for x in r["raw"]] for r in tr]).transpose(0, 2, 1).reshape(-1, K),
        np.array([(r["true"] - mean_raw(r))[iu] for r in tr]).reshape(-1), rcond=None)[0]

    def err(pred, true):
        return float(np.sqrt(((pred[iu] - true[iu]) ** 2).mean()))

    res = {"gwar_ar": [], "fgw_barycenter": [], "ar_unaligned": [], "plain_mean": [], "persistence": []}
    for r in te:
        res["gwar_ar"].append(err(r["B"] + sum(p * (x - r["B"]) for p, x in zip(phi_al, r["al"])), r["true"]))
        res["fgw_barycenter"].append(err(r["B"], r["true"]))
        res["ar_unaligned"].append(err(mean_raw(r) + sum(p * (x - mean_raw(r)) for p, x in zip(phi_raw, r["raw"])), r["true"]))
        res["plain_mean"].append(err(mean_raw(r), r["true"]))
        res["persistence"].append(err(r["raw"][-1], r["true"]))
    res = {k: np.array(v) for k, v in res.items()}
    print(f"[GWAR {tag}] AR(K) phi aligned {np.round(phi_al, 3)} | unaligned {np.round(phi_raw, 3)} | train {len(tr)} test {len(te)} snapshots")
    rng = np.random.default_rng(0)
    for k, v in res.items():
        print(f"    {k:15s} RMSE {v.mean():.4f}")
    for ref in ("persistence", "plain_mean", "ar_unaligned"):
        d = res["gwar_ar"] - res[ref]
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"    GWAR minus {ref:13s}: {d.mean():+.4f} CI [{lo:+.4f},{hi:+.4f}] (negative = GWAR better) beats={hi < 0}")
    stamp(f"gwar_{tag}.csv", pd.DataFrame(res))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", default="")
    ap.add_argument("--topm", type=int, default=40)
    ap.add_argument("--alphas", default="1.0,0.5")
    ap.add_argument("--phases", type=int, default=2, help="query phase offsets (7 bars apart)")
    ap.add_argument("--gwar", action="store_true")
    ap.add_argument("--gwar-only", action="store_true")
    args = ap.parse_args()
    assets = parse_assets(args.assets)
    t0 = time.time()
    print("=" * 110)
    print("WORKSTREAM 2 (full): GW / FGW / low-rank FGW pooled analogs + GWAR graph forecast | pooled 21-day block bootstrap")
    print("=" * 110)
    if not args.gwar_only:
        run_pool(assets, args.topm, [float(x) for x in args.alphas.split(",")], args.phases)
    if args.gwar or args.gwar_only:
        old = [a for a in assets if a != "ETH"]
        run_gwar(old, TEST_START, tag="8nodes_train_pre2016")
        run_gwar(assets, pd.Timestamp("2021-01-01"), tag="9nodes_train_pre2021")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
