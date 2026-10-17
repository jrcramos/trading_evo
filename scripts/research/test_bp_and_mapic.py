# Research script (2026-10-16, rev. 2026-10-17): Workstream 1 - ordinal / EMD entropy abstention gates and MAPIC shapelet features.
#
# Part A  entropy gates. Baseline voice = z-norm-shape KNN (21-bar window, k = 15, causal). A gate forces ABSTAIN when the entropy of
#         the trailing window exceeds its own trailing-5y 80th percentile. Entropies (all causal):
#           PE4/PE5    Bandt-Pompe Shannon permutation entropy on relative-discretised returns (n <= 5, n! << window)
#           WPE4/WPE5  weighted permutation entropy (pattern counts weighted by sub-vector variance)
#           NNPE       nearest-neighbour permutation entropy: in a 126-bar window of 3-dim delay states, each state and its
#                      3 nearest state-space neighbours contribute their SUCCESSOR returns; the ordinal pattern of those 4 values
#                      is the symbol (ordinal relations on the kNN graph rather than on 1-D time lags; this is our concrete reading
#                      of "NNPE", not a published reference implementation)
#           EMDEE      EMD energy entropy: 128-bar window decomposed by sifting (own implementation, 4 IMFs + residue); entropy of
#                      the energy share per component. Recomputed every 3rd bar and carried forward (causal).
#         Verdicts, pooled over all assets with the block bootstrap: (1) KNN on active bars vs always-long on the same bars;
#         (2) does the gate separate bars: KNN-correct on active minus on inactive bars (CI must exclude 0).
# Part B  MAPIC. Per test year: matrix profile (m = 20, STOMP) of training history only; shapelets = top-20 motifs + top-3 discords;
#         features = z-norm distance of the current 20-bar window to the 23 shapelets; logistic direction model refit yearly.
#         Control = 23 random training windows. Verdicts vs always-long and vs the random-shapelet control; Spearman IC sign stability.
# Usage: python scripts/research/test_bp_and_mapic.py [--assets BTC,SP500] [--skip-entropy] [--skip-mapic] [--seeds 5]
import argparse
import itertools
import math
import time
import warnings

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.interpolate import CubicSpline
from scipy.signal import argrelextrema
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from _novel_common import (H, TEST_START, block_boot_groups, load_asset, knn_direction, parse_assets, stamp, test_indices,
                           verdict, znorm_rows)

warnings.filterwarnings("ignore")
L_SHAPE = 21
WIN_PE = 63
Q_GATE = 0.80
Q_WINDOW = 1260
M_MP = 20
K_MOTIF, K_DISCORD = 20, 3
NN_WIN, NN_M, NN_K = 126, 3, 3
EMD_WIN, EMD_IMF, EMD_STRIDE = 128, 4, 3


# ----------------------------------------------------------------------------- Bandt-Pompe
def relative_discretise(lr, bw=0.1):
    sd = pd.Series(lr).rolling(252, min_periods=30).std().shift(1).fillna(0.01).values
    return np.floor(lr / (bw * np.maximum(sd, 1e-6)))


def _perm_lookup(n):
    lut = np.full(n ** n, -1, dtype=np.int64)
    for i, perm in enumerate(itertools.permutations(range(n))):
        lut[int(sum(r * n ** j for j, r in enumerate(perm)))] = i
    return lut


def _ord_key(V, n):
    order = np.argsort(V, axis=-1, kind="stable")
    ranks = np.argsort(order, axis=-1)
    return (ranks * (n ** np.arange(n))).sum(-1)


def rolling_entropy(x, n, window, weighted):
    N = len(x)
    out = np.full(N, np.nan)
    V = sliding_window_view(x, n)
    code, var = _perm_lookup(n)[_ord_key(V, n)], V.var(axis=1)
    M, nsym = len(code), math.factorial(n)
    if M <= window:
        return out
    wt = var if weighted else np.ones(M)
    oh = np.zeros((M + 1, nsym))
    oh[np.arange(1, M + 1), code] = wt
    cs = np.cumsum(oh, axis=0)
    counts = cs[window:] - cs[:-window]
    tot = counts.sum(1, keepdims=True)
    p = counts / np.where(tot > 0, tot, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.where(p > 0, p * np.log(p), 0.0).sum(1) / math.log(nsym)
    out[np.arange(len(ent)) + window - 1 + n - 1] = ent
    return out


# ----------------------------------------------------------------------------- NNPE
def nnpe_series(lr):
    """Causal nearest-neighbour permutation entropy per bar (see header)."""
    N = len(lr)
    out = np.full(N, np.nan)
    lut = _perm_lookup(NN_K + 1)
    nsym = math.factorial(NN_K + 1)
    S = sliding_window_view(lr, NN_M)[:, ::-1]           # state at bar b = [lr_b, lr_{b-1}, lr_{b-2}], row index b-(M-1)
    for b in range(NN_WIN + NN_M, N):
        lo = b - NN_WIN + 1
        st = S[lo - (NN_M - 1): b - (NN_M - 1) + 1][:-1]          # states of bars lo..b-1 (their successors lie inside the window)
        succ = lr[lo + 1: b + 1]
        d = np.linalg.norm(st[:, None, :] - st[None, :, :], axis=2)
        np.fill_diagonal(d, np.inf)
        nb = np.argpartition(d, NN_K, axis=1)[:, :NN_K]
        vec = np.concatenate([succ[:, None], succ[nb]], axis=1)
        codes = lut[_ord_key(vec, NN_K + 1)]
        p = np.bincount(codes, minlength=nsym) / len(codes)
        nz = p[p > 0]
        out[b] = -(nz * np.log(nz)).sum() / math.log(nsym)
    return out


# ----------------------------------------------------------------------------- EMD energy entropy
def _envelope(x, idx):
    if len(idx) < 4:
        return None
    t = np.arange(len(x))
    idx = np.unique(np.r_[0, idx, len(x) - 1])
    return CubicSpline(idx, x[idx])(t)


def emd(x, max_imf=EMD_IMF, sifts=6):
    comps, r = [], x.copy()
    for _ in range(max_imf):
        h = r.copy()
        ok = True
        for _ in range(sifts):
            mx, mn = argrelextrema(h, np.greater)[0], argrelextrema(h, np.less)[0]
            up, lo = _envelope(h, mx), _envelope(h, mn)
            if up is None or lo is None:
                ok = False
                break
            h = h - (up + lo) / 2
        if not ok:
            break
        comps.append(h)
        r = r - h
    comps.append(r)
    return comps


def emd_energy_entropy(x):
    comps = emd(x - x.mean())
    e = np.array([float((c ** 2).sum()) for c in comps])
    if e.sum() <= 0:
        return np.nan
    p = e / e.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / math.log(EMD_IMF + 1))


def emd_series(lr):
    N = len(lr)
    out = np.full(N, np.nan)
    for b in range(EMD_WIN, N, EMD_STRIDE):
        out[b] = emd_energy_entropy(lr[b - EMD_WIN + 1: b + 1])
    return pd.Series(out).ffill(limit=EMD_STRIDE - 1).values       # carry the last computed value forward only (causal)


# ----------------------------------------------------------------------------- matrix profile
def matrix_profile(ts, m):
    n = len(ts) - m + 1
    cs, cs2 = np.r_[0.0, np.cumsum(ts)], np.r_[0.0, np.cumsum(ts ** 2)]
    mu = (cs[m:] - cs[:-m]) / m
    sig = np.sqrt(np.maximum((cs2[m:] - cs2[:-m]) / m - mu ** 2, 1e-12))
    qt_first = np.convolve(ts, ts[:m][::-1], mode="valid")
    qt = qt_first.copy()
    excl = int(np.ceil(m / 2))
    mp = np.full(n, np.inf)
    mpi = np.zeros(n, dtype=int)
    for i in range(n):
        if i > 0:
            qt[1:] = qt_prev[:-1] - ts[: n - 1] * ts[i - 1] + ts[m: m + n - 1] * ts[i + m - 1]
            qt[0] = qt_first[i]
        qt_prev = qt.copy()
        d = np.sqrt(np.maximum(2 * m * (1 - (qt - m * mu[i] * mu) / (m * sig[i] * sig)), 0.0))
        d[max(0, i - excl): i + excl + 1] = np.inf
        j = int(np.argmin(d))
        mp[i], mpi[i] = d[j], j
    return mp, mpi


def pick(mp, k, m, largest):
    chosen = []
    for i in np.argsort(-mp if largest else mp):
        if np.isfinite(mp[i]) and all(abs(i - c) >= m for c in chosen):
            chosen.append(int(i))
        if len(chosen) == k:
            break
    return chosen


def shapelet_features(Wn, S, rows):
    return np.sqrt(((Wn[rows][:, None, :] - S[None, :, :]) ** 2).sum(-1))


# ----------------------------------------------------------------------------- Part A
def entropy_records(a, names):
    Wn = znorm_rows(a.lp, L_SHAPE)
    T = test_indices(a)
    rel = relative_discretise(a.lr)
    series = {}
    if "PE4" in names:
        series["PE4"] = rolling_entropy(rel, 4, WIN_PE, False)
        series["PE5"] = rolling_entropy(rel, 5, WIN_PE, False)
        series["WPE4"] = rolling_entropy(rel, 4, WIN_PE, True)
        series["WPE5"] = rolling_entropy(rel, 5, WIN_PE, True)
    if "NNPE" in names:
        series["NNPE"] = nnpe_series(a.lr)
    if "EMDEE" in names:
        series["EMDEE"] = emd_series(a.lr)
    pred = np.array([knn_direction(Wn, a.fwd, t, L_SHAPE) for t in T])
    actual = np.where(a.fwd[T] >= 0, 1, -1)
    df = pd.DataFrame({"date": a.dates[T], "asset": a.aid, "knn_ok": (pred == actual).astype(float), "long_ok": (actual == 1).astype(float)})
    for nm, e in series.items():
        q = pd.Series(e).rolling(Q_WINDOW, min_periods=252).quantile(Q_GATE).values
        df[f"act_{nm}"] = np.isfinite(e[T]) & np.isfinite(q[T]) & (e[T] <= q[T])
    return df


def run_entropy(assets, names):
    parts = []
    for aid in assets:
        t0 = time.time()
        parts.append(entropy_records(load_asset(aid), names))
        print(f"  {aid}: {len(parts[-1])} test bars ({time.time() - t0:.0f}s)", flush=True)
    R = pd.concat(parts, ignore_index=True).sort_values("date").reset_index(drop=True)
    print("-" * 110)
    out = [verdict("ungated KNN", R.date, R.knn_ok, R.long_ok)]
    for col in [c for c in R.columns if c.startswith("act_")]:
        nm, m = col[4:], R[col].values
        print(f"gate {nm}: active share {m.mean() * 100:.0f}%")
        sub = R[m]
        out.append(verdict(f"{nm} gated KNN", sub.date, sub.knn_ok, sub.long_ok))
        obs, lo, hi = block_boot_groups(R.date, R.knn_ok.values, m)
        sep = lo > 0
        print(f"  {nm:28s} KNN acc active-minus-inactive {obs * 100:+5.2f}pp CI [{lo * 100:+5.2f},{hi * 100:+5.2f}] separates bars={sep}", flush=True)
        out[-1]["sep_diff_pp"], out[-1]["sep_lo"], out[-1]["sep_hi"] = obs * 100, lo * 100, hi * 100
    stamp("bp_entropy_gate_verdicts.csv", pd.DataFrame(out))
    # per-asset descriptive table
    rows = []
    for aid, g in R.groupby("asset"):
        rows.append({"asset": aid, "knn": g.knn_ok.mean() * 100, "long": g.long_ok.mean() * 100,
                     **{c[4:]: g[g[c]].knn_ok.mean() * 100 - g[g[c]].long_ok.mean() * 100 for c in R.columns if c.startswith("act_")}})
    print("per-asset (gated KNN minus long on same bars, pp):")
    print(pd.DataFrame(rows).round(2).to_string(index=False))


# ----------------------------------------------------------------------------- Part B
def mapic_records(a, rng, seeds):
    n = len(a.p)
    Wn = znorm_rows(a.lp, M_MP)
    recs, ic_rows = [], []
    for Y in sorted(set(a.dates[a.dates >= TEST_START].year)):
        t0 = int(np.searchsorted(a.dates.values, np.datetime64(f"{Y}-01-01")))
        t1 = int(np.searchsorted(a.dates.values, np.datetime64(f"{Y + 1}-01-01")))
        train_hi = t0 - H - 1
        lo = max(M_MP, train_hi - 6000)
        if train_hi - lo < 500:
            continue
        base = max(0, lo - M_MP)
        mp, _ = matrix_profile(a.lp[base: t0], M_MP)
        sel = np.array(pick(mp, K_MOTIF, M_MP, False) + pick(mp, K_DISCORD, M_MP, True))
        Wtr = znorm_rows(a.lp[:t0], M_MP)
        tr_rows, te_rows = np.arange(lo, train_hi + 1), np.arange(t0, min(t1, n - H))
        if len(te_rows) == 0:
            continue
        ytr = (a.fwd[tr_rows] > 0).astype(int)
        sets = {"mapic": [Wtr[base + sel + M_MP - 1]]}
        sets["random"] = [Wtr[rng.integers(lo, train_hi, size=len(sel))] for _ in range(seeds)]    # several random controls
        for tag, Slist in sets.items():
            ps = []
            for S in Slist:
                Xtr, Xte = shapelet_features(Wn, S, tr_rows), shapelet_features(Wn, S, te_rows)
                sc = StandardScaler().fit(Xtr)
                ps.append(LogisticRegression(C=0.1, max_iter=300).fit(sc.transform(Xtr), ytr).predict_proba(sc.transform(Xte))[:, 1])
                if tag == "mapic":
                    ic_rows.append([spearmanr(Xte[:, j], a.fwd[te_rows])[0] for j in range(Xte.shape[1])])
            recs.append(pd.DataFrame({"tag": tag, "row": np.tile(te_rows, len(ps)), "ok": np.concatenate(
                [((p >= 0.5) == (a.fwd[te_rows] >= 0)).astype(float) for p in ps]), "seed": np.repeat(range(len(ps)), len(te_rows))}))
    if not recs:
        return None, None
    R = pd.concat(recs)
    m = R[R.tag == "mapic"].set_index("row")
    rnd = R[R.tag == "random"].groupby("row").ok.mean()          # average correctness across random controls
    rows = m.index.values
    df = pd.DataFrame({"date": a.dates[rows], "asset": a.aid, "mapic_ok": m.ok.values, "random_ok": rnd.reindex(rows).values,
                       "long_ok": (a.fwd[rows] >= 0).astype(float)})
    ic = np.array(ic_rows)
    return df, {"asset": a.aid, "mean_abs_ic": float(np.nanmean(np.abs(ic))), "ic_sign_stability": float(np.nanmean(np.abs(np.nanmean(np.sign(ic), 0))))}


def run_mapic(assets, seeds, seed):
    rng = np.random.default_rng(seed)
    parts, ics = [], []
    for aid in assets:
        t0 = time.time()
        df, ic = mapic_records(load_asset(aid), rng, seeds)
        if df is None:
            continue
        parts.append(df)
        ics.append(ic)
        print(f"  {aid}: {len(df)} test bars ({time.time() - t0:.0f}s) mean|IC| {ic['mean_abs_ic']:.3f} sign-stability {ic['ic_sign_stability']:.2f}", flush=True)
    R = pd.concat(parts, ignore_index=True).sort_values("date").reset_index(drop=True)
    print("-" * 110)
    out = [verdict("MAPIC logistic", R.date, R.mapic_ok, R.long_ok),
           verdict("random-shapelet control", R.date, R.random_ok, R.long_ok),
           verdict("MAPIC", R.date, R.mapic_ok, R.random_ok, ref_name="random")]
    stamp("mapic_verdicts.csv", pd.DataFrame(out))
    stamp("mapic_ic.csv", pd.DataFrame(ics))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", default="")
    ap.add_argument("--skip-entropy", action="store_true")
    ap.add_argument("--skip-mapic", action="store_true")
    ap.add_argument("--entropies", default="PE4,NNPE,EMDEE", help="PE4 = PE4/PE5/WPE4/WPE5 bundle")
    ap.add_argument("--seeds", type=int, default=5, help="random-shapelet controls per fold")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    assets = parse_assets(args.assets)
    t0 = time.time()
    print("=" * 110)
    print(f"WORKSTREAM 1 (full): entropy gates + MAPIC | assets {assets} | 2016+ walk-forward | pooled 21-day block bootstrap")
    print("=" * 110)
    if not args.skip_entropy:
        run_entropy(assets, [s.strip() for s in args.entropies.split(",")])
    if not args.skip_mapic:
        run_mapic(assets, args.seeds, args.seed)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
