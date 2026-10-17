# Research script (2026-10-16, rev. 2026-10-17): Workstream 4 - Empirical-Dynamic-Modelling predictive laws (GP-EDM family) vs 1/d analog voting,
# and driver screening (SHREC, convergent cross mapping / sorting) checked out of sample.
#
# Part A  predictive laws for the next 21-bar return (vol units). Delay-embed vol-normalised returns (E = 6, tau = 1). For each query take the
#         N = 150 nearest KNOWN-OUTCOME embedding rows (own asset: bars <= t-21; pooled: all assets, 31-day calendar embargo), then:
#           knn_1d       1/d weighted mean/std of the k = 15 nearest outcomes                              [future_forecast_knn.m today]
#           simplex_mv   Multiview simplex: all 20 three-dim delay subsets, leave-one-out skill within the neighbours, average the top 5
#           smap         S-Map: locally weighted ridge regression (theta = 2) on the neighbours
#           gp_ard       ARD-RBF GP on the neighbours (noise marginalised, closed-form predictive)
#           gp_mv        refit the GP on the 3 delay dims with the greatest inverse length scale (multiview selection)
#           gp_pool      the same ARD GP with neighbours drawn from the POOLED 9-asset library (the hierarchical / shared-hyperparameter variant;
#                        we do NOT run full hierarchical Bayesian inference with per-asset hyperpriors - that is not implemented)
#           gp_pool_mv   greatest-inverse-length-scale refit on the pooled neighbours
#         Calibration first: pooled 80% interval coverage with block-bootstrap CI (must contain 0.80); then CRPS skill vs a climatological Gaussian
#         (paired block-bootstrap of CRPS difference vs knn_1d) and direction vs always-long (pooled verdict).
# Part B  driver screening on the TRAINING period (< 2016) only, per asset:
#           SHREC  neighbour graph of the embedding, baseline scale d1 = nearest-neighbour distance, local decay s_i by root-finding so that
#                  sum_j exp(-(d_ij - d1)/s_i) = log2(k); leading non-trivial eigenvectors of the symmetrised graph = reconstructed driver;
#                  KEPT if max|Spearman| to a candidate beats the circular-shift surrogates. Two thresholds: the literature setting (50 surrogates,
#                  p <= 0.05) and a strict one (200 surrogates, Bonferroni over candidates).
#           CCM / CCS  cross-map each candidate from the asset's shadow manifold: skill rho at growing library sizes, KEPT if skill converges
#                  (rho(Lmax) > rho(Lmin)) and beats shifted-surrogate skill. CCS uses rank weights 1/j for the neighbours instead of distance weights.
#         Candidates: 10Y yield change, DXY, oil, TLT, HYG, VIX, copper/gold, BTC leader, and real-yield (TIPS, FRED DFII10) when reachable.
#         Out-of-sample: yearly walk-forward logistic direction models (2016+) on each KEPT set vs the ALL set, pooled verdicts vs always-long.
# Usage: python scripts/research/test_gpedm_shrec.py [--assets ...] [--phases 2] [--skip-gpedm] [--skip-drivers]
import argparse
import time
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import brentq
from scipy.sparse.linalg import eigsh
from scipy.stats import norm, spearmanr
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as C, RBF, WhiteKernel
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from _novel_common import (H, TEST_START, WORK, block_boot, load_asset, parse_assets, stamp, test_indices, verdict)

warnings.filterwarnings("ignore")
E_DIM = 6
Z80 = 1.2815515655446004
EMBARGO = np.timedelta64(31, "D")
SUBS3 = list(combinations(range(E_DIM), 3))


def embed(z, E):
    n = len(z)
    X = np.full((n, E), np.nan)
    for j in range(E):
        X[j:, j] = z[: n - j]
    return X


def crps_gauss(y, mu, sd):
    sd = max(sd, 1e-6)
    z = (y - mu) / sd
    return sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


# ----------------------------------------------------------------------------- predictive laws
def gp_predict(Xn, yn, xq, dims=None):
    if dims is not None:
        Xn, xq = Xn[:, dims], xq[dims]
    k = C(1.0, (1e-2, 1e2)) * RBF(length_scale=np.ones(Xn.shape[1]), length_scale_bounds=(0.1, 100.0)) + WhiteKernel(0.5, (1e-2, 5.0))
    gp = GaussianProcessRegressor(kernel=k, normalize_y=True, n_restarts_optimizer=0).fit(Xn, yn)
    mu, sd = gp.predict(xq[None, :], return_std=True)
    return float(mu[0]), float(sd[0]), np.atleast_1d(gp.kernel_.k1.k2.length_scale)


def _simplex_loo(Xs, y, k=4):
    D = np.linalg.norm(Xs[:, None] - Xs[None], axis=2)
    np.fill_diagonal(D, np.inf)
    nb = np.argpartition(D, k, axis=1)[:, :k]
    d = np.take_along_axis(D, nb, 1)
    w = np.exp(-d / np.maximum(d.min(1, keepdims=True), 1e-9))
    return (w * y[nb]).sum(1) / w.sum(1)


def simplex_multiview(Xn, yn, xq, top=5, k=4):
    preds, skills, resid = [], [], []
    for s in SUBS3:
        s = list(s)
        loo = _simplex_loo(Xn[:, s], yn, k)
        c = np.corrcoef(loo, yn)[0, 1]
        d = np.linalg.norm(Xn[:, s] - xq[s], axis=1)
        nb = np.argpartition(d, k)[:k]
        w = np.exp(-d[nb] / max(d[nb].min(), 1e-9))
        preds.append((w * yn[nb]).sum() / w.sum())
        skills.append(c if np.isfinite(c) else -1)
        resid.append(np.mean((loo - yn) ** 2))
    sel = np.argsort(skills)[::-1][:top]
    mu = float(np.mean(np.array(preds)[sel]))
    sd = float(np.sqrt(np.var(np.array(preds)[sel]) + np.mean(np.array(resid)[sel])))
    return mu, sd


def smap(Xn, yn, xq, theta=2.0, ridge=1.0):
    d = np.linalg.norm(Xn - xq, axis=1)
    w = np.exp(-theta * d / max(d.mean(), 1e-9))
    A = np.c_[np.ones(len(Xn)), Xn]
    Wm = A * w[:, None]
    beta = np.linalg.solve(A.T @ Wm + ridge * np.eye(A.shape[1]), Wm.T @ yn)
    res = yn - A @ beta
    return float(np.r_[1.0, xq] @ beta), float(np.sqrt(np.average(res ** 2, weights=w)))


# ----------------------------------------------------------------------------- library
def prep_asset(aid):
    a = load_asset(aid)
    z = np.clip(a.lr / np.where(a.vol > 0, a.vol, np.nan), -8, 8)
    X = embed(z, E_DIM)
    o = np.clip(a.fwd / (a.vol * np.sqrt(H)), -6, 6)
    return a, X, o


def run_gpedm(assets, n_neigh, phases):
    prepared = {aid: prep_asset(aid) for aid in assets}
    parts = []
    for ai, aid in enumerate(assets):
        a, X, o = prepared[aid]
        ok = np.isfinite(X).all(1) & np.isfinite(o)
        parts.append(pd.DataFrame({"date": a.dates.values[ok], "asset": ai}).join(pd.DataFrame(X[ok], columns=range(E_DIM)).reset_index(drop=True)).assign(o=o[ok]))
    lib = pd.concat(parts, ignore_index=True).sort_values("date", kind="stable").reset_index(drop=True)
    PD, PX, PO = lib["date"].values, lib[list(range(E_DIM))].values, lib["o"].values
    methods = ["knn_1d", "simplex_mv", "smap", "gp_ard", "gp_mv", "gp_pool", "gp_pool_mv", "clim"]
    recs = []
    t_start = time.time()
    for ai, aid in enumerate(assets):
        a, X, o = prepared[aid]
        T = test_indices(a)
        T = T[np.isfinite(X[T]).all(1) & np.isfinite(a.vol[T]) & np.isfinite(o[T])]
        n0 = len(recs)
        for ph in range(phases):
            for t in T[(ph * 7) % H:][::H]:
                lo, hi = 126, t - H
                valid = np.isfinite(X[lo:hi + 1]).all(1) & np.isfinite(o[lo:hi + 1])
                rows = np.where(valid)[0] + lo
                cut = int(np.searchsorted(PD, a.dates.values[t] - EMBARGO, side="right"))
                if len(rows) < n_neigh + 50 or cut < n_neigh + 500:
                    continue
                d = np.linalg.norm(X[rows] - X[t], axis=1)
                nn = np.argsort(d)[:n_neigh]
                Xn, yn, dn = X[rows[nn]], o[rows[nn]], d[nn]
                dp = np.linalg.norm(PX[:cut] - X[t], axis=1)
                pn = np.argsort(dp)[:n_neigh]
                Xp, yp = PX[pn], PO[pn]
                y_true = o[t]
                w = 1.0 / (dn[:15] + 1e-6)
                mu = np.average(yn[:15], weights=w)
                pred = {"knn_1d": (mu, np.sqrt(np.average((yn[:15] - mu) ** 2, weights=w)))}
                pred["simplex_mv"] = simplex_multiview(Xn, yn, X[t])
                pred["smap"] = smap(Xn, yn, X[t])
                m, s, ls = gp_predict(Xn, yn, X[t])
                pred["gp_ard"] = (m, s)
                m2, s2, _ = gp_predict(Xn, yn, X[t], dims=np.argsort(ls)[:3])
                pred["gp_mv"] = (m2, s2)
                m, s, ls = gp_predict(Xp, yp, X[t])
                pred["gp_pool"] = (m, s)
                m2, s2, _ = gp_predict(Xp, yp, X[t], dims=np.argsort(ls)[:3])
                pred["gp_pool_mv"] = (m2, s2)
                pred["clim"] = (float(o[rows].mean()), float(o[rows].std()))
                rec = {"date": a.dates[t], "asset": aid, "actual": 1 if a.fwd[t] >= 0 else -1}
                for nme, (m, s) in pred.items():
                    s = max(float(s), 1e-6)
                    rec[f"{nme}_dir"] = 1 if m >= 0 else -1
                    rec[f"{nme}_crps"] = crps_gauss(y_true, m, s)
                    rec[f"{nme}_cov"] = float(abs(y_true - m) <= Z80 * s)
                    rec[f"{nme}_w"] = 2 * Z80 * s
                recs.append(rec)
        print(f"  {aid}: {len(recs) - n0} queries ({time.time() - t_start:.0f}s elapsed)", flush=True)
    R = pd.DataFrame(recs).sort_values("date").reset_index(drop=True)
    stamp("gpedm_rows.csv", R)
    print("-" * 120)
    long_ok = (R.actual == 1).astype(float)
    out = []
    print("direction (pooled verdicts):")
    out.append(verdict("always-long", R.date, long_ok, long_ok))
    for m in methods:
        out.append(verdict(f"{m}", R.date, (R[f"{m}_dir"] == R.actual).astype(float), long_ok))
    print("direction vs knn_1d:")
    base = (R["knn_1d_dir"] == R.actual).astype(float)
    for m in methods[1:-1]:
        out.append(verdict(m, R.date, (R[f"{m}_dir"] == R.actual).astype(float), base, ref_name="knn_1d"))
    print("calibration (80% interval coverage, block-bootstrap CI) and CRPS skill vs climatology / vs knn_1d:")
    rows = []
    for m in methods:
        cov, lo, hi = block_boot(R.date, R[f"{m}_cov"].values)
        skill = 1 - R[f"{m}_crps"].mean() / R["clim_crps"].mean()
        d = R["knn_1d_crps"].values - R[f"{m}_crps"].values            # positive = better than knn_1d
        dm, dlo, dhi = block_boot(R.date, d)
        calibrated = lo <= 0.80 <= hi
        rows.append({"method": m, "cov80": cov * 100, "cov_lo": lo * 100, "cov_hi": hi * 100, "calibrated": calibrated, "width": R[f"{m}_w"].mean(),
                     "crps_skill_vs_clim": skill, "crps_gain_vs_knn": dm, "gain_lo": dlo, "gain_hi": dhi, "beats_knn_crps": dlo > 0})
        print(f"  {m:11s} cov80 {cov * 100:5.1f}% CI [{lo * 100:5.1f},{hi * 100:5.1f}] calibrated={calibrated} | width {R[f'{m}_w'].mean():.2f} | CRPS skill {skill:+.4f} | "
              f"gain vs knn {dm:+.4f} [{dlo:+.4f},{dhi:+.4f}] beats={dlo > 0}", flush=True)
    stamp("gpedm_verdicts.csv", pd.DataFrame(out))
    stamp("gpedm_calibration.csv", pd.DataFrame(rows))


# ----------------------------------------------------------------------------- driver screening
def local_decay(d_sorted, k):
    gap = d_sorted[:k] - d_sorted[0]
    target = np.log2(k)
    scale = max(np.median(gap), 1e-9)
    try:
        return brentq(lambda s: np.exp(-gap / s).sum() - target, scale * 1e-4, scale * 1e4, xtol=1e-10)
    except ValueError:
        return scale


def shrec_driver(X, k=30, theiler=8, n_vec=2):
    n = len(X)
    D = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
    idx = np.arange(n)
    D[np.abs(idx[:, None] - idx[None, :]) <= theiler] = np.inf
    rows, cols, vals = [], [], []
    for i in range(n):
        nb = np.argpartition(D[i], k)[:k]
        d = np.sort(D[i, nb])
        s = local_decay(d, k)
        rows += [i] * k
        cols += list(nb)
        vals += list(np.exp(-(D[i, nb] - d[0]) / s))
    A = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n))
    A = A + A.T - A.multiply(A.T)
    deg = np.asarray(A.sum(1)).ravel()
    dinv = sparse.diags(1.0 / np.sqrt(np.maximum(deg, 1e-12)))
    w, v = eigsh(dinv @ A @ dinv, k=n_vec + 1, which="LA")
    return (dinv @ v[:, np.argsort(-w)[1:n_vec + 1]]).T


def max_abs_spearman(vecs, series):
    m = np.isfinite(series)
    return 0.0 if m.sum() < 200 else max(abs(spearmanr(v[m], series[m])[0]) for v in vecs)


def cross_map_skill(X, series, lib_size, n_target, rng, rank_weights=False, k=None, reps=6):
    """Cross-map `series` from the manifold X: predict series[target] from its E+1 nearest library points. Returns mean Pearson rho."""
    n, E = X.shape
    k = k or E + 1
    rhos = []
    for _ in range(reps):
        perm = rng.permutation(n)
        lib, tgt = perm[:lib_size], perm[lib_size:lib_size + n_target] if lib_size + n_target <= n else perm[-n_target:]
        d = np.linalg.norm(X[tgt][:, None, :] - X[lib][None, :, :], axis=2)
        d[np.abs(tgt[:, None] - lib[None, :]) <= 8] = np.inf
        nb = np.argpartition(d, k, axis=1)[:, :k]
        dd = np.take_along_axis(d, nb, 1)
        if rank_weights:
            order = np.argsort(dd, axis=1)
            nb = np.take_along_axis(nb, order, 1)
            w = np.tile(1.0 / np.arange(1, k + 1), (len(tgt), 1))
        else:
            w = np.exp(-dd / np.maximum(dd.min(1, keepdims=True), 1e-9))
        pred = (w * series[lib][nb]).sum(1) / w.sum(1)
        rhos.append(np.corrcoef(pred, series[tgt])[0, 1])
    return float(np.nanmean(rhos))


def load_tips():
    path = WORK / "dfii10.csv"
    try:
        from core import market_context as mc
        s = mc._fred("DFII10")
        s.to_csv(path)
    except Exception as e:  # noqa: BLE001
        if not path.exists():
            print(f"  TIPS (FRED DFII10) unreachable ({type(e).__name__}); candidate dropped")
            return None
        s = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
    return (s - s.shift(21)).shift(1).rename("tips_chg21")


def oos_logit(a, F, cols, years_from=2016):
    """Yearly walk-forward logistic direction model on feature columns `cols` -> DataFrame(row, ok)."""
    n = len(a.p)
    recs = []
    for Y in range(years_from, int(a.dates.year.max()) + 1):
        t0 = int(np.searchsorted(a.dates.values, np.datetime64(f"{Y}-01-01")))
        t1 = int(np.searchsorted(a.dates.values, np.datetime64(f"{Y + 1}-01-01")))
        tr = np.arange(126, t0 - H)
        te = np.arange(t0, min(t1, n - H))
        if len(te) == 0:
            continue
        Xtr, Xte = F[tr][:, cols], F[te][:, cols]
        mtr = np.isfinite(Xtr).all(1) & np.isfinite(a.fwd[tr])
        if mtr.sum() < 500:
            continue
        sc = StandardScaler().fit(Xtr[mtr])
        clf = LogisticRegression(C=0.05, max_iter=300).fit(sc.transform(Xtr[mtr]), (a.fwd[tr][mtr] > 0).astype(int))
        p = np.where(np.isfinite(Xte).all(1), clf.predict_proba(sc.transform(np.nan_to_num(Xte)))[:, 1], 0.99)       # missing -> long
        recs.append(pd.DataFrame({"row": te, "ok": ((p >= 0.5) == (a.fwd[te] > 0)).astype(float)}))
    return pd.concat(recs) if recs else None


def run_drivers(assets, k_nn, seed):
    from core import market_context as mc
    panel = mc.load_panel(refresh=False)
    if panel is None:
        print("no cached market panel (data_cache/market_context_1d.csv) - driver screening skipped")
        return
    macros = [c for c in ["tnx_chg21", "dxy_r21", "oil_r21", "tlt_r21", "hyg_r21", "vix_chg21", "cu_gold_m21"] if c in panel.columns]
    tips = load_tips()
    btc = load_asset("BTC")
    btc_r21 = pd.Series(btc.lp - pd.Series(btc.lp).shift(21).values, index=btc.dates).shift(1)
    rng = np.random.default_rng(seed)
    sel_rows, oos = [], {k: [] for k in ("shrec50", "shrec200", "ccm", "ccs", "all")}
    for aid in assets:
        a, Xe, _ = prep_asset(aid)
        Xe5 = embed(np.clip(a.lr / np.where(a.vol > 0, a.vol, np.nan), -8, 8), 5)
        tr_end = int(np.searchsorted(a.dates.values, np.datetime64(TEST_START)))
        valid = np.where(np.isfinite(Xe5[:tr_end]).all(1))[0]
        valid = valid[valid >= 126][-2500:]
        if len(valid) < 800:
            print(f"{aid}: not enough training rows ({len(valid)})")
            continue
        vecs = shrec_driver(Xe5[valid], k=k_nn)
        cand = {m: panel[m].reindex(a.dates, method="ffill").values.astype(float) for m in macros}
        if tips is not None:
            cand["tips_chg21"] = tips.reindex(a.dates, method="ffill").values.astype(float)
        if aid != "BTC":
            cand["btc_r21"] = btc_r21.reindex(a.dates, method="ffill").values.astype(float)
        m_total = len(cand)
        X5v = Xe5[valid]
        for nm, full in cand.items():
            obs = max_abs_spearman(vecs, full[valid])
            sur = np.array([max_abs_spearman(vecs, np.roll(full, int(rng.integers(252, len(full) - 252)))[valid]) for _ in range(200)])
            p50 = (1 + (sur[:50] >= obs).sum()) / 51
            p200 = (1 + (sur >= obs).sum()) / 201
            sv = full[valid]
            fin = np.isfinite(sv)
            if fin.sum() > 1500:
                Xf, sf = X5v[fin], (sv[fin] - sv[fin].mean()) / (sv[fin].std() + 1e-12)
                res = {}
                for tag, rw in (("ccm", False), ("ccs", True)):
                    lo_s = cross_map_skill(Xf, sf, 200, 300, rng, rw)
                    hi_s = cross_map_skill(Xf, sf, min(1200, len(Xf) - 301), 300, rng, rw)
                    sur_hi = []
                    for _ in range(15):
                        sh = np.roll(sf, int(rng.integers(252, len(sf) - 252)))
                        sur_hi.append(cross_map_skill(Xf, sh, min(1200, len(Xf) - 301), 300, rng, rw, reps=2))
                    res[tag] = (hi_s > lo_s) and (hi_s > np.percentile(sur_hi, 95))
                    res[tag + "_rho"] = hi_s
            else:
                res = {"ccm": False, "ccs": False, "ccm_rho": np.nan, "ccs_rho": np.nan}
            sel_rows.append({"asset": aid, "driver": nm, "rho": obs, "p50": p50, "p200": p200, "shrec50": p50 <= 0.05,
                             "shrec200": p200 <= 0.05 / m_total, "ccm": res["ccm"], "ccs": res["ccs"], "ccm_rho": res["ccm_rho"], "ccs_rho": res["ccs_rho"]})
        sub = pd.DataFrame([r for r in sel_rows if r["asset"] == aid])
        print(f"{aid:8s} shrec50 {list(sub[sub.shrec50].driver)} | shrec200 {list(sub[sub.shrec200].driver)} | ccm {list(sub[sub.ccm].driver)} | ccs {list(sub[sub.ccs].driver)}", flush=True)
        # out-of-sample use of each kept set
        names = list(cand)
        F = np.c_[[cand[n] for n in names]].T
        for tag in oos:
            cols = list(range(len(names))) if tag == "all" else [i for i, n in enumerate(names) if bool(sub[sub.driver == n][tag].iloc[0])]
            r = oos_logit(a, F, cols) if cols else None
            if r is None:                       # empty kept set -> predict always long
                te = test_indices(a)
                r = pd.DataFrame({"row": te, "ok": (a.fwd[te] > 0).astype(float)})
            oos[tag].append(r.assign(date=a.dates[r.row.values], asset=aid, long_ok=(a.fwd[r.row.values] > 0).astype(float)))
    sel = pd.DataFrame(sel_rows)
    stamp("driver_screen.csv", sel)
    print("-" * 120)
    print("selectivity (share of candidate-asset pairs kept):", {k: f"{sel[k].mean() * 100:.0f}%" for k in ("shrec50", "shrec200", "ccm", "ccs")})
    out = []
    print("out-of-sample yearly-walk-forward logistic on each kept set (pooled verdicts):")
    for tag, parts in oos.items():
        R = pd.concat(parts, ignore_index=True).sort_values("date").reset_index(drop=True)
        out.append(verdict(f"logit[{tag}]", R.date, R.ok, R.long_ok))
    base = pd.concat(oos["all"], ignore_index=True).sort_values("date").reset_index(drop=True)
    print("kept set vs ALL macros:")
    for tag in ("shrec50", "shrec200", "ccm", "ccs"):
        R = pd.concat(oos[tag], ignore_index=True).sort_values("date").reset_index(drop=True)
        mg = R.merge(base[["date", "asset", "row", "ok"]], on=["date", "asset", "row"], suffixes=("", "_all"))
        out.append(verdict(f"logit[{tag}]", mg.date, mg.ok, mg.ok_all, ref_name="logit[all]"))
    stamp("driver_oos_verdicts.csv", pd.DataFrame(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", default="")
    ap.add_argument("--neigh", type=int, default=150)
    ap.add_argument("--k-graph", type=int, default=30)
    ap.add_argument("--phases", type=int, default=2)
    ap.add_argument("--skip-gpedm", action="store_true")
    ap.add_argument("--skip-drivers", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    assets = parse_assets(args.assets)
    t0 = time.time()
    print("=" * 120)
    print(f"WORKSTREAM 4 (full): EDM predictive laws + driver screening | assets {assets} | pooled 21-day block bootstrap")
    print("=" * 120)
    if not args.skip_gpedm:
        run_gpedm(assets, args.neigh, args.phases)
    if not args.skip_drivers:
        run_drivers(assets, args.k_graph, args.seed)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
