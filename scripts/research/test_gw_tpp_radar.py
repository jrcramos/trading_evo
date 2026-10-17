# Research script (2026-10-17): Workstream 5 - Liquidity-sweep / fakeout radar as a Temporal Point Process with a Gromov-Wasserstein
# kernel regulariser (the idea 1.3 of the 2026-10-16 plan; not covered by the first four scripts).
#
# Events (from OHLC, causal): bullish sweep = Low[t] undercuts the lowest low of the previous 20 bars but the bar closes back above that
# level; bearish sweep = High[t] exceeds the highest high of the previous 20 bars but closes back below. Both sides form one point process
# per asset (event times in bar index). The radar's claim is that sweeps cluster, and the cluster state tells you whether the next sweep is a
# fakeout (reversal holds) or a genuine break.
# Rules tested (pooled over 9 assets, 2016+, 21-bar horizon, block-bootstrap verdicts):
#   reversal rule   bullish sweep -> long, bearish sweep -> short, scored on the 21-bar forward sign vs always-long on the same bars
#   intensity gate  take the reversal only when the pre-event conditional intensity is in the LOW / HIGH tercile (thresholds from training events)
#                   and, separately, test whether the reversal hit rate differs between top and bottom tercile (CI must exclude 0)
# Intensity models (fitted on events before 2016 only, never refitted):
#   count20     number of sweeps in the previous 20 bars (naive control: does a point-process add anything over a count?)
#   hawkes      exponential-kernel Hawkes MLE, lambda(t) = mu + alpha*beta*sum_j exp(-beta (t - t_j))
#   hawkes_gw   same likelihood plus  lam_gw * mean GW( K_param , K_nonparametric )  over sliding windows of 15 training events, where K_param is the
#               parametric kernel matrix on the window's event times and K_nonparametric uses the empirical (histogram) lag density; both are
#               mass-normalised so the regulariser compares kernel SHAPE. GW comes from the fused-GW solver in test_gw_pool.py (alpha = 1).
# The gw-regularised fit is a derivative-free (Nelder-Mead) optimisation: it is a faithful but small-scale implementation of the idea (one univariate
# process per asset), not a neural point-process with a learned sequence kernel.
# Usage: python scripts/research/test_gw_tpp_radar.py [--assets ...] [--lam-gw 5.0] [--lookback 20]
import argparse
import time
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from _novel_common import H, TEST_START, block_boot_groups, load_asset, load_ohlc, parse_assets, stamp, verdict
from test_gw_pool import fgw_multistart

warnings.filterwarnings("ignore")
WIN_EV = 15
LAGMAX = 60


def sweep_events(ohlc: pd.DataFrame, lookback: int):
    hi, lo, cl = ohlc["High"].values, ohlc["Low"].values, ohlc["Close"].values
    rmin = pd.Series(lo).rolling(lookback).min().shift(1).values
    rmax = pd.Series(hi).rolling(lookback).max().shift(1).values
    bull = (lo < rmin) & (cl > rmin)
    bear = (hi > rmax) & (cl < rmax)
    idx = np.where(bull | bear)[0]
    side = np.where(bull[idx], 1, -1)
    return idx, side


# ----------------------------------------------------------------------------- Hawkes
def hawkes_ll(params, t, T):
    mu, alpha, beta = np.exp(params[0]), 1 / (1 + np.exp(-params[1])) * 0.99, np.exp(params[2])
    A, ll = 0.0, 0.0
    prev = None
    for ti in t:
        A = 0.0 if prev is None else np.exp(-beta * (ti - prev)) * (1 + A)
        ll += np.log(mu + alpha * beta * A + 1e-12)
        prev = ti
    ll -= mu * T + alpha * np.sum(1 - np.exp(-beta * (T - t)))
    return ll


def kernel_matrix(tau, f):
    D = np.abs(tau[:, None] - tau[None, :])
    K = f(D)
    np.fill_diagonal(K, 0.0)
    K = K / max(K.sum(), 1e-12)
    return K / max(K.max(), 1e-12)


def gw_penalty(params, windows, lag_density, eps=0.02):
    mu, alpha, beta = np.exp(params[0]), 1 / (1 + np.exp(-params[1])) * 0.99, np.exp(params[2])
    Kp = np.array([kernel_matrix(w, lambda D: alpha * beta * np.exp(-beta * D)) for w in windows])
    Kn = np.array([kernel_matrix(w, lambda D: lag_density(D)) for w in windows])
    n = Kp.shape[1]
    Mf = np.zeros((len(windows), n, n))
    _, obj = fgw_multistart(Kp, Kn, Mf, 1.0, eps=eps, outer=10, inner=40)
    return float(np.mean(obj))


def make_lag_density(t_train):
    lags = []
    for i in range(len(t_train)):
        d = t_train[i + 1:] - t_train[i]
        lags.append(d[d <= LAGMAX])
    lags = np.concatenate(lags) if lags else np.array([1.0])
    hist, _ = np.histogram(lags, bins=np.arange(0, LAGMAX + 2))
    sm = np.convolve(hist.astype(float), np.ones(3) / 3, mode="same") + 1e-6
    sm = sm / sm.sum()
    return lambda D: sm[np.clip(np.round(D).astype(int), 0, LAGMAX)] * (D <= LAGMAX)


def fit_hawkes(t_train, T, lam_gw):
    x0 = np.array([np.log(len(t_train) / T), 0.0, np.log(0.3)])
    if lam_gw <= 0:
        f = lambda p: -hawkes_ll(p, t_train, T) / len(t_train)  # noqa: E731
    else:
        dens = make_lag_density(t_train)
        starts = np.arange(0, max(1, len(t_train) - WIN_EV), max(1, (len(t_train) - WIN_EV) // 20))
        windows = [t_train[s:s + WIN_EV].astype(float) for s in starts if s + WIN_EV <= len(t_train)]
        f = lambda p: -hawkes_ll(p, t_train, T) / len(t_train) + lam_gw * gw_penalty(p, windows, dens)  # noqa: E731
    res = minimize(f, x0, method="Nelder-Mead", options={"maxiter": 250, "xatol": 1e-3, "fatol": 1e-5})
    p = res.x
    return np.exp(p[0]), 1 / (1 + np.exp(-p[1])) * 0.99, np.exp(p[2])


def intensity_before(t_all, params):
    mu, alpha, beta = params
    lam = np.empty(len(t_all))
    A, prev = 0.0, None
    for i, ti in enumerate(t_all):
        A = 0.0 if prev is None else np.exp(-beta * (ti - prev)) * (1 + A)
        lam[i] = mu + alpha * beta * A
        prev = ti
    return lam


def count_before(t_all, win):
    return np.array([np.sum((t_all < ti) & (t_all >= ti - win)) for ti in t_all], float)


# ----------------------------------------------------------------------------- main
def asset_events(aid, lookback, lam_gw):
    a = load_asset(aid)
    oh = load_ohlc(aid).reindex(a.dates)
    idx, side = sweep_events(oh, lookback)
    n = len(a.p)
    tr_end = int(np.searchsorted(a.dates.values, np.datetime64(TEST_START)))
    t_all = idx.astype(float)
    tr_mask = idx < tr_end - H
    t_tr = t_all[tr_mask]
    if len(t_tr) < 60:
        return None
    T = float(tr_end - H)
    models = {"count20": count_before(t_all, 20)}
    p0 = fit_hawkes(t_tr, T, 0.0)
    models["hawkes"] = intensity_before(t_all, p0)
    p1 = fit_hawkes(t_tr, T, lam_gw)
    models["hawkes_gw"] = intensity_before(t_all, p1)
    keep = (idx >= tr_end) & (idx < n - H)
    ok_train = tr_mask
    df = pd.DataFrame({"date": a.dates[idx[keep]], "asset": aid, "side": side[keep]})
    fwd = a.fwd[idx[keep]]
    df["rev_ok"] = np.where(side[keep] == 1, fwd > 0, fwd < 0).astype(float)
    df["long_ok"] = (fwd > 0).astype(float)
    for nm, lam in models.items():
        lo_thr, hi_thr = np.quantile(lam[ok_train], [1 / 3, 2 / 3])
        df[f"{nm}_lam"] = lam[keep]
        df[f"{nm}_low"] = lam[keep] <= lo_thr
        df[f"{nm}_high"] = lam[keep] >= hi_thr
    return df, {"asset": aid, "n_train_events": int(len(t_tr)), "hawkes": p0, "hawkes_gw": p1,
                "branching_hawkes": p0[1], "branching_gw": p1[1], "beta_hawkes": p0[2], "beta_gw": p1[2]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", default="")
    ap.add_argument("--lam-gw", type=float, default=5.0)
    ap.add_argument("--lookback", type=int, default=20)
    args = ap.parse_args()
    assets = parse_assets(args.assets)
    t0 = time.time()
    print("=" * 120)
    print("WORKSTREAM 5: liquidity-sweep radar as a (GW-regularised) Hawkes process | pooled 21-day block bootstrap")
    print("=" * 120)
    parts, info = [], []
    for aid in assets:
        t1 = time.time()
        r = asset_events(aid, args.lookback, args.lam_gw)
        if r is None:
            print(f"  {aid}: too few training events")
            continue
        parts.append(r[0])
        info.append(r[1])
        i = r[1]
        print(f"  {aid}: {len(r[0])} test events | train events {i['n_train_events']} | branching hawkes {i['branching_hawkes']:.2f} gw {i['branching_gw']:.2f} | "
              f"beta {i['beta_hawkes']:.2f}/{i['beta_gw']:.2f} ({time.time() - t1:.0f}s)", flush=True)
    R = pd.concat(parts, ignore_index=True).sort_values("date").reset_index(drop=True)
    stamp("tpp_radar_rows.csv", R)
    print("-" * 120)
    out = [verdict("reversal rule (all sweeps)", R.date, R.rev_ok, R.long_ok)]
    for side, nm in ((1, "bullish sweeps -> long"), (-1, "bearish sweeps -> short")):
        s = R[R.side == side]
        out.append(verdict(nm, s.date, s.rev_ok, s.long_ok))
    for model in ("count20", "hawkes", "hawkes_gw"):
        print(f"intensity model {model}:")
        for tier in ("low", "high"):
            m = R[f"{model}_{tier}"].values
            s = R[m]
            out.append(verdict(f"{model} {tier}-tercile reversal", s.date, s.rev_ok, s.long_ok))
        hi_m, lo_m = R[f"{model}_high"].values, R[f"{model}_low"].values
        sub = R[hi_m | lo_m]
        obs, lo, hi = block_boot_groups(sub.date, sub.rev_ok.values, sub[f"{model}_high"].values)
        print(f"  reversal hit rate high-minus-low tercile {obs * 100:+5.2f}pp CI [{lo * 100:+5.2f},{hi * 100:+5.2f}] separates={lo > 0 or hi < 0}", flush=True)
        out.append({"name": f"{model} high-minus-low", "diff_pp": obs * 100, "ci_lo": lo * 100, "ci_hi": hi * 100})
    stamp("tpp_radar_verdicts.csv", pd.DataFrame(out))
    stamp("tpp_radar_fits.csv", pd.DataFrame(info).drop(columns=["hawkes", "hawkes_gw"]))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
