# Research script (2026-10-02 exotic round 2, lane B, idea 10): long-horizon bands (63 / 126 / 210 bars, h = 21 as harness anchor).
# Pre-registration: RESULTS.md ("Idea 10"). Pure Python, GPU allowed, no shipped file is modified.
# Stages (per horizon): build -> chain -> extras ; then dev (once, bug catching + names VREF) ; then confirm (ONCE, all horizons, refuses to run twice).
#   python idea10_longhorizon.py build  --h 63
#   python idea10_longhorizon.py chain  --h 63
#   python idea10_longhorizon.py extras --h 63
#   python idea10_longhorizon.py tests
#   python idea10_longhorizon.py dev
#   python idea10_longhorizon.py confirm
import os, sys, argparse, copy
_NT = os.environ.get("IDEA10_THREADS", "3")
os.environ["OMP_NUM_THREADS"] = _NT; os.environ["MKL_NUM_THREADS"] = _NT; os.environ["OPENBLAS_NUM_THREADS"] = _NT
from dataclasses import replace
from numpy.lib.stride_tricks import sliding_window_view
from exo_common import *
torch.set_num_threads(int(_NT))
from scipy.stats import norm
from core import moe_eval as ce

HS = (63, 126, 210, 21)
KNOWN = {21: 32, 63: 100, 126: 195, 210: 320}       # candidate rule, calendar days: ceil(1.5 h) + 5 (the shipped 32 days at h = 21), plus the true-end-date rule
EMB = {21: 54, 63: 100, 126: 205, 210: 326}         # embargo of the annual refits / gate rows (true max span of h bars in the 2001+ data is 53 / 112 / 203 / 325 days: a 2008 gap in the JPY file); asserted per year
SLOT = [h - 1 for h in md.H_GRID]                    # the 4 slots of the shipped code: slots 0/1 carry [u_h, m_h], 2/3 are copies
HALF = {"2016-2020": (2016, 2020), "2021-2026": (2021, 2026)}
CLIP = 6.0
NEW_EXPERTS = ["VL_g", "VL_an"]
ALL_EXPERTS = list(SHIP_EXPERTS) + NEW_EXPERTS
NOAN = ["N_g", "N_lo", "N_mid", "N_hi", "B_asset", "B_g", "B_lo", "B_mid", "B_hi", "V_g", "V_lo", "V_mid", "V_hi", "VL_g"]


# ======================================================================================================
# Outcomes
# ======================================================================================================
def outcomes(p, h):
    """Per bar t: u_h terminal, m_h lowest close inside the window (<= 0), rv_h realised daily vol of bars t+1..t+h, end date of the outcome. NaN where unknown."""
    N = p.n
    lc = np.log(p.close)
    s = p.s
    u = np.full(N, np.nan); m = np.full(N, np.nan); rv = np.full(N, np.nan)
    end = np.full(N, np.datetime64("2262-01-01"), dtype="datetime64[D]")
    if N <= h:
        return u, m, rv, end
    sc = s[:N - h] * np.sqrt(h)
    u[:N - h] = np.clip((lc[h:] - lc[:N - h]) / sc, -CLIP, CLIP)
    w = sliding_window_view(lc, h + 1)                      # row t = lc[t .. t+h]
    m[:N - h] = np.clip((w.min(1) - lc[:N - h]) / sc, -CLIP, 0.0)
    cs = np.r_[0.0, np.cumsum(p.lr ** 2)]
    rv[:N - h] = np.sqrt((cs[h + 1:] - cs[1:N - h + 1]) / h)
    end[:N - h] = p.dates.values.astype("datetime64[D]")[h:]
    return u, m, rv, end


def long_lag_feats(p):
    """Long-memory volatility lags for the VL expert: log(sd126 / s), log(sd252 / s), log(sd504 / s), mom126, mom252 (all causal: rolling windows ending at t)."""
    sr = pd.Series(p.lr)
    f = []
    for w, mpd in ((126, 63), (252, 126), (504, 252)):
        sd = sr.rolling(w, min_periods=mpd).std(ddof=1).to_numpy()
        f.append(np.log((sd + 1e-9) / p.s))
    qn = {n: i for i, n in enumerate(p.qnames)}
    f += [p.qfeat[:, qn["mom126"]], p.qfeat[:, qn["mom252"]]]
    return np.column_stack(f).astype(np.float32)


def library_long(lib, panels, h):
    """Library copy whose zpath slots [4, 9, 14, 20] hold [u_h, m_h, u_h, m_h] (everything else NaN), plus end dates of every library row."""
    G = len(lib.date)
    Z = np.full((G, md.HORIZON), np.nan, dtype=np.float32)
    lend = np.full(G, np.datetime64("2262-01-01"), dtype="datetime64[D]")
    for a in md.ASSETS:
        lo, hi = lib.seg[a]
        u, m, rv, end = outcomes(panels[a], h)
        Z[lo:hi, SLOT[0]] = u; Z[lo:hi, SLOT[1]] = m; Z[lo:hi, SLOT[2]] = u; Z[lo:hi, SLOT[3]] = m
        lend[lo:hi] = end
    return replace(lib, zpath=Z), lend


def query_arrays(d, panels, h):
    n = d.n
    y = np.full((n, 4), np.nan, np.float32); rv = np.full(n, np.nan, np.float32)
    qend = np.full(n, np.datetime64("2262-01-01"), dtype="datetime64[D]")
    for ai, a in enumerate(md.ASSETS):
        sel = np.where(d.asset_id == ai)[0]
        t = d.t_idx[sel]
        u, m, r, end = outcomes(panels[a], h)
        y[sel, 0], y[sel, 1], y[sel, 2], y[sel, 3] = u[t], m[t], u[t], m[t]
        rv[sel] = r[t]; qend[sel] = end[t]
    return y, rv, qend


def assert_known(d, lend, c_row, h):
    """The outcome of every candidate must END at least one calendar day before the query date (full horizon known at the query bar)."""
    ok = c_row >= 0
    cj = np.where(ok, c_row, 0)
    gap = (d.date[:, None].astype("datetime64[D]") - lend[cj]).astype(int)
    worst = int(np.where(ok, gap, 10 ** 6).min())
    assert worst >= 1, f"LEAK at h={h}: a candidate's outcome ends only {worst} days before the query"
    return worst


def load_ds(h, d):
    z = np.load(EXWORK / f"cand10_L{h}.npz", allow_pickle=True)
    yy = np.load(EXWORK / f"ylong10_L{h}.npz")
    arrays = {k: getattr(d, k) for k in ARRAY_KEYS if hasattr(d, k) and k not in ("c_idx", "pair", "rho", "Zp", "c_asset", "y", "rv21f", "ypath")}
    arrays.update({k: z[k] for k in ("c_idx", "pair", "rho", "Zp", "c_asset")})
    arrays["y"] = yy["y"]; arrays["rv21f"] = yy["rv"]; arrays["ypath"] = np.full((d.n, md.HORIZON), np.nan, np.float32)
    ds = Dataset(arrays, list(d.qnames), [str(x) for x in z["pair_names"]])
    ds.qend = yy["qend"]
    return ds


# ======================================================================================================
# Stage: build (candidates under the horizon's known-outcome rule + candidate canary)
# ======================================================================================================
def stage_build(h):
    t0 = time.time()
    d = Data(MOE_WORK / "ds_pool.npz")        # (lighter than load_base: the shipped expert curves are not needed here)
    panels = build_panels()
    worst = check_panels(d, panels)
    print("panel check (max rel err s / max abs err qfeat / max abs err y21):", {k: tuple(round(x, 6) for x in v) for k, v in worst.items()}, flush=True)
    lib0 = mp.build_library(panels)
    lib, lend = library_long(lib0, panels, h)
    y, rv, qend = query_arrays(d, panels, h)
    np.savez_compressed(EXWORK / f"ylong10_L{h}.npz", y=y, rv=rv, qend=qend)
    q_rows = query_rows(lib0, d)
    views = real_views(lib0)
    kd = KNOWN[h]
    print(f"h={h} known-days rule {kd}; library built ({time.time()-t0:.0f}s); known share of queries {np.isfinite(y[:,0]).mean():.3f}", flush=True)
    lend_t = torch.as_tensor(lend.astype("datetime64[D]").astype(np.int64), device=DEVICE)
    days_t = torch.as_tensor(lib.date.astype("datetime64[D]").astype(np.int64), device=DEVICE)
    allow = lambda vi, qb: lend_t[None, :] <= (days_t[qb][:, None] - 1)       # the candidate's TRUE outcome end date is before the query date
    c_row, rho, rank, pair = retrieve_general(lib, views, q_rows, known_days=kd, allow=allow, verbose=True)
    wk = assert_causal(d, lib, c_row, known_days=kd)
    wo = assert_known(d, lend, c_row, h)
    ok = c_row >= 0
    cj = np.where(ok, c_row, 0)
    nanout = int(np.isnan(lib.zpath[cj][:, :, SLOT[0]])[ok].sum())
    assert nanout == 0, "a candidate has an unknown outcome"
    print(f"  candidates per query {ok.sum(1).mean():.1f}; min age {wk} days (rule {kd}); min days between a candidate's outcome end and its query {wo}; unknown-outcome candidates {nanout}", flush=True)
    d2 = copy.copy(d); d2.y = y; d2.rv21f = rv
    ds = build_dataset(d2, lib, c_row, rho, pair, POOL_PAIR_FEATURES)
    np.savez_compressed(EXWORK / f"cand10_L{h}.npz", c_idx=ds.c_idx, rho=ds.rho, pair=ds.pair, Zp=ds.Zp, c_asset=ds.c_asset, pair_names=np.array(ds.pair_names))
    # candidate canary: candidates from the FUTURE (cutoff -30 days) on the development scoring years 2011-2015
    dev_rows = np.where((d.year >= 2011) & (d.year <= 2015))[0]
    c2, rho2, _, _ = retrieve_general(lib, views, q_rows[dev_rows], known_days=-30, require_finished=False)
    ok2 = c2 >= 0
    cj2 = np.where(ok2, c2, 0)
    Zl = lib.zpath[cj2][:, :, SLOT].astype(np.float32); Zl[~ok2] = np.nan
    leaky = mm.quantiles_from_weights(Zl, mm.analog_weights(rho2, None, ok2, 1, k=20))
    full = np.full((d.n, 4, mm.NT), np.nan, np.float32); full[dev_rows] = leaky
    np.savez_compressed(EXWORK / f"canary10_L{h}.npz", curves=full)
    print(f"build done ({time.time()-t0:.0f}s)", flush=True)


# ======================================================================================================
# Stage: chain (shipped annual walk-forward, all five groups, with the horizon's embargo)
# ======================================================================================================
def check_embargo(ds, h):
    """Every training row of the annual chain and every gate row must have its outcome END before the year start (true end dates)."""
    emb = np.timedelta64(EMB[h], "D")
    worst = 10 ** 6
    for k in range(2008, 2027):
        j1 = np.datetime64(f"{k}-01-01")
        cutoff = j1 - emb
        itr = np.where((ds.date < cutoff) & ds.known)[0]
        if len(itr):
            worst = min(worst, int((j1 - ds.qend[itr].max()).astype(int)))
    assert worst >= 1, f"LEAK: a training row's outcome ends {worst} days before the year start"
    return worst


def stage_chain(h):
    d = Data(MOE_WORK / "ds_pool.npz")        # (lighter than load_base: the shipped expert curves are not needed here)
    ds = load_ds(h, d)
    print(f"h={h}: rows {ds.n}, known {int(ds.known.sum())}; embargo margin (min days between a training outcome end and the year start): {check_embargo(ds, h)}", flush=True)
    mt.EMBARGO = np.timedelta64(EMB[h], "D")
    t0 = time.time()
    EQ, tw = mt.run_chain(ds, range(2008, 2027), "ATNBV", 2, progress=lambda m: print("   ", m, flush=True))
    np.savez_compressed(EXWORK / f"eq10_L{h}.npz", EQ=EQ[:, :, :2, :].astype(np.float32), experts=np.array(SHIP_EXPERTS))
    print(f"chain done in {time.time()-t0:.0f}s", flush=True)


# ======================================================================================================
# Stage: extras (VL experts, reflection-principle scale, vol canary)
# ======================================================================================================
def feature_matrix(d, panels):
    XL = np.full((d.n, 5), np.nan, np.float32)
    for ai, a in enumerate(md.ASSETS):
        sel = np.where(d.asset_id == ai)[0]
        XL[sel] = long_lag_feats(panels[a])[d.t_idx[sel]]
    return XL


def stage_extras(h):
    d = Data(MOE_WORK / "ds_pool.npz")        # (lighter than load_base: the shipped expert curves are not needed here)
    ds = load_ds(h, d)
    panels = build_panels()
    XL = feature_matrix(d, panels)
    X = np.column_stack([ds.har_raw, XL])
    Xan = np.column_stack([X, ds.analog_stat_features()])
    emb = np.timedelta64(EMB[h], "D")
    out = {k: np.full((d.n, 2, mm.NT), np.nan, np.float32) for k in ("VL_g", "VL_an", "canary_vol")}
    mhat = np.full(d.n, np.nan, np.float32)
    Xleak = np.column_stack([ds.har_raw, np.log(np.maximum(ds.rv_over_s, 1e-3))])
    for k in range(2008, 2027):
        cutoff = np.datetime64(f"{k}-01-01") - emb
        itr = np.where((ds.date < cutoff) & ds.known)[0]
        ite = np.where(ds.year == k)[0]
        if len(itr) < 1500 or not len(ite):
            continue
        m1 = mm.HarVol().fit(X[itr], ds.rv_over_s[itr], ds.y[itr])
        out["VL_g"][ite] = m1.predict(X[ite])[:, :2]
        mhat[ite] = m1.log_scale(X[ite])
        m2 = mm.HarVol().fit(Xan[itr], ds.rv_over_s[itr], ds.y[itr])
        out["VL_an"][ite] = m2.predict(Xan[ite])[:, :2]
        if 2011 <= k <= 2015:
            m3 = mm.HarVol().fit(Xleak[itr], ds.rv_over_s[itr], ds.y[itr])
            out["canary_vol"][ite] = m3.predict(Xleak[ite])[:, :2]
    np.savez_compressed(EXWORK / f"extra10_L{h}.npz", mhat=mhat, **out)
    print(f"extras done for h={h}", flush=True)


# ======================================================================================================
# Tests of the new code (truncation / causality of the long-lag features and outcome arrays)
# ======================================================================================================
def stage_tests():
    panels = build_panels()
    rng = np.random.default_rng(0)
    for a in ("SP500", "NVDA"):
        p = panels[a]
        T = p.n - 800
        f_full = long_lag_feats(p)
        lr2 = p.lr.copy(); lr2[T + 1:] = rng.normal(0, 0.02, len(lr2) - T - 1)
        sr = pd.Series(lr2)
        f2 = []
        for w, mpd in ((126, 63), (252, 126), (504, 252)):
            sd = sr.rolling(w, min_periods=mpd).std(ddof=1).to_numpy()
            f2.append(np.log((sd + 1e-9) / p.s))      # p.s itself is causal (shipped test); only the long lags are recomputed on altered future returns
        f2 = np.column_stack(f2)
        diff = np.nanmax(np.abs(f_full[:T + 1, :3] - f2[:T + 1]))
        print(f"{a}: long-lag features identical on bars <= {T} when later returns are replaced by noise: max diff {diff:.2e}")
        assert diff < 1e-5   # float32 storage
        for h in (63, 210):
            u, m, rv, end = outcomes(p, h)
            lc = np.log(p.close).copy()
            lc2 = lc.copy(); lc2[T + h + 1:] += rng.normal(0, 0.1, len(lc) - T - h - 1).cumsum()
            sc = p.s[:T + 1] * np.sqrt(h)
            u2 = (lc2[h:T + 1 + h] - lc2[:T + 1]) / sc
            # outcomes of rows t <= T only read bars <= T+h: unchanged when bars after T+h are altered
            assert np.allclose(np.clip(u2, -CLIP, CLIP), u[:T + 1], atol=1e-9, equal_nan=True)
            ok = np.isfinite(end[:T + 1]); assert (end[:T + 1][ok] <= p.dates.values.astype("datetime64[D]")[T + h]).all()
        print(f"{a}: outcomes of bar t read only bars <= t+h (bars after T+h altered, rows <= T unchanged)")
    # outcome sanity: m <= min(u-ish) and m <= 0, M consistent
    p = panels["SP500"]
    u, m, rv, end = outcomes(p, 63)
    k = np.isfinite(u)
    assert (m[k] <= 1e-12).all() and (m[k] <= u[k] + 1e-9).all()
    lc = np.log(p.close); t = 5000
    ref = (lc[t:t + 64].min() - lc[t]) / (p.s[t] * np.sqrt(63))
    assert abs(np.clip(ref, -CLIP, 0) - m[t]) < 1e-9
    print("lowest-close outcome verified against a direct computation; tests OK")


# ======================================================================================================
# Scoring
# ======================================================================================================
def pin(curve, y):
    e = y[:, None] - curve
    t = TAUS[None, :]
    return np.maximum(t * e, (t - 1) * e).mean(1)


def block_days(h):
    return int(round(1.5 * h))


def boot_mean(vals, dates, block, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    b = dates.astype("datetime64[D]").astype(int) // block
    ub = np.unique(b)
    idx = {u: np.where(b == u)[0] for u in ub}
    out = np.array([vals[np.concatenate([idx[u] for u in rng.choice(ub, len(ub))])].mean() for _ in range(n)])
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def cmp_curves(ds, new, ref, slot, years, h, n_boot=1000):
    """Relative pinball gain of curves `new` over `ref` ([n, 19] each) on the target slot, rows common to both."""
    y = ds.y[:, slot]
    base = np.isin(ds.year, list(years)) & ds.known & np.isfinite(new).all(1) & np.isfinite(ref).all(1)
    if base.sum() < 100:
        return None
    ln, lr = pin(new[base], y[base]), pin(ref[base], y[base])
    g, lo, hi = block_bootstrap_rel(ln, lr, ds.date[base], n=n_boot, block=block_days(h))
    out = {"n": int(base.sum()), "gain": float(g), "lo": float(lo), "hi": float(hi), "pin_new": float(ln.mean()), "pin_ref": float(lr.mean())}
    half = {}
    for hn, (a, b) in HALF.items():
        s2 = base & (ds.year >= a) & (ds.year <= b)
        if s2.sum() > 100:
            half[hn] = float(1 - pin(new[s2], y[s2]).mean() / pin(ref[s2], y[s2]).mean())
    out["halves"] = half
    pa = {}
    for ai, an in enumerate(md.ASSETS):
        s2 = base & (ds.asset_id == ai)
        if s2.sum() > 50:
            pa[an] = float(1 - pin(new[s2], y[s2]).mean() / pin(ref[s2], y[s2]).mean())
    out["per_asset"] = pa
    out["assets_better"] = int(sum(v > 0 for v in pa.values())); out["n_assets"] = len(pa)
    return out


def rule(c, minimum):
    return bool(c is not None and c["gain"] >= minimum and c["lo"] > 0 and len(c["halves"]) == 2 and all(v > 0 for v in c["halves"].values()) and c["assets_better"] >= 6)


def fmt(c):
    if c is None:
        return "n/a"
    return (f"{100*c['gain']:+.2f}% [{100*c['lo']:+.2f}, {100*c['hi']:+.2f}] halves " + "/".join(f"{100*v:+.2f}" for v in c["halves"].values())
            + f" assets {c['assets_better']}/{c['n_assets']} n={c['n']}")


def cover(ds, curve, slot, years, h, lo_i=0, hi_i=18, boot=True):
    y = ds.y[:, slot]
    base = np.isin(ds.year, list(years)) & ds.known & np.isfinite(curve).all(1)
    inside = ((y[base] >= curve[base][:, lo_i]) & (y[base] <= curve[base][:, hi_i])).astype(float)
    out = {"cov": float(inside.mean()), "n": int(base.sum())}
    if boot:
        out["lo"], out["hi"] = boot_mean(inside, ds.date[base], block_days(h))
    return out


def hit(ds, curve, slot, years, tau_i):
    y = ds.y[:, slot]
    base = np.isin(ds.year, list(years)) & ds.known & np.isfinite(curve).all(1)
    return float((y[base] < curve[base][:, tau_i]).mean())


def gate_walk_slot(ds, EQ, names, slot, years, h, l2=L2, first_oos=2008, half_life=3.0):
    """The shipped gate (softmax on regime features, l2, recency half-life) fit on ONE target slot, refit every January on earlier out-of-sample rows with the horizon's embargo."""
    idx = [ALL_EXPERTS.index(n) for n in names]
    E = EQ[:, idx, slot, :]
    out = np.full((ds.n, mm.NT), np.nan, np.float32)
    finite = np.isfinite(E).all((1, 2))
    emb = np.timedelta64(EMB[h], "D")
    W = {}
    for Y in years:
        j1 = np.datetime64(f"{Y}-01-01")
        tr = np.where(finite & ds.known & (ds.year >= first_oos) & (ds.date < j1 - emb))[0]
        te = np.where((ds.year == Y) & finite)[0]
        if len(tr) < 800 or not len(te):
            continue
        assert ds.qend[tr].max() < j1
        rw = 0.5 ** ((j1 - ds.date[tr]).astype(float) / 365.25 / half_life)
        gate = mm.fit_gate(gate_feats(ds, tr), E[tr][:, :, None, :], ds.y[tr][:, [slot]], row_w=rw, l2=l2, horizon_w=(1.0,))
        g = mm.gate_weights(gate, gate_feats(ds, te))
        out[te] = np.einsum("qe,qet->qt", g, E[te])
        W[Y] = dict(zip(names, g.mean(0).round(3).tolist()))
    return out, W


def load_all(h, d, ship_moe21=None):
    """Everything needed to score horizon h: dataset, curves of all 23 experts (slots 0/1), reference curves."""
    ds = load_ds(h, d)
    z = np.load(EXWORK / f"eq10_L{h}.npz", allow_pickle=True)
    ex = np.load(EXWORK / f"extra10_L{h}.npz")
    EQ = np.concatenate([z["EQ"], np.stack([ex["VL_g"], ex["VL_an"]], 1)], 1)          # [n, 23, 2, 19]
    knn = ce.own_asset_plain_curves(ds)[:, :2]
    own = ds.cmask & (ds.c_asset == ds.asset_id[:, None])
    nown = (own & np.isfinite(ds.rho[:, :, 1])).sum(1)
    knn[nown < 10] = np.nan                                                          # the app KNN needs at least 10 own-asset candidates
    return ds, EQ, knn, ex["mhat"]


def refs(ds, EQ, knn, mhat):
    """Reference curves per slot: slot 0 terminal, slot 1 lowest close."""
    B = EQ[:, ALL_EXPERTS.index("B_g")]
    nrm = np.tile(norm.ppf(TAUS)[None, :], (ds.n, 1)).astype(np.float32)
    rp = (np.exp(mhat)[:, None] * norm.ppf(TAUS / 2)[None, :]).astype(np.float32)       # reflection principle, zero drift, scale from VL_g's volatility forecast
    nrm_dd = np.tile(norm.ppf(TAUS / 2)[None, :], (ds.n, 1)).astype(np.float32)
    return {"KNN": [knn[:, 0], knn[:, 1]], "CONST": [B[:, 0], B[:, 1]], "NORM": [nrm, nrm_dd], "RP": [None, rp]}


def stage_dev(hs=HS):
    """Development scoring (gate years 2011-2015): bug catching, canaries, names VREF (no parameter is tuned)."""
    d = Data(MOE_WORK / "ds_pool.npz")        # (lighter than load_base: the shipped expert curves are not needed here)
    yrs = list(range(2011, 2016))
    res = {}
    for h in hs:
        ds, EQ, knn, mhat = load_all(h, d)
        R = refs(ds, EQ, knn, mhat)
        print(f"\n=== h={h} DEV 2011-2015 ===", flush=True)
        # canary: candidates from the future
        leak = np.load(EXWORK / f"canary10_L{h}.npz")["curves"]
        a2 = EQ[:, ALL_EXPERTS.index("A2")]
        for slot in (0, 1):
            m = np.isin(ds.year, yrs) & ds.known & np.isfinite(leak[:, slot]).all(1) & np.isfinite(a2[:, slot]).all(1)
            pl, ph = pin(leak[m][:, slot], ds.y[m][:, slot]).mean(), pin(a2[m][:, slot], ds.y[m][:, slot]).mean()
            print(f"CANARY candidates from the FUTURE, slot {slot}: leaky {pl:.4f} vs honest {ph:.4f} -> gain {100*(1-pl/ph):+.1f}% ({'FLAGGED' if 1-pl/ph >= 0.10 else 'NOT FLAGGED'})")
            res[f"canary_cand_h{h}_s{slot}"] = float(1 - pl / ph)
        ex = np.load(EXWORK / f"extra10_L{h}.npz")
        for slot in (0, 1):
            cv, vg = ex["canary_vol"][:, slot], EQ[:, ALL_EXPERTS.index("V_g"), slot]
            m = np.isin(ds.year, yrs) & ds.known & np.isfinite(cv).all(1) & np.isfinite(vg).all(1)
            g = 1 - pin(cv[m], ds.y[m][:, slot]).mean() / pin(vg[m], ds.y[m][:, slot]).mean()
            print(f"CANARY vol forecast with the realised future vol as a feature, slot {slot}: gain over V_g {100*g:+.1f}% ({'FLAGGED' if g >= 0.10 else 'NOT FLAGGED'})")
            res[f"canary_vol_h{h}_s{slot}"] = float(g)
        # standalone table
        m0 = np.isin(ds.year, yrs) & ds.known
        tab = {}
        for slot in (0, 1):
            for i, n in enumerate(ALL_EXPERTS):
                c = EQ[:, i, slot]
                mm_ = m0 & np.isfinite(c).all(1) & np.isfinite(knn[:, slot]).all(1)
                if mm_.sum() > 200:
                    tab[(slot, n)] = float(pin(c[mm_], ds.y[mm_][:, slot]).mean())
            for n, cc in R.items():
                if cc[slot] is not None:
                    mm_ = m0 & np.isfinite(cc[slot]).all(1) & np.isfinite(knn[:, slot]).all(1)
                    tab[(slot, n)] = float(pin(cc[slot][mm_], ds.y[mm_][:, slot]).mean())
        for slot in (0, 1):
            keys = [k for k in tab if k[0] == slot]
            print(f"  slot {slot} standalone pinball (rows with KNN): " + "  ".join(f"{n} {tab[(s, n)]:.4f}" for s, n in sorted(keys, key=lambda k: tab[k])[:14]))
        vref_c = {n: tab.get((0, n), 9) for n in ("V_g", "VL_g", "B_g", "B_asset")}
        vref = min(vref_c, key=vref_c.get)
        print(f"  VREF (lowest dev pinball of V_g, VL_g, B_g, B_asset, terminal slot): {vref}  {vref_c}")
        res[f"vref_h{h}"] = vref
        # mixtures on dev years
        moe0, _ = gate_walk_slot(ds, EQ, ALL_EXPERTS, 0, yrs, h)
        noan0, _ = gate_walk_slot(ds, EQ, NOAN, 0, yrs, h)
        moe1, _ = gate_walk_slot(ds, EQ, ALL_EXPERTS, 1, yrs, h)
        for lab, c in (("MoE vs KNN", cmp_curves(ds, moe0, R["KNN"][0], 0, yrs, h, 300)), ("MoE vs CONST", cmp_curves(ds, moe0, R["CONST"][0], 0, yrs, h, 300)),
                       ("MoE vs NOAN", cmp_curves(ds, moe0, noan0, 0, yrs, h, 300)), ("MoE_dd vs KNN", cmp_curves(ds, moe1, R["KNN"][1], 1, yrs, h, 300)),
                       ("MoE_dd vs CONST", cmp_curves(ds, moe1, R["CONST"][1], 1, yrs, h, 300)), ("MoE_dd vs RP", cmp_curves(ds, moe1, R["RP"][1], 1, yrs, h, 300))):
            print(f"  DEV {lab:16s}: {fmt(c)}")
        res[f"dev_h{h}"] = {"table": {f"{s}:{n}": v for (s, n), v in tab.items()}}
    jdump(res, EXWORK / ("idea10_dev.json" if tuple(hs) == HS else "idea10_dev_partial.json"))
    print("\nsaved idea10_dev.json")


def effective_windows(ds, panels, h, years):
    rows = np.isin(ds.year, years) & ds.known
    out = {}
    for ai, a in enumerate(md.ASSETS):
        s = rows & (ds.asset_id == ai)
        if not s.sum():
            continue
        dts = panels[a].dates.values.astype("datetime64[D]")
        wd = float(np.median((dts[h:] - dts[:-h]).astype(int)))
        span = float((ds.date[s].max() - ds.date[s].min()).astype(int)) + wd
        out[a] = round(span / wd, 1)
    # mean pairwise correlation of the assets' terminal outcomes on common dates
    df = pd.DataFrame({"date": ds.date[rows], "a": ds.asset_id[rows], "u": ds.y[rows][:, 0]})
    piv = df.pivot_table(index="date", columns="a", values="u")
    cm = piv.corr(min_periods=100).to_numpy()
    k = int(np.isfinite(np.diag(cm)).sum())
    off = cm[~np.eye(cm.shape[0], dtype=bool)]
    rho = float(np.nanmean(off))
    tot = sum(out.values())
    neff = tot / (1 + (k - 1) * max(rho, 0.0))
    return {"windows_per_asset": out, "total_windows": round(tot, 1), "mean_pairwise_corr": round(rho, 3), "pooled_effective_windows": round(neff, 1)}


def stage_confirm(force=False, dry=False, hs=HS):
    path = EXWORK / ("idea10_dryrun.json" if dry else "idea10_confirmation.json")
    if path.exists() and not force and not dry:
        raise SystemExit("the confirmation run was already done (frozen design, touched once): refusing to overwrite " + str(path))
    dev = json.loads((EXWORK / ("idea10_dev_partial.json" if dry else "idea10_dev.json")).read_text())
    d = Data(MOE_WORK / "ds_pool.npz")        # (lighter than load_base: the shipped expert curves are not needed here)
    panels = build_panels()
    moe21 = np.load(EXWORK / "curves.npz")["moe"][:, 3, :] / np.sqrt(21.0)             # shipped MoE h = 21 in u units (reuse test)
    yrs = list(range(2011, 2016)) if dry else list(range(2016, 2027))      # --dry: smoke test of the scoring code on the DEVELOPMENT years only
    all_res = {}
    for h in hs:
        ds, EQ, knn, mhat = load_all(h, d)
        R = refs(ds, EQ, knn, mhat)
        vref = dev[f"vref_h{h}"]
        res = {"h": h, "vref": vref, "block_days": block_days(h), "embargo_days": EMB[h]}
        res["windows"] = effective_windows(ds, panels, h, yrs)
        print(f"\n=================== h={h}  CONFIRMATION 2016-2026 (VREF {vref}) ===================", flush=True)
        print("  independent windows:", res["windows"], flush=True)
        moe0, W0 = gate_walk_slot(ds, EQ, ALL_EXPERTS, 0, yrs, h)
        noan0, _ = gate_walk_slot(ds, EQ, NOAN, 0, yrs, h)
        moe1, W1 = gate_walk_slot(ds, EQ, ALL_EXPERTS, 1, yrs, h)
        noan1, _ = gate_walk_slot(ds, EQ, NOAN, 1, yrs, h)
        vr = EQ[:, ALL_EXPERTS.index(vref)]
        # ---- terminal band
        T = {}
        T["MoE_vs_KNN"] = cmp_curves(ds, moe0, R["KNN"][0], 0, yrs, h)
        T["MoE_vs_CONST"] = cmp_curves(ds, moe0, R["CONST"][0], 0, yrs, h)
        T["MoE_vs_NORM"] = cmp_curves(ds, moe0, R["NORM"][0], 0, yrs, h)
        T["MoE_vs_NOAN"] = cmp_curves(ds, moe0, noan0, 0, yrs, h)
        T["MoE_vs_VREF"] = cmp_curves(ds, moe0, vr[:, 0], 0, yrs, h)
        T["Van_vs_Vg"] = cmp_curves(ds, EQ[:, ALL_EXPERTS.index("V_an"), 0], EQ[:, ALL_EXPERTS.index("V_g"), 0], 0, yrs, h)
        T["VLan_vs_VLg"] = cmp_curves(ds, EQ[:, ALL_EXPERTS.index("VL_an"), 0], EQ[:, ALL_EXPERTS.index("VL_g"), 0], 0, yrs, h)
        T["Tg_vs_VREF"] = cmp_curves(ds, EQ[:, ALL_EXPERTS.index("T_g"), 0], vr[:, 0], 0, yrs, h)
        T["VREF_vs_KNN"] = cmp_curves(ds, vr[:, 0], R["KNN"][0], 0, yrs, h)
        T["KNN_vs_CONST"] = cmp_curves(ds, R["KNN"][0], R["CONST"][0], 0, yrs, h)
        T["MoE_vs_SHIP21"] = cmp_curves(ds, moe0, moe21, 0, yrs, h)
        for k, v in T.items():
            print(f"  terminal {k:14s} {fmt(v)}")
        base = np.isin(ds.year, yrs) & ds.known & np.isfinite(moe0).all(1)
        cov = {nm: {"90": cover(ds, c, 0, yrs, h), "50": cover(ds, c, 0, yrs, h, 4, 14), "n": int(base.sum())} for nm, c in
               (("MoE", moe0), ("KNN", R["KNN"][0]), ("CONST", R["CONST"][0]), ("NORM", R["NORM"][0]), ("NOAN", noan0), ("VREF", vr[:, 0]))}
        for nm, c in cov.items():
            print(f"  coverage {nm:6s} 90%-band {100*c['90']['cov']:.1f}% [{100*c['90']['lo']:.1f},{100*c['90']['hi']:.1f}]  50%-band {100*c['50']['cov']:.1f}% [{100*c['50']['lo']:.1f},{100*c['50']['hi']:.1f}]  (n={c['90']['n']})")
        tails = {"lo": hit(ds, moe0, 0, yrs, 0), "hi": 1 - hit(ds, moe0, 0, yrs, 18)}
        res.update(terminal=T, coverage=cov, tails_MoE=tails)
        cal_ok = bool(0.85 <= cov["MoE"]["90"]["cov"] <= 0.95 and 0.42 <= cov["MoE"]["50"]["cov"] <= 0.58)
        a_pass = bool(rule(T["MoE_vs_KNN"], 0.02) and rule(T["MoE_vs_CONST"], 0.01) and cal_ok)
        b_pass = bool(rule(T["MoE_vs_NOAN"], 0.01))
        res["calibration_ok"], res["a_pass"], res["b_pass"] = cal_ok, a_pass, b_pass
        print(f"  (a) BAND: MoE vs KNN rule {rule(T['MoE_vs_KNN'],0.02)}, vs CONST rule {rule(T['MoE_vs_CONST'],0.01)}, calibration {cal_ok}  ->  {'PASS' if a_pass else 'not passed'}")
        print(f"  (b) ANALOGS ADD (MoE vs NOAN >= +1%): {'PASS' if b_pass else 'not passed'}")
        # ---- drawdown (lowest close)
        D = {}
        D["MoEdd_vs_KNN"] = cmp_curves(ds, moe1, R["KNN"][1], 1, yrs, h)
        D["MoEdd_vs_CONST"] = cmp_curves(ds, moe1, R["CONST"][1], 1, yrs, h)
        D["MoEdd_vs_RP"] = cmp_curves(ds, moe1, R["RP"][1], 1, yrs, h)
        D["MoEdd_vs_NORMdd"] = cmp_curves(ds, moe1, R["NORM"][1], 1, yrs, h)
        D["MoEdd_vs_NOAN"] = cmp_curves(ds, moe1, noan1, 1, yrs, h)
        D["MoEdd_vs_VREFshape"] = cmp_curves(ds, moe1, vr[:, 1], 1, yrs, h)
        D["RP_vs_CONST"] = cmp_curves(ds, R["RP"][1], R["CONST"][1], 1, yrs, h)
        for k, v in D.items():
            print(f"  drawdown {k:18s} {fmt(v)}")
        hits = {nm: {tau: hit(ds, c, 1, yrs, i) for tau, i in (("0.05", 0), ("0.10", 1), ("0.25", 4))} for nm, c in
                (("MoE", moe1), ("KNN", R["KNN"][1]), ("CONST", R["CONST"][1]), ("RP", R["RP"][1]), ("NOAN", noan1))}
        for nm, hh in hits.items():
            print(f"  hit rate of the lowest-close curve  {nm:6s} " + "  ".join(f"tau {t}: {100*v:.1f}%" for t, v in hh.items()))
        dcov = {nm: cover(ds, c, 1, yrs, h) for nm, c in (("MoE", moe1), ("KNN", R["KNN"][1]), ("CONST", R["CONST"][1]))}
        res.update(drawdown=D, hits=hits, dd_cov90=dcov)
        hit_ok = bool(0.03 <= hits["MoE"]["0.05"] <= 0.08 and 0.06 <= hits["MoE"]["0.10"] <= 0.14)
        c_pass = bool(rule(D["MoEdd_vs_KNN"], 0.02) and rule(D["MoEdd_vs_CONST"], 0.01) and hit_ok)
        res["dd_hit_ok"], res["c_pass"] = hit_ok, c_pass
        print(f"  (c) DRAWDOWN: vs KNN rule {rule(D['MoEdd_vs_KNN'],0.02)}, vs CONST rule {rule(D['MoEdd_vs_CONST'],0.01)}, hit rates ok {hit_ok} -> {'PASS' if c_pass else 'not passed'}")
        # ---- standalone table (terminal and lowest close)
        tab = {}
        for slot in (0, 1):
            sel = np.isin(ds.year, yrs) & ds.known & np.isfinite(knn[:, slot]).all(1) & np.isfinite(EQ[:, ALL_EXPERTS.index("V_g"), slot]).all(1)
            for i, n in enumerate(ALL_EXPERTS):
                c = EQ[:, i, slot]
                m_ = sel & np.isfinite(c).all(1)
                tab[f"{slot}:{n}"] = float(pin(c[m_], ds.y[m_][:, slot]).mean())
            for nm, c in (("MoE", moe0 if slot == 0 else moe1), ("NOAN", noan0 if slot == 0 else noan1)):
                m_ = sel & np.isfinite(c).all(1)
                tab[f"{slot}:{nm}"] = float(pin(c[m_], ds.y[m_][:, slot]).mean())
            for nm, cc in R.items():
                if cc[slot] is not None:
                    m_ = sel & np.isfinite(cc[slot]).all(1)
                    tab[f"{slot}:{nm}"] = float(pin(cc[slot][m_], ds.y[m_][:, slot]).mean())
        res["standalone"] = tab
        for slot in (0, 1):
            keys = sorted([k for k in tab if k.startswith(f"{slot}:")], key=lambda k: tab[k])
            print(f"  slot {slot} standalone pinball: " + "  ".join(f"{k[2:]} {tab[k]:.4f}" for k in keys[:12]) + "  ...  KNN " + f"{tab[f'{slot}:KNN']:.4f}")
        res["gate_weights_terminal_last_year"] = W0[max(W0)] if W0 else {}
        all_res[str(h)] = res
        jdump(all_res, path)
    a_h = [h for h in (63, 126, 210) if str(h) in all_res and all_res[str(h)]["a_pass"]]
    b_h = [h for h in (63, 126, 210) if str(h) in all_res and all_res[str(h)]["b_pass"]]
    c_h = [h for h in (63, 126, 210) if str(h) in all_res and all_res[str(h)]["c_pass"]]
    print(f"\nSUMMARY: (a) passes at {a_h}; (b) passes at {b_h}; (c) passes at {c_h}; idea passes if (a) at >= 2 horizons: {len(a_h) >= 2}")
    all_res["summary"] = {"a_pass_horizons": a_h, "b_pass_horizons": b_h, "c_pass_horizons": c_h, "idea_pass": bool(len(a_h) >= 2)}
    jdump(all_res, path)
    print("saved", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--h", type=int, default=63)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--hs", default="63,126,210,21")
    a = ap.parse_args()
    if a.stage == "build": stage_build(a.h)
    elif a.stage == "chain": stage_chain(a.h)
    elif a.stage == "extras": stage_extras(a.h)
    elif a.stage == "tests": stage_tests()
    elif a.stage == "dev": stage_dev(tuple(int(x) for x in a.hs.split(",")))
    elif a.stage == "confirm": stage_confirm(a.force, a.dry, tuple(int(x) for x in a.hs.split(",")))
    else: raise SystemExit("unknown stage")
