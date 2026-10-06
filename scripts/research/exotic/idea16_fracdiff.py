# Research script (2026-10-03 exotic round 3, lane B, idea 16): fractional-differentiation inputs. Pre-registration: RESULTS.md ("Idea 16").
# Pure Python, GPU allowed, no shipped file is modified.
#   python idea16_fracdiff.py tests      (FD causality unit tests on synthetic data + on the real series)
#   python idea16_fracdiff.py dmin       (minimum-d table, frozen to idea16_dmin.json)
#   python idea16_fracdiff.py build      (FD descriptors, candidates, leaky canary, dataset columns)
#   python idea16_fracdiff.py chain      (ATNV annual walk-forward of the ffd family, ~1 h on the GPU)
#   python idea16_fracdiff.py null       (rolled nulls)
#   python idea16_fracdiff.py dev | confirm   (confirm refuses to run twice)
import sys, argparse, contextlib
from dataclasses import replace
from r3b_lib import *
import fracdiff_lib as fd
import core.moe_dataset as mdset
from core.moe_pool import retrieve_pooled

TAG = "ffd"
DMIN = EXWORK / "idea16_dmin.json"
COLS = EXWORK / "idea16_cols.npz"
NULLJ = EXWORK / "idea16_null.json"
CONF_JSON = EXWORK / "idea16_confirmation.json"
FAM16 = ["A1", "A2", "A3", "T_g", "T_lo", "T_mid", "T_hi", "V_g", "V_lo", "V_mid", "V_hi", "V_an", "N_g", "N_lo", "N_mid", "N_hi"]
IND_NAMES = md.IND_NAMES
DEV_END = np.datetime64("2016-01-01")
HAR_FFD = [c for c in mdset.HAR_COLS if c not in ("mom5", "mom21")] + ["fd_close", "fd_act"]
QRY_FFD = [("fd_close" if c == "mom21" else c) for c in mdset.QRY_COLS]


@contextlib.contextmanager
def ffd_patch():
    """Research-process-only change of the network input lists (restored on exit; no file is modified)."""
    h, q = list(mdset.HAR_COLS), list(mdset.QRY_COLS)
    mdset.HAR_COLS[:] = HAR_FFD
    mdset.QRY_COLS[:] = QRY_FFD
    try:
        yield
    finally:
        mdset.HAR_COLS[:] = h
        mdset.QRY_COLS[:] = q


def fam_names16():
    return [f"{n}@{TAG}" for n in FAM16]


# ======================================================================================================
# Series and minimum d
# ======================================================================================================
def act_series(a, oh):
    v = oh["volume"].to_numpy(float)
    if a in md.NO_VOLUME or not np.isfinite(v).any() or (v <= 0).mean() > 0.2:
        return np.log((oh["high"].to_numpy(float) - oh["low"].to_numpy(float)) / oh["close"].to_numpy(float) + 1e-4)
    return np.log(np.maximum(v, 1.0))


def zt(x):
    return md._zscore_trailing(np.asarray(x, dtype=np.float64), 504, 126)


def last_dev(x, dates, n=2500):
    ok = (dates < DEV_END)
    y = np.asarray(x)[ok]
    y = y[np.isfinite(y)]
    return y[-n:]


def stage_tests():
    fd.run_unit_tests()
    d = Data(MOE_WORK / "ds_pool.npz")
    panels = build_panels()
    rng = np.random.default_rng(3)
    for a in ("SP500", "NVDA", "BTC"):
        p = panels[a]
        lc = np.log(p.close)
        full = fd.ffd(lc, 0.4)
        for _ in range(3):
            t0 = int(rng.integers(600, p.n - 5))
            y = lc.copy(); y[t0 + 1:] = rng.normal(size=p.n - t0 - 1) * 5
            part = fd.ffd(y, 0.4)
            assert np.allclose(full[: t0 + 1], part[: t0 + 1], equal_nan=True), (a, t0)
    print("FD truncation test on the real log-close series of SP500, NVDA, BTC (3 random cut bars each): identical values at and before the cut -> True")


def stage_dmin():
    if DMIN.exists():
        raise SystemExit(f"{DMIN} exists: the minimum-d table is frozen.")
    panels = build_panels()
    tab = {a: {} for a in NAMES}
    for a in NAMES:
        p = panels[a]
        oh = md.load_ohlcv(a, SNAP, drop_last=True)
        dates = p.dates.values.astype("datetime64[D]")
        n_dev = int((dates < DEV_END).sum())
        series = {"LC": np.log(p.close), "ACT": act_series(a, oh)}
        for j, nm in enumerate(IND_NAMES):
            series[f"ind_{nm}"] = p.ind[:, j].astype(np.float64)
        qn = {n: i for i, n in enumerate(p.qnames)}
        for nm in ("mom5", "mom21", "dd233"):
            series[nm] = p.qfeat[:, qn[nm]].astype(np.float64)
        for nm, x in series.items():
            if n_dev < 1500:
                tab[a][nm] = None                                    # BTC / ETH: median of the others, filled below
                continue
            x_dev = x[:n_dev]
            if nm in ("LC", "ACT"):
                dmin, st, _ = fd.min_d(x_dev)
            else:
                st0 = fd.adf_stat(x_dev[np.isfinite(x_dev)][-2500:])
                if np.isfinite(st0) and st0 < fd.ADF_CRIT_5:
                    dmin, st = 0.0, st0
                else:
                    dmin, st, _ = fd.min_d(x_dev)
            # ADF statistic of the FD series on the last 2500 finite bars of the dev window at the chosen d
            f = fd.ffd(x_dev, dmin) if dmin > 0 else x_dev
            tab[a][nm] = {"d": dmin, "adf": float(fd.adf_stat(f[np.isfinite(f)][-2500:])), "n_dev": n_dev}
    for nm in ("LC", "ACT") + tuple(f"ind_{n}" for n in IND_NAMES) + ("mom5", "mom21", "dd233"):
        ds_ = [tab[a][nm]["d"] for a in NAMES if tab[a][nm] is not None]
        med = float(np.median(ds_))
        for a in NAMES:
            if tab[a][nm] is None:
                tab[a][nm] = {"d": med, "adf": None, "n_dev": 0, "borrowed_median": True}
    jdump(tab, DMIN)
    print("minimum d per (asset, series) [d; ADF stat of the FD series on the dev window; 5% critical -2.862]:")
    for nm in tab[NAMES[0]]:
        print(f"  {nm:14s} " + "  ".join(f"{a}:{tab[a][nm]['d']:.2f}" for a in NAMES))
    print("saved", DMIN)


def load_dmin():
    return json.loads(DMIN.read_text())


# ======================================================================================================
# FD arrays, views, build
# ======================================================================================================
def fd_arrays(panels, dtab):
    out = {}
    for a in NAMES:
        p = panels[a]
        oh = md.load_ohlcv(a, SNAP, drop_last=True)
        lc = np.log(p.close)
        fdc = fd.ffd(lc, dtab[a]["LC"]["d"]) if dtab[a]["LC"]["d"] > 0 else lc
        fda = fd.ffd(act_series(a, oh), dtab[a]["ACT"]["d"]) if dtab[a]["ACT"]["d"] > 0 else act_series(a, oh)
        ind = p.ind.astype(np.float64).copy()
        for j, nm in enumerate(IND_NAMES):
            dj = dtab[a][f"ind_{nm}"]["d"]
            if dj > 0:
                ind[:, j] = zt(fd.ffd(ind[:, j], dj))
        out[a] = dict(fdc=fdc, fdc_z=zt(fdc), fda_z=zt(fda), ind=ind)
    return out


def descriptors(p, fa):
    W1 = md.windows(fa["fdc"])
    v1 = p.valid_v1 & np.isfinite(W1).all(1)
    D1 = np.zeros(W1.shape, np.float32)
    D1[v1] = md._norm_rows(W1[v1])
    cols = [md.windows(fa["ind"][:, j]) for j in range(8)] + [md.windows(fa["fdc_z"]), md.windows(fa["fda_z"])]
    W2 = np.hstack(cols)
    v2 = p.valid_v2 & np.isfinite(W2).all(1)
    D2 = np.zeros(W2.shape, np.float32)
    D2[v2] = md._norm_rows(md._rank_rows(W2[v2]))
    return (D1, v1), (D2, v2)


def to_rows(lib, per_asset, dim):
    G = len(lib.date)
    A = np.zeros((G, dim), np.float32)
    V = np.zeros(G, bool)
    for a in NAMES:
        lo, hi = lib.seg[a]
        X, ok = per_asset[a]
        A[lo:hi] = X
        V[lo:hi] = ok
    return A, V


def ffd_library(lib_r, panels, fa, roll=None):
    """Library copy with FV1 / FV2 descriptors in the v1 / v2 slots (roll: {asset: row permutation} circularly shifts each asset's descriptor rows, null)."""
    per1, per2 = {}, {}
    for a in NAMES:
        (D1, v1), (D2, v2) = descriptors(panels[a], fa[a])
        if roll is not None:
            r = roll[a]
            D1, v1, D2, v2 = D1[r], v1[r], D2[r], v2[r]
        per1[a], per2[a] = (D1, v1), (D2, v2)
    D1, V1 = to_rows(lib_r, per1, 28)
    D2, V2 = to_rows(lib_r, per2, 280)
    desc = dict(lib_r.desc)
    desc["v1"] = (D1, D1); desc["v2"] = (D2, D2)
    valid = np.column_stack([V1, V2, lib_r.valid[:, 2]])
    return replace(lib_r, desc=desc, valid=valid)


def fd_columns(d, panels, fa, ridx=None, fut=False):
    """[n, 2] (fd_close, fd_act) trailing-z inputs of every research row (fut: from bar t+21; ridx: rolled null)."""
    out = np.full((d.n, 2), np.nan, np.float32)
    for ai, a in enumerate(NAMES):
        sel = np.where(d.asset_id == ai)[0]
        t = d.t_idx[sel].astype(int) + (21 if fut else 0)
        ok = t < panels[a].n
        out[sel[ok], 0] = fa[a]["fdc_z"][t[ok]]
        out[sel[ok], 1] = fa[a]["fda_z"][t[ok]]
    if ridx is not None:
        out = out[ridx]
    return out


def extend_dataset(ds, cols):
    arrays = {k: getattr(ds, k) for k in ARRAY_KEYS if hasattr(ds, k)}
    arrays["qfeat"] = np.concatenate([ds.qfeat, cols.astype(np.float32)], 1)
    return Dataset(arrays, list(ds.qnames) + ["fd_close", "fd_act"], list(ds.pair_names))


def stage_build():
    t0 = time.time()
    d, ship = load_base()
    panels = build_panels()
    print("panel check:", {k: tuple(round(x, 6) for x in v) for k, v in check_panels(d, panels).items()}, flush=True)
    dtab = load_dmin()
    fa = fd_arrays(panels, dtab)
    lib_r = mp.build_library(panels)
    lib = ffd_library(lib_r, panels, fa)
    print(f"FD library built ({time.time()-t0:.0f}s); valid share per view {lib.valid[lib_r.row_asset >= 0].mean(0).round(3)} (shipped {lib_r.valid[lib_r.row_asset >= 0].mean(0).round(3)})", flush=True)
    q_rows = query_rows(lib_r, d)
    nv = lib.valid[q_rows]
    print("queries valid in FV1 / FV2 / v3:", nv.mean(0).round(4), flush=True)
    c_row, rho, rank, pair = retrieve_general(lib, real_views(lib), q_rows, verbose=True)
    worst = assert_causal(d, lib, c_row)
    ok = c_row >= 0
    print(f"  candidates per query {ok.sum(1).mean():.1f}; min age {worst} days; mean rho per view {np.nanmean(rho, (0, 1)).round(3)}", flush=True)
    ds = build_dataset(d, lib, c_row, rho, pair, POOL_PAIR_FEATURES)
    save_candidates(TAG, ds)
    np.savez_compressed(COLS, cols=fd_columns(d, panels, fa), fut=fd_columns(d, panels, fa, fut=True))
    dev_rows = np.where(d.year <= 2015)[0]
    c2, rho2, _, _ = retrieve_general(lib, real_views(lib), q_rows[dev_rows], known_days=-30, require_finished=False)
    ok2 = c2 >= 0
    cj = np.where(ok2, c2, 0)
    Zp = lib.zpath[cj].copy(); Zp[~ok2] = np.nan
    leaky = mm.quantiles_from_weights(Zp[:, :, [h - 1 for h in md.H_GRID]].astype(np.float32), mm.analog_weights(rho2, None, ok2, 1, k=20))
    full = np.full((d.n, 4, mm.NT), np.nan, dtype=np.float32); full[dev_rows] = leaky
    np.savez_compressed(EXWORK / f"canary_{TAG}_A2.npz", curves=full)
    print(f"build done ({time.time()-t0:.0f}s)", flush=True)


# ======================================================================================================
# Chain (A, T, N, V on the ffd candidates and ffd network inputs)
# ======================================================================================================
def load_ffd_dataset(d, cols=None):
    ds = load_dataset(TAG, d)
    z = np.load(COLS)
    return extend_dataset(ds, z["cols"] if cols is None else cols)


def stage_chain():
    d, ship = load_base()
    out_f = EXWORK / f"eq_{TAG}16.npz"
    if out_f.exists():
        print("chain already done")
        return
    ds_base = load_dataset(TAG, d)                      # un-extended (38 state columns); built OUTSIDE the patch
    EQ = None
    t0 = time.time()
    with ffd_patch():
        ds = extend_dataset(ds_base, np.load(COLS)["cols"])
        assert ds.har_raw.shape[1] == 24 and ds.qry_raw.shape[1] == 5 and "fd_close" in ds.qnames
        for lo, hi in ((2008, 2015), (2016, 2020), (2021, 2023), (2024, 2026)):          # checkpointed chunks (each year is fit on earlier rows only, so chunks are independent)
            part = EXWORK / f"eq_{TAG}16_part{lo}.npy"
            if part.exists():
                E1 = np.load(part)
            else:
                E1, tw = mt.run_chain(ds, range(lo, hi + 1), "ATNV", 2, progress=lambda m: print("   ", m, flush=True))
                np.save(part, E1)
            EQ = E1 if EQ is None else np.where(np.isfinite(E1), E1, EQ)
    out = {f"{n}@{TAG}": EQ[:, SHIP_EXPERTS.index(n)] for n in FAM16}
    np.savez_compressed(out_f, names=np.array(list(out)), EQ=np.stack(list(out.values()), 1))
    print(f"chain done in {time.time()-t0:.0f}s")


def load_ffd_family():
    z = np.load(EXWORK / f"eq_{TAG}16.npz", allow_pickle=True)
    return {str(n): z["EQ"][:, j] for j, n in enumerate(z["names"])}


# ======================================================================================================
# N_g only (null replicates and the future canary): the shipped N_g fit on the ffd inputs of a given dataset
# ======================================================================================================
def n_g_curves(ds, years, seeds=2):
    out = np.full((ds.n, 4, mm.NT), np.nan, np.float32)
    for Y in years:
        cutoff = np.datetime64(f"{Y}-01-01") - mt.EMBARGO
        itr = np.where((ds.date < cutoff) & ds.known)[0]
        ite = np.where(ds.year == Y)[0]
        if len(itr) < 1500 or len(ite) == 0:
            continue
        sh = mm.Standardizer().fit(ds.har_raw[itr])
        H = sh(ds.har_raw)
        base = mm.empirical_curve(ds.y[itr])
        val = ds.date[itr] >= cutoff - np.timedelta64(365, "D")
        nets = [mm.fit_scalenet_es(H[itr], ds.y[itr], base, val, max_epochs=mt.NN_EPOCHS, seed=s)[0] for s in range(seeds)]
        out[ite] = np.mean([mm.predict_quantile(n, H[ite]) for n in nets], 0)
    return out


def stage_null(R_nn=10, R_an=6):
    d, ship = load_base()
    if NULLJ.exists():
        print("null already done")
        return
    dtab = load_dmin()
    panels = build_panels()
    fa = fd_arrays(panels, dtab)
    lib_r = mp.build_library(panels)
    q_rows = query_rows(lib_r, d)
    part_f = EXWORK / "idea16_null_partial.json"
    res = json.loads(part_f.read_text()) if part_f.exists() else {"nn": [], "an": [], "C": [], "an_pin": []}
    ref_ng = ship["N_g"]
    s = np.isin(d.year, CONF_YEARS) & d.known
    t0 = time.time()
    # (i) rolled FD columns: N_g (one seeded roll per replicate, checkpointed after each replicate)
    ds_base = load_dataset(TAG, d)                      # un-extended (38 state columns): the FD columns are appended below
    with ffd_patch():
        for r in range(len(res["nn"]), R_nn):
            ridx = roll_index(d, np.random.default_rng(1600 + r))
            cols = np.load(COLS)["cols"][ridx]
            ds = extend_dataset(ds_base, cols)
            curve = n_g_curves(ds, CONF_YEARS)
            m = s & np.isfinite(curve).all((1, 2)) & np.isfinite(ref_ng).all((1, 2))
            g = float(1 - pinball_np(curve[m], d.y[m])[:, 3].mean() / pinball_np(ref_ng[m], d.y[m])[:, 3].mean())
            res["nn"].append(g)
            jdump(res, part_f)
            print(f"  NN null {r+1}/{R_nn}: N_g(rolled FD columns) vs shipped N_g {100*g:+.2f}%  ({time.time()-t0:.0f}s)", flush=True)
    # (ii) rolled descriptors: A2
    for r in range(len(res["an"]), R_an):
        rng = np.random.default_rng(1700 + r)
        roll = {}
        for a in NAMES:
            n = panels[a].n
            lag = int(rng.integers(400, n - 400))
            roll[a] = np.roll(np.arange(n), lag)
        lib = ffd_library(lib_r, panels, fa, roll=roll)
        c_row, rho, rank, pair = retrieve_general(lib, real_views(lib), q_rows)
        ok = c_row >= 0
        cj = np.where(ok, c_row, 0)
        Zp = lib.zpath[cj].copy(); Zp[~ok] = np.nan
        a2 = mm.quantiles_from_weights(Zp[:, :, [h - 1 for h in md.H_GRID]].astype(np.float32), mm.analog_weights(rho, None, ok, 1, k=20))
        m = s & np.isfinite(a2).all((1, 2)) & np.isfinite(ship["A2"]).all((1, 2))
        g = float(1 - pinball_np(a2[m], d.y[m])[:, 3].mean() / pinball_np(ship["A2"][m], d.y[m])[:, 3].mean())
        res["an"].append(g)
        sig = np.full(d.n, np.nan)
        okr = np.isfinite(a2).all((1, 2))
        sig[okr] = prob_up(a2[okr][:, 3, :])
        sig = np.where(np.isfinite(sig), np.log(np.clip(sig, 0.02, 0.98) / (1 - np.clip(sig, 0.02, 0.98))), np.nan)
        res["C"].append(dir_increment(d, sig, boot=False)["dAUC"])
        jdump(res, part_f)
        print(f"  AN null {r+1}/{R_an}: A2(rolled descriptors) vs shipped A2 {100*g:+.2f}%, C dAUC {res['C'][-1]:+.4f}  ({time.time()-t0:.0f}s)", flush=True)
    res["p95"] = {k: float(np.percentile(v, 95)) for k, v in res.items() if k in ("nn", "an", "C") and len(v)}
    jdump(res, NULLJ)
    print("null p95:", res["p95"], "saved", NULLJ)


# ======================================================================================================
# Scoring
# ======================================================================================================
def p_up_logit(curve):
    sig = np.full(len(curve), np.nan)
    ok = np.isfinite(curve).all((1, 2))
    sig[ok] = prob_up(curve[ok][:, 3, :])
    return np.where(np.isfinite(sig), np.log(np.clip(sig, 0.02, 0.98) / (1 - np.clip(sig, 0.02, 0.98))), np.nan)


def pin_gain(d, new, ref, years):
    return compare_range(d, new, ref, years)


def stage_dev():
    d, ship = load_base()
    dtab = load_dmin()
    print("minimum d table (LC, ACT):", {a: (dtab[a]["LC"]["d"], dtab[a]["ACT"]["d"]) for a in NAMES})
    canary_report(d, ship, EXWORK / f"canary_{TAG}_A2.npz", "FD descriptor retrieval")
    curves = dict(ship)
    curves.update(load_ffd_family())
    yrs = DEV_GATE_YEARS = list(range(2011, 2016))
    names = list(SHIP_EXPERTS)
    ref, _ = gate_walk(d, curves, names, yrs)
    new, w = gate_walk(d, curves, names + fam_names16(), yrs)
    c = compare_range(d, new, ref, yrs)
    print(f"DEV  MoE + ffd(16) vs shipped MoE (gate years 2011-2015): {fmt_gain(c)}  gate weight on ffd {np.mean([sum(v for k, v in x.items() if k.endswith('@ffd')) for x in w.values()]):.3f}")
    for nm_new, nm_ref in (("A1@ffd", "A1"), ("A2@ffd", "A2"), ("A3@ffd", "A3"), ("T_g@ffd", "T_g"), ("N_g@ffd", "N_g"), ("V_g@ffd", "V_g"), ("V_an@ffd", "V_an")):
        cc = compare_range(d, curves[nm_new], curves[nm_ref], yrs)
        print(f"   {nm_new:9s} vs {nm_ref:5s}: {fmt_gain(cc)}")
    sel = np.isin(d.year, yrs) & d.known
    for n in ("A2", "A2@ffd", "A1", "A1@ffd", "T_g", "T_g@ffd", "N_g", "N_g@ffd", "V_g", "V_g@ffd"):
        m = sel & np.isfinite(curves[n]).all((1, 2))
        print(f"   {n:9s} pin21 {pinball_np(curves[n][m], d.y[m])[:, 3].mean():.4f} cov90 {coverage(curves[n][m], d.y[m])[3]:.3f} n={m.sum()}")


def stage_confirm():
    if CONF_JSON.exists():
        raise SystemExit(f"{CONF_JSON} exists: the confirmation run is done once; refusing to run again.")
    d, ship = load_base()
    dtab = load_dmin()
    nul = json.loads(NULLJ.read_text())
    curves = dict(ship)
    curves.update(load_ffd_family())
    names = list(SHIP_EXPERTS)
    res = {"years": "2016-2026", "dmin": {a: {"LC": dtab[a]["LC"]["d"], "ACT": dtab[a]["ACT"]["d"]} for a in NAMES}, "null": nul}
    ref, _ = gate_walk(d, curves, names, CONF_YEARS)
    mix, w = gate_walk(d, curves, names + fam_names16(), CONF_YEARS)
    curves.update(load_family("ctrl"))
    ctrl, _ = gate_walk(d, curves, names + fam_names("ctrl"), CONF_YEARS)
    res["ctrl"] = cc0 = compare_range(d, ctrl, ref, CONF_YEARS)
    print("ctrl MoE + re-retrieved shipped candidates vs shipped MoE:", fmt_gain(cc0))
    res["R1"] = c = compare_range(d, mix, ref, CONF_YEARS)
    res["gate_weight_ffd"] = float(np.mean([sum(v for k, v in x.items() if k.endswith("@ffd")) for x in w.values()]))
    print("R1  MoE+FFD vs shipped MoE:", fmt_gain(c), f" gate weight on the 16 ffd experts {res['gate_weight_ffd']:.3f}")
    res["AN"] = ca = compare_range(d, curves["A2@ffd"], curves["A2"], CONF_YEARS)
    print("AN  A2@ffd vs shipped A2  :", fmt_gain(ca))
    for nm_new, nm_ref in (("A1@ffd", "A1"), ("A3@ffd", "A3"), ("A1@ffd", "A2_own"), ("A2@ffd", "A2_own"), ("T_g@ffd", "T_g"), ("V_g@ffd", "V_g"), ("V_an@ffd", "V_an"),
                           ("N_lo@ffd", "N_lo"), ("N_mid@ffd", "N_mid"), ("N_hi@ffd", "N_hi")):
        cc = compare_range(d, curves[nm_new], curves[nm_ref], CONF_YEARS)
        res[f"{nm_new}_vs_{nm_ref}"] = cc
        print(f"    {nm_new:9s} vs {nm_ref:6s}: {fmt_gain(cc)}")
    res["NN"] = cn = compare_range(d, curves["N_g@ffd"], curves["N_g"], CONF_YEARS)
    print("NN  N_g@ffd vs shipped N_g:", fmt_gain(cn))
    # direction
    sig = p_up_logit(curves["A2@ffd"])
    res["C"] = cd = dir_increment(d, sig)
    print(f"C   context + A2@ffd P(up) vs context: dAUC {cd['dAUC']:+.4f} [{cd['lo']:+.4f}, {cd['hi']:+.4f}] halves {[round(cd[h], 4) for h in HALVES]} assets {cd['assets_better']}/{cd['n_assets']} within-asset AUC {cd['wa_base']:.4f}->{cd['wa_new']:.4f} accuracy {100*cd['acc_base']:.1f}%->{100*cd['acc_new']:.1f}% vs always long {100*cd['acc_long']:.1f}%")
    for nm in ("T_g@ffd", "N_g@ffd"):
        r_ = dir_increment(d, p_up_logit(curves[nm]), boot=False)
        res[f"C_{nm}"] = r_
        print(f"    {nm} signal: dAUC {r_['dAUC']:+.4f} within-asset {r_['wa_base']:.4f}->{r_['wa_new']:.4f}")
    d1 = auc_boot(d, mix, ref, CONF_YEARS)
    res["D1"] = d1
    print(f"    D1 AUC MoE+FFD - MoE {d1['dauc']:+.4f} [{d1['lo']:+.4f}, {d1['hi']:+.4f}]")
    for nm, cv in (("shipped MoE", ref), ("MoE+FFD", mix), ("A2 shipped", curves["A2"]), ("A2@ffd", curves["A2@ffd"]), ("A1@ffd", curves["A1@ffd"]), ("T_g@ffd", curves["T_g@ffd"]), ("N_g@ffd", curves["N_g@ffd"])):
        dr = direction(d, cv, CONF_YEARS)
        res[f"dir_{nm}"] = dr
        print(f"    direction {nm:12s} AUC {dr['auc']:.4f} accuracy {100*dr['acc']:.1f}% vs always long {100*dr['acc_always_long']:.1f}%")
    sel = np.isin(d.year, CONF_YEARS) & d.known
    res["table"] = {}
    for n in ("A1", "A1@ffd", "A2", "A2@ffd", "A3@ffd", "A2_own", "T_g", "T_g@ffd", "N_g", "N_g@ffd", "V_g", "V_g@ffd", "V_an", "V_an@ffd"):
        m = sel & np.isfinite(curves[n]).all((1, 2))
        res["table"][n] = {"pin21": float(pinball_np(curves[n][m], d.y[m])[:, 3].mean()), "cov90": float(coverage(curves[n][m], d.y[m])[3]), "n": int(m.sum())}
    m = sel & np.isfinite(mix).all((1, 2)); res["table"]["MoE+FFD"] = {"pin21": float(pinball_np(mix[m], d.y[m])[:, 3].mean()), "cov90": float(coverage(mix[m], d.y[m])[3])}
    m = sel & np.isfinite(ref).all((1, 2)); res["table"]["shipped MoE"] = {"pin21": float(pinball_np(ref[m], d.y[m])[:, 3].mean()), "cov90": float(coverage(ref[m], d.y[m])[3])}
    # canaries (computed in dev / null stages and re-read here)
    can = canary_report(d, ship, EXWORK / f"canary_{TAG}_A2.npz", "FD descriptor retrieval")
    res["canary_leaky_A2"] = can
    fut_f = EXWORK / "idea16_canary_fut.json"
    res["canary_fut_nn"] = json.loads(fut_f.read_text())["gain"] if fut_f.exists() else None
    p95 = nul["p95"]
    res["tests_pass"] = {
        "R1": bool(rule_ok(c, 0.005, p95["an"])),
        "AN": bool(rule_ok(ca, 0.005, p95["an"])),
        "NN": bool(rule_ok(cn, 0.005, p95["nn"]) and res["canary_fut_nn"] is not None and res["canary_fut_nn"] >= 0.05),
        "C": bool(dir_pass(cd, p95["C"])),
    }
    res["tests_pass"]["R1"] = bool(res["tests_pass"]["R1"] and can >= 0.10)
    res["tests_pass"]["AN"] = bool(res["tests_pass"]["AN"] and can >= 0.10)
    res["tests_pass"]["C"] = bool(res["tests_pass"]["C"] and can >= 0.10)
    res["verdict_pass"] = bool(any(res["tests_pass"].values()))
    print("TESTS:", res["tests_pass"], "-> IDEA PASSES" if res["verdict_pass"] else "-> no test passes")
    jdump(res, CONF_JSON)
    print("saved", CONF_JSON)


def stage_canary_fut():
    """Future-shifted FD columns (a leak by construction) through N_g: must beat the shipped N_g by >= 5% on the development years."""
    d, ship = load_base()
    f = EXWORK / "idea16_canary_fut.json"
    z = np.load(COLS)
    ds_base = load_dataset(TAG, d)
    with ffd_patch():
        ds = extend_dataset(ds_base, z["fut"])
        yrs = list(range(2011, 2016))
        curve = n_g_curves(ds, yrs)
    m = np.isin(d.year, yrs) & d.known & np.isfinite(curve).all((1, 2)) & np.isfinite(ship["N_g"]).all((1, 2))
    g = float(1 - pinball_np(curve[m], d.y[m])[:, 3].mean() / pinball_np(ship["N_g"][m], d.y[m])[:, 3].mean())
    print(f"CANARY future FD columns -> N_g vs shipped N_g (gate years 2011-2015): {100*g:+.2f}% ({'FLAGGED' if g >= 0.05 else 'NOT FLAGGED'})")
    jdump({"gain": g}, f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["tests", "dmin", "build", "chain", "canary", "null", "dev", "confirm"])
    a = ap.parse_args()
    {"tests": stage_tests, "dmin": stage_dmin, "build": stage_build, "chain": stage_chain, "canary": stage_canary_fut, "null": stage_null, "dev": stage_dev, "confirm": stage_confirm}[a.stage]()
