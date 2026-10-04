# Research script (2026-10-03 exotic round 3, lane B, idea 15): path-shape forecasting. Pre-registration: RESULTS.md ("Idea 15").
# Pure Python, GPU allowed, no shipped file is modified.
#   python idea15_pathshape.py prep       (end dates, future-shifted features, causality asserts; cached)
#   python idea15_pathshape.py tests      (unit / truncation tests)
#   python idea15_pathshape.py dev        (selects K and lam on the development years, canaries, bug catching; writes idea15_dev.json)
#   python idea15_pathshape.py confirm    (ONCE: refuses to run twice)
import sys, argparse, itertools
from r3b_lib import *
from sklearn.cluster import KMeans
import torch.nn.functional as TF

S21 = np.sqrt(21.0)
HI = [4, 9, 14, 20]
GRID = np.arange(-8.0, 8.0 + 1e-9, 0.01).astype(np.float32)
EVN = ["E1", "E2", "Tup", "Tdn", "up"]
VOL_COLS = ["vr_5_21", "vr_21_63", "vr_21_252", "s_rel", "asset_pct", "global_pct", "asset_pct_d21", "kurt63", "rng_atr",
            "ctx_vix", "ctx_vix_term", "ctx_move", "ctx_skew", "ctx_spx_rv21"]
K_GRID = [3, 4, 5, 6, 8]
LAM_GRID = [0.001, 0.01, 0.1]
DEV_GATE_YEARS = list(range(2011, 2016))
ALL_YEARS = list(range(2008, 2027))
PREP = EXWORK / "idea15_prep.npz"
DEV_JSON = EXWORK / "idea15_dev.json"
CONF_JSON = EXWORK / "idea15_confirmation.json"


# ======================================================================================================
# Events on paths
# ======================================================================================================
def first_hit(paths, tp, sl):
    up = paths >= tp
    dn = paths <= -sl
    iu = np.where(up.any(1), up.argmax(1), 99)
    idn = np.where(dn.any(1), dn.argmax(1), 99)
    return np.where(iu < idn, 1.0, np.where(idn < iu, 0.0, np.nan))


def events_from_paths(paths):
    """[m, 21] z-paths -> [m, 5] {E1, E2, touch +1.0 sigma21, touch -0.5 sigma21, terminal up} as 0/1."""
    out = np.zeros((len(paths), 5), np.float32)
    out[:, 0] = first_hit(paths, 1.0 * S21, 0.5 * S21) == 1.0
    out[:, 1] = first_hit(paths, 0.5 * S21, 0.5 * S21) == 1.0
    out[:, 2] = paths.max(1) >= 1.0 * S21
    out[:, 3] = paths.min(1) <= -0.5 * S21
    out[:, 4] = paths[:, 20] > 0
    return out


# ======================================================================================================
# Multinomial ridge logistic on the GPU
# ======================================================================================================
def fit_mlr(X, y, K, lam, iters=120):
    Xt = torch.as_tensor(X, dtype=torch.float32, device=DEVICE)
    yt = torch.as_tensor(y, dtype=torch.long, device=DEVICE)
    W = torch.zeros(X.shape[1], K, device=DEVICE, requires_grad=True)
    b = torch.zeros(K, device=DEVICE, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=iters, tolerance_grad=1e-7, tolerance_change=1e-10, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = TF.cross_entropy(Xt @ W + b, yt) + 0.5 * lam * (W ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach(), b.detach()


@torch.no_grad()
def predict_mlr(model, X):
    W, b = model
    return torch.softmax(torch.as_tensor(X, dtype=torch.float32, device=DEVICE) @ W + b, dim=1).cpu().numpy()


# ======================================================================================================
# Per-year objects: prototypes, labels, analog shares, cluster-conditional distributions
# ======================================================================================================
class Aux:
    def __init__(self, d):
        z = np.load(PREP, allow_pickle=True)
        self.qend = z["qend"]
        self.qfut = z["qfut"]
        self.ev_true = events_from_paths(np.nan_to_num(d.ypath, nan=0.0))
        self.ev_true[~d.known] = np.nan
        qn = list(d.qnames)
        self.vol_idx = [qn.index(c) for c in VOL_COLS]
        self.nv_idx = [i for i in range(len(qn)) if i not in self.vol_idx]
        self.onehot = np.eye(len(NAMES), dtype=np.float32)[d.asset_id]
        self.W3 = d.plain_weights()
        self.Zp = torch.as_tensor(np.nan_to_num(d.Zp.astype(np.float32), nan=0.0))   # [n, 80, 21] on CPU (moved in chunks)
        self.cache = {}


@torch.no_grad()
def nearest(protos, X, chunk=8192):
    P = torch.as_tensor(protos, dtype=torch.float32, device=DEVICE)
    out = []
    for b0 in range(0, len(X), chunk):
        x = torch.as_tensor(X[b0:b0 + chunk], dtype=torch.float32, device=DEVICE)
        out.append(torch.cdist(x, P).argmin(1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, int)


def make_year(d, aux, K, Y):
    key = (K, Y)
    if key in aux.cache:
        return aux.cache[key]
    tr = train_rows(d, aux.qend, Y)
    assert len(tr) == 0 or aux.qend[tr].max() < np.datetime64(f"{Y}-01-01"), "LEAK: a training outcome ends after the year start"
    if len(tr) < 1500:
        aux.cache[key] = None
        return None
    te = np.where(d.year == Y)[0]
    km = KMeans(n_clusters=K, n_init=10, random_state=0).fit(d.ypath[tr])
    C = km.cluster_centers_
    C = C[np.argsort(C[:, 20])]
    lab_tr = nearest(C, d.ypath[tr])
    lab_te = np.full(len(te), -1)
    kn = d.known[te]
    lab_te[kn] = nearest(C, d.ypath[te][kn])
    rows = np.concatenate([tr, te])
    share = np.zeros((d.n, 3, K), np.float32)
    for b0 in range(0, len(rows), 4096):
        rr = rows[b0:b0 + 4096]
        Zc = aux.Zp[rr].to(DEVICE)                                                   # [b, 80, 21]
        Pm = torch.as_tensor(C, dtype=torch.float32, device=DEVICE)
        asg = torch.cdist(Zc.reshape(-1, 21), Pm).argmin(1).reshape(len(rr), -1)      # [b, 80]
        oh = TF.one_hot(asg, K).float()                                              # [b, 80, K]
        for v in range(3):
            w = torch.as_tensor(aux.W3[v][rr], dtype=torch.float32, device=DEVICE)
            share[rr, v] = torch.einsum("bc,bck->bk", w, oh).cpu().numpy()
    tot = share.sum(2, keepdims=True)
    share = np.where(tot > 1e-9, share / np.maximum(tot, 1e-9), 1.0 / K).astype(np.float32)
    F = np.zeros((K, 4, len(GRID)), np.float32)
    rate = np.zeros((K, 5), np.float32)
    ev_tr = aux.ev_true[tr]
    for k in range(K):
        m = lab_tr == k
        assert m.sum() > 0
        rate[k] = ev_tr[m].mean(0)
        for hi, h in enumerate(HI):
            zk = np.sort(d.ypath[tr][m][:, h])
            F[k, hi] = np.searchsorted(zk, GRID, side="right") / len(zk)
    p0 = np.bincount(lab_tr, minlength=K) / len(tr)
    # P4-style volatility model for the barrier / touch / up events
    hv = mm.HarVol().fit(d.har_raw[tr], d.rv_over_s[tr], d.y[tr])
    grid = np.exp(np.linspace(-1.0, 1.0, 21))
    pg = np.stack([events_from_paths(d.ypath[tr] * g).mean(0) for g in grid])         # [21, 5]
    ls = hv.log_scale(d.har_raw[te]); ref = np.median(hv.log_scale(d.har_raw[tr]))
    ev_volm = np.stack([np.interp(np.exp(ls - ref), grid, pg[:, e]) for e in range(5)], 1)
    yf = dict(tr=tr, te=te, protos=C, lab_tr=lab_tr, lab_te=lab_te, share=share, F=F, rate=rate, p0=p0, ev_volm=ev_volm, ev_const=ev_tr.mean(0), K=K)
    aux.cache[key] = yf
    return yf


def feature_matrix(d, aux, yf, kind, ridx=None, fut=False):
    """Raw (unstandardised) input matrix [n, F] of a probability model."""
    q = d.qfeat
    Q = q
    K = yf["K"]
    A = np.log(yf["share"].reshape(d.n, 3 * K) + 0.02)
    nv = np.concatenate([q[:, aux.nv_idx], A], 1)                                    # non-volatility inputs (the new information)
    if fut:
        nv = np.concatenate([aux.qfut[:, aux.nv_idx], A], 1)                          # canary: state taken 21 bars in the future
    if ridx is not None:
        nv = nv[ridx]                                                                # rolled null: shifted together within each asset
    V = np.concatenate([q[:, aux.vol_idx], aux.onehot], 1)
    if kind == "V":
        return V
    if kind == "S":
        return np.concatenate([q, aux.onehot], 1)
    if kind == "A":
        return A
    if kind in ("SA", "SA_roll", "SA_fut"):
        return np.concatenate([V, nv], 1)
    raise ValueError(kind)


def derive(d, yf, P, te):
    """Path-mixture curves [m, 4, 19] and event probabilities [m, 5] of probability vectors P [m, K]."""
    Pt = torch.as_tensor(P, dtype=torch.float32, device=DEVICE)
    Ft = torch.as_tensor(yf["F"], device=DEVICE)
    Fm = torch.einsum("mk,khg->mhg", Pt, Ft).reshape(-1, len(GRID)).contiguous()
    Fm = torch.cummax(Fm, dim=1).values
    taus = torch.as_tensor(mm.TAUS, device=DEVICE)[None, :].expand(Fm.shape[0], -1).contiguous()
    pos = torch.searchsorted(Fm, taus).clamp(1, len(GRID) - 1)
    f1, f0 = torch.gather(Fm, 1, pos), torch.gather(Fm, 1, pos - 1)
    g = torch.as_tensor(GRID, device=DEVICE)
    x1, x0 = g[pos], g[pos - 1]
    frac = ((taus - f0) / (f1 - f0).clamp_min(1e-12)).clamp(0, 1)
    q = (x0 + frac * (x1 - x0)).reshape(len(P), 4, mm.NT).cpu().numpy()
    ev = P @ yf["rate"]
    return q.astype(np.float32), ev.astype(np.float32)


def run(d, aux, K, lam, years, kinds=("V", "S", "A", "SA"), ridx=None, verbose=False):
    """Annual walk-forward of the path-mixture forecasters. Returns {kind: {curve [n,4,19], ev [n,5], ll [n]}} plus the P0 / volatility-model / constant event probabilities."""
    n = d.n
    out = {k: dict(curve=np.full((n, 4, mm.NT), np.nan, np.float32), ev=np.full((n, 5), np.nan, np.float32), ll=np.full(n, np.nan, np.float32))
           for k in list(kinds) + ["P0"]}
    out["VOLM"] = dict(ev=np.full((n, 5), np.nan, np.float32))
    for Y in years:
        yf = make_year(d, aux, K, Y)
        if yf is None:
            continue
        tr, te = yf["tr"], yf["te"]
        for kind in list(kinds) + ["P0"]:
            if kind == "P0":
                P = np.tile(yf["p0"], (len(te), 1))
            else:
                X = feature_matrix(d, aux, yf, kind, ridx=ridx if kind == "SA_roll" else None, fut=(kind == "SA_fut"))
                sd = mm.Standardizer().fit(X[tr])
                mdl = fit_mlr(sd(X[tr]), yf["lab_tr"], K, lam)
                P = predict_mlr(mdl, sd(X[te]))
            q, ev = derive(d, yf, P, te)
            out[kind]["curve"][te] = q
            out[kind]["ev"][te] = ev
            kn = yf["lab_te"] >= 0
            ll = np.full(len(te), np.nan, np.float32)
            ll[kn] = -np.log(np.clip(P[kn, yf["lab_te"][kn]], 1e-6, 1))
            out[kind]["ll"][te] = ll
        out["VOLM"]["ev"][te] = yf["ev_volm"]
        if verbose:
            print(f"    year {Y}: train {len(tr)} test {len(te)} K={K}", flush=True)
    return out


# ======================================================================================================
# Scores
# ======================================================================================================
def sel_rows(d, years, *arrs):
    s = np.isin(d.year, list(years)) & d.known
    for a in arrs:
        s &= np.isfinite(a).reshape(len(a), -1).all(1)
    return s


def pin21(curve, d):
    return pinball_np(np.nan_to_num(curve), d.y)[:, 3]


def brier(ev, e, aux):
    return (ev[:, e] - aux.ev_true[:, e]) ** 2


def logit(p):
    p = np.clip(p, 0.02, 0.98)
    return np.log(p / (1 - p))


def stage_prep():
    d = Data(MOE_WORK / "ds_pool.npz")
    panels = build_panels()
    worst = check_panels(d, panels)
    print("panel check:", {k: tuple(round(x, 6) for x in v) for k, v in worst.items()}, flush=True)
    qend = row_end_dates(d, panels)
    qfut = np.full(d.qfeat.shape, np.nan, np.float32)
    for ai, a in enumerate(NAMES):
        p = panels[a]
        sel = np.where(d.asset_id == ai)[0]
        t = d.t_idx[sel].astype(int) + 21
        ok = t < p.n
        qfut[sel[ok]] = p.qfeat[t[ok]]
    lib = mp.build_library(panels)
    worst_gap = assert_causal(d, lib, d.c_idx)
    print(f"assert_causal OK: every candidate is >= {worst_gap} days older than its query (needs >= {KNOWN_DAYS})", flush=True)
    kn = d.known
    gaps = (np.where(kn, qend, np.datetime64("2262-01-01")) - d.date)
    print("row outcome span (calendar days) min/max over known rows:", int(gaps[kn].astype(int).min()), int(gaps[kn].astype(int).max()), flush=True)
    np.savez_compressed(PREP, qend=qend, qfut=qfut, worst_gap=worst_gap)
    print("saved", PREP)


def stage_tests():
    d = Data(MOE_WORK / "ds_pool.npz")
    aux = Aux(d)
    # 1. truncation: scrambling the paths of every row whose outcome ends on/after Jan-1 of Y leaves year Y's prototypes and the V / S probabilities bit-identical
    for Y in (2012, 2016):
        aux.cache.clear()
        yf0 = make_year(d, aux, 5, Y)
        o0 = run(d, aux, 5, 0.01, [Y], kinds=("V", "S"))
        saved = d.ypath.copy(); ev_saved = aux.ev_true.copy()
        bad = aux.qend >= np.datetime64(f"{Y}-01-01")
        rng = np.random.default_rng(1)
        d.ypath[bad] = rng.normal(size=(bad.sum(), 21)).astype(np.float32).cumsum(1)
        aux.ev_true = events_from_paths(np.nan_to_num(d.ypath, nan=0.0)); aux.ev_true[~d.known] = np.nan
        aux.cache.clear()
        yf1 = make_year(d, aux, 5, Y)
        o1 = run(d, aux, 5, 0.01, [Y], kinds=("V", "S"))
        dp = float(np.abs(yf0["protos"] - yf1["protos"]).max())
        dc = max(float(np.abs(o0[k]["curve"][yf0["te"]] - o1[k]["curve"][yf0["te"]]).max()) for k in ("V", "S"))
        same = dp < 1e-4 and dc < 1e-3
        d.ypath = saved; aux.ev_true = ev_saved
        print(f"truncation test year {Y}: after scrambling {int(bad.sum())} outcome paths dated after the year start, max |prototype diff| {dp:.2e}, max |V/S curve diff| {dc:.2e} (float precision; k-means threading) -> {same}")
        assert same
    aux.cache.clear()
    # 2. end dates: every training row ends before the year start (asserted inside make_year), min gap
    for Y in (2008, 2016, 2026):
        tr = train_rows(d, aux.qend, Y)
        print(f"year {Y}: {len(tr)} training rows, latest outcome end {aux.qend[tr].max()}, year start {Y}-01-01")
        assert aux.qend[tr].max() < np.datetime64(f"{Y}-01-01")
    # 3. mixture inversion sanity: a one-hot probability vector reproduces the cluster's own empirical quantiles
    yf = make_year(d, aux, 5, 2016)
    P = np.eye(5, dtype=np.float32)
    q, ev = derive(d, yf, P, yf["te"][:5])
    tr = yf["tr"]
    for k in range(5):
        m = yf["lab_tr"] == k
        ref = np.quantile(d.ypath[tr][m][:, 20], mm.TAUS)
        print(f"  cluster {k}: n={m.sum()} max |mixture quantile - empirical quantile| at h=21: {np.abs(q[k, 3] - ref).max():.3f}  rate up {ev[k, 4]:.3f}")
        assert np.abs(q[k, 3] - ref).max() < 0.05
    # 4. first-hit event on a hand-made path
    pth = np.zeros((3, 21)); pth[0, 3] = 1.0 * S21 + .01; pth[1, 2] = -0.5 * S21 - .01; pth[1, 5] = 3; pth[2, :] = 0
    print("  first-hit E1 of [TP first, SL first, neither]:", events_from_paths(pth)[:, 0].tolist(), "(expect 1, 0, 0)")
    assert events_from_paths(pth)[:, 0].tolist() == [1.0, 0.0, 0.0]
    print("unit tests passed")


# ======================================================================================================
# Development
# ======================================================================================================
def stage_dev():
    d, ship = load_base()
    aux = Aux(d)
    dev_years = list(range(2008, 2016))
    res = {}
    print("grid (dev years 2008-2015, scored gate years 2011-2015): pooled h=21 pinball of PATH_SA", flush=True)
    for K, lam in itertools.product(K_GRID, LAM_GRID):
        o = run(d, aux, K, lam, dev_years, kinds=("SA",))
        s = sel_rows(d, DEV_GATE_YEARS, o["SA"]["curve"])
        p = float(pin21(o["SA"]["curve"], d)[s].mean())
        res[f"{K}_{lam}"] = p
        print(f"  K={K} lam={lam}: pinball {p:.4f} (n={s.sum()})", flush=True)
    best = min(res.values())
    cands = [(K, lam) for K, lam in itertools.product(K_GRID, LAM_GRID) if res[f"{K}_{lam}"] <= best * 1.001]
    K, lam = sorted(cands, key=lambda t: (t[0], -t[1]))[0]
    print(f"SELECTED (lowest pinball, ties within 0.1% -> smaller K, larger lam): K={K} lam={lam}  ({res[f'{K}_{lam}']:.4f}; best {best:.4f})", flush=True)
    o = run(d, aux, K, lam, dev_years, kinds=("V", "S", "A", "SA", "SA_fut"))
    sel = sel_rows(d, DEV_GATE_YEARS, o["SA"]["ll"])
    rep = {"grid": res, "K": K, "lam": lam}
    print("\nDEV diagnostics at the selected design (gate years 2011-2015):")
    for nm, ref in (("V", "V"), ("P0", "P0"), ("S", "S"), ("A", "A")):
        c = rel_table(o["SA"]["ll"], o[ref]["ll"], d, sel & np.isfinite(o[ref]["ll"]), n_boot=300)
        rep[f"ll_SA_vs_{nm}"] = c
        print(f"  log-loss skill PSA vs {nm:3s}: {fmt_rel(c)}")
    cf = rel_table(o["SA_fut"]["ll"], o["V"]["ll"], d, sel, n_boot=300)
    rep["ll_canary"] = cf
    print(f"  CANARY (non-vol state from t+21) log-loss skill vs PV: {fmt_rel(cf)}  -> {'FLAGGED' if cf['gain'] >= 0.10 else 'NOT FLAGGED'}")
    B_g = ship["B_g"]
    s2 = sel_rows(d, DEV_GATE_YEARS, o["P0"]["curve"], B_g)
    p0, pb = pin21(o["P0"]["curve"], d)[s2].mean(), pin21(B_g, d)[s2].mean()
    print(f"  harness sanity: PATH_0 pinball {p0:.4f} vs shipped B_g {pb:.4f} ({100*(p0/pb-1):+.2f}%)")
    rep["sanity_P0_vs_Bg"] = float(p0 / pb - 1)
    names = list(SHIP_EXPERTS)
    curves = dict(ship)
    for k_ in ("V", "S", "A", "SA", "SA_fut", "P0"):
        curves[f"PATH_{k_}"] = o[k_]["curve"]
    ref, _ = gate_walk(d, curves, names, DEV_GATE_YEARS)
    for k_ in ("SA", "SA_fut", "V"):
        mix, w = gate_walk(d, curves, names + [f"PATH_{k_}"], DEV_GATE_YEARS)
        c = compare_range(d, mix, ref, DEV_GATE_YEARS)
        rep[f"moe_plus_{k_}"] = {kk: c[kk] for kk in ("gain", "lo", "hi", "halves", "assets_better")}
        print(f"  MoE+PATH_{k_} vs shipped MoE (dev gate years): {fmt_gain(c)}")
    for k_ in ("P0", "V", "S", "A", "SA"):
        s3 = sel_rows(d, DEV_GATE_YEARS, o[k_]["curve"], ship["V_g"])
        print(f"  standalone PATH_{k_:2s} pinball {pin21(o[k_]['curve'], d)[s3].mean():.4f}   (V_g {pin21(ship['V_g'], d)[s3].mean():.4f}, shipped MoE {pin21(ref, d)[s3].mean():.4f}) cov90 {coverage(o[k_]['curve'][s3], d.y[s3])[3]:.3f}")
    print("  barrier / touch / up events: Brier skill of PSA vs the P4 volatility model and vs constant (dev gate years):")
    for e, en in enumerate(EVN):
        yf_const = np.full(d.n, np.nan)
        for Y in DEV_GATE_YEARS:
            yf = make_year(d, aux, K, Y)
            yf_const[yf["te"]] = yf["ev_const"][e]
        ev_c = np.where(np.isfinite(yf_const), yf_const, np.nan)
        s4 = sel_rows(d, DEV_GATE_YEARS, o["SA"]["ev"][:, e], o["VOLM"]["ev"][:, e])
        bsa = (o["SA"]["ev"][:, e] - aux.ev_true[:, e]) ** 2
        bvm = (o["VOLM"]["ev"][:, e] - aux.ev_true[:, e]) ** 2
        bco = (ev_c - aux.ev_true[:, e]) ** 2
        c1 = rel_table(bsa, bvm, d, s4, n_boot=300); c2 = rel_table(bsa, bco, d, s4, n_boot=300); c3 = rel_table(bvm, bco, d, s4, n_boot=300)
        print(f"   {en:4s} PSA vs vol model {fmt_rel(c1)} | PSA vs const {100*c2['gain']:+.2f}% | vol model vs const {100*c3['gain']:+.2f}%")
        rep[f"brier_{en}"] = {"vs_volm": c1["gain"], "vs_const": c2["gain"], "volm_vs_const": c3["gain"]}
    jdump(rep, DEV_JSON)
    print("saved", DEV_JSON)


# ======================================================================================================
# Confirmation (ONCE)
# ======================================================================================================
def stage_confirm(R=20, R_dir=10, nulls_only=False):
    if CONF_JSON.exists() and not nulls_only:
        raise SystemExit(f"{CONF_JSON} exists: the confirmation run is done once; refusing to run again.")
    dev = json.loads(DEV_JSON.read_text())
    K, lam = int(dev["K"]), float(dev["lam"])
    print(f"CONFIRMATION, frozen K={K} lam={lam}", flush=True)
    d, ship = load_base()
    aux = Aux(d)
    t0 = time.time()
    o = run(d, aux, K, lam, ALL_YEARS, kinds=("V", "S", "A", "SA", "SA_fut"), verbose=False)
    print(f"chain done ({time.time()-t0:.0f}s)", flush=True)
    if nulls_only:
        # the main scoring was printed and saved by the first run (which crashed in the null loop: the roll index was not passed to run());
        # the chain is deterministic: only rebuild the objects the nulls need
        res = json.loads(CONF_JSON.read_text())
        names = list(SHIP_EXPERTS)
        curves = dict(ship)
        for k_ in ("V", "S", "A", "SA", "SA_fut", "P0"):
            curves[f"PATH_{k_}"] = o[k_]["curve"]
        ref, _ = gate_walk(d, curves, names, CONF_YEARS)
        return finish_nulls(res, d, aux, o, curves, ref, names, K, lam, R, R_dir, t0)
    res = {"K": K, "lam": lam, "years": "2016-2026"}
    sel = sel_rows(d, CONF_YEARS, o["SA"]["ll"], o["V"]["ll"])
    for yf_k in range(1):
        pass
    # prototypes of the last confirmation year, for the write-up
    yfl = make_year(d, aux, K, 2026)
    res["prototype_terminal_z_2026"] = [float(yfl["protos"][k, 20]) for k in range(K)]
    res["prototype_share_2026"] = [float(x) for x in yfl["p0"]]
    # ---- P
    res["P"] = {}
    for nm in ("V", "P0", "S", "A"):
        c = rel_table(o["SA"]["ll"], o[nm]["ll"], d, sel & np.isfinite(o[nm]["ll"]))
        res["P"][f"SA_vs_{nm}"] = c
        print(f"P  log-loss skill PSA vs {nm:3s}: {fmt_rel(c)}")
    cf = rel_table(o["SA_fut"]["ll"], o["V"]["ll"], d, sel)
    res["P"]["canary"] = cf
    print(f"   canary (non-vol state from t+21) log-loss skill vs PV {fmt_rel(cf)} -> {'FLAGGED' if cf['gain'] >= 0.10 else 'NOT FLAGGED'}")
    # ---- A
    names = list(SHIP_EXPERTS)
    curves = dict(ship)
    for k_ in ("V", "S", "A", "SA", "SA_fut", "P0"):
        curves[f"PATH_{k_}"] = o[k_]["curve"]
    ref, _ = gate_walk(d, curves, names, CONF_YEARS)
    res["A"] = {}
    for k_ in ("SA", "SA_fut"):
        mix, w = gate_walk(d, curves, names + [f"PATH_{k_}"], CONF_YEARS)
        c = compare_range(d, mix, ref, CONF_YEARS)
        res["A"][f"moe_plus_{k_}"] = c
        gw = float(np.mean([v[f"PATH_{k_}"] for v in w.values()]))
        res["A"][f"gate_weight_{k_}"] = gw
        print(f"A  MoE+PATH_{k_:6s} vs shipped MoE: {fmt_gain(c)}  gate weight on PATH {gw:.3f}")
    alone = {}
    for k_ in ("P0", "V", "S", "A", "SA"):
        s = sel_rows(d, CONF_YEARS, o[k_]["curve"], ref)
        for nm_ref, cr in (("shipped MoE", ref), ("V_g", ship["V_g"]), ("B_g", ship["B_g"])):
            c = compare_range(d, o[k_]["curve"], cr, CONF_YEARS)
            alone[f"PATH_{k_}_vs_{nm_ref}"] = {kk: c[kk] for kk in ("gain", "lo", "hi", "halves", "assets_better", "cov90_new", "pin_new", "pin_ref")}
        print(f"   standalone PATH_{k_:2s} pinball {alone[f'PATH_{k_}_vs_shipped MoE']['pin_new']:.4f} (shipped MoE {alone[f'PATH_{k_}_vs_shipped MoE']['pin_ref']:.4f}) vs MoE {100*alone[f'PATH_{k_}_vs_shipped MoE']['gain']:+.2f}%  vs V_g {100*alone[f'PATH_{k_}_vs_V_g']['gain']:+.2f}%  cov90 {alone[f'PATH_{k_}_vs_shipped MoE']['cov90_new']:.3f}")
    res["A"]["standalone"] = alone
    # horizons 5 / 10 / 15
    hz = {}
    mixsa, _ = gate_walk(d, curves, names + ["PATH_SA"], CONF_YEARS)
    s = sel_rows(d, CONF_YEARS, mixsa, ref)
    for hi, h in enumerate((5, 10, 15, 21)):
        hz[h] = float(1 - pinball_np(mixsa[s], d.y[s])[:, hi].mean() / pinball_np(ref[s], d.y[s])[:, hi].mean())
    res["A"]["moe_plus_SA_by_horizon"] = hz
    print("   MoE+PATH_SA vs MoE by horizon:", {k: f"{100*v:+.2f}%" for k, v in hz.items()})
    # ---- B
    res["B"] = {}
    for e, en in enumerate(EVN):
        s4 = sel_rows(d, CONF_YEARS, o["SA"]["ev"][:, e], o["VOLM"]["ev"][:, e])
        ec = np.full(d.n, np.nan)
        for Y in CONF_YEARS:
            yf = make_year(d, aux, K, Y)
            ec[yf["te"]] = yf["ev_const"][e]
        bsa = brier(o["SA"]["ev"], e, aux); bvm = brier(o["VOLM"]["ev"], e, aux); bpv = brier(o["V"]["ev"], e, aux); bco = (ec - aux.ev_true[:, e]) ** 2
        r_ = {"SA_vs_volm": rel_table(bsa, bvm, d, s4), "SA_vs_const": rel_table(bsa, bco, d, s4), "SA_vs_PV": rel_table(bsa, bpv, d, s4),
              "volm_vs_const": rel_table(bvm, bco, d, s4), "PV_vs_const": rel_table(bpv, bco, d, s4), "base_rate": float(aux.ev_true[s4, e].mean())}
        res["B"][en] = r_
        print(f"B  {en:4s} (base rate {r_['base_rate']:.3f}) PSA vs vol model {fmt_rel(r_['SA_vs_volm'])}")
        print(f"        PSA vs const {100*r_['SA_vs_const']['gain']:+.2f}% | PSA vs PV {100*r_['SA_vs_PV']['gain']:+.2f}% | vol model vs const {100*r_['volm_vs_const']['gain']:+.2f}% | PV vs const {100*r_['PV_vs_const']['gain']:+.2f}%")
    # ---- C
    sig = logit(o["SA"]["ev"][:, 4])
    sig = np.where(np.isfinite(o["SA"]["ev"][:, 4]), sig, np.nan)
    res["C"] = dir_increment(d, sig, label="PATH_SA P(up)")
    c = res["C"]
    print(f"C  context + PATH_SA P(up) vs context: dAUC {c['dAUC']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}] halves {[round(c[h], 4) for h in HALVES]} assets {c['assets_better']}/{c['n_assets']}  within-asset AUC {c['wa_base']:.4f}->{c['wa_new']:.4f}  accuracy {100*c['acc_base']:.1f}%->{100*c['acc_new']:.1f}% vs always long {100*c['acc_long']:.1f}%  signal alone AUC {c['signal_auc']:.4f} (within-asset {c['signal_wa_auc']:.4f})")
    sigf = np.where(np.isfinite(o["SA_fut"]["ev"][:, 4]), logit(o["SA_fut"]["ev"][:, 4]), np.nan)
    res["C_canary"] = dir_increment(d, sigf, boot=False)
    print(f"   canary (future-state signal) dAUC {res['C_canary']['dAUC']:+.4f}")
    d1 = auc_boot(d, mixsa, ref, CONF_YEARS)
    res["D1"] = d1
    print(f"   D1 AUC MoE+PATH_SA - MoE {d1['dauc']:+.4f} [{d1['lo']:+.4f}, {d1['hi']:+.4f}]")
    for nm, cv in (("shipped MoE", ref), ("PATH_SA alone", o["SA"]["curve"])):
        dr = direction(d, cv, CONF_YEARS)
        res[f"dir_{nm}"] = dr
        print(f"   direction {nm:14s} AUC {dr['auc']:.4f} accuracy {100*dr['acc']:.1f}% vs always long {100*dr['acc_always_long']:.1f}%")
    jdump(res, CONF_JSON)
    return finish_nulls(res, d, aux, o, curves, ref, names, K, lam, R, R_dir, t0)


def finish_nulls(res, d, aux, o, curves, ref, names, K, lam, R, R_dir, t0):
    # ---- rolled nulls
    print(f"\nrolled nulls ({R} replicates; {R_dir} for the direction test) ...", flush=True)
    rng = np.random.default_rng(2026)
    null = {"P": [], "A": [], "B_E1": [], "B_E2": [], "C": []}
    for r in range(R):
        ridx = roll_index(d, rng)
        orr = run(d, aux, K, lam, ALL_YEARS, kinds=("V", "SA_roll"), ridx=ridx)
        selr = sel_rows(d, CONF_YEARS, orr["SA_roll"]["ll"], o["V"]["ll"])
        null["P"].append(float(1 - orr["SA_roll"]["ll"][selr].mean() / o["V"]["ll"][selr].mean()))
        cr = dict(curves); cr["PATH_roll"] = orr["SA_roll"]["curve"]
        mixr, _ = gate_walk(d, cr, names + ["PATH_roll"], CONF_YEARS)
        null["A"].append(compare_range(d, mixr, ref, CONF_YEARS)["gain"])
        for e, en in ((0, "E1"), (1, "E2")):
            s4 = sel_rows(d, CONF_YEARS, orr["SA_roll"]["ev"][:, e], o["VOLM"]["ev"][:, e])
            null[f"B_{en}"].append(float(1 - brier(orr["SA_roll"]["ev"], e, aux)[s4].mean() / brier(o["VOLM"]["ev"], e, aux)[s4].mean()))
        if r < R_dir:
            sr = np.where(np.isfinite(orr["SA_roll"]["ev"][:, 4]), logit(orr["SA_roll"]["ev"][:, 4]), np.nan)
            null["C"].append(dir_increment(d, sr, boot=False)["dAUC"])
        print(f"  replicate {r+1}/{R}: P {null['P'][-1]:+.4f}  A {null['A'][-1]:+.4f}  B_E1 {null['B_E1'][-1]:+.4f}  B_E2 {null['B_E2'][-1]:+.4f}" + (f"  C {null['C'][-1]:+.4f}" if r < R_dir else "") + f"  ({time.time()-t0:.0f}s)", flush=True)
    res["null"] = null
    res["null_p95"] = {k: float(np.percentile(v, 95)) for k, v in null.items() if len(v)}
    # ---- verdict
    P_c = res["P"]["SA_vs_V"]; A_c = res["A"]["moe_plus_SA"]; C_c = res["C"]
    can_P = res["P"]["canary"]["gain"] >= 0.10
    can_A = res["A"]["moe_plus_SA_fut"]["gain"] >= 0.005
    tests = {
        "P": can_P and rule_ok(P_c, 0.003, res["null_p95"]["P"]),
        "A": can_A and rule_ok({**A_c, "n_assets": A_c["n_assets"]}, 0.005, res["null_p95"]["A"]),
        "B": all(rule_ok(res["B"][en]["SA_vs_volm"], 0.02, res["null_p95"][f"B_{en}"]) for en in ("E1", "E2")) and can_P,
        "C": bool(dir_pass(C_c, res["null_p95"]["C"]) and res["C_canary"]["dAUC"] >= 0.01),
    }
    res["tests_pass"] = tests
    res["verdict_pass"] = bool(any(tests.values()))
    print("\nNULL p95:", res["null_p95"])
    print("TESTS (all conditions incl. null p95 and canary):", tests, "-> IDEA PASSES" if res["verdict_pass"] else "-> no test passes")
    jdump(res, CONF_JSON)
    print("saved", CONF_JSON)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prep", "tests", "dev", "confirm", "nulls"])
    a = ap.parse_args()
    if a.stage == "nulls":
        stage_confirm(nulls_only=True)
    else:
        {"prep": stage_prep, "tests": stage_tests, "dev": stage_dev, "confirm": stage_confirm}[a.stage]()
