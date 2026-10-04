# Lane A round 3 (exotic ideas 12, 13, 14): shared frozen harness. Regime-feature families (market structure from the French 49 industries, trendiness, entropy) are
# tested through the SAME four tests: D-A (direction, additive to the shipped context logistic), R2 (scale input of the HAR volatility expert -> MoE x exp(delta)),
# R3 (extra gate inputs of the shipped mixture gate), and (idea 12 only) G (crash gauge). Everything is causal, CPU only, nothing shipped is touched.
# See RESULTS.md: "Round 3, Lane A common design" for the frozen rules.
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from common import *
import io, re, zipfile, json, time
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from core import regime_model as rm, market_context as mc
from exo_common import SNAP, EXWORK, build_panels, check_panels, gate_feats, load_base, jdump, SHIP_EXPERTS
from moe_eval import block_bootstrap_rel
import torch
torch.set_num_threads(6)

EMB = np.timedelta64(32, "D")
EMB_DAYS = 32
ASSETS = list(md.ASSETS)
CONF = list(range(2016, 2027))
DEV_DIR = list(range(2008, 2016))
DEV_RNG = list(range(2011, 2016))
HALVES = {"2016-2020": (2016, 2020), "2021-2026": (2021, 2026)}
HAR_LAM = 50.0
CTX_FEATS = list(mc.FEATURES)
FRENCH_ZIP = ROOT / "scripts" / "research" / "_work" / "global_nn" / "raw" / "french_49.zip"
NNULL = 30
VOL_BASE = ["vr_5_21", "vr_21_63", "vr_21_252", "s_rel", "asset_pct", "global_pct", "asset_pct_d21", "dd233"]
CTX12 = ["ctx_vix", "ctx_vix_term", "ctx_move", "ctx_skew", "ctx_c10_3m", "ctx_hyg_lqd_m21", "ctx_dxy_r63", "ctx_spx_dd252", "ctx_spx_rv21", "ctx_cu_gold_m63", "ctx_oil_r63", "ctx_nfci"]


# ======================================================================================================
# Feature specs: a frame of trailing-window features (common to all assets, or one per asset), plus rank-transformed gate columns
# ======================================================================================================
def rank_cols(F, gate_names):
    """Gate inputs: expanding causal percentile rank mapped to [-1, 1] (NaN until 250 values exist)."""
    out = {}
    for n in gate_names:
        r = md.expanding_rank(F[n].to_numpy(float), min_hist=250)
        out["rk_" + n] = 2.0 * (r - 0.5)
    return pd.DataFrame(out, index=F.index)


class Spec:
    """kind 'common': one frame on its own calendar, used strictly BEFORE the query date; kind 'own': one frame per asset on the asset's own bars, used up to the query date."""

    def __init__(self, name, kind, names, gate_names, builder):
        self.name, self.kind, self.names, self.gate_names, self.builder = name, kind, list(names), list(gate_names), builder
        self._base = None

    def base(self):
        """-> DataFrame (common) or {asset: DataFrame} (own); columns = names + rk_<gate names>."""
        if self._base is None:
            if self.kind == "common":
                F = self.builder()
                self._base = pd.concat([F[self.names], rank_cols(F, self.gate_names)], axis=1)
            else:
                panels = build_panels()
                self._base = {}
                for a in ASSETS:
                    F = self.builder(panels[a])
                    self._base[a] = pd.concat([F[self.names], rank_cols(F, self.gate_names)], axis=1)
        return self._base

    def table(self, roll=None, shift=0):
        """A lookup object. roll: dict asset -> rows (own) or int rows (common) for the rolled-feature null; shift = -21 for the future-leak canary."""
        B = self.base()
        def tf(F, k):
            F = F.copy()
            if shift:
                F = F.shift(shift)
            if k:
                F = pd.DataFrame(np.roll(F.to_numpy(), int(k), axis=0), index=F.index, columns=F.columns)
            return F
        if self.kind == "common":
            return Table(self, tf(B, roll if roll else 0))
        return Table(self, {a: tf(B[a], (roll or {}).get(a, 0)) for a in ASSETS})

    def roll_draw(self, rng):
        B = self.base()
        if self.kind == "common":
            return int(rng.integers(180, 2000))
        return {a: int(rng.integers(180, min(2000, len(B[a]) - 180))) for a in ASSETS}


class Table:
    def __init__(self, spec, F):
        self.spec, self.F = spec, F
        self.cols = spec.names + ["rk_" + g for g in spec.gate_names]

    def attach(self, asset_names, dates):
        """-> [n, len(cols)] features for the query rows (asset name per row, datetime64 date per row)."""
        dates = np.asarray(dates).astype("datetime64[D]")
        out = np.full((len(dates), len(self.cols)), np.nan)
        asset_names = np.asarray(asset_names)
        if self.spec.kind == "common":
            fd = self.F.index.values.astype("datetime64[D]")
            idx = np.searchsorted(fd, dates, side="left") - 1                     # last French date STRICTLY before the query date
            ok = (idx >= 0) & ((dates - fd[np.clip(idx, 0, None)]).astype(int) <= 10)
            out[ok] = self.F.to_numpy(float)[idx[ok]]
            return out
        for a in ASSETS:
            m = asset_names == a
            if not m.any():
                continue
            Fa = self.F[a]
            fd = Fa.index.values.astype("datetime64[D]")
            idx = np.searchsorted(fd, dates[m], side="right") - 1                 # last own bar on or before the query date
            ok = (idx >= 0) & ((dates[m] - fd[np.clip(idx, 0, None)]).astype(int) <= 5)
            tmp = np.full((m.sum(), len(self.cols)), np.nan)
            tmp[ok] = Fa.to_numpy(float)[idx[ok]]
            out[m] = tmp
        return out


# ======================================================================================================
# French 49 industries -> idea 12 features
# ======================================================================================================
def french_returns():
    z = zipfile.ZipFile(FRENCH_ZIP)
    lines = z.read(z.namelist()[0]).decode("latin-1").splitlines()
    start = next(i for i, l in enumerate(lines) if re.match(r"^\s*,", l))
    rows = []
    for l in lines[start + 1:]:
        if not re.match(r"^\s*\d{8}", l):
            break
        rows.append(l)
    cols = [c.strip() for c in lines[start].split(",")][1:]
    df = pd.read_csv(io.StringIO("\n".join(rows)), header=None, names=["date"] + cols)
    df["date"] = pd.to_datetime(df["date"].astype(str).str.strip(), format="%Y%m%d")
    df = df.set_index("date").replace([-99.99, -999], np.nan)
    return np.log1p(df / 100.0)


def structure_features(R=None, upto=None):
    """The ten idea-12 features of the 49 industries' daily log returns R (DataFrame). Row t uses returns up to and including t (trailing windows only)."""
    R = french_returns() if R is None else R
    if upto is not None:
        R = R[R.index <= upto]
    X = R.to_numpy(float)
    n, k = X.shape
    isn = np.isnan(X)
    Xz = np.where(isn, 0.0, X)
    cum = np.cumsum(Xz, 0)                                                         # cumulative log price (missing days contribute 0; windows with a missing day are excluded below)
    cn = np.cumsum(isn, 0)

    def win_ok(t, w):                                                              # industries with no missing value in (t-w, t]
        lo = t - w
        return (cn[t] - (cn[lo] if lo >= 0 else 0)) == 0

    out = {c: np.full(n, np.nan) for c in ["ar10_252", "ar1_63", "ac63", "ac252", "b200", "hi52", "disp21", "sd_daily"]}
    iu = None
    for t in range(n):
        if t >= 62:
            ok = win_ok(t, 63)
            if ok.sum() >= 15:
                C = np.corrcoef(X[t - 62:t + 1][:, ok].T)
                ev = np.linalg.eigvalsh(C)[::-1]
                out["ar1_63"][t] = ev[0] / ev.sum()
                m = ok.sum()
                out["ac63"][t] = (C.sum() - m) / (m * (m - 1))
        if t >= 251:
            ok = win_ok(t, 252)
            if ok.sum() >= 15:
                C = np.corrcoef(X[t - 251:t + 1][:, ok].T)
                ev = np.linalg.eigvalsh(C)[::-1]
                out["ar10_252"][t] = ev[:10].sum() / ev.sum()
                m = ok.sum()
                out["ac252"][t] = (C.sum() - m) / (m * (m - 1))
            ok2 = win_ok(t, 252)
            if ok2.sum() >= 15:
                p = cum[t, ok2]
                out["hi52"][t] = float(np.mean(p >= cum[t - 251:t + 1][:, ok2].max(0) - 0.02))
        if t >= 199:
            ok = win_ok(t, 200)
            if ok.sum() >= 15:
                px = np.exp(cum[t - 199:t + 1][:, ok] - cum[t, ok])               # prices relative to today's
                out["b200"][t] = float(np.mean(px.mean(0) < 1.0))                  # today's price above its own 200-day mean price
        if t >= 21:
            ok = win_ok(t, 21)
            if ok.sum() >= 15:
                out["disp21"][t] = float(np.std(cum[t, ok] - cum[t - 21, ok]))
        okd = ~isn[t]
        if okd.sum() >= 15:
            out["sd_daily"][t] = float(np.std(X[t, okd]))
    F = pd.DataFrame(out, index=R.index)
    ar = F["ar10_252"]
    F["ar_delta"] = (ar.rolling(15).mean() - ar.rolling(252).mean()) / ar.rolling(252).std()
    F["ac_diff"] = F["ac63"] - F["ac252"]
    F["b200_d21"] = F["b200"] - F["b200"].shift(21)
    sd = F["sd_daily"]
    F["disp_d"] = np.log(sd.rolling(21).mean() / sd.rolling(252).mean())
    return F


def french_structure():
    p = EXWORK / "r3_french_structure.pkl"
    if p.exists():
        return pd.read_pickle(p)
    F = structure_features()
    F.to_pickle(p)
    return F


# ======================================================================================================
# Data
# ======================================================================================================
class Ctx:
    """Everything the tests share: research dataset d + shipped curves, the daily direction dataset D, the panels."""

    def __init__(self):
        t0 = time.time()
        self.d = get_data()
        self.cu = cached_curves(self.d)
        self.dnames = np.array([ASSETS[a] for a in self.d.asset_id])
        panel = pd.read_csv(SNAP / "market_context_1d.csv", index_col=0, parse_dates=True)
        self.D = rm.build_dataset(panel=panel, data_dir=SNAP)
        self.Dnames = self.D["asset_id"].to_numpy()
        self.Ddates = self.D["date"].to_numpy().astype("datetime64[D]")
        self.ship, self.EQ = None, None
        print(f"[ctx] loaded in {time.time()-t0:.0f}s: research rows {self.d.n}, daily rows {len(self.D)}", flush=True)

    def experts(self):
        if self.ship is None:
            d, ship = load_base()
            self.ship = ship
        return self.ship


# ======================================================================================================
# Bootstrap helpers
# ======================================================================================================
def _blocks(dates):
    return dates.astype("datetime64[D]").astype(int) // 21


def auc_diff_boot(y, pa, pb, dates, n=1000, seed=0):
    """pooled paired AUC difference (a - b) with a 21-day calendar-block bootstrap."""
    blocks = _blocks(dates)
    ub = np.unique(blocks)
    order = np.argsort(blocks, kind="stable")
    bs = blocks[order]
    starts = np.searchsorted(bs, ub, "left")
    ends = np.searchsorted(bs, ub, "right")
    rng = np.random.default_rng(seed)
    ds = []
    for _ in range(n):
        pick = rng.integers(0, len(ub), len(ub))
        ii = np.concatenate([order[starts[p]:ends[p]] for p in pick])
        if y[ii].min() == y[ii].max():
            continue
        ds.append(roc_auc_score(y[ii], pa[ii]) - roc_auc_score(y[ii], pb[ii]))
    ds = np.array(ds)
    return float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))


def safe_auc(y, p):
    return float(roc_auc_score(y, p)) if len(y) > 30 and y.min() != y.max() else np.nan


def dir_summary(y, p0, p1, dates, asset, year, boot=True, n=1000):
    """dAUC (p1 - p0), CI, halves, per asset, within-asset mean AUC, accuracy long-or-flat on non-overlapping 21-bar trades vs always long."""
    r = {"n": int(len(y)), "auc0": safe_auc(y, p0), "auc1": safe_auc(y, p1)}
    r["d"] = r["auc1"] - r["auc0"]
    if boot:
        r["lo"], r["hi"] = auc_diff_boot(y, p1, p0, dates, n=n)
    r["halves"] = {h: safe_auc(y[(year >= a) & (year <= b)], p1[(year >= a) & (year <= b)]) - safe_auc(y[(year >= a) & (year <= b)], p0[(year >= a) & (year <= b)]) for h, (a, b) in HALVES.items()}
    pa, wa0, wa1 = {}, [], []
    for a in ASSETS:
        m = asset == a
        if m.sum() > 100 and y[m].min() != y[m].max():
            a0, a1 = safe_auc(y[m], p0[m]), safe_auc(y[m], p1[m])
            pa[a] = a1 - a0
            wa0.append(a0); wa1.append(a1)
    r["per_asset"] = pa
    r["assets_better"] = int(sum(v > 0 for v in pa.values()))
    r["n_assets"] = len(pa)
    r["within0"], r["within1"] = float(np.mean(wa0)), float(np.mean(wa1))
    return r


def accuracy_vs_long(y, p, asset, dates, thr=0.5):
    """Accuracy of 'long if p >= thr else flat(down)' on non-overlapping 21-bar trades (21 phases of the daily rows, per asset) vs always long."""
    acc, base, up = [], [], []
    for off in range(21):
        w = n = b = u = 0
        for a in ASSETS:
            m = np.where(asset == a)[0]
            m = m[np.argsort(dates[m], kind="stable")][off::21]
            if not len(m):
                continue
            yy = y[m]
            call = p[m] >= thr
            w += int((call == (yy > 0)).sum()); n += len(m); b += int((yy > 0).sum()); u += int(call.sum())
        if n:
            acc.append(w / n); base.append(b / n); up.append(u / n)
    return {"acc": float(np.mean(acc)), "always_long": float(np.mean(base)), "share_long_calls": float(np.mean(up))}


def rel_summary(la, lb, dates, asset, year, n=1000):
    g, lo, hi = block_bootstrap_rel(la, lb, dates, n=n)
    halves = {h: float(1 - la[(year >= a) & (year <= b)].mean() / lb[(year >= a) & (year <= b)].mean()) for h, (a, b) in HALVES.items()}
    per = {}
    for a in ASSETS:
        m = asset == a
        if m.sum() > 50:
            per[a] = float(1 - la[m].mean() / lb[m].mean())
    return dict(gain=float(g), lo=float(lo), hi=float(hi), halves=halves, per_asset=per, assets_better=int(sum(v > 0 for v in per.values())), n_assets=len(per), n=int(len(la)))


# ======================================================================================================
# D-A: the shipped context logistic with and without the features (daily rows, annual refit, 32-day embargo)
# ======================================================================================================
def _fit_logit(Xtr, atr, ytr, feats_n, C=0.02):
    return rm._RegimeLogit(["f"] * feats_n, ASSETS, C).fit(Xtr, atr, ytr)


def dir_walk(C, X_extra, years, ext=True, base=True, min_train=5000, cache=None):
    """Returns a DataFrame of the scored rows with p0 (shipped ctx) and p1 (ctx + extra) for `years`. X_extra: [n_daily_rows, k] aligned to C.D (NaN rows are dropped from BOTH models)."""
    D = C.D
    Xc = D[CTX_FEATS].to_numpy(float)
    y = D["y"].to_numpy()
    dates = D["date"].to_numpy()
    names = C.Dnames
    good = np.isfinite(X_extra).all(1)
    outs = []
    for Y in years:
        t0, t1 = np.datetime64(f"{Y}-01-01"), np.datetime64(f"{Y+1}-01-01")
        tr = np.where(dates <= t0 - EMB)[0]
        te = np.where((dates >= t0) & (dates < t1) & good)[0]
        if len(tr) < min_train or len(te) == 0:
            continue
        row = pd.DataFrame({"i": te, "date": dates[te], "asset_id": names[te], "y": y[te]})
        if base:
            p0 = cache.get(Y) if cache is not None else None
            if p0 is None:
                m0 = _fit_logit(Xc[tr], names[tr], y[tr], Xc.shape[1])
                p0 = m0.predict_proba(Xc[te], names[te])
                if cache is not None:
                    cache[Y] = p0
            row["p0"] = p0
        if ext:
            trg = tr                                                                 # NaN extra features are mapped to the median by the transform (as every other input)
            X1tr = np.hstack([Xc[trg], X_extra[trg]])
            m1 = _fit_logit(X1tr, names[trg], y[trg], X1tr.shape[1])
            row["p1"] = m1.predict_proba(np.hstack([Xc[te], X_extra[te]]), names[te])
        outs.append(row)
    return pd.concat(outs, ignore_index=True)


def run_DA(C, spec, years, nulls=0, canary=True, boot_n=1000, seed=11, verbose=True):
    """The full D-A test for a feature spec. Returns a result dict (pass conditions included)."""
    tab = spec.table()
    X = tab.attach(C.Dnames, C.Ddates)[:, :len(spec.names)]
    cache = {}
    t0 = time.time()
    T = dir_walk(C, X, years, cache=cache)
    y, p0, p1 = T["y"].to_numpy(), T["p0"].to_numpy(), T["p1"].to_numpy()
    dates, asset = T["date"].to_numpy().astype("datetime64[D]"), T["asset_id"].to_numpy()
    year = dates.astype("datetime64[Y]").astype(int) + 1970
    res = {"test": "D-A", "years": [years[0], years[-1]], **dir_summary(y, p0, p1, dates, asset, year, n=boot_n)}
    res["acc_base"] = accuracy_vs_long(y, p0, asset, dates)
    res["acc_ext"] = accuracy_vs_long(y, p1, asset, dates)
    if verbose:
        print(f"[D-A] {spec.name}: n={res['n']}  AUC ctx {res['auc0']:.4f} -> +feat {res['auc1']:.4f}  dAUC {res['d']:+.4f} [{res['lo']:+.4f},{res['hi']:+.4f}]  halves "
              + ", ".join(f"{k} {v:+.4f}" for k, v in res["halves"].items()) + f"  assets better {res['assets_better']}/{res['n_assets']}  within-asset AUC {res['within0']:.4f} -> {res['within1']:.4f}  ({time.time()-t0:.0f}s)", flush=True)
        print(f"      accuracy (long-or-flat call, non-overlapping 21-bar trades): ctx {100*res['acc_base']['acc']:.1f}% (long calls {100*res['acc_base']['share_long_calls']:.0f}%), +feat {100*res['acc_ext']['acc']:.1f}% (long calls {100*res['acc_ext']['share_long_calls']:.0f}%), always long {100*res['acc_base']['always_long']:.1f}%", flush=True)
    if canary:
        Xl = spec.table(shift=-21).attach(C.Dnames, C.Ddates)[:, :len(spec.names)]
        Tl = dir_walk(C, Xl, years, base=False)
        m = T.merge(Tl[["i", "p1"]].rename(columns={"p1": "pl"}), on="i")
        res["canary_dAUC"] = float(safe_auc(m["y"].to_numpy(), m["pl"].to_numpy()) - safe_auc(m["y"].to_numpy(), m["p0"].to_numpy()))
        if verbose:
            print(f"      canary (features 21 rows in the FUTURE): dAUC {res['canary_dAUC']:+.4f}", flush=True)
    if nulls:
        rng = np.random.default_rng(seed)
        draws = [spec.roll_draw(rng) for _ in range(nulls)]

        def one(rl):
            with threadpool_limits(1):
                Xn = spec.table(roll=rl).attach(C.Dnames, C.Ddates)[:, :len(spec.names)]
                Tn = dir_walk(C, Xn, years, base=False)
                mm_ = T[["i", "y", "p0"]].merge(Tn[["i", "p1"]], on="i")
                return safe_auc(mm_["y"].to_numpy(), mm_["p1"].to_numpy()) - safe_auc(mm_["y"].to_numpy(), mm_["p0"].to_numpy())
        from joblib import Parallel, delayed
        vals = Parallel(n_jobs=6, backend="threading")(delayed(one)(rl) for rl in draws)
        res["null"] = {"n": len(vals), "mean": float(np.mean(vals)), "p95": float(np.percentile(vals, 95)), "max": float(np.max(vals)), "vals": [float(v) for v in vals]}
        if verbose:
            print(f"      rolled-feature nulls ({len(vals)}): mean {res['null']['mean']:+.4f} p95 {res['null']['p95']:+.4f} max {res['null']['max']:+.4f}  ({time.time()-t0:.0f}s)", flush=True)
    return res


def cond_DA(res, minimum=0.004, leak=None):
    c = {f"dAUC>={minimum}": res["d"] >= minimum, "CI>0": res["lo"] > 0, "both halves>0": all(v > 0 for v in res["halves"].values()), "assets>=6": res["assets_better"] >= 6,
         "within-asset AUC>0.5 and above ctx": (res["within1"] > 0.5 and res["within1"] > res["within0"])}
    if "null" in res:
        c["above null p95"] = res["d"] > res["null"]["p95"]
    if leak is not None:
        c["positive-control leak flagged (dAUC>=+0.002, half the minimum)"] = leak >= 0.002
    return {k: bool(v) for k, v in c.items()}


# ======================================================================================================
# R2: HAR volatility expert with the features -> MoE x exp(delta log scale)
# ======================================================================================================
def har_logscales(C, X_extra, years, X_cache=None):
    d = C.d
    good = np.isfinite(X_extra).all(1)
    base = d.har_raw.astype(np.float64)
    ls0 = np.full(d.n, np.nan)
    ls1 = np.full(d.n, np.nan)
    for Y in years:
        cutoff = np.datetime64(f"{Y}-01-01") - EMB
        tr = np.where((d.date < cutoff) & d.known)[0]
        te = np.where((d.year == Y))[0]
        if len(tr) < 600 or len(te) == 0:
            continue
        if X_cache is not None and Y in X_cache:
            ls0[te] = X_cache[Y]
        else:
            m0 = mm.HarVol(HAR_LAM).fit(base[tr], d.rv_over_s[tr], d.y[tr])
            ls0[te] = m0.log_scale(base[te])
            if X_cache is not None:
                X_cache[Y] = ls0[te]
        if X_extra is not None:
            Xa = np.column_stack([base, X_extra])
            m1 = mm.HarVol(HAR_LAM).fit(Xa[tr], d.rv_over_s[tr], d.y[tr])
            ls1[te] = m1.log_scale(Xa[te])
    ls1[~good] = np.nan
    ls0_ = ls0.copy()
    return ls0_, ls1


def pin21(cur, y):
    return pinball_np(cur, y)[:, 3]


def run_R2(C, spec, years, nulls=0, canary=True, boot_n=1000, seed=22, verbose=True):
    d, moe = C.d, C.cu["moe"]
    tab = spec.table()
    X = tab.attach(C.dnames, d.date)[:, :len(spec.names)]
    t0 = time.time()
    cache = {}
    ls0, ls1 = har_logscales(C, X, years, cache)
    sel = np.where(np.isin(d.year, years) & d.known & np.isfinite(moe).all((1, 2)) & np.isfinite(ls0) & np.isfinite(ls1))[0]
    y = d.y[sel]
    base_curve = moe[sel]
    band = base_curve * np.exp(ls1[sel] - ls0[sel])[:, None, None]
    lb, le = pin21(base_curve, y), pin21(band, y)
    dates, asset, year = d.date[sel], C.dnames[sel], d.year[sel]
    res = {"test": "R2", "n": int(len(sel)), "pin_moe": float(lb.mean()), "pin_band": float(le.mean()), **{"gain": None}}
    r = rel_summary(le, lb, dates, asset, year, n=boot_n)
    res.update(r)
    # R1' (HAR ext vs base) for information
    m_h = mm.HarVol  # noqa
    if verbose:
        print(f"[R2] {spec.name}: n={res['n']} MoE {res['pin_moe']:.4f} -> MoE*exp(delta) {res['pin_band']:.4f}  gain {100*r['gain']:+.3f}% [{100*r['lo']:+.3f},{100*r['hi']:+.3f}]  halves "
              + ", ".join(f"{k} {100*v:+.2f}%" for k, v in r["halves"].items()) + f"  assets better {r['assets_better']}/{r['n_assets']}  ({time.time()-t0:.0f}s)", flush=True)
    cov = lambda c: (float(((y[:, 3] >= c[:, 3, 0]) & (y[:, 3] <= c[:, 3, 18])).mean()), float(((y[:, 3] >= c[:, 3, 4]) & (y[:, 3] <= c[:, 3, 14])).mean()))
    res["cov90_50_moe"], res["cov90_50_band"] = cov(base_curve), cov(band)
    if canary:
        Xl = spec.table(shift=-21).attach(C.dnames, d.date)[:, :len(spec.names)]
        _, ll = har_logscales(C, Xl, years, cache)
        s2 = sel[np.isfinite(ll[sel])]
        gl = 1 - pin21(moe[s2] * np.exp(ll[s2] - ls0[s2])[:, None, None], d.y[s2]).mean() / pin21(moe[s2], d.y[s2]).mean()
        res["canary_gain"] = float(gl)
        if verbose:
            print(f"     canary (features 21 rows in the FUTURE): gain {100*gl:+.3f}%", flush=True)
    if nulls:
        rng = np.random.default_rng(seed)
        draws = [spec.roll_draw(rng) for _ in range(nulls)]

        def one(rl):
            with threadpool_limits(1):
                Xn = spec.table(roll=rl).attach(C.dnames, d.date)[:, :len(spec.names)]
                _, ln = har_logscales(C, Xn, years, cache)
                s2 = sel[np.isfinite(ln[sel])]
                return float(1 - pin21(moe[s2] * np.exp(ln[s2] - ls0[s2])[:, None, None], d.y[s2]).mean() / pin21(moe[s2], d.y[s2]).mean())
        from joblib import Parallel, delayed
        vals = Parallel(n_jobs=6, backend="threading")(delayed(one)(rl) for rl in draws)
        res["null"] = {"n": len(vals), "mean": float(np.mean(vals)), "p95": float(np.percentile(vals, 95)), "max": float(np.max(vals)), "vals": [float(v) for v in vals]}
        if verbose:
            print(f"     rolled-feature nulls ({len(vals)}): mean {100*res['null']['mean']:+.3f}% p95 {100*res['null']['p95']:+.3f}% max {100*res['null']['max']:+.3f}%  ({time.time()-t0:.0f}s)", flush=True)
    return res


def cond_range(res, minimum=0.005, leak=None):
    c = {f"gain>={100*minimum:.1f}%": res["gain"] >= minimum, "CI>0": res["lo"] > 0, "both halves>0": all(v > 0 for v in res["halves"].values()), "assets>=6": res["assets_better"] >= 6}
    if "null" in res:
        c["above null p95"] = res["gain"] > res["null"]["p95"]
    if leak is not None:
        c["positive-control leak flagged (gain>=+0.25%, half the minimum)"] = leak >= 0.0025
    return {k: bool(v) for k, v in c.items()}


# ======================================================================================================
# R3: the shipped gate with extra inputs
# ======================================================================================================
def gate_walk_x(C, curves, names, years, extra=None, l2=0.03, seed=0, first_oos=2008, half_life=3.0):
    """exo_common.gate_walk (the shipped protocol) with optional extra gate inputs [n, k] appended to the 8 shipped regime inputs (NaN -> 0)."""
    d = C.d
    out = np.full((d.n, 4, mm.NT), np.nan, dtype=np.float32)
    EQ = np.stack([curves[n] for n in names], 1)
    finite = np.isfinite(EQ).all((1, 2, 3))
    ex = None if extra is None else np.nan_to_num(extra, nan=0.0).astype(np.float32)

    def gf(rows):
        g = gate_feats(d, rows)
        return g if ex is None else np.column_stack([g, ex[rows]]).astype(np.float32)
    for Y in years:
        cutoff = np.datetime64(f"{Y}-01-01") - EMB
        tr = np.where(finite & d.known & (d.year >= first_oos) & (d.date < cutoff))[0]
        te = np.where((d.year == Y) & finite)[0]
        if len(tr) < 800 or len(te) == 0:
            continue
        age = (np.datetime64(f"{Y}-01-01") - d.date[tr]).astype(float) / 365.25
        rw = 0.5 ** (age / half_life)
        gate = mm.fit_gate(gf(tr), EQ[tr], d.y[tr], row_w=rw, l2=l2, seed=seed)
        g = mm.gate_weights(gate, gf(te))
        out[te] = np.einsum("qe,qeht->qht", g, EQ[te])
    return out


def run_R3(C, spec, years, nulls=0, canary=True, boot_n=1000, seed=33, verbose=True, ref_cache=None):
    d = C.d
    curves = C.experts()
    names = list(SHIP_EXPERTS)
    t0 = time.time()
    ref = ref_cache if ref_cache is not None else gate_walk_x(C, curves, names, years)
    gcols = [spec.names.__len__() + i for i in range(len(spec.gate_names))]
    tab = spec.table()
    A = tab.attach(C.dnames, d.date)
    ext = gate_walk_x(C, curves, names, years, extra=A[:, gcols])
    sel = np.where(np.isin(d.year, years) & d.known & np.isfinite(ref).all((1, 2)) & np.isfinite(ext).all((1, 2)) & np.isfinite(A[:, gcols]).all(1))[0]
    y = d.y[sel]
    lb, le = pin21(ref[sel], y), pin21(ext[sel], y)
    r = rel_summary(le, lb, d.date[sel], C.dnames[sel], d.year[sel], n=boot_n)
    res = {"test": "R3", "n": int(len(sel)), "pin_ref": float(lb.mean()), "pin_ext": float(le.mean()), **r}
    if verbose:
        print(f"[R3] {spec.name}: n={res['n']} shipped gate {res['pin_ref']:.4f} -> gate+features {res['pin_ext']:.4f}  gain {100*r['gain']:+.3f}% [{100*r['lo']:+.3f},{100*r['hi']:+.3f}]  halves "
              + ", ".join(f"{k} {100*v:+.2f}%" for k, v in r["halves"].items()) + f"  assets better {r['assets_better']}/{r['n_assets']}  ({time.time()-t0:.0f}s)", flush=True)
    if canary:
        Al = spec.table(shift=-21).attach(C.dnames, d.date)
        gl = gate_walk_x(C, curves, names, years, extra=Al[:, gcols])
        s2 = sel[np.isfinite(gl[sel]).all((1, 2))]
        res["canary_gain"] = float(1 - pin21(gl[s2], d.y[s2]).mean() / pin21(ref[s2], d.y[s2]).mean())
        if verbose:
            print(f"     canary (gate inputs 21 rows in the FUTURE): gain {100*res['canary_gain']:+.3f}%", flush=True)
    if nulls:
        rng = np.random.default_rng(seed)
        draws = [spec.roll_draw(rng) for _ in range(nulls)]

        def one(rl):
            with threadpool_limits(1):
                torch.set_num_threads(1)
                An = spec.table(roll=rl).attach(C.dnames, d.date)
                gn = gate_walk_x(C, curves, names, years, extra=An[:, gcols])
                s2 = sel[np.isfinite(gn[sel]).all((1, 2))]
                return float(1 - pin21(gn[s2], d.y[s2]).mean() / pin21(ref[s2], d.y[s2]).mean())
        from joblib import Parallel, delayed
        vals = Parallel(n_jobs=6, backend="threading")(delayed(one)(rl) for rl in draws)
        res["null"] = {"n": len(vals), "mean": float(np.mean(vals)), "p95": float(np.percentile(vals, 95)), "max": float(np.max(vals)), "vals": [float(v) for v in vals]}
        if verbose:
            print(f"     rolled-feature nulls ({len(vals)}): mean {100*res['null']['mean']:+.3f}% p95 {100*res['null']['p95']:+.3f}% max {100*res['null']['max']:+.3f}%  ({time.time()-t0:.0f}s)", flush=True)
    return res, ref


def jsave(obj, path):
    jdump(obj, path)


# ======================================================================================================
# G: crash gauge. Event = the asset's forward-21-bar worst close (raw log return) is in the asset's own worst decile (threshold from training rows only).
# ======================================================================================================
def mae_raw(d):
    assert np.nanmax(np.abs(d.ypath[:, 20] - d.y[:, 3])[np.isfinite(d.y[:, 3])]) < 1e-5
    return np.nanmin(d.ypath, axis=1) * d.s


def g_walk(C, Xb, Xe, years, q=0.10, min_rows=150, base=True):
    """Annual walk-forward of the crash gauge on the research rows. Xb: trailing-vol (or vol+ctx) inputs [n, kb]; Xe: extra [n, ke] (None -> only the base model)."""
    d = C.d
    mae = mae_raw(d)
    names = C.dnames
    outs = []
    for Y in years:
        cutoff = np.datetime64(f"{Y}-01-01") - EMB
        trm = (d.date < cutoff) & d.known & np.isfinite(mae)
        thr = {}
        for a in ASSETS:
            m = trm & (names == a)
            if m.sum() >= min_rows:
                thr[a] = np.quantile(mae[m], q)
        if not thr:
            continue
        elig = np.array([a in thr for a in names])
        tr = np.where(trm & elig)[0]
        good = np.isfinite(Xb).all(1) if Xe is None else (np.isfinite(Xb).all(1) & np.isfinite(Xe).all(1))
        te = np.where((d.year == Y) & d.known & np.isfinite(mae) & elig & good)[0]
        if len(tr) < 1500 or len(te) == 0:
            continue
        th = np.array([thr.get(a, np.nan) for a in names])
        ev = (mae <= th).astype(int)
        row = pd.DataFrame({"i": te, "date": d.date[te], "asset_id": names[te], "y": ev[te]})
        if base:
            m0 = rm._RegimeLogit(["f"] * Xb.shape[1], ASSETS, 0.02).fit(Xb[tr], names[tr], ev[tr])
            row["p0"] = m0.predict_proba(Xb[te], names[te])
        if Xe is not None:
            X1 = np.hstack([Xb, Xe])
            m1 = rm._RegimeLogit(["f"] * X1.shape[1], ASSETS, 0.02).fit(X1[tr], names[tr], ev[tr])
            row["p1"] = m1.predict_proba(X1[te], names[te])
        outs.append(row)
    return pd.concat(outs, ignore_index=True)


def _g_inputs(C, with_ctx):
    d = C.d
    qn = list(d.qnames)
    cols = VOL_BASE + (CTX12 if with_ctx else [])
    Xb = np.column_stack([d.qfeat[:, [qn.index(c) for c in cols]].astype(float), np.log(d.s)])
    return Xb


def run_G(C, spec, years, with_ctx=False, nulls=0, canary=True, boot_n=1000, seed=44, verbose=True, label="G1"):
    d = C.d
    Xb = _g_inputs(C, with_ctx)
    nf = len(spec.names)
    X = spec.table().attach(C.dnames, d.date)[:, :nf]
    t0 = time.time()
    T = g_walk(C, Xb, X, years)
    y, p0, p1 = T["y"].to_numpy(), T["p0"].to_numpy(), T["p1"].to_numpy()
    dates, asset = T["date"].to_numpy().astype("datetime64[D]"), T["asset_id"].to_numpy()
    year = dates.astype("datetime64[Y]").astype(int) + 1970
    res = {"test": label, "years": [years[0], years[-1]], "event_rate": float(y.mean()), **dir_summary(y, p0, p1, dates, asset, year, n=boot_n)}
    top = lambda p: float(y[p >= np.quantile(p, 0.9)].sum() / max(y.sum(), 1))
    res["recall_top10pct_base"], res["recall_top10pct_ext"] = top(p0), top(p1)
    if verbose:
        print(f"[{label}] {spec.name}: n={res['n']} event rate {100*res['event_rate']:.1f}%  AUC vol-only {res['auc0']:.4f} -> +feat {res['auc1']:.4f}  dAUC {res['d']:+.4f} [{res['lo']:+.4f},{res['hi']:+.4f}]  halves "
              + ", ".join(f"{k} {v:+.4f}" for k, v in res["halves"].items()) + f"  assets better {res['assets_better']}/{res['n_assets']}  recall of worst decile in top-10% scores {100*res['recall_top10pct_base']:.1f}% -> {100*res['recall_top10pct_ext']:.1f}%  ({time.time()-t0:.0f}s)", flush=True)
    # single-feature AUCs (descriptive)
    res["feature_auc"] = {}
    full = T[["i"]].copy()
    for j, nme in enumerate(spec.names):
        v = X[T["i"].to_numpy(), j]
        res["feature_auc"][nme] = safe_auc(y, v)
    res["feature_auc"]["log_s (trailing vol)"] = safe_auc(y, Xb[T["i"].to_numpy(), -1])
    if verbose:
        print("      single-feature AUC for the event:", ", ".join(f"{k} {v:.3f}" for k, v in res["feature_auc"].items()), flush=True)
    if canary:
        Xl = spec.table(shift=-21).attach(C.dnames, d.date)[:, :nf]
        Tl = g_walk(C, Xb, Xl, years, base=False)
        m = T.merge(Tl[["i", "p1"]].rename(columns={"p1": "pl"}), on="i")
        res["canary_dAUC"] = float(safe_auc(m["y"].to_numpy(), m["pl"].to_numpy()) - safe_auc(m["y"].to_numpy(), m["p0"].to_numpy()))
        if verbose:
            print(f"      canary (features 21 rows in the FUTURE): dAUC {res['canary_dAUC']:+.4f}", flush=True)
    if nulls:
        rng = np.random.default_rng(seed)
        draws = [spec.roll_draw(rng) for _ in range(nulls)]

        def one(rl):
            with threadpool_limits(1):
                Xn = spec.table(roll=rl).attach(C.dnames, d.date)[:, :nf]
                Tn = g_walk(C, Xb, Xn, years, base=False)
                mm_ = T[["i", "y", "p0"]].merge(Tn[["i", "p1"]], on="i")
                return safe_auc(mm_["y"].to_numpy(), mm_["p1"].to_numpy()) - safe_auc(mm_["y"].to_numpy(), mm_["p0"].to_numpy())
        from joblib import Parallel, delayed
        vals = Parallel(n_jobs=6, backend="threading")(delayed(one)(rl) for rl in draws)
        res["null"] = {"n": len(vals), "mean": float(np.mean(vals)), "p95": float(np.percentile(vals, 95)), "max": float(np.max(vals)), "vals": [float(v) for v in vals]}
        if verbose:
            print(f"      rolled-feature nulls ({len(vals)}): mean {res['null']['mean']:+.4f} p95 {res['null']['p95']:+.4f} max {res['null']['max']:+.4f}  ({time.time()-t0:.0f}s)", flush=True)
    return res


# ======================================================================================================
# Driver: all primary tests of an idea, conditions and verdict
# ======================================================================================================
def french_leak():
    """POSITIVE CONTROL columns for the common (French) specs: the equal-weighted industry index's NEXT 21 days: return, log realised vol, worst cumulative return (future information on purpose)."""
    R = french_returns()
    ew = R.mean(1).fillna(0.0).to_numpy()
    return _leak_cols(ew, R.index)


def _leak_cols(x, index, s=None):
    """Next-21-day (t+1..t+21) log return, log realised volatility and worst close of the series x; in units of the causal scale s_t when s is given (the model targets are in those units)."""
    n = len(x)
    fr = np.full(n, np.nan); rv = np.full(n, np.nan); mae = np.full(n, np.nan)
    for t in range(n - 21):
        seg = x[t + 1:t + 22]
        sc = 1.0 if s is None else s[t]
        fr[t] = seg.sum() / sc
        rv[t] = np.log((np.sqrt(np.mean(seg ** 2)) + 1e-9) / sc)
        mae[t] = np.cumsum(seg).min() / sc
    return pd.DataFrame({"fut_ret21": fr, "fut_rv21": rv, "fut_mae21": mae}, index=index)


def own_leak(panel):
    return _leak_cols(np.asarray(panel.lr, float), pd.DatetimeIndex(panel.dates), s=np.asarray(panel.s, float))


LEAK = ["fut_ret21", "fut_rv21", "fut_mae21"]


def leak_spec(spec):
    """Positive control for EVERY idea: the asset's own next 21 days (own-asset future information), appended where the idea's features would go."""
    return Spec(spec.name + "_LEAK", "own", LEAK, LEAK, own_leak)


def run_idea(spec, tag, tests, mode, nulls=NNULL, extra_tests=None):
    """mode 'dev' (bug check, no nulls) or 'confirm' (frozen run). Returns the result dict (also saved to _work/exotic/<tag>_<mode>.json)."""
    C = Ctx()
    yd, yr = (DEV_DIR, DEV_RNG) if mode == "dev" else (CONF, CONF)
    nn = 0 if mode == "dev" else nulls
    R = {"tag": tag, "mode": mode, "years_direction": [yd[0], yd[-1]], "years_range": [yr[0], yr[-1]], "tests": {}, "conditions": {}, "leak_control": {}}
    primary = []
    LS = leak_spec(spec)
    print(f"[positive control] each primary test is also run with the idea's features replaced by the asset's OWN next 21 days (return, realised vol, worst close): it must be flagged", flush=True)
    if "DA" in tests:
        R["tests"]["D-A"] = r = run_DA(C, spec, yd, nulls=nn)
        lk = run_DA(C, LS, yd, nulls=0, canary=False, verbose=False)
        R["leak_control"] = {"D-A": lk["d"]}
        print(f"      positive control D-A (future market return/vol/worst close as features): dAUC {lk['d']:+.4f}", flush=True)
        R["conditions"]["D-A"] = cond_DA(r, leak=lk["d"]); primary.append("D-A")
    if "G1" in tests:
        R["tests"]["G1"] = r = run_G(C, spec, yr, with_ctx=False, nulls=nn, label="G1")
        c = {f"dAUC>=0.01": r["d"] >= 0.01, "CI>0": r["lo"] > 0, "both halves>0": all(v > 0 for v in r["halves"].values()), "assets>=6": r["assets_better"] >= 6}
        if "null" in r:
            c["above null p95"] = r["d"] > r["null"]["p95"]
        lk = run_G(C, LS, yr, with_ctx=False, nulls=0, canary=False, verbose=False, label="G1leak")
        R["leak_control"]["G1"] = lk["d"]
        print(f"      positive control G1: dAUC {lk['d']:+.4f}", flush=True)
        c["positive-control leak flagged (dAUC>=+0.005, half the minimum)"] = lk["d"] >= 0.005
        R["conditions"]["G1"] = {k: bool(v) for k, v in c.items()}; primary.append("G1")
    if "G2" in tests:
        R["tests"]["G2"] = run_G(C, spec, yr, with_ctx=True, nulls=0, canary=False, label="G2")
    if "R2" in tests:
        R["tests"]["R2"] = r = run_R2(C, spec, yr, nulls=nn)
        lk = run_R2(C, LS, yr, nulls=0, canary=False, verbose=False)
        R.setdefault("leak_control", {})["R2"] = lk["gain"]
        print(f"      positive control R2: gain {100*lk['gain']:+.3f}%", flush=True)
        R["conditions"]["R2"] = cond_range(r, leak=lk["gain"]); primary.append("R2")
    if "R3" in tests:
        r, _ = run_R3(C, spec, yr, nulls=min(nn, 10))
        R["tests"]["R3"] = r
        lk, _ = run_R3(C, LS, yr, nulls=0, canary=False, verbose=False, ref_cache=_)
        R.setdefault("leak_control", {})["R3"] = lk["gain"]
        print(f"      positive control R3: gain {100*lk['gain']:+.3f}%", flush=True)
        R["conditions"]["R3"] = cond_range(r, leak=lk["gain"])          # REPORTED ONLY (amendment: the shipped gate cannot exploit even oracle information, see RESULTS.md)
    for k in primary:
        print(f"conditions {k}: {R['conditions'][k]}", flush=True)
    R["passed"] = [k for k in primary if all(R["conditions"][k].values())]
    best = {k: (R["tests"][k].get("d") if k in ("D-A", "G1") else R["tests"][k].get("gain")) for k in primary}
    mins = {"D-A": 0.004, "G1": 0.01, "R2": 0.005, "R3": 0.005}
    R["verdict"] = "PASS" if R["passed"] else ("INCONCLUSIVE" if any(best[k] is not None and best[k] >= mins[k] for k in primary) else "FAIL")
    print("VERDICT:", R["verdict"], "passed tests:", R["passed"], flush=True)
    jdump(R, EXWORK / f"{tag}_{mode}.json")
    return R
