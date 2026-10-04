# Research script (2026-10-03 exotic round 3, lane B): shared helpers for ideas 15 and 16 (paired bootstrap tables, shipped-context direction test with
# within-asset AUC and accuracy vs always long, rolled nulls, row end dates). Built on exo_common.py. Pure Python, GPU allowed, no shipped file modified.
import os
_NT = os.environ.get("R3B_THREADS", "6")
os.environ["OMP_NUM_THREADS"] = _NT; os.environ["MKL_NUM_THREADS"] = _NT; os.environ["OPENBLAS_NUM_THREADS"] = _NT
from exo_common import *          # noqa: F401,F403  (np, pd, torch, md, mm, mp, mt, Data, pinball_np, coverage, gate_walk, EXWORK, CONF_YEARS, HALVES, ...)
torch.set_num_threads(int(_NT))
from sklearn.metrics import roc_auc_score
from core import regime_model as rm, market_context as mc
from core.timesfm_backtest import ASSETS as RM_ASSETS

NAMES = md.ASSETS
HORIZON = 21


# ======================================================================================================
# Rows: true end date of every query's 21-bar outcome (calendar date of bar t+21)
# ======================================================================================================
def row_end_dates(d, panels):
    end = np.full(d.n, np.datetime64("2262-01-01"), dtype="datetime64[D]")
    for ai, a in enumerate(NAMES):
        p = panels[a]
        sel = np.where(d.asset_id == ai)[0]
        t = d.t_idx[sel].astype(int) + HORIZON
        ok = t < p.n
        dates = p.dates.values.astype("datetime64[D]")
        end[sel[ok]] = dates[t[ok]]
    return end


def train_rows(d, qend, Y):
    """Rows usable for fitting year Y: outcome known AND its true end date strictly before Jan-1 of Y."""
    return np.where(d.known & (qend < np.datetime64(f"{Y}-01-01")))[0]


# ======================================================================================================
# Block bootstrap tables
# ======================================================================================================
def rel_table(l_new, l_ref, d, sel, n_boot=1000, tag=""):
    """1 - mean(l_new)/mean(l_ref) over rows `sel` with a 21-day block bootstrap, halves and per-asset gains."""
    g, lo, hi = block_bootstrap_rel(l_new[sel], l_ref[sel], d.date[sel], n=n_boot)
    out = {"gain": float(g), "lo": float(lo), "hi": float(hi), "n": int(sel.sum()), "halves": {}, "per_asset": {}}
    for hn, (a, b) in HALVES.items():
        s2 = sel & (d.year >= a) & (d.year <= b)
        if s2.sum() > 100:
            out["halves"][hn] = float(1 - l_new[s2].mean() / l_ref[s2].mean())
    for ai, an in enumerate(NAMES):
        s2 = sel & (d.asset_id == ai)
        if s2.sum() > 50:
            out["per_asset"][an] = float(1 - l_new[s2].mean() / l_ref[s2].mean())
    out["assets_better"] = int(sum(v > 0 for v in out["per_asset"].values()))
    out["n_assets"] = len(out["per_asset"])
    return out


def fmt_rel(c):
    return (f"{100*c['gain']:+.2f}% [{100*c['lo']:+.2f}, {100*c['hi']:+.2f}] halves "
            + "/".join(f"{100*v:+.2f}" for v in c["halves"].values()) + f"  assets {c['assets_better']}/{c['n_assets']}  n={c['n']}")


def rule_ok(c, minimum, null_p95=None, require_null=True):
    """The common pass rule on a rel_table dict (null_p95: 95th percentile of the rolled-null gains)."""
    ok = (c["gain"] >= minimum and c["lo"] > 0 and len(c["halves"]) == 2 and all(v > 0 for v in c["halves"].values()) and c["assets_better"] >= 6)
    if require_null:
        ok = ok and null_p95 is not None and c["gain"] > null_p95
    return bool(ok)


# ======================================================================================================
# Rolled null: circular shift of the rows of every asset by a random lag (same autocorrelation, no alignment with the outcome)
# ======================================================================================================
def roll_index(d, rng, min_lag=400):
    """ridx[i] = row index whose inputs replace row i's (same asset, circular shift of the date-ordered rows by a random lag >= min_lag and <= n - min_lag)."""
    ridx = np.arange(d.n)
    for ai in range(len(NAMES)):
        rows = np.where(d.asset_id == ai)[0]
        rows = rows[np.argsort(d.date[rows], kind="stable")]
        n = len(rows)
        if n < 2 * min_lag + 10:
            lag = max(1, n // 2)
        else:
            lag = int(rng.integers(min_lag, n - min_lag))
        ridx[rows] = np.roll(rows, lag)
    return ridx


# ======================================================================================================
# Direction against the shipped market-context logistic (snapshot closes + snapshot context file), with within-asset AUC and accuracy vs always long
# ======================================================================================================
_CTXD = {}


def ctx_dataset():
    if "D" not in _CTXD:
        panel = pd.read_csv(SNAP / "market_context_1d.csv", index_col=0, parse_dates=True)
        _CTXD["D"] = rm.build_dataset(panel=panel, data_dir=SNAP)
    return _CTXD["D"]


def ctx_walk(M, feats, first=2016, C=0.02):
    out = []
    for Y in range(first, int(M["date"].dt.year.max()) + 1):
        t0, t1 = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y+1}-01-01")
        tr = M[M["date"] <= t0 - pd.Timedelta(days=rm.EMBARGO_DAYS)]
        te = M[(M["date"] >= t0) & (M["date"] < t1)]
        if len(tr) < 3000 or te.empty:
            continue
        m = rm._RegimeLogit(feats, RM_ASSETS, C).fit(tr[feats].values, tr["asset_id"].values, tr["y"].values)
        out.append(te[["date", "asset_id", "y", "fwd"]].assign(p=m.predict_proba(te[feats].values, te["asset_id"].values)))
    return pd.concat(out, ignore_index=True)


def _merge_signal(d, sig_cols):
    """Context dataset rows joined to the research query rows; sig_cols: {name: array [n]} signals aligned to d."""
    D = ctx_dataset()
    S = pd.DataFrame({"date": pd.to_datetime(d.date.astype("datetime64[D]")), "asset_id": [NAMES[a] for a in d.asset_id]})
    for k, v in sig_cols.items():
        S[k] = v
    M = D.merge(S, on=["date", "asset_id"], how="inner").dropna(subset=list(sig_cols)).reset_index(drop=True)
    return M


def within_asset_auc(m, col):
    a = []
    for _, g in m.groupby("asset_id"):
        if g.y.nunique() > 1 and len(g) > 100:
            a.append(roc_auc_score(g.y, g[col]))
    return float(np.mean(a)), len(a)


def acc_vs_long(m, col, thr=0.5):
    """Accuracy of the call (p > thr) on non-overlapping 21-bar trades (every 11th query row per asset, 11 phases averaged) vs always long."""
    accs, bases = [], []
    for off in range(11):
        w = n = b = 0
        for _, g in m.sort_values("date").groupby("asset_id"):
            r = g.iloc[off::11]
            if not len(r):
                continue
            w += int(((r[col] > thr).astype(int) == r.y).sum()); n += len(r); b += int(r.y.sum())
        if n:
            accs.append(w / n); bases.append(b / n)
    return float(np.mean(accs)), float(np.mean(bases))


def _auc_boot(m, ca, cb, n_boot=400, seed=0):
    y = m.y.values
    pa, pb = m[ca].values, m[cb].values
    blocks = m["date"].map(pd.Timestamp.toordinal).values // 21
    ub = np.unique(blocks)
    idx = {u: np.where(blocks == u)[0] for u in ub}
    rng = np.random.default_rng(seed)
    ds_ = []
    for _ in range(n_boot):
        ii = np.concatenate([idx[u] for u in rng.choice(ub, len(ub))])
        if y[ii].min() == y[ii].max():
            continue
        ds_.append(roc_auc_score(y[ii], pa[ii]) - roc_auc_score(y[ii], pb[ii]))
    ds_ = np.array(ds_)
    return float(np.percentile(ds_, 2.5)), float(np.percentile(ds_, 97.5))


def ctx_base(d, years=CONF_YEARS, extra_feats=()):
    """The shipped context logistic on the research query rows (computed once; reused by every replicate)."""
    M0 = _merge_signal(d, {"_one": np.zeros(d.n)})
    feats0 = list(mc.FEATURES) + list(extra_feats)
    out0 = ctx_walk(M0, feats0, first=years[0])
    return M0, out0


def dir_increment(d, sig, base=None, years=CONF_YEARS, boot=True, label="sig"):
    """Shipped context logistic vs the same plus the signal `sig` ([n], any real number, NaN rows dropped): dAUC (+CI), halves, within-asset AUC, accuracy vs always long.
    Both models are fit on the SAME rows. base = (M0, out0) of ctx_base is NOT reused for the extended model (its rows must match), only the baseline is recomputed on the merged rows."""
    M = _merge_signal(d, {"sigx": sig})
    feats0 = list(mc.FEATURES)
    out0 = ctx_walk(M, feats0, first=years[0])
    out1 = ctx_walk(M, feats0 + ["sigx"], first=years[0])
    m = out0.rename(columns={"p": "p0"}).merge(out1[["date", "asset_id", "p"]].rename(columns={"p": "p1"}), on=["date", "asset_id"])
    m = m.merge(M[["date", "asset_id", "sigx"]], on=["date", "asset_id"])
    yr = m["date"].dt.year
    r = {"AUC_base": float(roc_auc_score(m.y, m.p0)), "AUC_new": float(roc_auc_score(m.y, m.p1)), "n": int(len(m))}
    r["dAUC"] = r["AUC_new"] - r["AUC_base"]
    for hn, (a, b) in HALVES.items():
        s2 = (yr >= a) & (yr <= b)
        r[hn] = float(roc_auc_score(m.y[s2], m.p1[s2]) - roc_auc_score(m.y[s2], m.p0[s2]))
    if boot:
        r["lo"], r["hi"] = _auc_boot(m, "p1", "p0")
    r["wa_base"], r["n_assets"] = within_asset_auc(m, "p0")
    r["wa_new"], _ = within_asset_auc(m, "p1")
    pa = {}
    for an, g in m.groupby("asset_id"):
        if g.y.nunique() > 1 and len(g) > 100:
            pa[an] = float(roc_auc_score(g.y, g.p1) - roc_auc_score(g.y, g.p0))
    r["per_asset_dauc"] = pa
    r["assets_better"] = int(sum(v > 0 for v in pa.values()))
    r["acc_base"], r["acc_long"] = acc_vs_long(m, "p0")
    r["acc_new"], _ = acc_vs_long(m, "p1")
    r["signal_auc"] = float(roc_auc_score(m.y, m["sigx"]))
    r["signal_wa_auc"], _ = within_asset_auc(m, "sigx")
    return r


def dir_pass(r, null_p95=None, minimum=0.004):
    return bool(r["dAUC"] >= minimum and r.get("lo", -1) > 0 and all(r.get(h, -1) > 0 for h in HALVES) and r["assets_better"] >= 6
                and r["wa_new"] > 0.5 and r["wa_new"] > r["wa_base"] and null_p95 is not None and r["dAUC"] > null_p95)
