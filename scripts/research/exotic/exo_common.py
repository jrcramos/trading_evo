# Research script (2026-10-02 exotic round, lane B): shared harness for ideas 3, 4, 5, 8 (analog construction).
# Everything is pure Python/torch (GPU allowed); no shipped code, config, model, journal or data file is modified.
"""
What the harness does (the same machinery as the mixture-of-experts study, scripts/research/moe/):

  1. `retrieve_general` is core.moe_pool.retrieve_pooled generalised: any three similarity "views" (a dot-product descriptor per library row,
     given as numpy matrices), an optional candidate gate, own-asset and/or pooled retrieval, GPU matrix products. Causality is enforced the
     same way (a candidate must be at least KNOWN_DAYS = 32 calendar days older than the query AND its 21-bar outcome must end strictly before
     the query date, Library.out_end) and asserted numerically afterwards (`assert_causal`). The leaky canaries move the cutoff into the
     FUTURE on purpose (known_days < 0 with require_finished=False, positive control).
  2. `build_dataset` turns candidate lists into a core.moe_dataset.Dataset on the SAME queries as the shipped research dataset (ds_pool.npz).
  3. `run_family` runs the shipped annual walk-forward chain (core.moe_train.run_chain, groups A, T, V) on it: analog experts A1-A3, the
     trust-weighted analog experts T_g/lo/mid/hi and V_an (volatility model that sees the analog statistics) for the new candidate lists.
  4. `gate_walk` re-fits the shipped gate (softmax on regime features, l2 = 0.03, recency half-life 3 y) on out-of-sample curves, with the new
     family's experts APPENDED to the shipped 21 experts; the 'shipped band' reference is the same gate with the shipped 21 experts only.
  5. `report` scores everything: pinball at h=21 (the MoE study's score), coverage, 21-bar block bootstrap, halves 2016-2020 / 2021-2026,
     per asset, direction AUC and accuracy on non-overlapping 21-bar trades vs always long.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
import sys, json, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts" / "research" / "moe")); sys.path.insert(0, str(ROOT / "scripts" / "research"))
import numpy as np
import pandas as pd
import torch
torch.set_num_threads(6)
from core import moe_data as md, moe_models as mm, moe_pool as mp, moe_train as mt
from core.moe_dataset import Dataset, ARRAY_KEYS, EXPERTS as SHIP_EXPERTS
from core.moe_pool import Library, M_OWN, POOL_PAIR_FEATURES, KNOWN_DAYS
from walk_forward import Data, WORK as MOE_WORK, load_eq
from moe_eval import pinball_np, coverage, width, block_bootstrap_rel, TAUS
from evaluate import prob_up

EXWORK = ROOT / "scripts" / "research" / "_work" / "exotic"
EXWORK.mkdir(parents=True, exist_ok=True)
DEV_YEARS = list(range(2008, 2016))          # development (tuning / debugging allowed); gate years 2011-2015 are scored as in the MoE study
CONF_YEARS = list(range(2016, 2027))         # confirmation: ONE frozen run per idea
HALVES = {"2016-2020": (2016, 2020), "2021-2026": (2021, 2026)}
L2 = 0.03
DEVICE = mm.DEV


# ======================================================================================================
# Base data
# ======================================================================================================
def load_base():
    d = Data(MOE_WORK / "ds_pool.npz")
    EQ = load_eq("full", d)
    ship = {n: EQ[:, SHIP_EXPERTS.index(n)] for n in SHIP_EXPERTS}
    z = np.load(MOE_WORK / "eq_full_own_A.npz", allow_pickle=True)
    for j, e in enumerate(z["experts"]):
        ship[str(e) + "_own"] = z["EQ"][:, j]
    return d, ship


SNAP = EXWORK / "data"        # frozen copy of the nine price files (BTC = git HEAD version, which the MoE research used) + the market-context file


def build_panels():
    """The nine causal panels exactly as the MoE research did (final, possibly partial bar dropped), from the frozen snapshot: the live BTC price file
    was rewritten during this session (history now starts in 2014 instead of 2017), which would shift every bar index of the research dataset."""
    return md.build_all(md.ASSETS, data_dir=SNAP, ctx=md.load_context(SNAP / "market_context_1d.csv"), drop_last=True)


def check_panels(d, panels):
    """The rebuilt panels must reproduce the research dataset's query rows (dates, scale, features, outcomes)."""
    worst = {}
    for ai, a in enumerate(md.ASSETS):
        p = panels[a]; m = d.asset_id == ai; t = d.t_idx[m]
        assert (p.dates.values.astype("datetime64[D]")[t] == d.date[m]).all(), f"{a}: dates differ"
        worst[a] = (float(np.nanmax(np.abs(p.s[t] - d.s[m]) / d.s[m])), float(np.nanmax(np.abs(p.qfeat[t] - d.qfeat[m]))),
                    float(np.nanmax(np.abs(np.clip((p.zpath[t][:, [20]]), -8, 8)[:, 0] - d.y[m][:, 3])[np.isfinite(d.y[m][:, 3])])))
    return worst


# ======================================================================================================
# General pooled retrieval (GPU)
# ======================================================================================================
def _topk_blocks_t(S, m, sep=md.SEP):
    B, G = S.shape
    nb = G // sep
    Sp = S.view(B, nb, sep)
    best, arg = Sp.max(2)
    kk = min(m, nb)
    tv, top = torch.topk(best, kk, dim=1)
    rows = top * sep + torch.gather(arg, 1, top)
    good = torch.isfinite(tv)
    return torch.where(good, rows, torch.full_like(rows, -1)), torch.where(good, tv, torch.full_like(tv, float("nan")))


def retrieve_general(lib: Library, views, q_rows, m_own=M_OWN, m_pool=M_OWN, known_days=KNOWN_DAYS, allow=None, batch=96, C=mp.C_POOL_MAX,
                     pair_extra=None, verbose=False, require_finished=True):
    """views: list of three (Qm [G, D], Lm [G, D], valid [G] bool). allow(view_index, qb_rows_tensor) -> bool [B, G] extra candidate gate (optional).
    require_finished: a candidate's 21-bar outcome must end strictly before the query date (False only for the leaky canaries).
    Returns c_row [nq, C], rho [nq, C, 3], rank, pair [nq, C, F(+extra)]."""
    nq = len(q_rows)
    G = len(lib.date)
    days = torch.as_tensor(lib.date.astype("datetime64[D]").astype(np.int64), device=DEVICE)
    ends = torch.as_tensor(lib.out_end.astype("datetime64[D]").astype(np.int64), device=DEVICE)
    ra = torch.as_tensor(lib.row_asset.astype(np.int64), device=DEVICE)
    cand = [[] for _ in range(nq)]
    prio = [[] for _ in range(nq)]
    rankmap = [dict() for _ in range(nq)]
    t0 = time.time()
    for vi, view in enumerate(views):
        if hasattr(view, "topk"):                                  # custom view (e.g. shortlist + DTW rerank): view.topk(qb_rows) -> (own [B, m], pool [B, m]) row ids, -1 padded
            for b0 in range(0, nq, batch):
                qb_np = q_rows[b0:b0 + batch]
                own_rows, pool_rows = view.topk(qb_np, known_days, require_finished)
                for rows in (own_rows, pool_rows):
                    for bi in range(len(qb_np)):
                        i = b0 + bi
                        for r, g in enumerate(rows[bi]):
                            if g < 0:
                                continue
                            cand[i].append(int(g)); prio[i].append(r); rankmap[i][(int(g), vi)] = r
            if verbose:
                print(f"    view {vi} (custom) retrieved ({time.time()-t0:.0f}s)", flush=True)
            continue
        Qm, Lm, valid = view
        Lg = torch.as_tensor(Lm, dtype=torch.float32, device=DEVICE)
        Qg = Lg if Qm is Lm else torch.as_tensor(Qm, dtype=torch.float32, device=DEVICE)
        vg = torch.as_tensor(valid, device=DEVICE)
        for b0 in range(0, nq, batch):
            qb_np = q_rows[b0:b0 + batch]
            qb = torch.as_tensor(qb_np.astype(np.int64), device=DEVICE)
            S = Qg[qb] @ Lg.T
            S = torch.where(vg[None, :], S, torch.full_like(S, float("-inf")))
            S = torch.where(days[None, :] > (days[qb][:, None] - known_days), torch.full_like(S, float("-inf")), S)
            if require_finished:
                S = torch.where(ends[None, :] >= days[qb][:, None], torch.full_like(S, float("-inf")), S)
            if allow is not None:
                al = allow(vi, qb)
                if al is not None:
                    S = torch.where(al, S, torch.full_like(S, float("-inf")))
            same = ra[None, :] == ra[qb][:, None]
            parts = [(torch.where(same, S, torch.full_like(S, float("-inf"))), m_own)]
            if m_pool > 0:
                parts.append((torch.where(same, torch.full_like(S, float("-inf")), S), m_pool))
            for Ssrc, m in parts:
                rows, _ = _topk_blocks_t(Ssrc, m)
                rows = rows.cpu().numpy()
                for bi in range(len(qb_np)):
                    i = b0 + bi
                    for r, g in enumerate(rows[bi]):
                        if g < 0:
                            continue
                        cand[i].append(int(g)); prio[i].append(r); rankmap[i][(int(g), vi)] = r
        if verbose:
            print(f"    view {vi} retrieved ({time.time()-t0:.0f}s)", flush=True)
        del Lg, Qg
        torch.cuda.empty_cache()
    c_row = np.full((nq, C), -1, dtype=np.int32)
    rank = np.full((nq, C, 3), M_OWN + 1, dtype=np.int16)
    for i in range(nq):
        if not cand[i]:
            continue
        order = np.argsort(np.asarray(prio[i]), kind="stable")
        cc = np.asarray(cand[i])[order]
        keep = []
        for g in cc:
            ga = lib.row_asset[g]
            if all(not (lib.row_asset[k] == ga and abs(g - k) < mp.MERGE_GAP) for k in keep):
                keep.append(int(g))
                if len(keep) == C:
                    break
        c_row[i, :len(keep)] = keep
        for k, g in enumerate(keep):
            for vi in range(3):
                rank[i, k, vi] = rankmap[i].get((g, vi), M_OWN + 1)
    rho = np.full((nq, C, 3), np.nan, dtype=np.float32)
    ok = c_row >= 0
    cj = np.where(ok, c_row, 0)
    for vi, view in enumerate(views):
        if hasattr(view, "topk"):
            rho[:, :, vi] = np.where(ok, view.rho(q_rows, c_row), np.nan)
            continue
        Qm, Lm, valid = view
        for b0 in range(0, nq, 512):
            sl = slice(b0, min(nq, b0 + 512))
            r = np.einsum("bd,bcd->bc", Qm[q_rows[sl]], Lm[cj[sl]])
            rho[sl, :, vi] = np.where(ok[sl] & valid[cj[sl]], r, np.nan)
    pair = mp.pooled_pair_features(lib, q_rows, c_row, rho, rank)
    if pair_extra is not None:
        ex = pair_extra(q_rows, c_row)                       # [nq, C] or [nq, C, k]
        ex = ex[:, :, None] if ex.ndim == 2 else ex
        pair = np.concatenate([pair, np.where((c_row >= 0)[:, :, None], ex, 0.0).astype(np.float32)], axis=2)
    return c_row, rho, rank, pair


def real_views(lib: Library):
    """The shipped three views (v1 price shape, v2 indicator windows, v3 global context) of a Library, as retrieve_general expects them."""
    out = []
    for vi, v in enumerate(mp.VIEWS):
        Qm, Lm = lib.desc[v]
        out.append((Qm, Lm, lib.valid[:, vi]))
    return out


def query_rows(lib: Library, d) -> np.ndarray:
    return np.array([lib.seg[md.ASSETS[a]][0] + int(t) for a, t in zip(d.asset_id, d.t_idx)], dtype=np.int64)


def assert_causal(d, lib: Library, c_row, known_days=KNOWN_DAYS, require_finished=True):
    """Numerical proof: every candidate's library date is at least `known_days` calendar days before the query date and (require_finished)
    its 21-bar outcome ends strictly before the query date."""
    ok = c_row >= 0
    cj = np.where(ok, c_row, 0)
    qd = d.date[:, None].astype("datetime64[D]")
    gap = (qd - lib.date[cj].astype("datetime64[D]")).astype(int)
    worst = int(np.where(ok, gap, 10 ** 6).min())
    assert worst >= known_days, f"LEAK: candidate only {worst} days older than its query (need >= {known_days})"
    if require_finished:
        end_gap = (qd - lib.out_end[cj].astype("datetime64[D]")).astype(np.int64)
        worst_end = int(np.where(ok, end_gap, 10 ** 6).min())
        assert worst_end >= 1, f"LEAK: a candidate's outcome ends {-worst_end} days after its query date (must end strictly before)"
    return worst


def build_dataset(d, lib: Library, c_row, rho, pair, pair_names):
    ok = c_row >= 0
    cj = np.where(ok, c_row, 0)
    Zp = lib.zpath[cj].copy()
    Zp[~ok] = np.nan
    arrays = {k: getattr(d, k) for k in ARRAY_KEYS if hasattr(d, k) and k not in ("c_idx", "pair", "rho", "Zp", "c_asset")}
    arrays.update(c_idx=c_row, pair=pair, rho=rho, Zp=Zp.astype(np.float16), c_asset=np.where(ok, lib.row_asset[cj], -1).astype(np.int8),
                  y_end=lib.out_end[query_rows(lib, d)])
    return Dataset(arrays, list(d.qnames), list(pair_names))


# ======================================================================================================
# Experts of a family and the gate
# ======================================================================================================
FAM_NAMES = ["A1", "A2", "A3", "T_g", "T_lo", "T_mid", "T_hi", "V_an"]


def run_family(ds: Dataset, tag: str, years=range(2008, 2027), seeds=2, save=True):
    """Annual walk-forward of the family's analog experts (A, T) and V_an on the family's candidate lists. Returns {name@tag: curves [n, 4, 19]}."""
    t0 = time.time()
    EQ, tw = mt.run_chain(ds, years, "ATV", seeds, progress=lambda m: print("   ", m, flush=True))
    out = {f"{n}@{tag}": EQ[:, SHIP_EXPERTS.index(n)] for n in FAM_NAMES}
    if save:
        np.savez_compressed(EXWORK / f"eq_{tag}.npz", names=np.array(list(out)), EQ=np.stack(list(out.values()), 1))
    print(f"  family {tag}: chain done in {time.time()-t0:.0f}s", flush=True)
    return out


def load_family(tag):
    z = np.load(EXWORK / f"eq_{tag}.npz", allow_pickle=True)
    return {str(n): z["EQ"][:, j] for j, n in enumerate(z["names"])}


def gate_feats(d, rows):
    qn = list(d.qnames)
    f = lambda n: d.qfeat[rows, qn.index(n)]
    return mm.gate_features(d.apct[rows], d.gpct[rows], f("vr_21_63"), f("s_rel"), f("asset_pct_d21"))


def gate_walk(d, curves, names, years, l2=L2, seed=0, first_oos=2008, half_life=3.0):
    """The shipped gate protocol on an arbitrary list of experts: refit every January on out-of-sample rows of earlier years (32-day embargo)."""
    out = np.full((d.n, 4, mm.NT), np.nan, dtype=np.float32)
    W = {}
    EQ = np.stack([curves[n] for n in names], 1)
    finite = np.isfinite(EQ).all((1, 2, 3))
    for Y in years:
        cutoff = np.datetime64(f"{Y}-01-01") - np.timedelta64(32, "D")
        tr = np.where(finite & d.known & (d.year >= first_oos) & (d.date < cutoff))[0]
        te = np.where((d.year == Y) & finite)[0]
        if len(tr) < 800 or len(te) == 0:
            continue
        age = (np.datetime64(f"{Y}-01-01") - d.date[tr]).astype(float) / 365.25
        rw = 0.5 ** (age / half_life)
        gate = mm.fit_gate(gate_feats(d, tr), EQ[tr], d.y[tr], row_w=rw, l2=l2, seed=seed)
        g = mm.gate_weights(gate, gate_feats(d, te))
        out[te] = np.einsum("qe,qeht->qht", g, EQ[te])
        W[Y] = dict(zip(names, g.mean(0).round(3).tolist()))
    return out, W


# ======================================================================================================
# Scoring
# ======================================================================================================
def rel_gain(d, new, ref, sel, n_boot=1000):
    """1 - mean(pinball_new)/mean(pinball_ref) at h=21 with a 21-day block bootstrap, over rows `sel`."""
    ln = pinball_np(new[sel], d.y[sel])[:, 3]
    lr = pinball_np(ref[sel], d.y[sel])[:, 3]
    g, lo, hi = block_bootstrap_rel(ln, lr, d.date[sel], n=n_boot)
    return float(g), float(lo), float(hi)


def compare_range(d, new, ref, years, tag=""):
    """Full pre-registered range comparison of curves `new` vs `ref` over the given years."""
    base = np.isin(d.year, list(years)) & d.known & np.isfinite(new).all((1, 2)) & np.isfinite(ref).all((1, 2))
    g, lo, hi = rel_gain(d, new, ref, base)
    out = {"n": int(base.sum()), "gain": g, "lo": lo, "hi": hi, "pin_new": float(pinball_np(new[base], d.y[base])[:, 3].mean()),
           "pin_ref": float(pinball_np(ref[base], d.y[base])[:, 3].mean()),
           "cov90_new": float(coverage(new[base], d.y[base])[3]), "cov90_ref": float(coverage(ref[base], d.y[base])[3]),
           "cov50_new": float(coverage(new[base], d.y[base], .25, .75)[3]), "cov50_ref": float(coverage(ref[base], d.y[base], .25, .75)[3])}
    half = {}
    for hn, (a, b) in HALVES.items():
        s2 = base & (d.year >= a) & (d.year <= b)
        if s2.sum() > 100:
            half[hn] = float(1 - pinball_np(new[s2], d.y[s2])[:, 3].mean() / pinball_np(ref[s2], d.y[s2])[:, 3].mean())
    out["halves"] = half
    pa = {}
    for ai, an in enumerate(md.ASSETS):
        s2 = base & (d.asset_id == ai)
        if s2.sum() > 50:
            pa[an] = float(1 - pinball_np(new[s2], d.y[s2])[:, 3].mean() / pinball_np(ref[s2], d.y[s2])[:, 3].mean())
    out["per_asset"] = pa
    out["assets_better"] = int(sum(v > 0 for v in pa.values()))
    out["n_assets"] = len(pa)
    return out


def verdict_range(c, min_gain):
    """The pre-registered pass rule: gain >= min_gain, CI lower bound > 0, positive in both halves, better in >= 6 of 9 assets."""
    return bool(c["gain"] >= min_gain and c["lo"] > 0 and all(v > 0 for v in c["halves"].values()) and len(c["halves"]) == 2 and c["assets_better"] >= 6)


def direction(d, curve, years):
    """Direction readout of a 21-bar quantile curve: AUC of P(up), accuracy of (median > 0) on non-overlapping 21-bar trades (11 phases of every-2nd-bar rows,
    averaged) vs always long on the same trades."""
    from sklearn.metrics import roc_auc_score
    sel = np.isin(d.year, list(years)) & d.known & np.isfinite(curve).all((1, 2))
    y = d.y[sel][:, 3] > 0
    pu = prob_up(curve[sel][:, 3, :])
    out = {"auc": float(roc_auc_score(y, pu)), "n": int(sel.sum()), "base_rate": float(y.mean())}
    idx = np.where(sel)[0]
    accs, bases = [], []
    for off in range(11):
        w = n = b = 0
        for ai in range(len(md.ASSETS)):
            r = idx[d.asset_id[idx] == ai][off::11]
            if not len(r):
                continue
            yy = d.y[r][:, 3] > 0
            pr = curve[r][:, 3, 9] > 0
            w += (pr == yy).sum(); n += len(r); b += yy.sum()
        if n:
            accs.append(w / n); bases.append(b / n)
    out["acc"] = float(np.mean(accs)); out["acc_always_long"] = float(np.mean(bases))
    return out


def auc_boot(d, a, b, years, n_boot=400, seed=0):
    """Paired AUC difference (a - b) of P(up) with a 21-day block bootstrap."""
    from sklearn.metrics import roc_auc_score
    sel = np.isin(d.year, list(years)) & d.known & np.isfinite(a).all((1, 2)) & np.isfinite(b).all((1, 2))
    y = d.y[sel][:, 3] > 0
    pa, pb = prob_up(a[sel][:, 3, :]), prob_up(b[sel][:, 3, :])
    dates = d.date[sel]
    blocks = dates.astype("datetime64[D]").astype(int) // 21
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
    out = {"dauc": float(roc_auc_score(y, pa) - roc_auc_score(y, pb)), "lo": float(np.percentile(ds_, 2.5)), "hi": float(np.percentile(ds_, 97.5))}
    for hn, (a0, b0) in HALVES.items():
        s2 = (dates.astype("datetime64[Y]").astype(int) + 1970 >= a0) & (dates.astype("datetime64[Y]").astype(int) + 1970 <= b0)
        if s2.sum() > 100 and y[s2].min() != y[s2].max():
            out[hn] = float(roc_auc_score(y[s2], pa[s2]) - roc_auc_score(y[s2], pb[s2]))
    return out


# ======================================================================================================
# Direction test against the shipped market-context model (exp_common harness: same rule dAUC >= +0.004, CI excludes 0, both halves)
# ======================================================================================================
def ctx_increment(d, signal_curve, years=CONF_YEARS, label="", extra_cols=None, last_year=None):
    """Does the analog family's P(up) add to the shipped market-context logistic (core/regime_model, the idea-1..6 harness)?
    Both models are trained on the SAME rows (the query bars every 2nd bar), walk-forward each January with a 32-day embargo; scored on `years`.
    The signal enters as a logit feature; `extra_cols` lets a caller add more columns. Returns dAUC with a block bootstrap and the halves."""
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    import exp_common as ec
    from core import regime_model as rm
    D = ec.dataset()
    names = md.ASSETS
    ok = np.isfinite(signal_curve).all((1, 2))
    pu = np.full(d.n, np.nan)
    pu[ok] = prob_up(signal_curve[ok][:, 3, :])
    sig = pd.DataFrame({"date": pd.to_datetime(d.date.astype("datetime64[D]")), "asset_id": [names[a] for a in d.asset_id], "sigx": np.log(np.clip(pu, 0.02, 0.98) / (1 - np.clip(pu, 0.02, 0.98)))})
    if extra_cols is not None:
        for k, v in extra_cols.items():
            sig[k] = v
    M = D.merge(sig, on=["date", "asset_id"], how="inner").dropna(subset=["sigx"]).reset_index(drop=True)
    if last_year is not None:
        M = M[M["date"].dt.year <= last_year].reset_index(drop=True)
    feats0 = list(ec.CTX)
    feats1 = feats0 + ["sigx"] + (list(extra_cols) if extra_cols else [])
    out0 = ec.walk(M, feats0, first=years[0])
    out1 = ec.walk(M, feats1, first=years[0])
    res = ec.compare(out0, out1, f"ctx + {label}", verbose=False)
    m = out0.rename(columns={"p": "p0"}).merge(out1[["date", "asset_id", "p"]].rename(columns={"p": "p1"}), on=["date", "asset_id"])
    r = {"dAUC": float(res["d_all"]), "lo": float(res["ci_lo"]), "hi": float(res["ci_hi"]), "AUC_ctx": float(res["AUC_base"]), "AUC_ctx_plus": float(res["AUC_new"])}
    for hn, (a, b) in HALVES.items():
        s2 = (m["date"].dt.year >= a) & (m["date"].dt.year <= b)
        if s2.sum() > 200 and m.y[s2].nunique() > 1:
            r[hn] = float(roc_auc_score(m.y[s2], m.p1[s2]) - roc_auc_score(m.y[s2], m.p0[s2]))
    r["n"] = int(len(m))
    r["pass"] = bool(r["dAUC"] >= 0.004 and r["lo"] > 0 and all(v > 0 for k, v in r.items() if k in HALVES))
    return r


def fmt_gain(c):
    return (f"gain {100*c['gain']:+.2f}% [{100*c['lo']:+.2f}, {100*c['hi']:+.2f}]  halves "
            + ", ".join(f"{k} {100*v:+.2f}%" for k, v in c["halves"].items()) + f"  assets better {c['assets_better']}/{c['n_assets']}  n={c['n']}")


def jdump(obj, path):
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    Path(path).write_text(json.dumps(obj, indent=1, default=conv), encoding="utf-8")


# ======================================================================================================
# Persistence of candidate lists
# ======================================================================================================
def save_candidates(tag, ds: Dataset):
    np.savez_compressed(EXWORK / f"cand_{tag}.npz", c_idx=ds.c_idx, rho=ds.rho, pair=ds.pair, Zp=ds.Zp, c_asset=ds.c_asset, pair_names=np.array(ds.pair_names))


def load_dataset(tag, d) -> Dataset:
    z = np.load(EXWORK / f"cand_{tag}.npz", allow_pickle=True)
    arrays = {k: getattr(d, k) for k in ARRAY_KEYS if hasattr(d, k) and k not in ("c_idx", "pair", "rho", "Zp", "c_asset")}
    arrays.update({k: z[k] for k in ("c_idx", "pair", "rho", "Zp", "c_asset")})
    return Dataset(arrays, list(d.qnames), [str(x) for x in z["pair_names"]])


def plain_curves(ds: Dataset, k=20):
    """A1-A3 curves [n, 4, 19] of a dataset (plain 1/d analog experts per view slot)."""
    return [mm.quantiles_from_weights(ds.Zc, w) for w in ds.plain_weights()]


# ======================================================================================================
# Generic dev / confirmation drivers for a family (ideas 4, 5, 8)
# ======================================================================================================
def fam_names(tag):
    return [f"{n}@{tag}" for n in FAM_NAMES]


def dev_family(d, ship, tags, main_tag, extra_lines=None):
    """Development scoring (gate years 2011-2015): bug-catching only, nothing is tuned from it."""
    yrs = list(range(2011, 2016))
    curves = dict(ship)
    for t in tags:
        curves.update(load_family(t))
    ship_names = list(SHIP_EXPERTS)
    sel = np.isin(d.year, yrs) & d.known
    ref, _ = gate_walk(d, curves, ship_names, yrs)
    new, w = gate_walk(d, curves, ship_names + fam_names(main_tag), yrs)
    c = compare_range(d, new, ref, yrs)
    print(f"DEV  MoE + {main_tag} vs shipped MoE (gate years 2011-2015): {fmt_gain(c)}")
    for n in ["A2", "A2_own", f"A1@{main_tag}", f"A2@{main_tag}", f"A3@{main_tag}", "T_g", f"T_g@{main_tag}", "V_an", f"V_an@{main_tag}", "V_g"]:
        if n in curves:
            m = sel & np.isfinite(curves[n]).all((1, 2))
            print(f"   {n:10s} pin21 {pinball_np(curves[n][m], d.y[m])[:, 3].mean():.4f}  cov90 {coverage(curves[n][m], d.y[m])[3]:.3f}  n={m.sum()}")
    return c


def canary_report(d, ship, leaky_path, label):
    """Shifted-future canary: the leaky plain analog expert must beat its honest twin by >= 10% (flags the leak)."""
    yrs = list(range(2011, 2016))
    leak = np.load(leaky_path)["curves"]
    m = np.isin(d.year, yrs) & d.known & np.isfinite(leak).all((1, 2)) & np.isfinite(ship["A2"]).all((1, 2))
    pl, ph = pinball_np(leak[m], d.y[m])[:, 3].mean(), pinball_np(ship["A2"][m], d.y[m])[:, 3].mean()
    g = 1 - pl / ph
    print(f"CANARY {label} (candidates from the FUTURE): leaky pinball {pl:.4f} vs honest {ph:.4f} -> gain {100*g:+.1f}%  ({'FLAGGED: harness sees leaks' if g >= 0.10 else 'NOT FLAGGED: results void'})")
    return float(g)


def confirm_family(d, ship, tags, main_tag, out_json, signal="T_g", min_range=0.01, extra=None):
    """The single confirmation scoring of a family: R1, replace variant, standalone, D1, D2, table. Returns the result dict."""
    from sklearn.metrics import roc_auc_score
    curves = dict(ship)
    for t in tags:
        curves.update(load_family(t))
    ship_names = list(SHIP_EXPERTS)
    fn = fam_names(main_tag)
    res = {"years": "2016-2026", "tag": main_tag}
    ref, wref = gate_walk(d, curves, ship_names, CONF_YEARS)
    mix, wmix = gate_walk(d, curves, ship_names + fn, CONF_YEARS)
    res["R1"] = c = compare_range(d, mix, ref, CONF_YEARS); res["R1_pass"] = verdict_range(c, min_range)
    print(f"R1  MoE+{main_tag} vs shipped MoE   :", fmt_gain(c), "-> PASS" if res["R1_pass"] else "-> fail")
    if "ctrl" in tags:
        ctrl, _ = gate_walk(d, curves, ship_names + fam_names("ctrl"), CONF_YEARS)
        res["ctrl"] = cc = compare_range(d, ctrl, ref, CONF_YEARS)
        print("ctrl MoE+re-retrieved shipped   :", fmt_gain(cc))
    repl_names = [n for n in ship_names if n[0] not in "AT" and n != "V_an"] + fn
    repl, _ = gate_walk(d, curves, repl_names, CONF_YEARS)
    res["replace"] = cr = compare_range(d, repl, ref, CONF_YEARS)
    print(f"replace (family instead of the shipped analog experts) vs shipped MoE:", fmt_gain(cr))
    for nm in ("A1", "A2", "A3"):
        res[f"{nm}_vs_A2_own"] = ca = compare_range(d, curves[f"{nm}@{main_tag}"], curves["A2_own"], CONF_YEARS)
        res[f"{nm}_vs_A2_own_pass"] = verdict_range(ca, 0.02)
        print(f"{nm}@{main_tag} vs A2_own (app KNN) :", fmt_gain(ca), "-> PASS" if res[f"{nm}_vs_A2_own_pass"] else "-> fail")
    res["T_g_vs_T_g"] = ct = compare_range(d, curves[f"T_g@{main_tag}"], curves["T_g"], CONF_YEARS)
    print(f"T_g@{main_tag} vs T_g (shipped trust-weighted analogs):", fmt_gain(ct))
    res["D1"] = a = auc_boot(d, mix, ref, CONF_YEARS)
    res["D1_pass"] = bool(a["dauc"] >= 0.004 and a["lo"] > 0 and all(a.get(h, -1) > 0 for h in HALVES))
    print(f"D1  AUC MoE+{main_tag} - shipped MoE: {a['dauc']:+.4f} [{a['lo']:+.4f}, {a['hi']:+.4f}] halves {[round(a.get(h, float('nan')), 4) for h in HALVES]} -> {'PASS' if res['D1_pass'] else 'fail'}")
    for nm, cv in (("shipped MoE", ref), (f"MoE+{main_tag}", mix), ("A2_own (app KNN)", curves["A2_own"]), (f"A2@{main_tag}", curves[f"A2@{main_tag}"]), (f"T_g@{main_tag}", curves[f"T_g@{main_tag}"])):
        dr = direction(d, cv, CONF_YEARS)
        res[f"dir_{nm}"] = dr
        print(f"    direction {nm:20s} AUC {dr['auc']:.4f}  accuracy {100*dr['acc']:.1f}% vs always long {100*dr['acc_always_long']:.1f}%")
    res["D2"] = dd = ctx_increment(d, curves[f"{signal}@{main_tag}"], CONF_YEARS, f"{main_tag} {signal} P(up)")
    print(f"D2  context logistic + {main_tag} {signal} signal: dAUC {dd['dAUC']:+.4f} [{dd['lo']:+.4f}, {dd['hi']:+.4f}] halves "
          f"{[round(dd.get(h, float('nan')), 4) for h in HALVES]}  (n={dd['n']}, AUC {dd['AUC_ctx']:.4f}->{dd['AUC_ctx_plus']:.4f}) -> {'PASS' if dd['pass'] else 'fail'}")
    sel = np.isin(d.year, CONF_YEARS) & d.known & np.isfinite(mix).all((1, 2))
    res["table"] = {}
    for n, cv in [("shipped MoE", ref), (f"MoE+{main_tag}", mix), ("A2_own", curves["A2_own"]), ("A2", curves["A2"]), (f"A1@{main_tag}", curves[f"A1@{main_tag}"]), (f"A2@{main_tag}", curves[f"A2@{main_tag}"]),
                  (f"A3@{main_tag}", curves[f"A3@{main_tag}"]), ("T_g", curves["T_g"]), (f"T_g@{main_tag}", curves[f"T_g@{main_tag}"]), ("V_g", curves["V_g"]), ("V_an", curves["V_an"]), (f"V_an@{main_tag}", curves[f"V_an@{main_tag}"])]:
        m = sel & np.isfinite(cv).all((1, 2))
        res["table"][n] = {"pin21": float(pinball_np(cv[m], d.y[m])[:, 3].mean()), "cov90": float(coverage(cv[m], d.y[m])[3]), "cov50": float(coverage(cv[m], d.y[m], .25, .75)[3]), "n": int(m.sum())}
        print(f"   {n:16s} pin21 {res['table'][n]['pin21']:.4f} cov90 {res['table'][n]['cov90']:.3f} cov50 {res['table'][n]['cov50']:.3f} n={m.sum()}")
    mw = np.mean([sum(v for k, v in w.items() if k.endswith("@" + main_tag)) for w in wmix.values()])
    res["gate_weight_on_family"] = float(mw)
    print(f"  mean gate weight on the 8 {main_tag} experts: {mw:.3f}")
    res["verdict_any"] = bool(res["R1_pass"] or res["D1_pass"] or dd["pass"])
    res["_curves"] = {"ref": ref, "mix": mix}
    jdump({k: v for k, v in res.items() if k != "_curves"}, out_json)
    print("saved", out_json)
    return res, curves
