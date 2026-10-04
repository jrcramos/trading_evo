# Lane A idea 7 (exotic round 2026-10-02): synthetic / bootstrapped analog library. See RESULTS.md (preregistration).
# Usage: python synth_library.py --dev                          (4 generators, scored on 2011-2015 at Level 1, writes _work/exotic/synth_dev.json)
#        python synth_library.py --confirm --variant reg_m63    (ONE frozen confirmation run 2016-2026; Level 1 + Level 2 + controls)
import json, argparse, time
from common import *
import pandas as pd
from core import moe_pool as mp
from sklearn.metrics import roc_auc_score
from evaluate import prob_up
from moe_eval import block_bootstrap_rel
from walk_forward import HIDX

SCALE = 0.012
N_SER, N_BARS, WARM = 8, 4000, 300
M_SYN = 20
SEP = md.SEP
ALPHA = 2.0 / 22.0
VARIANTS = {"reg_m63": (True, 63), "reg_m21": (True, 21), "plain_m63": (False, 63), "plain_m21": (False, 21)}


# --------------------------------------------------------------------------------------- real donors
def donor_arrays(panels):
    out = {}
    for a, p in panels.items():
        oh = md.load_ohlcv(a, drop_last=True)
        assert len(oh) == p.n, (a, len(oh), p.n)
        o, h, l, c, v = (oh[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
        mx, mn = np.maximum(o, c), np.minimum(o, c)
        hu = np.nan_to_num(np.log(np.maximum(h, 1e-12) / mx), nan=0.0).clip(0, 0.5)
        hl = np.nan_to_num(np.log(mn / np.maximum(l, 1e-12)), nan=0.0).clip(0, 0.5)
        rng_ = np.maximum(h - l, 1e-12)
        clv = (2 * c - h - l) / rng_
        if a in md.NO_VOLUME or not np.isfinite(v).any() or (v <= 0).mean() > 0.2:
            flow = clv
        else:
            lv = np.log(np.maximum(v, 1.0))
            flow = lv - md._ema(lv, 21)
        ter = np.where(np.nan_to_num(p.asset_pct, nan=0.5) < 1 / 3, 0, np.where(np.nan_to_num(p.asset_pct, nan=0.5) >= 2 / 3, 2, 1))
        out[a] = dict(date=p.dates.values.astype("datetime64[D]"), lr=p.lr, hu=hu, hl=hl, flow=np.nan_to_num(flow, nan=0.0), ter=ter)
    return out


def donor_pool(donors, cutoff):
    """Concatenate normalised donor rows dated before `cutoff` (bar index >= 30). END[g] = last allowed index of g's donor."""
    U, HU, HL, FL, TER, END = [], [], [], [], [], []
    pos = 0
    for a in md.ASSETS:
        dn = donors[a]
        ok = np.where(dn["date"] < cutoff)[0]
        ok = ok[ok >= 30]
        if len(ok) < 300:
            continue
        i0, i1 = ok[0], ok[-1] + 1
        sd = np.std(dn["lr"][i0:i1]) + 1e-12
        U.append(dn["lr"][i0:i1] / sd); HU.append(dn["hu"][i0:i1] / sd); HL.append(dn["hl"][i0:i1] / sd)
        FL.append(dn["flow"][i0:i1]); TER.append(dn["ter"][i0:i1])
        END.append(np.full(i1 - i0, pos + (i1 - i0)))
        pos += i1 - i0
    return dict(U=np.concatenate(U), HU=np.concatenate(HU), HL=np.concatenate(HL), FL=np.concatenate(FL), TER=np.concatenate(TER), END=np.concatenate(END))


def gen_series(rng, P, regime, m):
    n = len(P["U"])
    by_ter = [np.where(P["TER"] == k)[0] for k in range(3)]
    idx = []
    total = 0
    cur = None
    while total < N_BARS:
        L = int(rng.geometric(1.0 / m))
        pool = by_ter[cur] if (regime and cur is not None and len(by_ter[cur])) else None
        g = int(rng.choice(pool)) if pool is not None else int(rng.integers(0, n))
        L = max(1, min(L, int(P["END"][g]) - g))
        idx.append(np.arange(g, g + L))
        total += L
        cur = int(P["TER"][g + L - 1])
    idx = np.concatenate(idx)[:N_BARS]
    return idx


def to_ohlcv(P, idx):
    lr = SCALE * P["U"][idx]
    close = 100.0 * np.exp(np.cumsum(lr))
    opn = np.r_[100.0, close[:-1]]
    hi = np.maximum(opn, close) * np.exp(SCALE * P["HU"][idx])
    lo = np.minimum(opn, close) * np.exp(-SCALE * P["HL"][idx])
    fl = P["FL"][idx]
    lv = np.empty(len(fl))
    mprev = 10.0
    for t in range(len(fl)):
        lv[t] = mprev + fl[t] / (1.0 - ALPHA)
        mprev = ALPHA * lv[t] + (1 - ALPHA) * mprev
    return pd.DataFrame({"open": opn, "high": hi, "low": lo, "close": close, "volume": np.exp(lv)},
                        index=pd.bdate_range("2000-01-03", periods=len(close)))


def build_syn_library(P, regime, m, seed):
    rng = np.random.default_rng(seed)
    L1s, L2s, v1s, v2s, Zs = [], [], [], [], []
    for s in range(N_SER):
        idx = gen_series(rng, P, regime, m)
        p = md.build_panel("SYN", to_ohlcv(P, idx), None, None)
        views = md.view_descriptors(p)
        n = p.n
        pad = (-n) % SEP
        ok_pos = np.arange(n) >= WARM
        z = p.zpath[:, HIDX].astype(np.float32)
        hasz = np.isfinite(z).all(1)
        pd_ = lambda x, fill: np.concatenate([x, np.full((pad,) + x.shape[1:], fill, dtype=x.dtype)]) if pad else x
        L1s.append(pd_(views["v1"][1], 0.0)); L2s.append(pd_(views["v2"][1], 0.0))
        v1s.append(pd_(views["v1"][2] & ok_pos & hasz, False)); v2s.append(pd_(views["v2"][2] & ok_pos & hasz, False))
        Zs.append(pd_(z, np.nan))
    return dict(L1=np.concatenate(L1s), L2=np.concatenate(L2s), v1=np.concatenate(v1s), v2=np.concatenate(v2s), Z=np.concatenate(Zs))


def retrieve_syn(lib, Q1, Q2, rows, batch=256):
    """-> cand [n,40] library rows (-1 pad), rho [n,40,3] (v3 NaN), Z [n,40,4]."""
    nq = len(rows)
    cand = np.full((nq, 2 * M_SYN), -1, dtype=np.int64)
    for b0 in range(0, nq, batch):
        sl = slice(b0, min(nq, b0 + batch))
        for k, (Q, L, val) in enumerate(((Q1, lib["L1"], lib["v1"]), (Q2, lib["L2"], lib["v2"]))):
            S = Q[rows[sl]] @ L.T
            S[:, ~val] = -np.inf
            r, _ = mp._topk_blocks(S, M_SYN)
            cand[sl, k * M_SYN:(k + 1) * M_SYN] = r
    # drop duplicates inside a query (the second occurrence)
    for i in range(nq):
        seen = set()
        for j in range(cand.shape[1]):
            g = cand[i, j]
            if g < 0:
                continue
            if g in seen:
                cand[i, j] = -1
            else:
                seen.add(g)
    ok = cand >= 0
    cj = np.where(ok, cand, 0)
    rho = np.full((nq, cand.shape[1], 3), np.nan, dtype=np.float32)
    rho[:, :, 0] = np.where(ok & lib["v1"][cj], np.einsum("bd,bcd->bc", Q1[rows], lib["L1"][cj]), np.nan)
    rho[:, :, 1] = np.where(ok & lib["v2"][cj], np.einsum("bd,bcd->bc", Q2[rows], lib["L2"][cj]), np.nan)
    Z = np.where(ok[:, :, None], lib["Z"][cj], np.nan).astype(np.float32)
    return rho, Z, ok


def augmented_curves(d, rhoS, ZS, mS, view):
    rho_all = np.concatenate([d.rho, rhoS], axis=1)
    mask_all = np.concatenate([d.cmask, mS], axis=1)
    Z_all = np.concatenate([d.Zc, ZS], axis=1)
    w = mm.analog_weights(rho_all, None, mask_all, view, k=20)
    return mm.quantiles_from_weights(Z_all, w)


def shuffle_outcomes(ZS, mS, rng):
    out = ZS.copy()
    for i in range(len(ZS)):
        p = np.where(mS[i])[0]
        if len(p) > 1:
            out[i, p] = ZS[i, rng.permutation(p)]
    return out


def query_matrices(panels, d):
    Q1 = np.zeros((d.n, 28), dtype=np.float32)
    Q2 = np.zeros((d.n, 224), dtype=np.float32)
    for ai, a in enumerate(md.ASSETS):
        v = md.view_descriptors(panels[a])
        m = np.where(d.asset_id == ai)[0]
        Q1[m] = v["v1"][0][d.t_idx[m]]
        Q2[m] = v["v2"][0][d.t_idx[m]]
    return Q1, Q2


def build_for_years(d, panels, donors, Q1, Q2, years, regime, m, seed0, leak=False):
    n = d.n
    rhoS = np.full((n, 2 * M_SYN, 3), np.nan, dtype=np.float32)
    ZS = np.full((n, 2 * M_SYN, 4), np.nan, dtype=np.float32)
    mS = np.zeros((n, 2 * M_SYN), bool)
    shared = None
    for Y in years:
        rows = np.where(d.year == Y)[0]
        if len(rows) == 0:
            continue
        t0 = time.time()
        if leak:
            if shared is None:
                shared = build_syn_library(donor_pool(donors, np.datetime64("2100-01-01")), regime, m, seed0 + 999)
            lib = shared
        else:
            cutoff = np.datetime64(f"{Y}-01-01") - np.timedelta64(32, "D")
            lib = build_syn_library(donor_pool(donors, cutoff), regime, m, seed0 + Y)
        r, Z, ok = retrieve_syn(lib, Q1, Q2, rows)
        rhoS[rows], ZS[rows], mS[rows] = r, Z, ok
        print(f"   library {Y}: {len(rows)} queries, {ok.sum(1).mean():.1f} synthetic candidates each  ({time.time()-t0:.0f}s)", flush=True)
    return rhoS, ZS, mS


def pin21(cur, d, sel):
    return pinball_np(cur[sel], d.y[sel])[:, 3]


def auc_curve(cur, d, sel):
    pu = prob_up(cur[sel][:, 3, :])
    return pu


def boot_auc(pa, pb, y, dates, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    blocks = dates.astype("datetime64[D]").astype(int) // 21
    ub, inv = np.unique(blocks, return_inverse=True)
    idx = {i: np.where(inv == i)[0] for i in range(len(ub))}
    out = []
    for _ in range(n):
        ii = np.concatenate([idx[u] for u in rng.integers(0, len(ub), len(ub))])
        if y[ii].min() == y[ii].max():
            continue
        out.append(roc_auc_score(y[ii], pa[ii]) - roc_auc_score(y[ii], pb[ii]))
    out = np.array(out)
    return float(np.mean(out)), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def boot_auc_single(p, y, dates, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    blocks = dates.astype("datetime64[D]").astype(int) // 21
    ub, inv = np.unique(blocks, return_inverse=True)
    idx = {i: np.where(inv == i)[0] for i in range(len(ub))}
    out = []
    for _ in range(n):
        ii = np.concatenate([idx[u] for u in rng.integers(0, len(ub), len(ub))])
        if y[ii].min() == y[ii].max():
            continue
        out.append(roc_auc_score(y[ii], p[ii]))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--variant", default="reg_m63")
    ap.add_argument("--truncation-test", action="store_true")
    a = ap.parse_args()
    d = get_data()
    panels = md.build_all(md.ASSETS)
    donors = donor_arrays(panels)
    Q1, Q2 = query_matrices(panels, d)
    real = {v: mm.quantiles_from_weights(d.Zc, d.plain_weights()[v]) for v in (0, 1)}
    if a.truncation_test:
        # the library for year Y must not change when real data after the cutoff is destroyed
        Y = 2014
        cutoff = np.datetime64(f"{Y}-01-01") - np.timedelta64(32, "D")
        l1 = build_syn_library(donor_pool(donors, cutoff), True, 63, 7 + Y)
        mutated = {k: {kk: (vv.copy() if hasattr(vv, "copy") else vv) for kk, vv in v.items()} for k, v in donors.items()}
        rng = np.random.default_rng(0)
        for k, v in mutated.items():
            fut = v["date"] >= cutoff
            for kk in ("lr", "hu", "hl", "flow"):
                v[kk][fut] = rng.normal(size=int(fut.sum()))
        l2 = build_syn_library(donor_pool(mutated, cutoff), True, 63, 7 + Y)
        print("truncation test (library of 2014 vs the same with all later real data replaced by noise): max abs diff",
              max(float(np.nanmax(np.abs(l1[k].astype(float) - l2[k].astype(float)))) for k in ("L1", "L2", "Z")))
        return
    if a.dev:
        years = [2011, 2012, 2013, 2014, 2015]
        sel = np.isin(d.year, years) & d.known & np.isfinite(real[1]).all((1, 2))
        res = {"A2_real": float(pin21(real[1], d, sel).mean()), "A1_real": float(pin21(real[0], d, sel).mean())}
        print(f"development 2011-2015: {sel.sum()} queries; real pooled A2 pinball h21 {res['A2_real']:.4f}, A1 {res['A1_real']:.4f}")
        for name, (reg, m) in VARIANTS.items():
            t0 = time.time()
            rhoS, ZS, mS = build_for_years(d, panels, donors, Q1, Q2, years, reg, m, 1000)
            r = {}
            for v, nm in ((0, "A1"), (1, "A2")):
                c = augmented_curves(d, rhoS, ZS, mS, v)
                r[nm] = float(pin21(c, d, sel).mean())
                r[nm + "_gain"] = 1 - r[nm] / res[nm + "_real"]
            res[name] = r
            print(f"== {name}: A2_aug {r['A2']:.4f} (gain {100*r['A2_gain']:+.2f}%)  A1_aug {r['A1']:.4f} (gain {100*r['A1_gain']:+.2f}%)  [{time.time()-t0:.0f}s]", flush=True)
        best = max(VARIANTS, key=lambda k: res[k]["A2_gain"])
        res["primary_by_rule"] = best if res[best]["A2_gain"] > 0 else "reg_m63"
        print("PRIMARY:", res["primary_by_rule"])
        json.dump(res, open(OUT / "synth_dev.json", "w"), indent=1)
        return
    # ------------------------------------------------------------------------ confirmation
    reg, m = VARIANTS[a.variant]
    years_all = list(range(2008, 2027))
    t0 = time.time()
    rhoS, ZS, mS = build_for_years(d, panels, donors, Q1, Q2, years_all, reg, m, 1000)
    aug = {v: augmented_curves(d, rhoS, ZS, mS, v) for v in (0, 1)}
    rng = np.random.default_rng(99)
    ZSs = shuffle_outcomes(ZS, mS, rng)
    ctrl = {v: augmented_curves(d, rhoS, ZSs, mS, v) for v in (0, 1)}
    years = list(range(2016, 2027))
    rhoL, ZL, mL = build_for_years(d, panels, donors, Q1, Q2, years, reg, m, 1000, leak=True)
    leak = augmented_curves(d, rhoL, ZL, mL, 1)
    print(f"synthetic libraries built ({time.time()-t0:.0f}s)")
    EQ = load_eq("full", d)
    avail = [e for i, e in enumerate(EXPERTS) if np.isfinite(EQ[:, i]).any()]
    names = make_sets(avail)["MoE (all experts)"]
    moe0, _ = walk_gate(d, EQ, years_all[3:], names, l2=L2)           # gate years 2011-2026 (same code, CPU)
    EQa = EQ.copy()
    EQa[:, EXPERTS.index("A1")] = aug[0]
    EQa[:, EXPERTS.index("A2")] = aug[1]
    moe1, w1 = walk_gate(d, EQa, years_all[3:], names, l2=L2)
    sel = np.isin(d.year, years) & d.known & np.isfinite(moe0).all((1, 2)) & np.isfinite(moe1).all((1, 2)) & np.isfinite(aug[1]).all((1, 2)) & np.isfinite(leak).all((1, 2))
    y21 = d.y[sel][:, 3] > 0
    yr, asset, dates = d.year[sel], d.asset_id[sel], d.date[sel]
    H = HALVES
    res = {"variant": a.variant, "n": int(sel.sum())}
    models = {"A2_real": real[1], "A2_aug": aug[1], "A2_shuffled_control": ctrl[1], "A2_aug_future_donor_canary": leak, "A1_real": real[0], "A1_aug": aug[0],
              "MoE_shipped(cpu refit)": moe0, "MoE_with_aug_analogs": moe1, "V_g": EQ[:, EXPERTS.index("V_g")]}
    pins = {k: pinball_np(c[sel], d.y[sel])[:, 3] for k, c in models.items()}
    res["pin21"] = {k: float(v.mean()) for k, v in pins.items()}
    res["cov90"] = {k: float(coverage(c[sel], d.y[sel])[3]) for k, c in models.items()}
    print(f"confirmation 2016-2026: {sel.sum()} queries, variant {a.variant}")
    for k in models:
        print(f"  {k:30s} pin21 {res['pin21'][k]:.4f}  cov90 {res['cov90'][k]:.3f}")

    def rel(a_, b_):
        la, lb = pins[a_], pins[b_]
        g, lo, hi = block_bootstrap_rel(la, lb, dates)
        half = {hn: float(1 - la[(yr >= h0) & (yr <= h1)].mean() / lb[(yr >= h0) & (yr <= h1)].mean()) for hn, (h0, h1) in H.items()}
        per = {an: float(1 - la[asset == ai].mean() / lb[asset == ai].mean()) for ai, an in enumerate(md.ASSETS) if (asset == ai).sum() > 50}
        return {"gain": float(g), "lo": float(lo), "hi": float(hi), "halves": half, "assets_better": int(sum(v > 0 for v in per.values())), "per_asset": per}

    res["rel"] = {"L1 A2_aug vs A2_real": rel("A2_aug", "A2_real"), "L1 A2_aug vs shuffled control": rel("A2_aug", "A2_shuffled_control"),
                  "L1 A2_shuffled_control vs A2_real": rel("A2_shuffled_control", "A2_real"), "L1 canary(future donors) vs A2_real": rel("A2_aug_future_donor_canary", "A2_real"),
                  "L1 A1_aug vs A1_real": rel("A1_aug", "A1_real"), "L2 MoE_aug vs MoE_shipped": rel("MoE_with_aug_analogs", "MoE_shipped(cpu refit)"),
                  "L2 MoE_aug vs V_g": rel("MoE_with_aug_analogs", "V_g")}
    for k, v in res["rel"].items():
        print(f"  {k:38s} {100*v['gain']:+.3f}% [{100*v['lo']:+.3f}, {100*v['hi']:+.3f}] halves {', '.join(f'{x} {100*y_:+.2f}%' for x, y_ in v['halves'].items())} assets {v['assets_better']}/9")
    # direction
    pu = {k: prob_up(models[k][sel][:, 3, :]) for k in ("A2_real", "A2_aug", "MoE_shipped(cpu refit)", "MoE_with_aug_analogs")}
    res["auc"] = {k: float(roc_auc_score(y21, v)) for k, v in pu.items()}
    d_, lo, hi = boot_auc(pu["A2_aug"], pu["A2_real"], y21, dates)
    halves = {hn: float(roc_auc_score(y21[(yr >= h0) & (yr <= h1)], pu["A2_aug"][(yr >= h0) & (yr <= h1)]) - roc_auc_score(y21[(yr >= h0) & (yr <= h1)], pu["A2_real"][(yr >= h0) & (yr <= h1)])) for hn, (h0, h1) in H.items()}
    per_a = {}
    for ai, an in enumerate(md.ASSETS):
        mk = asset == ai
        if mk.sum() > 50 and 0 < y21[mk].sum() < mk.sum():
            per_a[an] = float(roc_auc_score(y21[mk], pu["A2_aug"][mk]) - roc_auc_score(y21[mk], pu["A2_real"][mk]))
    lo1, hi1 = boot_auc_single(pu["A2_aug"], y21, dates)
    res["dauc"] = {"d": d_, "lo": lo, "hi": hi, "halves": halves, "assets_better": int(sum(v > 0 for v in per_a.values())), "auc_aug_ci": [lo1, hi1]}
    print(f"  AUC A2_real {res['auc']['A2_real']:.4f}  A2_aug {res['auc']['A2_aug']:.4f} (CI {lo1:.3f}-{hi1:.3f})  MoE shipped {res['auc']['MoE_shipped(cpu refit)']:.4f}  MoE aug {res['auc']['MoE_with_aug_analogs']:.4f}")
    print(f"  dAUC A2_aug vs A2_real {d_:+.4f} [{lo:+.4f}, {hi:+.4f}] halves {halves} assets better {res['dauc']['assets_better']}/{len(per_a)}")
    # pass rules
    r2 = res["rel"]["L2 MoE_aug vs MoE_shipped"]
    rc = res["rel"]["L1 A2_aug vs shuffled control"]
    R = bool(r2["gain"] >= 0.003 and r2["lo"] > 0 and all(v > 0 for v in r2["halves"].values()) and r2["assets_better"] >= 6 and rc["lo"] > 0)
    D = bool(d_ >= 0.004 and lo > 0 and all(v > 0 for v in halves.values()) and res["dauc"]["assets_better"] >= 6 and lo1 > 0.5)
    res["R_pass"], res["D_pass"], res["PASS"] = R, D, bool(R or D)
    print("R", "PASS" if R else "FAIL", "| D", "PASS" if D else "FAIL", "| idea", "PASS" if res["PASS"] else "FAIL")
    json.dump(res, open(OUT / f"synth_confirm_{a.variant}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
