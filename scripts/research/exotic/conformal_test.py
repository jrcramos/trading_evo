# Lane A idea 1 (exotic round 2026-10-02): causal conformal / adaptive calibration of the shipped MoE band. See RESULTS.md (preregistration).
# Usage: python conformal_test.py --dev                      (development 2012-2015, picks the primary, writes _work/exotic/conformal_dev.json)
#        python conformal_test.py --confirm --primary C2_W4  (ONE frozen confirmation run 2016-2026)
import sys, json, argparse
from common import *
from moe_eval import block_bootstrap_rel

EMB = np.timedelta64(32, "D")
MIN_ROWS = 600
NT = len(TAUS)


def month_starts(dates):
    return np.unique(dates.astype("datetime64[M]"))


def sort_curve(c):
    return np.sort(c, axis=-1)


def residual_shift(y, q, taus=TAUS):
    """y [n,4], q [n,4,19] -> shift [4,19] = tau-quantile of (y_h - q_h,tau) over the rows."""
    r = y[:, :, None] - q
    out = np.empty((4, NT))
    for k, t in enumerate(taus):
        out[:, k] = np.quantile(r[:, :, k], t, axis=0)
    return out


def calibrate_batch(d, moe, mode, W=None, embargo=EMB, oracle=False):
    """Refit at every calendar month start (embargo applied to the month start), apply to that month's queries."""
    ok = np.isfinite(moe).all((1, 2)) & d.known
    out = np.full_like(moe, np.nan)
    dm = d.date.astype("datetime64[M]")
    for m in month_starts(d.date[ok]):
        ms = m.astype("datetime64[D]")
        te = np.where(ok & (dm == m))[0]
        if len(te) == 0:
            continue
        if oracle:
            cal = np.where(ok & (d.year == int(str(m)[:4])))[0]
        else:
            cond = ok & (d.date + embargo <= ms)
            if W:
                cond &= d.date >= ms - np.timedelta64(int(W * 365.25), "D")
            cal = np.where(cond)[0]
        if mode == "asset":
            for a in np.unique(d.asset_id[te]):
                tea = te[d.asset_id[te] == a]
                ca = cal[d.asset_id[cal] == a] if len(cal) else cal
                use = ca if len(ca) >= 300 else cal
                if len(use) < MIN_ROWS:
                    continue
                sh = residual_shift(d.y[use], moe[use])
                out[tea] = sort_curve(moe[tea] + sh[None])
        else:
            if len(cal) < MIN_ROWS:
                continue
            sh = residual_shift(d.y[cal], moe[cal])
            out[te] = sort_curve(moe[te] + sh[None])
    return out


def calibrate_aci(d, moe, eta, embargo=EMB):
    """Online tracker: outcomes are applied in the order they become known, before each query is issued; error measured on the shift that was issued."""
    ok = np.isfinite(moe).all((1, 2)) & d.known
    idx = np.where(ok)[0]
    idx = idx[np.argsort(d.date[idx], kind="stable")]
    known_at = d.date[idx] + embargo
    shift = np.zeros((4, NT))
    issued = np.zeros((len(idx), 4, NT))
    out = np.full_like(moe, np.nan)
    ptr = 0
    nfb = 0
    for pos, i in enumerate(idx):
        while ptr < pos and known_at[ptr] <= d.date[i]:
            j = idx[ptr]
            miss = (d.y[j][:, None] < moe[j] + issued[ptr]).astype(float)
            shift += eta * (TAUS[None, :] - miss)
            ptr += 1
            nfb += 1
        issued[pos] = shift
        if nfb >= MIN_ROWS:
            out[i] = sort_curve(moe[i] + shift[None])
    return out


def stats(cur, y, sel_rows):
    q, yy = cur[sel_rows], y[sel_rows]
    p = pinball_np(q, yy)
    cov90, cov50 = coverage(q, yy), coverage(q, yy, .25, .75)
    return {"n": int(len(yy)), "pin21": float(p[:, 3].mean()), "pin5": float(p[:, 0].mean()), "pin10": float(p[:, 1].mean()), "pin15": float(p[:, 2].mean()),
            "cov90_h21": float(cov90[3]), "cov50_h21": float(cov50[3]), "tail_lo": float((yy[:, 3] < q[:, 3, 0]).mean()), "tail_hi": float((yy[:, 3] > q[:, 3, 18]).mean()),
            "cov90_all_h": [float(x) for x in cov90]}


def all_candidates(d, moe):
    return {"C1": calibrate_batch(d, moe, "pool"), "C2_W2": calibrate_batch(d, moe, "pool", W=2), "C2_W4": calibrate_batch(d, moe, "pool", W=4),
            "C3_eta0.003": calibrate_aci(d, moe, 0.003), "C3_eta0.01": calibrate_aci(d, moe, 0.01), "C3_eta0.03": calibrate_aci(d, moe, 0.03),
            "C4": calibrate_batch(d, moe, "asset")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--primary", default="")
    a = ap.parse_args()
    d = get_data()
    cu = cached_curves(d)
    moe = cu["moe"]
    cands = all_candidates(d, moe)
    allm = {"C0": moe, **cands}
    if a.dev:
        years = list(range(2012, 2016))
        sel = np.isin(d.year, years) & d.known & np.isfinite(moe).all((1, 2))
        base_rows = sel & np.all([np.isfinite(c).all((1, 2)) for c in cands.values()], axis=0)
        print(f"development years 2012-2015, rows scored by every calibrator: {base_rows.sum()} (of {sel.sum()})")
        res = {}
        print(f"{'model':12s} {'pin21':>8s} {'cov90':>6s} {'cov50':>6s} {'tlo':>6s} {'thi':>6s}")
        for k, c in allm.items():
            s = stats(c, d.y, base_rows)
            res[k] = s
            print(f"{k:12s} {s['pin21']:8.4f} {s['cov90_h21']:6.3f} {s['cov50_h21']:6.3f} {s['tail_lo']:6.3f} {s['tail_hi']:6.3f}")
        best = min(cands, key=lambda k: res[k]["pin21"])
        prim = "C1" if res["C1"]["pin21"] <= res[best]["pin21"] * 1.0005 else best
        res["primary_by_rule"] = prim
        print("best:", best, " PRIMARY (ties within 0.05% -> C1):", prim)
        json.dump(res, open(OUT / "conformal_dev.json", "w"), indent=1)
        return
    # ---------------- confirmation (one frozen run)
    P = a.primary
    assert P in cands, P
    years = list(range(2016, 2027))
    sel = np.isin(d.year, years) & d.known & np.isfinite(moe).all((1, 2))
    sel = sel & np.all([np.isfinite(c).all((1, 2)) for c in cands.values()], axis=0)
    print(f"confirmation 2016-2026 rows scored: {sel.sum()}  (primary {P})")
    res = {"primary": P, "n": int(sel.sum()), "pooled": {}, "halves": {}, "by_asset": {}, "gain": {}}
    for k, c in allm.items():
        res["pooled"][k] = stats(c, d.y, sel)
        res["halves"][k] = {hn: stats(c, d.y, sel & (d.year >= h0) & (d.year <= h1)) for hn, (h0, h1) in HALVES.items()}
        res["by_asset"][k] = {an: stats(c, d.y, sel & (d.asset_id == ai)) for ai, an in enumerate(md.ASSETS)}
    print(f"{'model':12s} {'pin21':>8s} {'cov90':>6s} {'cov50':>6s} {'tlo':>6s} {'thi':>6s}  {'cov90 H1':>8s} {'cov90 H2':>8s}")
    for k in allm:
        s, h = res["pooled"][k], res["halves"][k]
        print(f"{k:12s} {s['pin21']:8.4f} {s['cov90_h21']:6.3f} {s['cov50_h21']:6.3f} {s['tail_lo']:6.3f} {s['tail_hi']:6.3f}  {h['2016-2020']['cov90_h21']:8.3f} {h['2021-2026']['cov90_h21']:8.3f}")
    lb = pinball_np(moe[sel], d.y[sel])[:, 3]
    for k, c in cands.items():
        la = pinball_np(c[sel], d.y[sel])[:, 3]
        g, lo, hi = block_bootstrap_rel(la, lb, d.date[sel])
        half = {}
        for hn, (h0, h1) in HALVES.items():
            m = (d.year[sel] >= h0) & (d.year[sel] <= h1)
            half[hn] = float(1 - la[m].mean() / lb[m].mean())
        per = {an: float(1 - res["by_asset"][k][an]["pin21"] / res["by_asset"]["C0"][an]["pin21"]) for an in md.ASSETS}
        res["gain"][k] = {"gain": float(g), "lo": float(lo), "hi": float(hi), "halves": half, "assets_better": int(sum(v > 0 for v in per.values())), "per_asset": per}
        print(f"  {k:12s} gain vs shipped {100*g:+.3f}% [{100*lo:+.3f}, {100*hi:+.3f}] halves {', '.join(f'{x} {100*v:+.2f}%' for x, v in half.items())} assets better {res['gain'][k]['assets_better']}/9")
    g, s, h = res["gain"][P], res["pooled"][P], res["halves"][P]
    cond = {"gain>=0.3%": g["gain"] >= 0.003, "CI>0": g["lo"] > 0, "both halves>0": all(v > 0 for v in g["halves"].values()), "assets>=6": g["assets_better"] >= 6,
            "cov90 in [88.5,91.5]": 0.885 <= s["cov90_h21"] <= 0.915, "cov50 in [47.5,52.5]": 0.475 <= s["cov50_h21"] <= 0.525,
            "tails in [4,6]": 0.04 <= s["tail_lo"] <= 0.06 and 0.04 <= s["tail_hi"] <= 0.06,
            "halves cov90 in [87,93]": all(0.87 <= h[x]["cov90_h21"] <= 0.93 for x in HALVES)}
    res["pass_conditions"] = {k: bool(v) for k, v in cond.items()}
    res["PASS"] = bool(all(cond.values()))
    print("pass conditions:", res["pass_conditions"])
    print("VERDICT:", "PASS" if res["PASS"] else ("INCONCLUSIVE" if (g['gain'] >= 0.003 and g['lo'] <= 0) else "FAIL"))
    orc = calibrate_batch(d, moe, "pool", oracle=True)
    leak = calibrate_batch(d, moe, "pool", embargo=np.timedelta64(0, "D"))
    for nm, c in (("canary oracle (own-year outcomes)", orc), ("canary embargo 0 days", leak)):
        s2 = sel & np.isfinite(c).all((1, 2))
        s, base = stats(c, d.y, s2), stats(moe, d.y, s2)
        print(f"  {nm}: pin21 {s['pin21']:.4f} (shipped {base['pin21']:.4f}, gain {100*(1-s['pin21']/base['pin21']):+.2f}%) cov90 {s['cov90_h21']:.3f} cov50 {s['cov50_h21']:.3f}")
        res["canary " + nm] = {"pin21": s["pin21"], "base": base["pin21"], "cov90": s["cov90_h21"], "cov50": s["cov50_h21"]}
    json.dump(res, open(OUT / "conformal_confirm.json", "w"), indent=1)


if __name__ == "__main__":
    main()
