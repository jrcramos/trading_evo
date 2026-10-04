# Lane A idea 11 (exotic round 2): asymmetric / skewed bands - the lower and the upper tail of the shipped MoE band sized separately from
# downside semivariance, the leverage effect, skew / kurtosis and the regime. The design is FROZEN in RESULTS.md ("Idea 11 ... PREREGISTERED").
# Usage: python idea11_asym.py --dev                (scoring years 2012-2015, picks the penalty from a grid, writes idea11_dev.json)
#        python idea11_asym.py --confirm --lam 0.01 (ONE frozen confirmation run 2016-2026)
import sys, json, argparse
from common import *
import pandas as pd
import torch
from moe_eval import block_bootstrap_rel
from exo_common import build_panels, check_panels
torch.set_num_threads(4)

EMB = np.timedelta64(32, "D")
NT = len(TAUS)
MED = 9                               # index of tau = 0.5
FEATS = ["sv_ratio21", "sv_ratio63", "dsd21", "usd21", "lev63", "lev252", "skew63", "skew252", "kurt63", "asset_pct", "dd233", "mom63"]
GROUPS = {"semivar": ["sv_ratio21", "sv_ratio63", "dsd21", "usd21"], "leverage": ["lev63", "lev252", "dd233", "mom63"],
          "skewkurt": ["skew63", "skew252", "kurt63"], "regime": ["asset_pct"]}
HI = 3                                # horizon index of h = 21 in (5, 10, 15, 21)
MIN_ROWS = 1500
STEPS, LR = 600, 0.03
LAM_GRID = [0.001, 0.003, 0.01, 0.03]
NULLS = 30


def panel_features(p):
    lr = pd.Series(p.lr)
    lr2 = lr ** 2
    neg, pos = lr2.where(lr < 0, 0.0), lr2.where(lr > 0, 0.0)
    out = {}
    for w in (21, 63):
        sn, sp = (x.rolling(w, min_periods=int(0.6 * w)).sum() for x in (neg, pos))
        out[f"sv_ratio{w}"] = np.clip(np.log((sn + 1e-10) / (sp + 1e-10)), -3, 3)
        if w == 21:
            out["dsd21"] = np.log(np.sqrt(2 * sn / w + 1e-12) / p.s)
            out["usd21"] = np.log(np.sqrt(2 * sp / w + 1e-12) / p.s)
    prev, cur = lr.shift(1), lr.abs()
    out["lev63"] = prev.rolling(63, min_periods=40).corr(cur)
    out["lev252"] = prev.rolling(252, min_periods=150).corr(cur)
    out["skew252"] = lr.rolling(252, min_periods=126).skew()
    # fwd: leak canary only (never a model feature): log ratio of the next 21 days' down / up semivariance
    f_neg, f_pos = neg[::-1].rolling(21).sum()[::-1].shift(-1), pos[::-1].rolling(21).sum()[::-1].shift(-1)
    out["fwd_sv"] = np.clip(np.log((f_neg + 1e-10) / (f_pos + 1e-10)), -3, 3)
    qn = list(p.qnames)
    for nme in ("skew63", "kurt63", "asset_pct", "dd233", "mom63"):
        out[nme] = p.qfeat[:, qn.index(nme)].astype(float)
    return pd.DataFrame({k: np.asarray(v, float) for k, v in out.items()})


def feature_matrix(d, panels):
    F = np.full((d.n, len(FEATS) + 1), np.nan)
    for ai, an in enumerate(md.ASSETS):
        m = np.where(d.asset_id == ai)[0]
        df = panel_features(panels[an])
        F[m] = df[FEATS + ["fwd_sv"]].to_numpy()[d.t_idx[m]]
    return F


class Head:
    """q' = m + mu(x) + (q - m) * exp(theta_lo(x)) below the median, * exp(theta_hi(x)) above it; mu, theta_lo, theta_hi linear in the standardised features."""

    def __init__(self, lam, p):
        self.lam, self.p = lam, p

    def _apply(self, X, q):
        m = q[:, MED:MED + 1]
        mu = X @ self.W[:, 0] + self.b[0]
        tl = X @ self.W[:, 1] + self.b[1]
        th = X @ self.W[:, 2] + self.b[2]
        sc = torch.cat([torch.exp(tl)[:, None].expand(-1, MED), torch.ones(len(X), 1), torch.exp(th)[:, None].expand(-1, NT - MED - 1)], 1)
        return m + mu[:, None] + (q - m) * sc

    def fit(self, X, q, y):
        X, q, y = (torch.as_tensor(a, dtype=torch.float32) for a in (X, q, y))
        self.W = torch.zeros(self.p, 3, requires_grad=True)
        self.b = torch.zeros(3, requires_grad=True)
        taus = torch.as_tensor(TAUS, dtype=torch.float32)[None]
        opt = torch.optim.Adam([self.W, self.b], lr=LR)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
        for _ in range(STEPS):
            opt.zero_grad()
            e = y[:, None] - self._apply(X, q)
            loss = torch.maximum(taus * e, (taus - 1) * e).mean() + self.lam * (self.W ** 2).sum()
            loss.backward()
            opt.step()
            sch.step()
        return self

    @torch.no_grad()
    def predict(self, X, q):
        return self._apply(torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(q, dtype=torch.float32)).numpy()


def fit_year(d, moe, F, cols, Y, lam, hi, own_year=False):
    """Refit the head at the start of year Y on rows whose outcome ended 32+ days before; returns the corrected curves of year Y (h index `hi`)."""
    cutoff = np.datetime64(f"{Y}-01-01") - EMB
    ok = np.isfinite(moe[:, hi]).all(1) & d.known & np.isfinite(d.y[:, hi])
    tr = np.where(ok & ((d.year == Y) if own_year else (d.date < cutoff)))[0]
    te = np.where(ok & (d.year == Y))[0]
    if len(tr) < MIN_ROWS or len(te) == 0:
        return None, None
    if cols:
        Xa = F[:, cols]
        mu, sd = np.nanmean(Xa[tr], 0), np.nanstd(Xa[tr], 0) + 1e-6
        Xs = np.nan_to_num(np.clip((Xa - mu) / sd, -4, 4), nan=0.0)
    else:
        Xs = np.zeros((d.n, 0))
    h = Head(lam, Xs.shape[1]).fit(Xs[tr], moe[tr, hi], d.y[tr, hi])
    return te, h.predict(Xs[te], moe[te, hi])


def walk(d, moe, F, cols, years, lam, hi=HI, own_year=False):
    out = np.full((d.n, NT), np.nan, dtype=np.float32)
    for Y in years:
        te, c = fit_year(d, moe, F, cols, Y, lam, hi, own_year)
        if te is not None:
            out[te] = c
    return out


def pin_tau(cur, y):
    e = y[:, None] - cur
    return np.maximum(TAUS * e, (TAUS - 1) * e)


def stats(cur, y):
    pt = pin_tau(cur, y)
    return dict(n=int(len(y)), pin=float(pt.mean()), pin05=float(pt[:, 0].mean()), pin95=float(pt[:, 18].mean()), pin25=float(pt[:, 4].mean()), pin75=float(pt[:, 14].mean()),
                cov90=float(((y >= cur[:, 0]) & (y <= cur[:, 18])).mean()), cov50=float(((y >= cur[:, 4]) & (y <= cur[:, 14])).mean()),
                tail_lo=float((y < cur[:, 0]).mean()), tail_hi=float((y > cur[:, 18]).mean()))


def rel(la, lb, dates, d, rows):
    g, lo, hi = block_bootstrap_rel(la, lb, dates)
    yr = d.year[rows]
    halves = {hn: float(1 - la[(yr >= h0) & (yr <= h1)].mean() / lb[(yr >= h0) & (yr <= h1)].mean()) for hn, (h0, h1) in HALVES.items()}
    per = {an: float(1 - la[d.asset_id[rows] == ai].mean() / lb[d.asset_id[rows] == ai].mean()) for ai, an in enumerate(md.ASSETS)}
    return dict(gain=float(g), lo=float(lo), hi=float(hi), halves=halves, per_asset=per, assets_better=int(sum(v > 0 for v in per.values())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--lam", type=float, default=None)
    ap.add_argument("--nulls", type=int, default=NULLS)
    a = ap.parse_args()
    d = get_data()
    moe = cached_curves(d)["moe"]
    panels = build_panels()
    worst = check_panels(d, panels)
    print("panel check (max rel s err, max qfeat err, max z21 err):", {k: tuple(f"{x:.1e}" for x in v) for k, v in list(worst.items())[:3]}, "...")
    F = feature_matrix(d, panels)
    cols = list(range(len(FEATS)))
    ok_all = d.known & np.isfinite(moe).all((1, 2))
    if a.dev:
        years = list(range(2012, 2016))
        sel = ok_all & np.isin(d.year, years)
        print(f"development years 2012-2015, rows {sel.sum()}; training from 2009")
        res = {"shipped": stats(moe[sel][:, HI], d.y[sel][:, HI])}
        c0 = walk(d, moe, F, [], years, 0.0)
        res["ASYM0"] = stats(c0[sel], d.y[sel][:, HI])
        print(f"  shipped MoE   pin {res['shipped']['pin']:.4f}  tails {res['shipped']['tail_lo']:.3f}/{res['shipped']['tail_hi']:.3f} cov90 {res['shipped']['cov90']:.3f}")
        print(f"  ASYM0 (constants only) pin {res['ASYM0']['pin']:.4f}  tails {res['ASYM0']['tail_lo']:.3f}/{res['ASYM0']['tail_hi']:.3f}")
        for lam in LAM_GRID:
            c = walk(d, moe, F, cols, years, lam)
            ss = sel & np.isfinite(c).all(1)
            res[f"ASYM_lam{lam}"] = stats(c[ss], d.y[ss][:, HI])
            r = res[f"ASYM_lam{lam}"]
            print(f"  ASYM lam={lam:<6} pin {r['pin']:.4f} (vs shipped {100*(1-r['pin']/res['shipped']['pin']):+.2f}%)  tails {r['tail_lo']:.3f}/{r['tail_hi']:.3f} p05 {r['pin05']:.4f} p95 {r['pin95']:.4f}")
        best = min(LAM_GRID, key=lambda l: res[f"ASYM_lam{l}"]["pin"])
        res["lam_by_rule"] = best
        print("lowest development pinball: lam =", best)
        json.dump(res, open(OUT / "idea11_dev.json", "w"), indent=1)
        return
    # ------------------------------ confirmation: one frozen run
    lam = a.lam
    assert lam in LAM_GRID, lam
    years = list(range(2016, 2027))
    sel = ok_all & np.isin(d.year, years)
    rows = np.where(sel)[0]
    y21, dates = d.y[rows, HI], d.date[rows]
    print(f"confirmation 2016-2026 rows {len(rows)}, frozen lam {lam}")
    curves = {"shipped": moe[rows, HI]}
    curves["ASYM0"] = walk(d, moe, F, [], years, 0.0)[rows]
    curves["ASYM"] = walk(d, moe, F, cols, years, lam)[rows]
    for gname, gf in GROUPS.items():
        curves["ASYM_" + gname] = walk(d, moe, F, [FEATS.index(x) for x in gf], years, lam)[rows]
    ok2 = np.all([np.isfinite(c).all(1) for c in curves.values()], axis=0)
    rows, y21, dates = rows[ok2], y21[ok2], dates[ok2]
    curves = {k: v[ok2] for k, v in curves.items()}
    print(f"rows scored by every variant: {len(rows)}")
    res = {"lam": lam, "n": int(len(rows)), "levels": {}, "levels_half": {}, "gains": {}, "tau_gain": {}}
    print(f"{'model':16s} {'pin21':>8s} {'p05':>7s} {'p95':>7s} {'cov90':>6s} {'cov50':>6s} {'tail lo':>8s} {'tail hi':>8s}")
    for k, c in curves.items():
        s = stats(c, y21)
        res["levels"][k] = s
        res["levels_half"][k] = {hn: stats(c[(d.year[rows] >= h0) & (d.year[rows] <= h1)], y21[(d.year[rows] >= h0) & (d.year[rows] <= h1)]) for hn, (h0, h1) in HALVES.items()}
        print(f"{k:16s} {s['pin']:8.4f} {s['pin05']:7.4f} {s['pin95']:7.4f} {s['cov90']:6.3f} {s['cov50']:6.3f} {s['tail_lo']:8.3f} {s['tail_hi']:8.3f}")
    loss = {k: pin_tau(c, y21).mean(1) for k, c in curves.items()}
    for lab, (n1, n2) in {"ASYM vs shipped": ("ASYM", "shipped"), "ASYM vs ASYM0": ("ASYM", "ASYM0"), "ASYM0 vs shipped": ("ASYM0", "shipped"),
                          **{f"ASYM_{g} vs shipped": (f"ASYM_{g}", "shipped") for g in GROUPS}, **{f"ASYM_{g} vs ASYM0": (f"ASYM_{g}", "ASYM0") for g in GROUPS}}.items():
        g = rel(loss[n1], loss[n2], dates, d, rows)
        res["gains"][lab] = g
        print(f"  {lab:28s} {100*g['gain']:+.3f}% [{100*g['lo']:+.3f}, {100*g['hi']:+.3f}]  halves " + ", ".join(f"{k} {100*v:+.2f}%" for k, v in g["halves"].items()) + f"  assets better {g['assets_better']}/9")
    ptA, ptS = pin_tau(curves["ASYM"], y21), pin_tau(curves["shipped"], y21)
    res["tau_gain"] = {f"{t:.2f}": float(1 - ptA[:, i].mean() / ptS[:, i].mean()) for i, t in enumerate(TAUS)}
    print("per-tau gain of ASYM vs shipped:", " ".join(f"{t}:{100*v:+.1f}%" for t, v in res["tau_gain"].items()))
    # tail coverage in the extremes of the semivariance ratio (does the shipped band miss unevenly by state, and does ASYM repair it?)
    svq = np.nanquantile(F[rows, FEATS.index("sv_ratio63")], [1 / 3, 2 / 3])
    res["tail_by_state"] = {}
    for nm, m in (("sv63 low (more upside var)", F[rows, FEATS.index("sv_ratio63")] <= svq[0]), ("sv63 high (more downside var)", F[rows, FEATS.index("sv_ratio63")] >= svq[1])):
        res["tail_by_state"][nm] = {k: [float((y21[m] < c[m, 0]).mean()), float((y21[m] > c[m, 18]).mean())] for k, c in curves.items() if k in ("shipped", "ASYM0", "ASYM")}
        print(f"  tails (lo/hi) when {nm}:", ", ".join(f"{k} {v[0]:.3f}/{v[1]:.3f}" for k, v in res["tail_by_state"][nm].items()))
    # other horizons (reported)
    for hi_, hn in ((0, 5), (1, 10), (2, 15)):
        ca = walk(d, moe, F, cols, years, lam, hi=hi_)[rows]
        okh = np.isfinite(ca).all(1) & np.isfinite(d.y[rows, hi_])
        ls, la_ = pin_tau(moe[rows, hi_][okh], d.y[rows, hi_][okh]).mean(), pin_tau(ca[okh], d.y[rows, hi_][okh]).mean()
        res[f"h{hn}_gain"] = float(1 - la_ / ls)
        print(f"  h={hn}: ASYM vs shipped {100*(1-la_/ls):+.2f}%")
    # canaries
    for nm, own, fcols in (("oracle (fit on the scored year's own outcomes, same features)", True, cols), ("leak (adds the FUTURE 21-day semivariance ratio as a feature)", False, cols + [len(FEATS)])):
        cc = walk(d, moe, F, fcols, years, lam, own_year=own)[rows]
        s2 = np.isfinite(cc).all(1)
        gg = 1 - pin_tau(cc[s2], y21[s2]).mean() / pin_tau(curves["shipped"][s2], y21[s2]).mean()
        res["canary " + nm] = float(gg)
        print(f"  canary {nm}: gain vs shipped {100*gg:+.2f}%")
    # rolled-feature nulls: each asset's feature rows circularly shifted by a random multiple of 30 rows-of-2-days (>= 60 days)
    rng = np.random.default_rng(20261002)
    nulls = []
    base_pin = pin_tau(curves["shipped"], y21).mean()
    for b in range(a.nulls):
        Fn = F.copy()
        for ai in range(len(md.ASSETS)):
            idx = np.where(d.asset_id == ai)[0]
            Fn[idx] = np.roll(F[idx], int(rng.integers(2, 21)) * 15, axis=0)
        cn = walk(d, moe, Fn, cols, years, lam)[rows]
        s2 = np.isfinite(cn).all(1)
        nulls.append(float(1 - pin_tau(cn[s2], y21[s2]).mean() / pin_tau(curves["shipped"][s2], y21[s2]).mean()))
    res["null_gains"] = nulls
    p95 = float(np.percentile(nulls, 95)) if nulls else float("nan")
    print(f"rolled-feature nulls ({len(nulls)}): mean {100*np.mean(nulls):+.3f}% p95 {100*p95:+.3f}% max {100*max(nulls):+.3f}%")
    g, g0 = res["gains"]["ASYM vs shipped"], res["gains"]["ASYM vs ASYM0"]
    cond = {"gain>=0.5%": g["gain"] >= 0.005, "CI>0": g["lo"] > 0, "both halves>0": all(v > 0 for v in g["halves"].values()), "assets>=6": g["assets_better"] >= 6,
            "beats ASYM0 (CI>0)": g0["lo"] > 0, "above null p95": g["gain"] > p95}
    res["pass_conditions"] = {k: bool(v) for k, v in cond.items()}
    res["PASS"] = bool(all(cond.values()))
    print("pass conditions:", res["pass_conditions"])
    print("VERDICT:", "PASS" if res["PASS"] else ("INCONCLUSIVE" if (g["gain"] >= 0.005 and not res["PASS"]) else "FAIL"))
    json.dump(res, open(OUT / "idea11_confirm.json", "w"), indent=1)


if __name__ == "__main__":
    main()
