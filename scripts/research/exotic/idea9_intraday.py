# Lane A idea 9 (exotic round 2): intraday realized volatility (Binance 5-minute bars, BTC + ETH) as inputs to the volatility expert and the band.
# The design is FROZEN in RESULTS.md ("Idea 9 ... PREREGISTERED"). Usage:  python idea9_intraday.py --dev        (scoring years 2020-2021, bug check, nothing tuned)
#                                                                          python idea9_intraday.py --confirm    (scoring years 2022-2026, ONE run)
import sys, json, argparse
from common import *
import pandas as pd
from moe_eval import block_bootstrap_rel
import intraday_features as itf
from exo_common import SNAP

ASSET_NAMES = ["BTC", "ETH"]
SYM = {"BTC": "BTCUSDT", "ETH": "ETHUSDT"}
EMB = np.timedelta64(32, "D")
LAM = 50.0                      # the shipped HAR model's ridge penalty
NB = 30                         # rolled-feature null draws
RNG_SEED = 20261002
HAR_NAMES = ["vr_5_21", "vr_21_63", "vr_21_252", "s_rel", "asset_pct", "global_pct", "asset_pct_d21", "mom5", "mom21", "dd233", "skew63", "kurt63",
             "ctx_vix", "ctx_vix_term", "ctx_move", "ctx_skew", "ctx_c10_3m", "ctx_hyg_lqd_m21", "ctx_dxy_r63", "ctx_spx_dd252", "ctx_spx_rv21",
             "ctx_cu_gold_m63", "ctx_oil_r63", "ctx_nfci"]
H_IDX = [h - 1 for h in md.H_GRID]


def build_rows():
    """All daily bars of BTC and ETH (frozen snapshot, final bar dropped as in the MoE research) with the baseline HAR features, the intraday features,
    the daily-range control features, the z outcomes and the forward realised volatilities."""
    ctx = md.load_context(SNAP / "market_context_1d.csv")
    panels = md.build_all(ASSET_NAMES, data_dir=SNAP, ctx=ctx, drop_last=True)
    rows = []
    for ai, a in enumerate(ASSET_NAMES):
        p = panels[a]
        qn = list(p.qnames)
        X_base = p.qfeat[:, [qn.index(c) for c in HAR_NAMES]].astype(np.float64)
        oh = md.load_ohlcv(a, SNAP, drop_last=True)
        assert (oh.index == p.dates).all()
        s_ser = pd.Series(p.s, index=p.dates)
        k = itf.load_5m(SYM[a])
        dm = itf.daily_measures(k)
        X_int = itf.features(dm, s_ser)
        X_rng = itf.range_features(pd.DataFrame({"high": oh["high"], "low": oh["low"], "s": s_ser}))
        N = p.n
        sq = p.lr ** 2
        cs = np.r_[0.0, np.cumsum(sq)]
        rv = np.full(N, np.nan)
        rv[: N - 21] = np.sqrt((cs[22:] - cs[1: N - 20]) / 21)
        fwd_int = itf.forward_rv_intraday(dm, p.dates)
        rows.append(dict(asset=np.full(N, ai), t=np.arange(N), date=p.dates.values.astype("datetime64[D]"), Xb=X_base, Xi=X_int, Xr=X_rng, s=p.s,
                         y=p.zpath[:, H_IDX], rv=rv, rv_int=fwd_int, panel=p))
    R = {k: np.concatenate([r[k] for r in rows]) for k in rows[0] if k != "panel"}
    R["panels"] = {a: r["panel"] for a, r in zip(ASSET_NAMES, rows)}
    R["year"] = R["date"].astype("datetime64[Y]").astype(int) + 1970
    R["known"] = np.isfinite(R["y"]).all(1) & np.isfinite(R["rv"]) & (R["s"] > 0)
    R["common"] = R["known"] & np.isfinite(R["Xi"]).all(1) & np.isfinite(R["Xr"]).all(1) & (np.isfinite(R["Xb"]).sum(1) >= 20)
    return R


def link_to_ds(R, d, cu):
    """Index of the panel row of every BTC / ETH query of the MoE research dataset (every 2nd bar), the shipped mixture and V_g curves there."""
    out = []
    for ai in range(2):
        m = np.where(d.asset_id == ai)[0]
        base = np.where(R["asset"] == ai)[0]
        out.append(np.c_[m, base[d.t_idx[m]]])
    ij = np.concatenate(out)
    di, ri = ij[:, 0], ij[:, 1]
    assert (R["date"][ri] == d.date[di]).all()
    err = np.nanmax(np.abs(R["Xb"][ri] - d.har_raw[di].astype(np.float64)))
    ey = np.nanmax(np.abs(R["y"][ri][:, 3] - d.y[di][:, 3]))
    return di, ri, float(err), float(ey)


def fit_predict(R, X, years, rows_eval, target="rv", lam=LAM):
    """Annual walk-forward: for scoring year Y refit the HAR volatility expert on the rows whose 21-bar outcome ended 32+ days before Y-01-01 (rows with
    common features), predict the evaluation rows of year Y. Returns the log-scale [n_eval] and the curves [n_eval, 4, 19] (NaN outside the years)."""
    n = len(rows_eval)
    m_out = np.full(n, np.nan)
    c_out = np.full((n, 4, mm.NT), np.nan, dtype=np.float32)
    tgt = R["rv"] if target == "rv" else R["rv_int"]
    okrows = R["common"] & np.isfinite(tgt)
    last = None
    for Y in years:
        cutoff = np.datetime64(f"{Y}-01-01") - EMB
        tr = np.where(okrows & (R["date"] < cutoff))[0]
        te = np.where(R["year"][rows_eval] == Y)[0]
        if len(tr) < 600 or len(te) == 0:
            continue
        mdl = mm.HarVol(lam).fit(X[tr], tgt[tr] / R["s"][tr], R["y"][tr])
        ri = rows_eval[te]
        m_out[te] = mdl.log_scale(X[ri])
        c_out[te] = mdl.predict(X[ri])
        last = mdl
    return m_out, c_out, last


def score_rows(cur, y):
    return pinball_np(cur, y)


def gain(la, lb, dates, asset, year, halves, n_boot=1000):
    g, lo, hi = block_bootstrap_rel(la, lb, dates, n=n_boot)
    hv = {}
    for hn, (h0, h1) in halves.items():
        m = (year >= h0) & (year <= h1)
        hv[hn] = float(1 - la[m].mean() / lb[m].mean())
    pa = {ASSET_NAMES[a]: float(1 - la[asset == a].mean() / lb[asset == a].mean()) for a in range(2)}
    return dict(gain=float(g), lo=float(lo), hi=float(hi), halves=hv, per_asset=pa)


def cover(cur, y):
    return dict(cov90=float(((y[:, 3] >= cur[:, 3, 0]) & (y[:, 3] <= cur[:, 3, 18])).mean()),
                cov50=float(((y[:, 3] >= cur[:, 3, 4]) & (y[:, 3] <= cur[:, 3, 14])).mean()),
                tail_lo=float((y[:, 3] < cur[:, 3, 0]).mean()), tail_hi=float((y[:, 3] > cur[:, 3, 18]).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--nulls", type=int, default=NB)
    a = ap.parse_args()
    if a.dev:
        years, halves, tag = [2020, 2021], {"2020": (2020, 2020), "2021": (2021, 2021)}, "dev"
    else:
        years, halves, tag = list(range(2022, 2027)), {"2022-2023": (2022, 2023), "2024-2026": (2024, 2026)}, "confirm"
    R = build_rows()
    d = get_data()
    cu = cached_curves(d)
    di, ri, err_x, err_y = link_to_ds(R, d, cu)
    print(f"panel check: max |HAR feature diff| vs research dataset {err_x:.2e}, max |z21 diff| {err_y:.2e}")
    moe_all, vg_all = cu["moe"][di], cu["vg"][di]
    sel = np.isin(R["year"][ri], years) & R["known"][ri] & R["common"][ri] & np.isfinite(moe_all).all((1, 2))
    di, ri, moe_ref, vg_ref = di[sel], ri[sel], moe_all[sel], vg_all[sel]
    print(f"{tag}: scoring years {years[0]}-{years[-1]}, evaluation rows {len(ri)} (BTC {(R['asset'][ri]==0).sum()}, ETH {(R['asset'][ri]==1).sum()}); training rows total {R['common'].sum()}")
    # ---- causality: truncation test of the intraday features (done on real data, before anything is scored)
    for ai, an in enumerate(ASSET_NAMES):
        p = R["panels"][an]
        k = itf.load_5m(SYM[an])
        cut = int(np.datetime64("2021-06-15").astype(int))
        e, nflag = itf.truncation_test(k, None, cut, pd.Series(p.s, index=p.dates))
        print(f"truncation test {an}: max |feature difference| after deleting all 5-minute data after 2021-06-15 = {e:.2e} (finite-pattern mismatches {nflag})")
        assert e < 1e-12 and nflag == 0
    Xb, Xi, Xr = R["Xb"], R["Xi"], R["Xr"]
    X = {"BASE": Xb, "CTRL": np.c_[Xb, Xr], "EXT": np.c_[Xb, Xi]}
    models = {}
    for nm, XX in X.items():
        models[nm] = fit_predict(R, XX, years, ri)
    models["EXT_T"] = fit_predict(R, X["EXT"], years, ri, target="rv_int")
    y = R["y"][ri]
    dates, asset, year = R["date"][ri], R["asset"][ri], R["year"][ri]
    pin = {nm: score_rows(models[nm][1], y) for nm in models}
    pin["MoE"], pin["V_g"] = score_rows(moe_ref, y), score_rows(vg_ref, y)
    delta = models["EXT"][0] - models["BASE"][0]
    band = moe_ref * np.exp(delta)[:, None, None]
    pin["MoE_x_EXT"] = score_rows(band, y)
    delta_t = models["EXT_T"][0] - models["BASE"][0]
    band_t = moe_ref * np.exp(delta_t)[:, None, None]
    pin["MoE_x_EXT_T"] = score_rows(band_t, y)
    delta_c = models["CTRL"][0] - models["BASE"][0]
    pin["MoE_x_CTRL"] = score_rows(moe_ref * np.exp(delta_c)[:, None, None], y)
    print(f"\npinball at h=21 (pooled, lower is better) and coverage:")
    cur_of = {"BASE": models["BASE"][1], "CTRL": models["CTRL"][1], "EXT": models["EXT"][1], "EXT_T": models["EXT_T"][1], "MoE": moe_ref, "V_g": vg_ref, "MoE_x_EXT": band,
              "MoE_x_EXT_T": band_t, "MoE_x_CTRL": moe_ref * np.exp(delta_c)[:, None, None]}
    res = {"tag": tag, "years": years, "n": int(len(ri)), "panel_check": [err_x, err_y], "levels": {}, "gains": {}}
    for nm, p in pin.items():
        cv = cover(cur_of[nm], y)
        res["levels"][nm] = dict(pin21=float(p[:, 3].mean()), pin_h=[float(x) for x in p.mean(0)], **cv)
        print(f"  {nm:12s} pin21 {p[:, 3].mean():.4f}  h5/10/15 {p[:, 0].mean():.4f}/{p[:, 1].mean():.4f}/{p[:, 2].mean():.4f}  cov90 {cv['cov90']:.3f} cov50 {cv['cov50']:.3f} tails {cv['tail_lo']:.3f}/{cv['tail_hi']:.3f}")
    pairs = {"R1 EXT vs BASE": ("EXT", "BASE"), "R2 MoE*EXT vs MoE": ("MoE_x_EXT", "MoE"), "CTRL vs BASE": ("CTRL", "BASE"), "EXT vs CTRL": ("EXT", "CTRL"),
             "EXT_T vs BASE": ("EXT_T", "BASE"), "EXT_T vs EXT": ("EXT_T", "EXT"), "MoE*EXT_T vs MoE": ("MoE_x_EXT_T", "MoE"), "MoE*CTRL vs MoE": ("MoE_x_CTRL", "MoE"),
             "BASE vs MoE": ("BASE", "MoE"), "EXT vs MoE": ("EXT", "MoE"), "EXT vs V_g": ("EXT", "V_g")}
    print("\nrelative pinball gain at h=21 (positive = first is better), 95% block bootstrap (21-day blocks), halves, per asset:")
    for lab, (n1, n2) in pairs.items():
        g = gain(pin[n1][:, 3], pin[n2][:, 3], dates, asset, year, halves)
        res["gains"][lab] = g
        print(f"  {lab:20s} {100*g['gain']:+.2f}% [{100*g['lo']:+.2f}, {100*g['hi']:+.2f}]  halves " + ", ".join(f"{k} {100*v:+.2f}%" for k, v in g["halves"].items()) +
              "  assets " + ", ".join(f"{k} {100*v:+.2f}%" for k, v in g["per_asset"].items()))
    # ---- per-tau gains of the primary band test (is the effect in the tails?)
    e = y[:, 3, None] - band[:, 3]
    pe = np.maximum(TAUS * e, (TAUS - 1) * e).mean(0)
    e0 = y[:, 3, None] - moe_ref[:, 3]
    p0 = np.maximum(TAUS * e0, (TAUS - 1) * e0).mean(0)
    res["R2_gain_by_tau"] = [float(x) for x in (1 - pe / p0)]
    # ---- rolled-feature nulls: the intraday columns circularly shifted by random multiples of 30 days within each asset (same autocorrelation, no alignment)
    rng = np.random.default_rng(RNG_SEED)
    null_r1, null_r2 = [], []
    for b in range(a.nulls):
        Xn = Xi.copy()
        for ai in range(2):
            idx = np.where((R["asset"] == ai) & R["common"])[0]
            sh = int(rng.integers(2, 21)) * 30
            Xn[idx] = np.roll(Xi[idx], sh, axis=0)
        mn = fit_predict(R, np.c_[Xb, Xn], years, ri)
        pn = score_rows(mn[1], y)[:, 3]
        null_r1.append(float(1 - pn.mean() / pin["BASE"][:, 3].mean()))
        bn = moe_ref * np.exp(mn[0] - models["BASE"][0])[:, None, None]
        null_r2.append(float(1 - score_rows(bn, y)[:, 3].mean() / pin["MoE"][:, 3].mean()))
    res["null_R1"], res["null_R2"] = null_r1, null_r2
    p95_1, p95_2 = (float(np.percentile(v, 95)) for v in (null_r1, null_r2))
    print(f"\nrolled-feature nulls ({a.nulls}): R1 gain mean {100*np.mean(null_r1):+.2f}% p95 {100*p95_1:+.2f}% max {100*max(null_r1):+.2f}%;  R2 gain mean {100*np.mean(null_r2):+.2f}% p95 {100*p95_2:+.2f}% max {100*max(null_r2):+.2f}%")
    # ---- leak canary: the intraday features of day t+21 (a window that contains the forecast period) must give a large, flagged gain
    Xleak = Xi.copy()
    for ai in range(2):
        idx = np.where(R["asset"] == ai)[0]
        Xleak[idx[:-21]] = Xi[idx[21:]]
        Xleak[idx[-21:]] = np.nan
    Rl = dict(R)
    Rl["common"] = R["common"] & np.isfinite(Xleak).all(1)
    ml = fit_predict(Rl, np.c_[Xb, Xleak], years, ri)
    pl = score_rows(ml[1], y)[:, 3]
    gl = 1 - pl.mean() / pin["BASE"][:, 3].mean()
    res["canary_leak_gain"] = float(gl)
    # ceiling of the whole pipeline: the TRUE future close-to-close log realised vol (the regression target itself) as an extra feature
    Xo = np.c_[Xb, np.log(R["rv"] / R["s"])]
    mo_ = fit_predict(R, Xo, years, ri)
    go = 1 - score_rows(mo_[1], y)[:, 3].mean() / pin["BASE"][:, 3].mean()
    res["canary_oracle_ceiling_gain"] = float(go)
    res["canary_flagged"] = bool(gl >= 0.25 * go)
    print(f"leak canary (intraday features 21 days in the FUTURE): gain vs BASE {100*gl:+.2f}%;  pipeline ceiling (true future realised vol as a feature) {100*go:+.2f}%;  flagged (>= 25% of ceiling): {res['canary_flagged']}")
    # ---- verdict
    g1, g2 = res["gains"]["R1 EXT vs BASE"], res["gains"]["R2 MoE*EXT vs MoE"]
    def cond(g, mn, p95):
        c = {f"gain>={100*mn:.1f}%": g["gain"] >= mn, "CI>0": g["lo"] > 0, "both halves>0": all(v > 0 for v in g["halves"].values()),
             "both assets>0": all(v > 0 for v in g["per_asset"].values()), "above null p95": g["gain"] > p95}
        return {k: bool(v) for k, v in c.items()}
    c1, c2 = cond(g1, 0.01, p95_1), cond(g2, 0.005, p95_2)
    res["R1_conditions"], res["R2_conditions"] = c1, c2
    print("R1 conditions:", c1)
    print("R2 conditions:", c2)
    res["R1_pass"], res["R2_pass"] = bool(all(c1.values())), bool(all(c2.values()))
    # coefficients of the final EXT model (standardised)
    mdl = models["EXT"][2]
    if mdl is not None:
        names = HAR_NAMES + itf.FEATS
        beta = mdl.beta[1:]
        res["EXT_beta_std"] = dict(zip(names, [float(x) for x in beta]))
        print("EXT standardised coefficients (final fit):", ", ".join(f"{n} {b:+.3f}" for n, b in zip(names, beta) if n in itf.FEATS or abs(b) > 0.15))
    json.dump(res, open(OUT / f"idea9_{tag}.json", "w"), indent=1)
    print("saved", OUT / f"idea9_{tag}.json")


if __name__ == "__main__":
    main()
