# Lane A idea 6 (exotic round 2026-10-02): free on-chain (CoinMetrics community) and DVOL (Deribit) information for BTC / ETH, paired A/B against the shipped
# market-context direction model (D1) and the shipped HAR volatility expert of the MoE (R1). See RESULTS.md (preregistration).
# Needs fetch_new_info.py first (writes scripts/research/_work/exotic/cm_*.csv, dvol_*.csv). Usage: python onchain_test.py [--nulls 30]
import json, argparse, sys
from common import *
import pandas as pd
sys.path.insert(0, str(ROOT / "scripts" / "research"))
from sklearn.metrics import roc_auc_score
from core import regime_model as rm
from core.timesfm_backtest import ASSETS as RM_ASSETS
from core import market_context as mc
import exp_common as ec
from walk_forward import HAR_COLS

ONCHAIN = ["mvrv_lvl", "mvrv_pct", "mvrv_d30", "nf7", "nf30", "exsup_d30", "adr_d30", "tx_d30"]
DVOL = ["dvol_lvl", "dvol_vrp"]
EMBARGO = rm.EMBARGO_DAYS
C_LR = 0.02
LAM = 50.0


def zroll(x, win=365, minp=120):
    return (x - x.rolling(win, min_periods=minp).mean()) / (x.rolling(win, min_periods=minp).std() + 1e-12)


def asset_features(a):
    """Daily frame of the 8 on-chain + 2 DVOL features of BTC / ETH, ALREADY lagged one day (value of day D is first usable on day D+1)."""
    cm = pd.read_csv(OUT / f"cm_{a.lower()}.csv", index_col=0, parse_dates=True)
    cm = cm.reindex(pd.date_range(cm.index.min(), cm.index.max(), freq="D"))
    F = pd.DataFrame(index=cm.index)
    mv = cm["CapMVRVCur"]
    F["mvrv_lvl"] = np.log(mv)
    F["mvrv_pct"] = md.expanding_rank(F["mvrv_lvl"].to_numpy(float), min_hist=365)
    F["mvrv_d30"] = F["mvrv_lvl"] - F["mvrv_lvl"].shift(30)
    nf = (cm["FlowInExUSD"] - cm["FlowOutExUSD"]) / cm["CapMrktCurUSD"]
    F["nf7"] = zroll(nf.rolling(7).sum())
    F["nf30"] = zroll(nf.rolling(30).sum())
    sx = np.log(cm["SplyExNtv"].where(cm["SplyExNtv"] > 0))
    F["exsup_d30"] = sx - sx.shift(30)
    ad = cm["AdrActCnt"]
    F["adr_d30"] = np.log(ad.rolling(30).mean()) - np.log(ad.rolling(90).mean())
    tx = cm["TxCnt"]
    F["tx_d30"] = np.log(tx.rolling(30).mean()) - np.log(tx.rolling(90).mean())
    dv = pd.read_csv(OUT / f"dvol_{a.lower()}.csv", index_col=0, parse_dates=True)["dvol"].reindex(F.index)
    px = md.load_ohlcv(a, drop_last=True)["close"]
    px.index = px.index.normalize()
    px = px.reindex(F.index)
    rv = np.log(px).diff().rolling(30).std() * np.sqrt(365.0)
    F["dvol_lvl"] = np.log(dv / 100.0)
    F["dvol_vrp"] = np.log(dv / 100.0) - np.log(rv)
    return F.shift(1)


def roll_frame(F, k):
    return pd.DataFrame(np.roll(F.to_numpy(), k, axis=0), index=F.index, columns=F.columns)


def merge_feats(df, FF, cols):
    """df has 'date' and 'asset_id' (string names); FF = {asset name -> lagged daily frame}."""
    parts = []
    for a, F in FF.items():
        g = df[df["asset_id"] == a].sort_values("date")
        if g.empty:
            continue
        R = F[cols].reset_index().rename(columns={"index": "date"})
        parts.append(pd.merge_asof(g, R, on="date", direction="backward", tolerance=pd.Timedelta(days=7)))
    return pd.concat(parts, ignore_index=True).sort_values(["date", "asset_id"]).reset_index(drop=True)


# ------------------------------------------------------------------------------------------- D1 / D2 direction
def fit_pred(tr, te, feats):
    m = rm._RegimeLogit(feats, RM_ASSETS, C_LR).fit(tr[feats].values, tr["asset_id"].values, tr["y"].values)
    return m.predict_proba(te[feats].values, te["asset_id"].values)


def dir_walk(g, extras, first_year, min_train, with_base=True):
    out = []
    for Y in range(first_year, int(g["date"].dt.year.max()) + 1):
        t0, t1 = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y+1}-01-01")
        tr = g[g["date"] <= t0 - pd.Timedelta(days=EMBARGO)]
        te = g[(g["date"] >= t0) & (g["date"] < t1)]
        if len(tr) < min_train or te.empty or tr["y"].nunique() < 2:
            continue
        te = te.copy()
        if with_base:
            te["p_grp"] = fit_pred(tr, te, list(mc.FEATURES))
        te["p_ext"] = fit_pred(tr, te, list(mc.FEATURES) + extras)
        out.append(te)
    return pd.concat(out) if out else None


def auc_diff(T, a, b, mask=None):
    m = np.ones(len(T), bool) if mask is None else mask
    y = T["y"].values[m]
    return roc_auc_score(y, T[a].values[m]) - roc_auc_score(y, T[b].values[m])


def direction(D, FF, extras, name, first_year, min_train, halves, nnull, rng):
    g0 = D[D["asset_id"].isin(list(FF))].copy()
    g = merge_feats(g0, FF, extras)
    g = g[g[extras].notna().mean(axis=1) >= 0.5]
    g = g[g["date"] >= g.loc[g[extras].notna().any(axis=1), "date"].min()]
    T = dir_walk(g, extras, first_year, min_train)
    T = T.merge(D.attrs["pool"], on=["date", "asset_id"], how="inner")
    T["yr"] = T["date"].dt.year
    res = {"name": name, "rows": int(len(T)), "years": f"{T.yr.min()}-{T.yr.max()}", "AUC_pool": roc_auc_score(T.y, T.p_pool), "AUC_grp": roc_auc_score(T.y, T.p_grp), "AUC_ext": roc_auc_score(T.y, T.p_ext)}
    for ref in ("p_pool", "p_grp"):
        d_, lo, hi = ec.boot(T, "p_ext", ref, n=1000)
        res[f"d_vs_{ref[2:]}"] = {"d": float(auc_diff(T, "p_ext", ref)), "lo": float(lo), "hi": float(hi)}
        res[f"d_vs_{ref[2:]}"]["halves"] = {h: float(auc_diff(T, "p_ext", ref, ((T.yr >= a) & (T.yr <= b)).values)) for h, (a, b) in halves.items()}
        res[f"d_vs_{ref[2:]}"]["assets"] = {a: float(auc_diff(T, "p_ext", ref, (T.asset_id == a).values)) for a in FF}
    # rolled-feature null (dAUC ext vs grp on the same rows)
    nulls = []
    for i in range(nnull):
        FR = {a: roll_frame(F, int(rng.integers(180, len(F) - 180) // 30 * 30)) for a, F in FF.items()}
        gr = merge_feats(g0, FR, extras)
        gr = gr[gr[extras].notna().mean(axis=1) >= 0.5]
        Tr = dir_walk(gr, extras, first_year, min_train, with_base=False)
        if Tr is None:
            continue
        Tm = Tr[["date", "asset_id", "y", "p_ext"]].merge(T[["date", "asset_id", "p_grp"]], on=["date", "asset_id"])
        if len(Tm) > 200:
            nulls.append(roc_auc_score(Tm.y, Tm.p_ext) - roc_auc_score(Tm.y, Tm.p_grp))
    res["null_d_vs_grp"] = {"n": len(nulls), "mean": float(np.mean(nulls)), "p95": float(np.percentile(nulls, 95)), "max": float(np.max(nulls))}
    # future-shift canary: features 21 days ahead (leak)
    FL = {a: F.shift(-21) for a, F in FF.items()}
    gl = merge_feats(g0, FL, extras)
    gl = gl[gl[extras].notna().mean(axis=1) >= 0.5]
    Tl = dir_walk(gl, extras, first_year, min_train, with_base=False)
    Tm = Tl[["date", "asset_id", "y", "p_ext"]].merge(T[["date", "asset_id", "p_grp"]], on=["date", "asset_id"])
    res["canary_future21_d_vs_grp"] = float(roc_auc_score(Tm.y, Tm.p_ext) - roc_auc_score(Tm.y, Tm.p_grp))
    p = res["d_vs_pool"]
    res["pass_conditions"] = {"dAUC_vs_pool>=0.004": p["d"] >= 0.004, "CI_lo>0": p["lo"] > 0, "halves>0": all(v > 0 for v in p["halves"].values()),
                              "assets>0": all(v > 0 for v in p["assets"].values()), "dAUC_vs_grp>0": res["d_vs_grp"]["d"] > 0,
                              "above null p95": res["d_vs_grp"]["d"] > res["null_d_vs_grp"]["p95"]}
    res["pass"] = bool(all(res["pass_conditions"].values()))
    return res


# ------------------------------------------------------------------------------------------- R1 / R2 range
def rng_block_boot(la, lb, dates, n=1000, seed=0):
    from moe_eval import block_bootstrap_rel
    return block_bootstrap_rel(la, lb, dates, n=n, seed=seed)


def range_walk(d, X_base, X_ext, rows, first_year, min_train):
    pb = np.full((d.n, 4, 19), np.nan, dtype=np.float32)
    pe = pb.copy()
    for Y in range(first_year, 2027):
        cutoff = np.datetime64(f"{Y}-01-01") - np.timedelta64(EMBARGO, "D")
        tr = rows[(d.date[rows] < cutoff) & d.known[rows]]
        te = rows[d.year[rows] == Y]
        if len(tr) < min_train or len(te) == 0:
            continue
        for X, P in ((X_base, pb), (X_ext, pe)):
            m = mm.HarVol(LAM).fit(X[tr], d.rv_over_s[tr], d.y[tr])
            P[te] = m.predict(X[te])
    return pb, pe


def rng_test(d, cu, FF, extras, name, first_year, min_train, halves, nnull, rng):
    ids = [md.ASSETS.index(a) for a in FF]
    rows = np.where(np.isin(d.asset_id, ids) & d.known & np.isfinite(d.rv21f))[0]
    df = pd.DataFrame({"i": rows, "date": pd.to_datetime(d.date[rows].astype("datetime64[ns]")), "asset_id": [md.ASSETS[a] for a in d.asset_id[rows]]})

    def feats(FFx):
        mrg = merge_feats(df, FFx, extras).set_index("i").reindex(rows)
        X = np.full((d.n, len(extras)), np.nan)
        X[rows] = mrg[extras].to_numpy(float)
        return X

    base = d.har_raw.astype(np.float64)
    Xe = feats(FF)
    ok_rows = rows[np.isfinite(Xe[rows]).mean(1) >= 0.5]
    pb, pe = range_walk(d, base, np.column_stack([base, Xe]), ok_rows, first_year, min_train)
    sel = ok_rows[np.isfinite(pb[ok_rows]).all((1, 2)) & np.isfinite(pe[ok_rows]).all((1, 2))]
    y = d.y[sel]
    lb, le = pinball_np(pb[sel], y)[:, 3], pinball_np(pe[sel], y)[:, 3]
    lm = pinball_np(cu["moe"][sel], y)[:, 3] if np.isfinite(cu["moe"][sel]).all() else None
    yr = d.year[sel]
    g, lo, hi = rng_block_boot(le, lb, d.date[sel])
    res = {"name": name, "rows": int(len(sel)), "years": f"{yr.min()}-{yr.max()}", "pin_base": float(lb.mean()), "pin_ext": float(le.mean()),
           "gain_vs_base": {"g": float(g), "lo": float(lo), "hi": float(hi),
                            "halves": {h: float(1 - le[(yr >= a) & (yr <= b)].mean() / lb[(yr >= a) & (yr <= b)].mean()) for h, (a, b) in halves.items()},
                            "assets": {a: float(1 - le[d.asset_id[sel] == md.ASSETS.index(a)].mean() / lb[d.asset_id[sel] == md.ASSETS.index(a)].mean()) for a in FF}}}
    fin = np.isfinite(cu["moe"][sel]).all((1, 2))
    if fin.any():
        lmm = pinball_np(cu["moe"][sel][fin], y[fin])[:, 3]
        res["pin_shipped_moe_same_rows"] = float(lmm.mean())
        res["n_moe_rows"] = int(fin.sum())
        res["ext_vs_shipped_moe"] = float(1 - le[fin].mean() / lmm.mean())
        res["base_vs_shipped_moe"] = float(1 - lb[fin].mean() / lmm.mean())
    nulls = []
    for i in range(nnull):
        FR = {a: roll_frame(F, int(rng.integers(180, len(F) - 180) // 30 * 30)) for a, F in FF.items()}
        Xr = feats(FR)
        _, per = range_walk(d, base, np.column_stack([base, Xr]), ok_rows, first_year, min_train)
        s2 = sel[np.isfinite(per[sel]).all((1, 2))]
        if len(s2) < 200:
            continue
        lr_ = pinball_np(per[s2], d.y[s2])[:, 3]
        lb2 = pinball_np(pb[s2], d.y[s2])[:, 3]
        nulls.append(1 - lr_.mean() / lb2.mean())
    res["null_gain"] = {"n": len(nulls), "mean": float(np.mean(nulls)), "p95": float(np.percentile(nulls, 95)), "max": float(np.max(nulls))}
    # canary: future 21-day shift
    Xl = feats({a: F.shift(-21) for a, F in FF.items()})
    _, pl = range_walk(d, base, np.column_stack([base, Xl]), ok_rows, first_year, min_train)
    s2 = sel[np.isfinite(pl[sel]).all((1, 2))]
    res["canary_future21_gain"] = float(1 - pinball_np(pl[s2], d.y[s2])[:, 3].mean() / pinball_np(pb[s2], d.y[s2])[:, 3].mean())
    gb = res["gain_vs_base"]
    res["pass_conditions"] = {"gain>=1%": gb["g"] >= 0.01, "CI_lo>0": gb["lo"] > 0, "halves>0": all(v > 0 for v in gb["halves"].values()),
                              "assets>0": all(v > 0 for v in gb["assets"].values()), "above null p95": gb["g"] > res["null_gain"]["p95"]}
    res["pass"] = bool(all(res["pass_conditions"].values()))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nulls", type=int, default=30)
    a = ap.parse_args()
    rng = np.random.default_rng(1234)
    FF = {x: asset_features(x) for x in ("BTC", "ETH")}
    for x, F in FF.items():
        print(x, "feature coverage (share non-null since first valid):", {c: round(float(F[c].notna().mean()), 2) for c in ONCHAIN + DVOL})
    D = ec.dataset()
    pool = rm.walk_forward(D)[["date", "asset_id", "p_up"]].rename(columns={"p_up": "p_pool"})
    D.attrs["pool"] = pool
    d = get_data()
    cu = cached_curves(d)
    results = {}
    H18 = {"2018-2021": (2018, 2021), "2022-2026": (2022, 2026)}
    H23 = {"2023-2024": (2023, 2024), "2025-2026": (2025, 2026)}
    H22 = {"2022-2023": (2022, 2023), "2024-2026": (2024, 2026)}      # amendment: the MoE research dataset's BTC queries start 2019-08, ETH 2021, so R1 is scored 2022-2026 only
    results["D1_onchain"] = direction(D, FF, ONCHAIN, "D1 on-chain direction", 2018, 1200, H18, a.nulls, rng)
    results["R1_onchain"] = rng_test(d, cu, FF, ONCHAIN, "R1 on-chain range (HAR vol expert)", 2018, 700, H22, a.nulls, rng)
    results["D2_dvol"] = direction(D, FF, DVOL, "D2 DVOL direction", 2023, 600, H23, a.nulls, rng)
    results["R2_dvol"] = rng_test(d, cu, FF, DVOL, "R2 DVOL range (HAR vol expert)", 2023, 300, H23, a.nulls, rng)
    for k, r in results.items():
        print("\n==", k)
        print(json.dumps(r, indent=1, default=float))
    json.dump(results, open(OUT / "onchain_confirm.json", "w"), indent=1, default=float)
    print("\nVERDICT D1", results["D1_onchain"]["pass"], "R1", results["R1_onchain"]["pass"], "| idea PASS =", bool(results["D1_onchain"]["pass"] or results["R1_onchain"]["pass"]))


if __name__ == "__main__":
    main()
