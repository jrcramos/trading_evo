# Research script (2026-09-30 study): paired A/B of asset-specific data vs the shipped regime model, with block-bootstrap CIs
# Run from anywhere; outputs go to scripts/research/_work/ (git-ignored).
"""Paired A/B: does asset-specific data add honest out-of-sample information beyond the shipped market-context model?"""
import sys, warnings
warnings.filterwarnings("ignore")
from _common import ROOT, WORK
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from core import regime_model as rm, market_context as mc

X = pd.read_csv(WORK / "extra_panel.csv", index_col=0, parse_dates=True)
crypto = ["fund_7d", "fund_30d", "fund_z90", "fng", "fng_chg7", "stable_g30", "stable_g90", "ethbtc_m21", "ethbtc_m63", "btc_spx_rel63"]
GROUPS = {
    "crypto(BTC,ETH)": (["BTC", "ETH"], crypto),
    "crypto-lite": (["BTC", "ETH"], ["fund_z90", "fng", "stable_g30", "ethbtc_m63"]),
    "gold": (["GOLD"], ["real10", "real10_chg21", "real10_chg63", "be10", "be10_chg63", "gsr_m63", "gdx_gld_m63", "gvz", "gvz_pct"]),
    "jpy": (["JPY_USD"], ["us_jp_10y", "us_jp_10y_chg63", "us2_jp_short", "n225_spx_m63", "ewj_spy_m63"]),
    "mstr": (["MSTR"], ["btc_r21", "btc_r63", "btc_dd252", "btc_spx_rel63", "fng", "fund_z90", "fund_30d"]),
    "nvda": (["NVDA"], ["sox_spx_m21", "sox_spx_m63", "smh_r63", "ndx_spx_m63"]),
    "googl": (["GOOGL"], ["ndx_spx_m21", "ndx_spx_m63", "gv_m21", "gv_m63"]),
    "sp500": (["SP500"], ["rsp_spy_m21", "rsp_spy_m63", "gv_m21", "gv_m63"]),
    "brk_b": (["BRK_B"], ["gv_m21", "gv_m63", "rsp_spy_m63"]),
}
MIN_TRAIN = 1200
ctx_feats = mc.FEATURES

panel = mc.load_panel(refresh=False)
D = rm.build_dataset(panel=panel)
pool_wf = rm.walk_forward(D)                       # production pooled OOF predictions, 2013+
pool_wf = pool_wf[["date", "asset_id", "p_up"]].rename(columns={"p_up": "p_pool"})
Xr = X.rename_axis("date").reset_index().sort_values("date")
D = pd.merge_asof(D.sort_values("date"), Xr, on="date", direction="backward", tolerance=pd.Timedelta(days=7))
D = D.merge(pool_wf, on=["date", "asset_id"], how="left")


def fit_pred(train, test, feats, assets, C):
    m = rm._RegimeLogit(feats, assets, C).fit(train[feats].values, train["asset_id"].values, train["y"].values)
    return m.predict_proba(test[feats].values, test["asset_id"].values)


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def boot_auc_diff(df, a, b, n=400, seed=0):
    rng = np.random.default_rng(seed)
    blocks = (df["date"].map(pd.Timestamp.toordinal) // 21).values
    ub = np.unique(blocks)
    idx = {u: np.where(blocks == u)[0] for u in ub}
    diffs = []
    for _ in range(n):
        pick = rng.choice(ub, size=len(ub), replace=True)
        ii = np.concatenate([idx[u] for u in pick])
        y = df["y"].values[ii]
        if y.min() == y.max():
            continue
        diffs.append(roc_auc_score(y, df[a].values[ii]) - roc_auc_score(y, df[b].values[ii]))
    d = np.array(diffs)
    return float(np.mean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def run(name, assets, extras, C=0.02):
    g = D[D["asset_id"].isin(assets)].copy()
    first = X[extras].dropna(how="all").index.min()
    g = g[g["date"] >= first].copy()
    g = g[g[extras].notna().mean(axis=1) >= 0.5]
    out = []
    years = sorted(g["date"].dt.year.unique())
    for Y in years:
        t0, t1 = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y+1}-01-01")
        tr = g[g["date"] <= t0 - pd.Timedelta(days=rm.EMBARGO_DAYS)]
        te = g[(g["date"] >= t0) & (g["date"] < t1)]
        if len(tr) < MIN_TRAIN or te.empty or tr["y"].nunique() < 2:
            continue
        te = te.copy()
        te["p_grp"] = fit_pred(tr, te, ctx_feats, assets, C)
        te["p_ext"] = fit_pred(tr, te, ctx_feats + extras, assets, C)
        te["p_extonly"] = fit_pred(tr, te, extras, assets, C)
        # stack: logistic on [logit(pooled OOF), extras], trained on earlier OOF pooled predictions (needs p_pool in train)
        trs = tr.dropna(subset=["p_pool"])
        if len(trs) >= 600 and te["p_pool"].notna().all():
            def S(d): return np.column_stack([logit(d["p_pool"].values)] + [d[e].values for e in extras])
            A = S(trs); mu = np.nanmean(A, 0); sd = np.nanstd(A, 0) + 1e-9
            f = lambda M: np.nan_to_num((M - mu) / sd)
            lr = LogisticRegression(C=0.05, max_iter=2000).fit(f(A), trs["y"].values)
            te["p_stack"] = lr.predict_proba(f(S(te)))[:, 1]
        else:
            te["p_stack"] = np.nan
        out.append(te)
    if not out:
        return None
    T = pd.concat(out)
    T = T[T["p_pool"].notna()]
    if T["y"].nunique() < 2 or len(T) < 300:
        return None
    res = {"group": name, "C": C, "rows": len(T), "years": f"{T['date'].dt.year.min()}-{T['date'].dt.year.max()}",
           "base_up%": round(T["y"].mean() * 100, 1)}
    for k in ["p_pool", "p_grp", "p_ext", "p_extonly", "p_stack"]:
        if T[k].notna().all():
            res["AUC_" + k[2:]] = round(roc_auc_score(T["y"], T[k]), 3)
    for other in ("p_pool", "p_grp"):
        d, lo, hi = boot_auc_diff(T, "p_ext", other)
        res[f"d_ext_vs_{other[2:]}"] = f"{d:+.3f} [{lo:+.3f},{hi:+.3f}]"
    if T["p_stack"].notna().all():
        d, lo, hi = boot_auc_diff(T, "p_stack", "p_pool")
        res["d_stack_vs_pool"] = f"{d:+.3f} [{lo:+.3f},{hi:+.3f}]"
    yrs = []
    for y, gy in T.groupby(T["date"].dt.year):
        if gy["y"].nunique() > 1:
            yrs.append((roc_auc_score(gy["y"], gy["p_ext"]) - roc_auc_score(gy["y"], gy["p_pool"])))
    res["yrs_ext_beats_pool"] = f"{sum(x > 0 for x in yrs)}/{len(yrs)}"
    return res


if __name__ == "__main__":
    rows = []
    for name, (assets, extras) in GROUPS.items():
        for C in (0.02, 0.005):
            r = run(name, assets, extras, C)
            if r:
                rows.append(r)
                print(r, flush=True)
            else:
                print(name, "insufficient data", flush=True)
    pd.DataFrame(rows).to_csv(WORK / "extra_test.csv", index=False)
