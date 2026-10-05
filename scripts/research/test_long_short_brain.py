# Research script (2026-10-05): "a model that also knows when to short, not long and hope", WTOIL added.
# Run from the repo root: python scripts/research/test_long_short_brain.py [--refresh]
"""
PRE-REGISTERED (rules fixed here, before the first run).

Question: is there ANY signal that tells the book when to be SHORT and makes money doing it, net of the app's costs?

Why oil: WTI (CL=F) has almost no long-run drift in this sample, so "always long" is not a flattering baseline there, and
any real short skill would show. The other nine assets are also scored; their up-drift makes shorts hard.

Universe: BTC ETH GOLD GOOGL JPY_USD MSTR NVDA SP500 BRK_B WTOIL. One 21-bar trade per query bar, entered at the close,
exited 21 bars later, direction = +1 (long) or -1 (short). Scored over every bar (the mean over all 21 phase offsets of
non-overlapping trades is the same number). Walk-forward: refit every January on rows whose outcome ended 32 days before.

Strategies (none is tuned on the scored years):
  BASE   always long | always short | random direction (null)
  RULE   trend: long if close > SMA200 else short | momentum: sign(12-1 month return)
  KNN    the raw analog vote (long if >= 50% of the 15 analogs rose)
  BRAIN  {logistic, gradient boosting} x {state-only, analog+state} x {label 'up', label 'excess'}
         'excess' = the 21-day return beat the asset's own expanding median (outcomes known at the time), a drift-free
         label that forces the model to say when to be short. Direction = sign(p - 0.5); margins 0 and 0.05 (flat in between).

Costs: core.trade_costs.round_trip_pct (fees + slippage both sides; longs also pay financing, shorts are NOT credited).
Gross (zero-cost) results are printed too.

A strategy "knows when to short" only if ALL hold:
  1. Its mean net return per trade is above always-long's, 95% block-bootstrap (21-bar blocks, all assets) CI lower bound > 0.
  2. Its SHORT calls are better than chance: mean forward return on short calls minus the unconditional mean is below 0
     with the 95% CI excluding 0.
  3. It beats the random-direction null (block-shuffled own signal, 2000 draws) at the 95th percentile or better.
  4. Conditions 1-3 point the same way in both halves (2018-2021 and 2022-2026) and the strategy beats always-long on at
     least 6 of 10 assets.
Anything else is reported as 'no edge', whatever the table looks like.
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from core.timesfm_backtest import ASSETS as BASE_ASSETS  # noqa: E402
from core import trade_costs  # noqa: E402
import test_analog_brain_stack as T  # noqa: E402

ASSETS = list(BASE_ASSETS) + ["WTOIL"]
WORK = HERE / "_work"
WORK.mkdir(exist_ok=True)
CACHE = WORK / "ls_features.pkl"
H = 21
FIRST_TEST_YEAR = 2018
N_NULL = 2000
RNG = np.random.default_rng(7)


# ------------------------------------------------------------------------------------------------ features
def state_features(aid: str) -> pd.DataFrame:
    """Causal per-date features from closes up to that date, plus the drift-free label threshold."""
    df = T.load_ohlc(aid)
    p = df["Close"].astype(float)
    lp = np.log(p)
    r = lp.diff()
    out = pd.DataFrame(index=df.index)
    out["mom_21"] = lp - lp.shift(21)
    out["mom_63"] = lp - lp.shift(63)
    out["mom_126"] = lp - lp.shift(126)
    out["mom_12_1"] = lp.shift(21) - lp.shift(252)
    out["trend_200"] = lp - np.log(p.rolling(200, min_periods=150).mean())
    out["trend_50"] = lp - np.log(p.rolling(50, min_periods=40).mean())
    out["vol_21"] = r.rolling(21, min_periods=15).std() * np.sqrt(252)
    out["vol_63"] = r.rolling(63, min_periods=45).std() * np.sqrt(252)
    out["vol_ratio"] = out["vol_21"] / out["vol_63"]
    out["dd_252"] = p / p.rolling(252, min_periods=150).max() - 1.0
    fwd = p.shift(-H) / p - 1.0                                   # known only H bars later
    out["drift_med"] = fwd.shift(H).expanding(min_periods=252).median()   # median of outcomes already known at t
    out["asset_id"] = aid
    out.index.name = "date"
    out.index = pd.to_datetime(out.index).tz_localize(None) if getattr(out.index, "tz", None) is not None else pd.to_datetime(out.index)
    return out.reset_index()


def build_dataset(refresh: bool) -> pd.DataFrame:
    if CACHE.exists() and not refresh:
        return pd.read_pickle(CACHE)
    parts = []
    for aid in ASSETS:
        t0 = time.time()
        feats, _ = T.extract_analog_features_for_asset(aid)
        feats["date"] = pd.to_datetime(feats["date"]).dt.tz_localize(None) if getattr(feats["date"].dt, "tz", None) is not None else pd.to_datetime(feats["date"])
        st = state_features(aid)
        m = feats.merge(st, on=["date", "asset_id"], how="left")
        parts.append(m)
        print(f"  {aid:8s} {len(m):5d} rows  {m['date'].min().date()} .. {m['date'].max().date()}  ({time.time()-t0:.0f}s)", flush=True)
    D = pd.concat(parts, ignore_index=True).sort_values(["date", "asset_id"]).reset_index(drop=True)
    D.to_pickle(CACHE)
    return D


# ------------------------------------------------------------------------------------------------ costs
def cost_for(aid: str, direction: int) -> float:
    """Round-trip cost as a FRACTION of notional for one 21-bar trade (calendar days: 21 for 24/7 assets, ~29 otherwise)."""
    days = 21.0 if aid in ("BTC", "ETH") else 21.0 * 7 / 5
    return trade_costs.round_trip_pct("LONG" if direction > 0 else "SHORT", days, asset_id=aid) / 100.0


# ------------------------------------------------------------------------------------------------ models
ANALOG_COLS = None   # filled in main


def walk_forward_brains(D: pd.DataFrame, state_cols, analog_cols) -> pd.DataFrame:
    """Out-of-sample probabilities for every brain variant, refit each January on data ending 32 days earlier."""
    D = D.copy()
    D["y_up"] = (D["actual_fwd_21"] > 0).astype(int)
    D["y_exc"] = (D["actual_fwd_21"] > D["drift_med"]).astype(int)
    variants = {}
    for fs_name, cols in (("S", state_cols), ("AS", analog_cols + state_cols)):
        for lab in ("up", "exc"):
            for mdl in ("logit", "gbm"):
                variants[f"{mdl}_{fs_name}_{lab}"] = (cols, lab, mdl)
    out = []
    for Y in range(FIRST_TEST_YEAR, int(D["date"].dt.year.max()) + 1):
        t0, t1 = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y+1}-01-01")
        tr = D[(D["date"] <= t0 - pd.Timedelta(days=32))].dropna(subset=state_cols + ["drift_med"])
        te = D[(D["date"] >= t0) & (D["date"] < t1)].copy()
        if len(tr) < 1000 or te.empty:
            continue
        te_ok = te[state_cols].notna().all(axis=1)
        for name, (cols, lab, mdl) in variants.items():
            ytr = tr["y_up" if lab == "up" else "y_exc"].values
            Xtr, Xte = tr[cols].values, te[cols].fillna(0.0).values
            if mdl == "logit":
                sc = StandardScaler().fit(Xtr)
                m = LogisticRegression(C=0.1, max_iter=500).fit(sc.transform(Xtr), ytr)
                p = m.predict_proba(sc.transform(Xte))[:, 1]
            else:
                m = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, min_samples_leaf=40,
                                                   l2_regularization=1.0, random_state=0).fit(Xtr, ytr)
                p = m.predict_proba(Xte)[:, 1]
            te[f"p_{name}"] = np.where(te_ok, p, np.nan)
        out.append(te)
        print(f"  fitted {len(variants)} brains for {Y}  (train {len(tr)}, test {len(te)})", flush=True)
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------------------------------------ scoring
def block_ids(dates: pd.Series) -> np.ndarray:
    return (dates.map(pd.Timestamp.toordinal).values // 30)      # ~21 trading bars


def block_boot_mean(x: np.ndarray, blocks: np.ndarray, n=1000, seed=0):
    """Bootstrap CI for the mean of x, resampling whole date blocks (all assets together)."""
    rng = np.random.default_rng(seed)
    ub, inv = np.unique(blocks, return_inverse=True)
    s = np.bincount(inv, weights=x, minlength=len(ub))
    c = np.bincount(inv, minlength=len(ub)).astype(float)
    ds = []
    for _ in range(n):
        k = rng.integers(0, len(ub), len(ub))
        ds.append(s[k].sum() / c[k].sum())
    return float(np.mean(ds)), float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))


def net_returns(D: pd.DataFrame, direction: np.ndarray) -> np.ndarray:
    """Per-row net return of the position (0 = flat). Direction array aligned with D."""
    gross = direction * D["actual_fwd_21"].values
    cost = np.zeros(len(D))
    for aid in D["asset_id"].unique():
        m = (D["asset_id"] == aid).values
        for d in (1, -1):
            cost[m & (direction == d)] = cost_for(aid, d)
    return gross - cost


def null_percentile(D: pd.DataFrame, direction: np.ndarray, actual_mean: float) -> float:
    """Share of block-shuffled copies of THIS signal (per asset, 21-bar blocks reordered) whose mean net return is lower."""
    fwd = D["actual_fwd_21"].values
    asset = D["asset_id"].values
    idx_by_asset = {a: np.where(asset == a)[0] for a in np.unique(asset)}
    costs = {a: (cost_for(a, 1), cost_for(a, -1)) for a in idx_by_asset}
    means = np.empty(N_NULL)
    n = len(D)
    for k in range(N_NULL):
        tot = 0.0
        for a, ix in idx_by_asset.items():
            d = direction[ix]
            nb = int(np.ceil(len(d) / 21))
            order = RNG.permutation(nb)
            sh = np.concatenate([d[b * 21:(b + 1) * 21] for b in order])[:len(d)]
            tot += np.sum(sh * fwd[ix] - np.where(sh > 0, costs[a][0], np.where(sh < 0, costs[a][1], 0.0)))
        means[k] = tot / n
    return float((means < actual_mean).mean())


def evaluate(name, D, direction, long_ref_net, blocks, halves):
    net = net_returns(D, direction)
    gross = direction * D["actual_fwd_21"].values
    mean, lo, hi = block_boot_mean(net, blocks)
    diff = net - long_ref_net
    dmean, dlo, dhi = block_boot_mean(diff, blocks)
    short = direction < 0
    fwd = D["actual_fwd_21"].values
    # short edge: mean fwd on short calls minus the mean fwd of ALL rows of the same assets (what a coin flip would give)
    if short.sum() > 50:
        base_by_row = D.groupby("asset_id")["actual_fwd_21"].transform("mean").values
        se = block_boot_mean((fwd - base_by_row)[short], blocks[short], n=500, seed=1)
        short_edge = se[0]; short_lo = se[1]; short_hi = se[2]
        short_hit = float((fwd[short] < 0).mean())
        base_short_hit = float((fwd < 0).mean())
    else:
        short_edge = short_lo = short_hi = short_hit = base_short_hit = np.nan
    pct = null_percentile(D, direction, float(net.mean())) if (direction != 1).any() or (direction != -1).any() else np.nan
    per_asset = {a: float(np.mean(net[(D['asset_id'] == a).values] - long_ref_net[(D['asset_id'] == a).values])) for a in D['asset_id'].unique()}
    beats_assets = sum(v > 0 for v in per_asset.values())
    hv = {}
    for hn, hm in halves.items():
        hv[hn] = float(np.mean((net - long_ref_net)[hm]))
    ok1 = dlo > 0
    ok2 = (not np.isnan(short_hi)) and short_hi < 0
    ok3 = pct >= 0.95
    ok4 = all(v > 0 for v in hv.values()) and beats_assets >= 6
    return dict(name=name, long_share=float((direction > 0).mean()), short_share=float(short.mean()),
                gross=float(gross.mean()), net=mean, net_lo=lo, net_hi=hi, d_vs_long=dmean, d_lo=dlo, d_hi=dhi,
                short_hit=short_hit, base_short_hit=base_short_hit, short_edge=short_edge, short_lo=short_lo, short_hi=short_hi,
                null_pct=pct, beats_assets=beats_assets, half1=hv.get("2018-21"), half2=hv.get("2022-26"),
                PASS=bool(ok1 and ok2 and ok3 and ok4), conds=(ok1, ok2, ok3, ok4), per_asset=per_asset)


def main():
    refresh = "--refresh" in sys.argv
    print("=" * 100)
    print("LONG/SHORT TEST, 10 assets incl. WTOIL. Pre-registered rules in the docstring.")
    print("=" * 100)
    D = build_dataset(refresh)
    analog_cols = [c for c in D.columns if c.startswith(("analog_", "sim_", "path_", "knn_median", "knn_mean", "knn_sim_weighted_ret"))
                   and c not in ("analog_ret_dummy",)]
    state_cols = ["mom_21", "mom_63", "mom_126", "mom_12_1", "trend_200", "trend_50", "vol_21", "vol_63", "vol_ratio", "dd_252"]
    print(f"dataset {len(D)} rows | {len(analog_cols)} analog features | {len(state_cols)} state features", flush=True)

    S = walk_forward_brains(D, state_cols, analog_cols)
    S = S.dropna(subset=state_cols).reset_index(drop=True)
    print(f"scored out-of-sample rows: {len(S)}  ({S['date'].min().date()} .. {S['date'].max().date()})", flush=True)

    blocks = block_ids(S["date"])
    yr = S["date"].dt.year
    halves = {"2018-21": (yr <= 2021).values, "2022-26": (yr >= 2022).values}
    ones = np.ones(len(S))
    long_net = net_returns(S, ones)

    strategies = {
        "always long": ones,
        "always short": -ones,
        "KNN raw vote (L/S)": np.where(S["knn_raw_vote"].values >= 0.5, 1.0, -1.0),
        "trend: close>SMA200 else short": np.where(S["trend_200"].values > 0, 1.0, -1.0),
        "momentum 12-1 sign": np.where(S["mom_12_1"].values > 0, 1.0, -1.0),
    }
    for col in [c for c in S.columns if c.startswith("p_")]:
        p = S[col].values
        for margin in (0.0, 0.05):
            d = np.where(p >= 0.5 + margin, 1.0, np.where(p <= 0.5 - margin, -1.0, 0.0))
            if margin == 0.0:
                d = np.where(p >= 0.5, 1.0, -1.0)
            strategies[f"{col[2:]} m={margin:.2f}"] = d

    # AUC of each brain on the drift-free question (did it beat its asset's own median?) and on 'up', pooled and within-asset
    print("\nRANKING SKILL (out-of-sample AUC; 0.50 = none). 'within' = mean of per-asset AUCs, the drift-free number:")
    S["y_up"] = (S["actual_fwd_21"] > 0).astype(int)
    S["y_exc"] = (S["actual_fwd_21"] > S["drift_med"]).astype(int)
    for col in [c for c in S.columns if c.startswith("p_")]:
        lab = "y_up" if col.endswith("_up") else "y_exc"
        w = [roc_auc_score(g[lab], g[col]) for _, g in S.groupby("asset_id") if g[lab].nunique() > 1]
        print(f"  {col[2:]:18s} pooled {roc_auc_score(S[lab], S[col]):.4f}   within-asset {np.mean(w):.4f}   (WTOIL {roc_auc_score(S[S.asset_id=='WTOIL'][lab], S[S.asset_id=='WTOIL'][col]):.4f})")
    w = [roc_auc_score(g['y_up'], g['knn_raw_vote']) for _, g in S.groupby('asset_id')]
    print(f"  {'KNN raw vote':18s} pooled {roc_auc_score(S['y_up'], S['knn_raw_vote']):.4f}   within-asset {np.mean(w):.4f}")

    print("\nSTRATEGY TABLE (mean per 21-bar trade, % of notional; net of app costs; 95% block-bootstrap CI)")
    hdr = f"{'strategy':36s} {'long%':>5s} {'gross':>7s} {'net':>7s} {'vs long [CI]':>20s} {'shortHit':>8s} {'(base)':>6s} {'shortEdge':>9s} {'null%ile':>8s} {'assets>L':>8s} {'h1':>6s} {'h2':>6s}  PASS"
    print(hdr)
    print("-" * len(hdr))
    results = []
    for name, d in strategies.items():
        r = evaluate(name, S, d, long_net, blocks, halves)
        results.append(r)
        f = lambda v, k=100: ("   n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v*k:6.2f}")
        print(f"{name:36s} {r['long_share']*100:5.0f} {f(r['gross'])} {f(r['net'])} {f(r['d_vs_long'])} [{f(r['d_lo'])},{f(r['d_hi'])}] "
              f"{('  n/a ' if np.isnan(r['short_hit']) else f'{r['short_hit']*100:6.1f}'):>8s} {('  n/a' if np.isnan(r['base_short_hit']) else f'{r['base_short_hit']*100:5.1f}'):>6s} "
              f"{f(r['short_edge']):>9s} {r['null_pct']*100:8.1f} {r['beats_assets']:>6d}/10 {f(r['half1'])} {f(r['half2'])}  {'PASS' if r['PASS'] else 'no'}", flush=True)

    # WTOIL alone and per-asset table for the shipped-style candidates
    print("\nWTOIL ONLY (oil has no drift to hide behind): mean net % per trade, and share of calls that were short")
    mo = (S["asset_id"] == "WTOIL").values
    So = S[mo].reset_index(drop=True)
    print(f"  rows {len(So)} | oil rose over 21 bars {100*(So['actual_fwd_21']>0).mean():.1f}% of the time | buy&hold mean {100*So['actual_fwd_21'].mean():+.2f}% per 21 bars")
    for name, d in strategies.items():
        dd = d[mo]
        net = net_returns(So, dd)
        shr = (dd < 0).mean() * 100
        hit = ((dd * So["actual_fwd_21"].values) > 0).mean() * 100
        print(f"  {name:36s} net {100*net.mean():+6.2f}%  hit {hit:5.1f}%  short share {shr:5.1f}%")

    n_pass = sum(r["PASS"] for r in results if r["name"] not in ("always long", "always short"))
    print("\nVERDICT (pre-registered rule): " + (f"{n_pass} strategy(ies) passed all four conditions." if n_pass else
          "NO strategy knows when to short: none passed all four conditions."))
    best = [r for r in results if r["name"] not in ("always long", "always short")]
    best.sort(key=lambda r: -(r["d_vs_long"]))
    print("Closest candidates by edge over always-long (conditions met: vs-long CI, short edge, null, halves/assets):")
    for r in best[:5]:
        print(f"  {r['name']:36s} edge {100*r['d_vs_long']:+.2f}%  conds {r['conds']}")
    pd.DataFrame([{k: v for k, v in r.items() if k not in ('per_asset', 'conds')} for r in results]).to_csv(WORK / "long_short_results.csv", index=False)


if __name__ == "__main__":
    main()
