# Research script (2026-09-30 study): idea 3: rank assets against each other (long top-k) instead of calling each one
# Run from anywhere; outputs go to scripts/research/_work/ (git-ignored).
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import exp_common as E

D = E.dataset()
base = E.walk(D, E.CTX)
base["z"] = np.log(np.clip(base.p, 1e-4, 1 - 1e-4) / (1 - np.clip(base.p, 1e-4, 1 - 1e-4)))
Z = base.pivot(index="date", columns="asset_id", values="z").sort_index()
R = base.pivot(index="date", columns="asset_id", values="fwd").sort_index()
Y = base.pivot(index="date", columns="asset_id", values="y").sort_index()
# relative score: today's logit minus the asset's own past mean (expanding, needs 250 obs, strictly earlier dates)
rel = Z - Z.expanding(min_periods=250).mean().shift(1)

def block_boot(series, n=1000, seed=0):
    s = series.dropna()
    rng = np.random.default_rng(seed)
    blocks = (s.index.map(pd.Timestamp.toordinal) // 21).values
    ub = np.unique(blocks); idx = {u: np.where(blocks == u)[0] for u in ub}; v = s.values
    m = [v[np.concatenate([idx[u] for u in rng.choice(ub, len(ub))])].mean() for _ in range(n)]
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)

def run(k, label, worst=False):
    ex, hit, hit_base, dates = [], [], [], []
    up_rate = Y.mean()                                       # each asset's own up-rate over the test period
    for d in rel.index:
        s = rel.loc[d].dropna(); r = R.loc[d]
        if len(s) < 5: continue
        pick = s.nsmallest(k).index if worst else s.nlargest(k).index
        ex.append(r[pick].mean() - r[s.index].mean())
        hit.append(Y.loc[d, pick].mean()); hit_base.append(up_rate[pick].mean()); dates.append(d)
    ex = pd.Series(ex, index=dates); lift = pd.Series(np.array(hit) - np.array(hit_base), index=dates)
    out = {}
    for tag, sel in (("all", ex.index >= "2000-01-01"), ("13-19", ex.index.year <= 2019), ("20-26", ex.index.year >= 2020)):
        out[tag] = block_boot(ex[sel])
    l = block_boot(lift)
    accept = (out["all"][1] > 0 and out["13-19"][0] > 0 and out["20-26"][0] > 0 and l[0] >= 0.02 and l[1] > 0) if not worst else None
    print(f"{label:22s} excess 21d ret: all {out['all'][0]*100:+.2f}% [{out['all'][1]*100:+.2f},{out['all'][2]*100:+.2f}] | 13-19 {out['13-19'][0]*100:+.2f}% | 20-26 {out['20-26'][0]*100:+.2f}% "
          f"| hit-rate lift {l[0]*100:+.1f}pt [{l[1]*100:+.1f},{l[2]*100:+.1f}]  n_dates={len(ex)}  ACCEPT={accept}", flush=True)
for k in (1, 2, 3):
    run(k, f"long top-{k}")
run(3, "bottom-3 (control)", worst=True)
