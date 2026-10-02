# Research script (2026-10-02 mixture-of-experts study): build the query/candidate dataset for the nine assets
# Output: scripts/research/_work/moe/ds.npz (git-ignored). Causal throughout; see core/moe_data.py and core/moe_views.py.
import sys, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from core import moe_data as md, moe_views as mv

WORK = ROOT / "scripts" / "research" / "_work" / "moe"
WORK.mkdir(parents=True, exist_ok=True)
START = pd.Timestamp("2001-01-01")
STRIDE = 2


def main(assets=md.ASSETS):
    panels = md.build_all(assets)
    parts = []
    for a in assets:
        t0 = time.time()
        p = panels[a]
        lo = int(np.searchsorted(p.dates.values, np.datetime64(START)))
        q = mv.eligible_queries(p, lo=lo, stride=STRIDE)
        views = md.view_descriptors(p)
        c = mv.retrieve(p, q, views)
        ok = c.c_idx >= 0
        cj = np.where(ok, c.c_idx, 0)
        Zp = p.zpath[cj]                                              # [Q, C, 21]   candidates have a known outcome by construction
        Zp[~ok] = np.nan
        y = p.zpath[q][:, [h - 1 for h in md.H_GRID]]                 # realised z (NaN while the outcome is still unknown)
        sq = p.lr ** 2
        csum = np.r_[0.0, np.cumsum(sq)]
        rv = np.full(p.n, np.nan)
        rv[: p.n - md.HORIZON] = np.sqrt((csum[md.HORIZON + 1:] - csum[1: p.n - md.HORIZON + 1]) / md.HORIZON)   # sqrt(mean lr[t+1..t+21]^2)
        parts.append(dict(
            asset_id=np.full(len(q), md.ASSETS.index(a), np.int8), t_idx=q.astype(np.int32),
            date=p.dates.values[q].astype("datetime64[D]"), qfeat=p.qfeat[q], c_idx=c.c_idx, pair=c.pair, rho=c.rho,
            Zp=Zp.astype(np.float16), y=y.astype(np.float32), s=p.s[q].astype(np.float32),
            apct=p.asset_pct[q].astype(np.float32), gpct=p.global_pct[q].astype(np.float32),
            ypath=p.zpath[q].astype(np.float32), rv21f=rv[q].astype(np.float32)))
        print(f"{a:8s} queries {len(q):5d}  {p.dates[q[0]].date()} .. {p.dates[q[-1]].date()}  {time.time()-t0:5.1f}s  cands/query {ok.sum(1).mean():.1f}", flush=True)
    out = {k: np.concatenate([d[k] for d in parts]) for k in parts[0]}
    out["qnames"] = np.array(panels[assets[0]].qnames)
    out["pair_names"] = np.array(mv.PAIR_FEATURES)
    np.savez_compressed(WORK / "ds.npz", **out)
    print("saved", {k: v.shape for k, v in out.items()})


if __name__ == "__main__":
    main()
