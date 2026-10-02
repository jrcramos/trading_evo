# Research script (2026-10-02 mixture-of-experts study): query/candidate dataset with the POOLED analog library (own asset + the other eight)
# Output: scripts/research/_work/moe/ds_pool.npz  (same columns as ds.npz; candidates index the pooled library)
import sys, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
from core import moe_data as md, moe_pool as mp

WORK = ROOT / "scripts" / "research" / "_work" / "moe"


def main():
    t0 = time.time()
    base = np.load(WORK / "ds.npz", allow_pickle=True)           # same queries as the own-asset dataset
    panels = md.build_all(md.ASSETS)
    lib = mp.build_library(panels)
    print(f"library rows {len(lib.date)}  built in {time.time()-t0:.0f}s", flush=True)
    asset_id, t_idx = base["asset_id"], base["t_idx"]
    q_rows = np.array([lib.seg[md.ASSETS[a]][0] + int(t) for a, t in zip(asset_id, t_idx)], dtype=np.int64)
    out_parts = []
    CH = 1500
    for b0 in range(0, len(q_rows), CH):
        sl = slice(b0, b0 + CH)
        c = mp.retrieve_pooled(lib, q_rows[sl])
        ok = c.c_row >= 0
        cj = np.where(ok, c.c_row, 0)
        Zp = lib.zpath[cj].copy()
        Zp[~ok] = np.nan
        out_parts.append(dict(c_row=c.c_row, pair=c.pair, rho=c.rho, Zp=Zp.astype(np.float16),
                              c_asset=np.where(ok, lib.row_asset[cj], -1).astype(np.int8)))
        print(f"  queries {min(b0 + CH, len(q_rows))}/{len(q_rows)}  {time.time()-t0:.0f}s", flush=True)
    out = {k: base[k] for k in base.files if k not in ("c_idx", "pair", "rho", "Zp", "pair_names")}
    for k in out_parts[0]:
        out[k] = np.concatenate([p[k] for p in out_parts])
    out["c_idx"] = out["c_row"]
    out["pair_names"] = np.array(mp.POOL_PAIR_FEATURES)
    np.savez_compressed(WORK / "ds_pool.npz", **out)
    ok = out["c_row"] >= 0
    print("saved ds_pool.npz  cands/query", ok.sum(1).mean(), " share same-asset", float((out["c_asset"] == out["asset_id"][:, None])[ok].mean()))


if __name__ == "__main__":
    main()
