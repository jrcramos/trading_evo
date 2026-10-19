# Train the production ensemble of the pretrained global network on ALL labelled history up to today.
# Run from the repo root:  python scripts/training/global_nn/train_final.py            (needs universe.npz; see build_universe.py)
#                          python scripts/training/global_nn/build_universe.py --refresh   first, to pull the newest prices
"""
Same protocol as the evidence runs (split A), shifted forward in time:
  * val   = windows decided in the most recent 3 years whose 21-bar outcome is already known (early stopping, patience 3)
  * train = every window whose outcome ended before that block, minus a 15-day purge
  * members = GRU seeds 0 and 1, patch-transformer seeds 0 and 1 (the four models whose out-of-time record is reported)
Checkpoints go to models/global_nn/ with meta.json, which core/nn_engine.py reads. `trained_through` is the last date whose
21-bar outcome was known to training; readings are made from closed bars on any later date.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_eval import Gather, Universe, d2i, log, predict, train   # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "models" / "global_nn"
MEMBERS = [("gru", 0), ("gru", 1), ("transformer", 0), ("transformer", 1)]
EVIDENCE = {
    "protocol": "pretrained on every public daily series downloadable (French industries from 1926, Yahoo stocks/indices/ETFs/FX/crypto/"
                "commodities), applied out of time to the app's assets",
    "out_of_time_test": "2013-01 to 2026-09 (frozen model trained before 2009-10, early-stopped on 2009-11..2012-11)",
    "auc_pooled_9_assets": 0.530,
    "auc_within_asset_mean": 0.504,
    "auc_market_context_same_rows": 0.540,
    "auc_timesfm_same_rows": 0.488,
    "adds_to_market_context": False,
    "verdict": "no demonstrated timing skill; the pooled edge is a between-asset base-rate effect",
}


def main():
    U = Universe()
    G = Gather(U)
    D, de, v = U.dates, U.dend, U.valid
    last_end = int(de[v].max())
    val_start = last_end - 3 * 365
    train_m = v & (de < val_start - 15)
    val_m = v & (D >= val_start) & (de <= last_end)
    tr, va = np.nonzero(train_m)[0], np.nonzero(val_m)[0]
    when = lambda i: (pd.Timestamp("1970-01-01") + pd.Timedelta(days=int(i))).strftime("%Y-%m-%d")
    log(f"train {len(tr):,} windows (outcomes before {when(val_start - 15)}), val {len(va):,} (decided {when(val_start)}..), last known outcome {when(last_end)}")
    OUT.mkdir(parents=True, exist_ok=True)
    members = []
    for kind, seed in MEMBERS:
        t0 = time.time()
        model, best = train(kind, U, G, tr, va, seed)
        fn = f"{kind}_s{seed}.pt"
        torch.save({k: v_.cpu() for k, v_ in model.state_dict().items()}, OUT / fn)
        members.append({"file": fn, "kind": kind, "seed": seed, "val_auc": round(float(best), 4)})
        log(f"saved {fn} (val AUC {best:.4f}, {time.time() - t0:.0f}s)")
    meta = {"trained_through": when(last_end), "trained_on": f"{len(tr):,} windows from {int(len(U.names))} series",
            "built": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d"), "models": members, "evidence": EVIDENCE}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    log(f"wrote {OUT / 'meta.json'}")


if __name__ == "__main__":
    main()
