"""
Per-asset train / validation / test YEAR permutations (2026-10-13, the user's modelling method).

For every asset, 10 fixed permutations of its own calendar years: about 70% train, 15% validation, 15% test
(train_n = ceil(0.7 n), validation_n = ceil(0.15 n), test_n = the rest, n = every calendar year with data), the three sets
disjoint. Validation and test years are drawn only from complete years (at least 80% of the asset's median bars per year) and,
whenever possible, no two held-out years are adjacent. Generated ONCE with a seed fixed per asset and saved to
matlab_engine/data/<ASSET>_year_splits.json; a new asset gets its own on first use (ensure()). Never re-drawn.

Training runs once per permutation; the permutation with the lowest combined validation + test error is recorded as `picked`
(record_pick) and from then on every rebuild, test and refinement of that asset uses it.
"""

from __future__ import annotations

import json
import math
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "matlab_engine" / "data"
N_PERMUTATIONS = 10
BASE_SEED = 20261013


def path_for(asset: str, data_dir: Optional[Path] = None) -> Path:
    return Path(data_dir or DATA_DIR) / f"{asset.strip().upper()}_year_splits.json"


def asset_years(asset: str, data_dir: Optional[Path] = None) -> Dict[str, List[int]]:
    """Every calendar year with data, and the complete ones (>= 80% of the median bars per year) that may be held out."""
    from core import gate_tuner as gt

    px = gt._prices(asset.strip().upper(), Path(data_dir or DATA_DIR))
    counts = pd.to_datetime(px["d"]).dt.year.value_counts().sort_index()
    full = [int(y) for y, c in counts.items() if c >= 0.8 * counts.median()]
    return {"all": [int(y) for y in counts.index], "complete": full}


def _draw(rng: np.random.Generator, years: List[int], complete: List[int], n_val: int, n_test: int, tries: int = 2000):
    """Held-out years built one at a time in random order, skipping any year next to one already chosen; falls back to the draw
    with the fewest adjacent pairs when the asset has too few years for a fully non-adjacent set."""
    n_hold = n_val + n_test
    best, best_adj = None, None
    for _ in range(tries):
        hold: List[int] = []
        for y in rng.permutation(complete).tolist():
            if all(abs(y - h) > 1 for h in hold):
                hold.append(y)
                if len(hold) == n_hold:
                    break
        if len(hold) < n_hold:   # not enough room: top up at random, then count the adjacent pairs
            rest = [y for y in complete if y not in hold]
            hold += rng.choice(rest, n_hold - len(hold), replace=False).tolist()
        s = sorted(hold)
        adj = sum(1 for a, b in zip(s, s[1:]) if b - a == 1)
        if best is None or adj < best_adj:
            best, best_adj = list(rng.permutation(hold).tolist()), adj
        if adj == 0:
            break
    val, test = sorted(best[:n_val]), sorted(best[n_val:])
    train = [y for y in years if y not in best]
    return train, val, test, best_adj


def generate(asset: str, data_dir: Optional[Path] = None, n_perm: int = N_PERMUTATIONS) -> Dict[str, Any]:
    asset = asset.strip().upper()
    ys = asset_years(asset, data_dir)
    years, complete = ys["all"], ys["complete"]
    n = len(years)
    n_train = math.ceil(n * 0.70)
    n_val = math.ceil(n * 0.15)
    n_test = n - n_train - n_val
    if n_test < 1 or len(complete) < n_val + n_test:
        raise ValueError(f"{asset}: {n} years of data are too few for a train / validation / test split")
    seed = BASE_SEED + zlib.crc32(asset.encode()) % 1_000_000
    rng = np.random.default_rng(seed)
    perms, seen = [], set()
    while len(perms) < n_perm:
        train, val, test, adj = _draw(rng, years, complete, n_val, n_test)
        key = (tuple(val), tuple(test))
        if key in seen:
            continue
        seen.add(key)
        perms.append({"index": len(perms) + 1, "train": train, "validation": val, "test": test, "adjacent_heldout_pairs": adj})
    return {"asset": asset, "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "seed": seed,
            "years": years, "complete_years": complete, "counts": {"train": n_train, "validation": n_val, "test": n_test},
            "permutations": perms, "picked": None, "pick_metric": None, "pick_results": []}


def load(asset: str, data_dir: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    p = path_for(asset, data_dir)
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    except Exception:
        return None


def save(obj: Dict[str, Any], data_dir: Optional[Path] = None) -> Path:
    p = path_for(obj["asset"], data_dir)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    tmp.replace(p)
    return p


def ensure(asset: str, data_dir: Optional[Path] = None) -> Dict[str, Any]:
    """The asset's permutations, generated and saved on first use. An existing file is never re-drawn."""
    obj = load(asset, data_dir)
    if obj is None:
        obj = generate(asset, data_dir)
        save(obj, data_dir)
    return obj


def picked(asset: str, data_dir: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    obj = load(asset, data_dir)
    if not obj or not obj.get("picked"):
        return None
    return next((p for p in obj["permutations"] if p["index"] == obj["picked"]), None)


def record_pick(asset: str, results: List[Dict[str, Any]], metric: str, data_dir: Optional[Path] = None) -> Dict[str, Any]:
    """results: one dict per permutation with 'index' and the metric (lower is better). Stores all of them and the winner."""
    obj = ensure(asset, data_dir)
    if obj.get("picked"):
        raise ValueError(f"{asset}: permutation {obj['picked']} is already picked and must not be changed")
    best = min(results, key=lambda r: r[metric])
    obj.update(picked=int(best["index"]), pick_metric=metric, pick_results=results,
               picked_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    save(obj, data_dir)
    return obj


if __name__ == "__main__":
    import sys
    from core import gate_tuner as gt

    for a in [x.upper() for x in sys.argv[1:]] or gt.ASSETS:
        o = ensure(a)
        print(f"{a}: {len(o['years'])} years {o['years'][0]}-{o['years'][-1]}, counts {o['counts']}, picked {o['picked']}")
