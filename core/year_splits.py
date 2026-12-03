"""
Per-asset train / validation / test YEAR permutations (2026-10-13, the user's modelling method).

For every asset, 10 fixed permutations of its own calendar years: about 70% train, 15% validation, 15% test
(train_n = ceil(0.7 n), validation_n = ceil(0.15 n), test_n = the rest, n = every calendar year with data), the three sets
disjoint. Validation and test years are drawn only from complete years (at least 80% of the asset's median bars per year) and,
whenever possible, no two held-out years are adjacent. Generated ONCE with a seed fixed per asset and saved to
matlab_engine/data/<ASSET>_year_splits.json; a new asset gets its own on first use (ensure()). Never re-drawn.

Training runs once per permutation; the permutation with the lowest combined validation + test error is recorded as `picked`
(record_pick) and from then on every rebuild, test and refinement of that asset uses it.

FIXED FOREVER (user rule, 2026-10-19): one seed per asset (seed_for: BASE_SEED + crc32(asset) % 1e6, never changes) and the year lists
stored in the file define the 10 permutations. Every load (ensure) re-derives them from that seed and those years and REFUSES to continue
if the file differs (SplitMismatch), so a training, test or rebuild can never run on a changed split. Years that appear after the file was
made (e.g. 2027) are always TRAIN years (roles / with_new_years); the held-out years never change. The files are committed to git.
Every research script must take its years from split_years(asset) / year_roles(dates, asset) below (the same split as the app).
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


class SplitMismatch(RuntimeError):
    """The saved permutations are not the ones the asset's fixed seed produces: never train or test on them."""


def seed_for(asset: str) -> int:
    """The asset's one fixed seed. Do not change this formula: every saved permutation depends on it."""
    return BASE_SEED + zlib.crc32(asset.strip().upper().encode()) % 1_000_000


def path_for(asset: str, data_dir: Optional[Path] = None) -> Path:
    return Path(data_dir or DATA_DIR) / f"{asset.strip().upper()}_year_splits.json"


def asset_years(asset: str, data_dir: Optional[Path] = None) -> Dict[str, List[int]]:
    """Every calendar year with data, and the complete ones (>= 80% of the median bars per year) that may be held out."""
    from core import evo_inputs

    px = evo_inputs._prices(asset.strip().upper(), Path(data_dir or DATA_DIR))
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
    seed = seed_for(asset)
    perms = _derive(seed, years, complete, n_val, n_test, n_perm)
    return {"asset": asset, "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "seed": seed,
            "years": years, "complete_years": complete, "counts": {"train": n_train, "validation": n_val, "test": n_test},
            "permutations": perms, "picked": None, "pick_metric": None, "pick_results": []}


def _derive(seed: int, years: List[int], complete: List[int], n_val: int, n_test: int, n_perm: int = N_PERMUTATIONS) -> List[Dict[str, Any]]:
    """The 10 permutations, a pure function of (seed, years, complete years, set sizes): same inputs, same permutations, always."""
    rng = np.random.default_rng(seed)
    perms, seen = [], set()
    while len(perms) < n_perm:
        train, val, test, adj = _draw(rng, years, complete, n_val, n_test)
        key = (tuple(val), tuple(test))
        if key in seen:
            continue
        seen.add(key)
        perms.append({"index": len(perms) + 1, "train": train, "validation": val, "test": test, "adjacent_heldout_pairs": adj})
    return perms


def verify(obj: Dict[str, Any]) -> None:
    """Raise SplitMismatch unless the file's seed is the asset's fixed seed and its 10 permutations are exactly the ones that seed and the
    file's year lists produce."""
    asset = obj["asset"]
    if int(obj["seed"]) != seed_for(asset):
        raise SplitMismatch(f"{asset}: saved seed {obj['seed']} is not the asset's fixed seed {seed_for(asset)}")
    c = obj["counts"]
    want = _derive(int(obj["seed"]), list(obj["years"]), list(obj["complete_years"]), int(c["validation"]), int(c["test"]), len(obj["permutations"]))
    for w, g in zip(want, obj["permutations"]):
        if (w["train"], w["validation"], w["test"]) != (list(g["train"]), list(g["validation"]), list(g["test"])):
            raise SplitMismatch(f"{asset}: saved permutation {g['index']} differs from the one its seed produces "
                                f"(val {g['validation']} / test {g['test']} vs {w['validation']} / {w['test']}); restore the committed file")
    if len(want) != N_PERMUTATIONS:
        raise SplitMismatch(f"{asset}: {len(want)} permutations saved, {N_PERMUTATIONS} expected")


def with_new_years(perm: Dict[str, Any], obj: Dict[str, Any], years_now: Optional[List[int]] = None) -> Dict[str, Any]:
    """The permutation with every year that is not in the file (years added after it was made) appended to TRAIN; held-out years unchanged."""
    if not years_now:
        return dict(perm)
    known = set(obj["years"])
    extra = sorted(int(y) for y in years_now if int(y) not in known)
    return {**perm, "train": sorted(set(perm["train"]) | set(extra))}


def roles(asset: str, data_dir: Optional[Path] = None, years_now: Optional[List[int]] = None) -> Optional[Dict[int, str]]:
    """{year: 'train' | 'validation' | 'test'} under the PICKED permutation (None before a pick). Years not in the file are 'train'."""
    obj = ensure(asset, data_dir)
    p = picked(asset, data_dir)
    if p is None:
        return None
    p = with_new_years(p, obj, years_now)
    out = {int(y): "train" for y in p["train"]}
    out.update({int(y): "validation" for y in p["validation"]})
    out.update({int(y): "test" for y in p["test"]})
    return out


def split_years(asset: str, data_dir: Optional[Path] = None) -> Dict[str, List[int]]:
    """The asset's PICKED train / validation / test years, years newer than the file added to train. The ONLY source of train /
    validation / test years for research and tuning: never invent year blocks."""
    obj = ensure(asset, data_dir)
    p = picked(asset, data_dir)
    if p is None:
        raise RuntimeError(f"{asset}: no picked year permutation yet (run its Scenario 2 first)")
    p = with_new_years(p, obj, asset_years(asset, data_dir)["all"])
    return {"train": list(p["train"]), "validation": list(p["validation"]), "test": list(p["test"])}


def year_roles(dates, asset: str, data_dir: Optional[Path] = None) -> np.ndarray:
    """'train' / 'validation' / 'test' for each date (by calendar year) under the asset's picked permutation."""
    s = split_years(asset, data_dir)
    y = pd.DatetimeIndex(dates).year
    out = np.full(len(y), "train", dtype=object)
    out[np.isin(y, s["validation"])] = "validation"
    out[np.isin(y, s["test"])] = "test"
    return out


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
    """The asset's permutations: generated and saved on first use, otherwise loaded and VERIFIED against the asset's fixed seed
    (SplitMismatch if they differ). An existing file is never re-drawn or rewritten here."""
    obj = load(asset, data_dir)
    if obj is None:
        if path_for(asset, data_dir).exists():
            raise SplitMismatch(f"{asset}: {path_for(asset, data_dir).name} exists but cannot be read; restore the committed file")
        obj = generate(asset, data_dir)
        save(obj, data_dir)
    verify(obj)
    return obj


def picked(asset: str, data_dir: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    obj = load(asset, data_dir)
    if obj is not None:
        verify(obj)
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
    from core.data_engine import load_assets_registry

    for a in [x.upper() for x in sys.argv[1:]] or [r["id"].upper() for r in load_assets_registry()]:
        o = ensure(a)   # verifies the file against the asset's fixed seed
        print(f"{a}: seed {o['seed']} verified, {len(o['years'])} years {o['years'][0]}-{o['years'][-1]}, counts {o['counts']}, picked {o['picked']}")
