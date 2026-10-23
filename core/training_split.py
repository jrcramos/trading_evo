"""
Year split handed to MATLAB for a training run (the user's method, 2026-10-13; see core/year_splits.py).

matlab_engine/data/yearsplit.txt holds one permutation of the asset's years (train= / val= / test=). With it, rebuild_ensemble.m,
train_knn.m and calibrate_asset_thresholds.m screen features and calibrate thresholds on TRAIN years only, let VALIDATION years guide
the model / feature selection, never touch TEST years, and never use a held-out bar as a neighbour (matlab_engine/yearsplit_masks.m).
Every training run uses the asset's PICKED permutation; before an asset has one, core/permutation_search.py trains once per
permutation (10 runs) and picks the lowest validation + test direction error. All data of the price file is always used.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from core import year_splits

DATA_DIR = Path(__file__).resolve().parent.parent / "matlab_engine" / "data"
FILE = "yearsplit.txt"


def write_perm(perm: Optional[Dict[str, Any]], data_dir: Optional[Path] = None, asset: Optional[str] = None) -> Optional[Path]:
    """Write one permutation for the next MATLAB run, or remove the file when perm is None. With `asset` the file is stamped
    (asset=<ASSET>) and matlab_engine/yearsplit_check.m refuses to train or calibrate another asset on it."""
    path = Path(data_dir or DATA_DIR) / FILE
    if perm is None:
        if path.exists():
            path.unlink()
        return None
    text = (f"train={','.join(map(str, perm['train']))}\nval={','.join(map(str, perm['validation']))}\n"
            f"test={','.join(map(str, perm['test']))}\n" + (f"asset={asset.strip().upper()}\n" if asset else ""))
    path.write_text(text, encoding="utf-8")
    return path


def write_for_asset(asset: str, data_dir: Optional[Path] = None) -> Optional[Path]:
    """Before any MATLAB run of the asset: its permutations exist (generated on first use, verified against the asset's fixed seed
    otherwise) and the picked one, if any, is written. Years newer than the permutation file (e.g. 2027) are written as TRAIN years, so
    they are trained on and never silently dropped; the held-out years never change."""
    obj = year_splits.ensure(asset, data_dir)
    perm = year_splits.picked(asset, data_dir)
    if perm is not None:
        perm = year_splits.with_new_years(perm, obj, year_splits.asset_years(asset, data_dir)["all"])
    return write_perm(perm, data_dir, asset)


def heldout_years(asset: str, data_dir: Optional[Path] = None) -> Dict[str, List[int]]:
    """The picked permutation's validation and test years (empty lists before a pick)."""
    p = year_splits.picked(asset, data_dir)
    return {"validation": list(p["validation"]) if p else [], "test": list(p["test"]) if p else []}
