"""
Pick the training-year permutation of an asset (the user's method, 2026-10-13).

For each of the asset's 10 fixed permutations (core/year_splits.py) the KNN ensemble is trained once by MATLAB with the Full Reset tuning
steps (matlab_engine/perm_train.m: train years fit, validation years guide the selection, test years untouched); the causal walk-forward
export MATLAB writes is then scored on the permutation's validation + test years: direction error = share of wrong 21-day up / down calls
of the ensemble vote, one call per 21 bars (core/validation.non_overlapping_accuracy). The permutation with the lowest combined error is
recorded as `picked` and its model is kept; from then on every training of the asset uses it.

The trainings run in ONE MATLAB instance (matlab_engine/perm_search.m); each permutation is trained in its own copy of the engine
folder, so permutations never share yearsplit.txt, the model file or the export. Default since 2026-10-14: one permutation after
another (workers=1), each training using MATLAB's 6-thread pool for its day loops and the GPU for the neighbour search. Measured
on SP500 (whole history from 1927): 13.5 min per permutation this way, while a process parpool of 3 stalled (every worker that
touches the GPU reserves ~3 GB and runs its loops serially; the PC has ~4-6 GB free). workers > 1 still opens a process parpool.
Python only prepares the folders, starts MATLAB and reads the exports; every KNN computation is MATLAB's. Resumable: finished
permutations are stored in the splits file, and a folder whose training already finished is scored without training again.

    python -m core.permutation_search GOLD            # in the app's matlab_engine
    python -m core.permutation_search GOLD --matlab-dir <copy of matlab_engine> --workers 1
"""

from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from core import training_split, year_splits
from core.validation import load_predictions, non_overlapping_accuracy

logger = logging.getLogger("OmniKNN-PermutationSearch")
MATLAB_DIR = Path(__file__).resolve().parent.parent / "matlab_engine"
METRIC = "val_test_direction_error_pct"
WORKERS = 1


def _files(asset: str, data_dir: Path) -> Dict[str, Path]:
    """Everything one training writes (perm_train.m): the model, the feature search, the walk-forward export and the Backtest tab's
    JSON. The winner's copies replace the asset's files, so the app shows the picked model everywhere."""
    return {"model": data_dir / f"{asset}_knn_model.mat", "search": data_dir / f"{asset}_heterogeneous_search_results.mat",
            "oos": data_dir / f"{asset}_oos_predictions.csv", "backtest": data_dir / f"{asset}_backtest.json"}


def score_export(asset: str, perm: Dict[str, Any], data_dir: Path) -> Dict[str, Any]:
    df = load_predictions(asset, data_dir)
    if df is None or df.empty:
        raise RuntimeError(f"{asset}: no walk-forward export after training")
    yr = pd.to_datetime(df["date"]).dt.year
    out: Dict[str, Any] = {"index": perm["index"]}
    for name, years in (("validation", perm["validation"]), ("test", perm["test"]),
                        ("val_test", perm["validation"] + perm["test"]), ("train", perm["train"])):
        sub = df[yr.isin(years)]
        acc = non_overlapping_accuracy(sub, "raw_dir") if len(sub) else {"available": False}
        act = non_overlapping_accuracy(sub, "active_dir") if len(sub) else {"available": False}
        out[f"{name}_raw_accuracy_pct"] = acc.get("accuracy_pct") if acc.get("available") else None
        out[f"{name}_independent_calls"] = acc.get("independent_trades") if acc.get("available") else 0
        out[f"{name}_active_accuracy_pct"] = act.get("accuracy_pct") if act.get("available") else None
    a = out["val_test_raw_accuracy_pct"]
    out[METRIC] = round(100.0 - a, 2) if a is not None else 100.0
    return out


def _workdir(mdir: Path, asset: str, k: int) -> Path:
    return mdir / "_perm_work" / asset / f"perm{k}"


def _prepare(mdir: Path, asset: str, perm: Dict[str, Any]) -> Path:
    """A private copy of the engine for one permutation: the scripts, every price / settings file, this asset's model files only,
    and the permutation's yearsplit.txt."""
    w = _workdir(mdir, asset, perm["index"])
    if w.exists():
        shutil.rmtree(w, ignore_errors=True)
    (w / "data").mkdir(parents=True)
    for f in mdir.glob("*.m"):
        shutil.copyfile(f, w / f.name)
    for f in (mdir / "data").iterdir():
        if not f.is_file() or "_perm" in f.stem or "analog_history" in f.name:
            continue
        if f.suffix in (".csv", ".json", ".txt") or (f.suffix == ".mat" and f.name.startswith(asset + "_")):
            shutil.copyfile(f, w / "data" / f.name)
    training_split.write_perm(perm, w / "data", asset)
    return w


def _status(w: Path) -> str:
    try:
        return (w / "perm_status.txt").read_text(encoding="utf-8", errors="replace").strip()
    except Exception:
        return ""


def run(asset: str, matlab_dir: Optional[Path] = None, step_callback: Optional[Callable[[str, float, Optional[str]], None]] = None,
        timeout_sec: int = 12 * 3600, matlab_cmd: str = "matlab", workers: int = WORKERS) -> Dict[str, Any]:
    asset = asset.strip().upper()
    mdir = Path(matlab_dir or MATLAB_DIR)
    ddir = mdir / "data"
    obj = year_splits.ensure(asset, ddir)
    if obj.get("picked"):
        return obj
    files = _files(asset, ddir)
    progress: Dict[str, Any] = dict(obj.get("search_progress") or {})
    perms: List[Dict[str, Any]] = obj["permutations"]
    pending = [p for p in perms if str(p["index"]) not in progress]
    to_train = [p for p in pending if _status(_workdir(mdir, asset, p["index"])) != "DONE"]
    if to_train:
        dirs = [_prepare(mdir, asset, p) for p in to_train]
        n_w = min(workers, len(to_train))
        msg = (f"{asset}: training {len(to_train)} permutations in one MATLAB parpool of {n_w} workers" if n_w > 1 else
               f"{asset}: training {len(to_train)} permutations one after another in one MATLAB (thread pool + GPU per training)")
        logger.info(msg)
        if step_callback:
            step_callback("Permutation search", len(progress) / len(perms), msg)
        cell = "{" + ", ".join("'" + str(d).replace("\\", "/") + "'" for d in dirs) + "}"
        cmd = f"cd('{str(mdir).replace(chr(92), '/')}'); perm_search('{asset}', {cell}, {n_w}); exit;"
        t0 = time.time()
        res = subprocess.run([matlab_cmd, "-batch", cmd], capture_output=True, text=True, timeout=timeout_sec)
        logger.info(f"{asset}: MATLAB parpool finished in {(time.time() - t0) / 60:.1f} min (exit {res.returncode})")
    for perm in pending:
        k = perm["index"]
        w = _workdir(mdir, asset, k)
        st = _status(w)
        if st != "DONE":
            tail = "\n".join((w / "matlab.log").read_text(encoding="utf-8", errors="replace").strip().splitlines()[-15:]) if (w / "matlab.log").exists() else ""
            raise RuntimeError(f"{asset}: training {k} did not finish ({st or 'no status'}):\n{tail}")
        score = score_export(asset, perm, w / "data")
        for key, dst in files.items():   # keep this permutation's model next to the asset's files
            src = w / "data" / dst.name
            if src.exists():
                shutil.copyfile(src, dst.with_name(dst.stem + f"_perm{k}" + dst.suffix))
        progress[str(k)] = score
        obj["search_progress"] = progress
        year_splits.save(obj, ddir)
        shutil.rmtree(w, ignore_errors=True)
        logger.info(f"{asset}: permutation {k} -> {METRIC} {score[METRIC]}")
    results = [progress[str(p["index"])] for p in perms]
    obj = year_splits.record_pick(asset, results, METRIC, ddir)
    best = obj["picked"]
    for key, dst in files.items():
        src = dst.with_name(dst.stem + f"_perm{best}" + dst.suffix)
        if src.exists():
            shutil.copyfile(src, dst)
    for p in perms:   # the losing models are large (hundreds of MB each); their scores stay in the splits file
        for key, dst in files.items():
            f = dst.with_name(dst.stem + f"_perm{p['index']}" + dst.suffix)
            if f.exists() and (p["index"] != best or key != "oos"):
                f.unlink()
    shutil.rmtree(mdir / "_perm_work" / asset, ignore_errors=True)
    training_split.write_perm(year_splits.picked(asset, ddir), ddir, asset)
    if step_callback:
        step_callback("Permutation search", 1.0, f"{asset}: picked permutation {best}")
    return obj


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("asset")
    ap.add_argument("--matlab-dir", default=None)
    ap.add_argument("--workers", type=int, default=WORKERS)
    a = ap.parse_args()
    o = run(a.asset, Path(a.matlab_dir) if a.matlab_dir else None, workers=a.workers)
    print(f"{o['asset']}: picked permutation {o['picked']}")
    for r in o["pick_results"]:
        print(r)
