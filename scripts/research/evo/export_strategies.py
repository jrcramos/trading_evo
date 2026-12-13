"""Turn the per-asset winners of an evolution run into the app's strategy files, models/evo/<ASSET>.json (core/evo_strategy.py).

    python -m scripts.research.evo.export_strategies live         (after evo_asset_export('live') and report_evo_assets.py live)
    python -m scripts.research.evo.export_strategies live GOLD    (only GOLD's file; the others stay as they are)

For each asset with runs/<prefix>_<ASSET>_strategy.mat: the winner's contributions and settings, the train-year mean / sd of every
input it uses (frozen: the app standardises new days with these), its leverage factor, and its train / validation / test record
from runs/<prefix>_report.csv. Then the check that matters: the app's Python engine must give the same position as MATLAB on every
day of the history (runs/<prefix>_<ASSET>_daily.csv); an asset that differs is NOT written. main() returns the assets not
written (a named asset without a winner file counts), and the command exits with 1 when there are any, so the Retrain
(retrain_pick.py, through train_assets --export-choice) never reports a strategy as replaced when its file was not written.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from core import app_settings, evo_strategy                    # noqa: E402
from scripts.research.evo import prep_evo_data as prep          # noqa: E402

RUNS = prep.WORK / "runs"


def main(prefix: str, only: list | None = None) -> list:
    """Write the strategy file of each winner of the run (only the named assets, if any). Returns the assets NOT written."""
    only = [a.upper() for a in only] if only else None
    written, failed = [], []
    s = app_settings.load()
    rep = RUNS / f"{prefix}_report.csv"
    R = pd.read_csv(rep) if rep.exists() else None
    evo_strategy.STRATEGY_DIR.mkdir(parents=True, exist_ok=True)
    for f in sorted(RUNS.glob(f"{prefix}_*_strategy.mat")):
        asset = f.name[len(prefix) + 1:-len("_strategy.mat")]
        if only and asset not in only:
            continue
        m = sio.loadmat(f)
        names = [str(x[0]).strip() for x in np.ravel(m["feature_names"])]
        F = len(names)
        if "X" in m:
            # evo_choose.m: one or more members (columns), contributions on the union of inputs scaled to sqrt(F_union). Inputs no
            # member uses are dropped and the contributions rescaled, so score = Z w / sqrt(len(feature_names)) + bias is unchanged.
            X = np.asarray(m["X"], float).reshape(F + 4, -1)
            keep = np.flatnonzero(np.any(X[:F] != 0, axis=1))
            scale = np.sqrt(len(keep) / F)
            members = [{"w": [float(v) for v in X[keep, j] * scale], "bias": float(X[F, j]), "dead_band": float(X[F + 1, j]),
                        "gain": float(X[F + 2, j]), "smoothing": float(X[F + 3, j])} for j in range(X.shape[1])]
            names = [names[i] for i in keep]
            F = len(names)
        else:
            x = np.ravel(m["x"]).astype(float)
            members = [{"w": [float(v) for v in x[:F]], "bias": float(x[F]), "dead_band": float(x[F + 1]), "gain": float(x[F + 2]),
                        "smoothing": float(x[F + 3])}]
        b = prep.build(asset, s)                                   # the research rows: names, train mean / sd
        col = {n: i for i, n in enumerate(b["feature_names"])}
        idx = [col[n] for n in names]
        strat = {
            "asset": asset, "created": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "source_run": prefix,
            "feature_names": names,
            "emax": float(np.ravel(m["emax"])[0]), "lev": float(np.ravel(m["lev"])[0]),
            "mu": [float(v) if np.isfinite(v) else 0.0 for v in b["mu"][idx]],
            "sd": [float(v) if np.isfinite(v) else 0.0 for v in b["sd"][idx]],
            "good": [bool(v) for v in b["good"][idx]],
        }
        if len(members) == 1:
            strat.update(members[0])                                             # the classic single-strategy layout
        else:
            strat["members"] = members                                           # the app trades their average position
        if "candidate" in m:
            strat["candidate"] = str(np.ravel(m["candidate"])[0])
        # evo_choose.m since 2026-11-23: False = the best so far, which fails the fair bar (off unless the user switches it on).
        # Files without the key passed it (nothing else was exported before).
        strat["passes_fair_bar"] = bool(np.ravel(m["passes_fair_bar"])[0]) if "passes_fair_bar" in m else True
        strat["input_groups"] = sorted({n.split("_")[0] for n in names if n.startswith(("ast_", "cal_", "xm_"))})
        strat["max_leverage"] = strat["emax"] * strat["lev"]
        if R is not None:
            strat["stats"] = {r["years"]: {k: (None if pd.isna(r[k]) else round(float(r[k]), 2)) for k in (
                "growth", "hold", "same_size_hold", "drawdown", "hold_drawdown", "long_pct", "short_pct", "flat_pct", "avg_size",
                "flips_per_year")} for _, r in R[R.asset == asset].iterrows()}
        frame, _ = prep.feature_frame(asset, s)
        py = evo_strategy.positions(strat, frame)["position"]
        ml = pd.read_csv(RUNS / f"{prefix}_{asset}_daily.csv").set_index("date")["position"]
        both = pd.concat([py.rename("py"), ml.rename("ml")], axis=1, join="inner")
        gap = float((both.py - both.ml).abs().max())
        if len(both) < len(ml) or gap > 1e-6:
            print(f"{asset}: NOT WRITTEN, Python and MATLAB positions differ (max gap {gap:.2e} on {len(both)} of {len(ml)} days)")
            failed.append(asset)
            continue
        evo_strategy.strategy_path(asset).write_text(json.dumps(strat), encoding="utf-8")
        print(f"{asset}: written, {F} inputs, top position {strat['max_leverage']:.1f}x, Python = MATLAB on {len(both)} days (max gap {gap:.1e})")
        written.append(asset)
    for a in (only or []):
        if a not in written and a not in failed:
            print(f"{a}: NOT WRITTEN, no winner file runs/{prefix}_{a}_strategy.mat")
            failed.append(a)
    return failed


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1] if len(sys.argv) > 1 else "live", sys.argv[2:]) else 0)
