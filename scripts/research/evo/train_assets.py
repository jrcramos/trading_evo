"""Evolve (or re-evolve) the app's trading strategy of one or more assets, start to finish. See EVO_STRATEGY_PLAYBOOK.md.

    python -m scripts.research.evo.train_assets GOLD              one asset, at most 1.5 hours
    python -m scripts.research.evo.train_assets NIKKEI --hours 4  a longer search for an asset that found none
    python -m scripts.research.evo.train_assets --all             every asset in turn (replaces every strategy that finds a winner)
    python -m scripts.research.evo.train_assets GOLD --seed 7     another seed = another search

Steps (one MATLAB at a time, assets one after another):
  1. MATLAB export_evo_features: make_inputs' features of EVERY asset from the current price files (the leverage of an asset is set
     against BTC's daily risk, so all assets are prepared, not only the ones being trained).
  2. prep_evo_data --no-knn: one dataset per asset, 214 price signals + 16 Fibonacci readings, standardised on the asset's train
     years (core.year_splits.split_years: the fixed per-asset year permutation).
  3. MATLAB run_evo_assets, fair bar (mode 3), no knn_ inputs: REvo restarts until a strategy beats the asset's 1x hold and a constant
     position of its own average size, with no deeper fall than hold, on train, validation and test years; or the hours run out.
  4. MATLAB evo_asset_export, report_evo_assets.py: daily positions and the behaviour report of the run.
  5. export_strategies: models/evo/<ASSET>.json for the trained assets only, written only when the app's Python engine gives the same
     position as MATLAB on every day. An asset without a winner keeps the file it had (or none).

Run outputs are in scripts/research/_work/evo/runs (not in git): live_<ASSET>.log style text, leaders, daily positions, the report.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from core import app_settings, evo_strategy                    # noqa: E402
from scripts.research.evo import export_strategies, prep_evo_data as prep   # noqa: E402

HERE = Path(__file__).resolve().parent
PREFIX = "live"


def matlab(cmd: str, timeout_sec: float) -> None:
    full = f"addpath('{HERE.as_posix()}'); {cmd}"
    print(f"[matlab] {cmd}", flush=True)
    res = subprocess.run(["matlab", "-batch", full], cwd=str(HERE), timeout=timeout_sec)
    if res.returncode != 0:
        raise RuntimeError(f"MATLAB failed on: {cmd}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Evolve the trading strategy of one or more assets (EVO_STRATEGY_PLAYBOOK.md)")
    ap.add_argument("assets", nargs="*", help="asset ids, e.g. GOLD BTC")
    ap.add_argument("--all", action="store_true", help="every asset of the app")
    ap.add_argument("--hours", type=float, default=1.5, help="longest search per asset")
    ap.add_argument("--seed", type=int, default=int(time.time()) % 100000, help="seed of the search (default: from the clock)")
    ap.add_argument("--per-restart", type=int, default=40000, help="strategy evaluations per restart")
    args = ap.parse_args()

    known = [a.upper() for a in app_settings.asset_ids()]
    assets = known if args.all else [a.upper() for a in args.assets]
    if not assets:
        ap.error("name at least one asset, or --all")
    bad = [a for a in assets if a not in known]
    if bad:
        ap.error(f"not an asset of the app: {', '.join(bad)} (add it first: ASSET_PLAYBOOK.md)")
    print(f"Evolving {', '.join(assets)} | seed {args.seed} | at most {args.hours:g} h each", flush=True)

    (prep.WORK / "runs").mkdir(parents=True, exist_ok=True)
    cell = lambda xs: "{" + ",".join(f"'{x}'" for x in xs) + "}"          # noqa: E731
    matlab(f"export_evo_features({cell(known)}, '{prep.FEAT.as_posix()}');", 1800)
    prep.main(with_knn=False)
    for a in assets:                                                     # a winner of an earlier run must not be exported as this run's
        for f in (prep.WORK / "runs").glob(f"{PREFIX}_{a}_*"):
            f.unlink()
    matlab(f"run_evo_assets({args.seed}, {args.per_restart}, {args.hours:g}, 3, '{PREFIX}', {{'knn_'}}, {cell(assets)});",
           len(assets) * (args.hours * 3600 + 1800))
    matlab(f"evo_asset_export('{PREFIX}');", 3600)
    subprocess.run([sys.executable, str(HERE / "report_evo_assets.py"), PREFIX], cwd=str(ROOT), check=True)
    export_strategies.main(PREFIX, assets)

    print("\nResult:")
    for a in assets:
        won = (prep.WORK / "runs" / f"{PREFIX}_{a}_strategy.mat").exists()
        st = (evo_strategy.load_strategy(a) or {}).get("stats") or {}
        if won and st:
            g = {k: st.get(k, {}).get("growth") for k in ("train", "validation", "test")}
            print(f"  {a}: new strategy written | % a year: train {g['train']}, validation {g['validation']}, test {g['test']} "
                  f"(hold on test {st.get('test', {}).get('hold')}, largest fall on test {st.get('test', {}).get('drawdown')}%)")
        elif won:
            print(f"  {a}: a winner was found but its file was NOT written (see the lines above)")
        else:
            print(f"  {a}: no strategy passed in {args.hours:g} h; " + ("the earlier file is kept" if evo_strategy.load_strategy(a) else "it stays on the KNN"))
    print(f"Report: {prep.WORK / 'runs' / (PREFIX + '_report.csv')} and {prep.WORK / (PREFIX + '_report.png')}")
    try:                                    # the Settings table "Who trades each asset" (strategy vs KNN on held-out years)
        from core import evo_compare
        cmp = evo_compare.build()
        print(f"Strategy vs KNN table rebuilt: the strategy is better on both held-out sets for {', '.join(evo_compare.recommended(cmp)) or 'none'}")
    except Exception as e:
        print(f"Strategy vs KNN table not rebuilt ({e}); use 'Recompute the comparison' in Settings")


if __name__ == "__main__":
    main()
