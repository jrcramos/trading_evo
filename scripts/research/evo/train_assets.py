"""Evolve (or re-evolve) the app's trading strategy of one or more assets, start to finish. See EVO_STRATEGY_PLAYBOOK.md.

    python -m scripts.research.evo.train_assets GOLD              one asset, at most 1.5 hours
    python -m scripts.research.evo.train_assets NIKKEI --hours 4  a longer search for an asset that found none
    python -m scripts.research.evo.train_assets --all             every asset in turn (replaces every strategy that finds a winner)
    python -m scripts.research.evo.train_assets GOLD --seed 7     another seed = another search
    python -m scripts.research.evo.train_assets --prep-only       steps 1-2 only (features + datasets of every asset)
    python -m scripts.research.evo.train_assets --groups-test --all          which extra input groups each asset uses (below)
    python -m scripts.research.evo.train_assets --groups-test NEWASSET       the same for a newly added asset

Extra input groups (2026-11-13, core/evo_extra_inputs.py): ast_ astral, cal_ calendar, xm_ other markets. Every dataset carries them;
models/evo/input_groups.json says which ones each asset's strategy may use, and step 3 leaves the others out. --groups-test decides
it: per asset, the same seeds and a fixed number of restarts (no stop on a pass) for each input set (base, +ast, +cal, +xm, +all),
every restart's final leader scored on train, validation and test years (evo_inputs_score.m); the set with the most leaders that
pass all three wins (ties: more test growth, then fewer inputs) and is written to input_groups.json. An asset not in the file uses
"default" (the base 230 inputs).

Family weights (2026-12-04, user: "each asset tests both family and non family weights"): every input set of --groups-test also runs
with ONE WEIGHT PER INPUT FAMILY (fam_base .. fam_all: about 17-34 families instead of 230-339 inputs, evo_families.m; on BTC 7 and
9 of 12 restarts passed against 1 and 0). The family datasets (_work/evo/data_fam) are built from the input datasets after step 2.
The set that wins may be a family set: input_groups.json then says "families": true and a retrain of the asset searches on the
families. A family strategy is written exactly as a strategy on the inputs (evo_family_to_inputs.m), so the app trades it as any
other and the strategy file looks the same.

Steps (one MATLAB at a time, assets one after another):
  1. MATLAB export_evo_features: make_inputs' features of EVERY asset from the current price files (the leverage of an asset is set
     against BTC's daily risk, so all assets are prepared, not only the ones being trained).
  2. prep_evo_data: one dataset per asset, 214 price signals + 16 Fibonacci readings, standardised on the asset's train
     years (core.year_splits.split_years: the fixed per-asset year permutation); then MATLAB evo_build_families: the same
     datasets with one column per input family.
  3. MATLAB run_evo_assets, fair bar (mode 3): REvo restarts until a strategy beats the asset's 1x hold and a constant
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
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from core import app_settings, evo_strategy                    # noqa: E402
from scripts.research.evo import export_strategies, prep_evo_data as prep   # noqa: E402

HERE = Path(__file__).resolve().parent
PREFIX = "live"
GROUPS_FILE = evo_strategy.STRATEGY_DIR / "input_groups.json"
EXTRA = ("ast", "cal", "xm")
SET_GROUPS = {"base": [], "ast": ["ast"], "cal": ["cal"], "xm": ["xm"], "all": ["ast", "cal", "xm"]}
SET_GROUPS.update({f"fam_{k}": v for k, v in list(SET_GROUPS.items())})      # the same sets, one weight per input family


def input_groups() -> dict:
    import json
    try:
        return json.loads(GROUPS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {"default": [], "assets": {}}


def drop_prefixes(asset: str) -> list:
    """Inputs a run of this asset leaves out: the extra groups the asset does not use."""
    cfg = input_groups()
    use = cfg.get("assets", {}).get(asset.upper(), {}).get("groups", cfg.get("default", []))
    return [f"{g}_" for g in EXTRA if g not in use]


def data_dir(asset: str) -> str:
    """Dataset folder a retrain of this asset searches on: 'data_fam' (one weight per input family) when its group test chose a
    family set, else 'data' (one weight per input)."""
    a = input_groups().get("assets", {}).get(asset.upper(), {})
    return "data_fam" if a.get("families") else "data"


def build_families() -> None:
    """The family datasets from the input datasets (run after prep_evo_data)."""
    matlab("evo_build_families('data', 'data_fam');", 1800)


def matlab_parallel(cmds: list, timeout_sec: float) -> None:
    """Several MATLAB processes at once (the group test splits the assets); each one's output to runs/<name>.log."""
    procs = []
    for name, cmd in cmds:
        log = open(prep.WORK / "runs" / f"{name}.log", "w", encoding="utf-8")
        full = f"addpath('{HERE.as_posix()}'); {cmd}"
        print(f"[matlab:{name}] {cmd}", flush=True)
        procs.append((name, subprocess.Popen(["matlab", "-batch", full], cwd=str(HERE), stdout=log, stderr=subprocess.STDOUT), log))
    t0 = time.time()
    for name, pr, log in procs:
        pr.wait(timeout=max(60.0, timeout_sec - (time.time() - t0)))
        log.close()
        if pr.returncode != 0:
            raise RuntimeError(f"MATLAB process {name} failed (see runs/{name}.log)")


def decide_groups(assets: list, run: dict | None = None) -> dict:
    """Per asset, from runs/g_inputs_scores_groups.csv: the input set whose restarts' leaders pass train, validation AND test most
    often; ties by the median test growth of those passers, then by fewer inputs. Written to models/evo/input_groups.json."""
    import json
    sc = pd.read_csv(prep.WORK / "runs" / "x_inputs_scores_groups.csv")
    cfg = input_groups()
    cfg.setdefault("default", [])
    cfg.setdefault("assets", {})
    order = list(SET_GROUPS)
    for a in assets:
        t = sc[sc["asset"] == a]
        if t.empty:
            continue
        rows = []
        for name, g in t.groupby("inputs"):
            ok = (g["score_train"] > 0) & (g["score_validation"] > 0) & (g["score_test"] > 0)
            tv = (g["score_train"] > 0) & (g["score_validation"] > 0)
            rows.append({"set": name, "restarts": len(g), "pass_all": int(ok.sum()), "pass_train_val": int(tv.sum()),
                         "median_test_growth": float(g.loc[ok, "growth_test"].median()) if ok.any() else float("nan"),
                         "rank_inputs": order.index(name) if name in order else 99})
        r = pd.DataFrame(rows)
        r["mt"] = r["median_test_growth"].fillna(-1e9)
        best = r.sort_values(["pass_all", "mt", "rank_inputs"], ascending=[False, False, True]).iloc[0]
        cfg["assets"][a] = {"groups": SET_GROUPS.get(best["set"], []), "set": best["set"],
                            "families": str(best["set"]).startswith("fam_"),
                            "decided": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "run": run or {},
                            "table": r.drop(columns=["mt", "rank_inputs"]).to_dict(orient="records")}
        print(f"  {a}: {best['set']} ({int(best['pass_all'])} of {int(best['restarts'])} leaders pass train, validation and test) | "
              + ", ".join(f"{x['set']} {x['pass_all']}" for x in rows))
    GROUPS_FILE.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    return cfg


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
    ap.add_argument("--prep-only", action="store_true", help="only the features and datasets of every asset (steps 1-2)")
    ap.add_argument("--groups-test", action="store_true", help="decide which extra input groups the named assets use")
    ap.add_argument("--restarts", type=int, default=12, help="restarts per input set in --groups-test")
    ap.add_argument("--procs", type=int, default=2, help="MATLAB processes at once in --groups-test (about 2 GB of RAM each)")
    ap.add_argument("--export-choice", action="store_true",
                    help="write the picks of the last --groups-test (runs/choose_*) to models/evo for the named assets")
    args = ap.parse_args()

    known = [a.upper() for a in app_settings.asset_ids()]
    assets = known if args.all else [a.upper() for a in args.assets]
    if args.prep_only:
        cell0 = lambda xs: "{" + ",".join(f"'{x}'" for x in xs) + "}"      # noqa: E731
        matlab(f"export_evo_features({cell0(known)}, '{prep.FEAT.as_posix()}');", 1800)
        prep.main()
        build_families()
        return
    if not assets:
        ap.error("name at least one asset, or --all")
    if args.export_choice:
        # the record that goes into the strategy file (stats) comes from the report of the chooser's daily positions
        subprocess.run([sys.executable, str(HERE / "report_evo_assets.py"), "choose"], cwd=str(ROOT), check=True,
                       stdout=subprocess.DEVNULL)
        if export_strategies.main("choose", assets):     # a file not written: the Retrain must not count it as replaced
            sys.exit(1)
        return
    bad = [a for a in assets if a not in known]
    if bad:
        ap.error(f"not an asset of the app: {', '.join(bad)} (add it first: ASSET_PLAYBOOK.md)")
    print(f"Evolving {', '.join(assets)} | seed {args.seed} | at most {args.hours:g} h each", flush=True)

    (prep.WORK / "runs").mkdir(parents=True, exist_ok=True)
    cell = lambda xs: "{" + ",".join(f"'{x}'" for x in xs) + "}"          # noqa: E731
    matlab(f"export_evo_features({cell(known)}, '{prep.FEAT.as_posix()}');", 1800)
    prep.main()
    build_families()
    if args.groups_test:
        n = max(1, min(args.procs, len(assets)))
        parts = [assets[i::n] for i in range(n)]
        for a in assets:                                                 # a fresh test: earlier group runs of these assets go
            for f in (prep.WORK / "runs").glob(f"g_*_{a}_*"):
                f.unlink()
        matlab_parallel([(f"groups_{i + 1}", f"run_evo_inputs_test({args.seed}, {args.restarts}, {args.per_restart}, 'groups', "
                          f"{cell(part)});") for i, part in enumerate(parts) if part], 7 * 24 * 3600)
        matlab("evo_inputs_score('groups');", 3600)
        print("\nInput groups per asset (leaders passing train, validation and test, per input set):")
        decide_groups(assets, {"seed": args.seed, "restarts": args.restarts, "per_restart": args.per_restart})
        print(f"Written to {GROUPS_FILE}.")
        # what each asset should trade: live / best single leader / average of the passing leaders (evo_choose.m); not exported yet
        matlab(f"evo_choose({cell(assets)});", 7200)
        subprocess.run([sys.executable, str(HERE / "report_evo_assets.py"), "choose"], cwd=str(ROOT), check=False)
        print("Candidates per asset: runs/choose_<ASSET>.csv. To put the picks in the app: "
              f"python -m scripts.research.evo.train_assets --export-choice {' '.join(assets)}")
        return
    for a in assets:                                                     # a winner of an earlier run must not be exported as this run's
        for f in (prep.WORK / "runs").glob(f"{PREFIX}_{a}_*"):
            f.unlink()
    by_drop: dict = {}                                    # one MATLAB run per set of left-out inputs and dataset (input_groups.json)
    for a in assets:
        by_drop.setdefault((tuple(drop_prefixes(a)), data_dir(a)), []).append(a)
    for (drop, ddir), group in by_drop.items():
        matlab(f"run_evo_assets({args.seed}, {args.per_restart}, {args.hours:g}, 3, '{PREFIX}', {cell(list(drop))}, {cell(group)}, "
               f"'{ddir}');", len(group) * (args.hours * 3600 + 1800))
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
            print(f"  {a}: no strategy passed in {args.hours:g} h; " + ("the earlier file is kept" if evo_strategy.load_strategy(a) else "it has no strategy yet"))
    print(f"Report: {prep.WORK / 'runs' / (PREFIX + '_report.csv')} and {prep.WORK / (PREFIX + '_report.png')}")


if __name__ == "__main__":
    main()
