"""
Retrain the evolved strategy of one or more assets and put the new one in the app only if it beats the old one (2026-12-04, user:
"there is no option in the app to manually re run evo training and picking new strategy if it beats the old"). The Evolved
Strategies tab starts it (core/evo_retrain.py); it also runs by hand:

    python -m scripts.research.evo.retrain_pick AMD BTC [--restarts 12] [--procs 1] [--seed 12345]

Steps, the same as by hand (EVO_STRATEGY_PLAYBOOK.md):
  1. train_assets --groups-test: the 10 input sets (per input and per family) x restarts x 40,000 evaluations, then the chooser
     (evo_choose.m) compares the live strategy, the best restart and the averages, all on the fair bar.
  2. Networks (2026-12-11, user: "When an asset is trained then it should train network and evolved and pick the best"):
     scripts/research/nn/retrain_nn.py trains the network forms on the same data (Adam, the evolution's own rule and objective)
     and ONE chooser, evo_choose.m's rule, takes the best of the live strategy, the evolution's candidates and the networks'
     (runs/choose_<ASSET>_combined.json). If the network step fails, the evolution's chooser decides alone, as before.
  3. Per asset: when the chooser picked a new strategy (not 'live') that passes the fair bar on train, validation AND test (or
     the asset has no strategy yet), it is exported after a backup of the strategy files: an evolved pick by train_assets
     --export-choice (Python = MATLAB check), a network by retrain_nn --export (app engine = training check). Otherwise the live
     strategy stays and the asset's entry in models/evo/input_groups.json goes back to what it was, so a later retrain searches on
     the inputs the live strategy uses; the new test table is kept there as 'last_test'.
Progress goes to _work/evo/retrain_status.json and the log to _work/evo/retrain.log (read by the app).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

WORK = ROOT / "scripts" / "research" / "_work" / "evo"
RUNS = WORK / "runs"
STATUS_FILE = WORK / "retrain_status.json"
LOG_FILE = WORK / "retrain.log"
GROUPS_FILE = ROOT / "models" / "evo" / "input_groups.json"
GROUPS_BACKUP = WORK / "retrain_input_groups_before.json"
JOBS_STATE = ROOT / "config" / "jobs_state.json"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_status(st: dict) -> None:
    st["updated_at"] = _now()
    WORK.mkdir(parents=True, exist_ok=True)
    tmp = STATUS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1), encoding="utf-8")
    os.replace(tmp, STATUS_FILE)


def log(msg: str) -> None:
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}\n")


def run_logged(args: list) -> int:
    """A child process with its output appended to the log."""
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.flush()
        return subprocess.run(args, cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT).returncode


def read_csv_rows(path: Path) -> list:
    import csv
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def chooser_result(asset: str) -> dict:
    """What evo_choose.m decided for the asset: the picked candidate, whether it passes the fair bar, and the live strategy's
    and the pick's worst score (the lowest of train, validation and test)."""
    cands = read_csv_rows(RUNS / f"choose_{asset}.csv")
    by = {c["candidate"]: c for c in cands}
    live = by.get("live")
    res = {"candidates": [{"candidate": c["candidate"], "passes": c["passes_fair_bar"] in ("1", "true", "True"),
                           "worst": float(c["worst"])} for c in cands],
           "live_worst": float(live["worst"]) if live else None,
           "live_passes": (live["passes_fair_bar"] in ("1", "true", "True")) if live else None,
           "pick": "live" if live else None, "pick_passes": None, "pick_worst": None}
    if (RUNS / f"choose_{asset}_strategy.mat").exists():
        win = [r for r in read_csv_rows(RUNS / "choose_winners.csv") if r.get("asset", "").upper() == asset]
        if win and win[0]["candidate"] in by:
            p = by[win[0]["candidate"]]
            res.update(pick=p["candidate"], pick_passes=p["passes_fair_bar"] in ("1", "true", "True"), pick_worst=float(p["worst"]))
    elif live:
        res.update(pick_passes=res["live_passes"], pick_worst=res["live_worst"])
    return res


def combined_result(asset: str) -> dict | None:
    """The joint chooser's decision (scripts/research/nn/retrain_nn.py) in chooser_result's layout, plus the pick's kind and the
    best candidate of each kind; None when the network step left no decision for the asset."""
    f = RUNS / f"choose_{asset}_combined.json"
    if not f.exists():
        return None
    try:
        c = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    brief = lambda r: None if not r else {"candidate": r["candidate"], "passes": r["passes"], "worst": r["worst"],  # noqa: E731
                                          "growth_test": r.get("growth_test"), "kind": r["kind"]}
    return {"candidates": [{"candidate": r["candidate"], "kind": r["kind"], "passes": r["passes"], "worst": r["worst"]}
                           for r in c.get("candidates", [])],
            "live_worst": c.get("live_worst"), "live_passes": c.get("live_passes"), "live_kind": c.get("live_kind"),
            "pick": "live" if c.get("pick_kind") == "live" else c.get("pick"), "pick_kind": c.get("pick_kind"),
            "pick_passes": c.get("pick_passes"), "pick_worst": c.get("pick_worst"),
            "best_evolved": brief(c.get("best_evolved")), "best_network": brief(c.get("best_network")),
            "network_file": c.get("network_file")}


def app_job_running() -> bool:
    try:
        j = json.loads(JOBS_STATE.read_text(encoding="utf-8")).get("active_job") or {}
        return j.get("status") in ("RUNNING", "PENDING")
    except Exception:
        return False


def backup_strategies(assets: list) -> str:
    try:
        from core.backup_manager import backup_manager
        r = backup_manager.run_auto_backup(backup_type="models", reason=f"Before evo retrain export ({', '.join(assets)})",
                                           keep_count=14)
        return r.get("filename", "")
    except Exception as e:                                       # a failed snapshot must not lose the retrain; the log says so
        log(f"Backup before export skipped: {e}")
        return ""


def record_live_verdict(asset: str, passes) -> bool:
    """The kept strategy's file records this Retrain's fair-bar verdict on it, so its card says what the latest test found
    (2026-12-13 recheck: BRK_B and US10Y, exported before the files carried the flag, failed this Retrain's bar by a hair while
    their cards said they passed). The flag only labels the card, the Discord post and the Strategies tab: the positions and the
    strategy id do not read it. Written whole and swapped in, as the app may be reading the file."""
    if passes is None:
        return False
    from core import evo_strategy
    p = evo_strategy.strategy_path(asset)
    if not p.exists():
        return False
    strat = json.loads(p.read_text(encoding="utf-8"))
    if strat.get("passes_fair_bar") is bool(passes):
        return False
    strat["passes_fair_bar"] = bool(passes)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(strat), encoding="utf-8")
    os.replace(tmp, p)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("assets", nargs="+")
    ap.add_argument("--restarts", type=int, default=12)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=int(time.time()) % 100000)
    a = ap.parse_args()
    assets = [x.strip().upper() for x in a.assets if x.strip()]

    st = {"state": "RUNNING", "pid": os.getpid(), "assets": assets, "restarts": a.restarts, "procs": a.procs, "seed": a.seed,
          "started_at": _now(), "finished_at": None, "step": "Training (group test + chooser)", "results": {}, "error": None}
    LOG_FILE.write_text("", encoding="utf-8")
    write_status(st)
    log(f"Retrain {', '.join(assets)} | seed {a.seed} | {a.restarts} restarts x 10 input sets | {a.procs} MATLAB process(es)")
    old_groups = json.loads(GROUPS_FILE.read_text(encoding="utf-8")) if GROUPS_FILE.exists() else {}
    GROUPS_BACKUP.write_text(json.dumps(old_groups, indent=1), encoding="utf-8")   # a Cancel in the app puts it back
    try:
        rc = run_logged([sys.executable, "-u", "-m", "scripts.research.evo.train_assets", "--groups-test", *assets,
                         "--restarts", str(a.restarts), "--procs", str(a.procs), "--seed", str(a.seed)])
        if rc != 0:
            raise RuntimeError(f"training failed (exit {rc}): see the log")

        st["step"] = "Training networks (Adam) on the same data"
        write_status(st)
        for x in assets:                                         # never the decision of an earlier retrain
            for f in (RUNS / f"choose_{x}_combined.json", RUNS / f"choose_{x}_network.json", RUNS / f"choose_{x}_network_daily.csv"):
                f.unlink(missing_ok=True)
        rc = run_logged([sys.executable, "-u", "-m", "scripts.research.nn.retrain_nn", *assets, "--seed", str(a.seed)])
        if rc != 0:
            log(f"Network training failed (exit {rc}): the evolution's chooser decides alone")

        st["step"] = "Comparing with the live strategies"
        write_status(st)
        decided = {}
        for x in assets:
            evo_r = chooser_result(x)
            r = combined_result(x)
            if r is None:
                r = {**evo_r, "pick_kind": "evolved" if evo_r["pick"] not in (None, "live") else ("live" if evo_r["pick"] else None)}
            elif r["pick_kind"] == "evolved" and r["pick"] != evo_r["pick"]:
                # an evolved pick is exported from evo_choose.m's own files, so it must be evo_choose.m's pick
                log(f"{x}: the joint chooser picked {r['pick']} but evo_choose.m picked {evo_r['pick']}; the live strategy stays")
                r = {**r, "pick": "live", "pick_kind": "live", "pick_passes": r["live_passes"], "pick_worst": r["live_worst"],
                     "mismatch": True}
            decided[x] = r
        new_ok = [x for x, r in decided.items()
                  if r["pick"] not in (None, "live") and (r["pick_passes"] or r["live_worst"] is None)]

        if new_ok:
            waited = 0
            while app_job_running() and waited < 4 * 3600:       # never swap a strategy under a running daily job
                if waited == 0:
                    st["step"] = "Waiting for the app's running job to finish before the export"
                    write_status(st)
                    log(st["step"])
                time.sleep(30)
                waited += 30
            st["step"] = f"Exporting {', '.join(new_ok)}"
            write_status(st)
            st["backup"] = backup_strategies(new_ok)

        cur_groups = json.loads(GROUPS_FILE.read_text(encoding="utf-8")) if GROUPS_FILE.exists() else {}
        for x in assets:
            r = decided[x]
            out = {**r}
            if x in new_ok:
                if r.get("pick_kind") == "network":
                    rc = run_logged([sys.executable, "-u", "-m", "scripts.research.nn.retrain_nn", "--export", x])
                else:
                    rc = run_logged([sys.executable, "-u", "-m", "scripts.research.evo.train_assets", "--export-choice", x])
                if rc == 0:
                    out["outcome"] = "replaced"
                    out["set"] = cur_groups.get("assets", {}).get(x, {}).get("set") if r.get("pick_kind") != "network" else None
                    log(f"{x}: NEW {'network' if r.get('pick_kind') == 'network' else 'evolved'} strategy {r['pick']} "
                        f"(worst {r['pick_worst']:+.3f}) replaces the live one "
                        f"({'none' if r['live_worst'] is None else format(r['live_worst'], '+.3f')})")
                else:
                    out["outcome"] = "export_failed"
                    log(f"{x}: the export failed (exit {rc}); the live strategy stays")
            else:
                out["outcome"] = "kept"
                why = ("the live strategy is still the best" if r["pick"] == "live"
                       else f"the best new candidate ({r['pick']}, worst {r['pick_worst']:+.3f}) fails the fair bar")
                out["reason"] = why
                log(f"{x}: live strategy kept: {why}")
            if out["outcome"] != "replaced" and record_live_verdict(x, r.get("live_passes")):
                log(f"{x}: the live strategy's file now records this test's verdict: it "
                    f"{'passes' if r['live_passes'] else 'does NOT pass'} the fair bar")
            if out["outcome"] != "replaced":                     # input_groups.json goes back to the live strategy's inputs
                new_entry = cur_groups.get("assets", {}).get(x)
                old_entry = old_groups.get("assets", {}).get(x)
                cur_groups.setdefault("assets", {})
                if old_entry is not None:
                    restored = dict(old_entry)
                    if new_entry is not None:
                        restored["last_test"] = {k: new_entry.get(k) for k in ("set", "decided", "run", "table")}
                    cur_groups["assets"][x] = restored
                else:
                    cur_groups["assets"].pop(x, None)
            st["results"][x] = out
        GROUPS_FILE.write_text(json.dumps(cur_groups, indent=1), encoding="utf-8")
        st["state"] = "COMPLETED"
        st["step"] = "Done"
    except Exception as e:
        if old_groups:
            GROUPS_FILE.write_text(json.dumps(old_groups, indent=1), encoding="utf-8")
        st["state"] = "FAILED"
        st["error"] = str(e)
        st["step"] = "Failed"
        log(f"FAILED: {e}")
    st["finished_at"] = _now()
    write_status(st)
    log("Finished.")
    return 0 if st["state"] == "COMPLETED" else 1


if __name__ == "__main__":
    sys.exit(main())
