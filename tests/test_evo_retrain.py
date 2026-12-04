"""The app's Retrain (scripts/research/evo/retrain_pick.py, core/evo_retrain.py): a new strategy replaces the old one only when the
chooser picked it, it passes the fair bar and it beats the old one; otherwise the old one and its input groups stay. Every file is in
a temporary folder: nothing real is trained, written or exported."""
import json
import sys

import pytest

from scripts.research.evo import retrain_pick as rp
from core import evo_retrain


CAND_HEAD = "asset,candidate,members,passes_fair_bar,score_train,score_validation,score_test,worst\n"


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    work = tmp_path / "work"
    runs = work / "runs"
    runs.mkdir(parents=True)
    groups = tmp_path / "input_groups.json"
    old = {"default": [], "assets": {"AAA": {"set": "base", "groups": [], "decided": "2026-11-30"},
                                     "BBB": {"set": "xm", "groups": ["xm"], "decided": "2026-11-30"}}}
    groups.write_text(json.dumps(old), encoding="utf-8")
    for name, val in {"WORK": work, "RUNS": runs, "STATUS_FILE": work / "retrain_status.json", "LOG_FILE": work / "retrain.log",
                      "GROUPS_FILE": groups, "GROUPS_BACKUP": work / "retrain_input_groups_before.json",
                      "JOBS_STATE": tmp_path / "jobs_state.json"}.items():
        monkeypatch.setattr(rp, name, val)
    monkeypatch.setattr(rp, "backup_strategies", lambda assets: "backup_test.zip")
    return {"work": work, "runs": runs, "groups": groups, "old": old}


def _fake_training(sandbox, picks):
    """What train_assets --groups-test leaves: choose_<A>.csv, and for a new pick its strategy file and a choose_winners.csv row;
    input_groups.json rewritten with the test's set for every asset."""
    runs = sandbox["runs"]
    winners = ["asset,max_leverage,yrs_train,yrs_validation,yrs_test,candidate,members"]
    g = json.loads(sandbox["groups"].read_text(encoding="utf-8"))
    for a, (cands, pick) in picks.items():
        (runs / f"choose_{a}.csv").write_text(CAND_HEAD + "".join(
            f"{a},{c},1,{int(ok)},0,0,0,{w}\n" for c, ok, w in cands), encoding="utf-8")
        if pick != "live":
            (runs / f"choose_{a}_strategy.mat").write_bytes(b"x")
            winners.append(f"{a},2,30,8,6,{pick},12")
        g["assets"][a] = {"set": "fam_xm", "groups": ["xm"], "families": True, "decided": "2026-12-04", "run": {"seed": 1},
                          "table": [{"set": "fam_xm", "pass_all": 11}]}
    (runs / "choose_winners.csv").write_text("\n".join(winners) + "\n", encoding="utf-8")
    sandbox["groups"].write_text(json.dumps(g), encoding="utf-8")


def _run(monkeypatch, sandbox, assets, picks, export_rc=0):
    calls = []

    def fake_run(args):
        calls.append(args)
        if "--groups-test" in args:
            _fake_training(sandbox, picks)
            return 0
        return export_rc

    monkeypatch.setattr(rp, "run_logged", fake_run)
    monkeypatch.setattr(sys, "argv", ["retrain_pick", *assets, "--seed", "7"])
    rc = rp.main()
    st = json.loads((sandbox["work"] / "retrain_status.json").read_text(encoding="utf-8"))
    return rc, st, calls


def test_new_passing_pick_replaces_and_live_pick_keeps_old_groups(monkeypatch, sandbox):
    picks = {"AAA": ([("live", False, -0.03), ("avg_fam_xm", True, 0.09)], "avg_fam_xm"),
             "BBB": ([("live", True, 0.20), ("avg_all", True, 0.10)], "live")}
    rc, st, calls = _run(monkeypatch, sandbox, ["AAA", "BBB"], picks)
    assert rc == 0 and st["state"] == "COMPLETED"
    assert st["results"]["AAA"]["outcome"] == "replaced" and st["results"]["AAA"]["set"] == "fam_xm"
    assert st["results"]["BBB"]["outcome"] == "kept"
    exports = [c for c in calls if "--export-choice" in c]
    assert len(exports) == 1 and exports[0][-1] == "AAA"
    g = json.loads(sandbox["groups"].read_text(encoding="utf-8"))["assets"]
    assert g["AAA"]["set"] == "fam_xm"                                  # the exported strategy's inputs
    assert g["BBB"]["set"] == "xm" and g["BBB"]["last_test"]["set"] == "fam_xm"   # the live one's inputs, the test kept aside


def test_failing_pick_is_not_exported(monkeypatch, sandbox):
    picks = {"AAA": ([("live", False, -0.05), ("best", False, -0.01)], "best")}
    rc, st, calls = _run(monkeypatch, sandbox, ["AAA"], picks)
    assert st["results"]["AAA"]["outcome"] == "kept" and "fails the fair bar" in st["results"]["AAA"]["reason"]
    assert not [c for c in calls if "--export-choice" in c]
    assert json.loads(sandbox["groups"].read_text(encoding="utf-8"))["assets"]["AAA"]["set"] == "base"


def test_failed_export_keeps_old_groups(monkeypatch, sandbox):
    picks = {"AAA": ([("live", False, -0.03), ("avg_fam_xm", True, 0.09)], "avg_fam_xm")}
    rc, st, _ = _run(monkeypatch, sandbox, ["AAA"], picks, export_rc=1)
    assert st["results"]["AAA"]["outcome"] == "export_failed"
    assert json.loads(sandbox["groups"].read_text(encoding="utf-8"))["assets"]["AAA"]["set"] == "base"


def test_training_failure_restores_groups(monkeypatch, sandbox):
    def fake_run(args):
        sandbox["groups"].write_text("{}", encoding="utf-8")
        return 1
    monkeypatch.setattr(rp, "run_logged", fake_run)
    monkeypatch.setattr(sys, "argv", ["retrain_pick", "AAA"])
    assert rp.main() == 1
    st = json.loads((sandbox["work"] / "retrain_status.json").read_text(encoding="utf-8"))
    assert st["state"] == "FAILED"
    assert json.loads(sandbox["groups"].read_text(encoding="utf-8")) == sandbox["old"]


def test_app_side_checks(tmp_path, monkeypatch):
    monkeypatch.setattr(evo_retrain, "STATUS_FILE", tmp_path / "s.json")
    monkeypatch.setattr(evo_retrain, "LOG_FILE", tmp_path / "l.log")
    with pytest.raises(ValueError):
        evo_retrain.start(["NOT_AN_ASSET"])
    with pytest.raises(ValueError):
        evo_retrain.start([])
    # a RUNNING status whose process is gone reads as FAILED
    (tmp_path / "s.json").write_text(json.dumps({"state": "RUNNING", "pid": 999999, "started_at": "2026-12-04T00:00:00+00:00"}))
    s = evo_retrain.status()
    assert not s["running"] and s["status"]["state"] == "FAILED"
    with pytest.raises(RuntimeError):
        evo_retrain.cancel()
