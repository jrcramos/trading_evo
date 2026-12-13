"""The app's Retrain (scripts/research/evo/retrain_pick.py, core/evo_retrain.py): a new strategy replaces the old one only when the
chooser picked it, it passes the fair bar and it beats the old one; otherwise the old one and its input groups stay. Every file is in
a temporary folder: nothing real is trained, written or exported."""
import json
import sys

import pytest

from scripts.research.evo import retrain_pick as rp
from core import evo_retrain, evo_strategy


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
    models = tmp_path / "models"
    models.mkdir()
    monkeypatch.setattr(evo_strategy, "STRATEGY_DIR", models)
    return {"work": work, "runs": runs, "groups": groups, "old": old, "models": models}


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


def test_a_kept_strategy_records_the_verdict_of_this_test(monkeypatch, sandbox):
    """2026-12-13 recheck: BRK_B and US10Y files, exported before they carried the flag, read as passing while this Retrain's test
    of them failed. The kept file now says so; the strategy id (what the positions are made of) is unchanged."""
    old = {"asset": "BBB", "feature_names": ["a", "b"], "w": [0.5, -0.2], "bias": 0.1, "dead_band": 0.0, "gain": 1.0,
           "smoothing": 0.5, "emax": 1.0, "lev": 2.0, "mu": [0, 0], "sd": [1, 1], "good": [True, True]}
    (sandbox["models"] / "BBB.json").write_text(json.dumps(old), encoding="utf-8")
    sid = evo_strategy.strategy_id(old)
    picks = {"BBB": ([("live", False, -0.0009), ("best", False, -0.01)], "best")}
    rc, st, _ = _run(monkeypatch, sandbox, ["BBB"], picks)
    assert st["results"]["BBB"]["outcome"] == "kept"
    now = json.loads((sandbox["models"] / "BBB.json").read_text(encoding="utf-8"))
    assert now["passes_fair_bar"] is False and evo_strategy.strategy_id(now) == sid
    assert {k: v for k, v in now.items() if k != "passes_fair_bar"} == old
    assert "does NOT pass the fair bar" in (sandbox["work"] / "retrain.log").read_text(encoding="utf-8")
    picks = {"BBB": ([("live", True, 0.05), ("best", False, -0.01)], "live")}           # a later Retrain finds it passing again
    _run(monkeypatch, sandbox, ["BBB"], picks)
    assert json.loads((sandbox["models"] / "BBB.json").read_text(encoding="utf-8"))["passes_fair_bar"] is True
    assert not list(sandbox["models"].glob("*.tmp"))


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


def test_evolved_export_reports_files_not_written(tmp_path, monkeypatch):
    """export_strategies.main (train_assets --export-choice) returns the assets whose file it did NOT write: the app's engine differs
    from MATLAB's positions, or there is no winner file. train_assets then exits with 1, so the Retrain says 'export_failed' and puts
    the asset's input groups back, never 'replaced' with the old file still in place."""
    import numpy as np
    import pandas as pd
    import scipy.io as sio
    from scripts.research.evo import export_strategies as ex
    from core import evo_strategy

    runs, models = tmp_path / "runs", tmp_path / "models"
    runs.mkdir()
    monkeypatch.setattr(ex, "RUNS", runs)
    monkeypatch.setattr(evo_strategy, "STRATEGY_DIR", models)
    monkeypatch.setattr(ex.app_settings, "load", lambda: {})
    names = ["ast_a", "ast_b"]
    dates = [f"2020-01-{d:02d}" for d in range(1, 21)]
    raw = pd.DataFrame({"ast_a": np.sin(np.arange(20)), "ast_b": np.cos(np.arange(20) / 3)}, index=dates)
    monkeypatch.setattr(ex.prep, "build", lambda asset, s: {"feature_names": np.array(names, dtype=object), "mu": np.zeros(2),
                                                            "sd": np.ones(2), "good": np.ones(2, dtype=np.uint8)})
    monkeypatch.setattr(ex.prep, "feature_frame", lambda asset, s: (raw, None))
    x = [0.8, -0.3, 0.05, 0.1, 2.0, 0.2]                                  # w_a, w_b, bias, dead band, gain, smoothing
    strat = {"feature_names": names, "emax": 1.5, "lev": 1.2, "mu": [0.0, 0.0], "sd": [1.0, 1.0], "good": [True, True],
             "w": x[:2], "bias": x[2], "dead_band": x[3], "gain": x[4], "smoothing": x[5]}
    right = evo_strategy.positions(strat, raw)["position"]
    assert right.abs().max() > 0                                          # the check compares real positions, not zeros
    for a, shift in (("GOOD", 0.0), ("BAD", 0.01)):
        sio.savemat(runs / f"choose_{a}_strategy.mat", {"feature_names": np.array(names, dtype=object), "x": np.array(x),
                                                        "emax": 1.5, "lev": 1.2})
        pd.DataFrame({"date": dates, "position": right.to_numpy() + shift}).to_csv(runs / f"choose_{a}_daily.csv", index=False)

    assert ex.main("choose", ["GOOD", "BAD", "NONE"]) == ["BAD", "NONE"]
    assert (models / "GOOD.json").exists() and not (models / "BAD.json").exists() and not (models / "NONE.json").exists()
    assert ex.main("choose", ["GOOD"]) == []
