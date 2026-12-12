"""
Networks in the app's Retrain (scripts/research/nn/retrain_nn.py, scripts/research/evo/retrain_pick.py, core/evo_strategy.py): a
network written as a strategy file must trade exactly as it was trained (input sets, family sets and PCA layers folded onto the
inputs), the app's engine must run it and explain it, ONE chooser must take the best of the live strategy, the evolution's
candidates and the networks' by evo_choose.m's rule, and a winning network must be exported by its own path. Synthetic data and
temporary folders only: nothing real is trained, written or exported.
"""

import json
import sys

import numpy as np
import pandas as pd
import pytest
import scipy.io as sio

torch = pytest.importorskip("torch")

from core import evo_explain, evo_strategy  # noqa: E402
from scripts.research.evo import retrain_pick as rp  # noqa: E402
from scripts.research.nn import nn_adam as M  # noqa: E402
from scripts.research.nn import retrain_nn as R  # noqa: E402

from tests.test_nn_adam import _synthetic  # noqa: E402

CPU = torch.device("cpu")


def _cand(name, ok, worst, kind=None):
    return {"candidate": name, "passes": ok, "worst": worst,
            "kind": kind or ("live" if name == "live" else "network" if name.startswith("nn ") else "evolved")}


def test_chooser_follows_evo_choose_rule():
    # the eligible candidate with the best worst score wins, of either kind
    assert R.choose([_cand("live", True, 0.05), _cand("avg_all", True, 0.08), _cand("nn mlp avg_all", True, 0.10)])["candidate"] == "nn mlp avg_all"
    # a passing live strategy stays unless an eligible candidate beats it (ties keep it)
    assert R.choose([_cand("live", True, 0.10), _cand("nn mlp best", True, 0.10)])["candidate"] == "live"
    # a failing candidate never beats a passing live one, however good its worst score
    assert R.choose([_cand("live", True, 0.01), _cand("nn mlp best", False, 0.50)])["candidate"] == "live"
    # nothing passes: the best worst score, flagged failing (the live one on ties)
    pick = R.choose([_cand("live", False, -0.10), _cand("best", False, -0.20), _cand("nn lin best", False, -0.05)])
    assert pick["candidate"] == "nn lin best" and not pick["passes"]
    assert R.choose([_cand("live", False, -0.05), _cand("nn lin best", False, -0.05)])["candidate"] == "live"
    # no live strategy yet
    assert R.choose([_cand("best", True, 0.02), _cand("nn lin best", False, 0.30)])["candidate"] == "best"
    assert R.choose([]) is None


def _app_strategy(full, rec, idx, d):
    """A strategy file of networks idx on d's inputs (standardised already: mu 0, sd 1), as strategy_of writes the members."""
    members = []
    for e in idx:
        m = R.member(full, e, None, d["Z"][d["role"] == 1])
        m.update(dead_band=float(rec["dead_band"][e]), gain=float(rec["gain"][e]), smoothing=float(rec["smoothing"][e]))
        members.append(m)
    F = len(d["names"])
    return json.loads(json.dumps({"asset": "SYN", "kind": "network", "feature_names": d["names"], "emax": M.CFG["Emax"],
                                  "lev": d["lev"], "mu": [0.0] * F, "sd": [1.0] * F, "good": [True] * F, "members": members}))


@pytest.mark.parametrize("form", ["mlp_all_d80", "pca16_mlp", "pca90_mlp_ft", "lin_rand32", "pca16_lin"])
def test_network_strategy_file_trades_as_trained(form):
    d = _synthetic(T=700, F=20, seed=3)
    d["Z"] = np.clip(d["Z"], -5, 5)
    P32, rec = M.train_form(d, form, seed=4, device=CPU, hp={"members": 3, "steps": 25})
    full = R.to_inputs("SYN", rec["layers"], d, d)
    P = R.member_positions(full, rec, d)
    assert np.abs(P - P32).max() < 1e-5                                    # float64 layers = the float32 network
    strat = _app_strategy(full, rec, [0, 1, 2], d)
    app = evo_strategy.positions(strat, pd.DataFrame(d["Z"], columns=d["names"]))["position"].to_numpy()
    assert np.abs(app - P.mean(axis=1)).max() < 1e-12                      # the app trades the members' average, exactly
    assert evo_strategy.is_network(strat) == bool(rec["layers"]["hidden"])


def test_family_set_is_written_on_the_inputs(tmp_path, monkeypatch):
    """A network trained on one column per input family (Zf = Z A + c, evo_build_families.m) gives the same raw scores written on
    the inputs; a family whose inputs are missing from the input dataset is refused."""
    d = _synthetic(T=600, F=9, seed=5)
    G = 3
    rng = np.random.default_rng(1)
    A = np.zeros((9, G))
    for i in range(9):
        A[i, i % G] = rng.uniform(0.2, 0.6)
    c = rng.standard_normal(G)
    fam_names = [f"fam_{k}" for k in range(G)]
    sio.savemat(tmp_path / "SYN_evo.mat", {"feature_names": np.array(fam_names, dtype=object), "fam_A": A, "fam_c": c,
                                           "fam_src_names": np.array(d["names"], dtype=object)})
    monkeypatch.setattr(M, "DATA_FAM", tmp_path)
    dd = {**d, "Z": d["Z"] @ A + c, "names": fam_names[:2]}
    dd["Z"] = dd["Z"][:, :2]                                                # a set that leaves one family out
    for form in ("mlp_all_d80", "lin_all"):
        P32, rec = M.train_form(dd, form, seed=6, device=CPU, hp={"members": 2, "steps": 20})
        full = R.to_inputs("SYN", rec["layers"], dd, d)
        assert np.abs(R.member_positions(full, rec, d) - P32).max() < 1e-5
    bad = {**d, "names": d["names"][1:], "Z": d["Z"][:, 1:]}               # x0 (in family 0) not among the inputs
    with pytest.raises(RuntimeError):
        R.to_inputs("SYN", rec["layers"], dd, bad)


def test_network_explanation_adds_up_to_its_score():
    d = _synthetic(T=800, F=10, seed=7)
    d["Z"] = np.clip(d["Z"], -5, 5)
    _, rec = M.train_form(d, "mlp_all_d80", seed=8, device=CPU, hp={"members": 2, "steps": 15})
    full = R.to_inputs("SYN", rec["layers"], d, d)
    strat = _app_strategy(full, rec, [0, 1], d)
    frame = pd.DataFrame(d["Z"], columns=d["names"], index=d["dates"])
    dv = evo_strategy.drivers(strat, frame, top=10)
    pos = evo_strategy.positions(strat, frame)
    assert dv["network"] and abs(dv["score"] - pos["score"].iloc[-1]) < 1e-5     # rounded to 5 decimals
    assert abs(dv["residual"]) < 1e-4 * (1 + abs(dv["score"]))             # integrated gradients + lean = the score
    assert abs(np.mean([m["position"] for m in dv["members"]]) - pos["position"].iloc[-1]) < 1e-3
    st = evo_explain.structure(strat)
    assert st["kind"] == "network" and st["hidden_units"] == [M.FORMS["mlp_all_d80"]["hidden"]] and st["n_members"] == 2


# --------------------------------------------------------------------------------------------------------------------------------
# retrain_pick.py with the network step
# --------------------------------------------------------------------------------------------------------------------------------

@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    work = tmp_path / "work"
    runs = work / "runs"
    runs.mkdir(parents=True)
    groups = tmp_path / "input_groups.json"
    old = {"default": [], "assets": {"AAA": {"set": "base", "groups": [], "decided": "2026-11-30"}}}
    groups.write_text(json.dumps(old), encoding="utf-8")
    for name, val in {"WORK": work, "RUNS": runs, "STATUS_FILE": work / "retrain_status.json", "LOG_FILE": work / "retrain.log",
                      "GROUPS_FILE": groups, "GROUPS_BACKUP": work / "retrain_input_groups_before.json",
                      "JOBS_STATE": tmp_path / "jobs_state.json"}.items():
        monkeypatch.setattr(rp, name, val)
    monkeypatch.setattr(rp, "backup_strategies", lambda assets: "backup_test.zip")
    return {"work": work, "runs": runs, "groups": groups}


def _run(monkeypatch, sandbox, evo_pick, combined, nn_rc=0):
    """A fake retrain of AAA: the group test leaves evo_choose.m's files (pick evo_pick), the network step its decision."""
    runs, calls = sandbox["runs"], []

    def fake_run(args):
        calls.append(args)
        if "--groups-test" in args:
            (runs / "choose_AAA.csv").write_text(
                "asset,candidate,members,passes_fair_bar,score_train,score_validation,score_test,worst\n"
                "AAA,live,1,1,0,0,0,0.05\nAAA,avg_all,12,1,0,0,0,0.08\n", encoding="utf-8")
            if evo_pick != "live":
                (runs / "choose_AAA_strategy.mat").write_bytes(b"x")
                (runs / "choose_winners.csv").write_text("asset,candidate\nAAA,avg_all\n", encoding="utf-8")
            return 0
        if "scripts.research.nn.retrain_nn" in args and "--export" not in args:
            if combined is not None:
                (runs / "choose_AAA_combined.json").write_text(json.dumps(combined), encoding="utf-8")
            return nn_rc
        return 0

    monkeypatch.setattr(rp, "run_logged", fake_run)
    monkeypatch.setattr(sys, "argv", ["retrain_pick", "AAA", "--seed", "7"])
    rc = rp.main()
    st = json.loads((sandbox["work"] / "retrain_status.json").read_text(encoding="utf-8"))
    return rc, st, calls


def _combined(pick, kind, passes, worst):
    best_net = {"candidate": "nn mlp_all_d80 avg_all", "kind": "network", "passes": True, "worst": 0.12}
    return {"pick": pick, "pick_kind": kind, "pick_passes": passes, "pick_worst": worst, "live_worst": 0.05, "live_passes": True,
            "live_kind": "evolved", "best_evolved": {"candidate": "avg_all", "kind": "evolved", "passes": True, "worst": 0.08},
            "best_network": best_net, "candidates": [best_net], "network_file": "x"}


def test_winning_network_is_exported_by_its_own_path(monkeypatch, sandbox):
    rc, st, calls = _run(monkeypatch, sandbox, "avg_all", _combined("nn mlp_all_d80 avg_all", "network", True, 0.12))
    r = st["results"]["AAA"]
    assert rc == 0 and r["outcome"] == "replaced" and r["pick_kind"] == "network" and r["best_evolved"]["worst"] == 0.08
    exports = [c for c in calls if "--export" in c or "--export-choice" in c]
    assert len(exports) == 1 and "scripts.research.nn.retrain_nn" in exports[0] and exports[0][-1] == "AAA"


def test_evolved_pick_of_the_joint_chooser_uses_the_evolution_export(monkeypatch, sandbox):
    rc, st, calls = _run(monkeypatch, sandbox, "avg_all", _combined("avg_all", "evolved", True, 0.08))
    assert st["results"]["AAA"]["outcome"] == "replaced"
    exports = [c for c in calls if "--export" in c or "--export-choice" in c]
    assert len(exports) == 1 and "--export-choice" in exports[0]


def test_joint_pick_that_is_not_evo_chooses_keeps_the_live_one(monkeypatch, sandbox):
    rc, st, calls = _run(monkeypatch, sandbox, "avg_all", _combined("best (base restart 3)", "evolved", True, 0.09))
    assert st["results"]["AAA"]["outcome"] == "kept"
    assert not [c for c in calls if "--export" in c or "--export-choice" in c]


def test_network_step_failure_falls_back_to_the_evolution(monkeypatch, sandbox):
    rc, st, calls = _run(monkeypatch, sandbox, "avg_all", None, nn_rc=1)
    assert rc == 0 and st["results"]["AAA"]["outcome"] == "replaced"
    assert [c for c in calls if "--export-choice" in c]
    assert "Network training failed" in (sandbox["work"] / "retrain.log").read_text(encoding="utf-8")


def test_stale_network_decision_is_never_read(monkeypatch, sandbox):
    """A decision file left by an earlier retrain is deleted before the network step, so a failed step cannot reuse it."""
    (sandbox["runs"] / "choose_AAA_combined.json").write_text(json.dumps(_combined("nn x best", "network", True, 0.5)))
    rc, st, calls = _run(monkeypatch, sandbox, "live", None, nn_rc=1)
    assert st["results"]["AAA"]["outcome"] == "kept"
    assert not [c for c in calls if "--export" in c or "--export-choice" in c]
