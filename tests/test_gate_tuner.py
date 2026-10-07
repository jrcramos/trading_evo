"""core/gate_tuner.py: the replay of one gate setting and the per-asset direction pick."""

import numpy as np

from core import gate_tuner as gt

BASE = {"conf_gate_by_regime": [True, True, True], "min_rr": 1.0, "tp_cap_pct": 5.0, "min_agree": 7, "directions": "both"}


def _prepared():
    # Four calls, each its own 21-bar trade: rows 0 and 2 (LONG) win, rows 1 and 3 (SHORT) lose.
    j = np.array([0, 30, 60, 90])
    return {"n": 4, "dates": np.array(["2020-01-01", "2020-03-01", "2020-05-01", "2020-07-01"]), "j": j,
            "dir": np.array([1, -1, 1, -1]), "active": np.array([True, False, True, True]),
            "regime": np.array([1, 2, 2, 3]), "agree": np.array([7, 7, 6, 5]), "rr": np.array([1.2, 0.8, 1.0, 1.5]),
            "lev": np.array([4, 4, 2, 4]), "caps": [5.0], "exit": (j + 21)[None, :], "net": np.array([[4.0, -3.0, 5.0, -2.0]]),
            "hold": 1.0}


def test_evaluate_applies_every_gate():
    p = _prepared()
    # Global gates: confidence on (row 1 inactive), R:R >= 1 (row 1 out), all 7 agree (rows 2, 3 out) -> row 0 only.
    r = gt.evaluate(p, BASE)
    assert r["trades"] == 1 and r["wins"] == 1
    assert np.isclose(r["log_growth"], np.log(1 + gt.MARGIN_FRACTION * 4 * 4.0 / 100))
    r = gt.evaluate(p, dict(BASE, min_agree=6, directions="long"))
    assert r["trades"] == 2 and r["wins"] == 2
    r = gt.evaluate(p, dict(BASE, conf_gate_by_regime=[True, False, True], min_rr=0.5, min_agree=5, directions="short"))
    assert r["trades"] == 2 and r["wins"] == 0


def test_one_position_at_a_time():
    p = _prepared()
    p["exit"] = np.array([[70, 51, 81, 111]])                          # row 0's trade is still open at rows 1 and 2
    r = gt.evaluate(p, dict(BASE, conf_gate_by_regime=[False, False, False], min_rr=0.5, min_agree=5))
    assert r["trades"] == 2                                              # rows 0 and 3


def test_best_direction_picks_the_winning_side_and_falls_back_to_both(monkeypatch):
    p = _prepared()
    loose = dict(BASE, conf_gate_by_regime=[False, False, False], min_rr=0.5, min_agree=5)
    monkeypatch.setattr(gt, "MIN_TRADES", 2)
    best, res = gt.best_direction(p, loose)
    assert best == "long" and res["wins"] == 2
    monkeypatch.setattr(gt, "MIN_TRADES", 10)                           # nothing qualifies -> trade both directions
    assert gt.best_direction(p, loose)[0] == "both"


def test_base_params_follow_the_settings():
    b = gt.base_params({"fan_min_risk_reward": 0.75, "take_profit_cap_pct": 3, "timescale_agreement_gate": False})
    assert b["min_rr"] == 0.75 and b["tp_cap_pct"] == 3.0 and b["min_agree"] == 1 and b["directions"] == "both"


def test_fan_settings_carry_the_switch(tmp_path):
    import json

    from core import multiscale

    assert json.loads(multiscale.write_fan_settings(True, tmp_path).read_text())["tuned_gates"] is True
    assert json.loads(multiscale.write_fan_settings(True, tmp_path, tuned_gates=False).read_text())["tuned_gates"] is False
