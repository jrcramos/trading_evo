"""core/gate_tuner.py: the replay of one gate combination and the pick of the best one."""

import numpy as np

from core import gate_tuner as gt


def _prepared(n_caps=len(gt.TP_CAP)):
    # Four calls, each its own 21-bar trade: rows 0 and 2 win, rows 1 and 3 lose.
    j = np.array([0, 30, 60, 90])
    net = np.tile(np.array([4.0, -3.0, 5.0, -2.0]), (n_caps, 1))
    return {"n": 4, "dates": np.array(["2020-01-01", "2020-03-01", "2020-05-01", "2020-07-01"]), "j": j,
            "dir": np.array([1, -1, 1, -1]), "active": np.array([True, False, True, True]),
            "regime": np.array([1, 2, 2, 3]), "agree": np.array([7, 7, 6, 5]), "rr": np.array([1.2, 0.8, 1.0, 1.5]),
            "lev": np.array([4, 4, 2, 4]), "exit": np.tile(j + 21, (n_caps, 1)), "net": net, "hold": 1.0}


def test_evaluate_applies_every_gate():
    p = _prepared()
    base = dict(gt.DEFAULT, tp_cap_pct=5.0)
    # Defaults: confidence on everywhere (row 1 inactive), R:R >= 1 (row 1 out), all 7 agree (rows 2, 3 out) -> row 0 only.
    r = gt.evaluate(p, base)
    assert r["trades"] == 1 and r["wins"] == 1
    assert np.isclose(r["log_growth"], np.log(1 + gt.MARGIN_FRACTION * 4 * 4.0 / 100))
    # Longs only, 6 of 7 agree: rows 0 and 2.
    r = gt.evaluate(p, dict(base, min_agree=6, directions="long"))
    assert r["trades"] == 2 and r["wins"] == 2
    # Confidence check off in regime 2 and R:R >= 0.5, 5 of 7: every row; shorts only -> rows 1 and 3.
    r = gt.evaluate(p, dict(base, conf_gate_by_regime=[True, False, True], min_rr=0.5, min_agree=5, directions="short"))
    assert r["trades"] == 2 and r["wins"] == 0


def test_one_position_at_a_time():
    p = _prepared()
    p["exit"] = np.tile(np.array([70, 51, 81, 111]), (len(gt.TP_CAP), 1))   # row 0's trade is still open at rows 1 and 2
    r = gt.evaluate(p, dict(gt.DEFAULT, conf_gate_by_regime=[False, False, False], min_rr=0.5, min_agree=5))
    assert r["trades"] == 2                                              # rows 0 and 3


def test_best_needs_min_trades(monkeypatch):
    p = _prepared()
    monkeypatch.setattr(gt, "MIN_TRADES", 3)
    best, res = gt._best(p)
    assert res["trades"] >= 3
    monkeypatch.setattr(gt, "MIN_TRADES", 5)
    assert gt._best(p) == (None, None)


def test_fan_settings_carry_the_switch(tmp_path):
    import json

    from core import multiscale

    assert json.loads(multiscale.write_fan_settings(True, tmp_path).read_text())["tuned_gates"] is True
    assert json.loads(multiscale.write_fan_settings(True, tmp_path, tuned_gates=False).read_text())["tuned_gates"] is False
