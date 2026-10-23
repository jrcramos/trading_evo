"""core/gate_tuner.py: the replay of one gate setting; every asset trades both directions (2026-10-23)."""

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


def test_tune_asset_trades_both_directions_even_when_one_side_wins(monkeypatch):
    p = _prepared()
    p.update(first="2020-01-01", last="2020-07-01", leverage=4)
    monkeypatch.setattr(gt, "prepare", lambda *a, **k: p)
    monkeypatch.setattr(gt, "base_params", lambda: dict(BASE, conf_gate_by_regime=[False, False, False], min_rr=0.5, min_agree=5))
    from core import year_splits
    monkeypatch.setattr(year_splits, "picked", lambda *a, **k: {"index": 3, "validation": [2020], "test": []})
    out = gt.tune_asset("TEST", write=False)
    assert out["params"]["directions"] == "both"                        # LONG alone wins here (rows 0 and 2), yet both are traded
    assert out["directions_replay"]["long"]["win_rate_pct"] == 100.0 and out["directions_replay"]["short"]["trades"] == 2
    assert out["backtest"]["trades"] == 4


def test_base_params_follow_the_settings():
    b = gt.base_params({"fan_min_risk_reward": 0.75, "take_profit_cap_pct": 3, "timescale_agreement_gate": False})
    assert b["min_rr"] == 0.75 and b["tp_cap_pct"] == 3.0 and b["min_agree"] == 1 and b["directions"] == "both"


def test_fan_settings_carry_the_switch(tmp_path):
    import json

    from core import multiscale

    assert json.loads(multiscale.write_fan_settings(True, tmp_path).read_text())["tuned_gates"] is True
    assert json.loads(multiscale.write_fan_settings(True, tmp_path, tuned_gates=False).read_text())["tuned_gates"] is False
