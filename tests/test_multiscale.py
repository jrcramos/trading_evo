"""Timescale KNNs (weekly + 2- to 6-bar): Python side (core/multiscale.py), ledger columns, and the MATLAB calendar staying in
step with Python's."""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from core import forward_ledger, horizon, multiscale

ROOT = Path(__file__).resolve().parent.parent


def test_matlab_holiday_list_matches_core_horizon():
    text = (ROOT / "matlab_engine" / "trading_days_after.m").read_text(encoding="utf-8")
    block = text.split("HOLIDAYS = {", 1)[1].split("};", 1)[0]
    assert re.findall(r"\d{4}-\d{2}-\d{2}", block) == list(horizon.HOLIDAYS)


def _weekly(available=True, h=1):
    """signal.multiscale.weekly as jsonencode writes it: a one-knot MATLAB vector arrives as a bare number."""
    if not available:
        return {"available": False, "note": "only 20 past weekly windows with a finished outcome (need 52)"}
    knots = 105.0 if h == 1 else [102.0, 104.0]
    return {"available": True, "note": "", "L": 13, "K": 20, "H": h, "n_library": 460, "anchor_date": "2026-10-05",
            "anchor_price": 100.0, "last_bar_date": "2026-10-02", "last_bar_close": 99.0,
            "knot_dates": ["2026-10-09"] if h == 1 else ["2026-10-09", "2026-10-16"], "knot_mean": knots, "knot_median": knots,
            "dates": [f"2026-10-{d:02d}" for d in range(6, 27)], "path_mean": list(np.linspace(100.2, 104.0, 21)),
            "path_median": list(np.linspace(100.1, 103.0, 21)), "ret_mean_pct": 4.0, "ret_median_pct": 3.0,
            "ret_p5_pct": -8.0, "ret_p25_pct": -1.0, "ret_p75_pct": 6.0, "ret_p95_pct": 15.0,
            "direction": "UP", "analogs_up_pct": 65.4, "vol_scale_median": 0.73,
            "top": {"date": "2023-02-24", "correlation": 0.96, "weight_pct": 7.3, "next_ret_pct": 18.4}}


def _stride(k, ret=2.0):
    return {"k": k, "available": True, "note": "", "L": 13, "K": 20, "n_library": 3200, "anchor_price": 100.0,
            "path_mean": list(np.linspace(100.1, 100 + ret, 21)), "path_median": list(np.linspace(100.0, 100 + ret / 2, 21)),
            "ret_mean_pct": ret, "ret_median_pct": ret / 2, "ret_p5_pct": -9.0, "ret_p25_pct": -2.0, "ret_p75_pct": 5.0,
            "ret_p95_pct": 14.0, "direction": "UP" if ret > 0 else "DOWN", "analogs_up_pct": 60.0, "vol_scale_median": 1.1,
            "top": [{"date": "2021-02-18", "correlation": 0.987, "weight_pct": 5.1, "next_ret_pct": 7.0}]}


def _signal():
    ms = {"weekly": _weekly(h=1), **{f"s{k}": _stride(k, ret=2.0 if k != 4 else -1.0) for k in (2, 3, 4, 5, 6)},
          "agreement": {"voices": ["daily", "weekly", "s2", "s3", "s4", "s5", "s6"], "votes": [1, 1, 1, 1, -1, 1, 1],
                        "n_voices": 7, "n_up": 6, "n_down": 1, "all_agree": False}}
    return {"multiscale": ms}


def test_reading_cleans_weekly_strides_and_agreement(tmp_path):
    r = multiscale.reading(_signal(), "BTC", tmp_path)
    assert r["information_only"] is True
    assert r["weekly"]["knot_mean"] == [105.0] and r["weekly"]["knot_dates"] == ["2026-10-09"]
    assert r["weekly"]["ret_p95_pct"] == 15.0 and r["weekly"]["top"][0]["date"] == "2023-02-24"
    assert r["s4"]["stride_bars"] == 4 and r["s4"]["ret_mean_pct"] == -1.0 and len(r["s4"]["path_mean"]) == 21
    assert "knot_dates" not in r["s2"]                        # stride KNNs read the daily bars directly, no knots
    assert r["agreement"]["n_up"] == 6 and r["agreement"]["votes"][4] == -1 and not r["agreement"]["all_agree"]
    assert "monthly" not in r and "evidence" not in r["weekly"]


def test_reading_keeps_the_reason_when_a_knn_is_unavailable(tmp_path):
    r = multiscale.reading({"multiscale": {"weekly": _weekly(available=False), "s2": _stride(2)}}, "ETH", tmp_path)
    assert r["weekly"] == {"available": False, "note": "only 20 past weekly windows with a finished outcome (need 52)"}
    assert multiscale.reading({}, "ETH", tmp_path) is None
    assert multiscale.ledger_extras({"weekly": _weekly(available=False)}) == {}
    ex = multiscale.ledger_extras(_signal()["multiscale"])
    assert ex["wk_ret_pct"] == 4.0 and ex["s4_ret_pct"] == -1.0 and ex["knn_up_share"] == round(6 / 7, 4)
    assert set(ex) <= set(forward_ledger.MULTISCALE_COLUMNS)


def test_score_rows_against_always_long():
    rng = np.random.default_rng(0)
    actual = rng.normal(0.5, 5, 2100)
    perfect = multiscale.score_rows(actual * 0.3, actual)
    assert perfect["accuracy_pct"] == 100.0 and perfect["auc"] == 1.0
    assert perfect["independent_trades"] == 100
    long_only = multiscale.score_rows(np.ones_like(actual), actual)
    assert long_only["accuracy_pct"] == long_only["always_long_pct"] and long_only["edge_pts"] == 0.0
    assert multiscale.score_rows(np.full(10, np.nan), actual[:10]) == {"rows": 0, "available": False}


def test_evidence_reads_both_walk_forward_files(tmp_path):
    n = 600
    dates = pd.bdate_range("2017-01-02", periods=n).strftime("%Y-%m-%d")
    actual = np.where(np.arange(n) % 3 == 0, -2.0, 2.0)
    pd.DataFrame({"anchor_date": dates, "wk_mean_pct": actual, "wk_median_pct": -actual, "wk_up_pct": 50.0,
                  "wk_p5_pct": actual - 1, "wk_p25_pct": actual - 0.5, "wk_p75_pct": actual + 0.5, "wk_p95_pct": actual + 1,
                  "actual_pct": actual}).to_csv(tmp_path / "XYZ_multiscale_oos.csv", index=False)
    sd = pd.DataFrame({"anchor_date": dates, "actual_pct": actual})
    for k in (2, 3, 4, 5, 6):
        sd[f"s{k}_mean_pct"] = 1.0
        sd[f"s{k}_median_pct"] = 1.0
        sd[f"s{k}_p5_pct"] = -10.0
        sd[f"s{k}_p25_pct"] = 0.0
        sd[f"s{k}_p75_pct"] = 10.0
        sd[f"s{k}_p95_pct"] = 20.0
    sd.loc[:299, "s6_mean_pct"] = np.nan
    sd.to_csv(tmp_path / "XYZ_stride_oos.csv", index=False)
    ev = multiscale.evidence("XYZ", tmp_path)
    assert ev["weekly"]["mean"]["accuracy_pct"] == 100.0 and ev["weekly"]["median"]["accuracy_pct"] == 0.0
    assert ev["weekly"]["band90_held_pct"] == 100.0
    assert ev["s2"]["mean"]["edge_pts"] == 0.0                   # always "up" = always-long
    assert ev["s6"]["scored_from"] == dates[300]
    assert ev["s3"]["band90_held_pct"] == 100.0 and ev["s3"]["band50_held_pct"] == round(float((actual > 0).mean()) * 100, 1)
    assert "monthly" not in ev


def test_forward_ledger_logs_the_new_columns_and_reads_old_files(tmp_path, monkeypatch):
    path = tmp_path / "ledger.csv"
    old_cols = [c for c in forward_ledger.COLUMNS if c not in forward_ledger.MULTISCALE_COLUMNS]
    pd.DataFrame([{c: np.nan for c in old_cols} | {"as_of": "2026-10-01", "asset_id": "SP500", "resolved": 0}]).to_csv(path, index=False)
    monkeypatch.setattr(forward_ledger, "load_closes", lambda aid: pd.Series([1.0], index=pd.to_datetime(["2026-10-05"])))
    ctx = {"p_up_context": 0.6, "favorable_threshold": 0.55, "context": "FAVORABLE", "tier": "HIGH", "trained_through": "2026-09-09"}
    extras = multiscale.ledger_extras(_signal()["multiscale"])
    assert forward_ledger.record("BTC", ctx, 1, True, path=path, extras=extras)
    df = pd.read_csv(path)
    assert list(df.columns) == forward_ledger.COLUMNS
    row = df[df["asset_id"] == "BTC"].iloc[0]
    assert row["wk_ret_pct"] == 4.0 and row["s4_ret_pct"] == -1.0 and row["knn_up_share"] == round(6 / 7, 4)
    assert np.isnan(df[df["asset_id"] == "SP500"].iloc[0]["s2_ret_pct"])


def test_fan_setting_file_and_averaged_band_columns(tmp_path):
    import json

    path = multiscale.write_fan_settings(False, tmp_path, agreement_gate=False)
    written = json.loads(path.read_text())
    assert written["timescale_fan"] is False and written["agreement_gate"] is False
    assert json.loads(multiscale.write_fan_settings(True, tmp_path).read_text())["agreement_gate"] is True
    assert json.loads(multiscale.write_fan_settings(True, tmp_path).read_text())["min_rr"] == 1.0
    assert json.loads(multiscale.write_fan_settings(True, tmp_path, min_rr=0.5).read_text())["min_rr"] == 0.5
    assert json.loads(multiscale.write_fan_settings(True, tmp_path).read_text())["tp_cap_pct"] == 0.0     # off by default (2026-10-23)
    assert json.loads(multiscale.write_fan_settings(True, tmp_path, tp_cap_pct=5).read_text())["tp_cap_pct"] == 5.0
    s = {"range_source": "timescales", "anchor_price": 100.0, "predicted_p5": [99.0, 92.0], "predicted_p25": [99.5, 97.0],
         "predicted_p50": [100.2, 101.0], "predicted_p75": [100.5, 104.0], "predicted_p95": [101.0, 110.0]}
    assert multiscale.fan_terminal_pct(s) == {"avg_p05_pct": -8.0, "avg_p25_pct": -3.0, "avg_p50_pct": 1.0, "avg_p75_pct": 4.0, "avg_p95_pct": 10.0}
    assert multiscale.fan_terminal_pct({**s, "range_source": "moe"}) == {}
    assert set(multiscale.fan_terminal_pct(s)) <= set(forward_ledger.EXTRA_KEYS)


def test_ledger_scores_the_averaged_band_next_to_the_others():
    row = {c: np.nan for c in forward_ledger.COLUMNS}
    row.update({"moe_p05_pct": -5, "moe_p25_pct": -2, "moe_p50_pct": 0, "moe_p75_pct": 2, "moe_p95_pct": 5,
                "avg_p05_pct": -8, "avg_p25_pct": -3, "avg_p50_pct": 1, "avg_p75_pct": 4, "avg_p95_pct": 10})
    df = pd.DataFrame([row] * 3)
    for i, realised in enumerate((6.0, 1.0, -9.0)):
        forward_ledger._score_ranges(df, i, realised)
    assert list(df["moe_in90"]) == [0.0, 1.0, 0.0] and list(df["avg_in90"]) == [1.0, 1.0, 0.0]
    assert df["knn_in90"].isna().all()
    sc = forward_ledger.range_scorecard(df)
    assert sc["avg"]["coverage90_pct"] == 66.7 and sc["moe"]["coverage90_pct"] == 33.3 and "knn" not in sc
    assert "avg_pinball_gain_vs_moe_pct" in sc and sc["rows"] == 3
