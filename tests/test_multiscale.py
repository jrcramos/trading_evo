"""Weekly / monthly KNN: Python side (core/multiscale.py), ledger columns, and the MATLAB calendar staying in step with Python's."""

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


def _raw(available=True, h=1):
    """A signal.multiscale scale as jsonencode writes it: a one-knot MATLAB vector arrives as a bare number."""
    if not available:
        return {"available": False, "note": "only 20 past monthly windows with a finished outcome (need 36)"}
    knots = 105.0 if h == 1 else [102.0, 104.0]
    return {"available": True, "note": "", "L": 12, "K": 10, "H": h, "n_library": 97, "anchor_date": "2026-10-05",
            "anchor_price": 100.0, "last_bar_date": "2026-09-30", "last_bar_close": 99.0,
            "knot_dates": ["2026-10-31"] if h == 1 else ["2026-10-09", "2026-10-16"], "knot_mean": knots, "knot_median": knots,
            "dates": [f"2026-10-{d:02d}" for d in range(6, 27)], "path_mean": list(np.linspace(100.2, 104.0, 21)),
            "path_median": list(np.linspace(100.1, 103.0, 21)), "ret_mean_pct": 4.0, "ret_median_pct": 3.0,
            "direction": "UP", "analogs_up_pct": 65.4, "vol_scale_median": 0.73,
            "top": {"date": "2023-02-28", "correlation": 0.916, "weight_pct": 24.3, "next_ret_pct": 23.0}}


def test_reading_turns_matlab_scalars_into_lists(tmp_path):
    s = {"multiscale": {"weekly": _raw(h=2), "monthly": _raw(h=1)}}
    r = multiscale.reading(s, "BTC", tmp_path)
    assert r["information_only"] is True
    assert r["monthly"]["knot_mean"] == [105.0] and r["monthly"]["knot_dates"] == ["2026-10-31"]
    assert r["weekly"]["knot_mean"] == [102.0, 104.0]
    assert len(r["monthly"]["path_mean"]) == 21 and r["monthly"]["top"][0]["date"] == "2023-02-28"
    assert "evidence" not in r["weekly"]                      # no walk-forward file in tmp_path


def test_reading_keeps_the_reason_when_a_scale_is_unavailable(tmp_path):
    r = multiscale.reading({"multiscale": {"weekly": _raw(), "monthly": _raw(available=False)}}, "ETH", tmp_path)
    assert r["monthly"] == {"available": False, "note": "only 20 past monthly windows with a finished outcome (need 36)"}
    assert multiscale.reading({}, "ETH", tmp_path) is None
    assert multiscale.ledger_extras({"monthly": _raw(available=False)}) == {}
    assert multiscale.ledger_extras({"weekly": _raw()}) == {"wk_ret_pct": 4.0, "wk_med_ret_pct": 3.0}


def test_score_rows_against_always_long():
    rng = np.random.default_rng(0)
    actual = rng.normal(0.5, 5, 2100)
    perfect = multiscale.score_rows(actual * 0.3, actual)
    assert perfect["accuracy_pct"] == 100.0 and perfect["auc"] == 1.0
    assert perfect["independent_trades"] == 100
    long_only = multiscale.score_rows(np.ones_like(actual), actual)
    assert long_only["accuracy_pct"] == long_only["always_long_pct"] and long_only["edge_pts"] == 0.0
    assert multiscale.score_rows(np.full(10, np.nan), actual[:10]) == {"rows": 0, "available": False}


def test_evidence_reads_the_walk_forward_file(tmp_path):
    n = 600
    dates = pd.bdate_range("2017-01-02", periods=n).strftime("%Y-%m-%d")
    actual = np.where(np.arange(n) % 3 == 0, -2.0, 2.0)
    df = pd.DataFrame({"anchor_date": dates, "wk_mean_pct": actual, "wk_median_pct": -actual, "wk_up_pct": 50.0,
                       "mo_mean_pct": np.nan, "mo_median_pct": np.nan, "mo_up_pct": np.nan, "actual_pct": actual})
    df.loc[300:, "mo_mean_pct"] = 1.0
    df.loc[300:, "mo_median_pct"] = 1.0
    df.to_csv(tmp_path / "XYZ_multiscale_oos.csv", index=False)
    ev = multiscale.evidence("XYZ", tmp_path)
    assert ev["weekly"]["mean"]["accuracy_pct"] == 100.0 and ev["weekly"]["median"]["accuracy_pct"] == 0.0
    assert ev["monthly"]["scored_from"] == dates[300]
    assert ev["monthly"]["mean"]["edge_pts"] == 0.0               # always "up" = always-long
    assert ev["weekly"]["mean_since_2018"]["rows"] == int((dates >= "2018-01-01").sum())


def test_forward_ledger_logs_the_new_columns_and_reads_old_files(tmp_path, monkeypatch):
    path = tmp_path / "ledger.csv"
    old_cols = [c for c in forward_ledger.COLUMNS if c not in forward_ledger.MULTISCALE_COLUMNS]
    pd.DataFrame([{c: np.nan for c in old_cols} | {"as_of": "2026-10-01", "asset_id": "SP500", "resolved": 0}]).to_csv(path, index=False)
    monkeypatch.setattr(forward_ledger, "load_closes", lambda aid: pd.Series([1.0], index=pd.to_datetime(["2026-10-05"])))
    ctx = {"p_up_context": 0.6, "favorable_threshold": 0.55, "context": "FAVORABLE", "tier": "HIGH", "trained_through": "2026-09-09"}
    assert forward_ledger.record("BTC", ctx, 1, True, path=path, extras={"wk_ret_pct": 8.3, "mo_med_ret_pct": 8.5})
    df = pd.read_csv(path)
    assert list(df.columns) == forward_ledger.COLUMNS
    row = df[df["asset_id"] == "BTC"].iloc[0]
    assert row["wk_ret_pct"] == 8.3 and row["mo_med_ret_pct"] == 8.5 and np.isnan(row["mo_ret_pct"])
    assert np.isnan(df[df["asset_id"] == "SP500"].iloc[0]["wk_ret_pct"])
