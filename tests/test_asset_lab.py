import numpy as np
import pandas as pd

from core import asset_lab as al


def _write(tmp_path, n=2600, up=0.68, seed=11):
    """Up-drifting asset; the model calls long 55% / short 45% of the time, direction uninformed."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2018-01-01", periods=n, freq="D")
    closes = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, n)))
    pd.DataFrame({"Date": [f"{d:%Y-%m-%d} 00:00:00+00:00" for d in dates], "Open": closes, "High": closes,
                  "Low": closes, "Close": closes, "Volume": 1.0}).to_csv(tmp_path / "LAB_1d.csv", index=False)
    rows = []
    for d in dates[:-21]:
        actual = 1 if rng.random() < up else -1
        raw = 1 if rng.random() < 0.55 else -1
        rows.append({"date": f"{d:%Y-%m-%d}", "raw_dir": raw, "active_dir": raw, "confidence": rng.uniform(0.3, 1),
                     "regime": int(rng.integers(1, 4)), "actual_cum_return": 0.02 * actual})
    pd.DataFrame(rows).to_csv(tmp_path / "LAB_oos_predictions.csv", index=False)


def test_losing_short_side_is_switched_off_and_longs_kept(tmp_path):
    _write(tmp_path)
    r = al.evaluate_asset("LAB", data_dir=tmp_path)
    assert r["available"]
    short_full = r["table"]["short_only"]["full"]
    assert short_full["accuracy_pct"] < r["breakeven_pct"]      # shorts against a 68% up-drift lose
    assert r["enabled_short"] is False
    assert r["enabled_long"] is True
    assert r["require_timesfm_agreement"] is False               # no TimesFM file -> never required


def test_breakeven_follows_min_risk_reward():
    assert al.breakeven_pct(1.0) == 50.0
    assert al.breakeven_pct(1.2) == 45.5
    assert al.breakeven_pct(2.0) == 33.3


def test_policy_veto_messages():
    pol = {"asset_id": "X", "enabled_long": True, "enabled_short": False, "require_timesfm_agreement": True,
           "breakeven_pct": 45.5, "table": {"short_only": {"full": {"accuracy_pct": 40.0, "n": 12}}}}
    assert "shorts disabled" in al.policy_veto(pol, "SHORT", "DOWN")
    assert "TimesFM agrees" in al.policy_veto(pol, "LONG", "DOWN")
    assert al.policy_veto(pol, "LONG", "UP") is None
    assert al.policy_veto(pol, "ABSTAIN", None) is None
    assert al.policy_veto(None, "SHORT", None) is None


def test_playbook_section_is_replaced_not_duplicated(tmp_path):
    pb = tmp_path / "pb.md"
    pb.write_text("# Title\n\nintro\n\n## 📑 Executive Summary\n\nbody\n", encoding="utf-8")
    res = [{"asset_id": "AAA", "available": False, "reason": "none yet"}]
    al.update_playbook(res, pb)
    al.update_playbook(res, pb)
    text = pb.read_text(encoding="utf-8")
    assert text.count(al.START_MARK) == 1 and text.count(al.END_MARK) == 1
    assert text.index(al.START_MARK) < text.index("## 📑 Executive Summary")
    assert "body" in text and "intro" in text
