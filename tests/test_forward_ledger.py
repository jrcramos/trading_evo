import numpy as np
import pandas as pd

from core import forward_ledger as fl


def _closes(n=120, drift=0.001, seed=4, start="2026-01-01"):
    rng = np.random.default_rng(seed)
    r = rng.normal(drift, 0.01, n)
    return pd.Series(100 * np.exp(np.cumsum(r)), index=pd.date_range(start, periods=n, freq="D"))


def _ctx(favorable=True):
    return {"p_up_context": 0.66, "favorable_threshold": 0.62, "context": "FAVORABLE" if favorable else "NEUTRAL",
            "tier": "CONTEXT_ONLY" if favorable else "NONE", "trained_through": "2026-09-09"}


def test_bracket_outcome_takes_profit_stop_or_times_out():
    up = np.linspace(0.0, 0.08, 21)          # rises steadily: take-profit at +0.5*0.05 = 2.5% is hit first
    assert fl.bracket_outcome(up, 0.05, 0.5, 0.5) == {"R": 1.0, "tp_first": 1.0}
    down = -np.linspace(0.0, 0.08, 21)
    assert fl.bracket_outcome(down, 0.05, 0.5, 0.5) == {"R": -1.0, "tp_first": 0.0}
    flat = np.full(21, 0.001)                # never reaches either barrier: scored by the realised return
    o = fl.bracket_outcome(flat, 0.05, 1.0, 0.5)
    assert o["tp_first"] == 0.0 and 0.0 < o["R"] < 0.1
    # asymmetric: take-profit +1.0 sigma pays 2R when hit first
    assert fl.bracket_outcome(np.linspace(0, 0.2, 21), 0.05, 1.0, 0.5)["R"] == 2.0


def test_record_is_idempotent_per_asset_and_bar(tmp_path, monkeypatch):
    path = tmp_path / "ledger.csv"
    monkeypatch.setattr(fl, "load_closes", lambda aid, d=None: _closes())
    assert fl.record("AAA", _ctx(), 1, True, path=path) is True
    assert fl.record("AAA", _ctx(), 1, True, path=path) is False       # same bar again: ignored
    assert fl.record("BBB", _ctx(False), 0, False, path=path) is True
    assert fl.record("AAA", None, path=path) is False
    df = pd.read_csv(path)
    assert len(df) == 2 and set(df["asset_id"]) == {"AAA", "BBB"}


def test_rows_resolve_only_after_21_bars_and_match_the_price_path(tmp_path, monkeypatch):
    path = tmp_path / "ledger.csv"
    full = _closes(n=140)
    as_of = full.index[80]
    rows = pd.DataFrame([{"as_of": as_of.strftime("%Y-%m-%d"), "asset_id": "AAA", "p_up_context": 0.7, "threshold": 0.6,
                          "favorable": 1, "knn_dir": 1, "knn_active": 1, "tier": "HIGH", "resolved": 0}])
    fl._save(pd.concat([fl._load(path), rows], ignore_index=True)[fl.COLUMNS], path)

    monkeypatch.setattr(fl, "load_closes", lambda aid, d=None: full.iloc[:100])      # only 19 bars after as_of
    assert fl.resolve(path) == 0
    monkeypatch.setattr(fl, "load_closes", lambda aid, d=None: full)                 # now 59 bars available
    assert fl.resolve(path) == 1
    r = pd.read_csv(path).iloc[0]
    expected = full.iloc[80 + 21] / full.iloc[80] - 1
    assert r["resolved"] == 1 and abs(r["fwd21"] - expected) < 1e-9 and r["up"] == float(expected > 0)
    assert r["entry_close"] == full.iloc[80]
    assert fl.resolve(path) == 0                                                     # nothing left to resolve


def test_report_withholds_a_verdict_until_enough_independent_trades(tmp_path, monkeypatch):
    path = tmp_path / "ledger.csv"
    assert fl.report(path)["status"] == "waiting for the first 21-bar outcomes"
    n = 100
    df = pd.DataFrame({"as_of": pd.date_range("2026-01-01", periods=n).strftime("%Y-%m-%d"), "asset_id": "AAA",
                       "favorable": [1] * (n // 2) + [0] * (n // 2), "tier": "NONE", "resolved": 1,
                       "up": [1.0] * n, "b05_R": 0.5, "b05_tp_first": 1.0, "b10_05_R": 1.0, "b10_05_tp_first": 1.0})
    fl._save(df.reindex(columns=fl.COLUMNS), path)
    rep = fl.report(path)
    assert rep["resolved_rows"] == n and "withheld" in rep["status"]                 # 50 favorable rows = ~2 independent trades
    assert rep["favorable"]["up_rate_pct"] == 100.0 and "H1_supported" not in rep


def test_record_stores_the_other_voices_and_fills_them_in_later(tmp_path, monkeypatch):
    path = tmp_path / "ledger.csv"
    monkeypatch.setattr(fl, "load_closes", lambda aid, d=None: _closes())
    assert fl.record("AAA", _ctx(), 1, True, path=path) is True                       # first run today: no network yet
    assert pd.isna(pd.read_csv(path).loc[0, "p_up_nn"])
    extras = {"p_up_nn": 0.57, "nn_trained_through": "2026-09-10", "tfm_ret_pct": -1.2, "knn_conf": 0.8}
    assert fl.record("AAA", _ctx(), 1, True, path=path, extras=extras) is False        # same bar: no new row ...
    r = pd.read_csv(path).iloc[0]
    assert r["p_up_nn"] == 0.57 and r["tfm_ret_pct"] == -1.2 and r["knn_conf"] == 0.8  # ... but the missing voices are filled in
    assert fl.record("AAA", _ctx(), 1, True, path=path, extras={"p_up_nn": 0.99}) is False
    assert pd.read_csv(path).iloc[0]["p_up_nn"] == 0.57                                # never overwritten


def test_scorecard_scores_every_voice_on_the_same_rows_and_withholds_early():
    rng = np.random.default_rng(1)
    n = 400
    up = (rng.random(n) < 0.58).astype(float)
    res = pd.DataFrame({"up": up, "p_up_context": up * 0.2 + rng.random(n) * 0.8,          # informative
                        "p_up_nn": rng.random(n), "tfm_ret_pct": rng.normal(0, 3, n),        # noise
                        "p_up_kronos": rng.random(n), "wk_ret_pct": rng.normal(0, 4, n), "knn_up_share": rng.random(n),
                        **{f"s{k}_ret_pct": rng.normal(0, 4, n) for k in (2, 3, 4, 5, 6)},
                        "knn_dir": np.where(rng.random(n) < 0.5, 1, -1), "knn_conf": rng.random(n)})
    sc = fl.signal_scorecard(res)
    assert sc["market_context"]["auc"] > 0.6 and 0.4 < sc["pretrained_network"]["auc"] < 0.6
    assert all(v["verdict"].startswith("withheld") for v in sc.values())                    # 400 rows = ~19 independent windows
    # a voice that was never logged is reported as waiting, not as a number
    res["p_up_nn"] = np.nan
    assert fl.signal_scorecard(res)["pretrained_network"]["verdict"] == "waiting for resolved readings"
    assert 0.4 < sc["kronos"]["auc"] < 0.6
