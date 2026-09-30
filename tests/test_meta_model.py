import numpy as np
import pandas as pd

from core import meta_model as mm


def _synthetic(signal=0.0, drift=0.0, days=1500, assets=("AAA", "BBB", "CCC"), seed=7):
    """Rows with the meta-model feature columns. y depends on tfm_z with strength `signal`."""
    rng = np.random.default_rng(seed)
    rows = []
    for a in assets:
        for i in range(days):
            f = {k: rng.normal() for k in mm.EXTENDED_FEATURES}
            f["regime_2"] = f["regime_3"] = 0.0
            f["tfm_dir"] = float(np.sign(f["tfm_z"]))
            logit = drift + signal * f["tfm_z"]
            y = int(rng.random() < 1 / (1 + np.exp(-logit)))
            rows.append({"date": pd.Timestamp("2019-01-01") + pd.Timedelta(days=i), "asset_id": a,
                         "raw_dir": int(np.sign(f["knn_vote"]) or 1), **f, "y": y})
    return pd.DataFrame(rows).sort_values(["date", "asset_id"]).reset_index(drop=True)


def test_meta_model_learns_a_real_signal_out_of_sample():
    df = _synthetic(signal=1.2)
    wf = mm.walk_forward(df)
    assert not wf.empty
    assert wf["fold_start"].min() > df["date"].min()          # nothing is scored before it has trained
    rep = mm.evaluate(wf, stride=1)
    assert rep["pooled"]["meta_model"]["accuracy_pct"] > 62
    assert rep["brier"] < rep["brier_constant_baseline"]


def test_meta_model_finds_nothing_in_noise_and_does_not_beat_drift():
    df = _synthetic(signal=0.0, drift=0.6)                     # up ~65% of the time, no skill anywhere
    rep = mm.evaluate(mm.walk_forward(df), stride=1)
    assert rep["beats_always_long"] is False
    # With pure drift the model should mostly go long, never claiming skill beyond the base rate.
    acc = rep["pooled"]["meta_model"]["accuracy_pct"]
    assert acc <= rep["pooled"]["always_long"]["accuracy_pct"] + 3


def test_training_rows_never_overlap_test_labels():
    df = _synthetic(signal=0.5, days=900)
    starts = pd.date_range(df["date"].min(), df["date"].max(), freq=mm.REFIT_EVERY)
    for s in starts:
        train = df[df["date"] <= s - pd.Timedelta(days=mm.EMBARGO_DAYS)]
        if len(train):
            # the last training label (date + ~21 trading days) resolves before the test block begins
            assert train["date"].max() + pd.Timedelta(days=30) < s


def test_price_features_are_causal():
    idx = pd.date_range("2015-01-01", periods=600, freq="D")
    closes = pd.Series(np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.01, 600))), index=idx)
    full = mm._price_features(closes)
    cut = mm._price_features(closes.iloc[:450])
    # Adding future prices must not change any feature value on an earlier date.
    pd.testing.assert_frame_equal(full.iloc[:450].dropna(), cut.dropna(), check_freq=False)


def test_model_roundtrip_and_decision():
    df = _synthetic(signal=1.0, days=400)
    m = mm._Logit().fit(df[mm.FEATURES].values, df["y"].values)
    m2 = mm._Logit.from_dict(m.to_dict())
    x = df[mm.FEATURES].values[:20]
    assert np.allclose(m.predict_proba(x), m2.predict_proba(x))
    assert list(mm.decide(np.array([0.6, 0.5, 0.4]), 0.03)) == [1, 0, -1]
