"""The user's training method: 10 fixed per-asset year permutations, the picked one written for MATLAB, older crypto history kept."""

import json

import numpy as np
import pandas as pd
import pytest

from core import prehistory, training_split, year_splits
from core.validation import holdout_years_accuracy


def _prices(tmp_path, asset, start, end):
    d = pd.date_range(start, end, freq="B")
    c = 100 + np.cumsum(np.random.default_rng(0).normal(0, 1, len(d)))
    pd.DataFrame({"Date": d.strftime("%Y-%m-%d 00:00:00+00:00"), "Open": c, "High": c + 1, "Low": c - 1, "Close": c,
                  "Volume": 1e6}).to_csv(tmp_path / f"{asset}_1d.csv", index=False)


def test_permutations_are_disjoint_sized_and_not_adjacent(tmp_path):
    _prices(tmp_path, "TEST", "1990-09-01", "2019-12-31")          # 30 years, the first one partial (4 months)
    o = year_splits.ensure("TEST", tmp_path)
    assert o["counts"] == {"train": 21, "validation": 5, "test": 4}   # ceil(0.7 n), ceil(0.15 n), the rest
    assert len(o["permutations"]) == 10
    for p in o["permutations"]:
        tr, va, te = set(p["train"]), set(p["validation"]), set(p["test"])
        assert not (tr & va or tr & te or va & te) and tr | va | te == set(range(1990, 2020))
        assert 1990 not in va | te                                      # partial years are never held out
        s = sorted(va | te)
        assert all(b - a > 1 for a, b in zip(s, s[1:]))                 # no two held-out years adjacent
    assert len({(tuple(p["validation"]), tuple(p["test"])) for p in o["permutations"]}) == 10


def test_permutations_are_never_redrawn_and_the_pick_is_permanent(tmp_path):
    _prices(tmp_path, "TEST", "2000-01-03", "2019-12-31")
    first = year_splits.ensure("TEST", tmp_path)
    again = year_splits.ensure("TEST", tmp_path)
    assert first["permutations"] == again["permutations"]
    res = [{"index": p["index"], "val_test_direction_error_pct": 50 - p["index"]} for p in first["permutations"]]
    o = year_splits.record_pick("TEST", res, "val_test_direction_error_pct", tmp_path)
    assert o["picked"] == 10 and year_splits.picked("TEST", tmp_path)["index"] == 10
    with pytest.raises(ValueError):
        year_splits.record_pick("TEST", res, "val_test_direction_error_pct", tmp_path)


def test_picked_permutation_is_written_for_matlab(tmp_path):
    _prices(tmp_path, "TEST", "2000-01-03", "2019-12-31")
    assert training_split.write_for_asset("TEST", tmp_path) is None and not (tmp_path / "yearsplit.txt").exists()
    o = year_splits.ensure("TEST", tmp_path)
    year_splits.record_pick("TEST", [{"index": p["index"], "m": p["index"]} for p in o["permutations"]], "m", tmp_path)
    p = training_split.write_for_asset("TEST", tmp_path)
    txt = p.read_text()
    pk = year_splits.picked("TEST", tmp_path)
    assert txt == (f"train={','.join(map(str, pk['train']))}\nval={','.join(map(str, pk['validation']))}\n"
                   f"test={','.join(map(str, pk['test']))}\nasset=TEST\n")          # stamped: yearsplit_check.m refuses another asset
    assert training_split.heldout_years("TEST", tmp_path) == {"validation": pk["validation"], "test": pk["test"]}


def test_prehistory_is_prepended_and_never_duplicated(tmp_path):
    newer = pd.DataFrame({"Open": 2.0, "High": 2.0, "Low": 2.0, "Close": 2.0, "Volume": 10.0},
                         index=pd.date_range("2017-08-17", periods=200, freq="D", tz="UTC"))
    raw = pd.DataFrame({"Date": pd.date_range("2015-01-01", "2018-01-01", freq="D").strftime("%Y-%m-%d"),
                        "Open": 1.0, "High": 1.0, "Low": 1.0, "Close": 1.0, "Volume": 5.0})
    prehistory.build("BTC", raw, newer, cache_dir=tmp_path)
    out = prehistory.prepend(newer, "BTC", cache_dir=tmp_path)
    assert out.index.min() == pd.Timestamp("2015-01-01", tz="UTC") and out.index.is_unique
    assert (out.loc[out.index < "2017-08-17", "Volume"] == 10.0).all()   # volume rescaled to the newer series' level
    assert prehistory.prepend(out, "BTC", cache_dir=tmp_path).equals(out)


def test_validation_scores_heldout_years():
    d = pd.date_range("2018-01-01", "2022-12-31", freq="D")
    actual = np.random.default_rng(0).choice([-1.0, 1.0], len(d)) * 0.02
    df = pd.DataFrame({"date": d, "active_dir": np.sign(actual), "raw_dir": 1, "actual_cum_return": actual, "actual_dir": np.sign(actual)})
    df.loc[df.date.dt.year == 2019, "active_dir"] = -df.loc[df.date.dt.year == 2019, "actual_dir"]
    ho = holdout_years_accuracy(df, [2019, 2021])
    assert ho["years_in_export"] == [2019, 2021] and 45 < ho["active_vote"]["accuracy_pct"] < 55
    assert holdout_years_accuracy(df, []) is None
