"""Scenario 2 training method: hold-out years written for MATLAB, removed for the latest-window method, scored by validation."""

import numpy as np
import pandas as pd

from core import training_split as ts
from core.validation import holdout_years_accuracy


def test_holdout_file_written_and_parsed(tmp_path):
    p = ts.write_split({"training_method": "holdout_years", "training_test_years": [2021, 2006, 2009],
                        "training_validation_years": [2011, 2015, 2019, 2009]}, tmp_path)
    assert p.read_text() == "test=2006,2009,2021\nval=2011,2015,2019\n"      # sorted; a year cannot be both test and validation
    assert ts.heldout_years(tmp_path) == [2006, 2009, 2011, 2015, 2019, 2021]


def test_defaults_and_latest_window_removes_the_file(tmp_path):
    ts.write_split({}, tmp_path)                                               # default method = holdout_years with the study's years
    assert ts.heldout_years(tmp_path) == sorted(ts.DEFAULT_TEST_YEARS + ts.DEFAULT_VALIDATION_YEARS)
    assert ts.write_split({"training_method": "latest_window"}, tmp_path) is None
    assert not (tmp_path / ts.FILE).exists() and ts.heldout_years(tmp_path) == []


def test_bad_years_are_dropped(tmp_path):
    ts.write_split({"training_test_years": ["x", 1990, 2006], "training_validation_years": [2011]}, tmp_path)
    assert ts.heldout_years(tmp_path) == [2006, 2011]


def test_validation_scores_only_heldout_years():
    d = pd.date_range("2018-01-01", "2022-12-31", freq="D")
    rng = np.random.default_rng(0)
    actual = rng.choice([-1.0, 1.0], len(d)) * 0.02
    df = pd.DataFrame({"date": d, "active_dir": np.sign(actual), "raw_dir": 1, "actual_cum_return": actual,
                       "actual_dir": np.sign(actual)})
    df.loc[df.date.dt.year == 2019, "active_dir"] = -df.loc[df.date.dt.year == 2019, "actual_dir"]   # perfect except a wrong 2019
    ho = holdout_years_accuracy(df, [2019, 2021])
    assert ho["years_in_export"] == [2019, 2021] and ho["bars"] == 365 * 2
    assert 45 < ho["active_vote"]["accuracy_pct"] < 55                        # 2021 right, 2019 wrong
    assert holdout_years_accuracy(df, []) is None and holdout_years_accuracy(df, [2005]) is None
