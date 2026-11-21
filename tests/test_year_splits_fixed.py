"""The user's rule (2026-10-19): one fixed seed per asset, the same 10 train / validation / test year permutations every time, the picked
one never changes, and every training, test and rebuild uses it. These tests fail if anything changes a seed, a permutation or a pick."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest

from core import training_split, year_splits

# The picks made on 2026-10-13 / 14 (Full Reset on the user's method). They must never change.
PICKED = {"BRK_B": 5, "BTC": 9, "ETH": 7, "GOLD": 8, "GOOGL": 5, "JPY_USD": 4, "NVDA": 5, "SP500": 2, "WTOIL": 10,
          "US10Y": 3, "EUR_USD": 4, "COPPER": 7, "NIKKEI": 4,   # the four added 2026-10-19 / 20
          "NASDAQ": 9,                                           # added 2026-10-26
          "KR200": 1, "META": 7, "XMR": 3, "SAMSUNG": 2, "INTEL": 5, "AMD": 6, "AAPL": 3}   # added 2026-11-21


@pytest.mark.parametrize("asset", sorted(PICKED))
def test_saved_permutations_are_exactly_what_the_fixed_seed_produces(asset):
    obj = year_splits.ensure(asset)                       # raises SplitMismatch if the file differs from the seed's permutations
    assert obj["seed"] == year_splits.seed_for(asset)
    c = obj["counts"]
    again = year_splits._derive(year_splits.seed_for(asset), obj["years"], obj["complete_years"], c["validation"], c["test"])
    assert [(p["train"], p["validation"], p["test"]) for p in again] == \
           [(p["train"], p["validation"], p["test"]) for p in obj["permutations"]]
    assert obj["picked"] == PICKED[asset]
    assert year_splits.picked(asset)["index"] == PICKED[asset]


def test_seed_formula_never_changes():
    assert year_splits.seed_for("BTC") == 21251931 and year_splits.seed_for("SP500") == 20320661 and year_splits.seed_for("gold") == 21080250


def test_ensure_never_rewrites_an_existing_file(tmp_path):
    src = year_splits.path_for("GOLD")
    shutil.copy(src, tmp_path / src.name)
    before = (tmp_path / src.name).read_bytes()
    for _ in range(3):
        year_splits.ensure("GOLD", tmp_path)
    assert (tmp_path / src.name).read_bytes() == before


def test_a_changed_permutation_file_is_refused(tmp_path):
    obj = json.loads(year_splits.path_for("GOLD").read_text(encoding="utf-8"))
    p = obj["permutations"][obj["picked"] - 1]
    moved = p["validation"][0]
    p["validation"][0] = p["train"][0]; p["train"][0] = moved           # swap one held-out year with a train year
    (tmp_path / "GOLD_year_splits.json").write_text(json.dumps(obj), encoding="utf-8")
    with pytest.raises(year_splits.SplitMismatch):
        year_splits.ensure("GOLD", tmp_path)
    with pytest.raises(year_splits.SplitMismatch):
        year_splits.picked("GOLD", tmp_path)
    obj["seed"] = 1                                                     # a different seed is refused too
    (tmp_path / "GOLD_year_splits.json").write_text(json.dumps(obj), encoding="utf-8")
    with pytest.raises(year_splits.SplitMismatch):
        year_splits.ensure("GOLD", tmp_path)


def test_generation_is_deterministic(tmp_path):
    d = pd.date_range("2000-01-03", "2019-12-31", freq="B")
    c = 100 + np.cumsum(np.random.default_rng(0).normal(0, 1, len(d)))
    pd.DataFrame({"Date": d.strftime("%Y-%m-%d"), "Open": c, "High": c + 1, "Low": c - 1, "Close": c, "Volume": 1e6}).to_csv(tmp_path / "ZZZ_1d.csv", index=False)
    a, b = year_splits.generate("ZZZ", tmp_path), year_splits.generate("ZZZ", tmp_path)
    assert a["permutations"] == b["permutations"] and a["seed"] == b["seed"] == year_splits.seed_for("ZZZ")


def test_years_after_the_file_are_train_years_and_heldout_years_never_move():
    obj = year_splits.ensure("BTC")
    p = year_splits.picked("BTC")
    q = year_splits.with_new_years(p, obj, obj["years"] + [2027, 2028])
    assert q["validation"] == p["validation"] and q["test"] == p["test"]
    assert {2027, 2028} <= set(q["train"]) and set(p["train"]) <= set(q["train"])
    r = year_splits.roles("BTC", years_now=obj["years"] + [2027])
    assert r[2027] == "train" and all(r[y] == "validation" for y in p["validation"]) and all(r[y] == "test" for y in p["test"])


def test_the_file_written_for_matlab_is_the_picked_permutation(tmp_path):
    for f in ("GOLD_year_splits.json", "GOLD_1d.csv"):
        shutil.copy(year_splits.DATA_DIR / f, tmp_path / f)
    training_split.write_for_asset("GOLD", tmp_path)
    txt = (tmp_path / "yearsplit.txt").read_text(encoding="utf-8")
    p = year_splits.picked("GOLD")
    assert f"val={','.join(map(str, p['validation']))}" in txt and f"test={','.join(map(str, p['test']))}" in txt
