"""Python regime labels must follow the MATLAB definition (rolling causal tercile of the 21-bar return std)."""
import json

import numpy as np
import pytest

from core.analog_engine import AnalogEngine
from core.regime_labels import (MIN_HIST, RANK_WINDOW, VOL_WINDOW, compute_regimes, matlab_volatility,
                                regime_labels_from_vol)

DATA = AnalogEngine().data_dir


def test_volatility_is_trailing_21_bar_sample_std():
    rng = np.random.default_rng(0)
    prices = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 120)))
    ret = np.concatenate([[0.0], np.diff(np.log(prices))])
    vol = matlab_volatility(prices)
    assert vol[60] == pytest.approx(np.std(ret[60 - VOL_WINDOW + 1: 61], ddof=1))
    assert vol[0] == 0.0


def test_regime_is_the_rank_of_todays_vol_in_its_own_trailing_window():
    rng = np.random.default_rng(1)
    vol = rng.uniform(0.01, 0.05, 1500)
    reg = regime_labels_from_vol(vol)
    for t in (62, 63, 200, 900, 1499):                      # brute-force restatement of the rule
        w = vol[max(0, t - RANK_WINDOW + 1): t + 1]
        r = ((w < vol[t]).sum() + 0.5 * (w == vol[t]).sum()) / len(w)
        want = 2 if t < MIN_HIST - 1 else (1 if r < 1 / 3 else 3 if r >= 2 / 3 else 2)
        assert reg[t] == want
    assert np.all(reg[: MIN_HIST - 1] == 2)


def test_regimes_stay_balanced_when_volatility_changes_level():
    """A calm era after a wild one used to be labelled almost entirely 'low'; each regime now keeps about a third."""
    rng = np.random.default_rng(2)
    vol = np.concatenate([rng.uniform(0.03, 0.06, 1500), rng.uniform(0.005, 0.012, 1500)])   # 5x calmer second half
    reg = regime_labels_from_vol(vol)[1500 + RANK_WINDOW:]
    shares = np.bincount(reg, minlength=4)[1:] / len(reg)
    assert np.all(np.abs(shares - 1 / 3) < 0.08), shares


def test_current_regime_matches_matlab_signal():
    """MATLAB classifies the regime of the last CLOSED bar (signal.feature_date)."""
    checked = 0
    for sig in DATA.glob("*_last_signal.json"):
        asset = sig.name.replace("_last_signal.json", "")
        payload = json.loads(sig.read_text(encoding="utf-8"))
        bar, matlab = payload.get("feature_date"), payload.get("current_regime")
        if not bar or matlab not in (1, 2, 3):     # signals written before the causal-regime rebuild carry no feature_date
            continue
        try:
            prices, dates, _ = AnalogEngine()._load_price_data(asset)
        except Exception:
            continue
        if bar not in list(dates):
            continue
        assert compute_regimes(prices, asset)[list(dates).index(bar)] == matlab, asset
        checked += 1
    if not checked:
        pytest.skip("no current MATLAB signals to compare against")
