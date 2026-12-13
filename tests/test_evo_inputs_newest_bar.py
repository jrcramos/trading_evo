"""The newest bar's inputs are the ones the backtest has for that bar (2026-12-13 recheck before trading real money).

A reading is made on the newest bar of the price file, often with no bar after it (US stocks before their session); the strategies
were trained on bars that all had later bars. Replaying the last 45 bars of the 21 assets found every input equal except the four
Fibonacci hold-state inputs: a trade still open at the end, or entered on the newest bar, read as "no trade held" there.
"""

import numpy as np
import pandas as pd

from core import evo_inputs


def _walk(n: int = 1800, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2019-01-01", periods=n).strftime("%Y-%m-%d").to_numpy()
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.01, n)))
    l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.01, n)))
    return {"o": o, "h": h, "l": l, "c": c, "dates": dates}


def test_the_newest_bar_reads_as_the_backtest_reads_it():
    px = _walk()
    full = evo_inputs.fib_features("TEST", px, evo_inputs.FIB_CTX)
    hold = [c for c in full.columns if "_hold_" in c]
    held, entered = 0, 0
    for cut in range(1, 100):
        part = {k: v[:-cut] for k, v in px.items()}
        f = evo_inputs.fib_features("TEST", part, evo_inputs.FIB_CTX)
        d = f.index[-1]
        a, b = f.loc[d].to_numpy(float), full.loc[d].to_numpy(float)
        same = (np.isnan(a) & np.isnan(b)) | np.isclose(a, b, rtol=0, atol=1e-12)
        assert same.all(), f"newest bar {d} (last {cut} bars removed): {list(f.columns[~same])} differ from the full history"
        held += int((full.loc[d, hold] != 0).any())
        entered += int((full.loc[d, [c for c in full.columns if c.endswith("_signal")]] != 0).any())
    assert held >= 20 and entered >= 2, (held, entered)        # the replay covered bars with a trade held and bars with a signal


def test_earlier_bars_are_unchanged_by_the_newest_bar_rule():
    """The training data never has the newest row (it has no next-day return): every other row must be as before."""
    px = _walk(seed=11)
    f = evo_inputs.fib_features("TEST", px, evo_inputs.FIB_CTX)
    longer = evo_inputs.fib_features("TEST", {k: np.r_[v, v[-1:]] if k != "dates" else np.r_[v, ["2030-01-01"]] for k, v in px.items()},
                                     evo_inputs.FIB_CTX)
    shared = f.index[:-1]
    pd.testing.assert_frame_equal(f.loc[shared], longer.loc[shared])
