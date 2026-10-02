"""
Volatility-regime labels, matching the MATLAB engine exactly (MATLAB is the source of truth).

MATLAB (causal_regime_labels.m, used by backtest_knn.m / calibrate_asset_thresholds.m / future_forecast_knn.m) defines the
regime of a bar as the tercile of its volatility within the asset's OWN trailing history:

    vol    = movstd([0; diff(log(close))], [20 0])          # 21-bar sample std of daily log returns, incl. this bar
    rank_t = share of the last 756 vols (this bar included, ties count half) that lie below vol_t
    regime = 1 if rank < 1/3, 3 if rank >= 2/3, else 2     # fewer than 63 values so far -> 2

Cut-offs move with the asset's recent behaviour, so each regime holds about a third of the bars through time (the former
rule fixed them on the first 30% of history and labelled a calmer later era almost entirely "low volatility").
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

VOL_WINDOW = 21     # movstd(x, [20 0])
RANK_WINDOW = 756   # trailing bars the volatility is ranked against
MIN_HIST = 63       # fewer volatilities than this -> medium
REGIME_VERSION = "rolling_rank_v1"   # bump when the algorithm itself changes
REGIME_KEY = [REGIME_VERSION, VOL_WINDOW, RANK_WINDOW, MIN_HIST]   # stamped into caches so a rule change re-labels them


def matlab_volatility(prices: np.ndarray) -> np.ndarray:
    """movstd([0; diff(log(p))], [20 0]): sample std (N-1) over the trailing 21 bars, shrinking at the start."""
    p = np.asarray(prices, dtype=float)
    ret = np.zeros(len(p))
    ret[1:] = np.log(np.maximum(1e-8, p[1:] / p[:-1]))
    return pd.Series(ret).rolling(VOL_WINDOW, min_periods=1).std(ddof=1).fillna(0.0).to_numpy()


def regime_labels_from_vol(vol: np.ndarray, win: int = RANK_WINDOW, min_hist: int = MIN_HIST) -> np.ndarray:
    """Rolling causal tercile of `vol` (same rule as causal_regime_labels.m)."""
    vol = np.asarray(vol, dtype=float)
    n = len(vol)
    reg = np.full(n, 2, dtype=int)
    for t in range(min_hist - 1, n):
        w = vol[max(0, t - win + 1): t + 1]
        r = (np.count_nonzero(w < vol[t]) + 0.5 * np.count_nonzero(w == vol[t])) / len(w)
        if r < 1.0 / 3.0:
            reg[t] = 1
        elif r >= 2.0 / 3.0:
            reg[t] = 3
    return reg


def compute_regimes(prices: np.ndarray, asset_id: Optional[str] = None, data_dir: Optional[Path] = None) -> np.ndarray:
    """Per-bar regime (1=Low, 2=Medium, 3=High) of a price series. `asset_id` / `data_dir` are accepted for the callers'
    convenience; the rule needs nothing from the trained model."""
    return regime_labels_from_vol(matlab_volatility(prices))
