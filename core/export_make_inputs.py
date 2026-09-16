"""
Studio Indicator Exporter
Calculates the exact scale-invariant features and price overlays as defined in
matlab_engine/make_inputs.m, outputting to matlab_engine/data/{asset}_studio_indicators.json.
Provides pixel-perfect matching with MATLAB's native make_inputs formulation.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

MATLAB_DATA_DIR = Path(__file__).resolve().parent.parent / "matlab_engine" / "data"


def calc_ema(prices: np.ndarray, span: int) -> np.ndarray:
    """Exact implementation of EMA from make_inputs.m line 205."""
    N = len(prices)
    if N == 0:
        return np.array([])
    alpha = 2.0 / (span + 1.0)
    ema = np.zeros(N)
    ema[0] = prices[0]
    for t in range(1, N):
        ema[t] = alpha * prices[t] + (1.0 - alpha) * ema[t - 1]
    return ema


def calc_rsi_norm(prices: np.ndarray, span: int) -> np.ndarray:
    """Exact Wilder's RSI / 100 in [0, 1] from make_inputs.m line 1418."""
    N = len(prices)
    if N == 0:
        return np.array([])
    alpha = 1.0 / span
    delta = np.zeros(N)
    delta[1:] = np.diff(prices)
    up_moves = np.maximum(delta, 0.0)
    down_moves = np.abs(np.minimum(delta, 0.0))
    rs_up = np.zeros(N)
    rs_down = np.zeros(N)
    rs_up[0] = np.mean(up_moves[:min(span, N)])
    rs_down[0] = np.mean(down_moves[:min(span, N)])
    for t in range(1, N):
        rs_up[t] = alpha * up_moves[t] + (1.0 - alpha) * rs_up[t - 1]
        rs_down[t] = alpha * down_moves[t] + (1.0 - alpha) * rs_down[t - 1]
    rs = rs_up / (rs_down + 1e-10)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi / 100.0


def calc_macro_pos(prices: np.ndarray, span: int) -> np.ndarray:
    """Exact Macro Position from make_inputs.m line 260 & line 277 (bounded [0, 1])."""
    N = len(prices)
    if N == 0:
        return np.array([])
    s = pd.Series(prices)
    roll_min = s.rolling(span, min_periods=1).min().values
    roll_max = s.rolling(span, min_periods=1).max().values
    diff = roll_max - roll_min
    pos = np.where(diff > 1e-8, (prices - roll_min) / (diff + 1e-10), 0.5)
    return np.clip(pos, 0.0, 1.0)


def calc_macd_hist(prices: np.ndarray, fast: int = 21, slow: int = 89, sig: int = 7) -> np.ndarray:
    """Exact Momentum Acceleration from make_inputs.m line 318 & 333: (macd - sig) / (price + 1e-8)."""
    ema_fast = calc_ema(prices, fast)
    ema_slow = calc_ema(prices, slow)
    macd_val = ema_fast - ema_slow
    macd_sig = calc_ema(macd_val, sig)
    return (macd_val - macd_sig) / (prices + 1e-8)


def calc_bb(prices: np.ndarray, span: int = 21, num_std: float = 2.0):
    """Exact Bollinger Bands from make_inputs.m line 424."""
    s = pd.Series(prices)
    sma = s.rolling(span, min_periods=1).mean().values
    std = s.rolling(span, min_periods=1).std(ddof=0).fillna(0).values
    bb_upper = sma + num_std * std
    bb_lower = sma - num_std * std
    bb_dist = (prices - sma) / (2.0 * std + 1e-8)
    return sma, bb_upper, bb_lower, bb_dist


def calc_drawdown(prices: np.ndarray, span: int = 233) -> np.ndarray:
    """Exact Drawdown from rolling high from make_inputs.m line 340 (values in [-1, 0])."""
    s = pd.Series(prices)
    roll_max = s.rolling(span, min_periods=1).max().values
    return (prices - roll_max) / (roll_max + 1e-8)


def calc_natr(prices: np.ndarray, span: int = 21) -> np.ndarray:
    """Exact NATR from make_inputs.m line 442: rolling mean of |log returns|."""
    N = len(prices)
    if N == 0:
        return np.array([])
    log_ret = np.zeros(N)
    log_ret[1:] = np.abs(np.log(prices[1:] / (prices[:-1] + 1e-12)))
    s = pd.Series(log_ret)
    return s.rolling(span, min_periods=1).mean().values


def generate_make_inputs_dataset(df: pd.DataFrame, asset_id: str) -> Dict[str, Any]:
    """Generates the exact make_inputs dictionary matching make_inputs.m for an asset DataFrame."""
    prices = df["Close"].astype(float).values
    N = len(prices)
    if N == 0:
        return {}

    # Dates
    if "Date" in df.columns:
        dates = [str(d)[:10] for d in df["Date"]]
    elif isinstance(df.index, pd.DatetimeIndex):
        dates = [d.strftime("%Y-%m-%d") for d in df.index]
    else:
        dates = [str(d)[:10] for d in df.index]

    max_p = float(np.nanmax(prices)) if N > 0 else 1.0
    if max_p <= 0 or np.isnan(max_p):
        max_p = 1.0

    # Indicators
    rsi_14 = calc_rsi_norm(prices, 14)
    rsi_34 = calc_rsi_norm(prices, 34)
    macro_yr = calc_macro_pos(prices, 365)
    macro_mo = calc_macro_pos(prices, 30)
    macd_h = calc_macd_hist(prices, 21, 89, 7)
    sma_21, bb_up_21, bb_low_21, bb_dist_21 = calc_bb(prices, 21, 2.0)
    sma_89 = pd.Series(prices).rolling(89, min_periods=1).mean().values
    dd_233 = calc_drawdown(prices, 233)
    natr_21 = calc_natr(prices, 21)

    ema_21 = calc_ema(prices, 21)
    ema_55 = calc_ema(prices, 55)
    ema_89 = calc_ema(prices, 89)
    ema_233 = calc_ema(prices, 233)

    def _to_clean_list(arr, decimals: int = 5):
        return [None if np.isnan(v) else round(float(v), decimals) for v in arr]

    def _to_norm_list(arr, decimals: int = 5):
        return [None if np.isnan(v) else round(float(v) / max_p, decimals) for v in arr]

    dataset = {
        "asset": asset_id.upper(),
        "source": "make_inputs.m",
        "bars_count": N,
        "max_price": round(max_p, 4),
        "dates": dates,
        "close": _to_clean_list(prices, 4),
        "close_norm": _to_norm_list(prices, 5),
        "indicators": {
            # Scale-invariant features from make_inputs.m (already bounded in [0, 1] or scale-invariant)
            "rsi_norm_14": _to_clean_list(rsi_14, 5),
            "rsi_norm_34": _to_clean_list(rsi_34, 5),
            "macro_yearly": _to_clean_list(macro_yr, 5),
            "macro_monthly": _to_clean_list(macro_mo, 5),
            "macd_hist": _to_clean_list(macd_h, 6),
            "bb_dist_21": _to_clean_list(bb_dist_21, 5),
            "drawdown_233": _to_clean_list(dd_233, 5),
            "natr_21": _to_clean_list(natr_21, 6),

            # Price-scale trend & bands
            "ema21": _to_clean_list(ema_21, 4),
            "ema55": _to_clean_list(ema_55, 4),
            "ema89": _to_clean_list(ema_89, 4),
            "ema233": _to_clean_list(ema_233, 4),
            "sma21": _to_clean_list(sma_21, 4),
            "sma89": _to_clean_list(sma_89, 4),
            "bb_upper_21": _to_clean_list(bb_up_21, 4),
            "bb_middle_21": _to_clean_list(sma_21, 4),
            "bb_lower_21": _to_clean_list(bb_low_21, 4),

            # Normalized overlays (price / max_price, ema / max_price)
            "ema21_norm": _to_norm_list(ema_21, 5),
            "ema55_norm": _to_norm_list(ema_55, 5),
            "ema89_norm": _to_norm_list(ema_89, 5),
            "ema233_norm": _to_norm_list(ema_233, 5),
            "bb_upper_21_norm": _to_norm_list(bb_up_21, 5),
            "bb_lower_21_norm": _to_norm_list(bb_low_21, 5),
        }
    }
    return dataset


def export_asset_studio_indicators(asset_id: str, df: Optional[pd.DataFrame] = None) -> Path:
    """Exports exact make_inputs indicators to matlab_engine/data/{asset}_studio_indicators.json."""
    MATLAB_DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_file = MATLAB_DATA_DIR / f"{asset_id.upper()}_studio_indicators.json"

    if df is None:
        csv_file = MATLAB_DATA_DIR / f"{asset_id.upper()}_1d.csv"
        if not csv_file.exists():
            from core.data_engine import CACHE_DIR
            csv_file = CACHE_DIR / f"{asset_id.upper()}_1d.csv"
        if not csv_file.exists():
            raise FileNotFoundError(f"Cannot find CSV data file for {asset_id}")
        df = pd.read_csv(csv_file)

    data = generate_make_inputs_dataset(df, asset_id)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(data, f)
    logger.info(f"Exported exact make_inputs indicators for {asset_id} to {out_file} ({data['bars_count']} bars)")
    return out_file
