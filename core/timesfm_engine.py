"""
OmniKNN Trading Hub — Direct Google TimesFM 3.0 Foundation Model Engine
Executes Google TimesFM 3.0 directly in-process using PyTorch and CUDA.
Provides:
  - 21-day direct foundation price forecasting with full quantile uncertainty
  - 21-day forward realized volatility forecasting conditioned on volume covariates
  - Hybrid OmniKNN + TimesFM signal blending and agreement-based risk filtering
  - 100% fail-safe execution: automatically falls back gracefully if GPU/model is unavailable.
"""

from __future__ import annotations

import logging
import math
import threading
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

logger = logging.getLogger("OmniKNN-TimesFM")


class TimesFMEngine:
    """
    Thread-safe Singleton wrapper for Google TimesFM 3.0.
    Loads PyTorch weights on-demand (lazy loading) to prevent any server startup delay.
    """

    _instance: Optional["TimesFMEngine"] = None
    _lock = threading.Lock()

    def __init__(self):
        self._forecaster = None
        self._load_lock = threading.Lock()
        self._is_available: Optional[bool] = None
        self._device: str = "cuda"

    @classmethod
    def get_instance(cls) -> "TimesFMEngine":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def is_available(self) -> bool:
        """Checks if TimesFM and PyTorch can be loaded in this environment."""
        if self._is_available is not None:
            return self._is_available
        try:
            import torch
            from timesfm3 import TimesFM3Forecaster  # noqa: F401
            self._is_available = True
        except Exception as e:
            logger.warning(f"TimesFM 3.0 is not available in current environment: {e}")
            self._is_available = False
        return self._is_available

    def _get_forecaster(self):
        """Loads TimesFM3Forecaster lazily using local cached weights."""
        if self._forecaster is not None:
            return self._forecaster

        with self._load_lock:
            if self._forecaster is not None:
                return self._forecaster

            if not self.is_available():
                return None

            try:
                import torch
                from timesfm3 import TimesFM3Forecaster

                device = "cuda" if torch.cuda.is_available() else "cpu"
                self._device = device
                logger.info(f"Initializing TimesFM 3.0 on {device.upper()} from local weights cache...")

                forecaster = TimesFM3Forecaster.from_pretrained(
                    "google/timesfm-3.0-pytorch",
                    local_files_only=True
                )
                self._forecaster = forecaster
                logger.info("TimesFM 3.0 successfully initialized and ready for inference.")
                return self._forecaster
            except Exception as e:
                logger.error(f"Failed to load TimesFM 3.0 forecaster: {e}", exc_info=True)
                self._is_available = False
                return None

    # ------------------------------------------------------------------
    # 1. Price Forecasting
    # ------------------------------------------------------------------
    def forecast_prices(
        self,
        prices: Union[np.ndarray, List[float], pd.Series],
        horizon: int = 21,
        lookback: int = 512,
    ) -> Optional[Dict[str, Any]]:
        """
        Direct in-process 21-day price forecasting with quantile bounds.
        lookback=512: in the walk-forward backtest (core/timesfm_backtest.py) 128 bars of context gave
        44-53% directional accuracy (coin flip), 512 bars gave 48-64% on the same dates.
        """
        forecaster = self._get_forecaster()
        if forecaster is None:
            return None

        try:
            if isinstance(prices, pd.Series):
                arr = prices.values.astype(float)
            elif isinstance(prices, list):
                arr = np.array(prices, dtype=float)
            else:
                arr = np.asarray(prices, dtype=float)

            if len(arr) < 30:
                logger.warning(f"Insufficient history for TimesFM forecast (need >= 30 bars, got {len(arr)})")
                return None

            ctx_len = min(len(arr), lookback)
            context = arr[-ctx_len:]
            current_price = float(context[-1])

            if current_price <= 0 or np.isnan(current_price):
                return None

            result = forecaster.predict(
                context=context,
                horizon=horizon,
                return_quantiles=True
            )

            raw_fc = result.forecast
            if hasattr(raw_fc, "detach"):
                raw_fc = raw_fc.detach().cpu().numpy()
            raw_fc = np.asarray(raw_fc, dtype=float).flatten()

            if len(raw_fc) < horizon:
                return None

            fc_prices = raw_fc[:horizon]
            predicted_exit_price = float(fc_prices[-1])
            predicted_return_pct = round(((predicted_exit_price - current_price) / current_price) * 100.0, 2)
            predicted_direction = "UP" if predicted_return_pct >= 0 else "DOWN"

            quantiles_dict: Dict[str, List[float]] = {}
            p10_exit_ret = predicted_return_pct
            p90_exit_ret = predicted_return_pct

            if getattr(result, "quantiles", None) is not None:
                q_arr = result.quantiles
                if hasattr(q_arr, "detach"):
                    q_arr = q_arr.detach().cpu().numpy()
                q_arr = np.asarray(q_arr, dtype=float)
                if q_arr.ndim == 2 and q_arr.shape[1] >= 9:
                    quantiles_dict = {
                        "p10": [round(float(x), 2) for x in q_arr[:horizon, 0]],
                        "p25": [round(float(x), 2) for x in q_arr[:horizon, 1]],
                        "p50": [round(float(x), 2) for x in q_arr[:horizon, 4]],
                        "p75": [round(float(x), 2) for x in q_arr[:horizon, 7]],
                        "p90": [round(float(x), 2) for x in q_arr[:horizon, 8]],
                    }
                    p10_exit_price = float(q_arr[horizon - 1, 0])
                    p90_exit_price = float(q_arr[horizon - 1, 8])
                    p10_exit_ret = round(((p10_exit_price - current_price) / current_price) * 100.0, 2)
                    p90_exit_ret = round(((p90_exit_price - current_price) / current_price) * 100.0, 2)

            return {
                "status": "SUCCESS",
                "horizon": horizon,
                "context_bars": ctx_len,
                "entry_price": round(current_price, 4),
                "predicted_exit_price": round(predicted_exit_price, 4),
                "predicted_return_pct": predicted_return_pct,
                "predicted_direction": predicted_direction,
                "lower_bound_return_pct": min(p10_exit_ret, p90_exit_ret),
                "upper_bound_return_pct": max(p10_exit_ret, p90_exit_ret),
                "trajectory": [round(float(p), 4) for p in fc_prices],
                "quantiles": quantiles_dict,
                "device": self._device,
            }
        except Exception as e:
            logger.error(f"Error executing TimesFM price forecast: {e}", exc_info=True)
            return None

    # ------------------------------------------------------------------
    # 2. Forward Volatility Forecasting
    # ------------------------------------------------------------------
    def forecast_volatility(
        self,
        df: pd.DataFrame,
        horizon: int = 21,
        lookback: int = 90,
    ) -> Optional[Dict[str, Any]]:
        """
        Direct in-process 21-day forward realized volatility forecast.
        Computes 14-day rolling annualized volatility and conditions on volume z-scores.
        """
        forecaster = self._get_forecaster()
        if forecaster is None:
            return None

        try:
            if "Close" not in df.columns or len(df) < 45:
                return None

            close = df["Close"].values.astype(float)
            returns = np.diff(close) / close[:-1]

            # 14-day rolling realized annualized volatility
            window = 14
            vol_series = []
            for i in range(window, len(returns) + 1):
                chunk = returns[i - window : i]
                vol_ann = np.std(chunk) * math.sqrt(365) * 100.0
                vol_series.append(vol_ann)

            vol_series = np.array(vol_series, dtype=float)
            if len(vol_series) < 30:
                return None

            ctx_len = min(len(vol_series), lookback)
            vol_context = vol_series[-ctx_len:]
            current_vol = float(vol_context[-1])

            covariate = None
            if "Volume" in df.columns:
                vol_arr = df["Volume"].values.astype(float)
                vol_aligned = vol_arr[window:]
                if len(vol_aligned) >= ctx_len + horizon:
                    v_slice = vol_aligned[-(ctx_len + horizon):]
                    v_mean = np.mean(v_slice)
                    v_std = np.std(v_slice)
                    if v_std > 1e-6:
                        covariate = ((v_slice - v_mean) / v_std).reshape(1, -1)
                elif len(vol_aligned) >= ctx_len:
                    v_slice = vol_aligned[-ctx_len:]
                    v_mean = np.mean(v_slice)
                    v_std = np.std(v_slice)
                    if v_std > 1e-6:
                        past_z = (v_slice - v_mean) / v_std
                        future_z = np.zeros(horizon)
                        covariate = np.concatenate([past_z, future_z]).reshape(1, -1)

            res = forecaster.predict(
                context=vol_context,
                horizon=horizon,
                past_future_covariates=covariate,
                return_quantiles=True
            )

            raw_fc = res.forecast
            if hasattr(raw_fc, "detach"):
                raw_fc = raw_fc.detach().cpu().numpy()
            raw_fc = np.asarray(raw_fc, dtype=float).flatten()

            fc_vol = np.clip(raw_fc[:horizon], 5.0, 300.0)
            avg_pred_vol = round(float(np.mean(fc_vol)), 2)
            terminal_vol = round(float(fc_vol[-1]), 2)

            if avg_pred_vol < 40.0:
                regime = "LOW"
            elif avg_pred_vol < 70.0:
                regime = "MEDIUM"
            else:
                regime = "HIGH"

            vol_delta_pct = round(((avg_pred_vol - current_vol) / max(current_vol, 1.0)) * 100.0, 1)
            vol_trend = "EXPANDING" if vol_delta_pct > 10.0 else ("COMPRESSING" if vol_delta_pct < -10.0 else "STABLE")

            return {
                "status": "SUCCESS",
                "current_volatility": round(current_vol, 2),
                "predicted_avg_volatility": avg_pred_vol,
                "predicted_terminal_volatility": terminal_vol,
                "vol_delta_pct": vol_delta_pct,
                "vol_trend": vol_trend,
                "regime": regime,
                "regime_name": f"{regime} VOLATILITY",
                "volatility_trajectory": [round(float(v), 2) for v in fc_vol],
            }
        except Exception as e:
            logger.error(f"Error executing TimesFM volatility forecast: {e}", exc_info=True)
            return None

    # ------------------------------------------------------------------
    # 3. Hybrid Blending & Risk Agreement Filter
    # ------------------------------------------------------------------
    def blend_signals(
        self,
        omni_return_pct: float,
        omni_direction: str,
        omni_confidence: float = 65.0,
        tfm_forecast: Optional[Dict[str, Any]] = None,
        blend_weight: float = 0.30,
    ) -> Dict[str, Any]:
        """
        Blends OmniKNN consensus with TimesFM 3.0 prediction.
        Computes directional agreement and adjusts position confidence.
        """
        if tfm_forecast is None or tfm_forecast.get("status") != "SUCCESS":
            return {
                "blended_return_pct": round(omni_return_pct, 2),
                "blended_direction": omni_direction,
                "agreement": "TIMESFM_UNAVAILABLE",
                "confidence_multiplier": 1.0,
                "effective_confidence": round(omni_confidence, 1),
                "warning": None,
            }

        tfm_return_pct = float(tfm_forecast.get("predicted_return_pct", 0.0))
        tfm_dir = str(tfm_forecast.get("predicted_direction", "UP")).upper()
        omni_dir = str(omni_direction).upper()

        w_tfm = max(0.0, min(1.0, float(blend_weight)))
        w_omni = 1.0 - w_tfm

        blended_return = (w_omni * omni_return_pct) + (w_tfm * tfm_return_pct)
        blended_dir = "UP" if blended_return >= 0 else "DOWN"

        filter_short = False
        is_agree = (omni_dir == tfm_dir)

        if omni_dir == "DOWN" and tfm_dir == "UP":
            # The exact contrarian short trap that caused negative returns in pure KNN
            agreement = "CONTRARIAN_SHORT_CONFLICT"
            conf_mult = 0.50
            filter_short = True
            warning = f"Contrarian Short Trap Filtered: OmniKNN signals DOWN ({omni_return_pct:+.1f}%) but TimesFM detects macro bullish continuation ({tfm_return_pct:+.1f}%). Recommending ABSTAIN."
        elif omni_dir == "UP" and tfm_dir == "DOWN":
            agreement = "CONTRARIAN_LONG_CONFLICT"
            conf_mult = 0.70
            warning = f"Contrarian Long Notice: OmniKNN signals UP ({omni_return_pct:+.1f}%) but TimesFM detects short-term pullbacks ({tfm_return_pct:+.1f}%). Sizing reduced."
        elif is_agree:
            agreement = "AGREE_BULLISH" if omni_dir == "UP" else "AGREE_BEARISH"
            conf_mult = 1.15
            warning = None
        else:
            agreement = "DISAGREE"
            conf_mult = 0.75
            warning = f"Directional divergence: OmniKNN={omni_dir}, TimesFM={tfm_dir}."

        effective_conf = min(100.0, round(omni_confidence * conf_mult, 1))

        return {
            "blended_return_pct": round(blended_return, 2),
            "blended_direction": blended_dir,
            "agreement": agreement,
            "filter_contrarian_short": filter_short,
            "confidence_multiplier": round(conf_mult, 2),
            "effective_confidence": effective_conf,
            "omni_weight": round(w_omni, 2),
            "timesfm_weight": round(w_tfm, 2),
            "warning": warning,
        }


timesfm_engine = TimesFMEngine.get_instance()
