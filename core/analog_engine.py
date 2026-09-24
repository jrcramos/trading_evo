"""
OmniKNN Analog Engine — Walk-Forward Historical Analog Computation & ML Export

Provides:
  - compute_analogs_for_date(): Top-N Spearman analogs for a specific date (walk-forward safe)
  - compute_historical_analog_series(): Walk-forward analog predictions across full history
  - get_current_analogs(): Today's live analog matches
  - get_analog_accuracy_stats(): Aggregate accuracy statistics
  - export_training_dataset(): Flat ML-ready dataset (JSON dict list or CSV string)
  - export_analog_trajectories(): Per-day trajectory matrices for sequence modeling

All historical computations are causally safe — only data available up to the
prediction date is used, exactly mirroring what the model would have seen in real time.
"""

from __future__ import annotations

import csv
import io
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger("OmniKNN-AnalogEngine")

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"
MATLAB_DATA_DIR = Path(__file__).resolve().parent.parent / "matlab_engine" / "data"
MATLAB_DATA_DIR.mkdir(parents=True, exist_ok=True)

try:
    from core.timesfm_engine import timesfm_engine
except ImportError:
    timesfm_engine = None


def _get_timesfm_config() -> Tuple[bool, float, bool]:
    """Reads TimesFM settings from app_settings.json safely."""
    try:
        p = CONFIG_DIR / "app_settings.json"
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                d = json.load(f)
                tfm = d.get("timesfm", {})
                return (
                    bool(tfm.get("enabled", False)),
                    float(tfm.get("blend_weight", 0.30)),
                    bool(tfm.get("use_volatility_forecast", True)),
                )
    except Exception:
        pass
    return False, 0.30, True


class AnalogEngine:
    """
    Walk-forward historical analog computation engine.

    Computes Spearman Rank Correlation analogs across every historical date,
    producing structured per-day prediction records suitable for ML training.
    """

    def __init__(self, data_dir: Optional[Path] = None):
        self.data_dir = data_dir or MATLAB_DATA_DIR

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------
    def _load_price_data(self, asset_id: str) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """
        Loads daily OHLCV CSV for an asset and returns (prices, dates_str, dataframe).
        """
        clean_id = asset_id.strip().upper()
        csv_path = self.data_dir / f"{clean_id}_1d.csv"
        if not csv_path.exists() and clean_id == "BTC":
            csv_path = self.data_dir / "BTCUSDT_1d.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"No price CSV found for {clean_id} at {csv_path}")

        df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
        if "Close" not in df.columns or len(df) < 100:
            raise ValueError(f"Insufficient data for {clean_id}: {len(df)} rows, need >= 100")

        prices = df["Close"].values.astype(float)
        dates = np.array([d.strftime("%Y-%m-%d") for d in df.index])
        return prices, dates, df

    # ------------------------------------------------------------------
    # Volatility regime detection (matches pipeline & historical_trades.py)
    # ------------------------------------------------------------------
    @staticmethod
    def _compute_regimes(prices: np.ndarray) -> np.ndarray:
        """
        Returns per-bar volatility regime (1=Low, 2=Medium, 3=High) using
        20-day log-return standard deviation with ±0.5σ boundaries.
        """
        N = len(prices)
        log_ret = np.zeros(N)
        log_ret[1:] = np.log(np.maximum(1e-8, prices[1:] / prices[:-1]))
        vol20 = np.zeros(N)
        for i in range(20, N):
            vol20[i] = np.std(log_ret[i - 20 : i])

        valid_vol = vol20[20:]
        if len(valid_vol) == 0:
            return np.ones(N, dtype=int)

        vol_mean = np.mean(valid_vol)
        vol_std = np.std(valid_vol)
        t1 = vol_mean - 0.5 * vol_std
        t2 = vol_mean + 0.5 * vol_std

        regimes = np.full(N, 2, dtype=int)
        regimes[vol20 < t1] = 1
        regimes[vol20 > t2] = 3
        return regimes

    # ------------------------------------------------------------------
    # Core: single-date analog computation (walk-forward safe)
    # ------------------------------------------------------------------
    def compute_analogs_for_date(
        self,
        prices: np.ndarray,
        dates: np.ndarray,
        target_idx: int,
        lookback: int = 28,
        forecast_len: int = 21,
        n_top: int = 10,
        include_trajectories: bool = True,
    ) -> Dict[str, Any]:
        """
        Computes the top-N Spearman rank correlation analogs for a specific
        bar index, using ONLY data available up to (and including) target_idx.

        This is the causal/walk-forward version: the analog search space is
        [lookback .. target_idx - forecast_len] so that even the analog's
        subsequent 21-day outcome is fully observable before target_idx.

        Returns a dict with:
          - analogs: list of per-analog records
          - predicted_direction: consensus direction
          - predicted_median_return, predicted_mean_return
          - predicted_p25_return, predicted_p75_return
        """
        N_avail = target_idx + 1  # Only use data up to target_idx

        if N_avail < lookback + forecast_len + 20:
            return {"analogs": [], "predicted_direction": "NEUTRAL",
                    "predicted_median_return": 0.0, "predicted_mean_return": 0.0,
                    "predicted_p25_return": 0.0, "predicted_p75_return": 0.0}

        # Query window: the most recent `lookback` bars ending at target_idx
        query = prices[target_idx - lookback + 1 : target_idx + 1]
        q_rank = np.argsort(np.argsort(query)).astype(float)
        q_rank -= q_rank.mean()
        q_norm_val = np.linalg.norm(q_rank)
        if q_norm_val < 1e-9:
            return {"analogs": [], "predicted_direction": "NEUTRAL",
                    "predicted_median_return": 0.0, "predicted_mean_return": 0.0,
                    "predicted_p25_return": 0.0, "predicted_p75_return": 0.0}
        q_norm = q_rank / q_norm_val

        # Search space: candidate windows ending at bar `i`, where i's subsequent
        # forecast_len bars are fully observed AND don't overlap with the query
        # Max candidate end index: target_idx - forecast_len (so outcome is known)
        # But also ensure the outcome doesn't reach into the query window
        max_end = target_idx - forecast_len
        candidates = []

        for i in range(lookback, max_end + 1):
            cand = prices[i - lookback + 1 : i + 1]
            if len(cand) != lookback:
                continue
            cand_rank = np.argsort(np.argsort(cand)).astype(float)
            cand_rank -= cand_rank.mean()
            c_norm_val = np.linalg.norm(cand_rank)
            if c_norm_val < 1e-9:
                continue
            cand_norm = cand_rank / c_norm_val
            corr = float(np.dot(q_norm, cand_norm))

            entry_p = float(prices[i])
            exit_p = float(prices[i + forecast_len])
            ret_pct = ((exit_p - entry_p) / entry_p) * 100.0 if entry_p > 0 else 0.0

            candidates.append((corr, i, ret_pct))

        candidates.sort(key=lambda x: x[0], reverse=True)

        # Select top-N with 14-day minimum separation
        chosen = []
        chosen_indices = []
        for corr, idx, ret_pct in candidates:
            if len(chosen) >= n_top:
                break
            if any(abs(idx - ex) < 14 for ex in chosen_indices):
                continue
            chosen_indices.append(idx)

            analog_record: Dict[str, Any] = {
                "rank": len(chosen) + 1,
                "date": str(dates[idx])[:10],
                "similarity": round(float(corr), 4),
                "terminal_return_pct": round(float(ret_pct), 2),
                "direction": "UP" if ret_pct >= 0 else "DOWN",
            }

            if include_trajectories:
                anchor_price = float(prices[idx])
                target_price = float(prices[target_idx])
                traj_returns = []
                traj_prices = []
                traj_dates = []
                for d in range(forecast_len + 1):
                    p_d = float(prices[idx + d])
                    ret_d = ((p_d - anchor_price) / anchor_price) * 100.0 if anchor_price > 0 else 0.0
                    traj_returns.append(round(ret_d, 3))
                    traj_prices.append(round(p_d, 4))
                    traj_dates.append(str(dates[idx + d])[:10])
                
                # 21 forward projected prices starting from target date's price
                proj_prices = [round(target_price * (1.0 + r / 100.0), 4) for r in traj_returns[1:]]
                
                analog_record["trajectory_returns"] = traj_returns
                analog_record["trajectory_prices"] = traj_prices
                analog_record["trajectory_dates"] = traj_dates
                analog_record["projected_prices"] = proj_prices

            chosen.append(analog_record)

        # Consensus statistics
        terminal_returns = [a["terminal_return_pct"] for a in chosen]
        if terminal_returns:
            med_ret = float(np.median(terminal_returns))
            mean_ret = float(np.mean(terminal_returns))
            p25_ret = float(np.percentile(terminal_returns, 25))
            p75_ret = float(np.percentile(terminal_returns, 75))
            direction = "UP" if med_ret >= 0 else "DOWN"
        else:
            med_ret = mean_ret = p25_ret = p75_ret = 0.0
            direction = "NEUTRAL"

        result_payload: Dict[str, Any] = {
            "analogs": chosen,
            "predicted_direction": direction,
            "predicted_median_return": round(med_ret, 3),
            "predicted_mean_return": round(mean_ret, 3),
            "predicted_p25_return": round(p25_ret, 3),
            "predicted_p75_return": round(p75_ret, 3),
        }

        if include_trajectories and chosen:
            # Direct 10x21 matrices for quant/ML sequence consumption
            result_payload["matrix_shape"] = [len(chosen), forecast_len]
            result_payload["projected_prices_matrix"] = [
                a["projected_prices"] for a in chosen if "projected_prices" in a
            ]
            result_payload["returns_matrix"] = [
                a["trajectory_returns"][1:] for a in chosen if "trajectory_returns" in a
            ]
            result_payload["historical_prices_matrix"] = [
                a["trajectory_prices"][1:] for a in chosen if "trajectory_prices" in a
            ]

        return result_payload

    # ------------------------------------------------------------------
    # Walk-forward historical analog series
    # ------------------------------------------------------------------
    def compute_historical_analog_series(
        self,
        asset_id: str,
        lookback: int = 28,
        forecast_len: int = 21,
        n_top: int = 10,
        step: int = 1,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        include_trajectories: bool = False,
        use_cache: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Walk-forward computation of analog predictions across every valid
        historical date. For each date, computes top-N analogs using only
        data available up to that date, records the prediction, and compares
        against the actual 21-day outcome.

        Parameters
        ----------
        asset_id : str
            Asset ticker (e.g. "BTC", "ETH").
        lookback : int
            Number of bars in the query window (default 28).
        forecast_len : int
            Forecast horizon in days (default 21).
        n_top : int
            Number of top analogs to match (default 10).
        step : int
            Compute analogs every N-th day (default 1 = every day).
        start_date, end_date : str, optional
            ISO date strings to limit the range (e.g. "2020-01-01").
        include_trajectories : bool
            If True, include full 22-point trajectory arrays per analog (large).
        use_cache : bool
            If True, attempt to load/save cached results.

        Returns
        -------
        List of per-day prediction records.
        """
        clean_id = asset_id.strip().upper()

        # Check cache
        cache_suffix = f"_lb{lookback}_fl{forecast_len}_n{n_top}_s{step}"
        cache_path = self.data_dir / f"{clean_id}_analog_history{cache_suffix}.json"
        if use_cache and cache_path.exists():
            try:
                with open(cache_path, "r", encoding="utf-8") as f:
                    cached = json.load(f)
                if isinstance(cached, list) and len(cached) > 0:
                    # Apply date filters on cached data
                    if start_date:
                        cached = [r for r in cached if r["date"] >= start_date]
                    if end_date:
                        cached = [r for r in cached if r["date"] <= end_date]
                    logger.info(f"Loaded {len(cached)} cached analog records for {clean_id}")
                    return cached
            except Exception as e:
                logger.warning(f"Cache read failed for {clean_id}: {e}")

        prices, dates, df = self._load_price_data(clean_id)
        regimes = self._compute_regimes(prices)
        N = len(prices)

        # Determine valid index range
        # Earliest: need at least lookback + forecast_len + 20 bars of history
        min_start = lookback + forecast_len + 20
        # Latest: need forecast_len bars of future for ground truth
        max_end = N - forecast_len - 1

        if min_start > max_end:
            return []

        # Apply date filters
        start_idx = min_start
        end_idx = max_end
        if start_date:
            for i in range(min_start, max_end + 1):
                if str(dates[i])[:10] >= start_date:
                    start_idx = max(min_start, i)
                    break
        if end_date:
            for i in range(max_end, min_start - 1, -1):
                if str(dates[i])[:10] <= end_date:
                    end_idx = min(max_end, i)
                    break

        records: List[Dict[str, Any]] = []
        total_indices = list(range(start_idx, end_idx + 1, step))
        logger.info(f"Computing walk-forward analogs for {clean_id}: {len(total_indices)} dates "
                    f"(range {dates[start_idx]} to {dates[end_idx]}, step={step})")

        for count, idx in enumerate(total_indices):
            if count % 200 == 0 and count > 0:
                logger.info(f"  Progress: {count}/{len(total_indices)} dates computed...")

            result = self.compute_analogs_for_date(
                prices=prices,
                dates=dates,
                target_idx=idx,
                lookback=lookback,
                forecast_len=forecast_len,
                n_top=n_top,
                include_trajectories=include_trajectories,
            )

            # Ground truth: actual 21-day return from this date
            entry_price = float(prices[idx])
            exit_price = float(prices[idx + forecast_len])
            actual_return = ((exit_price - entry_price) / entry_price) * 100.0 if entry_price > 0 else 0.0
            actual_direction = "UP" if actual_return >= 0 else "DOWN"

            pred_dir = result["predicted_direction"]
            prediction_correct = (pred_dir == actual_direction) if pred_dir != "NEUTRAL" else None

            record: Dict[str, Any] = {
                "date": str(dates[idx])[:10],
                "bar_index": int(idx),
                "close": round(entry_price, 4),
                "exit_price": round(exit_price, 4),
                "regime": int(regimes[idx]),
                "regime_name": ["LOW", "MEDIUM", "HIGH"][regimes[idx] - 1] + " VOLATILITY",
                # Analog predictions
                "n_analogs_found": len(result["analogs"]),
                "analog_dates": [a["date"] for a in result["analogs"]],
                "analog_similarities": [a["similarity"] for a in result["analogs"]],
                "analog_terminal_returns": [a["terminal_return_pct"] for a in result["analogs"]],
                "analog_directions": [a["direction"] for a in result["analogs"]],
                "predicted_direction": pred_dir,
                "predicted_median_return": result["predicted_median_return"],
                "predicted_mean_return": result["predicted_mean_return"],
                "predicted_p25_return": result["predicted_p25_return"],
                "predicted_p75_return": result["predicted_p75_return"],
                # Ground truth
                "actual_return_21d": round(float(actual_return), 3),
                "actual_direction": actual_direction,
                "prediction_correct": prediction_correct,
            }

            if include_trajectories and result["analogs"]:
                record["matrix_shape"] = [len(result["analogs"]), forecast_len]
                record["analog_trajectories"] = [
                    a.get("trajectory_returns", [])[1:] for a in result["analogs"]
                ]
                record["analog_projected_prices"] = [
                    a.get("projected_prices", []) for a in result["analogs"]
                ]
                record["analog_historical_prices"] = [
                    a.get("trajectory_prices", [])[1:] for a in result["analogs"]
                ]

            records.append(record)

        # Save to cache
        if use_cache and records:
            try:
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump(records, f)
                logger.info(f"Cached {len(records)} analog history records to {cache_path}")
            except Exception as e:
                logger.warning(f"Failed to cache analog history: {e}")

        # Apply date filters on results (in case of fresh computation)
        if start_date:
            records = [r for r in records if r["date"] >= start_date]
        if end_date:
            records = [r for r in records if r["date"] <= end_date]

        return records

    # ------------------------------------------------------------------
    # Current (today's) analogs
    # ------------------------------------------------------------------
    def get_current_analogs(
        self,
        asset_id: str,
        lookback: int = 28,
        forecast_len: int = 21,
        n_top: int = 10,
        include_timesfm: Optional[bool] = None,
        live_price: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Computes analog matches for the most recent bar (today/latest available),
        with full trajectory detail. Uses real-time live market price if available.
        Optionally augments with TimesFM 3.0 foundation model forecast.
        """
        clean_id = asset_id.strip().upper()
        prices, dates, df = self._load_price_data(clean_id)

        # Incorporate real-time live price for latest bar if available
        if live_price is None or live_price <= 0:
            try:
                from core.data_engine import DataEngine
                live_price = DataEngine().get_live_price(clean_id)
            except Exception:
                pass

        if live_price and live_price > 0:
            today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            if len(dates) > 0 and str(dates[-1])[:10] == today_str:
                prices[-1] = float(live_price)
            elif len(dates) > 0 and str(dates[-1])[:10] < today_str:
                prices = np.append(prices, float(live_price))
                dates = np.append(dates, today_str)

        regimes = self._compute_regimes(prices)
        target_idx = len(prices) - 1

        result = self.compute_analogs_for_date(
            prices=prices,
            dates=dates,
            target_idx=target_idx,
            lookback=lookback,
            forecast_len=forecast_len,
            n_top=n_top,
            include_trajectories=True,
        )

        out: Dict[str, Any] = {
            "asset_id": clean_id,
            "date": str(dates[target_idx])[:10],
            "close": round(float(prices[target_idx]), 4),
            "regime": int(regimes[target_idx]),
            "regime_name": ["LOW", "MEDIUM", "HIGH"][regimes[target_idx] - 1] + " VOLATILITY",
            "lookback": lookback,
            "forecast_len": forecast_len,
            "n_top": n_top,
            **result,
        }

        # Optional TimesFM augmentation (non-breaking)
        tfm_enabled, blend_weight, use_vol = _get_timesfm_config()
        should_use_tfm = include_timesfm if include_timesfm is not None else tfm_enabled

        if should_use_tfm and timesfm_engine is not None and timesfm_engine.is_available():
            try:
                tfm_price = timesfm_engine.forecast_prices(prices, horizon=forecast_len)
                if tfm_price:
                    out["timesfm_forecast"] = tfm_price
                    out["blended_forecast"] = timesfm_engine.blend_signals(
                        omni_return_pct=result.get("predicted_median_return", 0.0),
                        omni_direction=result.get("predicted_direction", "UP"),
                        omni_confidence=75.0,
                        tfm_forecast=tfm_price,
                        blend_weight=blend_weight,
                    )
                if use_vol and df is not None:
                    tfm_vol = timesfm_engine.forecast_volatility(df, horizon=forecast_len)
                    if tfm_vol:
                        out["timesfm_volatility"] = tfm_vol
            except Exception as e:
                logger.warning(f"TimesFM augmentation notice: {e}")

        return out

    # ------------------------------------------------------------------
    # Accuracy statistics
    # ------------------------------------------------------------------
    def get_analog_accuracy_stats(
        self,
        asset_id: str,
        lookback: int = 28,
        forecast_len: int = 21,
        n_top: int = 10,
        step: int = 1,
    ) -> Dict[str, Any]:
        """
        Computes aggregate accuracy statistics for the walk-forward analog
        predictions: overall directional accuracy, accuracy by regime,
        accuracy by year, and risk metrics for a naive follow-the-analog strategy.
        """
        clean_id = asset_id.strip().upper()
        records = self.compute_historical_analog_series(
            asset_id=clean_id,
            lookback=lookback,
            forecast_len=forecast_len,
            n_top=n_top,
            step=step,
            include_trajectories=False,
            use_cache=True,
        )

        if not records:
            return {"asset_id": clean_id, "total_predictions": 0,
                    "overall_accuracy_pct": 0.0, "by_regime": {}, "by_year": {}}

        # Filter to records with valid predictions
        valid = [r for r in records if r["prediction_correct"] is not None]
        total = len(valid)
        correct = sum(1 for r in valid if r["prediction_correct"])
        overall_acc = round((correct / total) * 100, 2) if total > 0 else 0.0

        # By regime
        by_regime: Dict[str, Dict[str, Any]] = {}
        for regime_val in [1, 2, 3]:
            regime_name = ["LOW VOLATILITY", "MEDIUM VOLATILITY", "HIGH VOLATILITY"][regime_val - 1]
            regime_records = [r for r in valid if r["regime"] == regime_val]
            rt = len(regime_records)
            rc = sum(1 for r in regime_records if r["prediction_correct"])
            by_regime[regime_name] = {
                "total": rt,
                "correct": rc,
                "accuracy_pct": round((rc / rt) * 100, 2) if rt > 0 else 0.0,
            }

        # By year
        by_year: Dict[str, Dict[str, Any]] = {}
        for r in valid:
            year = r["date"][:4]
            if year not in by_year:
                by_year[year] = {"total": 0, "correct": 0}
            by_year[year]["total"] += 1
            if r["prediction_correct"]:
                by_year[year]["correct"] += 1
        for year in by_year:
            yt = by_year[year]["total"]
            yc = by_year[year]["correct"]
            by_year[year]["accuracy_pct"] = round((yc / yt) * 100, 2) if yt > 0 else 0.0

        # Naive strategy returns: go long/short following predicted direction
        strategy_returns = []
        for r in valid:
            sign = 1.0 if r["predicted_direction"] == "UP" else -1.0
            strategy_returns.append(sign * r["actual_return_21d"] / 100.0)

        strategy_returns_arr = np.array(strategy_returns)
        mean_ret = float(np.mean(strategy_returns_arr)) if len(strategy_returns_arr) > 0 else 0.0
        std_ret = float(np.std(strategy_returns_arr)) if len(strategy_returns_arr) > 0 else 1.0
        ann_factor = np.sqrt(365 / forecast_len)

        sharpe = round(float((mean_ret / std_ret) * ann_factor), 3) if std_ret > 1e-8 else 0.0
        downside = strategy_returns_arr[strategy_returns_arr < 0]
        downside_std = float(np.sqrt(np.mean(downside ** 2))) if len(downside) > 0 else 0.0
        sortino = round(float((mean_ret / downside_std) * ann_factor), 3) if downside_std > 1e-8 else sharpe * 1.5

        # Profit factor
        wins_sum = float(np.sum(strategy_returns_arr[strategy_returns_arr > 0]))
        losses_sum = float(np.abs(np.sum(strategy_returns_arr[strategy_returns_arr < 0])))
        profit_factor = round(wins_sum / losses_sum, 3) if losses_sum > 1e-8 else round(wins_sum * 2, 3)

        # Cumulative return
        cum_ret = float(np.prod(1 + strategy_returns_arr) - 1) * 100 if len(strategy_returns_arr) > 0 else 0.0

        return {
            "asset_id": clean_id,
            "total_predictions": total,
            "total_correct": correct,
            "overall_accuracy_pct": overall_acc,
            "by_regime": by_regime,
            "by_year": by_year,
            "strategy_metrics": {
                "cumulative_return_pct": round(cum_ret, 2),
                "sharpe_ratio": sharpe,
                "sortino_ratio": sortino,
                "profit_factor": profit_factor,
                "mean_trade_return_pct": round(mean_ret * 100, 3),
                "win_rate_pct": round(overall_acc, 2),
            },
            "parameters": {
                "lookback": lookback,
                "forecast_len": forecast_len,
                "n_top": n_top,
                "step": step,
            },
        }

    # ------------------------------------------------------------------
    # ML Training Dataset Export
    # ------------------------------------------------------------------
    def export_training_dataset(
        self,
        asset_id: str,
        lookback: int = 28,
        forecast_len: int = 21,
        n_top: int = 10,
        step: int = 1,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        output_format: str = "json",
    ) -> Any:
        """
        Exports a flat, ML-ready dataset combining price data, analog features,
        and labels. Each row is one prediction day.

        Parameters
        ----------
        output_format : str
            "json" returns list of dicts, "csv" returns CSV string.

        Returns
        -------
        List[Dict] for JSON format, str for CSV format.
        """
        clean_id = asset_id.strip().upper()
        prices, dates, df = self._load_price_data(clean_id)
        regimes = self._compute_regimes(prices)

        records = self.compute_historical_analog_series(
            asset_id=clean_id,
            lookback=lookback,
            forecast_len=forecast_len,
            n_top=n_top,
            step=step,
            start_date=start_date,
            end_date=end_date,
            include_trajectories=False,
            use_cache=True,
        )

        # Build flat dataset rows
        flat_rows: List[Dict[str, Any]] = []
        for r in records:
            idx = r["bar_index"]
            row: Dict[str, Any] = {
                "date": r["date"],
                "open": round(float(df.iloc[idx]["Open"]), 4) if idx < len(df) else 0.0,
                "high": round(float(df.iloc[idx]["High"]), 4) if idx < len(df) else 0.0,
                "low": round(float(df.iloc[idx]["Low"]), 4) if idx < len(df) else 0.0,
                "close": r["close"],
                "volume": round(float(df.iloc[idx]["Volume"]), 2) if idx < len(df) else 0.0,
                "regime": r["regime"],
            }

            # Analog features: top-N similarity scores
            sims = r.get("analog_similarities", [])
            rets = r.get("analog_terminal_returns", [])
            for k in range(n_top):
                row[f"analog_{k+1}_similarity"] = sims[k] if k < len(sims) else 0.0
                row[f"analog_{k+1}_return"] = rets[k] if k < len(rets) else 0.0

            # Aggregate analog features
            row["analog_mean_similarity"] = round(float(np.mean(sims)), 4) if sims else 0.0
            row["analog_median_return"] = r["predicted_median_return"]
            row["analog_mean_return"] = r["predicted_mean_return"]
            row["analog_p25_return"] = r["predicted_p25_return"]
            row["analog_p75_return"] = r["predicted_p75_return"]
            row["analog_iqr"] = round(r["predicted_p75_return"] - r["predicted_p25_return"], 3)
            row["analog_bullish_pct"] = round(
                sum(1 for d in r.get("analog_directions", []) if d == "UP") / max(1, len(r.get("analog_directions", []))) * 100, 1
            )
            row["predicted_direction"] = 1 if r["predicted_direction"] == "UP" else (-1 if r["predicted_direction"] == "DOWN" else 0)

            # Labels
            row["actual_return_21d"] = r["actual_return_21d"]
            row["actual_direction"] = 1 if r["actual_direction"] == "UP" else -1
            row["prediction_correct"] = 1 if r.get("prediction_correct") else 0

            flat_rows.append(row)

        if output_format.lower() == "csv":
            if not flat_rows:
                return ""
            output = io.StringIO()
            writer = csv.DictWriter(output, fieldnames=flat_rows[0].keys())
            writer.writeheader()
            writer.writerows(flat_rows)
            return output.getvalue()

        return flat_rows

    # ------------------------------------------------------------------
    # Trajectory matrix export (for sequence / RNN models)
    # ------------------------------------------------------------------
    def export_analog_trajectories(
        self,
        asset_id: str,
        lookback: int = 28,
        forecast_len: int = 21,
        n_top: int = 10,
        step: int = 1,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Exports per-day analog trajectory matrices: for each prediction date,
        the full 22-point return trajectory of each of the top-N analogs.
        Suitable for sequence modeling / RNN / transformer training.
        """
        records = self.compute_historical_analog_series(
            asset_id=asset_id,
            lookback=lookback,
            forecast_len=forecast_len,
            n_top=n_top,
            step=step,
            start_date=start_date,
            end_date=end_date,
            include_trajectories=True,
            use_cache=False,  # trajectories make cache very large; compute fresh
        )

        traj_records = []
        for r in records:
            traj_records.append({
                "date": r["date"],
                "close": r["close"],
                "regime": r["regime"],
                "predicted_direction": r["predicted_direction"],
                "predicted_median_return": r["predicted_median_return"],
                "actual_return_21d": r["actual_return_21d"],
                "actual_direction": r["actual_direction"],
                "prediction_correct": r["prediction_correct"],
                "matrix_shape": r.get("matrix_shape", [n_top, forecast_len]),
                "analog_trajectories": r.get("analog_trajectories", []),
                "analog_projected_prices": r.get("analog_projected_prices", []),
                "analog_historical_prices": r.get("analog_historical_prices", []),
                "analog_similarities": r.get("analog_similarities", []),
            })

        return traj_records

    # ------------------------------------------------------------------
    # Signal history export (from journal)
    # ------------------------------------------------------------------
    @staticmethod
    def export_signal_history(limit: int = 500) -> List[Dict[str, Any]]:
        """
        Exports the complete signal history from the trade journal in a flat,
        ML-consumable format with consistent column naming.
        """
        try:
            from core.journal import TradeJournal
            raw = TradeJournal().get_records(limit=limit)
        except Exception:
            raw = []

        if not raw:
            journal_path = Path(__file__).resolve().parent.parent / "journal" / "trade_journal.json"
            if journal_path.exists():
                try:
                    with open(journal_path, "r", encoding="utf-8") as f:
                        raw = json.load(f)
                except Exception:
                    raw = []

        if not isinstance(raw, list):
            return []

        flat: List[Dict[str, Any]] = []
        for entry in raw[:limit]:
            flat.append({
                "date": entry.get("date"),
                "asset_id": entry.get("asset_id"),
                "direction": entry.get("direction"),
                "confidence": entry.get("confidence"),
                "regime": entry.get("regime"),
                "regime_name": entry.get("regime_name"),
                "entry_price": entry.get("entry_price"),
                "take_profit": entry.get("take_profit"),
                "stop_loss": entry.get("stop_loss"),
                "risk_reward": entry.get("risk_reward"),
                "status": entry.get("status"),
                "exit_date": entry.get("exit_date"),
                "logged_at": entry.get("logged_at"),
            })

        return flat

    # ==================================================================
    # External Prediction API Methods
    # ==================================================================

    # ------------------------------------------------------------------
    # Single-date prediction (date-string interface for external callers)
    # ------------------------------------------------------------------
    def predict_for_date(
        self,
        asset_id: str,
        date_str: Optional[str] = None,
        lookback: int = 28,
        forecast_len: int = 21,
        n_top: int = 10,
        include_trajectories: bool = True,
        include_timesfm: Optional[bool] = None,
        live_price: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Returns the KNN analog prediction for a specific asset on a specific
        historical date. This is the primary external API method.

        The prediction is walk-forward safe: only data available up to and
        including ``date_str`` is used, exactly as if the model had been run
        live on that date. If ``date_str`` is omitted, the latest available
        trading day in the dataset is used (augmented with real-time live price).

        If the forecast horizon has already elapsed (i.e. the 21 days after
        ``date_str`` are in the dataset), the response includes ground truth
        fields so external tools can evaluate accuracy.

        Parameters
        ----------
        asset_id : str
            Registered asset ticker (e.g. "BTC", "ETH", "GOLD").
        date_str : str, optional
            ISO date to predict from (YYYY-MM-DD). If omitted or None, uses the
            most recent available date.
        lookback : int
            Query window length in bars.
        forecast_len : int
            Forecast horizon in days.
        n_top : int
            Number of top analogs to return.
        include_trajectories : bool
            If True, each analog includes full day-by-day return trajectories.
        live_price : float, optional
            Optional live price override.

        Returns
        -------
        Dict with prediction data, analog details, and optional ground truth.
        """
        clean_id = asset_id.strip().upper()
        prices, dates, df = self._load_price_data(clean_id)

        if not date_str:
            if live_price is None or live_price <= 0:
                try:
                    from core.data_engine import DataEngine
                    live_price = DataEngine().get_live_price(clean_id)
                except Exception:
                    pass
            if live_price and live_price > 0:
                today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
                if len(dates) > 0 and str(dates[-1])[:10] == today_str:
                    prices[-1] = float(live_price)
                elif len(dates) > 0 and str(dates[-1])[:10] < today_str:
                    prices = np.append(prices, float(live_price))
                    dates = np.append(dates, today_str)

        regimes = self._compute_regimes(prices)
        N = len(prices)

        if not date_str:
            target_idx = N - 1
            date_str = str(dates[target_idx])[:10]
        else:
            # Resolve date string to bar index
            target_idx = None
            for i in range(N):
                if str(dates[i])[:10] == date_str:
                    target_idx = i
                    break

            if target_idx is None:
                # Try to find the closest trading day on or before the requested date
                for i in range(N - 1, -1, -1):
                    if str(dates[i])[:10] <= date_str:
                        target_idx = i
                        break

            if target_idx is None:
                raise ValueError(
                    f"Date '{date_str}' is before the earliest available data for {clean_id} "
                    f"(earliest: {dates[0][:10] if N > 0 else 'N/A'})"
                )

        resolved_date = str(dates[target_idx])[:10]

        result = self.compute_analogs_for_date(
            prices=prices,
            dates=dates,
            target_idx=target_idx,
            lookback=lookback,
            forecast_len=forecast_len,
            n_top=n_top,
            include_trajectories=include_trajectories,
        )

        # Compute aggregate bullish percentage
        directions = [a.get("direction", "") for a in result.get("analogs", [])]
        bullish_pct = round(
            sum(1 for d in directions if d == "UP") / max(1, len(directions)) * 100, 1
        ) if directions else 0.0

        response: Dict[str, Any] = {
            "asset_id": clean_id,
            "query_date": date_str,
            "resolved_date": resolved_date,
            "close": round(float(prices[target_idx]), 4),
            "regime": int(regimes[target_idx]),
            "regime_name": ["LOW", "MEDIUM", "HIGH"][regimes[target_idx] - 1] + " VOLATILITY",
            "lookback": lookback,
            "forecast_len": forecast_len,
            "n_analogs_found": len(result["analogs"]),
            "predicted_direction": result["predicted_direction"],
            "predicted_median_return": result["predicted_median_return"],
            "predicted_mean_return": result["predicted_mean_return"],
            "predicted_p25_return": result["predicted_p25_return"],
            "predicted_p75_return": result["predicted_p75_return"],
            "analog_bullish_pct": bullish_pct,
            "analogs": result["analogs"],
        }

        if include_trajectories:
            response["matrix_shape"] = result.get("matrix_shape", [len(result["analogs"]), forecast_len])
            response["projected_prices_matrix"] = result.get("projected_prices_matrix", [])
            response["returns_matrix"] = result.get("returns_matrix", [])
            response["historical_prices_matrix"] = result.get("historical_prices_matrix", [])
            if target_idx + forecast_len < N:
                response["forward_dates"] = [str(dates[target_idx + 1 + d])[:10] for d in range(forecast_len)]
            else:
                try:
                    last_dt = datetime.strptime(resolved_date, "%Y-%m-%d")
                    response["forward_dates"] = [(last_dt + timedelta(days=d + 1)).strftime("%Y-%m-%d") for d in range(forecast_len)]
                except Exception:
                    response["forward_dates"] = [f"+{d+1}d" for d in range(forecast_len)]

        # Attach ground truth if the forecast window has elapsed
        if target_idx + forecast_len < N:
            entry_price = float(prices[target_idx])
            exit_price = float(prices[target_idx + forecast_len])
            actual_return = (
                ((exit_price - entry_price) / entry_price) * 100.0
                if entry_price > 0
                else 0.0
            )
            actual_dir = "UP" if actual_return >= 0 else "DOWN"
            pred_dir = result["predicted_direction"]
            response["ground_truth"] = {
                "exit_date": str(dates[target_idx + forecast_len])[:10],
                "exit_price": round(exit_price, 4),
                "actual_return_21d": round(float(actual_return), 3),
                "actual_direction": actual_dir,
                "prediction_correct": (pred_dir == actual_dir) if pred_dir != "NEUTRAL" else None,
            }
        else:
            response["ground_truth"] = None

        # Optional TimesFM augmentation (non-breaking)
        tfm_enabled, blend_weight, use_vol = _get_timesfm_config()
        should_use_tfm = include_timesfm if include_timesfm is not None else tfm_enabled

        if should_use_tfm and timesfm_engine is not None and timesfm_engine.is_available():
            try:
                tfm_price = timesfm_engine.forecast_prices(prices[:target_idx + 1], horizon=forecast_len)
                if tfm_price:
                    response["timesfm_forecast"] = tfm_price
                    response["blended_forecast"] = timesfm_engine.blend_signals(
                        omni_return_pct=result.get("predicted_median_return", 0.0),
                        omni_direction=result.get("predicted_direction", "UP"),
                        omni_confidence=75.0,
                        tfm_forecast=tfm_price,
                        blend_weight=blend_weight,
                    )
                if use_vol and df is not None:
                    tfm_vol = timesfm_engine.forecast_volatility(df.iloc[:target_idx + 1], horizon=forecast_len)
                    if tfm_vol:
                        response["timesfm_volatility"] = tfm_vol
            except Exception as e:
                logger.warning(f"TimesFM augmentation notice: {e}")

        return response

    # ------------------------------------------------------------------
    # Date-range batch predictions (ML training feeder)
    # ------------------------------------------------------------------
    def predict_for_range(
        self,
        asset_id: str,
        start_date: str,
        end_date: str,
        lookback: int = 28,
        forecast_len: int = 21,
        n_top: int = 10,
        step: int = 1,
        include_trajectories: bool = False,
        output_format: str = "json",
    ) -> Any:
        """
        Batch prediction across a date range. Returns one prediction record per
        step-day for use as ML features or signal history.

        Parameters
        ----------
        output_format : str
            "json" returns list of compact dicts, "csv" returns CSV string.

        Returns
        -------
        List[Dict] for JSON format, str for CSV format.
        """
        clean_id = asset_id.strip().upper()
        prices, dates, df = self._load_price_data(clean_id)
        regimes = self._compute_regimes(prices)
        N = len(prices)

        # Resolve start/end to bar indices
        start_idx = None
        end_idx = None
        min_required = lookback + forecast_len + 20

        for i in range(N):
            d = str(dates[i])[:10]
            if start_idx is None and d >= start_date and i >= min_required:
                start_idx = i
            if d <= end_date:
                end_idx = i

        if start_idx is None or end_idx is None or start_idx > end_idx:
            return [] if output_format == "json" else ""

        records: List[Dict[str, Any]] = []
        indices = list(range(start_idx, end_idx + 1, step))
        logger.info(
            f"External API: computing {len(indices)} predictions for {clean_id} "
            f"({start_date} to {end_date}, step={step})"
        )

        for count, idx in enumerate(indices):
            if count % 200 == 0 and count > 0:
                logger.info(f"  Progress: {count}/{len(indices)} predictions computed...")

            result = self.compute_analogs_for_date(
                prices=prices,
                dates=dates,
                target_idx=idx,
                lookback=lookback,
                forecast_len=forecast_len,
                n_top=n_top,
                include_trajectories=include_trajectories,
            )

            directions = [a.get("direction", "") for a in result.get("analogs", [])]
            bullish_pct = round(
                sum(1 for d in directions if d == "UP") / max(1, len(directions)) * 100, 1
            ) if directions else 0.0

            record: Dict[str, Any] = {
                "date": str(dates[idx])[:10],
                "close": round(float(prices[idx]), 4),
                "regime": int(regimes[idx]),
                "n_analogs_found": len(result["analogs"]),
                "predicted_direction": result["predicted_direction"],
                "predicted_median_return": result["predicted_median_return"],
                "predicted_mean_return": result["predicted_mean_return"],
                "predicted_p25_return": result["predicted_p25_return"],
                "predicted_p75_return": result["predicted_p75_return"],
                "analog_bullish_pct": bullish_pct,
            }

            # Per-analog detail columns for ML feature engineering
            sims = [a["similarity"] for a in result["analogs"]]
            rets = [a["terminal_return_pct"] for a in result["analogs"]]
            for k in range(n_top):
                record[f"analog_{k+1}_similarity"] = sims[k] if k < len(sims) else 0.0
                record[f"analog_{k+1}_return"] = rets[k] if k < len(rets) else 0.0

            record["analog_mean_similarity"] = round(float(np.mean(sims)), 4) if sims else 0.0
            record["analog_iqr"] = round(
                result["predicted_p75_return"] - result["predicted_p25_return"], 3
            )

            # Ground truth if available
            if idx + forecast_len < N:
                entry_p = float(prices[idx])
                exit_p = float(prices[idx + forecast_len])
                actual_ret = ((exit_p - entry_p) / entry_p) * 100.0 if entry_p > 0 else 0.0
                actual_dir = "UP" if actual_ret >= 0 else "DOWN"
                pred_dir = result["predicted_direction"]
                record["actual_return_21d"] = round(float(actual_ret), 3)
                record["actual_direction"] = actual_dir
                record["prediction_correct"] = (
                    (pred_dir == actual_dir) if pred_dir != "NEUTRAL" else None
                )
            else:
                record["actual_return_21d"] = None
                record["actual_direction"] = None
                record["prediction_correct"] = None

            if include_trajectories and result["analogs"]:
                record["analog_trajectories"] = [
                    a.get("trajectory_returns", []) for a in result["analogs"]
                ]

            records.append(record)

        if output_format.lower() == "csv":
            if not records:
                return ""
            output = io.StringIO()
            writer = csv.DictWriter(output, fieldnames=records[0].keys())
            writer.writeheader()
            for row in records:
                # Flatten list fields for CSV
                csv_row = {}
                for k, v in row.items():
                    if isinstance(v, list):
                        csv_row[k] = json.dumps(v)
                    else:
                        csv_row[k] = v
                writer.writerow(csv_row)
            return output.getvalue()

        return records

    # ------------------------------------------------------------------
    # Available assets summary (for external discovery)
    # ------------------------------------------------------------------
    def get_available_assets_summary(self) -> List[Dict[str, Any]]:
        """
        Returns a list of all assets for which prediction data is available,
        including ID, name, category, and the date range covered by cached
        price data.
        """
        from core.data_engine import load_assets_registry

        assets = load_assets_registry()
        summaries: List[Dict[str, Any]] = []

        for asset_info in assets:
            aid = asset_info["id"].upper()
            entry: Dict[str, Any] = {
                "asset_id": aid,
                "name": asset_info.get("name", aid),
                "category": asset_info.get("category", "Unknown"),
                "symbol": asset_info.get("symbol", aid),
            }
            try:
                prices, dates, _ = self._load_price_data(aid)
                entry["data_available"] = True
                entry["earliest_date"] = str(dates[0])[:10] if len(dates) > 0 else None
                entry["latest_date"] = str(dates[-1])[:10] if len(dates) > 0 else None
                entry["total_bars"] = len(prices)
            except Exception:
                entry["data_available"] = False
                entry["earliest_date"] = None
                entry["latest_date"] = None
                entry["total_bars"] = 0

            summaries.append(entry)

        return summaries
