"""
OmniKNN Trading Hub — Standalone TimesFM 3.0 Export & Bridge Worker
Invoked by MATLAB (send_discord_signal.m / trade_signal.m) or Python CLI to:
1. Ingest latest OHLCV data for the requested asset.
2. Execute Google TimesFM 3.0 Foundation price forecast and forward volatility forecast on CUDA.
3. Compute 70/30 blended consensus, directional agreement, and contrarian short protection.
4. Export structured metadata to matlab_engine/data/{asset}_timesfm_forecast.json
   and enrich matlab_engine/data/{asset}_last_signal.json and card_text.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

# Ensure repository root is on sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.data_engine import DataEngine, get_asset_by_id
from core.timesfm_engine import timesfm_engine

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("TimesFM-Bridge")

MATLAB_DATA_DIR = ROOT_DIR / "matlab_engine" / "data"
CONFIG_FILE = ROOT_DIR / "config" / "app_settings.json"


def load_settings() -> Dict[str, Any]:
    if CONFIG_FILE.exists():
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"settings unreadable, TimesFM defaults used ({type(e).__name__}: {e})")
    return {"timesfm": {"enabled": True, "blend_weight": 0.30}}


def export_timesfm_for_asset(asset_id: str = "BTC") -> Optional[Dict[str, Any]]:
    clean_id = asset_id.strip().upper()
    logger.info(f"Executing TimesFM 3.0 Foundation Bridge for {clean_id}...")

    if not timesfm_engine.is_available():
        logger.warning("TimesFM 3.0 is not available in this environment.")
        return None

    # Ingest price history
    de = DataEngine()
    df, asset_info = de.get_asset_data(clean_id)
    if df is None or df.empty or "Close" not in df.columns:
        logger.error(f"No price history available for {clean_id}")
        return None

    settings = load_settings()
    tfm_cfg = settings.get("timesfm", {})
    blend_weight = float(tfm_cfg.get("blend_weight", 0.30))
    horizon = 21

    # 1. Price Forecast
    prices = df["Close"].values.astype(float)
    fc_price = timesfm_engine.forecast_prices(prices, horizon=horizon)
    if not fc_price:
        logger.error(f"TimesFM price forecast failed for {clean_id}")
        return None

    # 2. Volatility Forecast
    fc_vol = timesfm_engine.forecast_volatility(df, horizon=horizon)

    # 3. Read raw MATLAB signal if present to blend
    matlab_sig_file = MATLAB_DATA_DIR / f"{clean_id}_last_signal.json"
    if not matlab_sig_file.exists() and clean_id == "BTC":
        matlab_sig_file = MATLAB_DATA_DIR / "last_signal.json"
    matlab_mat_file = MATLAB_DATA_DIR / f"{clean_id}_last_signal.mat"
    if not matlab_mat_file.exists() and clean_id == "BTC":
        matlab_mat_file = MATLAB_DATA_DIR / "last_signal.mat"

    knn_return = 0.0
    knn_dir = fc_price["predicted_direction"]
    knn_conf = 65.0
    raw_sig_data = {}

    use_mat = False
    if matlab_mat_file.exists():
        if not matlab_sig_file.exists():
            use_mat = True
        elif matlab_mat_file.stat().st_mtime >= matlab_sig_file.stat().st_mtime:
            use_mat = True

    if use_mat and matlab_mat_file.exists():
        try:
            import scipy.io
            mat = scipy.io.loadmat(str(matlab_mat_file))
            if "signal" in mat:
                sig = mat["signal"]
                if "entry_price" in sig.dtype.names and "predicted_mean" in sig.dtype.names:
                    entry_pr = float(sig["entry_price"][0, 0][0, 0])
                    # The fan starts at the anchor (last closed bar), not at the live entry: measure its move from the anchor,
                    # as trade_signal.m does (it rescales the fan to the entry). Measured from the entry, a price move since the
                    # close flipped the sign (COPPER 2026-11-09: fan +1.2%, export -0.3% "DOWN").
                    base_pr = entry_pr
                    if "anchor_price" in sig.dtype.names:
                        a_pr = float(sig["anchor_price"][0, 0][0, 0])
                        if np.isfinite(a_pr) and a_pr > 0:
                            base_pr = a_pr
                    pm = sig["predicted_mean"][0, 0].flatten()
                    if len(pm) >= horizon:
                        terminal_price = float(pm[-1])
                        knn_return = round(((terminal_price - base_pr) / max(base_pr, 1e-4)) * 100.0, 2)
                        knn_dir = "UP" if knn_return >= 0 else "DOWN"
                    if "confidence" in sig.dtype.names:
                        cv = float(sig["confidence"][0, 0][0, 0])
                        knn_conf = cv * 100.0 if cv <= 1.0 else cv
        except Exception as e:
            logger.warning(f"Could not read MAT signal file {matlab_mat_file}: {e}")

    if knn_return == 0.0 and matlab_sig_file.exists():
        try:
            with open(matlab_sig_file, "r", encoding="utf-8") as f:
                raw_sig_data = json.load(f)
                entry_pr = float(raw_sig_data.get("entry_price", prices[-1]))
                base_pr = entry_pr                       # the fan's own anchor, see above
                try:
                    a_pr = float(raw_sig_data.get("anchor_price") or 0.0)
                    if np.isfinite(a_pr) and a_pr > 0:
                        base_pr = a_pr
                except (TypeError, ValueError):
                    pass
                pred_mean = raw_sig_data.get("predicted_mean", [])
                if pred_mean and len(pred_mean) >= horizon:
                    terminal_price = float(pred_mean[-1])
                    knn_return = round(((terminal_price - base_pr) / max(base_pr, 1e-4)) * 100.0, 2)
                    knn_dir = "UP" if knn_return >= 0 else "DOWN"
                conf_val = float(raw_sig_data.get("confidence", 0.65))
                knn_conf = conf_val * 100.0 if conf_val <= 1.0 else conf_val
        except Exception as e:
            logger.warning(f"Could not read raw signal file {matlab_sig_file}: {e}")

    # 4. Blend Signals
    blend_res = timesfm_engine.blend_signals(
        omni_return_pct=knn_return,
        omni_direction=knn_dir,
        omni_confidence=knn_conf,
        tfm_forecast=fc_price,
        blend_weight=blend_weight,
    )

    # 5. Output dictionary
    output_payload = {
        "asset": clean_id,
        "as_of_date": str(df.index[-1])[:10],
        "entry_price": float(prices[-1]),
        "timesfm_forecast": fc_price,
        "timesfm_volatility": fc_vol,
        "timesfm_validation": blend_res,
    }

    # Save to dedicated bridge JSON file
    out_file = MATLAB_DATA_DIR / f"{clean_id}_timesfm_forecast.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)
    logger.info(f"Successfully exported TimesFM bridge output to {out_file}")

    # Update raw signal JSON if it exists
    if matlab_sig_file.exists() and raw_sig_data:
        try:
            raw_sig_data["timesfm_forecast"] = fc_price
            raw_sig_data["timesfm_volatility"] = fc_vol
            raw_sig_data["timesfm_validation"] = blend_res
            with open(matlab_sig_file, "w", encoding="utf-8") as f:
                json.dump(raw_sig_data, f)
            logger.info(f"Updated {matlab_sig_file} with TimesFM fields.")
        except Exception as e:
            logger.warning(f"Could not update {matlab_sig_file}: {e}")

    return output_payload


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "BTC"
    res = export_timesfm_for_asset(target)
    if res:
        print(f"TimesFM Bridge Complete for {target}:")
        print(f"  TimesFM Return: {res['timesfm_forecast']['predicted_return_pct']:+.2f}% [{res['timesfm_forecast']['predicted_direction']}]")
        print(f"  Blended 70/30:  {res['timesfm_validation']['blended_return_pct']:+.2f}% ({res['timesfm_validation']['agreement']})")
        if res.get("timesfm_volatility"):
            print(f"  Volatility 21d: {res['timesfm_volatility']['predicted_avg_volatility']}% ({res['timesfm_volatility']['regime_name']})")
    else:
        sys.exit(1)
