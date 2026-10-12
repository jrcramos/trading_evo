"""Trend-aligned position sizing (2026-10-12, user decision).

The margin of a call is multiplied by `trend_size_up` (default 1.5) when the call goes WITH the 200-day trend (LONG with the last closed
daily close above its 200-day average, SHORT below it) and by `trend_size_down` (default 0.5) when it goes AGAINST it. The calls, stops
and take-profits do not change, only the size. trade_signal.m does this on every card; this module repeats the rule for signal files
written before it existed (core/pipeline.py::_position_size).

Evidence (scratch/papers_2026-10-12, battery.py H5 and dial_test.py): one of 58 variants tried on the app's calls, so it was picked from a
large search and has no fresh hold-out; the forward ledger is the real test. Replay 2020-26: pooled log growth 10.2 vs 5.9; one account
from $1,000 at 30% / 10% margin: $73k vs $20k, max drawdown -47% vs -52%, MAR 1.88 vs 1.08.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "matlab_engine" / "data"
WINDOW = 200


def trend_side(asset: str, data_dir: Optional[Path] = None, today: Optional[str] = None) -> Dict[str, Any]:
    """Side of the last CLOSED daily close vs its 200-day average (a bar dated today UTC is still forming and is left out)."""
    data_dir = Path(data_dir or DATA_DIR)
    asset = asset.upper()
    f = data_dir / ("BTCUSDT_1d.csv" if asset in ("BTC", "BTCUSDT") and (data_dir / "BTCUSDT_1d.csv").exists() else f"{'BTC' if asset == 'BTCUSDT' else asset}_1d.csv")
    out = {"side": 0, "dist_pct": None, "sma": None, "close": None, "date": None}
    try:
        px = pd.read_csv(f, usecols=["Date", "Close"])
        px["d"] = px["Date"].astype(str).str[:10]
        px = px.dropna(subset=["Close"]).drop_duplicates("d", keep="last")
        today = today or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        px = px[(px["d"] < today) & (px["Close"] > 0)]
        if len(px) < WINDOW:
            return out
        c = px["Close"].to_numpy(float)
        sma = float(c[-WINDOW:].mean())
        out.update(side=int(np.sign(np.log(c[-1] / sma))), dist_pct=round((c[-1] / sma - 1) * 100, 2), sma=sma, close=float(c[-1]),
                   date=str(px["d"].iloc[-1]))
    except Exception:
        pass
    return out


def multiplier(direction: str, side: int, up: float = 1.5, down: float = 0.5) -> float:
    d = 1 if str(direction).upper() == "LONG" else -1 if str(direction).upper() == "SHORT" else 0
    if d == 0 or side == 0:
        return 1.0
    return float(up) if d * side > 0 else float(down)


def label(direction: str, ts: Dict[str, Any], mult: float) -> str:
    if not ts.get("side"):
        return "trend unknown (fewer than 200 closed daily bars): base size"
    with_trend = (1 if str(direction).upper() == "LONG" else -1) * ts["side"] > 0
    return (f"{str(direction).upper()} {'above' if ts['side'] > 0 else 'below'} its 200-day average ({ts['dist_pct']:+.1f}%): "
            f"{'WITH' if with_trend else 'AGAINST'} the trend, margin x{mult:g}")
