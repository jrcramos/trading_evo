"""
Plain-language explanation of each asset's evolved strategy, for the "Evolved Strategies" tab (user 2026-12-03: "there should be a
tab that clearly shows each evolutionary algo trained for each asset and what it does and how it works ... i have no clue how long
short are decided").

Everything here is read from the strategy file (models/evo/<ASSET>.json) and the latest reading
(matlab_engine/data/<ASSET>_evo_signal.json); nothing is fitted or recomputed. The input names are those of
matlab_engine/make_inputs.m, the Fibonacci readings (scripts/research/evo/prep_evo_data.py) and core/evo_extra_inputs.py.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import numpy as np

# (regex on the input name, family, what it measures). First match wins; N in the text is replaced by the number(s) in the name.
_RULES = [
    (r"^ast_", "Astrology", "planet / moon position, speed or aspect (astronomical tables)"),
    (r"^cal_", "Calendar", "calendar effect (day of week / month, holidays, month end, US presidential cycle)"),
    (r"^xm_", "Other markets", "another market's daily return or trend (BTC, S&P 500, gold, oil, EUR/USD, US 10-year yield)"),
    (r"^fib", "Fibonacci", "position inside the latest Fibonacci drawing, distance to its next levels, and its failed-break signal"),
    (r"^Macro_", "Macro", "macro series (dollar index, oil, real yields, 10-year yield, yield curve, yearly / monthly macro trend)"),
    (r"^(EMA_Dist|ALMA_Dist|FRAMA_Dist|SuperSmoother|True_VWMA_Dist|BB_Dist|Donchian_Pos|MeanRev_Z)", "Price vs average",
     "how far the close is from its moving average / band over N bars (above = positive)"),
    (r"^(EMA_Slope|DEMA_Slope|TEMA_Slope|HMA_Slope|KAMA_Slope|EMA_Cross|EMA_Accel|Trend_Coherence|KEA|Regime_Persistence|T2Max|T2Min)",
     "Trend", "direction and steadiness of the trend (slope / cross of moving averages, bars since a high or low)"),
    (r"^(RSI|Stoch|MACD|PPO|TSI|Fisher|Coppock|Momentum_Acceleration|Price_Speed|Mom_Sharpe|AC_Mom|UpDays_Ratio|Vol_Weighted_RSI|"
     r"Vol_Weighted_MACD)", "Momentum", "speed of recent moves (RSI, MACD, rate of change over N bars)"),
    (r"^(NATR|ATR_Ratio|Vol_Compression|GARCH|IQR_Vol|Ulcer|Drawdown|Vol_Asymmetry|RSI_Vol|Return_Kurtosis|Return_Skewness)",
     "Volatility & risk", "size of daily swings, squeeze / expansion of the range, depth of the fall from the high"),
    (r"^(OBV|PVT|CMF|MFI|Chaikin|Force_Index|RVOL|Vol_Surge|Vol_Surprise|Vol_Flow|VWMA_vol|Vol_EMA_Ratio|ER_Flow|Price_Vol)",
     "Volume & flow", "trading volume and money flow (on-balance volume, Chaikin, money-flow index, volume surges)"),
    (r"^(FFT|Dominant_Cycle|Hurst|DFA|Entropy|SampEn|Autocorr|Efficiency_Ratio|Choppiness)", "Cycles & structure",
     "how trending vs choppy the series is (cycles, Hurst / DFA persistence, entropy, efficiency ratio)"),
]
FAMILIES = ["Price vs average", "Trend", "Momentum", "Volatility & risk", "Volume & flow", "Cycles & structure", "Macro",
            "Fibonacci", "Other markets", "Calendar", "Astrology", "Other"]


def family_of(name: str) -> str:
    for rx, fam, _ in _RULES:
        if re.match(rx, name):
            return fam
    return "Other"


def describe(name: str) -> str:
    for rx, _fam, text in _RULES:
        if re.match(rx, name):
            nums = re.findall(r"\d+", name)
            return text.replace("N bars", f"{'/'.join(nums)} bars") if nums else text.replace(" over N bars", "")
    return "price signal from make_inputs.m"


def _members(strategy: Dict[str, Any]) -> List[Dict[str, Any]]:
    return strategy.get("members") or [strategy]


def _weights(m: Dict[str, Any]) -> np.ndarray:
    """One number per input: an evolved member's weight; a network member's average effect, the mean slope of its raw score on each
    input over the train years (stored with it by scripts/research/nn/retrain_nn.py), scaled like a weight (x sqrt(inputs))."""
    if "net" in m:
        e = np.asarray(m.get("effect") or np.zeros(len(m["net"]["W1"])), float)
        return e * np.sqrt(len(e))
    return np.asarray(m["w"], float)


def structure(strategy: Dict[str, Any], top: int = 12) -> Dict[str, Any]:
    """What the strategy looks at and how hard it reacts, from its numbers alone (no prices needed)."""
    names = list(strategy["feature_names"])
    good = np.asarray(strategy["good"], bool)
    W = np.array([_weights(m) for m in _members(strategy)])
    w = W.mean(axis=0)                     # the members' average weight per input (the strategy trades their average)
    tot = float(np.abs(w).sum()) or 1.0
    order = np.argsort(-np.abs(w))
    fam: Dict[str, float] = {}
    for i, nm in enumerate(names):
        fam[family_of(nm)] = fam.get(family_of(nm), 0.0) + abs(float(w[i])) / tot * 100.0
    # members agree on an input's side when most of them give it the same sign
    agree = (np.sign(W) == np.sign(w)).mean(axis=0) * 100.0
    ms = _members(strategy)
    rng = lambda k: [round(float(min(m[k] for m in ms)), 4), round(float(max(m[k] for m in ms)), 4)]  # noqa: E731
    smooth = [float(m["smoothing"]) for m in ms]
    from core.evo_strategy import is_network, member_baseline
    net = is_network(strategy)
    lean = [member_baseline(m) for m in ms]
    hidden = sorted({len(m["net"]["b1"]) for m in ms if "net" in m})
    half_life = [round(float(np.log(0.5) / np.log(a)), 1) if 0 < a < 1 else 0.0 for a in smooth]
    return {
        "n_inputs": len(names), "n_used": int(good.sum()), "n_members": len(ms),
        "emax": float(strategy["emax"]), "lev": float(strategy["lev"]),
        "max_position": round(float(strategy["emax"]) * float(strategy["lev"]), 3),
        "max_leverage": float(strategy.get("max_leverage") or 0.0),
        "kind": strategy.get("kind") or ("network" if net else "evolved"), "hidden_units": hidden, "candidate": strategy.get("candidate"),
        "bias": [round(min(lean), 4), round(max(lean), 4)], "dead_band": rng("dead_band"), "gain": rng("gain"), "smoothing": rng("smoothing"),
        "half_life_bars": [min(half_life), max(half_life)],
        "families": [{"family": f, "share_pct": round(fam.get(f, 0.0), 1)} for f in FAMILIES if fam.get(f, 0.0) > 0.05],
        "top_inputs": [{"input": names[i], "family": family_of(names[i]), "what": describe(names[i]),
                        "weight": round(float(w[i]), 4), "share_pct": round(abs(float(w[i])) / tot * 100.0, 2),
                        "members_agree_pct": round(float(agree[i]), 0),
                        "effect": "higher value pushes LONG" if w[i] > 0 else "higher value pushes SHORT"} for i in order[:top]],
    }


def explain(asset: str) -> Optional[Dict[str, Any]]:
    from core import evo_strategy
    a = asset.strip().upper()
    st = evo_strategy.load_strategy(a)
    if not st or "feature_names" not in st:
        return None
    r = evo_strategy.reading(a) or {}
    note = None
    if r and not evo_strategy.reading_is_current(a, r, st):
        # the saved reading is the strategy's before the last Retrain: not this file's position, history or drivers
        note = (f"The saved reading ({r.get('bar_date')}) was made by the strategy this asset had before its last Retrain; "
                "run the asset to read the new one.")
        r = {}
    d = r.get("drivers") if isinstance(r.get("drivers"), dict) else None
    if d is None and r and (evo_strategy.FEATURE_DIR / f"{a}_features.mat").exists():
        # a reading saved before the drivers were stored: work them out from the features the last run exported (read-only)
        try:
            c = evo_strategy.compute(a)
            if c.get("bar_date") == r.get("bar_date"):
                d = c.get("drivers")
        except Exception:
            d = None
    if d:
        d = {**d, "top": [{**x, "what": describe(x["input"])} for x in (d.get("top") or [])]}
    return {
        "asset": a, "created": st.get("created"), "strategy_id": evo_strategy.strategy_id(st),
        "passes_fair_bar": bool(st.get("passes_fair_bar", True)), "input_groups": st.get("input_groups") or [],
        "stats": st.get("stats"), "structure": structure(st),
        "reading": {k: r.get(k) for k in ("bar_date", "direction", "position", "previous_position", "score", "since",
                                          "bars_in_side", "computed_at")} if r else None,
        "history": r.get("history"), "drivers": d, "reading_note": note,
    }


_CACHE: Dict[str, Any] = {}


def explain_all() -> List[Dict[str, Any]]:
    """explain() of every asset with a strategy file, rebuilt only when a strategy or reading file changed."""
    from core import app_settings, evo_strategy
    s = app_settings.load()
    on = set(evo_strategy.enabled_assets(s))
    out = []
    for a in evo_strategy.available_assets():
        files = [evo_strategy.strategy_path(a), evo_strategy.signal_path(a)]
        stamp = tuple(f.stat().st_mtime_ns if f.exists() else 0 for f in files)
        hit = _CACHE.get(a)
        if not hit or hit[0] != stamp:
            hit = (stamp, explain(a))
            _CACHE[a] = hit
        if hit[1]:
            out.append({**hit[1], "on_module": a in on, "traded": app_settings.is_traded(a, s)})
    return out
