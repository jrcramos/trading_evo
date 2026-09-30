"""
Portfolio-level capital allocation for the KNN trade signals.

Sizing each signal on its own (per-signal Kelly) ignores that BTC/ETH/MSTR (or NVDA/GOOGL/SP500) tend
to lose together, so several "small" bets add up to one large, hidden one. This module sizes every
active signal jointly:

    maximise   mu.w - (1 / (2*kappa)) * w' Sigma w        (fractional-Kelly log-growth approximation)
    subject to w_i * stop_i      <= per-trade risk cap    (unproven edges get a reduced cap)
               sum_i w_i * stop_i <= portfolio heat budget (total capital lost if EVERY stop is hit)
               sum_i w_i / lev    <= usable margin
               w_i >= 0

`w_i` is notional as a fraction of capital. `mu_i` is the funding-adjusted expected return per unit of
notional over the horizon using the direction-specific WALK-FORWARD win probability from core.validation
(shrunk toward how often the market moved that way anyway; never the raw backtest accuracy), so shorts
against an asset's drift get little or nothing. `Sigma` uses each trade's binary-payoff variance and the
realised correlation between the assets, sign-flipped for shorts, so opposite-direction positions in
correlated assets correctly hedge each other.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from core.timesfm_backtest import parse_dates
from core.validation import direction_inputs

logger = logging.getLogger("OmniKNN-Allocation")

MATLAB_DATA_DIR = Path(__file__).resolve().parent.parent / "matlab_engine" / "data"
HORIZON_DAYS = 21


def _asset_csv(asset_id: str, data_dir: Path) -> Optional[Path]:
    aid = asset_id.strip().upper()
    # BTC: same file the MATLAB engine uses (BTCUSDT first), matching core.timesfm_backtest.load_closes
    for name in ("BTCUSDT_1d.csv" if aid == "BTC" else "", f"{aid}_1d.csv"):
        if name and (data_dir / name).exists():
            return data_dir / name
    return None


def correlation_matrix(
    asset_ids: Sequence[str],
    data_dir: Optional[Path] = None,
    lookback: int = 500,
    shrink: float = 0.2,
) -> np.ndarray:
    """
    Pairwise correlation of daily log returns over the last `lookback` common days, shrunk toward the
    identity (so a noisy sample never claims a near-perfect hedge) and repaired to be positive
    definite. Assets without price data are treated as uncorrelated with everything.
    """
    data_dir = Path(data_dir or MATLAB_DATA_DIR)
    series: Dict[str, pd.Series] = {}
    for aid in asset_ids:
        path = _asset_csv(aid, data_dir)
        if path is None:
            continue
        try:
            df = pd.read_csv(path)
            date_col = next((c for c in ("Date", "OpenTime", "date") if c in df.columns), df.columns[0])
            idx = parse_dates(df[date_col])
            s = pd.Series(df["Close"].astype(float).values, index=idx).dropna()
            s = s[~s.index.duplicated(keep="last")].sort_index()
            series[aid] = np.log(s).diff().dropna()
        except Exception as e:  # unreadable file -> uncorrelated, but say so
            logger.warning(f"Correlation input for {aid} unreadable ({e}); treating as uncorrelated")
    n = len(asset_ids)
    corr = np.eye(n)
    if len(series) >= 2:
        rets = pd.concat(series, axis=1, join="inner").tail(lookback)
        if len(rets) >= 60:
            c = rets.corr().values
            names = list(series.keys())
            for a, ai in enumerate(names):
                for b, bi in enumerate(names):
                    if ai != bi and not math.isnan(c[a, b]):
                        i, j = asset_ids.index(ai), asset_ids.index(bi)
                        corr[i, j] = (1.0 - shrink) * c[a, b]
    # Make positive definite (clip tiny/negative eigenvalues).
    vals, vecs = np.linalg.eigh((corr + corr.T) / 2)
    vals = np.clip(vals, 1e-3, None)
    fixed = vecs @ np.diag(vals) @ vecs.T
    d = np.sqrt(np.diag(fixed))
    return fixed / np.outer(d, d)


def _candidate_metrics(sig: Dict[str, Any], p_win: float, funding_pct: float) -> Optional[Dict[str, float]]:
    """Per-unit-notional payoff numbers for one signal, or None if the geometry is unusable."""
    try:
        entry = float(sig["entry_price"])
        tp = float(sig["take_profit"])
        sl = float(sig["stop_loss"])
    except (KeyError, TypeError, ValueError):
        return None
    if entry <= 0 or tp <= 0 or sl <= 0:
        return None
    direction = str(sig.get("direction", "")).upper()
    sgn = 1.0 if direction == "LONG" else -1.0 if direction == "SHORT" else 0.0
    if sgn == 0.0:
        return None
    gain = sgn * (tp - entry) / entry
    loss = -sgn * (sl - entry) / entry  # stop distance as a positive fraction (<= 0 means wrong side)
    if gain <= 0 or loss <= 0:
        return None
    f = funding_pct / 100.0 * (1 if direction == "LONG" else -1)  # longs pay, shorts receive
    mu = p_win * (gain - f) - (1 - p_win) * (loss + f)
    sigma = math.sqrt(max(p_win * (1 - p_win), 1e-4)) * (gain + loss)
    return {"sgn": sgn, "gain": gain, "loss": loss, "mu": mu, "sigma": sigma, "rr": gain / loss}


def optimize_allocation(
    candidates: List[Dict[str, Any]],
    corr: np.ndarray,
    capital: float,
    leverage: float,
    max_risk_pct: float = 2.0,
    heat_budget_pct: Optional[float] = None,
    kelly_fraction: float = 0.5,
    margin_utilisation: float = 0.85,
    unproven_risk_scale: float = 0.35,
) -> Dict[str, Any]:
    """
    candidates: dicts with asset_id, entry_price, gain, loss, mu, sigma, sgn, p_win, edge_proven.
    Returns weights (notional / capital) and diagnostics.
    """
    n = len(candidates)
    if n == 0 or capital <= 0 or leverage <= 0:
        return {"weights": [], "binding": [], "converged": True}
    heat = (heat_budget_pct if heat_budget_pct is not None else 3.0 * max_risk_pct) / 100.0
    per_trade = max_risk_pct / 100.0

    mu = np.array([c["mu"] for c in candidates])
    sig = np.array([c["sigma"] for c in candidates])
    sgn = np.array([c["sgn"] for c in candidates])
    loss = np.array([c["loss"] for c in candidates])
    # Sign-adjusted correlation: two shorts in correlated assets are correlated; long+short hedge.
    sigma_mat = (corr * np.outer(sgn, sgn)) * np.outer(sig, sig)
    sigma_mat = (sigma_mat + sigma_mat.T) / 2 + np.eye(n) * 1e-9

    caps = np.array(
        [per_trade * (1.0 if c.get("edge_proven") else unproven_risk_scale) / c["loss"] for c in candidates]
    )
    caps = np.minimum(caps, leverage * margin_utilisation)  # never more than the whole margin budget

    kappa = max(kelly_fraction, 1e-6)

    def neg_growth(w: np.ndarray) -> float:
        return float(-(mu @ w) + (w @ sigma_mat @ w) / (2 * kappa))

    def grad(w: np.ndarray) -> np.ndarray:
        return -mu + (sigma_mat @ w) / kappa

    w0 = np.zeros(n)
    try:
        from scipy.optimize import minimize

        cons = [
            {"type": "ineq", "fun": lambda w: heat - float(loss @ w), "jac": lambda w: -loss},
            {"type": "ineq", "fun": lambda w: leverage * margin_utilisation - float(w.sum()), "jac": lambda w: -np.ones(n)},
        ]
        res = minimize(neg_growth, w0, jac=grad, bounds=[(0.0, float(b)) for b in caps], constraints=cons, method="SLSQP",
                       options={"maxiter": 200, "ftol": 1e-12})
        w = np.clip(res.x, 0.0, caps)
        converged = bool(res.success)
    except Exception as e:  # scipy missing/failed -> conservative closed-form fallback
        logger.warning(f"SLSQP allocation failed ({e}); using capped diagonal Kelly")
        w = np.clip(kappa * mu / np.maximum(np.diag(sigma_mat), 1e-9), 0.0, caps)
        converged = False

    # Hard feasibility repair (numerical slop): scale down until every constraint holds.
    for _ in range(3):
        h = float(loss @ w)
        m = float(w.sum())
        scale = min(1.0, heat / h if h > 0 else 1.0, leverage * margin_utilisation / m if m > 0 else 1.0)
        if scale < 1.0 - 1e-9:
            w = w * scale
    w = np.where(w * capital < 1.0, 0.0, w)  # drop dust (< $1 notional)

    binding: List[str] = []
    for i, c in enumerate(candidates):
        if caps[i] > 0 and w[i] >= caps[i] * 0.999:
            binding.append(f"{c['asset_id']}: per-trade risk cap")
    if float(loss @ w) >= heat * 0.999:
        binding.append("portfolio heat budget")
    if float(w.sum()) >= leverage * margin_utilisation * 0.999:
        binding.append("margin limit")
    return {"weights": w.tolist(), "binding": binding, "converged": converged, "sigma": sigma_mat,
            "mu": mu, "loss": loss, "heat": heat}


def build_allocation(
    signals: Dict[str, Dict[str, Any]],
    validations: Dict[str, Dict[str, Any]],
    capital: float,
    leverage: float,
    max_risk_pct: float = 2.0,
    daily_funding_pct: float = 0.03,
    heat_budget_pct: Optional[float] = None,
    kelly_fraction: float = 0.5,
    data_dir: Optional[Path] = None,
    corr_fn: Callable[..., np.ndarray] = correlation_matrix,
) -> Dict[str, Any]:
    """
    signals:     {asset_id: signal dict from OmniKNNPipeline.load_matlab_signal}
    validations: {asset_id: core.validation.validate_asset(...) result}
    """
    funding_pct = daily_funding_pct * HORIZON_DAYS
    cands: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    for aid, sig in signals.items():
        direction = str(sig.get("direction", "")).upper()
        if direction not in ("LONG", "SHORT"):
            skipped.append({"asset_id": aid, "reason": f"{direction or 'no signal'}: nothing to allocate"})
            continue
        if sig.get("already_open"):
            skipped.append({"asset_id": aid, "reason": "position already open; not re-sized"})
            continue
        sizing = (validations.get(aid) or {}).get("sizing_inputs") or {"p_win": 0.50, "edge_proven": False, "source": "none"}
        inputs = direction_inputs(sizing, direction)
        meta = sig.get("meta_model") or {}
        if meta.get("validated"):
            # Pooled meta-model beat always-long out of sample: its calibrated P(up) is the better estimate.
            key = "p_win_long" if direction == "LONG" else "p_win_short"
            inputs = {**inputs, "p_win": min(max(float(meta[key]), 0.30), 0.65), "source": f"meta_model:{direction.lower()}"}
        m = _candidate_metrics(sig, float(inputs["p_win"]), funding_pct)
        if m is None:
            skipped.append({"asset_id": aid, "reason": "incomplete trade levels"})
            continue
        if m["mu"] <= 0:
            skipped.append({"asset_id": aid, "reason": f"negative expected value at p_win={inputs['p_win']:.0%} (R:R 1:{m['rr']:.2f})"})
            continue
        cands.append({"asset_id": aid, "entry_price": float(sig["entry_price"]), "p_win": float(inputs["p_win"]),
                      "edge_proven": bool(inputs.get("edge_proven")), "p_source": inputs.get("source"),
                      "direction": direction, **m})

    ids = [c["asset_id"] for c in cands]
    corr = corr_fn(ids, data_dir=data_dir) if len(ids) > 1 else np.eye(max(len(ids), 1))
    sol = optimize_allocation(cands, corr, capital, leverage, max_risk_pct, heat_budget_pct, kelly_fraction)

    allocations: List[Dict[str, Any]] = []
    w = sol["weights"]
    for i, c in enumerate(cands):
        notional = w[i] * capital if w else 0.0
        if notional <= 0:
            skipped.append({"asset_id": c["asset_id"], "reason": "optimizer allocated nothing (correlation/heat limits)"})
            continue
        margin = notional / leverage
        risk_usd = notional * c["loss"]
        allocations.append({
            "asset_id": c["asset_id"],
            "direction": c["direction"],
            "notional_usd": round(notional, 2),
            "margin_usd": round(margin, 2),
            "units": round(notional / c["entry_price"], 6),
            "pct_of_capital": round(margin / capital * 100, 2),
            "risk_usd": round(risk_usd, 2),
            "risk_pct": round(risk_usd / capital * 100, 2),
            "p_win_used": round(c["p_win"], 3),
            "p_win_source": c["p_source"],
            "edge_proven": c["edge_proven"],
            "risk_reward": round(c["rr"], 2),
            "expected_return_usd": round(notional * c["mu"], 2),
        })

    total_notional = sum(a["notional_usd"] for a in allocations)
    total_margin = sum(a["margin_usd"] for a in allocations)
    heat_usd = sum(a["risk_usd"] for a in allocations)
    exp_ret = sum(a["expected_return_usd"] for a in allocations)
    port_sd = 0.0
    if allocations and "sigma" in sol:
        wv = np.array(sol["weights"])
        port_sd = float(math.sqrt(max(wv @ sol["sigma"] @ wv, 0.0))) * capital
    # What summing independent per-signal sizes would have risked, to show the correlation haircut.
    naive_heat = sum(
        min(max_risk_pct / 100 * (1.0 if c["edge_proven"] else 0.35), 1.0) * capital for c in cands
    )
    return {
        "capital": capital,
        "leverage": leverage,
        "kelly_fraction": kelly_fraction,
        "allocations": sorted(allocations, key=lambda a: -a["margin_usd"]),
        "skipped": skipped,
        "summary": {
            "total_notional_usd": round(total_notional, 2),
            "total_margin_usd": round(total_margin, 2),
            "cash_reserve_usd": round(capital - total_margin, 2),
            "portfolio_heat_usd": round(heat_usd, 2),
            "portfolio_heat_pct": round(heat_usd / capital * 100, 2) if capital else 0.0,
            "expected_return_usd_21d": round(exp_ret, 2),
            "expected_return_pct_21d": round(exp_ret / capital * 100, 2) if capital else 0.0,
            "return_stdev_usd_21d": round(port_sd, 2),
            "independent_sizing_heat_usd": round(naive_heat, 2),
            "binding_constraints": sol.get("binding", []),
            "optimizer_converged": sol.get("converged", True),
        },
        "assumptions": (
            "Win probabilities are per direction, from WALK-FORWARD accuracy (thresholds re-tuned before each "
            "cutoff) shrunk toward the asset's base rate for that direction. Where the model does not beat that "
            "base rate with 95% confidence, the position is capped at a small probe size. "
            "Sizes are an aid, not advice; the stop is never tightened to fit the size."
        ),
    }
