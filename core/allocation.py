"""
Portfolio-level capital allocation for the KNN trade signals.

Sizing each signal on its own (per-signal Kelly) ignores that BTC/ETH (or NVDA/GOOGL/SP500) tend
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

from core import trade_costs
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


def _evo_stop_loss_fraction(sig: Dict[str, Any], entry: float, sgn: float, sl: float) -> float:
    """Effective per-unit-notional stop risk for an evolved strategy trade (uses liquidation stop or unleveraged cap)."""
    if sl > 0 and entry > 0:
        dist = -sgn * (sl - entry) / entry
        if dist > 0:
            return dist
    ps = sig.get("position_size") or {}
    notional_pct = float(ps.get("notional_pct") or 0.0)
    loss_pct = abs(float(ps.get("loss_at_stop_pct") or 0.0))
    if notional_pct > 0 and loss_pct > 0:
        return loss_pct / notional_pct
    return 0.50


def _candidate_metrics(sig: Dict[str, Any], p_win: float, funding_pct: float) -> Optional[Dict[str, float]]:
    """Per-unit-notional payoff numbers for one signal, or None if the geometry is unusable."""
    try:
        entry = float(sig["entry_price"])
        tp = float(sig.get("take_profit") or 0.0)
        sl = float(sig.get("stop_loss") or 0.0)
    except (KeyError, TypeError, ValueError):
        return None
    if entry <= 0:
        return None
    direction = str(sig.get("direction", "")).upper()
    sgn = 1.0 if direction == "LONG" else -1.0 if direction == "SHORT" else 0.0
    if sgn == 0.0:
        return None
    if tp <= 0 or sl <= 0:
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
    existing: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    candidates: dicts with asset_id, entry_price, gain, loss, mu, sigma, sgn, p_win, edge_proven.
    existing:   exposure that is ALREADY open (numpy arrays over the m open positions): sgn, sigma, loss, w (notional
                / capital) and corr (n x m correlation with the candidates). It is not re-sized; it uses up part of the
                heat and margin budgets and adds correlated variance, so new positions can only take what is left.
    Returns weights (notional / capital) and diagnostics.
    """
    n = len(candidates)
    if n == 0 or capital <= 0 or leverage <= 0:
        return {"weights": [], "binding": [], "converged": True}
    heat_total = (heat_budget_pct if heat_budget_pct is not None else 3.0 * max_risk_pct) / 100.0
    per_trade = max_risk_pct / 100.0
    open_heat = float(np.dot(existing["loss"], existing["w"])) if existing else 0.0
    open_notional = float(np.sum(existing["w"])) if existing else 0.0
    heat = max(heat_total - open_heat, 0.0)
    margin_room = max(leverage * margin_utilisation - open_notional, 0.0)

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
    caps = np.minimum(caps, margin_room)  # never more than the margin budget left after the open positions

    kappa = max(kelly_fraction, 1e-6)

    # Covariance of each candidate with the (fixed) open book: sign-adjusted correlation x the two payoff sigmas.
    cross = np.zeros(n)
    if existing:
        cross = (np.asarray(existing["corr"]) * np.outer(sgn, np.asarray(existing["sgn"]))
                 * np.outer(sig, np.asarray(existing["sigma"]))) @ np.asarray(existing["w"])

    def neg_growth(w: np.ndarray) -> float:
        return float(-(mu @ w) + (w @ sigma_mat @ w + 2.0 * (cross @ w)) / (2 * kappa))

    def grad(w: np.ndarray) -> np.ndarray:
        return -mu + (sigma_mat @ w + cross) / kappa

    w0 = np.zeros(n)
    try:
        from scipy.optimize import minimize

        cons = [
            {"type": "ineq", "fun": lambda w: heat - float(loss @ w), "jac": lambda w: -loss},
            {"type": "ineq", "fun": lambda w: margin_room - float(w.sum()), "jac": lambda w: -np.ones(n)},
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
        scale = min(1.0, heat / h if h > 0 else 1.0, margin_room / m if m > 0 else 1.0)
        if scale < 1.0 - 1e-9:
            w = w * scale
    w = np.where(w * capital < 1.0, 0.0, w)  # drop dust (< $1 notional)

    binding: List[str] = []
    for i, c in enumerate(candidates):
        if caps[i] > 0 and w[i] >= caps[i] * 0.999:
            binding.append(f"{c['asset_id']}: per-trade risk cap")
    if float(loss @ w) >= heat * 0.999:
        binding.append("portfolio heat budget" + (" (part already used by open positions)" if open_heat > 0 else ""))
    if float(w.sum()) >= margin_room * 0.999:
        binding.append("margin limit")
    return {"weights": w.tolist(), "binding": binding, "converged": converged, "sigma": sigma_mat,
            "mu": mu, "loss": loss, "heat": heat, "open_heat": open_heat, "open_notional": open_notional}


def compute_risk_parity_weights(
    asset_ids: Sequence[str],
    data_dir: Optional[Path] = None,
    lookback: int = 63,
    apply_trend_filter: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """
    Computes Inverse-Volatility Risk Parity weights with an SMA200 trend filter.

    - Weight w_i is inversely proportional to trailing annualized volatility (lookback=63 days).
    - If apply_trend_filter=True, assets trading below their 200-day simple moving average
      have weight set to 0.0 (sitting in safe cash to avoid secular bear markets).
    """
    data_dir = Path(data_dir or MATLAB_DATA_DIR)
    vols: Dict[str, float] = {}
    above_sma: Dict[str, bool] = {}
    last_prices: Dict[str, float] = {}

    for aid in asset_ids:
        path = _asset_csv(aid, data_dir)
        vol = 0.30  # robust default (~1.9% daily vol)
        is_above = True
        price = 0.0
        if path is not None and path.exists():
            try:
                df = pd.read_csv(path)
                date_col = next((c for c in ("Date", "OpenTime", "date") if c in df.columns), df.columns[0])
                idx = parse_dates(df[date_col])
                s = pd.Series(df["Close"].astype(float).values, index=idx).dropna()
                s = s[~s.index.duplicated(keep="last")].sort_index()
                if len(s) >= 20:
                    price = float(s.iloc[-1])
                    ret = np.log(s).diff().dropna().tail(lookback)
                    if len(ret) >= 15:
                        vol = float(ret.std() * math.sqrt(252.0))
                    if len(s) >= 200:
                        sma200 = float(s.tail(200).mean())
                        is_above = price >= sma200
            except Exception as e:
                logger.warning(f"Risk parity input for {aid} failed ({e}); using defaults")
        vols[aid] = max(vol, 0.05)
        above_sma[aid] = is_above
        last_prices[aid] = price

    # Inverse volatility weights
    raw_weights: Dict[str, float] = {}
    for aid in asset_ids:
        active = (above_sma[aid] if apply_trend_filter else True)
        raw_weights[aid] = (1.0 / vols[aid]) if active else 0.0

    total_raw = sum(raw_weights.values())
    norm_weights: Dict[str, float] = {}
    for aid in asset_ids:
        norm_weights[aid] = (raw_weights[aid] / total_raw) if total_raw > 0 else 0.0

    out = {}
    for aid in asset_ids:
        out[aid] = {
            "volatility_annualized": round(vols[aid], 4),
            "above_sma200": above_sma[aid],
            "price": last_prices[aid],
            "raw_weight": raw_weights[aid],
            "normalized_weight": round(norm_weights[aid], 4),
        }
    return out


def optimize_risk_parity_allocation(
    candidates: List[Dict[str, Any]],
    capital: float,
    leverage: float,
    max_risk_pct: float = 2.0,
    heat_budget_pct: Optional[float] = None,
    margin_utilisation: float = 0.85,
    unproven_risk_scale: float = 0.35,
    data_dir: Optional[Path] = None,
    existing: Optional[Dict[str, Any]] = None,
    apply_trend_filter: bool = True,
) -> Dict[str, Any]:
    """
    Allocates capital across candidate signals using Inverse-Volatility Risk Parity
    with Macro Trend Governance (Close > SMA200).
    Respects per-trade risk caps, leverage margin utilization, and portfolio heat budgets.
    """
    n = len(candidates)
    if n == 0 or capital <= 0 or leverage <= 0:
        return {"weights": [], "binding": [], "converged": True}

    heat_total = (heat_budget_pct if heat_budget_pct is not None else 3.0 * max_risk_pct) / 100.0
    per_trade = max_risk_pct / 100.0
    open_heat = float(np.dot(existing["loss"], existing["w"])) if existing else 0.0
    open_notional = float(np.sum(existing["w"])) if existing else 0.0
    heat = max(heat_total - open_heat, 0.0)
    margin_room = max(leverage * margin_utilisation - open_notional, 0.0)

    asset_ids = [c["asset_id"] for c in candidates]
    rp_info = compute_risk_parity_weights(asset_ids, data_dir=data_dir, apply_trend_filter=apply_trend_filter)

    loss = np.array([c["loss"] for c in candidates])
    caps = np.array(
        [per_trade * (1.0 if c.get("edge_proven") else unproven_risk_scale) / c["loss"] for c in candidates]
    )
    caps = np.minimum(caps, margin_room)

    # Base target notional weights from risk parity
    target_weights = np.array([rp_info[c["asset_id"]]["normalized_weight"] for c in candidates])
    w = target_weights * min(margin_room, 1.0)
    w = np.minimum(w, caps)

    # Enforce heat and margin constraints
    for _ in range(3):
        h = float(loss @ w)
        m = float(w.sum())
        scale = min(1.0, heat / h if h > 0 else 1.0, margin_room / m if m > 0 else 1.0)
        if scale < 1.0 - 1e-9:
            w = w * scale

    w = np.where(w * capital < 1.0, 0.0, w)

    binding: List[str] = []
    for i, c in enumerate(candidates):
        if caps[i] > 0 and w[i] >= caps[i] * 0.999:
            binding.append(f"{c['asset_id']}: per-trade risk cap")
    if float(loss @ w) >= heat * 0.999:
        binding.append("portfolio heat budget" + (" (part already used by open positions)" if open_heat > 0 else ""))
    if float(w.sum()) >= margin_room * 0.999:
        binding.append("margin limit")

    return {
        "weights": w.tolist(),
        "binding": binding,
        "converged": True,
        "loss": loss,
        "heat": heat,
        "open_heat": open_heat,
        "open_notional": open_notional,
        "rp_info": rp_info,
    }


def _open_book(open_positions: List[Dict[str, Any]], capital: float) -> List[Dict[str, Any]]:
    """Open journal trades as fixed exposure: one entry per (asset, direction) with notional / capital and stop distance."""
    from core.journal import TradeJournal

    grouped: Dict[tuple, Dict[str, Any]] = {}
    for r in open_positions:
        d = str(r.get("direction") or "").upper()
        if d not in ("LONG", "SHORT") or capital <= 0:
            continue
        try:
            entry = float(r["entry_price"])
            sl = float(r.get("stop_loss") or 0.0)
            tp = float(r.get("take_profit") or 0.0)
        except (KeyError, TypeError, ValueError):
            continue
        if entry <= 0:
            continue
        sgn = 1.0 if d == "LONG" else -1.0
        if sl <= 0:
            if r.get("trade_module") != "evo":
                continue
            loss = _evo_stop_loss_fraction(r, entry, sgn, sl)
        else:
            loss = abs(entry - sl) / entry
        gain = abs(tp - entry) / entry if tp > 0 else loss
        w = float(TradeJournal._position_notional(r)) / capital
        key = (str(r.get("asset_id") or "").upper(), d)
        g = grouped.setdefault(key, {"asset_id": key[0], "direction": d, "sgn": sgn, "w": 0.0, "lw": 0.0,
                                     "gain": gain, "loss": loss})
        g["w"] += w
        g["lw"] += loss * w
    out = []
    for g in grouped.values():
        if g["w"] <= 0:
            continue
        loss = g["lw"] / g["w"]
        out.append({"asset_id": g["asset_id"], "sgn": g["sgn"], "w": g["w"], "loss": loss,
                    "sigma": 0.5 * (g["gain"] + loss)})  # binary payoff at p = 0.5: sqrt(p(1-p)) = 0.5
    return out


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
    open_positions: Optional[List[Dict[str, Any]]] = None,
    allocation_mode: str = "kelly",
) -> Dict[str, Any]:
    """
    signals:        {asset_id: signal dict from OmniKNNPipeline.load_matlab_signal}
    validations:    {asset_id: core.validation.validate_asset(...) result}
    open_positions: journal records of trades that are already open. They are not re-sized, but the risk they already
                    carry (stop-out loss, margin, correlation with the new candidates) is deducted from the budgets, so
                    running the allocation again the next day cannot hand out a fresh heat budget on top of them.
    allocation_mode: 'kelly' (default fractional-Kelly solver) or 'risk_parity' (inverse-volatility
                     allocation governed by Close > SMA200 macro trend filter).
    """
    funding_pct = daily_funding_pct * HORIZON_DAYS      # the crypto rate; other assets use their own, below
    cands: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    evo_new: List[Dict[str, Any]] = []
    for aid, sig in signals.items():
        direction = str(sig.get("direction", "")).upper()
        if direction not in ("LONG", "SHORT"):
            skipped.append({"asset_id": aid, "reason": f"{direction or 'no signal'}: nothing to allocate"})
            continue
        if sig.get("already_open"):
            skipped.append({"asset_id": aid, "reason": "position already open; not re-sized"})
            continue
        if sig.get("position_blocked"):
            skipped.append({"asset_id": aid, "reason": sig.get("governance_note") or "blocked by the position limits"})
            continue
        if sig.get("trade_module") == "evo":
            # The evolved strategy sizes its own trade (its share of the capital x its position, core/evo_strategy.sizing): it is
            # not re-sized here with the KNN's win rate and target. It is shown at that size and counts as fixed exposure.
            evo_new.append(sig)
            continue
        sizing = (validations.get(aid) or {}).get("sizing_inputs") or {"p_win": 0.50, "edge_proven": False, "source": "none"}
        inputs = direction_inputs(sizing, direction)
        meta = sig.get("meta_model") or {}
        if meta.get("validated"):
            # Pooled meta-model beat always-long out of sample: its calibrated P(up) is the better estimate.
            key = "p_win_long" if direction == "LONG" else "p_win_short"
            inputs = {**inputs, "p_win": min(max(float(meta[key]), 0.30), 0.65), "source": f"meta_model:{direction.lower()}"}
        # funding differs by asset class: scale the crypto rate passed in by this asset's rate relative to it (core/trade_costs.py)
        base_rate = trade_costs.get_costs()["daily_funding_pct"]
        asset_funding = funding_pct * (trade_costs.daily_funding_pct(aid) / base_rate) if base_rate > 0 else funding_pct
        m = _candidate_metrics(sig, float(inputs["p_win"]), asset_funding)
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
    book = _open_book(open_positions or [], capital)
    evo_book = _open_book(evo_new, capital)       # today's new strategy trades, at the strategy's own size
    book_all = book + evo_book
    all_ids = list(dict.fromkeys(ids + [b["asset_id"] for b in book_all]))
    corr_all = corr_fn(all_ids, data_dir=data_dir) if len(all_ids) > 1 else np.eye(max(len(all_ids), 1))
    pos = {a: i for i, a in enumerate(all_ids)}
    corr = corr_all[np.ix_([pos[a] for a in ids], [pos[a] for a in ids])] if ids else np.eye(1)
    existing = None
    if book_all and ids:
        existing = {
            "sgn": np.array([b["sgn"] for b in book_all]), "sigma": np.array([b["sigma"] for b in book_all]),
            "loss": np.array([b["loss"] for b in book_all]), "w": np.array([b["w"] for b in book_all]),
            "corr": corr_all[np.ix_([pos[a] for a in ids], [pos[b["asset_id"]] for b in book_all])],
        }

    mode_str = str(allocation_mode).lower().strip()
    if mode_str == "risk_parity":
        sol = optimize_risk_parity_allocation(
            cands, capital, leverage, max_risk_pct=max_risk_pct,
            heat_budget_pct=heat_budget_pct, data_dir=data_dir,
            existing=existing, apply_trend_filter=True
        )
    else:
        sol = optimize_allocation(cands, corr, capital, leverage, max_risk_pct, heat_budget_pct, kelly_fraction,
                                  existing=existing)
    open_heat_pct = sum(b["loss"] * b["w"] for b in book) * 100.0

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

    for sig in evo_new:
        from core.journal import TradeJournal
        ps = sig.get("position_size") or {}
        notional = float(TradeJournal._position_notional(sig))
        lev_e = float(ps.get("leverage") or 1.0)
        entry = float(sig.get("entry_price") or 0.0)
        risk_usd = abs(float(ps.get("loss_at_stop_pct") or 0.0)) / 100.0 * capital
        allocations.append({
            "asset_id": sig.get("asset_id"),
            "direction": str(sig.get("direction")).upper(),
            "notional_usd": round(notional, 2),
            "margin_usd": round(notional / lev_e, 2),
            "units": round(notional / entry, 6) if entry > 0 else None,
            "pct_of_capital": round(notional / lev_e / capital * 100, 2) if capital else 0.0,
            "risk_usd": round(risk_usd, 2),
            "risk_pct": round(risk_usd / capital * 100, 2) if capital else 0.0,
            "p_win_used": None,
            "p_win_source": "evolved strategy's own size",
            "sized_by": "evo",
            "leverage": lev_e,
            "edge_proven": True,
            "risk_reward": None,
            "expected_return_usd": 0.0,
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
    open_book_out = [
        {
            "asset_id": b["asset_id"],
            "direction": "LONG" if b["sgn"] > 0 else "SHORT",
            "notional_usd": round(b["w"] * capital, 2),
            "margin_usd": round(b["w"] * capital / leverage, 2),
            "risk_usd": round(b["loss"] * b["w"] * capital, 2),
            "risk_pct": round(b["loss"] * b["w"] * 100.0, 2),
        }
        for b in book
    ]
    return {
        "capital": capital,
        "leverage": leverage,
        "kelly_fraction": kelly_fraction,
        "allocations": sorted(allocations, key=lambda a: -a["margin_usd"]),
        "open_book": open_book_out,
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
            "open_positions": len(book),
            "open_notional_usd": round(sum(b["w"] for b in book) * capital, 2),
            "open_heat_usd": round(open_heat_pct / 100.0 * capital, 2),
            "open_heat_pct": round(open_heat_pct, 2),
            "open_margin_usd": round(sum(b["w"] for b in book) * capital / leverage, 2),
            "allocation_mode": mode_str,
            "binding_constraints": sol.get("binding", []),
            "optimizer_converged": sol.get("converged", True),
        },
        "assumptions": (
            "Win probabilities are per direction, from the accuracy on the asset's HELD-OUT years (MATLAB's own calls on "
            "the validation + test years of its year permutation) shrunk toward the asset's base rate for that direction. Where the model does not beat that "
            "base rate with 95% confidence, the position is capped at a small probe size. "
            "Assets on the evolved strategy keep the strategy's own size (its share of the capital x its position) and are not "
            "re-sized here; the KNN trades are sized around them. "
            "Sizes are an aid, not advice; the stop is never tightened to fit the size."
        ),
    }
