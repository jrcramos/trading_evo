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


def chance_constrained_sizing(
    trajectories: np.ndarray,
    direction: str,
    leverage: float = 4.0,
    base_margin: float = 0.30,
    dd_limit: float = 0.05,
    alpha_risk: float = 0.10,
) -> Dict[str, Any]:
    """
    Computes chance-constrained drawdown-budgeted margin size (Alejandra Peña-Ordieres, MathWorks Finance Conference 2026).
    Enforces that P(intra-trade analog drawdown > dd_limit) <= alpha_risk.
    """
    trajs = np.array(trajectories, dtype=float)
    if trajs.ndim != 2 or trajs.shape[1] == 0:
        return {"margin": base_margin, "constrained": False, "reason": "insufficient analog paths"}

    if trajs.shape[0] < trajs.shape[1]:
        H_steps, K = trajs.shape
    else:
        trajs = trajs.T
        H_steps, K = trajs.shape

    d = 1 if str(direction).upper() == "LONG" else -1 if str(direction).upper() == "SHORT" else 0
    if d == 0:
        return {"margin": 0.0, "constrained": False, "reason": "neutral/abstain"}

    path_returns = d * trajs
    min_excursions = np.min(path_returns, axis=0) # [K]
    adverse = -np.minimum(min_excursions, 0.0) * float(leverage)
    worst_acceptable_adverse = float(np.quantile(adverse, 1.0 - alpha_risk))

    if worst_acceptable_adverse <= 1e-4:
        return {"margin": base_margin, "constrained": False, "worst_adverse_pct": 0.0}

    m_star = float(dd_limit / worst_acceptable_adverse)
    clamped = float(np.clip(m_star, 0.02, base_margin * 1.5))
    is_constrained = clamped < base_margin

    return {
        "margin": round(clamped, 4),
        "constrained": is_constrained,
        "worst_adverse_pct": round(worst_acceptable_adverse * 100.0, 2),
        "dd_limit_pct": round(dd_limit * 100.0, 1),
        "alpha_risk": alpha_risk,
        "note": f"CC-Drawdown: {clamped*100:.1f}% margin (worst adverse {worst_acceptable_adverse*100:.1f}%)" if is_constrained else "CC-Drawdown within budget",
    }


def bayesian_drift_posterior(
    k_up: int,
    total_votes: int,
    historical_base_rate: float = 0.55,
    prior_weight: float = 15.0,
    long_threshold: float = 0.52,
    short_threshold: float = 0.44,
) -> Dict[str, Any]:
    """
    Computes Beta-Binomial conjugate posterior probability of upward forward return.
    Eliminates low-conviction counter-trend trades by forcing shorts to overcome the structural drift prior.
    """
    base_rate = float(np.clip(historical_base_rate, 0.35, 0.75))
    alpha0 = prior_weight * base_rate
    beta0 = prior_weight * (1.0 - base_rate)

    denom = total_votes + prior_weight
    p_up_post = (k_up + alpha0) / max(denom, 1e-6)

    if p_up_post >= long_threshold:
        action = "LONG"
    elif p_up_post <= short_threshold:
        action = "SHORT"
    else:
        action = "FLAT"

    return {
        "p_up_post": round(float(p_up_post), 4),
        "action": action,
        "k_up": int(k_up),
        "total_votes": int(total_votes),
        "raw_consensus": round(k_up / max(total_votes, 1), 4),
        "base_rate": round(base_rate, 4),
        "prior_weight": prior_weight,
    }


def minnesota_volatility_shrinkage(
    analog_sigma: float,
    historical_baseline_sigma: float,
    prior_weight: float = 0.35,
) -> float:
    """
    Applies Doan-Litterman-Sims (Minnesota) style prior shrinkage to analog trajectory dispersion.
    Pulls erratic analog dispersion toward unconditional long-term historical volatility.
    """
    w = float(np.clip(prior_weight, 0.0, 1.0))
    s_analog2 = max(float(analog_sigma) ** 2, 1e-8)
    s_prior2 = max(float(historical_baseline_sigma) ** 2, 1e-8)
    shrunk_sigma = np.sqrt((1.0 - w) * s_analog2 + w * s_prior2)
    return float(shrunk_sigma)


def empirical_bayes_shrinkage(
    asset_win_rate: float,
    asset_trades_count: int,
    cross_asset_mean_win_rate: float = 0.56,
    cross_asset_variance: float = 0.008,
) -> Dict[str, Any]:
    """
    Empirical Bayes (James-Stein) shrinkage of asset-specific win rate toward cross-asset ensemble grand mean.
    Prevents over-leveraging on small-sample hot streaks and premature shutdown on cold streaks.
    """
    p_hat = float(np.clip(asset_win_rate, 0.01, 0.99))
    n = max(int(asset_trades_count), 1)
    
    # Within-asset binomial variance of proportion
    s2_i = (p_hat * (1.0 - p_hat)) / n
    tau2 = max(0.0005, float(cross_asset_variance))
    
    shrinkage_b = s2_i / (s2_i + tau2)
    shrinkage_b = float(np.clip(shrinkage_b, 0.05, 0.90))
    
    shrunk_p = (1.0 - shrinkage_b) * p_hat + shrinkage_b * cross_asset_mean_win_rate
    
    return {
        "shrunk_win_rate": round(float(shrunk_p), 4),
        "raw_win_rate": round(p_hat, 4),
        "shrinkage_factor": round(shrinkage_b, 4),
        "grand_mean": round(float(cross_asset_mean_win_rate), 4),
        "sample_size": n,
    }


def optimize_path_dependent_barriers(
    trajectories: np.ndarray,
    direction: int,
    sigma_21: float,
    tp_multipliers: Tuple[float, ...] = (1.0, 1.25, 1.5, 1.75, 2.0, 2.5),
    sl_multipliers: Tuple[float, ...] = (0.75, 1.0, 1.25, 1.5),
    stop_out_penalty: float = 0.20,
) -> Dict[str, Any]:
    """
    Evaluates candidate (TP, SL) barriers over intra-trade analog trajectories [H, K].
    Optimizes the trade barrier pair to maximize expected path payoff minus premature stop-out risk.
    """
    trajs = np.array(trajectories, dtype=float)
    if trajs.ndim != 2 or trajs.shape[1] == 0:
        return {"tp_dist": max(1.5 * sigma_21, 0.03), "sl_dist": max(1.0 * sigma_21, 0.02), "optimized": False}

    if trajs.shape[0] < trajs.shape[1]:
        H_steps, K = trajs.shape
    else:
        trajs = trajs.T
        H_steps, K = trajs.shape

    dir_trajs = direction * trajs  # [H, K]
    best_score = -1e9
    best_tp = max(1.5 * sigma_21, 0.03)
    best_sl = max(1.0 * sigma_21, 0.02)
    best_stop_prob = 0.20
    best_exp_payoff = 0.0

    for tp_m in tp_multipliers:
        cand_tp = max(tp_m * sigma_21, 0.025)
        for sl_m in sl_multipliers:
            cand_sl = max(sl_m * sigma_21, 0.02)

            payoffs = np.zeros(K)
            for k in range(K):
                path = dir_trajs[:, k]
                hit_tp = np.where(path >= cand_tp)[0]
                hit_sl = np.where(path <= -cand_sl)[0]

                first_tp = hit_tp[0] if len(hit_tp) > 0 else 999
                first_sl = hit_sl[0] if len(hit_sl) > 0 else 999

                if first_tp < first_sl:
                    payoffs[k] = cand_tp
                elif first_sl < first_tp:
                    payoffs[k] = -cand_sl
                else:
                    payoffs[k] = path[-1]

            stop_prob = float(np.mean(payoffs < 0))
            mean_payoff = float(np.mean(payoffs))
            score = mean_payoff - stop_out_penalty * stop_prob

            if score > best_score:
                best_score = score
                best_tp = cand_tp
                best_sl = cand_sl
                best_stop_prob = stop_prob
                best_exp_payoff = mean_payoff

    return {
        "tp_dist": round(best_tp, 4),
        "sl_dist": round(best_sl, 4),
        "expected_payoff": round(best_exp_payoff, 4),
        "expected_stop_pct": round(best_stop_prob * 100.0, 1),
        "reward_to_risk": round(best_tp / max(best_sl, 1e-4), 2),
        "optimized": True,
    }


def asymmetric_short_convexity_sizing(
    base_margin: float,
    direction: str,
    analog_trajectories: np.ndarray,
    gamma_squeeze: float = 0.40,
) -> Dict[str, Any]:
    """
    Penalizes short position sizes when historical analogs exhibit elevated upside squeeze skewness.
    Protects capital from the adverse convex de-leveraging/re-leveraging mechanics inherent to short positions.
    """
    d = 1 if str(direction).upper() == "LONG" else -1 if str(direction).upper() == "SHORT" else 0
    if d != -1:
        return {"margin": base_margin, "constrained": False, "squeeze_skew": 0.0, "penalty_factor": 1.0}

    trajs = np.array(analog_trajectories, dtype=float)
    if trajs.ndim != 2 or trajs.shape[1] == 0:
        return {"margin": base_margin, "constrained": False, "squeeze_skew": 0.0, "penalty_factor": 1.0}

    # Evaluate terminal forward excursions
    fwd_ends = trajs[-1, :] if trajs.shape[0] < trajs.shape[1] else trajs[:, -1]
    upside_excursions = np.maximum(fwd_ends, 0.0)
    mean_up = float(np.mean(upside_excursions))
    std_up = float(np.std(upside_excursions) + 1e-6)

    # Positive tail skewness represents upside squeeze risk
    squeeze_skew = float(np.mean((upside_excursions - mean_up) ** 3) / (std_up ** 3))
    penalty_factor = 1.0 / (1.0 + gamma_squeeze * max(0.0, squeeze_skew))
    asym_margin = float(np.clip(base_margin * penalty_factor, 0.02, base_margin))

    return {
        "margin": round(asym_margin, 4),
        "constrained": asym_margin < base_margin,
        "squeeze_skew": round(squeeze_skew, 3),
        "penalty_factor": round(penalty_factor, 3),
        "base_margin": base_margin,
    }


def conformal_non_conformity_gate(
    top_k_correlations: np.ndarray,
    historical_calibration_correlations: np.ndarray,
    abstain_quantile: float = 0.15,
) -> Dict[str, Any]:
    """
    Evaluates whether current top-K analog match quality falls into the alien/unprecedented tail of calibration history.
    Triggers an ABSTAIN decision (100% cash) when market physics do not conform to any historical pattern.
    """
    k_corrs = np.array(top_k_correlations, dtype=float)
    current_match_quality = float(np.mean(k_corrs)) if len(k_corrs) > 0 else 0.0

    calib = np.array(historical_calibration_correlations, dtype=float)
    if len(calib) >= 20:
        threshold = float(np.quantile(calib, abstain_quantile))
    else:
        threshold = 0.35

    is_alien = current_match_quality < threshold
    action = "ABSTAIN" if is_alien else "PASS"

    return {
        "action": action,
        "is_alien": is_alien,
        "current_match_quality": round(current_match_quality, 4),
        "threshold": round(threshold, 4),
        "abstain_quantile": abstain_quantile,
    }




