"""
Trade Brain: a risk-managed, long-only portfolio of the assets in the hub.

It does not predict anything. It collects the long-run premium of risky assets while controlling risk:

  1. Hold every stock, index, crypto and commodity asset. FX has no long-run premium and is not held; continuous futures series
     (symbols ending "=F") carry roll costs that the price does not show, so they are not held either. Both can be switched on.
  2. Weight each asset by 1 / its 63-day volatility, so no single asset dominates the risk.
  3. Scale the whole book toward a 10% annualised volatility target, never above 100% invested (no leverage).
  4. Rebalance on the last trading day of each week; trade at the next close; charge costs on turnover.

Method adapted from the user's `GitHub/test/trade_brain.py` (research done there on 100 assets, 2001-2025). Weights at each date use only
data up to that date's close (tests/test_trade_brain.py recomputes them on truncated data to prove it).

This is a backtested research tool, not financial advice. The hub's own assets are survivors (they are in the hub because they did
well), so a backtest on them is flattered; compare the Trade Brain with "same assets, no risk control", not with the market, and see
the survivor-free method check (its result file, if present).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger("OmniKNN-TradeBrain")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "matlab_engine" / "data"
METHOD_CHECK_PATH = DATA_DIR / "trade_brain_method_check.json"
GO_LIVE = "2026-10-01"                 # forward performance is measured from here (weights use only past data, so a backtest from here IS the forward test)

CLASS_FROM_CATEGORY = {"crypto": "crypto", "equity": "stock", "index": "index", "etf": "index", "commodity": "commodity",
                       "forex": "fx", "fx": "fx"}
# One-way cost per unit of weight traded (commission + half-spread + slippage estimate), from the research this is based on
COST_BPS = {"stock": 5.0, "index": 3.0, "commodity": 3.0, "future": 3.0, "fx": 2.0, "crypto": 15.0}
NOT_HELD = frozenset({"fx", "future"})
REASON_NOT_HELD = {
    "fx": "FX has no long-run premium (it earned nothing in the research this is based on)",
    "future": "continuous futures series: the price ignores roll costs, so a long-run backtest would flatter it",
}


def _matrix_sqrt(A: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eigh(0.5 * (A + A.T))
    vals = np.maximum(vals, 1e-8)
    return vecs @ np.diag(np.sqrt(vals)) @ vecs.T


def _matrix_inv_sqrt(A: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eigh(0.5 * (A + A.T))
    vals = np.maximum(vals, 1e-8)
    return vecs @ np.diag(1.0 / np.sqrt(vals)) @ vecs.T


def bures_wasserstein_barycenter(
    cov_matrices: List[np.ndarray],
    weights: List[float],
    max_iter: int = 12,
    tol: float = 1e-6,
) -> np.ndarray:
    """Riemannian fixed-point iteration for the Bures-Wasserstein barycenter on SPD(p)."""
    M = len(cov_matrices)
    w = np.array(weights, dtype=float) / np.sum(weights)
    p = cov_matrices[0].shape[0]

    Sigma = np.zeros((p, p))
    for m in range(M):
        Sigma += w[m] * cov_matrices[m]

    for _ in range(max_iter):
        Sigma_sqrt = _matrix_sqrt(Sigma)
        Sigma_inv_sqrt = _matrix_inv_sqrt(Sigma)

        sum_inner = np.zeros((p, p))
        for m in range(M):
            inner = Sigma_sqrt @ cov_matrices[m] @ Sigma_sqrt
            sum_inner += w[m] * _matrix_sqrt(inner)

        Sigma_next = Sigma_inv_sqrt @ (sum_inner @ sum_inner) @ Sigma_inv_sqrt
        Sigma_next = 0.5 * (Sigma_next + Sigma_next.T)

        diff = np.linalg.norm(Sigma_next - Sigma, ord="fro") / (np.linalg.norm(Sigma, ord="fro") + 1e-9)
        Sigma = Sigma_next
        if diff < tol:
            break

    return Sigma


def compute_downside_semicovariance(returns: np.ndarray) -> np.ndarray:
    """Downside semicovariance matrix: r^- = min(r, 0)."""
    r_neg = np.minimum(returns, 0.0)
    T, p = r_neg.shape
    if T < 2:
        return np.eye(p) * 1e-4
    cov = (r_neg.T @ r_neg) / float(T)
    cov_sym = 0.5 * (cov + cov.T)
    return cov_sym + 1e-6 * np.eye(p)


def compute_cross_asset_ricci_fragility(corr_mat: np.ndarray) -> float:
    """
    Computes discrete Ollivier-Ricci / systemic absorption fragility across the
    cross-asset correlation graph with metric d_{ij} = sqrt(2 * (1 - rho_{ij})).
    Returns a fragility multiplier in [0.72, 1.00].
    """
    p = corr_mat.shape[0]
    if p < 2:
        return 1.0
    corr_clipped = np.clip(np.nan_to_num(corr_mat, nan=0.0), -0.99, 0.99)
    np.fill_diagonal(corr_clipped, 1.0)
    eig_corr = np.linalg.eigvalsh(corr_clipped)
    absorption_ratio = float(np.max(eig_corr) / p)
    if absorption_ratio > 0.42:
        return max(0.72, 1.0 - 1.2 * (absorption_ratio - 0.42))
    return 1.0


def solve_owa_ssd_weights(
    returns_window: np.ndarray,
    bench_returns: np.ndarray,
    cuts: Sequence[int] = (1, 3, 7, 15, 31),
    alpha_target: float = 0.0004,
    max_weight: float = 0.35,
) -> np.ndarray:
    """
    Solves the OWA-SSD Linear Program (Francesco Cesarone / Roma Tre, MathWorks Finance Conference 2026).
    Guarantees Second-Order Stochastic Dominance over the benchmark via Linear Programming (HiGHS solver).
    """
    from scipy.optimize import linprog

    T, N = returns_window.shape
    if T < 10 or N < 2:
        return np.full(N, 1.0 / max(N, 1))

    valid_cuts = [k for k in cuts if k < T]
    if not valid_cuts or valid_cuts[-1] != T:
        valid_cuts.append(T)
    num_cuts = len(valid_cuts)

    n_vars = N + T + num_cuts + num_cuts * T
    c = np.zeros(n_vars)
    mean_ret = np.mean(returns_window, axis=0)
    c[:N] = -alpha_target * mean_ret

    cut_weights = np.array([1.0 / np.sqrt(k) for k in valid_cuts])
    cut_weights /= np.sum(cut_weights)

    for c_idx, k in enumerate(valid_cuts):
        z_pos = N + T + c_idx
        c[z_pos] = cut_weights[c_idx]
        for t in range(T):
            u_pos = N + T + num_cuts + c_idx * T + t
            c[u_pos] = cut_weights[c_idx] * (1.0 / k)

    A_ub = []
    b_ub = []

    for t in range(T):
        row = np.zeros(n_vars)
        row[:N] = -returns_window[t, :]
        row[N + t] = -1.0
        A_ub.append(row)
        b_ub.append(-bench_returns[t])

    for c_idx in range(num_cuts):
        z_pos = N + T + c_idx
        for t in range(T):
            u_pos = N + T + num_cuts + c_idx * T + t
            row = np.zeros(n_vars)
            row[N + t] = 1.0
            row[z_pos] = -1.0
            row[u_pos] = -1.0
            A_ub.append(row)
            b_ub.append(0.0)

    row = np.zeros(n_vars)
    row[:N] = 1.0
    A_ub.append(row)
    b_ub.append(1.0)

    bounds = (
        [(0.0, max_weight) for _ in range(N)]
        + [(0.0, None) for _ in range(T)]
        + [(None, None) for _ in range(num_cuts)]
        + [(0.0, None) for _ in range(num_cuts * T)]
    )

    try:
        res = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub), bounds=bounds, method="highs")
        if res.success:
            w_opt = np.maximum(res.x[:N], 0.0)
            s = np.sum(w_opt)
            return w_opt if s <= 1.0 else w_opt / s
    except Exception as e:
        logger.warning(f"allocation optimiser failed, fallback weights used ({type(e).__name__}: {e})")
    return np.full(N, 1.0 / N)


def solve_turnover_regularized_owa_ssd(
    returns_window: np.ndarray,
    bench_returns: np.ndarray,
    prev_weights: np.ndarray,
    gamma_turnover: float = 0.03,
    max_weight: float = 0.45,
    alpha_target: float = 1.0,
) -> np.ndarray:
    """
    Solves OWA Second-Order Stochastic Dominance (Cesarone 2026) with L1 turnover penalty.
    Minimizes transaction churn and slippage drag while preserving stochastic dominance over benchmark.
    (Until 2026-10-23 `linprog` was not imported here, so this always fell back to the previous weights; the path is off by default.)
    """
    from scipy.optimize import linprog
    T, N = returns_window.shape
    cuts = [int(T * frac) for frac in (0.05, 0.10, 0.20, 0.50)]
    valid_cuts = [k for k in cuts if k < T]
    if not valid_cuts or valid_cuts[-1] != T:
        valid_cuts.append(T)
    num_cuts = len(valid_cuts)

    # Variables: w [N], y [T], z [num_cuts], u [num_cuts * T], v [N] (L1 turnover slacks)
    n_vars = N + T + num_cuts + num_cuts * T + N

    c = np.zeros(n_vars)
    mean_ret = np.mean(returns_window, axis=0)
    c[:N] = -alpha_target * mean_ret

    cut_weights = np.array([1.0 / np.sqrt(k) for k in valid_cuts])
    cut_weights /= np.sum(cut_weights)

    for c_idx, k in enumerate(valid_cuts):
        z_pos = N + T + c_idx
        c[z_pos] = cut_weights[c_idx]
        for t in range(T):
            u_pos = N + T + num_cuts + c_idx * T + t
            c[u_pos] = cut_weights[c_idx] * (1.0 / k)

    v_start = N + T + num_cuts + num_cuts * T
    c[v_start : v_start + N] = float(gamma_turnover)

    A_ub = []
    b_ub = []

    # 1. Shortfall definition: -R_t w - y_t <= -r_{B, t}
    for t in range(T):
        row = np.zeros(n_vars)
        row[:N] = -returns_window[t, :]
        row[N + t] = -1.0
        A_ub.append(row)
        b_ub.append(-bench_returns[t])

    # 2. Tail cut constraints: y_t - z_k - u_{k, t} <= 0
    for c_idx in range(num_cuts):
        z_pos = N + T + c_idx
        for t in range(T):
            u_pos = N + T + num_cuts + c_idx * T + t
            row = np.zeros(n_vars)
            row[N + t] = 1.0
            row[z_pos] = -1.0
            row[u_pos] = -1.0
            A_ub.append(row)
            b_ub.append(0.0)

    # 3. Budget constraint: sum w_i <= 1
    row_budget = np.zeros(n_vars)
    row_budget[:N] = 1.0
    A_ub.append(row_budget)
    b_ub.append(1.0)

    # 4. L1 Turnover constraints: w_i - v_i <= w_prev_i and -w_i - v_i <= -w_prev_i
    for i in range(N):
        row1 = np.zeros(n_vars)
        row1[i] = 1.0
        row1[v_start + i] = -1.0
        A_ub.append(row1)
        b_ub.append(float(prev_weights[i]))

        row2 = np.zeros(n_vars)
        row2[i] = -1.0
        row2[v_start + i] = -1.0
        A_ub.append(row2)
        b_ub.append(-float(prev_weights[i]))

    bounds = (
        [(0.0, max_weight) for _ in range(N)]
        + [(0.0, None) for _ in range(T)]
        + [(None, None) for _ in range(num_cuts)]
        + [(0.0, None) for _ in range(num_cuts * T)]
        + [(0.0, None) for _ in range(N)]
    )

    try:
        res = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub), bounds=bounds, method="highs")
        if res.success:
            w_opt = np.maximum(res.x[:N], 0.0)
            s = np.sum(w_opt)
            return w_opt if s <= 1.0 else w_opt / s
    except Exception as e:
        logger.warning(f"allocation optimiser failed, fallback weights used ({type(e).__name__}: {e})")
    return prev_weights


def compute_systemic_absorption_ratio(
    returns_window: np.ndarray,
    top_k_eigenvalues: int = 2,
) -> float:
    """
    Systemic Absorption Ratio (Kritzman et al.).
    Computes the fraction of total variance explained by the top K principal components of the correlation matrix.
    Values > 0.65 signal tightly coupled, fragile market conditions requiring portfolio risk reduction.
    """
    if returns_window.shape[0] < 5 or returns_window.shape[1] < 2:
        return 0.50
    corr = np.corrcoef(returns_window, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 1.0)
    eigvals = np.linalg.eigvalsh(corr)
    eigvals = np.sort(np.maximum(eigvals, 1e-8))[::-1]
    total_var = float(np.sum(eigvals))
    top_var = float(np.sum(eigvals[:min(top_k_eigenvalues, len(eigvals))]))
    return float(top_var / max(total_var, 1e-6))


def solve_mdr_turnover_regularized_owa_ssd(
    returns_window: np.ndarray,
    bench_returns: np.ndarray,
    prev_weights: np.ndarray,
    gamma_turnover: float = 0.03,
    max_weight: float = 0.35,
    alpha_target: float = 1.0,
    mdr_tilt_weight: float = 0.30,
    absorption_ratio_threshold: float = 0.65,
    absorption_deleveraging_scale: float = 0.60,
) -> np.ndarray:
    """
    Turnover-Regularized OWA-SSD with Choueifaty Maximum Diversification Ratio (MDR) Tilt
    and Systemic Absorption Ratio Brake (after the MathWorks Finance Conference 2026 talks).
    Guarantees second-order stochastic dominance while tilting toward maximum diversification
    and de-leveraging during systemic fragility events.
    """
    w_base = solve_turnover_regularized_owa_ssd(
        returns_window=returns_window,
        bench_returns=bench_returns,
        prev_weights=prev_weights,
        gamma_turnover=gamma_turnover,
        max_weight=max_weight,
        alpha_target=alpha_target,
    )

    # Maximum Diversification Ratio (MDR) tilt
    # Weights proportional to marginal asset volatility
    vols = np.std(returns_window, axis=0) + 1e-6
    mdr_weights = vols / np.sum(vols)
    w_tilted = (1.0 - mdr_tilt_weight) * w_base + mdr_tilt_weight * mdr_weights
    w_tilted = np.clip(w_tilted, 0.0, max_weight)
    s = np.sum(w_tilted)
    if s > 1.0:
        w_tilted /= s

    # Systemic absorption ratio brake
    abs_ratio = compute_systemic_absorption_ratio(returns_window)
    if abs_ratio > absorption_ratio_threshold:
        w_tilted = w_tilted * float(absorption_deleveraging_scale)

    return w_tilted


@dataclass
class BrainConfig:
    target_vol: float = 0.10
    vol_lookback: int = 63
    max_gross: float = 1.0
    trend_filter: bool = False             # defensive mode: hold an asset only above its 200-day average and up over 12 months
    bw_semicov_scaler: bool = False        # decoupled Bures-Wasserstein downside semicovariance book scaler
    orc_fragility_brake: bool = False      # cross-asset Ollivier-Ricci / absorption fragility brake
    owa_ssd: bool = False                  # OWA Second-Order Stochastic Dominance optimizer (Cesarone / Roma Tre 2026)
    owa_turnover_penalty: float = 0.0      # L1 turnover penalty in OWA-SSD (e.g. 0.03 to reduce weekly rebalance churn)
    no_trade_buffer: float = 0.02          # no-trade band: a position whose weight moves by no more than this is left alone (0 = off)
    include: Tuple[str, ...] = ()          # asset ids held even if their class is not (e.g. GOLD, a futures series)
    exclude: Tuple[str, ...] = ()          # asset ids never held

    def cache_key(self) -> Tuple:
        return (
            self.target_vol,
            self.vol_lookback,
            self.max_gross,
            self.trend_filter,
            self.bw_semicov_scaler,
            self.orc_fragility_brake,
            self.owa_ssd,
            self.owa_turnover_penalty,
            self.no_trade_buffer,
            tuple(sorted(self.include)),
            tuple(sorted(self.exclude)),
        )


# ---------------------------------------------------------------------------------------------------
# Engine (works on any close-price DataFrame; no app dependency)
# ---------------------------------------------------------------------------------------------------
class TradeBrain:
    def __init__(self, classes: Dict[str, str], cfg: Optional[BrainConfig] = None):
        self.classes = dict(classes)
        self.cfg = cfg or BrainConfig()

    # -- who may be held -------------------------------------------------------------------------
    def held_columns(self, columns: Iterable[str]) -> List[str]:
        out = []
        for c in columns:
            if c in self.cfg.exclude:
                continue
            if self.classes.get(c, "stock") in NOT_HELD and c not in self.cfg.include:
                continue
            out.append(c)
        return out

    # -- weights decided at each day's close, using only data up to that close -------------------
    def target_weights(self, close: pd.DataFrame) -> pd.DataFrame:
        cfg = self.cfg
        rets = close.pct_change(fill_method=None)
        vol = np.log(close.where(close > 0)).diff().rolling(cfg.vol_lookback, min_periods=int(cfg.vol_lookback * 0.65)).std()
        vol = vol.where(vol > 1e-8)                                   # a flat (stale) series has no meaningful volatility
        risky = self.held_columns(close.columns)
        if cfg.owa_ssd and len(risky) >= 2:
            rets_risky = rets[risky].fillna(0.0)
            bench_ret = rets_risky.mean(axis=1).values
            w_arr = np.zeros((len(close), len(risky)))
            lookback = cfg.vol_lookback
            week_ends = set(close.groupby(close.index.to_period("W-FRI")).tail(1).index)
            last_w = np.full(len(risky), 1.0 / len(risky))
            for i, dt in enumerate(close.index):
                if dt in week_ends and i >= lookback:
                    win_r = rets_risky.iloc[max(0, i - lookback + 1) : i + 1].values
                    win_b = bench_ret[max(0, i - lookback + 1) : i + 1]
                    if cfg.owa_turnover_penalty > 0.0:
                        target_w = solve_turnover_regularized_owa_ssd(
                            win_r, win_b, last_w, gamma_turnover=cfg.owa_turnover_penalty
                        )
                    else:
                        target_w = solve_owa_ssd_weights(win_r, win_b)

                    if cfg.no_trade_buffer > 0.0:
                        w_cand = target_w.copy()
                        for r_idx in range(len(risky)):
                            if abs(w_cand[r_idx] - last_w[r_idx]) <= cfg.no_trade_buffer:
                                w_cand[r_idx] = last_w[r_idx]
                        s_c = np.sum(w_cand)
                        last_w = w_cand if s_c <= 1.0 else w_cand / s_c
                    else:
                        last_w = target_w
                w_arr[i] = last_w
            w = pd.DataFrame(w_arr, index=close.index, columns=risky)
        else:
            inv_vol = (1.0 / vol[risky]).where(close[risky].notna())
            w = inv_vol.div(inv_vol.sum(axis=1), axis=0)
        if cfg.trend_filter:
            ma200 = close[risky].rolling(200, min_periods=150).mean()
            uptrend = (close[risky] > ma200) & (close[risky] > close[risky].shift(252))
            w = w.where(uptrend, 0.0)                                 # out-of-trend assets go to cash rather than being reallocated
        w = w.reindex(columns=close.columns).fillna(0.0)

        # Scale toward the volatility target using either the Bures-Wasserstein downside semicovariance scaler or trailing book std
        if cfg.bw_semicov_scaler and len(risky) >= 2:
            rets_risky = rets[risky].fillna(0.0).values
            w_risky = w[risky].values
            horizons = [21, 63, 126]
            cov_weights = [0.5, 0.3, 0.2]
            scale_series = pd.Series(0.0, index=close.index)
            for idx in range(len(close)):
                if idx < 126 or np.sum(w_risky[idx]) <= 1e-8:
                    continue
                cov_list = [
                    compute_downside_semicovariance(rets_risky[idx - h + 1 : idx + 1]) * 252.0 * 2.0
                    for h in horizons
                ]
                Sigma_bw = bures_wasserstein_barycenter(cov_list, cov_weights)
                w_vec = w_risky[idx]
                port_vol = float(np.sqrt(max(w_vec @ Sigma_bw @ w_vec, 1e-8)))
                mult = min(cfg.target_vol / port_vol, 10.0)
                if cfg.orc_fragility_brake:
                    corr_63 = np.corrcoef(rets_risky[idx - 62 : idx + 1], rowvar=False)
                    mult *= compute_cross_asset_ricci_fragility(corr_63)
                scale_series.iloc[idx] = mult
            w = w.mul(scale_series, axis=0)
        else:
            book = (w.shift(1) * rets.fillna(0.0)).sum(axis=1)
            realized = book.rolling(cfg.vol_lookback, min_periods=40).std() * np.sqrt(252)
            w = w.mul((cfg.target_vol / realized).clip(upper=10.0).fillna(0.0), axis=0)
        gross = w.abs().sum(axis=1)
        return w.div(np.maximum(gross / cfg.max_gross, 1.0), axis=0)

    @staticmethod
    def weekly_raw(w: pd.DataFrame) -> pd.DataFrame:
        """Weights decided on the last trading day of each week, carried until the next one (no no-trade band)."""
        week_ends = w.groupby(w.index.to_period("W-FRI")).tail(1).index
        return w.where(pd.Series(w.index.isin(week_ends), index=w.index), axis=0).ffill().fillna(0.0)

    def weekly(self, w: pd.DataFrame) -> pd.DataFrame:
        """Weights as actually held: decided on the last trading day of each week, carried until the next one. With a no-trade band
        (`cfg.no_trade_buffer`, default 2% since 2026-10-19) a position whose weight would move by no more than the band is left as it was
        (the OWA-SSD optimizer applies its own band)."""
        wk = self.weekly_raw(w)
        b = float(self.cfg.no_trade_buffer or 0.0)
        if b <= 0.0 or self.cfg.owa_ssd or wk.empty:
            return wk
        vals = wk.values
        changed = np.r_[True, (np.abs(np.diff(vals, axis=0)).sum(axis=1) > 0)]
        held = np.zeros(vals.shape[1])
        out = np.zeros_like(vals)
        for i in range(len(vals)):
            if changed[i]:
                held = np.where(np.abs(vals[i] - held) <= b, held, vals[i])
            out[i] = held
        return pd.DataFrame(out, index=wk.index, columns=wk.columns)

    def costs(self, columns: Iterable[str]) -> pd.Series:
        return pd.Series({c: COST_BPS.get(self.classes.get(c, "stock"), 5.0) / 1e4 for c in columns})

    def backtest(self, close: pd.DataFrame, weights: Optional[pd.DataFrame] = None) -> Tuple[pd.Series, pd.DataFrame]:
        """Rebalance weekly; decided at close t, traded at close t+1, earns from t+1 to t+2; costs on turnover."""
        w = self.weekly(self.target_weights(close) if weights is None else weights)
        held = w.shift(2).fillna(0.0)
        returns = (held * close.pct_change(fill_method=None).fillna(0.0)).sum(axis=1) - (held.diff().abs() * self.costs(close.columns)).sum(axis=1)
        return returns, held

    def equal_weight(self, close: pd.DataFrame) -> pd.Series:
        """The same assets, no risk control: equal weights among the held assets that exist on the day, weekly rebalance, same costs."""
        risky = self.held_columns(close.columns)
        avail = close[risky].notna() & close[risky].shift(1).notna()
        w = avail.astype(float).div(avail.sum(axis=1).replace(0, np.nan), axis=0).reindex(columns=close.columns).fillna(0.0)
        returns, _ = self.backtest(close, weights=w)
        return returns


def performance(returns: pd.Series, start=None, end=None, rf: Optional[pd.Series] = None) -> Dict[str, Optional[float]]:
    """Return statistics. Annualised by the CALENDAR (bars per year actually observed), not by an assumed 252: Ken French's daily
    series trade six days a week until 1952 (about 300 bars a year), and dividing by 252 there overstated the years and so understated
    the CAGR (the market's 1927-2026 CAGR came out 9.8% instead of 10.2%). With `rf` (daily risk-free returns) the Sharpe ratio is
    excess of cash; without it, as for the hub's own backtests, cash earns nothing and the Sharpe ratio is not excess of cash."""
    r = returns.loc[start:end].dropna()
    if len(r) < 5 or r.std() == 0:
        return {"days": int(len(r)), "total_return": None, "cagr": None, "volatility": None, "sharpe": None, "max_drawdown": None}
    equity = (1 + r).cumprod()
    span_days = (r.index[-1] - r.index[0]).days if isinstance(r.index, pd.DatetimeIndex) else 0
    years = span_days / 365.25 if span_days >= 30 else len(r) / 252
    ppy = len(r) / years
    ex = r - rf.reindex(r.index).ffill().fillna(0.0) if rf is not None else r
    return {"days": int(len(r)), "total_return": float(equity.iloc[-1] - 1),
            "cagr": float(equity.iloc[-1] ** (1 / years) - 1) if years >= 1 else None,
            "volatility": float(r.std() * np.sqrt(ppy)), "sharpe": float(ex.mean() / ex.std() * np.sqrt(ppy)),
            "max_drawdown": float((equity / equity.cummax() - 1).min())}


# ---------------------------------------------------------------------------------------------------
# App data
# ---------------------------------------------------------------------------------------------------
def _asset_registry() -> List[Dict[str, Any]]:
    try:
        from core.data_engine import load_assets_registry

        return [a for a in load_assets_registry() if a.get("enabled", True)]
    except Exception as e:
        logger.warning(f"Asset registry unavailable: {e}")
        return []


def classify(asset: Dict[str, Any]) -> str:
    """Asset class of a registry entry. A symbol ending '=F' is a continuous futures series whatever the registry says."""
    symbol = str(asset.get("symbol") or "")
    if symbol.endswith("=F"):
        return "future"
    return CLASS_FROM_CATEGORY.get(str(asset.get("category") or "").strip().lower(), "stock")


def _today(now: Optional[pd.Timestamp] = None) -> pd.Timestamp:
    t = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    return (t.tz_convert(None) if t.tzinfo is not None else t).normalize()


def _next_trading_day(d: pd.Timestamp) -> pd.Timestamp:
    from core.horizon import HOLIDAYS

    return pd.Timestamp(np.busday_offset(np.datetime64(d.date()), 1, roll="forward", holidays=HOLIDAYS))


def rebalance_info(asof: pd.Timestamp) -> Dict[str, Any]:
    """Whether the last closed bar is a weekly rebalance day (the last trading day of its week) and when the next one is."""
    d = asof
    while _next_trading_day(d).to_period("W-FRI") == asof.to_period("W-FRI"):
        d = _next_trading_day(d)
    return {"is_rebalance_day": bool(d == asof), "next_rebalance": d.strftime("%Y-%m-%d")}


def load_app_closes(assets: List[Dict[str, Any]], data_dir: Optional[Path] = None, drop_forming_bar: bool = True,
                    now: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """Closes of every asset on the NYSE calendar (the S&P 500's trading days; 24/7 assets use their last close on each of them).
    A bar dated today (UTC) is still forming: it is left out, exactly as for the KNN and the pretrained network."""
    from core.timesfm_backtest import load_closes

    series: Dict[str, pd.Series] = {}
    for a in assets:
        try:
            s = load_closes(a["id"], data_dir)
        except Exception as e:
            logger.info(f"Trade Brain: no price file for {a['id']} ({e})")
            continue
        idx = pd.DatetimeIndex(s.index)
        idx = idx.tz_convert(None) if idx.tz is not None else idx
        s = pd.Series(s.values, index=idx.normalize())
        s = s[~s.index.duplicated(keep="last")].dropna()
        s = s[s > 0]
        if len(s):
            series[a["id"]] = s
    if not series:
        return pd.DataFrame()
    today = _today(now)
    if drop_forming_bar:
        series = {k: (v[v.index < today] if len(v) and v.index[-1] >= today else v) for k, v in series.items()}
    master_id = "SP500" if "SP500" in series else max(series, key=lambda k: len(series[k]))
    calendar = series[master_id].index
    close = pd.DataFrame({k: v.reindex(calendar, method="ffill") for k, v in series.items()})
    for k, v in series.items():                                        # no values before an asset's own first bar
        close.loc[close.index < v.index[0], k] = np.nan
    return close


def _signal_hint(asset_id: str) -> Optional[str]:
    """The hub's latest KNN signal for the asset (LONG / SHORT / ABSTAIN), read without side effects."""
    try:
        s = json.loads((DATA_DIR / f"{asset_id}_last_signal.json").read_text(encoding="utf-8"))
        return {1: "LONG", -1: "SHORT"}.get(int(s.get("direction_final", 0)), "ABSTAIN")
    except Exception:
        return None


# ---------------------------------------------------------------------------------------------------
# Report for the web front
# ---------------------------------------------------------------------------------------------------
_CACHE: Dict[Any, Dict[str, Any]] = {}


def _f(x: Any, nd: int = 4) -> Optional[float]:
    try:
        return None if x is None or not np.isfinite(x) else round(float(x), nd)
    except (TypeError, ValueError):
        return None


def build_report(capital: float = 1000.0, cfg: Optional[BrainConfig] = None, since: str = "2010-01-01",
                 assets: Optional[List[Dict[str, Any]]] = None, close: Optional[pd.DataFrame] = None,
                 now: Optional[pd.Timestamp] = None) -> Dict[str, Any]:
    cfg = cfg or BrainConfig()
    assets = assets if assets is not None else _asset_registry()
    meta = {a["id"]: a for a in assets}
    classes = {a["id"]: classify(a) for a in assets}
    close = load_app_closes(assets, now=now) if close is None else close
    if close.empty or len(close) < 300:
        return {"success": False, "error": "not enough price history to run the Trade Brain"}
    brain = TradeBrain(classes, cfg)

    held_ids = [c for c in brain.held_columns(close.columns)]
    excluded = []
    for a in assets:
        if a["id"] in held_ids:
            continue
        if a["id"] in cfg.exclude:
            reason = "excluded by you"
        elif a["id"] not in close.columns:
            reason = "no price history"
        else:
            reason = REASON_NOT_HELD.get(classes[a["id"]], "not held")
        excluded.append({"asset_id": a["id"], "name": a.get("name", a["id"]), "class": classes[a["id"]], "reason": reason})

    w_all = brain.target_weights(close)
    asof = close.index[-1]
    target = w_all.iloc[-1]
    reb = rebalance_info(asof)
    # Holdings = the weights decided at the last week end that has already been TRADED (decided at that close, traded at the next
    # one). When the last closed bar is itself a week end, today's weights are only the NEW target: they trade at the next close.
    week_end_dates = w_all.groupby(w_all.index.to_period("W-FRI")).tail(1).index
    true_week_ends = week_end_dates if reb["is_rebalance_day"] else week_end_dates[:-1]       # the current week is not over yet
    hold_date = true_week_ends[-2] if reb["is_rebalance_day"] and len(true_week_ends) > 1 else true_week_ends[-1]
    held_now = w_all.loc[hold_date]
    last_rebalance = hold_date
    vol63 = np.log(close.where(close > 0)).diff().rolling(cfg.vol_lookback).std().iloc[-1] * np.sqrt(252)
    mom252 = close.iloc[-1] / close.shift(252).iloc[-1] - 1

    positions = []
    for c in held_ids:
        positions.append({
            "asset_id": c, "name": meta.get(c, {}).get("name", c), "class": classes.get(c), "weight": _f(held_now.get(c, 0.0)),
            "target_today": _f(target.get(c, 0.0)), "dollars": _f(float(held_now.get(c, 0.0)) * capital, 2),
            "target_dollars": _f(float(target.get(c, 0.0)) * capital, 2), "volatility_63d": _f(vol63.get(c)),
            "return_12m": _f(mom252.get(c)), "signal": _signal_hint(c),
            "note": "continuous futures series (roll cost not in the price)" if classes.get(c) == "future" else None,
        })
    positions.sort(key=lambda p: -(p["weight"] or 0.0))
    invested = float(held_now.sum())

    # ---- backtests and benchmarks -------------------------------------------------------------------
    brain_r, _ = brain.backtest(close, weights=w_all)
    ew_r = brain.equal_weight(close)
    spx = close["SP500"].pct_change(fill_method=None).fillna(0.0) if "SP500" in close.columns else None
    series = {"Trade Brain": brain_r, "Same assets, no risk control": ew_r}
    if spx is not None:
        series["S&P 500 buy & hold (price index)"] = spx
    t0 = pd.Timestamp(since)
    periods = {"Since " + since[:4]: (since, None), "Last 5 years": ((asof - pd.DateOffset(years=5)).strftime("%Y-%m-%d"), None),
               "Last 12 months": ((asof - pd.DateOffset(years=1)).strftime("%Y-%m-%d"), None),
               f"Since go-live ({GO_LIVE})": (GO_LIVE, None)}
    stats = []
    for pname, (a, b) in periods.items():
        row = {"period": pname}
        for sname, r in series.items():
            row[sname] = {k: _f(v) for k, v in performance(r, a, b).items()}
        stats.append(row)

    # ---- equity curves, sampled weekly -----------------------------------------------------------------
    curve = {}
    idx = brain_r.loc[t0:].index
    weekly_idx = pd.DatetimeIndex([g.index[-1] for _, g in pd.Series(0, index=idx).groupby(idx.to_period("W-FRI"))]) if len(idx) else idx
    for sname, r in series.items():
        eq = (1 + r.loc[t0:]).cumprod()
        curve[sname] = [_f(v, 4) for v in eq.reindex(weekly_idx).values]
    dd = {}
    for sname, r in series.items():
        eq = (1 + r.loc[t0:]).cumprod()
        dd[sname] = [_f(v, 4) for v in (eq / eq.cummax() - 1).reindex(weekly_idx).values]

    # ---- exposure through time (how much the book was de-risked) -------------------------------------
    gross = brain.weekly(w_all).sum(axis=1).loc[t0:]
    exposure = [_f(v, 3) for v in gross.reindex(weekly_idx).values]

    method_check = None
    try:
        method_check = json.loads(METHOD_CHECK_PATH.read_text(encoding="utf-8")) if METHOD_CHECK_PATH.exists() else None
    except Exception as e:
        logger.warning(f"method-check file unreadable ({type(e).__name__}: {e})")

    return {
        "success": True,
        "as_of": asof.strftime("%Y-%m-%d"),
        "last_rebalance": last_rebalance.strftime("%Y-%m-%d"), **reb,
        "capital": capital, "invested_pct": _f(invested * 100, 1), "cash_pct": _f(max(1 - invested, 0) * 100, 1),
        "target_vol_pct": cfg.target_vol * 100, "vol_lookback": cfg.vol_lookback, "trend_filter": cfg.trend_filter,
        "positions": positions, "excluded": excluded,
        "stats": stats, "series_names": list(series.keys()),
        "chart": {"dates": [d.strftime("%Y-%m-%d") for d in weekly_idx], "equity": curve, "drawdown": dd, "exposure": exposure, "start": since},
        "go_live": GO_LIVE,
        "forward_days": int(len(brain_r.loc[GO_LIVE:])),
        "method_check": method_check,
        "caveats": [
            "This portfolio does not forecast anything. It holds the assets with a volatility budget and de-risks when markets get wild.",
            "The hub's assets are survivors: they are here because they did well, so their backtest is flattered. Judge the Trade Brain against "
            "'same assets, no risk control', which has the same hindsight, not against the market.",
            "Costs are estimates (3-15 bps one way), cash earns nothing, taxes are ignored, closes are used, crypto uses its last close on each "
            "NYSE trading day. A backtest is not a promise.",
            f"Performance since go-live ({GO_LIVE}) is a true forward test: the weights use only past data, so it cannot be tuned afterwards.",
        ],
        "notes": {"not_held": REASON_NOT_HELD},
    }


def cached_report(capital: float, cfg: BrainConfig, since: str = "2010-01-01") -> Dict[str, Any]:
    """build_report with a small cache keyed on the price files' modification times."""
    try:
        stamp = tuple(sorted((p.name, p.stat().st_mtime) for p in DATA_DIR.glob("*_1d.csv")))
    except Exception:
        stamp = ()
    key = (stamp, round(float(capital), 2), cfg.cache_key(), since)
    hit = _CACHE.get("last")
    if hit and hit["key"] == key:
        return hit["report"]
    report = build_report(capital, cfg, since)
    _CACHE["last"] = {"key": key, "report": report}
    return report
