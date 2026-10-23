"""
Honest out-of-sample validation of the KNN backtest's per-bar predictions.

Why this exists: every bar's label is a 21-day forward return, so neighbouring bars share ~95% of
their outcome. Scoring every bar (as the raw backtest does) counts one market move ~21 times and
makes accuracy look far more certain than it is. Here predictions are scored:
  * non-overlapping  - one bar per horizon, averaged over every possible phase offset;
  * per fixed block  - fixed calendar windows (default 28 days, every 91 days) so the result shows
                       whether the edge is stable through time or comes from a few lucky stretches;
  * with intervals   - Wilson 95% confidence interval on the effective (independent) sample size;
  * calibrated       - hit rate per confidence bucket, the only honest source of a win probability.

Input is `<ASSET>_oos_predictions.csv` written by matlab_engine/backtest_knn.m.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from core.training_split import heldout_years

MATLAB_DATA_DIR = Path(__file__).resolve().parent.parent / "matlab_engine" / "data"
HORIZON = 21
MIN_WF_TRADES = 10


def oos_path(asset_id: str, data_dir: Optional[Path] = None) -> Path:
    return Path(data_dir or MATLAB_DATA_DIR) / f"{asset_id.strip().upper()}_oos_predictions.csv"


def wilson_interval(wins: int, n: int, z: float = 1.96) -> Dict[str, float]:
    """Wilson score interval for a binomial proportion, in percent."""
    if n <= 0:
        return {"low": 0.0, "high": 0.0}
    p = wins / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return {"low": round((centre - half) * 100, 1), "high": round((centre + half) * 100, 1)}


def load_predictions(asset_id: str, data_dir: Optional[Path] = None) -> Optional[pd.DataFrame]:
    path = oos_path(asset_id, data_dir)
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    df["actual_dir"] = df["actual_cum_return"].apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))
    return df[df["actual_dir"] != 0].reset_index(drop=True)


def _score(df: pd.DataFrame, dir_col: str) -> Dict[str, int]:
    sel = df[df[dir_col] != 0]
    return {"n": int(len(sel)), "wins": int((sel[dir_col] == sel["actual_dir"]).sum())}


def non_overlapping_accuracy(df: pd.DataFrame, dir_col: str = "active_dir", horizon: int = HORIZON) -> Dict[str, Any]:
    """
    Accuracy using one bar per `horizon`, for every phase offset. Reports the mean over offsets
    and a Wilson interval built on the effective number of independent trades.
    """
    per_offset: List[float] = []
    n_ind: List[int] = []
    for off in range(horizon):
        sc = _score(df.iloc[off::horizon], dir_col)
        if sc["n"] > 0:
            per_offset.append(sc["wins"] / sc["n"] * 100)
            n_ind.append(sc["n"])
    if not per_offset:
        return {"available": False}
    acc = sum(per_offset) / len(per_offset)
    n_eff = round(sum(n_ind) / len(n_ind))
    return {
        "available": True,
        "accuracy_pct": round(acc, 1),
        "independent_trades": n_eff,
        "ci95": wilson_interval(round(acc / 100 * n_eff), n_eff),
        "offset_min_pct": round(min(per_offset), 1),
        "offset_max_pct": round(max(per_offset), 1),
    }


def fixed_block_accuracy(
    df: pd.DataFrame, dir_col: str = "active_dir", block_days: int = 28, stride_days: int = 91
) -> Dict[str, Any]:
    """Accuracy in fixed calendar windows: [anchor, anchor+block_days) every stride_days."""
    if df.empty:
        return {"available": False}
    start = df["date"].min().normalize()
    end = df["date"].max()
    blocks: List[Dict[str, Any]] = []
    anchor = start
    while anchor <= end:
        win = df[(df["date"] >= anchor) & (df["date"] < anchor + pd.Timedelta(days=block_days))]
        sc = _score(win, dir_col)
        if sc["n"] > 0:
            blocks.append(
                {
                    "start": anchor.strftime("%Y-%m-%d"),
                    "signals": sc["n"],
                    "accuracy_pct": round(sc["wins"] / sc["n"] * 100, 1),
                }
            )
        anchor += pd.Timedelta(days=stride_days)
    if not blocks:
        return {"available": False}
    good = sum(1 for b in blocks if b["accuracy_pct"] > 50.0)
    return {
        "available": True,
        "block_days": block_days,
        "stride_days": stride_days,
        "blocks": len(blocks),
        "blocks_above_50_pct": round(good / len(blocks) * 100, 1),
        "worst_block_pct": min(b["accuracy_pct"] for b in blocks),
        "detail": blocks,
    }


def confidence_calibration(df: pd.DataFrame, dir_col: str = "active_dir", buckets: int = 4) -> List[Dict[str, Any]]:
    """Hit rate per confidence quantile among active signals (overlap-thinned to one bar per horizon)."""
    sel = df[df[dir_col] != 0].iloc[::HORIZON]
    if len(sel) < buckets * 5:
        return []
    sel = sel.assign(bucket=pd.qcut(sel["confidence"].rank(method="first"), buckets, labels=False))
    out = []
    for b, grp in sel.groupby("bucket"):
        wins = int((grp[dir_col] == grp["actual_dir"]).sum())
        out.append(
            {
                "conf_low": round(float(grp["confidence"].min()), 3),
                "conf_high": round(float(grp["confidence"].max()), 3),
                "n": int(len(grp)),
                "hit_rate_pct": round(wins / len(grp) * 100, 1),
            }
        )
    return out


def _tune_thresholds(
    train: pd.DataFrame, grid: Sequence[float], min_signals: int, min_coverage: float
) -> Optional[List[float]]:
    """
    Pick one confidence threshold per volatility regime using ONLY `train`, scored across all phase
    offsets with effective sample size n_eff = n / HORIZON (so the search neither chases the same market
    move 21 times nor throws away 95.2% of the bars by looking at a single phase offset). Each regime is
    tuned independently on the Wilson lower bound of its hit rate on n_eff.
    Returns [t_regime1, t_regime2, t_regime3] or None when the train slice is too thin.
    """
    if len(train) < 3 * min_signals * HORIZON:
        return None
    out: List[float] = []
    for reg in (1, 2, 3):
        sub = train[train["regime"] == reg]
        n_sub_eff = max(len(sub) / HORIZON, 1.0)
        best_t, best_lb = None, -1.0
        for t in grid:
            act = sub[sub["confidence"] >= t]
            n_raw = len(act)
            n_eff = int(round(n_raw / HORIZON))
            if n_eff < min_signals or n_eff < min_coverage * n_sub_eff:
                continue
            hit_rate = float((act["raw_dir"] == act["actual_dir"]).mean())
            wins_eff = int(round(hit_rate * n_eff))
            lb = wilson_interval(wins_eff, n_eff)["low"]
            if lb > best_lb:
                best_lb, best_t = lb, t
        # A regime with no threshold that clears the bar stays inactive rather than falling back to
        # a guess: the honest answer is "no measurable edge here".
        out.append(best_t if best_t is not None else float("inf"))
    return out


def _tune_thresholds_per_side(
    train: pd.DataFrame, conf_grid: Sequence[float]
) -> Dict[tuple, tuple]:
    """
    Strictly causal per-(regime, direction) threshold tuning on `train` (before `cut - HORIZON`).
    Evaluates across all phase offsets with effective sample size n_eff = n / HORIZON and tunes
    (confidence_threshold, coherence_threshold) independently for Long (+1) and Short (-1) in each
    volatility regime (1, 2, 3). Any (regime, direction) pair that fails to clear 52.0% accuracy on
    at least 6 independent training signals stays inactive (inf, inf) in the out-of-sample fold.
    """
    coh_grid = [0.0, 0.30, 0.45, 0.60] if "coherence" in train.columns else [0.0]
    gate_map: Dict[tuple, tuple] = {}
    for reg in (1, 2, 3):
        for side in (1, -1):
            sub = train[(train["regime"] == reg) & (train["raw_dir"] == side)]
            best_pair = (float("inf"), float("inf"))
            best_score = -1.0
            for c_th in conf_grid:
                for h_th in coh_grid:
                    if "coherence" in sub.columns and h_th > 0:
                        act = sub[(sub["confidence"] >= c_th) & (sub["coherence"] >= h_th)]
                    else:
                        act = sub[sub["confidence"] >= c_th]
                    n_eff = len(act) / HORIZON
                    if n_eff < 6:
                        continue
                    acc = float((act["raw_dir"] == act["actual_dir"]).mean()) * 100.0
                    if acc < 52.0:
                        continue
                    wins_eff = int(round(acc / 100.0 * n_eff))
                    lb = wilson_interval(wins_eff, max(1, int(round(n_eff))))["low"]
                    score = acc + 0.5 * lb
                    if score > best_score:
                        best_score = score
                        best_pair = (float(c_th), float(h_th))
            gate_map[(reg, side)] = best_pair
    return gate_map


def up_rate(df: pd.DataFrame, horizon: int = HORIZON) -> Optional[float]:
    """Share of non-overlapping horizon windows that ended up (averaged over phase offsets), 0..1."""
    rates = [float((df.iloc[off::horizon]["actual_dir"] == 1).mean()) for off in range(horizon) if len(df.iloc[off::horizon])]
    return float(np.mean(rates)) if rates else None


def _same_mix_baseline(pooled: pd.DataFrame) -> Optional[float]:
    """Accuracy a direction-blind caller would get with the model's long/short mix, in percent."""
    act = pooled[pooled["wf_dir"] != 0]
    up = up_rate(pooled)
    if act.empty or up is None:
        return None
    long_share = float((act["wf_dir"] == 1).mean())
    return round((long_share * up + (1 - long_share) * (1 - up)) * 100, 1)


def heldout_vote_accuracy(df: pd.DataFrame, val_years: Sequence[int], test_years: Sequence[int]) -> Dict[str, Any]:
    """
    The card's out-of-sample figure (since 2026-10-23): MATLAB's own votes as traded - `active_dir`, gated by the thresholds that
    calibrate_asset_thresholds.m tuned on the TRAIN years - scored on the VALIDATION + TEST years of the asset's picked year permutation
    (core/year_splits.py), one bar per 21 (every phase offset averaged). Nothing is re-tuned here. Test years alone are reported too
    (`test_years_only`): they never influenced anything except, with the validation years, the pick of the permutation.
    Same keys as walk_forward_validation (which re-tuned its own thresholds over time blocks and is kept only for the research modules).
    """
    years = [int(y) for y in list(val_years) + list(test_years)]
    if not years:
        return {"available": False, "reason": "no picked year permutation yet (Scenario 2 picks it)"}
    yr = pd.to_datetime(df["date"]).dt.year
    sub = df[yr.isin(years)].reset_index(drop=True)
    if sub.empty:
        return {"available": False, "reason": "no exported bar falls in the held-out years"}
    pooled = sub.assign(
        wf_dir=sub["active_dir"].astype(int),
        wf_long=np.where(sub["active_dir"] == 1, 1, 0),
        wf_short=np.where(sub["active_dir"] == -1, -1, 0),
        all_long=1,
    )
    acc = non_overlapping_accuracy(pooled, "wf_dir")
    if not acc.get("available") or acc["independent_trades"] < MIN_WF_TRADES:
        return {"available": False, "reason": f"the held-out years hold fewer than {MIN_WF_TRADES} independent signals: no measurable edge"}
    test = pooled[pd.to_datetime(pooled["date"]).dt.year.isin([int(y) for y in test_years])]
    return {
        "available": True,
        "method": "heldout_years",
        "validation_years": [int(y) for y in val_years],
        "test_years": [int(y) for y in test_years],
        "oos_bars": int(len(pooled)),
        "oos_signals": _score(pooled, "wf_dir")["n"],
        "coverage_pct": round(_score(pooled, "wf_dir")["n"] / max(len(pooled), 1) * 100, 1),
        "accuracy": acc,
        "test_years_only": non_overlapping_accuracy(test, "wf_dir") if not test.empty else {"available": False},
        "raw_vote_baseline": non_overlapping_accuracy(pooled, "raw_dir"),
        "long_calls": non_overlapping_accuracy(pooled, "wf_long"),
        "short_calls": non_overlapping_accuracy(pooled, "wf_short"),
        "always_long_pct": non_overlapping_accuracy(pooled, "all_long").get("accuracy_pct"),
        "baseline_same_mix_pct": _same_mix_baseline(pooled),
        "note": ("MATLAB's votes with its TRAIN-year thresholds, scored on the validation + test years of the picked permutation; nothing "
                 "re-tuned. The validation years guided the model selection and, with the test years, the pick of the permutation, so "
                 "this is still slightly optimistic; test_years_only is the cleanest figure."),
    }


def walk_forward_validation(
    df: pd.DataFrame,
    train_frac: float = 0.5,
    n_folds: int = 4,
    min_signals: int = 12,
    min_coverage: float = 0.10,
    grid: Optional[Sequence[float]] = None,
    return_frame: bool = False,
) -> Dict[str, Any]:
    """
    Expanding-window walk-forward: thresholds are tuned on everything before a cutoff (minus a
    HORIZON-bar embargo, because labels look 21 days ahead) and applied unchanged to the next block.
    Only the later blocks are scored, so the result is a genuine out-of-sample accuracy for the
    threshold-selection step. Ensemble features/hyperparameters were still fitted on the full history
    upstream, so this removes threshold overfit but not that residual bias (flagged in the output).
    """
    grid = list(grid) if grid is not None else [round(x, 2) for x in np.arange(0.20, 0.96, 0.05)]
    n = len(df)
    first_cut = int(n * train_frac)
    if n < 200 or first_cut < 100:
        return {"available": False, "reason": "not enough bars for walk-forward"}
    fold_size = max((n - first_cut) // n_folds, HORIZON * 2)
    folds: List[Dict[str, Any]] = []
    oos_parts: List[pd.DataFrame] = []
    use_per_side = "coherence" in df.columns
    cut = first_cut
    while cut + HORIZON < n:
        test = df.iloc[cut : min(cut + fold_size, n)]
        train = df.iloc[: max(cut - HORIZON, 0)]
        if not test.empty:
            if use_per_side:
                gate_map = _tune_thresholds_per_side(train, grid)
                wf_dir = np.zeros(len(test), dtype=int)
                reg_v = test["regime"].values
                raw_v = test["raw_dir"].values
                conf_v = test["confidence"].values
                coh_v = test["coherence"].values
                for i in range(len(test)):
                    c_th, h_th = gate_map.get((int(reg_v[i]), int(raw_v[i])), (float("inf"), float("inf")))
                    if conf_v[i] >= c_th and coh_v[i] >= h_th:
                        wf_dir[i] = int(raw_v[i])
                scored = test.assign(wf_dir=wf_dir)
                th_list = [
                    None if math.isinf(min(gate_map[(r, 1)][0], gate_map[(r, -1)][0])) else min(gate_map[(r, 1)][0], gate_map[(r, -1)][0])
                    for r in (1, 2, 3)
                ]
            else:
                th = _tune_thresholds(train, grid, min_signals, min_coverage)
                if th is None:
                    th = [float("inf")] * 3
                thr = test["regime"].map({1: th[0], 2: th[1], 3: th[2]}).astype(float)
                scored = test.assign(wf_dir=np.where(test["confidence"] >= thr, test["raw_dir"], 0))
                th_list = [None if math.isinf(x) else x for x in th]

            sc = non_overlapping_accuracy(scored, "wf_dir")
            folds.append(
                {
                    "start": test["date"].iloc[0].strftime("%Y-%m-%d"),
                    "end": test["date"].iloc[-1].strftime("%Y-%m-%d"),
                    "thresholds": th_list,
                    "signals": _score(scored, "wf_dir")["n"],
                    "accuracy_pct": sc.get("accuracy_pct") if sc.get("available") else None,
                }
            )
            oos_parts.append(scored)
        cut += fold_size
    if not oos_parts:
        return {"available": False, "reason": "no fold produced tradable thresholds"}
    pooled = pd.concat(oos_parts)
    pooled = pooled.assign(
        wf_long=np.where(pooled["wf_dir"] == 1, 1, 0),
        wf_short=np.where(pooled["wf_dir"] == -1, -1, 0),
        all_long=1,
    )
    pooled_acc = non_overlapping_accuracy(pooled, "wf_dir")
    pooled_raw = non_overlapping_accuracy(pooled, "raw_dir")
    long_calls = non_overlapping_accuracy(pooled, "wf_long")
    short_calls = non_overlapping_accuracy(pooled, "wf_short")
    always_long = non_overlapping_accuracy(pooled, "all_long")
    frame_cols = ["date", "raw_dir", "wf_dir", "confidence", "regime", "actual_dir", "actual_cum_return"]
    extra = {"frame": pooled[frame_cols].reset_index(drop=True)} if return_frame else {}
    if not pooled_acc.get("available") or pooled_acc["independent_trades"] < MIN_WF_TRADES:
        return {
            "available": False,
            "reason": f"walk-forward left fewer than {MIN_WF_TRADES} independent signals: no measurable edge",
            "folds": folds,
            **extra,
        }
    return {
        **extra,
        "available": True,
        "train_frac": train_frac,
        "folds": folds,
        "oos_bars": int(len(pooled)),
        "oos_signals": _score(pooled, "wf_dir")["n"],
        "coverage_pct": round(_score(pooled, "wf_dir")["n"] / max(len(pooled), 1) * 100, 1),
        "accuracy": pooled_acc,
        "raw_vote_baseline": pooled_raw,
        "long_calls": long_calls,
        "short_calls": short_calls,
        # Trivial baselines over the SAME period: always long, and a random caller with the model's
        # long/short mix. Accuracy only means skill if it beats these, not if it beats 50%.
        "always_long_pct": always_long.get("accuracy_pct"),
        "baseline_same_mix_pct": _same_mix_baseline(pooled),
        "note": (
            "Thresholds re-tuned on data before each cutoff (21-bar embargo) and scored only on the "
            "later block. Feature/ensemble selection upstream saw the asset's train and validation years, which "
            "are spread over the whole history (only its test years were never used), so this still "
            "slightly overstates live performance."
        ),
    }


SHRINK_TRADES = 40.0       # pseudo-trades of prior weight when shrinking a hit rate toward its base rate
P_WIN_BOUNDS = (0.30, 0.65)


def _directional(block: Optional[Dict[str, Any]], prior: float) -> Dict[str, Any]:
    """
    Win probability for one direction: the walk-forward hit rate of that direction's calls, shrunk
    toward that direction's BASE RATE (how often the market simply moved that way) by n / (n + 40).
    With no calls the answer is the base rate itself. `edge_proven` requires the lower 95% bound of the
    hit rate to beat the base rate, i.e. the model adds something over "always long" / "always short".
    """
    if not block or not block.get("available"):
        p = prior
        return {"p_win": round(min(max(p, P_WIN_BOUNDS[0]), P_WIN_BOUNDS[1]), 4), "base_rate_pct": round(prior * 100, 1),
                "independent_trades": 0, "edge_proven": False}
    n = max(int(block["independent_trades"]), 0)
    p = prior + (block["accuracy_pct"] / 100.0 - prior) * n / (n + SHRINK_TRADES)
    return {
        "p_win": round(min(max(p, P_WIN_BOUNDS[0]), P_WIN_BOUNDS[1]), 4),
        "base_rate_pct": round(prior * 100, 1),
        "point_estimate_pct": block["accuracy_pct"],
        "lower_95_pct": block["ci95"]["low"],
        "independent_trades": n,
        "edge_proven": bool(block["ci95"]["low"] > prior * 100),
    }


def honest_win_probability(result: Dict[str, Any]) -> Dict[str, Any]:
    """
    Win probabilities a sizing routine may use, SEPARATELY for longs and shorts (a short on an asset
    that drifts up wins far less often than a long). Source is the walk-forward result; each side is
    shrunk toward its own base rate, not toward 50%. Unproven edges only ever get a "probe" position.

    Returned keys: p_win_long / p_win_short (use these), long / short (detail), and p_win / edge_proven
    for the whole signal set (kept for older readers).
    """
    up = result.get("base_rate_up_pct")
    prior_up = (up / 100.0) if up is not None else 0.5
    wf = result.get("walk_forward")
    if wf is None or not wf.get("available"):
        # No walk-forward evidence (or it found nothing tradable): the honest answer is the base rate.
        src = "walk_forward_no_edge" if wf is not None else "none"
        lng, sht = _directional(None, prior_up), _directional(None, 1 - prior_up)
        return {"source": src, "p_win_long": lng["p_win"], "p_win_short": sht["p_win"], "long": lng, "short": sht,
                "p_win": 0.50, "edge_proven": False, "base_rate_up_pct": round(prior_up * 100, 1)}
    lng = _directional(wf.get("long_calls"), prior_up)
    sht = _directional(wf.get("short_calls"), 1 - prior_up)
    block = wf["accuracy"]
    mix = wf.get("baseline_same_mix_pct") or 50.0
    n = max(int(block["independent_trades"]), 0)
    p_all = mix / 100 + (block["accuracy_pct"] / 100.0 - mix / 100) * n / (n + SHRINK_TRADES)
    return {
        "source": "walk_forward",
        "p_win_long": lng["p_win"],
        "p_win_short": sht["p_win"],
        "long": lng,
        "short": sht,
        "p_win": round(min(max(p_all, P_WIN_BOUNDS[0]), P_WIN_BOUNDS[1]), 4),
        "point_estimate_pct": block["accuracy_pct"],
        "lower_95_pct": block["ci95"]["low"],
        "independent_trades": n,
        "baseline_same_mix_pct": mix,
        "base_rate_up_pct": round(prior_up * 100, 1),
        # Proven only if even the pessimistic bound beats a direction-blind caller with the same mix.
        "edge_proven": bool(block["ci95"]["low"] > mix),
    }


def direction_inputs(sizing_inputs: Dict[str, Any], direction: str) -> Dict[str, Any]:
    """{'p_win', 'edge_proven'} for a LONG or SHORT, falling back to the combined figures in old files."""
    key = "long" if str(direction).upper() == "LONG" else "short"
    side = sizing_inputs.get(key)
    if isinstance(side, dict) and "p_win" in side:
        return {"p_win": float(side["p_win"]), "edge_proven": bool(side.get("edge_proven")),
                "source": f"{sizing_inputs.get('source', 'none')}:{key}"}
    return {"p_win": float(sizing_inputs.get("p_win", 0.5)), "edge_proven": bool(sizing_inputs.get("edge_proven")),
            "source": sizing_inputs.get("source", "none")}


def edge_status(result: Dict[str, Any]) -> Dict[str, Any]:
    """
    One plain-language verdict on whether the KNN signal for this asset has shown skill in walk-forward:
      no_edge   - walk-forward found nothing tradable, or its accuracy does not beat the trivial callers over
                  the same period: a direction-blind caller with the same long/short mix, always long, 50%;
      unproven  - it beats them, but the 95% lower bound does not;
      supported - even the lower bound beats them (rare with only 30-60 independent trades per asset).
    """
    wf = result.get("walk_forward")
    if not wf or not wf.get("available"):
        return {"level": "no_edge", "label": "No measurable edge",
                "reason": "the held-out years left too few signals to measure any edge"}
    block = wf["accuracy"]
    acc = float(block["accuracy_pct"])
    mix = float(wf.get("baseline_same_mix_pct") or 50.0)
    hold = float(wf.get("always_long_pct") or 50.0)
    bar = max(mix, hold, 50.0)
    n = block.get("independent_trades")
    against = f"a direction-blind caller ({mix}%) and always long ({hold}%)"
    if acc <= bar:
        return {"level": "no_edge", "label": "No edge",
                "reason": f"held-out years {acc}% does not beat {against} over {n} independent trades"}
    if float(block["ci95"]["low"]) <= bar:
        return {"level": "unproven", "label": "Unproven",
                "reason": f"held-out years {acc}% beats {against}, but the 95% lower bound "
                          f"({block['ci95']['low']}%) does not clear {bar}% ({n} independent trades)"}
    return {"level": "supported", "label": "Edge supported",
            "reason": f"held-out years {acc}% with 95% lower bound {block['ci95']['low']}% above {against} ({n} independent trades)"}


def validate_asset(asset_id: str, data_dir: Optional[Path] = None) -> Dict[str, Any]:
    df = load_predictions(asset_id, data_dir)
    if df is None or df.empty:
        return {"available": False, "asset_id": asset_id.upper(), "reason": "no per-bar OOS export; re-run backtest"}
    raw = non_overlapping_accuracy(df, "raw_dir")
    active = non_overlapping_accuracy(df, "active_dir")
    naive = _score(df, "active_dir")
    hy = heldout_years(asset_id, data_dir)
    result: Dict[str, Any] = {
        "available": True,
        "asset_id": asset_id.upper(),
        "bars": int(len(df)),
        # Prior for win probabilities: how often the asset simply rose over 21 days in its history.
        "base_rate_up_pct": round(up_rate(df) * 100, 1) if up_rate(df) is not None else None,
        "naive_active_accuracy_pct": round(naive["wins"] / naive["n"] * 100, 1) if naive["n"] else 0.0,
        "raw_vote": raw,
        "active_vote": active,
        "fixed_blocks": fixed_block_accuracy(df, "active_dir"),
        "calibration": confidence_calibration(df, "active_dir"),
        # The honest figure (key kept for its readers): MATLAB's own votes on the held-out years of the picked permutation.
        "walk_forward": heldout_vote_accuracy(df, hy["validation"], hy["test"]),
        "note": (
            "naive_active_accuracy counts every overlapping bar of the whole history: treat it as an upper bound. walk_forward is "
            "the honest figure: MATLAB's votes on the validation + test years of the picked permutation (test_years_only: the "
            "test years alone)."
        ),
    }
    ho = holdout_years_accuracy(df, hy["validation"] + hy["test"])
    if ho is not None:
        result["holdout_years"] = ho
    result["sizing_inputs"] = honest_win_probability(result)
    result["edge_status"] = edge_status(result)
    return result


def holdout_years_accuracy(df: pd.DataFrame, years: Sequence[int]) -> Optional[Dict[str, Any]]:
    """Validation + test years of the asset's picked year permutation (core/year_splits.py, core/training_split.py): no bar of them is ever
    a neighbour, the test years never influenced the tuning, and the validation years only guided the model selection, but these years also
    picked the permutation, so the figure is optimistic. Compared with always long on the same bars. None before a pick or when no bar falls in them."""
    if not years or df is None or df.empty or "date" not in df:
        return None
    sub = df[pd.to_datetime(df["date"]).dt.year.isin(list(years))]
    if sub.empty:
        return None
    return {"years": [int(y) for y in years],
            "years_in_export": sorted(int(y) for y in pd.to_datetime(sub["date"]).dt.year.unique()),
            "bars": int(len(sub)),
            "active_vote": non_overlapping_accuracy(sub, "active_dir"),
            "always_long": non_overlapping_accuracy(sub.assign(all_long=1), "all_long"),
            "note": ("Validation + test years of the asset's picked permutation (core/year_splits.py): the test years never influenced the "
                     "tuning, but the permutation itself was picked on these years, so read them as an optimistic figure.")}


def write_sizing_inputs(asset_id: str, data_dir: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Persist the honest win probability next to the OOS export so trade_signal.m can read it."""
    res = validate_asset(asset_id, data_dir)
    if not res.get("available"):
        return None
    out = Path(data_dir or MATLAB_DATA_DIR) / f"{asset_id.strip().upper()}_honest_validation.json"
    out.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    return res
