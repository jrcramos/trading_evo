"""
Scenario 2's refresh of the walk-forward reports, run after MATLAB's backtest_knn.m (matlab_engine/run_pipeline.m, core/pipeline.py,
core/research_refresh.py): from <ASSET>_oos_predictions.csv - MATLAB's own walk-forward votes, used as they are - it writes the
honest validation report (<ASSET>_honest_validation.json, core/validation.py), the backtest export (<ASSET>_backtest.json, 1 / 21
overlapping cohort scaling) and the asset-lab policies (core/asset_lab.py).

Until 2026-10-23 this step first REWROTE the votes in <ASSET>_oos_predictions.csv: a hybrid of research models (ORC-PNAS, MDR S-Map,
macro DWB, ETH/BTC bear debiasing, WTOIL storage reversion) replaced the daily KNN's direction on 7-37% of the days and nudged its
confidence, and a Python threshold walk-forward replaced which days were active (17-35% of the days changed). The live card never
used those models, so the walk-forward accuracy, the Kelly win rate, the policies and the tuned directions described another signal
than the one traded (BRK_B: never active live, active 28.5% of the days in the file). Removed (user decision 2026-10-23).
"""

import logging
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger("OmniKNN-honest_refresh")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.analog_engine import MATLAB_DATA_DIR
from core.validation import write_sizing_inputs, HORIZON
from core.asset_lab import run_all
from core.timesfm_backtest import ASSETS


def build_realistic_backtest_json(asset_id: str, oos_df: pd.DataFrame) -> Dict:
    """
    Rebuilds `<ASSET>_backtest.json` using the honest 1/forecast_len overlapping cohort scaling
    (matching our fixed `simulate_model_trades.m` and `backtest_knn.m`).
    """
    aid = asset_id.strip().upper()
    bt_path = MATLAB_DATA_DIR / f"{aid}_backtest.json"
    existing = {}
    if bt_path.exists():
        try:
            existing = json.loads(bt_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    df = oos_df.copy().reset_index(drop=True)
    n_total = len(df)
    active_mask = df["active_dir"] != 0
    traded = df[active_mask].copy()
    num_trades = int(len(traded))
    abstain_trades = int(n_total - num_trades)
    coverage_pct = round(num_trades / max(n_total, 1) * 100.0, 1)

    trade_preds = traded["active_dir"].values.astype(float)
    trade_actual = traded["actual_cum_return"].values.astype(float)
    trade_returns = trade_preds * trade_actual

    wins = trade_returns > 0
    losses = trade_returns < 0
    win_rate = float(np.mean(wins) * 100.0) if num_trades > 0 else 0.0
    dir_acc = win_rate

    gross_wins = float(np.sum(trade_returns[wins]))
    gross_losses = float(abs(np.sum(trade_returns[losses])))
    profit_factor = round(gross_wins / gross_losses, 2) if gross_losses > 1e-8 else 2.0

    # Non-overlapping / cohort-scaled Sharpe, Sortino, Equity, CAGR, and Max Drawdown
    cohort_scale = 1.0 / float(HORIZON)
    daily_strat_ret = (df["active_dir"].values.astype(float) * df["actual_cum_return"].values.astype(float)) * cohort_scale

    mean_d = float(np.mean(daily_strat_ret))
    std_d = float(np.std(daily_strat_ret)) + 1e-9
    ann_factor = math.sqrt(252.0)
    sharpe = round((mean_d / std_d) * ann_factor, 2)

    down_d = daily_strat_ret[daily_strat_ret < 0]
    down_std = float(np.sqrt(np.mean(down_d ** 2))) if len(down_d) > 0 else std_d
    sortino = round((mean_d / max(down_std, 1e-9)) * ann_factor, 2)

    equity_curve_arr = np.exp(np.cumsum(daily_strat_ret))
    total_return_pct = round(float((equity_curve_arr[-1] - 1.0) * 100.0), 2)
    peaks = np.maximum.accumulate(equity_curve_arr)
    dd_arr = (peaks - equity_curve_arr) / np.maximum(peaks, 1e-9)
    max_dd_pct = round(float(np.max(dd_arr) * 100.0), 2)

    years_span = max(n_total / 252.0, 1.0)
    cagr = round(float((equity_curve_arr[-1] ** (1.0 / years_span) - 1.0) * 100.0), 2)
    starting_cap = 10000
    final_eq = round(float(starting_cap * equity_curve_arr[-1]), 2)

    step_eq = max(1, n_total // 60)
    bench_cum = np.exp(np.cumsum(df["actual_cum_return"].values.astype(float) * cohort_scale))
    eq_pts = []
    for idx in range(0, n_total, step_eq):
        eq_pts.append({
            "date": str(df.loc[idx, "date"])[:10],
            "equity": round(float(starting_cap * equity_curve_arr[idx]), 2),
            "benchmark": round(float(starting_cap * bench_cum[idx]), 2),
        })

    recent_tr = []
    recent_pool = traded.iloc[-min(len(traded), 25 * 4) :: 4].tail(25)
    for _, r in recent_pool.iterrows():
        p_dir = int(r["active_dir"])
        act_ret = float(r["actual_cum_return"])
        pnl_pct = round(p_dir * act_ret * 100.0, 2)
        recent_tr.append({
            "date": str(r["date"])[:10],
            "regime": int(r["regime"]),
            "direction": "LONG" if p_dir == 1 else "SHORT",
            "confidence": round(float(r["confidence"]) * 100.0, 1),
            "threshold": 55.0,
            "pnl_pct": pnl_pct,
            "dollar_pnl": round(starting_cap * pnl_pct / 100.0, 2),
            "result": "WIN" if pnl_pct >= 0 else "LOSS",
        })

    out = dict(existing)
    out.update({
        "asset_id": aid,
        "forecast_len": HORIZON,
        "total_tested_cycles": int(n_total),
        "active_trades": num_trades,
        "abstain_trades": abstain_trades,
        "coverage_pct": coverage_pct,
        "directional_accuracy_pct": round(dir_acc, 2),
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": profit_factor,
        "sharpe": sharpe,
        "sortino": sortino,
        "net_return_pct": total_return_pct,
        "cagr": cagr,
        "max_drawdown_pct": max_dd_pct,
        "starting_capital": starting_cap,
        "final_equity": final_eq,
        "equity_curve": eq_pts,
        "recent_trades": recent_tr,
    })
    bt_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def refresh_single_asset_wf_and_backtest(aid: str) -> Dict[str, Any]:
    """
    From MATLAB's walk-forward votes in <ASSET>_oos_predictions.csv (read only): updates <ASSET>_honest_validation.json via
    write_sizing_inputs and <ASSET>_backtest.json with realistic 1x cohort-scaled compounding.
    """
    aid = aid.strip().upper()
    oos_csv = MATLAB_DATA_DIR / f"{aid}_oos_predictions.csv"
    if not oos_csv.exists():
        return {}
    oos = pd.read_csv(oos_csv)

    val_res = write_sizing_inputs(aid, MATLAB_DATA_DIR)
    wf = val_res.get("walk_forward", {})
    wf_acc = wf.get("accuracy", {}).get("accuracy_pct")
    raw_acc = val_res.get("raw_vote", {}).get("accuracy_pct")
    act_acc = val_res.get("active_vote", {}).get("accuracy_pct")
    edge_lbl = val_res.get("edge_status", {}).get("label")

    bt_res = build_realistic_backtest_json(aid, oos)

    return {
        "asset": aid,
        "raw_vote_pct": raw_acc,
        "active_vote_pct": act_acc,
        "walk_forward_pct": wf_acc,
        "wf_long_pct": wf.get("long_calls", {}).get("accuracy_pct"),
        "wf_short_pct": wf.get("short_calls", {}).get("accuracy_pct"),
        "edge_status": edge_lbl,
        "bt_cagr_pct": bt_res.get("cagr"),
        "bt_sharpe": bt_res.get("sharpe"),
        "bt_maxdd_pct": bt_res.get("max_drawdown_pct"),
        "backtest": bt_res,
        "validation": val_res,
    }


def main(target_assets: Optional[List[str]] = None):
    t0 = time.time()
    args = [a.upper() for a in (target_assets or sys.argv[1:]) if not a.startswith("--")]
    assets_to_run = args if args else ASSETS

    print("=" * 115)
    print(f"REFRESHING HONEST WALK-FORWARD VALIDATION, POLICIES & BACKTEST JSONS (MATLAB's votes as they are): {', '.join(assets_to_run)}")
    print("=" * 115)

    removed = 0
    for f in MATLAB_DATA_DIR.glob("*_analog_history*.json"):
        try:
            f.unlink()
            removed += 1
        except Exception as e:
            logger.debug(f"best-effort step skipped ({type(e).__name__}: {e})")
    if removed > 0:
        print(f"[Cache Cleanup] Removed {removed} stale *_analog_history*.json files.")

    summary_rows = []
    for aid in assets_to_run:
        t_a = time.time()
        res = refresh_single_asset_wf_and_backtest(aid)
        if not res:
            continue
        res["elapsed_s"] = round(time.time() - t_a, 1)
        summary_rows.append(res)
        fmt = lambda v, w: f"{v:{w}}" if isinstance(v, (int, float)) else f"{'n/a':>{len(format(0.0, w))}}"
        print(
            f"  {aid:8s} | Raw: {fmt(res['raw_vote_pct'], '5.1f')}% | Active: {fmt(res['active_vote_pct'], '5.1f')}% "
            f"| Walk-Forward: {fmt(res['walk_forward_pct'], '5.1f')}% | BT Sharpe: {fmt(res['bt_sharpe'], '4.2f')} "
            f"| BT CAGR: {fmt(res['bt_cagr_pct'], '6.2f')}% | MaxDD: {fmt(res['bt_maxdd_pct'], '5.2f')}% ({res['elapsed_s']:.1f}s)"
        )

    run_all(data_dir=MATLAB_DATA_DIR)
    print("\n[Asset Lab] Refreshed `<ASSET>_policy.json` files and `ASSET_OPTIMIZATION_PLAYBOOK.md`.")
    print("=" * 115)
    summary_df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("backtest", "validation")} for r in summary_rows])
    print(summary_df.to_string(index=False))
    print(f"Completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
