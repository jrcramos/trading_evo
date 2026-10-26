"""
Portfolio Analytics & Live Mark-to-Market Engine
Calculates institutional performance metrics (Sharpe, Sortino, Profit Factor,
Max Drawdown, Expectancy), builds cumulative equity curves with benchmark overlays
(S&P 500 & BTC), and evaluates open positions in real-time against live quotes.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from core import trade_costs
from core.data_engine import load_assets_registry
from core.horizon import bars_elapsed
from core.journal import TradeJournal
from core.live_scoreboard import build_scoreboard

logger = logging.getLogger(__name__)

MATLAB_DATA_DIR = Path(__file__).resolve().parent.parent / "matlab_engine" / "data"


def calculate_risk_metrics(
    pnl_series: List[float],
    dates: Optional[List[str]] = None,
    risk_free_rate: float = 0.04,
) -> Dict[str, Any]:
    """
    Computes professional quantitative risk and performance metrics
    from a sequence of trade percentage returns.
    """
    if not pnl_series:
        return {
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "profit_factor": 0.0,
            "win_rate": 0.0,
            "max_drawdown_pct": 0.0,
            "max_drawdown_dollar": 0.0,
            "expectancy_pct": 0.0,
            "payoff_ratio": 0.0,
            "avg_win_pct": 0.0,
            "avg_loss_pct": 0.0,
            "calmar_ratio": 0.0,
            "total_trades": 0,
            "winning_trades": 0,
            "losing_trades": 0,
        }

    arr = np.array(pnl_series, dtype=float)
    total_trades = len(arr)
    wins = arr[arr > 0]
    losses = arr[arr < 0]

    n_wins = len(wins)
    n_losses = len(losses)
    win_rate = (n_wins / total_trades) * 100.0 if total_trades > 0 else 0.0

    gross_profit = float(np.sum(wins)) if n_wins > 0 else 0.0
    gross_loss = float(abs(np.sum(losses))) if n_losses > 0 else 0.0

    profit_factor = round(gross_profit / gross_loss, 2) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0)

    avg_win = float(np.mean(wins)) if n_wins > 0 else 0.0
    avg_loss = float(abs(np.mean(losses))) if n_losses > 0 else 0.0
    payoff_ratio = round(avg_win / avg_loss, 2) if avg_loss > 0 else (99.0 if avg_win > 0 else 0.0)

    # Expectancy (% per trade)
    expectancy_pct = (win_rate / 100.0 * avg_win) - ((1.0 - win_rate / 100.0) * avg_loss)

    # Return sequence metrics
    mean_ret = float(np.mean(arr))
    std_ret = float(np.std(arr)) if len(arr) > 1 else 0.0

    # Downside deviation for Sortino (only negative returns)
    downside_returns = arr[arr < 0]
    downside_std = float(np.std(downside_returns)) if len(downside_returns) > 1 else (std_ret if std_ret > 0 else 1.0)

    # Annualized Sharpe (~17 active cycles per year)
    annualization_factor = np.sqrt(17.0)
    rf_per_trade = (risk_free_rate / 17.0) * 100.0

    if std_ret > 0:
        sharpe = round(float((mean_ret - rf_per_trade) / std_ret * annualization_factor), 2)
    else:
        sharpe = 0.0

    if downside_std > 0:
        sortino = round(float((mean_ret - rf_per_trade) / downside_std * annualization_factor), 2)
    else:
        sortino = 0.0

    # Max Drawdown from percentage compounding
    equity_curve = np.cumprod(1.0 + (arr / 100.0))
    peaks = np.maximum.accumulate(equity_curve)
    drawdowns = (peaks - equity_curve) / peaks * 100.0
    max_dd = float(np.max(drawdowns)) if len(drawdowns) > 0 else 0.0

    # Calmar Ratio: Cumulative Return / Max Drawdown
    total_cum_ret = float((equity_curve[-1] - 1.0) * 100.0) if len(equity_curve) > 0 else 0.0
    calmar = round(total_cum_ret / max_dd, 2) if max_dd > 0 else (total_cum_ret if total_cum_ret > 0 else 0.0)

    return {
        "sharpe_ratio": max(sharpe, -5.0),
        "sortino_ratio": max(sortino, -5.0),
        "profit_factor": profit_factor,
        "win_rate": round(win_rate, 1),
        "max_drawdown_pct": round(max_dd, 2),
        "expectancy_pct": round(expectancy_pct, 2),
        "payoff_ratio": payoff_ratio,
        "avg_win_pct": round(avg_win, 2),
        "avg_loss_pct": round(avg_loss, 2),
        "calmar_ratio": calmar,
        "total_trades": total_trades,
        "winning_trades": n_wins,
        "losing_trades": n_losses,
        "gross_profit_pct": round(gross_profit, 2),
        "gross_loss_pct": round(gross_loss, 2),
    }


def evaluate_active_positions(
    journal_records: List[Dict[str, Any]],
    live_prices: Dict[str, float],
    default_capital_per_trade: float = 100.0,             # 10% of the $1,000 default capital
) -> List[Dict[str, Any]]:
    """
    Evaluates currently open / active trades in real time against latest live market quotes.
    Calculates live unrealized PnL, dollar PnL, progress to TP/SL, and trade status.
    """
    active_positions = []
    seen_trade_ids = set()

    for r in journal_records:
        dir_raw = str(r.get("direction", "")).upper()
        if dir_raw not in ("LONG", "SHORT"):
            continue

        outcome = str(r.get("outcome", "")).upper()
        status = str(r.get("status", "")).upper()
        is_active = (outcome == "ACTIVE") or ("ACTIVE" in status and "WIN" not in status and "LOSS" not in status)

        if not is_active:
            continue

        asset_id = str(r.get("asset_id", "")).upper().strip()
        rec_id = r.get("id") or f"{asset_id}_{r.get('date')}_{r.get('entry_price')}"
        if rec_id in seen_trade_ids:
            continue
        seen_trade_ids.add(rec_id)

        entry_price = float(r.get("entry_price") or 0.0)
        tp_price = float(r.get("take_profit") or 0.0)
        sl_price = float(r.get("stop_loss") or 0.0)

        if entry_price <= 0:
            continue

        # Look up current live price
        current_price = live_prices.get(asset_id, 0.0)
        if current_price <= 0 and asset_id == "BTC":
            current_price = live_prices.get("BTCUSDT", entry_price)
        if current_price <= 0:
            current_price = entry_price

        # Calculate unrealized PnL %
        if dir_raw == "LONG":
            unrealized_pct = ((current_price - entry_price) / entry_price) * 100.0
        else:
            unrealized_pct = ((entry_price - current_price) / entry_price) * 100.0
        # Net of costs, the same basis the journal uses when the trade closes (core/trade_costs.py)
        _held = trade_costs.days_between(str(r.get("date") or r.get("logged_at") or "")[:10],
                                         datetime.now(timezone.utc).strftime("%Y-%m-%d"))
        unrealized_pct -= trade_costs.round_trip_pct(dir_raw, _held, asset_id=r.get("asset_id"))

        # Position size: the notional the trade was recorded at (margin x leverage), or for rows with no recorded size
        # the standard size (a stop-out costs 2% of capital): the SAME rule the journal uses for realized P&L, so a
        # floating result and the result it later closes at are measured on one basis. Only a row with neither a size
        # nor a usable stop falls back to `default_capital_per_trade`.
        kelly_info = r.get("kelly_sizing") or {}
        margin_usd = float(kelly_info.get("recommended_position_usd") or 0.0)
        leverage = float(kelly_info.get("effective_leverage") or 1.0)
        has_stop = entry_price > 0 and sl_price > 0 and abs(entry_price - sl_price) > 1e-9
        if margin_usd > 0 and leverage > 0:
            pos_usd = float(TradeJournal._position_notional(r))
        elif has_stop:
            pos_usd = float(TradeJournal._position_notional(r))
            margin_usd, leverage = pos_usd, 1.0
        else:
            pos_usd = default_capital_per_trade
            margin_usd, leverage = pos_usd, 1.0

        dollar_pnl = round(pos_usd * (unrealized_pct / 100.0), 2)

        # Gauge: where the live price sits on the SL -> TP band (0% = at SL, 100% = at TP) and where the entry sits.
        # That is a position on a band, NOT progress toward the target, so it is reported separately from
        # `progress_to_tp_pct` (signed distance travelled from entry toward TP; negative = moving toward the stop).
        sgn = 1.0 if dir_raw == "LONG" else -1.0
        band = sgn * (tp_price - sl_price) if tp_price > 0 and sl_price > 0 else 0.0
        if band > 1e-12:
            gauge_pct = sgn * (current_price - sl_price) / band * 100.0
            entry_gauge_pct = sgn * (entry_price - sl_price) / band * 100.0
        else:
            gauge_pct, entry_gauge_pct = 50.0, 50.0
        gauge_pct = max(0.0, min(100.0, gauge_pct))
        entry_gauge_pct = max(0.0, min(100.0, entry_gauge_pct))

        tp_dist_pct = abs(tp_price - entry_price) / entry_price * 100.0 if tp_price > 0 else 0.0
        sl_dist_pct = abs(entry_price - sl_price) / entry_price * 100.0 if sl_price > 0 else 0.0
        progress_to_tp = (unrealized_pct / tp_dist_pct * 100.0) if tp_dist_pct > 1e-9 else 0.0
        r_multiple = (unrealized_pct / sl_dist_pct) if sl_dist_pct > 1e-9 else 0.0

        # Days in trade, counted in BARS (weekends do not count for equities, indices, gold and FX)
        entry_date_str = str(r.get("date") or r.get("logged_at") or "")[:10]
        days_in_trade = bars_elapsed(asset_id, entry_date_str) if entry_date_str else 1

        active_positions.append({
            "id": r.get("id"),
            "asset_id": asset_id,
            "asset_name": r.get("asset_name", asset_id),
            "direction": dir_raw,
            "entry_date": entry_date_str,
            "exit_date": r.get("exit_date", "21 Days"),
            "days_active": days_in_trade,
            "max_days": 21,
            "entry_price": entry_price,
            "current_price": current_price,
            "take_profit": tp_price,
            "stop_loss": sl_price,
            "unrealized_pct": round(unrealized_pct, 2),
            "unrealized_dollar": dollar_pnl,
            "position_size_usd": round(pos_usd, 2),
            "margin_usd": round(margin_usd, 2),
            "leverage": leverage,
            "tp_distance_pct": round(tp_dist_pct, 2),
            "sl_distance_pct": round(sl_dist_pct, 2),
            "progress_to_tp_pct": round(progress_to_tp, 1),
            "r_multiple": round(r_multiple, 2),
            "entry_gauge_pct": round(entry_gauge_pct, 1),
            "confidence": float(r.get("confidence") or 0.0),
            "regime_name": r.get("regime_name", "ACTIVE REGIME"),
            "gauge_pct": round(gauge_pct, 1),
            "status": f"{'+' if unrealized_pct >= 0 else ''}{unrealized_pct:.2f}% (Day {days_in_trade}/21)",
        })

    # Sort by absolute dollar PnL descending
    active_positions.sort(key=lambda x: abs(x["unrealized_dollar"]), reverse=True)
    return active_positions


def build_portfolio_equity_series(
    closed_trades: List[Dict[str, Any]],
    initial_capital: float = 1000.0,
    timeframe: str = "ALL",
    floating_dollar: float = 0.0,
) -> Dict[str, Any]:
    """
    Builds chronological portfolio equity curve, underwater drawdown curve,
    and benchmark comparison curves (S&P 500 & Bitcoin).
    `floating_dollar` is the open trades' mark-to-market result: it is added on today's date so the last point of the
    curve is the live account value (realized + floating), not just what has closed.
    """
    floating_dollar = float(floating_dollar or 0.0)
    if not closed_trades and not floating_dollar:
        empty_bms = {
            cfg["id"]: {
                "id": cfg["id"],
                "name": cfg["name"],
                "color": cfg["color"],
                "series": [initial_capital],
                "latest_return_pct": 0.0,
            }
            for cfg in BENCHMARK_CONFIGS
        }
        return {
            "dates": [datetime.now(timezone.utc).strftime("%Y-%m-%d")],
            "equity": [initial_capital],
            "drawdown": [0.0],
            "sp500_benchmark": [initial_capital],
            "btc_benchmark": [initial_capital],
            "benchmarks": empty_bms,
            "initial_capital": initial_capital,
            "current_equity": initial_capital,
            "total_dollar_gain": 0.0,
            "total_percent_gain": 0.0,
        }

    valid_trades = []
    for t in closed_trades:
        d = t.get("exit_date") or t.get("date") or t.get("logged_at")
        if not d:
            continue
        d_str = str(d)[:10]
        pnl_pct = t.get("pnl_pct")
        if pnl_pct is None:
            continue
        valid_trades.append({
            "date": d_str,
            "asset_id": str(t.get("asset_id", "")).upper(),
            "pnl_pct": float(pnl_pct),
            "dollar_pnl": float(t.get("dollar_pnl") or (initial_capital * 0.1 * float(pnl_pct) / 100.0)),
        })

    if not valid_trades and not floating_dollar:
        empty_bms = {
            cfg["id"]: {
                "id": cfg["id"],
                "name": cfg["name"],
                "color": cfg["color"],
                "series": [initial_capital],
                "latest_return_pct": 0.0,
            }
            for cfg in BENCHMARK_CONFIGS
        }
        return {
            "dates": [datetime.now(timezone.utc).strftime("%Y-%m-%d")],
            "equity": [initial_capital],
            "drawdown": [0.0],
            "sp500_benchmark": [initial_capital],
            "btc_benchmark": [initial_capital],
            "benchmarks": empty_bms,
            "initial_capital": initial_capital,
            "current_equity": initial_capital,
            "total_dollar_gain": 0.0,
            "total_percent_gain": 0.0,
        }

    valid_trades.sort(key=lambda x: x["date"])

    # Aggregate trades by date
    daily_pnl = {}
    for t in valid_trades:
        dt = t["date"]
        # Dollars are real (recorded or standard-size) amounts on the account: no rescaling. The old capital/10000
        # factor assumed every trade sat on a flat $10k notional and made this curve disagree with the KPI cards.
        daily_pnl[dt] = daily_pnl.get(dt, 0.0) + t["dollar_pnl"]

    if floating_dollar:
        today_key = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        daily_pnl[today_key] = daily_pnl.get(today_key, 0.0) + floating_dollar

    sorted_dates = sorted(daily_pnl.keys())

    # Filter by timeframe
    if timeframe != "ALL" and len(sorted_dates) > 1:
        try:
            latest_dt = datetime.strptime(sorted_dates[-1], "%Y-%m-%d").date()
            if timeframe == "1M":
                cutoff = latest_dt - pd.Timedelta(days=30)
            elif timeframe == "3M":
                cutoff = latest_dt - pd.Timedelta(days=90)
            elif timeframe == "6M":
                cutoff = latest_dt - pd.Timedelta(days=180)
            elif timeframe == "1Y":
                cutoff = latest_dt - pd.Timedelta(days=365)
            elif timeframe == "3Y":
                cutoff = latest_dt - pd.Timedelta(days=1095)
            elif timeframe == "5Y":
                cutoff = latest_dt - pd.Timedelta(days=1825)
            else:
                cutoff = None

            if cutoff:
                cutoff_str = cutoff.strftime("%Y-%m-%d")
                filtered = [d for d in sorted_dates if d >= cutoff_str]
                if filtered:
                    sorted_dates = filtered
        except Exception as e:
            logger.warning(f"Error filtering timeframe: {e}")

    # Build compounding equity series
    equity_series = []
    drawdown_series = []
    running_equity = initial_capital
    peak_equity = initial_capital

    for dt in sorted_dates:
        running_equity += daily_pnl[dt]
        running_equity = max(0.0, running_equity)
        if running_equity > peak_equity:
            peak_equity = running_equity
        dd = ((peak_equity - running_equity) / peak_equity) * 100.0
        equity_series.append(round(running_equity, 2))
        drawdown_series.append(round(-dd, 2))

    benchmarks = _generate_all_benchmarks(sorted_dates, initial_capital)
    sp500_series = benchmarks.get("SP500", {}).get("series") or [initial_capital] * len(sorted_dates)
    btc_series = benchmarks.get("BTC", {}).get("series") or [initial_capital] * len(sorted_dates)

    return {
        "dates": sorted_dates,
        "equity": equity_series,
        "drawdown": drawdown_series,
        "sp500_benchmark": sp500_series,
        "btc_benchmark": btc_series,
        "benchmarks": benchmarks,
        "initial_capital": initial_capital,
        "current_equity": equity_series[-1] if equity_series else initial_capital,
        "total_dollar_gain": round((equity_series[-1] - initial_capital), 2) if equity_series else 0.0,
        "total_percent_gain": round(((equity_series[-1] - initial_capital) / initial_capital * 100.0), 2) if equity_series else 0.0,
    }


BENCHMARK_CONFIGS = [
    {"id": "BTC", "name": "Bitcoin", "color": "#FFB300", "csv_name": "BTC_1d.csv", "fallback": "BTCUSDT_1d.csv"},
    {"id": "SP500", "name": "S&P 500", "color": "#B388FF", "csv_name": "SP500_1d.csv", "fallback": None},
    {"id": "ETH", "name": "Ethereum", "color": "#00E5FF", "csv_name": "ETH_1d.csv", "fallback": "ETHUSDT_1d.csv"},
    {"id": "NVDA", "name": "NVIDIA", "color": "#76FF03", "csv_name": "NVDA_1d.csv", "fallback": None},
    {"id": "GOLD", "name": "Gold Futures", "color": "#FFD700", "csv_name": "GOLD_1d.csv", "fallback": None},
    {"id": "SOL", "name": "Solana", "color": "#E040FB", "csv_name": "SOL_1d.csv", "fallback": None},
    {"id": "GOOGL", "name": "Alphabet (Google)", "color": "#448AFF", "csv_name": "GOOGL_1d.csv", "fallback": None},
    {"id": "BRK_B", "name": "Berkshire Hathaway", "color": "#69F0AE", "csv_name": "BRK_B_1d.csv", "fallback": None},
    {"id": "JPY_USD", "name": "USD/JPY Forex", "color": "#FF5252", "csv_name": "JPY_USD_1d.csv", "fallback": None},
    {"id": "WTOIL", "name": "WTI Crude Oil", "color": "#8D6E63", "csv_name": "WTOIL_1d.csv", "fallback": None},
    {"id": "NASDAQ", "name": "Nasdaq-100", "color": "#FF6E40", "csv_name": "NASDAQ_1d.csv", "fallback": None},
]

_BENCHMARK_PRICE_CACHE: Dict[str, Tuple[float, Dict[str, float]]] = {}


def _load_asset_price_map(csv_path: Path) -> Dict[str, float]:
    """Loads date-to-close map from CSV with mtime caching."""
    if not csv_path.exists():
        return {}
    try:
        mtime = csv_path.stat().st_mtime
        cached = _BENCHMARK_PRICE_CACHE.get(str(csv_path))
        if cached and cached[0] == mtime:
            return cached[1]

        df = pd.read_csv(csv_path)
        price_map: Dict[str, float] = {}
        date_col = None
        for col in ["Date", "OpenTime", "Unnamed: 0", "index"]:
            if col in df.columns:
                date_col = col
                break
        if not date_col and len(df.columns) > 0:
            date_col = df.columns[0]
        if date_col in df.columns and "Close" in df.columns:
            dates = df[date_col].astype(str).str[:10]
            closes = pd.to_numeric(df["Close"], errors="coerce")
            valid = dates.notna() & closes.notna()
            price_map = dict(zip(dates[valid], closes[valid]))
        _BENCHMARK_PRICE_CACHE[str(csv_path)] = (mtime, price_map)
        return price_map
    except Exception as e:
        logger.warning(f"Failed to read benchmark CSV {csv_path}: {e}")
        return {}


def _generate_all_benchmarks(dates: List[str], initial_capital: float) -> Dict[str, Dict[str, Any]]:
    """
    Computes normalized equity series for all supported benchmarks
    scaled from initial_capital over the provided sorted dates.
    """
    benchmarks_out: Dict[str, Dict[str, Any]] = {}

    for cfg in BENCHMARK_CONFIGS:
        aid = cfg["id"]
        csv_file = MATLAB_DATA_DIR / cfg["csv_name"]
        if not csv_file.exists() and cfg.get("fallback"):
            csv_file = MATLAB_DATA_DIR / cfg["fallback"]

        price_map = _load_asset_price_map(csv_file)
        if not price_map:
            continue

        base_price = None
        series = []
        for d in dates:
            if d in price_map and base_price is None:
                base_price = price_map[d]
            if base_price and d in price_map:
                series.append(round(initial_capital * (price_map[d] / base_price), 2))
            else:
                series.append(round(series[-1] if series else initial_capital, 2))

        ret_pct = round(((series[-1] - initial_capital) / initial_capital * 100.0), 2) if series else 0.0

        benchmarks_out[aid] = {
            "id": aid,
            "name": cfg["name"],
            "color": cfg["color"],
            "series": series,
            "latest_return_pct": ret_pct,
        }

    return benchmarks_out


def _generate_benchmarks(dates: List[str], initial_capital: float) -> Tuple[List[float], List[float]]:
    """
    Backward-compatible helper returning (sp500_series, btc_series).
    """
    bm = _generate_all_benchmarks(dates, initial_capital)
    sp_series = bm.get("SP500", {}).get("series") or [initial_capital] * len(dates)
    btc_series = bm.get("BTC", {}).get("series") or [initial_capital] * len(dates)
    return sp_series, btc_series


def get_asset_attribution(closed_trades: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Computes performance and PnL breakdown per monitored asset.
    """
    grouped = {}
    for t in closed_trades:
        aid = str(t.get("asset_id", "OTHER")).upper().strip()
        pnl = float(t.get("pnl_pct") or 0.0)
        dollar = float(t["dollar_pnl"]) if t.get("dollar_pnl") is not None else 10000.0 * pnl / 100.0

        if aid not in grouped:
            grouped[aid] = {
                "asset_id": aid,
                "asset_name": t.get("asset_name", aid),
                "trades": 0,
                "wins": 0,
                "losses": 0,
                "total_dollar_pnl": 0.0,
                "pnl_list": [],
            }

        grouped[aid]["trades"] += 1
        if pnl >= 0:
            grouped[aid]["wins"] += 1
        else:
            grouped[aid]["losses"] += 1
        grouped[aid]["total_dollar_pnl"] += dollar
        grouped[aid]["pnl_list"].append(pnl)

    results = []
    for aid, g in grouped.items():
        n = g["trades"]
        wr = round((g["wins"] / n * 100.0), 1) if n > 0 else 0.0
        avg_ret = round(float(np.mean(g["pnl_list"])), 2) if g["pnl_list"] else 0.0
        results.append({
            "asset_id": aid,
            "asset_name": g["asset_name"],
            "trades": n,
            "wins": g["wins"],
            "losses": g["losses"],
            "win_rate": wr,
            "avg_return_pct": avg_ret,
            "total_dollar_pnl": round(g["total_dollar_pnl"], 2),
        })

    results.sort(key=lambda x: x["total_dollar_pnl"], reverse=True)
    return results


def _max_drawdown_from_dollars(closed_trades: List[Dict[str, Any]], initial_capital: float) -> float:
    """Worst peak-to-trough fall of the account, from the real dollar P&L of closed trades in date order (percent)."""
    by_day: Dict[str, float] = {}
    for t in closed_trades:
        d = str(t.get("exit_date") or t.get("date") or "")[:10]
        if d and t.get("dollar_pnl") is not None:
            by_day[d] = by_day.get(d, 0.0) + float(t["dollar_pnl"])
    equity = peak = float(initial_capital)
    worst = 0.0
    for d in sorted(by_day):
        equity = max(0.0, equity + by_day[d])
        peak = max(peak, equity)
        if peak > 0:
            worst = max(worst, (peak - equity) / peak * 100.0)
    return round(worst, 2)


def time_under_water(dates: List[str], equity: List[float]) -> Dict[str, int]:
    """Calendar days the account has spent below its previous equity peak: the current spell and the longest one."""
    try:
        days = [datetime.strptime(str(d)[:10], "%Y-%m-%d") for d in dates]
    except (TypeError, ValueError):
        return {"current_days_under_water": 0, "longest_days_under_water": 0}
    peak, peak_day, longest = float("-inf"), None, 0
    current = 0
    for day, eq in zip(days, equity):
        if eq >= peak:
            peak, peak_day, current = eq, day, 0
        elif peak_day is not None:
            current = (day - peak_day).days
            longest = max(longest, current)
    return {"current_days_under_water": int(current), "longest_days_under_water": int(longest)}


def get_full_performance_dashboard_data(
    journal_records: List[Dict[str, Any]],
    live_prices: Dict[str, float],
    initial_capital: float = 1000.0,
    timeframe: str = "ALL",
    asset_id: Optional[str] = None,
    ledger: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Assembles the complete payload for the Live PnL & Performance Tab.
    """
    # 1. Real trades only, then filter by asset if requested
    records = list(journal_records)
    if asset_id and asset_id.upper() != "ALL":
        records = [r for r in records if str(r.get("asset_id", "")).upper() == asset_id.upper()]

    # 2. Separate closed trades from active positions
    closed_trades = [
        r for r in records
        if str(r.get("direction", "")).upper() in ("LONG", "SHORT") and (
            r.get("outcome") in ("WIN", "LOSS") or (
                r.get("pnl_pct") is not None and "ACTIVE" not in str(r.get("status", "")).upper()
                and str(r.get("outcome", "")).upper() != "ACTIVE"
            )
        )
    ]

    pnl_series = [float(r.get("pnl_pct") or 0.0) for r in closed_trades]

    # 3. Compute Risk Metrics. Per-trade statistics (Sharpe, profit factor, expectancy) use each trade's % return; the
    # drawdown is the ACCOUNT's, from real dollars, so it matches the equity curve below instead of compounding every
    # trade as if it used the whole account.
    risk_kpis = calculate_risk_metrics(pnl_series)
    risk_kpis["max_drawdown_pct"] = _max_drawdown_from_dollars(closed_trades, initial_capital)

    # 4. Evaluate Active Mark-to-Market Positions
    active_positions = evaluate_active_positions(
        records,
        live_prices=live_prices,
        default_capital_per_trade=initial_capital * 0.1,
    )

    # Active floating PnL
    floating_dollar = sum(p["unrealized_dollar"] for p in active_positions)
    floating_pct = round((floating_dollar / initial_capital) * 100.0, 2) if initial_capital > 0 else 0.0

    # Total Realized Dollar
    total_realized_dollar = sum(float(r.get("dollar_pnl") or 0.0) for r in closed_trades)

    # 5. Build Equity & Benchmark Series
    equity_data = build_portfolio_equity_series(
        closed_trades,
        initial_capital=initial_capital,
        timeframe=timeframe,
        floating_dollar=floating_dollar,
    )

    # 6. Asset Attribution
    attribution = get_asset_attribution(closed_trades)

    # 7. Long vs Short Breakdown
    long_trades = [r for r in closed_trades if str(r.get("direction", "")).upper() == "LONG"]
    short_trades = [r for r in closed_trades if str(r.get("direction", "")).upper() == "SHORT"]

    long_wins = sum(1 for r in long_trades if float(r.get("pnl_pct") or 0) >= 0)
    short_wins = sum(1 for r in short_trades if float(r.get("pnl_pct") or 0) >= 0)

    long_wr = round((long_wins / len(long_trades) * 100.0), 1) if long_trades else 0.0
    short_wr = round((short_wins / len(short_trades) * 100.0), 1) if short_trades else 0.0

    long_pnl = sum(float(r.get("dollar_pnl") or 0) for r in long_trades)
    short_pnl = sum(float(r.get("dollar_pnl") or 0) for r in short_trades)

    scoreboard = build_scoreboard(records, open_positions=active_positions, ledger=ledger)

    return {
        "success": True,
        "scoreboard": scoreboard,
        "kpis": {
            "total_realized_dollar": round(total_realized_dollar, 2),
            "floating_dollar_pnl": round(floating_dollar, 2),
            "floating_pct": floating_pct,
            "total_portfolio_value": round(max(0.0, initial_capital + total_realized_dollar) + floating_dollar, 2),
            "profit_factor": risk_kpis["profit_factor"],
            "sharpe_ratio": risk_kpis["sharpe_ratio"],
            "sortino_ratio": risk_kpis["sortino_ratio"],
            "max_drawdown_pct": risk_kpis["max_drawdown_pct"],
            **time_under_water(equity_data.get("dates", []), equity_data.get("equity", [])),
            "win_rate": risk_kpis["win_rate"],
            "expectancy_pct": risk_kpis["expectancy_pct"],
            "payoff_ratio": risk_kpis["payoff_ratio"],
            "total_closed_trades": risk_kpis["total_trades"],
            "winning_trades": risk_kpis["winning_trades"],
            "losing_trades": risk_kpis["losing_trades"],
            "active_positions_count": len(active_positions),
        },
        "active_positions": active_positions,
        "equity_curve": equity_data,
        "asset_attribution": attribution,
        "direction_breakdown": {
            "long": {
                "count": len(long_trades),
                "win_rate": long_wr,
                "total_dollar_pnl": round(long_pnl, 2),
            },
            "short": {
                "count": len(short_trades),
                "win_rate": short_wr,
                "total_dollar_pnl": round(short_pnl, 2),
            },
        },
        "meta": {
            "timeframe": timeframe,
            "asset_id": asset_id or "ALL",
            "initial_capital": initial_capital,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        },
    }
