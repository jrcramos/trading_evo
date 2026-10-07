"""
Test 2 of PREREGISTRATION.md: blend the weekly / monthly KNN mean with the daily KNN mean the way the card blends TimesFM
(0.70 x KNN + 0.30 x other) and check whether trades following the blend do better than trades following the daily mean.

Rows: the daily ensemble's walk-forward rows joined to the multiscale walk-forward rows on the anchor bar; every row is one
21-bar trade, net of the app's costs (core/trade_costs.py). Writes _work/multiscale/blend_results.json and prints the tables.

    python scripts/research/multiscale/blend_test.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from core.multiscale import load_oos  # noqa: E402
from core.trade_costs import round_trip_pct  # noqa: E402

DATA = ROOT / "matlab_engine" / "data"
OUT = ROOT / "scripts" / "research" / "_work" / "multiscale"
ASSETS = ["BTC", "ETH", "SP500", "GOLD", "JPY_USD", "NVDA", "GOOGL", "BRK_B", "WTOIL"]
H = 21
BLOCK = 63
REPS = 2000
RNG = np.random.default_rng(20261007)


def price_dates(asset: str) -> pd.Series:
    f = DATA / ("BTCUSDT_1d.csv" if asset == "BTC" else f"{asset}_1d.csv")
    return pd.read_csv(f, usecols=["Date"])["Date"].str[:10].reset_index(drop=True)


def load_rows(asset: str) -> pd.DataFrame:
    o = pd.read_csv(DATA / f"{asset}_oos_predictions.csv")
    dates = price_dates(asset)
    pos = pd.Series(np.arange(len(dates)), index=dates.values)
    idx = pos.reindex(o["date"].astype(str).str[:10]).to_numpy()
    o = o[np.isfinite(idx) & (idx >= 1)].copy()
    a_idx = (idx[np.isfinite(idx) & (idx >= 1)] - 1).astype(int)
    o["anchor_date"] = dates.iloc[a_idx].values
    o["exit_date"] = [dates.iloc[i + H] if i + H < len(dates) else None for i in a_idx]
    m = o.merge(load_oos(asset), on="anchor_date", how="inner")
    m = m[m[["pred_cum_return", "wk_mean_pct", "mo_mean_pct", "actual_pct"]].notna().all(axis=1) & m["exit_date"].notna()]
    t = pd.read_csv(DATA / f"{asset}_timesfm_oos.csv", usecols=["date", "tfm_ret_pct"]).drop_duplicates("date")
    m = m.merge(t.rename(columns={"date": "anchor_date"}), on="anchor_date", how="left")
    m = m.sort_values("anchor_date").reset_index(drop=True)
    days = (pd.to_datetime(m["exit_date"]) - pd.to_datetime(m["anchor_date"])).dt.days.to_numpy(float)
    m["cost_long"] = [round_trip_pct("LONG", dd, asset_id=asset) for dd in days]
    m["cost_short"] = [round_trip_pct("SHORT", dd, asset_id=asset) for dd in days]
    return m


def signals(m: pd.DataFrame) -> dict:
    d = m["pred_cum_return"].to_numpy(float)
    w = np.log1p(m["wk_mean_pct"].to_numpy(float) / 100)
    mo = np.log1p(m["mo_mean_pct"].to_numpy(float) / 100)
    t = np.log1p(m["tfm_ret_pct"].to_numpy(float) / 100)
    return {"daily": d, "B1": 0.70 * d + 0.15 * w + 0.15 * mo, "B2": (d + w + mo) / 3,
            "Bw": 0.70 * d + 0.30 * w, "Bm": 0.70 * d + 0.30 * mo, "T": 0.70 * d + 0.30 * t}


def net(m: pd.DataFrame, direction: np.ndarray, size: np.ndarray | None = None) -> np.ndarray:
    """Net % return of each row's 21-bar trade: direction +1 long, -1 short, 0 flat; size scales return and costs."""
    r = m["actual_pct"].to_numpy(float)
    cost = np.where(direction > 0, m["cost_long"], np.where(direction < 0, m["cost_short"], 0.0))
    s = np.ones_like(r) if size is None else size
    out = s * (direction * r - cost)
    return np.where(np.isfinite(direction), out, np.nan)


def arms(m: pd.DataFrame) -> dict:
    sg = signals(m)
    act = m["active_dir"].to_numpy(float)
    out = {"always_long": net(m, np.ones(len(m)))}
    for k, s in sg.items():
        ok = np.isfinite(s)
        out[f"{k}_LS"] = np.where(ok, net(m, np.sign(s)), np.nan)
        out[f"{k}_LF"] = np.where(ok, net(m, (s > 0).astype(float)), np.nan)
    agree = np.sign(sg["B1"]) == act
    out["active_all"] = net(m, act)
    out["active_C"] = net(m, np.where(agree, act, 0.0))
    size = np.where(act == 0, 0.0, np.where(agree, 1.15, 0.70))
    out["active_M"] = net(m, act, size)
    out["_size_M"] = size
    out["_size_all"] = (act != 0).astype(float)
    return out


def phase_stats(x: np.ndarray, years: float) -> dict:
    """Compounded growth and max drawdown of the 21 non-overlapping trade sequences (median over phases)."""
    g, dd = [], []
    for k in range(H):
        seq = x[k::H]
        seq = seq[np.isfinite(seq)]
        if len(seq) == 0:
            continue
        eq = np.cumprod(1 + seq / 100)
        g.append(eq[-1])
        dd.append(float((eq / np.maximum.accumulate(np.r_[1.0, eq])[1:] - 1).min()))
    mult = float(np.median(g))
    return {"growth_x": round(mult, 3), "cagr_pct": round((mult ** (1 / years) - 1) * 100, 1) if mult > 0 else None,
            "max_dd_pct": round(float(np.median(dd)) * 100, 1)}


def block_index(n: int) -> np.ndarray:
    n_blocks = int(np.ceil(n / BLOCK))
    starts = RNG.integers(0, max(n - BLOCK, 0) + 1, size=n_blocks)
    return (starts[:, None] + np.arange(BLOCK)[None, :]).ravel()[:n] % n


def compare(per: dict, a: str, b: str, per_exposure: bool = False) -> dict:
    """Asset-average of mean(a) - mean(b) per row with a paired block bootstrap, both halves and the asset count."""
    def stat(arr_a, arr_b, sa=None, sb=None):
        ok = np.isfinite(arr_a) & np.isfinite(arr_b)
        if per_exposure:
            return arr_a[ok].mean() / max(sa[ok].mean(), 1e-9) - arr_b[ok].mean() / max(sb[ok].mean(), 1e-9)
        return arr_a[ok].mean() - arr_b[ok].mean()

    names = [x for x in per if np.isfinite(per[x][a]).sum() > 100 and np.isfinite(per[x][b]).sum() > 100]
    sa = (lambda x: per[x]["_size_M"]) if per_exposure else (lambda x: None)
    sb = (lambda x: per[x]["_size_all"]) if per_exposure else (lambda x: None)
    by_asset = {x: stat(per[x][a], per[x][b], sa(x), sb(x)) for x in names}
    halves = []
    for part in (0, 1):
        vals = []
        for x in names:
            n = len(per[x][a])
            sl = slice(0, n // 2) if part == 0 else slice(n // 2, n)
            vals.append(stat(per[x][a][sl], per[x][b][sl], None if sa(x) is None else sa(x)[sl], None if sb(x) is None else sb(x)[sl]))
        halves.append(float(np.mean(vals)))
    boots = []
    for _ in range(REPS):
        v = []
        for x in names:
            ix = block_index(len(per[x][a]))
            v.append(stat(per[x][a][ix], per[x][b][ix], None if sa(x) is None else sa(x)[ix], None if sb(x) is None else sb(x)[ix]))
        boots.append(np.mean(v))
    diff = float(np.mean(list(by_asset.values())))
    ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    n_pos = int(sum(v > 0 for v in by_asset.values()))
    return {"diff_pct_per_trade": round(diff, 3), "ci95": [round(c, 3) for c in ci], "first_half": round(halves[0], 3),
            "second_half": round(halves[1], 3), "assets_positive": f"{n_pos}/{len(names)}",
            "by_asset": {x: round(v, 3) for x, v in by_asset.items()},
            "PASS": bool(diff > 0 and ci[0] > 0 and halves[0] > 0 and halves[1] > 0 and n_pos >= 6)}


def main() -> None:
    rows = {a: load_rows(a) for a in ASSETS}
    per = {a: arms(m) for a, m in rows.items()}
    table = {}
    for a, m in rows.items():
        years = (pd.to_datetime(m["exit_date"].iloc[-1]) - pd.to_datetime(m["anchor_date"].iloc[0])).days / 365.25
        table[a] = {"rows": len(m), "from": m["anchor_date"].iloc[0], "to": m["anchor_date"].iloc[-1],
                    "tfm_rows": int(m["tfm_ret_pct"].notna().sum())}
        for k, x in per[a].items():
            if k.startswith("_"):
                continue
            ok = np.isfinite(x)
            traded = ok & (x != 0)
            table[a][k] = {"mean_net_pct": round(float(x[ok].mean()), 3),
                           "win_pct": round(float((x[traded] > 0).mean()) * 100, 1) if traded.any() else None,
                           "in_market_pct": round(float(traded.sum() / max(ok.sum(), 1)) * 100, 1), **phase_stats(x, years)}
    tests = {"H1_B1_LS_vs_daily_LS": compare(per, "B1_LS", "daily_LS"),
             "H2_B1_LF_vs_daily_LF": compare(per, "B1_LF", "daily_LF"),
             "H3_confirm_vs_all_active": compare(per, "active_C", "active_all"),
             "H4_conviction_size_vs_unit": compare(per, "active_M", "active_all", per_exposure=True),
             "diag_B2_LS_vs_daily_LS": compare(per, "B2_LS", "daily_LS"),
             "diag_Bw_LS_vs_daily_LS": compare(per, "Bw_LS", "daily_LS"),
             "diag_Bm_LS_vs_daily_LS": compare(per, "Bm_LS", "daily_LS"),
             "ref_TimesFM_LS_vs_daily_LS": compare(per, "T_LS", "daily_LS"),
             "ref_B1_LS_vs_always_long": compare(per, "B1_LS", "always_long"),
             "ref_daily_LS_vs_always_long": compare(per, "daily_LS", "always_long"),
             "ref_B1_LF_vs_always_long": compare(per, "B1_LF", "always_long")}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "blend_results.json").write_text(json.dumps({"per_asset": table, "tests": tests}, indent=1))

    cols = ["always_long", "daily_LS", "B1_LS", "daily_LF", "B1_LF", "active_all", "active_C", "T_LS"]
    print("Mean net % per 21-bar trade (growth x of the median phase):")
    print("| Asset | rows | " + " | ".join(cols) + " |")
    print("|---|---|" + "---|" * len(cols))
    for a, t in table.items():
        print(f"| {a} | {t['rows']} | " + " | ".join(f"{t[c]['mean_net_pct']:+.2f} ({t[c]['growth_x']:.2f}x)" for c in cols) + " |")
    for k, v in tests.items():
        print(k, json.dumps({kk: vv for kk, vv in v.items() if kk != "by_asset"}))
        print("   by asset", v["by_asset"])


if __name__ == "__main__":
    main()
