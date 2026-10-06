"""
Pre-registered evaluation of the weekly and monthly KNN (PREREGISTRATION.md, written before any result).

Input: matlab_engine/data/<ASSET>_multiscale_oos.csv from matlab_engine/multiscale_walkforward.m (the shipped MATLAB
function called on the history cut at every past daily bar) and, for Q3, the daily ensemble's own walk-forward rows
<ASSET>_oos_predictions.csv. Writes _work/multiscale/results.json and prints the tables for RESULTS.md.

    python scripts/research/multiscale/eval_multiscale.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from core.multiscale import auc, load_oos, score_rows  # noqa: E402

DATA = ROOT / "matlab_engine" / "data"
OUT = ROOT / "scripts" / "research" / "_work" / "multiscale"
ASSETS = ["BTC", "ETH", "SP500", "GOLD", "JPY_USD", "NVDA", "GOOGL", "BRK_B", "WTOIL"]
BLOCK = 63
REPS = 2000
RNG = np.random.default_rng(20261006)


def block_index(n: int) -> np.ndarray:
    """Moving-block bootstrap sample of row indices (blocks of BLOCK consecutive rows)."""
    n_blocks = int(np.ceil(n / BLOCK))
    starts = RNG.integers(0, max(n - BLOCK, 0) + 1, size=n_blocks)
    return (starts[:, None] + np.arange(BLOCK)[None, :]).ravel()[:n] % n


def valid(df: pd.DataFrame, col: str) -> pd.DataFrame:
    d = df[np.isfinite(df[col]) & np.isfinite(df["actual_pct"]) & (df[col] != 0) & (df["actual_pct"] != 0)]
    return d.reset_index(drop=True)


def q12(frames: dict, p: str) -> dict:
    """Q1 / Q2: asset-average accuracy edge over always-long (CI), pooled AUC (CI), edge in both halves."""
    col = f"{p}_mean_pct"
    per = {}
    for a, df in frames.items():
        d = valid(df, col)
        if len(d) < 252:
            continue
        hit = ((d[col] > 0) == (d["actual_pct"] > 0)).to_numpy(float)
        up = (d["actual_pct"] > 0).to_numpy(float)
        half = len(d) // 2
        per[a] = {"hit": hit, "up": up, "pred": d[col].to_numpy(), "first_half": float(hit[:half].mean() - up[:half].mean()),
                  "second_half": float(hit[half:].mean() - up[half:].mean())}
    edge = np.mean([v["hit"].mean() - v["up"].mean() for v in per.values()])
    boots = []
    auc_boot = []
    for _ in range(REPS):
        e, ys, ss = [], [], []
        for v in per.values():
            ix = block_index(len(v["hit"]))
            e.append(v["hit"][ix].mean() - v["up"][ix].mean())
            ys.append(v["up"][ix])
            ss.append(v["pred"][ix])
        boots.append(np.mean(e))
        auc_boot.append(auc(np.concatenate(ys) > 0, np.concatenate(ss)))
    pooled_auc = auc(np.concatenate([v["up"] for v in per.values()]) > 0, np.concatenate([v["pred"] for v in per.values()]))
    within_auc = float(np.mean([auc(v["up"] > 0, v["pred"]) for v in per.values()]))
    h1 = float(np.mean([v["first_half"] for v in per.values()]))
    h2 = float(np.mean([v["second_half"] for v in per.values()]))
    ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    auc_ci = [float(np.percentile(auc_boot, 2.5)), float(np.percentile(auc_boot, 97.5))]
    return {"assets": list(per), "edge_pts": round(edge * 100, 2), "edge_ci95": [round(x * 100, 2) for x in ci],
            "pooled_auc": round(pooled_auc, 4), "pooled_auc_ci95": [round(x, 4) for x in auc_ci],
            "within_asset_auc_mean": round(within_auc, 4),
            "edge_first_half_pts": round(h1 * 100, 2), "edge_second_half_pts": round(h2 * 100, 2),
            "PASS": bool(ci[0] > 0 and auc_ci[0] > 0.5 and h1 > 0 and h2 > 0)}


def price_dates(asset: str) -> pd.Series:
    f = DATA / ("BTCUSDT_1d.csv" if asset == "BTC" else f"{asset}_1d.csv")
    return pd.read_csv(f, usecols=["Date"])["Date"].str[:10].reset_index(drop=True)


def q3(frames: dict) -> dict:
    """Q3: is the daily ensemble's raw vote right more often when the weekly AND monthly KNN agree with it?"""
    per = {}
    align = {}
    for a, df in frames.items():
        f = DATA / f"{a}_oos_predictions.csv"
        if not f.exists():
            continue
        o = pd.read_csv(f)
        dates = price_dates(a)
        pos = pd.Series(np.arange(len(dates)), index=dates.values)
        idx = pos.reindex(o["date"].astype(str).str[:10]).to_numpy()
        ok = np.isfinite(idx) & (idx >= 1)
        o = o[ok].copy()
        # an oos row dated d uses information through the close of the bar before d (see make_inputs.m / backtest_knn.m)
        o["anchor_date"] = dates.iloc[(idx[ok] - 1).astype(int)].values
        m = o.merge(df, on="anchor_date", how="inner")
        m = m[np.isfinite(m["wk_mean_pct"]) & np.isfinite(m["mo_mean_pct"]) & (m["raw_dir"] != 0) & (m["actual_pct"] != 0)]
        if len(m) < 252:
            continue
        align[a] = round(float(np.corrcoef(m["actual_cum_return"], np.log1p(m["actual_pct"] / 100))[0, 1]), 6)
        up = (m["actual_pct"] > 0).to_numpy()
        daily_hit = ((m["raw_dir"] > 0).to_numpy() == up).astype(float)
        agree = ((np.sign(m["wk_mean_pct"]) == m["raw_dir"]) & (np.sign(m["mo_mean_pct"]) == m["raw_dir"])).to_numpy()
        per[a] = {"hit": daily_hit, "agree": agree, "up": up.astype(float),
                  "daily_acc": float(daily_hit.mean()), "agree_share": float(agree.mean()),
                  "agree_acc": float(daily_hit[agree].mean()) if agree.any() else float("nan"),
                  "agree_long": float(up[agree].mean()) if agree.any() else float("nan"), "rows": int(len(m))}
    use = [a for a, v in per.items() if v["agree"].sum() >= 63]
    diff = np.mean([per[a]["agree_acc"] - per[a]["daily_acc"] for a in use])
    vs_long = np.mean([per[a]["agree_acc"] - per[a]["agree_long"] for a in use])
    boots, boots_long = [], []
    for _ in range(REPS):
        d, dl = [], []
        for a in use:
            v = per[a]
            ix = block_index(len(v["hit"]))
            h, g, u = v["hit"][ix], v["agree"][ix], v["up"][ix]
            if g.sum() == 0:
                continue
            d.append(h[g].mean() - h.mean())
            dl.append(h[g].mean() - u[g].mean())
        boots.append(np.mean(d))
        boots_long.append(np.mean(dl))
    ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    ci_l = [float(np.percentile(boots_long, 2.5)), float(np.percentile(boots_long, 97.5))]
    return {"assets": use, "label_alignment_corr": align,
            "per_asset": {a: {k: (round(v[k] * 100, 1) if k not in ("rows",) else v[k])
                              for k in ("rows", "daily_acc", "agree_share", "agree_acc", "agree_long")} for a, v in per.items()},
            "agree_minus_all_pts": round(diff * 100, 2), "agree_minus_all_ci95": [round(x * 100, 2) for x in ci],
            "agree_minus_long_pts": round(vs_long * 100, 2), "agree_minus_long_ci95": [round(x * 100, 2) for x in ci_l],
            "PASS": bool(ci[0] > 0 and vs_long > 0)}


def main() -> None:
    frames = {a: load_oos(a) for a in ASSETS}
    frames = {a: df for a, df in frames.items() if df is not None}
    res = {"per_asset": {}, "Q1_weekly": q12(frames, "wk"), "Q2_monthly": q12(frames, "mo"), "Q3_confluence": q3(frames)}
    for a, df in frames.items():
        res["per_asset"][a] = {f"{p}_{k}": score_rows(df[f"{p}_{k}_pct"].values, df["actual_pct"].values)
                               for p in ("wk", "mo") for k in ("mean", "median")}
        rec = df[df["anchor_date"] >= "2018-01-01"]
        res["per_asset"][a].update({f"{p}_mean_since_2018": score_rows(rec[f"{p}_mean_pct"].values, rec["actual_pct"].values)
                                    for p in ("wk", "mo")})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1))

    print("| Asset | scale | scored from | indep. trades | mean-path acc. | median-path acc. | always long | edge (pts) | AUC | since 2018: acc. / long |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for a, df in frames.items():
        for p, name in (("wk", "weekly"), ("mo", "monthly")):
            r, md, rc = res["per_asset"][a][f"{p}_mean"], res["per_asset"][a][f"{p}_median"], res["per_asset"][a][f"{p}_mean_since_2018"]
            if not r.get("available"):
                continue
            first = df.loc[df[f"{p}_mean_pct"].notna(), "anchor_date"].iloc[0]
            rec = f"{rc['accuracy_pct']} / {rc['always_long_pct']}" if rc.get("available") else "n/a"
            print(f"| {a} | {name} | {first} | {r['independent_trades']} | {r['accuracy_pct']} | {md['accuracy_pct']} | "
                  f"{r['always_long_pct']} | {r['edge_pts']:+.1f} | {r['auc']} | {rec} |")
    for q in ("Q1_weekly", "Q2_monthly", "Q3_confluence"):
        print(q, json.dumps({k: v for k, v in res[q].items() if k != "per_asset"}))
    print(json.dumps(res["Q3_confluence"]["per_asset"], indent=1))


if __name__ == "__main__":
    main()
