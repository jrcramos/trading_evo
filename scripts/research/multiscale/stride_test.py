"""
Test 5 of PREREGISTRATION.md: the 2- to 6-bar stride KNNs alone, and combined with the daily vote and the weekly KNN
(E1: all seven must agree, else flat; E2: majority of the seven; E3: sign of the average predicted return).
Rows: the daily ensemble's walk-forward days joined to the weekly and stride walk-forward rows (all voices present).
Writes _work/multiscale/stride_results.json and prints the tables.

    python scripts/research/multiscale/stride_test.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))

import blend_test as bt  # noqa: E402
from core.multiscale import score_rows  # noqa: E402

OUT = HERE.parent / "_work" / "multiscale"
STRIDES = (2, 3, 4, 5, 6)
REPS = 2000
RNG = np.random.default_rng(20261010)


def load(asset: str) -> pd.DataFrame:
    m = bt.load_rows(asset)
    s = pd.read_csv(bt.DATA / f"{asset}_stride_oos.csv").drop(columns=["actual_pct"])
    m = m.merge(s, on="anchor_date", how="inner")
    need = ["raw_dir", "wk_mean_pct"] + [f"s{k}_mean_pct" for k in STRIDES]
    return m[m[need].notna().all(axis=1) & (m["raw_dir"] != 0)].reset_index(drop=True)


def voices(m: pd.DataFrame) -> np.ndarray:
    cols = [m["raw_dir"].to_numpy(float), np.sign(m["wk_mean_pct"].to_numpy(float))]
    cols += [np.sign(m[f"s{k}_mean_pct"].to_numpy(float)) for k in STRIDES]
    return np.vstack(cols)                                                     # 7 x rows


def hit(direction: np.ndarray, actual: np.ndarray) -> np.ndarray:
    h = ((direction > 0) == (actual > 0)).astype(float)
    return np.where((direction != 0) & (actual != 0), h, np.nan)


def arrays(m: pd.DataFrame) -> dict:
    y = m["actual_pct"].to_numpy(float)
    V = voices(m)
    agree = np.all(V == V[0], axis=0) & (V[0] != 0)
    e1 = np.where(agree, V[0], 0.0)
    e2 = np.sign(V.sum(axis=0))
    preds = [np.expm1(m["pred_cum_return"].to_numpy(float)) * 100, m["wk_mean_pct"].to_numpy(float)]
    preds += [m[f"s{k}_mean_pct"].to_numpy(float) for k in STRIDES]
    e3 = np.sign(np.mean(preds, axis=0))
    out = {"y": y, "agree": agree, "up": (y > 0).astype(float),
           "hit_daily": hit(V[0], y), "hit_e1": np.where(agree, hit(e1, y), np.nan), "hit_e2": hit(e2, y), "hit_e3": hit(e3, y),
           "hit_long": hit(np.ones_like(y), y),
           "net_daily": bt.net(m, V[0]), "net_e1": bt.net(m, e1), "net_e2": bt.net(m, e2), "net_e3": bt.net(m, e3),
           "net_long": bt.net(m, np.ones_like(y))}
    for i, k in enumerate(STRIDES):
        out[f"hit_s{k}"] = hit(V[2 + i], y)
        out[f"net_s{k}"] = bt.net(m, V[2 + i])
    out["hit_weekly"] = hit(V[1], y)
    return out


def block_index(n: int) -> np.ndarray:
    n_blocks = int(np.ceil(n / bt.BLOCK))
    starts = RNG.integers(0, max(n - bt.BLOCK, 0) + 1, size=n_blocks)
    return (starts[:, None] + np.arange(bt.BLOCK)[None, :]).ravel()[:n] % n


def boot(per: dict, stat) -> dict:
    """Asset-average of stat(arrays, index) with a paired block bootstrap, both halves and the per-asset values."""
    names = list(per)
    by = {x: stat(per[x], np.arange(len(per[x]["y"]))) for x in names}
    halves = [float(np.nanmean([stat(per[x], np.arange(0, len(per[x]["y"]) // 2) if p == 0 else np.arange(len(per[x]["y"]) // 2, len(per[x]["y"])))
                                for x in names])) for p in (0, 1)]
    draws = [np.nanmean([stat(per[x], block_index(len(per[x]["y"]))) for x in names]) for _ in range(REPS)]
    point = float(np.nanmean(list(by.values())))
    return {"diff": round(point, 2), "ci95": [round(float(np.nanpercentile(draws, q)), 2) for q in (2.5, 97.5)],
            "halves": [round(h, 2) for h in halves], "assets_better": f"{sum(v > 0 for v in by.values() if np.isfinite(v))}/{len(names)}",
            "by_asset": {x: (round(v, 2) if np.isfinite(v) else None) for x, v in by.items()}}


def nm(a: np.ndarray, ix: np.ndarray) -> float:
    v = a[ix]
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else np.nan


def main() -> None:
    rows = {a: load(a) for a in bt.ASSETS}
    per = {a: arrays(m) for a, m in rows.items()}
    acc = lambda key: (lambda r, ix: (nm(r[key], ix) - nm(r["hit_daily"], ix)) * 100)
    e1_vs_daily = boot(per, lambda r, ix: (nm(r["hit_e1"], ix) - nm(r["hit_daily"], ix)) * 100)
    e1_vs_long_acc = boot(per, lambda r, ix: (nm(r["hit_e1"], ix) - nm(np.where(r["agree"], r["hit_long"], np.nan), ix)) * 100)
    e1_vs_long_net = boot(per, lambda r, ix: nm(np.where(r["agree"], r["net_e1"], np.nan), ix) - nm(np.where(r["agree"], r["net_long"], np.nan), ix))
    e1_vs_daily_net = boot(per, lambda r, ix: nm(np.where(r["agree"], r["net_e1"], np.nan), ix) - nm(r["net_daily"], ix))
    e2_vs_daily = boot(per, acc("hit_e2"))
    e2_net = boot(per, lambda r, ix: nm(r["net_e2"], ix) - nm(r["net_daily"], ix))
    e3_vs_daily = boot(per, acc("hit_e3"))
    e3_net = boot(per, lambda r, ix: nm(r["net_e3"], ix) - nm(r["net_daily"], ix))
    tests = {
        "E1_all_agree": {"accuracy_vs_daily_vote": e1_vs_daily, "accuracy_vs_long_same_days": e1_vs_long_acc,
                         "net_vs_long_same_days": e1_vs_long_net, "net_per_traded_day_vs_daily_per_trade": e1_vs_daily_net},
        "E2_majority": {"accuracy_vs_daily_vote": e2_vs_daily, "net_vs_daily_vote": e2_net},
        "E3_average_return": {"accuracy_vs_daily_vote": e3_vs_daily, "net_vs_daily_vote": e3_net},
    }
    tests["E1_all_agree"]["PASS"] = bool(e1_vs_daily["diff"] > 0 and e1_vs_daily["ci95"][0] > 0 and min(e1_vs_daily["halves"]) > 0
                                         and e1_vs_long_acc["diff"] > 0 and e1_vs_long_net["diff"] > 0 and e1_vs_daily_net["diff"] > 0)
    n_better = int(e2_vs_daily["assets_better"].split("/")[0])
    tests["E2_majority"]["PASS"] = bool(e2_vs_daily["diff"] > 0 and e2_vs_daily["ci95"][0] > 0 and min(e2_vs_daily["halves"]) > 0
                                        and n_better >= 6 and e2_net["diff"] > 0)
    for k in STRIDES:
        tests[f"s{k}_alone"] = {"accuracy_vs_daily_vote": boot(per, acc(f"hit_s{k}")),
                                "accuracy_vs_always_long": boot(per, lambda r, ix, k=k: (nm(r[f"hit_s{k}"], ix) - nm(r["hit_long"], ix)) * 100)}

    table = {}
    for a, r in per.items():
        ag = r["agree"]
        table[a] = {"rows": int(len(r["y"])), "from": str(rows[a]["anchor_date"].iloc[0]), "agree_days_pct": round(float(ag.mean()) * 100, 1),
                    "agree_up_days_pct": round(float((ag & (voices(rows[a])[0] > 0)).mean()) * 100, 1),
                    **{f"acc_{k}": round(nm(r[f"hit_{k}"], np.arange(len(r["y"]))) * 100, 1)
                       for k in ("long", "daily", "weekly", "s2", "s3", "s4", "s5", "s6", "e1", "e2", "e3")},
                    "acc_long_on_agree_days": round(nm(np.where(ag, r["hit_long"], np.nan), np.arange(len(r["y"]))) * 100, 1),
                    **{f"net_{k}": round(nm(r[f"net_{k}"], np.arange(len(r["y"]))), 2) for k in ("long", "daily", "e2", "e3")},
                    "net_e1_per_traded_day": round(nm(np.where(ag, r["net_e1"], np.nan), np.arange(len(r["y"]))), 2),
                    "net_long_on_agree_days": round(nm(np.where(ag, r["net_long"], np.nan), np.arange(len(r["y"]))), 2)}

    # Each stride KNN over its whole walk-forward (all history), and its band calibration
    full = {}
    for a in bt.ASSETS:
        s = pd.read_csv(bt.DATA / f"{a}_stride_oos.csv")
        full[a] = {}
        for k in STRIDES:
            d = s.dropna(subset=[f"s{k}_mean_pct"])
            y = d["actual_pct"].to_numpy(float)
            sc = score_rows(d[f"s{k}_mean_pct"].values, y)
            full[a][f"s{k}"] = {"from": str(d["anchor_date"].iloc[0]), "accuracy_pct": sc.get("accuracy_pct"), "always_long_pct": sc.get("always_long_pct"),
                                "auc": sc.get("auc"), "trades": sc.get("independent_trades"),
                                "cov90_pct": round(float(((y >= d[f"s{k}_p5_pct"]) & (y <= d[f"s{k}_p95_pct"])).mean()) * 100, 1),
                                "cov50_pct": round(float(((y >= d[f"s{k}_p25_pct"]) & (y <= d[f"s{k}_p75_pct"])).mean()) * 100, 1)}

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stride_results.json").write_text(json.dumps({"per_asset": table, "tests": tests, "full_history": full}, indent=1))

    print("Direction accuracy % on the same days (2018+; crypto later), and how often all seven agree")
    print("| Asset | rows | always long | daily vote | weekly | 2-bar | 3-bar | 4-bar | 5-bar | 6-bar | E2 majority | E3 avg return | all agree: days | of which UP | E1 accuracy | always long those days |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for a, t in table.items():
        print(f"| {a} | {t['rows']} | {t['acc_long']} | {t['acc_daily']} | {t['acc_weekly']} | {t['acc_s2']} | {t['acc_s3']} | {t['acc_s4']} | {t['acc_s5']} | "
              f"{t['acc_s6']} | {t['acc_e2']} | {t['acc_e3']} | {t['agree_days_pct']}% | {t['agree_up_days_pct']}% | {t['acc_e1']} | {t['acc_long_on_agree_days']} |")
    print("\nNet % per 21-bar trade: always long / daily vote / E2 / E3 / E1 per traded day / always long on E1 days")
    for a, t in table.items():
        print(f"  {a}: {t['net_long']:+.2f} / {t['net_daily']:+.2f} / {t['net_e2']:+.2f} / {t['net_e3']:+.2f} / {t['net_e1_per_traded_day']:+.2f} / {t['net_long_on_agree_days']:+.2f}")
    print()
    for k, v in tests.items():
        print(k, json.dumps({kk: ({k2: v2 for k2, v2 in vv.items() if k2 != "by_asset"} if isinstance(vv, dict) else vv) for kk, vv in v.items()}))
    print("\nWhole walk-forward per stride: accuracy / always long (AUC) | 90% band held, 50% band held")
    for a, f in full.items():
        print(f"  {a}: " + " ; ".join(f"{k} {v['accuracy_pct']}/{v['always_long_pct']} ({v['auc']}) | {v['cov90_pct']}, {v['cov50_pct']}" for k, v in f.items()))


if __name__ == "__main__":
    main()
