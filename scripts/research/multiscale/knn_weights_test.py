"""
Test 8 of PREREGISTRATION.md: per-KNN weights for the fan's mean / median / band, learned per asset walk-forward
(EQ equal, INV inverse past error, BEST lowest past error), scored on accuracy, band quality and bracket trade success of
the app's active calls. Writes _work/multiscale/weights_results.json.

    python scripts/research/multiscale/knn_weights_test.py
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
import stride_test as st  # noqa: E402

OUT = HERE.parent / "_work" / "multiscale"
BURN_IN = 252
MIN_RR = 1.2
H = 21
SLOW = ["wk"] + [f"s{k}" for k in (2, 3, 4, 5, 6)]
QS = {"p5": 0.05, "p25": 0.25, "median": 0.50, "p75": 0.75, "p95": 0.95}


def pinball(pred, y, q):
    e = y - pred
    return np.maximum(q * e, (q - 1) * e)


def past_mean(err: np.ndarray, n_resolved: np.ndarray) -> np.ndarray:
    """Mean of err over the first n_resolved[t] rows (NaN-safe), per row t."""
    ok = np.isfinite(err)
    cs = np.r_[0.0, np.cumsum(np.where(ok, err, 0.0))]
    cn = np.r_[0.0, np.cumsum(ok.astype(float))]
    n = cn[n_resolved]
    return np.where(n > 0, cs[n_resolved] / np.maximum(n, 1), np.nan)


def weights(past_err: np.ndarray, scheme: str) -> np.ndarray:
    """past_err: k x rows -> weights k x rows (equal where the past is empty)."""
    k = past_err.shape[0]
    eq = np.full_like(past_err, 1.0 / k)
    if scheme == "EQ":
        return eq
    ok = np.all(np.isfinite(past_err) & (past_err > 0), axis=0)
    if scheme == "INV":
        w = 1.0 / np.where(np.isfinite(past_err) & (past_err > 0), past_err, np.inf)
        with np.errstate(invalid="ignore", divide="ignore"):
            w = w / w.sum(axis=0, keepdims=True)
    else:
        w = np.zeros_like(past_err)
        best = np.nanargmin(np.where(np.isfinite(past_err), past_err, np.inf), axis=0)
        w[best, np.arange(past_err.shape[1])] = 1.0
    return np.where(ok, w, eq)


def closes_by_anchor(asset: str, anchors: pd.Series) -> np.ndarray:
    f = bt.DATA / ("BTCUSDT_1d.csv" if asset == "BTC" else f"{asset}_1d.csv")
    px = pd.read_csv(f, usecols=["Date", "Close"])
    px["d"] = px["Date"].str[:10]
    pos = pd.Series(np.arange(len(px)), index=px["d"].values)
    idx = pos.reindex(anchors.values).to_numpy()
    c = px["Close"].to_numpy(float)
    out = np.full((len(anchors), H + 1), np.nan)
    for i, j in enumerate(idx):
        if np.isfinite(j) and int(j) + H < len(c):
            out[i] = c[int(j):int(j) + H + 1]
    return out


def bracket(direction, tp, sl, path_pct, cost_long, cost_short):
    """Net % of one trade (0 when not taken): first daily close beyond the take-profit or the stop, else bar 21."""
    if direction == 0 or not np.all(np.isfinite([tp, sl])) or not np.all(np.isfinite(path_pct)):
        return 0.0, False, None
    if direction > 0:
        ok = tp > 0 > sl and tp / -sl >= MIN_RR
    else:
        ok = tp < 0 < sl and -tp / sl >= MIN_RR
    if not ok:
        return 0.0, False, None
    exit_pct = path_pct[-1]
    for r in path_pct[1:]:
        if (direction > 0 and r >= tp) or (direction < 0 and r <= tp):
            exit_pct = tp
            break
        if (direction > 0 and r <= sl) or (direction < 0 and r >= sl):
            exit_pct = sl
            break
    net = direction * exit_pct - (cost_long if direction > 0 else cost_short)
    return float(net), True, bool(net > 0)


def run_asset(asset: str) -> dict:
    m = st.load(asset)
    y = m["actual_pct"].to_numpy(float)
    n_res = np.searchsorted(m["exit_date"].to_numpy(str), m["anchor_date"].to_numpy(str), side="right")
    scored = n_res >= BURN_IN
    daily_mean = np.expm1(m["pred_cum_return"].to_numpy(float)) * 100
    mean7 = np.vstack([daily_mean] + [m[f"{k}_mean_pct"].to_numpy(float) for k in SLOW])
    med7 = np.vstack([daily_mean] + [m[f"{k}_median_pct"].to_numpy(float) for k in SLOW])
    band = {q: np.vstack([m[f"{k}_{q}_pct"].to_numpy(float) for k in SLOW]) for q in ("p5", "p25", "median", "p75", "p95")}
    err_mean = np.vstack([past_mean(np.abs(mean7[i] - y), n_res) for i in range(7)])
    err_med = np.vstack([past_mean(np.abs(med7[i] - y), n_res) for i in range(7)])
    pb = np.vstack([np.mean([pinball(band[q][i], y, t) for q, t in QS.items()], axis=0) for i in range(6)])
    err_band = np.vstack([past_mean(pb[i], n_res) for i in range(6)])

    paths = closes_by_anchor(asset, m["anchor_date"])
    path_pct = (paths / paths[:, :1] - 1) * 100
    act = m["active_dir"].to_numpy(float)
    V = st.voices(m)
    gate = np.all(V[1:] == act, axis=0) & (act != 0)
    out = {}
    for sch in ("EQ", "INV", "BEST"):
        wm, wd, wb = weights(err_mean, sch), weights(err_med, sch), weights(err_band, sch)
        cmean = (wm * mean7).sum(axis=0)
        cmed = (wd * med7).sum(axis=0)
        cb = {q: (wb * band[q]).sum(axis=0) for q in band}
        hit = np.where(y != 0, ((cmean > 0) == (y > 0)).astype(float), np.nan)
        in90 = ((y >= cb["p5"]) & (y <= cb["p95"])).astype(float)
        pbl = np.mean([pinball(cb[q] if q != "median" else cmed, y, t) for q, t in QS.items()], axis=0)
        net = np.zeros(len(m))
        taken = np.zeros(len(m), bool)
        win = np.full(len(m), np.nan)
        for i in range(len(m)):
            if act[i] == 0:
                continue
            sl = cb["p5"][i] if act[i] > 0 else cb["p95"][i]
            net[i], taken[i], w = bracket(act[i], cmed[i], sl, path_pct[i], m["cost_long"].iat[i], m["cost_short"].iat[i])
            if w is not None:
                win[i] = float(w)
        sel = scored & np.isfinite(path_pct).all(axis=1)
        out[sch] = {"hit": np.where(sel, hit, np.nan), "in90": np.where(sel, in90, np.nan), "pinball": np.where(sel, pbl, np.nan),
                    "net": np.where(sel, net, np.nan), "net_gate": np.where(sel & gate, net, np.where(sel, 0.0, np.nan)),
                    "taken": np.where(sel, taken.astype(float), np.nan), "win": np.where(sel, win, np.nan),
                    "w_mean_last": dict(zip(["daily"] + SLOW, np.round(wm[:, -1], 3).tolist())),
                    "w_band_last": dict(zip(SLOW, np.round(wb[:, -1], 3).tolist()))}
    out["y"] = y
    out["rows"] = int(scored.sum())
    out["from"] = str(m["anchor_date"][scored].iloc[0]) if scored.any() else None
    return out


def nm(a, ix):
    v = a[ix]
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else np.nan


def main() -> None:
    per = {a: run_asset(a) for a in bt.ASSETS}
    flat = {a: {f"{s}_{k}": r[s][k] for s in ("EQ", "INV", "BEST") for k in ("hit", "in90", "pinball", "net", "net_gate", "taken", "win")}
            | {"y": r["y"]} for a, r in per.items()}
    tests = {}
    for s in ("INV", "BEST"):
        for k, scale, sign in (("net", 1, 1), ("net_gate", 1, 1), ("hit", 100, 1), ("win", 100, 1), ("pinball", 1, -1), ("in90", 100, 1)):
            tests[f"{s}_vs_EQ_{k}"] = st.boot(flat, lambda r, ix, s=s, k=k, scale=scale, sign=sign: sign * (nm(r[f"{s}_{k}"], ix) - nm(r[f"EQ_{k}"], ix)) * scale)
    for s in ("INV", "BEST"):
        t = tests[f"{s}_vs_EQ_net"]
        tests[f"{s}_PASS"] = bool(t["diff"] > 0 and t["ci95"][0] > 0 and min(t["halves"]) > 0 and int(t["assets_better"].split("/")[0]) >= 6)

    print("Per asset (scored rows after burn-in): EQ / INV / BEST")
    print("| Asset | rows (from) | net % per active day | net % per day, gated | trades taken % of active days | win rate % | mean direction acc. % | band 90% held % | pinball |")
    print("|---|---|---|---|---|---|---|---|---|")
    table = {}
    for a, r in per.items():
        ix = np.arange(len(r["y"]))
        g = lambda k, sc=1, nd=2: " / ".join(f"{nm(r[s][k], ix) * sc:.{nd}f}" for s in ("EQ", "INV", "BEST"))
        act_rows = lambda s: r[s]["taken"]
        table[a] = {s: {k: round(nm(r[s][k], ix), 4) for k in ("net", "net_gate", "taken", "win", "hit", "in90", "pinball")} for s in ("EQ", "INV", "BEST")}
        table[a]["weights_today_INV"] = {"mean": r["INV"]["w_mean_last"], "band": r["INV"]["w_band_last"]}
        table[a]["weights_today_BEST"] = {"mean": r["BEST"]["w_mean_last"], "band": r["BEST"]["w_band_last"]}
        print(f"| {a} | {r['rows']} ({r['from']}) | {g('net')} | {g('net_gate')} | {g('taken', 100, 1)} | {g('win', 100, 1)} | {g('hit', 100, 1)} | {g('in90', 100, 1)} | {g('pinball', 1, 3)} |")
    for k, v in tests.items():
        print(k, json.dumps(v if isinstance(v, bool) else {kk: vv for kk, vv in v.items() if kk != "by_asset"}),
              "" if isinstance(v, bool) else v["by_asset"])
    print("\nINV weights on the last day (mean line):")
    for a in per:
        print(f"  {a}: {table[a]['weights_today_INV']['mean']}  | BEST: {[k for k, w in table[a]['weights_today_BEST']['mean'].items() if w == 1]}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "weights_results.json").write_text(json.dumps({"per_asset": table, "tests": tests}, indent=1))


if __name__ == "__main__":
    main()
