# Research script (2026-09-30 study): evaluates knn_grid.py output: mean/median/weighted/vote x K x agreement gating; design (<2020) vs holdout (2020+)
# Run from anywhere; outputs go to scripts/research/_work/ (git-ignored).
import glob, os, sys, warnings, itertools
from _common import WORK
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd

H = 21
SPLIT = np.datetime64("2020-01-01")
AGGS = ["median", "mean", "wmean", "vote"]
KS = [5, 10, 20, 50]
AGREE = [0.0, 0.7, 0.8, 0.9]


def load(path):
    z = np.load(path)
    rows, NB, SIM, fwd = z["rows"], z["NB"], z["SIM"], z["fwd"]
    dates = z["dates"].astype("datetime64[D]")
    O = np.where(NB >= 0, fwd[np.clip(NB, 0, None)], np.nan)
    return rows, O, SIM, fwd, dates


def aggregate(O, SIM, K, agg):
    o, s = O[:, :K], SIM[:, :K]
    if agg == "median": v = np.nanmedian(o, axis=1)
    elif agg == "mean": v = np.nanmean(o, axis=1)
    elif agg == "wmean":
        w = np.clip(np.nan_to_num(s), 0, None) ** 2 * ~np.isnan(o)
        v = (np.nan_to_num(o) * w).sum(1) / (w.sum(1) + 1e-12)
    else: v = np.nansum(np.sign(o), axis=1)
    n = (~np.isnan(o)).sum(1)
    pos = np.nansum(o > 0, axis=1) / np.maximum(n, 1); neg = np.nansum(o < 0, axis=1) / np.maximum(n, 1)
    return np.sign(v), np.maximum(pos, neg), n


def phase_stats(parts, pred_fn):
    """parts: list of per-asset dicts with arrays y, pred, agree, simhi (already restricted to the period, time-ordered).
    Accuracy over non-overlapping trades (every 21st row per asset), averaged over the 21 phases, pooled over assets;
    also always-long on the SAME trades."""
    accs, ns, bases = [], [], []
    P = [pred_fn(p) for p in parts]
    for off in range(H):
        w = n = b = 0
        for p, pr in zip(parts, P):
            y = p["y"][off::H]; d = pr[off::H]
            m = d != 0
            n += m.sum(); w += (y[m] == d[m]).sum(); b += (y[m] == 1).sum()
        if n:
            accs.append(w / n); ns.append(n); bases.append(b / n)
    return (np.mean(accs) * 100, np.mean(ns), np.mean(bases) * 100) if accs else (np.nan, 0, np.nan)


def evaluate():
    files = sorted(glob.glob(str(WORK / "grid_out" / "*.npz")))
    cfgs = {}
    for f in files:
        b = os.path.basename(f)[:-4]
        a, cfg = b.split("__", 1)
        cfgs.setdefault(cfg, {})[a] = f
    results = []
    for cfg, per in cfgs.items():
        if len(per) < 6:
            continue
        data = {a: load(p) for a, p in per.items()}
        for agg, K in itertools.product(AGGS, KS):
            parts = {"design": [], "holdout": []}
            for a, (rows, O, SIM, fwd, dates) in data.items():
                pred, agree, n = aggregate(O, SIM, K, agg)
                y = np.sign(fwd[rows]); d = dates[rows]
                msim = np.nanmean(SIM[:, :K], axis=1)
                design = d < SPLIT
                cut = np.nanquantile(msim[design], 0.7) if design.sum() > 50 else np.inf
                pred = np.where(n >= max(3, K // 2), pred, 0)
                ok = y != 0
                for name, sel in (("design", design & ok), ("holdout", (~design) & ok)):
                    if sel.sum() > 50:
                        parts[name].append(dict(y=y[sel], pred=pred[sel], agree=agree[sel], simhi=(msim >= cut)[sel]))
            for gate in AGREE + ["sim70"]:
                for per_name in ("design", "holdout"):
                    if not parts[per_name]:
                        continue
                    if gate == "sim70": fn = lambda p: np.where(p["simhi"], p["pred"], 0)
                    elif gate == 0.0: fn = lambda p: p["pred"]
                    else: fn = lambda p, g=gate: np.where(p["agree"] >= g, p["pred"], 0)
                    acc, n, bsel = phase_stats(parts[per_name], fn)
                    results.append(dict(cfg=cfg, agg=agg, K=K, gate=gate, period=per_name, acc=acc, n=n, base=bsel))
    R = pd.DataFrame(results)
    R["edge"] = R.acc - R.base
    return R


if __name__ == "__main__":
    R = evaluate()
    R.to_csv(WORK / "grid_results.csv", index=False)
    print("rows", len(R))
