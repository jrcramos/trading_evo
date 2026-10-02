# Research script (2026-10-02): the user's challenge. "A network trained until a year ago and tested on the last year, 79% direction accuracy,
# how can it lose money?" Run from the repo root:   python scripts/research/global_nn/last_year_test.py
"""
Protocol (written before any result)
  * Same network family and data as the shipped network (4 models: 2 GRU + 2 transformer, mean of their P(up)), the same 1,086-series universe
    (Ken French industries from 1926 + Yahoo stocks/indices/ETFs/FX/crypto/commodities) and the same target: rose over the next 21 bars.
  * Training windows: label resolved before 2025-03-15. Early stopping on windows decided 2025-04-01 .. resolved before 2025-09-15
    (so the network is "trained until about a year ago"). TEST: every window decided on or after 2025-10-01, never refit, never tuned.
  * The 9 app assets, non-overlapping 21-bar trades (every one of the 21 start phases, averaged):
      - direction accuracy of "UP if p>0.5" and of "UP if p is above the asset's own earlier median" vs ALWAYS-LONG on the same trades;
      - net P&L per trade at 0.16% a round trip for: always long, network long/flat, network long/short (1x);
      - paired difference vs always long with a 21-day block bootstrap over dates (95% interval).
  * Whole universe (1,000+ series, last year): AUC with a block-bootstrap interval, because nine assets for eleven months is only ~110 trades.
  * PASS only if ALL hold: (1) accuracy beats always-long on the 9-asset trades by >= 3 points with the 95% interval above 0; (2) network long/flat
    net P&L per trade beats always long with the interval above 0; (3) universe AUC >= 0.53 with the interval above 0.5.
  * What 79% would mean: a base rate. If 79% of last year's 21-day windows were up, "always long" scores 79% with no model at all.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_eval as te_  # noqa: E402
from train_eval import APP, Gather, Universe, block_auc, d2i, log, predict, train  # noqa: E402

COST = 0.0016
H = te_.H
WORK = te_.WORK


def thin(mask_len, off):
    return np.arange(off, mask_len, H)


def paired_boot(diff, dates, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    blocks = dates // 21
    ub, inv = np.unique(blocks, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    starts = np.searchsorted(inv[order], np.arange(len(ub)))
    ends = np.append(starts[1:], len(order))
    means = []
    for _ in range(n):
        pick = rng.integers(0, len(ub), len(ub))
        ii = np.concatenate([order[starts[k]:ends[k]] for k in pick])
        means.append(diff[ii].mean())
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    U = Universe()
    G = Gather(U)
    print("universe last decision date:", pd.Timestamp("1970-01-01") + pd.Timedelta(days=int(U.dates.max())))
    v, D, de = U.valid, U.dates, U.dend
    train_m = v & (de < d2i("2025-03-15"))
    val_m = v & (D >= d2i("2025-04-01")) & (de < d2i("2025-09-15"))
    test_m = v & (D >= d2i("2025-10-01"))
    tr, va, te = np.nonzero(train_m)[0], np.nonzero(val_m)[0], np.nonzero(test_m)[0]
    log(f"train {len(tr):,} windows, val {len(va):,}, test {len(te):,}")
    ps, vals = [], []
    for kind, seed in (("gru", 0), ("gru", 1), ("transformer", 0), ("transformer", 1)):
        f = WORK / f"preds_lastyear_{kind}_s{seed}.npz"
        if "--reuse" in sys.argv and f.exists():          # re-run only the evaluation on saved predictions
            z = np.load(f)
            assert np.array_equal(z["idx"], te)
            ps.append(z["p"])
            vals.append(float(z["val_auc"]))
            continue
        model, best = train(kind, U, G, tr, va, seed)
        ps.append(predict(model, G, te))
        vals.append(best)
        np.savez_compressed(f, idx=te, p=ps[-1], val_auc=best)
    p = np.mean(ps, axis=0)
    y, Dt, sid = U.up[te], U.dates[te], U.sid[te]
    Fv = U.F[te]
    out = {"val_auc": vals, "test_windows": int(len(te))}
    print(f"\n==== TEST: {len(te):,} windows decided {pd.Timestamp('1970-01-01') + pd.Timedelta(days=int(Dt.min())):%Y-%m-%d} .. "
          f"{pd.Timestamp('1970-01-01') + pd.Timedelta(days=int(Dt.max())):%Y-%m-%d}; validation AUCs {vals}")
    a, lo, hi = block_auc(y, p, Dt, n=300)
    print(f"WHOLE UNIVERSE last year: AUC {a:.4f} (95% {lo:.4f}-{hi:.4f})  base up-rate {y.mean() * 100:.1f}%")
    out["universe_auc"] = [a, lo, hi]
    kinds = U.kinds[sid]
    for k in sorted(set(kinds.tolist())):
        m = kinds == k
        if m.sum() > 500 and y[m].min() != y[m].max():
            print(f"   class {k:10s} AUC {roc_auc_score(y[m], p[m]):.4f}  rows {int(m.sum()):,}  base up {y[m].mean() * 100:.1f}%")

    app = {a_: int(np.where(U.names == n)[0][0]) for a_, n in APP.items() if n in set(U.names)}
    rows = []
    pool = {k: [] for k in ("acc_nn", "acc_med", "acc_long", "pnl_long", "pnl_flat", "pnl_ls", "pnl_flat_med", "date")}
    print(f"\n{'asset':8}{'trades':>7}{'up-rate':>9}{'acc p>.5':>10}{'acc>median':>12}{'always long':>12}{'  AUC':>8}   net %/trade: long | NN long/flat | NN long/short")
    for a_, s in app.items():
        m = np.where(sid == s)[0]
        if len(m) < 60:
            continue
        pp, yy, ff, dd = p[m], y[m], Fv[m], Dt[m]
        med = np.array([np.median(pp[:max(i - H, 1)]) if i > 60 else 0.5 for i in range(len(pp))])
        accs = []
        for off in range(H):
            sel = thin(len(m), off)
            if len(sel) == 0:
                continue
            r = np.expm1(ff[sel])
            up = yy[sel] > 0
            c1, c2 = pp[sel] > 0.5, pp[sel] > med[sel]
            accs.append((np.mean(c1 == up), np.mean(c2 == up), np.mean(up), np.mean(r - COST), np.mean(np.where(c1, r - COST, 0.0)),
                         np.mean(np.where(c1, r, -r) - COST), len(sel)))
            for key, val in (("acc_nn", (c1 == up)), ("acc_med", (c2 == up)), ("acc_long", up), ("pnl_long", r - COST),
                             ("pnl_flat", np.where(c1, r - COST, 0.0)), ("pnl_ls", np.where(c1, r, -r) - COST),
                             ("pnl_flat_med", np.where(c2, r - COST, 0.0)), ("date", dd[sel])):
                pool[key].append(val)
        A = np.array(accs)
        auc = roc_auc_score(yy, pp) if yy.min() != yy.max() else float("nan")
        rows.append(a_)
        print(f"{a_:8}{int(A[:, 6].mean()):7d}{A[:, 2].mean() * 100:8.1f}%{A[:, 0].mean() * 100:9.1f}%{A[:, 1].mean() * 100:11.1f}%{A[:, 2].mean() * 100:11.1f}%{auc:8.3f}   "
              f"{A[:, 3].mean() * 100:+6.2f} | {A[:, 4].mean() * 100:+6.2f} | {A[:, 5].mean() * 100:+6.2f}")
    P = {k: np.concatenate(v) for k, v in pool.items()}
    print("\nPOOLED over the 9 assets (every start phase):")
    res = {}
    for name, x, ref in (("accuracy p>0.5", P["acc_nn"], P["acc_long"]), ("accuracy above own median", P["acc_med"], P["acc_long"]),
                         ("net P&L long/flat (p>0.5)", P["pnl_flat"], P["pnl_long"]), ("net P&L long/flat (above median)", P["pnl_flat_med"], P["pnl_long"]),
                         ("net P&L long/short (p>0.5)", P["pnl_ls"], P["pnl_long"])):
        mean, lo, hi = paired_boot(x.astype(float) - ref.astype(float), P["date"])
        scale = 100
        print(f"  {name:36s} mean {x.mean() * scale:+7.2f}   always long {ref.mean() * scale:+7.2f}   difference {mean * scale:+6.2f} (95% {lo * scale:+6.2f} .. {hi * scale:+6.2f})")
        res[name] = {"nn": float(x.mean()), "long": float(ref.mean()), "diff": [mean, lo, hi]}
    out["pooled"] = res
    c1 = res["accuracy p>0.5"]["diff"][1] > 0 and res["accuracy p>0.5"]["diff"][0] >= 0.03
    c2 = res["net P&L long/flat (p>0.5)"]["diff"][1] > 0
    c3 = a >= 0.53 and lo > 0.5
    print(f"\nPRE-REGISTERED RULE: (1) accuracy beats always long by >=3 points, interval above 0: {c1}; (2) long/flat beats always long net, interval above 0: {c2}; "
          f"(3) universe AUC >= 0.53 with interval above 0.5: {c3}  ->  {'PASS' if (c1 and c2 and c3) else 'FAIL'}")
    out["pass"] = bool(c1 and c2 and c3)
    (WORK / "last_year_test.json").write_text(json.dumps(out, indent=1))
    log("done")


if __name__ == "__main__":
    main()
