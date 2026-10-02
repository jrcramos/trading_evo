# Research script (2026-10-02): does Kronos-small have directional skill on the nine tracked assets? Run from the repo root:
#   python scripts/research/kronos_test.py
"""
Protocol (written before any result)
  * Model: Kronos-small + Kronos-Tokenizer-base, unchanged, 512 closed daily bars of OHLCV in, 12 sampled 21-bar futures out.
    P(up) = share of samples whose day-21 close is above the last real close. Nothing is fitted or tuned here.
  * Leakage: Kronos was pretrained on 45 exchanges' history that almost certainly includes these assets, so only windows DECIDED on or after
    2025-10-01 (after the model's August 2025 release) count as out of time. Older windows (2023-01 .. 2025-09) are reported as "possibly seen",
    for context only, never for the verdict.
  * Windows: every 3rd bar from 2025-10-01 (every 12th bar 2024-01..2025-09, context only); resolved against the real close 21 bars later (closes read from the same CSVs the app uses).
  * Metrics on the out-of-time windows: per-asset and pooled AUC for "rose over 21 bars" with a 21-day block bootstrap; accuracy of
    "UP if P(up) > 0.5" and of "UP if above the asset's own earlier median" vs ALWAYS-LONG on non-overlapping trades; net P&L per trade at 0.16%.
  * PASS only if: pooled AUC >= 0.54 with 95% interval above 0.5, AND accuracy beats always long by >= 3 points with the paired interval above 0,
    AND the AUC is above 0.5 on at least 6 of 9 assets. (The same bar the other voices are held to.)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from core.kronos_engine import CONTEXT, HORIZON, KronosEngine  # noqa: E402

ASSETS = ["BTC", "ETH", "MSTR", "SP500", "GOLD", "JPY_USD", "NVDA", "GOOGL", "BRK_B"]
CUT = pd.Timestamp("2025-10-01")
STEP = 3
SAMPLES = 12
BATCH = 8
STEP_SEEN = 12            # context windows before the cut: one every 12 bars (about 3 weeks of trades per 2 rows)
WORK = ROOT / "scripts" / "research" / "_work"
COST = 0.0016


def load(a):
    from core.kronos_engine import load_bars
    return load_bars(a)


def block_boot(vals, dates, fn, n=300, seed=0):
    rng = np.random.default_rng(seed)
    blocks = dates // 21
    ub, inv = np.unique(blocks, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    st = np.searchsorted(inv[order], np.arange(len(ub)))
    en = np.append(st[1:], len(order))
    res = []
    for _ in range(n):
        pick = rng.integers(0, len(ub), len(ub))
        ii = np.concatenate([order[st[k]:en[k]] for k in pick])
        try:
            res.append(fn(ii))
        except ValueError:
            pass
    return float(np.percentile(res, 2.5)), float(np.percentile(res, 97.5))


def main():
    eng = KronosEngine()
    rows = []
    cache = WORK / "kronos_windows.csv"
    done = pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=["asset", "as_of", "p_up", "ret_pct", "fwd"])
    seen = set(zip(done["asset"], done["as_of"]))
    t0 = time.time()
    for a in ASSETS:
        df = load(a)
        idx = [i for i in range(CONTEXT, len(df) - HORIZON)
               if (df.index[i] >= CUT and (i - CONTEXT) % STEP == 0) or (pd.Timestamp("2024-01-01") <= df.index[i] < CUT and (i - CONTEXT) % STEP_SEEN == 0)]
        idx = [i for i in idx if (a, str(df.index[i].date())) not in seen]
        for k in range(0, len(idx), BATCH):
            chunk = idx[k:k + BATCH]
            res = eng.predict_many([df.iloc[i - CONTEXT + 1:i + 1] for i in chunk], samples=SAMPLES, seed=k)
            for i, r in zip(chunk, res):
                if r is None:
                    continue
                rows.append({"asset": a, "as_of": str(df.index[i].date()), "p_up": r["p_up"], "ret_pct": r["median_ret_pct"],
                             "fwd": float(df["close"].iloc[i + HORIZON] / df["close"].iloc[i] - 1)})
            if (k // BATCH) % 10 == 0:
                print(f"{time.strftime('%H:%M:%S')} {a} {k + len(chunk)}/{len(idx)}  ({time.time() - t0:.0f}s)", flush=True)
                pd.concat([done, pd.DataFrame(rows)]).to_csv(cache, index=False)
    R = pd.concat([done, pd.DataFrame(rows)]).drop_duplicates(["asset", "as_of"])
    R.to_csv(cache, index=False)
    R["as_of"] = pd.to_datetime(R["as_of"])
    R["up"] = (R["fwd"] > 0).astype(int)
    R["d"] = (R["as_of"] - pd.Timestamp("1970-01-01")).dt.days
    out = {}
    for label, m, step in (("OUT OF TIME (decided >= 2025-10-01)", R["as_of"] >= CUT, STEP), ("possibly seen in pretraining (2024-01 .. 2025-09), context only", R["as_of"] < CUT, STEP_SEEN)):
        S = R[m]
        stride = int(np.ceil(HORIZON / step))
        print(f"\n==== {label}: {len(S)} windows")
        if len(S) < 30:
            continue
        auc = roc_auc_score(S["up"], S["p_up"])
        lo, hi = block_boot(None, S["d"].values, lambda ii: roc_auc_score(S["up"].values[ii], S["p_up"].values[ii]))
        auc_ci = [lo, hi]
        print(f"POOLED AUC {auc:.4f} (95% {lo:.4f}-{hi:.4f})   base up-rate {S['up'].mean() * 100:.1f}%   mean P(up) {S['p_up'].mean():.3f}   "
              f"corr(P(up), 21d outcome) {np.corrcoef(S['p_up'], S['fwd'])[0, 1]:+.3f}")
        per = {}
        accs = {k: [] for k in ("nn", "med", "long", "pnl_long", "pnl_flat", "pnl_ls", "d")}
        print(f"{'asset':8}{'n':>5}{'up-rate':>9}{'AUC':>8}{'acc P>.5':>10}{'always long':>12}")
        for a in ASSETS:
            A = S[S["asset"] == a].sort_values("as_of")
            if len(A) < 20 or A["up"].nunique() < 2:
                continue
            per[a] = roc_auc_score(A["up"], A["p_up"])
            # rows are `step` bars apart, trades must be >= 21 bars apart -> every `stride`-th row, every phase
            ac = []
            for ph in range(stride):
                B = A.iloc[ph::stride]
                med = np.array([A["p_up"].iloc[:max(1, A.index.get_loc(i) - stride)].median() for i in B.index])
                up = B["up"].values > 0
                r = B["fwd"].values
                c1, c2 = B["p_up"].values > 0.5, B["p_up"].values > med
                ac.append((np.mean(c1 == up), np.mean(up)))
                for key, val in (("nn", c1 == up), ("med", c2 == up), ("long", up), ("pnl_long", r - COST), ("pnl_flat", np.where(c1, r - COST, 0.0)),
                                 ("pnl_ls", np.where(c1, r, -r) - COST), ("d", B["d"].values)):
                    accs[key].append(val)
            ac = np.array(ac)
            print(f"{a:8}{len(A):5d}{A['up'].mean() * 100:8.1f}%{per[a]:8.3f}{ac[:, 0].mean() * 100:9.1f}%{ac[:, 1].mean() * 100:11.1f}%")
        P = {k: np.concatenate(v) for k, v in accs.items()}
        pooled = {}
        for name, x, ref in (("accuracy P>0.5", P["nn"], P["long"]), ("accuracy above own median", P["med"], P["long"]),
                             ("net P&L long/flat", P["pnl_flat"], P["pnl_long"]), ("net P&L long/short", P["pnl_ls"], P["pnl_long"])):
            diff = x.astype(float) - ref.astype(float)
            lo, hi = block_boot(None, P["d"], lambda ii: diff[ii].mean())
            print(f"  {name:28s} {x.mean() * 100:+7.2f}  always long {ref.mean() * 100:+7.2f}  diff {diff.mean() * 100:+6.2f} (95% {lo * 100:+6.2f} .. {hi * 100:+6.2f})")
            pooled[name] = [float(x.mean()), float(ref.mean()), float(diff.mean()), lo, hi]
        out[label] = {"auc": auc, "ci": auc_ci, "per_asset_auc": per, "pooled": pooled}
        if label.startswith("OUT"):
            c1 = auc >= 0.54 and auc_ci[0] > 0.5
            c2 = pooled["accuracy P>0.5"][2] >= 0.03 and pooled["accuracy P>0.5"][3] > 0
            c3 = sum(v > 0.5 for v in per.values()) >= 6
            print(f"\nPRE-REGISTERED RULE: AUC>=0.54 with interval above 0.5: {c1}; accuracy beats always long by >=3 points: {c2}; AUC>0.5 on >=6 of 9: {c3} -> "
                  f"{'PASS' if (c1 and c2 and c3) else 'FAIL'}")
            out["pass"] = bool(c1 and c2 and c3)
    (WORK / "kronos_test.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
