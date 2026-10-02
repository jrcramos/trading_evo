# Research script (2026-10-01): pretrain a TimesFM-style network on ALL the public price history I could download, then apply it
# out of time to the app's assets. Run from the repo root:
#   python scripts/research/global_nn/train_eval.py --model gru --split A [--seed 0]
#   python scripts/research/global_nn/train_eval.py --smoke            (pipeline check on a label that IS in the input)
"""
Protocol (fixed before looking at any result)
  * Input: the last 256 daily log returns of one series (value-only, like TimesFM), z-scored per window (RevIN) plus the
    information RevIN removes (annualised vol, recent/long vol ratio, trend t-stat) as a 3-number scale vector.
  * Target: did the series rise over the next 21 bars (binary, BCE). One shared model for every series.
  * Split A ("pretrain once, apply onward", the user's protocol): train on windows whose 21-bar label ended before
    2009-10-15, early-stop on windows decided 2009-11..2012-11, TEST on every window decided 2013-01-01 or later, never refit.
  * Evaluation sets: (1) the 9 app assets, (2) Ken French industry portfolios + the market (survivor-free control),
    (3) today's S&P 500/400 members (survivor-biased), (4) indices/ETFs/FX/crypto/commodities.
  * Metric: AUC of P(up) for "rose over 21 bars", 95% interval from a 21-day block bootstrap over dates (rows on one date are
    not independent); accuracy vs always-long on non-overlapping trades for the app assets.
"""
import argparse
import copy
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from core import nn_models                              # noqa: E402
from core.nn_models import H, T, prep                   # noqa: E402

WORK = ROOT / "scripts" / "research" / "_work" / "global_nn"
APP = {"BTC": "Y_BTC-USD", "ETH": "Y_ETH-USD", "GOLD": "Y_GC=F", "SP500": "Y_^GSPC", "NVDA": "Y_NVDA", "GOOGL": "Y_GOOGL",
       "BRK_B": "Y_BRK-B", "MSTR": "Y_MSTR", "JPY_USD": "Y_JPY=X"}
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def d2i(s):
    return int(np.datetime64(s, "D").astype(int))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ data
class Universe:
    def __init__(self):
        z = np.load(WORK / "universe.npz", allow_pickle=False)
        self.names, self.kinds = z["names"], z["kinds"]
        self.off, self.dates, self.rets = z["offsets"], z["dates"].astype(np.int64), z["rets"].astype(np.float32)
        N, S = len(self.rets), len(self.names)
        self.sid = np.repeat(np.arange(S), np.diff(self.off))
        self.pos = np.arange(N) - self.off[self.sid]
        length = np.diff(self.off)[self.sid]
        self.valid = (self.pos >= T) & (self.pos + H < length)
        cs = np.cumsum(self.rets.astype(np.float64))
        g = np.arange(N)
        F = np.full(N, np.nan)
        v = self.valid
        F[v] = cs[g[v] + H] - cs[g[v]]
        self.F = F
        self.up = (F > 0).astype(np.float32)
        self.dend = np.zeros(N, dtype=np.int64)
        self.dend[v] = self.dates[g[v] + H]
        log(f"universe: {S} series, {N:,} returns, {int(v.sum()):,} usable windows, {pd.Series(self.kinds).value_counts().to_dict()}")

    def splits(self):
        D, de, v = self.dates, self.dend, self.valid
        train = v & (de < d2i("2009-10-15"))
        val = v & (D >= d2i("2009-11-01")) & (de < d2i("2012-12-15"))
        test = v & (D >= d2i("2013-01-01"))
        return train, val, test


# ------------------------------------------------------------------ models (one definition, shared with core/nn_engine.py)
def make_model(kind):
    return nn_models.build(kind).to(dev)


# ------------------------------------------------------------------ training
class Gather:
    def __init__(self, U):
        self.R = torch.from_numpy(U.rets).to(dev)
        self.up = torch.from_numpy(U.up).to(dev)
        self.offs = torch.arange(-T + 1, 1, device=dev)

    def batch(self, g):
        g = torch.as_tensor(g, device=dev)
        x = self.R[g[:, None] + self.offs[None, :]]
        return x, g


@torch.no_grad()
def predict(model, G, idx, bs=16384):
    model.eval()
    out = []
    for i in range(0, len(idx), bs):
        x, g = G.batch(idx[i: i + bs])
        xx, s = prep(x)
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
            out.append(model(xx, s).float().sigmoid().cpu().numpy())
    return np.concatenate(out)


def train(model_kind, U, G, train_idx, val_idx, seed, max_epochs=14, steps=300, bs=4096, lr=1e-3, patience=3, label=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_model(model_kind)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    scaler = torch.cuda.amp.GradScaler(enabled=dev.type == "cuda")
    lossf = nn.BCEWithLogitsLoss()
    val_sub = rng.choice(val_idx, size=min(len(val_idx), 300_000), replace=False)
    yv = (G.up[torch.as_tensor(val_sub, device=dev)].cpu().numpy() if label is None else label(G, val_sub))
    best, best_state, bad = -1.0, None, 0
    for ep in range(1, max_epochs + 1):
        model.train()
        t0, tot = time.time(), 0.0
        for _ in range(steps):
            g = rng.choice(train_idx, size=bs)
            x, gt = G.batch(g)
            y = G.up[gt] if label is None else torch.as_tensor(label(G, g), device=dev)
            xx, s = prep(x)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                loss = lossf(model(xx, s).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tot += float(loss)
        pv = predict(model, G, val_sub)
        auc = roc_auc_score(yv, pv)
        log(f"  [{model_kind} seed {seed}] epoch {ep:2d}  train loss {tot / steps:.4f}  val AUC {auc:.4f}  ({time.time() - t0:.0f}s)")
        if auc > best + 1e-4:
            best, best_state, bad = auc, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    log(f"  best val AUC {best:.4f}")
    return model, best


# ------------------------------------------------------------------ evaluation helpers
def block_auc(y, p, dates, n=300, seed=0):
    a = roc_auc_score(y, p)
    rng = np.random.default_rng(seed)
    blocks = dates // 21
    ub, inv = np.unique(blocks, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    starts = np.searchsorted(inv[order], np.arange(len(ub)))
    ends = np.append(starts[1:], len(order))
    bs = []
    for _ in range(n):
        pick = rng.integers(0, len(ub), len(ub))
        ii = np.concatenate([order[starts[k]:ends[k]] for k in pick])
        if y[ii].min() != y[ii].max():
            bs.append(roc_auc_score(y[ii], p[ii]))
    return a, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def thin_accuracy(call, up, H=H):
    """Accuracy of calls (+1/-1) vs the outcome on non-overlapping 21-bar trades, mean over the 21 phase offsets."""
    accs = []
    for off in range(H):
        sel = np.arange(off, len(call), H)
        if len(sel):
            accs.append(np.mean(call[sel] == np.where(up[sel] > 0, 1, -1)))
    return float(np.mean(accs) * 100)


def evaluate(U, idx, p, tag):
    D = U.dates[idx]
    y = U.up[idx]
    sid = U.sid[idx]
    kinds = U.kinds[sid]
    res = {"tag": tag}
    print(f"\n==== {tag}: {len(idx):,} test windows, decided {pd.Timestamp('1970-01-01') + pd.Timedelta(days=int(D.min())):%Y-%m-%d} .. "
          f"{pd.Timestamp('1970-01-01') + pd.Timedelta(days=int(D.max())):%Y-%m-%d}")

    def line(label, m):
        if m.sum() < 500 or y[m].min() == y[m].max():
            return
        a, lo, hi = block_auc(y[m], p[m], D[m], n=200)
        print(f"  {label:44s} AUC {a:.4f}  (95% {lo:.4f}-{hi:.4f})   rows {int(m.sum()):>8,}   base up-rate {y[m].mean() * 100:.1f}%")
        return a

    app_ids = {a: int(np.where(U.names == n)[0][0]) for a, n in APP.items() if n in set(U.names)}
    app_mask = np.isin(sid, list(app_ids.values()))
    res["app_auc"] = line("THE 9 APP ASSETS (pooled)", app_mask)
    per = {}
    for a, s in app_ids.items():
        m = sid == s
        if m.sum() > 500 and y[m].min() != y[m].max():
            per[a] = roc_auc_score(y[m], p[m])
    print("  per asset AUC: " + "  ".join(f"{a} {v:.3f}" for a, v in per.items()) + f"   | mean {np.mean(list(per.values())):.3f}")
    res["per_asset_auc"] = per
    line("survivor-free: French industries + market", np.char.startswith(U.names[sid].astype(str), "FF"))
    line("today's S&P 500/400 members (survivors)", np.isin(kinds, ["stock", "stock400"]))
    for k in ("index", "etf", "fx", "crypto", "commodity"):
        line(f"class {k}", kinds == k)
    # per calendar year on the app assets
    yrs = (pd.to_datetime(D, unit="D").year).values
    ys = {}
    for yv in sorted(set(yrs[app_mask])):
        m = app_mask & (yrs == yv)
        if m.sum() > 300 and y[m].min() != y[m].max():
            ys[int(yv)] = roc_auc_score(y[m], p[m])
    print("  app assets AUC by year: " + "  ".join(f"{k}:{v:.2f}" for k, v in ys.items()))
    res["by_year"] = ys

    # accuracy on the app assets: call UP when p is above the asset's own earlier median (causal), vs always long
    rows = []
    for a, s in app_ids.items():
        m = np.where(sid == s)[0]
        if len(m) < 400:
            continue
        pp, yy = p[m], y[m]
        thr = np.array([np.median(pp[:max(i - H, 1)]) if i > 100 else 0.5 for i in range(len(pp))])
        call = np.where(pp > thr, 1, -1)
        rows.append((a, thin_accuracy(call, yy), thin_accuracy(np.where(pp > 0.5, 1, -1), yy), thin_accuracy(np.ones(len(yy)), yy)))
    if rows:
        print(f"  {'asset':8} {'call UP above own earlier median':>34} {'call UP if p>0.5':>18} {'always long':>12}")
        for a, c1, c2, c3 in rows:
            print(f"  {a:8} {c1:33.1f}% {c2:17.1f}% {c3:11.1f}%")
        print(f"  {'mean':8} {np.mean([r[1] for r in rows]):33.1f}% {np.mean([r[2] for r in rows]):17.1f}% {np.mean([r[3] for r in rows]):11.1f}%")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gru", choices=["gru", "transformer"])
    ap.add_argument("--split", default="A")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stride", type=int, default=3, help="evaluate every n-th test window outside the app assets")
    ap.add_argument("--train-from", default=None, help="train only on windows decided on/after this date (data-scaling test)")
    ap.add_argument("--series-frac", type=float, default=1.0, help="train on a random fraction of the series (data-scaling test)")
    ap.add_argument("--tag", default="", help="suffix for the saved predictions file")
    a = ap.parse_args()
    U = Universe()
    G = Gather(U)
    train_m, val_m, test_m = U.splits()
    if a.train_from:
        train_m = train_m & (U.dates >= d2i(a.train_from))
    if a.series_frac < 1.0:
        keep_series = np.random.default_rng(123).random(len(U.names)) < a.series_frac
        train_m = train_m & keep_series[U.sid]
    tr, va, te = np.nonzero(train_m)[0], np.nonzero(val_m)[0], np.nonzero(test_m)[0]
    log(f"train {len(tr):,} windows, val {len(va):,}, test {len(te):,}")
    if a.smoke:
        # the label "the last 5 returns summed are positive" is computable from the input: a working pipeline must find it
        def lab(G, g):
            gt = torch.as_tensor(g, device=dev)
            return (G.R[gt[:, None] + torch.arange(-4, 1, device=dev)[None, :]].sum(1) > 0).float().cpu().numpy()
        model, best = train(a.model, U, G, tr, va, 0, max_epochs=3, steps=150, label=lab)
        print(f"SMOKE val AUC {best:.4f} (must be > 0.9)")
        return
    model, best = train(a.model, U, G, tr, va, a.seed)
    app_ids = {int(np.where(U.names == n)[0][0]) for n in APP.values() if n in set(U.names)}
    keep = np.isin(U.sid[te], list(app_ids)) | (np.arange(len(te)) % a.stride == 0)
    te = te[keep]
    p = predict(model, G, te)
    out = WORK / f"preds_{a.split}_{a.model}_s{a.seed}{a.tag}.npz"
    np.savez_compressed(out, idx=te, p=p, val_auc=best)
    evaluate(U, te, p, f"split {a.split} / {a.model} / seed {a.seed}")
    log(f"saved {out}")


if __name__ == "__main__":
    main()
