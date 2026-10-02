# Research script (2026-10-01): do analogs found in a POOLED library of all nine assets predict 21-day direction better than
# each asset's own history alone? Run from the repo root: python scripts/research/pooled_analog_test.py
"""
Why this test: each asset has only ~100 independent 21-day windows in its own history, so a K=6 neighbour set is very noisy.
Pooling the nine assets' histories gives ~10x more analogs. Shapes are made scale-free (daily returns divided by the asset's
trailing 63-day volatility), so a pattern in NVDA can match one in gold.

Protocol (causal): a query on date d may only match library windows whose 21-bar outcome was already known BEFORE d
(outcome date < d), for every asset in the library. Scored on non-overlapping 21-bar trades per asset (mean over phase
offsets) against always-long on the same dates; AUC of the neighbours' mean outcome with a 21-bar block bootstrap.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from core.timesfm_backtest import ASSETS, load_closes   # noqa: E402

H = 21
VOLW = 63
TEST_FROM = pd.Timestamp("2012-01-01")


def build(assets, L, kind):
    """Per-asset windows (rows) + metadata. kind: 'ret' (z-scored daily returns) or 'path' (their cumulative sum)."""
    rows, meta = [], []
    for aid in assets:
        c = load_closes(aid)
        c = c[~c.index.duplicated()].dropna()
        p = c.values.astype(float)
        d = c.index.values
        r = np.zeros(len(p))
        r[1:] = np.diff(np.log(p))
        vol = pd.Series(r).rolling(VOLW, min_periods=VOLW).std().values       # known at bar i (includes r_i)
        z = r / vol
        n = len(p)
        first = VOLW + L
        idx = np.arange(first, n)
        if len(idx) == 0:
            continue
        win = np.lib.stride_tricks.sliding_window_view(z, L)[idx - L + 1]      # window ending at bar i
        if kind == "path":
            win = np.cumsum(win, axis=1)
        win = win - win.mean(axis=1, keepdims=True)
        nrm = np.linalg.norm(win, axis=1, keepdims=True)
        ok = (nrm[:, 0] > 1e-9) & np.isfinite(win).all(axis=1)
        fwd = np.full(n, np.nan)
        fwd[:-H] = np.log(p[H:] / p[:-H])
        known = np.full(n, np.datetime64("NaT"), dtype="datetime64[ns]")
        known[:-H] = d[H:]
        rows.append(pd.DataFrame({
            "asset": aid, "bar": idx, "date": d[idx], "known": known[idx], "fwd": fwd[idx] / (vol[idx] * np.sqrt(H)),
            "up": (fwd[idx] > 0).astype(float), "fwd_raw": fwd[idx], "ok": ok}))
        meta.append(win / np.where(nrm > 1e-9, nrm, 1.0))
    meta = np.vstack(meta).astype(np.float32)
    df = pd.concat(rows, ignore_index=True)
    return df, meta


def predict(df, W, K, pooled, chunk=400):
    """Mean neighbour outcome (vol-scaled 21-bar return) and up-share for every query row with a known label."""
    lib = df[df["known"].notna() & df["ok"]].copy()
    lib_idx = lib.sort_values("known").index.values
    lib_known = df.loc[lib_idx, "known"].values
    lib_asset = df.loc[lib_idx, "asset"].values
    lib_W = W[lib_idx]
    lib_fwd = df.loc[lib_idx, "fwd"].values
    lib_up = df.loc[lib_idx, "up"].values

    q = df[(df["date"] >= TEST_FROM) & df["known"].notna() & df["ok"]].sort_values("date")
    qi = q.index.values
    score = np.full(len(df), np.nan)
    share = np.full(len(df), np.nan)
    for s in range(0, len(qi), chunk):
        ci = qi[s: s + chunk]
        qd = df.loc[ci, "date"].values
        m = np.searchsorted(lib_known, qd, side="left")           # library rows with known < query date
        mm = int(m.max())
        if mm < K + 5:
            continue
        sims = W[ci] @ lib_W[:mm].T                                # (chunk, mm) Pearson correlations
        cols = np.arange(mm)[None, :]
        sims[cols >= m[:, None]] = -np.inf
        qa = df.loc[ci, "asset"].values
        same = lib_asset[:mm][None, :] == qa[:, None]
        if pooled == "own":
            sims[~same] = -np.inf
        elif pooled == "others":
            sims[same] = -np.inf
        top = np.argpartition(-sims, K, axis=1)[:, :K]
        ok = np.take_along_axis(sims, top, axis=1) > -np.inf
        f = lib_fwd[top]
        u = lib_up[top]
        cnt = ok.sum(axis=1)
        good = cnt >= max(3, K // 2)
        score[ci[good]] = (np.where(ok, f, 0.0).sum(axis=1) / np.maximum(cnt, 1))[good]
        share[ci[good]] = (np.where(ok, u, 0.0).sum(axis=1) / np.maximum(cnt, 1))[good]
    out = df.assign(score=score, share=share)
    return out[out["score"].notna()]


def thin_acc(g, call_col):
    accs = []
    for off in range(H):
        s = g.iloc[off::H]
        if len(s):
            accs.append(((s[call_col] > 0) == (s["up"] > 0)).mean())
    return float(np.mean(accs) * 100)


def evaluate(res, label):
    res = res.sort_values(["asset", "date"])
    res = res.assign(call=np.where(res["share"] > 0.5, 1, -1), longc=1, mean_call=np.where(res["score"] > 0, 1, -1))
    per = {}
    for a, g in res.groupby("asset"):
        per[a] = (thin_acc(g, "call"), thin_acc(g, "longc"), len(g))
    knn = np.mean([v[0] for v in per.values()])
    lng = np.mean([v[1] for v in per.values()])
    # AUC of the neighbours' up-share and mean outcome with a block bootstrap on the pooled rows
    r = res.sort_values("date")
    a1 = roc_auc_score(r["up"], r["share"])
    a2 = roc_auc_score(r["up"], r["score"])
    rng = np.random.default_rng(0)
    blocks = (r["date"].map(pd.Timestamp.toordinal) // 21).values
    ub = np.unique(blocks)
    idx = {u: np.where(blocks == u)[0] for u in ub}
    y, x = r["up"].values, r["score"].values
    bs = []
    for _ in range(200):
        ii = np.concatenate([idx[u] for u in rng.choice(ub, len(ub))])
        bs.append(roc_auc_score(y[ii], x[ii]))
    print(f"{label:34s} accuracy {knn:5.1f}%  vs always long {lng:5.1f}%  ({knn - lng:+5.1f})   AUC share {a1:.3f}  AUC mean-outcome {a2:.3f} "
          f"(95% {np.percentile(bs, 2.5):.3f}-{np.percentile(bs, 97.5):.3f})   queries {len(res)}")
    return per


def main():
    t0 = time.time()
    for kind in ("path", "ret"):
        for L in (21, 63):
            df, W = build(ASSETS, L, kind)
            print(f"\n--- shape = {kind} of vol-scaled returns, window {L} days  (library {len(df)} windows, {df['asset'].nunique()} assets) ---")
            for K in (20, 100):
                for pooled in ("own", "all", "others"):
                    res = predict(df, W, K, pooled)
                    evaluate(res, f"K={K:3d} library={pooled}")
            print(f"[{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
