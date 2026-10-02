# Research script (2026-10-02): the user's "try and try again" lab. Exotic inputs (Gaussian smoothing, PCA, hand-made multi-scale features, a pretrained
# autoencoder layer) in front of a small network that predicts "rose over the next 21 bars". Run from the repo root:
#   python scripts/research/global_nn/input_lab.py [--round 1]
"""
Protocol (written before any result)
  Eras (labels never cross an era boundary):
    TRAIN       windows whose 21-bar label resolved before 2022-09-15
    VALIDATION  windows decided 2022-10-01 .. resolved before 2024-09-30   <- all iteration, early stopping and recipe choice happen here
    HOLDOUT     windows decided on or after 2025-10-01 (the last unseen year); NOT touched in this script (see --holdout, run once, for the chosen recipe)
  Why validation and not the training data: a flexible model beats a coin flip on its own training data on pure noise (harness_controls.py), so
  "beats buy-and-hold in training" cannot select anything. The user's rule ("keep changing inputs until it beats buy-and-hold") is applied to the validation era.
  Nulls: every recipe is ALSO run on a shuffled universe (each series' returns permuted: same distributions, no time structure). Trying R recipes inflates the best
  score by chance; the best null score across the same R recipes is the bar a real recipe must clear.
  A recipe PASSES validation only if ALL hold:
    (1) pooled universe AUC >= 0.53 on validation, 95% block-bootstrap interval above 0.5, and above the best null recipe's AUC;
    (2) on the nine assets, non-overlapping 21-bar trades, net 0.16% per trade, "long unless p is in the asset's own causal bottom 30%" beats the
        EXPOSURE-MATCHED baseline (hold 70% of every trade's return, i.e. skip at random) by a positive pooled mean with the 95% paired block-bootstrap
        interval above 0. (Round 1 compared with full always-long, which any skipping handicaps in a rising market; changed for round 2, disclosed.)
    (3) within-asset AUC above 0.5 on at least 6 of the 9 assets.
  Round 2 (--liquid N): train and validate only on the nine assets, every commodity future and the N most-traded stocks/ETFs/crypto by median dollar
  volume in the two years before 2022-09-15 (indices, FX and the French portfolios have no traded volume and are dropped). Recipes may use a "rel" target:
  rose over 21 bars MORE than the series' own trailing average 21-bar return (known at decision time), which asks for timing within an asset instead of asset ranking.
  Round 6 (replication, written 2026-10-02 before it ran, after seeing rounds 1-5): the five sequence-network recipes and their ensemble are re-trained in the
  earlier era (train resolved before 2020-09-15, validation 2020-10..2022-09). REPLICATED only if the ensemble's strategy interval is above 0 AND its AUC interval is
  above 0.5 AND at least 3 of the 5 members also have a strategy interval above 0. Only then is the unseen year used, once, for the ensemble refit through 2025-09.
  Recipes are listed in RECIPES below; nothing is added after seeing validation results within a round, and every round's recipe count is reported.
"""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_eval as te  # noqa: E402
from train_eval import APP, Universe, block_auc, d2i, log  # noqa: E402
from core import nn_models  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

dev = te.dev
T, H = te.T, te.H
WORK = te.WORK
COST = 0.0016
EVAL = list(APP)        # the assets the strategy / per-asset tests are scored on (set from --assets)


# ------------------------------------------------------------------ data
def recompute(U):
    N = len(U.rets)
    cs = np.cumsum(U.rets.astype(np.float64))
    g = np.arange(N)
    v = U.valid
    F = np.full(N, np.nan)
    F[v] = cs[g[v] + H] - cs[g[v]]
    U.F = F
    U.up = (F > 0).astype(np.float32)
    return U


def null_universe(U, seed=0):
    """Same series, same dates, each series' returns randomly permuted: marginal distributions kept, all time structure destroyed."""
    V = copy.copy(U)
    rng = np.random.default_rng(seed)
    r = U.rets.copy()
    for a, b in zip(U.off[:-1], U.off[1:]):
        r[a:b] = r[a:b][rng.permutation(b - a)]
    V.rets = r
    return recompute(V)


def rel_label(U):
    """1 if the next 21 bars beat the series' OWN trailing average 21-bar return (mean daily return of the past <=756 bars, known at decision time)."""
    cs = np.cumsum(U.rets.astype(np.float64))
    g = np.arange(len(U.rets))
    L = np.minimum(U.pos, 756)
    m = (cs[g] - cs[np.maximum(g - L, 0)]) / np.maximum(L, 1)
    return np.where(np.isnan(U.F), 0.0, (U.F > 21 * m).astype(np.float32)).astype(np.float32)


def liquid_series(U, top_n, asof="2022-09-15"):
    """Series to train on: the nine app assets + every commodity future + the top_n stocks/ETFs/crypto by median daily DOLLAR volume over the
    two years before `asof` (known at the time; nothing from the validation or holdout era is used to choose). Indices, FX and the French portfolios
    have no traded volume and are dropped (except the app's own S&P 500 and yen series)."""
    dv = pd.read_parquet(WORK / "dollar_volume_daily.parquet")
    win = dv.loc[pd.Timestamp(asof) - pd.Timedelta(days=730):pd.Timestamp(asof)]      # (data starts 2019-09: earlier eras get a shorter window)
    med = win.median().dropna()
    med = med[med > 0]
    cand = {}
    for n, k in zip(U.names.astype(str), U.kinds.astype(str)):
        if k in ("stock", "stock400", "etf", "crypto") and n[2:] in med.index:
            cand[n] = float(med[n[2:]])
    top = sorted(cand, key=cand.get, reverse=True)[:top_n]
    keep = set(top) | {n for n, k in zip(U.names.astype(str), U.kinds.astype(str)) if k == "commodity"} | {APP[k] for k in EVAL}
    return np.isin(U.names.astype(str), list(keep)), cand, top


def ctx_table(U):
    """Market-wide state on every calendar date, from the S&P 500 series only, using returns up to and including that date (causal):
    21/63/126-bar return, 21-bar vol over 252-bar vol, distance from the 200-bar average, drawdown from the 252-bar high. Returns (first_date, array[days, 6])."""
    s = int(np.where(U.names.astype(str) == "Y_^GSPC")[0][0])
    a, b = U.off[s], U.off[s + 1]
    d = pd.to_datetime(U.dates[a:b].astype("datetime64[D]"))
    r = pd.Series(U.rets[a:b].astype(float), index=d)
    cs = r.cumsum()
    f = pd.DataFrame({"r21": cs - cs.shift(21), "r63": cs - cs.shift(63), "r126": cs - cs.shift(126),
                      "vr": r.rolling(21).std() / r.rolling(252).std(), "sma": cs - cs.rolling(200).mean(), "dd": cs - cs.rolling(252).max()})
    f = f.reindex(pd.date_range(f.index.min(), f.index.max(), freq="D")).ffill()
    return int(np.datetime64(f.index.min(), "D").astype(int)), f.fillna(0.0).values.astype(np.float32)


class Gather:
    def __init__(self, U):
        first, tab = ctx_table(U)
        self.ctx0, self.ctx = first, torch.from_numpy(tab).to(dev)
        self.dates = torch.from_numpy(U.dates.astype(np.int64)).to(dev)
        self.R = torch.from_numpy(U.rets).to(dev)
        self.up = torch.from_numpy(U.up).to(dev)
        self.rel = torch.from_numpy(rel_label(U)).to(dev)
        self.offs = torch.arange(-T + 1, 1, device=dev)

    def x(self, g):
        g = torch.as_tensor(g, device=dev)
        return self.R[g[:, None] + self.offs[None, :]]

    def c(self, g):
        g = torch.as_tensor(g, device=dev)
        i = (self.dates[g] - self.ctx0).clamp(0, len(self.ctx) - 1)
        return self.ctx[i]


# ------------------------------------------------------------------ transforms (each: raw window (B,256) log returns -> feature matrix)
def zscore(x):
    return (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True).clamp_min(1e-6)


def causal_gauss(x, sigma):
    """One-sided (causal) Gaussian smoothing: each bar is a weighted mean of itself and EARLIER bars only, so nothing leaks from the future."""
    k = int(4 * sigma) + 1
    w = torch.exp(-0.5 * (torch.arange(k, device=x.device).float() / sigma) ** 2)
    w = (w / w.sum()).flip(0)[None, None, :]
    return nn.functional.conv1d(nn.functional.pad(x[:, None, :], (k - 1, 0), mode="replicate"), w)[:, 0, :]


def haar_denoise(x, levels):
    """Haar wavelet denoising of each 256-bar window: soft-threshold the detail coefficients of the first `levels` scales with the universal threshold
    (noise sigma from the finest scale), then reconstruct. Uses only bars inside the window, i.e. only information up to the decision date."""
    a, ds = x, []
    for _ in range(levels):
        e, o = a[:, 0::2], a[:, 1::2]
        ds.append((e - o) / math.sqrt(2))
        a = (e + o) / math.sqrt(2)
    sigma = ds[0].abs().median(1, keepdim=True).values / 0.6745
    lam = sigma * math.sqrt(2 * math.log(x.shape[1]))
    for i in range(levels):
        d = ds[i]
        ds[i] = torch.sign(d) * (d.abs() - lam).clamp_min(0)
    for d in reversed(ds):
        e, o = (a + d) / math.sqrt(2), (a - d) / math.sqrt(2)
        a = torch.stack([e, o], 2).reshape(x.shape[0], -1)
    return a


def hand(x):
    B = x.shape[0]
    sd = x.std(1, keepdim=True).clamp_min(1e-6)
    cs = x.cumsum(1)
    f = [torch.log(sd[:, 0] * math.sqrt(252))]
    for h in (1, 5, 10, 21, 63, 126, 255):
        f.append(x[:, -h:].sum(1) / (sd[:, 0] * math.sqrt(h)))
    for h in (10, 21, 63):
        f.append(torch.log(x[:, -h:].std(1).clamp_min(1e-6) / sd[:, 0]))
    f.append((cs[:, -1] - cs.max(1).values) / sd[:, 0])                         # drawdown from the window high
    f.append((cs[:, -1] - cs.min(1).values) / sd[:, 0])                         # rise from the window low
    for n in (20, 50, 200):
        f.append((cs[:, -1] - cs[:, -n:].mean(1)) / (sd[:, 0] * math.sqrt(n)))   # distance from the n-bar average
    z = (x - x.mean(1, keepdim=True)) / sd
    f.append((z ** 3).mean(1)); f.append((z ** 4).mean(1))
    for h in (21, 63):
        f.append((x[:, -h:] > 0).float().mean(1))
    f.append(x[:, -21:].max(1).values / sd[:, 0]); f.append(x[:, -21:].min(1).values / sd[:, 0])
    return torch.stack(f, 1)


class Recipe:
    """A recipe = a fixed transform chain; statistics (standardisation, PCA basis, autoencoder) are fitted on TRAINING windows only."""
    def __init__(self, name, kind, **kw):
        self.name, self.kind, self.kw = name, kind, kw
        self.mu = self.sd = self.basis = self.ae = None

    def pre(self, x):
        k = self.kind
        if k in ("raw", "pca", "ae"):
            s = self.kw.get("smooth")
            z = zscore(x)
            z = zscore(causal_gauss(z, s)) if s else z
            if self.kw.get("wave"):
                z = zscore(haar_denoise(z, self.kw["wave"]))
            return z
        if k == "hand":
            return hand(x)
        if k in ("hand+pca", "hand+ae"):
            return hand(x)
        raise ValueError(k)

    def feats(self, x, fit=False):
        k = self.kind
        base = self.pre(x)
        if k in ("raw", "hand"):
            out = base
        elif k == "pca":
            out = (base - self.mean) @ self.basis
        elif k == "ae":
            with torch.no_grad():
                out = self.ae.enc(base)
        else:
            s = self.kw.get("smooth")
            z = zscore(x)
            z = zscore(causal_gauss(z, s)) if s else z
            if k == "hand+pca":
                part = (z - self.mean) @ self.basis
            else:
                with torch.no_grad():
                    part = self.ae.enc(z)
            out = torch.cat([base, part], 1)
        return out

    def fit(self, G, train_idx, rng):
        if self.kind == "seq":
            return
        sub = rng.choice(train_idx, 200_000, replace=False)
        x = torch.cat([G.x(sub[i:i + 50_000]) for i in range(0, len(sub), 50_000)])
        if self.kind in ("pca", "hand+pca"):
            s = self.kw.get("smooth")
            z = zscore(x)
            z = zscore(causal_gauss(z, s)) if s else z
            self.mean = z.mean(0, keepdim=True)
            cov = ((z - self.mean).T @ (z - self.mean)) / len(z)
            ev, evec = torch.linalg.eigh(cov)
            self.basis = evec[:, -self.kw["k"]:].flip(1).contiguous()
        if self.kind in ("ae", "hand+ae"):
            s = self.kw.get("smooth")
            z = zscore(x)
            z = zscore(causal_gauss(z, s)) if s else z
            self.ae = AE(T, self.kw["k"]).to(dev)
            opt = torch.optim.AdamW(self.ae.parameters(), 1e-3, weight_decay=1e-4)
            for step in range(1500):                         # denoising autoencoder: reconstruct the clean window from a noisy one (unsupervised, no labels)
                b = z[torch.randint(0, len(z), (2048,), device=dev)]
                loss = ((self.ae(b + 0.3 * torch.randn_like(b)) - b) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            self.ae.eval()
        f = torch.cat([self.feats(x[i:i + 50_000]) for i in range(0, len(x), 50_000)])
        if self.kw.get("ctx"):
            f = torch.cat([f, G.c(sub)], 1)
        self.mu, self.sd = f.mean(0, keepdim=True), f.std(0, keepdim=True).clamp_min(1e-6)
        self.dim = f.shape[1]

    def x_in(self, G, g):
        if self.kind == "seq":
            x = G.x(g)
            sg = self.kw.get("smooth")
            xs = causal_gauss(x, sg) if sg else x
            if self.kw.get("wave"):
                xs = haar_denoise(xs, self.kw["wave"])
            xx, _ = nn_models.prep(xs)                 # the smoothed path, normalised
            _, sc = nn_models.prep(x)                  # the scale vector (vol, vol ratio, trend) from the UNsmoothed returns
            return (xx, sc)
        f = self.feats(G.x(g))
        if self.kw.get("ctx"):
            f = torch.cat([f, G.c(g)], 1)
        return ((f - self.mu) / self.sd).clamp(-8, 8)


class AE(nn.Module):
    def __init__(self, d, k):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, 128), nn.SiLU(), nn.Linear(128, k))
        self.dec = nn.Sequential(nn.Linear(k, 128), nn.SiLU(), nn.Linear(128, d))

    def forward(self, x):
        return self.dec(self.enc(x))


def build_model(rc):
    if rc.kind == "seq":
        return nn_models.build(rc.kw["net"]).to(dev)
    return mlp(rc.dim)


def run(model, inp):
    return (model(*inp) if isinstance(inp, tuple) else model(inp)[:, 0]).float()


def mlp(d):
    return nn.Sequential(nn.Linear(d, 128), nn.SiLU(), nn.Dropout(0.2), nn.Linear(128, 64), nn.SiLU(), nn.Dropout(0.2), nn.Linear(64, 1)).to(dev)


@torch.no_grad()
def predict(model, rc, G, idx, bs=32768):
    model.eval()
    if rc.kind == "seq":
        bs = 4096
    out = []
    for i in range(0, len(idx), bs):
        with torch.autocast("cuda", dtype=torch.float16, enabled=(rc.kind == "seq" and dev.type == "cuda")):
            out.append(run(model, rc.x_in(G, idx[i:i + bs])).sigmoid().cpu().numpy())
    return np.concatenate(out)


def train_recipe(rc, G, tr, va, seed=0, max_epochs=12, steps=250, bs=4096, patience=3):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    rc.fit(G, tr, rng)
    model = build_model(rc)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=0.05)
    lossf = nn.BCEWithLogitsLoss()
    seq = rc.kind == "seq"
    if seq:
        bs = 2048
    scaler = torch.amp.GradScaler("cuda", enabled=seq and dev.type == "cuda")
    vs = rng.choice(va, min(len(va), 200_000), replace=False)
    LAB = G.rel if rc.kw.get("rel") else G.up
    yv = LAB[torch.as_tensor(vs, device=dev)].cpu().numpy()
    best, state, bad = -1, None, 0
    for ep in range(max_epochs):
        model.train()
        for _ in range(steps):
            g = rng.choice(tr, bs)
            y = LAB[torch.as_tensor(g, device=dev)]
            with torch.autocast("cuda", dtype=torch.float16, enabled=seq and dev.type == "cuda"):
                loss = lossf(run(model, rc.x_in(G, g)), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        auc = roc_auc_score(yv, predict(model, rc, G, vs))
        if auc > best + 1e-4:
            best, state, bad = auc, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    return model, best


# ------------------------------------------------------------------ evaluation
def paired_boot(diff, dates, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    ub, inv = np.unique(dates // 21, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    st = np.searchsorted(inv[order], np.arange(len(ub)))
    en = np.append(st[1:], len(order))
    m = [diff[np.concatenate([order[st[k]:en[k]] for k in rng.integers(0, len(ub), len(ub))])].mean() for _ in range(n)]
    return float(diff.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def evaluate(U, idx, p, quiet=True):
    y, D, sid, F = U.up[idx], U.dates[idx], U.sid[idx], U.F[idx]
    out = {}
    a, lo, hi = block_auc(y, p, D, n=100)
    out["auc"], out["auc_ci"] = a, [lo, hi]
    app = {k: int(np.where(U.names == APP[k])[0][0]) for k in EVAL}
    per, diffs, dates = {}, [], []
    for k, s in app.items():
        m = np.where(sid == s)[0]
        if len(m) < 120 or y[m].min() == y[m].max():
            continue
        pp, yy, ff, dd = p[m], y[m], F[m], D[m]
        per[k] = roc_auc_score(yy, pp)
        thr = np.array([np.quantile(pp[:i], 0.30) if i >= 40 else np.nan for i in range(len(pp))])
        ok = ~np.isnan(thr)
        for off in range(H):
            sel = np.arange(off, len(m), H)
            sel = sel[ok[sel]]
            if len(sel) == 0:
                continue
            r = np.expm1(ff[sel])
            long_ = pp[sel] >= thr[sel]
            diffs.append(np.where(long_, r - COST, 0.0) - 0.7 * (r - COST))     # vs holding 70% of the time at random: the exposure-matched baseline
            dates.append(dd[sel])
    out["per_asset_auc"], out["asset_auc_mean"] = per, float(np.mean(list(per.values()))) if per else float("nan")
    out["assets_above_half"] = int(sum(v > 0.5 for v in per.values()))
    d = np.concatenate(diffs)
    out["strat_diff"] = list(paired_boot(d, np.concatenate(dates)))
    return out


RECIPES = {
    1: [Recipe("raw z-scored window", "raw"),
        Recipe("Gaussian smooth s=2", "raw", smooth=2), Recipe("Gaussian smooth s=5", "raw", smooth=5), Recipe("Gaussian smooth s=10", "raw", smooth=10),
        Recipe("PCA 8 (raw)", "pca", k=8), Recipe("PCA 16 (raw)", "pca", k=16), Recipe("PCA 32 (raw)", "pca", k=32), Recipe("PCA 64 (raw)", "pca", k=64),
        Recipe("PCA 16 (smooth 5)", "pca", k=16, smooth=5),
        Recipe("hand-made multi-scale features", "hand"), Recipe("hand features + PCA 16", "hand+pca", k=16),
        Recipe("pretrained denoising AE 16 (frozen)", "ae", k=16), Recipe("pretrained AE 16 on smooth 5", "ae", k=16, smooth=5),
        Recipe("hand features + pretrained AE 16", "hand+ae", k=16)],
    2: [Recipe("raw z-scored window", "raw"),
        Recipe("smooth s=3", "raw", smooth=3), Recipe("smooth s=5", "raw", smooth=5), Recipe("smooth s=10", "raw", smooth=10), Recipe("smooth s=20", "raw", smooth=20),
        Recipe("smooth s=5, rel target", "raw", smooth=5, rel=True), Recipe("smooth s=10, rel target", "raw", smooth=10, rel=True),
        Recipe("raw, rel target", "raw", rel=True),
        Recipe("hand features", "hand"), Recipe("hand features, rel target", "hand", rel=True),
        Recipe("PCA 16 (smooth 10)", "pca", k=16, smooth=10), Recipe("pretrained AE 16 on smooth 10", "ae", k=16, smooth=10),
        Recipe("hand + pretrained AE 16 (smooth 10), rel target", "hand+ae", k=16, smooth=10, rel=True)],
    3: [Recipe("GRU on smooth 5", "seq", net="gru", smooth=5, epochs=8), Recipe("transformer on smooth 5", "seq", net="transformer", smooth=5, epochs=8),
        Recipe("GRU on smooth 10", "seq", net="gru", smooth=10, epochs=8),
        Recipe("smooth s=20 + market context", "raw", smooth=20, ctx=True), Recipe("smooth s=5 + market context, rel target", "raw", smooth=5, ctx=True, rel=True),
        Recipe("pretrained AE 16 on smooth 10 + market context", "ae", k=16, smooth=10, ctx=True), Recipe("hand features + market context", "hand", ctx=True),
        Recipe("smooth s=3", "raw", smooth=3), Recipe("PCA 16 (smooth 10)", "pca", k=16, smooth=10), Recipe("pretrained AE 16 on smooth 10", "ae", k=16, smooth=10),
        Recipe("s20 seed 0", "raw", smooth=20, seed=0), Recipe("s20 seed 1", "raw", smooth=20, seed=1), Recipe("s20 seed 2", "raw", smooth=20, seed=2),
        Recipe("s20 seed 3", "raw", smooth=20, seed=3)],
    # round 4: REPLICATION of the one round-3 result with a strategy interval above 0 (transformer on smooth 5: +0.97 [+0.41,+1.65]) - with 29 recipes tried,
    # one such interval is expected by chance, so the same recipe with new seeds, neighbouring smoothing widths and a GRU control must reproduce it.
    4: [Recipe(f"transformer s5 seed {k}", "seq", net="transformer", smooth=5, epochs=8, seed=k) for k in (1, 2, 3, 4)] +
       [Recipe("transformer s10 seed 0", "seq", net="transformer", smooth=10, epochs=8), Recipe("transformer s3 seed 0", "seq", net="transformer", smooth=3, epochs=8),
        Recipe("transformer s20 seed 0", "seq", net="transformer", smooth=20, epochs=8), Recipe("GRU s20 seed 0", "seq", net="gru", smooth=20, epochs=8),
        Recipe("transformer s5 seed 0", "seq", net="transformer", smooth=5, epochs=8, seed=0)],
    # round 5: wavelet denoising (Haar, soft threshold) as the "smoother", on its own and in front of the sequence nets; hand features of the denoised path
    5: [Recipe("wavelet denoise L3 -> MLP", "raw", wave=3), Recipe("wavelet denoise L5 -> MLP", "raw", wave=5), Recipe("wavelet denoise L7 -> MLP", "raw", wave=7),
        Recipe("smooth 5 + wavelet L4 -> MLP", "raw", smooth=5, wave=4), Recipe("wavelet L4 -> PCA 16", "pca", k=16, wave=4),
        Recipe("wavelet L4 -> pretrained AE 16", "ae", k=16, wave=4),
        Recipe("transformer on wavelet L4", "seq", net="transformer", wave=4, epochs=8), Recipe("GRU on wavelet L4", "seq", net="gru", wave=4, epochs=8),
        Recipe("transformer on smooth 5 + wavelet L3", "seq", net="transformer", smooth=5, wave=3, epochs=8),
        Recipe("wavelet L4 -> MLP seed 1", "raw", wave=4, seed=1), Recipe("wavelet L4 -> MLP seed 2", "raw", wave=4, seed=2), Recipe("wavelet L4 -> MLP seed 0", "raw", wave=4, seed=0)],
    # round 6: REPLICATION IN AN EARLIER, INDEPENDENT ERA (run with --train-end 2020-09-15 --val-start 2020-10-01 --val-end 2022-09-15 --tag _era2020): the sequence-network
    # recipes that showed a strategy edge in 2022-24 are re-trained from scratch and must show it again before the unseen year is touched.
    6: [Recipe("transformer s10 seed 0", "seq", net="transformer", smooth=10, epochs=8), Recipe("transformer s20 seed 0", "seq", net="transformer", smooth=20, epochs=8),
        Recipe("GRU s20 seed 0", "seq", net="gru", smooth=20, epochs=8), Recipe("transformer s5 seed 0", "seq", net="transformer", smooth=5, epochs=8),
        Recipe("transformer s3 seed 0", "seq", net="transformer", smooth=3, epochs=8)],
    # round 7: REPLICATION (earlier era, --train-end 2020-09-15 ... --tag _era2020) of the round-5 recipe that was the first to pass validation
    7: [Recipe("transformer on wavelet L4", "seq", net="transformer", wave=4, epochs=8), Recipe("transformer on wavelet L4 seed 1", "seq", net="transformer", wave=4, epochs=8, seed=1),
        Recipe("transformer on wavelet L4 seed 2", "seq", net="transformer", wave=4, epochs=8, seed=2), Recipe("GRU on wavelet L4", "seq", net="gru", wave=4, epochs=8),
        Recipe("transformer on smooth 5 + wavelet L3", "seq", net="transformer", smooth=5, wave=3, epochs=8)],
    # round 8: the user's five assets (BTC, GOOGL, ETH, GOLD, SP500) and a more liquid universe (--liquid 100): the best families again
    8: [Recipe("transformer on wavelet L4", "seq", net="transformer", wave=4, epochs=8), Recipe("transformer on wavelet L4 seed 1", "seq", net="transformer", wave=4, epochs=8, seed=1),
        Recipe("transformer on wavelet L4 seed 2", "seq", net="transformer", wave=4, epochs=8, seed=2),
        Recipe("transformer s10", "seq", net="transformer", smooth=10, epochs=8), Recipe("GRU s20", "seq", net="gru", smooth=20, epochs=8),
        Recipe("smooth s=20 MLP", "raw", smooth=20), Recipe("pretrained AE 16 on smooth 10", "ae", k=16, smooth=10)],
    # round 9: the five sequence networks of round 8 again (a fresh replication), keeping their probabilities (--save) for strategy tests that use the ranking differently
    9: [Recipe("transformer on wavelet L4", "seq", net="transformer", wave=4, epochs=8), Recipe("transformer on wavelet L4 seed 1", "seq", net="transformer", wave=4, epochs=8, seed=1),
        Recipe("transformer on wavelet L4 seed 2", "seq", net="transformer", wave=4, epochs=8, seed=2),
        Recipe("transformer s10", "seq", net="transformer", smooth=10, epochs=8), Recipe("GRU s20", "seq", net="gru", smooth=20, epochs=8)],
}


ENSEMBLES = {   # round -> {name: [recipe names whose probabilities are averaged]}; defined before the round runs
    9: {"ensemble: all sequence nets": ["transformer on wavelet L4", "transformer on wavelet L4 seed 1", "transformer on wavelet L4 seed 2", "transformer s10", "GRU s20"]},
    8: {"ensemble: wavelet transformers x3": ["transformer on wavelet L4", "transformer on wavelet L4 seed 1", "transformer on wavelet L4 seed 2"],
        "ensemble: all sequence nets": ["transformer on wavelet L4", "transformer on wavelet L4 seed 1", "transformer on wavelet L4 seed 2", "transformer s10", "GRU s20"]},
    7: {"ensemble: wavelet transformers x3": ["transformer on wavelet L4", "transformer on wavelet L4 seed 1", "transformer on wavelet L4 seed 2"]},
    6: {"ensemble: transformers s3+s5+s10+s20 + GRU s20": ["transformer s3 seed 0", "transformer s5 seed 0", "transformer s10 seed 0", "transformer s20 seed 0", "GRU s20 seed 0"]},
    5: {"ensemble: wavelet L4 -> MLP x3 seeds": ["wavelet L4 -> MLP seed 0", "wavelet L4 -> MLP seed 1", "wavelet L4 -> MLP seed 2"]},
    4: {"ensemble: transformer s5 x5 seeds": ["transformer s5 seed 0", "transformer s5 seed 1", "transformer s5 seed 2", "transformer s5 seed 3", "transformer s5 seed 4"],
        "ensemble: transformers s3+s5+s10+s20 + GRU s20": ["transformer s3 seed 0", "transformer s5 seed 0", "transformer s10 seed 0", "transformer s20 seed 0", "GRU s20 seed 0"]},
    3: {"ensemble: smooth 20 x4 seeds": ["s20 seed 0", "s20 seed 1", "s20 seed 2", "s20 seed 3"],
        "ensemble: smooth 3 + smooth 20 + PCA16 + AE16": ["smooth s=3", "s20 seed 0", "PCA 16 (smooth 10)", "pretrained AE 16 on smooth 10"]},
}


def previous_null_bar(round_no, liquid):
    best = 0.0
    for f in WORK.glob(f"input_lab_round*_liquid{liquid}.json"):
        r = int(f.name.split("round")[1].split("_")[0])
        if r < round_no:
            best = max(best, json.loads(f.read_text()).get("null_bar", 0.0))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--liquid", type=int, default=0, help="train/validate only on the N most-traded stocks/ETFs/crypto + commodities + the nine assets")
    ap.add_argument("--train-end", default="2022-09-15", help="windows must RESOLVE before this date to be trained on (liquidity is also ranked as of it)")
    ap.add_argument("--val-start", default="2022-10-01")
    ap.add_argument("--val-end", default="2024-09-30")
    ap.add_argument("--assets", default="", help="comma list of the assets to score (default: all nine), e.g. BTC,GOOGL,ETH,GOLD,SP500")
    ap.add_argument("--save", action="store_true", help="save validation windows and every recipe's probabilities (real universe) for offline strategy tests")
    ap.add_argument("--tag", default="", help="suffix for the result file (a different era is a different experiment)")
    a = ap.parse_args()
    global EVAL
    if a.assets:
        EVAL = [x.strip().upper() for x in a.assets.split(",")]
        assert all(x in APP for x in EVAL), EVAL
    U = Universe()
    G = Gather(U)
    v, D, de = U.valid, U.dates, U.dend
    keep = np.ones(len(U.names), bool)
    if a.liquid:
        keep, cand, top = liquid_series(U, a.liquid, asof=a.train_end)
        log(f"liquid universe: {int(keep.sum())} series (top {a.liquid} by dollar volume of {len(cand)} measurable; the {a.liquid}th trades ${cand[top[-1]] / 1e6:,.0f}M a day)")
    sk = keep[U.sid]
    tr = np.nonzero(v & sk & (de < d2i(a.train_end)))[0]
    va = np.nonzero(v & sk & (D >= d2i(a.val_start)) & (de < d2i(a.val_end)))[0]
    Un = null_universe(U)
    Gn = Gather(Un)
    log(f"train {len(tr):,} validation {len(va):,} windows; round {a.round}: {len(RECIPES[a.round])} recipes (each also on a shuffled null universe)")
    app_ids = {int(np.where(U.names == APP[k])[0][0]) for k in EVAL}
    need = int(np.ceil(2 / 3 * len(EVAL)))                      # assets whose own AUC must exceed 0.5: 6 of 9, 4 of 5
    res, P = [], {}

    def show(name, r, n, t0):
        print(f"{name:46s} REAL in-sample {r['in_sample_auc_9']:.3f} | validation AUC {r['auc']:.3f} ({r['auc_ci'][0]:.3f}-{r['auc_ci'][1]:.3f}), "
              f"assets>0.5 {r['assets_above_half']}/{len(EVAL)}, strategy-vs-matched {r['strat_diff'][0]*100:+.2f}% [{r['strat_diff'][1]*100:+.2f},{r['strat_diff'][2]*100:+.2f}]   "
              f"|| NULL in-sample {n['in_sample_auc_9']:.3f} validation AUC {n['auc']:.3f}   ({time.time() - t0:.0f}s)", flush=True)

    for rc in RECIPES[a.round]:
        t0 = time.time()
        row = {"recipe": rc.name}
        for tag, UU, GG in (("real", U, G), ("null", Un, Gn)):
            rcc = copy.deepcopy(rc)
            model, vauc = train_recipe(rcc, GG, tr, va, seed=rc.kw.get("seed", 0), max_epochs=rc.kw.get("epochs", 12))
            pv = predict(model, rcc, GG, va)
            P[(rc.name, tag)] = pv
            ev = evaluate(UU, va, pv)
            ti = tr[np.isin(UU.sid[tr], list(app_ids))][::5]          # in-sample: the recipe scored on its own training windows (nine assets)
            ins = roc_auc_score(UU.up[ti], predict(model, rcc, GG, ti))
            row[tag] = {"val_auc_early_stop": vauc, "in_sample_auc_9": float(ins), **ev}
        res.append(row)
        show(rc.name, row["real"], row["null"], t0)
    for name, members in ENSEMBLES.get(a.round, {}).items():
        t0 = time.time()
        row = {"recipe": name, "members": members}
        for tag, UU in (("real", U), ("null", Un)):
            pv = np.mean([P[(m, tag)] for m in members], axis=0)
            row[tag] = {"in_sample_auc_9": float("nan"), **evaluate(UU, va, pv)}
        res.append(row)
        show(name, row["real"], row["null"], t0)
    if a.save:
        ens = {n: np.mean([P[(m, "real")] for m in mem], axis=0) for n, mem in ENSEMBLES.get(a.round, {}).items()}
        np.savez_compressed(WORK / f"preds_round{a.round}_liquid{a.liquid}{a.tag}.npz", idx=va,
                            **{f"r::{k[0]}": v for k, v in P.items() if k[1] == "real"}, **{f"e::{n}": v for n, v in ens.items()})
    bar = max(max(r["null"]["auc"] for r in res), 0.0 if a.tag else previous_null_bar(a.round, a.liquid))
    ntried = len(res) + sum(0 if a.tag else len(json.loads(f.read_text())["results"]) for f in WORK.glob(f"input_lab_round*_liquid{a.liquid}.json")
                           if int(f.name.split("round")[1].split("_")[0]) < a.round)
    print(f"\nbest NULL validation AUC across ALL {ntried} recipes tried on this universe so far (the bar for 'better than luck at this many tries'): {bar:.3f}")
    passed = []
    for r in res:
        x = r["real"]
        c1 = x["auc"] >= 0.53 and x["auc_ci"][0] > 0.5 and x["auc"] > bar
        c2 = x["strat_diff"][1] > 0
        c3 = x["assets_above_half"] >= need
        r["passes"] = bool(c1 and c2 and c3)
        r["conditions"] = [bool(c1), bool(c2), bool(c3)]
        print(f"  {r['recipe']:46s} AUC-test {c1}  strategy-test {c2}  assets-above-0.5 {c3}  -> {'PASS' if r['passes'] else 'fail'}")
        if r["passes"]:
            passed.append(r["recipe"])
    print(f"\nRECIPES PASSING VALIDATION: {passed if passed else 'none'}")
    (WORK / f"input_lab_round{a.round}{'_liquid' + str(a.liquid) if a.liquid else ''}{a.tag}.json").write_text(
        json.dumps({"results": res, "null_bar": bar, "recipes_tried_total": ntried, "passed": passed}, indent=1, default=float))


if __name__ == "__main__":
    main()
