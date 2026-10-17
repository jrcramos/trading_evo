# Research script (2026-10-16, rev. 2026-10-17): Workstream 3 - frequency-domain / mixing / mixture-of-linear-experts backbones with a
# DistDF-style joint-distribution Wasserstein loss, against the repo's own network architectures.
#
# Data: 9 assets pooled. Input = last 63 daily log returns / trailing vol (the 256-bar raw window is kept for the reference nets);
# target = the next 21 daily returns / the same vol (a PATH). Train: windows ending before 2013; validation: 2013-2015 (best epoch by the
# model's own validation loss, patience 8); test: 2016+, every bar scored (rows overlap; the pooled 21-day block bootstrap handles it).
#
# Backbones (all wrapped in RevIN): Linear (RLinear), MoLE (4 linear experts + softmax router), FITS (rfft -> complex linear -> irfft),
# TimeMixer-lite (avg-pool scales 1/2/3 with one head per scale and learned mixing, mirrors core/multiscale.py), CycleNet-lite (learned
# 5-bar cycle subtracted/added), SparseTSF-lite (period-5 sparse linear), RPMixer-lite (frozen random projection + 2 residual MLP mixers).
# Losses: MSE; DistDF = (1-lam)*MSE + lam*W where W is the EXACT (entropic-Sinkhorn, unrolled-free envelope gradient) optimal-transport
# cost between the mini-batch clouds {(x_i, y_hat_i)} and {(x_j, y_j)} with joint squared cost - the joint-distribution Wasserstein
# discrepancy of arXiv:2510.24574 evaluated on the mini-batch (their finite-sample/upper-bound machinery is not reproduced);
# Sliced = sliced-W2 on the same clouds (the cheaper proxy used in the first draft), kept as a control.
# Reference nets: the repo's own GRUNet and PatchTransformer (core/nn_models.py, 256-bar window, BCE on 21-bar up/down) TRAINED ON THIS
# SAME PRE-2013 SPLIT of the 9 assets (their universe is far larger, so this is a like-for-like architecture comparison, not the shipped
# model). The shipped checkpoints in models/global_nn were trained through the meta.json date, i.e. they HAVE SEEN the 2016+ test bars:
# their accuracy is printed for context and flagged IN-SAMPLE; it is not a valid comparison and never enters a verdict.
# Verdicts: each model's seed-ensemble vs always-long, every DistDF model vs its MSE twin, every model vs the reference GRU.
# Usage: python scripts/research/test_distdf_mole.py [--epochs 60] [--seeds 5] [--lam 0.5]
import argparse
import json
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from _novel_common import ASSETS, H, ROOT, load_asset, stamp, verdict

warnings.filterwarnings("ignore")
LOOK = 63
LOOK_RAW = 256
CYC = 5
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------- data
def build_samples():
    out = {k: [] for k in ("tr", "va", "te")}
    for ai, aid in enumerate(ASSETS):
        a = load_asset(aid)
        n = len(a.p)
        dates = a.dates.values
        ts = np.arange(LOOK_RAW + 63, n - H)
        ts = ts[np.isfinite(a.vol[ts]) & (a.vol[ts] > 0)]
        raw = np.stack([a.lr[t - LOOK_RAW + 1:t + 1] for t in ts]).astype(np.float32)
        xs = np.clip(raw[:, -LOOK:] / a.vol[ts][:, None], -8, 8)
        ys = np.clip(np.stack([a.lr[t + 1:t + H + 1] for t in ts]) / a.vol[ts][:, None], -8, 8)
        up = (a.fwd[ts] >= 0).astype(np.float32)
        d0, d_end = dates[ts], dates[ts + H]
        masks = {"tr": (d_end < np.datetime64("2013-01-01"), 2),
                 "va": ((d0 >= np.datetime64("2013-02-01")) & (d_end < np.datetime64("2016-01-01")), 3),
                 "te": (d0 >= np.datetime64("2016-01-01"), 1)}
        for k, (m, s) in masks.items():
            out[k].append({"x": xs[m][::s].astype(np.float32), "y": ys[m][::s].astype(np.float32), "raw": raw[m][::s], "up": up[m][::s],
                           "a": np.full(m.sum(), ai)[::s], "d": d0[m][::s], "t": ts[m][::s]})
    return {k: {f: np.concatenate([p[f] for p in v]) for f in v[0]} for k, v in out.items()}


# ----------------------------------------------------------------------------- backbones (all: forward(x, t))
class RevIN(nn.Module):
    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sd = x.std(-1, keepdim=True) + 1e-3
        return (x - mu) / sd, mu, sd


class Wrap(nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core, self.rev = core, RevIN()

    def forward(self, x, t):
        xn, mu, sd = self.rev(x)
        return self.core(xn, t) * sd + mu


class Linear(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Linear(LOOK, H)

    def forward(self, x, t):
        return self.f(x)


class MoLE(nn.Module):
    def __init__(self, E=4):
        super().__init__()
        self.E = E
        self.experts, self.router = nn.Linear(LOOK, H * E), nn.Linear(LOOK, E)

    def forward(self, x, t):
        g = torch.softmax(self.router(x), -1)
        return (self.experts(x).view(-1, self.E, H) * g[..., None]).sum(1)


class FITS(nn.Module):
    def __init__(self, cut=24):
        super().__init__()
        self.cut = cut
        self.wr = nn.Parameter(torch.randn(cut, H // 2 + 1) * 0.02)
        self.wi = nn.Parameter(torch.randn(cut, H // 2 + 1) * 0.02)

    def forward(self, x, t):
        return torch.fft.irfft(torch.fft.rfft(x, dim=-1)[:, :self.cut] @ torch.complex(self.wr, self.wi), n=H, dim=-1)


class TimeMixer(nn.Module):
    def __init__(self, scales=(1, 2, 3)):
        super().__init__()
        self.scales = scales
        self.heads = nn.ModuleList([nn.Linear(LOOK // s, H) for s in scales])
        self.mix = nn.Parameter(torch.zeros(len(scales)))

    def forward(self, x, t):
        w = torch.softmax(self.mix, 0)
        return sum(w[i] * self.heads[i](nn.functional.avg_pool1d(x[:, None, :], s, s)[:, 0, :]) for i, s in enumerate(self.scales))


class CycleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.Parameter(torch.zeros(CYC))
        self.f = nn.Linear(LOOK, H)
        self.register_buffer("pin", torch.arange(LOOK) - LOOK + 1)
        self.register_buffer("pout", torch.arange(H) + 1)

    def forward(self, x, t):
        cin = self.q[(t[:, None] + self.pin[None, :]) % CYC]
        cout = self.q[(t[:, None] + self.pout[None, :]) % CYC]
        return self.f(x - cin) + cout


class SparseTSF(nn.Module):
    def __init__(self, period=5):
        super().__init__()
        self.p = period
        self.m_in = LOOK // period                       # 12
        self.m_out = -(-H // period)                     # 5
        self.f = nn.Linear(self.m_in, self.m_out)

    def forward(self, x, t):
        B = x.shape[0]
        xs = x[:, -self.m_in * self.p:].reshape(B, self.m_in, self.p).transpose(1, 2)        # (B, p, m_in)
        y = self.f(xs).transpose(1, 2).reshape(B, -1)                                          # (B, m_out*p)
        return y[:, :H]


class RPMixer(nn.Module):
    def __init__(self, d=128, blocks=2):
        super().__init__()
        self.register_buffer("P", torch.randn(LOOK, d) / LOOK ** 0.5)
        self.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)) for _ in range(blocks)])
        self.head = nn.Linear(d, H)

    def forward(self, x, t):
        h = x @ self.P
        for b in self.blocks:
            h = h + b(h)
        return self.head(h)


MODELS = {          # name -> (class, loss kind, lam multiplier)
    "Linear+MSE": (Linear, "mse", 0.0),
    "MoLE+MSE": (MoLE, "mse", 0.0),
    "MoLE+DistDF(l=.5)": (MoLE, "ot", 1.0),
    "MoLE+DistDF(l=1)": (MoLE, "ot", 2.0),
    "MoLE+Sliced": (MoLE, "sliced", 1.0),
    "FITS+MSE": (FITS, "mse", 0.0),
    "FITS+DistDF(l=.5)": (FITS, "ot", 1.0),
    "TimeMixer+MSE": (TimeMixer, "mse", 0.0),
    "TimeMixer+DistDF(l=.5)": (TimeMixer, "ot", 1.0),
    "CycleNet+MSE": (CycleNet, "mse", 0.0),
    "CycleNet+DistDF(l=.5)": (CycleNet, "ot", 1.0),
    "SparseTSF+MSE": (SparseTSF, "mse", 0.0),
    "SparseTSF+DistDF(l=.5)": (SparseTSF, "ot", 1.0),
    "RPMixer+MSE": (RPMixer, "mse", 0.0),
    "RPMixer+DistDF(l=.5)": (RPMixer, "ot", 1.0),
}
TWIN = {n: n.split("+")[0] + "+MSE" for n in MODELS if "DistDF" in n or "Sliced" in n}


# ----------------------------------------------------------------------------- losses
def joint_ot(x, yh, y, iters=50):
    """Entropic OT cost between {(x_i, yh_i)} and {(x_j, y_j)} with joint squared cost; envelope-theorem gradient (plan detached)."""
    C = torch.cdist(x, x) ** 2 / x.shape[1] + torch.cdist(yh, y) ** 2 / y.shape[1]
    n = C.shape[0]
    with torch.no_grad():
        eps = 0.05 * C.mean()
        logK = -C / eps
        la = -torch.log(torch.tensor(float(n), device=C.device))
        u = torch.zeros(n, device=C.device)
        v = torch.zeros(n, device=C.device)
        for _ in range(iters):
            u = la - torch.logsumexp(logK + v[None, :], dim=1)
            v = la - torch.logsumexp(logK + u[:, None], dim=0)
        P = torch.exp(logK + u[:, None] + v[None, :])
    return (P * C).sum()


def sliced_w2(za, zb, n_proj=64):
    P = torch.randn(za.shape[1], n_proj, device=za.device)
    P = P / P.norm(dim=0, keepdim=True)
    return ((torch.sort(za @ P, 0)[0] - torch.sort(zb @ P, 0)[0]) ** 2).mean()


def loss_fn(model, x, t, y, kind, lam):
    yh = model(x, t)
    mse = ((yh - y) ** 2).mean()
    if kind == "mse":
        return mse
    w = joint_ot(x, yh, y) if kind == "ot" else sliced_w2(torch.cat([x, yh], 1), torch.cat([x, y], 1))
    return (1 - lam) * mse + lam * w


def fit(name, seed, D, epochs, lam_base):
    torch.manual_seed(seed)
    np.random.seed(seed)
    cls, kind, mult = MODELS[name]
    lam = min(lam_base * mult, 1.0)
    model = Wrap(cls()).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    T = lambda s: [torch.tensor(D[s][k], device=dev) for k in ("x", "t", "y")]  # noqa: E731
    Xt, Tt, Yt = T("tr")
    Xv, Tv, Yv = T("va")
    best, state, bad = float("inf"), None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), device=dev)
        for i in range(0, len(perm) - 255, 256):
            idx = perm[i:i + 256]
            opt.zero_grad()
            loss_fn(model, Xt[idx], Tt[idx], Yt[idx], kind, lam).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            torch.manual_seed(1234)
            idx = torch.arange(0, len(Xv), device=dev)[:1024]
            v = float(loss_fn(model, Xv[idx], Tv[idx], Yv[idx], kind, lam))
        if v < best - 1e-5:
            best, bad, state = v, 0, {k: t.clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 8:
                break
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        f = lambda s: model(torch.tensor(D[s]["x"], device=dev), torch.tensor(D[s]["t"], device=dev)).cpu().numpy()  # noqa: E731
        return f("va"), f("te")


def pick_threshold(score_va, up_va):
    """Decision threshold on the predicted 21-bar cumulative return, chosen on VALIDATION only (includes -inf = always long)."""
    cands = np.r_[-np.inf, np.quantile(score_va, np.linspace(0.02, 0.98, 49))]
    accs = [((score_va >= c) == (up_va >= 0.5)).mean() for c in cands]
    return float(cands[int(np.argmax(accs))])


def auc_boot(dates, score, label, n=400, seed=0):
    """AUC of score vs up/down label with 95% CI from the pooled 21-day block bootstrap."""
    from sklearn.metrics import roc_auc_score
    from _novel_common import _blocks
    inv = _blocks(dates)
    nb = inv.max() + 1
    groups = [np.where(inv == b)[0] for b in range(nb)]
    rng = np.random.default_rng(seed)
    a0 = roc_auc_score(label, score)
    ds = []
    for _ in range(n):
        ii = np.concatenate([groups[b] for b in rng.integers(0, nb, nb)])
        if label[ii].min() != label[ii].max():
            ds.append(roc_auc_score(label[ii], score[ii]))
    return a0, float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))


# ----------------------------------------------------------------------------- reference nets (core/nn_models architectures)
def fit_reference(kind, seed, D, epochs):
    from core import nn_models
    torch.manual_seed(seed)
    net = nn_models.build(kind).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=1e-2)
    P = lambda s: (torch.tensor(D[s]["raw"], device=dev), torch.tensor(D[s]["up"], device=dev))  # noqa: E731
    Xt, Yt = P("tr")
    Xv, Yv = P("va")
    bce = nn.BCEWithLogitsLoss()
    best, state, bad = float("inf"), None, 0

    def fwd(xb):
        xx, s = nn_models.prep(xb)
        return net(xx, s)

    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt), device=dev)
        for i in range(0, len(perm) - 255, 256):
            idx = perm[i:i + 256]
            opt.zero_grad()
            bce(fwd(Xt[idx]), Yt[idx]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(bce(fwd(Xv), Yv))
        if v < best - 1e-5:
            best, bad, state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 6:
                break
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(torch.cat([fwd(torch.tensor(D["te"]["raw"][i:i + 4096], device=dev)) for i in range(0, len(D["te"]["raw"]), 4096)])).cpu().numpy()


def shipped_checkpoint_probs(D):
    from core import nn_models
    meta_path = ROOT / "models" / "global_nn" / "meta.json"
    if not meta_path.exists():
        return None, None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    ps = []
    for m in meta.get("models", []):
        net = nn_models.build(m["kind"])
        net.load_state_dict(torch.load(ROOT / "models" / "global_nn" / m["file"], map_location="cpu", weights_only=True))
        net.eval().to(dev)
        with torch.no_grad():
            ps.append(torch.sigmoid(torch.cat([net(*nn_models.prep(torch.tensor(D["te"]["raw"][i:i + 4096], device=dev))) for i in range(0, len(D["te"]["raw"]), 4096)])).cpu().numpy())
    return (np.mean(ps, 0), meta.get("trained_through")) if ps else (None, None)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--only", default="", help="comma-separated model names to run (default all)")
    args = ap.parse_args()
    t0 = time.time()
    print("=" * 110)
    print(f"WORKSTREAM 3 (full): RevIN backbones x DistDF joint-OT loss | device {dev} | seeds {args.seeds} | epochs<= {args.epochs}")
    print("=" * 110)
    D = build_samples()
    te = D["te"]
    print(f"samples: train {len(D['tr']['x']):,} | val {len(D['va']['x']):,} | test {len(te['x']):,}", flush=True)
    dates = pd.DatetimeIndex(te["d"])
    long_ok = (te["up"] >= 0.5).astype(float)
    names = [n for n in MODELS if not args.only or n in args.only.split(",")]
    ok, rows, preds = {}, [], {}
    Y = te["y"]
    auc = {}
    for name in names:
        res = [fit(name, s, D, args.epochs, args.lam) for s in range(args.seeds)]
        ps = [r[1] for r in res]
        ens = np.mean(ps, 0)
        ens_va = np.mean([r[0] for r in res], 0)
        thr = pick_threshold(ens_va.sum(1), D["va"]["up"])
        preds[name] = ens
        ok[name] = ((ens.sum(1) >= thr) == (te["up"] >= 0.5)).astype(float)       # validation-chosen threshold (not sign-of-sum at 0)
        ok[name + "@0"] = ((ens.sum(1) >= 0) == (te["up"] >= 0.5)).astype(float)
        auc[name] = auc_boot(dates, ens.sum(1), (te["up"] >= 0.5).astype(int))
        seed_acc = [(((p.sum(1) >= thr) == (te["up"] >= 0.5)).mean() * 100) for p in ps]
        rows.append({"model": name, "acc_ens": ok[name].mean() * 100, "acc_seed_mean": np.mean(seed_acc), "acc_seed_sd": np.std(seed_acc),
                     "long": long_ok.mean() * 100, "mse_skill": 1 - float(((ens - Y) ** 2).mean() / (Y ** 2).mean()),
                     "daily_std_ratio": float(ens.std() / Y.std()), "share_long_calls": float((ens.sum(1) >= 0).mean())})
        r = rows[-1]
        print(f"{name:24s} ens acc {r['acc_ens']:5.2f}% (seeds {r['acc_seed_mean']:5.2f} +- {r['acc_seed_sd']:.2f}) long {r['long']:5.2f}% | "
              f"mse skill {r['mse_skill']:+.4f} | std ratio {r['daily_std_ratio']:.3f} | long calls {r['share_long_calls']:.2f}", flush=True)
    for kind in ("gru", "transformer"):
        ps = [fit_reference(kind, s, D, min(args.epochs, 30)) for s in range(max(2, args.seeds // 2))]
        nm = f"ref_{kind}(nn_models,same split)"
        pm = np.mean(ps, 0)
        ok[nm] = ((pm >= 0.5) == (te["up"] >= 0.5)).astype(float)
        auc[nm] = auc_boot(dates, pm, (te["up"] >= 0.5).astype(int))
        print(f"{nm:34s} ens acc {ok[nm].mean() * 100:5.2f}% | AUC {auc[nm][0]:.4f}", flush=True)
    sp, through = shipped_checkpoint_probs(D)
    if sp is not None:
        print(f"[context only] shipped nn_engine checkpoints (trained through {through}, IN-SAMPLE for 2016+): acc "
              f"{(((sp >= 0.5) == (te['up'] >= 0.5)).mean() * 100):.2f}%  <- not a valid comparison")
    print("-" * 110)
    print("threshold-free AUC of the predicted 21-bar direction (0.5 = no skill; block-bootstrap 95% CI):")
    for nm, (a0, lo, hi) in auc.items():
        print(f"  {nm:36s} AUC {a0:.4f} [{lo:.4f},{hi:.4f}] skill={lo > 0.5}")
    stamp("distdf_mole_auc.csv", pd.DataFrame([{"model": k, "auc": v[0], "lo": v[1], "hi": v[2]} for k, v in auc.items()]))
    print("verdicts vs always-long (validation-chosen threshold):")
    out = []
    for nm, v in ok.items():
        out.append(verdict(nm, dates, v, long_ok))
    print("DistDF / Sliced vs its MSE twin:")
    for nm, tw in TWIN.items():
        if nm in ok and tw in ok:
            out.append(verdict(nm, dates, ok[nm], ok[tw], ref_name=tw))
    ref = "ref_gru(nn_models,same split)"
    print(f"every new model vs {ref}:")
    for nm in names:
        out.append(verdict(nm, dates, ok[nm], ok[ref], ref_name="ref_gru"))
    stamp("distdf_mole_verdicts.csv", pd.DataFrame(out))
    stamp("distdf_mole_models.csv", pd.DataFrame(rows))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
