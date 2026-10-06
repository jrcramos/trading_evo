"""
Models of the mixture-of-experts analog forecaster. Every expert answers the same question: the quantile curve of the
vol-scaled 21-bar-ahead return (z units) at horizons 5/10/15/21, on a 19-level grid tau = 0.05 .. 0.95.

  analog experts     weighted quantiles of the candidates' outcomes (the app's 1/d weights)
  TrustNet           learns the analog WEIGHTS by minimising the CRPS of the weighted analog distribution
  QuantileNet        MLP quantile regression on state features + what the analogs say
  shape experts      empirical z quantiles of past outcomes (volatility-only reference), generalist / per asset / per regime
  Gate               softmax over experts from regime features; mixes the experts' quantile curves (Vincentization)

All trained only on rows whose outcomes were known (the walk-forward drivers enforce the embargo).
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TAUS = np.linspace(0.05, 0.95, 19).astype(np.float32)
NT = len(TAUS)
NH = 4                                    # horizons 5, 10, 15, 21
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------------------------------
# Weighted quantiles / CRPS of weighted point sets
# ---------------------------------------------------------------------------------------------------
def weighted_quantiles(Z: torch.Tensor, W: torch.Tensor, taus: torch.Tensor) -> torch.Tensor:
    """Z [Q, C, H] outcomes, W [Q, C] non-negative weights (rows sum > 0). Returns [Q, H, T].
    Same convention as the app's weighted_prctile: cumulative weight anchored at 0 on the smallest value, linear in between."""
    Q, C, H = Z.shape
    Zs, order = torch.sort(Z, dim=1)
    Ws = torch.gather(W[:, :, None].expand(Q, C, H), 1, order)
    cum = torch.cumsum(Ws, dim=1)
    cum = cum / cum[:, -1:, :].clamp_min(1e-12)
    cum = torch.cat([torch.zeros(Q, 1, H, device=Z.device, dtype=Z.dtype), cum], 1)          # [Q, C+1, H]
    Y = torch.cat([Zs[:, :1], Zs], 1)
    cum_f = cum.permute(0, 2, 1).reshape(Q * H, C + 1).contiguous()
    Y_f = Y.permute(0, 2, 1).reshape(Q * H, C + 1)
    t = taus.to(Z.device, Z.dtype)[None, :].expand(Q * H, -1).contiguous()
    pos = torch.searchsorted(cum_f, t).clamp(1, C)                                           # first index with cum >= tau
    c1, c0 = torch.gather(cum_f, 1, pos), torch.gather(cum_f, 1, pos - 1)
    y1, y0 = torch.gather(Y_f, 1, pos), torch.gather(Y_f, 1, pos - 1)
    frac = ((t - c0) / (c1 - c0).clamp_min(1e-12)).clamp(0, 1)
    return (y0 + frac * (y1 - y0)).reshape(Q, H, len(taus))


def crps_weighted(Z: torch.Tensor, W: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """CRPS of the discrete distribution (points Z [Q, C, H], weights W [Q, C], rows sum to 1) against y [Q, H] -> [Q, H].
    Differentiable in W. CRPS = E|X - y| - 0.5 E|X - X'|."""
    t1 = (W[:, :, None] * (Z - y[:, None, :]).abs()).sum(1)
    D = (Z[:, :, None, :] - Z[:, None, :, :]).abs()                                          # [Q, C, C, H]
    t2 = 0.5 * torch.einsum("qc,qcdh,qd->qh", W, D, W)
    return t1 - t2


def pinball(Qt: torch.Tensor, y: torch.Tensor, taus: torch.Tensor) -> torch.Tensor:
    """Qt [Q, H, T] quantile curves, y [Q, H]. Mean pinball loss per row and horizon -> [Q, H]."""
    e = y[:, :, None] - Qt
    t = taus.to(Qt.device, Qt.dtype)[None, None, :]
    return torch.maximum(t * e, (t - 1) * e).mean(2)


# ---------------------------------------------------------------------------------------------------
# Feature standardisation
# ---------------------------------------------------------------------------------------------------
class Standardizer:
    def __init__(self):
        self.mu: Optional[np.ndarray] = None
        self.sd: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, mask: Optional[np.ndarray] = None) -> "Standardizer":
        Xf = X.reshape(-1, X.shape[-1]).astype(np.float64)
        if mask is not None:
            Xf = Xf[mask.reshape(-1)]
        with warnings.catch_warnings():                                   # a column with no values yet (early years): NaN mean / sd, as intended
            warnings.simplefilter("ignore", RuntimeWarning)
            self.mu = np.nanmean(Xf, 0)
            self.sd = np.nanstd(Xf, 0) + 1e-6
        self.mu = np.where(np.isfinite(self.mu), self.mu, 0.0)
        return self

    def __call__(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mu) / self.sd
        return np.nan_to_num(np.clip(Z, -6, 6), nan=0.0).astype(np.float32)

    def state(self) -> Dict[str, List[float]]:
        return {"mu": self.mu.tolist(), "sd": self.sd.tolist()}

    @classmethod
    def from_state(cls, s: Dict[str, List[float]]) -> "Standardizer":
        o = cls()
        o.mu, o.sd = np.asarray(s["mu"]), np.asarray(s["sd"])
        return o


# ---------------------------------------------------------------------------------------------------
# Plain analog experts (the app's weighting)
# ---------------------------------------------------------------------------------------------------
def analog_weights(rho: np.ndarray, rank: np.ndarray, cmask: np.ndarray, view: int, k: int = 20) -> np.ndarray:
    """The app's rule on one view: the k best candidates of that view, weights 1 / (1 - rho + 1e-8), normalised.
    rho / rank / cmask: [Q, C, 3] / [Q, C, 3] / [Q, C]."""
    r = np.where(cmask & np.isfinite(rho[:, :, view]), rho[:, :, view], -np.inf)
    order = np.argsort(-r, axis=1)
    keep = np.zeros_like(r, dtype=bool)
    top = order[:, :k]
    np.put_along_axis(keep, top, True, axis=1)
    keep &= np.isfinite(r)
    d = np.maximum(1.0 - np.where(keep, r, 0.0), 0.0)
    w = np.where(keep, 1.0 / (d + 1e-8), 0.0)
    return w / np.maximum(w.sum(1, keepdims=True), 1e-12)


# ---------------------------------------------------------------------------------------------------
# TrustNet: learns which analogs to trust
# ---------------------------------------------------------------------------------------------------
class TrustNet(nn.Module):
    def __init__(self, n_pair: int, n_query: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_pair + n_query, hidden), nn.GELU(), nn.Dropout(0.1),
                                 nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Linear(hidden // 2, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, pair: torch.Tensor, qry: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """pair [Q, C, P], qry [Q, Nq], mask [Q, C] -> weights [Q, C] (softmax over the unmasked candidates)."""
        x = torch.cat([pair, qry[:, None, :].expand(-1, pair.shape[1], -1)], -1)
        logit = self.net(x).squeeze(-1).masked_fill(~mask, -1e9)
        return torch.softmax(logit, dim=1)


def fit_trust(pair: np.ndarray, qry: np.ndarray, mask: np.ndarray, Zc: np.ndarray, y: np.ndarray, row_w: Optional[np.ndarray] = None,
              epochs: int = 20, lr: float = 3e-3, wd: float = 1e-3, batch: int = 128, seed: int = 0, verbose: bool = False) -> Tuple[TrustNet, Dict]:
    """pair [Q,C,P] standardised, qry [Q,Nq] standardised, mask [Q,C], Zc [Q,C,H] candidate outcomes, y [Q,H] realised."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = TrustNet(pair.shape[2], qry.shape[1]).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    T = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=DEV)
    P, Qr, M, Zt, Y = T(pair), T(qry), T(mask, torch.bool), T(np.nan_to_num(Zc)), T(y)
    RW = T(np.ones(len(y)) if row_w is None else row_w)
    n = len(y)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * (-(-n // batch)))
    hist = []
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, device=DEV)
        tot = 0.0
        for b0 in range(0, n, batch):
            ii = perm[b0:b0 + batch]
            w = net(P[ii], Qr[ii], M[ii])
            loss = ((crps_weighted(Zt[ii], w, Y[ii]).mean(1)) * RW[ii]).sum() / RW[ii].sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()
            tot += float(loss) * len(ii)
        hist.append(tot / n)
        if verbose:
            print(f"   trust ep {ep:2d} crps {hist[-1]:.4f}", flush=True)
    net.eval()
    return net, {"train_crps": hist}


@torch.no_grad()
def trust_weights(net: TrustNet, pair: np.ndarray, qry: np.ndarray, mask: np.ndarray, batch: int = 1024) -> np.ndarray:
    out = []
    for b0 in range(0, len(pair), batch):
        sl = slice(b0, b0 + batch)
        w = net(torch.as_tensor(pair[sl], device=DEV), torch.as_tensor(qry[sl], device=DEV), torch.as_tensor(mask[sl], device=DEV))
        out.append(w.cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def quantiles_from_weights(Zc: np.ndarray, W: np.ndarray, batch: int = 2048) -> np.ndarray:
    """[Q, H, T] weighted quantiles of candidate outcomes Zc [Q, C, H] under weights W [Q, C]."""
    taus = torch.as_tensor(TAUS, device=DEV)
    out = []
    for b0 in range(0, len(Zc), batch):
        sl = slice(b0, b0 + batch)
        z = torch.as_tensor(np.nan_to_num(Zc[sl]), dtype=torch.float32, device=DEV)
        w = torch.as_tensor(W[sl], dtype=torch.float32, device=DEV)
        out.append(weighted_quantiles(z, w, taus).cpu().numpy())
    return np.concatenate(out)


# ---------------------------------------------------------------------------------------------------
# QuantileNet
# ---------------------------------------------------------------------------------------------------
class QuantileNet(nn.Module):
    """MLP -> monotone quantile curves [Q, H, T]: median per horizon plus softplus increments up and down."""

    def __init__(self, n_in: int, hidden: int = 96, drop: float = 0.2):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(drop))
        self.head = nn.Linear(hidden // 2, NH * (1 + (NT - 1)))
        mid = NT // 2
        self.mid = mid
        nn.init.zeros_(self.head.weight)
        # start at a standard-normal-like spread so training begins from a sensible, if uninformed, curve
        from scipy.stats import norm
        base = norm.ppf(TAUS)
        inc = np.diff(base)
        init = np.concatenate([[0.0], np.log(np.expm1(np.maximum(np.abs(inc), 1e-3)))])
        bias = np.tile(init, NH)
        with torch.no_grad():
            self.head.bias.copy_(torch.as_tensor(bias, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.head(self.body(x)).reshape(-1, NH, NT)
        med = h[:, :, 0]
        raw = F.softplus(h[:, :, 1:])                                        # NT-1 positive increments in tau order
        up = torch.cumsum(raw[:, :, self.mid:], dim=2)                       # 9 steps above the median level
        dn = torch.cumsum(raw[:, :, :self.mid].flip(2), dim=2).flip(2)       # 9 steps below
        q = torch.cat([med[:, :, None] - dn, med[:, :, None], med[:, :, None] + up], 2)
        return q


def fit_quantile(X: np.ndarray, y: np.ndarray, row_w: Optional[np.ndarray] = None, epochs: int = 30, lr: float = 2e-3, wd: float = 1e-2,
                 batch: int = 256, seed: int = 0, verbose: bool = False) -> Tuple[QuantileNet, Dict]:
    torch.manual_seed(seed)
    net = QuantileNet(X.shape[1]).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    Xt = torch.as_tensor(X, dtype=torch.float32, device=DEV)
    Yt = torch.as_tensor(y, dtype=torch.float32, device=DEV)
    RW = torch.as_tensor(np.ones(len(y)) if row_w is None else row_w, dtype=torch.float32, device=DEV)
    taus = torch.as_tensor(TAUS, device=DEV)
    n = len(y)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * (-(-n // batch)))
    hist = []
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, device=DEV)
        tot = 0.0
        for b0 in range(0, n, batch):
            ii = perm[b0:b0 + batch]
            q = net(Xt[ii])
            loss = (pinball(q, Yt[ii], taus).mean(1) * RW[ii]).sum() / RW[ii].sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()
            tot += float(loss) * len(ii)
        hist.append(tot / n)
        if verbose:
            print(f"   qnet ep {ep:2d} pinball {hist[-1]:.4f}", flush=True)
    net.eval()
    return net, {"train_pinball": hist}


@torch.no_grad()
def predict_quantile(net: QuantileNet, X: np.ndarray, batch: int = 4096) -> np.ndarray:
    out = []
    for b0 in range(0, len(X), batch):
        out.append(net(torch.as_tensor(X[b0:b0 + batch], dtype=torch.float32, device=DEV)).cpu().numpy())
    return np.concatenate(out)


class ScaleNet(nn.Module):
    """The neural expert. A free-form quantile network over-fits (its development-year bands covered only 53-70% at a nominal 90%),
    so this one only learns, per horizon, a location shift `a`, a log-scale `b` and an up/down asymmetry `c` applied to a fixed
    base curve (the pooled empirical z quantiles of its training rows):
        q(tau) = a + e^b * (B50 + (B - B50)+ e^c - (B50 - B)+ e^-c)
    All three start at zero (= the base curve) and are bounded, so it can only move away from the volatility-only expert when
    the state features say so."""

    def __init__(self, n_in: int, base: np.ndarray, hidden: int = 64, drop: float = 0.25):
        super().__init__()
        self.body = nn.Sequential(nn.Dropout(0.1), nn.Linear(n_in, hidden), nn.GELU(), nn.Dropout(drop),
                                  nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Dropout(drop))
        self.head = nn.Linear(hidden // 2, NH * 3)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.register_buffer("base", torch.as_tensor(base, dtype=torch.float32))          # [H, T]
        self.mid = NT // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.head(self.body(x)).reshape(-1, NH, 3)
        a = 1.0 * torch.tanh(h[:, :, 0])
        b = 0.7 * torch.tanh(h[:, :, 1])
        c = 0.6 * torch.tanh(h[:, :, 2])
        B = self.base[None]                                                  # [1, H, T]
        B50 = B[:, :, self.mid:self.mid + 1]
        up, dn = (B - B50).clamp_min(0), (B50 - B).clamp_min(0)
        return a[:, :, None] + torch.exp(b)[:, :, None] * (B50 + up * torch.exp(c)[:, :, None] - dn * torch.exp(-c)[:, :, None])


def fit_scalenet(X: np.ndarray, y: np.ndarray, base: np.ndarray, row_w: Optional[np.ndarray] = None, epochs: int = 25, lr: float = 2e-3,
                 wd: float = 2e-2, batch: int = 256, seed: int = 0) -> Tuple["ScaleNet", Dict]:
    torch.manual_seed(seed)
    net = ScaleNet(X.shape[1], base).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    Xt = torch.as_tensor(X, dtype=torch.float32, device=DEV)
    Yt = torch.as_tensor(y, dtype=torch.float32, device=DEV)
    RW = torch.as_tensor(np.ones(len(y)) if row_w is None else row_w, dtype=torch.float32, device=DEV)
    taus = torch.as_tensor(TAUS, device=DEV)
    n = len(y)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * (-(-n // batch)))
    hist = []
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, device=DEV)
        tot = 0.0
        for b0 in range(0, n, batch):
            ii = perm[b0:b0 + batch]
            loss = (pinball(net(Xt[ii]), Yt[ii], taus).mean(1) * RW[ii]).sum() / RW[ii].sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()
            tot += float(loss) * len(ii)
        hist.append(tot / n)
    net.eval()
    return net, {"train_pinball": hist}


# ---------------------------------------------------------------------------------------------------
# Shape experts (empirical z quantiles)
# ---------------------------------------------------------------------------------------------------
def empirical_curve(y: np.ndarray, w: Optional[np.ndarray] = None) -> np.ndarray:
    """[H, T] weighted empirical quantiles of z at each horizon from realised outcomes y [n, H]."""
    out = np.zeros((y.shape[1], NT), dtype=np.float32)
    for h in range(y.shape[1]):
        col = y[:, h]
        ok = np.isfinite(col)
        c = col[ok]
        ww = np.ones(len(c)) if w is None else np.asarray(w)[ok]
        o = np.argsort(c)
        c, ww = c[o], ww[o]
        cum = np.r_[0.0, np.cumsum(ww)]
        cum = cum / cum[-1]
        ys = np.r_[c[0], c]
        out[h] = np.interp(TAUS, cum, ys)
    return out


# ---------------------------------------------------------------------------------------------------
# HAR-style volatility expert
# ---------------------------------------------------------------------------------------------------
class HarVol:
    """Location-scale expert: ridge regression of log(forward 21-bar realised volatility / s_t) on state and context features, times the
    empirical curve of the standardised outcomes z_h / exp(m_t). The scale model is linear and has a handful of effective parameters,
    so it is the 'volatility-forecast' reference the analog experts have to beat."""

    def __init__(self, lam: float = 50.0):
        self.lam = lam
        self.sx: Optional[Standardizer] = None
        self.beta: Optional[np.ndarray] = None
        self.curve: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, rv_over_s: np.ndarray, y: np.ndarray) -> "HarVol":
        self.sx = Standardizer().fit(X)
        A = np.column_stack([np.ones(len(X)), self.sx(X)]).astype(np.float64)
        v = np.log(np.maximum(rv_over_s, 1e-3))
        reg = self.lam * np.eye(A.shape[1])
        reg[0, 0] = 0.0
        self.beta = np.linalg.solve(A.T @ A + reg, A.T @ v)
        m = A @ self.beta
        self.curve = empirical_curve(y / np.exp(m)[:, None])
        return self

    def log_scale(self, X: np.ndarray) -> np.ndarray:
        A = np.column_stack([np.ones(len(X)), self.sx(X)])
        return A @ self.beta

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.exp(self.log_scale(X))[:, None, None] * self.curve[None]

    def state(self) -> Dict:
        return {"lam": self.lam, "sx": self.sx.state(), "beta": self.beta.tolist(), "curve": self.curve.tolist()}

    @classmethod
    def from_state(cls, st: Dict) -> "HarVol":
        o = cls(st["lam"])
        o.sx, o.beta, o.curve = Standardizer.from_state(st["sx"]), np.asarray(st["beta"]), np.asarray(st["curve"], dtype=np.float32)
        return o


def fit_scalenet_es(X: np.ndarray, y: np.ndarray, base: np.ndarray, val: np.ndarray, max_epochs: int = 30, seed: int = 0,
                    **kw) -> Tuple["ScaleNet", int]:
    """Early stopping on the validation rows `val` (a boolean mask; typically the last training year): find the best epoch count
    on the earlier rows, then refit on ALL rows for that many epochs."""
    tr = ~val
    taus = torch.as_tensor(TAUS, device=DEV)
    best, best_ep = 1e9, 1
    for ep in [e for e in (3, 8, 14, 22, 30) if e <= max_epochs]:
        net, _ = fit_scalenet(X[tr], y[tr], base, epochs=ep, seed=seed, **kw)
        with torch.no_grad():
            q = net(torch.as_tensor(X[val], dtype=torch.float32, device=DEV))
            l = float(pinball(q, torch.as_tensor(y[val], dtype=torch.float32, device=DEV), taus).mean())
        if l < best:
            best, best_ep = l, ep
    net, _ = fit_scalenet(X, y, base, epochs=best_ep, seed=seed, **kw)
    return net, best_ep


# ---------------------------------------------------------------------------------------------------
# Gate
# ---------------------------------------------------------------------------------------------------
GATE_INPUTS = ["apct", "gpct", "apct2", "gpct2", "apct_gpct", "vr_21_63", "s_rel", "apct_d21"]


def gate_features(apct: np.ndarray, gpct: np.ndarray, vr_21_63: np.ndarray, s_rel: np.ndarray, apct_d21: np.ndarray) -> np.ndarray:
    a = np.nan_to_num(apct, nan=0.5) - 0.5
    g = np.nan_to_num(gpct, nan=0.5) - 0.5
    return np.column_stack([a, g, a * a * 2, g * g * 2, a * g * 2, np.clip(np.nan_to_num(vr_21_63), -1.5, 1.5) / 0.5,
                            np.clip(np.nan_to_num(s_rel), -1.5, 1.5) / 0.5, np.clip(np.nan_to_num(apct_d21), -1, 1) * 2]).astype(np.float32)


class Gate(nn.Module):
    def __init__(self, n_in: int, n_experts: int):
        super().__init__()
        self.lin = nn.Linear(n_in, n_experts)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.lin(x), dim=-1)


def fit_gate(feat: np.ndarray, EQ: np.ndarray, y: np.ndarray, row_w: Optional[np.ndarray] = None, l2: float = 3e-3, steps: int = 400,
             lr: float = 5e-2, horizon_w: Sequence[float] = (1.0, 1.0, 1.0, 2.0), seed: int = 0) -> Gate:
    """feat [Q, G] gate inputs, EQ [Q, E, H, T] experts' quantile curves, y [Q, H] realised. Full-batch Adam on the mixture's pinball loss."""
    torch.manual_seed(seed)
    gate = Gate(feat.shape[1], EQ.shape[1]).to(DEV)
    opt = torch.optim.Adam(gate.parameters(), lr=lr)
    X = torch.as_tensor(feat, device=DEV)
    E = torch.as_tensor(EQ, dtype=torch.float32, device=DEV)
    Y = torch.as_tensor(y, dtype=torch.float32, device=DEV)
    RW = torch.as_tensor(np.ones(len(y)) if row_w is None else row_w, dtype=torch.float32, device=DEV)
    hw = torch.as_tensor(horizon_w, dtype=torch.float32, device=DEV)
    taus = torch.as_tensor(TAUS, device=DEV)
    for _ in range(steps):
        g = gate(X)                                                      # [Q, E]
        mix = torch.einsum("qe,qeht->qht", g, E)
        loss = ((pinball(mix, Y, taus) * hw).sum(1) / hw.sum() * RW).sum() / RW.sum()
        loss = loss + l2 * sum((p ** 2).sum() for p in gate.lin.weight.reshape(1, -1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    gate.eval()
    return gate


@torch.no_grad()
def gate_weights(gate: Gate, feat: np.ndarray) -> np.ndarray:
    return gate(torch.as_tensor(feat, device=DEV)).cpu().numpy()
