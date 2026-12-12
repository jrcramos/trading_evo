"""
Neural-network strategies trained with Adam: the evolved strategy with a network in place of its one weight per input.

User 2026-12-10: "lets see if we can use adam and train a neural network to do the same trading strategy with selected random inputs
or using them all". User 2026-12-11, after the first three rounds: "it should not be predicted or making PCA on gain, rather same
strategy as evolution trading does currently. A score that translate to hold/long/short and beats holding." So since 2026-12-11 every
network is the evolved strategy's own rule, exactly as core/evo_strategy.positions trades it, with only the raw score from a network:
    raw(t)      = net( standardised inputs(t) )                       (the evolution: inputs . weights / sqrt(inputs) + bias)
    score(t)    = MATLAB filter(1 - smoothing, [1, -smoothing], raw)  (starts from 0)
    position(t) = sign(score) x min(Emax, gain x max(0, |score| - dead-band)) x leverage factor
FLAT while |score| is inside the dead-band, LONG or SHORT outside it, held from the close of t to the close of t+1. Dead-band, gain and
smoothing stay in the evolution's box (run_evo_until.m: [0, 2], [0, 4], [0, 0.97]), and so do the weights and bias of the linear
forms ([-1, 1]): a linear network IS an evolved strategy, which the app's engine can trade as it is. Nothing predicts returns and
nothing is fitted to them: Adam climbs the evolution's own objective (evo_objective_watch.m with cfg.fair), the WORSE of the train
and validation fair scores: growth minus the better of 1x hold and a constant position of the strategy's own average size, minus
0.03, minus 0.25 x (largest fall deeper than hold's). Test years are never seen. While training, the objective's value is the exact
rule's; its gradient is the smooth rule's (flat days have no gradient of their own), and liquidation is a steep sigmoid. Every score
reported is the exact rule and the exact scorer (fair_scores, which equals MATLAB's evo_fair_scores_pos.m).

The rest is the evolved strategies' own:
  * data: scripts/research/_work/evo/data/<ASSET>_evo.mat (prep_evo_data.py: inputs standardised on the asset's train years, the
    outcome of t -> t+1, the year role from core.year_splits), with evo_prepare.m's bad-print clean-up and leverage by risk (BTC 2x);
    the *_set forms read the input set the evolution uses for the asset now (models/evo/input_groups.json; data_fam when that set
    is one weight per input family);
  * returns: 0.08% per unit of position changed, funding on longs, a day counted as -99% when the move against the position reaches
    95% of the share (evo_returns.m);
  * the fair bar: passes when the fair score is > 0 on train, validation AND test years and the largest fall is no more than 0.05
    (log) deeper than hold's on each;
  * 12 networks per form and asset (the evolution's 12 restarts), each keeping its step with the best worse-of-train-and-validation
    score (checked every 10 steps); and evo_choose.m's candidates: the best single network (by that score), the average position of
    the networks passing train and validation, the average of all 12.

Forms (12 networks per form and asset):
  lin_all       one weight per input on all 339 inputs (the evolved strategy's form, trained by Adam instead of evolution)
  mlp_all       one hidden layer (32 units, GELU, dropout 0.3) on all inputs
  mlp_rand16    the same network on 16 inputs drawn at random, a different draw per network
  mlp_rand48    ... 48 random inputs
  lin_rand32    one weight per input on 32 random inputs
  lin_all_d80   one weight per input, 80% of the inputs dropped at random in each training step (user: "huge drop out rates")
  mlp_all_d80   the hidden-layer network, 80% input dropout (50% on the hidden units)
  mlp_all_d90   ... 90% input dropout
  pca16_lin     a fixed PCA layer on the INPUTS (top 16 components on train years, user: "use that PCA as a layer"), one weight each
  pca16_mlp     the same PCA layer, then the hidden-layer network
  pca90_mlp     a PCA layer with as many components as explain 90% of the train-year variance, then the network
  pca90_mlp_ft  the same, the PCA layer trained further with the rest
  lin_set       one weight per input on the asset's own evolution input set (what a retrain of the evolution searches on now)
  mlp_set       the hidden-layer network on that set
  mlp_set_d80   ... with 80% input dropout
Dropped 2026-12-11 (user: "should not be predicted or making PCA on gain"): out_pca (a fixed PCA layer of 9 future outputs, trained
to predict them) and out_lsq (a last layer solved by least squares on the next-day return); their results stay in the playbook log.

    python -m scripts.research.nn.nn_adam                        every asset, every form, scores_v4.csv
    python -m scripts.research.nn.nn_adam --seed 7 --out scores_v4_seed7.csv
    python -m scripts.research.nn.nn_adam AMD BTC --forms mlp_all lin_set
    python -m scripts.research.nn.nn_adam --check                the scorer against MATLAB's (evo_choose.m output) and stop
Writes scripts/research/_work/nn/<out> (every network and candidate) and pos_<out stem>/<ASSET>.npz (their daily positions).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

WORK_EVO = ROOT / "scripts" / "research" / "_work" / "evo"
DATA = WORK_EVO / "data"
DATA_FAM = WORK_EVO / "data_fam"
RUNS = WORK_EVO / "runs"
OUT = ROOT / "scripts" / "research" / "_work" / "nn"
GROUPS_FILE = ROOT / "models" / "evo" / "input_groups.json"
EXTRA = ("ast", "cal", "xm")
ROLES = {1: "train", 2: "validation", 3: "test"}

# The run settings of every evolved strategy (cfg of the leaders files in _work/evo/runs, run_evo_until.m)
CFG = {"Emax": 4.0, "cost": 0.0008, "liq": 0.95, "lev_min": 2.0, "lev_max": 10.0, "margin": 0.03, "dd_cost": 0.25, "dd_tol": 0.05}
# The evolution's box (run_evo_until.m lb / ub): weights and bias in [-1, 1], dead-band [0, 2], gain [0, 4], smoothing [0, 0.97]
BOX = {"w": 1.0, "bias": 1.0, "dead_band": 2.0, "gain": 4.0, "smoothing": 0.97}

# Training settings, fixed before any test year was looked at (2026-12-10 pilot on BTC, AMD and GOLD, train / validation only)
_LIN = {"lr": 3e-3, "dropout": 0.2}
_MLP = {"lr": 3e-4, "dropout": 0.3, "hidden": 32}
FORMS = {
    "lin_all": {"hidden": 0, "k": None, "hp": _LIN},
    "mlp_all": {"hidden": 32, "k": None, "hp": _MLP},
    "mlp_rand16": {"hidden": 32, "k": 16, "hp": _MLP},
    "mlp_rand48": {"hidden": 32, "k": 48, "hp": _MLP},
    "lin_rand32": {"hidden": 0, "k": 32, "hp": _LIN},
    # high dropout (user 2026-12-10: "huge drop out rates if its too much data and if its all correlated anyway"): on the INPUTS,
    # each day and each input kept with probability 1 - rate
    "lin_all_d80": {"hidden": 0, "k": None, "hp": {**_LIN, "dropout": 0.8}},
    "mlp_all_d80": {"hidden": 32, "k": None, "hp": {**_MLP, "in_dropout": 0.8, "dropout": 0.5}},
    "mlp_all_d90": {"hidden": 32, "k": None, "hp": {**_MLP, "in_dropout": 0.9, "dropout": 0.5}},
    # a PCA layer on the inputs (user 2026-12-10: "do a PCA then use that PCA as a layer of the network"): principal components on
    # TRAIN years only, scaled to unit variance there (pca_projection)
    "pca16_lin": {"hidden": 0, "k": None, "pca": 16, "hp": _LIN},
    "pca16_mlp": {"hidden": 32, "k": None, "pca": 16, "hp": _MLP},
    "pca90_mlp": {"hidden": 32, "k": None, "pca": 0.9, "hp": _MLP},
    "pca90_mlp_ft": {"hidden": 32, "k": None, "pca": 0.9, "pca_train": True, "hp": _MLP},
    # the input set the evolution uses for the asset now (user 2026-12-11: "same strategy as evolution trading does currently")
    "lin_set": {"hidden": 0, "k": None, "set": True, "hp": _LIN},
    "mlp_set": {"hidden": 32, "k": None, "set": True, "hp": _MLP},
    "mlp_set_d80": {"hidden": 32, "k": None, "set": True, "hp": {**_MLP, "in_dropout": 0.8, "dropout": 0.5}},
}

TRAIN = {"members": 12, "steps": 800, "lr": 3e-3, "weight_decay": 1e-3, "dropout": 0.2, "in_dropout": 0.0, "eval_every": 10,
         "ema_len": 384, "liq_temp": 0.02, "softplus_beta": 20.0}
# ema_len: the smoothing as a causal convolution truncated at 384 bars while training (0.97^384 < 1e-5); the scores are exact.
# softplus_beta: the smooth rule whose gradient the exact rule borrows while training (Ensemble.positions).


# ----------------------------------------------------------------------------------------------------------------------------------
# Data (evo_load.m + evo_prepare.m)
# ----------------------------------------------------------------------------------------------------------------------------------

def load_dataset(asset: str, folder: Path = DATA) -> dict:
    S = sio.loadmat(folder / f"{asset}_evo.mat", squeeze_me=True)
    names = [str(x).strip() for x in np.ravel(S["feature_names"])]
    keep = np.array([not n.startswith("knn_") for n in names])
    return {
        "asset": str(S["asset"]).strip(),
        "Z": np.asarray(S["Z"], np.float64)[:, keep],
        "names": [n for n, k in zip(names, keep) if k],
        "r": np.ravel(S["r"]).astype(float), "lo": np.ravel(S["lo"]).astype(float), "hi": np.ravel(S["hi"]).astype(float),
        "dd": np.ravel(S["dd"]).astype(float), "role": np.ravel(S["role"]).astype(int), "fund": float(S["fund"]),
        "yrs": np.array([float(S["yrs_train"]), float(S["yrs_val"]), float(S["yrs_test"])]),
        "dates": [str(x).strip() for x in np.ravel(S["dates"])],
    }


def all_assets() -> list[str]:
    return sorted(p.name[:-len("_evo.mat")] for p in DATA.glob("*_evo.mat"))


def prepare(D: dict[str, dict]) -> dict[str, dict]:
    """evo_prepare.m with clean_prints and risk_lev: bad intraday prints pulled back to 12 train-year sd beyond the close-to-close
    move; the leverage factor gives every asset BTC's daily risk at 2x, kept in [2x, 10x] at the top position."""
    sd = {a: float(np.std(d["r"][d["role"] == 1], ddof=1)) for a, d in D.items()}      # MATLAB std: n - 1
    if "BTC" in sd:
        sd_btc = sd["BTC"]
    else:
        b = load_dataset("BTC")
        sd_btc = float(np.std(b["r"][b["role"] == 1], ddof=1))
    for a, d in D.items():
        d["lo"] = np.maximum(d["lo"], np.minimum(0, d["r"]) - 12 * sd[a])
        d["hi"] = np.minimum(d["hi"], np.maximum(0, d["r"]) + 12 * sd[a])
        d["lev"] = min(CFG["lev_max"], max(CFG["lev_min"], CFG["lev_min"] * sd_btc / sd[a])) / CFG["Emax"]
    return D


def evo_set(asset: str) -> dict:
    """The input set the evolution uses for the asset now (input_groups.json, train_assets.py): its name, the extra groups it
    keeps, and whether it is one weight per input family (data_fam)."""
    try:
        cfg = json.loads(GROUPS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cfg = {"default": [], "assets": {}}
    a = cfg.get("assets", {}).get(asset.upper(), {})
    groups = list(a.get("groups", cfg.get("default", [])))
    return {"set": a.get("set", "+".join(groups) or "base"), "groups": groups, "families": bool(a.get("families"))}


def set_dataset(asset: str, d: dict) -> dict:
    """d with the inputs of the asset's evolution input set only (train_assets.drop_prefixes / data_dir): the extra groups it does
    not use are left out; a family set reads the family dataset (same rows, one column per family)."""
    s = evo_set(asset)
    Z, names = d["Z"], d["names"]
    if s["families"]:
        f = load_dataset(asset, DATA_FAM)
        if f["dates"] != d["dates"] or not np.allclose(f["r"], d["r"]):
            raise RuntimeError(f"{asset}: the family dataset is not built from today's dataset (run evo_build_families after prep)")
        Z, names = f["Z"], f["names"]
    drop = tuple(f"{g}_" for g in EXTRA if g not in s["groups"])
    keep = np.array([not n.startswith(drop) for n in names]) if drop else np.ones(len(names), bool)
    return {**d, "Z": Z[:, keep], "names": [n for n, k in zip(names, keep) if k], "set": s["set"]}


# ----------------------------------------------------------------------------------------------------------------------------------
# The evolved strategy's rule and the fair bar, exactly (core/evo_strategy.positions, evo_returns_pos.m, evo_fair_scores_pos.m)
# ----------------------------------------------------------------------------------------------------------------------------------

def exact_positions(raw: np.ndarray, dead_band, gain, smoothing, lev: float) -> np.ndarray:
    """Positions (T x E) of raw scores (T x E) by the evolved strategy's rule, as core/evo_strategy.positions computes them."""
    raw = np.atleast_2d(np.asarray(raw, float).T).T
    E = raw.shape[1]
    db, g, al = (np.broadcast_to(np.asarray(v, float), (E,)) for v in (dead_band, gain, smoothing))
    S = np.empty_like(raw)
    for e in range(E):
        S[:, e] = lfilter([1 - al[e]], [1, -al[e]], raw[:, e]) if al[e] > 0 else raw[:, e]
    return np.sign(S) * np.minimum(CFG["Emax"], g * np.maximum(0.0, np.abs(S) - db)) * lev


def returns_pos(d: dict, P: np.ndarray) -> np.ndarray:
    """Daily log growth of positions P (T x n, in units of the account)."""
    P = np.atleast_2d(P.T).T
    Pp = np.vstack([np.zeros((1, P.shape[1])), P[:-1]])
    R = P * d["r"][:, None] - CFG["cost"] * np.abs(P - Pp) - d["fund"] * d["dd"][:, None] * np.maximum(P, 0)
    liq = ((P > 0) & (P * d["lo"][:, None] <= -CFG["liq"])) | ((P < 0) & (-P * d["hi"][:, None] >= CFG["liq"]))
    R[liq] = -0.99
    return np.log(np.maximum(1 + R, 0.01))


def fair_scores(d: dict, P: np.ndarray) -> dict:
    """Per year set (3 x n): fair score, annual log growth, deeper-fall penalty, largest fall (log); and whether each passes."""
    P = np.atleast_2d(P.T).T
    n = P.shape[1]
    G = returns_pos(d, P)
    H = np.log(np.maximum(1 + d["r"], 0.01))
    out = {k: np.zeros((3, n)) for k in ("sc", "g", "pen", "dd", "hold", "hb", "in_market", "avg_size")}
    for i, role in enumerate((1, 2, 3)):
        m = d["role"] == role
        yrs = d["yrs"][i]
        Gr = G[m]
        Pm = P[m].mean(axis=0)
        gr = Gr.sum(axis=0) / yrs
        Rb = Pm[None, :] * d["r"][m][:, None] - d["fund"] * d["dd"][m][:, None] * np.maximum(Pm, 0)[None, :]
        hb = np.log(np.maximum(1 + Rb, 0.01)).sum(axis=0) / yrs
        h1 = H[m].sum() / yrs
        C = np.vstack([np.zeros((1, n)), np.cumsum(Gr, axis=0)])
        dds = (np.maximum.accumulate(C, axis=0) - C).max(axis=0)
        Ch = np.concatenate([[0.0], np.cumsum(H[m])])
        ddh = (np.maximum.accumulate(Ch) - Ch).max()
        pen = np.maximum(0, dds - ddh)
        out["sc"][i] = gr - np.maximum(h1, hb) - CFG["margin"] - CFG["dd_cost"] * pen
        out["g"][i], out["pen"][i], out["dd"][i], out["hold"][i], out["hb"][i] = gr, pen, dds, h1, hb
        out["in_market"][i] = (np.abs(P[m]) > 1e-9).mean(axis=0)
        out["avg_size"][i] = np.abs(P[m]).mean(axis=0)
    out["passes"] = (out["sc"] > 0).all(axis=0) & (out["pen"] <= CFG["dd_tol"]).all(axis=0)
    out["passes_tv"] = (out["sc"][:2] > 0).all(axis=0) & (out["pen"][:2] <= CFG["dd_tol"]).all(axis=0)
    return out


# ----------------------------------------------------------------------------------------------------------------------------------
# Networks (torch): one batched ensemble of independent networks per form and asset
# ----------------------------------------------------------------------------------------------------------------------------------

def _torch():
    import torch
    return torch


def pca_projection(Z: np.ndarray, role: np.ndarray, n) -> tuple[np.ndarray, np.ndarray]:
    """Principal components of the inputs on TRAIN years only: (mean, F x k projection) such that (Z - mean) @ projection are the
    top k component scores, each with variance 1 on train years. n: an int = that many components; a float below 1 = as many as
    explain that share of the train-year variance."""
    Zt = Z[role == 1]
    mu = Zt.mean(axis=0)
    _, s, Vt = np.linalg.svd(Zt - mu, full_matrices=False)
    lam = s ** 2 / (len(Zt) - 1)
    if isinstance(n, float) and n < 1:
        k = int(np.searchsorted(np.cumsum(lam) / lam.sum(), n) + 1)
    else:
        k = int(n)
    k = min(k, len(lam))
    return mu, Vt[:k].T / np.sqrt(np.maximum(lam[:k], 1e-12))


def _logit(p: float) -> float:
    return math.log(p / (1 - p))


class Ensemble:
    """E independent networks trained side by side (their parameters never mix; Adam works per parameter).
    hidden = 0: the evolved strategy's linear score, inputs . w / sqrt(inputs) + bias, w and bias in [-1, 1] (tanh of the trained
    values); hidden > 0: one hidden layer, raw = W2 . GELU(W1 x + b1) + b. The rule's settings stay in the evolution's box (scaled
    sigmoids). masks (E x inputs): 1 = the input is used. proj (F x k, optional): a PCA layer in front of each network, started at
    the PCA and trained with the rest; the network then reads the k columns of Z @ its own layer (masks is then E x k)."""

    def __init__(self, F: int, E: int, hidden: int, masks, device, seed: int, proj=None):
        torch = _torch()
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.mask = masks.to(device)
        F = self.mask.shape[1]
        self.E, self.F, self.H = E, F, hidden
        self.k = self.mask.sum(dim=1).clamp(min=1)
        p = {}
        if proj is not None:
            p["Wp"] = torch.as_tensor(proj, dtype=torch.float32)[None].repeat(E, 1, 1)
        if hidden > 0:
            p["W1"] = torch.randn(E, F, hidden, generator=g) / torch.sqrt(self.k.cpu())[:, None, None]
            p["b1"] = torch.zeros(E, hidden)
            p["W2"] = torch.randn(E, hidden, generator=g) * (0.5 / math.sqrt(hidden))
        else:
            p["w"] = torch.randn(E, F, generator=g) * 0.1                   # w = tanh(this): about 0.1 at the start
        p["b"] = torch.zeros(E)
        # the rule's settings at the start: dead-band 0.05, gain 2, smoothing about 0.49
        p["th"] = torch.full((E,), _logit(0.05 / BOX["dead_band"]))
        p["gain"] = torch.full((E,), _logit(2.0 / BOX["gain"]))
        p["al"] = torch.zeros(E)
        self.p = {n: v.to(device).requires_grad_(True) for n, v in p.items()}

    def params(self):
        return list(self.p.values())

    def settings(self):
        """Dead-band, gain, smoothing (each E), inside the evolution's box."""
        torch = _torch()
        return (BOX["dead_band"] * torch.sigmoid(self.p["th"]), BOX["gain"] * torch.sigmoid(self.p["gain"]),
                BOX["smoothing"] * torch.sigmoid(self.p["al"]))

    def linear_weights(self):
        """The linear form's weights on its inputs (E x F, zero where masked) and bias (E): exactly an evolved strategy's."""
        torch = _torch()
        return BOX["w"] * torch.tanh(self.p["w"]) * self.mask, BOX["bias"] * torch.tanh(self.p["b"])

    def raw(self, Z, train: bool):
        """Unsmoothed score (E x T)."""
        torch = _torch()
        F = torch.nn.functional
        drop = TRAIN["dropout"] if train else 0.0
        in_drop = TRAIN.get("in_dropout", 0.0) if train else 0.0
        if "Wp" in self.p:                                                 # each network's own PCA layer
            X, eq_h, eq_s = torch.einsum("tf,efk->etk", Z, self.p["Wp"]), "etk,ekh->eth", "etk,ek->et"
        else:
            X, eq_h, eq_s = Z, "tf,efh->eth", "tf,ef->et"
        if self.H > 0:
            if in_drop > 0:
                X = F.dropout(X, in_drop, training=True)
            W1 = self.p["W1"] * self.mask[:, :, None]
            h = F.gelu(torch.einsum(eq_h, X, W1) + self.p["b1"][:, None, :])
            if drop > 0:
                h = F.dropout(h, drop, training=True)
            return torch.einsum("eth,eh->et", h, self.p["W2"]) + self.p["b"][:, None]
        Xd = F.dropout(X, drop, training=True) if drop > 0 else X
        w, b = self.linear_weights()
        return torch.einsum(eq_s, Xd, w) / torch.sqrt(self.k)[:, None] + b[:, None]

    def positions(self, Z, lev: float, train: bool):
        """The evolved strategy's rule on the network's score (E x T): flat inside the dead-band, capped at Emax. While training,
        the VALUE is still this exact rule, but the gradient is the smooth rule's (straight-through: Emax x tanh(gain x
        softplus(|score| - dead-band) / Emax)), so a network whose scores sit inside the dead-band, flat every day, still learns
        (the exact rule gives it no gradient at all: 2026-12-11, one network of three stuck flat on a planted signal)."""
        torch = _torch()
        th, gain, al = self.settings()
        s = ema(self.raw(Z, train), al)
        size = torch.clamp(gain[:, None] * torch.relu(s.abs() - th[:, None]), max=CFG["Emax"])
        if train:
            u = torch.nn.functional.softplus(s.abs() - th[:, None], beta=TRAIN["softplus_beta"])
            smooth = CFG["Emax"] * torch.tanh(gain[:, None] * u / CFG["Emax"])
            size = size.detach() + smooth - smooth.detach()
        return torch.sign(s) * size * lev

    def exact(self, Z, lev: float) -> np.ndarray:
        """Positions (T x E, float64) by exact_positions: the full-length smoothing, as the app computes it."""
        torch = _torch()
        with torch.no_grad():
            raw = self.raw(Z, train=False).double().cpu().numpy().T
            th, gain, al = (v.double().cpu().numpy() for v in self.settings())
        return exact_positions(raw, th, gain, al, lev)

    def snapshot(self):
        return {n: v.detach().clone() for n, v in self.p.items()}

    def restore_rows(self, snap, rows):
        with _torch().no_grad():
            for n, v in self.p.items():
                v[rows] = snap[n][rows]


def ema(s, al):
    """MATLAB filter(1 - al, [1, -al], s) along time per row (starts from 0), as a causal convolution with the kernel truncated at
    TRAIN['ema_len'] bars."""
    torch = _torch()
    L = TRAIN["ema_len"]
    j = torch.arange(L, device=s.device, dtype=s.dtype)
    kern = (1 - al)[:, None] * al[:, None] ** j[None, :]                  # (E, L): weight of the bar j steps back
    x = torch.nn.functional.pad(s[None], (L - 1, 0))                      # (1, E, T + L - 1)
    return torch.nn.functional.conv1d(x, kern.flip(1)[:, None, :], groups=s.shape[0])[0]


class TorchData:
    def __init__(self, d: dict, device):
        torch = _torch()
        t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
        self.Z, self.r, self.lo, self.hi, self.dd = t(d["Z"]), t(d["r"]), t(d["lo"]), t(d["hi"]), t(d["dd"])
        self.fund, self.lev, self.yrs = d["fund"], d["lev"], d["yrs"]
        self.m = {role: torch.as_tensor(d["role"] == role, device=device) for role in (1, 2, 3)}
        H = np.log(np.maximum(1 + d["r"], 0.01))
        self.h1, self.ddh = {}, {}
        for i, role in enumerate((1, 2, 3)):
            Hm = H[d["role"] == role]
            Ch = np.concatenate([[0.0], np.cumsum(Hm)])
            self.h1[role] = Hm.sum() / d["yrs"][i]
            self.ddh[role] = float((np.maximum.accumulate(Ch) - Ch).max())


def torch_fair(td: TorchData, P, role: int, smooth: bool):
    """The fair score of one year set for positions P (E x T): smooth=True is the training objective (liquidation as a steep
    sigmoid), smooth=False the exact rule. Returns (score, penalty) per network."""
    torch = _torch()
    Pp = torch.nn.functional.pad(P[:, :-1], (1, 0))
    R = P * td.r - CFG["cost"] * (P - Pp).abs() - td.fund * td.dd * P.clamp(min=0)
    adverse = P.clamp(min=0) * (-td.lo) + (-P).clamp(min=0) * td.hi
    logR = torch.log((1 + R).clamp(min=0.01))
    if smooth:
        q = torch.sigmoid((adverse - CFG["liq"]) / TRAIN["liq_temp"])
        G = (1 - q) * logR + q * math.log(0.01)
    else:
        G = torch.where(adverse >= CFG["liq"], torch.full_like(logR, math.log(0.01)), logR)
    m = td.m[role]
    yrs = float(td.yrs[role - 1])
    Gr = G[:, m]
    gr = Gr.sum(dim=1) / yrs
    Pm = P[:, m].mean(dim=1, keepdim=True)
    Rb = Pm * td.r[m] - td.fund * td.dd[m] * Pm.clamp(min=0)
    hb = torch.log((1 + Rb).clamp(min=0.01)).sum(dim=1) / yrs
    C = torch.nn.functional.pad(torch.cumsum(Gr, dim=1), (1, 0))
    dds = (torch.cummax(C, dim=1).values - C).max(dim=1).values
    pen = (dds - td.ddh[role]).clamp(min=0)
    sc = gr - torch.maximum(hb, torch.full_like(hb, td.h1[role])) - CFG["margin"] - CFG["dd_cost"] * pen
    return sc, pen


def train_form(d: dict, form: str, seed: int, device, hp: dict | None = None) -> tuple[np.ndarray, dict]:
    """12 networks of one form on one asset, Adam climbing the worse of the train and validation fair scores (the evolution's
    objective). d must already hold the form's inputs (set_dataset for the *_set forms). Returns their exact positions (T x E) and
    the training record (with the linear forms' weights, which are evolved strategies)."""
    global TRAIN
    saved = TRAIN
    TRAIN = {**TRAIN, **FORMS[form].get("hp", {}), **(hp or {})}
    try:
        return _train_form(d, form, seed, device)
    finally:
        TRAIN = saved


def _train_form(d: dict, form: str, seed: int, device) -> tuple[np.ndarray, dict]:
    torch = _torch()
    spec = FORMS[form]
    proj = None
    mu = pcs = None
    if spec.get("pca"):
        mu, pcs = pca_projection(d["Z"], d["role"], spec["pca"])
        if spec.get("pca_train"):
            d, proj = {**d, "Z": d["Z"] - mu}, pcs                          # the layer starts at the PCA and trains with the rest
        else:
            d = {**d, "Z": (d["Z"] - mu) @ pcs}                             # fixed PCA layer: the network reads the k components
    E, F = TRAIN["members"], (proj.shape[1] if proj is not None else d["Z"].shape[1])
    rng = np.random.default_rng(seed)
    masks = np.ones((E, F), np.float32)
    if spec["k"]:
        masks[:] = 0
        for e in range(E):
            masks[e, rng.choice(F, size=min(spec["k"], F), replace=False)] = 1
    td = TorchData(d, device)
    hidden = TRAIN.get("hidden", spec["hidden"]) if spec["hidden"] else 0
    net = Ensemble(F, E, hidden, torch.as_tensor(masks), device, seed, proj=proj)
    opt = torch.optim.AdamW(net.params(), lr=TRAIN["lr"], weight_decay=TRAIN["weight_decay"])
    best = torch.full((E,), -float("inf"), device=device)
    best_step = torch.zeros(E, dtype=torch.long, device=device)
    snap = net.snapshot()
    for step in range(TRAIN["steps"] + 1):
        if step % TRAIN["eval_every"] == 0:
            with torch.no_grad():
                P = net.positions(td.Z, td.lev, train=False)
                crit = None
                for role in (1, 2):
                    sc, pen = torch_fair(td, P, role, smooth=False)
                    v = sc - 10 * (pen - CFG["dd_tol"]).clamp(min=0)
                    crit = v if crit is None else torch.minimum(crit, v)
                better = crit > best
                if better.any():
                    new = net.snapshot()
                    for n in snap:
                        snap[n][better] = new[n][better]
                    best = torch.where(better, crit, best)
                    best_step = torch.where(better, torch.full_like(best_step, step), best_step)
        if step == TRAIN["steps"]:
            break
        P = net.positions(td.Z, td.lev, train=True)
        sc = torch.minimum(torch_fair(td, P, 1, smooth=True)[0], torch_fair(td, P, 2, smooth=True)[0])
        loss = -sc.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    net.restore_rows(snap, torch.ones(E, dtype=torch.bool, device=device))
    P = net.exact(td.Z, td.lev)
    th, gain, al = (v.detach().double().cpu().numpy() for v in net.settings())
    rec = {"best_step": best_step.cpu().numpy(), "crit": best.cpu().numpy(), "inputs": masks.sum(axis=1).astype(int),
           "dead_band": th, "gain": gain, "smoothing": al}
    if hidden == 0 and not spec.get("pca"):
        w, b = net.linear_weights()
        rec["weights"] = w.detach().double().cpu().numpy()
        rec["bias"] = b.detach().double().cpu().numpy()
    rec["layers"] = net_layers(net, mu, pcs)
    return P, rec


def net_layers(net: "Ensemble", mu=None, pcs=None) -> dict:
    """Every network's own layers on the columns of the Z it was given (before any PCA layer), float64, with the input mask, the
    1 / sqrt(inputs) of the linear form and the PCA layer folded into the first layer, so that
        hidden > 0:  raw = GELU(Z @ W1[e] + b1[e]) @ W2[e] + b[e]
        hidden = 0:  raw = Z @ w[e] + bias[e]
    give the same raw scores as the network (up to float32). Used to write a network as a strategy file (retrain_nn.py)."""
    torch = _torch()
    with torch.no_grad():
        p = {k: v.detach().double().cpu().numpy() for k, v in net.p.items()}
        mask = net.mask.double().cpu().numpy()
        k = net.k.double().cpu().numpy()
        if "Wp" in p:
            proj = p["Wp"]                                                  # (E, F, K): each network's own trained layer
        elif pcs is not None:
            proj = np.repeat(pcs[None], net.E, axis=0)
        else:
            proj = None
        if net.H > 0:
            W1 = p["W1"] * mask[:, :, None]                                 # (E, K, H) on the network's inputs
            b1 = p["b1"].copy()
            if proj is not None:
                b1 = b1 - np.einsum("f,efk,ekh->eh", mu, proj, W1)
                W1 = np.einsum("efk,ekh->efh", proj, W1)
            return {"hidden": True, "W1": W1, "b1": b1, "W2": p["W2"], "b": p["b"]}
        w, b = (v.detach().double().cpu().numpy() for v in net.linear_weights())
        return _lin_layers(w, b, k, mu, proj)


def _lin_layers(w, b, k, mu, proj) -> dict:
    """raw = X . w / sqrt(k) + b on the network's inputs X, written on the columns of Z (X = (Z - mu) @ proj when there is a PCA
    layer)."""
    w = w / np.sqrt(k)[:, None]
    if proj is not None:
        b = b - np.einsum("f,efk,ek->e", mu, proj, w)
        w = np.einsum("efk,ek->ef", proj, w)
    return {"hidden": False, "w": w, "bias": b}


def record(d: dict, P: np.ndarray) -> dict:
    """The strategy file's record (stats) of positions P on each year set, as scripts/research/evo/report_evo_assets.py computes it:
    % a year growth, 1x hold, a constant position of the same average size, largest falls, long / short / flat %, average size,
    side changes a year."""
    P = np.ravel(P)
    G = returns_pos(d, P[:, None])[:, 0]
    H = np.log(np.maximum(1 + d["r"], 0.01))
    dd = lambda c: 100 * (np.exp(-(np.maximum.accumulate(np.concatenate([[0.0], c])) - np.concatenate([[0.0], c])).max()) - 1)  # noqa: E731
    out = {}
    for i, name in enumerate(("train", "validation", "test")):
        m = d["role"] == i + 1
        yrs = d["yrs"][i]
        pos, r = P[m], d["r"][m]
        sgn = np.sign(pos)
        pm = pos.mean()
        same = np.log(np.maximum(1 + pm * r - d["fund"] * d["dd"][m] * max(pm, 0), 0.01))
        out[name] = {k: round(float(v), 2) for k, v in dict(
            growth=100 * (np.exp(G[m].sum() / yrs) - 1), hold=100 * (np.exp(H[m].sum() / yrs) - 1),
            same_size_hold=100 * (np.exp(same.sum() / yrs) - 1), drawdown=dd(np.cumsum(G[m])), hold_drawdown=dd(np.cumsum(H[m])),
            long_pct=100 * (sgn > 0).mean(), short_pct=100 * (sgn < 0).mean(), flat_pct=100 * (sgn == 0).mean(),
            avg_size=np.abs(pos).mean(), flips_per_year=(np.diff(sgn) != 0).sum() / yrs).items()}
    return out


# ----------------------------------------------------------------------------------------------------------------------------------
# The evolved strategies to compare with
# ----------------------------------------------------------------------------------------------------------------------------------

def live_positions(asset: str, d: dict) -> np.ndarray | None:
    """Positions of the strategy the app trades now (models/evo/<ASSET>.json) on the dataset's days, by the app's own engine."""
    from core import evo_inputs, evo_strategy
    strat = evo_strategy.load_strategy(asset)
    if not strat:
        return None
    try:
        frame, _px = evo_inputs.feature_frame(asset, feat_dir=WORK_EVO / "features")
        pos = evo_strategy.positions(strat, frame)["position"]
        P = pos.reindex(d["dates"]).to_numpy(float)
        if np.isnan(P).any():
            print(f"  {asset}: live positions missing on {int(np.isnan(P).sum())} dataset days (set to 0)")
            P = np.nan_to_num(P)
        return P
    except Exception as e:                                                  # noqa: BLE001 - the comparison is optional
        print(f"  {asset}: live strategy not scored ({type(e).__name__}: {e})")
        return None


# ----------------------------------------------------------------------------------------------------------------------------------
# Scorer check against MATLAB
# ----------------------------------------------------------------------------------------------------------------------------------

def check_scorer(verbose: bool = True) -> float:
    """Score the daily positions evo_choose.m wrote for its pick (runs/choose_<ASSET>_daily.csv) and compare with the scores it
    wrote (runs/choose_<ASSET>.csv). Returns the largest absolute difference; raises when nothing could be checked."""
    worst, n = 0.0, 0
    for f in sorted(RUNS.glob("choose_*_daily.csv")):
        asset = f.name[len("choose_"):-len("_daily.csv")]
        if not (DATA / f"{asset}_evo.mat").exists() or not (RUNS / f"choose_{asset}.csv").exists():
            continue
        daily = pd.read_csv(f)
        cands = pd.read_csv(RUNS / f"choose_{asset}.csv")
        D = prepare({a: load_dataset(a) for a in {asset, "BTC"}})
        d = D[asset]
        # the daily file holds its own returns / roles; the dataset may be newer, so score on the daily file's days only
        idx = pd.Series(np.arange(len(d["dates"])), index=d["dates"])
        rows = idx.reindex(daily["date"].astype(str)).to_numpy()
        if np.isnan(rows).any():
            continue
        rows = rows.astype(int)
        dd = {k: (v[rows] if isinstance(v, np.ndarray) and v.ndim == 1 and len(v) == len(d["dates"]) else v) for k, v in d.items()}
        dd["r"] = daily["asset_return"].to_numpy(float)
        dd["role"] = daily["role"].to_numpy(int)
        dd["dd"] = daily["calendar_days"].to_numpy(float)
        dd["yrs"] = np.array([dd["dd"][dd["role"] == k].sum() / 365.25 for k in (1, 2, 3)])
        if not np.allclose(dd["r"], d["r"][rows], atol=1e-9):
            if verbose:
                print(f"  {asset}: prices changed since evo_choose.m ran; skipped")
            continue
        P = daily["position"].to_numpy(float)
        G = returns_pos(dd, P)[:, 0]
        s = fair_scores(dd, P)
        row = None                                  # which candidate the daily file holds: the one whose growth matches
        for _, c in cands.iterrows():
            if abs(math.expm1(s["g"][0, 0]) * 100 - c["growth_train"]) < 1e-6 * max(1, abs(c["growth_train"])):
                row = c
        if row is None:
            if verbose:
                print(f"  {asset}: no candidate of choose_{asset}.csv matches the daily file's train growth")
            continue
        diffs = [abs(G - daily["log_growth"].to_numpy(float)).max()]
        for i, r in enumerate(("train", "validation", "test")):
            diffs.append(abs(s["sc"][i, 0] - row[f"score_{r}"]))
            diffs.append(abs(math.expm1(s["g"][i, 0]) * 100 - row[f"growth_{r}"]) / 100)
            diffs.append(abs(s["pen"][i, 0] - row[f"deeper_fall_{r}"]))
        worst = max(worst, max(diffs))
        n += 1
        if verbose:
            print(f"  {asset} ({row['candidate']}): largest difference to MATLAB {max(diffs):.2e}")
    if n == 0:
        raise RuntimeError("no evo_choose.m output matches today's datasets: nothing to check the scorer against")
    return worst


# ----------------------------------------------------------------------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------------------------------------------------------------------

def outcome_years(d: dict) -> np.ndarray:
    """Calendar year of the day each row's outcome lands on (row t holds t -> t+1; its role is t+1's year's)."""
    y = pd.to_datetime(pd.Series(d["dates"])).dt.year.to_numpy()
    return np.concatenate([y[1:], y[-1:]])


def score_rows(asset: str, form: str, name: str, d: dict, P: np.ndarray, extra: dict | None = None) -> list[dict]:
    P = np.atleast_2d(P.T).T
    s = fair_scores(d, P)
    G = returns_pos(d, P)
    H = np.log(np.maximum(1 + d["r"], 0.01))
    yr = outcome_years(d)
    yrs_all = float(np.sum(d["yrs"]))
    test = d["role"] == 3
    rows = []
    for j in range(P.shape[1]):
        row = {"asset": asset, "form": form, "network": name if P.shape[1] == 1 else f"{name}{j + 1}",
               "passes": bool(s["passes"][j]), "passes_train_val": bool(s["passes_tv"][j]),
               "worst_score": float(s["sc"][:, j].min()), "worst_score_train_val": float(s["sc"][:2, j].min())}
        for i, r in enumerate(("train", "validation", "test")):
            row[f"score_{r}"] = float(s["sc"][i, j])
            row[f"growth_{r}"] = float(math.expm1(s["g"][i, j]) * 100)
            row[f"hold_{r}"] = float(math.expm1(s["hold"][i, j]) * 100)
            row[f"drawdown_{r}"] = float(math.expm1(-s["dd"][i, j]) * 100)
            row[f"deeper_fall_{r}"] = float(s["pen"][i, j])
        row["growth_all"] = float(math.expm1(G[:, j].sum() / yrs_all) * 100)
        row["hold_all"] = float(math.expm1(H.sum() / yrs_all) * 100)
        by = pd.DataFrame({"y": yr[test], "g": G[test, j], "h": H[test]}).groupby("y").sum()
        row["test_years"] = len(by)
        row["test_years_beating_hold"] = int((by.g > by.h).sum())
        sg = np.sign(P[test, j])
        row["test_long_pct"] = float((sg > 0).mean() * 100)
        row["test_short_pct"] = float((sg < 0).mean() * 100)
        row["test_flat_pct"] = float((sg == 0).mean() * 100)
        row["test_avg_size"] = float(s["avg_size"][2, j])
        for k, v in (extra or {}).items():
            if isinstance(v, np.ndarray):
                if v.ndim == 1 and len(v) == P.shape[1]:
                    row[k] = v[j]
            else:
                row[k] = v
        rows.append(row)
    return rows


def candidates(asset: str, form: str, d: dict, P: np.ndarray, rec: dict) -> tuple[list[dict], dict]:
    """evo_choose.m's candidates of one form: every network, the best single one by its worse of train and validation, the
    average position of the networks passing train and validation, the average of all. Returns the rows and their positions."""
    s = fair_scores(d, P)
    rows = score_rows(asset, form, "net", d, P, rec)
    pos = {"net": P}
    crit = s["sc"][:2].min(axis=0) - 10 * np.maximum(0, s["pen"][:2] - CFG["dd_tol"]).max(axis=0)
    j = int(np.argmax(crit))
    rows += score_rows(asset, form, "best_tv", d, P[:, [j]], {"members": 1, "net_index": j + 1})
    pos["best_tv"] = P[:, j]
    tv = s["passes_tv"]
    if tv.any():
        pos["avg_pass_train_val"] = P[:, tv].mean(axis=1)
        rows += score_rows(asset, form, "avg_pass_train_val", d, pos["avg_pass_train_val"], {"members": int(tv.sum())})
    pos["avg_all"] = P.mean(axis=1)
    rows += score_rows(asset, form, "avg_all", d, pos["avg_all"], {"members": P.shape[1]})
    return rows, pos


def run(assets: list[str], forms: list[str], seed: int, device_name: str | None, out_name: str = "scores_v4.csv",
        hp: dict | None = None, live: bool = True) -> pd.DataFrame:
    torch = _torch()
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    OUT.mkdir(parents=True, exist_ok=True)
    pos_dir = OUT / f"pos_{Path(out_name).stem}"
    pos_dir.mkdir(exist_ok=True)
    print(f"device {device}; assets {len(assets)}; forms {forms}; seed {seed}; settings {json.dumps(TRAIN)}", flush=True)
    D = prepare({a: load_dataset(a) for a in sorted(set(assets) | {"BTC"})})
    rows: list[dict] = []
    t0 = time.time()
    for ai, asset in enumerate(assets):
        d = D[asset]
        print(f"[{ai + 1}/{len(assets)}] {asset}: {d['Z'].shape[0]} days x {d['Z'].shape[1]} inputs, leverage factor {d['lev']:.3f}, "
              f"years {d['yrs'][0]:.1f} / {d['yrs'][1]:.1f} / {d['yrs'][2]:.1f}, evolution input set {evo_set(asset)['set']}", flush=True)
        save = {"dates": np.array(d["dates"]), "role": d["role"], "r": d["r"], "lev": d["lev"]}
        lp = live_positions(asset, d) if live else None
        if lp is not None:
            rows += score_rows(asset, "evo_live", "live", d, lp)
            save["evo_live"] = lp
        for fi, form in enumerate(forms):
            ts = time.time()
            dd = set_dataset(asset, d) if FORMS[form].get("set") else d
            P, rec = train_form(dd, form, seed + 1000 * fi + 17 * ai, device, hp=hp)
            new, pos = candidates(asset, form, d, P, rec)
            for r in new:
                r["inputs_available"] = dd["Z"].shape[1]
                r["input_set"] = dd.get("set", "all")
            rows += new
            for k, v in pos.items():
                save[f"{form}__{k}"] = v.astype(np.float32)
            if "weights" in rec:                                           # linear forms: the evolved strategies they are
                save[f"{form}__weights"] = rec["weights"]
                save[f"{form}__bias"] = rec["bias"]
                save[f"{form}__names"] = np.array(dd["names"])
            for k in ("dead_band", "gain", "smoothing"):
                save[f"{form}__{k}"] = rec[k]
            df = pd.DataFrame(new)
            nets = df[df["network"].str.startswith("net")]
            a_all = df[df["network"] == "avg_all"].iloc[0]
            print(f"   {form:12s} {time.time() - ts:5.1f}s  pass {int(nets['passes'].sum()):2d}/{len(nets)}  "
                  f"train+val {int(nets['passes_train_val'].sum()):2d}  avg_all {'PASS' if a_all['passes'] else 'fail'} "
                  f"test {a_all['growth_test']:+7.1f}%/yr vs hold {a_all['hold_test']:+7.1f}  flat {a_all['test_flat_pct']:4.1f}%",
                  flush=True)
        np.savez_compressed(pos_dir / f"{asset}.npz", **save)
        pd.DataFrame(rows).to_csv(OUT / out_name, index=False)           # after every asset: a stopped run keeps what it did
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("assets", nargs="*", help="default: every asset with a dataset")
    ap.add_argument("--forms", nargs="*", default=list(FORMS), choices=list(FORMS))
    ap.add_argument("--seed", type=int, default=261210)
    ap.add_argument("--device", default=None)
    ap.add_argument("--check", action="store_true", help="check the scorer against MATLAB and stop")
    ap.add_argument("--steps", type=int, default=None, help="Adam steps (0: the untrained networks)")
    ap.add_argument("--out", default="scores_v4.csv", help="file name in scripts/research/_work/nn")
    ap.add_argument("--no-live", action="store_true", help="do not score the live strategies")
    args = ap.parse_args(argv)
    try:
        print(f"scorer check against evo_choose.m: largest difference {check_scorer():.2e}", flush=True)
    except RuntimeError as e:
        if args.check:
            raise
        print(f"scorer check skipped: {e}", flush=True)
    if args.check:
        return
    assets = [a.upper() for a in args.assets] or all_assets()
    hp = {"steps": args.steps} if args.steps is not None else None
    run(assets, args.forms, args.seed, args.device, args.out, hp, not args.no_live)


if __name__ == "__main__":
    main()
