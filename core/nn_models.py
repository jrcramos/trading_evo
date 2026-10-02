"""
Network definitions for the pretrained global model (research, see scripts/research/global_nn/).

One shared network for every series: it sees the last 256 daily log returns of an asset (value-only, like TimesFM), normalises
the window the way TimesFM's RevIN does, and outputs P(the asset rises over the next 21 bars). The same definitions are used for
training (scripts/research/global_nn/train_eval.py) and for inference (core/nn_engine.py), so a saved state_dict loads in both.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

T = 256            # context window, in daily bars
H = 21             # horizon, in bars


def prep(x: torch.Tensor):
    """(B,T) log returns -> (B,T,2) RevIN-normalised [return, cumulative path] and a (B,3) scale vector
    [ln annualised vol, ln(recent 21-bar vol / window vol), trend t-stat]: what the normalisation removes."""
    mu = x.mean(1, keepdim=True)
    sd = x.std(1, keepdim=True).clamp_min(1e-6)
    z = (x - mu) / sd
    c = z.cumsum(1)
    c = (c - c.mean(1, keepdim=True)) / c.std(1, keepdim=True).clamp_min(1e-6)
    s = torch.stack([torch.log(sd[:, 0] * math.sqrt(252)),
                     torch.log(x[:, -21:].std(1).clamp_min(1e-6) / sd[:, 0]),
                     mu[:, 0] / sd[:, 0] * math.sqrt(x.shape[1])], 1).clamp(-6, 6)
    return torch.stack([z, c], 2), s


class GRUNet(nn.Module):
    """The recurrent policy of the user's notebook (2-layer GRU, hidden 64) with a binary head."""

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.gru = nn.GRU(2, hidden, 2, batch_first=True, dropout=0.2)
        self.scale = nn.Sequential(nn.Linear(3, 8), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(hidden + 8, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, x, s):
        o, _ = self.gru(x)
        return self.head(torch.cat([o[:, -1], self.scale(s)], 1)).squeeze(1)


class PatchTransformer(nn.Module):
    """TimesFM-flavoured: 16-bar patches of the window are tokens of a small pre-norm transformer encoder."""

    def __init__(self, d: int = 64, patch: int = 16, layers: int = 3, heads: int = 4):
        super().__init__()
        self.patch = patch
        self.embed = nn.Linear(2 * patch, d)
        self.pos = nn.Parameter(torch.zeros(1, T // patch, d))
        nn.init.normal_(self.pos, std=0.02)
        enc = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.1, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(enc, layers)
        self.scale = nn.Sequential(nn.Linear(3, 8), nn.SiLU())
        self.head = nn.Sequential(nn.LayerNorm(d + 8), nn.Linear(d + 8, 64), nn.SiLU(), nn.Dropout(0.1), nn.Linear(64, 1))

    def forward(self, x, s):
        B = x.shape[0]
        tok = self.embed(x.reshape(B, T // self.patch, self.patch * 2)) + self.pos
        h = self.enc(tok).mean(1)
        return self.head(torch.cat([h, self.scale(s)], 1)).squeeze(1)


def build(kind: str) -> nn.Module:
    if kind == "gru":
        return GRUNet()
    if kind == "transformer":
        return PatchTransformer()
    raise ValueError(f"unknown network kind {kind!r}")
