# Research script (2026-10-02 mixture-of-experts study): scoring helpers (pinball/CRPS, coverage, block bootstrap) and gate walk-forward
import sys, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
from core import moe_models as mm

TAUS = mm.TAUS


def pinball_np(Qc, y):
    """Qc [n, H, T], y [n, H] -> [n, H] mean pinball over the tau grid."""
    e = y[:, :, None] - Qc
    t = TAUS[None, None, :]
    return np.maximum(t * e, (t - 1) * e).mean(2)


def coverage(Qc, y, lo=0.05, hi=0.95):
    il, ih = int(round(lo / 0.05)) - 1, int(round(hi / 0.05)) - 1
    return ((y >= Qc[:, :, il]) & (y <= Qc[:, :, ih])).mean(0)


def width(Qc, lo=0.05, hi=0.95):
    il, ih = int(round(lo / 0.05)) - 1, int(round(hi / 0.05)) - 1
    return (Qc[:, :, ih] - Qc[:, :, il]).mean(0)


def block_bootstrap_rel(loss_a, loss_b, dates, n=1000, block=21, seed=0):
    """Relative gain of a vs b: 1 - mean(a)/mean(b), with a circular block bootstrap over `block`-day blocks of calendar time."""
    rng = np.random.default_rng(seed)
    ordn = dates.astype("datetime64[D]").astype(int)
    blocks = ordn // block
    ub = np.unique(blocks)
    idx = {u: np.where(blocks == u)[0] for u in ub}
    out = []
    for _ in range(n):
        pick = rng.choice(ub, len(ub))
        ii = np.concatenate([idx[u] for u in pick])
        out.append(1 - loss_a[ii].mean() / loss_b[ii].mean())
    out = np.array(out)
    return 1 - loss_a.mean() / loss_b.mean(), np.percentile(out, 2.5), np.percentile(out, 97.5)
