# Lane A (exotic ideas round, 2026-10-02) shared helpers: loads the frozen MoE research dataset and caches the walk-forward mixture curves.
# Read-only on shipped files; outputs to scripts/research/_work/exotic/ (git-ignored). CPU only, <= 6 threads.
import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "6"
os.environ["CUDA_VISIBLE_DEVICES"] = ""      # lane A is CPU only (lane B owns the GPU)
import sys, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts" / "research" / "moe"))
import numpy as np
from core import moe_data as md, moe_models as mm
from walk_forward import Data, EXPERTS, WORK, load_eq
from evaluate import make_sets, walk_gate
from moe_eval import pinball_np, coverage, TAUS

OUT = ROOT / "scripts" / "research" / "_work" / "exotic"
OUT.mkdir(parents=True, exist_ok=True)
HALVES = {"2016-2020": (2016, 2020), "2021-2026": (2021, 2026)}
L2 = 0.03


def get_data():
    d = Data(WORK / "ds_pool.npz")
    return d


def cached_curves(d=None, years=range(2009, 2027)):
    """Mixture of experts (frozen design: all experts, l2 0.03, half-life 3y), A2_own (plain KNN band), V_g, for dev + confirmation years."""
    p = OUT / "curves.npz"
    if p.exists():
        z = np.load(p, allow_pickle=True)
        return {k: z[k] for k in z.files}
    d = d or get_data()
    EQ = load_eq("full", d)
    avail = [e for i, e in enumerate(EXPERTS) if np.isfinite(EQ[:, i]).any()]
    moe, w = walk_gate(d, EQ, list(years), make_sets(avail)["MoE (all experts)"], l2=L2)
    z = np.load(WORK / "eq_full_own_A.npz", allow_pickle=True)
    knn = z["EQ"][:, list(z["experts"]).index("A2")]
    vg = EQ[:, EXPERTS.index("V_g")]
    np.savez_compressed(p, moe=moe, knn=knn, vg=vg)
    return dict(moe=moe, knn=knn, vg=vg)


def block_ci(vals_fn, dates, n=1000, block=21, seed=0):
    """Generic circular-ish block bootstrap over calendar blocks: vals_fn(idx)->scalar."""
    rng = np.random.default_rng(seed)
    blocks = dates.astype("datetime64[D]").astype(int) // block
    ub = np.unique(blocks)
    idx = {u: np.where(blocks == u)[0] for u in ub}
    out = np.empty(n)
    for i in range(n):
        ii = np.concatenate([idx[u] for u in rng.choice(ub, len(ub))])
        out[i] = vals_fn(ii)
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))
