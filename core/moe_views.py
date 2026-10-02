"""
Analog retrieval for the mixture of experts: for each query bar, the best-matching past bars under three views
(price shape, indicator windows, global-market context), merged into one candidate list, plus the per-pair features the
trust network uses.

Causal by construction: a candidate j must have its whole 21-bar outcome known at the query bar t (j <= t - 21), candidates are
at least SEP bars apart inside a view, and a pair feature only reads bars <= t. A pair feature never contains the candidate's
OUTCOME: the trust network learns how a MATCH looks when it is informative, not which outcomes to like.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from core.moe_data import HORIZON, MIN_LIBRARY, SEP, Panel, view_descriptors

VIEWS = ("v1", "v2", "v3")
M_PER_VIEW = 40           # best blocks kept per view
C_MAX = 64                # candidates kept per query after merging the views
MERGE_GAP = 5             # candidates of different views closer than this many bars are the same episode
PAIR_FEATURES = [
    "rho_v1", "rho_v2", "rho_v3", "miss_v3", "rank_v1", "rank_v2", "rank_v3",
    "gap_v1", "gap_v2", "gap_v3", "z_v1", "z_v2", "z_v3",
    "log_age", "d_apct", "abs_d_apct", "d_gpct", "abs_d_gpct", "log_vol_ratio", "same_regime", "trend_agree", "d_mom21",
    "n_views",
]


@dataclass
class Candidates:
    asset: str
    q_idx: np.ndarray            # [nq] bar index of each query
    c_idx: np.ndarray            # [nq, C] candidate bar index, -1 padded
    rho: np.ndarray              # [nq, C, 3] similarity under each view (NaN where the candidate has no value in that view)
    rank: np.ndarray             # [nq, C, 3] rank inside the view's own list (M+1 if not retrieved there)
    pair: np.ndarray             # [nq, C, F] pair features (PAIR_FEATURES)


def eligible_queries(p: Panel, lo: int = 0, hi: Optional[int] = None, stride: int = 1) -> np.ndarray:
    """Bars usable as queries: all three views valid, and at least MIN_LIBRARY past bars whose outcome is known."""
    ok = p.valid_v1 & p.valid_v2 & p.valid_v3
    lib_count = np.cumsum(p.valid_v1 & p.valid_v2)                 # bars with a usable window
    n = p.n
    idx = np.arange(n)
    known = np.zeros(n, int)
    known[HORIZON:] = lib_count[: n - HORIZON]                     # eligible library bars j <= t - 21
    ok &= known >= MIN_LIBRARY
    sel = idx[ok]
    sel = sel[(sel >= lo) & (sel < (hi if hi is not None else n))]
    return sel[::stride] if stride > 1 else sel


def _view_topk(Q: np.ndarray, L: np.ndarray, valid: np.ndarray, q_idx: np.ndarray, m: int = M_PER_VIEW, sep: int = SEP,
               batch: int = 96) -> Tuple[np.ndarray, np.ndarray]:
    """Per query the m best library bars with no two closer than `sep` bars (best bar of each sep-sized block), outcome known."""
    N = L.shape[0]
    nb = -(-N // sep)
    pad = nb * sep - N
    out_idx = np.full((len(q_idx), m), -1, dtype=np.int32)
    out_rho = np.full((len(q_idx), m), np.nan, dtype=np.float32)
    cols = np.arange(N)
    for b0 in range(0, len(q_idx), batch):
        qb = q_idx[b0:b0 + batch]
        S = Q[qb] @ L.T                                             # [B, N]
        S[:, ~valid] = -np.inf
        S[cols[None, :] > (qb[:, None] - HORIZON)] = -np.inf        # outcome must be known at the query bar
        Sp = np.pad(S, ((0, 0), (0, pad)), constant_values=-np.inf).reshape(len(qb), nb, sep)
        arg = Sp.argmax(2)
        best = np.take_along_axis(Sp, arg[:, :, None], 2)[:, :, 0]    # [B, nb]
        kk = min(m, nb)
        top = np.argpartition(-best, kk - 1, axis=1)[:, :kk]
        tv = np.take_along_axis(best, top, 1)
        order = np.argsort(-tv, axis=1)
        top = np.take_along_axis(top, order, 1)
        tv = np.take_along_axis(tv, order, 1)
        bar = top * sep + np.take_along_axis(arg, top, 1)
        good = np.isfinite(tv)
        out_idx[b0:b0 + len(qb), :kk] = np.where(good, bar, -1)
        out_rho[b0:b0 + len(qb), :kk] = np.where(good, tv, np.nan)
    return out_idx, out_rho


def retrieve(p: Panel, q_idx: np.ndarray, views: Optional[Dict] = None) -> Candidates:
    """Merge the three views' candidates for every query and compute the pair features."""
    views = views or view_descriptors(p)
    nq = len(q_idx)
    per_idx, per_rho = {}, {}
    for v in VIEWS:
        Q, L, valid = views[v]
        per_idx[v], per_rho[v] = _view_topk(Q, L, valid, q_idx)

    C = C_MAX
    c_idx = np.full((nq, C), -1, dtype=np.int32)
    rho = np.full((nq, C, 3), np.nan, dtype=np.float32)
    rank = np.full((nq, C, 3), M_PER_VIEW + 1, dtype=np.int16)
    for i in range(nq):
        cand, prio = [], []
        rk = {}
        for vi, v in enumerate(VIEWS):
            for r, j in enumerate(per_idx[v][i]):
                if j < 0:
                    continue
                cand.append(int(j)); prio.append(r)
                rk[(int(j), vi)] = r
        if not cand:
            continue
        cand = np.asarray(cand); prio = np.asarray(prio)
        order = np.argsort(prio, kind="stable")
        cand, prio = cand[order], prio[order]
        keep: List[int] = []
        for j in cand:
            if all(abs(j - k) >= MERGE_GAP for k in keep):
                keep.append(int(j))
                if len(keep) == C:
                    break
        keep_a = np.asarray(keep)
        c_idx[i, :len(keep_a)] = keep_a
        for k, j in enumerate(keep_a):
            for vi in range(3):
                rank[i, k, vi] = rk.get((int(j), vi), M_PER_VIEW + 1)
    # similarity of every kept candidate under every view
    for vi, v in enumerate(VIEWS):
        Q, L, valid = views[v]
        for b0 in range(0, nq, 256):
            sl = slice(b0, min(nq, b0 + 256))
            ci = c_idx[sl]
            ok = ci >= 0
            Lc = L[np.where(ok, ci, 0)]                              # [B, C, D]
            r = np.einsum("bd,bcd->bc", Q[q_idx[sl]], Lc)
            r = np.where(ok & valid[np.where(ok, ci, 0)], r, np.nan)
            rho[sl, :, vi] = r
    pair = pair_features(p, q_idx, c_idx, rho, rank)
    return Candidates(p.asset, q_idx.astype(np.int32), c_idx, rho, rank, pair)


def _tercile(x: np.ndarray) -> np.ndarray:
    return np.where(x < 1 / 3, 0, np.where(x >= 2 / 3, 2, 1))


def pair_features(p: Panel, q_idx: np.ndarray, c_idx: np.ndarray, rho: np.ndarray, rank: np.ndarray) -> np.ndarray:
    nq, C = c_idx.shape
    ok = c_idx >= 0
    cj = np.where(ok, c_idx, 0)
    t = q_idx[:, None]
    F = np.zeros((nq, C, len(PAIR_FEATURES)), dtype=np.float32)
    ix = {n: i for i, n in enumerate(PAIR_FEATURES)}
    qn = {n: i for i, n in enumerate(p.qnames)}
    for vi, v in enumerate(VIEWS):
        r = rho[:, :, vi]
        fill = np.nanmin(np.where(ok, r, np.nan), axis=1, keepdims=True)
        fill = np.where(np.isfinite(fill), fill, 0.0)
        r0 = np.where(np.isfinite(r), r, fill)
        F[:, :, ix[f"rho_{v}"]] = r0
        F[:, :, ix[f"rank_{v}"]] = rank[:, :, vi] / float(M_PER_VIEW + 1)
        best = np.nanmax(np.where(ok, r0, np.nan), axis=1, keepdims=True)
        F[:, :, ix[f"gap_{v}"]] = r0 - best
        mu = np.nanmean(np.where(ok, r0, np.nan), axis=1, keepdims=True)
        sd = np.nanstd(np.where(ok, r0, np.nan), axis=1, keepdims=True) + 1e-6
        F[:, :, ix[f"z_{v}"]] = (r0 - mu) / sd
        if v == "v3":
            F[:, :, ix["miss_v3"]] = (~np.isfinite(r)).astype(np.float32)
    F[:, :, ix["log_age"]] = np.log1p((t - cj) / 252.0)
    ap, gp = p.asset_pct, p.global_pct
    da = np.nan_to_num(ap[cj] - ap[t], nan=0.0)
    dg = np.nan_to_num(gp[cj] - gp[t], nan=0.0)
    F[:, :, ix["d_apct"]], F[:, :, ix["abs_d_apct"]] = da, np.abs(da)
    F[:, :, ix["d_gpct"]], F[:, :, ix["abs_d_gpct"]] = dg, np.abs(dg)
    F[:, :, ix["log_vol_ratio"]] = np.clip(np.log(p.s[t] / p.s[cj]), -2, 2)
    F[:, :, ix["same_regime"]] = (_tercile(np.nan_to_num(ap[cj], nan=0.5)) == _tercile(np.nan_to_num(ap[t], nan=0.5))).astype(np.float32)
    e200 = p.qfeat[:, qn["ema200"]]
    F[:, :, ix["trend_agree"]] = (np.sign(np.nan_to_num(e200[cj])) == np.sign(np.nan_to_num(e200[t]))).astype(np.float32)
    m21 = p.qfeat[:, qn["mom21"]]
    F[:, :, ix["d_mom21"]] = np.clip(np.nan_to_num(m21[cj]) - np.nan_to_num(m21[t]), -6, 6)
    F[:, :, ix["n_views"]] = (rank < M_PER_VIEW + 1).sum(2)
    F[~ok] = 0.0
    return F
