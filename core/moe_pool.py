"""
Pooled analog library for the mixture of experts: an analog may come from ANY asset's history (outcomes are in vol-scaled z units,
so they are comparable), not only from the query asset's own past.

Why: the own-asset library is small (5-10 years for most assets, 21-day outcomes overlap), and in the development years the only
asset whose analog experts beat the volatility model was the S&P 500, which has three times more history than the others.

Causality: a library bar can be a candidate only if (1) it is at least KNOWN_DAYS calendar days older than the query bar and (2) its
21-bar outcome has finished: the date of its own bar t+21 is strictly before the query date. Rule (1) alone is not enough, because 21 bars
can span more than KNOWN_DAYS calendar days across exchange holidays and data gaps (every non-crypto asset), and most such outcomes end
exactly on the query date. Every pair feature reads bars <= the query bar only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from core.moe_data import HORIZON, SEP, Panel, view_descriptors
from core.moe_views import MERGE_GAP, PAIR_FEATURES, VIEWS, _tercile

M_OWN = 20                # best own-asset candidates per view
M_POOL = 20               # best other-asset candidates per view
C_POOL_MAX = 80
KNOWN_DAYS = 32
NEVER = np.datetime64("2262-01-01")      # outcome end date of a row whose outcome has not finished (or a padding row)
POOL_PAIR_FEATURES = PAIR_FEATURES + ["same_asset"]


@dataclass
class Library:
    assets: List[str]
    row_asset: np.ndarray          # [G] int8 index into assets (-1 for padding rows)
    row_bar: np.ndarray            # [G] bar index inside the asset (-1 padding)
    date: np.ndarray               # [G] datetime64[D]
    desc: Dict[str, Tuple[np.ndarray, np.ndarray]]   # view -> (query matrix, library matrix) [G, D]
    valid: np.ndarray              # [G, 3] view validity
    zpath: np.ndarray              # [G, 21]
    s: np.ndarray
    apct: np.ndarray
    gpct: np.ndarray
    mom21: np.ndarray
    ema200: np.ndarray
    seg: Dict[str, Tuple[int, int]]
    out_end: np.ndarray            # [G] datetime64[D] date of the row's bar t+HORIZON, where its outcome ends (NEVER if not finished)


def build_library(panels: Dict[str, Panel]) -> Library:
    assets = list(panels)
    blocks = {k: [] for k in ("asset", "bar", "date", "out_end", "zpath", "s", "apct", "gpct", "mom21", "ema200")}
    descs = {v: ([], []) for v in VIEWS}
    valids = []
    seg = {}
    pos = 0
    for ai, a in enumerate(assets):
        p = panels[a]
        n = p.n
        pad = (-n) % SEP
        views = view_descriptors(p)
        qn = {nm: i for i, nm in enumerate(p.qnames)}

        def padded(x, fill=0.0):
            x = np.asarray(x)
            if pad == 0:
                return x
            return np.concatenate([x, np.full((pad,) + x.shape[1:], fill, dtype=x.dtype)])

        blocks["asset"].append(np.r_[np.full(n, ai, np.int8), np.full(pad, -1, np.int8)])
        blocks["bar"].append(np.r_[np.arange(n, dtype=np.int32), np.full(pad, -1, np.int32)])
        dates = p.dates.values.astype("datetime64[D]")
        blocks["date"].append(np.r_[dates, np.full(pad, NEVER, "datetime64[D]")])
        out_end = np.full(n + pad, NEVER, "datetime64[D]")
        out_end[:max(n - HORIZON, 0)] = dates[HORIZON:]
        blocks["out_end"].append(out_end)
        blocks["zpath"].append(padded(p.zpath.astype(np.float32), np.nan))
        for key, arr in (("s", p.s), ("apct", p.asset_pct), ("gpct", p.global_pct), ("mom21", p.qfeat[:, qn["mom21"]]), ("ema200", p.qfeat[:, qn["ema200"]])):
            blocks[key].append(padded(arr.astype(np.float32), np.nan))
        vm = []
        for v in VIEWS:
            Qm, Lm, val = views[v]
            descs[v][0].append(padded(Qm))
            descs[v][1].append(padded(Lm))
            vm.append(padded(val.astype(bool), False))
        valids.append(np.column_stack(vm))
        seg[a] = (pos, pos + n)
        pos += n + pad
    cat = lambda k: np.concatenate(blocks[k])
    desc = {v: (np.concatenate(descs[v][0]), np.concatenate(descs[v][1])) for v in VIEWS}
    return Library(assets, cat("asset"), cat("bar"), cat("date"), desc, np.concatenate(valids), cat("zpath"), cat("s"), cat("apct"), cat("gpct"),
                   cat("mom21"), cat("ema200"), seg, cat("out_end"))


def _topk_blocks(S: np.ndarray, m: int, sep: int = SEP) -> Tuple[np.ndarray, np.ndarray]:
    """S [B, G] (G a multiple of sep, -inf where ineligible) -> best row of each sep-sized block, top-m blocks: (rows [B, m], sims [B, m])."""
    B, G = S.shape
    nb = G // sep
    Sp = S.reshape(B, nb, sep)
    arg = Sp.argmax(2)
    best = np.take_along_axis(Sp, arg[:, :, None], 2)[:, :, 0]
    kk = min(m, nb)
    top = np.argpartition(-best, kk - 1, axis=1)[:, :kk]
    tv = np.take_along_axis(best, top, 1)
    order = np.argsort(-tv, axis=1)
    top, tv = np.take_along_axis(top, order, 1), np.take_along_axis(tv, order, 1)
    rows = top * sep + np.take_along_axis(arg, top, 1)
    good = np.isfinite(tv)
    return np.where(good, rows, -1), np.where(good, tv, np.nan)


@dataclass
class PoolCandidates:
    q_row: np.ndarray            # [nq] global library row of each query
    c_row: np.ndarray            # [nq, C] global library row of each candidate (-1 padding)
    rho: np.ndarray              # [nq, C, 3]
    rank: np.ndarray             # [nq, C, 3]
    pair: np.ndarray             # [nq, C, F]


def retrieve_pooled(lib: Library, q_rows: np.ndarray, batch: int = 64) -> PoolCandidates:
    """Per query: the best own-asset and best other-asset analogs under each view (outcome finished), merged and de-duplicated."""
    nq = len(q_rows)
    C = C_POOL_MAX
    cand = [[] for _ in range(nq)]
    prio = [[] for _ in range(nq)]
    rankmap = [dict() for _ in range(nq)]
    cutoff_days = np.timedelta64(KNOWN_DAYS, "D")
    for vi, v in enumerate(VIEWS):
        Qm, Lm = lib.desc[v]
        for b0 in range(0, nq, batch):
            qb = q_rows[b0:b0 + batch]
            S = Qm[qb] @ Lm.T                                        # [B, G]
            S[:, ~lib.valid[:, vi]] = -np.inf
            S[lib.date[None, :] > (lib.date[qb][:, None] - cutoff_days)] = -np.inf
            S[lib.out_end[None, :] >= lib.date[qb][:, None]] = -np.inf             # outcome must end strictly before the query date
            same = lib.row_asset[None, :] == lib.row_asset[qb][:, None]
            for Ssrc, m in ((np.where(same, S, -np.inf), M_OWN), (np.where(same, -np.inf, S), M_POOL)):
                rows, _ = _topk_blocks(Ssrc, m)
                for bi in range(len(qb)):
                    i = b0 + bi
                    for r, g in enumerate(rows[bi]):
                        if g < 0:
                            continue
                        cand[i].append(int(g))
                        prio[i].append(r)
                        rankmap[i][(int(g), vi)] = r
    c_row = np.full((nq, C), -1, dtype=np.int32)
    rank = np.full((nq, C, 3), M_OWN + 1, dtype=np.int16)
    for i in range(nq):
        if not cand[i]:
            continue
        order = np.argsort(np.asarray(prio[i]), kind="stable")
        cc = np.asarray(cand[i])[order]
        keep: List[int] = []
        for g in cc:
            ga = lib.row_asset[g]
            if all(not (lib.row_asset[k] == ga and abs(g - k) < MERGE_GAP) for k in keep):
                keep.append(int(g))
                if len(keep) == C:
                    break
        c_row[i, :len(keep)] = keep
        for k, g in enumerate(keep):
            for vi in range(3):
                rank[i, k, vi] = rankmap[i].get((g, vi), M_OWN + 1)
    rho = np.full((nq, C, 3), np.nan, dtype=np.float32)
    ok = c_row >= 0
    cj = np.where(ok, c_row, 0)
    for vi, v in enumerate(VIEWS):
        Qm, Lm = lib.desc[v]
        for b0 in range(0, nq, 256):
            sl = slice(b0, min(nq, b0 + 256))
            r = np.einsum("bd,bcd->bc", Qm[q_rows[sl]], Lm[cj[sl]])
            rho[sl, :, vi] = np.where(ok[sl] & lib.valid[cj[sl], vi], r, np.nan)
    return PoolCandidates(q_rows.astype(np.int32), c_row, rho, rank, pooled_pair_features(lib, q_rows, c_row, rho, rank))


def pooled_pair_features(lib: Library, q_rows: np.ndarray, c_row: np.ndarray, rho: np.ndarray, rank: np.ndarray) -> np.ndarray:
    nq, C = c_row.shape
    ok = c_row >= 0
    cj = np.where(ok, c_row, 0)
    F = np.zeros((nq, C, len(POOL_PAIR_FEATURES)), dtype=np.float32)
    ix = {n: i for i, n in enumerate(POOL_PAIR_FEATURES)}
    for vi, v in enumerate(VIEWS):
        r = rho[:, :, vi]
        fill = np.where(ok & np.isfinite(r), r, np.inf).min(axis=1, keepdims=True)     # lowest real similarity; 0 if the view is missing
        fill = np.where(np.isfinite(fill), fill, 0.0)
        r0 = np.where(np.isfinite(r), r, fill)
        F[:, :, ix[f"rho_{v}"]] = r0
        F[:, :, ix[f"rank_{v}"]] = rank[:, :, vi] / float(M_OWN + 1)
        best = np.nanmax(np.where(ok, r0, np.nan), axis=1, keepdims=True)
        F[:, :, ix[f"gap_{v}"]] = r0 - best
        mu = np.nanmean(np.where(ok, r0, np.nan), axis=1, keepdims=True)
        sd = np.nanstd(np.where(ok, r0, np.nan), axis=1, keepdims=True) + 1e-6
        F[:, :, ix[f"z_{v}"]] = (r0 - mu) / sd
        if v == "v3":
            F[:, :, ix["miss_v3"]] = (~np.isfinite(r)).astype(np.float32)
    qd = lib.date[q_rows][:, None]
    age_days = np.where(ok, (qd - lib.date[cj]).astype("timedelta64[D]").astype(float), 0.0)        # padding slots: 0 (zeroed below anyway)
    F[:, :, ix["log_age"]] = np.log1p(age_days / 365.25)
    ap, gp = lib.apct, lib.gpct
    da = np.nan_to_num(ap[cj] - ap[q_rows][:, None], nan=0.0)
    dg = np.nan_to_num(gp[cj] - gp[q_rows][:, None], nan=0.0)
    F[:, :, ix["d_apct"]], F[:, :, ix["abs_d_apct"]] = da, np.abs(da)
    F[:, :, ix["d_gpct"]], F[:, :, ix["abs_d_gpct"]] = dg, np.abs(dg)
    F[:, :, ix["log_vol_ratio"]] = np.clip(np.log(lib.s[q_rows][:, None] / lib.s[cj]), -2, 2)
    F[:, :, ix["same_regime"]] = (_tercile(np.nan_to_num(ap[cj], nan=0.5)) == _tercile(np.nan_to_num(ap[q_rows], nan=0.5))[:, None]).astype(np.float32)
    F[:, :, ix["trend_agree"]] = (np.sign(np.nan_to_num(lib.ema200[cj])) == np.sign(np.nan_to_num(lib.ema200[q_rows]))[:, None]).astype(np.float32)
    F[:, :, ix["d_mom21"]] = np.clip(np.nan_to_num(lib.mom21[cj]) - np.nan_to_num(lib.mom21[q_rows])[:, None], -6, 6)
    F[:, :, ix["n_views"]] = (rank < M_OWN + 1).sum(2)
    F[:, :, ix["same_asset"]] = (lib.row_asset[cj] == lib.row_asset[q_rows][:, None]).astype(np.float32)
    F[~ok] = 0.0
    return F
