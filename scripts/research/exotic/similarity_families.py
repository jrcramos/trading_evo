# Research script (2026-10-02 exotic round, lane B, idea 8): other similarity families for the analog search (RESEARCH ONLY; the app's correlation metric is unchanged).
#   wavelet      equalised Haar coefficients of the 32-bar vol-scaled price path: each of the five detail scales is normalised to unit energy and the scales are averaged,
#                so fine-scale texture counts as much as the coarse trend (the plain Pearson of a price window is dominated by the trend). Cosine similarity.
#   DTW          dynamic time warping (Sakoe-Chiba band 5, squared cost) between z-normalised 28-bar log-price windows, used to RE-RANK a Pearson shortlist of 100 own + 100
#                pooled blocks (full DTW over 73,000 windows per query is not feasible); rho = 1 - DTW / (2 L), which equals Pearson's rho for a zero-warp match.
#   topological  0-dimensional persistence (elder rule) of the sublevel and superlevel filtrations of the range-normalised 28-bar window: the three longest finite
#                lifetimes of each, the number of lifetimes above 0.15 of the range, persistent entropy, position of the extremes, last value: 14 features in [0, 1],
#                compared by 1 - |du|^2 / (2 D) with a FIXED scale (no fitting, so nothing leaks).
import numpy as np
from numba import njit, prange
import torch
from core import moe_data as md

WL = 32          # wavelet window (power of two)
WIN = md.WIN     # 28, the shipped window, for DTW and topology


# ---------------------------------------------------------------------------------------------------
def haar_matrix(n=WL):
    H = np.zeros((n, n))
    H[0] = 1.0 / np.sqrt(n)
    row = 1
    size = n
    while size > 1:
        half = size // 2
        for k in range(n // size):
            H[row, k * size:k * size + half] = 1.0 / np.sqrt(size)
            H[row, k * size + half:(k + 1) * size] = -1.0 / np.sqrt(size)
            row += 1
        size = half
    return H


def wavelet_descriptor(p):
    """[N, 31] equalised detail coefficients (unit norm) of the 32-bar vol-scaled log-price path ending at each bar; valid mask [N]."""
    lc = np.log(p.close)
    W = md.windows(lc, WL)                                             # [N, 32], NaN where incomplete
    ok = np.isfinite(W).all(1) & np.isfinite(p.s)
    X = np.where(ok[:, None], (W - W[:, :1]) / np.where(ok, p.s, 1.0)[:, None], 0.0)
    X = X - X.mean(1, keepdims=True)
    C = X @ haar_matrix().T                                             # [N, 32]; col 0 = mean (0)
    out = []
    lo = 1
    size = 1
    # layout of H rows: 1 coarsest detail (size 32), then 2 (size 16), 4 (size 8), 8 (size 4), 16 (size 2)
    for nco in (1, 2, 4, 8, 16):
        blk = C[:, lo:lo + nco]
        nrm = np.linalg.norm(blk, axis=1, keepdims=True)
        out.append(np.where(nrm > 1e-12, blk / np.maximum(nrm, 1e-12), 0.0))
        lo += nco
    D = np.hstack(out)
    D = D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-12)
    ok &= np.linalg.norm(D, axis=1) > 0.5
    return D.astype(np.float32), ok


# ---------------------------------------------------------------------------------------------------
@njit(cache=True)
def _persist_sub(a, out_top, thr):
    """0-dim persistence of the sublevel filtration of a 1-D sequence (elder rule). Returns (top3 finite lifetimes, count > thr, persistent entropy)."""
    n = len(a)
    order = np.argsort(a)
    parent = -np.ones(n, np.int64)
    birth = np.zeros(n)
    life = np.zeros(n)
    nl = 0
    for k in range(n):
        v = order[k]
        parent[v] = v
        birth[v] = a[v]
        for nb in (v - 1, v + 1):
            if nb < 0 or nb >= n or parent[nb] < 0:
                continue
            ra = v
            while parent[ra] != ra:
                ra = parent[ra]
            rb = nb
            while parent[rb] != rb:
                rb = parent[rb]
            if ra == rb:
                continue
            if birth[ra] > birth[rb]:       # younger component dies at a[v]
                young, old = ra, rb
            else:
                young, old = rb, ra
            l = a[v] - birth[young]
            if l > 0:
                life[nl] = l
                nl += 1
            parent[young] = old
    t = np.zeros(3)
    c = 0.0
    tot = 0.0
    for i in range(nl):
        tot += life[i]
    ent = 0.0
    for i in range(nl):
        if life[i] > thr:
            c += 1.0
        if tot > 0 and life[i] > 0:
            q = life[i] / tot
            ent -= q * np.log(q)
        # insert into top3
        x = life[i]
        for j in range(3):
            if x > t[j]:
                tmp = t[j]
                t[j] = x
                x = tmp
    for j in range(3):
        out_top[j] = t[j]
    return c, ent


@njit(parallel=True, cache=True)
def _topo_all(W, ok, out):
    N, L = W.shape
    for i in prange(N):
        if not ok[i]:
            continue
        x = W[i]
        mn, mx = x.min(), x.max()
        rg = mx - mn
        if rg <= 1e-12:
            continue
        y = (x - mn) / rg
        top = np.zeros(3)
        c1, e1 = _persist_sub(y, top, 0.15)
        out[i, 0:3] = top
        top2 = np.zeros(3)
        c2, e2 = _persist_sub(1.0 - y, top2, 0.15)
        out[i, 3:6] = top2
        out[i, 6] = min(c1, 6.0) / 6.0
        out[i, 7] = min(c2, 6.0) / 6.0
        out[i, 8] = e1 / np.log(L)
        out[i, 9] = e2 / np.log(L)
        out[i, 10] = np.argmin(y) / (L - 1.0)
        out[i, 11] = np.argmax(y) / (L - 1.0)
        out[i, 12] = y[L - 1]
        out[i, 13] = y.mean()


def topo_descriptor(p):
    """[N, 14] persistence-style features of the range-normalised 28-bar log-price window ending at each bar, in [0, 1]; valid mask."""
    W = md.windows(np.log(p.close), WIN)
    ok = np.isfinite(W).all(1) & np.isfinite(p.s)
    out = np.zeros((len(W), 14))
    _topo_all(np.ascontiguousarray(np.where(ok[:, None], W, 0.0)), ok, out)
    ok &= (out[:, :6].sum(1) > 0)
    return out.astype(np.float32), ok


def fixed_scale_view(P, valid):
    """Features in [0, 1] -> (Q, L) with Q . L = 1 - |u_q - u_j|^2 / (2 D), u = (P - 0.5) / 0.2887 (fixed scale, nothing fitted)."""
    u = (P - 0.5) / 0.2887
    D = u.shape[1]
    sq = (u ** 2).sum(1, keepdims=True)
    one = np.ones((len(u), 1))
    Q = np.hstack([u / np.sqrt(D), 1.0 - sq / (2.0 * D), one]).astype(np.float32)
    L = np.hstack([u / np.sqrt(D), one, -sq / (2.0 * D)]).astype(np.float32)
    return Q, L, valid


# ---------------------------------------------------------------------------------------------------
@njit(parallel=True, cache=True)
def _dtw_pairs(Wq, Wc, band, out):
    """Wq [nq, L] query windows, Wc [nq, C, L] candidate windows (z-normalised); out [nq, C] = squared-cost DTW inside a Sakoe-Chiba band."""
    nq, C, L = Wc.shape
    INF = 1e18
    for i in prange(nq):
        prev = np.empty(L + 1)
        cur = np.empty(L + 1)
        for c in range(C):
            for j in range(L + 1):
                prev[j] = INF
            prev[0] = 0.0
            for a in range(1, L + 1):
                for j in range(L + 1):
                    cur[j] = INF
                lo = max(1, a - band)
                hi = min(L, a + band)
                for b in range(lo, hi + 1):
                    d = Wq[i, a - 1] - Wc[i, c, b - 1]
                    m = prev[b - 1]
                    if prev[b] < m:
                        m = prev[b]
                    if cur[b - 1] < m:
                        m = cur[b - 1]
                    cur[b] = d * d + m
                for j in range(L + 1):
                    prev[j] = cur[j]
            out[i, c] = prev[L]


def znorm_windows(p):
    """[N, 28] z-normalised log-price windows (zero mean, unit std) and a validity mask."""
    W = md.windows(np.log(p.close), WIN)
    ok = np.isfinite(W).all(1) & np.isfinite(p.s)
    mu = np.nanmean(W, 1, keepdims=True)
    sd = np.nanstd(W, 1, keepdims=True)
    Z = np.where(ok[:, None] & (sd > 1e-9), (W - mu) / np.maximum(sd, 1e-9), 0.0)
    return Z.astype(np.float64), ok & (sd[:, 0] > 1e-9)


class DtwView:
    """Custom retrieval view for exo_common.retrieve_general: a Pearson shortlist (v1 descriptors) re-ranked by DTW."""

    def __init__(self, lib, Zw, valid, pearson_view, shortlist=100, band=5, m=20):
        self.lib, self.Zw, self.valid, self.pv, self.shortlist, self.band, self.m = lib, Zw, valid, pearson_view, shortlist, band, m
        Qm, Lm, vv = pearson_view
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dev = dev
        self.Lg = torch.as_tensor(Lm, dtype=torch.float32, device=dev)
        self.Qg = self.Lg if Qm is Lm else torch.as_tensor(Qm, dtype=torch.float32, device=dev)
        self.vg = torch.as_tensor(vv & valid, device=dev)
        self.days = torch.as_tensor(lib.date.astype("datetime64[D]").astype(np.int64), device=dev)
        self.ends = torch.as_tensor(lib.out_end.astype("datetime64[D]").astype(np.int64), device=dev)
        self.ra = torch.as_tensor(lib.row_asset.astype(np.int64), device=dev)

    def rho(self, q_rows, c_row):
        ok = c_row >= 0
        cj = np.where(ok, c_row, 0)
        out = np.zeros(c_row.shape, dtype=np.float64)
        for b0 in range(0, len(q_rows), 2048):
            sl = slice(b0, b0 + 2048)
            Wq = np.ascontiguousarray(self.Zw[q_rows[sl]])
            Wc = np.ascontiguousarray(self.Zw[cj[sl]])
            res = np.empty(cj[sl].shape)
            _dtw_pairs(Wq, Wc, self.band, res)
            out[sl] = res
        L = self.Zw.shape[1]
        r = 1.0 - out / (2.0 * L)
        return np.where(ok & self.valid[cj], r, np.nan).astype(np.float32)

    def topk(self, qb_np, known_days, require_finished=True):
        from exo_common import _topk_blocks_t
        qb = torch.as_tensor(qb_np.astype(np.int64), device=self.dev)
        S = self.Qg[qb] @ self.Lg.T
        S = torch.where(self.vg[None, :], S, torch.full_like(S, float("-inf")))
        S = torch.where(self.days[None, :] > (self.days[qb][:, None] - known_days), torch.full_like(S, float("-inf")), S)
        if require_finished:
            S = torch.where(self.ends[None, :] >= self.days[qb][:, None], torch.full_like(S, float("-inf")), S)
        same = self.ra[None, :] == self.ra[qb][:, None]
        res = []
        for Ssrc in (torch.where(same, S, torch.full_like(S, float("-inf"))), torch.where(same, torch.full_like(S, float("-inf")), S)):
            rows, _ = _topk_blocks_t(Ssrc, self.shortlist)
            rows = rows.cpu().numpy()
            rr = self.rho(qb_np, rows)
            rr = np.where(rows >= 0, rr, -np.inf)
            order = np.argsort(-rr, axis=1)[:, :self.m]
            top = np.take_along_axis(rows, order, 1)
            ok = np.isfinite(np.take_along_axis(rr, order, 1))
            res.append(np.where(ok, top, -1))
        return res[0], res[1]
