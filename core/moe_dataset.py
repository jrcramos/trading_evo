"""
Query / candidate dataset of the mixture of experts: one row per (asset, bar) with the analog candidates (pooled library), the
pair features, the candidates' outcomes and, when known, the realised outcome. The same container serves the research walk-forward
(research, removed 2026-10-19), the production training (core/moe_train.py) and the live reading (one row per asset, outcome unknown).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from core import moe_data as md
from core import moe_models as mm
from core import moe_pool as mp
from core import moe_views as mv

HIDX = [h - 1 for h in md.H_GRID]
GROUPS = {
    "A": ["A1", "A2", "A3"],
    "T": ["T_g", "T_lo", "T_mid", "T_hi"],
    "N": ["N_g", "N_lo", "N_mid", "N_hi"],
    "B": ["B_asset", "B_g", "B_lo", "B_mid", "B_hi"],
    "V": ["V_g", "V_lo", "V_mid", "V_hi", "V_an"],
}
EXPERTS = [e for g in "ATNBV" for e in GROUPS[g]]
GROUP_LABEL = {"A": "analog (KNN)", "T": "trust-weighted analogs", "N": "neural", "B": "empirical shape", "V": "volatility model"}
REGIONS = ("g", "lo", "mid", "hi")
REG_RANGE = {"lo": (-1.0, 1 / 3 + 0.1), "mid": (1 / 3 - 0.1, 2 / 3 + 0.1), "hi": (2 / 3 - 0.1, 2.0)}
QRY_COLS = ["asset_pct", "global_pct", "vr_21_63", "s_rel", "mom21"]
HAR_COLS = ["vr_5_21", "vr_21_63", "vr_21_252", "s_rel", "asset_pct", "global_pct", "asset_pct_d21", "mom5", "mom21", "dd233", "skew63", "kurt63",
            "ctx_vix", "ctx_vix_term", "ctx_move", "ctx_skew", "ctx_c10_3m", "ctx_hyg_lqd_m21", "ctx_dxy_r63", "ctx_spx_dd252", "ctx_spx_rv21",
            "ctx_cu_gold_m63", "ctx_oil_r63", "ctx_nfci"]
ARRAY_KEYS = ["asset_id", "t_idx", "date", "qfeat", "c_idx", "pair", "rho", "Zp", "c_asset", "y", "s", "apct", "gpct", "ypath", "rv21f",
              "y_end"]          # y_end: date of the row's own bar t+21, where its outcome ends (moe_pool.NEVER if unfinished)


class Dataset:
    def __init__(self, arrays: Dict[str, np.ndarray], qnames: Sequence[str], pair_names: Sequence[str]):
        for k in ARRAY_KEYS:
            if k in arrays:
                setattr(self, k, arrays[k])
        self.qnames = list(qnames)
        self.pair_names = list(pair_names)
        self._derive()

    # ----- construction -------------------------------------------------------------------------------
    @classmethod
    def load(cls, path: Path) -> "Dataset":
        D = np.load(path, allow_pickle=True)
        return cls({k: D[k] for k in D.files}, [str(x) for x in D["qnames"]], [str(x) for x in D["pair_names"]])

    def _derive(self) -> None:
        self.n = len(self.date)
        self.year = self.date.astype("datetime64[Y]").astype(int) + 1970
        self.cmask = self.c_idx >= 0
        self.Zc = self.Zp[:, :, HIDX].astype(np.float32)
        qn = self.qnames
        self.qry_raw = self.qfeat[:, [qn.index(c) for c in QRY_COLS]]
        self.har_raw = self.qfeat[:, [qn.index(c) for c in HAR_COLS]]
        self.onehot = np.eye(len(md.ASSETS), dtype=np.float32)[self.asset_id]
        self.known = np.isfinite(self.y).all(1) & np.isfinite(self.rv21f)
        self.rho3 = self.rho
        self.rv_over_s = self.rv21f / self.s
        self._W = None
        self._summ = None

    # ----- analog statistics ----------------------------------------------------------------------------
    def plain_weights(self) -> List[np.ndarray]:
        if self._W is None:
            self._W = [mm.analog_weights(self.rho3, None, self.cmask, v, k=20) for v in range(3)]
        return self._W

    def summary(self) -> np.ndarray:
        """Per view: weighted mean, std, q05, q50, q95 of the analog outcomes at horizons 10 and 21 -> [Q, 30]."""
        if self._summ is None:
            cols = []
            for w in self.plain_weights():
                for hi in (1, 3):
                    z = self.Zc[:, :, hi]
                    mu = (w * z).sum(1)
                    sd = np.sqrt(np.maximum((w * (z - mu[:, None]) ** 2).sum(1), 0))
                    q = mm.quantiles_from_weights(self.Zc[:, :, [hi]], w)[:, 0, :]
                    cols += [mu, sd, q[:, 1], q[:, 9], q[:, 17]]
            self._summ = np.column_stack(cols).astype(np.float32)
        return self._summ

    def analog_stat_features(self) -> np.ndarray:
        s = self.summary()
        cols = []
        for v in range(3):
            b = v * 10
            cols += [s[:, b + 5], np.log(s[:, b + 6] + 1e-3), np.log(np.maximum(s[:, b + 9] - s[:, b + 7], 1e-3))]
        return np.column_stack(cols).astype(np.float32)

    def regime_masks(self) -> Dict[str, np.ndarray]:
        ap = np.nan_to_num(self.apct, nan=0.5)
        out = {"g": np.ones(self.n, bool)}
        for r, (lo, hi) in REG_RANGE.items():
            out[r] = (ap >= lo) & (ap < hi)
        return out

    def gate_inputs(self, rows: Optional[np.ndarray] = None) -> np.ndarray:
        rows = np.arange(self.n) if rows is None else rows
        qn = self.qnames
        f = lambda n: self.qfeat[rows, qn.index(n)]
        return mm.gate_features(self.apct[rows], self.gpct[rows], f("vr_21_63"), f("s_rel"), f("asset_pct_d21"))


# ---------------------------------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------------------------------
def _assemble(panels: Dict[str, md.Panel], lib: mp.Library, asset_idx: np.ndarray, t_idx: np.ndarray, chunk: int = 1500) -> Dataset:
    """Rows for the given (asset, bar) pairs: candidates from the pooled library plus everything the models need."""
    q_rows = np.array([lib.seg[md.ASSETS[a]][0] + int(t) for a, t in zip(asset_idx, t_idx)], dtype=np.int64)
    parts = []
    for b0 in range(0, len(q_rows), chunk):
        c = mp.retrieve_pooled(lib, q_rows[b0:b0 + chunk])
        ok = c.c_row >= 0
        cj = np.where(ok, c.c_row, 0)
        Zp = lib.zpath[cj].copy()
        Zp[~ok] = np.nan
        parts.append(dict(c_idx=c.c_row, pair=c.pair, rho=c.rho, Zp=Zp.astype(np.float16),
                          c_asset=np.where(ok, lib.row_asset[cj], -1).astype(np.int8)))
    arrays = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    n = len(asset_idx)
    first = panels[md.ASSETS[int(asset_idx[0])]]
    arrays["date"] = np.empty(n, dtype="datetime64[D]")
    arrays["qfeat"] = np.full((n, first.qfeat.shape[1]), np.nan, dtype=np.float32)
    arrays["y"] = np.full((n, len(HIDX)), np.nan, dtype=np.float32)
    arrays["ypath"] = np.full((n, md.HORIZON), np.nan, dtype=np.float32)
    for k in ("s", "apct", "gpct", "rv21f"):
        arrays[k] = np.full(n, np.nan, dtype=np.float32)
    for a in np.unique(asset_idx):
        sel = np.where(asset_idx == a)[0]
        p = panels[md.ASSETS[int(a)]]
        t = np.asarray(t_idx)[sel]
        csum = np.r_[0.0, np.cumsum(p.lr ** 2)]
        rv = np.full(p.n, np.nan)
        rv[: p.n - md.HORIZON] = np.sqrt((csum[md.HORIZON + 1:] - csum[1: p.n - md.HORIZON + 1]) / md.HORIZON)
        zp = p.zpath[t]
        arrays["date"][sel] = p.dates.values[t].astype("datetime64[D]")
        arrays["qfeat"][sel] = p.qfeat[t]
        arrays["y"][sel] = zp[:, HIDX]
        arrays["ypath"][sel] = zp
        arrays["s"][sel] = p.s[t]
        arrays["apct"][sel] = p.asset_pct[t]
        arrays["gpct"][sel] = p.global_pct[t]
        arrays["rv21f"][sel] = rv[t]
    arrays["asset_id"] = np.asarray(asset_idx, dtype=np.int8)
    arrays["t_idx"] = np.asarray(t_idx, dtype=np.int32)
    arrays["y_end"] = lib.out_end[q_rows]
    return Dataset(arrays, first.qnames, mp.POOL_PAIR_FEATURES)


def build_training(panels: Dict[str, md.Panel], lib: mp.Library, start: str = "2001-01-01", stride: int = 2) -> Dataset:
    """Every `stride`-th eligible bar of every asset from `start` on (the research dataset)."""
    a_idx, t_idx = [], []
    for ai, a in enumerate(md.ASSETS):
        if a not in panels:
            continue
        p = panels[a]
        lo = int(np.searchsorted(p.dates.values, np.datetime64(start)))
        q = mv.eligible_queries(p, lo=lo, stride=stride)
        a_idx.append(np.full(len(q), ai, np.int8))
        t_idx.append(q)
    return _assemble(panels, lib, np.concatenate(a_idx), np.concatenate(t_idx))


def build_live(panels: Dict[str, md.Panel], lib: mp.Library, assets: Optional[Sequence[str]] = None) -> Dataset:
    """One row per asset: its latest CLOSED bar (the panels never contain the forming bar), outcome unknown."""
    a_idx, t_idx = [], []
    for a in (assets or list(panels)):
        a = a.upper()
        p = panels.get(a)
        if p is None or a not in md.ASSETS:
            continue
        t = p.n - 1
        if not (p.valid_v1[t] and p.valid_v2[t] and p.valid_v3[t]):
            continue
        a_idx.append(md.ASSETS.index(a))
        t_idx.append(t)
    if not a_idx:
        raise ValueError("no asset has a valid latest bar")
    return _assemble(panels, lib, np.asarray(a_idx), np.asarray(t_idx))
