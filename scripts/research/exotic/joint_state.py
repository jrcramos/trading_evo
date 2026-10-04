# Research script (2026-10-02 exotic round, lane B, idea 4): the joint 9-asset state, one descriptor per calendar date. Causal: the state used by a bar dated t is the
# state of the last calendar date STRICTLY before t (all nine closes dated <= that date), so even a crypto bar (UTC-midnight close) never sees a later close.
import numpy as np
import pandas as pd
from core import moe_data as md

SQ = 0.2887       # std of a uniform [0, 1] variable: u = (p - 0.5) / SQ
BLOCKS = {
    "corr": ["avgcorr63", "avgcorr21", "dcorr", "eig1", "eig2", "stdcorr", "c_spx_gold", "c_spx_jpy", "c_spx_btc"],
    "disp": ["disp_m21", "disp_m63", "disp_relvol", "mean_relvol", "vov_mean", "vov_disp", "breadth21", "breadth_ma200", "mean_m63"],
}


def _closes(panels):
    cal = panels["SP500"].dates
    C = np.full((len(cal), len(md.ASSETS)), np.nan)
    for i, a in enumerate(md.ASSETS):
        p = panels[a]
        s = pd.Series(p.close, index=p.dates)
        s = s[~s.index.duplicated()]
        al = s.reindex(cal.union(s.index)).ffill().reindex(cal)
        al[cal < s.index[0]] = np.nan
        C[:, i] = al.to_numpy()
    return cal, C


def raw_state(panels):
    """Raw (un-normalised) state features per calendar date. Returns cal, dict block -> [T, k] array (NaN where undefined)."""
    cal, C = _closes(panels)
    T, N = C.shape
    lc = np.log(C)
    r = np.vstack([np.full((1, N), np.nan), np.diff(lc, axis=0)])
    R = pd.DataFrame(r)
    sd21 = R.rolling(21, min_periods=15).std().to_numpy()
    sd63 = R.rolling(63, min_periods=40).std().to_numpy()
    sd252 = R.rolling(252, min_periods=126).std().to_numpy()
    m21 = np.full((T, N), np.nan); m63 = np.full((T, N), np.nan)
    m21[21:] = (lc[21:] - lc[:-21]) / (sd63[21:] * np.sqrt(21))
    m63[63:] = (lc[63:] - lc[:-63]) / (sd63[63:] * np.sqrt(63))
    relvol = np.log(sd21 / sd252)
    dlv = np.vstack([np.full((1, N), np.nan), np.diff(np.log(sd21), axis=0)])
    vov = pd.DataFrame(dlv).rolling(63, min_periods=40).std().to_numpy()
    sma200 = pd.DataFrame(C).rolling(200, min_periods=150).mean().to_numpy()
    above = (C > sma200).astype(float)
    above[~np.isfinite(sma200)] = np.nan
    ix = {a: i for i, a in enumerate(md.ASSETS)}
    corr = np.full((T, len(BLOCKS["corr"])), np.nan)
    disp = np.full((T, len(BLOCKS["disp"])), np.nan)
    rs21 = np.full((T, N), np.nan); rs63 = np.full((T, N), np.nan)
    for t in range(70, T):
        w63 = r[t - 62:t + 1]
        av = np.where(np.isfinite(w63).all(0))[0]
        if len(av) >= 5:
            c63 = np.corrcoef(w63[:, av].T)
            iu = np.triu_indices(len(av), 1)
            off = c63[iu]
            ev = np.sort(np.linalg.eigvalsh(c63))[::-1]
            c21 = np.corrcoef(r[t - 20:t + 1][:, av].T)[iu].mean()
            def pc(a, b):
                if a in av and b in av:
                    ia, ib = list(av).index(a), list(av).index(b)
                    return c63[ia, ib]
                return np.nan
            corr[t] = [off.mean(), c21, c21 - off.mean(), ev[0] / len(av), ev[1] / len(av), off.std(), pc(ix["SP500"], ix["GOLD"]), pc(ix["SP500"], ix["JPY_USD"]), pc(ix["SP500"], ix["BTC"])]
        av2 = np.where(np.isfinite(m63[t]) & np.isfinite(relvol[t]) & np.isfinite(vov[t]))[0]
        if len(av2) >= 5:
            disp[t] = [np.std(m21[t, av2]), np.std(m63[t, av2]), np.std(relvol[t, av2]), np.mean(relvol[t, av2]), np.mean(vov[t, av2]), np.std(vov[t, av2]),
                       np.mean(m21[t, av2] > 0), np.nanmean(above[t, av2]), np.mean(m63[t, av2])]
            for m, out in ((m21, rs21), (m63, rs63)):
                v = m[t, av2]
                rk = pd.Series(v).rank().to_numpy()
                out[t, av2] = (rk - 1) / (len(av2) - 1)
    return cal, {"corr": corr, "disp": disp, "rs": np.hstack([rs21, rs63])}


def percentile_state(raw, min_hist=250):
    """Blocks 'corr' and 'disp' -> causal expanding percentile ranks (as the context view); block 'rs' is already a cross-sectional percentile."""
    out = {}
    for k in ("corr", "disp"):
        X = raw[k]
        out[k] = np.column_stack([md.expanding_rank(X[:, j], min_hist) for j in range(X.shape[1])])
    out["rs"] = raw["rs"]
    return out


def descriptors(pst):
    """name -> (Q [T, D+2], L [T, D+2], valid [T]) with Q_t . L_j = 1 - |u_t - u_j|^2 / (2D)."""
    blocks = {"v1": pst["corr"], "v2": pst["disp"], "v3": pst["rs"]}
    out = {}
    for v, P in blocks.items():
        fin = np.isfinite(P)
        need = {"v1": 7, "v2": 7, "v3": 10}[v]
        valid = fin.sum(1) >= need
        u = np.where(fin, (P - 0.5) / SQ, 0.0)
        D = u.shape[1]
        sq = (u ** 2).sum(1, keepdims=True)
        one = np.ones((len(u), 1))
        Q = np.hstack([u / np.sqrt(D), 1.0 - sq / (2.0 * D), one]).astype(np.float32)
        L = np.hstack([u / np.sqrt(D), one, -sq / (2.0 * D)]).astype(np.float32)
        out[v] = (Q, L, valid)
    return out


def row_index(cal, dates):
    """Calendar index of the state a bar dated `dates` may use: the last calendar date strictly before it (-1 = none)."""
    return np.searchsorted(cal.values.astype("datetime64[D]"), dates.astype("datetime64[D]"), side="left") - 1
