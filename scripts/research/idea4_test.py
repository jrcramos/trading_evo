# Research script (2026-09-30 study): idea 4: take-profit/stop brackets sized by each asset's own volatility; expectancy of favorable entries
# Run from anywhere; outputs go to scripts/research/_work/ (git-ignored).
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
import exp_common as E
from core import regime_model as rm
from core.timesfm_backtest import ASSETS, load_closes
H = 21

def bracket_outcomes(a, k_tp, k_sl):
    c = load_closes(a); c = c[c.index >= "2002-01-01"]
    lr = np.log(c).diff(); sig = lr.rolling(63, min_periods=40).std() * np.sqrt(H)
    v = c.values; N = len(v)
    W = sliding_window_view(v, H + 1)                       # row t: v[t..t+21]
    path = W[:, 1:] / W[:, [0]] - 1.0                       # simple returns of day 1..21
    s = sig.values[: len(path)]
    tp = path >= (k_tp * s)[:, None]; sl = path <= -(k_sl * s)[:, None]
    big = H + 5
    itp = np.where(tp.any(1), tp.argmax(1), big); isl = np.where(sl.any(1), sl.argmax(1), big)
    final = path[:, -1] / (k_sl * s)                          # timeout scored in stop units, clipped
    R = np.where(itp < isl, k_tp / k_sl, np.where(isl < itp, -1.0, np.clip(final, -1, k_tp / k_sl)))
    win = np.where(itp < isl, 1.0, np.where(isl < itp, 0.0, (path[:, -1] > 0).astype(float)))
    hit = (itp < isl)
    return pd.DataFrame({"date": c.index[: len(path)], "asset_id": a, "R": R, "win": win, "tp_first": hit.astype(float), "sig_ok": np.isfinite(s)})

def block_ratio(df, sel, col, n=1000, seed=0):
    """mean(col | sel) - mean(col | all) with 21-day-block bootstrap"""
    b = (df["date"].map(pd.Timestamp.toordinal) // 21).values
    ub, inv = np.unique(b, return_inverse=True)
    v = df[col].values; s = sel.values.astype(float)
    S_all = np.bincount(inv, v); C_all = np.bincount(inv); S_sel = np.bincount(inv, v * s); C_sel = np.bincount(inv, s)
    rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        j = rng.integers(0, len(ub), len(ub))
        out.append(S_sel[j].sum() / max(C_sel[j].sum(), 1) - S_all[j].sum() / C_all[j].sum())
    d = S_sel.sum() / C_sel.sum() - S_all.sum() / C_all.sum()
    return d, np.percentile(out, 2.5), np.percentile(out, 97.5)



def main():
    D = E.dataset()
    base = E.walk(D, E.CTX)
    sc = rm.add_favorable(base.rename(columns={"p": "p_up"})[["date", "asset_id", "p_up", "y"]], q=0.70)

    for label, ktp, ksl in (("symmetric 0.5 sigma", .5, .5), ("symmetric 1.0 sigma", 1., 1.), ("TP 1.0 / SL 0.5 sigma", 1., .5), ("TP 0.5 / SL 1.0 sigma", .5, 1.)):
        BO = pd.concat([bracket_outcomes(a, ktp, ksl) for a in ASSETS])
        M = sc.merge(BO, on=["date", "asset_id"], how="inner"); M = M[M.sig_ok]
        fav = M.favorable
        line = [f"{label:24s}"]
        ok = True
        for col, nm in (("R", "expectancy(R)"), ("tp_first", "TP-first rate")):
            d, lo, hi = block_ratio(M, fav, col)
            halves = []
            for tag, m in (("13-19", M.date.dt.year <= 2019), ("20-26", M.date.dt.year >= 2020)):
                sub = M[m]; halves.append(sub.loc[sub.favorable, col].mean() - sub[col].mean())
            line.append(f"{nm}: base {M[col].mean():+.3f} fav {M.loc[fav, col].mean():+.3f} d={d:+.3f} [{lo:+.3f},{hi:+.3f}] halves {halves[0]:+.3f}/{halves[1]:+.3f}")
            if col == "R": ok &= (lo > 0 and all(h > 0 for h in halves))
            else: ok &= (d >= 0.02)
        print(" | ".join(line), f"| n_fav={int(fav.sum())} ACCEPT={ok}", flush=True)


if __name__ == "__main__":
    main()
