"""
Data for the evolutionary strategy research (2026-11-09, user request: evolve a trading-strategy vector over all signals, Fibonacci and
the KNN with REvo, long and short with leverage, to beat buy-and-hold).

One row per trading day t of each asset, everything known at the close of t:
  - the 214 make_inputs.m features (the KNN's own state vector; scripts/research/evo/export_evo_features.m). Checked causal
    2026-11-09: recomputed without the last 750 bars, none changed on any shared date (NVDA, SP500, BTC).
  - KNN readings from the app's walk-forward files: daily vote (direction x confidence, active call, predicted 21-day return,
    analog coherence, regime) dated by its anchor (the last closed bar, as core/gate_tuner.load_rows), the weekly and 2- to 6-bar
    KNNs' mean / P5 / P95, their averages and the agreement count. The actual_* outcome columns are never read.
  - Fibonacci readings (scripts/research/failed_break_test.py drawings, two settings: n=4 W=104 any-time = the user's rule, and
    n=2 W=52 max 10 bars): trend side of the drawing, position in leg units from its 0-level, % distance to the next level above and
    below, the failed-break signal of the day and its 10-bar decaying memory, and the position of the hold-until-stop strategy
    (long only, and both directions).
and the outcome of holding a position from the close of t to the close of t+1: return, worst / best intraday move (for liquidation),
calendar days (funding), and the year role of day t+1 in the asset's picked permutation (core.year_splits.split_years).
Features are standardised with the mean / sd of the asset's TRAIN rows only, clipped to +/-5; missing = 0.

    python -m scripts.research.evo.prep_evo_data          (after export_evo_features.m in MATLAB)
    python -m scripts.research.evo.prep_evo_data --no-knn (without the KNN readings: what the app's strategies are trained on;
                                                           train_assets.py does this)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from core import app_settings, gate_tuner                     # noqa: E402
from core.risk_limits import CLUSTERS                         # noqa: E402
from core.trade_costs import daily_funding_pct                # noqa: E402
from scripts.research import failed_break_test as fbt          # noqa: E402

WORK = ROOT / "scripts" / "research" / "_work" / "evo"
FEAT = WORK / "features"
DATA = gate_tuner.DATA_DIR
ROLE_CODE = {"train": 1, "validation": 2, "test": 3}
EXTRA_GROUPS = ("ast", "cal", "xm")            # core/evo_extra_inputs.GROUPS (kept here so this file loads without core imports first)
SLOW = ["wk", "s2", "s3", "s4", "s5", "s6"]


def load_mat_features(asset: str):
    m = sio.loadmat(FEAT / f"{asset}_features.mat")
    names = [str(x[0]).strip() for x in np.ravel(m["feature_names"])]
    dates = [str(x).strip() for x in m["dates"]]
    return m["X"].astype(float), names, dates


def knn_features(asset: str, price_dates: np.ndarray) -> pd.DataFrame:
    """Walk-forward KNN readings by anchor date (the last closed bar the call was made on)."""
    o = pd.read_csv(DATA / f"{asset}_oos_predictions.csv", usecols=["date", "raw_dir", "active_dir", "confidence", "regime",
                                                                     "pred_cum_return", "coherence"])
    pos = pd.Series(np.arange(len(price_dates)), index=price_dates)
    idx = pos.reindex(o["date"].astype(str).str[:10]).to_numpy()
    keep = np.isfinite(idx) & (idx >= 1)
    o = o[keep].copy()
    o["d"] = price_dates[(idx[keep] - 1).astype(int)]
    o = o.drop_duplicates("d", keep="last").set_index("d")
    out = pd.DataFrame(index=o.index)
    out["knn_vote"] = o["raw_dir"] * o["confidence"]
    out["knn_dir"] = o["raw_dir"]
    out["knn_active"] = o["active_dir"]
    out["knn_conf"] = o["confidence"]
    out["knn_pred_ret"] = o["pred_cum_return"]
    out["knn_coherence"] = o["coherence"]
    out["knn_regime"] = o["regime"]
    wk = pd.read_csv(DATA / f"{asset}_multiscale_oos.csv", usecols=["anchor_date", "wk_mean_pct", "wk_p5_pct", "wk_p95_pct",
                                                                     "wk_up_pct"])
    wk = wk.assign(d=wk["anchor_date"].astype(str).str[:10]).drop_duplicates("d", keep="last").set_index("d").drop(columns="anchor_date")
    cols = [f"s{k}_{c}" for k in range(2, 7) for c in ("mean_pct", "p5_pct", "p95_pct", "up_pct")]
    sd = pd.read_csv(DATA / f"{asset}_stride_oos.csv", usecols=["anchor_date"] + cols)
    sd = sd.assign(d=sd["anchor_date"].astype(str).str[:10]).drop_duplicates("d", keep="last").set_index("d").drop(columns="anchor_date")
    out = out.join(wk, how="outer").join(sd, how="outer")
    out["knn_slow_p5"] = out[[f"{k}_p5_pct" for k in SLOW]].mean(axis=1, skipna=False)
    out["knn_slow_p95"] = out[[f"{k}_p95_pct" for k in SLOW]].mean(axis=1, skipna=False)
    out["knn_slow_mean"] = out[[f"{k}_mean_pct" for k in SLOW]].mean(axis=1, skipna=False)
    votes = np.vstack([np.sign(out["knn_dir"].fillna(0).to_numpy())] + [np.sign(out[f"{k}_mean_pct"].fillna(0).to_numpy()) for k in SLOW])
    out["knn_agree_net"] = votes.sum(axis=0)
    out = out.rename(columns={c: f"knn_{c}" for c in out.columns if not c.startswith("knn_")})
    return out


def fib_features(asset: str, px: dict, ctx: dict) -> pd.DataFrame:
    N = len(px["c"])
    c, h, l = px["c"], px["h"], px["l"]
    cols = {}
    for tag, n, W, mx in (("u", 4, 104, None), ("p", 2, 52, 10)):          # u = the user's rule, p = picked on train in the test
        ev = fbt.level_sets(pd.Series(px["dates"]), h, l, n, W)
        sig = fbt.signals(c, h, l, ev, mx)
        side = np.zeros(N); kpos = np.full(N, np.nan); up = np.full(N, np.nan); dn = np.full(N, np.nan)
        e_i, cur = 0, None
        for t in range(N):
            while e_i < len(ev) and ev[e_i][0] <= t:
                cur = ev[e_i]
                e_i += 1
            if cur is None:
                continue
            _, levels, d, _, C, leg = cur
            side[t] = d
            kpos[t] = (c[t] - C) / leg if leg != 0 else np.nan
            above, below = levels[levels > c[t]], levels[levels < c[t]]
            up[t] = np.log(above.min() / c[t]) * 100 if len(above) else np.nan
            dn[t] = np.log(c[t] / below.max()) * 100 if len(below) else np.nan
        s_now = np.zeros(N)
        for t, d, *_ in sig:
            s_now[t] = d
        decay = pd.Series(s_now).ewm(halflife=10, adjust=False).mean().to_numpy()
        states = {}
        for mode in ("long", "both"):
            st = np.zeros(N)
            for t, d, _net, _lev, x, *_ in fbt.run(px, sig, "stop", mode, ctx):
                st[t:x] = d                                   # held from the close of t until the exit during bar x
            states[mode] = st
        cols.update({f"fib{tag}_side": side, f"fib{tag}_kpos": kpos, f"fib{tag}_up_pct": up, f"fib{tag}_dn_pct": dn,
                     f"fib{tag}_signal": s_now, f"fib{tag}_signal_decay": decay, f"fib{tag}_hold_long": states["long"],
                     f"fib{tag}_hold_both": states["both"]})
    return pd.DataFrame(cols, index=px["dates"])


def feature_frame(asset: str, s: dict, with_knn: bool = True, feat_dir: Path | None = None, extra: bool | str = False,
                  groups: tuple = EXTRA_GROUPS):
    """Every input of every price date that has make_inputs features, INCLUDING the newest bar (the app's strategy module reads its
    last closed bar; the research rows below drop days without a next bar). with_knn=False leaves the KNN readings out: the
    walk-forward files they come from are written at training time, not daily, so a live strategy cannot use them.
    groups: the extra input groups of core/evo_extra_inputs.py (ast_ astral, cal_ calendar, xm_ other markets), all by default, so
    every dataset carries them and a run leaves out the ones an asset does not use (models/evo/input_groups.json)."""
    m = sio.loadmat((feat_dir or FEAT) / f"{asset}_features.mat")
    names = [str(x[0]).strip() for x in np.ravel(m["feature_names"])]
    xdates = [str(x).strip() for x in m["dates"]]
    X = m["X"].astype(float)
    px = fbt.load_px(asset)
    ctx = fbt.context(asset, s, {"fee_pct_per_side": 0.05, "slippage_pct_per_side": 0.03, "daily_funding_pct": 0.03})
    pdates = np.asarray(px["dates"])
    base = pd.DataFrame(X, index=xdates, columns=names)
    base = base[~base.index.duplicated(keep="last")]
    base = base.loc[base.index.isin(pdates)]
    df = base
    if with_knn:
        df = df.join(knn_features(asset, pdates), how="left")
    df = df.join(fib_features(asset, px, ctx), how="left")
    if groups:
        from core import evo_extra_inputs
        df = df.join(evo_extra_inputs.extra_frame(asset, list(df.index), groups), how="left")
    if extra:                                                 # mkt_* market stress and pos_* crypto positioning (extra_inputs.py)
        from scripts.research.evo import extra_inputs
        df = df.join(extra_inputs.extra_frame(asset, strict_stress_only=(extra == "stress_strict")), how="left")
    return df, px


def train_stats(F: np.ndarray, train_rows: np.ndarray):
    """Mean / sd of the TRAIN rows per input and which inputs have a usable sd."""
    mu = np.nanmean(F[train_rows], axis=0)
    sdv = np.nanstd(F[train_rows], axis=0)
    good = np.isfinite(mu) & np.isfinite(sdv) & (sdv > 1e-12)
    return mu, sdv, good


def zscore(F: np.ndarray, mu: np.ndarray, sdv: np.ndarray, good: np.ndarray) -> np.ndarray:
    Z = np.zeros_like(F, dtype=float)
    Z[:, good] = np.clip((F[:, good] - mu[good]) / sdv[good], -5, 5)
    return np.nan_to_num(Z, nan=0.0)


def build(asset: str, s: dict, with_knn: bool = True, extra: bool | str = False) -> dict:
    df, px = feature_frame(asset, s, with_knn=with_knn, extra=extra)
    pdates = np.asarray(px["dates"])
    pos = pd.Series(np.arange(len(pdates)), index=pdates)
    i = pos.reindex(df.index).to_numpy().astype(int)
    ok = i + 1 < len(pdates)
    df, i = df[ok], i[ok]
    c, h, l = px["c"], px["h"], px["l"]
    r = c[i + 1] / c[i] - 1
    lo = l[i + 1] / c[i] - 1
    hi = h[i + 1] / c[i] - 1
    dd = (pd.to_datetime(pd.Series(pdates[i + 1])) - pd.to_datetime(pd.Series(pdates[i]))).dt.days.to_numpy().astype(float)
    role = np.array([ROLE_CODE[x] for x in px["role"][i + 1]], np.uint8)
    F = df.to_numpy(float)
    mu, sdv, good = train_stats(F, role == 1)
    Z = zscore(F, mu, sdv, good)
    yrs = {k: float(dd[role == v].sum() / 365.25) for k, v in ROLE_CODE.items()}
    return {"Z": Z.astype(np.float32), "r": r, "lo": lo, "hi": hi, "dd": dd, "role": role,
            "fund": daily_funding_pct(asset) / 100.0, "yrs_train": yrs["train"], "yrs_val": yrs["validation"],
            "yrs_test": yrs["test"], "dates": np.array(df.index, dtype=object), "feature_names": np.array(list(df.columns), dtype=object),
            "mu": mu, "sd": sdv, "good": good.astype(np.uint8), "asset": asset, "crypto": float(asset in CLUSTERS["crypto"]), "n_constant": int((~good).sum())}


def main(with_knn: bool = True) -> None:
    s = app_settings.load()
    out = WORK / "data"
    out.mkdir(parents=True, exist_ok=True)
    names0 = None
    for a in app_settings.asset_ids():
        d = build(a, s, with_knn=with_knn)
        names = list(d["feature_names"])
        if names0 is None:
            names0 = names
        assert names == names0, f"{a}: feature columns differ"
        sio.savemat(out / f"{a}_evo.mat", d, do_compression=True)
        print(f"{a}: {d['Z'].shape[0]} rows x {d['Z'].shape[1]} features ({d['n_constant']} empty on train rows), "
              f"{d['dates'][0]} .. {d['dates'][-1]}, years train {d['yrs_train']:.1f} / val {d['yrs_val']:.1f} / test {d['yrs_test']:.1f}",
              flush=True)


if __name__ == "__main__":
    main(with_knn="--no-knn" not in sys.argv)
