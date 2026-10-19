# Research helper (2026-10-16 study, rev. 2026-10-17): shared loaders, scoring and the pooled block-bootstrap verdict used by the
# exotic-framework workstreams (test_bp_and_mapic.py, test_gw_pool.py, test_distdf_mole.py, test_gpedm_shrec.py, test_gw_tpp_radar.py).
# Protocol is the same as every other script here: causal features only, analog search sees only bars whose 21-bar outcome was
# already known, accuracy is scored against "always long".
#
# Acceptance rule (fixed in advance, mirrors exp_common.py): a candidate is ACCEPTED only if, POOLED over all assets,
#   mean(candidate correct - reference correct) > 0, the 95% block-bootstrap CI (21-day blocks over the pooled calendar,
#   2000 draws) excludes 0, and the difference is > 0 in BOTH 2016-2020 and 2021-2026.
# Rows may overlap (consecutive days); the 21-day block bootstrap is what accounts for that dependence.
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.timesfm_backtest import ASSETS, load_closes, parse_dates  # noqa: E402
from core.validation import MATLAB_DATA_DIR  # noqa: E402

WORK = Path(__file__).resolve().parent / "_work"
WORK.mkdir(exist_ok=True)

H = 21
TEST_START = pd.Timestamp("2016-01-01")
HALF_SPLIT = pd.Timestamp("2021-01-01")


@dataclass
class AssetData:
    aid: str
    dates: pd.DatetimeIndex
    p: np.ndarray      # close
    lp: np.ndarray     # log close
    lr: np.ndarray     # log return (lr[0] = 0)
    fwd: np.ndarray    # simple 21-bar forward return, NaN for the last H bars
    vol: np.ndarray    # trailing 63-bar std of lr, includes bar t (causal)


def load_asset(aid: str) -> AssetData:
    s = load_closes(aid)
    s = s[s > 0]
    p = s.values.astype(float)
    lp = np.log(p)
    lr = np.r_[0.0, np.diff(lp)]
    n = len(p)
    fwd = np.full(n, np.nan)
    fwd[: n - H] = p[H:] / p[:-H] - 1.0
    vol = pd.Series(lr).rolling(63, min_periods=21).std().values
    return AssetData(aid, s.index, p, lp, lr, fwd, vol)


def load_ohlc(aid: str) -> pd.DataFrame:
    """Open/High/Low/Close indexed exactly like load_asset (same parsing, dedupe and positive-close filter)."""
    a = aid.strip().upper()
    path = Path(MATLAB_DATA_DIR) / f"{a}_1d.csv"
    if a in ("BTC", "BTCUSDT") and (Path(MATLAB_DATA_DIR) / "BTCUSDT_1d.csv").exists():
        path = Path(MATLAB_DATA_DIR) / "BTCUSDT_1d.csv"
    df = pd.read_csv(path)
    idx = parse_dates(df.iloc[:, 0])
    out = df[["Open", "High", "Low", "Close"]].astype(float).set_axis(idx, axis=0)
    out = out[~out.index.isna()]
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out[out["Close"] > 0]


def parse_assets(arg):
    if not arg:
        return list(ASSETS)
    out = [a.strip().upper() for a in arg.split(",") if a.strip()]
    bad = [a for a in out if a not in ASSETS]
    if bad:
        raise SystemExit(f"unknown assets {bad}; valid: {ASSETS}")
    return out


def znorm_rows(x: np.ndarray, L: int) -> np.ndarray:
    """(N, L) z-normalised trailing windows, row r ends at bar r. First L-1 rows are NaN."""
    N = len(x)
    out = np.full((N, L), np.nan)
    if N < L:
        return out
    W = sliding_window_view(x, L)
    mu = W.mean(1, keepdims=True)
    sd = W.std(1, keepdims=True)
    out[L - 1:] = (W - mu) / np.where(sd < 1e-12, 1.0, sd)
    return out


def split_years(aid: str) -> dict:
    """The asset's PICKED train / validation / test years (core/year_splits.py, the user's method: one fixed seed per asset, the same
    10 permutations forever, verified on every load). Years newer than the permutation file are train years. Every research script must
    use these sets for train / validation / test decisions, never its own year blocks."""
    from core import year_splits
    obj = year_splits.ensure(aid)
    p = year_splits.picked(aid)
    if p is None:
        raise RuntimeError(f"{aid}: no picked year permutation yet (run its Scenario 2 first)")
    p = year_splits.with_new_years(p, obj, year_splits.asset_years(aid)["all"])
    return {"train": list(p["train"]), "validation": list(p["validation"]), "test": list(p["test"])}


def year_roles(dates, aid: str) -> np.ndarray:
    """'train' / 'validation' / 'test' for each date (by calendar year) under the asset's picked permutation."""
    s = split_years(aid)
    y = pd.DatetimeIndex(dates).year
    out = np.full(len(y), "train", dtype=object)
    out[np.isin(y, s["validation"])] = "validation"
    out[np.isin(y, s["test"])] = "test"
    return out


def test_indices(a: AssetData, warm: int = 504) -> np.ndarray:
    n = len(a.p)
    ok = (a.dates >= TEST_START) & (np.arange(n) >= warm) & (np.arange(n) < n - H)
    return np.where(ok)[0]


def knn_direction(Wn: np.ndarray, fwd: np.ndarray, t: int, L: int, k: int = 15) -> int:
    """Baseline analog voice: z-norm shape (== Pearson) KNN over bars whose outcome is known by t."""
    hi = t - H
    lo = L - 1
    if hi - lo < k + 5:
        return 0
    d = ((Wn[lo:hi + 1] - Wn[t]) ** 2).sum(1)
    nb = np.argpartition(d, k)[:k] + lo
    return 1 if np.median(fwd[nb]) >= 0 else -1


def thin_acc(df: pd.DataFrame, col: str, active_col: str = None, step: int = H) -> float:
    """Mean over `step` phase offsets of the accuracy on non-overlapping trades (descriptive only; verdicts use block_boot)."""
    accs = []
    for off in range(step):
        sub = df.iloc[off::step]
        if active_col is not None:
            sub = sub[sub[active_col]]
        if len(sub):
            accs.append((sub[col] == sub["actual"]).mean() * 100.0)
    return float(np.mean(accs)) if accs else float("nan")


# ----------------------------------------------------------------------------- pooled block-bootstrap verdict
def _blocks(dates):
    d = pd.DatetimeIndex(dates).values.astype("datetime64[D]").astype(np.int64)
    return np.unique(d // H, return_inverse=True)[1]


def block_boot(dates, diff, n=2000, seed=0):
    """Mean and 95% CI of `diff` (per-row paired differences) with a 21-day block bootstrap over the pooled calendar."""
    inv = _blocks(dates)
    nb = inv.max() + 1
    s = np.bincount(inv, weights=diff, minlength=nb)
    c = np.bincount(inv, minlength=nb).astype(float)
    idx = np.random.default_rng(seed).integers(0, nb, (n, nb))
    d = s[idx].sum(1) / c[idx].sum(1)
    return float(diff.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def block_boot_groups(dates, val, mask, n=2000, seed=0):
    """CI for mean(val[mask]) - mean(val[~mask]) (unpaired, same block bootstrap). Used to test whether a gate separates good bars from bad."""
    inv = _blocks(dates)
    nb = inv.max() + 1
    sa = np.bincount(inv, weights=val * mask, minlength=nb)
    ca = np.bincount(inv, weights=mask.astype(float), minlength=nb)
    sb = np.bincount(inv, weights=val * ~mask, minlength=nb)
    cb = np.bincount(inv, weights=(~mask).astype(float), minlength=nb)
    idx = np.random.default_rng(seed).integers(0, nb, (n, nb))
    with np.errstate(invalid="ignore", divide="ignore"):
        d = sa[idx].sum(1) / ca[idx].sum(1) - sb[idx].sum(1) / cb[idx].sum(1)
    d = d[np.isfinite(d)]
    obs = val[mask].mean() - val[~mask].mean()
    return float(obs), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def verdict(name, dates, cand_correct, ref_correct, ref_name="long", verbose=True):
    """Pooled accept/reject of `cand` vs `ref` (both 0/1 correctness arrays on the same rows)."""
    dates = pd.DatetimeIndex(dates)
    cand, ref = np.asarray(cand_correct, float), np.asarray(ref_correct, float)
    diff = cand - ref
    mean, lo, hi = block_boot(dates, diff)
    early, late = dates < HALF_SPLIT, dates >= HALF_SPLIT
    d_e = diff[early].mean() if early.sum() > 50 else np.nan
    d_l = diff[late].mean() if late.sum() > 50 else np.nan
    yrs = pd.Series(diff).groupby(dates.year).mean()
    r = {"name": name, "ref": ref_name, "n": len(diff), "acc": cand.mean() * 100, "acc_ref": ref.mean() * 100,
         "diff_pp": mean * 100, "ci_lo": lo * 100, "ci_hi": hi * 100, "d_16_20": d_e * 100, "d_21_26": d_l * 100,
         "yrs_better": f"{(yrs > 0).sum()}/{len(yrs)}"}
    r["ACCEPT"] = bool(mean > 0 and lo > 0 and d_e > 0 and d_l > 0)
    if verbose:
        print(f"  {name:28s} vs {ref_name:10s} n={r['n']:6d} acc {r['acc']:5.2f}% vs {r['acc_ref']:5.2f}% | diff {r['diff_pp']:+5.2f}pp "
              f"CI [{r['ci_lo']:+5.2f},{r['ci_hi']:+5.2f}] | 16-20 {r['d_16_20']:+5.2f} 21-26 {r['d_21_26']:+5.2f} | years+ {r['yrs_better']} | ACCEPT={r['ACCEPT']}", flush=True)
    return r


def stamp(name: str, df: pd.DataFrame) -> None:
    path = WORK / name
    df.to_csv(path, index=False)
    print(f"[saved] {path}")
