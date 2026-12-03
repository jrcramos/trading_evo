"""
Data for the evolutionary strategy research: one dataset per asset for REvo (MATLAB run_evo_assets).

One row per trading day t of each asset, everything known at the close of t (built by core/evo_inputs.feature_frame, the same builder
the app reads live): the make_inputs.m features (export_evo_features.m), the 16 Fibonacci readings and the extra groups (astral,
calendar, other markets); and the outcome of holding a position from the close of t to the close of t+1: return, worst / best intraday
move (for liquidation), calendar days (funding), and the year role of day t+1 in the asset's picked permutation
(core.year_splits.split_years). Features are standardised with the mean / sd of the asset's TRAIN rows only, clipped to +/-5; missing = 0.

    python -m scripts.research.evo.prep_evo_data          (after export_evo_features.m in MATLAB; train_assets.py does both)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from core import app_settings, evo_inputs                     # noqa: E402
from core.risk_limits import CLUSTERS                         # noqa: E402
from core.trade_costs import daily_funding_pct                # noqa: E402
from core.year_splits import split_years                      # noqa: E402

WORK = ROOT / "scripts" / "research" / "_work" / "evo"
FEAT = WORK / "features"
DATA = evo_inputs.DATA_DIR
ROLE_CODE = {"train": 1, "validation": 2, "test": 3}
EXTRA_GROUPS = evo_inputs.EXTRA_GROUPS


def roles_of(dates: np.ndarray, asset: str) -> np.ndarray:
    yrs = split_years(asset)
    y = pd.to_datetime(pd.Series(dates)).dt.year.to_numpy()
    return np.where(np.isin(y, yrs["test"]), "test", np.where(np.isin(y, yrs["validation"]), "validation", "train"))


def load_mat_features(asset: str):
    m = sio.loadmat(FEAT / f"{asset}_features.mat")
    names = [str(x[0]).strip() for x in np.ravel(m["feature_names"])]
    dates = [str(x).strip() for x in m["dates"]]
    return m["X"].astype(float), names, dates


def feature_frame(asset: str, s: dict | None = None, feat_dir: Path | None = None, groups: tuple = EXTRA_GROUPS):
    """Every input of every price date (core/evo_inputs.feature_frame, the builder the app uses) plus the year role of each price row."""
    df, px = evo_inputs.feature_frame(asset, feat_dir=feat_dir or FEAT, groups=groups)
    px["role"] = roles_of(px["dates"], asset)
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


def build(asset: str, s: dict | None = None) -> dict:
    df, px = feature_frame(asset, s)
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


def main() -> None:
    s = app_settings.load()
    out = WORK / "data"
    out.mkdir(parents=True, exist_ok=True)
    names0 = None
    for a in app_settings.asset_ids():
        d = build(a, s)
        names = list(d["feature_names"])
        if names0 is None:
            names0 = names
        assert names == names0, f"{a}: feature columns differ"
        sio.savemat(out / f"{a}_evo.mat", d, do_compression=True)
        print(f"{a}: {d['Z'].shape[0]} rows x {d['Z'].shape[1]} features ({d['n_constant']} empty on train rows), "
              f"{d['dates'][0]} .. {d['dates'][-1]}, years train {d['yrs_train']:.1f} / val {d['yrs_val']:.1f} / test {d['yrs_test']:.1f}",
              flush=True)


if __name__ == "__main__":
    main()
