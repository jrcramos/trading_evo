"""
Training and application of the mixture of experts (canonical implementation; scripts/research/moe/ calls the same functions).

    fit_bundle(ds, rows)           fit every trainable expert on the given rows
    predict_bundle(bundle, ds)     the 21 experts' quantile curves [n, 21, 4, 19] for any rows
    run_chain(ds, years)           annual walk-forward: each year's experts are fit on earlier years only -> out-of-sample curves
    fit_final(ds, EQ_oos)          experts on every known row + the gate on the out-of-sample curves -> a MoEBundle ready to save

Offline command (about 2 h on a GPU: it re-runs the whole out-of-sample chain):  python -m core.moe_train
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from core import moe_data as md
from core import moe_models as mm
from core.moe_dataset import EXPERTS, HAR_COLS, QRY_COLS, Dataset
from core.moe_pool import POOL_PAIR_FEATURES

logger = logging.getLogger("OmniKNN-MoE")

EMBARGO = np.timedelta64(32, "D")
LEGACY_ASSETS = ["BTC", "ETH", "GOLD", "GOOGL", "JPY_USD", "MSTR", "NVDA", "SP500", "BRK_B"]    # models saved before meta["assets"] existed
FIRST_OOS = 2008
HALF_LIFE_Y = 3.0
GATE_L2 = 0.03
TRUST_EPOCHS = 15
NN_EPOCHS = 30
SEEDS = 2
MIN_REGION_ROWS = 800


@dataclass
class Bundle:
    """Everything the experts need at prediction time (the gate is separate)."""
    trust: Dict[str, List[mm.TrustNet]] = field(default_factory=dict)
    scale: Dict[str, List[mm.ScaleNet]] = field(default_factory=dict)
    scale_base: Dict[str, np.ndarray] = field(default_factory=dict)
    b_curve: Dict[str, np.ndarray] = field(default_factory=dict)          # g / lo / mid / hi
    b_asset: Dict[int, np.ndarray] = field(default_factory=dict)
    har: Dict[str, mm.HarVol] = field(default_factory=dict)               # g / lo / mid / hi / an
    sp: Optional[mm.Standardizer] = None
    sq: Optional[mm.Standardizer] = None
    sh: Optional[mm.Standardizer] = None
    n_rows: int = 0


def _region_rows(ds: Dataset, itr: np.ndarray) -> Dict[str, np.ndarray]:
    out = {}
    for r, sel in ds.regime_masks().items():
        rows = itr[sel[itr]]
        out[r] = rows if len(rows) >= MIN_REGION_ROWS else itr
    return out


def fit_bundle(ds: Dataset, itr: np.ndarray, val_from: Optional[np.datetime64] = None, groups: Sequence[str] = "TNBV", seeds: int = SEEDS,
               trust_epochs: int = TRUST_EPOCHS, nn_epochs: int = NN_EPOCHS) -> Bundle:
    """Fit the trainable experts on rows `itr` (all with known outcomes). `val_from`: start of the early-stopping year of the neural experts."""
    b = Bundle(n_rows=len(itr))
    regs = _region_rows(ds, itr)
    if "T" in groups:
        b.sp = mm.Standardizer().fit(ds.pair[itr], ds.cmask[itr])
        b.sq = mm.Standardizer().fit(ds.qry_raw[itr])
        P = b.sp(ds.pair)
        P[~ds.cmask] = 0.0
        Q = b.sq(ds.qry_raw)
    if "N" in groups:
        b.sh = mm.Standardizer().fit(ds.har_raw[itr])
        H = b.sh(ds.har_raw)
    for r, rows in regs.items():
        if "T" in groups:
            b.trust[r] = [mm.fit_trust(P[rows], Q[rows], ds.cmask[rows], ds.Zc[rows], ds.y[rows], epochs=trust_epochs, seed=s)[0] for s in range(seeds)]
        if "N" in groups:
            base = mm.empirical_curve(ds.y[rows])
            b.scale_base[r] = base
            val = (ds.date[rows] >= val_from) if val_from is not None else (ds.date[rows] >= ds.date[rows].max() - np.timedelta64(365, "D"))
            b.scale[r] = [mm.fit_scalenet_es(H[rows], ds.y[rows], base, val, max_epochs=nn_epochs, seed=s)[0] for s in range(seeds)]
        if "B" in groups:
            b.b_curve[r] = mm.empirical_curve(ds.y[rows])
        if "V" in groups:
            b.har[r] = mm.HarVol().fit(ds.har_raw[rows], ds.rv_over_s[rows], ds.y[rows])
    if "B" in groups:
        gen = mm.empirical_curve(ds.y[itr])
        for a in range(len(md.ASSETS)):
            ra = itr[ds.asset_id[itr] == a]
            b.b_asset[a] = mm.empirical_curve(ds.y[ra]) if len(ra) >= 300 else gen
    if "V" in groups:
        X_an = np.column_stack([ds.har_raw, ds.analog_stat_features()])
        b.har["an"] = mm.HarVol().fit(X_an[itr], ds.rv_over_s[itr], ds.y[itr])
    return b


def predict_bundle(b: Bundle, ds: Dataset, rows: np.ndarray, groups: Sequence[str] = "ATNBV", return_trust: bool = False):
    """Quantile curves [len(rows), 21, 4, 19] (NaN for experts of groups not requested / not fitted)."""
    EQ = np.full((len(rows), len(EXPERTS), len(md.H_GRID), mm.NT), np.nan, dtype=np.float32)
    nm = {e: i for i, e in enumerate(EXPERTS)}
    sub = _subset(ds, rows)
    trust_w = None
    if "A" in groups:
        for i, w in enumerate(sub.plain_weights()):
            EQ[:, nm[f"A{i+1}"]] = mm.quantiles_from_weights(sub.Zc, w)
    if "T" in groups and b.trust:
        P = b.sp(sub.pair)
        P[~sub.cmask] = 0.0
        Q = b.sq(sub.qry_raw)
        for r, nets in b.trust.items():
            Wt = np.mean([mm.trust_weights(n, P, Q, sub.cmask) for n in nets], 0)
            EQ[:, nm[f"T_{r}"]] = mm.quantiles_from_weights(sub.Zc, Wt)
            if r == "g":
                trust_w = Wt
    if "N" in groups and b.scale:
        H = b.sh(sub.har_raw)
        for r, nets in b.scale.items():
            EQ[:, nm[f"N_{r}"]] = np.mean([mm.predict_quantile(n, H) for n in nets], 0)
    if "B" in groups and b.b_curve:
        for r, c in b.b_curve.items():
            EQ[:, nm[f"B_{r}"]] = c[None]
        for i, a in enumerate(sub.asset_id):
            EQ[i, nm["B_asset"]] = b.b_asset.get(int(a), b.b_curve["g"])
    if "V" in groups and b.har:
        for r, m in b.har.items():
            if r == "an":
                continue
            EQ[:, nm[f"V_{r}"]] = m.predict(sub.har_raw)
        if "an" in b.har:
            EQ[:, nm["V_an"]] = b.har["an"].predict(np.column_stack([sub.har_raw, sub.analog_stat_features()]))
    return (EQ, trust_w) if return_trust else EQ


def _subset(ds: Dataset, rows: np.ndarray) -> Dataset:
    from core.moe_dataset import ARRAY_KEYS
    arrays = {k: getattr(ds, k)[rows] for k in ARRAY_KEYS if hasattr(ds, k)}
    return Dataset(arrays, ds.qnames, ds.pair_names)


# ---------------------------------------------------------------------------------------------------
# Walk-forward chain and gate
# ---------------------------------------------------------------------------------------------------
def finished_before(ds: Dataset, start: np.datetime64) -> np.ndarray:
    """Rows usable for a model that starts predicting at `start`: dated at least EMBARGO before it AND whose 21-bar outcome ended strictly
    before it. The calendar embargo alone is not enough: 21 bars can span more than 32 calendar days (exchange holidays, data gaps)."""
    m = ds.known & (ds.date < start - EMBARGO)
    y_end = getattr(ds, "y_end", None)
    if y_end is None:                                                     # a dataset saved before y_end existed
        if not getattr(ds, "_warned_no_y_end", False):
            logger.warning("dataset has no outcome end dates (y_end): training rows are filtered by the %s-day embargo only", EMBARGO.astype(int))
            ds._warned_no_y_end = True
        return m
    return m & (y_end < start)


def run_chain(ds: Dataset, years: Sequence[int], groups: Sequence[str] = "ATNBV", seeds: int = SEEDS,
              progress: Optional[Callable[[str], None]] = None, **kw) -> Tuple[np.ndarray, np.ndarray]:
    """Each year's experts are fit on rows whose outcome ended before the year (finished_before) and predict that year's rows."""
    EQ = np.full((ds.n, len(EXPERTS), len(md.H_GRID), mm.NT), np.nan, dtype=np.float32)
    trust_w = np.full((ds.n, ds.c_idx.shape[1]), np.nan, dtype=np.float32)
    t0 = time.time()
    for k in years:
        cutoff = np.datetime64(f"{k}-01-01") - EMBARGO
        itr = np.where(finished_before(ds, np.datetime64(f"{k}-01-01")))[0]
        ite = np.where(ds.year == k)[0]
        if len(itr) < 1500 or len(ite) == 0:
            continue
        b = fit_bundle(ds, itr, val_from=cutoff - np.timedelta64(365, "D"), groups=[g for g in groups if g != "A"], seeds=seeds, **kw)
        eq, tw = predict_bundle(b, ds, ite, groups, return_trust=True)
        EQ[ite] = eq
        if tw is not None:
            trust_w[ite] = tw
        msg = f"{k}: train {len(itr)} test {len(ite)} ({time.time()-t0:.0f}s)"
        logger.info(msg)
        if progress:
            progress(msg)
    return EQ, trust_w


def gate_training_rows(ds: Dataset, EQ: np.ndarray, names: Sequence[str], before: np.datetime64) -> np.ndarray:
    idx = [EXPERTS.index(n) for n in names]
    finite = np.isfinite(EQ[:, idx]).all((1, 2, 3))
    return np.where(finite & (ds.year >= FIRST_OOS) & finished_before(ds, before))[0]


def fit_gate_at(ds: Dataset, EQ: np.ndarray, names: Sequence[str], before: np.datetime64, l2: float = GATE_L2, seed: int = 0) -> Optional[mm.Gate]:
    """The gate as it would be fit at the start of `before`: on out-of-sample curves of earlier rows, recency half-life 3 years."""
    idx = [EXPERTS.index(n) for n in names]
    tr = gate_training_rows(ds, EQ, names, before)
    if len(tr) < 800:
        return None
    age = (before - ds.date[tr]).astype(float) / 365.25
    rw = 0.5 ** (age / HALF_LIFE_Y)
    return mm.fit_gate(ds.gate_inputs(tr), EQ[tr][:, idx], ds.y[tr], row_w=rw, l2=l2, seed=seed)


def mix(gate: mm.Gate, ds: Dataset, EQ: np.ndarray, names: Sequence[str], rows: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    idx = [EXPERTS.index(n) for n in names]
    g = mm.gate_weights(gate, ds.gate_inputs(rows))
    return np.einsum("qe,qeht->qht", g, EQ[rows][:, idx]), g


def fit_final(ds: Dataset, EQ: np.ndarray, groups: Sequence[str] = "TNBV", seeds: int = SEEDS, names: Optional[Sequence[str]] = None,
              l2: float = GATE_L2, extra_meta: Optional[Dict] = None) -> MoEBundle:
    """Experts on EVERY row with a known outcome, gate on all out-of-sample curves (EQ from run_chain, same dataset)."""
    last = ds.date[ds.known].max()
    itr = np.where(ds.known)[0]
    bundle = fit_bundle(ds, itr, val_from=last - np.timedelta64(365, "D"), groups=groups, seeds=seeds)
    names = list(names) if names else [e for e in EXPERTS if np.isfinite(EQ[:, EXPERTS.index(e)]).any()]
    before = last + np.timedelta64(1, "D") + EMBARGO
    gate = fit_gate_at(ds, EQ, names, before=before, l2=l2)
    if gate is None:
        raise RuntimeError("not enough out-of-sample rows to fit the gate")
    meta = {"trained_through": str(last), "assets": list(md.ASSETS), "n_rows": int(len(itr)), "n_oos_rows": int(len(gate_training_rows(ds, EQ, names, before))), "seeds": seeds,
            "gate_l2": l2, "first_oos_year": FIRST_OOS,
            "created": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "design": "pooled analog library; experts A, T, N, B, V; gate on out-of-sample curves"}
    if extra_meta:
        meta.update(extra_meta)
    return MoEBundle(bundle, gate, names, meta)


# ---------------------------------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------------------------------
@dataclass
class MoEBundle:
    bundle: Bundle
    gate: mm.Gate
    gate_experts: List[str]
    meta: Dict


def _std_state(s: Optional[mm.Standardizer]):
    return None if s is None else s.state()


def save_moe(m: MoEBundle, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    b = m.bundle
    nets = {
        "trust": {r: [n.state_dict() for n in lst] for r, lst in b.trust.items()},
        "scale": {r: [n.state_dict() for n in lst] for r, lst in b.scale.items()},
        "gate": m.gate.state_dict(),
    }
    torch.save(nets, out_dir / "nets.pt")
    shapes = {"n_pair": len(POOL_PAIR_FEATURES), "n_query": len(QRY_COLS), "n_har": len(HAR_COLS), "n_gate_in": int(m.gate.lin.in_features)}
    js = {
        "meta": m.meta, "shapes": shapes, "gate_experts": m.gate_experts,
        "sp": _std_state(b.sp), "sq": _std_state(b.sq), "sh": _std_state(b.sh),
        "b_curve": {r: c.tolist() for r, c in b.b_curve.items()}, "b_asset": {str(a): c.tolist() for a, c in b.b_asset.items()},
        "har": {r: h.state() for r, h in b.har.items()}, "n_rows": b.n_rows,
    }
    (out_dir / "meta.json").write_text(json.dumps(js), encoding="utf-8")


def load_moe(out_dir: Path) -> Optional[MoEBundle]:
    out_dir = Path(out_dir)
    mp_, np_ = out_dir / "meta.json", out_dir / "nets.pt"
    if not mp_.exists() or not np_.exists():
        return None
    js = json.loads(mp_.read_text(encoding="utf-8"))
    trained_on = (js.get("meta") or {}).get("assets", LEGACY_ASSETS)
    if list(trained_on) != list(md.ASSETS):                         # asset indices / one-hots would be shifted: refuse, do not mis-serve
        raise ValueError(f"models/moe was trained on {trained_on}, the app now has {md.ASSETS}: retrain with python -m core.moe_train")
    nets = torch.load(np_, map_location="cpu", weights_only=True)
    sh = js["shapes"]
    b = Bundle(n_rows=int(js.get("n_rows", 0)))
    b.sp = mm.Standardizer.from_state(js["sp"]) if js.get("sp") else None
    b.sq = mm.Standardizer.from_state(js["sq"]) if js.get("sq") else None
    b.sh = mm.Standardizer.from_state(js["sh"]) if js.get("sh") else None
    for r, lst in nets["trust"].items():
        b.trust[r] = []
        for st in lst:
            n = mm.TrustNet(sh["n_pair"], sh["n_query"])
            n.load_state_dict(st)
            n.eval()
            b.trust[r].append(n.to(mm.DEV))
    for r, lst in nets["scale"].items():
        b.scale[r] = []
        for st in lst:
            n = mm.ScaleNet(sh["n_har"], np.zeros((mm.NH, mm.NT), dtype=np.float32))
            n.load_state_dict(st)
            n.eval()
            b.scale[r].append(n.to(mm.DEV))
    b.b_curve = {r: np.asarray(c, dtype=np.float32) for r, c in js["b_curve"].items()}
    b.b_asset = {int(a): np.asarray(c, dtype=np.float32) for a, c in js["b_asset"].items()}
    b.har = {r: mm.HarVol.from_state(h) for r, h in js["har"].items()}
    gate = mm.Gate(sh["n_gate_in"], len(js["gate_experts"]))
    gate.load_state_dict(nets["gate"])
    gate.eval()
    return MoEBundle(b, gate.to(mm.DEV), list(js["gate_experts"]), js["meta"])


# ---------------------------------------------------------------------------------------------------
# Command line: the yearly retrain (rebuilds the dataset, re-runs the whole out-of-sample chain, fits the final models, rewrites the evidence)
# ---------------------------------------------------------------------------------------------------
OOS_PATH = md.ROOT_DIR / "data_cache" / "moe_oos_curves.npz"      # the chain's out-of-sample curves of the last retrain (local only, gitignored)


def save_oos(ds: Dataset, EQ: np.ndarray, path: Path = OOS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, EQ=EQ, asset_id=ds.asset_id, date=ds.date.astype("datetime64[D]"), experts=np.array(EXPERTS))


def load_oos(ds: Dataset, path: Path = OOS_PATH) -> np.ndarray:
    """Saved out-of-sample curves aligned to `ds` by (asset, date); rows the saved run did not have stay NaN."""
    z = np.load(path)
    if [str(e) for e in z["experts"]] != list(EXPERTS):
        raise ValueError(f"{path} was written with a different expert list; run the full retrain")
    saved = {(int(a), int(d)): i for i, (a, d) in enumerate(zip(z["asset_id"], z["date"].astype("datetime64[D]").astype(np.int64)))}
    EQ = np.full((ds.n,) + z["EQ"].shape[1:], np.nan, dtype=np.float32)
    rows = [(i, saved.get((int(a), int(d)))) for i, (a, d) in enumerate(zip(ds.asset_id, ds.date.astype("datetime64[D]").astype(np.int64)))]
    hit = np.array([(i, j) for i, j in rows if j is not None], dtype=np.int64).reshape(-1, 2)
    EQ[hit[:, 0]] = z["EQ"][hit[:, 1]]
    return EQ


def write_report(ds: Dataset, EQ: np.ndarray, moe: MoEBundle, first_test_year: int) -> Dict:
    from core import moe_eval
    from core.moe_engine import REPORT_PATH

    rep = moe_eval.build_report(ds, EQ, moe.gate_experts, moe.meta["trained_through"], first_test_year)
    REPORT_PATH.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return rep


def main(argv: Optional[Sequence[str]] = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Train the mixture-of-experts range engine (about 2 hours on a GPU).")
    ap.add_argument("--seeds", type=int, default=SEEDS)
    ap.add_argument("--first-test-year", type=int, default=2016, help="first year of the out-of-time evidence window")
    ap.add_argument("--report-only", action="store_true",
                    help="only rewrite the evidence report from the saved models and out-of-sample curves of the last retrain (about 5 minutes)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    from core import moe_pool as mp
    from core.moe_dataset import build_training
    from core.moe_engine import MODEL_DIR

    t0 = time.time()
    panels = md.build_all(md.ASSETS, drop_last="auto")
    lib = mp.build_library(panels)
    ds = build_training(panels, lib)
    print(f"dataset: {ds.n} queries ({time.time()-t0:.0f}s)", flush=True)
    if a.report_only:
        moe = load_moe(MODEL_DIR)
        if moe is None or not OOS_PATH.exists():
            raise SystemExit(f"--report-only needs {MODEL_DIR} and {OOS_PATH} from a full retrain")
        EQ = load_oos(ds)
    else:
        EQ, _ = run_chain(ds, range(FIRST_OOS, int(ds.year.max()) + 1), "ATNBV", a.seeds, progress=lambda m: print(m, flush=True))
        save_oos(ds, EQ)                                                 # before anything else can fail: the chain is the expensive part
        moe = fit_final(ds, EQ, seeds=a.seeds)
        save_moe(moe, MODEL_DIR)
        print(f"saved {MODEL_DIR}  trained through {moe.meta['trained_through']} ({time.time()-t0:.0f}s)", flush=True)
    rep = write_report(ds, EQ, moe, a.first_test_year)
    print("evidence:", json.dumps(rep["confirmation"]["pooled"]))


if __name__ == "__main__":
    main()
