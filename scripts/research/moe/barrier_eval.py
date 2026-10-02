# Research script (2026-10-02 mixture-of-experts study): trade-facing test (P4): how well do analog paths predict
# "take-profit before stop within 21 bars"?  Brackets are in units of the asset's 21-bar sigma (z units: s_t * sqrt(21)).
# Compares P(TP first) from: constant (training frequency), the volatility model's scaled paths, plain analog paths (A2), trust-weighted analog paths.
# Usage: python barrier_eval.py --ds ds_pool --eq devpool --years 2011-2015
import sys, argparse, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from core import moe_models as mm
from walk_forward import Data, WORK, EXPERTS, HAR_COLS
from moe_eval import block_bootstrap_rel

S21 = np.sqrt(21.0)
BRACKETS = {"TP1.0/SL0.5": (1.0, 0.5), "TP0.5/SL0.5": (0.5, 0.5)}


def first_hit(paths, tp, sl):
    """paths [n, 21] z-path (cumulative); tp, sl in z units. Returns 1 if +tp is hit before -sl, 0 if the stop is hit first, 0.5-less: NaN if neither."""
    up = paths >= tp
    dn = paths <= -sl
    iu = np.where(up.any(1), up.argmax(1), 99)
    idn = np.where(dn.any(1), dn.argmax(1), 99)
    out = np.where(iu < idn, 1.0, np.where(idn < iu, 0.0, np.nan))       # same bar: ambiguous (daily closes only), treated as neither
    return out


def p_tp_first(weights, Zpath, tp, sl):
    """weights [n, C], Zpath [n, C, 21] -> predicted P(TP first)."""
    n, C, _ = Zpath.shape
    hit = first_hit(Zpath.reshape(n * C, 21), tp, sl).reshape(n, C)
    w = np.where(np.isfinite(hit), weights, 0.0)
    num = (w * np.nan_to_num(hit)).sum(1)
    # neither/ambiguous paths are treated as "not TP first": the event is TP-before-SL OR neither -> we score only P(TP first)
    return (weights * (np.nan_to_num(hit) == 1.0)).sum(1) / np.maximum(weights.sum(1), 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default="ds")
    ap.add_argument("--eq", default="dev")
    ap.add_argument("--years", default="2011-2015")
    a = ap.parse_args()
    y0, y1 = (int(x) for x in a.years.split("-"))
    d = Data(WORK / f"{a.ds}.npz")
    Zfull = d.Zp.astype(np.float32)                                     # [Q, C, 21] candidate z-paths
    W = d.plain_weights()
    trust = np.load(WORK / f"eq_{a.eq}_T.npz", allow_pickle=True)["trust_w"]
    for name, (tp_s, sl_s) in BRACKETS.items():
        tp, sl = tp_s * S21, sl_s * S21
        real = first_hit(d.ypath, tp, sl)
        event = (real == 1.0).astype(float)
        print(f"\n== bracket {name}  (TP {tp:.2f} z, SL {sl:.2f} z)   base rate of 'TP first' {event[d.known].mean():.3f}")
        res = {}
        for Y in range(y0, y1 + 1):
            cutoff = np.datetime64(f"{Y}-01-01") - np.timedelta64(32, "D")
            tr = np.where((d.date < cutoff) & d.known)[0]
            te = np.where((d.year == Y) & d.known & np.isfinite(trust).any(1))[0]
            if len(te) == 0:
                continue
            const = event[tr].mean()
            # volatility model: scale-family of training paths; P(TP first | scale) interpolated on a grid
            m = mm.HarVol().fit(d.har_raw[tr], d.rv_over_s[tr], d.y[tr])
            grid = np.exp(np.linspace(-1.0, 1.0, 21))
            pg = np.array([(first_hit(d.ypath[tr] * g, tp, sl) == 1.0).mean() for g in grid])      # paths scaled by g ~ a vol-g world
            ls = m.log_scale(d.har_raw[te])                                     # predicted log(rv/s); typical ~ -0.05
            ref = np.median(m.log_scale(d.har_raw[tr]))
            pv = np.interp(np.exp(ls - ref), grid, pg)
            pa2 = p_tp_first(W[1][te], Zfull[te], tp, sl)
            pt = p_tp_first(np.where(np.isfinite(trust[te]), trust[te], 0), Zfull[te], tp, sl)
            for nme, pr in (("const", np.full(len(te), const)), ("vol model", pv), ("A2 plain", pa2), ("trust T_g", pt)):
                res.setdefault(nme, []).append(((pr - event[te]) ** 2, d.date[te]))
        base = np.concatenate([x[0] for x in res["const"]])
        dates = np.concatenate([x[1] for x in res["const"]])
        for nme, lst in res.items():
            br = np.concatenate([x[0] for x in lst])
            g, lo, hi = block_bootstrap_rel(br, base, dates, n=500)
            print(f"  {nme:10s} Brier {br.mean():.4f}   skill vs constant {100*g:+.2f}%  [{100*lo:+.2f}, {100*hi:+.2f}]")
        pv_b = np.concatenate([x[0] for x in res["vol model"]])
        for nme in ("A2 plain", "trust T_g"):
            br = np.concatenate([x[0] for x in res[nme]])
            g, lo, hi = block_bootstrap_rel(br, pv_b, dates, n=500)
            print(f"  {nme:10s} vs vol model: {100*g:+.2f}%  [{100*lo:+.2f}, {100*hi:+.2f}]")


if __name__ == "__main__":
    main()
