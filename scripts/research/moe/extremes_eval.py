# Research script (2026-10-02 mixture-of-experts study): stop-loss-relevant test. How far can the price go AGAINST a trade inside the 21 bars
# (lowest close for a long, highest close for a short)? Quantile (pinball) loss of the running minimum / maximum of the 21-bar z-path:
# volatility model (past z-paths scaled by the predicted volatility) vs plain analog paths vs trust-weighted analog paths.
# Usage: python extremes_eval.py --ds ds_pool --eq devpool --years 2011-2015
import sys, argparse, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
from core import moe_models as mm
from walk_forward import Data, WORK
from moe_eval import block_bootstrap_rel, TAUS


def pin(q, y):
    e = y[:, None] - q
    t = TAUS[None, :]
    return np.maximum(t * e, (t - 1) * e).mean(1)


def wq(vals, w):
    """weighted quantiles on the tau grid: vals [n, C], w [n, C] -> [n, T]"""
    z = torch.as_tensor(vals[:, :, None], dtype=torch.float32)
    return mm.weighted_quantiles(z, torch.as_tensor(w, dtype=torch.float32), torch.as_tensor(TAUS))[:, 0, :].numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default="ds_pool")
    ap.add_argument("--eq", default="devpool")
    ap.add_argument("--years", default="2011-2015")
    a = ap.parse_args()
    y0, y1 = (int(x) for x in a.years.split("-"))
    d = Data(WORK / f"{a.ds}.npz")
    Zf = d.Zp.astype(np.float32)
    W2 = d.plain_weights()[1]
    trust = np.load(WORK / f"eq_{a.eq}_T.npz", allow_pickle=True)["trust_w"]
    have = np.isfinite(trust).any(1)
    cmin, cmax = np.nanmin(Zf, axis=2), np.nanmax(Zf, axis=2)
    cmin, cmax = np.minimum(cmin, 0.0), np.maximum(cmax, 0.0)       # the path starts at 0
    ymin, ymax = np.minimum(d.ypath.min(1), 0.0), np.maximum(d.ypath.max(1), 0.0)
    res = {}
    for Y in range(y0, y1 + 1):
        cutoff = np.datetime64(f"{Y}-01-01") - np.timedelta64(32, "D")
        tr = np.where((d.date < cutoff) & d.known)[0]
        te = np.where((d.year == Y) & d.known & have)[0]
        if len(te) == 0:
            continue
        m = mm.HarVol().fit(d.har_raw[tr], d.rv_over_s[tr], d.y[tr])
        ref = np.median(m.log_scale(d.har_raw[tr]))
        scale = np.exp(m.log_scale(d.har_raw[te]) - ref)
        # volatility model: training paths' extreme, scaled
        qmin_tr = np.quantile(np.minimum(d.ypath[tr].min(1), 0.0), TAUS)
        qmax_tr = np.quantile(np.maximum(d.ypath[tr].max(1), 0.0), TAUS)
        tw = np.where(np.isfinite(trust[te]), trust[te], 0)
        for side, ytrue, qtr, cext in (("min (worst close, matters for a long)", ymin, qmin_tr, cmin), ("max (best close, matters for a short)", ymax, qmax_tr, cmax)):
            out = res.setdefault(side, {"const": [], "vol model": [], "A2 plain": [], "trust T_g": []})
            out["const"].append(pin(np.tile(qtr, (len(te), 1)), ytrue[te]))
            out["vol model"].append(pin(scale[:, None] * qtr[None, :], ytrue[te]))
            out["A2 plain"].append(pin(wq(cext[te], W2[te]), ytrue[te]))
            out["trust T_g"].append(pin(wq(cext[te], tw), ytrue[te]))
        res.setdefault("_dates", []).append(d.date[te])
    dates = np.concatenate(res.pop("_dates"))
    for side, out in res.items():
        print(f"\n== running {side}: pinball over tau grid (z units, lower is better), years {y0}-{y1}")
        base = np.concatenate(out["const"])
        for nme, lst in out.items():
            l = np.concatenate(lst)
            g, lo, hi = block_bootstrap_rel(l, base, dates, n=500)
            print(f"  {nme:10s} {l.mean():.4f}  vs constant {100*g:+.2f}%  [{100*lo:+.2f}, {100*hi:+.2f}]")
        pv = np.concatenate(out["vol model"])
        for nme in ("A2 plain", "trust T_g"):
            l = np.concatenate(out[nme])
            g, lo, hi = block_bootstrap_rel(l, pv, dates, n=500)
            print(f"  {nme:10s} vs vol model {100*g:+.2f}%  [{100*lo:+.2f}, {100*hi:+.2f}]")


if __name__ == "__main__":
    main()
