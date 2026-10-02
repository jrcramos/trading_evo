# Research script (2026-10-02 mixture-of-experts study): does the analog probability of 'take-profit before stop' ADD information
# to the volatility model's probability? Walk-forward logistic stacking: event ~ logit(P_vol) [+ logit(P_analog)], fitted on earlier years only.
# Usage: python barrier_stack.py --ds ds_pool --eq devpool --years 2011-2015
import sys, argparse, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from sklearn.linear_model import LogisticRegression
from core import moe_models as mm
from walk_forward import Data, WORK
from barrier_eval import first_hit, p_tp_first, S21, BRACKETS
from moe_eval import block_bootstrap_rel


def logit(p):
    p = np.clip(p, 0.02, 0.98)
    return np.log(p / (1 - p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default="ds_pool")
    ap.add_argument("--eq", default="devpool")
    ap.add_argument("--years", default="2011-2015")
    ap.add_argument("--first-fit-year", type=int, default=2008)
    a = ap.parse_args()
    y0, y1 = (int(x) for x in a.years.split("-"))
    d = Data(WORK / f"{a.ds}.npz")
    Zfull = d.Zp.astype(np.float32)
    W2 = d.plain_weights()[1]
    trust = np.load(WORK / f"eq_{a.eq}_T.npz", allow_pickle=True)["trust_w"]
    have = np.isfinite(trust).any(1)
    for name, (tp_s, sl_s) in BRACKETS.items():
        tp, sl = tp_s * S21, sl_s * S21
        event = (first_hit(d.ypath, tp, sl) == 1.0).astype(float)
        n = d.n
        PV, PA, PT = (np.full(n, np.nan) for _ in range(3))
        for Y in range(a.first_fit_year, y1 + 1):                       # out-of-sample component probabilities for every year
            cutoff = np.datetime64(f"{Y}-01-01") - np.timedelta64(32, "D")
            tr = np.where((d.date < cutoff) & d.known)[0]
            te = np.where((d.year == Y) & d.known & have)[0]
            if len(tr) < 1500 or len(te) == 0:
                continue
            m = mm.HarVol().fit(d.har_raw[tr], d.rv_over_s[tr], d.y[tr])
            grid = np.exp(np.linspace(-1.0, 1.0, 21))
            pg = np.array([(first_hit(d.ypath[tr] * g, tp, sl) == 1.0).mean() for g in grid])
            ref = np.median(m.log_scale(d.har_raw[tr]))
            PV[te] = np.interp(np.exp(m.log_scale(d.har_raw[te]) - ref), grid, pg)
            PA[te] = p_tp_first(W2[te], Zfull[te], tp, sl)
            PT[te] = p_tp_first(np.where(np.isfinite(trust[te]), trust[te], 0), Zfull[te], tp, sl)
        out = {"vol only": [], "vol + A2": [], "vol + trust": [], "constant": []}
        dates = []
        for Y in range(y0, y1 + 1):
            cutoff = np.datetime64(f"{Y}-01-01") - np.timedelta64(32, "D")
            tr = np.where((d.date < cutoff) & d.known & np.isfinite(PV) & np.isfinite(PA) & np.isfinite(PT))[0]
            te = np.where((d.year == Y) & d.known & np.isfinite(PV) & np.isfinite(PA) & np.isfinite(PT))[0]
            if len(tr) < 1000 or len(te) == 0:
                continue
            ytr, yte = event[tr], event[te]
            out["constant"].append((np.full(len(te), ytr.mean()) - yte) ** 2)
            for lab, cols in (("vol only", [PV]), ("vol + A2", [PV, PA]), ("vol + trust", [PV, PT])):
                Xtr = np.column_stack([logit(c[tr]) for c in cols]); Xte = np.column_stack([logit(c[te]) for c in cols])
                lr = LogisticRegression(C=1.0).fit(Xtr, ytr)
                out[lab].append((lr.predict_proba(Xte)[:, 1] - yte) ** 2)
                if lab != "vol only" and Y == y1:
                    print(f"   {name} {lab}: coefficients (vol, analog) fitted through {Y-1}: {np.round(lr.coef_[0], 3)}")
            dates.append(d.date[te])
        dates = np.concatenate(dates)
        base = np.concatenate(out["vol only"])
        print(f"\n== {name}  recalibrated by walk-forward logistic stacking (years {y0}-{y1})")
        for lab in out:
            br = np.concatenate(out[lab])
            g, lo, hi = block_bootstrap_rel(br, base, dates, n=500)
            print(f"  {lab:12s} Brier {br.mean():.4f}   vs 'vol only' {100*g:+.2f}%  [{100*lo:+.2f}, {100*hi:+.2f}]")


if __name__ == "__main__":
    main()
