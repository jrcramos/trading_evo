# Research script (2026-10-02 mixture-of-experts study): fit the gate walk-forward on out-of-sample expert curves, score everything
# Usage: python evaluate.py --eq dev --years 2011-2015            (development)   |   --eq full --years 2016-2026   (confirmation)
import sys, json, argparse, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from core import moe_models as mm, moe_data as md
from walk_forward import Data, EXPERTS, WORK, load_eq
from moe_eval import pinball_np, coverage, width, block_bootstrap_rel, TAUS

def make_sets(avail):
    keep = lambda names: [e for e in names if e in avail]
    return {
        "MoE (all experts)": keep(EXPERTS),
        "MoE generalists only": keep(["A1", "A2", "A3", "T_g", "N_g", "B_g", "B_asset", "V_g", "V_an"]),
        "MoE no analogs": keep([e for e in EXPERTS if e[0] in "NBV" and e != "V_an"]),
        "MoE analogs only (A,T)": keep([e for e in EXPERTS if e[0] in "AT"]),
        "MoE no neural": keep([e for e in EXPERTS if e[0] != "N"]),
    }


FIRST_OOS = 2008
HALF_LIFE_Y = 3.0


def gate_rows_features(d: Data, rows):
    qn = list(d.qnames)
    f = lambda n: d.qfeat[rows, qn.index(n)]
    return mm.gate_features(d.apct[rows], d.gpct[rows], f("vr_21_63"), f("s_rel"), f("asset_pct_d21"))


def walk_gate(d: Data, EQ, years, names, l2=3e-3, seed=0):
    """Mixture curves [n, 4, 19] for rows of `years` (NaN elsewhere) and the mean gate weights per year."""
    idx = [EXPERTS.index(n) for n in names]
    out = np.full((d.n, EQ.shape[2], EQ.shape[3]), np.nan, dtype=np.float32)
    W = {}
    finite = np.isfinite(EQ[:, idx]).all((1, 2, 3))
    for Y in years:
        cutoff = np.datetime64(f"{Y}-01-01") - np.timedelta64(32, "D")
        tr = np.where(finite & d.known & (d.year >= FIRST_OOS) & (d.date < cutoff))[0]
        te = np.where((d.year == Y) & finite)[0]
        if len(tr) < 800 or len(te) == 0:
            continue
        age = (np.datetime64(f"{Y}-01-01") - d.date[tr]).astype(float) / 365.25
        rw = 0.5 ** (age / HALF_LIFE_Y)
        gate = mm.fit_gate(gate_rows_features(d, tr), EQ[tr][:, idx], d.y[tr], row_w=rw, l2=l2, seed=seed)
        g = mm.gate_weights(gate, gate_rows_features(d, te))
        out[te] = np.einsum("qe,qeht->qht", g, EQ[te][:, idx])
        W[Y] = dict(zip(names, g.mean(0).round(3).tolist()))
    return out, W


def prob_up(q21):
    """P(z21 > 0) from a 19-level quantile curve: invert the curve at 0 by linear interpolation (clipped to the 0.05..0.95 grid)."""
    out = np.empty(len(q21))
    for i, row in enumerate(q21):
        out[i] = 1.0 - np.interp(0.0, row, TAUS)
    return out


def score(d, curves, sel, label):
    ok = sel & np.isfinite(curves).all((1, 2)) & d.known
    y = d.y[ok]
    q = curves[ok]
    p = pinball_np(q, y)
    c90, c50 = coverage(q, y, .05, .95), coverage(q, y, .25, .75)
    p_up = prob_up(q[:, 3, :])
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(y[:, 3] > 0, p_up) if len(np.unique(y[:, 3] > 0)) > 1 else float("nan")
    return dict(label=label, auc=float(auc), n=int(ok.sum()), pin21=float(p[:, 3].mean()), pin_all=float(p.mean()), cov90=float(c90[3]), cov50=float(c50[3]),
                width90=float(width(q)[3]), cov90_h5=float(c90[0]))


def main():
    extra_own = {}
    ap = argparse.ArgumentParser()
    ap.add_argument("--eq", default="dev")
    ap.add_argument("--years", default="2011-2015")
    ap.add_argument("--l2", type=float, default=3e-3)
    ap.add_argument("--ds", default="ds")
    ap.add_argument("--own-a", default="")
    a = ap.parse_args()
    y0, y1 = (int(x) for x in a.years.split("-"))
    years = list(range(y0, y1 + 1))
    d = Data(WORK / f"{a.ds}.npz")
    EQ = load_eq(a.eq, d)
    avail = [e for i, e in enumerate(EXPERTS) if np.isfinite(EQ[:, i]).any()]
    SETS = make_sets(avail)
    if a.own_a:
        z = np.load(WORK / f"eq_{a.own_a}_A.npz", allow_pickle=True)
        for j, e in enumerate(z["experts"]):
            extra_own[str(e) + "_own"] = z["EQ"][:, j]
    sel = np.isin(d.year, years)
    curves = {n: EQ[:, EXPERTS.index(n)] for n in avail}
    curves.update(extra_own)
    weights = {}
    for label, names in SETS.items():
        curves[label], weights[label] = walk_gate(d, EQ, years, names, l2=a.l2)
    eqw = np.nanmean(EQ[:, [EXPERTS.index(n) for n in avail]], axis=1)
    curves["EW (all experts, no gate)"] = eqw
    rows = [score(d, c, sel, n) for n, c in curves.items()]
    print(f"\nyears {years[0]}-{years[-1]}  (h=21 pinball is per-tau mean in z units; lower is better)")
    print(f"{'model':32s} {'n':>6s} {'pin21':>7s} {'pinAll':>7s} {'cov90':>6s} {'cov50':>6s} {'w90':>6s} {'AUC':>6s}")
    for r in sorted(rows, key=lambda r: r["pin21"]):
        print(f"{r['label']:32s} {r['n']:6d} {r['pin21']:7.4f} {r['pin_all']:7.4f} {r['cov90']:6.3f} {r['cov50']:6.3f} {r['width90']:6.2f} {r['auc']:6.3f}")
    # relative gains vs A2 and B_asset for the full mixture
    ok = sel & np.isfinite(curves["MoE (all experts)"]).all((1, 2)) & d.known
    la = pinball_np(curves["MoE (all experts)"][ok], d.y[ok])[:, 3]
    for ref in [r for r in ("A2_own", "A2", "B_asset", "B_g", "V_g") if r in curves]:
        lb = pinball_np(curves[ref][ok], d.y[ok])[:, 3]
        g, lo, hi = block_bootstrap_rel(la, lb, d.date[ok])
        print(f"MoE (all) vs {ref:8s}: relative pinball gain at h21 {100*g:+.2f}%  95% CI [{100*lo:+.2f}%, {100*hi:+.2f}%]")
    print("\nmean gate weights by year (MoE all experts):")
    for Y, w in weights["MoE (all experts)"].items():
        top = sorted(w.items(), key=lambda kv: -kv[1])[:5]
        print(Y, ", ".join(f"{k} {v:.2f}" for k, v in top))
    json.dump(dict(rows=rows, weights=weights), open(WORK / f"eval_{a.eq}_{y0}_{y1}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
