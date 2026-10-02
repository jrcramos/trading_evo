# Research script (2026-10-02 mixture-of-experts study): the CONFIRMATION scoring, run once on the frozen design (see PREREGISTRATION.md).
# Usage: python confirm_report.py --eq full --ds ds_pool --own-a full_own --years 2016-2026
# Writes scripts/research/_work/moe/confirmation.json and prints every pre-registered rule with its verdict.
import sys, json, argparse, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from sklearn.metrics import roc_auc_score
from core import moe_data as md
from walk_forward import Data, EXPERTS, WORK, load_eq
from evaluate import make_sets, walk_gate, prob_up
from moe_eval import pinball_np, coverage, width, block_bootstrap_rel, TAUS

HALVES = {"2016-2020": (2016, 2020), "2021-2026": (2021, 2026)}
L2 = 0.03


def stats(curve, y):
    p = pinball_np(curve, y)
    out = {"n": int(len(y)), "pin21": float(p[:, 3].mean()), "pin_all": float(p.mean())}
    for hi, h in enumerate(md.H_GRID):
        out[f"cov90_h{h}"] = float(coverage(curve, y)[hi])
        out[f"cov50_h{h}"] = float(coverage(curve, y, .25, .75)[hi])
    out["width90_h21"] = float(width(curve)[3])
    out["tail_lo"] = float((y[:, 3] < curve[:, 3, 0]).mean())          # nominal 0.05
    out["tail_hi"] = float((y[:, 3] > curve[:, 3, 18]).mean())         # nominal 0.05
    pu = prob_up(curve[:, 3, :])
    yu = y[:, 3] > 0
    out["auc"] = float(roc_auc_score(yu, pu)) if 0 < yu.sum() < len(yu) else None
    out["acc_median"] = float(((curve[:, 3, 9] > 0) == yu).mean())
    out["always_long_acc"] = float(yu.mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eq", default="full")
    ap.add_argument("--ds", default="ds_pool")
    ap.add_argument("--own-a", default="full_own")
    ap.add_argument("--years", default="2016-2026")
    a = ap.parse_args()
    y0, y1 = (int(x) for x in a.years.split("-"))
    years = list(range(y0, y1 + 1))
    d = Data(WORK / f"{a.ds}.npz")
    EQ = load_eq(a.eq, d)
    avail = [e for i, e in enumerate(EXPERTS) if np.isfinite(EQ[:, i]).any()]
    curves = {n: EQ[:, EXPERTS.index(n)] for n in avail}
    z = np.load(WORK / f"eq_{a.own_a}_A.npz", allow_pickle=True)
    for j, e in enumerate(z["experts"]):
        curves[str(e) + "_own"] = z["EQ"][:, j]
    sets = make_sets(avail)
    weights = {}
    for label, names in sets.items():
        curves[label], weights[label] = walk_gate(d, EQ, years, names, l2=L2)
    curves["EW"] = np.nanmean(EQ[:, [EXPERTS.index(n) for n in avail]], axis=1)
    MOE = "MoE (all experts)"
    sel = np.isin(d.year, years) & d.known & np.isfinite(curves[MOE]).all((1, 2))
    print(f"confirmation years {y0}-{y1}: {sel.sum()} scored queries")
    res = {"years": a.years, "n": int(sel.sum()), "models": {}, "halves": {}, "by_asset": {}, "by_regime": {}, "by_year": {}, "gains": {}, "weights": weights}
    names = [n for n in curves if np.isfinite(curves[n][sel]).all()]
    for n in names:
        res["models"][n] = stats(curves[n][sel], d.y[sel])
    for hn, (h0, h1) in HALVES.items():
        s2 = sel & (d.year >= h0) & (d.year <= h1)
        res["halves"][hn] = {n: stats(curves[n][s2], d.y[s2]) for n in names}
    for ai, an in enumerate(md.ASSETS):
        s2 = sel & (d.asset_id == ai)
        if s2.sum() > 50:
            res["by_asset"][an] = {n: stats(curves[n][s2], d.y[s2]) for n in (MOE, "A2_own", "V_g", "B_g", "MoE no analogs")}
    ap_ = np.nan_to_num(d.apct, nan=0.5)
    for rn, (lo, hi) in {"low": (0, 1 / 3), "mid": (1 / 3, 2 / 3), "high": (2 / 3, 1.01)}.items():
        s2 = sel & (ap_ >= lo) & (ap_ < hi)
        res["by_regime"][rn] = {n: stats(curves[n][s2], d.y[s2]) for n in (MOE, "A2_own", "V_g", "B_g", "MoE no analogs")}
    for Y in years:
        s2 = sel & (d.year == Y)
        if s2.sum() > 50:
            res["by_year"][str(Y)] = {n: stats(curves[n][s2], d.y[s2]) for n in (MOE, "A2_own", "V_g")}
    # relative gains with bootstrap
    lm = pinball_np(curves[MOE][sel], d.y[sel])[:, 3]
    for ref in ("A2_own", "A2", "V_g", "B_g", "B_asset", "MoE no analogs", "T_g", "EW"):
        if ref not in curves or not np.isfinite(curves[ref][sel]).all():
            continue
        lr = pinball_np(curves[ref][sel], d.y[sel])[:, 3]
        g, lo, hi = block_bootstrap_rel(lm, lr, d.date[sel])
        half = {}
        for hn, (h0, h1) in HALVES.items():
            s2 = sel & (d.year >= h0) & (d.year <= h1)
            la, lb = pinball_np(curves[MOE][s2], d.y[s2])[:, 3], pinball_np(curves[ref][s2], d.y[s2])[:, 3]
            half[hn] = float(1 - la.mean() / lb.mean())
        per_asset = {}
        for ai, an in enumerate(md.ASSETS):
            s2 = sel & (d.asset_id == ai)
            if s2.sum() > 50:
                la, lb = pinball_np(curves[MOE][s2], d.y[s2])[:, 3], pinball_np(curves[ref][s2], d.y[s2])[:, 3]
                per_asset[an] = float(1 - la.mean() / lb.mean())
        res["gains"][ref] = {"gain": float(g), "lo": float(lo), "hi": float(hi), "halves": half, "assets_better": int(sum(v > 0 for v in per_asset.values())),
                             "n_assets": len(per_asset), "per_asset": per_asset}
    # verdicts
    def rule(ref):
        gref = res["gains"][ref]
        ok = gref["gain"] >= 0.02 and gref["lo"] > 0 and all(v > 0 for v in gref["halves"].values()) and gref["assets_better"] >= 6
        return ok
    m = res["models"][MOE]
    cov_ok = all(0.87 <= res[k][MOE]["cov90_h21"] <= 0.93 and 0.45 <= res[k][MOE]["cov50_h21"] <= 0.55 for k in ()) if False else None
    cov_all = [m] + [res["halves"][hn][MOE] for hn in HALVES]
    p3 = all(0.87 <= c["cov90_h21"] <= 0.93 and 0.45 <= c["cov50_h21"] <= 0.55 for c in cov_all)
    res["verdict"] = {"P1_vs_plain_knn": bool(rule("A2_own")), "P2_vs_vol_model": bool(rule("V_g")), "P3_calibration": bool(p3)}
    print("\n== P1 mixture vs plain app-like KNN (own-asset)  P2 vs volatility model  P3 calibration")
    for ref in ("A2_own", "V_g", "B_g", "B_asset", "MoE no analogs", "T_g", "EW"):
        if ref in res["gains"]:
            g = res["gains"][ref]
            print(f"  vs {ref:15s} gain {100*g['gain']:+6.2f}%  [{100*g['lo']:+.2f}, {100*g['hi']:+.2f}]  halves {', '.join(f'{k} {100*v:+.2f}%' for k, v in g['halves'].items())}  assets better {g['assets_better']}/{g['n_assets']}")
    print("  verdict:", res["verdict"])
    print(f"\n  coverage of the 5-95% band at h=21 (nominal 0.90), 25-75% (0.50), tails (0.05 each):")
    for n in (MOE, "MoE no analogs", "A2_own", "V_g", "B_g", "T_g"):
        if n in res["models"]:
            c = res["models"][n]
            print(f"  {n:18s} cov90 {c['cov90_h21']:.3f} cov50 {c['cov50_h21']:.3f} lowtail {c['tail_lo']:.3f} hightail {c['tail_hi']:.3f} width90 {c['width90_h21']:.2f} pin21 {c['pin21']:.4f} AUC {c['auc']:.3f} acc {c['acc_median']:.3f} (always long {c['always_long_acc']:.3f})")
    print("\n  by half:", {hn: {n: round(res['halves'][hn][n]['pin21'], 4) for n in (MOE, 'A2_own', 'V_g')} for hn in HALVES})
    json.dump(res, open(WORK / "confirmation.json", "w"), indent=1)
    print("saved", WORK / "confirmation.json")


if __name__ == "__main__":
    main()
