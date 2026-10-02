# Research script (2026-10-02 mixture-of-experts study): P6, run once on the frozen design (see PREREGISTRATION.md, "P6 made concrete").
# Is the risk a range promises the risk that occurs when the range is used to SIZE a long (no direction is predicted)?
# Usage: python risk_sizing_eval.py --eq full --ds ds_pool --own-a full_own --years 2016-2026
import sys, json, argparse, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from core import moe_data as md
from walk_forward import Data, EXPERTS, WORK, load_eq
from evaluate import make_sets, walk_gate

RISK = 0.02            # risk budget per trade, share of equity
LMAX = 3.0             # cap on notional / equity
STEP = 11              # rows between trades (queries are every 2nd bar: 22 bars >= 21)
FEE_RT = 0.0016        # 2 x (0.05% fee + 0.03% slippage)
FUND = 0.0003          # per calendar day held (longs)
HALVES = {"2016-2020": (2016, 2020), "2021-2026": (2021, 2026)}


def days_held(asset):
    return 21 if asset in ("BTC", "ETH") else 29


def simulate(d, sel, q05_ret, fixed=None):
    """-> per-trade arrays (w, trade return net of cost, pnl % of equity) and per-asset compounded equity stats, averaged over the 11 phases."""
    out = {"pnl": [], "w": [], "date": [], "asset": [], "loss_gt_risk": [], "growth": {}, "mdd": {}}
    for ai, a in enumerate(md.ASSETS):
        rows_all = np.where(sel & (d.asset_id == ai))[0]
        if len(rows_all) < 40:
            continue
        rows_all = rows_all[np.argsort(d.date[rows_all])]
        cost = FEE_RT + FUND * days_held(a)
        g_list, m_list = [], []
        for ph in range(STEP):
            rows = rows_all[ph::STEP]
            r = np.expm1(d.s[rows] * d.y[rows, 3])
            w = np.full(len(rows), fixed) if fixed else np.minimum(LMAX, RISK / np.maximum(np.abs(q05_ret[rows]), 1e-6))
            pnl = w * r - w * cost
            eq = np.cumprod(1.0 + pnl)
            yrs = (d.date[rows][-1] - d.date[rows][0]).astype(float) / 365.25
            g_list.append(eq[-1] ** (1 / max(yrs, 0.5)) - 1)
            m_list.append(float((eq / np.maximum.accumulate(eq) - 1).min()))
            if ph == 0:
                out["pnl"].append(pnl); out["w"].append(w); out["date"].append(d.date[rows]); out["asset"].append(np.full(len(rows), ai))
                out["loss_gt_risk"].append(w * r < -RISK)
        out["growth"][a], out["mdd"][a] = float(np.mean(g_list)), float(np.mean(m_list))
    for k in ("pnl", "w", "date", "asset", "loss_gt_risk"):
        out[k] = np.concatenate(out[k])
    return out


def boot_mean(x, dates, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    blocks = dates.astype("datetime64[D]").astype(int) // 30
    ub = np.unique(blocks)
    idx = {u: np.where(blocks == u)[0] for u in ub}
    m = [x[np.concatenate([idx[u] for u in rng.choice(ub, len(ub))])].mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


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
    moe, _ = walk_gate(d, EQ, years, make_sets(avail)["MoE (all experts)"], l2=0.03)
    z = np.load(WORK / f"eq_{a.own_a}_A.npz", allow_pickle=True)
    knn = z["EQ"][:, list(z["experts"]).index("A2")]
    sel = np.isin(d.year, years) & d.known & np.isfinite(moe).all((1, 2)) & np.isfinite(knn).all((1, 2))
    q05 = {"mixture of experts": np.expm1(d.s * moe[:, 3, 0]), "plain KNN band (A2_own)": np.expm1(d.s * knn[:, 3, 0]),
           "volatility-only band": np.expm1(d.s * (-1.645 * np.sqrt(21.0)))}
    res = {}
    print(f"P6 risk-sized longs, {y0}-{y1}: risk budget {100*RISK:.0f}% of equity per trade, notional cap {LMAX}x, costs {100*FEE_RT:.2f}% + {100*FUND:.2f}%/day")
    print(f"{'sizing':28s} {'exceed%':>8s} {'CI95':>14s} {'expo':>6s} {'worst%':>7s} {'CAGR':>7s} {'Sharpe':>7s} {'maxDD':>7s}   halves exceed%")
    variants = list(q05.items()) + [("fixed 1x notional", None)]
    for name, q in variants:
        sim = simulate(d, sel, q if q is not None else np.zeros(d.n), fixed=1.0 if q is None else None)
        pnl = sim["pnl"]
        exc = sim["loss_gt_risk"].astype(float)
        lo, hi = boot_mean(exc, sim["date"])
        halves = {}
        for hn, (h0, h1) in HALVES.items():
            m = (sim["date"].astype("datetime64[Y]").astype(int) + 1970 >= h0) & (sim["date"].astype("datetime64[Y]").astype(int) + 1970 <= h1)
            halves[hn] = float(exc[m].mean())
        sharpe = float(pnl.mean() / pnl.std() * np.sqrt(365.25 / 30.0))
        row = {"exceed": float(exc.mean()), "ci": [lo, hi], "expo": float(sim["w"].mean()), "worst": float(pnl.min()), "cagr": float(np.median(list(sim["growth"].values()))),
               "sharpe": sharpe, "mdd": float(np.mean(list(sim["mdd"].values()))), "halves": halves, "by_asset_cagr": sim["growth"]}
        res[name] = row
        print(f"{name:28s} {100*row['exceed']:8.1f} [{100*lo:5.1f},{100*hi:5.1f}] {row['expo']:6.2f} {100*row['worst']:7.1f} {100*row['cagr']:6.1f}% {sharpe:7.2f} {100*row['mdd']:6.1f}%   "
              + ", ".join(f"{k} {100*v:.1f}" for k, v in halves.items()))
    mo, kn = res["mixture of experts"], res["plain KNN band (A2_own)"]
    in_band = lambda v: 0.035 <= v <= 0.065
    p6 = in_band(mo["exceed"]) and all(in_band(v) for v in mo["halves"].values()) and all(abs(mo["halves"][h] - 0.05) < abs(kn["halves"][h] - 0.05) for h in HALVES)
    print("P6 (exceedance of the risk budget within 3.5-6.5% in both halves and closer to 5% than the plain KNN band):", "PASS" if p6 else "FAIL")
    res["P6_pass"] = bool(p6)
    json.dump(res, open(WORK / "risk_sizing.json", "w"), indent=1)


if __name__ == "__main__":
    main()
