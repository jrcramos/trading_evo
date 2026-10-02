# Research script (2026-10-02 mixture-of-experts study): turn the confirmation run into the shipped model.
#   python train_final.py --ds ds_pool --eq full [--own-a full_own]
# Fits every expert on ALL rows with a known outcome, fits the gate on the out-of-sample curves of the confirmation chain, saves models/moe/
# (meta.json + nets.pt) and writes matlab_engine/data/moe_report.json (the evidence the app shows next to every reading).
# For a yearly retrain from scratch use `python -m core.moe_train` (it rebuilds the dataset and re-runs the whole out-of-sample chain).
import sys, json, argparse, warnings, datetime
warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from core import moe_train as mt, moe_dataset as dsm, moe_engine as me
from walk_forward import WORK, load_eq, Data


def build_report(conf_path: Path, trained_through: str) -> dict:
    c = json.load(open(conf_path))
    M, A, V = "MoE (all experts)", "A2_own", "V_g"
    pooled = c["models"]
    g = c["gains"]

    def block(m, a, v):
        return {"cov90_pct": round(100 * m["cov90_h21"], 1), "cov50_pct": round(100 * m["cov50_h21"], 1),
                "knn_cov90_pct": round(100 * a["cov90_h21"], 1), "knn_cov50_pct": round(100 * a["cov50_h21"], 1),
                "vol_cov90_pct": round(100 * v["cov90_h21"], 1),
                "tail_lo_pct": round(100 * m["tail_lo"], 1), "tail_hi_pct": round(100 * m["tail_hi"], 1),
                "pinball": round(m["pin21"], 4), "knn_pinball": round(a["pin21"], 4), "vol_pinball": round(v["pin21"], 4),
                "pinball_gain_vs_knn_pct": round(100 * (1 - m["pin21"] / a["pin21"]), 1), "pinball_gain_vs_vol_pct": round(100 * (1 - m["pin21"] / v["pin21"]), 1),
                "auc": None if m.get("auc") is None else round(m["auc"], 3), "n": m["n"]}
    out = {"generated": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"), "trained_through": trained_through,
           "verdict": {**c["verdict"]},
           "confirmation": {"years": c["years"], "n_queries": c["n"], "pooled": block(pooled[M], pooled[A], pooled[V]),
                            "gain_vs_knn_ci95_pct": [round(100 * g[A]["lo"], 1), round(100 * g[A]["hi"], 1)],
                            "gain_vs_vol_ci95_pct": [round(100 * g[V]["lo"], 1), round(100 * g[V]["hi"], 1)],
                            "by_asset": {a: block(v[M], v[A], v[V]) for a, v in c["by_asset"].items()},
                            "by_regime": {r: block(v[M], v[A], v[V]) for r, v in c["by_regime"].items()}}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default="ds_pool")
    ap.add_argument("--eq", default="full")
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    ds = dsm.Dataset.load(WORK / f"{a.ds}.npz")
    EQ = load_eq(a.eq, ds)
    moe = mt.fit_final(ds, EQ, groups="TNBV", seeds=a.seeds)
    mt.save_moe(moe, me.MODEL_DIR)
    print("saved", me.MODEL_DIR, moe.meta)
    conf = WORK / "confirmation.json"
    if conf.exists():
        rep = build_report(conf, moe.meta["trained_through"])
        me.REPORT_PATH.write_text(json.dumps(rep, indent=1), encoding="utf-8")
        print("wrote", me.REPORT_PATH)
        print(json.dumps(rep["confirmation"]["pooled"], indent=1))
        print(rep["verdict"])
    else:
        print("no confirmation.json yet: run confirm_report.py first for the evidence file")


if __name__ == "__main__":
    main()
