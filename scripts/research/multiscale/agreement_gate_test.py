"""
Test 7 of PREREGISTRATION.md: the app's ACTIVE calls (after its confidence thresholds), with and without the gate "all seven
KNNs agree with the call" (daily vote, weekly, 2- to 6-bar). Same rows as Test 5. Writes _work/multiscale/gate_results.json.

    python scripts/research/multiscale/agreement_gate_test.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))

import blend_test as bt  # noqa: E402
import stride_test as st  # noqa: E402

OUT = HERE.parent / "_work" / "multiscale"


def arrays(m) -> dict:
    y = m["actual_pct"].to_numpy(float)
    V = st.voices(m)
    act = m["active_dir"].to_numpy(float)
    agree = np.all(V[1:] == act, axis=0) & (act != 0)          # weekly and all five strides point the same way as the call
    gated = np.where(agree, act, 0.0)
    nan_unless = lambda mask, v: np.where(mask, v, np.nan)
    return {"y": y,
            "hit_active": nan_unless(act != 0, st.hit(act, y)), "net_active": nan_unless(act != 0, bt.net(m, act)),
            "hit_gate": nan_unless(agree, st.hit(gated, y)), "net_gate": nan_unless(agree, bt.net(m, gated)),
            "hit_long_gate_days": nan_unless(agree, st.hit(np.ones_like(y), y)),
            "net_long_gate_days": nan_unless(agree, bt.net(m, np.ones_like(y))),
            "n_active": int((act != 0).sum()), "n_gate": int(agree.sum()),
            "n_gate_short": int((agree & (act < 0)).sum()), "n_active_short": int(((act != 0) & (act < 0)).sum())}


def main() -> None:
    rows = {a: st.load(a) for a in bt.ASSETS}
    per = {a: arrays(m) for a, m in rows.items()}
    full = lambda r: np.arange(len(r["y"]))
    acc = st.boot(per, lambda r, ix: (st.nm(r["hit_gate"], ix) - st.nm(r["hit_active"], ix)) * 100)
    net = st.boot(per, lambda r, ix: st.nm(r["net_gate"], ix) - st.nm(r["net_active"], ix))
    vs_long_acc = st.boot(per, lambda r, ix: (st.nm(r["hit_gate"], ix) - st.nm(r["hit_long_gate_days"], ix)) * 100)
    vs_long_net = st.boot(per, lambda r, ix: st.nm(r["net_gate"], ix) - st.nm(r["net_long_gate_days"], ix))
    verdict = bool(acc["diff"] > 0 and acc["ci95"][0] > 0 and net["diff"] > 0)
    table = {}
    print("| Asset | active calls (shorts) | kept by the gate (shorts) | accuracy: all active / gated / long on gated days | net % per trade: all active / gated / long on gated days |")
    print("|---|---|---|---|---|")
    for a, r in per.items():
        t = {k: round(st.nm(r[k], full(r)) * (100 if k.startswith("hit") else 1), 2 if k.startswith("net") else 1)
             for k in ("hit_active", "hit_gate", "hit_long_gate_days", "net_active", "net_gate", "net_long_gate_days")}
        t.update({k: r[k] for k in ("n_active", "n_gate", "n_gate_short", "n_active_short")})
        table[a] = t
        print(f"| {a} | {t['n_active']} ({t['n_active_short']}) | {t['n_gate']} ({t['n_gate_short']}) | {t['hit_active']} / {t['hit_gate']} / {t['hit_long_gate_days']} | "
              f"{t['net_active']:+.2f} / {t['net_gate']:+.2f} / {t['net_long_gate_days']:+.2f} |")
    res = {"per_asset": table, "accuracy_gate_minus_active": acc, "net_gate_minus_active": net,
           "accuracy_gate_minus_long_same_days": vs_long_acc, "net_gate_minus_long_same_days": vs_long_net, "IMPROVES_APP_CALLS": verdict}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gate_results.json").write_text(json.dumps(res, indent=1))
    for k in ("accuracy_gate_minus_active", "net_gate_minus_active", "accuracy_gate_minus_long_same_days", "net_gate_minus_long_same_days"):
        print(k, json.dumps({kk: vv for kk, vv in res[k].items() if kk != "by_asset"}), res[k]["by_asset"])
    print("IMPROVES_APP_CALLS:", verdict)


if __name__ == "__main__":
    main()
