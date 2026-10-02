# Research script (2026-10-02): the sequence-network ensemble ranks 21-day outcomes (AUC ~0.56 in two eras) but "skip the bottom 30%" earned ~0.
# Does the ranking pay when used the way a ranking is meant to be used? Run after input_lab.py --round 9 --save (both eras):
#   python scripts/research/global_nn/signal_use_test.py
"""
Protocol (written before the round-9 predictions existed; the strategy uses are fixed here, nothing is tuned)
  Signal: the ensemble of the five sequence networks (round 9, --save), five assets BTC, GOOGL, ETH, GOLD, SP500, validation windows of each era
  (2022-10..2024-09 and 2020-10..2022-09). Each decision uses pct = the causal percentile of today's p among that ASSET'S OWN earlier p values (>= 40 earlier).
  Non-overlapping 21-bar trades, every one of the 21 start phases, net 0.16% a trade.
  TEST A  SIZING (per asset): hold exposure e = pct (mean 0.5, between 0 and 1) instead of a constant 0.5. Per-trade difference = (pct - 0.5) * (return - cost):
          positive only if bigger positions go on the days with better outcomes. Both are 50% invested on average, so a rising market does not decide it.
  TEST B  CROSS-SECTION: on dates when all five assets have a decision, hold the 2 assets with the highest pct, equal weight, vs holding all five equal weight.
          Per-trade difference = mean return of the top 2 - mean return of all 5. (Bottom 2 vs all 5 is printed as the mirror check.)
  95% intervals: paired block bootstrap over 21-day blocks of dates. A test counts for an era if its interval is above 0.
  VERDICT: the signal "pays" only if the SAME test (A or B) is above 0 in BOTH eras. If neither is, the ranking is real but not tradeable here.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import train_eval as te  # noqa: E402
from train_eval import APP, Universe  # noqa: E402
from input_lab import paired_boot  # noqa: E402

H, COST = te.H, 0.0016
ASSETS = ["BTC", "GOOGL", "ETH", "GOLD", "SP500"]
FILES = {"2022-10..2024-09": "preds_round9_liquid100.npz", "2020-10..2022-09": "preds_round9_liquid100_era2020.npz"}


def causal_pct(p, min_n=40):
    out = np.full(len(p), np.nan)
    for i in range(min_n, len(p)):
        out[i] = (p[:i] < p[i]).mean() + 0.5 * (p[:i] == p[i]).mean()
    return out


def main():
    U = Universe()
    verdict = {}
    for era, f in FILES.items():
        z = np.load(te.WORK / f)
        idx = z["idx"]
        p = z["e::ensemble: all sequence nets"]
        sid, D, F = U.sid[idx], U.dates[idx], U.F[idx]
        per = {}
        for a in ASSETS:
            m = np.where(sid == int(np.where(U.names == APP[a])[0][0]))[0]
            m = m[np.argsort(D[m])]
            per[a] = {"d": D[m], "r": np.expm1(F[m]), "pct": causal_pct(p[m])}
        print(f"\n===== era {era}: {len(idx):,} windows ({', '.join(f'{a} {len(per[a]['d'])}' for a in ASSETS)})")
        # TEST A
        diffs, dates, by_asset = [], [], {}
        for a in ASSETS:
            d, r, pct = per[a]["d"], per[a]["r"], per[a]["pct"]
            ok = ~np.isnan(pct)
            ad = []
            for off in range(H):
                sel = np.arange(off, len(d), H)
                sel = sel[ok[sel]]
                x = (pct[sel] - 0.5) * (r[sel] - COST)
                ad.append(x); diffs.append(x); dates.append(d[sel])
            by_asset[a] = float(np.concatenate(ad).mean())
        A = paired_boot(np.concatenate(diffs), np.concatenate(dates))
        print(f"TEST A sizing: per-trade difference vs constant 50% exposure {A[0]*100:+.3f}% (95% {A[1]*100:+.3f}..{A[2]*100:+.3f})   by asset: "
              + "  ".join(f"{a} {v*100:+.3f}" for a, v in by_asset.items()))
        # TEST B (dates where all five have a decision with a pct)
        common = set(per[ASSETS[0]]["d"][~np.isnan(per[ASSETS[0]]["pct"])])
        for a in ASSETS[1:]:
            common &= set(per[a]["d"][~np.isnan(per[a]["pct"])])
        common = np.array(sorted(common))
        rows = {a: dict(zip(per[a]["d"], zip(per[a]["pct"], per[a]["r"]))) for a in ASSETS}
        top, bot, dts = [], [], []
        for off in range(H):
            for d in common[off::H]:
                pc = np.array([rows[a][d][0] for a in ASSETS]); rr = np.array([rows[a][d][1] for a in ASSETS])
                o = np.argsort(-pc)
                top.append(rr[o[:2]].mean() - rr.mean()); bot.append(rr[o[-2:]].mean() - rr.mean()); dts.append(d)
        B = paired_boot(np.array(top), np.array(dts)); Bb = paired_boot(np.array(bot), np.array(dts))
        print(f"TEST B cross-section ({len(common)} common dates): top 2 minus all 5 {B[0]*100:+.3f}% (95% {B[1]*100:+.3f}..{B[2]*100:+.3f});   mirror, bottom 2 minus all 5 {Bb[0]*100:+.3f}% (95% {Bb[1]*100:+.3f}..{Bb[2]*100:+.3f})")
        verdict[era] = {"A": A[1] > 0, "B": B[1] > 0}
    for t in ("A", "B"):
        ok = all(v[t] for v in verdict.values())
        print(f"TEST {t}: interval above 0 in both eras -> {ok}")
    print("VERDICT:", "THE RANKING PAYS" if any(all(v[t] for v in verdict.values()) for t in ("A", "B")) else "the ranking is real but not tradeable with either use")


if __name__ == "__main__":
    main()
