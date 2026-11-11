"""
Evolved trading strategies vs buy-and-hold (2026-11-09, user request): REvo (E:\\GitHub\\Evolutionary_algorithm) evolves one strategy
vector for all 14 assets over 265 daily inputs (214 make_inputs.m features, 26 KNN walk-forward readings, 14 Fibonacci readings;
prep_evo_data.py), long and short, rebalanced daily, up to 4x the account, with fees, slippage, funding on longs and liquidation
(evo_returns.m). REvo sees TRAIN years only (evo_objective.m). The user picks the least-overfit fit by hand from the best strategy
every 100 generations scored on train / validation / test years (evo_snapshots.m; every 10 generations in the CSVs).
The benchmark is 1x SPOT buy-and-hold (no funding, no costs). Numbers: average over the assets of the annualised log growth,
shown as yearly %.

    MATLAB: cd scripts/research/evo; run_evo(tag, drop_prefixes, lambda, maxevals, seed, emax); evo_snapshots(tag, drop_prefixes, 100)
    python -m scripts.research.evo.report_evo

RESULT 2026-11-09 (3 runs x 60,000 evaluations; spot hold: train +11.8%, validation +33.5%, test +11.0% a year):
  run                           gen 100: train / val / test     end: train / val / test
  all 265 inputs                +59.1 / -41.2 / +1.7            +83.5 / -43.0 / -1.3
  without the KNN readings      +56.3 / -19.7 / -2.2            +70.8 / -21.2 / +1.1
  all inputs, weight penalty    +49.8 /  -5.9 / -3.4            +82.4 / -35.1 / +2.5
  Overfits from the start: train-year returns climb to +50-80% a year while validation years turn negative. None of the 101
  snapshots (every 10 generations) beats spot buy-and-hold on validation or on test; the best test of any snapshot, even picked on
  test, is +8.7% (penalised run, generation 10) against +11.0%. Early stopping on validation keeps a snapshot near the 1x start.
  FAILS. A 269-number strategy fitted to daily returns memorises the train years.

RESULT 2026-11-09, input selection (user: score every generation, reward fewer inputs): a weight below 0.25 is off, every input in
use costs 0.2% / 0.5% / 1% of yearly return in the fitness, the score is scaled by the inputs in use; start = no inputs.
  1,562 generations scored (every one): NONE beats spot buy-and-hold on validation or on test.
  Least overfit (cost 0.5%, generation 44): ONE input, Stoch_21 (smoothed, long-biased, never short, long 65-70% of days, about
  0.9x average exposure): train +12.3%, validation +28.1%, test +7.9% a year (spot hold +11.8 / +33.5 / +11.0; a perp long at the
  same average exposure +25.5% validation, +4.8% test). Beats spot hold on 1 (validation) and 3 (test) of 14 assets.
  As soon as a run uses 3 or more inputs, train climbs and validation turns negative (cost 0.5% run: 1 input until generation ~320,
  then 3-5 inputs, validation +29% -> +5%). The small edge over a same-exposure perp long was found on held-out years, so it is
  optimistic, and it does not cover the funding a perp long pays and spot holding does not.
  python -m scripts.research.evo.plot_evo sparse_c002 sparse_c005 sparse_c010 --out sparse_runs_final

RESULT 2026-11-09, long runs (user: "it has to run like half of million"): the same input-selection setup, 500,000 evaluations
per run (seeds 31/32/33, 2.5-2.8 h each, 3 in parallel), every generation scored.
  16,818 generations scored: NONE beats spot buy-and-hold on validation; 360 (cost 0.5% run, 2 inputs BB_Dist_21 +, TEMA_Slope_13
  -, generations 21-~320) beat it on test (+11.8-12.1% vs +11.0%) while validation is -9 to -11% against +33.5%.
  cost 0.2%: keeps improving train to the end (+9% -> +38% a year, 1 -> 20 inputs) while test falls +6% -> -19%.
  cost 0.5% / 1%: last train improvement at 160k / 118k evaluations (3 inputs: BB_Dist_21, Macro_DXY_ROC_55, TEMA_Slope_13 /
  Macro_DXY_ROC_55, Vol_Asymmetry_21, Return_Skewness_89); the remaining ~350k evaluations found nothing better on train.
  Ends: train / val / test  +38.0 / -2.4 / -19.2,  +18.6 / -9.8 / -0.4,  +16.8 / +11.8 / -16.9.
  Best held-out of all three runs: cost 0.2% generation 20, one input Trend_Coherence_5EMA: +9.1 / +26.3 / +6.0 (below hold).
  More evaluations raise train and lower held-out; the count is not what is missing. FAILS.
  python -m scripts.research.evo.plot_evo long_c002 long_c005 long_c010 --out long_runs_final --x evals

RESULT 2026-11-09, every input contributes (user: "i dont want to optimize input, rather contribution of each input"): no gate,
no cost per input, start = each input's measured train-year correlation with the next 21 days (evo_start.m), 500,000
evaluations per run. REvo seeds its population across the whole range, so generation 1's best is already a random vector
(average contribution 0.54 away from the measured start); the measured start (+3.0 / +6.4 / +1.8) is not kept.
  all 265 inputs:    best held-out gen 22: train +21.0 / val +31.2 / test -4.7;  end: +103.7 / -44.8 / +3.6
  214 signals only:  best held-out gen 12: train +19.6 / val +28.7 / test +6.8;  end:  +83.7 / -51.9 / +16.5
  0 generations of 5,124 beat spot hold on validation; the 214-signal run beats it on test in 2,486 (val -40 to -52% there).
  FLAW FOUND: the fitness averages log growth over assets with the same 4x-of-account cap for every asset, so BTC and ETH
  dominate it: final train BTC +1,902% / ETH +18,686% a year (all 265), then BTC -100% on validation. Without the two crypto
  assets the end strategy makes train +15.5% (hold +7.4%), validation +0.3% (hold +15.7%), test +15.7% (hold +5.9%); it still
  beats spot hold on train for only 8 of 14 assets. Next: the user's real sizes (30% margin x 4x = 1.2x of capital, crypto
  10% x 4x = 0.4x) instead of 4x of the account.
  python -m scripts.research.evo.plot_evo contrib_all contrib_sig --out contrib_runs_final --x evals
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "scripts" / "research" / "_work" / "evo" / "runs"


def pct(x) -> str:
    return f"{100 * (np.exp(x) - 1):+.1f}"


def main() -> None:
    files = sorted(RUNS.glob("*_snapshots_every*.csv"))
    if not files:
        print("no snapshot tables yet (run evo_snapshots.m)")
        return
    for f in files:
        d = pd.read_csv(f)
        print(f"\n== {f.stem}   spot hold: train {pct(d.hold_train[0])}  validation {pct(d.hold_validation[0])}  test {pct(d.hold_test[0])}")
        print("   gen   evals   train  valid   test  held-out")
        for _, r in d.iterrows():
            print(f"  {int(r.generation):4d}  {int(r.evals):6d}  {pct(r.train):>6s} {pct(r.validation):>6s} {pct(r.test):>6s}  {pct(r.heldout_avg):>6s}")
        print(f"  snapshots beating spot hold: validation {(d.validation > d.hold_validation).sum()}, test {(d.test > d.hold_test).sum()} "
              f"of {len(d)}")


if __name__ == "__main__":
    main()
