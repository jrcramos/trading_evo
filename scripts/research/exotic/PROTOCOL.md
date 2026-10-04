# Exotic ideas round (2026-10-02): shared protocol

Eight ideas, two lanes running in parallel, ideas inside a lane run strictly one after another.
Each idea gets its own pre-registration BEFORE any result is computed (append it to `RESULTS.md` under the idea's heading
with the heading status `PREREGISTERED`), then one frozen run, then a verdict.

Lane A (range / risk / information): 1 conformal band, 2 stop + size on the band, 6 new information (BTC/ETH on-chain,
options, ETF flows; whatever free data is actually reachable), 7 synthetic / bootstrapped analog library.
Lane B (analog construction): 3 mirror (sign-flipped) analogs, 4 joint 9-asset state analogs, 5 calendar / event-time
analogs, 8 other similarity families (wavelet, DTW, persistent-homology style features; research only, the app's
correlation metric stays fixed).

## Rules (same bar as every earlier round)
* Reuse the MoE research harness (`core/moe_*.py`, `scripts/research/moe/`): same nine assets, same causal panel, same
  development years 2008-2015, CONFIRMATION years 2016-2026 touched ONCE per idea with a frozen design. Direction ideas also
  use the two-era split (2013-19 / 2020-26) and the app's non-overlapping 21-day trade scoring vs always long.
* Pass rule (write it in the preregistration, numbers fixed up front): effect vs the named baseline >= the stated minimum,
  95% block-bootstrap (21-bar blocks) interval excludes 0, positive in both halves and in >= 6 of 9 assets.
  Range ideas: baseline = the shipped MoE band, score = pinball/CRPS at h=21 and coverage. Direction ideas: baseline =
  always long and the shipped market-context model (dAUC >= +0.004). Risk ideas: net expectancy after 0.03%/day funding.
* Post-hoc changes after seeing confirmation results are labelled POST HOC and never count as a pass.
* Causality is checked numerically (a shifted-future canary must destroy or flag the result). No leaky neighbours.
* Do NOT change shipped app code, config, models, journal or data files. Research scripts go in `scripts/research/exotic/`,
  outputs in `scripts/research/_work/exotic/` (git-ignored). No commits, no pushes, do not start the app or the hub,
  do not touch the Discord/journal. No MATLAB parpool jobs (pure Python only) to avoid colliding with the user's app.
* GPU: lane B may use it; lane A stays on CPU unless it is idle. Keep CPU threads <= 6 per lane.
* Do not re-run anything already rejected (see memory/playbook: direction accuracy grid, trust weighting, pooled library,
  TimesFM, Kronos, NN, MoE router).

## Tracking
`RESULTS.md` in this folder is the single scoreboard. Update the table row of an idea at each state change:
QUEUED -> PREREGISTERED -> RUNNING -> PASS / FAIL / INCONCLUSIVE, with the headline numbers and the script name.
Finish each idea with 5-10 lines: what was tested, the number that decides it, the verdict, any POST HOC lead.
Be candid: a fail is a result. Never claim a pass the preregistered rule does not support.
