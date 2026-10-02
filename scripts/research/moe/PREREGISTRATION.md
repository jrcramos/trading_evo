# Mixture-of-experts analog forecaster: pre-registration (written 2026-10-02, before any result existed)

Question (the user's): can a mixture of volatility-routed experts, each an ensemble of KNN analogs + a neural net + a
volatility model, make the analog forecast of the next 21 days better, in particular the 5-95% range and the choice of
which analogs to trust?

This is a different question from the earlier rounds (direction accuracy, win rate): the object scored here is the whole
predictive DISTRIBUTION of the 21-day return (and of the path inside the 21 days), scored with proper scoring rules.

## Fixed design (nothing below is tuned on the confirmation years)

* Assets: the nine hub assets. Data: `matlab_engine/data/<ASSET>_1d.csv` (the final, possibly partial, bar is dropped);
  market context: `data_cache/market_context_1d.csv` (already lagged one business day).
* Scale: `s_t` = causal volatility scale (geometric mean of a lambda=0.94 EWMA and a 63-bar standard deviation of daily
  log returns). Targets are `z_h = log(P[t+h]/P[t]) / s_t` for h in {5, 10, 15, 21}. Everything is scored in z units, so
  assets of different volatility are pooled.
* Regimes: asset regime = continuous rank of the 21-bar volatility inside its own trailing 756 bars (the MATLAB rule,
  `core/regime_labels.py`); global regime = the same rank for SP500. Terciles route the specialist experts.
* Analog views (all causal: a candidate must have its 21-bar outcome known at the query bar, candidates at least 10 bars apart):
  V1 price shape (Pearson, 28 bars), V2 indicator windows (Spearman, 8 indicators x 28 bars, the app's recipe),
  V3 global-market context (Pearson of causal percentile ranks of ~12 context series).
* Experts: analog experts per view (similarity-weighted, the app's 1/d weights), a trust-weighted analog expert (a small
  network that learns analog weights by minimising the CRPS of the weighted analog distribution; inputs describe HOW an
  analog matched, never its outcome), a neural quantile expert, a volatility-shape expert; each in a generalist version and
  three volatility-regime specialist versions. A gate (softmax on regime features) mixes them (a linear pool of CDFs).
* Queries: every 2nd bar from 2001 on (library at least 500 eligible bars). Experts are refit every January on rows whose
  outcome ended before the year start (embargo 21 bars); their out-of-sample predictions exist from 2008. The gate for year Y
  is fit only on out-of-sample expert predictions of years < Y (recency half-life 3 years).
* Development years (tuning and debugging allowed): 2008-2015. CONFIRMATION years (one frozen run, no tuning): 2016-2026.

## Baselines

* `A2`: the app-like plain KNN: view V2, K = 20, 1/d weights, vol-scaled outcomes (the weighted-percentile band the app draws).
* `B`: volatility-only expert (standardised-residual quantile shape in the trailing history, scaled by `s_t`).
* `EW`: equal-weight mixture of every expert (no gate): tests whether the gate earns its place.

## Acceptance rules (evaluated on the confirmation years only)

* **P1 (does the mixture make the analog forecast better?)** mean CRPS at h=21 of the mixture vs `A2`: relative gain >= 2%,
  95% block-bootstrap (21-bar blocks) interval above 0, positive in 2016-2020 AND 2021-2026, and positive in >= 6 of 9 assets.
* **P2 (do analogs add anything beyond volatility?)** the same rule for the mixture vs `B`.
* **P3 (calibration)** pooled coverage of the 5-95% band in [87%, 93%] and of the 25-75% band in [45%, 55%], in both halves.
* **P4 (trade-facing probabilities)** Brier skill of P(take-profit +1.0 s before stop -0.5 s within 21 bars) and
  P(+0.5 s before -0.5 s) vs `B`: same pass rule as P1.
* **P5 (direction, reported not gated)** AUC of P(21-bar return > 0), accuracy vs always-long.
* **P6 (use, only if P1 passes)** a band-sized long/short rule on the nine assets, net of the app's costs, vs holding and vs
  the same rule driven by `A2` bands: reported with intervals; no pass/fail beyond "better than A2 and than random".

All results are reported whatever the verdict. A change made after looking at confirmation results is listed as post hoc
with its own version tag and is never used to claim a pass.

## Amendments made before any result existed (2026-10-02)

1. The gate mixes the experts' QUANTILE FUNCTIONS (a weighted average of their 19-level quantile curves at each horizon,
   "Vincentization") instead of pooling CDFs. Reason: the mixture's pinball loss is then convex in the gate weights and
   cheap to fit; each expert is summarised by its quantiles at tau = 0.05, 0.10, ..., 0.95.
2. P4 (barrier probabilities) needs a path, which the network and shape experts do not produce; it is computed for the
   path-carrying experts only (the plain analog expert `A2`, the trust-weighted analog expert) against a bootstrap of past
   z-paths in the same regime (`B`). The mixture's quantiles are scored under P1-P3.

## Amendments made after the DEVELOPMENT years (2008-2015) were scored, before any CONFIRMATION year (2016-2026) was run

Development scores (2011-2015 gate years): plain app-like KNN `A2` 1.2870 (pinball at h=21); trust-weighted analogs 1.246-1.253;
volatility-shape experts 1.212-1.231; the first neural expert 1.294-1.322 (under-covers: 90% band covers 78-82%); the gated
mixture 1.2197 (vs A2 +5.2% [3.9, 6.7]; vs the pooled shape expert -0.5% [-1.4, +0.4]).

3. Added expert family `V`: a volatility forecast (ridge regression of log(forward 21-bar realised volatility / s_t) on state and
   context features: HAR-style, plus the VIX-family percentiles) times the empirical standardised-residual curve. `V_an` is the same
   model with the plain analog experts' statistics (weighted mean and dispersion of the analog outcomes, three views) added as
   inputs: if analogs carry information about the next 21 days beyond volatility, `V_an` must beat `V_g`.
4. The neural expert is rebuilt on the same compact feature set with a larger regularisation and validation-year early stopping
   (the first version was selected by nothing and over-fit).
5. P2's reference is the best volatility-only expert (`B_asset`, `B_g`, `V_g`) as ranked on the DEVELOPMENT years; it will be named
   before the confirmation run. The conservative choice makes P2 harder, not easier.

## Design FROZEN for the confirmation run (2026-10-02, before any confirmation year was scored)

Final development results (pooled analog library, 2011-2015, pinball at h=21): plain analog `A2` 1.278; trust-weighted `T_*` 1.236-1.250;
`B_*` 1.212-1.231; neural `N_g` 1.214 (calibrated after the rebuild); `V_g` 1.2064 (best single expert that applies to every row);
`V_an` 1.2064; gated mixture 1.2117 at the frozen regularisation. Regime routing by a learned softmax added nothing: with the weight
matrix unregularised the mixture is 1.6% WORSE than `V_g`, with any l2 >= 0.003 it is a static blend (results identical for
0.003 .. 3). Barrier probabilities (TP +1.0 sigma21 before SL -0.5): vol model +2.5% Brier skill vs constant, plain analogs -7%,
trust-weighted -4%, recalibrated analog probabilities add +0.4% [-0.6, +1.5] to the vol model's (n.s.). Worst/best close inside the
window: vol model about equal to constant, analogs worse. Trust network learned: prefer analogs from a similar volatility
percentile / regime / the same asset / older; chart-shape similarity gets ~0 weight.

Frozen: pooled library (own asset + the other eight, 32-day known-outcome rule), experts A, T, N, B, V (2 seeds), neural early-stopping
grid (3, 8, 14, 22, 30 epochs), gate l2 = 0.03, recency half-life 3 years, queries every 2nd bar, first out-of-sample expert year 2008,
confirmation gate years 2016-2026 (halves 2016-2020 and 2021-2026).

* P1 baseline = `A2_own`: the app-like plain KNN on the OWN-asset library (view v2, K = 20, 1/d weights).
* P2 baseline = `V_g` (the best vol-only expert on development years); also reported: `B_g`, `B_asset`, and the mixture without analogs.
* P1/P2 are scored on the pooled mixture "MoE (all experts)".

## P6 made concrete (2026-10-02, before it was run on any confirmation year)

Question: if the range is used to SIZE a trade (the way the user wants to trade 10-30% of capital with leverage), is the risk it promises
the risk that actually occurs? Direction is NOT predicted: every trade is a long (the drift prior), so no skill is claimed.

* Per asset, one 21-bar trade at a time (entry at the query close, exit 21 bars later), 11 start phases averaged, confirmation years 2016-2026,
  costs of `core/trade_costs.py` defaults (round trip 0.16% of notional + 0.03% per day held).
* Sizing: notional = equity x min(3, r / |q05|), r = 2% of equity, where q05 is the predicted 5% quantile of the 21-bar return from
  (a) the mixture of experts, (b) the plain app-like KNN band `A2_own`, (c) a volatility-only band (-1.645 s sqrt(21)), (d) fixed 1x notional.
* Reported: exceedance rate (share of trades losing more than r of equity; nominal 5%), average exposure, worst trade as % of equity,
  compound growth, Sharpe of the 21-bar trade returns, maximum drawdown of the compounded equity.
* P6 passes if the mixture-sized exceedance rate is within [3.5%, 6.5%] pooled and in both halves AND closer to 5% than the `A2_own`-sized one
  in both halves. Return and Sharpe are reported, not gated.

## RESULTS (appended after the confirmation run; nothing above was edited after it)

Confirmation 2016-2026, 11,967 scored queries, frozen design (full tables in ASSET_OPTIMIZATION_PLAYBOOK.md, "2026-10-02, evening"):
P1 **pass** (+5.17%, 95% +3.94 to +6.42; halves +6.30% / +4.38%; 9/9 assets); P2 **fail** (-0.17%, -0.56 to +0.21; 3/9 assets);
P3 **pass** (90% band 87.7%, 50% band 50.0%); P4 **fail** (analog take-profit-before-stop probabilities -3.7% Brier skill vs a constant, +0.9% for the
volatility model, analog probability adds -0.1% after recalibration); P5 direction AUC 0.487, accuracy equal to always-long; P6 **fail** by the strict rule (5.2% of range-sized trades lost more than the 2% budget, nominal 5%, inside 3.5-6.5% in both halves, but in 2016-2020 the
mixture's 6.2% was no closer to 5% than the plain KNN band's 6.0%; 2021-2026: 4.5% vs 3.6%; worst trade -3.8% vs -5.8% of equity). Shipped as an
information-only range engine.
