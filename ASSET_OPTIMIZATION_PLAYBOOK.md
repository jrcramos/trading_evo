# OmniKNN™ Asset Feature Optimization & Precision Playbook

*MSTR was removed from the app on 2026-10-06. Its own table rows and per-asset figures were taken out of this log; pooled figures, averages and "n of 9" counts below were measured while it was one of the assets and were not re-run.*

> **The Definitive Engineering & Quantitative Reference for Multi-Asset Directional Feature Screening, Regime Foundation Seeding, and Institutional Confidence Calibration.**

---

## ⚠️ Correction (2026-09-29): every accuracy figure below this section is in-sample and superseded

The 69–88% "out-of-sample" figures in the rest of this document are **not** out-of-sample. The abstention thresholds were
grid-searched (`phase10_grid_search_thresholds.m`, `calibrate_asset_thresholds.m`, before the fix) on the *same final 20% block*
the backtest then reported, and consecutive daily bars share ~95% of their 21-day outcome, so one market move was counted ~21 times.

**What changed in the code:** both tuners now pick thresholds on an earlier window (35%–80% of history, with a 21-bar embargo
before the final 20%), scored by the Wilson lower bound on *independent* trades (signals / 21). A regime whose best
tuning-window accuracy is below 52% abstains. The final 20% is never used for selection. The fabricated per-model accuracy
fallbacks (82.16 / 84.42 / 88.09 / 83.17) were removed. All nine assets were recalibrated this way on 2026-09-29.

**Honest numbers after recalibration**, from `core/validation.py` (one bar per 21-day horizon; thresholds re-tuned on data *before*
each cutoff with a 21-bar embargo and scored only on the later block; expanding window, 4 folds starting at 50% of history):

| Asset | Old playbook claim | Full-history active (naive) | Walk-forward accuracy (95% CI) | Independent trades | p_win used for sizing | Verdict |
|---|---|---|---|---|---|---|
| ETH | 73.15% | 65.0% | 65.0% (47.9–78.5) | 34 | 0.569 | Best candidate, unproven |
| BRK_B | 69.39% | 64.5% | 61.9% (46.1–75.9) | 37 | 0.557 | Weak, unproven |
| SP500 | 72.94% | 59.3% | 61.8% (46.3–76.8) | 35 | 0.555 | Weak, unproven |
| NVDA | 84.44% | 64.5% | 61.3% (47.0–75.8) | 40 | 0.557 | Weak, unproven |
| GOLD | 73.17% | 63.6% | 60.7% (45.7–74.3) | 41 | 0.554 | Weak, unproven |
| GOOGL | 87.50% | 63.1% | 60.6% (43.7–75.3) | 33 | 0.548 | Weak, unproven |
| BTC | 74.78% | 51.5% | 53.7% (41.1–64.8) | 64 | 0.523 | Barely above a coin flip |
| JPY_USD | 78.72% | 46.9% | 47.3% (30.7–66.0) | 27 | 0.500 | No edge |

**No asset has a statistically proven edge** (every 95% lower bound is at or below 50%), because each has only ~27–64 independent
21-day trades.

**Compare against the trivial baseline, not 50%.** Over the same walk-forward period, "always long" was right this often:

| Asset | Model (walk-forward) | Always long | Share of model calls that were LONG | Beats the baseline? |
|---|---|---|---|---|
| ETH | 65.0% | 47.5% | 46% | Yes, the only clear case |
| BRK_B | 61.9% | 60.7% | 91% | Barely (it is mostly always-long) |
| GOOGL | 60.6% | 60.4% | 89% | No difference |
| BTC | 53.7% | 54.0% | 57% | No |
| GOLD | 60.7% | 63.6% | 65% | No, worse |
| NVDA | 61.3% | 66.2% | 96% | No, worse |
| SP500 | 61.8% | 68.1% | 55% | No, worse |
| JPY_USD | 47.3% | 61.0% | 48% | No, much worse |

Most of the apparent 60%+ accuracy on equities and gold is market drift, not skill. Only ETH shows accuracy above its own base rate.

Caveats:
* The "held-out 20%" accuracy that `calibrate_asset_thresholds.m` prints (e.g. GOOGL 89.7%, ETH 76.8%) is untouched by tuning but
  flattering: that final stretch was an easy, trending period. Use the walk-forward column.
* Features and ensemble members were still selected on the full history upstream (`rebuild_ensemble.m`), so even the walk-forward
  numbers are an upper bound.
* Profit factors, Sharpe ratios, CAGRs and equity curves in the rest of this document came from the tuned block and should be
  disregarded.

Position sizing uses the walk-forward win probability (`<ASSET>_honest_validation.json`, refreshed by the pipeline before each
signal), **separately for longs and shorts** and shrunk toward how often the asset moved that way anyway, and only allows
probe-sized positions while the edge is unproven; portfolio allocation is in `core/allocation.py`.

**TimesFM 3.0, backtested for the first time** (`core/timesfm_backtest.py`, same walk-forward dates as the KNN, only past closes):
* With 128 bars of context (the old live setting) its 21-day direction was a coin flip or worse on every asset (44–53%).
  With 512 bars it was 44–64%, and it never beat "always long" in any calendar year. The live bridge now uses 512.
* Taking a KNN signal only when TimesFM agrees (512 bars) helped on ETH, GOOGL, SP500, BRK_B and NVDA and hurt on GOLD, JPY_USD
  and BTC, on only ~17–34 trades each: suggestive, not proven.
* No sign of pretraining leakage (older years are not better than recent ones).

**Pooled meta-model** (`core/meta_model.py`, one logistic regression over all assets, quarterly walk-forward refits): 60.3% vs 59.7%
for always long and 60.7% for the raw KNN vote (2023-10..2026-09, 8 assets). It does not beat the baseline, so it is reported
on each signal but never used for sizing until a future walk-forward shows `beats_always_long: true`.

**Data bug found and fixed:** one asset's price file had stopped on 2018-10-18 (plus one fake "today" bar), and the cache was never
refreshed because freshness was judged by file time, which every read bumped. Every number above for that asset came from 2010–2018 data.
The data engine now checks the bars themselves (`data_is_current`) and the pipeline refuses to trade stale data. That asset had to be
reset (Scenario 2) before its signals meant anything.

---

## Update (2026-09-30): can more ensembling, longer windows or better training reach 70%? Tested: no

Goal was ≥70% honest 21-day directional accuracy on every asset. Every test below is causal walk-forward on data the
model never saw (features chosen on earlier data only, thresholds fixed before scoring, analogs limited to bars whose
outcome was already known), scored on non-overlapping 21-day trades against "always long".

| Test | Result |
|---|---|
| Raw price-shape analogs, lookback 14 to 256 days | Coin flip at every length |
| Indicator-window analogs, 28d vs 64d vs 128d (128d sampled every 4th day so the vector stays small) | 28d best (about 54%); longer windows never better; all below always-long (58%) |
| 30-member KNN ensemble, confidence = share of members that agree | Accuracy flat or inverted vs confidence on 7 of 9 assets; walk-forward gating found a usable threshold for only 2 |
| Gradient boosting on the same 213 price-derived features, all assets pooled (45k rows) | AUC 0.50; when it said ≥70% the outcome was up 58.9% of the time (base rate 58.7%) |
| Same model on **market context** (VIX/SKEW/MOVE, curve, credit, dollar, copper/gold, rotation) | AUC 0.54, above 0.5 in 14 of 14 test years |

Conclusion: the price-derived indicators carry almost no honest 21-day directional information beyond each asset's drift, so
more ensembling or tuning cannot reach 70%. Adding those indicators to the market-context features made the model worse.

**What was added:** `core/market_context.py` (causal cross-asset panel, every feature lagged one day) and
`core/regime_model.py` (one small logistic model shared by all assets, refit yearly). It is refreshed by
`core.research_refresh` after every Scenario 2 (full reset) run. Result, walk-forward 2014-2026, long side only:

| Selection | Rose after 21 days | Independent trades |
|---|---|---|
| Always long (base rate) | 58.1% | ~1,300 |
| Market context "favorable" (top 30% of the asset's own history) | 61.4% (95% CI 57-66) | ~470 |
| Favorable **and** the KNN's active signal is LONG (real KNN exports, 2018+) | 65.1% (95% CI 55-73) | ~100 |

A real but modest lift, not 70%. Low-probability calls did not predict falls (shorts hit 40-50%), so it is long-only.

**Asset-specific data, tried and NOT adopted (2026-09-30).** Same walk-forward, paired against the shipped model on identical
rows, with a 21-day block bootstrap on the AUC difference:

| Group | Data added | Result vs shipped model |
|---|---|---|
| BTC, ETH | Binance funding rates, Fear & Greed, stablecoin supply, ETH/BTC | AUC +0.01 to +0.03, CI spans zero (-0.08..+0.10); better in only 3-4 of 7 years; alone the data scores ≤0.51; stacking made it worse |
| GOLD | 10y real yield, breakevens, gold/silver, miners, GVZ | +0.005 to +0.012, CI spans zero; 6-7 of 14 years |
| JPY_USD | US-Japan rate differential, Nikkei, EWJ | Worse (-0.09, CI excludes zero) |
| NVDA, GOOGL, SP500, BRK_B | SOX/NDX relative strength, growth vs value, equal-weight vs cap-weight | No difference (GOOGL worse) |

None of it adds reliable out-of-sample information, so nothing was wired into the app. Note that BTC/ETH already score the best
AUC of any group (0.57) under the shipped market-context model.

**Model refinements and trading outcomes, tried and NOT adopted (2026-09-30).** Paired against the shipped regime model on
identical rows (2013-2026), block-bootstrap CIs:

| Idea | AUC vs shipped (0.539) | Verdict |
|---|---|---|
| Add vol-scaled time-series momentum, trend, drawdown per asset | 0.536 (-0.003, CI excludes zero) | Slightly worse |
| Asset-class-specific reactions to context (crypto / gold / FX vs equities) | 0.528 (-0.010) | Worse |
| Average logistic with a shallow gradient-boosting model | 0.541 (+0.002, CI spans zero; -0.003 in 2020-26) | No reliable gain |

Outcome test (staggered 21-day holds, walk-forward thresholds, no costs): "favorable only" had a *lower* Sharpe than
buy-and-hold (0.63 vs 0.74) because it sits out ~65% of the time; "skip the worst 30%" matched it (0.73). Max drawdown fell
(-37% and -46% vs -52%) only roughly in proportion to lower exposure. The filter is not a timing edge in P&L terms either.

**Broad KNN-analog grid, and where "very high accuracy" comes from (2026-09-30).** The claim that the analog KNN can be very
accurate "depending on the input" was tested directly. 24 input/similarity configs (raw price shape, daily returns,
indicator windows with 8 or 32 indicators, macro-regime vectors, price+macro; windows 14 to 128 days; **Pearson and
Spearman**), 4 aggregators (mean, median, similarity-weighted, vote), K = 5/10/20/50, and gating by neighbour agreement or
similarity, about 1,900 honest variants across the 9 assets. Neighbours were causal (outcome known at query time) and the
label is the true 21-day-ahead return. Configs were ranked on 2012-2019 only and confirmed on 2020-2026.

| Finding | Number |
|---|---|
| Honest ungated accuracy, all 24 configs | 52-55% (always-long on the same trades: 58-59%) |
| Mean vs median vs weighted vs vote | within about 1 point; vote marginally best |
| Larger K | helps only by drifting toward the always-long rate (K=50: 56%) |
| Agreement >= 0.8 gate | about 56-57% on ~100 trades; still below always-long on the same trades |
| Top 50 variants on the design period, then holdout | only 8% beat always-long; mean holdout edge -1.6 points |
| Best holdout of anything with >= 60 trades | about 62%, not better than always-long |
| BTC 10-feature foundation, honest neighbours | 51% |

Positive control (same code, but neighbours may come from days adjacent to the query, so their 21-day outcomes overlap the
query's): indicator-window KNN scores **77-78% ungated and 93-97% at >=80-90% agreement**. Raw price-shape inputs do not
show this, because adjacent price windows differ more than adjacent slow-indicator windows do. So very high accuracy from
indicator inputs is real *as a measurement* and disappears when neighbours must be from the past.

Second inflator: choosing the indicators by IC on the same history that is then scored (the oracle test) lifts the
>=90% agreement tier from about 50% to 59% on average (NVDA 75%, SP500 71%, GOLD 67%), each on only 5-15 trades.
Tuning thresholds on the scored block (fixed on 2026-09-29) and counting overlapping days as separate trades add more.

Label alignment, checked (an earlier draft of this note wrongly called it a bug): `make_inputs.m` returns
`target_returns(r) = log(Close(b+1)/Close(b))` for the feature bar `b = valid_idx(r)`, so the label
`sum(ret_all(t : t+20))` is exactly `log(Close(b+21)/Close(b))` (verified on ETH, max difference 0): the 21 days AFTER the
feature bar, with no known day inside it. Two conventions to keep in mind when joining files by date:
* The feature rows stop at bar `N-1`; the exported `date` of a row is the date of the NEXT bar (`opentimes(warmup+1:end)`
  against `valid_idx(1) = warmup`). So a signal dated D uses information through the close of D-1 and its label runs from
  the close of D-1 to the close of D+20. A trade entered at the close of D resolves 21 bars later; the two directions
  disagree on 7-10% of bars but the KNN's accuracy is the same against either (BTC raw vote 54.5% vs 54.3%).
* The live forecast queries the last completed bar's features and applies the analog outcomes to the latest price, a
  one-day anchoring approximation, consistent with how the backtest queries.
`core/regime_model.py` joins the KNN exports by date; its market-context features are lagged one day, so both sides use
information through the close of D-1 and the join is well formed.

**Seven further ideas, tried in order with the pass/fail rule fixed in advance (2026-09-30).** Rule for the AUC tests: pooled
AUC improves by at least +0.004 over the shipped model on identical rows, the 95% block-bootstrap interval excludes zero,
and the gain is positive in both halves (2013-19 and 2020-26). Ideas that measure something else state their own rule.

| # | Idea | Result | Verdict |
|---|---|---|---|
| 1 | More free context: full-history credit spread (BAA-10Y), Fed net liquidity, claims, stress index, policy uncertainty, Nasdaq/Russell vol, CFTC positioning (38 features) | dAUC -0.009 [-0.035, +0.017]; no group passes (best: claims/stress/EPU/vol +0.006, negative in 2013-19) | Rejected |
| 2 | Fit KNN neighbour statistics + context instead of hand-gating (2021+; KNN exports start ~2018) | KNN stats alone AUC 0.507; every stack worse than context alone (-0.003 to -0.020) | Rejected |
| 3 | Rank the 9 assets against each other, long top-k | Hit-rate lift -1.7 to -2.6 points; top-3 excess return -0.30% [-0.86, +0.26]. Top-1 shows +1.69% excess return but its hit rate is BELOW the base rate (a few big winners, not accuracy) | Rejected |
| 4 | Score real trades: take-profit/stop brackets sized by each asset's own volatility | The shipped favorable filter gives +0.053 R [+0.003, +0.110] on the symmetric 0.5-sigma bracket, but this only restates the ~+3 points already shipped. A model trained directly on the bracket outcome failed its primary test (dAUC +0.012 [-0.002, +0.025], negative in 2013-19) | Not adopted as an improvement |
| 5 | Train on several horizons (10/15/21/30 days), score on 21 | dAUC +0.0048 [-0.0000, +0.0097], negative in 2013-19 | Rejected |
| 6 | Predicted move size as a filter on favorable entries | High predicted-move tercile has a LOWER up-rate (-2.7 points); the calm tercile is +3.1 points [-0.1, +6.7] (opposite of the hypothesis, not adopted) | Rejected |
| 7 | Live forward tracking (`core/forward_ledger.py`) | Implemented; see below | Adopted (infrastructure) |

Leads recorded but NOT adopted (they failed or were not the pre-registered primary): the asymmetric bracket (take-profit
+1.0 sigma, stop -0.5 sigma) with a model trained directly on it (dAUC +0.016 [+0.004, +0.028], both halves positive;
favorable expectancy +0.108 R vs all, CI [+0.024, +0.197]) and the calm-regime tercile. With the primary variants failing,
picking whichever variant passed would be cherry-picking; the forward ledger is how they get confirmed or dropped.

**Forward ledger.** Every signal build logs one reading per asset and bar to `journal/forward_ledger.csv` (context
probability, threshold, favorable flag, KNN vote, tier). Rows resolve 21 bars later from the price CSVs (direction plus the
two brackets above) inside `core.research_refresh`, or on demand at `GET /api/forward-ledger`. Pre-registered hypotheses:
H1 favorable rows rise more often than all rows (95% lower bound above the all-rows rate); H2 the asymmetric bracket has a
higher mean R for favorable rows. No verdict is reported until 30 independent favorable trades (rows / 21) have resolved,
roughly eight months at the current cadence. The shipped model was fitted on data through 2026-09-09, so every ledger
row is genuinely unseen. The first row was logged 2026-09-30 and outcomes start resolving around 2026-11-01.

**Trade card now shows:** an Edge Status verdict (no edge / unproven / supported, judged against a direction-blind caller,
always-long and 50%), walk-forward accuracy with trade count next to the number it must beat, and the market-context
verdict with its own historical hit rate. By this rule all nine assets currently read "no edge" as standalone KNN signals.

## Update (2026-09-30, later): the dashboard's 85% was synthetic; what changed

**Finding.** The Live Mark-to-Market dashboard showed 454 closed trades, an 85.2% win rate, Sharpe 1.70 and +$269,866. About
450 of those trades were synthetic replay cards (`core/historical_trades.py`, since deleted along with the card files): for each card the code drew a random number
against the asset's claimed backtest accuracy and then flipped the call to match the realised 21-day return, and the
"confidence" was a random draw. The win rate was therefore the accuracy that had been typed in (387 wins = exactly the number of
WIN cards on disk), not a model result. The real journal held 4 closed trades (1 win, 3 losses, including a -19.58%
short) and 9 open ones. The synthetic cards, their generator and the `include_simulated` option have since been deleted entirely; there are no simulated trades anywhere in the system.

**Other defects fixed in the same pass**
* A later ABSTAIN reading for the same asset and day hid an open trade from the journal and from mark-to-market (the
  09-29 GOLD short was missing from the dashboard). Only repeated no-trade readings collapse now.
* The journal's win rate counted floating gains on open trades as wins. Realized statistics now use closed trades only.
* Floating P&L used margin as the position size while realized P&L used margin x leverage (3-5x smaller). Both use the
  notional now.
* The TP/SL gauge label "42% to TP" was the position on the SL-to-TP band, so a losing trade showed positive "progress". It
  now shows progress from entry (negative when moving toward the stop) and the R-multiple.
* Trades were closed after 21 CALENDAR days, but the model's 21-day outcome is 21 BARS. For equities, indices, gold and FX
  that is ~15 bars instead of 21, so the target and stop were judged over a shorter window than the one validated. The
  exit is now the 21st bar (`core/horizon.py`; holidays are not modelled). Signals dated on a weekend used to skip the
  first trading day when checking TP/SL.
* The journal's asset filter was never populated (the journal loaded before the asset list arrived).

**Stacking.** Nothing stopped the same idea being opened again on the next run: three GOOGL longs within four days, three
GOLD shorts, three crypto shorts (only same-asset-same-direction was checked, and only since 2026-09-30). The open book was
risking about 39% of a $1,000 account if every stop hit, against an intended portfolio heat budget of 6%, and the joint
allocation ignored positions that were already open. Now: one open trade per asset (the opposite direction is refused while
it runs), at most 2 per correlated group and direction, and the allocation deducts open risk.

**Short-side measurement (walk-forward, independent trades; `*_honest_validation.json`).**

| Asset | Short hit rate | Base rate (market fell) | Trades | Lower 95% bound | Edge proven |
|---|---|---|---|---|---|
| BRK_B | 37.2% | 38.8% | 15 | 19.8 | no |
| BTC | 47.2% | 45.8% | 22 | 26.9 | no |
| ETH | 52.1% | 51.4% | 17 | 31.0 | no |
| GOLD | 20.1% | 40.7% | 8 | 7.1 | no (worse than the market) |
| GOOGL | 57.3% | 38.1% | 6 | 18.8 | no (only 6 trades) |
| JPY_USD | 31.4% | 42.7% | 9 | 12.1 | no |
| NVDA | 36.2% | 35.5% | 12 | 13.8 | no |
| SP500 | 26.6% | 32.0% | 11 | 9.7 | no |
| **Pooled** | **39.6%** | **42.4%** | 111 | - | 0 of 9 |

Longs pooled 57.4% against a 58.7% base rate (202 trades): no measurable skill either, but shorts are worse and trade against
the drift. Default policy: an unproven SHORT is sized at 50% of normal on top of the existing unproven-edge probe cap
(Settings > short-side policy: probe / off / normal); the per-asset policy lab keeps switching off directions that lost in
walk-forward. A short earns full size only when its walk-forward lower 95% bound beats its base rate.

**Live Scoreboard.** The Performance tab now leads with the real record next to the same-window market, a direction-blind
caller and a coin flip, counts independent trades (overlapping windows on one asset merge), and withholds a verdict below 30
independent closed trades. The forward ledger's progress (independent favorable trades resolved out of 30) is shown there
too. The asymmetric-bracket lead stays parked until that ledger has resolved enough trades.

## Update (2026-10-04): Market Shape Discretization, Archetype Centroids, SAX Bins, and DTW (Ideas 1–5)

Tested directly on all nine assets (`BTC`, `ETH`, `GOLD`, `GOOGL`, `JPY_USD`, `NVDA`, `SP500`, `BRK_B`), 2016–present causal walk-forward with a 21-bar embargo and non-overlapping 21-bar trade evaluation (averaged across all 21 phase offsets).

Question: Can we improve the KNN across all assets by conforming price action into pre-made shapes, archetypes, or discrete bins?

| # | Experiment / Script | Description | Accuracy / Metric | Always-Long Baseline | Verdict |
|---|---|---|---|---|---|
| 1 | `test_idea1_regime_bins.py` | Volatility-regime binned KNN: restrict candidates to same rolling vol tercile | 52.5% (-0.3 vs base) | 59.0% | Rejected (shrinks candidate pool, increases variance) |
| 2 | `test_idea2_shape_archetypes.py` | Pre-made shape archetypes: cluster 28d paths into K=8 canonical K-Means centroids | 57.6% | 59.2% (-1.6 vs long) | Rejected (cannot beat drift; short calls drag down P&L) |
| 3 | `test_idea3_sax_bins.py` | Symbolic Aggregate ApproXimation (SAX): 4-letter words with >=60% consensus gating | 56.8% (active 36%) | 59.2% (-2.4 vs long) | Rejected (even high-conviction shapes lag passive drift) |
| 4 | `test_idea4_dtw.py` | Dynamic Time Warping (DTW) with +/-3 bar Sakoe-Chiba elastic warping | 54.0% | 59.2% (-5.2 vs long) | Rejected (elastic warping overfits spurious chart noise) |
| 5 | `test_idea5_expectancy_brackets.py` | Asymmetric volatility brackets (TP=+1.0s, SL=-0.5s): KNN consensus gating vs unconditional | E[R] +0.189 R | E[R] +0.234 R | Rejected as directional filter (cuts profitable bull exposure) |
| 6 | `test_idea6_long_flat_policy.py` | Long/Flat vs. Long/Short policy: cash (0%) on bearish signals instead of shorting | Sharpe +0.57 / CAGR +16.2% | Sharpe +0.14 / CAGR -10.0% (L/S) | **ADOPTED**: 4x Sharpe boost, cuts MDD to 45.3%, converts -10% CAGR to +16.2% |
| 7 | `test_idea7_market_context_gating.py` | Market Context Macro Gating: Favorable Only vs. Skip Worst 30% vs. Base Long/Flat | Sharpe +0.53 / CAGR +14.7% | Sharpe +0.56 / CAGR +15.5% (Base) | Rejected as blanket gate (aids crypto, but sits out too much equity momentum) |
| 8 | `test_idea8_dynamic_range_stops.py` | Dynamic Analog Range Stops (P15 MAE / P75 MFE) vs. Fixed (6%/3%) & Vol Brackets | Sharpe +0.46 / CAGR +9.8% | Sharpe +0.26 / CAGR +2.6% (Fixed) | **ADOPTED**: +77% Sharpe lift and ~4x CAGR vs fixed brackets |
| 9 | `test_idea9_trend_filter.py` | Macro Trend Filter Circuit Breaker (Close > SMA200): abstain when asset is below 200d SMA | MDD 34.0% / CAGR +15.8% | MDD 45.3% / CAGR +16.1% (Base) | **ADOPTED**: Slashes portfolio MDD by -11.3% (NVDA 33% vs 55%, ETH 49% vs 69%) |
| 10 | `test_idea10_breakeven_ratchet.py` | Break-Even Trailing Ratchet (+0.8R / +1.0R to move stop to entry price) | E[R] +0.196 R | E[R] +0.223 R (Standard) | Rejected: premature scratches on normal volatility pullbacks choke full +2R winners |
| 11 | `test_idea11_timesfm_governance.py` | Google TimesFM 3.0 AI Consensus Confirmation (512-bar context agreement) | Sharpe +0.45 / CAGR +19.4% | Sharpe +0.55 / CAGR +30.5% (Base) | Rejected as blanket gate: transformer lags fast breakouts on Bitcoin and Gold |
| 12 | `test_idea12_relative_strength_ranking.py` | Cross-Sectional Relative Strength (RS) Ranking: concentrate in Top-2 / Top-3 RS Leaders | Sharpe +0.09 / CAGR -1.7% | Sharpe +0.31 / CAGR +4.4% (Equal-Weight) | Rejected: turnover drag, whipsaws, and loss of portfolio diversification destroy compounding |

Key findings:
1. **The Short-Side Penalty**: All assets exhibit structural upward drift (55–69%). Whenever shape models identify a "bearish shape" and short, win rate drops to 40–45%, dragging the system below a direction-blind baseline. Active shorting produced an average CAGR of -10.0% across the 9 assets.
2. **Geometric Shape Overfitting**: In Brownian motion with low signal-to-noise, two 28-day charts can look identical in Euclidean, Spearman, or DTW distance, yet their subsequent 21-day trajectories diverge completely.
3. **The 2:1 Asymmetric Bracket Edge**: The asymmetric bracket itself yields strongly positive expectancy (+0.234 R), but price-shape KNN filtering degrades it to +0.189 R by sitting out bull moves.
4. **Adoption of Idea 6 (Long/Flat Policy)**: Setting `"shorts_mode": "off"` in `config/app_settings.json` turns all unproven short signals into clean ABSTAIN / Cash positions. This eliminated catastrophic short losses across all assets (e.g. BTC CAGR moved from -2.8% to +42.0%, NVDA from +1.7% to +38.1%, ETH from -36.4% to +18.2%), boosting average Sharpe from +0.14 to +0.57.
5. **Adoption of Idea 8 (Dynamic Analog Range Barriers)**: Static percentage stops (e.g. fixed 3% stop) fail by stopping out volatile assets (BTC/NVDA) on normal intraday breathing room and leaving massive upside on the table. Deriving TP and SL dynamically from the analog distribution's P15 adverse excursion and P75 favorable excursion lifted Sharpe from +0.26 to +0.46 and CAGR from +2.6% to +9.8%, validating the live MoE Forecast Range architecture.
6. **Adoption of Idea 9 (Macro Trend Filter Circuit Breaker)**: Gating Long entries by $Close > SMA_{200}$ prevents catching falling knives in macro bear markets. It cut portfolio maximum drawdowns by -11.3 percentage points (down to 34.0%) while maintaining +15.8% CAGR with 46% market exposure.
7. **Failure of Premature Scratches (Idea 10)**: Ratcheting stops to break-even after a partial run (+0.8R) choked winning trades on ordinary retracements, dropping expectancy across the board.
8. **Failure of Concentrated Momentum Chasing (Idea 12)**: Daily top-2 relative strength concentration suffered from turnover friction and lost the essential benefit of risk diversification across uncorrelated assets.

## Update (2026-09-30, full logic audit): look-ahead and alignment defects removed


Every defect below was found by reading the code and confirmed numerically; none had been caught by the earlier honest-validation
work because that work scored the exports, not the code that produced them. **Re-run a Scenario 2 full reset for every asset**:
the saved models, cut-offs, thresholds and backtests were produced with the old definitions.

* **Regime volatility leaked one future return.** The backtest, calibration, threshold search and ensemble rebuild classified each
  signal's volatility regime with a window that included the very return the signal predicts. All four now use
  `causal_regime_vol.m`, which equals what the live forecast computes (verified to 1e-17). The Python side reads the same
  per-asset cut-offs from the model (`core/regime_labels.py`).
* **Volatility scaling of neighbours looked into the future.** The analogue paths are rescaled by the ratio of the query's
  volatility to each neighbour's. The ensemble computed both with a *forward* window (`movmean(...,[0 L-1])`), so in the backtest the
  query's own scale used up to 34 bars after the signal, while live used a backward window. All paths now use the trailing window.
* **One feature was non-causal.** `GARCH_Proxy_Vol` scaled its recursion by the full-sample mean of squared returns. It is now an
  expanding mean. No trained model used it. All 214 features were then tested: truncating the history by 1, 7, 40 or 200 bars
  changes no row.
* **The live forecast could be a day stale.** The newest CSV bar is today's still-forming bar for crypto, which the model rightly
  leaves out. For equities, gold and FX before the session opens, the newest bar is a finished close that the model also dropped.
  `future_forecast_knn.m` now uses the newest bar when it is dated before today (UTC) and leaves it out when it is dated today, and
  anchors the forecast fan at the last closed bar. The signal carries `feature_date`, `last_bar_partial` and `anchor_price`. On
  2026-09-30 this flipped the NVDA vote from +0.44 to -0.71, i.e. the stale day mattered.
* **The card and the journal judged different trades.** Python recomputed take-profit and stop from the forecast bands while MATLAB's
  card and risk gate used clamped levels (min 1% from entry). MATLAB now exports `tp_price`, `sl_price`, `risk_reward` and Python
  uses them. A trade whose target or stop lies on the wrong side of the entry is refused (it used to book an instant "win" at a loss).
* **Unvalidated direction flips removed.** `trade_signal.m` reversed a LONG into a SHORT (and the reverse) when the forecast path
  looked one-sided. No evidence covers a reversed trade, so those cases now abstain instead.
* **The journal flattered results.** A bar that touched both target and stop was booked as a win, and a stop that gapped was filled at the
  stop price. Both are now pessimistic (loss; fill at the open).
* **Analogue-history cache** ignored price updates, could hold a date-filtered slice, and kept old regime labels. It is now
  fingerprinted, extended incrementally and never written from a filtered run.
* **Bitcoin history window** was 3000, 3500 or uncapped depending on the script; all use 3500 now (others 2500).

**Items first left as designed, now fixed (2026-10-01).**
* *Regime cut-offs.* They were terciles of the asset's first 30% of history, so a later, calmer era was mostly labelled low
  volatility (NVDA: 52% "high", GOLD: 60% "high" in the saved models). A regime is now the tercile of a bar's volatility within the
  asset's own trailing 756 bars (`causal_regime_labels.m`, mirrored by `core/regime_labels.py`, verified identical on real prices).
* *Costs.* The journal booked raw price moves. Realised and floating P&L are now net of costs (`core/trade_costs.py`): 0.05% taker
  fee + 0.03% slippage per side, and the app's `daily_funding_rate` (0.03%/day) charged to longs only (a short is never credited).
  Outcome follows the net result, so a hair of profit that does not cover costs is a loss. Override with a `trade_costs` object
  in `config/app_settings.json`. Trades closed before this change keep their old gross figures.
* *TimesFM contrarian-short filter.* Back-tested on all nine assets (`scripts/research/tfm_filter_study.py`): the KNN shorts it
  blocks hit 39.1%, the ones it allows 39.6% (no difference), and TimesFM's direction barely separates market up-rates (59.5% vs
  57.4%); the long-side size cut is no better (54.6% vs 59.3%, overlapping intervals). TimesFM now only informs: governance needs
  `timesfm.govern_signals` AND `timesfm.governance_validated` true, both off. The per-asset policy lab was already honest (chosen
  on one half of the walk-forward, confirmed on the unseen half) and is unchanged.

**Still true.** KNN shorts hit 39.3% overall (below break-even), which the policy lab handles per asset; nothing here creates edge.

**Full reset of all nine assets under these definitions (2026-10-01).** Honest walk-forward (`*_honest_validation.json`, independent
trades, 95% interval) against always-long, the bar that matters:

| asset | walk-forward | n | 95% interval | always long | verdict |
|---|---|---|---|---|---|
| BTC | 54.5% | 65 | 41.9-65.4 | 54.1% | unproven |
| ETH | 56.3% | 32 | 39.3-71.8 | 47.2% | unproven |
| SP500 | 57.6% | 39 | 41.0-70.7 | 68.0% | no edge |
| BRK_B | 58.1% | 37 | 40.9-71.3 | 60.5% | no edge |
| GOOGL | 57.5% | 27 | 40.7-75.5 | 60.3% | no edge |
| JPY_USD | 52.7% | 29 | 34.4-68.6 | 58.8% | no edge |
| GOLD | 49.7% | 26 | 32.1-67.9 | 63.7% | no edge |
| NVDA | 47.9% | 25 | 30.0-66.5 | 66.4% | no edge |

Removing the leaks changed the numbers by a point or two, not by 15: the leaks were not what stood between the model and 70%. No asset
is "edge supported"; all nine abstain today.

## Update (2026-10-01, later): "always long works, so trust the analogs asymmetrically" - tested, no

Idea (from the user): always-long wins 55-68% of 21-day windows, so the drift should tell us which analogs / models to trust.
Tested four ways on causal data, plus two measurements that put the 70% goal in context (`scripts/research/`):

| Test | Result |
|---|---|
| Information in the shipped KNN's own scores (`drift_prior_test.py`): AUC for "rose over 21 bars" | 0.46-0.57 per asset, every 95% interval contains 0.5 |
| Drift-aware rule: predict UP unless the vote is below -b, b tuned walk-forward on earlier data only | 54.9% vs plain KNN vote 52.9% vs always long 58.6%: **-3.5 points vs always long** (95% CI -6.8 to -0.6) |
| Pooled analog library of all nine assets (`pooled_analog_test.py`; 72k windows, scale-free shapes, 24 configs: 4 shapes x K 20/100 x own/all/others library) | AUC 0.48-0.52; accuracy 50.5-56.4% vs always long 57.7%; best config -1.3 points. Pooling changed the AUC by at most 0.02 |
| Trust the models that were recently right (`adaptive_trust_test.py`, per-model votes of the 63-model ensemble on SP500, NVDA, GOLD, BTC; hit-rate, skill-beyond-drift and top-5 weightings) | 52.8-53.2% vs equal vote 52.3% vs always long 63.0%; -12 to -15 points on SP500/NVDA/GOLD (CI excludes 0). It does not even learn the drift |
| Be selective with the one honest signal, the market-context model (`selectivity_curve.py`) | win rate 61.0% on the best 50% of days (735 independent trades), 61.2% on 30%, then **falls**: 57.2% on 10%, 53.8% on 5% |

Why no weighting can work: if a score has AUC 0.5, the best any decision rule can do is the base rate, which is always-long. To
reach 70% accuracy a classifier needs AUC about 0.74-0.77 at base rates of 50-62% (0.68 for SP500, whose always-long rate is 68%).
The best honest AUC anywhere in this project is 0.54, and 0.54 moves accuracy by about 3 points, not 12.

**The win rate itself is not an edge** (`bracket_winrate_test.py`, always-long entered every bar since 2012, nine assets, net of
the app's costs: 0.05% fee + 0.03% slippage per side, 0.03%/day funding on longs, stop assumed first when a bar touches both):

| Take-profit / stop (in 21-day sigmas) | Win rate | Expectancy per trade | Years with positive expectancy |
|---|---|---|---|
| hold 21 bars, no bracket | 50.0% | +1.13% | |
| 0.25 / 2.0 | **72.1%** | -0.68% | 2 of 15 |
| 0.5 / 2.0 | 61.9% | -0.36% | 6 of 15 |
| 1.0 / 1.0 | 51.0% | +0.34% | 8 of 15 |
| 2.0 / 1.0 | 48.9% | +0.95% | 9 of 15 |

A 70%+ win rate is one parameter away and loses money; the money-making brackets win about half the time. A win rate means
nothing without the reward:risk it was bought with. Funding alone (0.63% per 21 days at the app's 0.03%/day) turns a 58%
directional hit rate into a 50% net win rate on a plain 21-day hold.

**Honest ceiling with free daily data, unchanged:** about 61-64% on selective long-only calls (market-context favorable, 61.2%;
favorable and KNN active long, 63.8% on 103 independent trades after the 2026-10-01 rebuild).

## Update (2026-10-01, later still): a TimesFM-style network pretrained on all public price history - tested, informational only

Idea (from the user): train a network like the one in `GitHub/test` (a GRU with TimesFM-style window normalisation) on all publicly
available trade data, then use it going forward on the assets that are traded, next to the KNN and TimesFM. That folder's own
README already found no signal on 100 assets with a 2023-25 validation block; this repeats it at much larger scale and with a protocol
that answers the question asked (`scripts/research/global_nn/`).

**Data.** 1,086 daily series, 9.4 million returns: Ken French's 49 industry portfolios + market from 1926 (survivor-free), today's
S&P 500 and 400 members (history from 1962 where it exists; survivor-biased), 31 world indices (S&P 500 from 1927), 66 ETFs, 21 FX
pairs, 22 futures, 17 cryptocurrencies. 45 series start before 1950, 80 before 1970, 411 before 1990. (FRED was unreachable, so
no pre-1990 FX; the French portfolios cover the early decades.)

**Protocol (fixed before any result).** One shared network, input = the last 256 daily log returns of a series (z-scored per window
as in TimesFM's RevIN, plus ln vol, vol ratio and trend t-stat), output = P(rise over the next 21 bars). Trained on 4.8 million
windows whose outcome ended before 2009-10-15, early-stopped on 2009-11..2012-11, then **frozen and applied out of time to every
window decided from 2013-01-01 to 2026-09** (the user's "train on everything, predict onward" protocol, with 13 years of
history to judge it instead of one). Four models: GRU and patch-transformer, two seeds each. A pipeline check on a label that is
computable from the input reaches AUC 0.9998, so the training code works.

| Out-of-time AUC for "rose over 21 bars" (0.5 = no information) | Network (4 models) |
|---|---|
| The 9 app assets, pooled | 0.525-0.530 (95% interval about 0.50-0.55) |
| **The same 9 assets, each asset's own time series (mean)** | **0.502-0.509** |
| Survivor-free French industries + market | 0.514-0.521 |
| Today's S&P 500/400 members (survivor-biased) | 0.506-0.515 |
| Commodity / ETF / crypto / FX / index classes | 0.534 / 0.534 / 0.516-0.557 / 0.513 / 0.500 |

**It is not trend-following, and it is not timing.** A 5-feature logistic baseline (momentum t-stats at 21/63/126/252 bars and ln
vol, fitted on the same pre-2010 windows) scores 0.517 on the app assets; ranking the assets by *low volatility alone* scores 0.517.
The network's extra 0.01 is a between-asset effect (which kind of asset tends to rise more often), not forecasting skill: within
each asset's own time series it scores 0.502, the logistic 0.496 and 12-month momentum 0.491. A transformer whose best checkpoint was
epoch 1 (an almost untrained model) scored the same pooled AUC as GRUs trained ten times longer.

**More data does not help.** Same GRU, same seed, same test: 4.8M windows from 1926 -> 0.5254 (another seed 0.5152); from 1970
(4.3M) -> 0.5220; from 1990 (3.1M) -> 0.5265; a random quarter of the series (1.2M windows) -> 0.5254. The 1950-2025 history is
not what limits it.

**Against the signals the app already has, on the same rows** (`stack_eval.py`; pooled AUC, then each asset's own AUC averaged):

| Signal | Pooled | Within asset |
|---|---|---|
| Market context (core/regime_model.py) | 0.540 | 0.531 |
| Pretrained network | 0.530 | 0.504 |
| KNN vote x confidence (2018+) | 0.524 | 0.515 |
| TimesFM zero-shot, 512-bar context (2017+) | **0.488** | **0.468** |

* The network is uncorrelated with the market-context model (rank correlation +0.010) but adds nothing measurable to it:
  rank-average AUC 0.546 vs 0.540 (+0.006, 95% interval -0.016 to +0.025: rejected by the project's acceptance rule), and within
  an asset the blend is *worse* (0.526 vs 0.531).
* Selective long-only win rate on each asset's best 30% of days (thresholds from earlier data only): market context 61.8%,
  network 58.9%, the two averaged 60.2% (all days: 58.1%). Mixing the network in lowers it.
* TimesFM has no demonstrated directional skill on these assets. The network is better than TimesFM and no better than the KNN
  or the market-context model.

**What was built.** `core/nn_models.py` (network definitions), `core/nn_engine.py` (inference from the last 256 closed bars),
`models/global_nn/` (the four trained checkpoints and `meta.json`, trained on all history up to the date in `trained_through`),
a "Pretrained network" line on the forecast panel, and `signal["nn_forecast"]`. **It is informational: it never vetoes, sizes or
selects a trade.** Each day's reading is logged to the forward ledger next to the KNN's and TimesFM's, and the ledger's new
`scorecard` (GET /api/forward-ledger) scores all four voices on the same resolved rows, withholding any verdict until 100
independent windows (about 8-9 months with 9 assets). That is the clean "then onwards" test.
To retrain with fresh prices: `python scripts/research/global_nn/build_universe.py --refresh`, then
`python scripts/research/global_nn/train_final.py` (about 25 minutes on the GPU). A reading from a network trained more than 400
days ago is flagged stale.

## Update (2026-10-01, last): a risk-managed long portfolio next to the signals (the Trade Brain)

Every test in this project says the same thing: nothing predicts 21-day direction better than holding. What survived in the user's
`GitHub/test` research (100 assets, 2001-2025) is not a prediction but a risk rule, and it is now a tab in the hub ("Risk-Managed
Portfolio", `core/trade_brain.py`, `GET /api/portfolio/trade-brain`). It never touches the journal and ignores the KNN, TimesFM and
the pretrained network.

**The rule.** Hold every stock, index, crypto and commodity asset; leave out FX (no long-run premium) and continuous futures series
such as `GC=F` (the price ignores roll costs; switchable on in the page); weight each by 1 / its 63-day volatility; scale the whole
book toward 10% annual volatility, never above 100% invested; rebalance on the last trading day of the week, trade at the next
close, 3-15 bps one way. Weights use only data up to their own close (a test recomputes them on truncated data), the bar still forming
today is left out, and performance **since go-live (2026-10-01) is a true forward test** because the weights cannot be tuned
afterwards.

**Today** (2026-09-30 close, $1,000): 62% invested, 38% cash: S&P 500 20.5%, Berkshire 16.1%, Alphabet 6.5%, BTC 6.0%, NVIDIA 6.0%,
ETH 4.5%; gold and the yen left out.

**Does the method work? Survivor-free check, French 49 industry portfolios 1927-2026**
(`scripts/research/trade_brain_method_check.py`). **Corrected 2026-10-01 evening:** the first version of this table annualised by 252 bars a
year although French's daily data trade six days a week until 1953 (about 300 bars a year before 1952), which overstated the years and
understated every CAGR (the market's came out 9.8% instead of 10.2%, the Trade Brain's 8.1% instead of 9.0%), and it let idle cash earn
nothing with Sharpe not excess of cash. Both are fixed (`core.trade_brain.performance` now annualises by the calendar; the check uses French's
daily risk-free rate for idle cash and reports Sharpe excess of it) and the table below replaces the old one. The conclusions did not change.

| Period | Defensive: Sharpe / CAGR / worst drawdown | Standard | Same industries, no risk control | Market buy & hold |
|---|---|---|---|---|
| 1927-1949 | 0.75 / 8.0% / -41.3% | 0.58 / 6.8% / -54.5% | 0.48 / 9.6% / -83.2% | 0.32 / 5.4% / -84.1% |
| 1950-1989 | 0.96 / 13.8% / -22.0% | 0.63 / 11.1% / -38.2% | 0.63 / 12.9% / -51.7% | 0.59 / 12.2% / -48.2% |
| 1990-2009 | 0.59 / 9.2% / -18.3% | 0.50 / 8.6% / -22.8% | 0.41 / 9.9% / -56.7% | 0.33 / 8.4% / -54.6% |
| 2010-2026 | 0.62 / 7.5% / -15.8% | 0.56 / 7.2% / -23.9% | 0.70 / 13.2% / -38.4% | **0.77** / **14.3%** / -34.2% |
| Whole history | **0.77** / 10.5% / -41.3% | 0.58 / 9.0% / -54.5% | 0.53 / 11.6% / -83.2% | 0.46 / 10.2% / -84.1% |

Worst episodes (return in the window, defensive / standard / market): 1929-32 -23.4% / -53.7% / -83.9%; 1973-74 -18.2% / -32.4% / -41.6%;
2000-02 +4.6% / +0.5% / -36.8%; 2008-09 -13.3% / -16.5% / -44.6%; Feb-Mar 2020 -12.3% / -23.6% / -33.8%; 2022 -10.4% / -11.1% / -24.9%.
Standard mode was on average 80% invested (fully invested on 39% of days), defensive mode 76% (44%).

**Honest reading.** A risk product, not a return product: better Sharpe than the market in three of four eras (not 2010-2026), far
shallower drawdowns, a lag in strong bull markets (2010-2026 CAGR 7.2-7.5% vs 14.3%). Lower risk targets lower the worst drawdown
(defensive: 6% target -28%, 10% -41%, 15% -50%) and cost a little growth (8.9%, 10.5%, 11.0%). On the hub's own assets the backtest is flattered
by hindsight (NVIDIA and bitcoin are here because they won): since 2010 the standard mode returned 10.7% a year with a -21% worst
drawdown and the defensive mode 9.6% with -20%, against 29.7% and -54% for the same assets without risk control.

## Update (2026-10-01, night): can a rule beat buy-and-hold? Can the KNN warn of danger instead? Tested

User, after the evidence above: "buying and holding in market crashes cannot be better than a good strategy; build a better brain that
outperforms it, or improve the KNN." The first half is right in one specific sense (in a crash buy-and-hold is the worst of the lot) and the
test below measures how far it goes. **The protocol was written before any result** (docstring of `scripts/research/better_brain_test.py`).

**Data.** French US market, daily total return 1926-07 .. 2026-08, and the daily risk-free rate (cash earns it; money borrowed above 100%
pays it plus 0.5% a year); French's 49 industry portfolios; 31 world stock indices 1965-2026 (price indices plus a flat 2% a year dividend proxy,
US risk-free as cash). Evaluation from 1927-07 (every signal needs a year of history). Timing is the Trade Brain's: decided at the close of
the last trading day of the week, traded at the next close, earning from the one after; 5 bps per unit of exposure traded (3 bps for the industries).

**Candidates, fixed with textbook parameters, none tuned and none dropped (12).** Single series: SMA200 (hold above the 200-day average,
else cash), TSMOM12 (hold when the 12-month return is positive), TREND3 (average of three trend flags), VM10 and VM15 (exposure = target
volatility / trailing 63-day volatility, never above 100%), VM15x1.5 (the same with leverage up to 150%), TREND3xVM15, DD15 (hold unless
more than 15% below the 252-day high). Multi-asset: the Trade Brain on the 49 industries at 10% and 15% targets, with and without the per-asset
trend filter.

**Pass rule, fixed in advance.** Sharpe (excess of cash) above the market's over the whole history and in at least 3 of 4 eras; whole-history
worst drawdown at most 60% of the market's; CAGR no more than 1.5 points below the market's; and, for single-series rules, a better Sharpe AND a smaller
drawdown than buy-and-hold in at least 70% of the 31 world indices.

| Whole history 1927-07 .. 2026-08 | CAGR | Vol | Sharpe | Worst DD | Calmar | Worst year | 2008-09 |
|---|---|---|---|---|---|---|---|
| Market buy and hold | 10.2% | 17.5% | 0.46 | -84.1% | 0.12 | -44.4% | -44.6% |
| SMA200 | 9.8% | 11.8% | 0.58 | -37.3% | 0.26 | -16.0% | -9.2% |
| TSMOM12 | 10.5% | 12.7% | 0.60 | -39.1% | 0.27 | -17.5% | |
| TREND3 | 9.8% | 11.7% | 0.59 | -46.4% | 0.21 | -14.4% | -6.6% |
| VM10 | 8.5% | 10.4% | 0.54 | -46.6% | 0.18 | -18.2% | |
| VM15 | 9.6% | 13.1% | 0.52 | -62.3% | 0.15 | -25.8% | -24.4% |
| VM15x1.5 (levered) | 10.7% | 15.6% | 0.53 | -62.6% | 0.17 | -27.2% | |
| TREND3xVM15 | 9.2% | 10.2% | 0.61 | -32.1% | 0.29 | -13.5% | -4.9% |
| DD15 | 9.2% | 12.8% | 0.51 | -44.8% | 0.20 | -23.7% | -25.3% |
| Trade Brain 10% (49 industries) | 9.0% | 10.4% | 0.58 | -54.5% | 0.16 | -23.7% | -16.5% |
| Trade Brain 15% | 10.0% | 12.8% | 0.57 | -69.3% | 0.14 | -30.5% | |
| **Trade Brain 10% + trend filter** | 10.5% | 9.4% | **0.77** | -41.3% | 0.25 | -17.0% | -13.3% |
| Trade Brain 15% + trend filter | 11.0% | 11.1% | 0.71 | -50.4% | 0.22 | -19.7% | |
| Equal-weight 49 industries, no risk control | 11.6% | 17.5% | 0.53 | -83.2% | 0.14 | -40.8% | -45.8% |

Sharpe by era (market / SMA200 / TREND3xVM15 / Trade Brain 10% / Trade Brain 10% + trend): 1927-49 0.32 / 0.62 / 0.66 / 0.58 / 0.75;
1950-89 0.59 / 0.61 / 0.61 / 0.63 / 0.96; 1990-2009 0.33 / 0.44 / 0.53 / 0.50 / 0.59; 2010-26 **0.77** / 0.68 / 0.64 / 0.56 / 0.62.
Whole-history Sharpe difference against the market, 95% block-bootstrap interval: SMA200 +0.12 [+0.01, +0.37]; TREND3xVM15 +0.14 [+0.08, +0.43];
Trade Brain 10% +0.11 [+0.05, +0.30]; Trade Brain 10% + trend +0.31 [+0.22, +0.54]; DD15 +0.04 [-0.08, +0.26] (the stop-loss rule is not distinguishable from nothing).

**31 world indices, each rule against that index bought and held** (share with a better Sharpe / share with a smaller worst drawdown / median
Sharpe change / median drawdown ratio / median CAGR change): SMA200 58% / 100% / +0.03 / 0.60 / -1.2 pts; TSMOM12 39% / 100% / -0.03 / 0.68 / -1.8;
TREND3 61% / 100% / +0.03 / 0.60 / -1.0; VM10 48% / 100% / -0.01 / 0.53 / -2.4; VM15 45% / 100% / -0.01 / 0.70 / -1.3; TREND3xVM15 61% / 100% / +0.03 /
0.51 / -2.3; DD15 45% / 97% / -0.03 / 0.69 / -1.5.

**Verdict by the rule.** Only the **Trade Brain with the trend filter** (10% and 15% targets) passes. Every single-series rule fails the
world-index condition: they cut the worst drawdown almost everywhere but raise the Sharpe ratio in only 39-61% of the indices, and the median index gives up
1-2.4 points of CAGR. The un-filtered Trade Brain fails on drawdown (-54.5% and -69.3% against the 50.5% allowed).

**Caveats, stated against ourselves.** (1) Twelve rules were looked at on the same history; the winner is the best of twelve, so its edge is optimistic.
(2) The Trade Brain variants hold 49 industries whose equal-weighted version already beats the cap-weighted market by 1.4 points a year, so part of their CAGR
edge over "the market" is that tilt, not risk control: compare with the equal-weight row (11.6%), against which the defensive mode gives up 1.1 points and
cuts the worst drawdown from -83% to -41%. (3) Single-country survivorship: the US has been the best market of the century.

**Post-hoc robustness (run after the verdict, not part of the rule).**
A. The 31 world indices as one Trade Brain portfolio, 1990-2026 (cash earns US risk-free): defensive 8.2% a year / Sharpe 0.69 / worst drawdown -21.7%;
standard 8.3% / 0.62 / -36.2%; equal weights 10.9% / 0.65 / -51.5%; S&P 500 buy-and-hold 10.7% / 0.51 / -55.5%. 2000-02: defensive -7.9% against -31% to -32%;
2008-09: -12.4% against -41% to -46%; Feb-Mar 2020: -11.3% against -33.5%. Protection replicates on independent markets; the return edge does not.
B. The hub's own 7 held assets (survivors), since 2010: no risk control 29.7% a year / -53.9%; Trade Brain 10% 11.5% / -21.1%; Trade Brain 10% +
trend 10.3% / -20.0%; since 2018 12.3% / -19.2% for the defensive mode against 35.8% / -53.9% without control. On these assets the trend filter is about neutral.

C. Each of the hub's assets on its own (`scripts/research/hub_assets_rules_test.py`; five of the rules; from each asset's first bar plus a year of warm-up, the S&P 500
price index from 1929; cash earns the risk-free rate). Worst drawdown smaller than buy-and-hold in 89-100% of the nine assets (median ratio 0.41-0.91), Sharpe higher in
33-78%, median CAGR change -0.4 to -3.4 points (SMA200 33% / 89% / -3.4; TSMOM12 44% / 100% / -2.0; TREND3 44% / 100% / -0.4; VM15 67% / 100% / -1.2; TREND3xVM15 78% / 100% /
-2.8). Winners and losers: BTC (2018-2026) TSMOM12 52.9% / Sharpe 1.05 / worst drawdown -53% against 38.6% / 0.80 / -77%, TREND3 39.8% / 0.91 / -57%; NVDA SMA200 34.0% / 0.86 / -57%
against 30.2% / 0.72 / -90%; ETH about equal on return with a slightly smaller drawdown; GOOGL, gold and
Berkshire gave up return; JPY_USD earned about nothing either way. Eight years of bitcoin contain two crashes: an illustration, not evidence.

**Leverage and long/short (user: "a 2x long beats buy-and-hold in EVERY asset; long/short with 2-5x is safe").** Built to favour the claim
(`scripts/research/leverage_test.py`): borrowing at the risk-free rate + 0.5% a year, the headline test rebalances to exactly Lx at every close and never liquidates
intraday, survivors (today's S&P 500/400 members, bitcoin, NVIDIA) are in the sample, price indices get a 2% dividend proxy. (1) 1,082 series with 5+ years:
2x beats holding in 23% (stock indices 81%, ETFs 42%, US industries 50%, stocks 25% / 11% for the 400, commodities 14%, FX 10%, crypto 0%), loses money in 33%
(commodities 64%, FX 81%, crypto 82%), and its worst drawdown exceeds 90% in 78%; 3x beats holding in 7% and loses money in 71%; 5x beats it in 1% and loses money in 96%.
(2) The nine assets since their first bar (CAGR buy-and-hold / 2x / 3x / 5x; Kelly leverage; 1 / worst drawdown): BTC 54.3 / 45.5 / -100 / -100; 1.45; 1.20. ETH 27.0 / -29.3 / -100 / -100; 0.80; 1.06.
GOLD 11.0 / 16.6 / 18.4 / 10.4; 3.19; 2.25. GOOGL 24.8 / 38.7 / 40.5 / 7.4; 2.66; 1.53. JPY_USD 1.1 / -1.9 / -6.2 / -18.5; -0.36; 2.06.
NVDA 36.6 / 27.2 / -100 / -100; 1.33; 1.11. SP500 (price index from 1928) 6.3 / 5.2 / 0.2 / -100; 1.35; 1.16. BRK_B 10.6 / 13.4 / 10.8 / -8.7; 2.10; 1.86. Growth at leverage L is
~ L(mu - f) + f - L²sigma²/2, so 2x beats 1x only if (mu - f) > 1.5 sigma², i.e. Kelly leverage > 1.5: the three assets where 2x won (gold, Alphabet, Berkshire) are exactly the three with
Kelly leverage above 1.5. (3) Real margin mechanics (open at 143-1,170 start dates per asset, hold up to 3 years, liquidate on the intraday low at 0.5% maintenance margin), 2x / 3x / 5x:
beats holding / liquidated, BTC 61/31, 55/45, 40/60 %; ETH 43/48, 26/71, 17/83; GOLD 83/0, 83/4, 79/14; GOOGL 89/8, 82/18, 67/33; JPY_USD 33/0, 33/5, 32/26; NVDA 67/29, 57/42, 44/56;
SP500 67/9, 66/20, 54/41; BRK_B 83/1, 80/14, 63/33. (4) The 200-day trend rule on 40 series (the nine assets and 31 world indices; shorts pay 1% a year borrow, earn the risk-free rate on proceeds,
5 bps per unit traded), against buying and holding (median CAGR 10.1%, median worst drawdown -59.5%): long/flat 1x 20% beat, median 8.1% / -38%; 2x 70% beat, 10.6% / -68%, worse drawdown than holding in 57%,
8% lost money; 3x 65% beat, 10.6% / -86%, 12% lost money; 5x 25% beat, 5.0% / -99%, 35% lost money. Long/short 1x 0% beat, 4.6% / -68%, 15% lost money; 2x 2% beat, 0.9% / -96%, 45% lost money; 3x 2%, -8.5% / -100%, 85% lost;
5x 2%, -35% / -100%, 98% lost.

**Every tool together as long/short votes** (`scripts/research/all_tools_longshort_test.py`, PRE-REGISTERED in its docstring). Votes: KNN sign of the raw vote, TimesFM sign of the predicted 21-day return,
market context and the pretrained network (four frozen-before-2010 models) above/below the median of the asset's earlier readings (two years of history needed); combined = mean of the votes of the week (three of four needed);
weekly decisions, next-close execution, costs as above. Pooled equal-weight weekly portfolio of the nine assets from 2021-02-08 (CAGR / Sharpe / worst drawdown): buy and hold 28.1% / 1.02 / -42.3%; buy and hold 2x 45.0% / 0.94 / -71.0%;
long/flat 1x 9.7% / 0.75 / -16.5%; long/short 1x 0.3% / 0.04 / -32.9%; long/short only when all agree 3.2% / 0.42 / -9.0%; long/flat 2x 13.7% / 0.61 / -30.9%; long/short 2x -5.1% / -0.07 / -58.7%.
Beats buy-and-hold in 0-2 of nine assets on CAGR and Sharpe for every rule (smaller drawdown in 5-8 of nine for the 1x rules). 300 random-vote nulls (the same score series circularly shifted, independent per asset):
long/short 1x null Sharpe median 0.57 (5-95%: -0.12 to 1.16), actual 0.04 beats 11% of them; long/flat 1x null median 0.99 (0.60 to 1.38), actual 0.75 beats 16%. Each voice alone as long/short 1x (pooled CAGR / Sharpe): market context -1.8% / 0.03,
network +1.2% / 0.11, TimesFM -3.3% / -0.19, KNN +2.6% / 0.20, against 28.1% / 1.02 for holding. **The pre-registered rule failed**: the combined vote is indistinguishable from random timing, and positions held at 2x only scale that.
Honest statement of what is and is not shown: with perfect foresight of the right longs and shorts buy-and-hold is trivially beaten; no tool in this project has that foresight (the best honest hit rate is 61-64% on selective long calls),
and the leverage tests show that where 2x helped it was an asset-and-period property (Kelly leverage above 1.5), not a property of the multiplier.

**Targets, expiry dates and volatility (user: "long/shorts have expiry dates and volatility means they hit targets frequently").** `scripts/research/bracket_longshort_test.py`
(protocol in its docstring). A long AND a short on every bar since 2012 on the nine assets (coin-flip direction), exits at the first of +k_tp sigma, -k_sl sigma (sigma = trailing 63-day
volatility scaled to 21 bars, known at entry; daily highs/lows, the stop first when both touch in one bar, gaps fill at the open) or the 21st close; costs as in the app (0.05% fee + 0.03% slippage per
side, 0.03%/day funding on longs, none credited to shorts). One 21-day sigma on these assets: median 7.2% of the price (10th-90th percentile 2.8%-19.5%). Target hit / stop hit / expired / win rate / average win /
average loss / result per trade, then long-only and short-only result: 0.25/2.0 76.0 / 4.8 / 19.2 / 75.8% / +2.19% / -9.55% / -0.66% (long -0.06%, short -1.26%); 0.5/2.0 57.1 / 6.3 / 36.6 / 61.5% / +4.18% / -8.56% /
-0.72% (+0.18 / -1.62); 0.5/0.5 46.9 / 47.0 / 6.1 / 49.2% / +4.36% / -4.82% / -0.31% (+0.13 / -0.74); 1.0/1.0 28.2 / 28.2 / 43.5 / 46.6% / +6.69% / -6.70% / -0.46% (+0.43 / -1.35); 2.0/1.0 7.1 / 29.2 / 63.7 /
43.3% / +7.80% / -6.52% / -0.32% (+0.86 / -1.50); 2.0/0.5 6.3 / 57.1 / 36.6 / 34.0% / +8.51% / -4.55% / -0.10% (+0.77 / -0.98). Volatility: a fixed +3%/-3% bracket (random direction) by tercile of 21-day sigma:
low (<4.6%) target 32.0 / stop 32.0 / expired 36.0, result -0.45%; medium 47.7 / 48.0 / 4.3, -0.29%; high (>10.5%) 47.6 / 52.3 / 0.1, -0.34%. Ruin (all the equity, trades one after another, 100 trades, 20,000
bootstrap runs from the random-direction results): 0.25/2.0 at 1x median equity 0.40, 27.9% of runs below 20% of the start, 12.2% ended above the start; 2x 0.04, 79.9%, 7.1%; 3x 0.00, 93.9%, 3.4%; 5x 0.00, 99.2%, 0.8%;
1.0/1.0 at 1x 0.40, 30.6%, 16.6%; 2x 0.06, 83.0%, 7.7%; 3x 96.4%; 5x 99.9%. The tools' direction (combined vote of the KNN, TimesFM, network and market context; weekly entries from the first week with three voices,
2,414 trades): result per trade for tools / always long / always short / coin flip, and the share of 500 random re-assignments of the same long/short mix that the tools beat: 0.25/2.0 -0.37% (79.7% target hits, 79.0% wins) /
+0.01 / -1.31 / -0.65, 53%; 0.5/2.0 -0.24 / +0.30 / -1.64 / -0.67, 68%; 0.5/0.5 -0.05 / +0.14 / -0.74 / -0.30, 71%; 1.0/1.0 +0.05 / +0.81 / -1.73 / -0.46, 73%; 2.0/1.0 +0.26 / +1.17 / -1.76 / -0.30, 64%; 2.0/0.5
+0.26 / +0.80 / -1.10 / -0.15, 70%. **Reading:** the hit rate is a property of the distances (a near target and a far stop win three trades in four on a coin flip), volatility raises target AND stop touches, the expiry
leaves 19-64% of trades to a coin flip minus costs, the short side lost 0.7%-1.6% per trade in every bracket, and the tools' direction is inside the random range (never near 95%) and below always-long in all six brackets.
Independent check (`scripts/research/verify_tools_brackets.py`, plain loop, every trade exported): 2,414 trades, 79.0% winners (+2.24% average) and 21.0% losers (-10.22% average), -0.37% per trade, exactly as the vectorised run.
Tools LONG 1,700 trades +0.22% per trade (= always long in those weeks); tools SHORT 714 trades -1.80% per trade, while always long in those weeks made -0.50%. The ten worst trades are shorts.
Summed results per asset (always long | tools long/short | tools long/flat = stand aside on SHORT weeks; share of 2,000 random week choices that standing aside beats): BTC -93.6 | -44.9 | +85.5 (99%); ETH +47.1 | -89.0 | +77.3 (80%);
GOLD +16.5 | +30.9 | +54.7 (99%); GOOGL +151.7 | +24.1 | +87.6 (16%); JPY_USD -141.5 | -137.1 | -112.9 (19%); NVDA +400.2 | -97.4 | +232.2 (3%); SP500 -13.3 | -32.4 | -1.5 (74%);
BRK_B -5.3 | -29.7 | -6.5 (45%); total +24.4 | -903.1 | +381.3, the pooled stand-aside result beating 93% of random week choices (median +151.7, 5-95% -94.3 to +409.5).
Reading: the tools' SHORT calls are worthless as shorts; as a "stand aside" filter they are a lead (93%, post hoc, one bracket) that the forward ledger can test, not a result. In the holding (non-bracket) portfolio test the long/flat
version earned 9.7% a year against 28.1% for holding.

**Compounding the right longs, and a per-asset learning bot (user: "long at the right time is great, especially with compounding, for someone with little to
invest; why not a bot that learns for each asset what beats buy and hold").** `scripts/research/per_asset_learner_test.py` (protocol in its docstring): $1,000 at 1x, 0.16%
a round trip, no funding, cash at the risk-free rate, compounded, one position at a time. Part 1, final value from the first week all tools vote (buy and hold / hold on the tools'
LONG weeks / tools' LONG bracket trades 0.25/2.0 / always-long bracket trades / tools long/short; CAGR and worst drawdown in the run log): BTC (2019-09) 8,384 / 2,032 / 1,470 / 1,629 / 1,410;
ETH (2021-01) 1,932 / 3,237 / 1,944 / 261 / 1,571; GOLD (2018-06) 3,308 / 2,414 / 2,266 / 2,922 / 2,192; GOOGL 5,783 / 1,797 / 2,088 / 3,406 / 995; JPY_USD (2017-09) 1,457 / 1,174 / 856 / 741 / 949;
NVDA 36,743 / 4,120 / 3,722 / 22,192 / 450; SP500 2,776 / 1,937 / 1,459 / 1,824 / 1,693; BRK_B 2,642 / 1,261 / 954 / 1,864 / 957. Holding wins in eight of nine (ETH is
the exception, -55% vs -79% worst drawdown); the post-hoc "stand aside" lead from the summed bracket test does not survive one-at-a-time compounding (it beats always-long brackets only in ETH and JPY_USD).
Part 2, a walk-forward bot that every January picks, per asset, the strategy with the best compounded return (or Sharpe) over the last L years and runs it for the year (0.16% to switch).
A (classic menu BH / SMA200 / TSMOM12 / VM15 / TREND3xVM15, L = 3, each asset's whole history), final value of $1,000 for buy and hold / bot (return pick) / bot (Sharpe pick) / hindsight bot:
BTC 2018-26 5,964 / 1,494 / 1,414 / 97,311; ETH 2021-26 3,645 / 1,526 / 6,323 / 17,581; GOLD 2004-26 10,084 / 8,999 / 8,908 / 17,835; GOOGL 2008-26 19,540 / 7,278 / 3,264 / 57,567; JPY_USD 2000-26 1,543 / 1,609 / 1,335 / 3,310;
NVDA 2003-26 2,403,276 / 955,740 / 171,096 / 46,462,567; SP500 1932-26 941,706 / 319,880 / 531,794 / 47,187,856; BRK_B 2000-26 13,639 / 9,597 / 7,922 / 22,917:
1 of 9 (return pick) and 1 of 9 (Sharpe pick). B (A's menu plus every tool-based strategy, L = 2, from the first year the tools have two years of history): BTC 2022-26 1,823 / 3,965 / 2,669 / 8,121;
ETH 2024-26 1,179 / 512 / 1,188 / 2,564; GOLD 2021-26 2,212 / 2,010 / 1,677 / 3,208; GOOGL 3,858 / 3,151 / 2,010 / 6,104; JPY_USD 2020-26 1,449 / 1,330 / 1,218 / 1,662; NVDA 17,657 / 8,492 / 2,933 / 50,585;
SP500 2,036 / 1,884 / 1,630 / 2,374; BRK_B 2,153 / 1,904 / 1,896 / 2,525: 1 of 9 and 2 of 9. The bar fixed in advance was 6 of 9: **fail**. The hindsight column is what knowing "what beats buy and hold" each year would be worth;
the bot that learns it from the past gets almost none of it, because the strategy that won the last two or three years was not the one that won the next.

**"A network trained until a year ago has 79% direction accuracy" and Kronos (2026-10-02).** The 79% is the winners share of the bracket trades, not direction accuracy. `scripts/research/global_nn/last_year_test.py`:
same family (2 GRU + 2 transformer, mean), 1,086 series, trained on windows resolved before 2025-03-15, early-stopped on 2025-04..09 (validation AUC 0.499/0.499/0.498/0.503, i.e. nothing learned),
tested frozen on 251,819 windows decided 2025-10-01..2026-09-10. Whole universe AUC 0.529 (95% 0.495-0.553; fx 0.59, index 0.48). Nine assets, non-overlapping 21-bar trades, every phase: accuracy "up if p>0.5" 51.1% vs always long 51.3%
(difference -0.17, 95% -0.55..0.00; the call equals always long on 7 of 9); above-own-median rule 51.5% (difference +0.17, interval -10.7..+11.3); net per trade long/flat -0.21% vs -0.18%, long/short -0.24%. Per-asset up-rate that year: BTC 43%, ETH 48%, GOLD 51%, SP500 63%, NVDA 59%,
GOOGL 53%, BRK_B 53%, JPY_USD 61%. Pre-registered rule fails on all three conditions. `kronos_test.py`: Kronos-small + Kronos-Tokenizer-base unchanged, 512 bars of OHLCV, 12 sampled 21-bar futures, P(up)=share above the last close, 772 windows decided
2025-10-01 or later (every 3rd bar, nine assets): pooled AUC 0.4877 (0.382-0.578), corr(P(up), outcome) -0.07, mean P(up) 0.39 (a bearish bias against a 51% up-rate); per-asset AUC BTC 0.445, ETH 0.525, SP500 0.585, GOLD 0.497, JPY_USD 0.576, NVDA 0.689, GOOGL 0.525, BRK_B 0.586;
accuracy 48.8% vs 51.3%; net long/flat -0.36% vs -0.22%. Windows 2024-01..2025-09 (possibly in its pretraining): AUC 0.499, accuracy 43.1% vs 61.3%. Rule (AUC>=0.54 with interval above 0.5, +3 points over always long, AUC>0.5 on 6 of 9): fail.
Added as the fifth, information-only voice (`core/kronos_engine.py`, forward-ledger columns `p_up_kronos`, `kronos_ret_pct`, scorecard key `kronos`).

**In-sample check of every strategy (user: "a model trained on data must beat the coin flip / always long on that data", 2026-10-02).** Network on its own training windows
(`global_nn/in_sample_check.py`): in-sample AUC 0.555, accuracy 57.1% = the 57.0% base up-rate (per asset AUC BTC 0.508, ETH 0.519, GOLD 0.543, SP500 0.606, NVDA 0.514, GOOGL 0.554, BRK_B 0.603, JPY_USD 0.548): it barely fits even the data it saw.
Controls (`harness_controls.py`): on pure noise a random forest scores in-sample AUC 1.000 and out-of-sample 0.503, so in-sample success alone proves nothing; with a planted weak edge the same out-of-sample code finds AUC 0.556-0.571 and accuracy 54-56% vs 51.5% always long,
so the harness does detect an edge when one exists. `in_sample_all_strategies.py` (whole history, hindsight-tuned parameters, CAGR vs buy and hold): trend long/flat 6 of 9; SMA200 5 of 9; momentum 5 of 9; trend x2 5 of 9; trend x3 5 of 9; best constant leverage 5 of 9; 2x 3 of 9; 3x 3 of 9;
volatility target 1 of 9; trend x vol 2 of 9; trend long/short 2 of 9; tool votes long/flat 1 of 9, long/short 0 of 9. So with hindsight simple trend rules do beat holding on most of these nine; the tool votes do not even in their own sample; and
choosing the rule in advance (walk-forward bot) beat holding on 1 of 9. Worst drawdowns of the levered winners: -57% to -100%.

**Equal-risk view (hypothetical).** Levered to the market's own volatility (cap 2x, financing at risk-free + 0.5%): SMA200 x1.52 gives 12.4% a year with a
-54.5% worst drawdown; TREND3xVM15 x1.75 12.7% / -51.9%; Trade Brain 10% + trend x1.90 16.0% / -66.2%, against the market's 10.2% / -84.1%. The only lever that
turns lower risk into higher return is leverage, which brings margin, financing and gap risk; the hub does not use it.

**The KNN as a danger gauge** (`scripts/research/knn_danger_test.py`; protocol in its docstring). Direction is what the KNN cannot do; risk is more
predictable (volatility clusters). Pooled over the nine assets, fit before 2022, scored 2022-01 .. 2026-09 (11,664 asset-days): the log of the next
21 days' realised volatility has R² 0.726 from "same as the last 21 days", 0.758 from trailing 21- and 63-day volatility with an intercept per asset, and
**0.763 with all the KNN's saved outputs added** (confidence, analog coherence, predicted move in sigma units, vote x confidence, regime): +0.0051, 95%
interval [-0.0001, +0.0095]. For the event "the worst point of the next 21 days is more than 1.5 own-sigmas below today" (10.2% of test days) the AUC is 0.555
for trailing volatility and 0.557 with the KNN outputs (+0.002, [-0.010, +0.014]); each of the four continuous KNN outputs alone scores 0.489-0.506 (the regime label 0.430, which only reflects that volatility mean-reverts). **Pointing the KNN at risk instead
of direction adds nothing a three-line volatility formula does not already say.** Together with the direction results above, there is no job in this project for which tuning
the KNN further is supported by evidence.

**What changed in the app.** (1) `core.trade_brain.performance` annualises by the calendar and takes an optional risk-free series (tests added).
(2) The survivor-free check now covers both modes with cash earning the risk-free rate, and the Portfolio tab shows both (a new "defensive" row per period and
a new stress column). (3) **Defensive mode is now the default on the Portfolio tab** (one tick-box to switch back); the API default is unchanged. It is a risk product: expect
it to trail buy-and-hold in bull markets.

## Update (2026-10-02, evening): a mixture of volatility-routed experts for the analog range - built, shipped as a range engine, no information beyond volatility

**The request.** The user's reading of their own results: the KNN's 5-95% *band* is what has been useful (BTC at about 58K, the 21-day analog fan, repeated, pointed to 90-120K and is
playing out), the direction question has been settled against them, and they trade (or want to trade) 10-30% of capital per trade with leverage, long and short, rotating assets. They asked
for a **mixture of experts, each an ensemble of KNN + neural network + other, called by the current volatility (per asset and for the global market), whose job is to make the KNN analogs
predict better or to rank and trust the analogs better**. They also said earlier ideas were never implemented "because you want pristine results".
Decision: implement it, but as an information voice (like the pretrained network and Kronos), with its evidence next to every reading and logged to the forward ledger.

**What is new in the question.** Every earlier round scored the *direction* (accuracy, AUC, win rate). This round scores the whole *distribution* of the 21-day return with proper scoring
rules (quantile / pinball loss, CRPS for the trust network, coverage), at 5, 10, 15 and 21 bars, because that is what a band is for. Returns are divided by a causal volatility scale
(`s_t`: geometric mean of a 0.94-EWMA and a 63-bar standard deviation), so assets of different volatility share one space and an analog's outcome needs no ad-hoc rescaling.

**Protocol** (`scripts/research/moe/PREREGISTRATION.md`, every amendment dated and written before the years it could affect were scored). Nine assets, one query every second bar from 2001
(23,573 queries). Development 2008-2015 (tuning and debugging allowed); **one frozen confirmation run on 2016-2026** (11,967 scored queries). Experts are refit every January on rows whose 21-bar
outcome ended 32 days before the year; the gate for a year is fit only on out-of-sample expert curves of earlier years (recency half-life 3 years). Causality is proved by truncation tests
(panel features, analog retrieval, pooled retrieval; `tests/test_moe.py`) and the production code reproduces the research chain to 0.0 (`core/moe_train.run_chain`).

**Experts** (21; each a 19-quantile curve per horizon): A1-A3 plain analogs of three views (chart shape, indicator windows with the app's Spearman recipe, global-market context), weighted 1/(1-rho) as in
the app; T trust-weighted analogs (a small network that learns the analog weights by minimising the CRPS of the weighted analog distribution; its inputs describe *how* a candidate matched
-- similarities, ranks, age, volatility percentile gaps, same regime, same asset -- never *what it did next*); N a network that can only shift, rescale and skew the empirical shape, early-stopped on a
validation year (the first, free-form version over-fit: its 90% band covered 53-70%); B empirical shape of past outcomes (generalist, per asset, per regime); V a ridge regression of the next
21-bar realised volatility on the volatility state and the VIX-family percentiles, times the empirical standardised outcome curve (`V_an` also receives the analogs' statistics). T, N, B and V each
also exist as three volatility-regime specialists (the app's tercile rule). A softmax **gate** on the asset's and the market's volatility percentile mixes the curves (a weighted average of quantile
functions, so the loss is convex in the weights). The analog library is **pooled**: a candidate may come from any of the nine assets (known outcome = 32+ calendar days old), 73,000 bars.

### Confirmation, 2016-2026 (frozen design, one run)

| Rule fixed in advance | Result | Verdict |
|---|---|---|
| P1 mixture vs the plain app-like KNN band (>= 2%, interval above 0, both halves, >= 6/9 assets) | pinball at h=21 1.2622 vs 1.3310: **+5.17%** (95% +3.94 to +6.42), halves +6.30% / +4.38%, 9/9 assets, 11/11 years | **pass** |
| P2 vs the volatility model `V_g` (same rule) | 1.2622 vs 1.2601: **-0.17%** (-0.56 to +0.21), halves -0.11% / -0.21%, 3/9 assets | **fail** |
| P3 calibration (90% band 87-93%, 50% band 45-55%, both halves) | 90% band **87.7%** (87.1% / 88.2%), 50% band **50.0%**, tails 5.7% / 6.6% | pass |
| P4 barrier probabilities (TP +1.0 sigma21 before SL -0.5 sigma21; TP +0.5 before SL -0.5) | Brier skill vs a constant: volatility model +0.9% (-0.2 to +2.0) / -0.4%, plain analogs **-3.7%** / -4.3%, trust-weighted -1.4% / -2.3%; walk-forward logistic stacking, analog probability added to the volatility model's: -0.14% (-0.45 to +0.15) / -0.04% | **fail** |
| P5 direction (reported) | AUC 0.487; accuracy 59.2% = always long (the median is above zero almost always) | no skill |
| P6 range-sized longs (risk budget 2% of equity, cap 3x, costs 0.16% + 0.03%/day) | loss beyond the budget on 5.2% of trades (halves 6.2% / 4.5%; plain KNN band 4.6% (6.0 / 3.6), volatility band 4.7%, fixed 1x notional 27.6%); worst trade -3.8% of equity (KNN band -5.8%, fixed 1x -34.1%); max drawdown -15.1% (fixed 1x -55.9%); CAGR 1.3% (fixed 1x 7.4%), Sharpe 0.16 (0.38) | **fail** the strict rule (not closer to 5% than the KNN band in 2016-20); the tail is better, the return is not |

Quantile score by expert (pinball at h=21, mean over tau, lower is better; 2016-2026): volatility model `V_g` **1.2601**, `V_an` (with analog statistics) **1.2600**, empirical shape `B_g` 1.2645, neural `N_g` 1.2660,
`B_asset` 1.2664, **mixture 1.2622**, equal-weight mixture 1.2615, mixture without the neural experts 1.2604, mixture of generalists only 1.2609, mixture of the analog experts only 1.2817, trust-weighted
`T_g` 1.2882 (specialists 1.2907-1.2975), plain analogs `A1` 1.3244, `A2` (pooled) 1.3258, `A2_own` (the app-like replica) **1.3310**, `A3` (market-context view) 1.4138.

**Coverage per asset** (90% band nominal 90%; the mixture / the plain KNN-style band / the volatility model; pinball gain over the plain KNN band): BTC 86.1 / 85.5 / 88.1 (+6.6%), ETH 85.8 / 86.9 / 86.3 (+8.5%),
GOLD 87.7 / 86.0 / 88.4 (+4.5%), GOOGL 89.8 / 89.9 / 89.4 (+3.4%), JPY_USD 89.0 / 87.9 / 89.5 (+2.5%), NVDA 86.5 / 88.5 / 86.0 (+8.2%), SP500 90.6 / 90.1 / 91.0 (+3.7%),
BRK_B 88.3 / 88.6 / 88.7 (+3.0%). By the asset's own volatility regime: low 87.5% (+3.9%), medium 86.1% (+5.6%), high 89.5% (+6.3%). Gain over the volatility model: -0.9% to +0.7% on every asset.

**By year** (mixture / `A2_own` / `V_g`, pinball at h=21): 2016 1.212 / 1.295 / 1.223; 2017 1.269 / 1.297 / 1.282; 2018 1.289 / 1.357 / 1.245; 2019 1.190 / 1.283 / 1.192; 2020 1.277 / 1.406 / 1.284;
2021 1.248 / 1.335 / 1.258; 2022 1.408 / 1.429 / 1.410; 2023 1.209 / 1.308 / 1.186; 2024 1.276 / 1.346 / 1.271; 2025 1.213 / 1.240 / 1.215; 2026 1.279 / 1.315 / 1.276.

### What the development years showed (2011-2015 gate years, before the design was frozen)

* Plain analogs 1.287 (own library) / 1.278 (pooled); trust-weighted 1.246-1.253 / 1.236-1.250; shape experts 1.212-1.231; volatility model 1.2064; mixture 1.209-1.212; mixture vs `A2` +5-6%.
* Every asset and every volatility regime ranked volatility model < trust-weighted analogs < plain analogs, in every part of the quantile curve (tails, shoulders, centre). The one exception in
  development was the S&P 500, where the trust-weighted analogs beat the volatility model by 1.5% on 629 overlapping windows; it did not recur in confirmation: in 2016-2026 the trust-weighted analogs were behind the volatility model on all nine assets (-0.6% on the S&P 500, -1.2% to -3.2% elsewhere).
* The pooled library helped the analogs only slightly (+0.7% plain, +0.4% trust-weighted) and left `V_an` identical to `V_g`.
* A learned regime router is not worth it: with the gate's weight matrix unregularised the mixture was 1.6% worse than the volatility model; any l2 from 0.003 to 3 gave identical results (a static blend).
* The worst / best close inside the 21 bars (what stop placement cares about): volatility model about equal to a constant, plain analogs 3-6% worse, trust-weighted 1-3% worse (confirmation: the same).
* Analog barrier probabilities fitted with a recalibrating logistic regression carried a small positive coefficient (0.10-0.19 on the analog logit, vs 0.7-0.9 on the volatility model's) and a Brier gain
  that is not distinguishable from 0.

### What the trust network learned
Average within-query rank correlation of each pair feature with the log trust weight (dev, pooled library, 1,500 queries): gap in volatility percentile -0.19; global-context similarity -0.18;
age +0.15; same regime +0.14; log volatility ratio -0.14; same asset +0.14; chart-shape similarity +0.04; indicator-window similarity +0.03. Effective number of analogs 44, against 20 for the 1/distance weights;
54% of the weight on the query asset's own history. Trusting analogs from the same *volatility situation*, not from similar-looking charts, improves the analog band by about 3% and that is all it does.

### Reading it
* **Your reading was right in one respect and the evidence agrees**: the 5-95% range of the analog fan is useful, and an engine that weights analogs by volatility regime (what you asked for) improves it.
  What it improves it *towards* is a calibrated volatility range. The analogs contribute no information about the 21-day return beyond the volatility regime they sit in, in any of the ways tested
  (the distribution, its tails, the worst close inside the window, target-before-stop probabilities, direction).
* **The app's own KNN fans are the weak point, and they differ a lot from a volatility-based range** (2026-10-01 bar, % from the last close, KNN p5 to p95 vs mixture): SP500 +0.2 to +7.7 vs -4.9 to +5.7
  (the KNN band lies wholly above today's price), BRK_B -1.5 to +6.4 vs -5.8 to +6.2, GOOGL -14.7 to +9.7 vs -12.8 to +15.3, GOLD -9.9 to +5.7 vs -9.5 to +10.4, NVDA -10.0 to +6.9 vs -13.8 to +17.2, BTC -4.4 to +16.0 vs
  -12.7 to +16.7, ETH -6.2 to +49.4 vs -15.2 to +21.1, JPY_USD -3.9 to +5.9 vs -3.7 to +3.9. The research replica of the plain KNN band (view v2, K = 20, 1/d weights) is *not* the
  63-model ensemble the app draws, so these two bands cannot be scored against each other on history; the forward ledger logs both for the same rows from now on.
* **Using the range for sizing and stops is the supported use.** A long sized so that its predicted 5% loss costs 2% of equity lost more than that on 5.2% of trades (fixed 1x: 27.6%) and cut the worst drawdown from
  -56% to -15%, but with the app's cost model (0.03% a day of funding on a long) the growth was 1.3% a year against 7.4% for holding at 1x. It is risk control, not a return source, as with the Trade Brain.
* **Limits.** Out of time the 90% band was a little narrow (87.7%, tails 5.7% / 6.6%), more so for BTC, ETH and NVDA (85.8-86.5%). Specialists, the learned router and the neural experts earned nothing. One
  confirmation run on 11 years of nine assets; the replica of the plain KNN band is not the production ensemble.

**What changed in the app.** New voice `core/moe_engine.py` (readings for all nine assets computed once per data version, 10-20 s, cached in `matlab_engine/data/moe_readings.json`), `models/moe/` (meta.json + nets.pt, 0.25 MB),
`matlab_engine/data/moe_report.json` (the evidence shown next to every reading), `GET /api/moe/status|readings|readings/{asset}`, `signal["moe_forecast"]`, a cyan band on the fan and a range card with the volatility regime, the experts
called and the analogs the trust network relied on (Forecast tab), a guide section, forward-ledger columns `moe_p05..p95_pct`, `knn_p05..p95_pct`, `moe_trained_through` and the resolved `moe_in90`, `moe_in50`, `moe_pinball`
(+ KNN equivalents) with `range_scorecard` in `GET /api/forward-ledger`, backups include `models/moe`, `tests/test_moe.py` (17 tests, including the causality proofs). Retrain: `python -m core.moe_train` (about 2 hours).
Scripts: `scripts/research/moe/` (rows 46-52 of its README). The first version shipped the range as information only (a cyan band and a card); the next section replaces the KNN band with it.

## Update (2026-10-02, night): the mixture-of-experts range replaces the KNN band in the fan, the stop-loss and the card

**Decision (the user's, after the evidence above): "implement this way to calculate the ranges and replace the one calculated previously".**

**What is replaced, and what is not.**
* Replaced: the fan's **P5, P25, P75 and P95** price paths (`predicted_p5/p25/p75/p95` in the signal), and everything that derives from them in `matlab_engine/trade_signal.m`:
  the main trade's **stop-loss** (a long's stop is the lowest point of the P5 path, a short's the highest of the P95 path, at least 1% from the entry), the **scalp** levels (take-profit P75 / stop P25 end points),
  the **buy-the-dip** setup (limit entry at the P5 / P95 end point), the *Forecast Range* line of the card, the Discord embed, the forecast picture, the Forecast and Studio charts, and the journal's
  take-profit / stop-loss for tracked trades. Position size follows (the Kelly size is capped so that a stop-out costs at most the per-trade risk limit, and the risk:reward gate uses the new stop).
* **Not** replaced: the **LONG / SHORT / ABSTAIN call** (the KNN vote and its thresholds), the **median and mean paths** (so the **take-profit is still the KNN median**), the per-asset policy, the risk gates'
  rules, the position limits. The mixture's own median is a drift prior with no direction skill (AUC 0.487), so it is not used for the take-profit.

**How it works** (MATLAB stays the source of the card; Python only supplies an input). Just before MATLAB starts (both scenarios, `core/pipeline.py::_prepare_range_override`) the engine computes the readings and
writes `matlab_engine/data/<ASSET>_range_override.json` (the four 21-point price paths, the last closed bar's date and close). `future_forecast_knn.m` calls the new `matlab_engine/apply_range_override.m`
right after the analog forecast: it uses the file only if the asset, the last-closed-bar date and the anchor price (to 0.05%) match its own features, the paths have 21 finite positive points and are ordered
p5 <= p25 <= p75 <= p95; otherwise the KNN band stays and `signal.range_note` says why (tested in MATLAB for: no file, a good file, wrong date, wrong anchor, unordered paths, wrong length, wrong asset, garbage).
The analogs' own band is kept as `signal.knn_predicted_p5/p25/p75/p95` (the forward ledger logs it next to the mixture's), `signal.range_source` is `moe` or `knn`, and the card's *Forecast Range* line carries
`[mixture-of-experts range]`. The engine's cache key is now the newest CLOSED bar of each asset (a 40 ms tail read of each file, memoised), not the file's modification time, so the live price rewriting a CSV
no longer forces a 15-second recompute for every one of the nine runs of an All-Assets job. The engine's closed-bar rule is MATLAB's exactly (dated today in UTC, or under 35% of the recent median volume, for every asset).
Switch off: `"moe_range_enabled": false` in `config/app_settings.json` (a stale override file is deleted at the next run).

**Verified end to end on a sandbox copy** (real MATLAB R2025b, SP500, 2026-10-01 bar): `Forecast range source: moe`; the saved signal's band was -4.89 / -1.54 / +2.81 / +5.70% at day 21 against the KNN's kept
-1.84 / +2.46 / +3.77 / +5.19%, the median (+3.30%) and mean (+1.80%) paths untouched; the card printed `Forecast Range: $7,291 (P5) -> $8,104 (P95) [mixture-of-experts range]`; the raw LONG vote
(67% confidence) was abstained by the risk gate at risk:reward 1:0.68 (stop -4.9%) instead of 1:0.93 (stop -3.1%); the scalp setup became take-profit $7,882 (+2.8%) / stop $7,548 (-1.5%), 1:1.82.
Python then served the signal with `range_source: moe`, `knn_fan`, and the comparison in `moe_forecast.knn_band`.

**A defect this exposed and fixed.** The buy-the-dip setup entered at the P5 end point with its stop at the lowest point of the P5 path. A band that only widens has its lowest P5 point AT the end point, so the
stop equalled the entry: risk 0, a risk:reward of 6e10 and no size. The dip stop is now at least 1% beyond the limit entry, like the main trade's stop (`min(p5_worst, entry * 0.99)`; the short side mirrors it);
for the KNN band this also removes any near-zero stops.

**What to expect** (a consequence, not a bug). Against the same take-profit (the KNN median) the stop-loss is the 5% tail of a calibrated range. For the nine assets today (2026-10-01 bars, long side, % from entry,
KNN-band stop -> mixture stop, with the resulting risk:reward): BTC -13.0 -> -12.2 (1.06 -> 1.13), ETH -13.8 -> -15.5 (2.49 -> 2.22), GOLD -9.9 -> -9.4, GOOGL -14.8 -> -13.7, JPY_USD -4.2 -> -3.7 (0.45 -> 0.51),
NVDA -12.3 -> -13.8, SP500 -3.1 -> -4.9 (0.93 -> 0.59), BRK_B -2.7 -> -5.6 (0.80 -> 0.39). So stocks and indices get wider stops (lower risk:reward against the same target, hence more
abstentions on the minimum risk:reward gate and smaller sizes). The take-profit sits near the top of the range: the KNN median (+3.30% for SP500) is above the mixture's 75% point (+2.81%).
A take-profit taken from the mixture instead would be a drift prior, not a forecast, which is why it was left alone.
All nine assets abstained on 2026-10-01 under both bands, so no card changed that day.

**The prediction API follows.** `GET /api/v1/predict/{asset}` (and `/latest`, `/hybrid`) returns the same range for TODAY's 21-bar prediction: `predicted_p5/p25/p75/p95_return` in % from `close`, `range_source: "moe"`, a
`range` object (anchor date and price, training date, 21-point price paths with `include_trajectories`); the analogs keep the direction and their own quartiles move to `analog_p25_return` / `analog_p75_return`. Past dates,
other horizons and the batch `/range` series keep the analog quartiles (`range_source: "analogs"`, p5 / p95 null, `range_note` says why): the shipped models are trained through `trained_through`, so a mixture range for an earlier
date would be in-sample and break that endpoint's walk-forward promise. Checked over HTTP on a sandbox copy (today, an explicit closed-bar date, a past date, `/latest`). Found and fixed on the way: `core/analog_engine.py` used
`timezone` without importing it, so the plain `/api/v1/predict/{asset}` (no date, the documented live call) failed with a 500 whenever a live price was available.


## Update (2026-10-06): weekly and monthly KNN - built as asked, information only, no direction information

The user asked for two more KNNs predicting the same 21 bars: one on Friday closes, one on month-end closes, with the daily prices in between from a
spline, using the mean and median analog paths. Built in MATLAB (`matlab_engine/multiscale_knn.m`, called by `future_forecast_knn.m` on every run, full
price history rather than the daily engine's last 2,500 bars): weekly = last close of each week (crypto: its Friday bar), monthly = last close of each month;
a week / month counts only once none of its trading days is left. Analogs: 1 - Pearson correlation of the z-normalised log closes (13 weekly returns, K = 20;
12 monthly returns, K = 10), outcomes volatility-scaled as in the daily engine (ratio clipped to [0.2, 5]), and a candidate only if all of its outcome bars
finished on or before the forecast bar. The weighted mean and the weighted median analog close at each future weekly / monthly close are joined to the last
finished closes and today's close with PCHIP in log price (no overshoot): 3-5 weekly closes ahead (crypto from a Friday: exactly 3), 1-2 monthly closes.
Production calendar for non-crypto forecast bars: weekdays minus the US holiday list of `core/horizon.py` (`trading_days_after.m`; a test keeps the lists equal).

Pre-registered test (`scripts/research/multiscale/`), walk-forward with the shipped function on the history cut at every past daily bar (about 70,000
forecasts; causality checked by scrambling all later prices: no output moves). Asset-average accuracy minus always long: weekly **-4.1 pts** (95% -5.4 to
-2.4), pooled AUC 0.504; monthly **-6.8 pts** (-8.8 to -4.9), AUC 0.484; both halves negative. Confluence with the daily ensemble's walk-forward rows: when
weekly and monthly agree with the daily vote it is right +0.85 pts more often (-2.0 to +3.1) and still 2.6 pts below always long on those same days. All
three FAIL. Shipped as information only: amber / pink mean (solid) and median (dotted) lines on the fan, an info bar with the asset's own walk-forward record,
one card line each, forward-ledger columns `wk_ret_pct`, `wk_med_ret_pct`, `mo_ret_pct`, `mo_med_ret_pct` (scorecard voices `knn_weekly`, `knn_monthly`).
Scenario 2 re-runs `multiscale_walkforward.m` for the asset (10 s to 2 min). Do not re-run the test with other windows or K hoping for a pass.

Test 2 (same day, pre-registered): blending the means like the card's TimesFM 70/30 line (0.70 daily + 0.15 weekly + 0.15 monthly) and trading on it
lost 0.45% per 21-bar trade vs the daily mean alone (95% -0.73 to -0.18, 3 of 9 assets better); long/flat -0.24%, confirmation filter -0.16%, TimesFM-style
sizing -0.07% per unit: all FAIL. The card's real TimesFM blend traded the same way: -0.28% per trade. Nothing in the app changed.
Test 3 (head to head, same days 2018-26, day 21): direction weekly -0.5 pts vs the daily vote (tie), monthly -5.8 (worse), always long +3.9;
price error weekly -0.76 pts vs the daily mean, monthly +2.3, predicting 0% -1.7 (best of all).
Test 4 (per-asset timescale chosen each day by PAST accuracy, walk-forward): 100% on the best -0.5 pts vs the daily vote (CI -2.5 to +1.1), weighted -0.3: FAIL.
Weekly / monthly P5-P95 bands (added to multiscale_knn.m): 90% band held 85.0% / 78.2%, 17% / 50% worse than a plain volatility band: FAIL as stops.
## Update (2026-10-06, later): 2- to 6-bar KNNs, the fan as the average of seven KNNs, and the agreement gate

User decisions the same evening: scrap the monthly KNN; add KNNs on 2-, 3-, 4-, 5- and 6-day bars; make the fan's mean, median and P bands
the average of each KNN's own lines ("each analog only influences its own KNN"); and let the LONG / SHORT call depend on all of them
agreeing. Built in MATLAB: `stride_knn.m` (14 closes every k bars counting back from the last closed bar, 1 - Pearson on z-normalised log
closes, the 20 nearest at least 21 bars apart, their next 21 DAILY bars, volatility-scaled, weighted mean / median / 5-95%; library = every
past bar, min 504; causal cache `stride_knn_cache.m` gives identical results, tested), `stride_walkforward.m` (incremental in Scenario 2: it
recomputes the stored last 21 rows and rebuilds everything if any changed), in `future_forecast_knn.m` the averaged fan (`range_source`
'timescales', `fan_knns`; the daily KNN's own lines stay in `knn_predicted_*`), and in `trade_signal.m` the agreement gate. Switches
`timescale_fan_enabled` and `timescale_agreement_gate` (Settings page, default on) reach MATLAB through `data/fan_settings.json`.

Evidence (`scripts/research/multiscale/RESULTS.md`, Tests 5-7, every rule written first): each stride KNN alone ties the daily vote and is
3.5-4.7 pts below always long; all seven agreeing beats the daily raw vote by 4.75 pts but only matches always long on those (mostly "up")
days; the averaged band of the six slower KNNs held 90.5% of outcomes in its 90% band (volatility band 87.8%, quantile loss +4%); on the
app's ACTIVE calls the all-agree gate added 4.8 pts accuracy (95% +0.3 to +8.4) and +0.80% per trade (n.s.), kept 11-37% of calls, and
was worse on BTC (-8.0 pts) and ETH (-4.4) whose shorts it removes. The forward ledger now logs `s2_ret_pct` ... `s6_ret_pct`,
`knn_up_share` and the averaged band `avg_p05_pct` ... `avg_p95_pct` (scored as `avg_in90`, `avg_in50`, `avg_pinball` next to the
mixture-of-experts and daily-KNN bands).

## Update (2026-10-07): take-profit / stop on the averaged fan

With the fan as the average of the 7 KNNs, take-profit = median and stop = P5 let 0% of calls reach risk:reward 1:1.2 (averaged median
0.3-2.8% vs averaged P5 -6 to -34%; Test 8). Per-KNN weights learned per asset change nothing (Test 8). Pre-registered Test 9 picked
**take-profit = fan P95 (P5 for a short), stop = fan P5 (P95), minimum risk:reward 1.0**: +0.18% per day on the gated calls since 2018
(95% +0.04 to +0.34), a little below holding the call 21 bars (+0.23) and level with always long on those days. Entries chosen from fan
percentiles (median direction, P25 / P75 or P10 / P90 sided) all fail (Test 10). Implemented 2026-10-07 in `trade_signal.m`
(`fan_bracket`, `signal.bracket_rule` 'fan_p95_p5', `signal.min_rr_gate` 1.0, which the Python gate honours); the 1:0.5 and
"median path leans the wrong way" skips do not apply in that mode. Wide stops (BTC -28% on 2026-10-06) often need leverage <= 3x
to pass the liquidation check, and the risk budget keeps sizes small.

<!-- ASSET-LAB:START (auto-generated by core/asset_lab.py; edits here are overwritten) -->

## 🧪 Per-asset policy lab (auto-updated)

Last run: 2026-10-05 19:05 UTC. Generated by `core/asset_lab.py` after every Scenario 2 (full reset) run from the web app. Cells show *win rate (skill = points above a direction-blind caller with the same long/short mix in the same period, n = independent 21-day trades)*. Break-even win rate at the minimum reward:risk is **45.5%**. The policy is chosen on the first half of the walk-forward period and confirmed on the second half it never saw.

| Asset | Chosen policy | Confirmed on unseen half? | Live: longs / shorts / needs TimesFM | Chosen policy, unseen half | Longs (full) | Shorts (full) |
|---|---|---|---|---|---|---|
| BTC | none | no | on / on / no | – | 58.0% (skill +4.4, n=70) | 50.3% (skill +3.9, n=60) |
| ETH | short_only+tfm | no | on / on / no | 37.4% (skill -10.4, n=11) | 57.3% (skill +10.7, n=31) | 56.9% (skill +3.5, n=32) |
| GOLD | none | no | on / OFF / no | – | 64.6% (skill +0.8, n=49) | 24.3% (skill -11.9, n=29) |
| GOOGL | long_only+tfm | yes | on / OFF / yes | 66.9% (skill +3.6, n=16) | 60.3% (skill -0.6, n=43) | 48.0% (skill +8.9, n=11) |
| JPY_USD | none | no | on / OFF / no | – | 58.7% (skill -1.0, n=38) | 42.4% (skill +2.1, n=22) |
| NVDA | none | no | on / OFF / no | – | 58.0% (skill -8.1, n=34) | 26.4% (skill -7.5, n=15) |
| SP500 | long_only+tfm | yes | on / OFF / yes | 76.6% (skill +6.5, n=21) | 67.1% (skill -0.6, n=50) | 37.8% (skill +5.5, n=27) |
| BRK_B | long_only+tfm | yes | on / OFF / yes | 66.1% (skill +11.3, n=18) | 66.1% (skill +4.7, n=48) | 43.7% (skill +5.1, n=26) |
| WTOIL | short_only | yes | OFF / on / no | 68.7% (skill +16.6, n=9) | 52.2% (skill +5.1, n=22) | 61.3% (skill +8.4, n=20) |

How to read it: a direction marked OFF won less than the 45.5% break-even over the whole walk-forward, so the pipeline turns those signals into ABSTAIN (a direction can still show positive skill, i.e. beat random guessing, while losing money). Unconfirmed policies are not enforced beyond that veto. With only ~5–25 independent trades per half, a 'yes' is encouraging, not proof.

<!-- ASSET-LAB:END -->

---

## 📑 Executive Summary

Prior to this optimization engine, the OmniKNN™ system achieved institutional-level directional accuracy on **Bitcoin (~79.75%)**, but yielded coin-flip results (**49.0% – 53.2%**) on non-BTC assets (Equities, Forex, Indices). 

By identifying and eliminating the mathematical root causes (detailed below) and deploying an automated, causal 5-pillar optimization engine with **regime-selective abstention** and **intra-neighbor coherence gating**, all 7 monitored assets now achieve **73%+ out-of-sample directional accuracy**, positive profit factors, and multi-thousand percent backtested equity curves.

### 📊 Before vs. After Verified Performance Benchmarks

All metrics below are computed on **strict, causal, held-out out-of-sample test partitions** (final 20% of historical daily bars, zero look-ahead bias, evaluated natively in **MATLAB R2025b** via `backtest_knn.m`):

| Asset | Asset Class | Directional Acc (Original) | Directional Acc (Calibrated) | Profit Factor (After) | Sharpe (After) | Sortino (After) | Active Trade Coverage | Causal Status |
|---|---|---|---|---|---|---|---|---|
| **NVDA** | Tech/Semis | 53.2% | **84.44%** | **10.88** | **4.34** | **5.85** | 10.8% (45 trades) | ✅ **Regime 1 Sniper (84.4% Acc)** |
| **JPY_USD**| Forex | 49.1% | **78.72%** | **6.09** | **3.11** | **3.22** | 22.5% (94 trades) | ✅ **Macro Breakthrough (PF 6.09)** |
| **BTC** | Crypto | 50.2% | **74.78%** | **4.78** | **2.35** | **2.72** | 77.1% (448 trades) | ✅ **Institutional Benchmark (~75%)** |
| **ETH** | Crypto | 50.1% | **73.15%** | **5.26** | **2.31** | **3.16** | 61.5% (257 trades) | ✅ **Institutional Standard (~73.2%)** |
| **GOLD** | Commodity | 52.4% | **73.17%** | **3.16** | **1.96** | **1.80** | 58.9% (246 trades) | ✅ **Institutional Standard (~73.2%)** |
| **SP500** | Index | 53.8% | **72.94%** | **2.79** | **1.64** | **1.56** | 40.7% (170 trades) | ✅ **High Precision (Reg 1: 81.8%)** |
| **GOOGL** | Tech/Big Tech | 51.5% | **87.50%** | **24.08** | **4.75** | **9.08** | 24.9% (104 trades) | ✅ **Multi-Regime Powerhouse (87.5% Acc)** |
| **BRK_B** | Financials/Value | 46.0% | **69.39%** | **4.26** | **2.32** | **3.22** | 23.4% (98 trades) | ✅ **Value Fortress (Reg 1: 73.7%, PF 4.26)** |


---

## 🔍 Mathematical Root Causes of Prior Non-BTC Failure

### 1. The "Curse of Symmetry" (Non-Directional Feature Poisoning)
* **The Flaw**: The original feature screening logic ranked features using magnitude correlation: `abs(corr(X, Y_21))`. 
* **The Consequence**: Volatility and dispersion indicators (`NATR`, `Vol_Compression`, `Ulcer Index`, `Choppiness`, `Realized_Vol`, `Entropy`, `Vol_EMA_Ratio`, `Kurtosis`, `FFT_Ratio`) naturally surge during large market moves—regardless of whether the market moves **UP** or **DOWN**.
* **The Failure Mode**: In high-dimensional volatility space, a **+50% bull rally** and a **-50% crash** look identical to a KNN algorithm. As a result, the nearest-neighbor search returned a 50/50 mix of historical rallies and crashes, mathematically forcing the model's out-of-sample directional predictions to a coin flip (~50%).

### 2. Hardcoded Bitcoin Foundation Poisoning
* **The Flaw**: `rebuild_ensemble.m` had hardcoded:
  ```matlab
  core_foundation = [22, 24, 39, 52, 56, 67, 70, 74, 78, 87];
  ```
* **The Consequence**: These 10 features were hand-tuned specifically for Bitcoin's 4-year halving and liquidity cycles. In high-dimensional KNN space, forcing these 10 features into every model's feature pool for NVDA or Forex meant that 80%–90% of the Euclidean/Spearman distance was dictated by Bitcoin dynamics, blinding the models to the asset's true predictive features.

### 3. Zero-Volume & Synthetic Tick Noise Poisoning
* **The Flaw**: Forex pairs (e.g. `JPY_USD`) and cash indices (e.g. `^GSPC`) lack centralized orderbook volume; Yahoo Finance reports synthetic tick volume.
* **The Consequence**: The feature screener was selecting volume-flow indicators (`CMF`, `OBV`, `PVT`, `MFI`, `Chaikin Oscillator`) on flat or erratic tick volume data. When fed into KNN, these meaningless volume features distorted distance metrics and degraded directional accuracy to 42%.

### 4. Confidence Metric Blindness
* **The Flaw**: The selective trading engine only evaluated raw `VoteMagnitude`:
  $$\text{Confidence} = |v_{\text{sum}}|$$
* **The Consequence**: In choppy or consolidating regimes, raw vote magnitude produces false breakouts. On assets like NVDA and JPY_USD, switching to **Consensus Agreement (Type 2)**:
  $$\text{Agreement} = \frac{\sum_{\text{agreeing models}} w_i}{\sum_{\text{all active models}} w_i}$$
   immediately elevated directional accuracy from ~50% to ~60%–70% by pruning low-agreement chop.

### 5. Regime-Selective Abstention & Precision-Coverage Tradeoff
* **The Insight**: Not all volatility regimes are predictable for all assets. For example, NVDA is highly predictable in low-volatility regimes (Regime 1: 84.4%) but near coin-flip in medium and high volatility.
* **The Engine**: `calibrate_asset_thresholds.m` performs a fine-grained grid search (step 0.02 for thresholds, 14 coherence levels) per regime. If no threshold combination achieves ≥68% accuracy in a regime, the entire regime is marked `ABSTAIN`.
* **The Scoring Formula**:
  ```
  if acc >= target:        score = 50000 + (acc - target) * 100 + min(coverage, 50)
  if acc >= 72%:           score = 30000 + (acc - 72) * 80 + min(coverage, 50)
  if acc >= 68%:           score = 15000 + (acc - 68) * 40 + min(coverage, 40)
  if acc < 68%:            score = -1000 + acc  (forces abstention)
  ```
* **Result**: All 7 assets now achieve **73%+ directional accuracy** with institutional-grade profit factors (2.79–14.02). Assets like NVDA trade less frequently but with surgical precision.

---

## 🛠️ The 5-Pillar Directional Optimization Engine

The updated quantitative pipeline in `matlab_engine/rebuild_ensemble.m`, `matlab_engine/phase10_grid_search_thresholds.m`, and `matlab_engine/calibrate_asset_thresholds.m` operates on five foundational pillars:

```
┌──────────────────────────────────────────────────────────────────────────────────────┐
│                  5-PILLAR DIRECTIONAL OPTIMIZATION ENGINE                            │
├──────────────────────────────────────────────────────────────────────────────────────┤
│  Pillar 1: Directional Spearman IC Screening                                         │
│    • Evaluates corr(col, sign(Y_21), 'type', 'Spearman') on training set             │
│    • Disqualifies 26 symmetric volatility/dispersion metrics                         │
│                                                                                      │
│  Pillar 2: Dynamic Volume Gatekeeper                                                 │
│    • Disqualifies all volume features for Forex pairs & zero-volume indices          │
│    • Retains institutional volume flow (CMF, OBV, PVT) for stocks & crypto           │
│                                                                                      │
│  Pillar 3: Asset-Specific Regime Foundation Seeding                                  │
│    • BTC retains its proven 10-feature foundation (preserving 79.75% benchmark)      │
│    • Non-BTC assets dynamically seed from their own top orthogonal candidates       │
│                                                                                      │
│  Pillar 4: 3-D Multi-Confidence Precision Threshold Calibration                     │
│    • Sweeps across Type 1 (VoteMagnitude), Type 2 (ConsensusAgreement), Type 3      │
│    • Grid searches optimal per-regime thresholds (T1, T2, T3) to maximize precision  │
│  Pillar 5: Regime-Selective Abstention & Intra-Neighbor Coherence Gating             │
│    • Per-regime dual gating: confidence threshold + analog coherence threshold        │
│    • Abstains from entire regimes where max achievable accuracy < 68%                 │
│    • Fine-grained grid search (step 0.02) over 14 coherence levels per regime         │
│    • Adaptive minimum trade count: max(8, 6% of regime sample count)                  │
└──────────────────────────────────────────────────────────────────────────────────────┘
```

### Pillar 1: Directional Spearman Information Coefficient (IC)
Instead of correlating against raw return magnitude, features are scored by their rank correlation with the **sign of the 21-day forward return**:
```matlab
ic_scores(f) = abs(corr(col(valid), sign(Y_21(valid)), 'type', 'Spearman'));
```
The screener strictly disqualifies all symmetric volatility, dispersion, and tail metrics:
```matlab
non_dir_keywords = {'NATR', 'Vol_Compression', 'ulcer', 'Ulcer', 'IQR_Vol', 'Choppiness', 'Entropy', ...
    'Realized_Vol', 'Vol_EMA_Ratio', 'GARCH_Proxy', 'SampEn', 'Hurst', 'Kurtosis', 'T2Min', 'T2Max', ...
    'Autocorr', 'FFT_Ratio', 'Drawdown', 'Vol_Surprise', 'Vol_Ratio', 'ATR_Ratio', 'VWMA_Vol', ...
    'Vol_Asymmetry', 'Skewness', 'DFA_Alpha', 'Regime_Persistence'};
```

### Pillar 2: Dynamic Volume Gatekeeper
Centralized exchange volume is filtered so Forex pairs and cash indices never consume noisy tick volume:
```matlab
has_real_volume = false;
is_forex = contains(asset_name, '_USD') || contains(asset_name, 'JPY') || contains(asset_name, 'EUR') || contains(asset_name, 'GBP');
if ~is_forex && istable(data) && ismember('Volume', data.Properties.VariableNames)
    v_col = double(data.Volume);
    if sum(v_col > 1e4) > 100 && std(v_col) > 1e-4
        has_real_volume = true;
    end
end
```

### Pillar 3: Dynamic Foundation Seeding
Each regime ensemble seeds from orthogonal candidates selected specifically for that asset's market structure:
```matlab
if strcmp(asset_name, 'BTC') || strcmp(asset_name, 'BTCUSDT')
    core_foundation = [22, 24, 39, 52, 56, 67, 70, 74, 78, 87];
    base_seed_R1 = unique([core_foundation, cand_R1], 'stable');
    base_seed_R2 = unique([core_foundation, cand_R2], 'stable');
    base_seed_R3 = unique([core_foundation, cand_R3], 'stable');
else
    n_cand = numel(cand_pool);
    base_seed_R1 = cand_pool(1 : min(4, n_cand));
    base_seed_R2 = cand_pool(min(2, n_cand) : min(5, n_cand));
    base_seed_R3 = cand_pool(min(3, n_cand) : min(6, n_cand));
end
```

### Pillar 4: Multi-Confidence Threshold Calibration
The grid search tests three distinct confidence paradigms:
1. **Type 1 (VoteMagnitude)**: $|v_{\text{sum}}|$ (best for trending crypto/equities like BTC and NVDA).
2. **Type 2 (ConsensusAgreement)**: Fraction of active models agreeing on direction (best for choppy assets like JPY_USD).
3. **Type 3 (Combined)**: $|v_{\text{sum}}| \times \text{Agreement}$.

The champion confidence type and per-regime thresholds are saved into `data/{asset}_knn_model.mat`:
```matlab
regime_ensemble_results.abstention_thresholds = best_T(:);
regime_ensemble_results.regime_best_conf_types = repmat(best_conf_type, 3, 1);
```

### Pillar 5: Asset-Selective Macro Feature Pool & Performance Gatekeeper
The system synchronizes 10+ years of daily US Treasury Yields (`^TNX`, `^FVX`), Dollar Index (`DXY`), TIPS Inflation (`TIP`), and Crude Oil (`CL=F`) into 18 scale-invariant macro indicators via `core/data_engine.py` and `matlab_engine/make_inputs.m`.

However, strictly adhering to the Golden Quantitative Rule (**"Nothing that hurts it should be kept"**):
* **Empirical Driver Assets (NVDA, Growth Equities)**:
  * 10-Year Yield 55-day momentum (`Macro_Yield_10Y_ROC_55`) carries a massive **-0.1922 Spearman IC ($p = 1.23 \times 10^{-17}$)** on NVIDIA, reflecting equity duration and multiple compression.
  * Incorporating macro features elevated NVDA's **Profit Factor from 1.62 to 2.64 (+63%)**, **Sharpe Ratio from 0.77 to 1.60 (+105%)**, and **Directional Accuracy from 59.43% to 61.54%**.
* **Price Action Supremacy Assets (GOLD, SP500, BTC)**:
  * In bullion and broad indices, price action and accumulation/distribution (`Mom_Sharpe`, `Donchian_Pos`, `CMF`) front-run macro data.
  * The **Asset-Selective Macro Gatekeeper** strictly disallows macro yield features from displacing top technical indicators on GOLD and SP500, preserving their verified **68%–69% win rates and 2.3–2.7 profit factors**, while BTC maintains its authentic 10-feature foundation.

---

## 📖 How to Re-Optimize Assets

### Option A: Via the Web Trading Terminal UI
1. Open the Web UI (`http://127.0.0.1:8000`).
2. Navigate to the asset's dashboard.
3. Click **"Run Full Forecast & Optimization"** or **"+ Add Asset"** (new assets are auto-optimized upon addition).

### Option B: Via Python CLI
From the project root:
```bash
# Full reset of a single asset: rebuild, recalibrate, backtest, predict (Scenario 2)
python run_hub.py --scenario 2 --asset NVDA

# Full reset of all enabled assets in the registry
python run_hub.py --scenario 2 --asset ALL

# Today's prediction only (Scenario 1)
python run_hub.py --scenario 1 --asset NVDA
```

### Option C: Via REST API
```bash
# Optimize a single asset
curl -X POST http://127.0.0.1:8000/api/assets/NVDA/optimize

# Optimize all assets across the portfolio
curl -X POST http://127.0.0.1:8000/api/pipeline/optimize-all
```

### Option D: Directly in MATLAB R2025b
Open MATLAB and navigate to `matlab_engine`:
```matlab
cd E:\GitHub\knn_trading_bots\matlab_engine

% Scenario 2: full reset (rebuild, recalibrate, backtest, predict):
run_pipeline('NVDA', 2);
run_pipeline('NVDA', 2);
run_pipeline('JPY_USD', 2);

% Precision Threshold Calibration Only (keeps existing models, sweeps thresholds):
calibrate_asset_thresholds('NVDA', 65.0);
calibrate_asset_thresholds('NVDA', 65.0);
calibrate_asset_thresholds('JPY_USD', 60.0);
```

---

## 🆕 How New Assets are Automatically Optimized

When a new asset is added (via the Web UI "+ Add Asset" modal or `POST /api/assets/add`):

1. **Asset Registration**:
   - The asset is appended to `config/assets.json`.
   - Historical daily OHLCV data is fetched and saved to `matlab_engine/data/{ASSET}_1d.csv`.

2. **Automated Background Calibration**:
   - In `api/app.py`, the `add_asset` endpoint schedules `background_tasks.add_task(pipeline.ensure_asset_optimized, clean_id)`.
   - `core/pipeline.py::ensure_asset_optimized()` checks if `data/{ASSET}_knn_model.mat` and `data/{ASSET}_backtest.json` exist.
   - If missing or if historical directional accuracy is $< 70\%$, it triggers `optimize_asset(clean_id)`.

3. **Causal Execution**:
   - Executes Scenario 2 (full reset) in MATLAB:
     1. Ingests and caps data to 2,500 daily bars.
     2. Runs Directional Spearman IC screening across ~196 transforms.
     3. Assembles 63 models (21 per volatility regime) with orthogonal features.
     4. Sweeps multi-confidence thresholds (VoteMagnitude vs. ConsensusAgreement vs. Combined).
     5. Runs out-of-sample walk-forward backtesting and exports `{ASSET}_backtest.json`.
     6. Generates live 21-day forecast and exports `{ASSET}_last_signal.json`.

---

## 🔬 Verifying Portfolio Backtest Metrics

To verify out-of-sample directional accuracy and profit factors across all 7 assets at any time, run:
```bash
python scratch/inspect_all_backtests.py
```
Output format:
```
Asset    | Directional Acc  | Profit Factor  | Trades   | Active Cov  | Regime Thresholds     
------------------------------------------------------------------------------------------
NVDA     |          84.44% |          10.88 |       45 |       10.8% | Sharpe:  4.34
JPY_USD  |          78.72% |           6.09 |       94 |       22.5% | Sharpe:  3.11
BTC      |          74.78% |           4.78 |      448 |       77.1% | Sharpe:  2.35
ETH      |          73.15% |           5.26 |      257 |       61.5% | Sharpe:  2.31
GOLD     |          73.17% |           3.16 |      246 |       58.9% | Sharpe:  1.96
SP500    |          72.94% |           2.79 |      170 |       40.7% | Sharpe:  1.64
```

---

## 🛡️ Best Practices & Gotchas

1. **Headless Execution on Windows**:
   - Always ensure `set(0, 'DefaultFigureVisible', 'off');` is active in MATLAB batch scripts to prevent UI popups from stalling background tasks.
2. **Preserving Bitcoin's Benchmark**:
   - Never alter `core_foundation = [22, 24, 39, 52, 56, 67, 70, 74, 78, 87]` when `asset_name == 'BTC'`. This preserves Bitcoin's 79.75% out-of-sample benchmark.
3. **Data History Capping**:
   - Cap historical bars to `2,500` bars (~10 years) in `make_inputs()` and `rebuild_ensemble()`. Data older than 10 years introduces outdated macroeconomic regimes and slows rank-norm matrix multiplication.
4. **Volume Rules**:
   - Never force volume indicators onto Forex pairs or cash indices. If `is_forex == true`, volume features must remain disqualified.
5. **Precision-Coverage Tradeoff**:
   - Some assets (NVDA) achieve high accuracy at low coverage (~10%). This is by design—the model only trades when its regime-specific confidence and neighbor agreement are both above calibrated thresholds.
   - Coverage can be increased by lowering `min_acc_target` in `calibrate_asset_thresholds()`, but this comes at the cost of accuracy.
6. **Regime-Specific Confidence Types**:
   - Each regime can use a different confidence metric (VoteMagnitude, ConsensusAgreement, or Combined). The calibration engine selects the best metric per regime automatically.
