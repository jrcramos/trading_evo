# Sequential improvement study (started 2026-10-04)

Seven items, tested ONE AT A TIME, in order. Each section below is written BEFORE its script is run. An idea that passes
its pass rule is implemented in the app before the next idea is tested; one that fails is logged in RESULTS.md and dropped.
Shared code: `common.py` (causal KNN stand-in identical to ideas 6/8/9, daily simulator, metrics).

Conventions (all tests): net of 0.16% round trip (0.08% per unit of turnover), position decided at the close of bar t earns
the return of bar t+1, annualised by each asset's own bars per year, equal-weight daily-rebalanced pooled portfolio.

## Test 1 - confirmation of the already adopted rule (Long/Flat + Macro Trend Filter)

Frozen rule R: long while the KNN (L=28, K=10, sep=14, H=21, rank-normalised, causal) calls UP **and** close > SMA200,
otherwise cash (0%). Chosen on 2016-2026, so the UNSEEN period is 2000-01-01..2015-12-31.
Assets: those with >= 750 bars in that window (BTC, ETH excluded: they did not exist). Controls: buy-and-hold, trend-only
(close > SMA200, no KNN), KNN-only long/flat.

Pass rule (all must hold, evaluated on the unseen period):
 P1 R's maximum drawdown is below buy-and-hold's in >= 70% of the assets.
 P2 pooled R Sharpe >= 0.9 x pooled buy-and-hold Sharpe and pooled R max drawdown < pooled buy-and-hold's.
 P3 pooled R CAGR >= pooled buy-and-hold CAGR - 3 points.
Separate question (reported, not a pass rule): does the KNN add anything over trend-only? Answer "yes" only if the 95%
block-bootstrap interval (21-day blocks) of pooled R-minus-trend-only daily mean return excludes 0.
Extra look, labelled as such: SP500 1930-2015 alone.

## Test 2 - sizing instead of all-in / flat  (written 2026-10-04, after test 1)

Test 1 showed trend-only dominates the adopted rule R, so the comparator for all later tests is TREND (close > SMA200 -> 100%,
else 0%); R and buy-and-hold are reported too. No parameter is tuned: values below are fixed now.
Candidates (long-only, never above 100%, no leverage):
 V  : TREND weight x min(1, 15% / realised vol), realised vol = 20-bar std of daily returns x sqrt(bars per year).
 S  : soft trend ramp w = clip((close/SMA200 - 0.95) / 0.10, 0, 1)   (0 at 5% below the line, 100% at 5% above).
 SV : S x the same vol scaling. This is the PRIMARY candidate.
Periods: 2000-2015 (7 assets) and 2016-2026 (9 assets), scored separately.
Pass rule: SV beats TREND in BOTH periods on pooled equal-weight portfolio: Sharpe >= TREND + 0.05, max drawdown lower, and
CAGR >= TREND CAGR - 2 points. V and S are diagnostics (which half helps), not alternative pass routes.

## Test 3 - fewer whipsaws on the SMA200 filter  (written 2026-10-04, after test 2)

Comparator TREND (hard close > SMA200). Two pre-specified candidates, parameters fixed now:
 HY : hysteresis. Enter (100%) when close > 1.02 x SMA200, exit (0%) when close < 0.98 x SMA200, otherwise keep the last state.
 ML : multi-length. Weight = average of the three hard flags close > SMA100, > SMA150, > SMA200 (0, 1/3, 2/3 or 100%).
Because two candidates are tried, the bar is stricter. A candidate passes only if, in BOTH 2000-2015 and 2016-2026 (pooled
equal-weight): Sharpe >= TREND + 0.05, max drawdown <= TREND's, CAGR >= TREND - 1 point, turnover (sum of |weight change| per year)
lower than TREND's; AND its Sharpe beats TREND's in >= 60% of the assets in each period.

## Test 5 - costs, funding and execution  (written 2026-10-04, after test 4)

The app's cost model (core/trade_costs.py) charges 0.16% round trip PLUS 0.03% per calendar day on every LONG day (perpetual
funding), which the earlier simulations ignored. Question: does the SMA200 rule survive realistic costs and fills, and is the
stand-alone turnover worth reducing? Scenarios, each applied to buy-and-hold and TREND (and HY as the turnover reducer):
 (i)   base: 0.16% round trip, close fills (as tests 1-3);
 (ii)  stress: 0.50% round trip, close fills;
 (iii) app model: 0.16% round trip + 0.03% funding per day held (applied to buy-and-hold too);
 (iv)  next-open fills: the order is placed at the close and filled at the next bar's open, 0.16% round trip.
Pass: TREND beats buy-and-hold on Sharpe AND max drawdown (pooled equal-weight) in BOTH periods under ALL four scenarios.
If it passes, nothing in the signal changes; the finding that matters (funding) is documented. If scenario (ii) or (iii)
makes HY beat TREND by >= 0.05 Sharpe in both periods, HY becomes the recommended implementation (this is the only route to
adopting HY after its test-3 near miss, fixed now).

## Test 6 - nine assets as one portfolio, risk-budgeted  (written 2026-10-04, after test 5)

Comparator EW-TREND: each available asset gets 1/n of the capital while its close > SMA200, cash otherwise (this is the
pooled portfolio of tests 1-5). Candidate RB-TREND: weight_i = trend_i x (1/vol_i) / sum over ALL available assets of (1/vol_j),
vol = 63-bar std of daily returns x sqrt(bars per year); flat assets leave cash. No other parameter, no correlation estimate
(fixed in advance: a covariance matrix on 9 assets is noisier than the gain it can bring). Costs: 0.08% per unit of weight change,
charged on every daily change (this penalises the inverse-vol rebalancing honestly). Available asset = has a trend value that day.
Periods 2000-2015 and 2016-2026. Pass: in BOTH periods RB-TREND Sharpe >= EW-TREND + 0.05, max drawdown <= EW-TREND's,
CAGR >= EW-TREND - 1 point.
