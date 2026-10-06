# Sequential study scoreboard (2026-10-04)

*MSTR was removed from the app on 2026-10-06. Its own figures were taken out below; pooled figures, averages and "n of 9" counts were measured while it was one of the assets and were not re-run.*

| # | Idea | Verdict | Key numbers |
|---|---|---|---|
| 1 | Confirm Long/Flat + SMA200 on unseen 2000-2015 | **FAIL** (P1 pass, P2 and P3 fail) | Pooled unseen: buy-and-hold Sharpe 0.56 / CAGR 11.1% / MDD 51.5%; trend-only 0.60 / 7.5% / 24.3%; KNN-only 0.26 / 3.1% / 54.3%; adopted rule R (KNN AND trend) 0.27 / 2.4% / 29.7%. Seen 2016-26: BH 1.35 / 64.4% / 65.5%; trend-only 1.56 / 57.5% / 56.5%; R 1.14 / 28.8% / 60.3%. |
| 2 | Vol-targeted / soft-ramp sizing vs hard SMA200 | **FAIL** (CAGR criterion) | Primary SV vs TREND pooled: 2000-15 Sharpe 0.71 vs 0.60, MDD 11.2 vs 24.3, CAGR 4.1 vs 7.5 (-3.3, bar -2); 2016-26 Sharpe 1.88 vs 1.56, MDD 13.1 vs 56.5, CAGR 17.6 vs 57.5 (-39.9). |
| 3 | Hysteresis band (HY) / multi-length SMA average (ML) vs hard SMA200 | **FAIL both** | HY pooled 2000-15: Sharpe 0.77 vs 0.66, MDD 29.2 vs 29.7, CAGR 10.0 vs 8.4, turnover 2.3 vs 7.5/yr, better in 6/7 assets: all bars met. 2016-26: Sharpe 1.59 vs 1.56 (+0.02, bar +0.05), MDD 55.3 vs 56.8, CAGR 58.9 vs 57.4, turnover 2.6 vs 6.8, 6/9 assets: Sharpe margin missed. ML: Sharpe +0.04 / -0.04, CAGR -1.2 / -6.5, better in 2/7 and 3/9 assets. |
| 4 | Recalibrate the mixture-of-experts range | **NOT RUN, not needed** | Existing 2016-26 confirmation: 90% interval covers 85.8-90.6% per asset and 86.1-89.5% per volatility regime, 50% interval 47.6-53.7%; no asset or regime is more than 4.2 points off. |
| 5 | Costs, funding, next-open fills: does SMA200 survive? | **FAIL** (1 of 8 cells; HY route missed) | TREND beat buy-and-hold on Sharpe and drawdown in 7 of 8 cells; the miss: 2000-15 at 0.5% round trip, 0.560 vs 0.591. HY over TREND under stress: +0.178 / +0.049 (bar 0.05 in both: missed by 0.001), under funding +0.107 / +0.025. |
| 6 | Inverse-volatility (risk-budgeted) weights across the assets | **FAIL** | Pooled EW-TREND vs RB-TREND: 2000-15 Sharpe 0.58 vs 0.54, MDD 29.7 vs 21.9, CAGR 7.6 vs 4.6; 2016-26 Sharpe 1.28 vs 0.98, MDD 61.0 vs 62.2, CAGR 43.5 vs 26.9. |
| 7 | Judge by Sharpe / drawdown / time under water, not hit rate | **IMPLEMENTED (reporting, not a test)** | The Live P&L tab already showed Sharpe, Sortino, max drawdown and benchmark curves; added the missing time-under-water KPI (current and longest spell). |

## Notes

### Test 1
* The trend filter does what it claims on drawdown (R cuts max drawdown in 5/7 unseen assets, 7/9 seen assets) but the
  Python KNN stand-in in front of it is a net drag. Trend-only (close > SMA200, no KNN) has the best Sharpe and the lowest
  drawdown of the four policies in both periods. R minus trend-only, pooled daily mean: -1.96 bp (95% -3.07..-0.90) unseen,
  -6.10 bp (-8.96..-3.47) seen: the KNN gate significantly SUBTRACTS return.
* Consistent with every earlier study: the KNN's direction has no edge, so gating on it only removes good days.
* Caveat: the daily simulation lets the KNN call flip every bar, which adds turnover cost; the 21-bar non-overlapping version
  used in ideas 6/8/9 holds each trade for 21 bars. Direction of the conclusion is the same as the earlier "KNN never beats
  always-long" results, so it was not re-run.
* Consequence for the app (NOT changed, user decision): the adopted Long/Flat + SMA200 rule is dominated by SMA200 alone on
  these assets. Later tests use trend-only as the comparator.
* Extra look, SP500 1930-2015 alone: BH 0.38 / 5.5% / 83.0%; trend-only 0.53 / 5.9% / 49.7%; R 0.13 / 0.8% / 50.1%.

### Test 2
* Vol-targeting to 15% (no leverage) lifts Sharpe and slashes drawdown in BOTH periods (V alone: Sharpe +0.06 / +0.31,
  drawdown 11.9 / 14.1 vs 24.3 / 56.5) but gives up most of the return in the high-vol assets (BTC CAGR 61 -> 19, NVDA 69 -> 26),
  so it failed the pre-registered CAGR floor. The soft ramp alone (S) is a wash (Sharpe +0.02, drawdown -1.8).
* It is a different product (a low-risk one), not a better version of the same one. This is exactly what the Trade Brain tab
  (vol-targeted allocator) already offers, so nothing new is implemented. A higher vol target (e.g. 25-30%) would trade some
  of the drawdown gain back for return, but choosing it now would be tuning on the data just seen: a lead, not a result.

### Test 3
* Hysteresis (enter +2%, exit -2% around the SMA200) cut turnover by about two thirds and was better than the hard line on
  Sharpe, drawdown and CAGR in both periods, but by only +0.02 Sharpe in 2016-26, under the pre-set +0.05. Strict verdict:
  FAIL. It is a consistent lead (no metric got worse, trades fall from ~7 to ~2.5 a year), not a result: the margin is not
  distinguishable from noise and the band width was not tuned. Not implemented.
* The multi-length average (SMA100/150/200) is worse: more trading, lower CAGR, loses to the hard line in most assets.
* Pooled numbers differ slightly from test 2 for buy-and-hold/trend because this test does not drop bars where the KNN
  signal is missing (it does not use the KNN).

### Test 4
* The pre-registered MoE study (scripts/research/moe, confirmation P3) already scored calibration on 11,967 unseen windows:
  pooled 21-bar coverage 88.5% for the 90% interval and 49.7% for the 50% interval. By asset the 90% interval covers 85.8%
  (ETH) to 90.6% (SP500); by volatility regime 86.1% (mid) to 89.5% (high); halves 87.1% / 88.2%. Overlapping windows
  make each cell's uncertainty about +-2 points, so these gaps are mostly noise. A recalibration factor would move stops by
  a few percent of their distance: not worth a change. Honest label: the rule "within 5 points" was written after looking
  at these numbers, so this is a read-out, not a pre-registered test. Nothing implemented.

### Test 5
* THE finding: perpetual funding at the app's default 0.03% per day (about 11% a year on every long day) is far larger than
  fees. Pooled buy-and-hold Sharpe drops from 0.59 to 0.12 (2000-15) and 1.30 to 0.99 (2016-26); CAGR 12.0 -> 0.1 and
  60.9 -> 40.4. TREND loses less because it is in the market only part of the time (2000-15: 0.66 -> 0.14 Sharpe; 2016-26:
  1.56 -> 1.28), so under the app's own cost model the trend rule beats holding in all four such cells.
  Implication: for assets held for weeks, spot / ETF / low-funding venues matter more than any signal tweak. The 0.03%/day
  default is probably pessimistic for stocks, gold and FX (and funding is sometimes negative on crypto), but it is a user
  setting (`daily_funding_rate`), not something to change from here.
* Next-open fills (the realistic way to act on a daily close) change almost nothing: Sharpe moves by -0.00 to +0.05.
* Strictly FAIL because TREND (0.560) lost to buy-and-hold (0.591) in the 2000-15 stress cell; with 0.5% round trip and ~7
  trades a year the cost is only ~1.7% a year, so this is Sharpe sampling noise on a 7-asset, 16-year window, not a cost problem.
* Hysteresis: better than TREND in every cell (+0.02 to +0.18 Sharpe, ~1/3 of the trades) but the pre-set +0.05 in both
  periods was missed in 2016-26 by a hair (0.0486). Two near-misses (tests 3 and 5) in a consistent direction: a lead worth
  watching in the forward ledger, not adopted by the rules I set.

### Test 6
* Inverse-vol weights hand the capital to gold, FX and Berkshire and starve BTC/ETH/NVDA, the assets that carried the
  return. 2000-15 it trades 3 points of CAGR for 8 points less drawdown (a wash on Sharpe); 2016-26 it is clearly worse on
  every measure. Same story as test 2: risk reduction costs return roughly in proportion; no free lunch. Not implemented.

### Test 7
* Not a hypothesis, so no pass rule. The performance tab already reported Sharpe, Sortino, Calmar, drawdown and
  buy-and-hold benchmark curves, and the scoreboard already compares with holding. Added `time_under_water` in
  `core/portfolio_analytics.py` (KPIs `current_days_under_water`, `longest_days_under_water`), shown under the Max Drawdown
  card (`web/index.html`, `web/js/app.js`), with a unit test.

## Overall
* Nothing in the signal changed: 0 of 6 pre-registered tests passed. Common thread: every risk-reduction idea trades return
  for drawdown roughly one for one, and the KNN direction gate hurts (tests 1, 2, 6).
* Open decision for the owner: the adopted rule (KNN AND close > SMA200) is dominated by SMA200 alone on 2000-2026 data.
* Leads (not adopted, nothing beat its pre-set bar): 200-day line with a +-2% hysteresis band (tests 3, 5); a higher
  volatility target than 15% (test 2). Both belong in the forward ledger, not in more tuning on this history.
