# Weekly and monthly KNN (multi-timescale analogs), pre-registered 2026-10-06

Written BEFORE any result was computed. Nothing below is tuned on the scored data.

## What is built (the user's design, 2026-10-06)

Two extra analog KNNs next to the daily 63-model ensemble, both predicting the SAME 21-bar horizon:

- **Weekly KNN**: bars are the close of the last trading day of each week (Friday, or Thursday when Friday is a holiday; crypto
  uses the Friday daily bar). A week counts as finished once no trading day of it is left after the forecast bar.
- **Monthly KNN**: bars are the close of the last trading day of each calendar month, same "finished" rule.
- Analog search: 1 - Pearson correlation between the z-normalised log closes of the query window and every past window of the
  same length (the price shape; the constraint "correlation-based analog search" is kept).
- Outcomes: the next H coarse closes after each analog, as log returns, scaled by the volatility ratio
  sigma(query window) / sigma(analog window) clipped to [0.2, 5] (the daily engine's rule). H is the number of coarse bars
  needed to reach the 21st daily bar: weekly 3-5 (crypto from a Friday: exactly 3), monthly 1-2.
- Paths: weighted MEAN and weighted MEDIAN analog price at each future coarse bar (weights 1 / distance, as the daily engine),
  then a shape-preserving cubic spline (PCHIP, no overshoot) in log price through the last finished coarse closes, the actual
  close of the forecast bar, and the predicted coarse closes gives the price on every one of the 21 daily bars.
- An analog is a candidate only if all H outcome bars are finished on or before the forecast bar (causal by construction:
  the function cuts the history at the forecast bar before doing anything).

Fixed settings (chosen a priori, never changed after seeing results):

| | window L (coarse returns) | K | min. candidates |
|---|---|---|---|
| weekly | 13 (one quarter) | 20 | 52 |
| monthly | 12 (one year) | 10 | 36 |

Full price history is used (the daily engine keeps only the last 2,500 bars; monthly bars need decades).

## Walk-forward test (`matlab_engine/multiscale_walkforward.m`)

Every daily bar a with a finished 21-bar outcome and enough candidates is a query; the shipped function is called on the
history cut at a (no separate research code path). Label: log(P[a+21] / P[a]) > 0. Scores per asset and scale:
direction accuracy of the MEAN path at day 21 (primary) and of the MEDIAN path (secondary), always-long accuracy on the same
rows, AUC of the predicted 21-bar return, independent trades = rows / 21 (phase-averaged non-overlapping trades).

Pre-registered questions and pass rules:

- **Q1 (weekly) / Q2 (monthly): does the new KNN carry direction information?** PASS only if, averaged over the nine assets
  with equal weight, (a) mean-path accuracy minus always-long accuracy > 0 with the 95% block-bootstrap interval
  (63-bar blocks, per asset) above 0, AND (b) the pooled AUC's 95% interval lies above 0.5, AND (c) the accuracy edge over
  always-long is positive in both halves of every asset's scored period (asset-average).
- **Q3 (confluence with the daily KNN)**: on the daily ensemble's walk-forward rows (`<ASSET>_oos_predictions.csv`, 2018+),
  is the daily raw vote more often right when the weekly AND monthly KNN agree with it? PASS only if the asset-average
  accuracy on agreeing rows minus accuracy on all rows has a 95% block-bootstrap interval above 0, AND agreeing rows beat
  always-long on those same rows.

Whatever the verdict, the two KNNs ship as INFORMATION ONLY (lines on the Forecast chart, an info bar, forward-ledger
columns): they do not change the LONG / SHORT call, the stop-loss or the gates. A PASS would justify proposing a vote; a
FAIL is shown next to the reading. The forward ledger then scores both live (verdict after 100 independent windows).
