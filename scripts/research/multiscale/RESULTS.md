# Weekly and monthly KNN: results (run once, 2026-10-06)

Rules fixed beforehand in [PREREGISTRATION.md](PREREGISTRATION.md). Rows: `matlab_engine/multiscale_walkforward.m` (the shipped
`multiscale_knn.m` called on the history cut at every past daily bar; about 70,000 forecasts on the nine assets, 4.5 minutes).
Scores: `python scripts/research/multiscale/eval_multiscale.py` (2,000 block-bootstrap draws, 63-bar blocks).
Causality checked numerically: scrambling every price after the anchor changes no output (max difference 0, also in
`matlab_engine/tests/test_multiscale_knn.m`). Label alignment with the daily ensemble's walk-forward rows: correlation 1.000 on
seven assets; JPY_USD 0.95 and WTOIL 0.99 only because their price files were repaired on 2026-10-05, after their daily
walk-forward was last run.

## Verdicts

| Question | Result | Verdict |
|---|---|---|
| **Q1** weekly KNN carries direction information (asset-average accuracy minus always-long > 0 with CI above 0, pooled AUC CI above 0.5, positive in both halves) | **-4.1 pts** (95% -5.4 to -2.4); pooled AUC 0.504 (0.492-0.516), within-asset 0.501; halves -3.7 / -4.4 | **FAIL** |
| **Q2** monthly KNN, same rule | **-6.8 pts** (-8.8 to -4.9); pooled AUC 0.484 (0.470-0.497), within-asset 0.476; halves -6.1 / -7.5 | **FAIL** (slightly *below* chance) |
| **Q3** the daily raw vote is right more often when weekly AND monthly agree with it (CI above 0, and beats always-long on those rows) | +0.85 pts (-2.0 to +3.1); agreeing rows vs always-long on the same rows -2.6 pts (-5.5 to +0.2); agreement on 29-42% of days | **FAIL** |

## Per asset (mean path at day 21; independent trades = rows / 21)

| Asset | scale | scored from | indep. trades | mean-path acc. | median-path acc. | always long | edge (pts) | AUC | since 2018: acc. / long |
|---|---|---|---|---|---|---|---|---|---|
| BTC | weekly | 2018-11-30 | 135 | 50.2 | 49.6 | 55.2 | -4.9 | 0.479 | 50.2 / 55.2 |
| BTC | monthly | 2021-08-31 | 87 | 45.4 | 44.3 | 50.2 | -4.8 | 0.441 | 45.4 / 50.2 |
| ETH | weekly | 2019-02-22 | 131 | 49.7 | 48.7 | 52.2 | -2.4 | 0.491 | 49.7 / 52.2 |
| ETH | monthly | 2021-11-30 | 82 | 43.3 | 46.3 | 46.9 | -3.6 | 0.396 | 43.3 / 46.9 |
| SP500 | weekly | 1929-04-26 | 1162 | 53.8 | 52.8 | 60.2 | -6.5 | 0.499 | 59.0 / 67.2 |
| SP500 | monthly | 1932-01-29 | 1130 | 51.0 | 50.1 | 60.7 | -9.6 | 0.501 | 52.3 / 67.2 |
| GOLD | weekly | 2001-12-28 | 295 | 53.0 | 50.2 | 57.3 | -4.4 | 0.530 | 53.2 / 57.6 |
| GOLD | monthly | 2004-08-31 | 262 | 47.7 | 48.5 | 56.5 | -8.8 | 0.495 | 45.1 / 57.6 |
| JPY_USD | weekly | 1998-02-27 | 351 | 51.9 | 50.2 | 52.1 | -0.2 | 0.520 | 52.6 / 57.8 |
| JPY_USD | monthly | 2000-10-31 | 318 | 52.3 | 51.6 | 52.2 | +0.1 | 0.534 | 47.9 / 57.8 |
| NVDA | weekly | 2000-05-19 | 314 | 53.7 | 49.4 | 59.1 | -5.4 | 0.494 | 57.5 / 64.3 |
| NVDA | monthly | 2003-02-28 | 281 | 48.5 | 46.4 | 60.5 | -12.0 | 0.438 | 50.3 / 64.3 |
| GOOGL | weekly | 2005-12-16 | 248 | 54.2 | 52.6 | 59.7 | -5.5 | 0.490 | 55.5 / 61.7 |
| GOOGL | monthly | 2008-08-29 | 215 | 47.5 | 46.3 | 61.5 | -14.0 | 0.472 | 50.0 / 61.7 |
| BRK_B | weekly | 1997-09-05 | 347 | 53.9 | 53.1 | 57.1 | -3.3 | 0.496 | 56.1 / 59.0 |
| BRK_B | monthly | 2000-05-31 | 313 | 53.2 | 51.1 | 57.9 | -4.7 | 0.526 | 55.8 / 59.0 |
| WTOIL | weekly | 2001-12-21 | 295 | 50.8 | 51.0 | 54.7 | -4.0 | 0.506 | 51.5 / 54.6 |
| WTOIL | monthly | 2004-08-31 | 263 | 48.9 | 47.9 | 52.4 | -3.5 | 0.483 | 46.4 / 54.6 |

## Q3 detail (daily ensemble walk-forward rows, 2018-07 onward)

| Asset | rows | daily raw vote acc. | weekly + monthly agree (share of days) | daily acc. when they agree | always long on those days |
|---|---|---|---|---|---|
| BTC | 1816 | 54.6 | 32.1 | 47.7 | 50.3 |
| ETH | 1725 | 47.8 | 29.4 | 39.0 | 41.7 |
| SP500 | 2047 | 56.8 | 34.0 | 65.3 | 72.3 |
| GOLD | 2047 | 52.7 | 28.8 | 53.4 | 59.0 |
| JPY_USD | 2047 | 53.7 | 31.3 | 55.5 | 58.9 |
| NVDA | 2047 | 51.9 | 39.1 | 56.1 | 60.4 |
| GOOGL | 2047 | 58.1 | 37.2 | 63.1 | 65.0 |
| BRK_B | 2047 | 55.8 | 41.7 | 62.4 | 60.8 |
| WTOIL | 2047 | 56.5 | 31.1 | 53.2 | 50.9 |

## What it means

Matching the shape of the last quarter of weekly closes, or the last year of monthly closes, and averaging what followed carries
no information about the next 21 bars' direction, the same finding as the daily price-shape and indicator analogs (see the
playbook). The weekly KNN calls "down" on 24-50% of days and the monthly on 24-53% (per asset), and those calls are not right
often enough to make up for the upward drift they give away, so both lose to always-long. The mean and the median path score
alike. Agreement across the three timescales
picks days that rise somewhat more often only where they are mostly "up" days anyway (SP500, BRK_B); on those days always-long
does as well or better.

As pre-registered, both KNNs are shipped as **information only** (Forecast chart lines, an info bar with these per-asset numbers,
one card line each, forward-ledger columns `wk_ret_pct`, `wk_med_ret_pct`, `mo_ret_pct`, `mo_med_ret_pct`; scorecard voices
`knn_weekly`, `knn_monthly`). They do not touch the call, the stop or the gates. Don't re-run this test with other window
lengths or K looking for a pass: that would be tuning on the scored rows.
