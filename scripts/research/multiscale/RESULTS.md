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

---

# Test 2: blending the means like the card's TimesFM 70/30 line (run once, 2026-10-06)

Rules in [PREREGISTRATION.md](PREREGISTRATION.md) (Test 2), script `blend_test.py`, output `_work/multiscale/blend_results.json`.
Rows: the daily ensemble's walk-forward rows (2018-07..2026-09; crypto from its first monthly reading in 2021) joined to the
weekly / monthly rows; every row is one 21-bar trade net of the app's costs; paired 63-row block bootstrap.

| Pre-registered test | Change in mean net return per 21-bar trade (asset average) | 95% interval | halves | assets better | Verdict |
|---|---|---|---|---|---|
| **H1** long/short on B1 = 0.70 daily + 0.15 weekly + 0.15 monthly vs on the daily mean alone | **-0.45%** | -0.73 to -0.18 | -0.52 / -0.37 | 3 of 9 | **FAIL** |
| H2 long/flat on B1 vs long/flat on the daily mean | -0.24% | -0.39 to -0.11 | -0.28 / -0.20 | 3 of 9 | FAIL |
| H3 take the app's active call only when B1 agrees vs every active call | -0.16% | -0.28 to -0.06 | -0.17 / -0.15 | 5 of 9 | FAIL |
| H4 TimesFM-style size (1.15x agree / 0.70x conflict) vs unit size, per unit of position | -0.07% | -0.16 to 0.00 | -0.10 / -0.04 | 7 of 9 | FAIL |
| diagnostic: equal thirds (B2) vs daily | -0.66% | -1.20 to -0.23 | | 2 of 9 | |
| diagnostic: 0.70 daily + 0.30 weekly (Bw) vs daily | -0.11% | -0.31 to +0.06 | | 4 of 9 | |
| diagnostic: 0.70 daily + 0.30 monthly (Bm) vs daily | -0.58% | -0.94 to -0.26 | | 1 of 9 | |
| reference: the card's real TimesFM blend (0.70 daily + 0.30 TimesFM) vs daily, on the rows with a TimesFM reading | -0.28% | -0.45 to -0.08 | -0.43 / -0.14 | 2 of 9 | |

Mean net % per trade (in brackets: growth of $1 over the period, median of the 21 non-overlapping trade sequences):

| Asset | rows | always long | daily L/S | B1 L/S | daily L/F | B1 L/F | app active calls | active + B1 agrees | TimesFM blend L/S |
|---|---|---|---|---|---|---|---|---|---|
| BTC | 1816 | +0.36 (0.69x) | +0.44 (0.52x) | -1.03 (0.15x) | +0.64 (1.08x) | -0.15 (0.50x) | +0.72 (0.82x) | +0.00 (0.41x) | -0.56 (0.27x) |
| ETH | 1725 | +0.26 (0.37x) | -0.58 (0.17x) | -2.67 (0.03x) | +0.06 (0.56x) | -1.05 (0.18x) | +0.07 (0.40x) | -0.61 (0.25x) | -1.28 (0.17x) |
| SP500 | 2047 | +0.39 (1.29x) | +0.03 (0.91x) | -0.03 (0.89x) | +0.38 (1.35x) | +0.34 (1.24x) | +0.12 (1.12x) | +0.20 (1.07x) | -0.33 (0.63x) |
| GOLD | 2047 | +0.65 (1.70x) | -0.11 (0.77x) | -0.03 (0.86x) | +0.45 (1.41x) | +0.48 (1.49x) | +0.21 (1.22x) | +0.21 (1.20x) | -0.00 (0.96x) |
| JPY_USD | 2047 | -0.09 (0.89x) | -0.26 (0.78x) | -0.23 (0.76x) | -0.05 (0.95x) | -0.03 (0.94x) | +0.06 (1.01x) | +0.06 (1.01x) | -0.38 (0.75x) |
| NVDA | 2047 | +3.95 (17.17x) | +0.30 (0.68x) | +0.14 (0.47x) | +2.29 (6.45x) | +2.19 (5.02x) | +1.05 (1.52x) | +0.98 (1.67x) | +0.23 (0.78x) |
| GOOGL | 2047 | +1.34 (2.67x) | +0.65 (1.30x) | +0.60 (1.26x) | +1.10 (2.28x) | +1.07 (2.27x) | +0.73 (1.83x) | +0.75 (1.75x) | +0.23 (0.88x) |
| BRK_B | 2047 | +0.34 (1.22x) | -0.23 (0.69x) | -0.16 (0.74x) | +0.22 (1.13x) | +0.24 (1.14x) | +0.06 (1.05x) | +0.09 (1.07x) | -0.31 (0.64x) |
| WTOIL | 2047 | +0.90 (0.81x) | +2.10 (3.93x) | +1.75 (2.38x) | +1.72 (3.00x) | +1.56 (2.70x) | +2.16 (3.09x) | +2.04 (3.18x) | +1.79 (1.68x) |

Why: the three means have similar sizes (median |21-bar mean| daily / weekly / monthly: BTC 4.6 / 4.7 / 6.9%, SP500 2.1 / 1.2 /
2.6%), so 70/30 is a real mix, and B1 flips the daily call on 7-19% of days (crypto 18-19%). Since the weekly and monthly
means carry no direction information (Test 1), the flipped calls are worse than the daily ones on average, most of all on
crypto. The card's own TimesFM blend would have hurt in the same way (-0.28% per trade). No blend beat always long except on
WTOIL, where the daily KNN alone already does. The 70/30 lines stay display only; nothing in the app changes.

---

# Test 3: head-to-head accuracy against the daily KNN (run once, 2026-10-06)

Rules in [PREREGISTRATION.md](PREREGISTRATION.md) (Test 3), script `accuracy_vs_daily.py`, output `_work/multiscale/accuracy_results.json`.
Same days for every model (the daily ensemble's walk-forward days, 2018-07..2026-09, crypto from 2021); scored at day 21.

Direction accuracy, % (daily active = the app's calls after its confidence thresholds, on the days it is active; "long" = how
often always-long was right on those same days):

| Asset | rows | always long | daily vote | daily mean | daily active (share of days; long same days) | weekly mean | weekly median | monthly mean | monthly median |
|---|---|---|---|---|---|---|---|---|---|
| BTC | 1816 | 50.1 | 54.6 | 53.9 | 54.7 (76%; 48.3) | 48.5 | 52.2 | 45.3 | 44.2 |
| ETH | 1725 | 46.8 | 47.8 | 48.9 | 52.5 (49%; 46.2) | 48.2 | 51.1 | 43.1 | 46.1 |
| SP500 | 2047 | 67.7 | 56.8 | 56.6 | 61.8 (59%; 68.4) | 58.5 | 57.8 | 52.3 | 49.3 |
| GOLD | 2047 | 59.7 | 52.7 | 52.2 | 61.2 (20%; 68.1) | 54.6 | 49.5 | 44.9 | 44.3 |
| JPY_USD | 2047 | 57.6 | 53.7 | 52.8 | 59.0 (45%; 60.3) | 53.0 | 50.4 | 48.3 | 46.5 |
| NVDA | 2047 | 64.6 | 51.9 | 52.1 | 60.2 (45%; 69.0) | 58.7 | 55.4 | 50.4 | 44.7 |
| GOOGL | 2047 | 61.6 | 58.1 | 57.4 | 62.2 (58%; 65.4) | 55.1 | 52.3 | 50.0 | 46.4 |
| BRK_B | 2047 | 60.9 | 55.8 | 55.5 | 61.0 (52%; 63.7) | 56.6 | 55.2 | 55.3 | 53.1 |
| WTOIL | 2047 | 54.2 | 56.5 | 55.8 | 59.2 (74%; 53.4) | 50.4 | 50.0 | 45.7 | 44.9 |

Paired differences (asset average, 95% block-bootstrap interval):

| Comparison | Difference | 95% interval | Verdict |
|---|---|---|---|
| weekly mean vs daily vote, direction accuracy | -0.5 pts | -2.9 to +1.6 | not better (a tie within noise) |
| weekly median vs daily vote | -1.6 pts | -3.9 to +0.5 | not better |
| monthly mean vs daily vote | **-5.8 pts** | -8.9 to -3.4 | worse |
| monthly median vs daily vote | -7.6 pts | -10.4 to -5.0 | worse |
| always long vs daily vote (reference) | **+3.9 pts** | +1.0 to +6.4 | always long is more accurate |
| weekly mean vs daily mean, abs. error of the predicted 21-bar return | -0.76 pts | -1.12 to -0.38 | smaller error |
| weekly median vs daily mean, abs. error | -0.98 pts | -1.33 to -0.64 | smaller error |
| monthly mean vs daily mean, abs. error | +2.34 pts | +1.65 to +3.08 | larger error |
| predicting 0% vs daily mean, abs. error (reference) | **-1.70 pts** | -2.06 to -1.31 | predicting no move has the smallest error |

AUC / Spearman of the predicted return with the realised one (daily mean | weekly mean | monthly mean): BTC 0.52 | 0.49 | 0.44,
ETH 0.46 | 0.48 | 0.40, SP500 0.51 | 0.53 | 0.48, GOLD 0.50 | 0.56 | 0.47, JPY_USD 0.54 | 0.54 | 0.48, NVDA 0.48 | 0.54 | 0.41,
GOOGL 0.48 | 0.50 | 0.48, BRK_B 0.55 | 0.52 | 0.54, WTOIL 0.56 | 0.50 | 0.44.

Reading: on direction the weekly KNN ties the daily KNN and the monthly KNN is clearly worse; all of them are right less often
than always long. The weekly KNN's smaller price error comes from smaller predicted moves, not better ones: predicting 0% has a
smaller error than every model (daily mean +1.7 pts above it, weekly mean +0.9, monthly mean +4.0). The app's active calls are
right more often than its raw vote, but on the same days always long was right even more often on 6 of 9 assets (exceptions:
BTC, ETH, WTOIL).

---

# Test 4: each asset relies on the timescale with the best PAST accuracy; are the weekly / monthly bands usable? (run once, 2026-10-06)

Rules in [PREREGISTRATION.md](PREREGISTRATION.md) (Test 4), script `timescale_select_test.py`, output `_work/multiscale/select_results.json`.
The choice on each day uses only outcomes already known that day (expanding window, scoring after 252 resolved rows). Same
days as Tests 2-3 after the burn-in (stocks from 2019-08, crypto from 2022).

## A. Choosing the timescale per asset by past accuracy

Direction accuracy % (net % per 21-bar long/short trade after costs):

| Asset | daily vote (today's app) | S1: 100% on the best past timescale | S2: accuracy-weighted vote | S3: S1 with always long on the menu | always long | S1 used daily / weekly / monthly | S1 would use today |
|---|---|---|---|---|---|---|---|
| BTC | 54.4 (+0.41) | 54.4 (+0.41) | 54.4 (+0.41) | 53.2 (+0.21) | 53.6 (+1.76) | 100 / 0 / 0 % | daily |
| ETH | 50.4 (-0.09) | 48.5 (-0.30) | 50.4 (-0.09) | 46.8 (-0.52) | 49.4 (+1.36) | 46 / 34 / 20 % | weekly |
| SP500 | 56.5 (+0.03) | 56.8 (-0.13) | 56.6 (-0.12) | 68.7 (+0.51) | 68.7 (+0.51) | 53 / 47 / 0 % | weekly |
| GOLD | 52.3 (-0.24) | 52.3 (-0.28) | 52.3 (-0.28) | 57.1 (+0.44) | 58.8 (+0.60) | 14 / 86 / 0 % | weekly |
| JPY_USD | 55.7 (-0.17) | 51.5 (-0.32) | 51.5 (-0.32) | 57.4 (-0.17) | 58.7 (+0.01) | 30 / 70 / 0 % | daily |
| NVDA | 53.5 (+0.28) | 58.6 (+2.60) | 58.6 (+2.60) | 64.8 (+4.77) | 66.4 (+5.01) | 0 / 100 / 0 % | weekly |
| GOOGL | 58.7 (+0.96) | 57.9 (+0.86) | 55.6 (+0.35) | 61.6 (+1.52) | 63.0 (+1.68) | 95 / 5 / 0 % | daily |
| BRK_B | 56.3 (-0.10) | 54.2 (-0.08) | 58.1 (+0.08) | 60.4 (+0.29) | 61.6 (+0.47) | 21 / 62 / 17 % | weekly |
| WTOIL | 58.1 (+2.84) | 56.9 (+1.51) | 55.8 (+1.37) | 53.7 (+0.89) | 54.8 (+1.33) | 69 / 31 / 0 % | daily |

| Versus the daily vote (asset average) | Accuracy | 95% interval | Net per trade | 95% interval | Assets better (accuracy) | Verdict |
|---|---|---|---|---|---|---|
| **S1** 100% on the best past timescale | **-0.5 pts** | -2.5 to +1.1 | +0.04% | -0.39 to +0.39 | 3 of 9 | **FAIL** |
| **S2** accuracy-weighted vote | -0.3 pts | -2.0 to +1.1 | +0.01% | -0.36 to +0.32 | 4 of 9 | **FAIL** |
| S3 best past, always long allowed | +3.1 pts | +0.9 to +5.2 | +0.45% | -0.11 to +0.94 | 6 of 9 | (reference) |
| always long | +4.3 pts | +0.9 to +6.9 | +0.98% | +0.04 to +1.66 | 6 of 9 | (reference) |

Letting past accuracy pick the timescale changes nothing on average: the gains on NVDA (+5.2 pts, it used the weekly KNN all the
time) are offset by losses on JPY_USD (-4.2), BRK_B (-2.1), ETH (-1.9) and WTOIL (-1.2). The accuracy differences between
timescales are mostly noise, so yesterday's leader is not tomorrow's. When "always long" is on the menu the selector picks it
on most stock / gold days, and plain always long is better still.

## B. Weekly / monthly P5 / P25 / P50 / P75 / P95 bands at day 21

| Scale | 90% band held (nominal 90) | halves | 50% band held (nominal 50) | halves | above P95 (nominal 5) | quantile loss vs a plain volatility band | Verdict |
|---|---|---|---|---|---|---|---|
| weekly | **85.0%** | 83.4 / 86.5 | 48.8% | 47.5 / 50.1 | 7.5-12.5% per asset | **+16.8% worse** | **FAIL** |
| monthly | **78.2%** | 78.4 / 78.0 | 46.3% | 47.2 / 45.4 | 9.1-16.2% per asset | **+49.5% worse** | **FAIL** |

The analog bands are too narrow, mostly on the upside (outcomes above P95 on 7.5-16% of days instead of 5%), and score worse
than a band built only from recent volatility (which held 84-90% per asset on the same days). The mixture-of-experts range,
which scores like such a volatility band, stays the source of the fan's range and the stop-loss.
The bands are computed by `multiscale_knn.m` (signal fields `path_p5` / `path_p25` / `path_p75` / `path_p95`, `ret_*_pct`) and saved
in the walk-forward files, but are not drawn on the chart or used anywhere.

---

# Test 5: 2- to 6-bar stride KNNs and their agreement (run once, 2026-10-06)

Rules: [PREREGISTRATION.md](PREREGISTRATION.md) Test 5; engine `matlab_engine/stride_knn.m`, walk-forward `stride_walkforward.m` (the shipped
function on the history cut at every past daily bar; about 67,000 days x 5 strides; scrambling later prices changes nothing; the causal
window cache gives identical rows); script `stride_test.py`. Days: the daily ensemble's walk-forward days with all seven voices (2018+, crypto 2019).

Direction accuracy % on the same days:

| Asset | always long | daily vote | weekly | 2-bar | 3-bar | 4-bar | 5-bar | 6-bar | majority of 7 | avg return of 7 | all 7 agree: share of days (UP) | accuracy then | always long then |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BTC | 50.1 | 54.6 | 48.5 | 49.4 | 45.4 | 49.1 | 49.4 | 49.9 | 50.1 | 48.7 | 25.8% (25.6%) | 51.4 | 50.7 |
| ETH | 46.8 | 47.8 | 48.2 | 47.0 | 46.4 | 47.8 | 48.9 | 47.8 | 46.4 | 45.9 | 16.6% (16.1%) | 40.9 | 42.0 |
| SP500 | 67.7 | 56.8 | 58.5 | 60.6 | 60.1 | 58.1 | 57.2 | 56.0 | 62.5 | 60.1 | 17.1% (17.1%) | 70.9 | 70.9 |
| GOLD | 59.7 | 52.7 | 54.6 | 56.7 | 55.3 | 55.8 | 56.8 | 54.9 | 57.6 | 58.2 | 16.5% (15.0%) | 67.5 | 65.7 |
| JPY_USD | 57.6 | 53.7 | 53.0 | 49.7 | 50.7 | 52.7 | 55.0 | 54.0 | 55.3 | 56.4 | 8.2% (5.1%) | 58.3 | 72.0 |
| NVDA | 64.6 | 51.9 | 58.7 | 59.8 | 61.5 | 61.8 | 61.9 | 62.1 | 63.8 | 61.5 | 31.4% (31.2%) | 63.6 | 64.4 |
| GOOGL | 61.6 | 58.1 | 55.1 | 55.5 | 56.1 | 55.1 | 53.4 | 54.3 | 56.4 | 56.8 | 28.3% (27.7%) | 63.2 | 64.8 |
| BRK_B | 60.9 | 55.8 | 56.6 | 58.4 | 57.4 | 58.3 | 57.0 | 58.9 | 59.7 | 61.0 | 29.7% (29.7%) | 64.9 | 64.9 |
| WTOIL | 54.2 | 56.5 | 50.4 | 51.0 | 48.2 | 51.5 | 52.2 | 48.2 | 52.2 | 51.6 | 11.6% (7.2%) | 50.0 | 43.7 |

| Test (asset average, 95% block bootstrap) | Result | Verdict |
|---|---|---|
| **E1** all seven agree vs the daily raw vote | +4.75 pts (+1.4 to +8.1), halves +5.9 / +3.5, 6 of 9 assets; but vs always long on those days -0.93 pts (-3.4 to +1.7); net per traded day +0.80% vs the daily vote's net per trade (-0.29 to +1.95) | **FAIL** (does not beat always long on its own days) |
| **E2** majority of the seven vs the daily vote | +1.78 pts (-0.56 to +3.80), 5 of 9; net +0.41% (-0.16 to +0.93) | **FAIL** |
| E3 sign of the average predicted return | +1.35 pts (-0.87 to +3.16); net +0.25% | (diagnostic) |
| each stride alone vs the daily vote / vs always long | 2-bar +0.0 / -3.9, 3-bar -0.8 / -4.7, 4-bar +0.3 / -3.7, 5-bar +0.4 / -3.5, 6-bar -0.2 / -4.1 pts (all "vs always long" intervals below 0) | no information alone |

Whole walk-forward per stride: 90% bands held 85.0-89.5% of outcomes and 50% bands 48-52.4% on every asset (much closer to nominal than
the weekly 85.0% / monthly 78.2%). Agreement days on stocks are almost all "up" days, so the unanimous rule mostly removes the daily vote's
shorts; that is why it beats the raw vote but not holding.

# Test 6: the fan as the average of the KNNs (run once, 2026-10-06)

Script `fan_average_test.py`. The daily ensemble's band was never saved historically, so the band part averages the other six KNNs
(weekly + five strides), level by level, on every day all six exist.

| Asset | rows (from) | averaged band: 90% / 50% held, below P5 / above P95 | volatility band 90% held | quantile loss vs volatility band | vs best single KNN band |
|---|---|---|---|---|---|
| BTC | 2714 (2019-04-11) | 89.5 / 54.0, 2.9 / 7.6 | 84.1 | +6.1% | -1.9% |
| ETH | 2630 (2019-07-04) | 89.1 / 54.2, 3.5 / 7.4 | 85.5 | +9.1% | -1.8% |
| SP500 | 24165 (1930-05-28) | 91.8 / 52.8, 2.5 / 5.7 | 86.7 | +1.6% | -3.8% |
| GOLD | 5926 (2003-02-03) | 89.3 / 51.6, 3.2 / 7.5 | 89.1 | +1.5% | -3.7% |
| JPY_USD | 7113 (1999-03-11) | 90.3 / 53.5, 2.0 / 7.7 | 88.9 | +3.1% | -3.5% |
| NVDA | 6345 (2001-06-12) | 90.3 / 51.3, 3.0 / 6.7 | 88.0 | +4.1% | -3.3% |
| GOOGL | 4944 (2007-01-10) | 91.3 / 54.4, 2.7 / 6.0 | 88.8 | +5.3% | -2.1% |
| BRK_B | 7027 (1998-09-28) | 91.8 / 53.8, 3.0 / 5.2 | 89.2 | +4.2% | -1.8% |
| WTOIL | 5933 (2003-01-27) | 90.7 / 53.1, 3.6 / 5.6 | 89.5 | +3.2% | -3.0% |

Asset average: 90% band held **90.5%**, 50% band 53.2% (a little wide), volatility band 87.8%; quantile loss +4.2% vs the volatility
band and -2.8% vs the best single KNN band. The pre-registered "switch back" rule (coverage < 85% or loss > +10%) is not triggered.
Mean (7 KNNs on the daily walk-forward days): right 55.6% vs the daily mean's 53.9% (always long 58.1%); mean absolute error 7.27 pts
vs 8.73 for the daily mean and 7.04 for predicting 0%.

# Test 7: the app's calls gated by all seven agreeing (run once, 2026-10-06)

Script `agreement_gate_test.py`. The app's ACTIVE calls (after its confidence / coherence thresholds), with and without the gate.

| Asset | active calls (shorts) | kept by the gate (shorts) | accuracy: all active / gated / long on gated days | net % per trade: all active / gated / long on gated days |
|---|---|---|---|---|
| BTC | 1382 (709) | 317 (4) | 54.7 / 46.7 / 46.1 | +0.95 / -0.16 / -0.27 |
| ETH | 852 (445) | 127 (3) | 52.5 / 48.0 / 50.4 | +0.14 / -1.96 / -1.11 |
| SP500 | 1204 (329) | 233 (0) | 61.8 / 69.5 / 69.5 | +0.20 / +0.14 / +0.14 |
| GOLD | 407 (134) | 57 (6) | 61.2 / 82.5 / 78.9 | +1.06 / +2.34 / +1.86 |
| JPY_USD | 926 (330) | 103 (36) | 59.0 / 62.1 / 75.7 | +0.13 / +0.44 / +0.73 |
| NVDA | 927 (252) | 340 (4) | 60.2 / 75.9 / 77.1 | +2.31 / +7.05 / +7.26 |
| GOOGL | 1192 (214) | 274 (5) | 62.2 / 70.1 / 71.9 | +1.25 / +3.11 / +3.49 |
| BRK_B | 1059 (345) | 319 (0) | 61.0 / 72.1 / 72.1 | +0.12 / +0.82 / +0.82 |
| WTOIL | 1514 (655) | 179 (71) | 59.2 / 48.0 / 43.0 | +2.92 / +4.48 / +0.89 |

| Comparison (asset average, 95% block bootstrap) | Result |
|---|---|
| gated minus all active calls, accuracy | **+4.79 pts** (+0.26 to +8.42), halves +6.6 / +3.1, 6 of 9 assets |
| gated minus all active calls, net % per trade | +0.80% (-0.53 to +2.19), 6 of 9 assets |
| gated minus always long on the same days, accuracy / net | -1.09 pts (-3.82 to +2.00) / +0.27% (-0.41 to +1.40) |

Verdict by the pre-registered rule: **PASS** (accuracy interval above 0, net point estimate above 0), so the gate is on by default. It
removes almost every short, keeps 11-37% of the calls, makes BTC (-8.0 pts, -1.1% per trade) and ETH (-4.4, -2.1%) worse, and on the days
it trades does about as well as holding. Built as the user asked, with the Settings switch *Trade only when all 7 KNNs agree*.

---

# Test 8: per-KNN weights learned per asset (run once, 2026-10-07)

Rules: [PREREGISTRATION.md](PREREGISTRATION.md) Test 8; script `knn_weights_test.py`; weights learned walk-forward per asset (252
resolved rows burn-in; scored 2019-08+ for stocks, 2022 for crypto).

| Scheme vs equal weights (asset average, 95% block bootstrap) | direction accuracy of the mean | band 90% held | quantile loss |
|---|---|---|---|
| **INV** (1 / past error per KNN) | +0.01 pts (-0.21 to +0.20), 3 of 9 better | -0.01 pts | unchanged (to 3 decimals) |
| **BEST** (100% on the lowest past error) | **-2.6 pts** (-4.1 to -1.1), 0 of 9 better | **-3.5 pts** (86-90% instead of 90-93.5%) | higher on 9 of 9 |

The learned INV weights end almost equal (each KNN 0.11-0.15; the daily KNN a little lower on every asset), so INV is equal
weighting in practice; picking one "best" KNN is worse on every asset. **Trade success could not be compared: under every
weighting essentially no active call passes the app's risk:reward minimum of 1:1.2** (EQ / INV 0.0% of active days, BEST
<= 0.5%). Primary H8: **FAIL** (no difference); equal weights stay.

**Side finding that matters more** (`rr_check` in the session notes, same rows): with the averaged fan the take-profit (averaged
median at day 21, median size 0.3-2.8% across assets) is far smaller than the stop distance (averaged P5, -6% to -34%), so on
the walk-forward days **0.0% of the app's active calls reach risk:reward 1:1.2 and 0-0.9% reach 1:0.5** (the card's own skip
rule). With the previous fan's ingredients (daily KNN mean as take-profit, a volatility band as stop) 0-3.2% reach 1:1.2 and
14-42% reach 1:0.5. Averaging seven noisy medians shrinks the take-profit toward zero while the averaged band stays wide, so
with `timescale_fan_enabled` on the app will practically never trade.

---

# Test 9: take-profit / stop rules on the averaged fan (run once, 2026-10-07)

Script `bracket_rules_test.py`; the app's active calls through the all-7 gate, replayed on the real daily closes, net of costs.
Net % per day (no trade = 0), asset average [95% block interval], halves:

| Rule | with the all-7 gate | without the gate |
|---|---|---|
| A today: TP P50 / SL P5, R:R >= 1.2 | +0.00 (no trade at all) | +0.00 (no trade at all) |
| B TP P75 / SL P25, R:R >= 1.0 | +0.07 [-0.00, +0.16] | +0.11 [-0.04, +0.27] |
| C TP P75 / SL P25, median on the trade's side | +0.08 [+0.00, +0.16], halves +0.14 / +0.01 | +0.12 [-0.05, +0.30] |
| **D TP P95 / SL P5, R:R >= 1.0** | **+0.18 [+0.04, +0.34], halves +0.20 / +0.17, 6 of 9** | +0.30 [+0.08, +0.60] |
| E TP P75 / SL P5, no minimum | +0.09 [-0.03, +0.21] | -0.01 [-0.29, +0.27] |
| F no TP / SL, hold 21 bars | +0.23 [+0.07, +0.41] | +0.58 [+0.18, +1.04], 9 of 9 |
| always long on the same days | +0.21 [+0.05, +0.37] | +0.56 [+0.08, +1.04] |

By the pre-registered rule **D is recommended** (best of B-E, interval above 0, both halves positive): it trades almost every
gated call (BTC 293 of 317, NVDA 306 of 340, SP500 only 75 of 233), wins 42-76% of trades, and earns per trade NVDA +7.0%,
WTOIL +4.6%, GOLD +2.4%, GOOGL +2.8%, BRK_B +0.75%, BTC -0.02%, SP500 -0.44%, ETH -2.5%. But D is 0.05 per day below simply holding
the call for 21 bars (-0.09 to -0.00) and level with always long on the same days. Also visible: the all-7 gate cuts total return
(holding every active call earns +0.58 per day, the gated ones +0.23), because it removes most trades.

# Test 10: percentiles choosing the entry (run once, 2026-10-07)

Script `percentile_entry_test.py`; every walk-forward day a candidate; P10 / P90 interpolated. Net % per day [95% interval]:

| Entry | exit D (TP P95 / SL P5) | exit S10 (TP P75 / SL P10) | hold 21 bars | trades (shorts), 9 assets |
|---|---|---|---|---|
| E50: long if P50 > 0, short if < 0 | +0.04 [-0.31, +0.44] | -0.39 [-0.73, -0.02] | +0.11 [-0.35, +0.66] | 17,870 (6,374) |
| E25: long if P25 > 0, short if P75 < 0 | +0.00 | +0.01 | +0.01 | 49 (6) |
| E10: long if P10 > 0, short if P90 < 0 | 0 | 0 | 0 | 0 |
| APP: the app's gated calls | +0.18 [+0.04, +0.34] | +0.09 [-0.03, +0.21] | +0.23 [+0.06, +0.41] | 1,949 (129) |
| always long every day | | | +0.90 [+0.17, +1.55] | |

**All three entry rules FAIL** against the app's calls with every exit. P25 / P10-sided entries almost never trigger: the averaged
band is honestly wide (it holds 90% of outcomes), so it is almost never 75% or 90% on one side of today's price. Trading the
median's direction every day loses on BTC, ETH, SP500, GOLD and JPY_USD (its 6,374 shorts are the main drag). A stop at P10 / P90
(S10) is worse than the wide P5 / P95 stop and than no stop.
