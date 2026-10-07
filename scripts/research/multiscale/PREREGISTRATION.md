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

---

# Test 2: blending the means like the TimesFM 70/30 line (pre-registered 2026-10-06, before any blend was computed)

User question: combine the weekly / monthly mean with the daily KNN mean the way the card blends TimesFM (0.70 x KNN mean +
0.30 x TimesFM) and see whether trading improves. On the card that blend and its "conviction multiplier" are display only, so
this asks whether they WOULD help if trades followed them. Script: `blend_test.py`.

**Rows.** The daily ensemble's own walk-forward rows (`<ASSET>_oos_predictions.csv`, 2018-07 to 2026-09; row dated d uses the
close of the bar before d = the anchor) joined to `<ASSET>_multiscale_oos.csv` on the anchor; only rows where the daily, weekly
and monthly predictions all exist (crypto: from its first monthly reading, 2021). Outcome for every arm: the current price
file's close 21 bars after the anchor (`actual_pct`).

**Signals** (21-bar log returns): d = `pred_cum_return` (the daily ensemble's mean path, the quantity the card blends);
w = ln(1 + wk_mean_pct / 100); m = ln(1 + mo_mean_pct / 100). Blends, weights fixed now, raw returns as on the card:
- **B1 (primary) = 0.70 d + 0.15 w + 0.15 m** (the card's 70/30 split, the 30% shared by weekly and monthly)
- B2 = (d + w + m) / 3; Bw = 0.70 d + 0.30 w; Bm = 0.70 d + 0.30 m (diagnostics: which part helps)
- Reference only: T = 0.70 d + 0.30 ln(1 + tfm_ret_pct / 100), the card's actual TimesFM blend, on the rows that have a TimesFM
  walk-forward reading (every 2-3 bars, `<ASSET>_timesfm_oos.csv`).

**Trades.** Every row is one 21-bar trade from the anchor close (all rows = the average over the 21 non-overlapping phases).
Net return % = direction x actual_pct - `core.trade_costs.round_trip_pct` (0.16% round trip; funding on longs only, per asset
class, for the calendar days held). Rules: **LS** long if signal > 0, short if < 0; **LF** long if > 0, else flat (0).
App-like uses on the days the app's ensemble is active (`active_dir` != 0): **C** take the active call only when sign(B1)
agrees, else flat; **M** TimesFM-style size, 1.15 when sign(B1) agrees with the call, 0.70 when it conflicts.
Benchmarks: always long; the daily mean alone (sign(d)), i.e. the blend with weight 1 on d.

**Pass rules** (asset-average over the nine assets, 95% paired moving-block bootstrap with 63-row blocks, 2,000 draws):
- **H1 (primary)**: B1-LS mean net return per trade minus daily-alone-LS > 0 with the interval above 0, positive in both
  halves of each asset's rows (asset-average), and positive on at least 6 of 9 assets.
- H2: same for B1-LF vs daily-alone-LF.
- H3: C vs taking every active call (same rule).
- H4: M vs unit size, judged on net return per unit of average position size (so a bigger position alone cannot pass).
Only H1 answers "does blending the means improve the trades". A pass is NOT a claim of beating buy-and-hold; always long is
reported next to every arm. Diagnostics (B2, Bw, Bm) and the TimesFM reference get the same numbers but no verdict.

---

# Test 3: head-to-head accuracy, weekly / monthly vs the daily KNN (written 2026-10-06, before it was run)

User question: how accurate are the weekly and monthly KNN's predictions compared with the daily KNN alone. Script
`accuracy_vs_daily.py`. Same rows as Test 2 (the daily ensemble's walk-forward days where all three predictions exist;
outcome = the current price file's close 21 bars after the anchor). The daily walk-forward saved only the 21-bar endpoint, so
everything is scored at day 21.

Predictions compared: daily vote (`raw_dir`, the app's LONG / SHORT before the gates), daily mean path (`pred_cum_return`),
the app's active calls (`active_dir` != 0, scored on the days it is active), weekly mean / median, monthly mean / median;
always long as the baseline. Metrics per asset: **direction accuracy** (primary), AUC and Spearman correlation of the predicted
21-bar return with the realised one, mean absolute error of the predicted return in % points next to the error of predicting
0% (a forecast whose error is above that adds noise, not information).

Verdict rule: weekly (or monthly) mean is "more accurate than the daily KNN" only if the asset-average paired difference in
direction accuracy versus the daily vote is > 0 with the 95% block-bootstrap interval (63-row blocks) above 0 and positive in
both halves; same rule for "smaller error" with mean absolute error versus the daily mean path. Otherwise: not more accurate.

---

# Test 4: let each asset's past accuracy pick its timescale; are the weekly / monthly bands usable? (written 2026-10-06, before it was run)

User proposal: accuracy should decide, per asset, which KNN it relies on (more, or 100%), and calls decided by the weekly /
monthly KNN need their own P5 / P25 / P50 / P75 / P95. The Test 3 table cannot be used to choose: it was measured on the very
days it would score (in-sample). Here the choice on day t uses only rows whose 21-bar outcome was known before t (rows up to
t - 21), expanding from the start of each asset's rows. Script `timescale_select_test.py`. Same rows as Tests 2-3.

**Candidates:** daily vote (`raw_dir`), weekly mean sign, monthly mean sign. Scoring starts after 252 resolved rows per asset
(every strategy is scored on the same post-burn-in rows).
- **S1 (primary, "100%")**: each day use the candidate with the highest past accuracy (ties -> daily).
- **S2 ("rely more")**: accuracy-weighted vote, weight = max(past accuracy - 50%, 0) per candidate; all zero -> daily vote.
- S3 (reference): S1 with always-long added to the menu.

**Pass rule (S1, and separately S2):** asset-average direction accuracy minus the daily vote's > 0 with the 95% paired block
interval (63 rows) above 0, positive in both halves, at least 6 of 9 assets better, AND long/short net return per 21-bar trade
(app costs, as Test 2) above the daily vote's (point estimate). Always long is reported next to it.

**Bands (4b).** Weekly / monthly P5 / P25 / P75 / P95 at day 21 (the median is P50), over each scale's full walk-forward.
Usable as a stop / range source only if calibrated like the MoE rule P3: the 90% band holds 87-93% of outcomes and the 50%
band 45-55%, asset-average, in both halves; AND their average quantile (pinball) loss at 5/25/50/75/95% is no worse than a plain
volatility band on the same rows (zero-centred normal, sigma = trailing 63-bar std of daily log returns x sqrt(21); the MoE
range itself scored the same as such a volatility model, so this stands in for it).

---

# Test 5: 2- to 6-bar stride KNNs and their agreement (written 2026-10-06, before any of them was built)

User request: scrap the monthly KNN; add KNNs on 2-, 3-, 4-, 5- and 6-day bars; they all have to agree on the direction, or be
combined. Engine `matlab_engine/stride_knn.m`, walk-forward `stride_walkforward.m`, test `stride_test.py`.

**Stride KNN (k = 2, 3, 4, 5, 6 bars), fixed now:** sample every k-th daily close counting back from the forecast bar (so the
last point is that bar's real close, no unfinished bar); query = the last 14 such closes (13 stride returns, a lookback of
26-78 bars); candidates = every past daily bar i with the same 14 stride closes before it and its full 21-bar outcome finished
on or before the forecast bar; distance 1 - Pearson correlation of the z-normalised log closes; the 20 nearest whose end bars
are at least 21 bars apart (greedy by distance, so one episode cannot fill the list); weights 1 / distance; outcome = the
analog's next 21 DAILY log returns (no spline needed) scaled by sigma(query) / sigma(analog) of the 13 stride returns,
clipped to [0.2, 5]; weighted mean, median and 5 / 25 / 75 / 95% paths. At least 504 candidates, else unavailable. Full price
history. The weekly KNN stays as it is; the monthly KNN leaves the app.

**Rows.** The daily ensemble's walk-forward days (2018-07 to 2026-09) where the daily vote, the weekly mean and all five stride
means exist; outcome = the current price file's close 21 bars after the anchor; costs as Test 2.

**Voices (7):** daily vote (`raw_dir`), weekly mean, 2/3/4/5/6-bar stride means (sign of each).
- **E1 (primary, "they all have to agree")**: trade the common direction only on days when all 7 agree, otherwise stay flat.
  PASS only if, asset-average, its accuracy on those days minus the daily vote's accuracy on all days > 0 with the 95% block
  interval above 0 and positive in both halves, AND on those same days it beats always long (accuracy and net % per trade,
  point estimates), AND its net % per traded day beats the daily vote's net % per trade.
- **E2 ("assemble")**: majority of the 7 signs on every day vs the daily vote: accuracy difference > 0 with the interval above
  0, both halves, at least 6 of 9 assets, and net % per trade above the daily vote's.
- E3 (diagnostic): sign of the average of the predicted 21-bar returns (daily mean, weekly mean, five stride means).
- Reported for each stride KNN alone: accuracy vs always long and vs the daily vote; 90% / 50% band coverage.

---

# Test 6: the fan as the average of the KNNs (written 2026-10-06, before it was computed)

User decision: the forecast fan's mean, median and P5 / P25 / P75 / P95 become, bar by bar, the AVERAGE of the corresponding
line of each KNN (daily ensemble with its own analog band, weekly, 2- to 6-bar), so each analog only shapes its own KNN's
lines. This is implemented as the user asked (switch `timescale_fan_enabled`, default on); this test only states what the
past says about it. Script `fan_average_test.py`; rows = each asset's stride walk-forward days where the weekly and all five
stride KNNs exist (the daily ensemble's band was never saved historically, so the band part uses the other six KNNs; the
daily mean IS saved and joins the mean part on its 2018+ days).

Reported at day 21, per asset and asset-averaged:
- band: 90% / 50% coverage and mean pinball loss (5/25/50/75/95%) of the averaged 6-KNN band, next to a plain volatility band
  (as Test 4b; it stands in for the mixture-of-experts range, which scored the same as such a band) and to each KNN's own band;
- mean: direction accuracy and mean absolute error of the averaged mean (7 KNNs on the daily walk-forward days) vs the daily mean.

Recommendation rule fixed now: if the averaged band's 90% coverage is below 85% (asset average) or its pinball loss is more
than 10% worse than the volatility band, I recommend switching the stop-loss band back to the mixture-of-experts range
(`timescale_fan_enabled: false`); otherwise the averaged fan stays as the user chose.

---

# Test 7: the app's calls gated by all seven KNNs agreeing (written 2026-10-06, before it was computed)

User request: the LONG / SHORT call should depend on the agreement of all KNNs. Test 5 compared "all seven agree" with the RAW
daily vote; the app trades its ACTIVE calls (after the confidence / coherence thresholds), so this compares against those.
Script `agreement_gate_test.py`, same rows as Test 5. Gate G: take an active call only when the weekly and all five stride KNNs
point the same way as it (all seven agree); otherwise no trade.

Reported per asset and asset-averaged (paired 63-row block bootstrap): accuracy and net % per trade (app costs) of the active
calls with and without G, the share of active calls G keeps, and always long on the days G trades. "G improves the app's calls"
only if accuracy on G's trades minus accuracy on all active calls > 0 with the interval above 0, AND net % per trade on G's
trades > net % per trade of all active calls (point estimate). Whatever the result, the gate is built as the user asked, with a
switch; the result decides what I recommend for its default.

---

# Test 8: per-KNN weights for the fan's mean / median / band, learned per asset (written 2026-10-07, before it was run)

User question: does weighting the KNNs differently (instead of the equal-weight average the app uses) change per-asset trade
success and accuracy? Weights picked from a results table would be in-sample, so every asset learns its weights WALK-FORWARD:
on day t only rows whose 21-bar outcome was known before t count (expanding window, 252 resolved rows burn-in, equal weights
before; every scheme is scored on the same post-burn-in rows). Script `knn_weights_test.py`; rows as Test 5 (2018+, crypto 2019).

KNNs: mean and median from 7 (daily ensemble, weekly, 2- to 6-bar); the daily ensemble saved only its mean, so its mean stands in
for its median; the band P5 / P25 / P75 / P95 from the 6 slower KNNs (the daily band was never saved). All at day 21, in %.
Schemes, fixed now:
- **EQ** equal weights (the app today);
- **INV** weight of each KNN = 1 / its past mean absolute error (mean and median lines) and 1 / its past mean pinball loss over
  5 / 25 / 50 / 75 / 95% (band lines), normalised;
- **BEST** 100% on the KNN with the lowest past error (separately for the centre lines and the band).

Measures per asset: direction accuracy of the combined mean; 90% band coverage and mean pinball loss of the combined band; and
**trade success** of the app's active calls (`active_dir` != 0): take-profit = combined median, stop = combined P5 (long) /
P95 (short), trade only if both are on the right side of the entry and risk:reward >= 1.2 (the app's minimum), then walk the
real daily closes for 21 bars (take-profit / stop on the first close beyond it, else exit at bar 21), net of the app's 21-bar
costs; also the same for the gated calls (all seven agree).

**Primary (H8)**: INV vs EQ, net % per row (flat rows = 0) on the active calls, asset average: > 0 with the 95% paired block
interval (63 rows) above 0, positive in both halves, better on at least 6 of 9 assets. Same rule reported for BEST vs EQ, and
for accuracy, pinball and win rate (no separate verdicts). If neither passes, equal weights stay.

---

# Test 9: take-profit / stop rules built on the averaged fan, so that trades can happen (written 2026-10-07, before it was run)

User decision: keep the averaged fan (mean and percentiles of the 7 KNNs) and rethink the gates so trades are possible. Test 8 showed
the blocker is the take-profit / stop rule (take-profit = fan median, at least 1%; stop = fan P5; minimum risk:reward 1:1.2):
0.0% of the app's active calls pass it. TimesFM is not a general gate (its contrarian veto is off; it only matters through the
per-asset policy of SP500 / GOOGL / BRK_B, not simulated here: its walk-forward readings exist only every 2-3 bars) and the mixture
of experts is not in the fan. Script `bracket_rules_test.py`; rows as Test 5; levels from the averaged fan at day 21 (median: 7 KNNs,
the daily one's mean standing in for its median; band: the 6 slower KNNs, the daily band was never saved).

Trades: the app's active calls (`active_dir` != 0) that pass the all-7 agreement gate (the configured default; the same rules without
the gate are reported too). Walk the real daily closes for 21 bars: exit at the first close beyond the take-profit or the stop,
else at bar 21; net of the app's 21-bar costs. Take-profit and stop keep the app's 1% minimum distance. Rules fixed now:
- **A** today: TP = P50, SL = P5 (long; mirror for short), trade only if risk:reward >= 1.2
- **B** TP = P75, SL = P25, trade only if risk:reward >= 1.0
- **C** TP = P75, SL = P25, no risk:reward minimum, but the fan median must lie on the trade's side (direction consistency)
- **D** TP = P95, SL = P5, trade only if risk:reward >= 1.0
- **E** TP = P75, SL = P5, no risk:reward minimum (frequent small wins, rare large losses)
- **F** reference: no take-profit / stop, hold 21 bars (and always long on the same days)

Choice: among B-E, the rule with the highest asset-average net % per active day (no trade = 0) is recommended ONLY if that
number is > 0 with the 95% paired block interval (63 rows) above 0 and positive in both halves; otherwise none is recommended
and I say so. Reported next to it: trades per asset, win rate, net % per trade, F and always long on the same days.

---

# Test 10: let the averaged fan's percentiles choose the entry (long / short / none) and the stop (written 2026-10-07, before it was run)

User question: do the other percentiles (P25, P50, P75, P90) help choose when to enter long or short and where the stop goes?
Script `percentile_entry_test.py`, rows and averaged levels as Test 9 (P10 / P90 are not stored historically; they are
interpolated linearly between P5 and P25, and P75 and P95, and labelled as such). Every walk-forward day is a candidate (not only
the app's calls). Entry rules, fixed now:
- **E50**: long if the fan's P50 > 0, short if P50 < 0 (the median's direction)
- **E25**: long only if P25 > 0 (at least 75% of the averaged fan above the entry), short only if P75 < 0; otherwise no trade
- **E10**: long only if P10 > 0, short only if P90 < 0 (90% of the fan on one side)
- **APP**: the app's active calls through the all-7 gate (today's setting), for comparison
Exits for each: **D** (take-profit P95 / stop P5 for longs, mirrored for shorts, risk:reward >= 1.0; Test 9's pick), **S10** (take-profit
P75 / stop P10 for longs, mirror for shorts, no minimum), and **H** hold 21 bars. Costs and 1% floors as Test 9.

Pass rule: an entry rule "helps" only if its net % per day (no trade = 0), asset average, beats APP with the same exit by more
than 0 with the 95% paired block interval above 0 and positive in both halves; reported next to always long.
