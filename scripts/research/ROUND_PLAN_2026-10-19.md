# Round plan 2026-10-19: 15 new ideas on the live trade stream

Stream under test: 8D direction, a SHORT stands only if S-Map and the analog median agree (else flat); 1,254 rows, 2016-2026, 9 assets, 21-day trades.
Rule for every idea: a veto or gate changes the stream; score = change in mean P&L per row (all 1,254 rows), 21-day block-bootstrap 95% CI, and the
change in each half (2016-2020 / 2021-2026). PASS = both halves positive and CI lower bound above zero. PROMISING = both halves positive, CI includes zero.
Only PASS is applied. Thresholds are fixed a priori or from pre-2016 data pooled over assets; nothing is tuned on 2016+.

| # | Idea | Source | Rule |
|---|------|--------|------|
| 1 | Overnight-pop veto | overnight drift / intraday reversal (Cliff-Cooper-Gulen; CEPR DP14462) | no LONG when the last bar's open gapped up more than 1 sigma over the previous close |
| 2 | Overnight-drift confirmation | same | no SHORT when the 21-day sum of overnight returns is positive |
| 3 | Yang-Zhang vol ratio | range-based estimators (Yang-Zhang 2000) | flat when YZ21 / close-close21 is above the pre-2016 80th percentile |
| 4 | Time-series momentum | Moskowitz-Ooi-Pedersen 2012 | no SHORT when the 12-1 month return is positive |
| 5 | Realized skewness | Amaya et al. | no SHORT when 63-day realized skewness is below the pre-2016 20th percentile (negative skew precedes higher returns) |
| 6 | Two-state regime model | HMM regime gating | no SHORT unless the causal 2-state Gaussian mixture (refit yearly) says bear |
| 7 | Turn of the month | calendar anomalies | no SHORT in the last 2 / first 3 trading days of the month |
| 8 | Half-year seasonality | Halloween effect | no SHORT from November to April |
| 9 | Entry weekday | day-of-week effects | flat on the weekday with the worst pre-2016 S-Map accuracy |
| 10 | Holding horizon | horizon choice | compare P&L per day held for 10 / 15 / 21 / 30 / 42 days |
| 11 | Walk-forward correctness model | selective classification | logistic on the confidence scores, trained on past trades only; flat in the bottom 20% of predicted P(correct) |
| 12 | Cross-asset breadth | breadth regime | no SHORT when more than half of the nine assets are above their 200-day average |
| 13 | Volatility of volatility | vol-of-vol regimes | flat when vol-of-vol is above the pre-2016 80th percentile |
| 14 | Variance risk premium | VRP predicts returns | equity assets only: no SHORT when VIX minus realized vol is above the pre-2016 median |
| 15 | Neighbour recency | analog staleness | flat when none of the 15 neighbours come from the last 5 years |

## Results (same day; script outputs not stored in the repo, rules above are exact)

Live stream: 1,159 trades, mean P&L +2.36% per row. dP&L/row = change in mean 21-day P&L over all 1,254 rows (positive = better).

| # | Result | dP&L/row (95% CI) | Verdict |
|---|--------|-------------------|---------|
| 1 | 25 longs removed, they earned +1.06% | -0.021% [-0.097, +0.043] | fail |
| 2 | 59 shorts removed, they earned +2.10% | -0.099% [-0.260, +0.057] | fail |
| 3 | 192 trades flat, they earned +1.57% | -0.241% [-0.549, +0.038] | fail |
| 4 | 66 shorts removed, they earned +3.15% | -0.166% [-0.299, -0.037] | fail |
| 5 | 31 shorts removed, they lost -1.23% | +0.031% [-0.074, +0.133] | fail (21-26 only) |
| 6 | 43 shorts removed, they earned +3.32% | -0.114% [-0.217, -0.019] | fail |
| 7 | 21 shorts removed, they lost -2.17% | +0.036% [-0.101, +0.194] | PROMISING (too few trades, CI includes 0) |
| 8 | 55 shorts removed, they earned +0.09% | -0.004% [-0.226, +0.211] | fail |
| 9 | 178 trades flat on the worst pre-2016 weekday | -0.338% [-0.546, -0.156] | fail |
| 10 | hold 10/15/21/30/42 days: +0.119 / +0.125 / +0.122 / +0.115 / +0.106 % per day held | | keep 21 |
| 11 | walk-forward correctness model drops bottom 20% (229 trades, earned +3.29%) | -0.602% [-0.958, -0.237] | fail |
| 12 | 78 shorts removed, they earned +1.25% | -0.078% [-0.247, +0.097] | fail |
| 13 | 286 trades flat, they earned +4.20% | -0.957% [-1.417, -0.537] | fail |
| 14 | 1 trade affected (VRP threshold barely binds) | +0.003% | no effect |
| 15 | 72 trades flat, they earned +0.31% | -0.018% [-0.101, +0.065] | fail |

Learned mid-trade exit (ridge and gradient boosting, trained on every day/direction of the history, applied at day 5 and 10): -0.15% and -0.04% per trade,
CIs include 0, worse in both halves; it closes trades that would have recovered. Dropped.
