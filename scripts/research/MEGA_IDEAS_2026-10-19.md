# 10,000+ idea study on the live trade stream (pre-registered 2026-10-19, before any result)

## Literature basis
- Sullivan, Timmermann & White (1999, J. Finance): 7,846 technical rules (filters, moving averages, support/resistance, channel breakouts,
  on-balance volume) with a data-snooping correction. Our families 1-5 follow their universe; parameters are their style of grid.
- Brock, Lakonishok & LeBaron (1992): moving-average and trading-range-break rules.
- Kakushadze (2016), "101 Formulaic Alphas" (arXiv 1601.00991): price/volume formulas; we use time-series versions of the single-asset ones.
- Momentum (Moskowitz-Ooi-Pedersen 2012), RSI/Bollinger/stochastic/MACD oscillators, volatility and drawdown states, calendar effects,
  and the macro panel already in the app (VIX, curve, credit, dollar, oil, NFCI, ...).
- Multiple testing: Harvey, Liu & Zhu (2016, RFS: t > 3.0), Bajgrowicz & Scaillet (2012, JFE: false discovery rate and persistence;
  "an investor would never have been able to select ex ante the future best-performing rules").

## Stream and score
Live stream = 8D direction, unconfirmed shorts flat (agreement gate). 1,254 rows (9 assets, every 21st day, 2016-2026).
Each idea turns a causal signal at the entry close into a change of the stream (veto to flat, require agreement, or flip a short to long).
Score per idea: change in 21-day P&L per row; t-statistic over 21-day calendar blocks (blocks with no change count as zero).

## Pre-registered decision rule
1. Discovery = 2016-2020 rows. One-sided p from the block t; Benjamini-Hochberg across ALL ideas at q = 0.10.
2. Confirmation = 2021-2026 rows: the idea's change must be > 0 with one-sided block-t p < 0.05.
3. At least 20 changed trades in each half.
Only ideas meeting 1-3 are candidates for the app; they also have to make sense as a live card rule.
Placebos: every idea gets a twin whose signal is circularly shifted in time by a random 1-5 years within its asset (same activation rate
and autocorrelation, timing destroyed). The same pipeline runs on the placebos; if placebos pass about as often as real ideas, the passes are noise.
Persistence check (Bajgrowicz-Scaillet): rank correlation of discovery vs confirmation scores, real vs placebo.

## Results (run the same day, after the rule above was written)

14,967 ideas (2,415 directional signals x 5 modes + 482 flags x 6 modes) and 14,967 placebo twins.

| | Real | Placebo (time-shifted) |
|---|---|---|
| Pass discovery (BH q=0.10, 2016-2020) | 0 | 0 |
| Confirmed in 2021-2026 | 0 | 0 |
| Full-sample t > 3.0 (Harvey-Liu-Zhu), >=20 changes per half | 0 | 0 |
| Highest discovery t | 2.06 | 2.36 |
| Top 100 by discovery t that stayed positive in 2021-2026 | 23% | 28% |
| Rank correlation discovery vs confirmation | 0.73 | 0.75 |

Real ideas did no better than placebos on any line. The high discovery/confirmation correlation is structural (removing trades from a stream
that is mostly profitable longs costs P&L in both halves), and the placebos show it too. The best discovery ideas were S&P 500 trend vetoes on
shorts (t about 2.0 in 2016-2020); most turned negative in 2021-2026 and the rest were small and not significant (t at most 1.1). Verdict: nothing to implement; the live stream is not improved by
any single technical, calendar, macro or cross-asset filter in this universe.
Outputs: scripts/research/_work/mega_ideas_real.csv, mega_ideas_placebo.csv, mega_ideas_console.txt (git-ignored).
