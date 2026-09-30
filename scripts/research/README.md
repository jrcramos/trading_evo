# Accuracy study scripts (2026-09-30)

These scripts produced the numbers in the "Update (2026-09-30)" section of `ASSET_OPTIMIZATION_PLAYBOOK.md`. They are
research tools, not part of the app. All outputs go to `scripts/research/_work/` (git-ignored).

Protocol, shared by all of them: causal features only; feature selection uses data before the test period; each analog
search only sees bars whose 21-day outcome was already known; accuracy is scored on non-overlapping 21-day trades and always
compared with "always long" (and, where relevant, a direction-blind caller).

| Order | Script | Question it answers |
|---|---|---|
| 1 | `lb_sweep.py [ASSET...]` | Does any lookback (14-256d) make raw price-shape analogs beat a coin flip? (No.) |
| 2 | `export_features.m` (MATLAB, no parpool) | Exports the 214 `make_inputs` indicators per asset to `_work/feat/`. |
| 3 | `feat_sweep.py [ASSET...]` | Indicator-window analogs: does a longer window (e.g. 128d, sparsely sampled) or more indicators help? (No.) |
| 4 | `ens_pred.py`, then `gate.py` | 30-member KNN ensemble: does agreement between members predict accuracy? (Mostly not.) |
| 5 | `gbm2.py` | Pooled gradient boosting on price indicators vs market context (AUC 0.50 vs 0.54). Needs `core/market_context.py`'s cache: `python -m core.market_context`. |
| 6 | `extra_panel.py`, then `extra_test.py` | Asset-specific data (funding, real yields, rate differentials, relative strength), paired A/B against the shipped `core/regime_model.py` with block-bootstrap CIs. (No reliable gain.) |

| 7 | `improve_test.py` | Three ideas paired against the shipped model: vol-scaled time-series momentum, asset-class-specific reactions, logistic+GBM average. (All neutral or worse.) |
| 8 | `outcomes.py` | Does the market-context filter improve Sharpe / drawdown vs buy-and-hold? (Sharpe no better; drawdown falls only in proportion to lower exposure.) |

| 9 | `knn_grid.py`, then `grid_eval.py` | Broad KNN grid (input x Pearson/Spearman x mean/median/weighted/vote x K x gating) with design/holdout split, plus a leaky positive control. (No honest config beats always-long; the leaky control shows 77-97%.) |
| 10 | `oracle_test.py` | How much does choosing indicators on the scored history inflate accuracy, and does the BTC 10-feature foundation reach the claimed ~80%? (Inflates the top tier by ~9 points; foundation scores 51%.) |

| 11 | `exp_common.py` | Shared harness for ideas 1-6: walk-forward with any feature list, paired AUC test with block bootstrap, and the fixed acceptance rule (dAUC >= +0.004, CI excludes 0, positive in both halves). |
| 12 | `idea1_panel.py`, `idea1_test.py` | Idea 1: full-history credit spread, Fed liquidity, claims, stress, policy uncertainty, CFTC positioning. (Rejected.) |
| 13 | `idea2_test.py` | Idea 2: fitted stack of KNN statistics + context. (Rejected.) |
| 14 | `idea3_test.py` | Idea 3: cross-sectional ranking of the 9 assets. (Rejected: hit-rate lift negative.) |
| 15 | `idea4_test.py`, `idea4b_test.py` | Idea 4: volatility-sized take-profit/stop brackets; direct bracket-outcome model. (Not adopted; asymmetric bracket is a lead for the forward ledger.) |
| 16 | `idea5_test.py` | Idea 5: multi-horizon training. (Rejected.) |
| 17 | `idea6_test.py` | Idea 6: predicted move size as a filter. (Rejected.) |

Notes
* Alignment: `make_inputs` feature row `r` describes bar `valid_idx(r)` (the last bar `N` never gets a row). The scripts
  here map row `r` to bar `off + r` with `off = bars - rows`, which is one bar later than the truth (`off + r - 1`). Labels
  therefore start one bar after the feature bar: nothing leaks and the conclusions are unaffected, but do not compare
  these scripts' dates one-for-one with the engine's exported dates.
* `export_features.m` only reads `matlab_engine/data/<ASSET>_1d.csv`; it never opens a parpool.
* `GARCH_Proxy_Vol` is the only non-causal feature in `make_inputs.m` (fitted on the full series); the scripts exclude it.
* `extra_panel.py` and `market_context.py` need network access (yfinance, FRED, Binance, alternative.me, DefiLlama).
