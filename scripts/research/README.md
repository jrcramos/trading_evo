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

Notes
* `export_features.m` only reads `matlab_engine/data/<ASSET>_1d.csv`; it never opens a parpool.
* `GARCH_Proxy_Vol` is the only non-causal feature in `make_inputs.m` (fitted on the full series); the scripts exclude it.
* `extra_panel.py` and `market_context.py` need network access (yfinance, FRED, Binance, alternative.me, DefiLlama).
