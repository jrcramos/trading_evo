# Research

`evo/` holds everything that makes the evolved strategies (and the Retrain's chooser of both kinds, `retrain_pick.py`): the REvo optimiser, the strategy's score and the fair bar, the inputs and the
whole routine in one step (`train_assets.py`). How to run, repeat and extend it: [EVO_STRATEGY_PLAYBOOK.md](../../EVO_STRATEGY_PLAYBOOK.md).

`nn/` holds the network strategies, trained with Adam on the evolution's own rule (the Retrain's network step, `retrain_nn.py`) and the tests of whether they do better than the evolution. Since 2026-12-11 each network only replaces the
evolved strategy's weighted sum: its score goes through the evolved strategy's own rule (flat inside the dead-band, long or short
outside it, `core/evo_strategy.positions`) and Adam climbs the evolution's own objective (the worse of the train and validation fair
scores); nothing predicts returns. Earlier rounds and their results: playbook Log, 2026-12-10 and 2026-12-11.
Needs PyTorch. `python -m scripts.research.nn.nn_adam` (every asset and form, `scores_v4.csv`; `--seed 7 --no-live --out
scores_v4_seed7.csv` for the second seed), then `python -m scripts.research.nn.report_nn`; checks in `tests/test_nn_adam.py`.
Since 2026-12-11 the app's Retrain also trains networks and picks the best of both kinds: `scripts/research/nn/retrain_nn.py`
(EVO_STRATEGY_PLAYBOOK.md, "Retrain from the app"); checks in `tests/test_retrain_nn.py`.

## Rules for every new research script

1. **Train / validation / test years come only from the asset's fixed year permutation:**
   `from core.year_splits import split_years, year_roles`. One fixed seed per asset, verified on every load (`SplitMismatch` if a file
   changed); years newer than the file are train years. Never invent year blocks.
2. Fit on TRAIN years, choose between candidates with VALIDATION years, only check TEST years.
3. Causal features only: everything at a decision bar uses data up to that bar's close.
4. Results are written to `scripts/research/_work/` (git-ignored). A finding that passes on the held-out years is implemented in the app;
   anything else is dropped.
