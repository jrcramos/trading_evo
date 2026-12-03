# Research

`evo/` holds everything that makes the evolved strategies: the REvo optimiser, the strategy's score and the fair bar, the inputs and the
whole routine in one step (`train_assets.py`). How to run, repeat and extend it: [EVO_STRATEGY_PLAYBOOK.md](../../EVO_STRATEGY_PLAYBOOK.md).

## Rules for every new research script

1. **Train / validation / test years come only from the asset's fixed year permutation:**
   `from core.year_splits import split_years, year_roles`. One fixed seed per asset, verified on every load (`SplitMismatch` if a file
   changed); years newer than the file are train years. Never invent year blocks.
2. Fit on TRAIN years, choose between candidates with VALIDATION years, only check TEST years.
3. Causal features only: everything at a decision bar uses data up to that bar's close.
4. Results are written to `scripts/research/_work/` (git-ignored). A finding that passes on the held-out years is implemented in the app;
   anything else is dropped.
