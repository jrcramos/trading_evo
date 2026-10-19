# Research

**Full reset on 2026-10-19 (user decision).** Every earlier research script, result and finding was deleted, because they were made on
year blocks of their own (for example 2016-2020 vs 2021-2026) instead of the user's fixed per-asset year permutations. Do not restore,
copy or quote them (they remain only in git history, and must not be used as evidence). New research starts from zero.

Production code that used to live here was moved first, unchanged:
- the honest walk-forward refresh run by every Scenario 2 -> `core/honest_refresh.py`
- the global network training (`build_universe.py`, `train_eval.py`, `train_final.py`) -> `scripts/training/global_nn/`

## Rules for every new research script

1. **Train / validation / test years come only from the asset's picked year permutation:**
   `from core.year_splits import split_years, year_roles`. One fixed seed per asset, the same 10 permutations forever, verified on
   every load (`SplitMismatch` if a file changed); years newer than the file are train years. Never invent year blocks.
2. Fit or pick on TRAIN years, choose between candidates with VALIDATION years, report TEST years; a candidate is chosen by the lowest
   combined error, as in the app (see README "How every model is trained" and "The year permutations NEVER change").
3. Causal features only: everything at a decision bar uses data up to that bar's close; an analog search sees only bars whose 21-day
   outcome is already known.
4. Results are written to `scripts/research/_work/` (git-ignored). A finding that passes is implemented in the app; anything else is dropped.
