# REvo (copy)

The evolutionary optimiser that evolves the per-asset trading strategies (`run_evo_until.m` calls `REvo`).
Copied 2026-11-11 from the user's own repository `E:\GitHub\Evolutionary_algorithm` at commit `8921f0a` (2026-11-03), so this
repository can retrain every strategy on its own. Files: `REvo.m` (the optimiser), `REvo_defaults.m` (its options),
`REvo_fd_gradient.m`, `REvo_plot.m`. The full manual, benchmarks and tests stay in the source repository.

Do not edit these files here: change them in the source repository and copy them again, then note the new commit above.
A strategy already in `models/evo` does not depend on this folder; only retraining does.
