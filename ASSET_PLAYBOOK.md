# Adding or removing an asset

The web app's **+ Add Asset** button (and `DELETE /api/assets/<ID>`) only edits `config/assets.json`. Most of the app reads that registry,
but a handful of places list assets by hand, and a trained model (the mixture of experts) has the asset list built into it. This page is the
complete checklist; `scripts/asset_check.py` checks every item of it for you.

```
python scripts/asset_check.py WTOIL             # is WTOIL fully registered? (lists what is missing)
python scripts/asset_check.py MSTR --removed    # is MSTR gone everywhere? (lists what is left)
```

Run it before you start (to see the work) and at the end (it must say `OK`, apart from the MoE retrain if you have not run it yet).
It only reads files: no network, no MATLAB, nothing posted to Discord.

## What follows the registry by itself

No edit needed: the daily pipeline and the scheduler (every `enabled` asset), the data refresh, the Market Matrix, the Forecast /
Backtest / Optimization asset dropdowns, the journal filter, the Trade Brain portfolio, the backup manager.

## Hand-maintained places (what the checker looks at)

| Where | What it is for | Needed? |
|---|---|---|
| `config/assets.json` | the registry (ID, Yahoo symbol, category, default leverage) | required |
| `matlab_engine/data/<ID>_1d.csv` | price history (written by the first data refresh) | required |
| `matlab_engine/data/<ID>_knn_model.mat` | the asset's KNN ensemble (written by Scenario 2) | required |
| `core/timesfm_backtest.py` `ASSETS` | TimesFM backtest, meta model, regime model, research refresh | automatic: read from `config/assets.json` (`core/app_settings.py`) since 2026-10-23 |
| `core/gate_tuner.py` `ASSETS` | Scenario 2 gate file (all-assets runs) | automatic: read from `config/assets.json` since 2026-10-23 |
| `core/trade_costs.py` `NON_CRYPTO_FUNDING_PCT` | daily funding for a held LONG (crypto uses the settings rate instead) | required unless crypto |
| `core/risk_limits.py` `CLUSTERS` | correlated group for the max-2-per-direction rule | recommended |
| `core/portfolio_analytics.py` `BENCHMARK_CONFIGS` | benchmark chip on the portfolio chart | optional |
| `core/moe_data.py` `ASSETS` | the mixture-of-experts range card; **changing it requires a MoE retrain** | required: every asset is in the MoE (user rule, 2026-10-27) |
| `web/index.html` static selects `studio-asset-select`, `sb-asset-select`, `cfg-backup-asset`, `perf-asset-filter` | Studio, scoreboard, per-asset backup, performance filter | optional |
| `web/js/app/` `equityTickers`, default benchmark set (the "Native Tuned" badge follows `config/assets.json` since 2026-10-23) | Equities preset, default chips | optional |
| `matlab_engine/make_inputs.m`, `rebuild_ensemble.m` | asset-specific feature branches (`strcmp(asset_name, '<ID>')`), e.g. the macro-feature rules for GOLD / SP500 | only if the asset needs special features |

The mixture of experts stores the asset list it was trained on (`models/moe/meta.json` → `meta.assets`). If that list differs from
`core/moe_data.py`, the app refuses the model and shows the KNN band instead of serving shifted numbers, so a list change is safe but the
range card stays on the KNN band until you retrain.

## Add an asset

1. **Web app → + Add Asset.** ID (short, upper case, e.g. `WTOIL`), Yahoo symbol (`CL=F`), category, default leverage. This writes the
   registry and starts the background feature screening / threshold calibration.
2. **Code lists** (one line each): `core/trade_costs.py` funding (skip for crypto); (`core/timesfm_backtest.py` and `core/gate_tuner.py` follow the registry since 2026-10-23);
   `core/risk_limits.py` group; optionally `core/portfolio_analytics.py` benchmark, the four static `<select>`s in `web/index.html` and the
   `app.js` lists above.
3. **Web app → run Scenario 2 for the asset** (full reset). It fetches the prices, builds `<ID>_knn_model.mat`, the honest validation and the
   policy. One MATLAB job at a time. The first Full Reset also generates the asset's 10 fixed train / validation / test year permutations from
   its own years (`matlab_engine/data/<ID>_year_splits.json`), trains once per permutation and keeps the one with the lowest validation + test
   direction error; it is used for every later training of the asset and is never re-drawn (README: "How every model is trained").
   The permutations and the pick are FIXED FOREVER: one seed per asset (`core/year_splits.py` `seed_for`), verified on every load
   (`SplitMismatch` if the file changed); years after the file are train years. Commit `<ID>_year_splits.json` and add the asset's pick to
   `PICKED` in `tests/test_year_splits_fixed.py`.
4. **Next normal run** (Scenario 1, or the daily auto-run) refits the meta and regime models with the new asset (research refresh).
5. **The MoE range: every new asset joins it (user rule, 2026-10-27).** Append the ID at the end of `core/moe_data.py` `ASSETS`; add it
   to `NO_VOLUME` too if its `Volume` column is not traded volume (indices, FX). Then **ask the user to run the MoE retrain**:
   `python -m core.moe_train` (2-6 hours on the GPU: 155 minutes for 13 assets on 2026-10-26 at night, 216 minutes for 14 on
   2026-10-27 by day with the CPU throttled to 1.7 GHz, 350 minutes for 21 on 2026-11-22; no Full Reset while it runs, the GPU is busy; `--report-only` rewrites only the evidence report in about 5 minutes). Until it has run, the app refuses the old model
   and every asset's range card shows the KNN band. Afterwards commit `models/moe/meta.json`, `models/moe/nets.pt` and
   `matlab_engine/data/moe_report.json`.
6. `python scripts/asset_check.py <ID>` → all REQUIRED lines `yes` (the MoE line stays `no` until the retrain has run). Then `python -m pytest tests -q`.
7. README: the asset line under *Quick start*.
8. **Optional: an evolved strategy for the trade module.** After the Full Reset of step 3: `python -m scripts.research.evo.train_assets --groups-test <ID>` (which extra input groups it uses, then the candidates), then `--export-choice <ID>` (`EVO_STRATEGY_PLAYBOOK.md`, "A new asset"). Commit `models/evo/<ID>.json` and `models/evo/input_groups.json`; the asset then appears under Settings → "Who trades each asset".

## Remove an asset

Nothing here should be done while a trade on the asset is open: close it first (journal → manual close).

1. **Back up first.** Zip into `backups/` (git-ignored): `journal/trade_journal.db`, `.json`, `.txt`, `journal/forward_ledger.csv`,
   `config/assets.json`, `config/jobs_state.json`, `data_cache/_full_refresh.json`, and every `matlab_engine/data/<ID>_*` and
   `data_cache/<ID>_*` file. Check the zip opens (`zipfile.testzip()`).
2. **Registry:** web app delete, or `DELETE /api/assets/<ID>`, or remove the entry from `config/assets.json`.
3. **History (only if you want it gone, it changes your stats and equity curve):** delete the asset's rows from the journal database
   (`delete from signals where asset_id='<ID>'`), its records in `trade_journal.json` (legacy migration source), its `[LOGGED ...]` card
   entries in `trade_journal.txt`, and its rows in `forward_ledger.csv`. Other assets' stored readings may name it as a past analog; that
   is a record of what the model said and stays.
4. **Files:** `git rm` the tracked `matlab_engine/data/<ID>_*` and `data_cache/<ID>_*` files, delete the untracked ones (`.mat` models,
   search results). They are in the zip.
5. **State:** drop the asset's results from `config/jobs_state.json` (`recent_jobs[*].results`) and its key from `data_cache/_full_refresh.json`.
6. **Code lists:** every row of the table above, plus any asset-specific MATLAB branch
   (`grep -n "'<ID>'" matlab_engine/*.m`) and tests that use the asset as an example (swap in another asset).
7. **MoE:** if the asset is in `core/moe_data.py` `ASSETS`, remove it and retrain (`python -m core.moe_train`). Until then the range card
   shows the KNN band (the old model is refused, by design).
8. **Docs:** README asset line and lists. Research write-ups keep their numbers; add a one-line note that pooled figures were measured
   with the asset included (as done for MSTR).
9. **Evolved strategy:** untick the asset under Settings → Trade module, delete `models/evo/<ID>.json` and `matlab_engine/data/<ID>_evo_signal.json` (the checker does not look there).
10. `python scripts/asset_check.py <ID> --removed` → `OK` (or only the MoE retrain left). Then `python -m pytest tests -q`.
11. **Next normal run** refits the meta and regime models without the asset and rewrites their reports.

## Log

| Date | Change | Notes |
|---|---|---|
| 2026-10-05 | WTOIL added | registry, `timesfm_backtest`, `trade_costs`, `risk_limits` (`energy`), benchmarks; not in the MoE or the static web selects |
| 2026-10-06 | MSTR removed | backup `backups/mstr_removal_20261006_154624.zip`; journal 19 rows, ledger 5 rows; MoE retrain needed afterwards |
| 2026-10-19 | US10Y (ZN=F), EUR_USD (EURUSD=X), COPPER (HG=F), NIKKEI (^N225) added | registry via + Add Asset (US10Y as Commodity: the form has no bond category); `timesfm_backtest` and `gate_tuner` lists, funding (EUR_USD 0.01, others 0.02), `risk_limits` groups (fx += EUR_USD; new `rates`, `industrial_metals`, `intl_equity`), the four static web selects (+ WTOIL, which was missing), `tunedAssets`; no roll adjustment (ZN / HG roll jumps are small). MoE: added to `core/moe_data.py` (EUR_USD and NIKKEI in `NO_VOLUME`) and retrained 2026-10-20 (trained through 2026-09-27, 106 min) |
| 2026-10-26 | NASDAQ (^NDX, Nasdaq-100) added | registry (Index, leverage 1), funding 0.02, `risk_limits` `us_equity`, benchmark chip, the four static web selects, Equities preset; ^NDX chosen over ^IXIC (from 1971, but a quarter of its bars are close-only with no volume); generic features (no SP500-style branch). MoE (user's request, same evening): appended to `core/moe_data.py` `ASSETS` and to `NO_VOLUME` (index volume, like SP500 / NIKKEI), retrained. Same day: NIKKEI's history re-downloaded after the Tokyo-midnight date fix and fully reset |
| 2026-10-27 | WTOIL added to the MoE | it had been left out since its registration (2026-10-05) with no recorded reason; appended to `core/moe_data.py` `ASSETS` (real futures volume, so not in `NO_VOLUME`). Rule from now on: every new asset joins the MoE and the user is asked to run the retrain; `scripts/asset_check.py` now marks the MoE list REQUIRED. Retrained the same day (216 min, trained through 2026-10-05): 2016-2026 confirmation, WTOIL's 90% band covered 90.7% (KNN band 89.5%), pinball 7.3% better than the KNN band |
| 2026-11-21 | INTEL (INTC), KR200 (069500.KS), AAPL, AMD, META, SAMSUNG (005930.KS), XMR (XMR-USD) added; NIKKEI renamed "JP/Nikkei 225" | user asked for JP225 too: it is NIKKEI, so only its display name changed. KR200: Yahoo's ^KS200 has one bar, so the KODEX 200 ETF (tracks the KOSPI 200, from 2007; prices about 100x the index, KRW). SAMSUNG in KRW. Seoul midnight = Tokyo midnight, handled by `label_bars_by_trading_day`. Funding 0.02 (XMR: crypto rate); `risk_limits`: us_equity += INTEL/AAPL/AMD/META, intl_equity += KR200/SAMSUNG, crypto += XMR; MoE list appended (all have traded volume, none in `NO_VOLUME`), retrain pending; static web selects, Equities preset. Full Resets run with `python -m scripts.training.full_reset_assets <IDs>` (no Discord; new assets card-only until ticked under Settings > Trading) |
| 2026-11-22 | MoE retrained on all 21 assets | 350 min, trained through 2026-10-31. 2016-2026 confirmation: pooled 90% band covered 87.6% (was 88.2% with 14), pinball 5.1% better than the KNN band (same as before); the 14 old assets within about 1 point of their old coverage. New assets, 90% coverage / pinball gain vs KNN: INTEL 85.1 / +5.2%, KR200 82.8 / +5.0%, AAPL 86.2 / +4.5%, AMD 86.8 / +6.1%, META 89.6 / +4.2%, SAMSUNG 86.8 / +4.2%, XMR 88.2 / +6.7% |
