# Adding or removing an asset

The web app's **+ Add Asset** button (and `DELETE /api/assets/<ID>`) only edits `config/assets.json`. Most of the app reads that registry,
but a handful of places list assets by hand, and an asset trades only once it has a strategy (evolved or network: the Retrain trains both and keeps the best). This page is the complete
checklist; `scripts/asset_check.py` checks every item of it for you.

```
python scripts/asset_check.py WTOIL             # is WTOIL fully registered? (lists what is missing)
python scripts/asset_check.py MSTR --removed    # is MSTR gone everywhere? (lists what is left)
```

Run it before you start (to see the work) and at the end (it must say `OK`). It only reads files: no network, no MATLAB, nothing posted
to Discord.

## What follows the registry by itself

No edit needed: the daily pipeline and the scheduler (every `enabled` asset), the data refresh, the Market Matrix, the Settings
*Trading* table, the Strategies tab, the journal filter, the backup manager.

## Hand-maintained places (what the checker looks at)

| Where | What it is for | Needed? |
|---|---|---|
| `config/assets.json` | the registry (ID, Yahoo symbol, category, default leverage) | required |
| `matlab_engine/data/<ID>_1d.csv` | price history (written by the first data refresh) | required |
| `models/evo/<ID>.json` | the asset's strategy, evolved or network ([EVO_STRATEGY_PLAYBOOK.md](EVO_STRATEGY_PLAYBOOK.md), "A new asset") | required |
| `matlab_engine/data/evo_features/<ID>_features.mat` | the strategy's inputs (git-ignored; rewritten by every run of the asset) | required |
| `matlab_engine/data/<ID>_year_splits.json` | the asset's fixed train / validation / test years | required |
| `core/trade_costs.py` `NON_CRYPTO_FUNDING_PCT` | daily funding for a held LONG (crypto uses the settings rate instead) | required unless crypto |
| `core/risk_limits.py` `CLUSTERS` | correlated group (the cluster rule is switched off: one position per asset) | recommended |
| `core/portfolio_analytics.py` `BENCHMARK_CONFIGS` | benchmark chip on the Performance chart | optional |
| `web/index.html` static selects `studio-asset-select`, `sb-asset-select`, `cfg-backup-asset`, `perf-asset-filter` | Studio, per-asset backup, performance filter | optional |
| `web/js/app/` `equityTickers`, default benchmark set | Equities preset, default chips | optional |
| `matlab_engine/make_inputs.m` | asset-specific feature branches (`strcmp(asset_name, '<ID>')`) | only if the asset needs special features |

## Add an asset

1. **Web app → + Add Asset.** ID (short, upper case, e.g. `WTOIL`), Yahoo symbol (`CL=F`), category, default leverage. This writes the
   registry; the first data refresh writes the price file.
2. **Code lists** (one line each): `core/trade_costs.py` funding (skip for crypto); `core/risk_limits.py` group; optionally
   `core/portfolio_analytics.py` benchmark, the static `<select>`s in `web/index.html` and the `web/js/app/` lists above.
3. **Year split.** The asset's train / validation / test years are drawn once from its own years with its own seed
   (`core/year_splits.py`, `python -m core.year_splits <ID>`) and written to `matlab_engine/data/<ID>_year_splits.json`. They are FIXED
   FOREVER (verified on every load, `SplitMismatch` if the file changed); years after the file are train years. Commit the file and add
   the asset's pick to `PICKED` in `tests/test_year_splits_fixed.py`.
4. **Strategy:** Strategies tab -> Retrain, or `python -m scripts.research.evo.retrain_pick <ID>`: the evolution and the
   networks, and the best of both is written (an asset with no strategy gets its best even if it fails the bar). By hand, evolution
   only: `python -m scripts.research.evo.train_assets --groups-test <ID>`, then `--export-choice <ID>`
   ([EVO_STRATEGY_PLAYBOOK.md](EVO_STRATEGY_PLAYBOOK.md), "A new asset"). Commit
   `models/evo/<ID>.json` and `models/evo/input_groups.json`. A strategy that does not pass the fair bar is exported flagged.
5. **Web app → run Scenario 1 for the asset.** It writes the inputs file and the first reading; the card appears on the Market Matrix.
   Tick the asset under Settings → *Trading* when you want to trade it.
6. `python scripts/asset_check.py <ID>` → all REQUIRED lines `yes`. Then the tests (in a copy of the project).
7. README: the asset line under *Quick start*.

## Remove an asset

Nothing here should be done while a trade on the asset is open: close it first (Trade Journal → **Close Trade**).

1. **Back up first.** Settings → Backups → a `full` snapshot, or zip into `backups/` (git-ignored): `journal/trade_journal.db` and `.txt`,
   `config/assets.json`, `config/jobs_state.json`, `models/evo/<ID>.json`, and every `matlab_engine/data/<ID>_*` and
   `data_cache/<ID>_*` file. Check the zip opens (`zipfile.testzip()`).
2. **Registry:** web app delete, or `DELETE /api/assets/<ID>`, or remove the entry from `config/assets.json`. Untick it under *Trading*
   first.
3. **History (only if you want it gone, it changes your stats and equity curve):** delete the asset's rows from the journal database
   (`delete from signals where asset_id='<ID>'`) and its `[LOGGED ...]` card entries in `trade_journal.txt`.
4. **Files:** `git rm` `models/evo/<ID>.json`, the tracked `matlab_engine/data/<ID>_*` and `data_cache/<ID>_*` files; delete the untracked
   ones (`evo_features/<ID>_features.mat`). Drop the asset from `models/evo/input_groups.json`.
5. **State:** drop the asset's results from `config/jobs_state.json` (`recent_jobs[*].results`) and its key from `data_cache/_full_refresh.json`.
6. **Code lists:** every row of the table above, plus any asset-specific MATLAB branch (`grep -n "'<ID>'" matlab_engine/*.m`) and tests
   that use the asset as an example (swap in another asset).
7. **Docs:** README asset line and lists.
8. `python scripts/asset_check.py <ID> --removed` → `OK`. Then the tests (in a copy of the project).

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
| 2026-12-03 | Split into trading_evo (no KNN) | every asset trades on its evolved strategy; the KNN model, MoE, TimesFM and gate rows of the checklist were removed |
