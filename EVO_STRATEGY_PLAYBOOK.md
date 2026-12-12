# Evolved strategies: how they are made, repeated, and added for a new asset

In this app one evolved strategy per asset decides LONG / SHORT / flat and the size (README: *How a strategy decides*). This file is
the recipe for making those strategies again: for an asset that has one, for an asset that found none, or for an asset you have just
added.

Everything needed is in this repository:

| What | Where |
|---|---|
| The optimiser (REvo) | `scripts/research/evo/revo/` (a copy of the user's `Evolutionary_algorithm` repository; see its `README.md` for the commit) |
| The strategy, its score and the rule it must pass | `scripts/research/evo/*.m` (`evo_returns`, `evo_fair_scores`, `evo_objective_watch`, `run_evo_until`, `run_evo_assets`) |
| The inputs | `scripts/research/evo/export_evo_features.m` (MATLAB `make_inputs`) and `prep_evo_data.py` (Fibonacci readings, standardising) |
| The whole routine in one step | `scripts/research/evo/train_assets.py` |
| The result the app reads | `models/evo/<ASSET>.json` |
| The app side | `core/evo_strategy.py`, `core/evo_explain.py`, `core/pipeline.py` (`_evo_only_signal`, `_apply_evo_module`), `core/notifier.py`, Settings → *Trading* |

Run outputs (logs, every leader of every restart, daily positions, the report) go to `scripts/research/_work/evo/` and are **not** in
git. Only the strategy files are.

---

## What a strategy is

One vector per asset: a contribution for each of 230 daily inputs (the 214 price signals of `matlab_engine/make_inputs.m` and 16
Fibonacci readings), plus four
settings: lean, dead-band, gain, smoothing.

```
score(t)    = smoothed( standardised inputs(t) · contributions / sqrt(230) + lean )
position(t) = side of the score × min(4, gain × max(0, |score| − dead-band)) × leverage factor
```

The position is in units of the capital given to the asset, decided after the close of bar t and held to the close of bar t+1. The
leverage factor gives every asset the same daily risk as BTC at 2x, kept between 2x and 10x at the top position. Inputs are standardised
with the mean and spread of the asset's **train years only**; those numbers are frozen in the strategy file.

## The rule a strategy must pass ("fair bar")

Per asset, on its own fixed year permutation (`core/year_splits.split_years`, the same split as every model in this app):

- growth after costs (0.08% per unit of turnover, funding on longs, a day counted as −99% when the move against the position reaches
  95% of the share) must beat, by 0.03 log a year, **both** the asset's 1x buy-and-hold **and** a constant position of the strategy's own
  average size. Leverage alone therefore cannot pass;
- a largest fall deeper than buy-and-hold's costs score (0.25 per log unit) and may not be deeper by more than 0.05;
- this must hold on the **train** years, the **validation** years and the **test** years.

The evolution climbs the worse of the train and validation scores. The test years are never in that score: they are only checked, and
the search for an asset stops at the first strategy that passes all three. Restarts continue until one passes or the hours run out.

---

## Repeat it

The app's interface has no button for this: it is a long job (up to 1.5 hours per asset by default). Ask Claude in this project
("evolve a strategy for GOLD", "retrain every evolved strategy"), or run the routine yourself:

```
python -m scripts.research.evo.train_assets GOLD              one asset
python -m scripts.research.evo.train_assets NIKKEI --hours 4  a longer search for an asset that found none
python -m scripts.research.evo.train_assets --all             every asset in turn
python -m scripts.research.evo.train_assets GOLD --seed 7     a chosen seed (default: from the clock)
```

What it does, in order (one MATLAB at a time, assets one after another):

1. recomputes the inputs of **every** asset from the current price files (an asset's leverage is set against BTC's risk, so all are prepared);
2. builds one dataset per asset, standardised on the train years;
3. evolves each named asset under the fair bar until a strategy passes or the hours run out;
4. writes the daily positions and the behaviour report of the run (`scripts/research/_work/evo/runs/live_report.csv`,
   `scripts/research/_work/evo/live_report.png`);
5. writes `models/evo/<ASSET>.json` **for the named assets only**, and only if the app's Python engine gives the same position as MATLAB
   on every day of the history. An asset that finds no winner keeps the file it had (`--export-choice` can export the best one found, flagged as failing the bar).

Rules when repeating:

- **Do not run it while the app is running a scenario** (one MATLAB job at a time; the GPU is not used here, the CPU is).
- **Read the report before ticking the asset.** Passing the rule is the minimum. Look at the test-year growth against hold, the largest
  fall, the share of days in the market (a strategy in the market on a few percent of the days rests on a handful of trades) and how
  often it changes side.
- **Retraining replaces the strategy.** A new run for an asset that already has a file overwrites it with whatever passes first under
  the new seed. If a position is open on that asset, the next daily run reads the new strategy and may advise closing it.
- **After a price repair or a Full Reset of an asset**, its existing strategy still works (its standardising numbers are frozen in the
  file), but it was evolved on the old prices: retrain it if the repair was large.
- Commit the changed `models/evo/*.json` (a code commit, not a `data:` commit).

## Extra input groups and averaged strategies (2026-11-13)

User: "do them all ... add movements of the other zodiac planets ... everything has to be reproducible in future retrains and new
assets". Three groups of inputs sit next to the 230, built by **one** function (`core/evo_extra_inputs.py`) that both the research
datasets and the app's daily reading call, so a strategy always reads in the app exactly what it was trained on:

| Prefix | Inputs | What |
|---|---|---|
| `ast_` | 71 | Astral, after the user's study `E:/GitHub/astro_trading_prediction`: tropical geocentric positions at 12:00 UTC (Swiss Ephemeris, built-in Moshier model: no ephemeris file, identical on any machine with `pyswisseph==2.10.3.2`) of Sun, Moon, Mercury ... Pluto and the mean node: zodiac position, speed, retrograde, nearness of a station, declination and out-of-bounds, Moon phase and distance, eclipse season, the study's five priority pairs, Merriman's solar-lunar reversals and the study's Cosmic Energy Index |
| `cal_` | 14 | Calendar: day of week, month, turn of the month, US holidays, quarter end, January, May-October, presidential cycle |
| `xm_` | 24 | Other markets: 5 / 21 / 63-day return and 200-day trend of SP500, US10Y, EUR_USD, GOLD, BTC, WTOIL, from their last bar dated **before** the row |

Checked 2026-11-13 (`python -m core.evo_extra_inputs`): the astral inputs are identical when recomputed; the other-markets inputs do
not change on any day when the last 400 bars of those markets are removed (nothing from the future). The astral numbers are cached
in `data_cache/evo_astro_daily_v<version>_swe<version>.parquet` (git-ignored, rebuilt automatically).

**Which groups an asset uses** is in `models/evo/input_groups.json` (commit it). It is decided by the group test:

```
python -m scripts.research.evo.train_assets --groups-test --all --seed 26111     every asset (2 MATLAB processes, hours)
python -m scripts.research.evo.train_assets --groups-test NEWASSET                one new asset
```

Per asset, the same seeds and 12 restarts (no stop on a pass, so the test years choose nothing during the search) for five input sets:
base (the 230), +ast, +cal, +xm, +all. Every restart's final leader is scored on train, validation and test years
(`evo_inputs_score.m`, `runs/x_inputs_scores_groups.csv`). The set whose leaders pass all three most often wins (ties: higher median
test growth, then fewer inputs) and goes into `input_groups.json` with the seed, restarts and the whole table. An asset not in the
file uses `default` (the base 230). Every later retrain (`train_assets <ASSET>`) leaves out the groups the asset does not use.

**Family weights (2026-12-04).** Each of the five sets also runs with **one weight per input family** instead of one per input:
`fam_base`, `fam_ast`, `fam_cal`, `fam_xm`, `fam_all`, so every asset tests both kinds of strategy with the same seeds and
restarts (10 sets per asset). `evo_families.m` puts the inputs into families by name (trend distance, trend slope, oscillators,
volatility, volume flow, macro yields, ..., one family per other market, six astral and five calendar families: 17 to 34 families).
Inside a family every input is turned to point the same way as the family's first principal component on train years (returns are
not used), the inputs are averaged and the average is standardised on train years. `evo_build_families.m` writes these datasets to
`_work/evo/data_fam` after `prep_evo_data` (`train_assets` does it every time). Why: on BTC, 12 restarts passed the fair bar 7 and 9
times with families on two seeds, against 1 and 0 with one weight per input (fewer weights, less overfitting); on META neither passed.
The winning set may be a family set: `input_groups.json` then has `"families": true` and `train_assets <ASSET>` searches on the
families. A family strategy is linear in the inputs, so `evo_family_to_inputs.m` writes it exactly as a strategy on the inputs
(positions equal to about 1e-14): the strategy file, the app and the Python = MATLAB check are unchanged.

**Averaged strategies.** The group test leaves up to 60 leaders per asset. `evo_choose.m` (run at the end of the group test) scores,
with the fair bar on all three year sets: the strategy the app trades now, the best single leader (by its worse of train and
validation), the average position of the chosen set's leaders that pass train and validation, and the average of every set's
passers. The pick is the one with the best **worst** score of the three year sets (the user's rule: least overfit, test included);
a live strategy that passes stays if nothing beats it. When nothing passes, the asset still gets its best so far (best worst score), written with `"passes_fair_bar": false` (2026-11-23, user: "every asset should have their best so far, I will decide if they are on or not"): Settings marks it "Fails the bar", it never trades unless chosen there by hand, and "Use the better module" never picks it. `runs/choose_<ASSET>.csv` lists them all. A pick goes into the app only with
`python -m scripts.research.evo.train_assets --export-choice <ASSETS>` (written only if Python = MATLAB on every day). A strategy file
with `members` trades the average of its members' positions (`core/evo_strategy.positions`).

## Retrain from the app (2026-12-04)

Evolved Strategies tab -> **Retrain**: tick assets, Start. It runs `scripts/research/evo/retrain_pick.py` as its own process
(a hub restart does not stop it; Cancel kills it and its MATLAB processes and puts `input_groups.json` back):
`train_assets --groups-test` (10 input sets x restarts x 40,000) and the chooser, then per asset the chooser's pick is exported
(`--export-choice`, after a "models" backup) only when it is not the live strategy and passes the fair bar (or the asset has no
strategy yet). Otherwise the live strategy stays and the asset's `input_groups.json` entry goes back to the live one's inputs, with
the new test table under `last_test`. Status: `_work/evo/retrain_status.json`, log: `_work/evo/retrain.log`. The app reads strategy
files fresh, so a new one is used from the next run without a restart. Same by hand:
`python -m scripts.research.evo.retrain_pick AMD BTC --restarts 12 --procs 1`.

## A new asset

Do the whole of `ASSET_PLAYBOOK.md` first. The strategy needs the asset's price file and its fixed year permutation
(`matlab_engine/data/<ID>_year_splits.json`, `python -m core.year_splits <ID>`). Then:

1. `python -m scripts.research.evo.train_assets --groups-test <ID>` (or ask Claude): which extra input groups it uses, and the
   candidates of `evo_choose.m`.
2. Read `runs/choose_<ID>.csv` and the report. `--export-choice <ID>` writes the pick; or `train_assets <ID>` for the classic search
   (first passer) with the groups the test chose. No winner: try `--hours 4`, or export the best one found (flagged *fails the bar*).
3. Run Scenario 1 for the asset, then Settings → *Trading*: the asset appears with its strategy and test-year record. Tick it if you
   want to trade it.
4. Commit `models/evo/<ID>.json` and `models/evo/input_groups.json`.

Nothing else has to be registered: the Settings list, the daily run, the card and the Discord post all follow the files in `models/evo`.

## Removing an asset

Untick it in Settings, delete `models/evo/<ID>.json` and `matlab_engine/data/<ID>_evo_signal.json`. The other assets' strategies do not
change (BTC is the leverage reference: if BTC itself is removed, retrain all).

---

## What the app does with a strategy every day

The daily run recomputes every run asset's inputs from the fresh prices (about 20 seconds), computes the position after the last
closed bar and writes `matlab_engine/data/<ASSET>_evo_signal.json`. Then:

- **Card:** side, position, since when, size as % of capital, stop, the order on the exchange, the record; a *did NOT pass the fair bar* warning where it applies.
- **Sizing:** every traded asset on its own capital (Settings capital_per_asset, $100; 2026-11-21; before: the capital split evenly
  over the strategy assets); the position is in units of that capital; margin = the asset's WHOLE capital above 1x (2026-11-13, as
  tested), the order's whole value at 1x or less, so the effective leverage is the position. The card's *ON THE EXCHANGE* block
  (2026-11-16) gives the order exactly as placed, in % of the asset's capital: order size, the whole leverage to set (isolated, never
  under min_exchange_leverage = 2x: Hyperliquid has no 1x), the margin to add and today's change from the bar before. No take-profit. The only stop is the move that would take the asset's whole share.
- **Trading or not:** Settings → *Trading* ticks (`traded_assets`): only ticked assets run in the daily Scenario 1, open journal
  trades and post. Every asset still gets its card.
- **Web:** the Market Matrix card (`evoCardBody` in `web/js/app/03_data_loaders.js`) shows *Order: X% of capital*, ENTRY / SET LEV /
  MARGIN / STOP, its held-out years against hold and **Today** (`evo_strategy.order_change`, passed as `evo_strategy.today` in the
  signal). The Evolved Strategies tab (`20_evo_strategies.js`, `/api/evo/explain`) draws each strategy. Below the share there is no stop,
  so the "most at risk" is the isolated margin (`position_size.loss_at_stop_pct` = -total margin), not the whole share.
- **Discord:** the title says what the newest closed bar changed (open, hold, size change, side change, went flat, no reading). The
  first image is the strategy's own chart (2026-11-24: price line coloured green / red / grey by the side held, a thick LONG /
  SHORT / FLAT ribbon under it, a dashed line with the date at every side change, the order below). The fields give position, entry,
  stop, size and the strategy's test-year record, and the fair-bar warning where it applies.
- **Exits (2026-11-13):** when the strategy reads flat or the other side after a close, the WHOLE position goes at that close, as tested.
  The journal closes the whole trade there (exit reason strategy_flat / strategy_flip), the card says "CLOSE YOUR WHOLE ...", and a
  side change opens the new side in the same run. No 21-bar horizon. Published readings decide first; the recomputed history only
  fills unpublished bars of the strategy file that opened the trade (see README, Journal and exits). A retrain changes `strategy_id`.
- **Size changes (2026-11-24):** a bar whose size differs from the size HELD by 0.05x or more is the card's ADD / REDUCE, done at that
  bar's close (`evo_strategy.size_changes`). The card sizes it from the open trade's held size (`pipeline._evo_from_held_size`), not
  from the recomputed bar before. The journal books it: an ADD is a new lot (average entry and stop move); a REDUCE closes that
  fraction of every lot and is its own closed row (exit reason `strategy_reduce`, id `<trade>__reduce_<bar>`), counted in wins /
  losses and dollars, with a closed-trades alert. Booked changes are kept on the trade (`evo_size_events`); each lot pays its own
  costs.
- **Missing or old reading:** NO TRADE with the reason. It never trades on a guess.
- **A trade from the KNN app** (no `trade_module` 'evo') has no rule here: it is only marked to the market (*close it by hand*).

## Log

| Date | Change | Notes |
|---|---|---|
| 2026-11-11 | First set | 13 of 14 assets have a strategy (run `live`, no KNN inputs, fair bar, prices after the 2026-11-09 repairs). NIKKEI found none in 59 restarts and stays on the KNN. |
| 2026-11-11 | Second search: NIKKEI, EUR_USD, JPY_USD | NIKKEI: 4 hours, still none; stays on the KNN. JPY_USD: replaced (higher test-year growth, shallower test-year fall). EUR_USD: the new strategy passed but was weaker on train and validation years with the same test-year growth, so the first one was kept. |
| 2026-11-12 | Extra inputs tested, not adopted | Market-wide stress (the app's market panel) and crypto positioning (funding, perpetual against spot, open interest) as extra inputs: `extra_inputs.py`, `run_evo_inputs_test.m`. Same seeds, fixed restarts, no stop on a pass. Stress helped BTC and hurt ETH on their test years, and was worse on the SP500 and NVDA test years that have stress data; positioning changed little. The strategies keep their 230 inputs. |
| 2026-11-13 | Exits match the tested rule | Flat / flip closes the whole trade at that bar's close in the journal (one place: `core/journal.py _evaluate_evo_trade`, run right after the reading); no 21-bar legs; entry size and stop kept for P&L; readings logged as `published`; strategy fingerprint `strategy_id` so a retrain cannot close an open trade retroactively. |
| 2026-11-13 | Strategy replaces the KNN on its assets; per-asset choice | The KNN's cluster limit (2 per correlated group) had kept BRK_B's SHORT from opening; it no longer applies to strategy assets, and strategy trades use no KNN place. Open KNN trades on a strategy asset are handed to the strategy (`journal.adopt_into_evo`). A reading a bar behind the KNN's is read again after the MATLAB run. Settings: one table per asset with strategy vs KNN vs hold on validation and test years (`core/evo_compare.py`, rebuilt by `train_assets`); strategy better on both for 12 of 13, ETH mixed, so ETH went back to the KNN. |
| 2026-11-14 | Extra input groups + averaged strategies: first full run | `train_assets --groups-test --all --seed 26111` (5 sets x 12 restarts, ~15 h on 2 MATLAB processes). Groups chosen per asset in `models/evo/input_groups.json` (ast: GOLD, ETH, WTOIL, COPPER; cal: JPY_USD, BRK_B, EUR_USD; xm: NVDA; all: SP500, GOOGL; base: BTC, US10Y, NIKKEI, NASDAQ). Chooser with the fair bar enforced: new strategies (average of 12) for EUR_USD (cal; test +48.6%/yr vs +4.0 before, hold -4.0), NVDA (xm; test +70.2 vs +37.9, hold +1.2, test-year fall -85% vs -62% before, hold -90%) and ETH (ast; test +25.7 vs +9.7, hold -2.8; ETH stays on the KNN: KNN +35 on its test year). The other ten keep their strategy; NIKKEI still none. Old files in `_work/evo/strategy_backup_2026-11-14`. Recomputed on the new data, the BRK_B, COPPER, NVDA (old) and US10Y strategies sit at the edge of the bar. |
| 2026-11-22 | Seven new assets + NIKKEI retry | `train_assets --groups-test INTEL KR200 AAPL AMD META SAMSUNG XMR NIKKEI --seed 26111` (5 sets x 12 restarts, 2 MATLAB processes, ~11 h). Groups: KR200 xm, META ast, SAMSUNG cal, XMR xm, AMD all, INTEL / AAPL / NIKKEI base. Only KR200 passes the fair bar: average of all 60 leaders, growth train +124.5 / validation +140.0 / test +46.1%/yr against hold +1.6 / +15.3 / +32.6 (KNN on the test years +34.9), worst fall in a year on the test years -13.2% vs hold -13.5%. INTEL, AAPL, AMD, META, SAMSUNG, XMR and NIKKEI: none passes, they stay on the KNN. `report_evo_assets.py` now skips daily files left by earlier runs. |
| 2026-11-22 | Retry of every asset with no strategy | `--groups-test NIKKEI INTEL AAPL AMD META SAMSUNG XMR --seed 26122` (new seed, 12 restarts, ~10.5 h). Again none passes the fair bar. The near misses fail on the test years: SAMSUNG avg_cal +114.5%/yr but a -63.2% fall, deeper than hold's; XMR avg_xm +40.0%/yr, -47.8% fall, deeper than hold's; META best leader +33.7%/yr, its fall 0.11 (log) deeper than hold's; AMD avg_xm +39.3%/yr with no deeper fall but behind hold. Train / validation growth far above test growth on all seven (e.g. XMR +3,347 / +7,148%/yr against +40 on test): the leaders fit their own years. All seven stay on the KNN; NIKKEI has now failed four searches. |
| 2026-11-23 | Every asset keeps its best so far | `evo_choose.m` picks the best candidate even when none passes the fair bar, flagged `passes_fair_bar: false` in the strategy file (Settings: "Fails the bar"; never recommended; off until chosen). Exported for NIKKEI (avg_base), INTEL (avg_all), AAPL (avg_all), AMD (avg_xm), META (best single leader), SAMSUNG (avg_cal), XMR (avg_xm), all from the seed 26122 leaders (the seed 26111 leaders of these assets were deleted when the retry started). SAMSUNG and XMR needed the dataset rebuilt first (`--prep-only`): the 2026-11-22 dataset no longer matched today's files, so Python and MATLAB differed. |
| 2026-11-24 | Resizes recorded; chart fixed | The Discord chart was missing for every asset whose title held two dollar figures (matplotlib read `$...$` as a formula): BTC, GOLD, ETH, NVDA, EUR_USD, NASDAQ, AMD that day. Chart redrawn for dark screens. Partial closes are now journaled and counted; adds move the average entry; the card's "from" size is the trade's held size (GOLD 2026-11-24 said 188.65% from the recomputed history, the trade held 253.63%). Open trades get their past size changes booked on the first reconcile. |
| 2026-11-30 | Re-optimisation of the 9 traded assets | `train_assets --groups-test AMD BTC ETH GOLD GOOGL INTEL NVDA SP500 WTOIL --seed 26129` (12 restarts x 5 sets, 2 MATLAB processes, ~11.7 h). `evo_choose.m` now scores an averaged live file (`members`) as the average of its members' positions (it crashed on AMD / ETH / INTEL / NVDA). Recomputed on today's prices, the live BTC, GOLD, GOOGL, INTEL, SP500 and WTOIL strategies fail the fair bar. Exported (user's choice): NVDA avg_xm (12 members; growth %/yr train +175 / validation +336 / test +82.9 against live +167 / +312 / +57.8, hold test +1.2; test fall -84% vs hold -90%) and BTC avg_xm (12 members; test +153 vs live +117 and hold +121, test fall -26% = hold's; passes, the live one did not). AMD (single leader) and GOLD (avg_base) picks scored a little better but fail the bar: not exported. ETH, GOOGL, INTEL, SP500, WTOIL: nothing beat the live strategy. BTC needed `--prep-only` + `evo_choose({'BTC'})` first: its price history was re-downloaded after the search. Old files in `_work/evo/strategy_backup_2026-11-29`. |
| 2026-11-30 | Second search for the six failing traded assets | `train_assets --groups-test AMD GOLD GOOGL INTEL SP500 WTOIL --procs 3 --restarts 16 --seed 26130` (~7.5 h). None passes the fair bar: the leaders fit train and validation far better than the live strategies (GOOGL best leader +279 / +342%/yr) and fall apart on the test years (-69). Exported (user's choice): AMD avg_base (16 members; train +63.5 / validation +117.0 / test +46.9%/yr against live +67.2 / +122.6 / +41.2, hold test +46.3; test fall -55% vs -59%, hold -85%; still fails the bar, it matches hold on test rather than beating it). GOLD avg_cal tied the live strategy and has a deeper fall: not exported. GOOGL, INTEL, SP500, WTOIL keep their strategy. SP500 unticked from Trading (strategy and KNN both lose on its test years). |
| 2026-12-03 | Split into trading_evo | the KNN was removed: every asset trades on its strategy (the best one found, flagged, where none passes the fair bar); Settings *Trading* ticks decide what is journaled and posted |
| 2026-12-11 | EUR_USD closes repaired (no retrain) | User: "Repair but no re train". `core/data_sources.FX_SNAPSHOT_ASSETS`: `fx_snapshot_fix` now runs on every EUR_USD download as on JPY_USD's (each bar's close = the next bar's open from 2010-08-04, where Yahoo's switch to start-of-day closes is: \|Close - Open\| / range 0.01 after, 0.5 before). Full history downloaded again: dollar-index change of day t against EUR_USD's of day t / t+1 now -0.87 / -0.00 (was -0.07 / -0.85); the strongest EUR_USD input against the next day's return 0.037 (was 0.209). EUR_USD's inputs exported again (app and research), its research dataset rebuilt (5,623 rows; the other assets' research datasets still carry the old `xm_eur_usd_*` until the next training run rebuilds them). The live EUR_USD strategy on the repaired data: train +5.4 / validation +25.0 / test +0.5%/yr (hold +0.0 / -1.3 / -4.1), fails the fair bar (train and test). Its file still shows the leaked record (test +48.6) and no `passes_fair_bar`, so the app shows it as passing. The 8 strategies reading `xm_eur_usd_*` (AAPL, AMD, BTC, INTEL, KR200, META, NVDA, XMR) hardly move: today's positions change by 0.06x or less, none passes or fails differently (XMR test score +0.22 to +0.31). The app's EUR_USD reading changes at its next daily run. |
