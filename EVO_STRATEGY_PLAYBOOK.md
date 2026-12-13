# Strategies (evolved and network): how they are made, repeated, and added for a new asset

In this app one strategy per asset decides LONG / SHORT / flat and the size (README: *How a strategy decides*). It is of one of two
kinds: **evolved** (REvo, below) or a **network** trained by Adam on the same rule (*Networks too*, below); the Retrain trains both
and keeps the best, and the app trades either the same way. This file is the recipe for making those strategies again: for an asset that has one, for an asset that found none, or for an asset you have just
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

Strategies tab -> **Retrain**: tick assets, Start. It runs `scripts/research/evo/retrain_pick.py` as its own process
(a hub restart does not stop it; Cancel kills it and its MATLAB processes and puts `input_groups.json` back):
`train_assets --groups-test` (10 input sets x restarts x 40,000) and the chooser, then per asset the chooser's pick is exported
(`--export-choice`, after a "models" backup) only when it is not the live strategy and passes the fair bar (or the asset has no
strategy yet). Otherwise the live strategy stays and the asset's `input_groups.json` entry goes back to the live one's inputs, with
the new test table under `last_test`. Status: `_work/evo/retrain_status.json`, log: `_work/evo/retrain.log`. The app reads strategy
files fresh, so a new one is used from the next run without a restart. Same by hand:
`python -m scripts.research.evo.retrain_pick AMD BTC --restarts 12 --procs 1`.

**Networks too (2026-12-11, user: "When an asset is trained then it should train network and evolved and pick the best").** After
the evolution's group test, the Retrain trains networks on the same fresh data (`scripts/research/nn/retrain_nn.py`, about 5-15
minutes an asset on the GPU): 9 forms (`RETRAIN_FORMS`: the ones whose average of 12 beat hold on the test years for at least 6 of
21 assets in the 2026-12-11 comparison), 12 networks each, trained by Adam on the evolution's own objective with the evolution's own
rule (the network only replaces the weighted sum: its score is FLAT inside the dead band, LONG / SHORT outside it, same sizing and
box). Each form gives evo_choose.m's three candidates (best single network, average of those passing train and validation, average
of all 12), scored on the positions the app's engine computes from the network written on the inputs. ONE chooser, evo_choose.m's
rule, then takes the best of the live strategy (scored in Python, either kind), the evolution's candidates and the networks'
(`runs/choose_<ASSET>_combined.json`; the log and the tab show the best of each kind). A winning network is exported by
`retrain_nn --export` only when the app's engine gives the same position as the training on every day (`runs/choose_<ASSET>_network.json`);
an evolved winner by `--export-choice` as before. If the network step fails, the evolution's chooser decides alone.

A network strategy file: `"kind": "network"`, `"network"` (form, hidden units, members, trained by Adam) and members with
`"net": {"W1", "b1", "W2", "b"}` (raw = W2 . GELU(z W1 + b1) + b; an input set's columns, a family set's map and a PCA layer are folded
into W1 / b1) or ordinary `w` / `bias` when the winner is a linear network. `core/evo_strategy.member_raw` runs both; the tab's
"why" splits a network's score by integrated gradients from a day at the train-year means (the lean), and "what it listens to" uses
each input's average effect over the train years (`effect`, stored per member). `evo_choose.m` cannot score a network: it skips a
network live file, which the Python chooser scores. A network file is 2-3 MB (12 networks x up to 339 inputs x 32 units).

## A new asset

Do the whole of `ASSET_PLAYBOOK.md` first. The strategy needs the asset's price file and its fixed year permutation
(`matlab_engine/data/<ID>_year_splits.json`, `python -m core.year_splits <ID>`). Then:

1. Retrain it from the Strategies tab (or `python -m scripts.research.evo.retrain_pick <ID>`): the evolution and the
   networks, the best of both written (step 2 is then done). Evolution only, by hand:
   `python -m scripts.research.evo.train_assets --groups-test <ID>` (or ask Claude): which extra input groups it uses, and the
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

- **Kind:** the reading carries `strategy_kind` (`evolved` / `network`, `evo_strategy.kind_of`) and `strategy_candidate`; the
  card's header (`[trade module: NETWORK STRATEGY]`), its reasons and badges, the Discord title and field, and the journal's
  partial-close and exit rows (`exit_strategy`) say *evolved strategy* or *network strategy*. Nothing else differs: the journal works
  from the reading's positions and `strategy_id` alone, so OPEN / ADD / REDUCE (a partial close) / FLIP / flat exit are the same for
  both (`tests/test_network_trades.py` runs a network through reading, card, post, REDUCE and exit).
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
  signal). The held-out-years line names the kind (*Evolved* / *Network*). The Strategies tab (`20_evo_strategies.js`,
  `/api/evo/explain`) draws each strategy, a network with its hidden units, members and today's split by integrated gradients. Below the share there is no stop,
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
| 2026-12-10 | Neural networks trained with Adam: tested, not adopted | `scripts/research/nn/nn_adam.py`, report `report_nn.py` (output in `_work/nn/`). Same position rule, 339 inputs, years, costs and fair bar as the strategies; 12 networks per asset and form (PyTorch, AdamW): one weight per input or one hidden layer of 32, on all inputs or on 16 / 32 / 48 drawn at random. Fitted on the worse of train and validation (as the evolution) or on train with validation only picking the stop; test years never used. Controls: a second seed, the networks untrained (0 of 1,260 pass) and a placebo (inputs shifted half the history away from the returns, so a pass is luck). Passing all three: 76 and 83 of 1,260 (two seeds) against 95 of 1,260 for the placebo. All inputs overfit: the hidden-layer form on all inputs passes 0 of 504 (both seeds), its train growth thousands of %/yr above test. Only 16 random inputs with a hidden layer beats the placebo: 19% of the networks passing train and validation also pass test, against 12%; p 0.06 when assets are resampled, not significant with five forms tried. Picked without the test years, 1 of 42 network picks passes (ETH, behind the live strategy). On the 7 assets of the last group test the evolution's leaders pass 4.4%, the networks 4.3%, the placebo 6.0%. Placebo passes gather where test years are few: NVDA 34/60, COPPER 25/60, XMR 15/60, META 5/60 (an averaged placebo strategy +63%/yr on NVDA's test years, hold +1.2); with more than 3 test years, 7 of 480. On those four assets a pass of the fair bar says little. Nothing changed in the app. |
| 2026-12-11 | Networks, second and third rounds (high dropout, PCA layers, fixed last layer); EUR_USD data fault | The user's ideas: very high input dropout; a PCA of the inputs as a layer, as in Ramos et al. 2024 (Biotechnol Bioeng 121:1554); a fixed last layer, either the PCA of the outputs as in that paper or solved by least squares. 11 more forms x 12 networks x 20 assets in `nn_adam.py` (`report_nn.py`), train_val fit only (validation is fitted, so only test years judge), two seeds and the placebo. Networks passing all three, of 240 (seed 1 / seed 2 / placebo): hidden layer with 80% input dropout 34 / 31 / 40, 90% 44 / 48 / 51; linear with 80% 11 / 5 / 27; PCA of 16 components then linear 10 / 13 / 11, then hidden layer 24 / 30 / 23; PCA to 90% of the variance (62-117 components) 0 / 0 / 12, the same layer trained further 0 / 0 / 0 (train and validation growth thousands of %/yr); the paper's fixed output layer (hidden layer, 5 factors, the train-year PCA of the next 1 / 2 / 5 / 10 / 21-day returns, next-day low and high, 5 / 21-day volatility, then a learned rule; median validation error 0.83 of the outputs' variance) 3 / 5 / 8, with 80% dropout 4 / 0 / 3; least-squares last layer (next-day return regressed on the hidden units at each step) 12 / 11 / 9, with 80% dropout 41 / 40 / 28. No form passes the test years more often than the placebo (asset-resampled p 0.29 or more). Dropout turns the hidden-layer network on all inputs from 0 passes into one that passes, but the placebo gains as much. On the 8 assets with 4 or more test years: 80% dropout 23 / 20 / 2, mostly AAPL (11 / 11, still losing -6 / -10%/yr on test, hold -15.4; 100- and 200-day trend rules beat hold there too) and NASDAQ (4 / 4, +7 to +8 against -3.7); least squares with 80% dropout 16 / 17 / 2, of which SP500 10 / 10 / 0. That is the one result that stands out: the average of its 12 networks passes in both seeds, test +6.1 / +5.9%/yr against hold -1.4 over 14 test years (score +0.04), where 100- and 200-day trend rules fail and the live SP500 strategy fails the bar (+2.0). It is defensive: short in the falls (1937 +11 against -38, 1970 +36 against -1, 2022 +18 / +13 against -20), behind in the rises (2024 +3.5 against +24); without its best test year +1.5 / +2.0%/yr over hold. Not in the app: its engine trades one weight per input. **EUR_USD data fault.** Yahoo's EURUSD=X daily Close has been a snapshot at the start of the bar since 2010 (\|Close - Open\| is 2% of the day's range): the fault `core/data_sources.fx_snapshot_fix` repairs for JPY_USD only. Each bar's High / Low and the same day's dollar index already contain the move it is scored on (dollar-index change of day t against EUR_USD's change of day t+1: -0.86; same day -0.08). Every EUR_USD backtest passes on the leak: networks 12 / 12, placebo 0. The live EUR_USD strategy (2026-11-14, test +48.6%/yr) makes -11.0%/yr on its test years with the closes repaired (hold -4.1). EUR_USD is left out of the network report. Without it, the first round above is 56 and 67 of 1,200 against 94 for the placebo. Nothing changed in the app. |
| 2026-12-11 | EUR_USD closes repaired (no retrain) | User: "Repair but no re train". `core/data_sources.FX_SNAPSHOT_ASSETS`: `fx_snapshot_fix` now runs on every EUR_USD download as on JPY_USD's (each bar's close = the next bar's open from 2010-08-04, where Yahoo's switch to start-of-day closes is: \|Close - Open\| / range 0.01 after, 0.5 before). Full history downloaded again: dollar-index change of day t against EUR_USD's of day t / t+1 now -0.87 / -0.00 (was -0.07 / -0.85); the strongest EUR_USD input against the next day's return 0.037 (was 0.209). EUR_USD's inputs exported again (app and research), its research dataset rebuilt (5,623 rows; the other assets' research datasets still carry the old `xm_eur_usd_*` until the next training run rebuilds them). The live EUR_USD strategy on the repaired data: train +5.4 / validation +25.0 / test +0.5%/yr (hold +0.0 / -1.3 / -4.1), fails the fair bar (train and test). Its file still shows the leaked record (test +48.6) and no `passes_fair_bar`, so the app shows it as passing. The 8 strategies reading `xm_eur_usd_*` (AAPL, AMD, BTC, INTEL, KR200, META, NVDA, XMR) hardly move: today's positions change by 0.06x or less, none passes or fails differently (XMR test score +0.22 to +0.31). The app's EUR_USD reading changes at its next daily run. |
| 2026-12-11 | Networks redone as the evolved strategy (no prediction); EUR_USD record corrected | User: "redo all neural network test it should not be predicted or making PCA on gain, rather same strategy as evolution trading does currently. A score that translate to hold/long/short and beats holding". `models/evo/EUR_USD.json`: its `stats` are now its record on the repaired prices (test +0.5%/yr, hold -4.1) and `passes_fair_bar` false (not retrained; EUR_USD is not among the traded assets). Every research dataset rebuilt (`prep_evo_data`, `evo_build_families`), so `xm_eur_usd_*` carries the repaired closes. `scripts/research/nn/nn_adam.py` rewritten: a network only replaces the weighted sum; its score goes through the evolved strategy's exact rule (`core/evo_strategy.positions`: flat inside the dead-band, long / short outside, capped; dead-band, gain, smoothing in the evolution's box, the linear forms' weights and bias in [-1, 1], so a linear network IS an evolved strategy the app trades identically, tested); Adam climbs the worse of the train and validation fair scores (the evolution's objective), the value exact, the gradient borrowed from the smooth rule (a network flat every day has no gradient of its own). The out_pca and out_lsq forms (predicting future returns) are gone; added lin_set / mlp_set / mlp_set_d80 on the input set the evolution uses for the asset now. 15 forms x 21 assets x 12 networks, two seeds (`report.md`, `test_years_v4.png` in `_work/nn`). **Average of 12 beating 1x hold on the test years** (seed 1 / 2, of 21 assets): lin_set 13 / 12 (median test growth minus hold +2.8 / +2.3), mlp_rand48 10 / 10, mlp_all_d80 9 / 10, mlp_all_d90 9 / 10; the many-weight forms overfit (mlp_all 4 / 4 at -29, pca90_mlp_ft 2 / 3 at -40). The live evolved strategies: 18 of 21 (median +10.9; AAPL, INTEL, NIKKEI do not), 12 pass the bar (their choice and the `*_set` input sets looked at the test years). Beating hold in both seeds, no picking: NVDA (11 forms, lin_set +93 / +89 against +1.2, 3 test years), AMD (lin_set +69 / +69 and mlp_set +63 / +58 against +47, pass), AAPL (pca16_mlp +10 / +6 against -15 over 6 test years, passes, where the live AAPL strategy makes -61), NIKKEI (lin_set +14.5 / +14.7 against +6.4 over 8 test years, fails the bar; live +0.3), BRK_B (9 forms +7.6 to +14.6 against +6.5), SP500 (6 dropout / random-input forms -0.1 to +2.8 against -1.4 over 14 years, none passes; the many-weight forms lose 22-40%/yr), EUR_USD (15 forms, +0.4 to +44 against -4.1 on 2014, 2015, 2022; IC 0.03-0.05, no input stands out on train years: no leak found, 3 test years). Nothing in the app changed besides EUR_USD's record. |
| 2026-12-11 | Retrain trains networks too and keeps the best of both | User: "When an asset is trained then it should train network and evolved and pick the best". `retrain_pick.py` now runs `scripts/research/nn/retrain_nn.py` after the group test: 9 network forms (RETRAIN_FORMS) x 12 networks on the same data, evo_choose.m's three candidates per form, scored on the positions the app's engine computes from each network written on the inputs, then ONE chooser (evo_choose.m's rule) over the live strategy (scored in Python), the evolution's candidates and the networks'. A network winner is written by `retrain_nn --export` only when the app's engine gives the training's position on every day. The app runs network files (`core/evo_strategy.member_raw`: raw = W2 . GELU(z W1 + b1) + b, the same rule after it), explains them (integrated gradients from a day at the train means; average effect per input) and the tab and Retrain panel show the kind and the best of each kind; `evo_choose.m` skips a network live file. Trial of the network step on AAPL (not exported, nothing in the app changed): 6.1 min on the GPU; pick pca16_mlp average of the 12 that pass train and validation, worst score +0.229, passes on all three, test +9.6%/yr against hold -15.4 and the live AAPL strategy's -61 (fails); app engine = training on all 11,223 days (largest gap 3e-8); staged file 3.0 MB. 311 tests pass (13 new in `tests/test_retrain_nn.py`). |
| 2026-12-11 | Cards, posts, journal and docs name both kinds | User: "make sure all documentation and description mentions both types of training and that it's actually implement in live cards and partial closes of trade and such". The reading carries `strategy_kind` / `strategy_candidate` (`evo_strategy.kind_of`, `strategy_label`); the card header and reasons, badges, the Discord title / field / footer, the close and REDUCE posts, the journal's partial-close text and every strategy exit (`exit_strategy`, saved on the row) say *evolved strategy* or *network strategy*; the matrix card's held-out line and Settings' trading table show the kind. The tab is now *Strategies*; README, the in-app guide, both playbooks, the API descriptions and module docs describe both kinds and the Retrain that trains both. Trade logic was already kind-agnostic (positions and `strategy_id` only); `tests/test_network_trades.py` proves it: a network's reading, card, post, a REDUCE booked as a 75% partial close and the flat exit. 314 tests pass. |
| 2026-12-12 | AAPL: first Retrain of both kinds, a network replaces the failing evolved strategy | `retrain_pick AAPL --restarts 12 --procs 1` (seed 23720, 4 h 18 min: group test about 4 h, networks 5.2 min). Group test: `fam_ast` (7 of 12 leaders pass), its chooser pick `avg_fam_ast` worst +0.031 (passes; test -10.1%/yr vs hold -15.4). Networks: 5 of 9 forms pass; best `nn pca16_mlp avg_pass_train_val` worst +0.180 (10 members, 339 inputs; train +66.5 vs hold +30.0, validation +59.0 vs +20.6, test +4.3 vs -15.4 %/yr; test drawdown -78 vs hold -89). Old evolved strategy worst -2.197 (failed the bar): replaced by the network (backup `backups/evo_models_20261212_013251_640.zip`). App check: training vs app 2.8e-08 on 11,223 days; the app's own reading (`evo_strategy.refresh`, MATLAB inputs) matches training within the 4-decimal rounding of the saved history; reads LONG +0.675x after 2026-12-04. AAPL is not ticked for trading. |
| 2026-12-13 | Retrain of both kinds on the other 20 assets: 7 networks and 2 evolved strategies replace the old ones | User: "retrain all the other assets". `retrain_pick --restarts 12 --procs 2` in three runs (traded assets first): AMD NVDA GOOGL GOLD ETH BTC (seed 65887, 6 h 16 min), NIKKEI SP500 JPY_USD KR200 US10Y (seed 88429, 7 h 47 min), NASDAQ INTEL SAMSUNG BRK_B COPPER WTOIL META EUR_USD XMR (seed 16447, 10 h 1 min); backups `evo_models_20261212_151330_292.zip`, `evo_models_20261212_230030_363.zip`, `evo_models_20261213_090131_102.zip`. **Replaced** (test %/yr against hold): NVDA network `lin_set` average of 12 (+94.3 / +1.2; test drawdown -84 against -90), GOOGL network `lin_rand32` single (+58.6 / +13.9), ETH network `mlp_rand16` single (+51.1 / -2.8), SP500 network `mlp_rand48` average of 4 (+4.2 / -1.4 over 14 test years; drawdown -38 against -64), JPY_USD network `mlp_rand48` single (+12.3 / -3.1), WTOIL network `mlp_rand48` average of 12 (+65.5 / +47.4), META network `lin_rand32` average of 10 (+45.0 / +23.1), COPPER evolved `avg_fam_ast` (+31.6 / +14.0), EUR_USD evolved `avg_base` on the repaired closes (+15.0 / -4.1; the old one failed the bar). **Kept**: AMD, GOLD, BTC, KR200, NASDAQ, XMR (still the best; XMR's is its 2026-12-05 file, `fam_xm`), NIKKEI, US10Y, INTEL, SAMSUNG, BRK_B (nothing new passes the bar; their strategies fail it too). Every replaced file checked again after the run: the app's engine gives the training's position on every day (largest gap 4e-7). With AAPL, 8 of 21 assets now trade a network. The open trades change at the app's next run: ETH's short flips to long, NVDA's long falls from 1.09x to about 0.03x, GOOGL's short grows from 0.41x to 1.65x (on the prices up to 2026-12-04 / 12-07). Fixed: `export_strategies.main` returned nothing when the Python = MATLAB check failed, so the Retrain would have said *replaced* with the old file still there; it now returns the assets not written and `train_assets --export-choice` exits 1 (Retrain: *export_failed*), tested. |
| 2026-12-13 | The app after a Retrain: no old reading shown as the new strategy's; first card after it; checked end to end | User: "Make sure readme and api. And everything is working in the app". A Retrain replaces the strategy file, not the saved reading, which stays the old strategy's until the asset is run (a traded asset by the daily job; an untraded one only when run by hand: SP500's was from 2026-11-27). `evo_strategy.reading_is_current` (the reading's `strategy_id` against the file's): the card is NO TRADE with *its saved reading was made by the strategy it had before its last Retrain (run the asset)*, named by the file's kind; the Strategies tab shows the new file without the old reading, history and drivers (`reading_note`, *run the asset*); the chart is not drawn from it. The journal is unchanged (it keeps every published reading, whichever file made it). The first card of a new file starts today's order from the position PUBLISHED on the bar before by the old file (`_evo_prev_as_published`), not from the new file's recomputed history: in the test run ETH's card said *ADD 4.4% to your open LONG* where the old SHORT had just been closed; now *CLOSE your whole SHORT, then OPEN a LONG of 161.38%*. README, the in-app guide and the API describe networks without a hidden layer (NVDA, GOOGL, META), the approximate split of a hidden-layer network's score and the *run the asset* state. Checked in a sandbox copy of the app (Discord webhooks removed, its own journal and readings): a Scenario 1 run of ETH, NVDA, GOOGL, SP500, META, COPPER on prices to 2026-12-11 / 12-12 read each new strategy (*Reading the network strategy for NVDA*), booked ETH's SHORT closed at the 2026-12-12 close (+2.42%, *network strategy*) and a LONG of 1.61x, ADDs on NVDA (1.09x to 1.17x) and GOOGL (0.41x to 1.24x); the Strategies tab, the detail with integrated gradients (within 2e-5), the chart, the Market Matrix cards and the Retrain panel show both kinds. 318 tests pass (3 new). |
| 2026-12-13 | Recheck before trading real money: five fixes, the rest confirmed | User: "recheck everything again please its my money on the line :)". **Confirmed**: the full suite; all 21 strategy files load, and the app's engine equals an independent re-implementation of the rule on 400 bars of each (largest difference 9e-16); the backtest holds position(t) from the close of t to the close of t + 1; the inputs use trailing windows, a causal FFT, Fibonacci pivots confirmed before use, other markets strictly before the row's date and calendar / astral values known in advance; a point-in-time replay (MATLAB export_evo_features cut at 11 dates over the last 45 bars of all 21 assets, every later bar removed) against the full history; the real journal's rules on a sandbox copy (6 open trades from Dec 7, Discord removed). **Fixed**: (1) the newest bar's 4 Fibonacci hold-state inputs read *no trade held* when no bar came after it (a reading before the US session) where the backtest says held: AMD's live position was off by up to 0.16x, US10Y's by 1.9x; now every input and position equals the full history's on all 462 replayed rows (`evo_inputs.fib_features`; tests/test_evo_inputs_newest_bar.py). (2) BTC, ETH and XMR files lacked Dec 10 and 12, and their bars from Dec 7 on were 24-hour ticker windows from the live-quote updater (Binance: Dec 7 close 47428.06, file 47638.45): `data_is_current` refuses a 24/7 history missing a day of the last 30, which forces a download (tests/test_data_engine.py). (3) *Post to Discord* read the cached prices; it downloads first, as a Run does. (4) A run downloaded only the asset's own prices, not the other markets its xm_ inputs read (SP500's file ended Dec 4): with those files NVDA read 1.17x instead of 1.45x, BTC 1.21x instead of 1.45x and AMD the other side; a run now downloads them first (reused for 10 minutes within a Run all) and stops on a stale one (tests/test_reference_markets.py). (5) After days with no run the card's order started from the journal's size, which holds the resizes it booked on the unpublished bars (BTC: REDUCE from 164.46% where the Dec 7 card said 151.96%; AMD: *CLOSE your whole SHORT* where the user held a LONG): it starts from the last published card (`evo_strategy.last_published`; tests/test_skipped_runs_card.py). Also: BRK_B and US10Y, exported before files carried the fair-bar flag, read as passing while the Retrain's test of them failed by a hair (worst -0.0009, -0.0001): the five old files state the latest verdict (strategy ids unchanged) and a Retrain records it on a strategy it keeps (tests/test_evo_retrain.py, tests/test_evo_strategy.py). **Kept as caveats**: the test years take part in the final pick (the best worst of train, validation and test among about 30 candidates), so their numbers flatter; several test sets are one year (ETH 2019, BTC 2024, META 2021); the journal books what the strategy did on days with no run (README, Journal). |
