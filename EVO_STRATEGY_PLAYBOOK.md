# Evolved strategies: how they are made, repeated, and added for a new asset

The **trade module "evolved strategy per asset"** (README: *Trade module*) lets one evolved strategy per asset decide LONG / SHORT / flat
and the size, while the KNN keeps drawing the ranges. This file is the recipe for making those strategies again: for an asset that has
one, for an asset that found none, or for an asset you have just added.

Everything needed is in this repository:

| What | Where |
|---|---|
| The optimiser (REvo) | `scripts/research/evo/revo/` (a copy of the user's `Evolutionary_algorithm` repository; see its `README.md` for the commit) |
| The strategy, its score and the rule it must pass | `scripts/research/evo/*.m` (`evo_returns`, `evo_fair_scores`, `evo_objective_watch`, `run_evo_until`, `run_evo_assets`) |
| The inputs | `scripts/research/evo/export_evo_features.m` (MATLAB `make_inputs`) and `prep_evo_data.py` (Fibonacci readings, standardising) |
| The whole routine in one step | `scripts/research/evo/train_assets.py` |
| The result the app reads | `models/evo/<ASSET>.json` |
| The app side | `core/evo_strategy.py`, `core/pipeline.py` (`_apply_evo_module`), `core/notifier.py`, Settings → Trade module |

Run outputs (logs, every leader of every restart, daily positions, the report) go to `scripts/research/_work/evo/` and are **not** in
git. Only the strategy files are.

---

## What a strategy is

One vector per asset: a contribution for each of 230 daily inputs (the 214 price signals of `matlab_engine/make_inputs.m` and 16
Fibonacci readings; **no KNN reading**, because the KNN's walk-forward files are written at training time and not daily), plus four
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
2. builds one dataset per asset without KNN readings, standardised on the train years;
3. evolves each named asset under the fair bar until a strategy passes or the hours run out;
4. writes the daily positions and the behaviour report of the run (`scripts/research/_work/evo/runs/live_report.csv`,
   `scripts/research/_work/evo/live_report.png`);
5. writes `models/evo/<ASSET>.json` **for the named assets only**, and only if the app's Python engine gives the same position as MATLAB
   on every day of the history. An asset that finds no winner keeps the file it had, or stays without one (it then trades on the KNN).

Rules when repeating:

- **Do not run it while a Full Reset or the MoE retrain is running** (one MATLAB job at a time; the GPU is not used here, the CPU is).
- **Read the report before ticking the asset.** Passing the rule is the minimum. Look at the test-year growth against hold, the largest
  fall, the share of days in the market (a strategy in the market on a few percent of the days rests on a handful of trades) and how
  often it changes side.
- **Retraining replaces the strategy.** A new run for an asset that already has a file overwrites it with whatever passes first under
  the new seed. If a position is open on that asset, the next daily run reads the new strategy and may advise closing it.
- **After a price repair or a Full Reset of an asset**, its existing strategy still works (its standardising numbers are frozen in the
  file), but it was evolved on the old prices: retrain it if the repair was large.
- Commit the changed `models/evo/*.json` (a code commit, not a `data:` commit).

## A new asset

Do the whole of `ASSET_PLAYBOOK.md` first. The strategy needs the asset's price file and its fixed year permutation
(`matlab_engine/data/<ID>_year_splits.json`), which the first Full Reset writes. Then:

1. `python -m scripts.research.evo.train_assets <ID>` (or ask Claude).
2. Read the result lines and the report. No winner: try `--hours 4`, or leave the asset on the KNN.
3. Settings & Alerts → Trade module: the asset now appears in the list with its record. Tick it if you want the strategy to trade it.
4. Commit `models/evo/<ID>.json`.

Nothing else has to be registered: the Settings list, the daily run, the card and the Discord post all follow the files in `models/evo`.

## Removing an asset

Untick it in Settings, delete `models/evo/<ID>.json` and `matlab_engine/data/<ID>_evo_signal.json`. The other assets' strategies do not
change (BTC is the leverage reference: if BTC itself is removed, retrain all).

---

## What the app does with a strategy every day

For a ticked asset the daily run recomputes the inputs from the fresh prices (about 20 seconds), computes the position after the last
closed bar and writes `matlab_engine/data/<ASSET>_evo_signal.json`. Then:

- **Card:** the strategy's section on top (side, position, since when, size as % of capital, stop), the KNN's card below as ranges only.
- **Sizing:** capital split evenly over the strategy assets; the position is in units of the asset's share; margin = the asset's WHOLE
  share (2026-11-13, as tested), so the effective leverage is the position; the card names the whole leverage to set on the exchange,
  with margin added up to the share. No take-profit. The only stop is the move that would take the asset's whole share.
- **Discord:** the title says what the newest closed bar changed (open, hold, size change, side change, went flat, no reading). The
  first image is the strategy's own chart (price with long / short days shaded, position below). The KNN's forecast chart follows in a
  second block labelled as ranges only. The fields give position, entry, stop, size and the strategy's test-year record; the KNN's
  target, stop, leverage check and accuracy are left out because they do not belong to this trade.
- **Exits (2026-11-13):** when the strategy reads flat or the other side after a close, the WHOLE position goes at that close, as tested.
  The journal closes the whole trade there (exit reason strategy_flat / strategy_flip), the card says "CLOSE YOUR WHOLE ...", and a
  side change opens the new side in the same run. No 21-bar horizon. Published readings decide first; the recomputed history only
  fills unpublished bars of the strategy file that opened the trade (see README, Trade module). A retrain changes `strategy_id`.
- **Missing or old reading:** NO TRADE with the reason. It never falls back to the KNN's call silently.

## Log

| Date | Change | Notes |
|---|---|---|
| 2026-11-11 | First set | 13 of 14 assets have a strategy (run `live`, no KNN inputs, fair bar, prices after the 2026-11-09 repairs). NIKKEI found none in 59 restarts and stays on the KNN. |
| 2026-11-11 | Second search: NIKKEI, EUR_USD, JPY_USD | NIKKEI: 4 hours, still none; stays on the KNN. JPY_USD: replaced (higher test-year growth, shallower test-year fall). EUR_USD: the new strategy passed but was weaker on train and validation years with the same test-year growth, so the first one was kept. |
| 2026-11-12 | Extra inputs tested, not adopted | Market-wide stress (the app's market panel) and crypto positioning (funding, perpetual against spot, open interest) as extra inputs: `extra_inputs.py`, `run_evo_inputs_test.m`. Same seeds, fixed restarts, no stop on a pass. Stress helped BTC and hurt ETH on their test years, and was worse on the SP500 and NVDA test years that have stress data; positioning changed little. The strategies keep their 230 inputs. |
| 2026-11-13 | Exits match the tested rule | Flat / flip closes the whole trade at that bar's close in the journal (one place: `core/journal.py _evaluate_evo_trade`, run right after the reading); no 21-bar legs; entry size and stop kept for P&L; readings logged as `published`; strategy fingerprint `strategy_id` so a retrain cannot close an open trade retroactively. |
| 2026-11-13 | Strategy replaces the KNN on its assets; per-asset choice | The KNN's cluster limit (2 per correlated group) had kept BRK_B's SHORT from opening; it no longer applies to strategy assets, and strategy trades use no KNN place. Open KNN trades on a strategy asset are handed to the strategy (`journal.adopt_into_evo`). A reading a bar behind the KNN's is read again after the MATLAB run. Settings: one table per asset with strategy vs KNN vs hold on validation and test years (`core/evo_compare.py`, rebuilt by `train_assets`); strategy better on both for 12 of 13, ETH mixed, so ETH went back to the KNN. |
