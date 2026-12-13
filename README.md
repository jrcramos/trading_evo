# Evo Trading Hub

[![Strategies](https://img.shields.io/badge/Engine-Evolved%20or%20network%20strategy%20per%20asset-6366F1?style=flat-square)]()
[![Inputs](https://img.shields.io/badge/Inputs-MATLAB%20make__inputs-ED6B23?style=flat-square&logo=mathworks)]()
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20FastAPI%20Web%20Terminal-38BDF8?style=flat-square)]()
[![Alerts](https://img.shields.io/badge/Broadcast-Discord%20Rich%20Embeds-5865F2?style=flat-square&logo=discord)]()

A local web app that watches **twenty-one markets** and, once a day after the close, tells you what to do in each of them. Every asset
is traded by **its own strategy**, of one of two kinds: **evolved** (found by evolution, REvo) or a **network** (one hidden layer, or
one weight per input, trained by Adam on the same rule). Each asset's Retrain trains both and keeps the best: since the Retrain of
2026-12-13, 8 of the 21 trade a network (AAPL, NVDA, GOOGL, ETH, SP500, JPY_USD, WTOIL, META) and 13 an evolved strategy. Either way it
is a fixed formula over 16 to 339 daily inputs that gives a **position every day** (long, short or flat, and its size). The card gives the order in % of the asset's capital and in dollars, the leverage to set, the margin, the stop and
what to change today. There is no take-profit and no exit date: a trade ends when the strategy goes flat or changes side.

Every trade is tracked in a cost-aware journal as a forward trade. The hub places no orders and nothing here is financial advice.

> This repository was split from `knn_trading_bots` on 2026-12-03 and has no KNN in it: no KNN models, forecast fan, TimesFM,
> mixture-of-experts range, Backtest tab or Risk-Managed Portfolio. MATLAB is used only to compute the strategies' inputs.

**Contents:** [Quick start](#-quick-start) · [Daily routine](#-daily-routine) · [How a strategy decides](#-how-a-strategy-decides) ·
[The fair bar](#-the-fair-bar) · [Reading a card](#-reading-a-card) · [Journal and exits](#-journal-and-exits) · [Settings](#-settings) ·
[Discord](#-discord) · [Backups](#-backups) · [REST API](#-rest-api) · [Repository](#-repository-structure) · [Maintenance](#-maintenance--troubleshooting)

---

## 🚀 Quick start

| You need | Notes |
|---|---|
| Windows 10/11 and **Python 3.10+** (tested on 3.12) | `pip install -r requirements.txt` |
| **MATLAB R2025b** | `matlab` must be on the PATH: a run calls `matlab -batch` to compute the strategies' inputs (`make_inputs.m`, a few seconds an asset) |
| An internet connection | Prices come from Yahoo Finance (live crypto quotes also from Binance) |

**Launch:** double-click [`run_hub.bat`](run_hub.bat). It starts the server and opens the web terminal at **http://127.0.0.1:8000**.
Leave the black window open: it *is* the server (`Ctrl+C` stops it). Everything below happens in that web page.

The twenty-one assets: **BTC, ETH, SP500, GOLD, JPY_USD, NVDA, GOOGL, BRK_B, WTOIL, US10Y, EUR_USD, COPPER, NIKKEI (JP/Nikkei 225),
NASDAQ, INTEL, KR200, AAPL, AMD, META, SAMSUNG, XMR**. Every one has a strategy file in `models/evo/`. You choose the ones you trade
under **Settings → Trading**. Adding an asset: [`ASSET_PLAYBOOK.md`](ASSET_PLAYBOOK.md); it trades once it has a strategy
([`EVO_STRATEGY_PLAYBOOK.md`](EVO_STRATEGY_PLAYBOOK.md)).

| Tab | What it is for |
|---|---|
| 📊 **Market Matrix** | One card per asset: today's side, the order, leverage, margin, stop, *Today*, the held-out record. **Your daily glance.** |
| 📈 **TradingView Studio** | Price charts: 9 chart types, log / % scales, 1D / 1W / 1M bars, 100+ indicators, 65+ drawing tools, layouts, compare, replay ([docs/STUDIO.md](docs/STUDIO.md)) |
| 📑 **Trade Journal** | Every card the hub logged and every tracked trade: open, closed, resized |
| 📈 **Live PnL & Performance** | Open trades marked to the market, realized results, the equity curve |
| 🧬 **Strategies** | Per asset: whether it is evolved or a network, the formula as a scheme, what each input does, which inputs pushed today's reading, the record on train / validation / test years |
| ⚙️ **Settings** | Capital, the *Trading* table, schedule, Discord, API key, backups |
| 📖 **How It Works** | The in-app guide, starting with the daily routine |

---

## ▶ Daily routine

| When | What you do | Where |
|---|---|---|
| **Once a day, after 00:00 UTC** | **MODE: Scenario 1 · Today's Reading**, **TARGET: All Assets**, press **Run All** and wait for the banner to finish (or switch on the daily auto-run). Only the assets ticked under Settings → *Trading* run. | Header |
| After the run | Do what each traded card's **Today** line says on the exchange: *OPEN*, *ADD X%*, *REDUCE X%*, *FLIP* (close the whole old side, then open the new one), *KEEP*, *CLOSE* or *STAY OUT*. | Market Matrix |
| While trades are open | Nothing. The journal closes a trade at the close where the strategy goes flat or changes side, or at its stop, and Discord gets an alert. | Performance, Trade Journal |
| Now and then | Read the **Strategies** tab; Retrain an asset there (evolution and networks, the best kept); take a backup snapshot. | Strategies; Settings |

**Why after 00:00 UTC.** A strategy reads only **closed** daily bars. After 00:00 UTC the previous session is final for every asset, so
that is the earliest moment a run has all of yesterday. A second run on the same day reads the same bar.

**What one run does for each asset:** refreshes the prices, and those of the other markets its strategy reads (it refuses to trade on
stale or gapped data; a crypto history must have every day of the last 30), recomputes the strategy's inputs
(MATLAB `make_inputs`), reads the position after the last closed bar, lets the journal book what that bar ended (flat, flip, resize),
builds the card, opens a journal trade for a new side and posts to Discord. An asset that is not ticked under *Trading* gets its card
but nothing is journaled or posted.

**Scenario 2 · Full Reset** downloads every price bar again, then does the same as Scenario 1. Use it when a price history looks wrong,
not daily. It does not retrain anything: training a strategy is research ([EVO_STRATEGY_PLAYBOOK.md](EVO_STRATEGY_PLAYBOOK.md)).

The banner shows progress, a live log and a **Cancel** button (it survives a page refresh). Cancel stops every run in flight; nothing
they produce afterwards is journaled or posted.

**Let it run by itself:** Settings → tick the daily auto-run, set the time (UTC; about 00:30 is good), **Save**. The hub window must be open
and the PC awake. On weekends only the crypto assets run. If you open the hub after the time and today's run has not happened, it runs
once straight away. The **trade monitor** (on by default, every 30 minutes) checks open trades against the strategy's rule and the stop
with live quotes and posts closure alerts.

---

## 🧬 How a strategy decides

One file per asset, `models/evo/<ASSET>.json`. After every closed daily bar the app recomputes the inputs from the price files: the
`make_inputs.m` price signals (trend, momentum, volatility, volume, cycles, macro), 16 Fibonacci readings and, per asset, extra groups
(other markets, calendar, astrology; `models/evo/input_groups.json`). Each input is standardised with the mean and spread of the asset's
**train years only**. Then:

```
score(t)    = EMA_smoothing( z(t) · w / √F + bias )
position(t) = sign(score) × min(emax, gain × max(0, |score| − dead_band)) × lev
```

`w` is one weight per input (+ pushes long, − pushes short), the dead band keeps the strategy flat on a weak score, and gain / emax / lev
turn the rest into a size in units of the asset's capital (1.5 = a position worth 1.5 times it). A strategy may be the average of several
members: the trade is the **average of their positions**, not the sign of their average score. Training tests each asset both ways: one weight
per input, and one weight per input **family** (trend, oscillators, volatility, volume, each macro series, each other market, ...;
17 to 34 families). A family strategy is saved as the same strategy on the inputs, so it is traded and explained like any other. The **Strategies** tab draws this
per asset and splits today's score into the inputs that pushed it.

A **network** strategy (since 2026-12-11) uses the same inputs, standardising, smoothing, dead band and sizing; only the score differs:

```
raw(t) = GELU( z(t) · W1 + b1 ) · W2 + b        (one hidden layer, trained by Adam; then the same smoothing and sizing)
raw(t) = z(t) · w / sqrt(F) + bias               (no hidden layer: the evolved formula, its weights trained by Adam instead)
```

Its card, Discord post and journal rows say *network strategy*; it opens, adds, reduces (a REDUCE books a partial close) and closes
exactly like an evolved one. Today's split of the score into inputs is exact for an evolved strategy and a network without a hidden
layer; for one with a hidden layer it is integrated gradients, which add up to the score within a small residual.

---

## 📏 The fair bar

Per asset, an evolutionary search (REvo, `scripts/research/evo`) and networks trained by Adam (`scripts/research/nn/retrain_nn.py`) look
for a strategy that beats **both** the asset's own 1x buy-and-hold
and a constant position of the strategy's own average size, with a largest fall no deeper than buy-and-hold's, on the **train**, the
**validation** and the **test** years. The years are a fixed permutation of whole years per asset, drawn once (`<ASSET>_year_splits.json`).
The search and the networks' training see train and validation years only; the test years are only checked. One chooser takes the best
of the old strategy, the evolution's and the networks' (`scripts/research/evo/retrain_pick.py`). Costs, funding and liquidation are in every number.

A Retrain replaces a strategy only when the new one passes the bar and beats it; an asset without any strategy gets the best found,
**flagged** if it fails: *fails the bar* on its card, in Discord, in the Strategies tab and in Settings. Such a strategy is traded only if
you tick it under *Trading*. After a Retrain replaces a strategy, the asset's card and the Strategies tab say *run the asset* (no trade)
until a run reads the new strategy: the saved reading is still the old one's. A traded asset is run by the daily job.

---

## 🃏 Reading a card

| Line | Meaning |
|---|---|
| **Badge** | LONG / SHORT (today's side), FLAT (no position), HOLD (a trade is already open), CLOSE (close the whole position), NOT TRADED (not ticked) |
| **Today** | OPEN, ADD X%, REDUCE X%, FLIP, KEEP, CLOSE or STAY OUT, with how long the strategy has held this side. ADD / REDUCE X% is a % of your **open position**: *ADD 80%* = make it 1.8 times as large, *REDUCE 33%* = close 33% of it. A change under 5% of the share says KEEP |
| **Order** | The position's value in % of the asset's capital and in dollars on it (Settings *Capital per Traded Asset*, $100): the size you type in |
| **Set lev / Margin** | The leverage to set (isolated, never under Settings *Lowest Leverage the Exchange Accepts*, 2x) and the margin to hold. Above 1x the asset's whole capital backs the position, as it was tested. At 1x or less the card says set 2x and add margin up to the order's whole value, which is the tested 1x backing. When an open position only changes size the card gives the margin it should hold in total |
| **Stop** | The move that would take the asset's whole share; *none* when the position is 1x or less |
| **Kind** | *Evolved* or *Network* on the held-out-years line, and in the card's header, the Discord post and the journal: how the asset's strategy was trained |
| **Held-out years** | Growth a year on the test years (never used in the fit) and the validation years, against holding the asset, and the largest fall |

Scale the % to the money you really put on the asset. A card whose reading is missing or a bar behind says so and takes no trade; it never
trades on a guess.

---

## 📑 Journal and exits

The strategy was tested holding exactly its position after every daily close, so the journal follows the same rule:

* **Open** when the strategy takes a side on a traded asset. One position per asset: an opposite reading while a trade is open becomes
  *CLOSE YOUR WHOLE LONG / SHORT* advice.
* **Resize** when the size changes by 5% of the share or more: a REDUCE is booked as its own closed row (it counts in wins / losses and
  dollars), an ADD is a new lot at that close.
* **Close** the whole position at the close of the bar where the strategy reads flat or the other side (exit reason *strategy flat* /
  *strategy flip*), or earlier if a bar touches the stop. A side change opens the new side in the same run.
* **Only settled bars**: a close waits until a price download after that bar, so a live price is never booked as a close.
* **Published readings decide**: the readings each run published come first, so a retrain or a data repair cannot close a trade on a day
  the app never said flat. Without a usable reading a trade stays open, marked to the market.
* **Days with no run**: the journal still books what the strategy did on those bars (its resizes, part-closes and exits, from the
  recomputed history), as it was tested. Nobody was told, so the first card after them starts its order from what the **last card**
  said: *REDUCE from* the size that card gave, or, when the journal closed that trade on a skipped day, *CLOSE YOUR WHOLE ...* then
  *OPEN* the new trade. Run every day after 00:00 UTC and the journal and your exchange stay the same.

A trade opened before this repository existed (from the KNN) has no rule here: it is marked to the market with the status
*close it by hand*. Close it with its **Close Trade** button in the Trade Journal once you closed it on the exchange.

---

## 🔧 Settings

| Setting | Default | What it does |
|---|---|---|
| Base Trading Capital (USD) | 1,000 | The account size behind the journal's and the Performance page's dollar figures |
| Capital per Traded Asset (USD) | 100 | Every card's dollars are on this, whatever else you trade |
| Lowest Leverage the Exchange Accepts | 2x | The card never says to set less (Hyperliquid's minimum) |
| **Trading** table | every asset | One row per asset: a *Trading* tick, the strategy (members, inputs, *fails the bar* chip), its test years and today's reading. Only ticked assets run in the daily Scenario 1, open journal trades and post to Discord |
| Daily auto-run / time (UTC) | off / 18:00 | Runs Scenario 1 for the ticked assets once a day and posts to Discord; about 00:30 is good |
| Trade monitor / frequency | on / 30 min | Checks open trades with live quotes and posts closure alerts |

Discord webhooks, the API key and backups have their own panels on the same page. `config/app_settings.json` holds the saved settings and
secrets: it is git-ignored, never share it. Settings from the KNN app (margin, trend sizing, gates, `evo_assets`) are ignored.

---

## 💬 Discord

Under **Settings → Discord**, **+ Add channel** once per channel, paste its webhook, choose what it receives and switch it on:

| Purpose | Receives |
|---|---|
| **All trade cards** | Every card from a run, flat ones included |
| **Active entries only** | Only cards that open or change a position |
| **Closed trades** | *Strategy went flat / changed side*, stop and reduce closes (green for a win, red for a loss) |

Each post has the strategy's chart (price with long / short days shaded, position below), the whole card as a text file
(`<ASSET>_<date>_card.txt`) and the main lines as fields: the strategy's reading, the order, leverage and margin, the record on the test
years, and the *did NOT pass the fair bar* warning where it applies. A run you start by hand posts too; opening a card does not.

---

## 💾 Backups

**Settings → Backups** creates, downloads, deletes and restores zip snapshots (atomic, SHA-256 manifests, a safety snapshot before every
restore, path-traversal protection).

| Profile | Contains |
|---|---|
| `essential` | The trade journal, settings, asset registry, the strategies' signal files and year splits |
| `models` | The strategy files (`models/evo/`) |
| `full` | Both |

From a terminal: `python run_hub.py --backup essential --note "..."`, `--backup-all`, `--list-backups`, `--restore <zip>`.

---

## 🌐 REST API

Interactive docs: **Swagger UI** [`/docs`](http://localhost:8000/docs) and **ReDoc** [`/redoc`](http://localhost:8000/redoc). `GET`
endpoints need no key. Mutating calls need the API key as `X-API-Key: <key>`, `Authorization: Bearer <key>` or `?api_key=<key>`; the web
page gets it automatically on localhost. The server listens on `127.0.0.1` only and answers only requests addressed to `localhost` /
`127.0.0.1`; set `OMNIKNN_ALLOWED_HOSTS` (comma-separated) to allow another name. (The `OMNIKNN_*` variable names were kept from the KNN app.)

| Area | Endpoint |
|---|---|
| **Strategies** | `GET /api/evo/explain` (every asset's strategy, today's reading and record), `GET /api/evo/{asset}/chart.png` |
| **Market & assets** | `GET /api/assets`, `GET /api/assets/{id}/signal`, `POST /api/assets`, `DELETE /api/assets/{id}`, `GET /api/assets/{id}/history`, `GET /api/assets/{id}/studio`, `GET /api/studio/indicators/catalog`, `GET /api/live-prices`, `GET /api/readings/refresh-status` |
| **Runs & jobs** | `POST /api/jobs/start?scenario=1\|2&asset_id=ALL\|BTC,ETH`, `GET /api/jobs/active`, `GET /api/jobs/{id}`, `POST /api/jobs/{id}/cancel`, `POST /api/pipeline/run/{asset}`, `POST /api/pipeline/run-all`, `POST /api/signals/dispatch/{asset}` |
| **Journal** | `GET /api/journal`, `GET /api/journal/export`, `POST /api/journal/reconcile`, `POST /api/journal/{id}/close`, `GET /api/journal/fills`, `PATCH /api/journal/{id}/fill`, `GET /api/performance` |
| **System** | `GET /api/status`, `GET /api/scheduler/status`, `POST /api/scheduler/trade-monitor`, `GET\|POST /api/settings`, `POST /api/settings/test-webhook`, `/api/backups/*`, `/api/auth/*`, `GET /api/system/code-status`, `POST /api/system/restart` |
| **WebSockets** | `/ws/live-quotes` (the price ribbon), `/ws/pipeline` (job progress) |

---

## 📁 Repository structure

```
trading_evo/
├── run_hub.bat / run_hub.py        # 1-click Windows launcher; server + optional CLI (scenarios, backups)
├── matlab_engine/
│   ├── make_inputs.m               #   The strategies' price signals (causal, closed bars only)
│   ├── export_studio_indicators.m, get_historical_data.m
│   └── data/                       #   Price CSVs, <ASSET>_evo_signal.json, year splits, evo_features/<ASSET>_features.mat
├── models/evo/                     # One strategy per asset (<ASSET>.json) and input_groups.json
├── core/
│   ├── pipeline.py                 #   One run: prices → inputs → strategy reading → card → journal → Discord
│   ├── evo_strategy.py, evo_inputs.py, evo_extra_inputs.py, evo_explain.py   # Reading, sizing, card; inputs; extra groups; the tab's data
│   ├── journal.py, price_settled.py, trade_costs.py, risk_limits.py          # Tracked trades (net of costs), settled bars, one position per asset
│   ├── data_engine.py, year_splits.py, app_settings.py                       # Prices + staleness guard + Studio; fixed year splits; settings
│   ├── indicator_catalog.py, export_make_inputs.py                           # Studio indicators
│   └── notifier.py, scheduler.py, job_manager.py, backup_manager.py, portfolio_analytics.py
├── api/                            # FastAPI app and routers
├── web/                            # index.html, css/, js/ (app/: the client in plain scripts, see web/js/app/README.md)
├── scripts/research/evo/           # How strategies are made (REvo, fair bar, group test, export, the Retrain's chooser)
├── scripts/research/nn/            # Networks trained by Adam on the same rule (retrain_nn.py: the Retrain's network step)
├── config/                         # assets.json (registry), app_settings.json (git-ignored)
├── journal/                        # trade_journal.db (SQLite), trade_journal.txt
├── data_cache/, backups/           # Cached prices; zip snapshots
└── tests/                          # pytest
```

---

## 🧰 Maintenance & troubleshooting

**Making a strategy again, or for a new asset:** [EVO_STRATEGY_PLAYBOOK.md](EVO_STRATEGY_PLAYBOOK.md)
(`python -m scripts.research.evo.train_assets <ASSET>`).

**Tests** (run them in a *copy* of the project, not the one you trade from: the app posts to Discord and reconciles the real journal, and
`config/app_settings.json` holds secrets; `tests/conftest.py` puts back the real files a few tests still touch):

```bash
python -m pytest
```

**Optional command line** (everything is also in the web app): `python run_hub.py --scenario 1 --asset ALL [--discord]`,
`--scenario 2 --asset BTC`, `--port 8001`, `--no-browser`.

| Symptom | What to do |
|---|---|
| *Price data for X is not current* | The history is stale or gapped. Run again; if it persists, check the connection or run a Full Reset for that asset. |
| A card says *no reading* or *a bar behind* | The strategy has not read the last closed bar (the asset was not run today, or MATLAB failed). Run Scenario 1 for it. |
| `matlab` not found | MATLAB R2025b must be installed and `matlab` on the PATH. |
| Port 8000 is busy | Start with `python run_hub.py --port 8001`. |
| Scheduled run did not happen | The hub window was closed or the PC asleep; open it (it runs once straight away if the time has passed). |
| An amber notice *The app's code was updated* | Press **Restart the app** in the notice: the hub reloads its Python code and the page comes back by itself. |

**Honest limits.** A handful of held-out years per asset cannot prove a small edge; costs are modelled, not your broker's; the journal is a
record of the hub's cards, not of your account. Nothing here is investment advice.
