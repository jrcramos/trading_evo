# OmniKNN™ Trading Prediction Hub

[![MATLAB Engine](https://img.shields.io/badge/KNN%20Core-MATLAB%20R2025b-ED6B23?style=flat-square&logo=mathworks)]()
[![Ensemble](https://img.shields.io/badge/Models-63--KNN%20Ensemble-6366F1?style=flat-square)]()
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20FastAPI%20Web%20Terminal-38BDF8?style=flat-square)]()
[![Alerts](https://img.shields.io/badge/Broadcast-Discord%20Rich%20Embeds-5865F2?style=flat-square&logo=discord)]()
[![Evidence](https://img.shields.io/badge/Evidence-Honest%20Walk--Forward-F59E0B?style=flat-square)]()

A local web app that watches **twenty-one markets** and, once a day after the close, tells you what to do in each of them. Every asset is
traded by one of two **trade modules**, chosen per asset ([Trade modules](#-trade-modules-who-trades-each-asset); the selector under the
asset's name on the Market Matrix, or Settings):

- **KNN**: *over the next 21 trading days, LONG, SHORT or ABSTAIN?*, with entry, take-profit, stop-loss, risk:reward and position size.
- **Evolved strategy**: the asset's own formula gives a **position every day** (long, short or flat, and its size): the order in % of
  capital, the leverage to set and the margin, what to change today, no take-profit, and an exit when it goes flat or changes side.

On 2026-11-16 the strategy trades 12 assets and the KNN 2 (ETH, NIKKEI); the KNN draws the 21-day ranges for all of them. Every trade
is tracked in a cost-aware journal as a forward trade and judged against what simply holding the asset would have done. Next to the
signals sits a **risk-managed, long-only portfolio page** that forecasts nothing.

> [!IMPORTANT]
> **Track record.** Every backtest number this README used to quote was reset on 2026-10-07: the gates, the fan and the leverage rule have changed
> since, so those results no longer apply. From here on the record is the live one: the trade journal, the Performance tab's scoreboard and the forward ledger.
> The hub places no orders and nothing here is financial advice.

**Contents:** [Quick start](#-quick-start) · [Run it every day](#-run-it-every-day-for-advice) · [Reading the advice](#-reading-the-advice) · [Trade modules](#-trade-modules-who-trades-each-asset) · [How it works](#-how-it-works) ·
[Track record](#-track-record) · [Risk-managed portfolio](#-risk-managed-portfolio-the-trade-brain) · [Guard rails](#-guard-rails) · [Settings](#-settings-reference) ·
[Discord](#-discord) · [Backups](#-backups) · [REST API](#-rest-api) · [Repository](#-repository-structure) · [Maintenance](#-maintenance--troubleshooting)

---

## 🚀 Quick start

| You need | Notes |
|---|---|
| Windows 10/11 and **Python 3.10+** (tested on 3.12) | `pip install -r requirements.txt` |
| **MATLAB R2025b** with the *Statistics and Machine Learning* and *Parallel Computing* toolboxes | `matlab` must be on the PATH: the hub runs it as `matlab -batch` (one job at a time) |
| *Optional:* PyTorch (+ the `timesfm` package) | Switches on TimesFM and the pretrained network; a CUDA GPU makes TimesFM fast, the CPU works. Without them those two voices are simply absent (see the comments in `requirements.txt`), **but** an asset whose policy requires TimesFM's agreement (SP500, GOOGL and BRK_B today) then cannot issue a LONG: its card says *TimesFM says n/a* |
| An internet connection | Prices come from Yahoo Finance (live crypto quotes also from Binance), market context from public sources |

**Launch:** double-click [`run_hub.bat`](run_hub.bat). It starts the server and opens the web terminal at **http://127.0.0.1:8000**. Leave the black window open: it *is* the server
(`Ctrl+C` stops it). The daily routine below happens entirely in that web page; there is nothing to type.

The first time an asset is predicted (a new asset, or one with no model), it gets a Full Reset automatically: it trains once per year permutation and keeps the best one (see *How every model is trained*; GOLD about 25 minutes, SP500 about 4 hours on this PC). After that a daily run takes a minute or two per asset.
Discord is optional: add webhooks under **Settings & Alerts** when you want cards and closure alerts posted.

The twenty-one assets: **BTC, ETH, SP500 (^GSPC), GOLD (GC=F), JPY_USD (JPY=X), NVDA, GOOGL, BRK_B, WTOIL (CL=F), US10Y (ZN=F, 10-year Treasury note futures), EUR_USD (EURUSD=X), COPPER (HG=F), NIKKEI (^N225, shown as JP/Nikkei 225 = Hyperliquid's JP225), NASDAQ (^NDX, Nasdaq-100), INTEL (INTC), KR200 (069500.KS, the KODEX 200 ETF: Yahoo has no KOSPI 200 history; prices are the ETF's, about 100x the index, in KRW), AAPL, AMD, META, SAMSUNG (005930.KS, KRW), XMR (XMR-USD, Monero)** (the last seven since 2026-11-21). You choose the ones you trade under Settings > *Trading*. Add more with **+ Add Asset** in the header (checklist: [`ASSET_PLAYBOOK.md`](ASSET_PLAYBOOK.md)); a new asset is trained
automatically in the background.

| Tab | What it is for |
|---|---|
| 📊 **Market Matrix** | One card per asset, in the form of the module that trades it: the KNN's signal, levels and held-out accuracy, or the evolved strategy's order, leverage, stop and record. **Your daily glance.** |
| 🎯 **Forecast & Trade Card** | The full trade card, the 21-day forecast fan, the market-context line, TimesFM, the pretrained network and the **mixture-of-experts range** (cyan band and card), sizing, copy / post to Discord |
| 📈 **TradingView Studio** | Price charts with the matched historical analogs and the fan (dated by trading bar, so a stock's +21D is the card's exit date) and the signal's levels; 9 chart types, log / % scales, 1D / 1W / 1M bars; a searchable library of 100+ indicators (overlays or each in its own pane, settings under ⚙); 65+ drawing tools saved per asset (lines, channels, Fibonacci, Gann, pitchforks, positions, shapes, notes, patterns, cycles; Shift snaps to 45°, Ctrl+Z undoes); saved chart layouts; compare, replay. The price axis fits the bars in view while you zoom or pan; 1 YEAR is one calendar year for every asset. Full list: [docs/STUDIO.md](docs/STUDIO.md) |
| 🧪 **Backtest & Model Studio** | Per-asset backtest (the tuned figures are labelled optimistic, the walk-forward ones are the honest ones); run a Full Reset for one asset |
| 📑 **Trade Journal** | Every card the hub logged and every tracked trade: closed, active, abstained |
| 📈 **Live PnL & Performance** | The live scoreboard against "always long", open trades with a take-profit / stop-loss gauge, equity curve against benchmarks |
| 💼 **Risk-Managed Portfolio** | The weekly allocation page (long-only, volatility-budgeted; see below) |
| ⚙️ **Settings & Alerts** | Capital, risk, limits, schedule, Discord, API key, backups |
| 📖 **How It Works** | The in-app guide, starting with the daily routine |

---

## ▶ Run it every day for advice

### The short version

| When | What you do | Where | Time |
|---|---|---|---|
| **Once a day, after 00:00 UTC** | Set **MODE: Scenario 1 · Today's Prediction** and **TARGET: All Assets**, press the big button (it reads **Run All (Today's Prediction)**), wait for the progress banner to finish. Only the assets ticked under Settings > *Trading* run. (Or switch on the automatic daily run, see below.) | Header | 2 min of clicking, 15-20 min of waiting |
| After the run | Read the **Market Matrix**. **KNN asset:** ABSTAIN = do nothing; a new LONG or SHORT card is worth opening. **Strategy asset:** do what the card's **Today** line says (open, add X%, reduce by X%, flip, keep, close, stay out) at the order size, leverage and margin it gives. | Market Matrix → Forecast & Trade Card | 1-5 min |
| While trades are open | Nothing. KNN trades: the monitor closes them at take-profit, stop-loss or the 21st bar. Strategy trades: the journal closes them at the close where the strategy goes flat or changes side (or at its stop). Both post an alert. Look at the scoreboard when you like. | Live PnL & Performance | — |
| **Weekly**, after the last trading day's close | Compare *Holding* with *Target if rebalanced today*; trade toward the target at the next close. | Risk-Managed Portfolio | 5 min |
| **About once a quarter**, or when you add or repair an asset | **MODE: Scenario 2 · Full Reset**, then make a backup snapshot. | Header; Settings → Backups | roughly 1 h for nine assets (unattended; training measured 2026-10-14: GOLD about 2 min, SP500 15-30 min) |
| **Once a year** | Retrain the pretrained network and the range engine ([Maintenance](#-maintenance--troubleshooting)). | — | ~25 min + ~2-6 h |

### Why once a day, and why after 00:00 UTC

The KNN (and the pretrained network and the portfolio page) only ever use **closed** daily bars: a bar dated today (UTC) is still moving and is left out, and so is a bar whose volume is under 35% of the recent median
(a half-formed bar). A run at 09:00 and one at 21:00 on the same date therefore use *identical* features, regime and votes; only the live "entry" price differs (and with it the risk:reward the gates check). After 00:00 UTC the
previous session is final for every asset (the NYSE close, the crypto daily candle, the FX bar), so that is the earliest moment a run has all of yesterday's
information. Running more than once a day adds nothing. (00:00 UTC is 01:00 in UK / Portuguese summer time and 00:00 in winter.)

### What one daily run does for each asset (about 1.5-2 minutes)

1. Refreshes the price history and the macro series. It **refuses to forecast on stale or gapped data** ("Price data for X is not current"): re-run once and, if it persists, check the connection.
2. Takes the last closed bar, classifies its volatility regime, lets that regime's **21 KNN models** vote on the 21-day direction, and compares the vote with the regime's confidence threshold.
3. Runs six more KNNs over the full price history: **weekly** (weekly closes ending on the forecast day's weekday) and **2-, 3-, 4-, 5- and 6-bar** (every k-th daily close). Each has its own mean, median and P5 / P25 / P75 / P95. Since 2026-10-06 **the forecast fan is the bar-by-bar average of the seven KNNs' lines** (daily included, with its own analog band), and since 2026-10-07 the **take-profit is the P95** (P5 for a short) and **the stop-loss the P5** (P95), with a minimum risk:reward of 1:1.0 (Test 9: with the median as take-profit no call ever reached 1:1.2). Since 2026-11-09 those levels and the risk:reward are the **average of the 6 slower KNNs' (weekly, 2- to 6-bar) P95 / P5 at bar 21**, exactly the bracket `core/gate_tuner.py` replays for the card's *Tuned Gates ... backtest* line; before, the card judged the 7-KNN fan with the stop at the lowest point of its P5 path, a rule that was never replayed (its R:R differed by up to ±0.16 and its stop sat wider). The drawn fan is unchanged. Switch *Forecast fan = average of the 7 KNNs* off on the Settings page to go back to the previous fan: the daily KNN's median and mean with the **mixture-of-experts range** as the band (Python writes that range to `matlab_engine/data/<ASSET>_range_override.json` before MATLAB runs). On the chart image (`<ASSET>_forecast.png`, also sent to Discord) every forecast line starts at the last closed bar (blue square; the red dot is the live price), and the thin background lines are the analogs of the seven KNNs: each KNN's 5 heaviest (grey = daily, light orange = weekly, light pink = the 2- to 6-bar KNNs, 25 lines); the fan itself still uses all of them (since 2026-10-23; before that only the daily KNN's analogs were drawn, all of them). The y axis fits the price and the fan, so the most extreme analogs can run off the edge.
4. Builds the trade card: entry, take-profit, stop-loss, risk:reward, funding drag, Kelly sizes, a leverage table. Adds the other voices (market context, TimesFM, the pretrained network) and the mixture-of-experts range as *information*.
5. Applies the gates: risk gates, the **agreement gate** (a LONG / SHORT needs all seven KNNs to point the same way; Settings: *Trade only when all 7 KNNs agree*), the per-asset policy, the short-side policy, the position limits. Whatever blocks a call is **printed on the card**.
6. **On a strategy asset** (one traded by its evolved strategy): recomputes the strategy's inputs from the fresh prices (about 20 seconds),
   reads its position after the last closed bar, closes a strategy trade that went flat or changed side, and replaces steps 2 and 5's
   call with the strategy's: side, order in % of capital, leverage to set, margin, today's change. The KNN's fan and ranges stay.
7. Logs the card in the journal (an actionable card becomes a tracked trade), logs every voice's reading in the forward ledger, and posts to the enabled Discord channels.

Assets run one at a time (MATLAB is started once per asset and only one MATLAB job runs at once), so all nine take 15-20 minutes. The banner at the top of the page shows progress, a live log
and a Cancel button, and it survives a page refresh. **Cancel stops every run in flight**: the job, an asset of an earlier cancelled job
that was still finishing, a single-asset run. Their MATLAB processes are killed, and nothing they produce afterwards is journaled or posted
to Discord. The Forecast tab's **Today's Prediction** button runs the selected asset as a job too, with the same banner and Cancel.

### Let it run by itself

**Settings & Alerts → Portfolio & Risk Configuration**: tick **Enable Daily Automated Execution**, set the **Daily Execution Time (UTC)**, **Save**. A good value is **00:30**.
Things to know:

* The hub window must be open and the PC awake: the scheduler lives inside the server.
* On Saturdays and Sundays (UTC) only the crypto assets run (the other markets are closed, so there is nothing new).
* If you open the hub *after* the scheduled time and today's run has not happened yet, it runs once straight away.
* The scheduled run posts to Discord. The **trade monitor** (on by default, every 30 minutes) is separate: it settles open trades and posts closure alerts.
* The automatic run is **off by default** (`auto_run_enabled: false`); the default time is 18:00 UTC, which uses yesterday's close just like a morning run.

### What the hub does while it is open

Leaving `run_hub.bat` open all day is cheap: only the first row below runs by itself (and the second, if you switched it on).

| What | When | What it does |
|---|---|---|
| **Trade monitor** | Every 10-30 minutes (Settings; on by default), first check about 15 seconds after launch | Fetches live quotes for every asset (Binance for BTC and ETH, Yahoo for the rest), checks every open trade against the stored daily bars and the live price, closes any that reached take-profit, stop-loss or the 21st bar (net of costs), updates the journal and posts closure alerts to your *Closed trades* Discord channels (retrying any that failed earlier). No MATLAB, TimesFM or model is involved; it is a few seconds of work |
| **Daily run** | Only if *Daily Automated Execution* is ticked, at the chosen UTC time | Scenario 1 for the assets ticked under Settings > *Trading*, posted to Discord. Off by default |
| **Readings refresh** | When the hub starts, then at most every 30 minutes while a page is open | In the background: today's prices, the market-context panel (a download, every 12 h), the mixture-of-experts range and the forward-ledger rows. The page shows the saved readings meanwhile (it used to wait up to 3 minutes on the first load of a day) with an *Updating today's readings* notice, then reloads them and shows an amber *Readings updated at HH:MM* warning saying what changed |
| **Live price ribbon** | Only while a browser tab is open | Streams quotes over a WebSocket; the server refreshes them at most every 8 seconds. With no page open it does nothing |
| **Job progress** | Only while a run is in progress | Streams progress and log lines to the banner |

Everything else happens only when you ask for it. Forecasts, MATLAB and TimesFM run only inside a run (Scenario 1 or 2), nothing is retrained on its own, and the hub never places orders.
The **Risk-Managed Portfolio** is passive: it is computed when you open its tab, from the price files already on disk (no network), and nothing else in the hub depends on it. The forward ledger is resolved when you open the Performance page or after a Full Reset, not on a timer.
The price files get their new daily bars when a run happens, or when you open an asset's history or Studio chart and its file is more than 8 hours old. The monitor reads those files, so a brief spike through a stop or target *between* two checks can be recorded late: it is applied, with the pessimistic fill rules, once that day's bar arrives.

### What to do with a strategy card (an asset on the evolved strategy)

1. Read **Today** on the Market Matrix card (or *ON THE EXCHANGE* on the trade card): *OPEN*, *ADD X%*, *REDUCE X%*, *FLIP* (close the
   whole old side, then open the new one), *KEEP*, *CLOSE* or *STAY OUT*. *ADD* / *REDUCE X%* is a % of your **open position**, not of
   the capital: *ADD 80%* = make it 1.8 times as large, *REDUCE 33%* = close 33% of it. The line gives the size before and after in %
   of the asset's capital and in dollars on its $100 (Settings *Capital per Traded Asset*): e.g. *ADD 80% to your open SHORT (x1.80):
   from 52.10% ($52.10) to 93.78% ($93.78) of capital = $41.68 (41.68%) more*. Scale the % to the money you really put on the asset.
2. Place the order as the card gives it: **Order** = the position's value (the size you type in), **SET LEV** = the leverage to set,
   isolated margin (never under 2x, Settings *Lowest Leverage the Exchange Accepts*), **MARGIN** = what backs it in total (at 1x or
   less the order's whole value: set 2x and add the other half as margin; above 1x, add margin up to the asset's whole capital when the
   card says *add*), **STOP** = the stop (*none* when the position is 1x or less).
   When an open position only changes size, the card gives the margin it should hold in total (e.g. *8.33% ($83.33)*): the exchange
   adds margin with the added size, so add or remove margin until the position holds that.
3. There is no take-profit and no exit date. When the strategy goes flat or changes side the card says **CLOSE YOUR WHOLE LONG / SHORT**
   and the journal books the close at that day's close.
4. The size changes most days: a small change says *KEEP* (under 5% of the share), a larger one *ADD* / *REDUCE*. The journal keeps the
   trade at the size it was opened at; the card shows today's.

### What to do with a KNN LONG or SHORT card

1. Open **Forecast & Trade Card** and read the **Advice Reason**, the **Edge status** (*No edge / Unproven / Edge supported*) and the **Market context** line. The edge is unproven for every asset today.
2. Check the levels: **Entry**, **Take-Profit**, **Stop-Loss**, **Risk:Reward**, the **Exit by** date. A high risk:reward often just means a tight stop (stops are at least 1% from entry), not a better bet.
3. Size from the card, not from conviction: its **POSITION SIZE** line says how much of your capital to put in as margin (Settings: 30% per trade, 10% for BTC / ETH by default, then multiplied by 1.5 when the call goes with the 200-day trend and by 0.5 when it goes against it; unproven shorts at the probe size), the notional at the leverage used, and what the stop-loss and the take-profit do to your whole capital. In a one-account backtest from $1,000 in 2020 with the app's own calls, 30% / 10% had a -52% max drawdown and 50% / 50% had -78% (`scratch/vol_and_tfm_tests_2026-10-12`, local only). The Kelly line below it is for reference.
4. If the live price has already travelled a good part of the way to the stop or the target since the card was made, the card's risk:reward is stale: skip it rather than chase.
5. The hub **places no orders**. If you trade it, you place the order, the stop and the target yourself at the card's levels and exit on the "Exit by" date if neither is hit. The journal tracks the *card's* prices (net of modelled costs), not your fills.

If a card is blocked, the status says why: **HOLD (position already open)**, **NOT OPENED (position limit)**, **ABSTAIN (Shorts Off)**, **ABSTAIN (Risk Gate)**, **ABSTAIN (Asset Policy)**.

---

## 🔎 Reading the advice

### The Market Matrix card

Each card follows the **module that trades the asset**. The selector under the asset's name says which one (*KNN* / *🧬 Strategy*) and
**changes it**: pick the other module, read the comparison in the confirmation (both modules' growth a year on the held-out years, and
which is better on both), confirm. The card switches at once, trades follow from the next run (the same setting as Settings' table). The
line under the matrix title counts the assets on each module. The header, the signal chip and the buttons (Forecast, Studio, History,
Discord post) are the same; the rest is the module's own:

- **KNN** card: *Confidence*, **ENTRY / TP / SL (TAIL) / R:R** (dashes when abstaining), **held-out accuracy with the number of
  independent trades and the blind-guess figure beside it**, the per-asset gates, and a 21-day target date.
- **Evolved strategy** card (2026-11-16): chip LONG / SHORT / HOLD / **FLAT** / **CLOSE X** / NO TRADE, *Order: X% of capital*,
  **ENTRY / SET LEV / MARGIN / STOP** (*none* when the position is smaller than the share), its **held-out years** (test and validation
  growth a year against holding the asset, largest fall on test), **Today** (open / add X% / reduce by X% / flip / keep / stay out, with
  how long it has held the side and its largest order in % of capital) and no target date (it ends flat or flip). The KNN's confidence,
  accuracy and gates are not on it: they rate calls the strategy does not use.

The **Forecast** tab does the same for its strips: on a strategy asset they show the holding rule, the test and validation years
against hold and the largest fall instead of the KNN's horizon, target exit and accuracy (the chart stays the KNN's 21-day ranges).
A new module adds its card body in `web/js/app/03_data_loaders.js` (`MATRIX_CARD_MODULES`).
The header cards summarise the day: how many signals are active, how many abstain, the **average held-out accuracy of the KNN-traded
assets** and how many of them beat their baseline with confidence.

### The trade card, line by line (real card, JPY/USD 2026-09-30, abridged; the *Daily Analogs*, *Historical Accuracy* and *Expected Move* lines are shown in the format of 2026-10-23 with illustrative numbers)

```
========================================================================
  TRADE SIGNAL CARD — 2026-09-30
========================================================================
  Raw Model Consensus: LONG ▲
  Confidence:          100.0% (Agreement = 1.000, Threshold = 0.590)
  Regime:              HIGH VOLATILITY (Regime 3) | 21d Fwd Vol: 11.8% (EXPANDING)
  Model Agreement:     21/21 active models agree (100.0%)
  Daily Analogs:       126 analogs from only 31 distinct days in 11 months; 71% of their weight ends up
  Historical Accuracy: 58.3% on held-out years (95% CI 47.1-68.6%, 75 independent trades; blind guess 55.2%)
  Conformal Manifold:  alpha_t = 0.62 <= 0.88 (In-Distribution, information only)

  ACTIONABLE ADVICE:   LONG ▲
  Advice Reason:       Passes every gate: the daily vote's confidence, the timescale agreement, the minimum risk:reward and the liquidation check.

  Entry Price:     $157.40  (current close)
  Take-Profit:     $163.56  (+3.9% asset, +15.7% leveraged)
  Stop-Loss:       $155.83  (-1.0% asset, -4.0% leveraged)
  Risk:Reward:     1 : 3.91

  FUNDING DISCOUNT ANALYSIS (21-Day Horizon at 0.0300% daily):
  Net Take-Profit PnL:  +13.1% leveraged (Funding Discounted)
  Net Stop-Loss PnL:    -6.5% leveraged (Funding Discounted)

  POSITION SIZE (% of your capital, $1000.00; Settings: 30% per trade, 10% for crypto):
  - Margin:            45.0% of capital = $450.00  (notional 180.0% = $1800.00 at 4x)
  - Trend sizing:      LONG above its 200-day average (+8.2%): WITH the trend, margin x1.5  (base 30.0% -> 45.0% of capital)
  - At the Stop-Loss:  -2.0% of capital (-$20.00)  |  At the Take-Profit: +3.9% of capital ($39.00)
  KELLY REFERENCE (margin as % of capital | p_win = 55.9% [walk forward long], edge unproven: probe size):
  - Quarter Kelly 11.2% | Half Kelly 17.5% | Full Kelly 17.5%
  Liquidation:     $118.64  (-24.6% from entry, at 4x leverage with 0.5% MMR)

  Expected Move:   +3.8% asset (+15.3% leveraged) over 21 days (fan mean [average of 7 KNNs])
    • TimesFM Forecast:          +0.79% (UP), 70/30 blend with the fan +2.91% (information only)
  Forecast Range:  $158 (P5) -> $167 (P95)
  ...
  STATUS:          STRONG TRADE — Excellent risk/reward
  HORIZON:         Exit by 2026-10-29 if neither TP nor SL is hit
========================================================================
```

| Line | Meaning |
|---|---|
| **Raw Model Consensus / Confidence / Agreement** | What the 21 models of the *current regime* voted, and the vote share. **Confidence is a vote share, not a probability of winning** (it saturates at 100%). *Threshold* is the regime's own abstention bar. |
| **Regime** | LOW / MEDIUM / HIGH volatility: the tercile of the bar's 21-day volatility within the asset's trailing 756 bars. Each regime has its own 21 models and threshold. |
| **Daily Analogs** | How many analogs the daily models used and from how many distinct days / months they come: the 21 models often share a few historical episodes, so "21 of 21 agree" can rest on little independent evidence. (Requiring analogs 21 bars apart was tested on 2026-10-23 and did worse on the validation years, no better on the test years.) |
| **Historical Accuracy** | The *honest* figure: MATLAB's own calls (thresholds tuned on the TRAIN years) scored on the asset's **held-out years** (validation + test of its picked permutation), one per 21 bars, with its 95% interval and the direction-blind benchmark. Until 2026-10-23 it re-tuned thresholds of its own over time blocks. This is the number to trust, not the tuned backtest. |
| **Conformal Manifold (`alpha_t`)** | Inductive Conformal Non-Conformity metric (Vovk et al.). Compares query point distance to neighbors against internal neighbor dispersion in the 6D PCA manifold. $\alpha_t \le 0.88$ means In-Distribution; $\alpha_t > 0.88$ marks an Out-of-Distribution anomaly; shown for information only (until 2026-10-23 it gated the trade to `ABSTAIN`). |
| **Actionable Advice / Advice Reason** | The decision *after* the gates, and why. |
| **Entry / Take-Profit / Stop-Loss** | Entry is the last price in the data when the card was made. The fan is built on the last *closed* bar; since 2026-10-23 every level is the fan **rescaled to the entry** (`fan_scale` = entry / last close), so the take-profit and stop keep the % distances and the risk:reward of the tested rule. Take-profit is the P95 (P5 for a short), stop-loss the P5 (P95) of the 6 slower KNNs at bar 21 (their average; the replayed rule since 2026-11-09, before: the 7-KNN fan's P5 path), at least 1% from entry. They are fixed prices the journal and the monitor use. |
| **Funding / Kelly / Liquidation** | Cost of carrying a leveraged long for 21 days (0.03% a day; shorts are not credited), position sizes from the win probability on the held-out years, shrunk toward the base rate, and the liquidation price at the chosen leverage. |
| **Expected Move** | The forecast fan's mean at day 21 (what the levels come from). The TimesFM line under it (and its 70/30 blend with the fan) is **display only**: it does not decide, size or filter anything; until 2026-10-23 the blend was the headline. "TimesFM" is Google's foundation model; the project's own pretrained network is shown separately on the Forecast panel. |
| **Conviction Multiplier** | Printed for information (how well TimesFM and the KNN agree). It does **not** change the position size. |

### Why a card says ABSTAIN

A KNN vote has to survive several gates; the card prints the first one that stops it.

| Message on the card | What it means |
|---|---|
| *REGIME OFF: … does not trade in LOW VOLATILITY (Regime 1)* | Only with a model calibrated before 2026-10-23. Until then a Full Reset switched a volatility regime off (threshold 1.01, above the maximum 1.00) when its best training-year threshold was right less than 52% of the time: 16 of 39 regimes, BRK_B all three. On 2026-10-23 those 16 regimes did as well on held-out years as the other 17 (validation 58.9% vs 58.7%, test 53.4% vs 53.6%, about 270 independent trades each), so **no regime is switched off any more** (`calibrate_asset_thresholds.m`): it keeps its best training-year threshold, and the card adds *Regime Note: this regime showed no edge on its training years … it trades anyway*. |
| *LOW CONFIDENCE: the daily vote is LONG with … below this regime's threshold* | The 21 daily models of the current regime are too split (until 2026-10-23 every abstention of the daily vote read *Low model consensus / confidence below trading threshold*). |
| *LOW COHERENCE: … its analogs are split* | The models agree but their analogs' 21-day outcomes point both ways (coherence: 1 = all the same way, 0 = half each way). |
| *Conformal Anomaly Gate* / *Model Agreement Gate* (cards before 2026-10-23) | Two gates of the Python analog engine, removed on 2026-10-23: alpha_t > 0.88 turned a call into ABSTAIN, and a SHORT needed the S-Map and analog median returns to share a sign. Replayed on each asset's validation and test years neither was better on both (the conformal gate blocked 17-53% of the eligible trades); the card still prints alpha_t as information. |
| *Timescale gate (6 of 7)* | A LONG needs 6 of the 7 KNNs (daily, weekly, 2- to 6-bar) pointing up, a SHORT 6 pointing down (7 of 7 until 2026-10-19); the card's *Timescale agreement* line gives both counts (*3 up, 4 down of 7 KNNs*). The daily vote's confidence (*21/21 models*) is a different thing: it counts the daily KNN's own 21 models, and the card's *Daily Analogs* line says how many distinct historical days their analogs really come from (often a few episodes shared by all 21 models). Setting: `timescale_min_agree` (4-7, default 6). The R:R gate stays at 1.0 on the uncapped fan. |
| *Trajectory is Bearish-Biased / Bullish-Biased … Skip LONG / SHORT trade.* | The vote is LONG (SHORT) but the median 21-day path is more than 0.5% against it. The vote can be 100% and still abstain. |
| *RISK GATE: Risk:Reward 1:x is below the minimum 1:1.20.* | Not enough reward for the stop (minimum is a setting). |
| *RISK GATE: Stop-Loss would be hit AFTER liquidation…* | At the chosen leverage the position would be liquidated before the stop; lower the leverage setting. |
| *RISK GATE: target / stop are not on the correct sides of the entry* | The levels cannot belong to the direction; the call is refused. |
| *ASSET POLICY: longs (shorts) disabled for X…* / *X trades only when TimesFM agrees…* | The per-asset policy lab found that direction losing in walk-forward, or that the asset does better when TimesFM agrees. |
| *ABSTAIN (Shorts Off)* | Shorts are switched off in Settings. The card keeps MATLAB's call in the *Advice Reason* line (*MATLAB's call: SHORT*). |
| *ABSTAIN (Below 200d SMA)* / *TREND FILTER: the last closed close … is x% below its 200-day average* | Settings *Block LONGs below the 200-day average* is on and MATLAB's LONG sits below the 200-day average of closed daily closes (the same side the trend sizing uses). A saved setting with no switch on the page from 2026-10-04 until 2026-10-26; its held-out replay showed no clear gain (see the setting's help text). |
| *HOLD (position already open)* / *NOT OPENED (position limit)* | The asset already has an open trade, or its correlated group is full. Not logged, not posted. |

### Other lines on the Forecast tab

* **Edge status**: *No edge* (walk-forward accuracy does not beat the best of "always long", a direction-blind caller and 50%), *Unproven* (beats them but the 95% lower bound does not), *Edge supported* (even the lower bound does).
* **Market context**: *Favorable* when the market-context model puts this asset in the top 30% of its own history for P(up in 21 days), else *Neutral*; the line below it gives the **track record of that tier**
  (*Context + KNN long*, *Context favorable*, *No alignment*: how often the asset rose, with the number of independent trades and the base rate) and, once outcomes exist, the **live** record since the model was fitted.
* **TimesFM** (purple bar) and **Pretrained network** (blue bar): their own forecast, labelled *information only*.
* **Timescale KNNs** (amber bar; the amber line is the weekly KNN, the pink line the average of the five 2- to 6-bar KNNs, solid = mean, dotted = median, dots = the weekly KNN's predicted weekly closes; the thin grey lines are the daily KNN alone): each one's 21-bar mean, median and 90% band, how many of the seven point up, whether the fan is their average and whether the agreement gate is on, and **each one's walk-forward record for this asset** (none beats always long on direction by itself). The card has a line for the weekly KNN, one for the five stride KNNs and one for the agreement.
* **Forecast range: mixture of experts** (the cyan-bordered card; since 2026-10-02 also **the fan's P5 / P25 / P75 / P95 lines**, the card's stop-loss and the *Forecast Range* line): where volatility-routed experts put the 5%, 25%, 50%, 75% and 95% points of the 21-day return. The card shows the **previous KNN band** next to it (also drawn as two thin grey dotted lines on the fan), the volatility regime it read, which experts it relied on, the analogs the trust network weighted most, and the out-of-time record (below). It is a **range, not a direction**: the LONG / SHORT call and the take-profit (the KNN median) are unchanged. If this run kept the KNN band (models missing, or the range did not match the card's bar) the card says so and why.
* **Kelly / Portfolio Capital Allocation** widget (the fakeout radar and the card's optional dip / scalp / fakeout setups were removed on 2026-10-23: never tested): the allocation widget sizes all active signals jointly, counting open positions, their stops and the correlation between assets.

---

## 🧠 How it works

```
 Yahoo Finance (+ Binance live crypto quotes) ─► data engine ─► clean daily OHLCV CSVs (causal bars only)
                                      │
            ┌─────────────────────────┴──────────────────────────────┐
            ▼                                                        ▼
  MATLAB R2025b KNN Engine (Consensus Voice)               Python Analog Engine (hybrid predictor)
  · rolling-rank volatility regimes                        · 20D scale-free feature embeddings
  · 63-model ensemble (21 models/regime)                   · 6D PCA attractor manifold projection
  · Spearman analog vote & confidence                      · Optimal Reciprocal Candidates (ORC) pruning
  · weekly + 2- to 6-bar stride KNNs                       · S-Map local tangent / DWB barycenter hybrid
  · consensus 21-day fan & levels                          · Dynamic stability via Jacobian spectral radius ρ(J_t)
            └─────────────────────────┬──────────────────────────────┘
                                      │
                                      ▼
             Inductive Conformal Non-Conformity Anomaly Gate (α_t ≤ 0.88)
               (out-of-distribution flag, information only)
                                      │
                                      ▼
           Risk & Governance Gates: R:R · per-asset policy · position limits
                                      │
          KNN asset: the KNN's call   │   Strategy asset: the evolved strategy's daily position
          (21 bars, TP / SL)          │   (order, leverage, margin; exit on flat / flip)
                                      ▼
    Trade journal (net of costs) ─► monitor (KNN: TP / SL / 21st bar; strategy: flat / flip / stop) ─► Discord alerts
    Forward ledger (every voice, every day, resolved 21 bars later) ─► scoreboard
```

**Data.** Daily bars from Yahoo Finance (the live crypto ticker also uses Binance), FX bars re-labelled to their trading day. A history is refused if its last bar is older than 3 days (24/7 assets) or 5 days (others), or if it has a gap
over 20 days in the last three years.

**Regimes.** A bar's regime is the **tercile of its 21-bar return volatility within the asset's trailing 756 bars** (`matlab_engine/causal_regime_labels.m`; `core/regime_labels.py` is the identical rule and the tests compare them).
It is causal, so every regime keeps about a third of the bars through time, and there are no stored cut-offs that go stale.

**The 63-model KNN ensemble** (`matlab_engine/`). 21 models per regime (an odd number, so a vote cannot tie). Each model has its own feature subset (screened from about 196 indicators), lookback window, neighbour count and vote weight.
Distance is the Spearman rank correlation with tied ranks (`rank_rows.m`: the same ranks as MATLAB's `tiedrank`, computed for all rows at once), not Euclidean distance, and the analog library is rebuilt from the latest data at every run (only analogs whose 21-day outcome is already known can match).
A model's nearest analogs give it a direction (their forward returns, weighted by closeness); the models' weighted votes give the consensus. Only the 21 models of the *current* regime vote.
The **confidence** is one of three statistics chosen per regime when the thresholds are calibrated (vote magnitude, the weight share of models that agree, or both multiplied; calibration balances precision against coverage).
The call stands only if it clears that regime's confidence threshold *and* its analog-coherence threshold (how well the analogs' own 21-day endpoints agree); otherwise the answer is ABSTAIN.

**The Python Analog Engine** (`core/analog_engine.py`). A high-precision manifold learning engine operating on 20D scale-free feature embeddings projected onto a 6D PCA manifold. It uses Optimal Reciprocal Candidates (ORC) mutual consistency pruning and a local dynamical S-Map / Dynamic Wasserstein Barycenter (DWB) hybrid algorithm. When the local Jacobian spectral radius $\rho(\mathbf{J}_t) < 1.0$ (contractive stability) or momentum expansion occurs, it tracks local state tangents; in turbulent regimes it falls back to Wasserstein barycentric geometry.

**The Inductive Conformal Non-Conformity Gate** (`core/analog_engine.py`, `core/pipeline.py`). For every query, the engine computes the inductive non-conformity metric $\alpha_t = \frac{\frac{1}{k}\sum_{i=1}^k \|q_P - P_{(i)}\|}{\text{median}_{i < j} \|P_{(i)} - P_{(j)}\| + 1\times 10^{-6}}$ against the 6D attractor manifold. When $\alpha_t > 0.88$ the state is out of distribution; since 2026-10-23 the card only reports it (the gate that turned such calls into `ABSTAIN (Conformal Anomaly)` failed the held-out replay and was removed).

**The forecast fan.** The matched analogs' 21-day forward paths give a median (**P50**) and mean path, anchored at the last closed bar; the card's take-profit is the KNN P50 end point. Since 2026-10-02 the fan's **outer lines (P5, P25, P75, P95) are the mixture-of-experts range** (below), not the analog paths' own percentiles, and the stop-loss is the adverse tail of that range: the lowest point of the P5 path for a long, the highest of the P95 path for a short, at least 1% away. The analogs' own band is still saved in the signal (`knn_predicted_p*`) and logged next to the range in the forward ledger. Switch the replacement off with `"moe_range_enabled": false` in `config/app_settings.json` (no web control).

**The voices next to the KNN** (what each one is, and what it is allowed to do):

| Voice | What it is | Allowed to |
|---|---|---|
| **KNN analog vote** (MATLAB) | The 63-model ensemble above | **Make the LONG / SHORT call on a KNN asset** (on a strategy asset the strategy decides; see [Trade modules](#-trade-modules-who-trades-each-asset)) |
| **Python Analog Engine & Conformal Gate** (`core/analog_engine.py`, `core/pipeline.py`) | 20D scale-free / 6D PCA manifold with S-Map/DWB hybrid and Conformal Non-Conformity Gate $\alpha_t \le 0.88$ | Information only since 2026-10-23 (its conformal gate was removed): hybrid return, alpha_t and ARD conformal brackets on the card and in the API |
| **Market-context model** (`core/regime_model.py`) | One small logistic model on cross-asset context (volatility indices, yield curve, credit, dollar, copper/gold, rotation; every input lagged one day; refit yearly) | Tag a day *Favorable* (long-only); shown with its track record; does not gate |
| **TimesFM 3.0** (`core/timesfm_engine.py`) | Google's 200M-parameter zero-shot forecaster, 512-bar context | Information, plus the per-asset policy below. Its own switch to veto or size trades (`timesfm.govern_signals` and `governance_validated`) is **off** |
| **Pretrained network** (`core/nn_engine.py`) | GRU + patch-transformer, four models, trained on 1,086 public series (9.4 million daily returns, from 1926), frozen and applied onward | Information only; its reading is logged for the forward test |
| **Kronos-small** (removed 2026-10-12) | A pretrained candlestick model, a voice from 2026-10-01 | **Removed**: it failed its out-of-time test (no 21-day direction skill) and cost ~15 s per asset per new bar. Its readings from those days stay in the forward ledger (`p_up_kronos`, `kronos_ret_pct`); the columns are empty from then on |
| **Weekly + 2- to 6-bar KNNs** (`matlab_engine/multiscale_knn.m`, `stride_knn.m`, `core/multiscale.py`) | Six more analog KNNs over the full history, Pearson correlation of the price shape, volatility-scaled outcomes: weekly (13 weekly closes ending on the anchor's weekday, 20 analogs, splined to the 21 bars) and every 2nd ... 6th daily close (14 closes, 20 analogs at least 21 bars apart, their next 21 daily bars). | **The fan is the average of the seven KNNs' lines**; the trade bracket is the 6 slower KNNs' average P95 / P5 at bar 21 since 2026-11-09 (take-profit = P95 / P5, with an optional cap in % from the entry (Settings *Take-Profit Cap*, default 0 = off since 2026-10-23: a +5% cap won 54-80% of the replayed trades but lost money, average loss 2-4x the average win, and was worse on both validation and test years), stop-loss = P5 / P95, minimum risk:reward from Settings, default 1:1.0; leverage drops to the safe level when the stop lies beyond liquidation), and **a trade needs all seven to agree** (two Settings switches, both on); the ledger logs each KNN, the share pointing up and the averaged band |
| **Mixture-of-experts range** (`core/moe_engine.py`) | 21 experts (below) that each give a quantile curve of the next 21-day return; a gate mixes them. Trained on all 14 assets since 2001 with analogs pooled across assets (NASDAQ since 2026-10-26, WTOIL since 2026-10-27; every new asset joins it, see `ASSET_PLAYBOOK.md`) | Shown for comparison while the fan is the KNN average; **the fan's range** (P5 / P25 / P75 / P95, hence the stop-loss) when that switch is off; logged to the forward ledger next to the KNN band and the averaged band. Does **not** make the LONG / SHORT call and does not set the take-profit |
| **Per-asset policy lab** (`core/asset_lab.py`) | For each asset, picks on the first half of the walk-forward period which directions to trade and whether to require TimesFM agreement, then confirms on the unseen second half | **Dormant**: applied only when the per-asset gate file is not in use (Settings → per-asset tuned gates off); with it on, every asset trades both directions (2026-10-23) |

A sixth, research-only layer, the pooled meta-model (`core/meta_model.py`: one logistic regression over the KNN vote, TimesFM and trend / volatility features), is attached to the API signal as `meta_model`; the web page does not show it and nothing uses it.

**The mixture-of-experts range** (`core/moe_*.py`, trained into `models/moe/`, evidence in `matlab_engine/data/moe_report.json`). It answers one question: *how far could the next 21 days go?* Every expert emits the same thing, a curve of 19 quantiles (5% ... 95%) of the 21-day return in units of the asset's own volatility, at 5, 10, 15 and 21 bars:

| Expert family | What it is |
|---|---|
| **Analogs** (A) | Three views of "what looks like today": chart shape, indicator windows (the app's Spearman recipe), the global market context (VIX, curve, credit, dollar...). Similarity-weighted quantiles of what happened after the best matches, with the app's own 1/distance weights |
| **Trust-weighted analogs** (T) | A small network that **learns which analogs to trust** by minimising the CRPS of the weighted analog distribution against what really happened (inputs describe *how* an analog matched, never *what it did next*) |
| **Neural** (N) | A network that may only shift, rescale and skew the empirical shape of past outcomes, stopped early on a validation year |
| **Empirical shape** (B) and **volatility model** (V) | The distribution of past outcomes in volatility units, and a ridge regression that predicts the next month's volatility from the volatility state and the global market context (V also gets the analogs' statistics, to test whether they add anything) |

Each family exists as a generalist and as three volatility-regime specialists (low / medium / high, the app's tercile rule), and a **gate** (a softmax on the asset's and the market's volatility percentile) mixes the curves, fitted only on earlier out-of-sample predictions. Pooled across assets the analog library is about 120,000 bars (2026-10-27): an analog may come from any of the 14 markets, because outcomes are measured in volatility units. Every step is causal (truncation tests in `tests/test_moe.py`); a candidate analog's whole 21-bar outcome must be known on the day it is used.

**Position sizing.** `p_win` is the asset's *walk-forward* hit rate for that side, shrunk toward how often the market moved that way anyway and clamped to 30-65%; Kelly uses the card's risk:reward; the margin is capped so that a stop-out
costs at most the per-trade risk limit (35% of it when the edge is unproven). Shorts are probe-sized (default 50%) until an asset's short calls beat their own base rate with 95% confidence.

**How a trade is booked** (`core/journal.py`, `core/trade_costs.py`):

* Take-profit and stop-loss are the ones the MATLAB card exported; levels on the wrong side of the entry are refused.
* **Pessimistic fills:** if one bar touches both the target and the stop, it is a loss; a gap through a level fills at the open / live price, not at the level.
* **Costs are charged:** 0.05% fee and 0.03% slippage per side, plus 0.03% a day funding on longs (a short is not credited). A "win" is a win *after* costs.
* The horizon is **21 bars**, not 21 calendar days: equities, indices, gold and FX run to the 21st trading day, "Day n/21" counts bars, and an expired trade is closed at that bar's close.
* One open trade per asset, and at most two in the same direction inside a correlated group (crypto: BTC / ETH; US equities: SP500 / NVDA / GOOGL / BRK_B; metals; FX).
* A monitor (every 30 minutes by default) reconciles open trades against live prices and daily bars and posts a Discord alert when one closes.
* **Strategy trades** (assets on the evolved strategy) differ: no take-profit and no 21-bar horizon; the whole trade closes at the close
  where the strategy reads flat or the other side (exit reason *strategy flat* / *strategy flip*), or at its stop; the correlated-group
  limit does not apply. See [Trade modules](#-trade-modules-who-trades-each-asset).

**The forward ledger** (`core/forward_ledger.py`, `journal/forward_ledger.csv`, `GET /api/forward-ledger`). The only truly clean test is the future. Every run (and the hub's background readings refresh, never a page load) records, per asset and day, what *every* voice said (market context,
KNN, TimesFM, the network); 21 bars later the row is resolved from the price files. Nothing is tuned on it. Two hypotheses were registered before the first row existed (2026-09-30): H1, days flagged *Favorable* rose more often than all days;
H2, on a +1.0 / -0.5 sigma bracket they have a higher mean R-multiple (a lead, not confirmed). No verdict is given until 30 independent favorable trades (voice scorecard: 100 independent windows) have resolved, which takes about eight
to nine months with nine assets; **the first outcomes arrive around 2026-10-31**. That is the "then onwards" test of every voice, on the same rows.

**What a Full Reset (Scenario 2) rebuilds**, per asset: re-screens the candidate indicators, rebuilds the 63 models, recalibrates the per-regime thresholds, runs the causal walk-forward backtest, then refreshes the research files
(walk-forward scores and sizing inputs, the TimesFM check, the per-asset policies, the market-context model, the forward ledger, the **per-asset gate file** of `core/gate_tuner.py`: the agreement count and the directions, LONG and SHORT for every asset since 2026-10-23 - the per-asset LONG only / SHORT only pick, made on validation years and scored on test years, ended about 31% below trading both directions and changed with small changes of its input; the file keeps each direction's replay on the held-out years for information) and predicts today. Feature screening is by *directional* Spearman information coefficient (the 26 symmetric
volatility / dispersion indicators that only look predictive are excluded); volume indicators are skipped for assets with synthetic volume (FX, cash indices); every asset (BTC included, since 2026-10-13) seeds each regime from its own
best orthogonal candidates; macro series (10-year yield, dollar index, TIPS, oil) join an asset's pool only where they lift the tuning score. It is *not* a daily job.

**How every model is trained (since 2026-10-13, the user's method).** All data of the price file is used, for training and for the live analog search (SP500 back to 1927; BTC extended with Bitstamp history to 2011, ETH with Bitfinex history to 2016, `core/prehistory.py`). Each asset has 10 FIXED permutations of its own years into train / validation / test (about 70 / 15 / 15%, drawn once, held-out years never adjacent; `matlab_engine/data/<ASSET>_year_splits.json`, `core/year_splits.py`; a new asset gets its own on its first run). The first Full Reset of an asset trains once per permutation (`core/permutation_search.py`, `matlab_engine/perm_train.m`): features are screened and thresholds calibrated on train years, validation years guide the model selection, test years are never used, and no held-out bar is ever a neighbour (`matlab_engine/yearsplit_masks.m`). The permutation with the lowest combined validation + test direction error is picked and kept for good: every later Full Reset, test and refinement of that asset uses it. A first Full Reset therefore trains ten times, one permutation after another in one MATLAB (measured 2026-10-14: GOLD about 2 min per permutation, SP500 15-30 min as the laptop heats up, about 4 hours for its ten); every later Full Reset trains once, on the picked years. The winner's model, walk-forward export and Backtest-tab file replace the asset's files. The asset's validation reports `holdout_years` (accuracy on the picked validation + test years); since those years chose the permutation, read it as optimistic: the days after the pick are the untouched check.

**The year permutations NEVER change (user rule, 2026-10-19).** Each asset has ONE fixed seed (`core/year_splits.py` `seed_for`: 20261013 + crc32(asset) % 1,000,000; BTC 21251931, ETH 20424224, SP500 20320661, GOLD 21080250, JPY_USD 20300426, NVDA 20418924, GOOGL 20736448, BRK_B 20597296, WTOIL 21137294). That seed and the year lists stored in `<ASSET>_year_splits.json` define the asset's 10 permutations. Every training, test and rebuild loads the file through `year_splits.ensure()`, which re-derives the 10 permutations from the seed and REFUSES to continue (`SplitMismatch`) if the file differs or carries another seed. The picked permutation (BRK_B 5, BTC 9, ETH 7, GOLD 8, GOOGL 5, JPY_USD 4, NVDA 5, SP500 2, WTOIL 10) is permanent. Years that start after the file was made (2027 onwards) are always TRAIN years (`with_new_years`, written to `yearsplit.txt` by `core/training_split.py`); held-out years never move. Everything that decides on train / validation / test uses this split: MATLAB training (`yearsplit.txt`), the honest-validation hold-out score, the Scenario 2 gate file (`core/gate_tuner.py`: both directions; each direction replayed on the validation + test years, field `replay_on`), and every research script (`core/year_splits.py` `split_years` / `year_roles`). `tests/test_year_splits_fixed.py` pins the seeds, the permutations and the picks: if anything changes them, the tests fail. The JSON files are committed to git; never delete or regenerate them.

---

## 🧬 Trade modules: who trades each asset

Since 2026-11-10 the hub has two trade modules, chosen PER ASSET:

- **KNN**: the KNN decides that asset's trades, as described in *How it works*.
- **Evolved strategy**: that asset's own evolved strategy decides LONG / SHORT / flat and the size, and replaces the KNN completely
  for trading it: it opens whenever it holds a position (the KNN's cluster limit does not apply), and a KNN trade still open on the
  asset is handed to it. The KNN keeps predicting the ranges for every asset (fan, chart, forecast lines).

**Which module trades what, and changing it.** The line under the Market Matrix title counts the assets on each module (2026-11-16:
the strategy on 12, the KNN on ETH and NIKKEI). Change one asset with the **selector under its name on its Market Matrix card**: the
confirmation shows both modules' growth a year on that asset's validation and test years, holding's, and which is better on both. Or
use **Settings & Alerts → "Who trades each asset"**, the same setting as a table, with *Pick the better one on every asset* and
*Recompute the comparison*. Either way it is saved as `evo_assets` (`trade_module` is `evo` when any asset is on it). The card changes
at once; trades follow from the next run:

| Switch | What happens |
|---|---|
| KNN → strategy | The next run hands an open KNN trade on the asset to the strategy. Until the asset is run its card may say *NO TRADE (no reading)*: the strategy must have read the last closed bar |
| Strategy → KNN | The KNN trades the asset from the next run. An open strategy trade is still closed by the strategy's own rule (flat or flip): the asset keeps getting its strategy reading while that trade is open |
| An asset without a strategy file (NIKKEI) | Only the KNN: the selector greys the strategy out |

**What each card shows** is described under [The Market Matrix card](#the-market-matrix-card): the KNN's confidence, levels,
accuracy and gates, or the strategy's order, leverage, margin, stop, held-out years and *Today*. Adding a third module later means a
card body in `web/js/app/03_data_loaders.js` (`MATRIX_CARD_MODULES`) and a way to save the choice.

**Which one is better on each asset** (`core/evo_compare.py`, `models/evo/compare.json`). The table shows, per asset, growth a year on
its validation and test years for the strategy (its saved record), the KNN (the app's own calls replayed with your setup: leverage,
margin 30% / crypto 10%, trend sizing, costs, longs only while shorts are off) and buy-and-hold, and which is better on BOTH held-out
sets. "Pick the better one on every asset" sets each asset to it; "Recompute the comparison" rebuilds the table (about 30 s; a strategy
retrain rebuilds it too). Test years are the cleanest check: the strategy never saw them, its validation years were in its search,
and the KNN's year split was picked on validation + test error. 2026-11-13: the strategy is better on both for 12 of the 13 assets
that have one; ETH is mixed (test year: strategy +9.7% vs KNN +35.0%) and NIKKEI has no strategy, so both are on the KNN.

**What a strategy is.** One file per asset, `models/evo/<ASSET>.json`: a weight for each of 230 daily inputs (the 214 price signals
the KNN also uses, from `matlab_engine/make_inputs.m`, and 16 Fibonacci readings; no KNN reading), plus four settings (lean, dead-band,
gain, smoothing). After each closed daily bar: score = smoothed weighted sum of the standardised inputs; position = side of the
score x size, in units of the capital given to the asset (2 = a position worth twice it). The position is held until the next closed
bar says otherwise. There is no take-profit; the only stop is the move that would take the asset's whole share.

**How they were made** (`scripts/research/evo`; the REvo optimiser is in the repository, `scripts/research/evo/revo`). Per asset, evolution
restarts until a strategy beats, by a margin, both the asset's own 1x buy-and-hold and a constant position of the strategy's own
average size, with a largest fall no deeper than buy-and-hold's, on the train years, the validation years and the test years. The
score the evolution climbs sees train and validation years only; the test years are only checked. Costs, funding on longs and
liquidation are in every number. Top position per asset follows how much it moves: 2x for BTC / ETH up to 10x for the calmest.
An asset without a strategy file found none that passes and stays on the KNN.

**Extra inputs (2026-11-13).** Next to the 230 inputs, every dataset now carries 109 more, built by `core/evo_extra_inputs.py` for
research and for the app alike: astral (planet positions, retrogrades, stations, aspects, Moon phase, the Cosmic Energy Index of the
user's astro study; Swiss Ephemeris, pinned), calendar, and other markets (from their bars before the row's date). Which of these
groups an asset's strategy uses is decided per asset on held-out years by a group test and kept in `models/evo/input_groups.json`;
a strategy may also be the average of several passing strategies. How to run, repeat and extend it: `EVO_STRATEGY_PLAYBOOK.md`.

**Daily use.** Nothing changes in the routine: run the assets once a day after 00:00 UTC. For a strategy asset the run first recomputes
its inputs from the fresh prices (about 20 seconds more) and writes `matlab_engine/data/<ASSET>_evo_signal.json`. The card then opens
with the strategy's own section (side, position, since when, size as % of your capital), and the KNN's card follows below under
"KNN CARD (ranges; not deciding this trade)".

**Discord.** For a strategy asset the post is the strategy's, not the KNN's: the title says what the newest closed bar changed (open,
hold, size change, side change, went flat, no reading), the first image is the strategy's own chart (price with long / short days
shaded, position below), and the KNN's forecast chart follows in a second block labelled as ranges only. The KNN's target, stop,
leverage check and accuracy are left out of the post.

**Making a strategy again, or for a new asset:** [EVO_STRATEGY_PLAYBOOK.md](EVO_STRATEGY_PLAYBOOK.md) (`python -m scripts.research.evo.train_assets <ASSET>`).

**Sizing.** Every traded asset is sized on its own capital (Settings *Capital per Traded Asset*, $100; 2026-11-21), whatever else
you trade, and every size is also given in % so you scale it yourself. A strategy position of 1.5x is a notional of 150% = $150. Above
1x the asset's whole capital backs the position, as the strategy was tested (2026-11-13): its record books a day as liquidated only when
the move against the position takes 95% of it. The card says which whole leverage to set on the exchange (2x here) and to add margin up
to the whole capital (isolated), so the effective leverage is the position (1.5x) and the stop comes before liquidation. With only
notional / 2x as margin, an isolated position would be liquidated at about a 50% move, before the stop at 0.95 / 1.5 = 63%. At 1x or
less (e.g. 0.52x = $52.19 on BTC) the exchange still takes no less than 2x (Hyperliquid), so the card says set 2x and ADD margin up to
the order's whole value ($26.10 + $26.10 = $52.19): that is exactly the tested 1x backing, a long cannot be liquidated. There is no stop
(it would be a move over 100%), and the most at risk is that margin (the Forecast tab's *Most at Risk*). The journal's notional (and so
its P&L) is the same either way.

**Currently trading.** Settings > *Who trades each asset* has a *Trading* tick per asset (2026-11-21). Only the ticked assets run in
the daily Scenario 1 (the scheduled run and *Run All*), open journal trades and post to Discord. An unticked asset can still be run by
hand for its card (nothing is journaled or posted), and a Full Reset of *All Assets* still covers every asset.

**What the card tells you to do (2026-11-16).** Everything in % of your capital, under *ON THE EXCHANGE* (Discord: *Position Size*,
web: the size widget): the **order size** (side and the position's value, the size you type in: 37.5% above), the **leverage to set**
(the next whole number, isolated: 2x), the **margin** (the 2x order takes 18.75%; add 6.25% so the whole 25% share backs it; at 1x or
less the order is the margin and nothing is added) and **today's change** from the bar before (open, add X%, reduce by X%, nothing,
or close the old side and open the new one). Since 2026-11-17 every % of capital also has its dollars on the capital ($1,000 in
Settings), *Today* comes first, and add / reduce X% is a % of the **open position** (*ADD 80%* = 1.8 times as large; *REDUCE 33%* =
close 33% of it) with the size before and after; an open position that only changes size gets the margin it should hold in total
instead of the margin a new order takes. The Discord title says the same (*Hold SHORT, size -27%: 13.42% ($134.17) -> 9.83% ($98.33)
of capital at 2x*); the strategy's own "x of the share" is kept only as the *Reading*. The KNN card below it keeps its ranges, votes and
its own take-profit / stop (labelled *KNN take-profit*), but its trade sizing (Settings margin, 4x, funding at 4x, liquidation, the
2x-7x leverage table) is left out: it sized a trade the KNN would make, not the strategy's.

**Exits (2026-11-13).** The strategy was tested holding exactly its position after every daily close, so a flat reading (position 0)
means the WHOLE position goes at that close. When the strategy reads flat or the other side after a close, the journal closes the whole
trade at that bar's close (exit reason "strategy flat" / "strategy flip"); a side change opens the new side in the same run. The card
says "CLOSE YOUR WHOLE LONG/SHORT" with the booked exit, and the closed-trades channel gets a "strategy went flat / changed side"
alert. Closing the position on the exchange is still yours to do. A strategy trade has no 21-bar horizon and no take-profit: it ends on
flat / flip or at the stop (the move that takes the asset's whole share). If the reading cannot be read the trade stays open; it is
never closed on a guess.

**What decides the close.** The readings the app published come first (each run adds its bar to the `published` log in
`<ASSET>_evo_signal.json`). A bar that was never published (no run that day) is filled from the recomputed 120-bar history, but only
when the strategy file that made it is the one that opened the trade (fingerprint `strategy_id`), or from the bars a retrained file has
read live since it took over (`strategy_since`). So a retrain or a data repair cannot close a trade on a day the app never said flat.

**Allocation widget (Forecast tab).** A strategy asset's new trade is shown at the strategy's own size and is not re-sized with the
KNN's win rate and target; the KNN trades are sized around it.

**Size changes.** The strategy also resizes every day (e.g. 1.83x -> 1.26x). The card shows today's size ("adjust the open position
to it"); the journal books the trade at the size it was opened at, and keeps today's size beside it (`evo_latest`) for display only.

**If the reading is a bar behind the KNN's** (2026-11-12: SP500, NVDA, GOOGL, BRK_B and NASDAQ all got a reading one bar old and
were NO TRADE although the strategy held a position; cause: `make_inputs.m` gives the newest price row no feature row, and US stocks
have no forming row for today before their session, so `export_evo_features.m` now pads the last row), the run reads the strategy
again right after the KNN's MATLAB run and rebuilds the card. Opening an asset in the web only shows its saved card: the strategy is
read (MATLAB, ~20 s) and the journal touched only by a real run. If it is still missing or old (MATLAB failed, the asset was not run), the card
says so and takes no trade. It never falls back to the KNN's call silently. An asset taken off the strategy keeps getting its reading
while a strategy trade on it is open, so that trade still closes on the strategy's rule.

---

## 📊 Track record

All earlier research results and backtest tables were removed on 2026-10-19 (full research reset: they had been made on year blocks of
their own, not on each asset's fixed year permutation). What to trust now:
* **Honest validation per asset** (Forecast tab, `<ASSET>_honest_validation.json`): the accuracy on the held-out years of the asset's
  picked year permutation (`walk_forward`, method `heldout_years`, with `test_years_only`), from MATLAB's own walk-forward votes (`<ASSET>_oos_predictions.csv`, written by
  `backtest_knn.m`). Until 2026-10-23 `core/honest_refresh.py` first rewrote those votes with a hybrid of research models (the daily
  KNN's direction replaced on 7-37% of the days, trade / no trade changed on 17-35%), so the accuracy, the Kelly win rate, the policies
  and the tuned directions described a signal the live card never traded; it now only reads them.
* **Trade journal** (Live P&L and Performance tabs): every actionable card, booked net of costs and compared with holding the asset.
* **Forward ledger** (`journal/forward_ledger.csv`, `GET /api/forward-ledger`): daily recording of all model voices, resolved after 21 bars.
* New research follows `scripts/research/README.md` (train / validation / test years from `core.year_splits.split_years` only).

---

## 💼 Risk-managed portfolio (the Trade Brain)

The Trade Brain is a **risk rule** on its own tab (`core/trade_brain.py`; `GET /api/portfolio/trade-brain`). It forecasts nothing, ignores the KNN / TimesFM / network, and never touches the trade journal.

**The rule.** Hold the hub's stocks, indices and crypto long-only. Weight each by 1 / its 63-day volatility. Scale the whole book toward a **10% annual volatility target**, never above 100% invested (the rest is cash). Rebalance weekly: decided at the close of the last trading day of the week, traded at the next close, earning from the one after.
**Defensive mode** (the default; one tick-box) adds a trend filter: an asset is held only while it is above its 200-day average *and* up over the last 12 months, otherwise its share sits in cash.
FX and continuous futures series (GOLD = GC=F, whose price ignores roll costs) are left out by default (**Include gold futures** switches gold on). Costs of 3-15 bps one way are charged; only closed bars are used; the weights use only data up to their own close (tested on truncated data).

**Using it weekly.** On the last trading day of the week, after the close, open the tab. The *REBALANCE* card shows the next rebalance date; the table shows each asset's current *Holding*, the *Target if rebalanced today* and the *Change*; the cash line is what the volatility budget and the trend filter leave uninvested. Move toward the targets at the next close.
Controls: capital, risk target (6-15% a year), *Defensive mode (trend filter)* and *Include gold futures*.
Snapshot on 2026-09-30 ($1,000; it will have moved), defensive mode: the holdings set at the 2026-09-25 close were S&P 500 37.9%, Berkshire 29.7%, Alphabet 12.0%, NVIDIA 11.0% (cash 9.5%); BTC and ETH sat out because they are below their trends, and Berkshire had just fallen out of its own, so the next rebalance would drop it (63% invested).
Standard mode on the same day held S&P 500 20.5%, Berkshire 16.1%, Alphabet 6.5%, BTC 6.0%, NVIDIA 6.0% and ETH 4.5%.

**Performance since go-live, 2026-10-01, is the forward test:** the weights use only past data, so they cannot be tuned afterwards.

---

## 🔒 Guard rails

* **Real trades only.** The journal and the performance pages contain only forward trades. There are no simulated or replayed trades anywhere (the old synthetic replay cards and their generator were deleted).
* **Closed bars only.** A bar dated today (UTC) or with under 35% of the recent median volume never feeds the KNN forecast, the pretrained network or the portfolio page; the fan is anchored at the last closed bar. (TimesFM, which is information only, also sees the latest price.)
* **Causal everything.** Features, regime labels and analogs are built only from bars up to their own date (checked numerically; the MATLAB engine's earlier leaks are fixed). MATLAB is the source of truth for the KNN and the regime rule; Python follows it and tests compare the two.
* **Live Scoreboard** (Performance tab, `GET /api/live-scoreboard`): closed real trades next to what the same markets did on their own (always long, a direction-blind caller with the same long/short mix, a coin flip), with a 95% interval on the number of *independent* trades, open exposure by correlated group and the forward-test status.
* **One bet, one position** (`core/risk_limits.py`) and **open risk counts** (`core/allocation.py`): the joint allocation deducts the stop-out risk, margin and correlation of positions that are already open.
* **Shorts are probe-sized** until proven (Settings: probe / off / normal).
* **Risk gates** are enforced at signal time on KNN calls: minimum risk:reward (1.2 by default), the stop must be hit before liquidation, levels must sit on the correct side of the entry. A strategy asset's size and stop come from its own rule (see [Trade modules](#-trade-modules-who-trades-each-asset)).
* **TP/SL gauge** shows progress from entry toward the target (negative = moving toward the stop) and the result in R (multiples of the stop distance); floating P&L uses the same notional as realized P&L.
* **No secrets in git.** `config/app_settings.json` (API key, Discord webhooks, job state) is git-ignored; webhook URLs are never written to the MATLAB settings mirror.

---

## 🔧 Settings reference

**Settings & Alerts → Portfolio & Risk Configuration**

| Setting | Default | What it does |
|---|---|---|
| Base Trading Capital (USD) | 1,000 | The account size behind the journal's dollar figures, the allocation widget and the portfolio page |
| Margin per Trade / per Crypto Trade (% of capital) | 30 / 10 | KNN assets: the card's base position size, margin as % of capital (crypto = BTC / ETH). The journal sizes each KNN trade's dollar P&L with it. Strategy assets ignore it: they split the capital evenly among themselves |
| Size by the 200-day trend (with / against multipliers) | on, 1.5 / 0.5 | Since 2026-10-12 the base margin is multiplied by 1.5 when the call goes with the 200-day trend (LONG above / SHORT below the 200-day average of closed daily closes) and by 0.5 against it (30% becomes 45% or 15%; crypto 10% becomes 15% or 5%). Only the size changes, not the calls, stops or take-profits, and it does not raise accuracy. Chosen as the best of 58 ideas tried on the walk-forward calls (`scratch/papers_2026-10-12`, local only), so the forward ledger is the real test. Every card has a "Trend sizing" line |
| Block LONGs below the 200-day average | off (was on, hidden, 2026-10-04 to 2026-10-26) | A LONG whose last closed daily close is below its 200-day average is not traded; the card and Discord say *ABSTAIN (Below 200d SMA)* and why |
| Who trades each asset (KNN / Evolved strategy) | KNN on every asset | Per asset: the KNN's calls, or the asset's evolved strategy with the KNN only drawing the ranges; the table shows which is better on the held-out years. Also on each Market Matrix card (the selector under the asset's name). See [Trade modules](#-trade-modules-who-trades-each-asset). Saved as `evo_assets`; `trade_module` is `evo` when any asset is on it |
| Default Max Leverage | 3× | KNN assets: the leverage the cards are computed at (the card also shows a 2-7× table and the maximum safe leverage). A strategy card gives its own leverage to set |
| Max Account Risk per Trade (%) | 2.0 | A stop-out costs at most this share of capital (35% of it when the edge is unproven) |
| Max Open Trades per Correlated Group | 2 | Same-direction KNN positions allowed inside one group; each asset also holds one open trade at a time. Strategy trades do not count toward it |
| Short-Side Policy / Probe Size | probe / 50% | Probe-size, switch off or leave normal every short whose edge is unproven |
| Enable Daily Automated Execution / Time (UTC) | off / 18:00 | Runs Scenario 1 for the assets ticked under *Trading* once a day and posts to Discord; use about 00:30 |
| Enable Trade Lifecycle Monitor / Frequency | on / 30 min (5-360) | Settles open trades at take-profit, stop-loss or the 21st bar and posts closure alerts |

**Discord Webhook & Member Alerts** (see [Discord](#-discord)) · **API Security** (view, copy, regenerate the key) · **Institutional Model Studio** (pick an asset and run its Full Reset) · **Automated Backups** (see [Backups](#-backups)).

*Advanced, only in `config/app_settings.json` (never share this file):* `min_risk_reward` (1.2), `daily_funding_rate` (0.03, % per day), `trade_costs` (`fee_pct_per_side` 0.05, `slippage_pct_per_side` 0.03, `daily_funding_pct`),
`timesfm` (`govern_signals` and `governance_validated`, both off: TimesFM does not veto or size trades). The leverage hints in `config/assets.json` are metadata; cards use the global setting.

---

## 💬 Discord

Under **Settings & Alerts → Discord Webhook & Member Alerts**, **+ Add channel** once per Discord channel, paste its webhook, choose what it receives and switch it on:

| Purpose | Receives |
|---|---|
| **All trade cards** | Every card from a daily run, including ABSTAIN updates |
| **Active entries only** | Only LONG / SHORT cards that passed every gate |
| **Closed trades** | Take-profit / stop-loss / 21-bar settlements of KNN trades, and *strategy went flat / changed side* closes of strategy trades (green for a win, red for a loss) |

Each card's message has the chart, the whole card as a text file (`<ASSET>_<date>_card.txt`, the same text as the trade journal), and the main lines as fields: the call, entry / take-profit / stop, risk:reward, the reason of a no-trade card with the daily vote it blocked, the status line, leverage, liquidation and the maximum safe leverage, the funding-discounted result at the take-profit and the stop, the position size, the fan's expected move and P5 / P95 range, the timescale agreement, the daily analogs' diversity, the held-out-years accuracy and TimesFM (until 2026-10-26 a no-trade message said only *The model abstains.*). Each channel has a test button; **Save Discord Settings** applies it. A run you start by hand (the header's **Run All** button, or the Forecast tab's **Today's Prediction** button) posts too; merely opening an asset's cached forecast does not. The bot's name and avatar are editable.

---

## 💾 Backups

**Settings & Alerts → Automated Backups & System Snapshots** creates, downloads, deletes and restores zip snapshots (atomic, SHA-256 manifests, an automatic safety snapshot before every restore, path-traversal protection).

| Profile | Contains | Size |
|---|---|---|
| `essential` | The trade journal, forward ledger, settings, asset registry, latest signal files | about 1 MB, under a second |
| `models` | The trained MATLAB models (`*_knn_model.mat`) and search results | 200 MB to 2 GB |
| `full` | Both | |

Take an `essential` snapshot before upgrades and a `full` one after each quarterly Full Reset. (`python run_hub.py --backup essential --note "..."`, `--backup models --asset BTC`, `--backup-all`, `--list-backups` and `--restore <zip>` do the same from a terminal.)

---

## 🌐 REST API

Interactive docs: **Swagger UI** [`/docs`](http://localhost:8000/docs), **ReDoc** [`/redoc`](http://localhost:8000/redoc), the in-app **API & Discord** section of the guide, and [`docs/openapi_description.md`](docs/openapi_description.md).
`GET` endpoints need no key. Mutating calls (`POST`, `PUT`, `DELETE`: running pipelines, saving settings, restoring backups) need the API key as `X-API-Key: <key>`, `Authorization: Bearer <key>` or `?api_key=<key>`; the web page gets it
automatically on localhost (`GET /api/auth/token`), and you can view or regenerate it in Settings. The server listens on `127.0.0.1` only and answers
only requests addressed to `localhost` / `127.0.0.1` (a guard against DNS rebinding); set `OMNIKNN_ALLOWED_HOSTS` (comma-separated) to allow another name.

| Area | Endpoint |
|---|---|
| **Prediction API v1** (any asset, any date, walk-forward safe) | `GET /api/v1/predict/{asset}` (`?date=YYYY-MM-DD`), `/latest`, `/hybrid` (KNN + TimesFM blend), `/range?start_date=&end_date=&step=&format=json\|csv`, `GET /api/v1/assets`, `/api/v1/schema`. Includes inductive conformal manifold diagnostics (`conformal_nonconformity` $\alpha_t$, `conformal_in_distribution`, `conformal_regime`), dynamical stability (`hybrid_mode`, Jacobian spectral radius `spectral_radius`), and ARD conformal brackets (`bracket_80_lower/upper`). For **today's** 21-bar prediction its `predicted_p5/p25/p75/p95_return` are the mixture-of-experts range (`range_source: "moe"`, the same as the fan and the card); past dates and other horizons keep the analogs' quartiles so the walk-forward promise holds (`range_source: "analogs"`) |
| **TimesFM** | `GET /api/timesfm/{asset}/forecast`, `/api/timesfm/{asset}/volatility` |
| **Pipeline & jobs** | `POST /api/jobs/start?scenario=1\|2&asset_id=ALL\|BTC,ETH`, `GET /api/jobs/active`, `GET /api/jobs/{id}`, `POST /api/jobs/{id}/cancel`; single asset: `POST /api/pipeline/run/{asset}?scenario=1\|2`; `POST /api/pipeline/run-all` |
| **Evidence** | `GET /api/validation/{asset}` (walk-forward + verdict), `GET /api/backtest/{asset}`, `GET /api/forward-ledger`, `GET /api/live-scoreboard`, `GET /api/performance` |
| **Journal & allocation** | `GET /api/journal`, `POST /api/journal/reconcile`, `GET /api/allocation` |
| **Portfolio** | `GET /api/portfolio/trade-brain?capital=&target_vol=&trend_filter=&include=&exclude=&since=` |
| **Mixture-of-experts range** | `GET /api/moe/status`, `/api/moe/readings`, `/api/moe/readings/{asset}` (also inside every signal as `moe_forecast`) |
| **Market & assets** | `GET /api/assets`, `POST /api/assets`, `DELETE /api/assets/{id}`, `GET /api/assets/{id}/history`, `GET /api/live-prices` |
| **Analog exports** | `GET /api/analogs/{asset}/current\|history\|accuracy`, `GET /api/export/{asset}/training-dataset\|analog-trajectories\|signal-history`, `GET /api/export/bulk` |
| **System** | `GET /api/status`, `GET /api/scheduler/status`, `POST /api/scheduler/trade-monitor`, `GET\|POST /api/settings`, `POST /api/settings/test-webhook`, `/api/backups/*` |
| **WebSockets** | `/ws/live-quotes` (the price ribbon), `/ws/pipeline` (job progress) |

```bash
curl "http://localhost:8000/api/v1/predict/BTC"                                   # today's live forecast
curl "http://localhost:8000/api/v1/predict/BTC?date=2024-03-15&n_top=10"          # as of a past date, no look-ahead
curl "http://localhost:8000/api/v1/predict/BTC/range?start_date=2023-01-01&end_date=2024-01-01&step=21&format=csv"
```

---

## 📁 Repository structure

```
knn_trading_bots/
├── run_hub.bat / run_hub.py        # 1-click Windows launcher; server + optional CLI (scenarios, backups)
├── matlab_engine/                  # The KNN engine (source of truth for the signal and the regime rule)
│   ├── run_pipeline.m              #   Master orchestrator: run_pipeline(asset, 1|2)
│   ├── make_inputs.m               #   ~196 causal indicator features
│   ├── causal_regime_labels.m      #   Rolling-rank volatility regimes (tercile in a trailing 756 bars)
│   ├── train_knn.m, rebuild_ensemble.m, calibrate_asset_thresholds.m, backtest_knn.m   # Full Reset: 63 models, thresholds, walk-forward export
│   ├── perm_train.m, perm_search.m, yearsplit_masks.m   #   One training on a year split; the 10-permutation search; train / validation / test masks
│   ├── knn_neighbors_block.m, rank_rows.m   #   Fast engine: neighbours of many days per matrix product (GPU shortlist), vectorised tied ranks
│   ├── future_forecast_knn.m       #   Closed-bar features, Spearman analog vote, 21-day fan
│   ├── multiscale_knn.m, multiscale_walkforward.m, trading_days_after.m   # Weekly KNN and its walk-forward
│   ├── stride_knn.m, stride_knn_cache.m, stride_walkforward.m, load_daily_closes.m   # 2- to 6-bar KNNs and their walk-forward
│   ├── trade_signal.m              #   Card: gates, TP/SL, Kelly, funding, leverage table
│   ├── send_discord_signal.m       #   Chart PNG and embed text (Python is the only sender)
│   └── data/                       #   Price CSVs, signal / backtest / validation JSONs, PNGs; *.mat models (git-ignored)
├── core/                           # Python service layer
│   ├── pipeline.py                 #   Orchestrator: data → MATLAB → voices → gates → journal → Discord
│   ├── data_engine.py              #   Prices, staleness guard, live quotes   ·  scheduler.py: daily run + trade monitor
│   ├── journal.py, trade_costs.py, horizon.py, risk_limits.py, allocation.py    # Tracked trades (net of costs), 21-bar horizon, limits, joint sizing
│   ├── validation.py               #   Walk-forward accuracy, baselines, sizing inputs, edge status
│   ├── year_splits.py, permutation_search.py, training_split.py   # The 10 fixed year permutations, the search that picks one, the split MATLAB reads
│   ├── prehistory.py               #   Older BTC (Bitstamp) and ETH (Bitfinex) bars prepended to the price files
│   ├── analog_engine.py            #   Analog explorer and walk-forward ML dataset exports
│   ├── indicator_catalog.py, export_make_inputs.py   # Studio indicators (a Python twin of make_inputs.m for charting)
│   ├── regime_labels.py            #   Python twin of the MATLAB regime rule
│   ├── multiscale.py               #   Timescale KNNs: reading for the web, walk-forward evidence, fan / gate settings file, ledger columns
│   ├── market_context.py, regime_model.py                   # Market-context voice
│   ├── meta_model.py               #   Pooled meta-model (research; API field only)
│   ├── moe_data.py, moe_views.py, moe_pool.py, moe_dataset.py   # Mixture-of-experts range: causal panel, analog views, pooled library, query dataset
│   ├── moe_models.py, moe_train.py, moe_eval.py, moe_engine.py  #   its experts / gate, walk-forward + yearly retrain, evidence, live reading  ·  models/moe/: the trained models
│   ├── timesfm_engine.py, export_timesfm.py, timesfm_backtest.py   # TimesFM voice (export_timesfm.py is the bridge MATLAB calls during a run) and its out-of-sample check
│   ├── nn_models.py, nn_engine.py  #   Pretrained network (inference)       ·  models/global_nn/: the four checkpoints
│   ├── asset_lab.py                #   Per-asset policy lab (writes the auto-generated block of the playbook)
│   ├── forward_ledger.py, live_scoreboard.py, portfolio_analytics.py    # Forward test, scoreboard, mark-to-market analytics
│   ├── trade_brain.py              #   Risk-managed portfolio
│   ├── research_refresh.py         #   Everything Python-side that a Full Reset refreshes
│   └── notifier.py, backup_manager.py, job_manager.py           # Discord, snapshots, background jobs
├── api/                            # FastAPI app and routers (market, pipeline, journal, portfolio, predict, system, auth, backups, analogs_export, websockets)
├── web/                            # The web terminal: index.html, css/style.css, js/ (app/: the client app in 13 plain scripts, see web/js/app/README.md; charts, drawings)
├── config/                         # assets.json (registry), app_settings.json (git-ignored), jobs_state.json
├── journal/                        # trade_journal.db (SQLite), forward_ledger.csv, text logs
├── data_cache/, backups/           # Cached price history; zip snapshots
├── scripts/research/               # Research scripts (results reset 2026-10-07; rerun for fresh numbers)
├── tests/                          # 200+ pytest tests
├── docs/openapi_description.md     # External prediction API guide
└── ASSET_OPTIMIZATION_PLAYBOOK.md  # Engineering log; its "Per-asset policy lab" block is auto-generated
```

---

## 🧰 Maintenance & troubleshooting

**Yearly: retrain the pretrained network** with fresh prices (a reading from a network trained over 400 days ago is flagged *stale: retrain* on the Forecast panel; about 25 minutes on a GPU):

```bash
python scripts/research/global_nn/build_universe.py --refresh
python scripts/research/global_nn/train_final.py
```

**Yearly: retrain the mixture-of-experts range** (a reading from models trained over 400 days ago is flagged *stale: retrain*; about 2-6 hours on a GPU (350 minutes for 21 assets), because it re-runs the whole out-of-sample chain; it rebuilds the dataset from the price files, refits every expert and the gate, rewrites `models/moe/` and the evidence in `matlab_engine/data/moe_report.json`):

```bash
python -m core.moe_train
```

**Tests** (200+; run them in a *copy* of the project, not the one you trade from: the app posts to Discord and reconciles the real journal, and `config/app_settings.json` holds live secrets). Since 2026-10-23 `tests/conftest.py` snapshots the real files that some tests still write through the live pipeline (price files, signal / card / gate / validation files, the forward ledger, the saved settings, the year split) and puts them back after the run, printing what it undid:

```bash
python -m pytest --ignore=tests/test_scheduler.py --ignore=tests/test_matlab_pipeline.py
```

**Research scripts** live in [`scripts/research/`](scripts/research/README.md): one script per question asked of the data, each with its pass/fail rule and its result.

**Optional command line** (everything is also in the web app): `python run_hub.py --scenario 1 --asset ALL [--discord]`, `--scenario 2 --asset BTC`, `--port 8001`, `--no-browser`.

| Symptom | What to do |
|---|---|
| *Price data for X is not current* | The history is stale or gapped. Run again (it refreshes the data); if it persists, check the connection or the symbol. |
| A job sits at *Queued* / *waiting for the running MATLAB job* | Only one MATLAB job runs at a time. Wait, or press **Cancel** in the banner (it stops every run in flight). |
| *MATLAB pipeline failed* / `matlab` not found | MATLAB R2025b must be installed and `matlab` on the PATH; the two toolboxes above are required. |
| The range card says *this run kept the KNN band* | The range file was missing, or described a different bar than MATLAB's features (a run straddling 00:00 UTC), or `moe_range_enabled` is false; the reason is printed on the card. Run Scenario 1 again. |
| The Forecast tab shows no range card | `models/moe/` is missing (see *Yearly: retrain the mixture-of-experts range*) or PyTorch is not installed; the first request of the day takes 10-20 s while the pooled analog library is rebuilt. The rest of the card is unaffected. |
| The Forecast tab shows no TimesFM / network line | PyTorch, the `timesfm` package, or `models/global_nn/` is missing, or TimesFM failed on that run. The KNN card is unaffected, except that assets whose policy requires TimesFM's agreement abstain (*TimesFM says n/a*). |
| Port 8000 is busy | Start with `python run_hub.py --port 8001`. |
| Scheduled run did not happen | The hub window was closed or the PC asleep; open it (it runs once straight away if the time has passed), or check **Daily Automated Execution** is ticked. |
| A card's date (*Made:* on the Market Matrix, *Prediction:* on the Forecast tab) is not today | That signal comes from an earlier run: the daily run has not happened since. Run Scenario 1 again. |
| An amber notice *The app's code was updated ... after the app started*, or a card missing numbers it should have (2026-11-16: strategy cards with *Today --*) | The hub loads its Python code when it starts; the page is always the new one. Press **Restart the app** in the notice (refused while a run or the readings refresh is working): the black window closes, a new one opens, and the page reloads by itself after about half a minute. If it does not come back within 3 minutes, start `run_hub.bat` again. |

**Honest limits.** Nine assets and 25-65 independent trades per asset cannot prove a small edge; the survivors' history flatters any backtest on these assets; costs are modelled, not your broker's; the hub's journal is a record of its own cards, not of your account.
Nothing here is investment advice.
