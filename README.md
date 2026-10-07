# OmniKNN™ Trading Prediction Hub

[![MATLAB Engine](https://img.shields.io/badge/KNN%20Core-MATLAB%20R2025b-ED6B23?style=flat-square&logo=mathworks)]()
[![Ensemble](https://img.shields.io/badge/Models-63--KNN%20Ensemble-6366F1?style=flat-square)]()
[![Distance Metric](https://img.shields.io/badge/Distance-Spearman%20Rank%20Correlation-00E676?style=flat-square)]()
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20FastAPI%20Web%20Terminal-38BDF8?style=flat-square)]()
[![Alerts](https://img.shields.io/badge/Broadcast-Discord%20Rich%20Embeds-5865F2?style=flat-square&logo=discord)]()
[![Evidence](https://img.shields.io/badge/Evidence-Honest%20Walk--Forward-F59E0B?style=flat-square)]()

A local web app that watches **nine markets** and, once a day, answers one question for each of them: *over the next 21 trading days, LONG, SHORT or ABSTAIN?*
Every answer comes as a trade card (entry, take-profit, stop-loss, risk:reward, position size). Every actionable card is tracked in a cost-aware
journal as a forward trade and judged against what simply holding the asset would have done. Next to the signals sits a **risk-managed, long-only
portfolio page** that forecasts nothing.

> [!IMPORTANT]
> **What the advice is worth.** In walk-forward tests (the model is re-tuned only on the past and scored on the block after it) **no asset's calls beat simply
> holding it with any statistical confidence**: two of nine beat it on the point estimate, seven do not. No signal tried here (the KNN, a market-context
> model, Google's TimesFM, a network pretrained on 9.4 million daily returns) comes near the AUC of about 0.75 that 70% accuracy would need; the best honest
> figure is 0.54. So a LONG or SHORT card is a **small, stop-protected tilt, not a prediction**, and on most days most assets say ABSTAIN. What did hold up in
> every study is *risk control*: the Risk-Managed Portfolio tab (its defensive mode) cut crash losses by roughly 60-75% in the tests, without beating buy-and-hold on return. The hub places no orders and nothing here is financial advice.
> Details: [What the evidence says](#-what-the-evidence-says) and [`ASSET_OPTIMIZATION_PLAYBOOK.md`](ASSET_OPTIMIZATION_PLAYBOOK.md).

**Contents:** [Quick start](#-quick-start) · [Run it every day](#-run-it-every-day-for-advice) · [Reading the advice](#-reading-the-advice) · [How it works](#-how-it-works) ·
[Evidence](#-what-the-evidence-says) · [Risk-managed portfolio](#-risk-managed-portfolio-the-trade-brain) · [Guard rails](#-guard-rails) · [Settings](#-settings-reference) ·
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

The first time an asset is predicted, its 63 models are trained automatically (about 4-6 minutes per asset, longer for BTC); after that a daily run takes a minute or two per asset.
Discord is optional: add webhooks under **Settings & Alerts** when you want cards and closure alerts posted.

The nine assets: **BTC, ETH, SP500 (^GSPC), GOLD (GC=F), JPY_USD (JPY=X), NVDA, GOOGL, BRK_B, WTOIL (CL=F)**. Add more with **+ Add Asset** in the header (checklist: [`ASSET_PLAYBOOK.md`](ASSET_PLAYBOOK.md)); a new asset is trained
automatically in the background.

| Tab | What it is for |
|---|---|
| 📊 **Market Matrix** | One card per asset: signal, entry / take-profit / stop-loss, walk-forward accuracy next to a blind guess. **Your daily glance.** |
| 🎯 **Forecast & Trade Card** | The full trade card, the 21-day forecast fan, the market-context line, TimesFM, the pretrained network and the **mixture-of-experts range** (cyan band and card), sizing, copy / post to Discord |
| 📈 **TradingView Studio** | Price charts with indicators, the matched historical analogs and the fan, drawing tools |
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
| **Once a day, after 00:00 UTC** | Set **MODE: Scenario 1 · Today's Prediction** and **TARGET: All Assets**, press the big button (it reads **Run All (Today's Prediction)**), wait for the progress banner to finish. (Or switch on the automatic daily run, see below.) | Header | 2 min of clicking, 15-20 min of waiting |
| After the run | Read the **Market Matrix**. **ABSTAIN = do nothing.** A LONG or SHORT card is worth opening. | Market Matrix → Forecast & Trade Card | 1-3 min |
| While trades are open | Nothing: the monitor closes them at take-profit, stop-loss or the 21st bar and posts an alert. Look at the scoreboard when you like. | Live PnL & Performance | — |
| **Weekly**, after the last trading day's close | Compare *Holding* with *Target if rebalanced today*; trade toward the target at the next close. | Risk-Managed Portfolio | 5 min |
| **About once a quarter**, or when you add or repair an asset | **MODE: Scenario 2 · Full Reset**, then make a backup snapshot. | Header; Settings → Backups | ~45 min for nine assets (unattended) |
| **Once a year** | Retrain the pretrained network and the range engine ([Maintenance](#-maintenance--troubleshooting)). | — | ~25 min + ~2 h |

### Why once a day, and why after 00:00 UTC

The KNN (and the pretrained network and the portfolio page) only ever use **closed** daily bars: a bar dated today (UTC) is still moving and is left out, and so is a bar whose volume is under 35% of the recent median
(a half-formed bar). A run at 09:00 and one at 21:00 on the same date therefore use *identical* features, regime and votes; only the live "entry" price differs (and with it the risk:reward the gates check). After 00:00 UTC the
previous session is final for every asset (the NYSE close, the crypto daily candle, the FX bar), so that is the earliest moment a run has all of yesterday's
information. Running more than once a day adds nothing. (00:00 UTC is 01:00 in UK / Portuguese summer time and 00:00 in winter.)

### What one daily run does for each asset (about 1.5-2 minutes)

1. Refreshes the price history and the macro series. It **refuses to forecast on stale or gapped data** ("Price data for X is not current"): re-run once and, if it persists, check the connection.
2. Takes the last closed bar, classifies its volatility regime, lets that regime's **21 KNN models** vote on the 21-day direction, and compares the vote with the regime's confidence threshold.
3. Runs six more KNNs over the full price history: **weekly** (Friday closes) and **2-, 3-, 4-, 5- and 6-bar** (every k-th daily close). Each has its own mean, median and P5 / P25 / P75 / P95. Since 2026-10-06 **the forecast fan is the bar-by-bar average of the seven KNNs' lines** (daily included, with its own analog band), and since 2026-10-07 the **take-profit is the fan's P95** (P5 for a short) and **the stop-loss its P5** (P95), with a minimum risk:reward of 1:1.0 (Test 9: with the median as take-profit no call ever reached 1:1.2). Switch *Forecast fan = average of the 7 KNNs* off on the Settings page to go back to the previous fan: the daily KNN's median and mean with the **mixture-of-experts range** as the band (Python writes that range to `matlab_engine/data/<ASSET>_range_override.json` before MATLAB runs).
4. Builds the trade card: entry, take-profit, stop-loss, risk:reward, funding drag, Kelly sizes, a leverage table. Adds the other voices (market context, TimesFM, the pretrained network, Kronos) and the mixture-of-experts range as *information*.
5. Applies the gates: risk gates, the **agreement gate** (a LONG / SHORT needs all seven KNNs to point the same way; Settings: *Trade only when all 7 KNNs agree*), the per-asset policy, the short-side policy, the position limits. Whatever blocks a call is **printed on the card**.
6. Logs the card in the journal (an actionable card becomes a tracked trade), logs every voice's reading in the forward ledger, and posts to the enabled Discord channels.

Assets run one at a time (MATLAB is started once per asset and only one MATLAB job runs at once), so all nine take 15-20 minutes. The banner at the top of the page shows progress, a live log
and a Cancel button, and it survives a page refresh.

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
| **Trade monitor** | Every 10-30 minutes (Settings; on by default), first check about 15 seconds after launch | Fetches live quotes for the nine assets (Binance for BTC and ETH, Yahoo for the rest), checks every open trade against the stored daily bars and the live price, closes any that reached take-profit, stop-loss or the 21st bar (net of costs), updates the journal and posts closure alerts to your *Closed trades* Discord channels (retrying any that failed earlier). No MATLAB, TimesFM or model is involved; it is a few seconds of work |
| **Daily run** | Only if *Daily Automated Execution* is ticked, at the chosen UTC time | Scenario 1 for all assets, posted to Discord. Off by default |
| **Live price ribbon** | Only while a browser tab is open | Streams quotes over a WebSocket; the server refreshes them at most every 8 seconds. With no page open it does nothing |
| **Job progress** | Only while a run is in progress | Streams progress and log lines to the banner |

Everything else happens only when you ask for it. Forecasts, MATLAB, TimesFM and the pretrained network run only inside a run (Scenario 1 or 2), nothing is retrained on its own, and the hub never places orders.
The **Risk-Managed Portfolio** is passive: it is computed when you open its tab, from the price files already on disk (no network), and nothing else in the hub depends on it. The forward ledger is resolved when you open the Performance page or after a Full Reset, not on a timer.
The price files get their new daily bars when a run happens, or when you open an asset's history or Studio chart and its file is more than 8 hours old. The monitor reads those files, so a brief spike through a stop or target *between* two checks can be recorded late: it is applied, with the pessimistic fill rules, once that day's bar arrives.

### What to do with a LONG or SHORT card

1. Open **Forecast & Trade Card** and read the **Advice Reason**, the **Edge status** (*No edge / Unproven / Edge supported*) and the **Market context** line. The edge is unproven for every asset today.
2. Check the levels: **Entry**, **Take-Profit**, **Stop-Loss**, **Risk:Reward**, the **Exit by** date. A high risk:reward often just means a tight stop (stops are at least 1% from entry), not a better bet.
3. Size from the card, not from conviction: the card shows Quarter / Half / Full Kelly, already capped by the per-trade risk limit (2% of capital by default, only 35% of that for an unproven edge, and shorts are probe-sized). Half Kelly is the sensible ceiling.
4. If the live price has already travelled a good part of the way to the stop or the target since the card was made, the card's risk:reward is stale: skip it rather than chase.
5. The hub **places no orders**. If you trade it, you place the order, the stop and the target yourself at the card's levels and exit on the "Exit by" date if neither is hit. The journal tracks the *card's* prices (net of modelled costs), not your fills.

If a card is blocked, the status says why: **HOLD (position already open)**, **NOT OPENED (position limit)**, **ABSTAIN (Shorts Off)**, **ABSTAIN (Risk Gate)**, **ABSTAIN (Asset Policy)**.

---

## 🔎 Reading the advice

### The Market Matrix card

Signal chip (**LONG / SHORT / ⚪ ABSTAIN**), *Confidence*, **ENTRY / TP (P50) / SL (TAIL) / R:R** (dashes when abstaining), **walk-forward accuracy with the number of independent trades and the blind-guess figure beside it**,
the tuned backtest figure (marked *optimistic*), the date made, and buttons for the Forecast, the Studio, the History and a Discord post.
The header cards summarise the day: how many signals are active, how many abstain, the **average walk-forward accuracy** and how many of the nine assets beat their baseline with confidence.

### The trade card, line by line (real card, JPY/USD 2026-09-30, abridged)

```
========================================================================
  TRADE SIGNAL CARD — 2026-09-30
========================================================================
  Raw Model Consensus: LONG ▲
  Confidence:          100.0% (Agreement = 1.000, Threshold = 0.590)
  Regime:              HIGH VOLATILITY (Regime 3) | 21d Fwd Vol: 11.8% (EXPANDING)
  Model Agreement:     21/21 active models agree (100.0%)
  Historical Accuracy: 52.8% out-of-sample (95% CI 34.4-68.6%, 29 independent trades; a direction-blind caller would get 52.7%, edge not statistically proven)

  ACTIONABLE ADVICE:   LONG ▲
  Advice Reason:       Meets all risk management and trend alignment parameters.

  Entry Price:     $157.40  (current close)
  Take-Profit:     $163.56  (+3.9% asset, +15.7% leveraged)
  Stop-Loss:       $155.83  (-1.0% asset, -4.0% leveraged)
  Risk:Reward:     1 : 3.91

  FUNDING DISCOUNT ANALYSIS (21-Day Horizon at 0.0300% daily):
  Net Take-Profit PnL:  +13.1% leveraged (Funding Discounted)
  Net Stop-Loss PnL:    -6.5% leveraged (Funding Discounted)

  KELLY CRITERION POSITION SIZING (Capital = $1,000.00 | p_win = 55.9% [walk forward long], edge unproven: probe size):
  - Quarter Kelly (25%): Margin: $111.67     | Notional: $446.67
  - Half Kelly (50%):    Margin: $175.00     | Notional: $700.00
  Liquidation:     $118.64  (-24.6% from entry, at 4x leverage with 0.5% MMR)

  Expected Move (Blended 70/30): +2.91% asset (+11.66% leveraged) over 21 days
    • OmniKNN Consensus:         +3.82%
    • TimesFM Forecast:          +0.79% (UP)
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
| **Historical Accuracy** | The *honest* walk-forward figure with its 95% interval and the direction-blind benchmark. This is the number to trust, not the tuned backtest. |
| **Actionable Advice / Advice Reason** | The decision *after* the gates, and why. |
| **Entry / Take-Profit / Stop-Loss** | Entry is the last price in the data when the card was made. Take-profit is the **median** of the 21-day analog fan (at least 1% from entry); stop-loss is the adverse **tail** of the fan (at least 1% from entry). They are fixed prices the journal and the monitor use. |
| **Funding / Kelly / Liquidation** | Cost of carrying a leveraged long for 21 days (0.03% a day; shorts are not credited), position sizes from the *walk-forward* win probability shrunk toward the base rate, and the liquidation price at the chosen leverage. |
| **Expected Move (Blended 70/30)** | 70% KNN + 30% TimesFM. **Display only**: it does not decide, size or filter anything. In the card text and Discord, "TimesFM" is Google's foundation model; the project's own pretrained network is shown separately on the Forecast panel. |
| **Conviction Multiplier** | Printed for information (how well TimesFM and the KNN agree). It does **not** change the position size. |

### Why a card says ABSTAIN

A KNN vote has to survive several gates; the card prints the first one that stops it.

| Message on the card | What it means |
|---|---|
| *Low model consensus / confidence below trading threshold.* | The confidence is under the regime's threshold, or the analogs' endpoints disagree (coherence under the regime's bar). |
| *Trajectory is Bearish-Biased / Bullish-Biased … Skip LONG / SHORT trade.* | The vote is LONG (SHORT) but the median 21-day path is more than 0.5% against it. The vote can be 100% and still abstain. |
| *RISK GATE: Risk:Reward 1:x is below the minimum 1:1.20.* | Not enough reward for the stop (minimum is a setting). |
| *RISK GATE: Stop-Loss would be hit AFTER liquidation…* | At the chosen leverage the position would be liquidated before the stop; lower the leverage setting. |
| *RISK GATE: target / stop are not on the correct sides of the entry* | The levels cannot belong to the direction; the call is refused. |
| *ASSET POLICY: longs (shorts) disabled for X…* / *X trades only when TimesFM agrees…* | The per-asset policy lab found that direction losing in walk-forward, or that the asset does better when TimesFM agrees. |
| *ABSTAIN (Shorts Off)* | Shorts are switched off in Settings. |
| *HOLD (position already open)* / *NOT OPENED (position limit)* | The asset already has an open trade, or its correlated group is full. Not logged, not posted. |

### Other lines on the Forecast tab

* **Edge status**: *No edge* (walk-forward accuracy does not beat the best of "always long", a direction-blind caller and 50%), *Unproven* (beats them but the 95% lower bound does not), *Edge supported* (even the lower bound does).
* **Market context**: *Favorable* when the market-context model puts this asset in the top 30% of its own history for P(up in 21 days), else *Neutral*; the line below it gives the **track record of that tier**
  (*Context + KNN long*, *Context favorable*, *No alignment*: how often the asset rose, with the number of independent trades and the base rate) and, once outcomes exist, the **live** record since the model was fitted.
* **TimesFM** (purple bar) and **Pretrained network** (blue bar): their own forecast, labelled *information only*.
* **Timescale KNNs** (amber bar; the amber line is the weekly KNN, the pink line the average of the five 2- to 6-bar KNNs, solid = mean, dotted = median, dots = the weekly KNN's predicted Friday closes; the thin grey lines are the daily KNN alone): each one's 21-bar mean, median and 90% band, how many of the seven point up, whether the fan is their average and whether the agreement gate is on, and **each one's walk-forward record for this asset** (none beats always long on direction by itself). The card has a line for the weekly KNN, one for the five stride KNNs and one for the agreement.
* **Forecast range: mixture of experts** (the cyan-bordered card; since 2026-10-02 also **the fan's P5 / P25 / P75 / P95 lines**, the card's stop-loss and the *Forecast Range* line): where volatility-routed experts put the 5%, 25%, 50%, 75% and 95% points of the 21-day return. The card shows the **previous KNN band** next to it (also drawn as two thin grey dotted lines on the fan), the volatility regime it read, which experts it relied on, the analogs the trust network weighted most, and the out-of-time record (below). It is a **range, not a direction**: the LONG / SHORT call and the take-profit (the KNN median) are unchanged. If this run kept the KNN band (models missing, or the range did not match the card's bar) the card says so and why.
* **Liquidity Sweep & Fakeout Radar** and **Kelly / Portfolio Capital Allocation** widgets: the allocation widget sizes all active signals jointly, counting open positions, their stops and the correlation between assets.

---

## 🧠 How it works

```
 Yahoo Finance (+ Binance live crypto quotes) ─► data engine ─► clean daily OHLCV CSVs (closed bars only; stale/gapped data refused)
                                      │
            ┌─────────────────────────┴──────────────────────────────┐
            ▼                                                        ▼
  MATLAB R2025b KNN engine  (source of truth)             Python voices  (information)
  regime (rolling rank) ─► the 21 models of that regime   · market-context model (long-only)
  ─► Spearman analogs vote ─► regime threshold            · Google TimesFM 3.0
  ─► 21-day fan ─► card: entry / TP / SL / R:R / Kelly    · pretrained network (GRU + transformer)
                                                          · mixture-of-experts range (analogs + networks + volatility model)
            └─────────────────────────┬──────────────────────────────┘
                                      ▼
        Python gates: risk gates · per-asset policy · short policy · position limits
                                      ▼
   Trade journal (net of costs) ─► monitor (TP / SL / 21st bar) ─► Discord alerts
   Forward ledger (every voice, every day, resolved 21 bars later) ─► scoreboard
```

**Data.** Daily bars from Yahoo Finance (the live crypto ticker also uses Binance), FX bars re-labelled to their trading day. A history is refused if its last bar is older than 3 days (24/7 assets) or 5 days (others), or if it has a gap
over 20 days in the last three years.

**Regimes.** A bar's regime is the **tercile of its 21-bar return volatility within the asset's trailing 756 bars** (`matlab_engine/causal_regime_labels.m`; `core/regime_labels.py` is the identical rule and the tests compare them).
It is causal, so every regime keeps about a third of the bars through time, and there are no stored cut-offs that go stale.

**The 63-model KNN ensemble** (`matlab_engine/`). 21 models per regime (an odd number, so a vote cannot tie). Each model has its own feature subset (screened from about 196 indicators), lookback window, neighbour count and vote weight.
Distance is the Spearman rank correlation with tied ranks (`tiedrank`), not Euclidean distance, and the analog library is rebuilt from the latest data at every run (only analogs whose 21-day outcome is already known can match).
A model's nearest analogs give it a direction (their forward returns, weighted by closeness); the models' weighted votes give the consensus. Only the 21 models of the *current* regime vote.
The **confidence** is one of three statistics chosen per regime when the thresholds are calibrated (vote magnitude, the weight share of models that agree, or both multiplied; calibration balances precision against coverage).
The call stands only if it clears that regime's confidence threshold *and* its analog-coherence threshold (how well the analogs' own 21-day endpoints agree); otherwise the answer is ABSTAIN.

**The forecast fan.** The matched analogs' 21-day forward paths give a median (**P50**) and mean path, anchored at the last closed bar; the card's take-profit is the KNN P50 end point. Since 2026-10-02 the fan's **outer lines (P5, P25, P75, P95) are the mixture-of-experts range** (below), not the analog paths' own percentiles, and the stop-loss is the adverse tail of that range: the lowest point of the P5 path for a long, the highest of the P95 path for a short, at least 1% away. The analogs' own band is still saved in the signal (`knn_predicted_p*`) and logged next to the range in the forward ledger. Switch the replacement off with `"moe_range_enabled": false` in `config/app_settings.json` (no web control).

**The voices next to the KNN** (what each one is, and what it is allowed to do):

| Voice | What it is | Allowed to | Honest out-of-time AUC for "rose over 21 bars" (pooled / within each asset; 0.5 = nothing) |
|---|---|---|---|
| **KNN analog vote** (MATLAB) | The 63-model ensemble above | **Make the LONG / SHORT call** | 0.524 / 0.515 (every per-asset interval contains 0.5) |
| **Market-context model** (`core/regime_model.py`) | One small logistic model on cross-asset context (volatility indices, yield curve, credit, dollar, copper/gold, rotation; every input lagged one day; refit yearly) | Tag a day *Favorable* (long-only); shown with its track record; does not gate | **0.540 / 0.531**, above 0.5 in 14 of 14 test years: a real but modest lift |
| **TimesFM 3.0** (`core/timesfm_engine.py`) | Google's 200M-parameter zero-shot forecaster, 512-bar context | Information, plus the per-asset policy below. Its own switch to veto or size trades (`timesfm.govern_signals` and `governance_validated`) is **off** | 0.488 / 0.468: **no skill** on these assets |
| **Pretrained network** (`core/nn_engine.py`) | GRU + patch-transformer, four models, trained on 1,086 public series (9.4 million daily returns, from 1926), frozen and applied onward | Information only; its reading is logged for the forward test | 0.530 / 0.504: a between-asset effect, no timing skill |
| **Kronos-small** (`core/kronos_engine.py`, [shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos), MIT) | A 25M-parameter model pretrained on candlestick data from 45 exchanges; reads the last 512 daily OHLCV bars and samples 20 futures of 21 bars (P(up) = share ending higher). Fetch the files with `python -m core.kronos_engine --download` (about 110 MB); without them the voice is simply absent | Information only; logged to the forward ledger (columns `p_up_kronos`, `kronos_ret_pct`) | Out of time on the nine assets since 2025-10: AUC 0.488 (95% 0.38-0.58), direction 48.8% vs 51.3% for always long: no skill |
| **Weekly + 2- to 6-bar KNNs** (`matlab_engine/multiscale_knn.m`, `stride_knn.m`, `core/multiscale.py`) | Six more analog KNNs over the full history, Pearson correlation of the price shape, volatility-scaled outcomes: weekly (13 Friday closes, 20 analogs, splined to the 21 bars) and every 2nd ... 6th daily close (14 closes, 20 analogs at least 21 bars apart, their next 21 daily bars). The monthly KNN was removed (6.8 points below always long; its 90% band held 78%) | **The fan is the average of the seven KNNs' lines** (take-profit = fan P95 / P5, stop-loss = fan P5 / P95, min risk:reward 1:1.0), and **a trade needs all seven to agree** (two Settings switches, both on); the ledger logs each KNN, the share pointing up and the averaged band | Alone each ties the daily vote and is 3.5-4.7 points below always long. All seven agreeing: +4.8 points on the app's calls (95% +0.3 to +8.4), worse on BTC / ETH, about as good as holding on those days. The averaged band held 90.5% of outcomes in its 90% band |
| **Mixture-of-experts range** (`core/moe_engine.py`) | 21 experts (below) that each give a quantile curve of the next 21-day return; a gate mixes them. Trained on the nine assets since 2001 with analogs pooled across assets | Shown for comparison while the fan is the KNN average; **the fan's range** (P5 / P25 / P75 / P95, hence the stop-loss) when that switch is off; logged to the forward ledger next to the KNN band and the averaged band. Does **not** make the LONG / SHORT call and does not set the take-profit | Not a direction voice (AUC 0.487, calls up whenever it is asked). As a range: 5.2% better quantile score than the plain KNN band, no better than a volatility model |
| **Per-asset policy lab** (`core/asset_lab.py`) | For each asset, picks on the first half of the walk-forward period which directions to trade and whether to require TimesFM agreement, then confirms on the unseen second half | **Can block a call** (reason printed). After the latest Full Reset: SP500, GOOGL and BRK_B long only and only when TimesFM also leans up; GOLD, JPY_USD and NVDA long only; BTC and ETH both ways | Chosen on one half, confirmed on the other; small samples |

A sixth, research-only layer, the pooled meta-model (`core/meta_model.py`: one logistic regression over the KNN vote, TimesFM and trend / volatility features), is attached to the API signal as `meta_model`; the web page does not show it and nothing uses it.

**The mixture-of-experts range** (`core/moe_*.py`, trained into `models/moe/`, evidence in `matlab_engine/data/moe_report.json`). It answers one question: *how far could the next 21 days go?* Every expert emits the same thing, a curve of 19 quantiles (5% ... 95%) of the 21-day return in units of the asset's own volatility, at 5, 10, 15 and 21 bars:

| Expert family | What it is |
|---|---|
| **Analogs** (A) | Three views of "what looks like today": chart shape, indicator windows (the app's Spearman recipe), the global market context (VIX, curve, credit, dollar...). Similarity-weighted quantiles of what happened after the best matches, with the app's own 1/distance weights |
| **Trust-weighted analogs** (T) | A small network that **learns which analogs to trust** by minimising the CRPS of the weighted analog distribution against what really happened (inputs describe *how* an analog matched, never *what it did next*) |
| **Neural** (N) | A network that may only shift, rescale and skew the empirical shape of past outcomes, stopped early on a validation year |
| **Empirical shape** (B) and **volatility model** (V) | The distribution of past outcomes in volatility units, and a ridge regression that predicts the next month's volatility from the volatility state and the global market context (V also gets the analogs' statistics, to test whether they add anything) |

Each family exists as a generalist and as three volatility-regime specialists (low / medium / high, the app's tercile rule), and a **gate** (a softmax on the asset's and the market's volatility percentile) mixes the curves, fitted only on earlier out-of-sample predictions. Pooled across assets the analog library is 73,000 bars: an analog may come from any of the nine markets, because outcomes are measured in volatility units. Every step is causal (truncation tests in `tests/test_moe.py`); a candidate analog's whole 21-bar outcome must be known on the day it is used.

**What the trust network learned** (average within-query rank correlation with its weights): prefer analogs from a **similar volatility percentile** (-0.19 with the gap), the **same regime** (+0.14), the **same asset** (+0.14), and older ones (+0.15); chart-shape and indicator similarity earn almost nothing (+0.04 and +0.03). In its own words: *the market a chart came from matters; how much the chart looks like today's barely does.* It uses about 44 effective analogs where the plain 1/distance weights use about 20.

**Position sizing.** `p_win` is the asset's *walk-forward* hit rate for that side, shrunk toward how often the market moved that way anyway and clamped to 30-65%; Kelly uses the card's risk:reward; the margin is capped so that a stop-out
costs at most the per-trade risk limit (35% of it when the edge is unproven). Shorts are probe-sized (default 50%) until an asset's short calls beat their own base rate with 95% confidence.

**How a trade is booked** (`core/journal.py`, `core/trade_costs.py`):

* Take-profit and stop-loss are the ones the MATLAB card exported; levels on the wrong side of the entry are refused.
* **Pessimistic fills:** if one bar touches both the target and the stop, it is a loss; a gap through a level fills at the open / live price, not at the level.
* **Costs are charged:** 0.05% fee and 0.03% slippage per side, plus 0.03% a day funding on longs (a short is not credited). A "win" is a win *after* costs.
* The horizon is **21 bars**, not 21 calendar days: equities, indices, gold and FX run to the 21st trading day, "Day n/21" counts bars, and an expired trade is closed at that bar's close.
* One open trade per asset, and at most two in the same direction inside a correlated group (crypto: BTC / ETH; US equities: SP500 / NVDA / GOOGL / BRK_B; metals; FX).
* A monitor (every 30 minutes by default) reconciles open trades against live prices and daily bars and posts a Discord alert when one closes.

**The forward ledger** (`core/forward_ledger.py`, `journal/forward_ledger.csv`, `GET /api/forward-ledger`). The only truly clean test is the future. Every run records, per asset and day, what *every* voice said (market context,
KNN, TimesFM, the network); 21 bars later the row is resolved from the price files. Nothing is tuned on it. Two hypotheses were registered before the first row existed (2026-09-30): H1, days flagged *Favorable* rose more often than all days;
H2, on a +1.0 / -0.5 sigma bracket they have a higher mean R-multiple (a lead, not confirmed). No verdict is given until 30 independent favorable trades (voice scorecard: 100 independent windows) have resolved, which takes about eight
to nine months with nine assets; **the first outcomes arrive around 2026-10-31**. That is the "then onwards" test of every voice, on the same rows.

**What a Full Reset (Scenario 2) rebuilds**, per asset: re-screens the candidate indicators, rebuilds the 63 models, recalibrates the per-regime thresholds, runs the causal walk-forward backtest, then refreshes the research files
(walk-forward scores and sizing inputs, the TimesFM check, the per-asset policies, the market-context model, the forward ledger) and predicts today. Feature screening is by *directional* Spearman information coefficient (the 26 symmetric
volatility / dispersion indicators that only look predictive are excluded); volume indicators are skipped for assets with synthetic volume (FX, cash indices); BTC keeps its proven 10-feature foundation while other assets seed each regime from their own
best orthogonal candidates; macro series (10-year yield, dollar index, TIPS, oil) join an asset's pool only where they lift the tuning score. It is *not* a daily job.

---

## 📊 What the evidence says

*The studies below were run in September-October 2026, when MSTR was one of the nine assets. MSTR was removed from the app on 2026-10-06: its own rows and names were taken out, but pooled figures, averages and "n of 9" counts were measured with it and were not re-run.*

### Walk-forward accuracy of the KNN calls, per asset (post-reset, 2026-10-01)

Thresholds are re-tuned on data *before* each cutoff (21-bar embargo, expanding window) and scored only on the later block, one trade per 21-day horizon. **Compare with the last two columns, not with 50%.**

| Asset | Walk-forward accuracy (95% CI) | Independent trades | Always long | Direction-blind caller | Verdict |
|---|---|---|---|---|---|
| BRK_B | 58.1% (40.9-71.3) | 37 | 60.5% | 53.1% | No edge |
| BTC | 54.5% (41.9-65.4) | 65 | 54.1% | 50.3% | Unproven |
| ETH | 56.3% (39.3-71.8) | 32 | 47.2% | 50.1% | Unproven |
| GOLD | 49.7% (32.1-67.9) | 26 | 63.7% | 53.5% | No edge |
| GOOGL | 57.5% (40.7-75.5) | 27 | 60.3% | 56.2% | No edge |
| JPY_USD | 52.7% (34.4-68.6) | 29 | 58.8% | 52.6% | No edge |
| NVDA | 47.9% (30.0-66.5) | 25 | 66.4% | 56.0% | No edge |
| SP500 | 57.6% (41.0-70.7) | 39 | 68.0% | 55.5% | No edge |

Average 52.9%; every 95% interval contains the baselines. These files are rewritten by every Full Reset (`matlab_engine/data/*_honest_validation.json`), so re-check them rather than trust this snapshot.
Pooled over the nine assets the **long calls hit 59.1% (190 independent trades) against 58.8% for always-long over the same windows, and the short calls 44.0% (118 trades) against a 42.9% rate of the market simply falling**: no measurable edge on either side, and only 5-35 independent trades per asset and side. That is why shorts are probe-sized by default.
The "tuned backtest" numbers (for example BTC's 61.9%) come from the block used to *choose* the thresholds and are optimistic; the figures once quoted as "~78-85%" and "profit factor 6.52" were of that kind and are withdrawn.

### Why not 70%?

* **Arithmetic.** With a base rate of 50-62%, reaching 70% accuracy takes a score with AUC about 0.74-0.77 (0.68 for SP500, whose always-long rate is 68%). The best honest AUC anywhere in this project is **0.54**, and 0.54 moves accuracy by about 3 points, not 12.
* **Tested and rejected** (all causal, with the pass/fail rule fixed in advance): more ensembling and tuning, longer windows, gradient boosting on 213 features, pooling the nine assets' analog libraries (72k windows), asymmetric trust in analogs because "always long works", per-asset extra data (funding rates,
  real yields, rate differentials, …), a pretrained network on 9.4 million returns, TimesFM zero-shot. Details, tables and controls: [`ASSET_OPTIMIZATION_PLAYBOOK.md`](ASSET_OPTIMIZATION_PLAYBOOK.md) and [`scripts/research/`](scripts/research/README.md).
* **Win rates are gameable.** On a long-only test with the app's costs, a take-profit of 0.25 sigma against a stop of 2 sigma wins 72.1% of the time and *loses* 0.68% per trade; the brackets that make money win about half the time. Funding alone (0.63% per 21 days at 0.03% a day) turns a 58% directional hit rate into a ~50% net win rate on a plain hold.
* **Honest ceiling with free daily data: about 61-64%** on selective long-only calls (market context *Favorable*: 61.2%; *Favorable* and the KNN long: 63.8% on 103 independent trades), against a 58% base rate.

### Can a rule beat buy-and-hold? (tested 2026-10-01)

The objection is fair: buy-and-hold is fully exposed in a crash. So the question was put to a test whose rules were fixed before any result ([`scripts/research/better_brain_test.py`](scripts/research/better_brain_test.py)): twelve textbook rules, **no tuning** (trend filters, volatility targeting, a 15% "stop-loss" rule, and the Trade Brain with and without the trend filter), run on the US market 1927-2026 (cash earns the risk-free rate, costs charged) and on 31 world stock indices.

| Whole history, US market | CAGR | Sharpe (excess of cash) | Worst drawdown | 2008-09 |
|---|---|---|---|---|
| Buy and hold | 10.2% | 0.46 | -84.1% | -44.6% |
| Hold above the 200-day average, otherwise cash | 9.8% | 0.58 | -37.3% | -9.2% |
| Trend flags x volatility target (15%) | 9.2% | 0.61 | -32.1% | -4.9% |
| Trade Brain on 49 industries, standard | 9.0% | 0.58 | -54.5% | -16.5% |
| Trade Brain on 49 industries, **defensive** | 10.5% | 0.77 | -41.3% | -13.3% |

* **In crashes: yes, by a wide margin.** Every rule cut the worst drawdown, and on the 31 world indices the rules cut it in 97-100% of them (the median index kept 51-70% of buy-and-hold's drawdown). In 2008-09 the market lost 44.6% and the rules lost 5-25%.
* **On raw return: no.** On the US market the best rules matched buy-and-hold (9.2-10.5% against 10.2% a year). On the world indices the median rule gave up 1.0-2.4 points a year and raised the Sharpe ratio in only 39-61% of them; in the 2010-2026 bull market buy-and-hold had the better Sharpe ratio (0.77 against 0.56-0.71).
* **The pre-registered pass rule** (better Sharpe over the whole history and in 3 of 4 eras, drawdown at most 60% of the market's, CAGR within 1.5 points, and a better Sharpe in 70% of the world indices for the single-series rules) was met only by the **Trade Brain with the trend filter**, which is why that is now the default. Caution: it was the best of twelve looked at on the same data. Checked afterwards on the 31 world indices as one portfolio (1990-2026) it kept its edge in protection and gave up return: 8.2% a year, Sharpe 0.69, worst drawdown -21.7%, against 10.7% / 0.51 / -55.5% for the S&P 500 and 10.9% / 0.65 / -51.5% for equal-weighted indices.
* **The only lever for more return is leverage.** Scaled up to the market's own volatility (about 1.9x, borrowing at the risk-free rate plus 0.5%), the defensive Trade Brain would have earned 16.0% a year with a -66% worst drawdown over the 99 years. That needs margin, financing and gap risk the hub does not take; it is shown only to size the trade-off.
* **On your own nine assets, one at a time** (a look after the verdict, [`hub_assets_rules_test.py`](scripts/research/hub_assets_rules_test.py)): the rules shrank the worst drawdown in 89-100% of them (the median kept 41-91% of buy-and-hold's), raised the Sharpe ratio in 33-78% of them, and cost a median 0.4-3.4 points of yearly return. The high-flyers differ: bitcoin (only eight years, two crashes) with the 12-month rule earned 52.9% a year, Sharpe 1.05, worst drawdown -53%, against 38.6%, 0.80 and -77% for holding; NVIDIA with the 200-day rule 34.0%, 0.86 and -57% against 30.2%, 0.72 and -90%; Berkshire and gold lost ground. Treat the crypto rows as an illustration, not as evidence.
* **The KNN as a danger gauge: no.** Next-21-day volatility is predictable (R² 0.76 from trailing volatility alone), but adding every KNN output (confidence, analog coherence, predicted move, regime, vote) adds +0.5 points of R² (95% interval -0.01 to +0.95 points) and +0.002 AUC for spotting a sharp drop (`scripts/research/knn_danger_test.py`). Pointing the KNN at risk instead of direction does not help; a three-line volatility formula already says it.

So a rule *can* beat buy-and-hold where you feel it, in the crash, and the defensive Trade Brain does. No rule tested beats it on return in every period and market, and none can be expected to: the protection is paid for in the bull markets.

### Does leverage, or going long and short, fix it? (tested 2026-10-01)

The claim, as put to this project: *"a 2x long beats buy-and-hold in every asset, and long/short with a 2-5x multiplier is a safe way to profit from knowing when to buy and sell."*
The test was built to favour it (borrowing at the risk-free rate plus 0.5%, perfect rebalancing to exactly Lx at every close with no intraday liquidation, survivors in the sample): [`leverage_test.py`](scripts/research/leverage_test.py) and [`all_tools_longshort_test.py`](scripts/research/all_tools_longshort_test.py).

| Constant leverage against buy-and-hold, every series with 5+ years | Series | 2x beats holding | 2x lost money | 3x lost money | 5x lost money |
|---|---|---|---|---|---|
| All | 1,082 | 23% | 33% | 71% | 96% |
| Stock indices | 31 | **81%** | 0% | 10% | 74% |
| ETFs | 66 | 42% | 20% | 48% | 76% |
| US industries 1926- | 50 | 50% | 16% | 38% | 90% |
| Stocks (today's S&P 500 members) | 491 | 25% | 23% | 68% | 99% |
| Commodities | 22 | 14% | 64% | 86% | 95% |
| Crypto | 17 | 0% | 82% | 100% | 100% |

* **Not "every asset".** On the eight assets since each one's first bar, 2x beat holding in **three** (gold 16.6% against 11.0% a year, Alphabet 38.7% against 24.8%, Berkshire 13.4% against 10.6%) and lost to it in five (bitcoin, Ethereum, NVIDIA, the S&P 500, the yen). 3x ended near zero in bitcoin, Ethereum and NVIDIA; 5x ended near zero in four of the eight (those three and the S&P 500) and fell about 99% or more from a peak in all eight.
* **Why, in one line.** Growth at leverage L is about `L(mu - f) + f - L²sigma²/2`, so 2x beats 1x only when an asset's excess return is above 1.5 times its variance, i.e. when its growth-optimal ("Kelly") leverage is above 1.5. The eight assets' Kelly leverage: gold 3.2, Alphabet 2.7, Berkshire 2.1, bitcoin 1.45, S&P 500 1.35, NVIDIA 1.33, Ethereum 0.8, yen -0.4. The three above 1.5 are exactly the three where 2x won.
* **"Safe" multiplier.** The largest leverage that would have survived each asset's worst fall from a peak is 1 / that fall: bitcoin 1.2x, Ethereum 1.1x, NVIDIA 1.1x, S&P 500 1.2x, Alphabet 1.5x, Berkshire 1.9x, yen 2.1x, gold 2.3x. Not 5x for any of them.
* **Real margin, not the best case.** Opening a 2x / 3x / 5x position at 143-1,170 start dates per asset and holding up to 3 years, with liquidation on the intraday low at 0.5% maintenance margin, it was liquidated in 31% / 45% / 60% of bitcoin's windows, 48% / 71% / 83% of Ethereum's and 29% / 42% / 56% of NVIDIA's. Even where 2x beat holding most of the time (Alphabet 89% of windows, gold 83%, Berkshire 83%) it was not every time.
* **Long/short with a "when to buy and sell" rule.** The 200-day trend rule on 40 series (the nine assets and 31 world indices): long/short at 1x beat buy-and-hold in 0 of 40; at 2x, 3x and 5x it **lost money in 45%, 85% and 98%** of them. Long/flat at 2x beat the return of holding in 70% of them (median 10.6% against 10.1% a year) but with a deeper worst drawdown than holding in 57% (median -68% against -60%); at 3x the drawdown was worse in all of them.
* **Every tool together.** The KNN, TimesFM, the pretrained network and the market-context model each voted long or short per asset per week (all out of time), the combined vote was traded with costs, borrow fees and financing, and compared with buying and holding the same nine assets (pooled, since 2021-02): holding 28.1% a year, Sharpe 1.02, worst drawdown -42%; long/flat 9.7%, 0.75, -17%; long/short 0.3%, 0.04, -33%; long/short only when all agree 3.2%, 0.42, -9%; long/short at 2x -5.1%. Against 300 random-vote strategies with the same long/short mix, the combined vote's Sharpe beat only 11% (long/short) and 16% (long/flat): no better than chance. No tool alone came close either (long/short a year: market context -1.8%, network +1.2%, TimesFM -3.3%, KNN +2.6%). The pre-registered pass rule failed.

So it is not *mathematically* impossible to improve on buy-and-hold with the right longs and shorts: someone who knew them in advance would crush it. What the tests show is that none of these tools knows them, and that leverage multiplies a wrong guess exactly as faithfully as a right one. Where leverage did help (indices, gold, Alphabet, Berkshire) it was because those assets had a high growth-optimal leverage, a property of the asset and the period, not of the multiplier.

### "But long/short trades have an expiry date and volatility lets them hit their targets often" (tested 2026-10-01)

True, and measured ([`bracket_longshort_test.py`](scripts/research/bracket_longshort_test.py)): a long **and** a short on every bar of the nine assets since 2012 (so the direction is a coin flip), each closed at the first of a take-profit, a stop (both sized in the asset's own 21-day volatility, judged on daily highs and lows, the stop first when both are touched in one bar) or the 21st close, with the app's costs.

| Target / stop (21-day sigmas) | Target hit | Stop hit | Expired | Average win | Average loss | Result per trade |
|---|---|---|---|---|---|---|
| 0.25 / 2.0 | **76%** | 5% | 19% | +2.2% | -9.6% | **-0.66%** |
| 0.5 / 0.5 | 47% | 47% | 6% | +4.4% | -4.8% | -0.31% |
| 1.0 / 1.0 | 28% | 28% | 44% | +6.7% | -6.7% | -0.46% |
| 2.0 / 1.0 | 7% | 29% | 64% | +7.8% | -6.5% | -0.32% |

* **The hit rate is set by how close you put the target, not by skill.** Put the target near and the stop far and three trades in four hit their target; each loss then costs about four wins. Every bracket lost money per trade for a coin-flip direction (-0.1% to -0.7%).
* **Volatility raises both.** A fixed +3% / -3% bracket was hit at the target 32% of the time in the calmest third of entries and 48% in the most volatile third, but the stop was hit 32% and 52% of the time; the result per trade was -0.45%, -0.29% and -0.34%. More movement means more touches of *both* sides.
* **The expiry date is not neutral.** 19% to 64% of trades ran to the 21st bar, where the result is a coin flip minus costs.
* **Which side makes money.** In this sample (survivors that mostly rose) the long side earned between -0.06% and +0.86% per trade and the short side **lost 0.7% to 1.6% per trade** in every bracket: the money leaks out of the shorts.
* **Leverage on the 76%-hit bracket**, trades taken one after another with all the equity, 100 trades, 20,000 simulated runs: at 1x the median run ended at 0.40 of the start and 28% fell below 20% of it; at 2x 80% of runs fell below 20%, at 3x 94%, at 5x 99%. A high hit rate with a fat loss does not survive multiplication.
* **With the tools choosing the direction** (the combined vote of the KNN, TimesFM, the network and market context; 2,414 weekly trades 2018-2026): on the 76%-style bracket (0.25 / 2.0) 79% of the trades won and the result was still **-0.37% per trade**, against +0.01% for always-long, -1.31% for always-short and -0.65% for a coin flip; against 500 random re-assignments of the same long/short mix the tools beat 53% (95% would be needed), and over the six brackets 53% to 73%. Always-long beat the tools' direction in every bracket.

A target that is hit often is half of a trade. What counts is what the stop, the expiry, the costs and the leverage do on the other side.

*Checked a second way* ([`verify_tools_brackets.py`](scripts/research/verify_tools_brackets.py), a plain trade-by-trade loop that writes every trade to `scripts/research/_work/tools_trades_0.25_2.0.csv`): the same 2,414 trades, 79.0% winners, -0.37% per trade. When the tools said LONG (1,700 trades) they made +0.22% per trade, exactly what any long made in those weeks; when they said SHORT (714) they lost **-1.80% per trade**, while simply staying long in those same weeks lost only -0.50%. The ten worst trades were all shorts. Summed over the period (one trade per asset per week): always long +24%, the tools long/short **-903%**, the tools used only to *stand aside* on their SHORT weeks +381%. Standing aside beat always-long in bitcoin, gold, Ethereum and the S&P 500 and lost to it in NVIDIA, Alphabet, the yen and Berkshire; against random choices of the same number of weeks it beat 93% (95% would be needed), and it was looked at after the fact on one bracket, so it is a lead, not a result. In the portfolio test above (holding, not brackets) standing aside earned 9.7% a year against 28.1% for holding.


### "The right longs with compounding, for a small account" and "a bot that learns, per asset, what beats buy and hold" (tested 2026-10-01)

[`per_asset_learner_test.py`](scripts/research/per_asset_learner_test.py), on the nine assets only: $1,000 at 1x, a small investor's costs (0.16% a round trip, no funding, no leverage), idle cash earning the risk-free rate, everything **compounded**, one position at a time per asset, from the first week all the tools vote (2017-2021 depending on the asset).

| Asset | Buy and hold | Hold only while the tools say LONG | "Right long" trades (tools LONG, 0.25 sigma target, 2 sigma stop) |
|---|---|---|---|
| BTC | **$8,384** | $2,032 | $1,470 |
| ETH | $1,932 | **$3,237** | $1,944 |
| GOLD | **$3,308** | $2,414 | $2,266 |
| GOOGL | **$5,783** | $1,797 | $2,088 |
| JPY_USD | **$1,457** | $1,174 | $856 |
| NVDA | **$36,743** | $4,120 | $3,722 |
| SP500 | **$2,776** | $1,937 | $1,459 |
| BRK_B | **$2,642** | $1,261 | $954 |

* **Compounding does not change who wins.** It multiplies whatever the trades earn, and buying and holding compounds the large up-moves that the timing sits out (NVIDIA $36,743 against $4,120). Holding ended highest in eight of the nine; the exception is Ethereum, where holding only on the tools' LONG weeks ended at $3,237 against $1,932 with a smaller worst drawdown (-55% against -79%). The size of the account changes none of the percentages; a small account only pays relatively more in fixed fees and minimum order sizes.
* **The "stand aside" lead did not survive real compounding.** Summed over overlapping weekly trades it looked strong; taken one trade at a time and compounded, the tools' "right long" bracket trades beat plain always-long bracket trades only in Ethereum and the yen.
* **The learning bot.** Every January it looks at the past years of one asset only, picks the strategy that compounded best there (buy and hold, three trend rules, a volatility target and, where they exist, every tool-based strategy above) and runs it for the year. Walk-forward, nothing from the future. It beat holding in **1 of 9** assets with the classic menu over each asset's whole history (3-year look-back) and **1-2 of 9** with every tool in the menu (2-year look-back); the bar fixed in advance was 6 of 9. The *hindsight* version, which knows each year's best strategy, turns $1,000 into $97,311 in bitcoin (2018-2026) and $46 million in NVIDIA (2003-2026): that gap is exactly the "right time" that nothing here learns. Last years' winner did not stay the winner.

### "A network trained until a year ago has 79% direction accuracy, how can it lose money?" and Kronos (tested 2026-10-02)

The 79% is not direction accuracy: it is the share of coin-flip bracket trades that hit their take-profit (see above), and those still lost 0.37% per trade. Direction accuracy was tested separately, exactly as asked:

* **The network, retrained to one year ago** ([`global_nn/last_year_test.py`](scripts/research/global_nn/last_year_test.py)): same architecture and 1,086 series, trained only on windows resolved before 2025-03-15, early-stopped on 2025-04..09, then frozen and tested on every window decided 2025-10-01 to 2026-09 (never seen, never tuned). Direction accuracy on the nine assets: **51.1%**, against 51.3% for always long (the assets rose in only 51% of windows that year, so 79% would have needed real skill). Net result per 21-day trade: long/flat -0.21% vs -0.18% for always long. Whole 1,086-series universe AUC 0.529 (95% 0.495-0.553, the interval contains 0.5); during training its validation AUC stayed at 0.50 or below. Its "up if above 50%" rule gave the same call as always long on 7 of 9 assets. Pre-registered rule: **fail**. One year is only 11-16 independent trades per asset, so this cannot prove it never works, but it contains no sign of 79%.
* **Kronos-small** ([`kronos_test.py`](scripts/research/kronos_test.py)): the open candlestick model, run unchanged on 772 windows decided 2025-10-01 or later (after its release, so not in its pretraining), 12 sampled futures each. AUC **0.488** (95% 0.38-0.58); direction 48.8% vs 51.3% always long; long/flat -0.36% vs -0.22% a trade; AUC above 0.5 on 6 of 9 assets but only by chance-sized margins. On windows from 2024-01 to 2025-09 that it may have seen in pretraining it did no better (AUC 0.499) and lost to always long by 18 points. Pre-registered rule: **fail**. It is wired in as a fifth, information-only voice and logged to the forward ledger next to the others, so its forward record is judged on the same rows.

### "A strategy built on data should at least beat buy-and-hold on that data" (tested 2026-10-02, every strategy, in-sample)

[`in_sample_all_strategies.py`](scripts/research/in_sample_all_strategies.py): each strategy family on each of the nine assets over the **whole** history, parameters (trend length 20-300 days, leverage 1-5x) picked **with hindsight** on that same history, so this is the best an in-sample tuner can do. Assets (of 9) on which each beats buying and holding on CAGR:

| Strategy | Beats buy-and-hold in-sample | Worst drawdown, typical |
|---|---|---|
| Trend long/flat, best length in hindsight | **6 of 9** | -32% to -84% |
| 200-day trend, nothing tuned | 5 of 9 (BTC, ETH, NVDA, S&P 500 and one since-removed asset) | -33% to -93% |
| 12-month momentum, nothing tuned | 5 of 9 | -21% to -95% |
| Trend long/flat at 2x / 3x, best length | 5 of 9 / 5 of 9 | -57% to -100% |
| Constant leverage, best in hindsight | 5 of 9 (but 1x is the best choice for 4 of them) | -83% to -98% |
| 2x / 3x constant | 3 of 9 / 3 of 9 | -74% to -100%; 3x ends at $0 in NVIDIA |
| Volatility target 15% / trend x volatility | 1 of 9 / 2 of 9 | smallest of all (-14% to -45%) |
| Trend long/short, best length | 2 of 9 | -40% to -98% |
| The four voices as weekly long/flat, from 2017-2021 | 1 of 9 (Ethereum) | |
| The four voices as weekly long/short | 0 of 9 | |

Reading it fairly: **with hindsight, simple trend rules do beat holding in most of these nine assets, in the data they are tuned on**, and a bigger multiplier on a trend rule raises the return further, at the price of drawdowns of 57-100%. The tool votes (KNN, TimesFM, network, market context) do not, even in their own sample. The tuned winners are the in-sample ceiling: the walk-forward bot that picks last years' winner each January beat holding in only 1 of 9 (above), so most of that in-sample edge does not survive being chosen in advance. The gap between "6 of 9 with hindsight" and "1 of 9 chosen in advance" is the cost of not knowing the future.

### "Try and try again": exotic inputs, sequence networks, liquid assets only, your five assets (tested 2026-10-02, no unseen data used)

[`input_lab.py`](scripts/research/global_nn/input_lab.py), eight rounds: causal Gaussian smoothing, PCA, hand-made multi-scale features, a pretrained autoencoder layer, Haar-wavelet denoising, market-context inputs, GRU and transformer networks, seed replications and ensembles; trained only on the most-traded instruments (324 series, then the 100 most traded plus your five assets) and scored on validation periods, each recipe also on shuffled data as the luck bar. The unseen year was never touched. Results:

* **A real, replicated ranking signal exists, and it is small.** The ensemble of sequence networks ranks "rose over 21 days" with AUC 0.556 (2022-24) and 0.563 (2020-22) against a shuffled-data best of 0.508-0.511. Per asset (2022-24 / 2020-22): SP500 0.62 / 0.62, GOOGL 0.53 / 0.53, ETH 0.52 / 0.54, BTC 0.47 / 0.61, GOLD 0.42 / 0.45. It is strongest on the S&P 500 and absent or inverted on gold.
* **It does not become a profitable strategy.** "Long unless the model puts the day in its asset's bottom 30%" beats holding the same share of the time by +0.20 points a trade in 2022-24 and -0.81 in 2020-22 (both intervals include 0). Every recipe that looked profitable in one era (+1.2 points for the round-4 ensemble, +0.61 for the round-5 wavelet transformer) reversed in the other: the textbook sign of a chance result among about 70 recipes.
* **Used as a ranking it does not pay either** ([`signal_use_test.py`](scripts/research/global_nn/signal_use_test.py), rules fixed before the numbers existed, both eras, your five assets): sizing positions by the model's percentile (same 50% average exposure) earned +0.24% a trade in 2022-24 (interval -0.06 to +0.53) and -0.49% in 2020-22 (-1.87 to +0.68); holding the 2 top-ranked of the 5 assets instead of all 5 lost 0.39% and 0.70% a trade, and the 2 bottom-ranked did better than the top 2 in both periods. Verdict: **the ranking is real but not tradeable with either use.** The one place sizing helped in both periods is not an edge claim: GOOGL +0.59 / -0.07 and SP500 +0.56 / +0.01 are within noise.
* **Smoothing and sequence networks beat the raw network** (raw validation AUC 0.51; smoothed 0.53-0.56), PCA and the plain autoencoder added nothing, and market context did not help. Fewer, more liquid assets raised the ranking AUC (0.54 to 0.556).

### "A mixture of experts, each a KNN + network + other, called by volatility, should make the analogs predict better" (tested 2026-10-02)

Pre-registered ([`PREREGISTRATION.md`](scripts/research/moe/PREREGISTRATION.md)) and scored on the whole distribution of the 21-day return, not only its direction: pinball (quantile) loss, calibration and the probability of reaching a target before a stop. Design and tuning on 2008-2015; **one frozen confirmation run on 2016-2026** (11,967 queries on the nine assets, every expert refit each January on earlier data only, the gate fit only on earlier out-of-sample curves).

| Pre-registered rule | Result | Verdict |
|---|---|---|
| **P1** the mixture is better than the plain app-like KNN band (>= 2%, interval above 0, both halves, >= 6 of 9 assets) | **+5.2%** (95% 3.9 to 6.4), 2016-20 +6.3%, 2021-26 +4.4%, **9 of 9** assets, all 11 years | **pass** |
| **P2** the mixture is better than a plain volatility model (same rule) | -0.2% (-0.6 to +0.2), 3 of 9 assets | **fail**: the analogs add nothing beyond volatility |
| **P3** calibration: the 90% band covers 87-93%, the 50% band 45-55%, in both halves | 90% band **87.7%** (87.1 / 88.2), 50% band **50.0%**; tails 5.7% below, 6.6% above (nominal 5%) | pass (a little narrow at the edges) |
| **P4** the paths give usable probabilities of take-profit (+1.0 sigma) before stop (-0.5 sigma) | volatility model +0.9% Brier skill vs a constant (n.s.), plain analogs **-3.7%**, trust-weighted -1.4%; adding the analog probability to the volatility model's after recalibration: -0.1% (-0.5 to +0.1) | **fail**: raw analog probabilities are *worse than quoting the base rate* |
| **P5** direction (reported) | AUC 0.487; the mixture's median is above zero almost always, so its accuracy (59.2%) is exactly always-long's | no skill |
| **P6** using the range to size a long (risk budget 2% of equity, cap 3x): is the promised risk the realised risk? | losses beyond the budget on 5.2% of trades (nominal 5%; plain KNN band 4.6%, volatility band 4.7%, fixed 1x notional **27.6%**); worst trade -3.8% of equity (KNN band -5.8%, fixed 1x -34%); max drawdown -15% vs -56% at fixed 1x, but growth after costs 1.3% a year vs 7.4% | **fail** the strict rule (not closer to 5% than the KNN band in the first half); the tail is better, the return is not |

What it means:

* **The 5-95% range is real information, but what carries it is volatility.** The plain KNN band covers about as often as the mixture (87.8% vs 87.7%), so it is not "wrong", but it sits in the wrong place more often: 5.2% worse quantile score, in every year since 2016 and on every asset. Replacing the analogs by a ridge regression on the volatility state and the VIX family does as well as the whole mixture (1.2601 vs 1.2622, lower is better).
* **Analogs do help the analogs.** The trust network improves the plain analog band by about 3% (1.288 vs 1.326) and the pooled library by about 0.5%, so *which analogs to trust* is learnable: from the volatility regime, not the chart shape. It still does not reach the volatility model.
* **Routing by volatility regime helps the experts, not the router.** A learned softmax gate collapsed to nearly constant weights (unregularised it over-fit and lost 1.6%); the regime specialists did not beat the generalists (1.2622 all experts vs 1.2609 generalists only). The regime information that matters (the volatility percentile, the market's volatility, the VIX family) is *inside* the volatility model.
* **Do not read the analogs' target probabilities at face value**: a 20-analog "chance of reaching the target" was worse than a constant in every bracket tested.
* **Today's KNN fans disagree with a volatility-based range** (2026-10-01 bar, % from the last close; KNN p5 to p95 against the mixture's): SP500 +0.2 to +7.7 against -4.9 to +5.7 (the KNN's whole band above today's price), BRK_B -1.5 to +6.4 against -5.8 to +6.2, NVDA -10.0 to +6.9 against -13.8 to +17.2, ETH -6 to +49 against -15 to +21. The app's own fans cannot be scored historically (only point forecasts were saved), so the forward ledger now logs both bands for the same rows (`moe_p05..p95_pct`, `knn_p05..p95_pct`) and judges coverage and pinball loss live (scorecard `range_scorecard`, verdict withheld until 100 independent windows).

### "Add a weekly KNN on Friday closes and a monthly KNN on month-end closes, both for the next 21 days" (tested 2026-10-06)

Built as asked ([`multiscale_knn.m`](matlab_engine/multiscale_knn.m)): weekly bars = the close of each week's last trading day, monthly bars = each month's last close, full history. Each finds the 20 (weekly, 13-week window) or 10 (monthly, 12-month window) past stretches whose price shape correlates best with the latest one, takes the weekly / monthly closes that followed them (volatility-scaled like the daily engine), and joins the **mean** and **median** of those closes to today's price with a shape-preserving spline, which gives all 21 daily bars (3 to 5 weekly closes ahead; crypto from a Friday exactly 3; 1 or 2 monthly closes). Settings and pass rules were fixed before any result ([`PREREGISTRATION.md`](scripts/research/multiscale/PREREGISTRATION.md)); the walk-forward runs the shipped MATLAB function on the history cut at every past daily bar (about 70,000 forecasts; scrambling all later prices changes nothing).

| Pre-registered question | Result | Verdict |
|---|---|---|
| **Q1** weekly KNN beats always-long on direction (asset average, interval above 0, both halves) and pooled AUC above 0.5 | **-4.1 points** (95% -5.4 to -2.4); AUC 0.504 (0.492-0.516) | **fail** |
| **Q2** monthly KNN, same rule | **-6.8 points** (-8.8 to -4.9); AUC 0.484 (0.470-0.497) | **fail** |
| **Q3** the daily KNN vote is right more often when weekly and monthly agree with it | +0.85 points (-2.0 to +3.1); on those days always-long still did better (-2.6 points) | **fail** |

Per asset (weekly / monthly mean path, accuracy vs always long): BTC 50.2 / 45.4 vs 55.2 / 50.2, ETH 49.7 / 43.3 vs 52.2 / 46.9, SP500 53.8 / 51.0 vs 60.2 / 60.7, GOLD 53.0 / 47.7 vs 57.3 / 56.5, JPY_USD 51.9 / 52.3 vs 52.1 / 52.2, NVDA 53.7 / 48.5 vs 59.1 / 60.5, GOOGL 54.2 / 47.5 vs 59.7 / 61.5, BRK_B 53.9 / 53.2 vs 57.1 / 57.9, WTOIL 50.8 / 48.9 vs 54.7 / 52.4 (full table: [`RESULTS.md`](scripts/research/multiscale/RESULTS.md)). Like the daily price-shape analogs, slower bars carry no direction information here; the median path does no better than the mean. Both are on the Forecast tab as **information only** and are scored live on the forward ledger next to the other voices. A Full Reset (Scenario 2) re-runs their walk-forward for that asset.

**Blending them in like the TimesFM 70/30 line** (Test 2, same pre-registration file): trading on 0.70 x daily mean + 0.15 x weekly + 0.15 x monthly instead of the daily mean alone lost **0.45% per 21-bar trade** after costs (95% -0.73 to -0.18; 3 of 9 assets better); as a long/flat rule -0.24%, as a confirmation of the app's active calls -0.16%, as TimesFM-style 1.15x / 0.70x sizing -0.07% per unit. The blend flips the daily call on 7-19% of days and those flips lose on average. The card's own TimesFM 70/30 blend, traded the same way, would also have cost 0.28% per trade; it stays a display line.

**Head to head with the daily KNN** (Test 3, same days 2018-2026, day 21): on direction the weekly KNN ties the daily vote (-0.5 points, 95% -2.9 to +1.6) and the monthly is worse (-5.8, -8.9 to -3.4); always long beats the daily vote by 3.9 points. On the size of the move the weekly's error is 0.76 points smaller than the daily mean's and the monthly's 2.3 larger, but predicting a 0% move beats all three (1.7 points below the daily mean): the weekly is less wrong because it predicts smaller moves, not better ones.

**Let each asset's past accuracy pick its timescale** (Test 4, chosen each day from outcomes already known): relying 100% on the timescale with the best past record scored -0.5 points vs the daily vote (95% -2.5 to +1.1; +0.04% per trade), an accuracy-weighted mix -0.3 points. NVDA gained 5.2 points by using the weekly KNN, but JPY_USD (-4.2), BRK_B (-2.1), ETH (-1.9) and WTOIL (-1.2) lost about as much: the gaps between timescales are mostly noise. The weekly / monthly **P5-P95 bands** (now computed by `multiscale_knn.m`) are too narrow for stops: their 90% band held 85.0% / 78.2% of outcomes and scored 17% / 50% worse than a plain volatility band, so the mixture-of-experts range stays the stop source.

### "Make 2-, 3-, 4-, 5- and 6-day KNNs, scrap the monthly, and let them all agree or be combined" (tested and built 2026-10-06)

The **2- to 6-bar KNNs** ([`stride_knn.m`](matlab_engine/stride_knn.m)) match the shape of the last 14 closes taken every k-th bar and read what the 20 nearest past analogs (at least 21 bars apart) did over the next 21 daily bars. Walk-forward with the shipped function on every past day (causality checked: scrambling later prices changes nothing; Test 5 in [`PREREGISTRATION.md`](scripts/research/multiscale/PREREGISTRATION.md)):

| Question | Result |
|---|---|
| Each 2- to 6-bar KNN alone | ties the daily vote (-0.8 to +0.4 points) and is 3.5 to 4.7 points below always long; 90% bands hold 85-89.5% of outcomes |
| Majority of the seven (daily, weekly, 2- to 6-bar) | +1.8 points vs the daily vote (95% -0.6 to +3.8): not significant |
| All seven agree, vs the daily raw vote | **+4.75 points** (+1.4 to +8.1), but on those days always long was as accurate (-0.9, -3.4 to +1.7): on stocks the agreement days are almost all "up" days |
| **All seven agree, vs the app's active calls** (Test 7) | **+4.8 points** (+0.3 to +8.4), +0.80% net per trade (-0.5 to +2.2); better on SP500, GOLD, JPY_USD, NVDA, GOOGL, BRK_B; **worse on BTC (-8.0) and ETH (-4.4)**, whose shorts it removes, and WTOIL's accuracy (-11.2, though its net was higher); keeps 11-37% of the calls; on those days about as good as holding |
| The fan as the average of the KNNs (Test 6) | the averaged band of the six slower KNNs held **90.5%** of outcomes in its 90% band (50% band 53%), better calibrated than any single KNN and than a plain volatility band (87.8%), quantile loss 4% above that volatility band; the averaged mean was right 55.6% (daily mean 53.9%, always long 58.1%) |

What was built, as asked: the monthly KNN left the app; the fan's mean, median and P5-P95 are the bar-by-bar average of the seven KNNs' own lines (each analog only shapes its own KNN), so the take-profit (fan P95 / P5 since 2026-10-07) and stop-loss (fan P5 / P95) come from that average; and a LONG / SHORT from the daily vote becomes a trade only when all seven point the same way (otherwise the card abstains and says how many agreed). Both are switches on the Settings page. The forward ledger logs every KNN, the share pointing up and the averaged band, and scores that band live against the mixture-of-experts and daily-KNN bands.

### What would change this assessment

The forward ledger. Once a voice has 100 independent resolved windows its scorecard line reads either *beats chance* (the lower end of its AUC interval is above 0.5 on live rows) or *no evidence of skill*; only a voice that beats chance deserves a role beyond information. Until then every voice except the KNN call and the per-asset policy is information.
The live scoreboard (Performance tab) shows the same discipline: it gives **no verdict below 30 independent closed trades**, and on 2026-10-01 it said *Too early to judge* (4 closed real trades).

---

## 💼 Risk-managed portfolio (the Trade Brain)

Every test says nothing predicts 21-day direction better than holding. What *did* survive was a **risk rule**, and it is its own tab (`core/trade_brain.py`; `GET /api/portfolio/trade-brain`). It forecasts nothing, ignores the KNN / TimesFM / network, and never touches the trade journal.

**The rule.** Hold the hub's stocks, indices and crypto long-only. Weight each by 1 / its 63-day volatility. Scale the whole book toward a **10% annual volatility target**, never above 100% invested (the rest is cash). Rebalance weekly: decided at the close of the last trading day of the week, traded at the next close, earning from the one after.
**Defensive mode** (the default; one tick-box) adds a trend filter: an asset is held only while it is above its 200-day average *and* up over the last 12 months, otherwise its share sits in cash.
FX and continuous futures series (GOLD = GC=F, whose price ignores roll costs) are left out by default (**Include gold futures** switches gold on). Costs of 3-15 bps one way are charged; only closed bars are used; the weights use only data up to their own close (tested on truncated data).

**Using it weekly.** On the last trading day of the week, after the close, open the tab. The *REBALANCE* card shows the next rebalance date; the table shows each asset's current *Holding*, the *Target if rebalanced today* and the *Change*; the cash line is what the volatility budget and the trend filter leave uninvested. Move toward the targets at the next close.
Controls: capital, risk target (6-15% a year), *Defensive mode (trend filter)* and *Include gold futures*.
Snapshot on 2026-09-30 ($1,000; it will have moved), defensive mode: the holdings set at the 2026-09-25 close were S&P 500 37.9%, Berkshire 29.7%, Alphabet 12.0%, NVIDIA 11.0% (cash 9.5%); BTC and ETH sat out because they are below their trends, and Berkshire had just fallen out of its own, so the next rebalance would drop it (63% invested).
Standard mode on the same day held S&P 500 20.5%, Berkshire 16.1%, Alphabet 6.5%, BTC 6.0%, NVIDIA 6.0% and ETH 4.5%.

**Does the rule work? Survivor-free check**, 49 US industry portfolios, 1927-2026 (`scripts/research/trade_brain_method_check.py`; Sharpe ratios are excess of cash, idle cash earns the risk-free rate, 3 bps costs):

| Period | Defensive mode: Sharpe / CAGR / worst drawdown | Standard mode | Same industries, no risk control | Market buy & hold |
|---|---|---|---|---|
| 1927-1949 | 0.75 / 8.0% / -41.3% | 0.58 / 6.8% / -54.5% | 0.48 / 9.6% / -83.2% | 0.32 / 5.4% / -84.1% |
| 1950-1989 | 0.96 / 13.8% / -22.0% | 0.63 / 11.1% / -38.2% | 0.63 / 12.9% / -51.7% | 0.59 / 12.2% / -48.2% |
| 1990-2009 | 0.59 / 9.2% / -18.3% | 0.50 / 8.6% / -22.8% | 0.41 / 9.9% / -56.7% | 0.33 / 8.4% / -54.6% |
| 2010-2026 | 0.62 / 7.5% / -15.8% | 0.56 / 7.2% / -23.9% | 0.70 / 13.2% / -38.4% | **0.77** / **14.3%** / -34.2% |
| Whole history | **0.77** / 10.5% / -41.3% | 0.58 / 9.0% / -54.5% | 0.53 / 11.6% / -83.2% | 0.46 / 10.2% / -84.1% |

Worst episodes (return over the window, defensive / standard / market): 1929-32 **-23.4%** / -53.7% / -83.9%; 1973-74 -18.2% / -32.4% / -41.6%; 2000-02 **+4.6%** / +0.5% / -36.8%; 2008-09 **-13.3%** / -16.5% / -44.6%; Feb-Mar 2020 -12.3% / -23.6% / -33.8%; 2022 -10.4% / -11.1% / -24.9%.
**It is a risk product, not a return product.** Defensive mode had a better Sharpe ratio than the market in three of four eras and a worst drawdown half the market's, and over the whole 99 years it even matched the market's growth (10.5% against 10.2% a year, though the same industries with no risk control grew 11.6%). In the 2010-2026 bull market it lagged badly (7.5% against 14.3%, Sharpe 0.62 against 0.77). That is the price of the protection.
On the hub's own assets the backtest is flattered by hindsight (NVIDIA and bitcoin are here because they won), so judge it against *"same assets, no risk control"*, not against the market: since 2010 the standard mode returned 10.7% a year with a -21% worst drawdown and the defensive mode 9.6% with -20%, against 29.7% and -54% without the risk control.
**Performance since go-live, 2026-10-01, is a true forward test:** the weights use only past data, so they cannot be tuned afterwards.

*Correction (2026-10-01 evening).* The first version of this table annualised by 252 bars a year, although Ken French's data traded six days a week until 1953, and let idle cash earn nothing; that understated the market's CAGR by 0.4 points (9.8% instead of 10.2%) and the standard Trade Brain's by 0.9 (8.1% instead of 9.0%). The page and the numbers above are corrected; the conclusions are not changed.

---

## 🔒 Guard rails

* **Real trades only.** The journal and the performance pages contain only forward trades. There are no simulated or replayed trades anywhere (the old synthetic replay cards and their generator were deleted).
* **Closed bars only.** A bar dated today (UTC) or with under 35% of the recent median volume never feeds the KNN forecast, the pretrained network or the portfolio page; the fan is anchored at the last closed bar. (TimesFM, which is information only, also sees the latest price.)
* **Causal everything.** Features, regime labels and analogs are built only from bars up to their own date (checked numerically; the MATLAB engine's earlier leaks are fixed). MATLAB is the source of truth for the KNN and the regime rule; Python follows it and tests compare the two.
* **Live Scoreboard** (Performance tab, `GET /api/live-scoreboard`): closed real trades next to what the same markets did on their own (always long, a direction-blind caller with the same long/short mix, a coin flip), with a 95% interval on the number of *independent* trades, open exposure by correlated group and the forward-test status.
* **One bet, one position** (`core/risk_limits.py`) and **open risk counts** (`core/allocation.py`): the joint allocation deducts the stop-out risk, margin and correlation of positions that are already open.
* **Shorts are probe-sized** until proven (Settings: probe / off / normal).
* **Risk gates** are enforced at signal time: minimum risk:reward (1.2 by default), the stop must be hit before liquidation, levels must sit on the correct side of the entry.
* **TP/SL gauge** shows progress from entry toward the target (negative = moving toward the stop) and the result in R (multiples of the stop distance); floating P&L uses the same notional as realized P&L.
* **No secrets in git.** `config/app_settings.json` (API key, Discord webhooks, job state) is git-ignored; webhook URLs are never written to the MATLAB settings mirror.

---

## 🔧 Settings reference

**Settings & Alerts → Portfolio & Risk Configuration**

| Setting | Default | What it does |
|---|---|---|
| Base Trading Capital (USD) | 1,000 | Capital for Kelly sizing, the allocation widget and the portfolio page |
| Default Max Leverage | 3× | The leverage the cards are computed at (the card also shows a 2-7× table and the maximum safe leverage) |
| Max Account Risk per Trade (%) | 2.0 | A stop-out costs at most this share of capital (35% of it when the edge is unproven) |
| Max Open Trades per Correlated Group | 2 | Same-direction positions allowed inside one group; each asset also holds one open trade at a time |
| Short-Side Policy / Probe Size | probe / 50% | Probe-size, switch off or leave normal every short whose edge is unproven |
| Enable Daily Automated Execution / Time (UTC) | off / 18:00 | Runs Scenario 1 for all assets once a day and posts to Discord; use about 00:30 |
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
| **Closed trades** | Take-profit / stop-loss / 21-bar settlements from the monitor (green for a win, red for a loss) |

Each channel has a test button; **Save Discord Settings** applies it. A run you start by hand (the header's **Run All** button, or the Forecast tab's **Today's Prediction** button) posts too; merely opening an asset's cached forecast does not. The bot's name and avatar are editable.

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
automatically on localhost (`GET /api/auth/token`), and you can view or regenerate it in Settings. The server listens on `127.0.0.1` only.

| Area | Endpoint |
|---|---|
| **Prediction API v1** (any asset, any date, walk-forward safe) | `GET /api/v1/predict/{asset}` (`?date=YYYY-MM-DD`), `/latest`, `/hybrid` (KNN + TimesFM blend), `/range?start_date=&end_date=&step=&format=json\|csv`, `GET /api/v1/assets`, `/api/v1/schema`. For **today's** 21-bar prediction its `predicted_p5/p25/p75/p95_return` are the mixture-of-experts range (`range_source: "moe"`, the same as the fan and the card); past dates and other horizons keep the analogs' quartiles so the walk-forward promise holds (`range_source: "analogs"`) |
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
│   ├── future_forecast_knn.m       #   Closed-bar features, Spearman analog vote, 21-day fan
│   ├── multiscale_knn.m, multiscale_walkforward.m, trading_days_after.m   # Weekly KNN (Friday closes) and its walk-forward
│   ├── stride_knn.m, stride_knn_cache.m, stride_walkforward.m, load_daily_closes.m   # 2- to 6-bar KNNs and their walk-forward
│   ├── trade_signal.m              #   Card: gates, TP/SL, Kelly, funding, leverage table
│   ├── send_discord_signal.m       #   Chart PNG and embed text (Python is the only sender)
│   └── data/                       #   Price CSVs, signal / backtest / validation JSONs, PNGs; *.mat models (git-ignored)
├── core/                           # Python service layer
│   ├── pipeline.py                 #   Orchestrator: data → MATLAB → voices → gates → journal → Discord
│   ├── data_engine.py              #   Prices, staleness guard, live quotes   ·  scheduler.py: daily run + trade monitor
│   ├── journal.py, trade_costs.py, horizon.py, risk_limits.py, allocation.py    # Tracked trades (net of costs), 21-bar horizon, limits, joint sizing
│   ├── validation.py               #   Walk-forward accuracy, baselines, sizing inputs, edge status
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
├── web/                            # The web terminal: index.html, css/style.css, js/ (app, charts, drawings, modules/)
├── config/                         # assets.json (registry), app_settings.json (git-ignored), jobs_state.json
├── journal/                        # trade_journal.db (SQLite), forward_ledger.csv, text logs
├── data_cache/, backups/           # Cached price history; zip snapshots
├── scripts/research/               # The studies behind the evidence (see its README), incl. global_nn/ and the Trade Brain check
├── tests/                          # 200+ pytest tests
├── docs/openapi_description.md     # External prediction API guide
└── ASSET_OPTIMIZATION_PLAYBOOK.md  # Engineering log and evidence; its "Per-asset policy lab" block is auto-generated
```

---

## 🧰 Maintenance & troubleshooting

**Yearly: retrain the pretrained network** with fresh prices (a reading from a network trained over 400 days ago is flagged *stale: retrain* on the Forecast panel; about 25 minutes on a GPU):

```bash
python scripts/research/global_nn/build_universe.py --refresh
python scripts/research/global_nn/train_final.py
```

**Yearly: retrain the mixture-of-experts range** (a reading from models trained over 400 days ago is flagged *stale: retrain*; about 2 hours on a GPU, because it re-runs the whole out-of-sample chain; it rebuilds the dataset from the price files, refits every expert and the gate, rewrites `models/moe/` and the evidence in `matlab_engine/data/moe_report.json`):

```bash
python -m core.moe_train
```

**Tests** (200+; run them in a *copy* of the project, not the one you trade from: the app posts to Discord and reconciles the real journal, and `config/app_settings.json` holds live secrets):

```bash
python -m pytest --ignore=tests/test_scheduler.py --ignore=tests/test_matlab_pipeline.py
```

**Research scripts** live in [`scripts/research/`](scripts/research/README.md): one script per question asked of the data, each with its pass/fail rule and its result.

**Optional command line** (everything is also in the web app): `python run_hub.py --scenario 1 --asset ALL [--discord]`, `--scenario 2 --asset BTC`, `--port 8001`, `--no-browser`.

| Symptom | What to do |
|---|---|
| *Price data for X is not current* | The history is stale or gapped. Run again (it refreshes the data); if it persists, check the connection or the symbol. |
| A job sits at *Queued* / *waiting for the running MATLAB job* | Only one MATLAB job runs at a time. Wait, or **Cancel** the other one in the banner. |
| *MATLAB pipeline failed* / `matlab` not found | MATLAB R2025b must be installed and `matlab` on the PATH; the two toolboxes above are required. |
| The range card says *this run kept the KNN band* | The range file was missing, or described a different bar than MATLAB's features (a run straddling 00:00 UTC), or `moe_range_enabled` is false; the reason is printed on the card. Run Scenario 1 again. |
| The Forecast tab shows no range card | `models/moe/` is missing (see *Yearly: retrain the mixture-of-experts range*) or PyTorch is not installed; the first request of the day takes 10-20 s while the pooled analog library is rebuilt. The rest of the card is unaffected. |
| The Forecast tab shows no TimesFM / network line | PyTorch, the `timesfm` package, or `models/global_nn/` is missing, or TimesFM failed on that run. The KNN card is unaffected, except that assets whose policy requires TimesFM's agreement abstain (*TimesFM says n/a*). |
| Port 8000 is busy | Start with `python run_hub.py --port 8001`. |
| Scheduled run did not happen | The hub window was closed or the PC asleep; open it (it runs once straight away if the time has passed), or check **Daily Automated Execution** is ticked. |
| A card's date (*Made:* on the Market Matrix, *Prediction:* on the Forecast tab) is not today | That signal comes from an earlier run: the daily run has not happened since. Run Scenario 1 again. |

**Honest limits.** Nine assets and 25-65 independent trades per asset cannot prove a small edge; the survivors' history flatters any backtest on these assets; costs are modelled, not your broker's; the hub's journal is a record of its own cards, not of your account.
Nothing here is investment advice.
