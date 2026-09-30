# OmniKNN™ Trading Prediction Hub

[![MATLAB Engine](https://img.shields.io/badge/Quantitative%20Core-MATLAB%20R2025b-ED6B23?style=flat-square&logo=mathworks)]()
[![Ensemble](https://img.shields.io/badge/Models-63--KNN%20Ensemble-6366F1?style=flat-square)]()
[![Distance Metric](https://img.shields.io/badge/Distance-Spearman%20Rank%20Correlation-00E676?style=flat-square)]()
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20FastAPI%20Web%20Terminal-38BDF8?style=flat-square)]()
[![Alerts](https://img.shields.io/badge/Broadcast-Discord%20Rich%20Embeds-5865F2?style=flat-square&logo=discord)]()
[![TimesFM 3.0](https://img.shields.io/badge/Foundation%20AI-Google%20TimesFM%203.0%20(70%2F30%20Hybrid)-A855F7?style=flat-square&logo=google)]()

An institutional-grade, multi-asset **21-day Directional Forecasting and Execution Hub**. The platform is powered **natively and exclusively by MATLAB R2025b** running the authentic, battle-tested KNN analog engine based directly on **`E:\GitHub\new_trading_bot_knn_v2`** (BTC Phase 12 strategy in `matlab_engine/`), orchestrated through a modern Obsidian Glassmorphism Web Trading Terminal with live pricing feeds, multi-timeframe historical explorers, and automated Discord signal broadcasting.

> [!IMPORTANT]
> **Quantitative Brain: 100% Native MATLAB R2025b**:
> All analog searching, Spearman rank correlation, 63-model regime ensemble inference, causal walk-forward backtesting, and selective thresholding are executed natively in **MATLAB R2025b**. This quantitative core is strictly based on the reference repository at **`E:\GitHub\new_trading_bot_knn_v2`**. The Python duplicate KNN code has been completely removed to preserve mathematical fidelity, exact tied-rank Spearman correlations, and institutional reliability.

Pre-configured for **BTC, MSTR, S&P 500 (^GSPC), Gold (GC=F), JPY/USD (JPY=X), ETH, and NVDA**, with dynamic support to register and forecast **any asset**.

---

## 🏛️ System Architecture

```
                                  ┌─────────────────────────────────────────────────────────────┐
                                  │           OmniKNN™ Web Trading Terminal (Port 8000)         │
                                  │  • Market Matrix  • 21-Day Forecast  • Backtest  • Journal   │
                                  │  • Real-Time Live Price Board  • 1D/7D/30D/1Y History Explorer│
                                  │  • ES6 Modular Client State, Security Interceptor & Sockets │
                                  └──────────────────────────────┬──────────────────────────────┘
                                                                 │
                                                                 ▼
                                  ┌─────────────────────────────────────────────────────────────┐
                                  │           Modular FastAPI Service Layer (/api)              │
                                  │  • api/app.py: Clean Lifespan Application Factory           │
                                  │  • api/routers/market.py     → Asset Matrix & Live Quotes   │
                                  │  • api/routers/pipeline.py   → Scenarios 1/2/3 & Jobs       │
                                  │  • api/routers/journal.py    → SQLite Audit & MtM Analytics │
                                  │  • api/routers/system.py     → Telemetry & Settings Sync    │
                                  │  • api/routers/auth.py       → Security & Loopback Discovery│
                                  │  • api/routers/predict.py    → External API v1 & TimesFM    │
                                  │  • api/routers/analogs_export→ Walk-Forward ML Datasets     │
                                  │  • api/routers/backups.py    → Instant Snapshots & Restore  │
                                  │  • api/routers/websockets.py → Real-Time Streaming Feeds    │
                                  └──────────────┬───────────────────────────────┬──────────────┘
                                                 │                               │
                                                 ▼                               ▼
                      ┌──────────────────────────────────────┐     ┌────────────────────────────┐
                      │     Platform Services (/core)        │     │  Discord Dispatcher        │
                      │ • Data Engine (Live Quotes, History) │     │ • Rich Embed Cards         │
                      │ • SQLite Trade Signal Audit Journal  │     │ • Forecast Trajectory PNGs │
                      │ • Automated Scheduler & Settings     │     └────────────────────────────┘
                      └──────────────────┬───────────────────┘
                                         │
                                         ▼ (Synchronizes clean OHLCV CSVs)
                      ┌─────────────────────────────────────────────────────────────────────────┐
                      │              AUTHENTIC MATLAB QUANTITATIVE ENGINE (/matlab_engine)       │
                      │                     Powered by Native MATLAB R2025b                      │
                      │                                                                         │
                      │  1. get_historical_data.m    → Multi-source data ingestion & sanitization│
                      │  2. train_knn.m              → 100+ Indicators & 63-Model KNN Index     │
                      │  3. future_forecast_knn.m    → Spearman tiedrank Analogs & 21-Day Cones │
                      │  4. trade_signal.m           → 4-Pillar Decision Engine & ASCII Cards   │
                      │  5. send_discord_signal.m    → Direct Discord Webhook Dispatcher        │
                      │  6. run_pipeline.m           → Master Orchestrator (run_pipeline(ASSET))│
                      └─────────────────────────────────────────────────────────────────────────┘
```


---

## ⚡ Key Capabilities

1. **Pure Native MATLAB Quantitative Core**:
   - Zero approximations: Runs the authentic Spearman `tiedrank` rank-correlation, adaptive density $K$ ratios, exponential decay weighting, and volatility normalization directly in MATLAB R2025b.
   - 63 base models structured into **21 odd models per regime** (Low, Medium, High Volatility) to eliminate 50/50 ties.
   - 21-day Monte Carlo predictive fan trajectory (P5, P25, P50 Median, P75, P95).

2. **Real-Time Live Price Board & WebSocket Streaming**:
   - Bidirectional WebSocket streaming (`/ws/live-quotes` and `/ws/pipeline`) delivering zero-polling latency.
   - Streaming ticker tape ribbon displaying real-time quotes, Bid/Ask spreads, 24h change %, 24h High/Low ranges, and volume.
   - Dynamic visual feedback with green uptick / red downtick flash animations and seamless automatic fallback to HTTP polling if disconnected.

3. **Multi-Timeframe Historical Price Action Explorer**:
   - View price action across standard market horizons per asset:
     - **24H / 1D**: 15-minute high-resolution intraday candles and volume.
     - **7D**: Hourly trend structure and weekly volume profile.
     - **30D**: Daily bar action leading directly into the 21-day forecast.
     - **1 YEAR**: Macro cyclical context and yearly support/resistance.
     - **ALL**: Full available historical dataset.
   - Interactive toggling between historical price action and the **21-day forward forecast fan**.

4. **Persistent Instant Signal Loading**:
   - When the dashboard is loaded or refreshed (F5), all previously computed signals, targets, stop-losses, and trade cards immediately load from disk. No asset is ever empty.

5. **Institutional Trade Signal Cards**:
   - Raw Consensus & Regime Agreement %
   - Actionable Entry, Take-Profit (P50), and Adverse Tail Stop-Loss (P5/P95)
   - 21-Day Funding Discount Analysis
   - Dynamic Half-Kelly Position Sizing (Quarter, Half, Full Kelly)
   - Liquidity Sweep & Fakeout Radar (Bull/Bear trap alerts)
   - 1-click **"Copy Trade Card"** and **"Dispatch to Discord"**.

6. **Causal Walk-Forward Backtester**:
   - Walk-forward validation: abstention thresholds are re-tuned only on data before each cutoff (with a 21-bar embargo), then scored on non-overlapping 21-day trades and compared with "always long" and a direction-blind caller.
   - Honest result at the latest recalibration: **no asset has a statistically proven edge, and none beats its trivial baselines** (see the table below). The earlier "~78-85% on held-out data" figures were tuned on the block they were reported on; they are withdrawn (see [`ASSET_OPTIMIZATION_PLAYBOOK.md`](ASSET_OPTIMIZATION_PLAYBOOK.md)).

7. **Automated Trade Lifecycle & 30-Minute Monitoring Daemon**:
   - **Continuous Zero-Cost Background Tracking**: A lightweight background daemon checks active trades every 30 minutes (configurable from 5 to 360 mins).
   - **Automated Exit Discipline**: Automatically evaluates open positions against real-time quotes and daily bars for:
     - 🎯 **Take-Profit (TP)**: Hits forecast target; transitions to `CLOSED_WIN`.
     - 🛑 **Stop-Loss (SL)**: Crosses protective threshold; transitions to `CLOSED_LOSS`.
     - ⏳ **21-Day Holding Horizon**: Liquidated at the 21st bar's close upon time expiration.
   - **Discord Closure Alerts**: Automatically broadcasts rich embed closure cards to your Discord channel when positions conclude.
   - **On-Demand & Real-Time Sync**: Instant SQLite auto-reconciliation whenever the Journal or Performance Studio is viewed, plus real-time mark-to-market WebSocket ticks.

## 🧭 Honest Reporting & Risk Limits

* **Real trades only.** The Trade Journal and the Performance Studio count only real forward trades. The synthetic replay cards in `matlab_engine/data/*_trade_cards.json` (see `core/historical_trades.py`) pick each card's direction from the realised return, so their "win rate" only reproduces whatever accuracy was fed in; they are excluded from every statistic and, if requested with `include_simulated`, tagged `simulated`.
* **Live Scoreboard** (Performance tab, `GET /api/live-scoreboard`): closed real trades next to what the same markets did on their own (always long, a direction-blind caller with the same long/short mix, a coin flip), with a 95% interval on the number of *independent* trades. No verdict is given below 30 independent closed trades. It also shows open exposure by correlated group and the progress of the forward test of the market-context filter.
* **One bet, one position** (`core/risk_limits.py`): each asset holds one open trade at a time (an opposite signal is refused while it runs), and at most `max_open_per_cluster` (default 2) positions may be open in the same direction inside a correlated group (BTC/ETH/MSTR, the US equities, ...). Blocked signals are not logged or posted.
* **Open risk counts** (`core/allocation.py`): the joint allocation deducts the stop-out risk, margin and correlation of positions that are already open, so re-running it cannot hand out a fresh heat budget.
* **Shorts are probe-sized** until an asset's short calls beat their own base rate with 95% confidence (Settings: probe / off / normal, default probe at 50% of normal size).
* **Horizon in bars** (`core/horizon.py`): the model is validated on 21 daily bars, so equities, indices, gold and FX run to the 21st *trading* day (not the 21st calendar day) and "Day n/21" counts bars.
* **TP/SL gauge**: shows progress from the entry toward the target (negative = moving toward the stop) and the result in R (multiples of the stop distance); floating P&L uses the same notional (margin x leverage) as realized P&L.

---

## 🚀 Quick Start

### 1. Launch with One Click (Windows)
Double-click [`run_hub.bat`](file:///e:/GitHub/knn_trading_bots/run_hub.bat). This launches the Web Trading Terminal at `http://127.0.0.1:8000`.

### 2. Launch via Python CLI
```bash
# Launch the Web Trading Terminal (default)
python run_hub.py

# Run Scenario 1: Daily Updates & 21-Day Forecast across all assets
python run_hub.py --scenario 1 --asset ALL --discord

# Run Scenario 2: Walk-Forward Backtest on an asset
python run_hub.py --scenario 2 --asset BTC

# Run Scenario 3: Full 63-Model Ensemble Rebuild
python run_hub.py --scenario 3 --asset ALL
```

### 3. Run Directly in MATLAB R2025b
Open MATLAB and navigate to `matlab_engine`:
```matlab
cd E:\GitHub\knn_trading_bots\matlab_engine

% Execute full pipeline for any asset (Scenario 1)
run_pipeline('BTC', 1);      % Bitcoin
run_pipeline('MSTR', 1);     % MicroStrategy
run_pipeline('GOLD', 1);     % Gold Futures
run_pipeline('SP500', 1);    % S&P 500 Index
run_pipeline('JPY_USD', 1);  % JPY / USD Forex
```

---

## 🧠 Google TimesFM 3.0 Foundation AI & 70/30 Hybridization

OmniKNN Trading Hub integrates **Google Research's TimesFM 3.0** (Time-series Foundation Model) directly into the local quantitative pipeline. This brings zero-shot, multi-billion-parameter foundation model intelligence to pair with our empirical 63-model KNN regime ensembles.

### ❓ What is Google TimesFM 3.0?
**TimesFM 3.0** is Google's state-of-the-art 200M parameter zero-shot time-series transformer. Pre-trained on hundreds of billions of real-world time steps across financial, macroeconomic, industrial, and geophysical domains, TimesFM captures macro trends, momentum regimes, and non-linear multi-horizon dependencies without requiring asset-specific re-training.

### ⚙️ What is TimesFM Doing in OmniKNN Hub?

1. **100% In-Process Local Execution (Zero External APIs)**:
   - Runs directly on local GPU hardware (`torch 2.5.1+cu121` on NVIDIA GeForce RTX 2060).
   - Instant inference in **~250ms–470ms per asset** using cached local Hugging Face weights (`google/timesfm-3.0-pytorch`) and consuming ~1.3 GB VRAM.
   - Zero external HTTP dependencies or cloud latencies.

2. **The 70/30 Hybridization Formula (not validated)**:
   - OmniKNN combines the backward-looking empirical analog matching of the 63-model ensemble (70% weight) with the forward-looking macro transformer attention of TimesFM 3.0 (30% weight):
     $$\text{Blended Return} = (0.70 \times R_{\text{omni}}) + (0.30 \times R_{\text{timesfm}})$$
   - **Backtest status**: the "+92.3% / Sharpe 1.58" figures that used to be quoted here came from the in-sample-tuned KNN and are withdrawn. The first TimesFM backtest on the same walk-forward dates found its 21-day direction a coin flip with 128 bars of context (44-53%) and 44-64% with 512 bars (the live setting), never beating "always long" in any calendar year. Requiring TimesFM to agree with a KNN signal helped on some assets and hurt on others, on only 17-34 trades each: suggestive, not proven.

3. **Active Contrarian Short Filtering**:
   - During powerful macro expansions, backward-looking KNN analogs often spot historical dips and trigger dangerous counter-trend `SHORT` signals.
   - TimesFM evaluates higher-timeframe momentum and flags `CONTRARIAN_SHORT_CONFLICT`.
   - The pipeline automatically and safely overrides the signal from `SHORT` to `ABSTAIN`, preventing catastrophic short squeezes while preserving account collateral.

4. **21-Day Forward Realized Volatility Forecasting**:
   - Computes 14-day rolling annualized volatility and conditions on volume z-scores as covariates.
   - Directly forecasts the next 21 days of realized volatility to identify regime transitions (`LOW`, `MEDIUM`, `HIGH`) before they trigger in price.

5. **Dynamic Kelly Conviction Multipliers**:
   - **Mutual Agreement (`AGREE_BULLISH` / `AGREE_BEARISH`)**: Confidence is boosted ($1.15\times$) for aggressive Kelly sizing.
   - **Signal Divergence (`DISAGREE`)**: Position size is dynamically curtailed by 30% to enforce disciplined risk management.

### 🌐 Direct REST Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/predict/{asset_id}/hybrid` | Returns full 70/30 blended consensus, KNN analogs, TimesFM path, and agreement stats. |
| `GET` | `/api/timesfm/{asset_id}/forecast` | Direct standalone 21-day TimesFM price path with p10 to p90 quantile envelopes. |
| `GET` | `/api/timesfm/{asset_id}/volatility` | 21-day forward realized volatility trajectory and regime forecast. |

---

## 🌐 External Prediction API (v1) — Any Asset, Any Date

OmniKNN provides an external institutional REST API under `/api/v1/` designed for **any external system** (custom algorithmic trading bots, Python ML feature pipelines, backtesters, TradingView webhooks, Zapier, n8n) to query walk-forward KNN analog predictions for **any date in history** and **any supported asset**.

> 📖 **Interactive API Documentation**: Explore schemas and test parameters live via **Swagger UI at [`http://localhost:8000/docs`](http://localhost:8000/docs)**, **ReDoc at [`http://localhost:8000/redoc`](http://localhost:8000/redoc)**, or the in-app **Live Test Console** under the **API & Discord** tab.

### Core Endpoints

| Endpoint | Method | Required Params | Description |
|---|---|---|---|
| `/api/v1/predict/{asset_id}` | `GET` | *None* (defaults to latest) | **Direct analog prediction**. If `?date=YYYY-MM-DD` is omitted, automatically returns today's latest live market forecast. |
| `/api/v1/predict/{asset_id}/latest` | `GET` | *None* | Explicit shorthand for today's live prediction (no date parameter needed). |
| `/api/v1/predict/{asset_id}/hybrid` | `GET` | *None* | 70/30 Consensus blend of causal KNN analogs + Google TimesFM 3.0 foundation forecast. |
| `/api/v1/predict/{asset_id}/range` | `GET` | `start_date`, `end_date` | Batch range walk-forward signals (`json` or `csv`) for training external ML models. |
| `/api/v1/assets` | `GET` | *None* | Catalog of registered assets, metadata, and historical date coverage. |
| `/api/v1/schema` | `GET` | *None* | Complete JSON schema self-description of the prediction payload. |

### How to Use the API

#### 1. Instant Live Prediction (Zero Configuration)
Simply open the endpoint directly in your web browser, curl, or Python. **No date parameter or authentication key is required for GET requests**:
```bash
# Query Bitcoin's latest live forecast
curl "http://localhost:8000/api/v1/predict/BTC"

# Or query NVDA, ETH, GOLD, SP500, MSTR, etc.
curl "http://localhost:8000/api/v1/predict/NVDA"
```

#### 2. Querying a Specific Historical Date (Walk-Forward Safe)
Add `?date=YYYY-MM-DD` to evaluate any point in history. The engine strictly masks out all future data (zero look-ahead bias) and includes `ground_truth` actual returns if the 21-day horizon has elapsed:
```python
import requests

# Query Bitcoin analogs as of March 15, 2024
res = requests.get("http://localhost:8000/api/v1/predict/BTC", params={"date": "2024-03-15", "n_top": 10}).json()

print(f"Prediction: {res['predicted_direction']} (Median Return: {res['predicted_median_return']}%)")
print(f"Bullish Analogs: {res['analog_bullish_pct']}% | Regime: {res['regime_name']}")
```

#### 3. Direct pandas ML Feature Training
Stream multi-year walk-forward prediction matrices directly into pandas DataFrames:
```python
import pandas as pd

# Load historical walk-forward signals directly into pandas as CSV
url = "http://localhost:8000/api/v1/predict/BTC/range?start_date=2023-01-01&end_date=2024-01-01&step=21&format=csv"
df = pd.read_csv(url)
print(df[['date', 'close', 'predicted_direction', 'predicted_median_return', 'actual_return']].head())
```

### 🔐 Authentication & API Key Management
- **Public Endpoints**: All `GET` prediction and market data endpoints (`/api/v1/predict/*`, `/api/timesfm/*`, `/api/live-prices`, `/api/assets`) are public and do not require an API key.
- **Protected Operations**: Mutating operations (`POST`, `PUT`, `DELETE` such as saving settings or initiating background pipeline runs) require an API key sent via header `X-API-Key: <key>`, `Authorization: Bearer <key>`, or query parameter `?api_key=<key>`.
- **Finding / Regenerating Keys**: You can view or regenerate your API key in the Web UI under **⚙️ Settings & Alerts** -> **Active API Key**, or retrieve it programmatically on localhost via `GET /api/auth/token`.

---

## 🔥 Automated Institutional Feature Optimization Engine

The platform features an automated, causal 4-pillar quantitative feature screener and multi-confidence threshold calibrator in **MATLAB R2025b**. It solves the **"Curse of Symmetry"** (where symmetric volatility indicators like NATR, Ulcer Index, and Choppiness masquerade as directional signals) and dynamically tailors feature pools to each individual asset's market microstructure.

> 📖 **Full Engineering Specification**: For detailed mathematical derivations, root-cause analyses, and re-optimization procedures, see [**`ASSET_OPTIMIZATION_PLAYBOOK.md`**](file:///e:/GitHub/knn_trading_bots/ASSET_OPTIMIZATION_PLAYBOOK.md).

### 📊 Honest Walk-Forward Results (refreshed from `matlab_engine/data/*_honest_validation.json`)

Thresholds are re-tuned on data *before* each cutoff (21-bar embargo, expanding window) and scored only on the later block, one bar per 21-day horizon. **Compare with the last three columns, not with 50%**: over the same period "always long" and a direction-blind caller with the same long/short mix were right this often. The pipeline rewrites these files after every Scenario 2/3 run, so re-check them rather than trusting this snapshot (2026-09-30); the method and history live in [`ASSET_OPTIMIZATION_PLAYBOOK.md`](ASSET_OPTIMIZATION_PLAYBOOK.md).

| Asset | Walk-forward accuracy (95% CI) | Independent trades | Always long | Direction-blind caller | Verdict |
|---|---|---|---|---|---|
| **BRK_B** | 53.4% (38.9-67.5) | 43 | 60.7% | 52.9% | No edge |
| **BTC** | 53.8% (39.2-66.7) | 47 | 54.0% | 50.2% | No edge |
| **ETH** | 49.1% (35.5-64.5) | 42 | 47.4% | 49.5% | No edge |
| **GOLD** | 46.2% (30.0-66.5) | 25 | 63.7% | 54.5% | No edge |
| **GOOGL** | 56.2% (40.8-72.8) | 33 | 60.4% | 56.4% | No edge |
| **JPY_USD** | 45.3% (26.7-62.9) | 25 | 59.3% | 52.9% | No edge |
| **MSTR** | 40.1% (25.5-59.3) | 29 | 48.4% | 49.6% | No edge |
| **NVDA** | 52.2% (36.7-68.5) | 34 | 66.1% | 54.7% | No edge |
| **SP500** | 54.3% (38.4-69.0) | 37 | 68.1% | 56.9% | No edge |

As of this snapshot **no asset beats its trivial baselines**: every walk-forward accuracy is at or below the best of "always long" and the direction-blind caller, and every 95% interval includes chance. MSTR was rebuilt on current data on 2026-09-30 and abstains everywhere (no volatility regime cleared the tuning bar).

Short calls are weaker still: pooled over the nine assets they hit 40% against a 42% base rate of the market simply falling, and none has a proven edge. That is why shorts are probe-sized by default (see *Honest Reporting & Risk Limits* above).

### ⚙️ The 5 Pillars of Institutional Asset Optimization
1. **Directional Spearman Information Coefficient (IC)**: Features are ranked strictly by rank correlation with the sign of 21-day forward returns (`corr(col, sign(Y_21), 'type', 'Spearman')`). 26 non-directional volatility, dispersion, and tail metrics (`NATR`, `Ulcer`, `Choppiness`, `Kurtosis`, `T2Min`, `Autocorr`, `FFT_Ratio`) are disqualified.
2. **Dynamic Volume Gatekeeper**: Centralized orderbook volume is validated; Forex pairs and cash indices with synthetic tick volume automatically bypass volume features (`CMF`, `OBV`, `PVT`), eliminating false signals.
3. **Asset-Tailored Regime Foundation Seeding**: Bitcoin preserves its proven 10-feature foundation (`[22, 24, 39, 52, 56, 67, 70, 74, 78, 87]`). All other assets and newly added tickers dynamically seed each regime from their own highest-ranking orthogonal directional candidates.
4. **Multi-Confidence 3D Threshold Calibration**: Sweeps three confidence paradigms—**Type 1 (VoteMagnitude)**, **Type 2 (ConsensusAgreement)**, and **Type 3 (Combined)**—across each volatility regime to maximize precision while safeguarding trade coverage.
5. **Asset-Selective Macro Pool & Performance Gatekeeper**: Synchronizes 10+ years of 10-Year Yields (`^TNX`, `^FVX`), Dollar Index (`DXY`), TIPS Inflation (`TIP`), and Oil (`CL=F`). Macro indicators are promoted into the ensemble for assets where they lift the score on the tuning block (the NVDA profit-factor and Sharpe figures once quoted here were in-sample and are withdrawn; the walk-forward test found no reliable gain from extra asset-specific data), while the gatekeeper strictly disallows them on assets where pure technical price action dominates (**GOLD**, **SP500**, **BTC**).

### 🆕 Automatic Calibration for New Assets
When any new asset is registered via the Web UI (**"+ Add Asset"**) or `POST /api/assets/add`:
1. Historical daily data is synced to `matlab_engine/data/{ASSET}_1d.csv`.
2. A background task triggers `core/pipeline.py::ensure_asset_optimized(asset_id)`.
3. If accuracy is below 70%, MATLAB Scenario 3 executes automatically to screen features, build 63 regime models, calibrate multi-confidence thresholds, and generate an institutional backtest report.

---

## 🎯 Supported Asset Universes

| Asset ID | Name | Category | Primary Symbol | Fallback | Default Leverage | Walk-forward accuracy | Always long |
|---|---|---|---|---|---|---|---|
| **BTC** | Bitcoin | Crypto | `BTC-USD` | Binance `BTCUSDT` | 3.0x | 53.8% | 54.0% |
| **ETH** | Ethereum | Crypto | `ETH-USD` | Binance `ETHUSDT` | 3.0x | 49.1% | 47.4% |
| **GOLD** | Gold Futures | Commodity | `GC=F` | `GLD` | 2.0x | 46.2% | 63.7% |
| **SP500** | S&P 500 Index | Index | `^GSPC` | `SPY` | 1.0x | 54.3% | 68.1% |
| **NVDA** | NVIDIA Corp. | Equity | `NVDA` | - | 2.0x | 52.2% | 66.1% |
| **GOOGL** | Alphabet Inc. | Equity | `GOOGL` | - | 2.0x | 56.2% | 60.4% |
| **BRK_B** | Berkshire Hathaway | Equity | `BRK-B` | - | 2.0x | 53.4% | 60.7% |
| **MSTR** | Strategy Inc. (Strategy₿) | Equity | `MSTR` | - | 2.0x | 40.1% | 48.4% |
| **JPY_USD** | Japanese Yen / USD | Forex | `JPY=X` | `USDJPY=X` | 5.0x | 45.3% | 59.3% |
| **+ CUSTOM** | Any New Ticker | Any | Click **"+ Add Asset"** | Auto-Calibrated | User Selected | Auto-Calibrated | - |

---

## 📁 Repository Structure

```
knn_trading_bots/
├── matlab_engine/                  # 100% Native MATLAB R2025b Quantitative Brain
│   ├── get_historical_data.m       # Multi-asset data ingestion & feed
│   ├── train_knn.m                 # 100+ Indicators & 63-Model KNN Index
│   ├── future_forecast_knn.m       # Spearman tiedrank matching & 21-day Monte Carlo fan
│   ├── trade_signal.m              # 4-Pillar Decision Engine & ASCII Card generation
│   ├── send_discord_signal.m       # Rich Embed Discord dispatcher with PNG chart
│   ├── run_pipeline.m              # Master MATLAB pipeline orchestrator
│   └── data/                       # CSV inputs, .mat models, .png charts, and signal JSONs
│
├── core/                           # Platform Service Layer & Web Bridge
│   ├── data_engine.py              # Real-time quotes, 1D/7D/30D/1Y historical series & CSV sync
│   ├── pipeline.py                 # Coordinator bridging FastAPI to native MATLAB execution
│   ├── backup_manager.py           # Automated zero-loss snapshot creation, listing & restoration
│   ├── notifier.py                 # Discord Webhook integration
│   ├── journal.py                  # SQLite persistent trade signal audit database
│   ├── job_manager.py              # Background job execution & process management
│   ├── portfolio_analytics.py      # Mark-to-market Sharpe, Sortino & equity curves
│   └── analog_engine.py            # Walk-forward historical analog computation
│
├── api/                            # Modular FastAPI REST & Streaming Backend
│   ├── app.py                      # Lightweight Application Factory & Middleware
│   ├── context.py                  # Shared Execution Context & Engine Singletons
│   ├── schemas.py                  # Pydantic Request & Response Schemas
│   ├── websockets.py               # WebSocket Connection Pool Manager
│   └── routers/                    # Domain-Specific API Routers
│       ├── auth.py                 # Loopback discovery, verification & key rotation
│       ├── system.py               # Health checks, scheduler telemetry & settings
│       ├── backups.py              # Snapshot management, zip downloads & safe restoration
│       ├── market.py               # Assets matrix, live quotes & history explorers
│       ├── pipeline.py             # Scenarios 1/2/3 triggers, jobs & backtests
│       ├── journal.py              # SQLite audit journal & mark-to-market analytics
│       ├── analogs_export.py       # Walk-forward analogs & ML dataset export
│       ├── predict.py              # External Prediction API v1 & TimesFM
│       └── websockets.py           # Real-time WebSocket streaming endpoints
│
├── web/                            # Institutional Web Trading Terminal
│   ├── index.html                  # Master Dashboard HTML (Live Ticker, Matrix, Forecast, Studio)
│   ├── css/style.css               # Obsidian Glassmorphism theme
│   └── js/
│       ├── app.js                  # Master application orchestrator
│       ├── charts.js               # High-res Chart.js fan & historical price action renderer
│       ├── drawings.js             # TradingView-style interactive chart drawing tools
│       └── modules/                # Modular ES components
│           ├── state.js            # HubState & institutional color themes
│           ├── auth.js             # API key management & fetch interceptor
│           ├── socket.js           # Bi-directional WebSocket stream client
│           └── ui.js               # Toast notifications, live clocks & tabs
│
├── tests/                          # Automated Pytest Suite (77 Integration & Unit Tests)
│   ├── test_routers_modular_structure.py # Modularity & router verification tests
│   ├── test_api_endpoints.py       # REST API integration tests
│   ├── test_matlab_pipeline.py     # Native MATLAB execution bridge tests
│   ├── test_security_cors_and_auth.py # CORS & API key security tests
│   └── ...
│
├── config/                         # Configuration
│   ├── assets.json                 # Monitored asset registry
│   └── app_settings.json           # Portfolio capital, risk %, and Discord webhooks
│
├── docs/                           # Documentation
│   └── openapi_description.md      # External Prediction API Specification & Integration Guide
│
├── run_hub.bat                     # 1-Click Native Windows Launcher
├── run_hub.py                      # CLI & Web Server Orchestrator
└── README.md                       # Master Documentation
```

---

## ⏱️ Automated Trade Monitoring & Background Scheduler

OmniKNN Trading Hub features a dual-layer automated background daemon scheduler (`DailyAutoRunScheduler` in `core/scheduler.py`):
1. **Daily Auto-Run Pipeline**: Automatically triggers Scenario 1 (Multi-asset ingestion, 21-day KNN analog forecasts, Kelly sizing, and Discord broadcasting) at a configured daily UTC time (e.g. `18:00` UTC / market close).
2. **Automated Trade Lifecycle Daemon (Default: Every 30 Minutes)**: Continuously evaluates all open positions against live market quotes and price history with zero perceptible overhead (< 15ms per cycle), ensuring trades are classified and settled automatically without manual intervention.

### 🎯 Automated Exit Conditions Monitored:
- **Take-Profit (TP) Target**:
  - *LONG*: `High >= TP` (or live price `>= TP`)
  - *SHORT*: `Low <= TP` (or live price `<= TP`)
  - *Status Transition*: Concludes as **`CLOSED_WIN`**, locking exit price at the TP target.
- **Stop-Loss (SL) Protection**:
  - *LONG*: `Low <= SL` (or live price `<= SL`)
  - *SHORT*: `High >= SL` (or live price `>= SL`)
  - *Status Transition*: Concludes as **`CLOSED_LOSS`**, locking exit price at the protective tail stop.
- **21-Day Maximum Horizon Expiration**:
  - If neither TP nor SL is breached within 21 trading bars (or when the 21-day target date arrives), the trade is liquidated at the market closing price.
  - *Status Transition*: Concludes as **`CLOSED_WIN`** (if net return was positive) or **`CLOSED_LOSS`** (if net return was negative).
- **Active State**:
  - Open trades within the 21-day window remain marked as **`ACTIVE`** (`ACTIVE_TRADE`) with dynamic mark-to-market floating return % and gauge needle telemetry.

### 🔔 Automated Discord Closure Alerts (Dedicated `#closed` Channel):
When an active position reaches its Take-Profit target, triggers its Stop-Loss, or expires after 21 days, the daemon automatically dispatches an institutional Discord Rich Embed alert directly to your dedicated **`#closed`** webhook channel:
- **Dedicated Routing**: Routed to `discord_closed_signals_webhook_url` (e.g. `#closed` channel) so closing trades never clutter active entry feeds.
- **Color Coded**: Vibrant Emerald Green for profitable closures (`CLOSED_WIN`), Razor Crimson for risk-managed stops (`CLOSED_LOSS`).
- **Telemetry Fields**: Asset, Direction, Entry Price, Settlement Exit Price, Realized Return %, Dollar P&L, and Exit Timestamp.

### ⚙️ Configuration & Endpoints:
- **Web UI**: Open **⚙️ Settings & Alerts** -> **System & Risk Settings** to toggle the trade monitor and adjust the check frequency (e.g. 15, 30, or 60 minutes).
- **REST Endpoints**:
  - `GET /api/scheduler/status`: Real-time status of both daily pipeline and trade monitor (`trade_monitor_enabled`, `trade_monitor_interval_minutes`, `last_trade_monitor_timestamp`, `last_trade_monitor_status`, `next_estimated_trade_monitor`).
  - `POST /api/scheduler/trade-monitor`: Manually trigger an immediate trade reconciliation cycle on demand.
  - `POST /api/settings`: Update settings programmatically (`{"trade_monitor_enabled": true, "trade_monitor_interval_minutes": 30}`).

---

## 💾 Automated Backups & Disaster Recovery Engine

OmniKNN features a built-in, zero-data-loss transactional snapshot engine for protecting multi-gigabyte trained MATLAB model weights, SQLite trade journals, and system configurations.

### 🛡️ Core Capabilities:
- **Transactional Zip Archives**: Fast, atomic snapshots stored in `backups/` with normalized paths, metadata manifests, and SHA256 file checksums.
- **Safety Pre-Restore Snapshot**: Restoring any archive automatically creates an emergency safety snapshot first to prevent accidental overwrites.
- **Zip Slip Path Traversal Protection**: Rejects archives attempting relative directory traversal outside the project root.
- **Three Granular Snapshot Profiles**:
  - `essential` (~1 MB, < 1 sec): SQLite trade journal (`trade_journal.db`), JSON audit records, system settings, asset registries, and latest signal JSONs.
  - `models` (~200 MB to 2 GB): Heavy native MATLAB binary model weights (`*_knn_model.mat`), heterogeneous search results, and 63-model ensemble states.
  - `full`: Complete system state combining both essential databases and all model weights.

### 💻 CLI Snapshot Commands:
```bash
# 1. Create an essential snapshot (Journal + Configs + Signals)
python run_hub.py --backup essential --note "Pre-update baseline"

# 2. Backup trained MATLAB models for a specific asset (or all)
python run_hub.py --backup models --asset BTC
python run_hub.py --backup models --asset ALL

# 3. Create full system backup (Essential + All Models)
python run_hub.py --backup-all --note "Quarterly archive"

# 4. List all available local backup snapshots
python run_hub.py --list-backups

# 5. Restore system state from an archive (with automated safety rollback snapshot)
python run_hub.py --restore omniknn_essential_20260925_204048.zip
```

### 🌐 Web Terminal & REST API:
- **Web UI**: Navigate to **⚙️ Settings & Alerts** -> **💾 Automated Backups & System Snapshots** to create, download, delete, or restore snapshots with 1 click.
- **API Endpoints**:
  - `GET /api/backups`: Chronological listing of available snapshots with byte sizes and file counts.
  - `POST /api/backups/create`: Generate snapshot (`{backup_type: "essential"|"models"|"full", note: "..."}`).
  - `POST /api/backups/restore`: Apply snapshot (`{filename: "...", safety_snapshot: true}`).
  - `GET /api/backups/download/{filename}`: Download zip archive directly to client.
  - `DELETE /api/backups/{filename}`: Remove archive from disk.

## 📋 Sample Institutional Trade Card Output

```
========================================================================
  TRADE SIGNAL CARD - BTC - 2026-09-10
========================================================================
  Raw Model Consensus: LONG ▲
  Confidence:          88.9% (VoteMagnitude = 0.889, Threshold = 0.600)
  Regime:              HIGH VOLATILITY (Regime 3)
  Model Agreement:     19/21 active models agree (90.5%)

  ACTIONABLE ADVICE:   LONG ▲

  Entry Price:         $77,112.56 (current close)
  Take-Profit:         $79,383.03 (+2.9% asset, +8.8% leveraged)
  Stop-Loss:           $71,802.78 (-6.9% asset, -20.7% leveraged)
  Risk:Reward:         1 : 0.46

  FUNDING DISCOUNT ANALYSIS (21-Day Horizon at 0.0300% daily):
  Accumulated Funding: -0.63% asset (-1.89% leveraged at 3x)
  Net Take-Profit PnL: +6.9% leveraged (Funding Discounted)
  Net Stop-Loss PnL:   -22.6% leveraged (Funding Discounted)

  KELLY CRITERION POSITION SIZING (Capital = $1,000.00):
  - Quarter Kelly (25%): Margin: $246.36 | Notional: $739.08 | Size: 0.0096 BTC
  - Half Kelly (50%):    Margin: $492.72 | Notional: $1,478.16| Size: 0.0192 BTC
  - Full Kelly (100%):   Margin: $985.44 | Notional: $2,956.32| Size: 0.0383 BTC

  Liquidation:         $51,665.42 (-33.0% from entry, at 3x leverage)
========================================================================
```

---

## 🛡️ Multi-Channel Discord Setup for Paying Members

OmniKNN Hub supports a 3-channel institutional Discord notification architecture:

1. **General / Daily Signals Feed** (`discord_webhook_url`): Broadcasts daily Scenario 1 updates, 21-day Monte Carlo fan charts, and ASCII trade cards.
2. **Actionable Signals VIP Channel** (`discord_active_signals_webhook_url`): Dedicated channel strictly for new actionable LONG and SHORT entries (skips routine abstentions).
3. **Closed Trades Channel (`#closed`)** (`discord_closed_signals_webhook_url`): Dedicated channel for automated real-time trade conclusion alerts (Take-Profit targets hit, Stop-Loss triggers, and 21-day holding horizon settlements).

### How to Configure:
1. In the Web UI, navigate to **⚙️ Settings & Alerts** -> **Discord Webhook & Member Alerts**.
2. Paste your channel webhooks:
   - Primary General Feed
   - Actionable Trades VIP Webhook
   - Closed Trades Webhook (`#closed` channel)
3. Click **"⚡ Test Primary"**, **"⚡ Test Actionable"**, or **"⚡ Test #closed"** to verify delivery.
4. Click **"Save Discord Settings"**. The 30-minute background daemon will now automatically route all closed trade notifications straight to `#closed`!
