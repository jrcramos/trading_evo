# OmniKNN External Prediction API — v1

> **Base URL**: `http://localhost:8000`  
> **Interactive Docs**: `http://localhost:8000/docs` (Swagger UI)  
> **OpenAPI Spec**: `http://localhost:8000/openapi.json`

## Overview

The External Prediction API exposes OmniKNN's walk-forward KNN analog engine
as a service that **any external tool** can call to get historical pattern-match
predictions for any registered asset on any date.

All predictions are **walk-forward safe** — only data available up to the query
date is used, exactly as if the model had been run live on that date.

---

## Quick Start

### Python

```python
import requests

# Single-date prediction
r = requests.get("http://localhost:8000/api/v1/predict/BTC", params={"date": "2024-03-15"})
pred = r.json()

print(pred["predicted_direction"])      # "UP" or "DOWN"
print(pred["predicted_median_return"])  # e.g. 4.23 (%)
print(pred["analog_bullish_pct"])       # e.g. 70.0 (%)
print(pred["ground_truth"])             # actual outcome (or null if too recent)

# Use as features in your own model
features = {
    "knn_direction": 1 if pred["predicted_direction"] == "UP" else -1,
    "knn_median_return": pred["predicted_median_return"],
    "knn_bullish_pct": pred["analog_bullish_pct"],
    "knn_regime": pred["regime"],
    "knn_top_similarity": pred["analogs"][0]["similarity"],
}
```

### Batch ML Training Data (pandas)

```python
import pandas as pd

# Download CSV directly into a DataFrame
url = "http://localhost:8000/api/v1/predict/BTC/range"
params = {
    "start_date": "2020-01-01",
    "end_date": "2024-12-31",
    "step": 21,       # non-overlapping 21-day cycles
    "format": "csv",
}
df = pd.read_csv(url, params=params)

# Now you have columns like:
# date, close, regime, predicted_direction, predicted_median_return,
# analog_1_similarity, analog_1_return, ..., actual_return_21d, prediction_correct
```

### curl

```bash
# Single prediction
curl "http://localhost:8000/api/v1/predict/BTC?date=2024-03-15"

# Batch predictions as CSV
curl "http://localhost:8000/api/v1/predict/BTC/range?start_date=2023-01-01&end_date=2024-01-01&step=21&format=csv" \
  -o btc_predictions.csv

# Today's live prediction
curl "http://localhost:8000/api/v1/predict/BTC/latest"

# List available assets
curl "http://localhost:8000/api/v1/assets"

# API schema
curl "http://localhost:8000/api/v1/schema"
```

---

## Endpoints

### `GET /api/v1/predict/{asset_id}`

**Single-date prediction.** The core endpoint.

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `asset_id` | path | ✅ | — | Asset ticker (BTC, ETH, GOLD, SP500, etc.) |
| `date` | query | — | Latest Day | Target date (YYYY-MM-DD). If omitted, automatically defaults to the latest available trading day. |
| `lookback` | query | — | 28 | Query window length (7–120 bars) |
| `forecast_len` | query | — | 21 | Forecast horizon (5–60 days) |
| `n_top` | query | — | 10 | Number of top analogs (3–50) |
| `include_trajectories` | query | — | true | Include day-by-day trajectory arrays |

**Response** (abbreviated):
```json
{
  "success": true,
  "asset_id": "BTC",
  "query_date": "2024-03-15",
  "resolved_date": "2024-03-15",
  "close": 68245.12,
  "regime": 2,
  "regime_name": "MEDIUM VOLATILITY",
  "predicted_direction": "UP",
  "predicted_median_return": 4.23,
  "predicted_mean_return": 4.15,
  "predicted_p5_return": -3.80,
  "predicted_p25_return": 1.20,
  "predicted_p75_return": 7.45,
  "predicted_p95_return": 12.10,
  "analog_bullish_pct": 70.0,
  "conformal_nonconformity": 0.62,
  "conformal_in_distribution": true,
  "conformal_regime": "in_distribution",
  "hybrid_mode": "smap_contractive",
  "spectral_radius": 0.824,
  "bracket_80_lower": -3.80,
  "bracket_80_upper": 12.10,
  "analogs": [
    {
      "rank": 1,
      "date": "2021-10-08",
      "similarity": 0.9412,
      "terminal_return_pct": 12.34,
      "direction": "UP",
      "trajectory_returns": [0, 0.5, 1.2, ...],
      "trajectory_dates": ["2021-10-08", "2021-10-09", ...]
    }
  ],
  "ground_truth": {
    "exit_date": "2024-04-05",
    "exit_price": 71112.50,
    "actual_return_21d": 4.2,
    "actual_direction": "UP",
    "prediction_correct": true
  }
}
```

#### Key Fields Added in v1.2+

| Field | Type | Description |
|---|---|---|
| `conformal_nonconformity` | `float` | Inductive Conformal Non-Conformity score $\alpha_t$ (Vovk et al.). Ratio of query distance to $k$-nearest neighbors relative to internal neighbor dispersion in the 6D PCA manifold. |
| `conformal_in_distribution` | `bool` | `true` if $\alpha_t \le 0.88$ (certified In-Distribution with $58.93\%$ win rate); `false` if $\alpha_t > 0.88$ (Out-of-Distribution Anomaly with $42.40\%$ win rate). |
| `conformal_regime` | `string` | `"in_distribution"`, `"conformal_anomaly"`, or `"uncalibrated"`. Trades with $\alpha_t > 0.88$ are automatically gated to `ABSTAIN`. |
| `hybrid_mode` | `string` | Dynamical prediction regime: `"smap_contractive"` (tangent tracking when $\rho(\mathbf{J}_t) < 1.0$), `"smap_momentum_expansion"`, or `"dwb_barycenter"` (Wasserstein barycenter in turbulence). |
| `spectral_radius` | `float` | Local Jacobian spectral radius $\rho(\mathbf{J}_t)$ indicating local dynamical contractive stability ($\rho < 1.0$) vs expansion ($\rho \ge 1.0$). |
| `bracket_80_lower` / `_upper` | `float` | Conformal 80% coverage brackets calibrated with GP-ARD scale centered on the hybrid prediction (+78.80 R expectancy). |

---

### `GET /api/v1/predict/{asset_id}/range`

**Batch predictions for ML training.** Returns one record per step-day.

| Parameter | Type | Required | Default | Description |
|---|---|---|---|---|
| `asset_id` | path | ✅ | — | Asset ticker |
| `start_date` | query | ✅ | — | Range start (YYYY-MM-DD) |
| `end_date` | query | ✅ | — | Range end (YYYY-MM-DD) |
| `step` | query | — | 21 | Predict every N-th day (1=daily, 21=non-overlapping) |
| `format` | query | — | json | `json` or `csv` |
| `n_top` | query | — | 10 | Number of analogs |
| `include_trajectories` | query | — | false | Include trajectory arrays (large) |

Each record includes flattened per-analog features:
- `analog_1_similarity`, `analog_1_return`
- `analog_2_similarity`, `analog_2_return`
- ... through `analog_N_similarity`, `analog_N_return`

Plus aggregate features: `analog_mean_similarity`, `analog_bullish_pct`, `analog_iqr`

And labels: `actual_return_21d`, `actual_direction`, `prediction_correct`

---

### `GET /api/v1/predict/{asset_id}/latest`

**Today's live prediction.** Same response shape as single-date, using the latest
available trading day. `ground_truth` is always null.

---

### `GET /api/v1/assets`

**Discover available assets and their date coverage.**

```json
{
  "success": true,
  "count": 7,
  "assets": [
    {
      "asset_id": "BTC",
      "name": "Bitcoin",
      "category": "Crypto",
      "symbol": "BTC-USD",
      "data_available": true,
      "earliest_date": "2017-11-09",
      "latest_date": "2024-12-15",
      "total_bars": 2594
    }
  ]
}
```

---

### `GET /api/v1/schema`

**Self-describing response schema.** Returns the JSON Schema of the prediction
response and a list of all endpoints with their parameters.

---

## Key Concepts

### Walk-Forward Safety
Every prediction uses **only data available up to the query date**. The analog
search space is `[lookback .. target_date - forecast_len]` so that even the
analog's subsequent outcome is fully observable before the query date.

### Volatility Regimes
Prices are classified into 3 regimes using 20-day log-return standard deviation:
- **1 = LOW VOLATILITY** (σ < mean - 0.5·std)
- **2 = MEDIUM VOLATILITY** (within ± 0.5·std of mean)
- **3 = HIGH VOLATILITY** (σ > mean + 0.5·std)

### The Range (same logic as the forecast fan and the trade card)
The prediction's range comes from the **mixture-of-experts range engine**, the same one that draws the fan and sets the stop-loss in the web app, instead of
the quartiles of ten analog returns. For **today's prediction** (`date` omitted, or the newest bar) with the default 21-bar horizon, `predicted_p5_return`,
`predicted_p25_return`, `predicted_p75_return` and `predicted_p95_return` are that range, in % from `close`, and `range_source` is `"moe"`; `range` carries the
same numbers with the anchor (the last closed bar), the training date and, with `include_trajectories`, the 21-point price paths. The analogs keep the direction
(`predicted_direction`, `predicted_median_return`, `predicted_mean_return`) and their own quartiles move to `analog_p25_return` / `analog_p75_return`.

The range is **not** served for past dates or other horizons: the models are trained on data up to `range`'s `trained_through`, so a range for an earlier date would be in-sample
and break the walk-forward promise of this API. There `range_source` is `"analogs"`, `predicted_p5_return` / `predicted_p95_return` are `null`, the quartiles are the analogs'
(walk-forward safe) and `range_note` says why. `/range` (batch, for model training) therefore always returns analog quartiles, marked `range_source: "analogs"`.
Out of time (2016-2026) the range scored 5.2% better than the plain analog band and covered 87.7% of outcomes with its 90% interval; it has no direction skill.

### Ground Truth
When the forecast horizon has elapsed (i.e. the 21 days after the query date are
in the dataset), the response includes `ground_truth` with the actual outcome.
For recent dates where the horizon hasn't elapsed, `ground_truth` is `null`.

### Resolved Date
If you request a weekend or holiday date, the API resolves to the nearest prior
trading day and reports both `query_date` (what you asked for) and
`resolved_date` (what was actually used).

### Inductive Conformal Manifold & Dynamical Stability
Each query projects the trailing 20D scale-free feature vector onto a 6D PCA manifold learned causally from historical price history. Two physical metrics govern execution:
1. **Conformal Non-Conformity ($\alpha_t \le 0.88$):** Evaluates whether the current query point $q_P$ conforms to the local density of historical analogs versus the internal dispersion among neighbors. Points with $\alpha_t \le 0.88$ are certified In-Distribution ($58.93\%$ win rate); queries with $\alpha_t > 0.88$ are Out-of-Distribution anomalies ($42.40\%$ win rate) and automatically cause the production card to `ABSTAIN`.
2. **Jacobian Spectral Radius ($\rho(\mathbf{J}_t)$):** Computed from the local tangent flow. When $\rho(\mathbf{J}_t) < 1.0$, trajectories are contractive and stable, prompting local linear S-Map extrapolation; during chaotic chop, the system defaults to Dynamic Wasserstein Barycenter (DWB) geometries.

---

## Integration Examples

### Use as Features in XGBoost

```python
import pandas as pd
import xgboost as xgb

# Fetch training data
df = pd.read_csv(
    "http://localhost:8000/api/v1/predict/BTC/range",
    params={"start_date": "2020-01-01", "end_date": "2024-06-01", "step": 1, "format": "csv"}
)

# Feature columns
feature_cols = [
    "predicted_median_return", "predicted_mean_return",
    "predicted_p25_return", "predicted_p75_return",    # analog quartiles in this (historical, walk-forward) series
    "analog_bullish_pct", "analog_mean_similarity", "analog_iqr",
    "regime",
] + [f"analog_{i}_similarity" for i in range(1, 11)]

X = df[feature_cols].fillna(0)
y = (df["actual_return_21d"] > 0).astype(int)

model = xgb.XGBClassifier()
model.fit(X, y)
```

### Multi-Asset Signal Aggregation

```python
import requests

assets = ["BTC", "ETH", "GOLD", "SP500"]
signals = {}

for asset in assets:
    r = requests.get(f"http://localhost:8000/api/v1/predict/{asset}/latest")
    pred = r.json()
    signals[asset] = {
        "direction": pred["predicted_direction"],
        "confidence": pred["analog_bullish_pct"],
        "regime": pred["regime_name"],
    }

# Cross-asset regime analysis
print(signals)
```

---

## Google TimesFM 3.0 Foundation AI Endpoints

OmniKNN integrates Google's TimesFM 3.0 time-series transformer directly into the API layer. All inference runs locally in-process via PyTorch on CUDA with zero external latency.

### 1. Hybrid OmniKNN + TimesFM 3.0 Prediction
**`GET /api/v1/predict/{asset_id}/hybrid`**

Returns the full walk-forward analog prediction combined with TimesFM 3.0's 21-day forecast and the 70/30 consensus blended return.

```python
import requests

r = requests.get("http://localhost:8000/api/v1/predict/BTC/hybrid", params={"blend_weight": 0.30})
data = r.json()

print("OmniKNN Median Return:", data["predicted_median_return"], "%")
print("TimesFM 3.0 Return:   ", data["timesfm_forecast"]["predicted_return_pct"], "%")
print("Blended 70/30 Return: ", data["blended_forecast"]["blended_return_pct"], "%")
print("Directional Stance:   ", data["blended_forecast"]["agreement"])
```

### 2. Standalone TimesFM Price Forecast
**`GET /api/timesfm/{asset_id}/forecast`**

Direct zero-shot 21-day foundation forecast with full quantile uncertainty envelopes (`p10` to `p90`).

```python
r = requests.get("http://localhost:8000/api/timesfm/BTC/forecast", params={"horizon": 21})
fc = r.json()["timesfm_forecast"]

print("21D Trajectory:", fc["trajectory"])
print("80% Confidence Interval:", fc["lower_bound_return_pct"], "% to", fc["upper_bound_return_pct"], "%")
```

### 3. Forward Realized Volatility Forecast
**`GET /api/timesfm/{asset_id}/volatility`**

Predicts future 21-day realized volatility conditioned on volume z-scores and classifies future volatility regimes (`LOW`, `MEDIUM`, `HIGH`).

```python
r = requests.get("http://localhost:8000/api/timesfm/BTC/volatility")
vol = r.json()["volatility_forecast"]

print("Predicted 21D Volatility:", vol["predicted_avg_volatility"], "%")
print("Forecasted Regime:      ", vol["regime_name"])
```

### 4. Mixture-of-Experts Range (the forecast fan's range)
**`GET /api/moe/readings/{asset_id}`** (all assets: `GET /api/moe/readings`; models and evidence: `GET /api/moe/status`)

A calibrated 5-95% range for the next 21 bars from volatility-routed experts, plus the experts' weights, the volatility regime it read and the analogs the trust network relied on. It is a range, not a direction
(no direction skill was found). Since 2026-10-02 it is also the fan's P5 / P25 / P75 / P95 inside every signal (`forecast_prices`, `range_source: "moe"`), so the card's stop-loss and
risk:reward come from it; the analogs' own band is kept as `knn_fan`. The same block is inside every signal as `moe_forecast`.

```python
r = requests.get("http://localhost:8000/api/moe/readings/SP500")
m = r.json()["reading"]

print("As of:                 ", m["as_of"], "anchor", m["anchor_price"])
print("21D range (% moves):   ", m["terminal_pct"])        # p5, p25, p50, p75, p95
print("Regime:                ", m["regime"])               # asset / global volatility percentile and tercile
print("Band path (price):     ", m["bands"]["p5"][-1], "to", m["bands"]["p95"][-1])
print("Out-of-time evidence:  ", m["evidence"]["asset"])   # coverage of the 90% band, gain over the plain KNN band
```
