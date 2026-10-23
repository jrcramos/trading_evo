// --- Interactive API Explorer & Code Snippets ---
const API_ENDPOINTS_DATA = {
  'predict-single': {
    title: 'GET /api/v1/predict/{asset_id} — Single-Date or Live Analog Prediction',
    desc: 'Query walk-forward safe KNN analog predictions for any historical date or today\'s live market. If `date` is omitted, the endpoint automatically returns the latest live prediction with full KNN metrics and TimesFM forecast.',
    params: [
      { name: 'asset_id', loc: 'Path', type: 'string', req: true, def: '—', desc: 'Asset ticker symbol (e.g. BTC, ETH, NVDA, GOLD)' },
      { name: 'date', loc: 'Query', type: 'string', req: false, def: 'Latest Day', desc: 'Target query date in YYYY-MM-DD format (if omitted, automatically defaults to latest available trading day)' },
      { name: 'lookback', loc: 'Query', type: 'integer', req: false, def: '28', desc: 'Query feature pattern window length (7 to 120 bars)' },
      { name: 'forecast_len', loc: 'Query', type: 'integer', req: false, def: '21', desc: 'Forward forecasting horizon (5 to 60 days)' },
      { name: 'n_top', loc: 'Query', type: 'integer', req: false, def: '10', desc: 'Number of top closest historical analogs to return (3 to 50)' },
    ],
    code: {
      python: `import requests

# 1. Quickest: Query latest live market prediction for Bitcoin (no date required!)
# Try it directly in your browser: http://localhost:8000/api/v1/predict/BTC
response = requests.get("http://localhost:8000/api/v1/predict/BTC")
data = response.json()

print(f"Asset: {data['asset_id']} | Date: {data['query_date']}")
print(f"Direction: {data['predicted_direction']} | Median Return: {data['predicted_median_return']}%")
print(f"Bullish Analog Ratio: {data['analog_bullish_pct']}% | Regime: {data['regime_name']}")

# 2. Or query a specific historical date (walk-forward safe, includes ground truth):
res_hist = requests.get("http://localhost:8000/api/v1/predict/BTC", params={"date": "2024-03-15", "n_top": 10}).json()
print("Historical prediction for March 15, 2024:", res_hist['predicted_direction'])`,
      pandas: `import pandas as pd
import requests

# Query live prediction directly
res = requests.get("http://localhost:8000/api/v1/predict/BTC").json()

# Extract top analogs as a DataFrame
analogs_df = pd.DataFrame(res["analogs"])
print(analogs_df[["rank", "date", "similarity", "direction", "terminal_return_pct"]])`,
      js: `// 1. Fetch live prediction (no date param needed)
const res = await fetch("http://localhost:8000/api/v1/predict/BTC");
const data = await res.json();
console.log(\`Predicted: \${data.predicted_direction} (\${data.predicted_median_return}%)\`);
console.log(\`Regime: \${data.regime_name} | Bullish Ratio: \${data.analog_bullish_pct}%\`);

// 2. Or query a specific historical date:
const histRes = await fetch("http://localhost:8000/api/v1/predict/BTC?date=2024-03-15&n_top=10");
const histData = await histRes.json();`,
      curl: `# 1. Query latest live market prediction for Bitcoin
curl "http://localhost:8000/api/v1/predict/BTC"

# 2. Query specific historical date
curl "http://localhost:8000/api/v1/predict/BTC?date=2024-03-15&n_top=10"`
    }
  },
  'predict-latest': {
    title: 'GET /api/v1/predict/{asset_id}/latest — Today\'s Live Prediction',
    desc: 'Shorthand endpoint to obtain the latest real-time analog forecast and market regime for the current trading day without needing to supply a date parameter.',
    params: [
      { name: 'asset_id', loc: 'Path', type: 'string', req: true, def: '—', desc: 'Asset ticker symbol (e.g. BTC, ETH, SP500)' },
      { name: 'n_top', loc: 'Query', type: 'integer', req: false, def: '10', desc: 'Number of top closest historical analogs to return' },
    ],
    code: {
      python: `import requests

# Get latest live prediction for Ethereum
res = requests.get("http://localhost:8000/api/v1/predict/ETH/latest").json()

print(f"Asset: {res['asset_id']}")
print(f"Latest Signal: {res['predicted_direction']} (Median: {res['predicted_median_return']}%)")
print(f"Confidence: {res['analog_bullish_pct']}% Bullish | Regime: {res['regime_name']}")`,
      pandas: `import requests
import pandas as pd

# Query today's live signals across multiple assets
assets = ["BTC", "ETH", "NVDA", "GOLD", "SP500"]
signals = [requests.get(f"http://localhost:8000/api/v1/predict/{a}/latest").json() for a in assets]

df = pd.DataFrame(signals)
print(df[["asset_id", "close", "predicted_direction", "predicted_median_return", "regime_name"]])`,
      js: `// Fetch today's live prediction for NVDA
const res = await fetch("http://localhost:8000/api/v1/predict/NVDA/latest");
const signal = await res.json();
console.log(\`NVDA Today: \${signal.predicted_direction} | 21D Target: \${signal.predicted_median_return}%\`);`,
      curl: `# Today's live market signal
curl "http://localhost:8000/api/v1/predict/BTC/latest"`
    }
  },
  'predict-range': {
    title: 'GET /api/v1/predict/{asset_id}/range — Batch Historical Series for ML Training',
    desc: 'Generates step-wise historical walk-forward signals over a multi-year date range. Ideal for direct ingestion into pandas DataFrames as features for external ML models or backtesting.',
    params: [
      { name: 'asset_id', loc: 'Path', type: 'string', req: true, def: '—', desc: 'Asset ticker symbol' },
      { name: 'start_date', loc: 'Query', type: 'string', req: true, def: '—', desc: 'Start date in YYYY-MM-DD format' },
      { name: 'end_date', loc: 'Query', type: 'string', req: true, def: '—', desc: 'End date in YYYY-MM-DD format' },
      { name: 'step', loc: 'Query', type: 'integer', req: false, def: '21', desc: 'Sampling interval in days (e.g. 21 for non-overlapping cycles, 1 for rolling daily)' },
      { name: 'format', loc: 'Query', type: 'string', req: false, def: 'json', desc: 'Output format: "json" or "csv"' },
    ],
    code: {
      python: `import requests

# Query batch walk-forward predictions over 2 years
url = "http://localhost:8000/api/v1/predict/BTC/range"
params = {
    "start_date": "2022-01-01",
    "end_date": "2024-01-01",
    "step": 21,
    "format": "json"
}

res = requests.get(url, params=params).json()
print(f"Retrieved {len(res['predictions'])} historical walk-forward predictions.")`,
      pandas: `import pandas as pd

# Download CSV directly into a pandas DataFrame
url = "http://localhost:8000/api/v1/predict/BTC/range?start_date=2022-01-01&end_date=2024-01-01&step=21&format=csv"
df = pd.read_csv(url)

print(df[['date', 'close', 'regime', 'predicted_direction', 'predicted_median_return', 'actual_return_21d']].head())`,
      js: `// Fetch batch range predictions
const res = await fetch("http://localhost:8000/api/v1/predict/BTC/range?start_date=2023-01-01&end_date=2023-12-31&step=21");
const data = await res.json();
console.log(\`Loaded \${data.predictions.length} historical cycle predictions.\`);`,
      curl: `# Download batch predictions directly as CSV
curl "http://localhost:8000/api/v1/predict/BTC/range?start_date=2023-01-01&end_date=2024-01-01&step=21&format=csv" -o btc_predictions.csv`
    }
  },
  'assets-catalog': {
    title: 'GET /api/v1/assets — Supported Asset Catalog',
    desc: 'Returns the list of registered asset tickers, display names, categories, default leverage, and available historical date ranges.',
    params: [],
    code: {
      python: `import requests

res = requests.get("http://localhost:8000/api/v1/assets").json()
for asset in res.get("assets", []):
    print(f"[{asset['id']}] {asset['name']} ({asset['category']}) — Leverage: {asset.get('default_leverage', 1)}x")`,
      pandas: `import requests, pandas as pd

res = requests.get("http://localhost:8000/api/v1/assets").json()
df = pd.DataFrame(res["assets"])
print(df[["id", "name", "category", "symbol", "default_leverage"]])`,
      js: `const res = await fetch("http://localhost:8000/api/v1/assets");
const data = await res.json();
console.log("Registered assets:", data.assets.map(a => a.id));`,
      curl: `# List all supported assets and date ranges
curl "http://localhost:8000/api/v1/assets"`
    }
  },
  'live-prices': {
    title: 'GET /api/live-prices — Real-Time Streaming Ticker Quotes',
    desc: 'Returns current live market prices, 24h percentage changes, 24h High/Low ranges, and volume for all monitored assets, synced every 8 seconds.',
    params: [],
    code: {
      python: `import requests

res = requests.get("http://localhost:8000/api/live-prices").json()
for asset_id, quote in res.get("prices", {}).items():
    print(f"{asset_id}: \${quote['price']:,.2f} ({quote['change_24h_pct']:+.2f}%)")`,
      pandas: `import requests, pandas as pd

res = requests.get("http://localhost:8000/api/live-prices").json()
df = pd.DataFrame.from_dict(res["prices"], orient="index")
print(df[["price", "change_24h_pct", "high_24h", "low_24h"]])`,
      js: `const res = await fetch("http://localhost:8000/api/live-prices");
const data = await res.json();
console.log("Live BTC Price:", data.prices.BTC?.price);`,
      curl: `# Real-time live quotes
curl "http://localhost:8000/api/live-prices"`
    }
  }
};

let currentSelectedEp = 'predict-single';
let currentSelectedLang = 'python';

function initApiExplorer() {
  const epPills = document.querySelectorAll('.api-endpoint-pill');
  epPills.forEach(pill => {
    pill.addEventListener('click', () => {
      epPills.forEach(p => p.classList.remove('active'));
      pill.classList.add('active');
      currentSelectedEp = pill.getAttribute('data-ep');
      renderApiEndpointDetails();
    });
  });

  const langTabs = document.querySelectorAll('.api-lang-tab');
  langTabs.forEach(tab => {
    tab.addEventListener('click', () => {
      langTabs.forEach(t => t.classList.remove('active'));
      tab.classList.add('active');
      currentSelectedLang = tab.getAttribute('data-lang');
      renderApiCodeSnippet();
    });
  });

  const btnCopyCode = document.getElementById('btn-copy-api-code');
  if (btnCopyCode) {
    btnCopyCode.addEventListener('click', () => {
      const code = document.getElementById('api-code-content').textContent;
      navigator.clipboard.writeText(code).then(() => showToast('Code snippet copied to clipboard!'));
    });
  }

  // Live Sandbox Runner & Dynamic URL Updates
  const btnRunSb = document.getElementById('btn-run-sandbox');
  if (btnRunSb) {
    btnRunSb.addEventListener('click', runSandboxApiRequest);
  }

  const updateSb = () => {
    const sbEp = document.getElementById('sb-endpoint-select')?.value;
    const dateGroup = document.getElementById('sb-date-group');
    if (dateGroup) {
      dateGroup.style.display = sbEp === 'single' ? 'block' : 'none';
    }
    updateSandboxUrlPreview();
  };

  const sbEpSel = document.getElementById('sb-endpoint-select');
  if (sbEpSel) sbEpSel.addEventListener('change', updateSb);

  const sbAssetSel = document.getElementById('sb-asset-select');
  if (sbAssetSel) sbAssetSel.addEventListener('change', updateSb);

  const sbDateInp = document.getElementById('sb-date-input');
  if (sbDateInp) sbDateInp.addEventListener('input', updateSb);

  updateSb();
}

function getSandboxTargetUrl() {
  const asset = document.getElementById('sb-asset-select')?.value || 'BTC';
  const ep = document.getElementById('sb-endpoint-select')?.value || 'direct';
  const date = document.getElementById('sb-date-input')?.value || '2024-03-15';

  if (ep === 'direct') {
    return `/api/v1/predict/${encodeURIComponent(asset)}`;
  } else if (ep === 'single') {
    return `/api/v1/predict/${encodeURIComponent(asset)}?date=${encodeURIComponent(date)}&n_top=5`;
  } else if (ep === 'latest') {
    return `/api/v1/predict/${encodeURIComponent(asset)}/latest?n_top=5`;
  } else if (ep === 'hybrid') {
    return `/api/v1/predict/${encodeURIComponent(asset)}/hybrid`;
  } else if (ep === 'catalog') {
    return `/api/v1/assets`;
  } else if (ep === 'schema') {
    return `/api/v1/schema`;
  } else if (ep === 'live') {
    return `/api/live-prices`;
  }
  return `/api/v1/predict/${encodeURIComponent(asset)}`;
}

function updateSandboxUrlPreview() {
  const urlEl = document.getElementById('sb-request-url');
  if (!urlEl) return;
  const path = getSandboxTargetUrl();
  const fullUrl = `http://localhost:8000${path}`;
  urlEl.textContent = fullUrl;
  urlEl.href = path;
}

function renderApiEndpointDetails() {
  const data = API_ENDPOINTS_DATA[currentSelectedEp];
  if (!data) return;

  const titleEl = document.getElementById('api-ep-title');
  const descEl = document.getElementById('api-ep-desc');
  const bodyEl = document.getElementById('api-ep-params-body');

  if (titleEl) titleEl.textContent = data.title;
  if (descEl) descEl.textContent = data.desc;

  if (bodyEl) {
    if (data.params.length === 0) {
      bodyEl.innerHTML = '<tr><td colspan="6" style="text-align: center; color: var(--text-dim); padding: 12px;">No query or body parameters required.</td></tr>';
    } else {
      bodyEl.innerHTML = data.params.map(p => `
        <tr>
          <td><code>${p.name}</code></td>
          <td>${p.loc}</td>
          <td><code>${p.type}</code></td>
          <td>${p.req ? '<span class="badge badge-rose">Required</span>' : '<span class="badge badge-emerald" style="opacity:0.9">Optional</span>'}</td>
          <td><code>${p.def}</code></td>
          <td>${p.desc}</td>
        </tr>
      `).join('');
    }
  }

  renderApiCodeSnippet();
}

function renderApiCodeSnippet() {
  const data = API_ENDPOINTS_DATA[currentSelectedEp];
  if (!data || !data.code) return;

  const snippet = data.code[currentSelectedLang] || data.code.python || '';
  const codeEl = document.getElementById('api-code-content');
  if (codeEl) {
    codeEl.textContent = snippet;
  }
}

async function runSandboxApiRequest() {
  const targetUrl = getSandboxTargetUrl();
  const resPre = document.getElementById('sb-response-pre');
  const statusBadge = document.getElementById('sb-status-badge');
  const timeLabel = document.getElementById('sb-time-label');

  if (resPre) {
    resPre.textContent = `// Fetching ${targetUrl}...`;
  }

  const startTime = performance.now();
  try {
    const res = await fetch(targetUrl);
    const duration = Math.round(performance.now() - startTime);

    if (timeLabel) timeLabel.textContent = `${duration} ms`;

    if (statusBadge) {
      statusBadge.style.display = 'inline-block';
      statusBadge.textContent = `${res.status} ${res.statusText || 'OK'}`;
      statusBadge.className = res.ok ? 'badge badge-emerald' : 'badge badge-rose';
    }

    const json = await res.json();
    if (resPre) {
      resPre.textContent = JSON.stringify(json, null, 2);
    }
  } catch (err) {
    const duration = Math.round(performance.now() - startTime);
    if (timeLabel) timeLabel.textContent = `${duration} ms`;
    if (statusBadge) {
      statusBadge.style.display = 'inline-block';
      statusBadge.textContent = 'Error';
      statusBadge.className = 'badge badge-rose';
    }
    if (resPre) {
      resPre.textContent = `// Request Failed: ${err.message}`;
    }
  }
}




