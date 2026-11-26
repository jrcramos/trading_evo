/**
 * Charting Engine for OmniKNN Trading Hub
 * Built on Chart.js with custom glowing gradients and fan-cloud rendering.
 */

let forecastChartInstance = null;
let backtestChartInstance = null;

const ANALOG_OVERLAY_COLORS = [
  { border: '#00E5FF', bg: 'rgba(0, 229, 255, 0.15)', name: 'Neon Cyan' },
  { border: '#FFB300', bg: 'rgba(255, 179, 0, 0.15)', name: 'Neon Amber' },
  { border: '#D946EF', bg: 'rgba(217, 70, 239, 0.15)', name: 'Neon Violet' },
  { border: '#38BDF8', bg: 'rgba(56, 189, 248, 0.15)', name: 'Neon Sky' },
  { border: '#F43F5E', bg: 'rgba(244, 63, 94, 0.15)', name: 'Neon Rose' },
  { border: '#A855F7', bg: 'rgba(168, 85, 247, 0.15)', name: 'Neon Purple' },
  { border: '#22D3EE', bg: 'rgba(34, 211, 238, 0.15)', name: 'Neon Teal' },
  { border: '#FB923C', bg: 'rgba(251, 146, 60, 0.15)', name: 'Neon Orange' },
  { border: '#E879F9', bg: 'rgba(232, 121, 249, 0.15)', name: 'Neon Pink' },
  { border: '#4ADE80', bg: 'rgba(74, 222, 128, 0.15)', name: 'Neon Lime' },
];

function getAnalogOverlayColor(rank) {
  const idx = Math.max(0, (parseInt(rank) || 1) - 1) % ANALOG_OVERLAY_COLORS.length;
  return ANALOG_OVERLAY_COLORS[idx];
}

/**
 * Builds a Chart.js dataset representing a historical analog's 21-day trajectory
 */
function buildAnalogDataset(analog, entryPrice, colorObj) {
  const rank = analog.rank;
  const date = analog.date;
  const ret = analog.terminal_return_pct;
  const sim = (analog.similarity > 1 ? analog.similarity : analog.similarity * 100).toFixed(1);
  const color = colorObj?.border || '#00E5FF';

  let rebasedPrices = [];
  if (Array.isArray(analog.trajectory_returns) && analog.trajectory_returns.length > 0) {
    rebasedPrices = analog.trajectory_returns.map(r => entryPrice * (1.0 + r / 100.0));
  } else if (Array.isArray(analog.historical_prices) && analog.historical_prices.length > 0) {
    const baseP = analog.historical_prices[0] || 1;
    rebasedPrices = analog.historical_prices.map(hp => entryPrice * (hp / baseP));
  } else {
    const termRet = analog.terminal_return_pct || 0;
    for (let d = 0; d <= 21; d++) {
      const pct = termRet * (d / 21);
      rebasedPrices.push(entryPrice * (1.0 + pct / 100.0));
    }
  }

  // Guarantee 22 data points (Day 0 to Day 21)
  if (rebasedPrices.length < 22) {
    while (rebasedPrices.length < 22) {
      rebasedPrices.push(rebasedPrices[rebasedPrices.length - 1]);
    }
  } else if (rebasedPrices.length > 22) {
    rebasedPrices = rebasedPrices.slice(0, 22);
  }

  return {
    isAnalogOverlay: true,
    analogRank: rank,
    analogDate: date,
    analogSimilarity: sim,
    analogReturn: ret,
    historicalPrices: analog.historical_prices || [],
    datesSeries: analog.dates_series || [],
    label: `Analog #${rank} (${date} | ${sim}% Match)`,
    data: rebasedPrices,
    borderColor: color,
    borderWidth: 2.5,
    borderDash: [5, 3],
    backgroundColor: 'transparent',
    pointRadius: 2.5,
    pointHoverRadius: 6,
    pointBackgroundColor: color,
    pointBorderColor: '#0E131F',
    pointBorderWidth: 1.5,
    tension: 0.25,
    order: 0, // Draw on top of fan fills
  };
}

/**
 * Initializes or updates the 21-Day Analog Forecast Fan Chart
 */
// Weekly / monthly KNN line colours (the legend and the info bar in app.js use the same ones).
const MULTISCALE_STYLES = {
  weekly: { color: '#FBBF24', name: 'Weekly KNN' },
  strides: { color: '#F472B6', name: '2-6 bar KNNs (avg)' },
};

// The five stride KNNs (2- to 6-bar) drawn as one line: the bar-by-bar average of their mean paths and of their median paths.
function multiscaleStrideAverage(ms, horizon) {
  const rs = [2, 3, 4, 5, 6].map(k => ms[`s${k}`])
    .filter(r => r && r.available && Array.isArray(r.path_mean) && r.path_mean.length === horizon && Array.isArray(r.path_median));
  if (!rs.length) return null;
  const avg = (key) => Array.from({ length: horizon }, (_, i) => rs.reduce((s, r) => s + r[key][i], 0) / rs.length);
  const ret = (key) => rs.reduce((s, r) => s + r[key], 0) / rs.length;
  return { available: true, n: rs.length, path_mean: avg('path_mean'), path_median: avg('path_median'),
    ret_mean_pct: ret('ret_mean_pct'), ret_median_pct: ret('ret_median_pct') };
}

function renderForecastChart(signal, activeOverlaysSet = null) {
  const ctx = document.getElementById('forecastChart');
  if (!ctx) return;

  if (forecastChartInstance) {
    forecastChartInstance.destroy();
  }

  const entryPrice = signal.entry_price;
  const fp = signal.forecast_prices;
  if (!fp || !fp.p50) return;

  const horizon = fp.p50.length; // usually 21
  const labels = ['Day 0 (Now)'];
  for (let d = 1; d <= horizon; d++) {
    labels.push(`Day ${d}`);
  }

  // Prepend current entry price at Day 0 so fan blossoms out from current price
  const p5Data = [entryPrice, ...fp.p5];
  const p25Data = [entryPrice, ...fp.p25];
  const p50Data = [entryPrice, ...fp.p50];
  const p75Data = [entryPrice, ...fp.p75];
  const p95Data = [entryPrice, ...fp.p95];
  const meanData = [entryPrice, ...(fp.mean || fp.p50)];

  const avgFan = signal.range_source === 'timescales';
  const avgTag = avgFan ? ` (avg of ${(signal.fan_knns || []).length} KNNs)` : '';
  const isLong = signal.direction === 'LONG';
  const isShort = signal.direction === 'SHORT';
  const mainColor = isLong ? '#00E676' : (isShort ? '#FF1744' : '#94A3B8');

  // Base datasets
  const datasets = [
    // 1. P95 Upper Bound (90% Outer Envelope - Red dashed)
    {
      label: '90% Upper Limit (P95)',
      data: p95Data,
      borderColor: '#EF4444',
      borderWidth: 1.8,
      borderDash: [5, 4],
      backgroundColor: 'transparent',
      fill: false,
      pointRadius: 0,
      tension: 0.3,
    },
    // 2. P75 Core High (50% Core Envelope - Green solid)
    {
      label: '50% Core Upper (P75)',
      data: p75Data,
      borderColor: '#10B981',
      borderWidth: 1.8,
      backgroundColor: 'transparent',
      fill: false,
      pointRadius: 0,
      tension: 0.3,
    },
    // 3. P50 Median Forecast Line
    {
      label: `P50 Median Forecast${avgTag}`,
      data: p50Data,
      borderColor: mainColor,
      borderWidth: 2.5,
      borderDash: [5, 4],
      backgroundColor: 'transparent',
      pointRadius: 2,
      pointHoverRadius: 5,
      pointBackgroundColor: mainColor,
      tension: 0.3,
    },
    // 4. P25 Core Low (50% Core Envelope - Green solid matching P75)
    {
      label: '50% Core Lower (P25)',
      data: p25Data,
      borderColor: '#10B981',
      borderWidth: 1.8,
      backgroundColor: 'transparent',
      fill: false,
      pointRadius: 0,
      tension: 0.3,
    },
    // 5. P5 Extreme Low (90% Outer Envelope - Red dashed matching P95)
    {
      label: '90% Lower Limit (P5)',
      data: p5Data,
      borderColor: '#EF4444',
      borderWidth: 1.8,
      borderDash: [5, 4],
      backgroundColor: 'transparent',
      fill: false,
      pointRadius: 0,
      tension: 0.3,
    },
    // 6. Mean Analog Path
    {
      label: `Analog Mean Path${avgTag}`,
      data: meanData,
      borderColor: '#60A5FA',
      borderWidth: 1.5,
      backgroundColor: 'transparent',
      pointRadius: 0,
      tension: 0.3,
    },
  ];

  // Overlay any active historical analog trajectories
  const overlays = activeOverlaysSet || (window.HubState ? window.HubState.activeOverlays : null);
  if (overlays && overlays.size > 0 && Array.isArray(signal.primary_analogs)) {
    overlays.forEach(rank => {
      const ana = signal.primary_analogs.find(a => a.rank === rank);
      if (ana) {
        const colorObj = getAnalogOverlayColor(rank);
        datasets.push(buildAnalogDataset(ana, entryPrice, colorObj));
      }
    });
  }

  // 7. TimesFM 3.0 Foundation AI Trajectory Overlay (non-breaking optional)
  if (signal && signal.timesfm_forecast && Array.isArray(signal.timesfm_forecast.trajectory)) {
    const tfmData = [entryPrice, ...signal.timesfm_forecast.trajectory];
    const tfmRet = signal.timesfm_forecast.predicted_return_pct;
    const sign = tfmRet >= 0 ? '+' : '';
    datasets.push({
      label: `TimesFM 3.0 AI (${sign}${tfmRet}%)`,
      data: tfmData,
      borderColor: '#C084FC',
      borderWidth: 2.5,
      borderDash: [6, 4],
      backgroundColor: 'transparent',
      pointRadius: 2,
      pointHoverRadius: 6,
      pointBackgroundColor: '#C084FC',
      pointBorderColor: '#0E131F',
      pointBorderWidth: 1.5,
      tension: 0.25,
      order: -1,
    });
  }

  // 8. When the fan's P5 / P25 / P75 / P95 are the mixture-of-experts range (signal.range_source === 'moe') or the average of the KNNs
  // ('timescales'), the daily KNN analogs' own band stays visible as two thin grey dotted lines so the two can be compared at a glance.
  if (signal && (signal.range_source === 'moe' || avgFan) && signal.knn_fan && Array.isArray(signal.knn_fan.p5) && signal.knn_fan.p5.length) {
    const kf = signal.knn_fan;
    const mk = (label, arr) => datasets.push({
      label, data: [entryPrice, ...arr], borderColor: '#94A3B8', borderWidth: 1.2, borderDash: [1, 4],
      backgroundColor: 'transparent', fill: false, pointRadius: 0, tension: 0.3, order: 5,
    });
    const who = avgFan ? 'Daily KNN alone' : 'Previous KNN band';
    mk(`${who} (P95)`, kf.p95);
    mk(`${who} (P5)`, kf.p5);
    // When the fan is the KNN average, the daily KNN's own median stays visible as a thin grey dashed line.
    const kd = signal.knn_daily_paths;
    if (avgFan && kd && Array.isArray(kd.p50) && kd.p50.length === horizon) {
      datasets.push({ label: 'Daily KNN alone (median)', data: [entryPrice, ...kd.p50], borderColor: '#94A3B8', borderWidth: 1.4,
        borderDash: [6, 3], backgroundColor: 'transparent', fill: false, pointRadius: 0, tension: 0.3, order: 5 });
    }
  }

  // 9. Timescale KNNs (information only): the weekly KNN's mean (solid) and median (dotted) analog paths, splined from the
  // next weekly closes (dots), and one line for the 2- to 6-bar stride KNNs: the average of their five means / medians.
  const ms = signal && signal.multiscale_knn;
  if (ms) {
    const strides = multiscaleStrideAverage(ms, horizon);
    Object.entries(MULTISCALE_STYLES).forEach(([scale, st]) => {
      const r = scale === 'strides' ? strides : ms[scale];
      if (!r || !r.available || !Array.isArray(r.path_mean) || r.path_mean.length !== horizon) return;
      const dates = r.dates || [];
      const knots = new Set((r.knot_dates || []).map(d => dates.indexOf(d)).filter(i => i >= 0).map(i => i + 1));
      const radius = Array.from({ length: horizon + 1 }, (_, i) => (knots.has(i) ? 3 : 0));
      const pct = (x) => (typeof x === 'number' ? `${x >= 0 ? '+' : ''}${x.toFixed(1)}%` : 'n/a');
      const line = (label, arr, dash) => datasets.push({
        label, data: [entryPrice, ...arr], borderColor: st.color, borderWidth: 1.6, borderDash: dash,
        backgroundColor: 'transparent', fill: false, pointRadius: radius, pointBackgroundColor: st.color, tension: 0.2, order: 4,
      });
      line(`${st.name} mean (${pct(r.ret_mean_pct)})`, r.path_mean, []);
      if (Array.isArray(r.path_median) && r.path_median.length === horizon) line(`${st.name} median (${pct(r.ret_median_pct)})`, r.path_median, [2, 3]);
    });
  }

  // Chart.js configuration
  forecastChartInstance = new Chart(ctx, {
    type: 'line',
    data: {
      labels: labels,
      datasets: datasets,
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: {
        mode: 'index',
        intersect: false,
      },
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: '#0E131F',
          titleColor: '#F8FAFC',
          bodyColor: '#94A3B8',
          borderColor: 'rgba(255, 255, 255, 0.1)',
          borderWidth: 1,
          padding: 10,
          callbacks: {
            label: function (context) {
              const ds = context.dataset;
              const val = context.parsed.y;
              const valStr = `$${val.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;

              if (ds.isAnalogOverlay) {
                const idx = context.dataIndex;
                const histP = ds.historicalPrices?.[idx];
                const histDate = ds.datesSeries?.[idx];
                const retPct = ((val - entryPrice) / entryPrice * 100).toFixed(2);
                const retSign = retPct >= 0 ? '+' : '';
                let extra = ` (${retSign}${retPct}%)`;
                if (histP) {
                  extra += ` [Hist: $${histP.toLocaleString()}${histDate ? ' on ' + histDate : ''}]`;
                }
                return `${ds.label}: ${valStr}${extra}`;
              }

              return `${ds.label}: ${valStr}`;
            },
          },
        },
      },
      scales: {
        x: {
          grid: { color: 'rgba(255, 255, 255, 0.04)' },
          ticks: { color: '#64748B', font: { family: 'JetBrains Mono', size: 10 } },
        },
        y: {
          grid: { color: 'rgba(255, 255, 255, 0.05)' },
          ticks: {
            color: '#94A3B8',
            font: { family: 'JetBrains Mono', size: 10 },
            callback: (val) => `$${val.toLocaleString()}`,
          },
        },
      },
    },
  });
}

/**
 * Dynamically toggles an analog overlay on the existing forecast chart without recreating it
 */
function toggleAnalogOverlayOnChart(analog, entryPrice, shouldAdd) {
  if (!forecastChartInstance || !analog) return;

  const rank = analog.rank;
  const existingIndex = forecastChartInstance.data.datasets.findIndex(ds => ds.analogRank === rank);

  if (shouldAdd && existingIndex === -1) {
    const colorObj = getAnalogOverlayColor(rank);
    const ds = buildAnalogDataset(analog, entryPrice, colorObj);
    forecastChartInstance.data.datasets.push(ds);
    forecastChartInstance.update();
  } else if (!shouldAdd && existingIndex !== -1) {
    forecastChartInstance.data.datasets.splice(existingIndex, 1);
    forecastChartInstance.update();
  }
}

/**
 * Removes all analog overlay datasets from the forecast chart
 */
function clearAllAnalogOverlaysFromChart() {
  if (!forecastChartInstance) return;
  forecastChartInstance.data.datasets = forecastChartInstance.data.datasets.filter(ds => !ds.isAnalogOverlay);
  forecastChartInstance.update();
}

/**
 * Initializes or updates the Backtest Equity Growth Chart
 */
function renderBacktestChart(equityCurve) {
  const ctx = document.getElementById('backtestChart');
  if (!ctx || !equityCurve || equityCurve.length === 0) return;

  if (backtestChartInstance) {
    backtestChartInstance.destroy();
  }

  const labels = equityCurve.map(pt => pt.date);
  const strategyData = equityCurve.map(pt => pt.equity);
  const benchmarkData = equityCurve.map(pt => pt.benchmark);

  backtestChartInstance = new Chart(ctx, {
    type: 'line',
    data: {
      labels: labels,
      datasets: [
        {
          label: 'OmniKNN Strategy ($)',
          data: strategyData,
          borderColor: '#00E676',
          borderWidth: 2.5,
          backgroundColor: 'rgba(0, 230, 118, 0.08)',
          fill: true,
          pointRadius: 0,
          pointHoverRadius: 4,
          tension: 0.2,
        },
        {
          label: 'Buy & Hold Benchmark ($)',
          data: benchmarkData,
          borderColor: '#64748B',
          borderWidth: 1.5,
          borderDash: [4, 4],
          backgroundColor: 'transparent',
          pointRadius: 0,
          pointHoverRadius: 4,
          tension: 0.2,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: {
        mode: 'index',
        intersect: false,
      },
      plugins: {
        legend: {
          display: true,
          labels: { color: '#94A3B8', font: { family: 'Outfit', size: 11 } },
        },
        tooltip: {
          backgroundColor: '#0E131F',
          titleColor: '#F8FAFC',
          borderColor: 'rgba(255, 255, 255, 0.1)',
          borderWidth: 1,
          padding: 10,
          callbacks: {
            label: (ctx) => `${ctx.dataset.label}: $${ctx.parsed.y.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`,
          },
        },
      },
      scales: {
        x: {
          grid: { color: 'rgba(255, 255, 255, 0.04)' },
          ticks: { color: '#64748B', font: { family: 'JetBrains Mono', size: 10 }, maxTicksLimit: 12 },
        },
        y: {
          grid: { color: 'rgba(255, 255, 255, 0.05)' },
          ticks: {
            color: '#94A3B8',
            font: { family: 'JetBrains Mono', size: 10 },
            callback: (val) => `$${val.toLocaleString()}`,
          },
        },
      },
    },
  });
}

let modalHistoryChartInstance = null;

/**
 * Renders Multi-Timeframe Historical Price Action (1D, 7D, 30D, 1Y, ALL)
 */
function renderHistoricalChart(canvasId, historyData) {
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;

  if (canvasId === 'forecastChart' && forecastChartInstance) {
    forecastChartInstance.destroy();
  }
  if (canvasId === 'modalHistoryChart' && modalHistoryChartInstance) {
    modalHistoryChartInstance.destroy();
  }

  const dates = historyData.dates || [];
  const prices = historyData.close || [];
  const volumes = historyData.volume || [];
  const isGain = (historyData.change_pct || 0) >= 0;
  const mainColor = isGain ? '#00E676' : '#FF1744';
  const fillColor = isGain ? 'rgba(0, 230, 118, 0.08)' : 'rgba(255, 23, 68, 0.08)';
  let maxVol = 1000;
  for (let i = 0; i < volumes.length; i++) {
    if (volumes[i] > maxVol) maxVol = volumes[i];
  }

  const chart = new Chart(ctx, {
    type: 'line',
    data: {
      labels: dates,
      datasets: [
        {
          label: `${historyData.asset_id} Price ($)`,
          data: prices,
          borderColor: mainColor,
          borderWidth: 2,
          backgroundColor: fillColor,
          fill: true,
          pointRadius: dates.length > 50 ? 0 : 2,
          pointHoverRadius: 5,
          tension: 0.15,
          yAxisID: 'y',
        },
        {
          type: 'bar',
          label: 'Volume',
          data: volumes,
          backgroundColor: 'rgba(99, 102, 241, 0.25)',
          borderWidth: 0,
          yAxisID: 'yVol',
        }
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: {
        mode: 'index',
        intersect: false,
      },
      plugins: {
        legend: {
          display: true,
          labels: { color: '#94A3B8', font: { family: 'Outfit', size: 11 } },
        },
        tooltip: {
          backgroundColor: '#0E131F',
          titleColor: '#F8FAFC',
          borderColor: 'rgba(255, 255, 255, 0.1)',
          borderWidth: 1,
          padding: 10,
          callbacks: {
            label: (ctx) => {
              if (ctx.dataset.yAxisID === 'yVol') {
                return `Volume: ${ctx.parsed.y.toLocaleString()}`;
              }
              return `Price: $${ctx.parsed.y.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
            },
          },
        },
      },
      scales: {
        x: {
          grid: { color: 'rgba(255, 255, 255, 0.04)' },
          ticks: { color: '#64748B', font: { family: 'JetBrains Mono', size: 10 }, maxTicksLimit: 10 },
        },
        y: {
          position: 'right',
          grid: { color: 'rgba(255, 255, 255, 0.05)' },
          ticks: {
            color: '#94A3B8',
            font: { family: 'JetBrains Mono', size: 10 },
            callback: (val) => `$${val.toLocaleString()}`,
          },
        },
        yVol: {
          position: 'left',
          grid: { display: false },
          ticks: { display: false },
          max: maxVol * 4.5,
        },
      },
    },
  });

  if (canvasId === 'forecastChart') {
    forecastChartInstance = chart;
  } else if (canvasId === 'modalHistoryChart') {
    modalHistoryChartInstance = chart;
  }
}

/**
 * Updates active Chart.js instances with theme-specific grid, tick, and tooltip colors
 */
function updateChartsTheme(themeId) {
  const isLight = themeId === 'studio-white';
  const gridColor = isLight ? 'rgba(0, 0, 0, 0.07)' : 'rgba(255, 255, 255, 0.05)';
  const tickColor = isLight ? '#000000' : '#CBD5E1';
  const labelColor = isLight ? '#000000' : '#E2E8F0';
  const ttBg = isLight ? '#FFFFFF' : '#0E131F';
  const ttTitle = isLight ? '#000000' : '#FFFFFF';
  const ttBody = isLight ? '#0F172A' : '#E2E8F0';
  const ttBorder = isLight ? 'rgba(0, 0, 0, 0.15)' : 'rgba(255, 255, 255, 0.12)';

  [forecastChartInstance, backtestChartInstance, modalHistoryChartInstance].forEach(chart => {
    if (!chart || !chart.options) return;
    if (chart.options.scales) {
      if (chart.options.scales.x) {
        chart.options.scales.x.grid.color = gridColor;
        chart.options.scales.x.ticks.color = tickColor;
      }
      if (chart.options.scales.y) {
        chart.options.scales.y.grid.color = gridColor;
        chart.options.scales.y.ticks.color = tickColor;
      }
    }
    if (chart.options.plugins) {
      if (chart.options.plugins.legend && chart.options.plugins.legend.labels) {
        chart.options.plugins.legend.labels.color = labelColor;
      }
      if (chart.options.plugins.tooltip) {
        chart.options.plugins.tooltip.backgroundColor = ttBg;
        chart.options.plugins.tooltip.titleColor = ttTitle;
        chart.options.plugins.tooltip.bodyColor = ttBody;
        chart.options.plugins.tooltip.borderColor = ttBorder;
      }
    }
    chart.update();
  });
}

/* =========================================================================
   TradingView-Grade Interactive Market Studio Charting Engine
   ========================================================================= */

let studioMainChartInstance = null;
let studioOscChartInstance = null;

// A price with 6 significant digits and at least 2 decimals: $77,602.30, $157.394, $1.16234 (the trade card's rule;
// EUR_USD used to read $1.16 in the Studio). Negative values (price differences) keep their sign.
function studioFmtPrice(v, withSymbol = true) {
  const x = Number(v);
  if (!Number.isFinite(x)) return '--';
  const ax = Math.abs(x);
  const dec = ax > 0 ? Math.min(8, Math.max(2, 5 - Math.floor(Math.log10(ax)))) : 2;
  const s = ax.toLocaleString('en-US', { minimumFractionDigits: dec, maximumFractionDigits: dec });
  return `${x < 0 ? '-' : ''}${withSymbol ? '$' : ''}${s}`;
}

// Volume in the price file's own units (coins for crypto, shares or contracts otherwise), so no currency sign.
function studioFmtVolume(v) {
  const x = Number(v);
  if (!Number.isFinite(x) || x <= 0) return '0';
  if (x >= 1e9) return `${(x / 1e9).toFixed(2)}B`;
  if (x >= 1e6) return `${(x / 1e6).toFixed(2)}M`;
  if (x >= 1e3) return `${(x / 1e3).toFixed(1)}K`;
  return x.toFixed(x >= 100 ? 0 : 2);
}

// The price-axis range of bars a..b (inclusive) from the per-bar low/high arrays the main chart keeps, with 5% headroom.
function studioPriceRange(lo, hi, a, b, isNorm, scaleMode) {
  let mn = Infinity;
  let mx = -Infinity;
  const isLog = (scaleMode === 'log');
  const isPct = (scaleMode === 'pct');
  for (let i = Math.max(0, a); i <= Math.min(lo.length - 1, b); i++) {
    const vLo = lo[i];
    const vHi = hi[i];
    if (isLog) {
      if (Number.isFinite(vLo) && vLo > 0 && vLo < mn) mn = vLo;
      if (Number.isFinite(vHi) && vHi > 0 && vHi > mx) mx = vHi;
    } else {
      if (Number.isFinite(vLo) && vLo < mn) mn = vLo;
      if (Number.isFinite(vHi) && vHi > mx) mx = vHi;
    }
  }
  if (!isFinite(mn) || !isFinite(mx)) return null;
  if (isLog) {
    if (mx <= mn) {
      return { min: Math.max(1e-9, mn * 0.99), max: mx * 1.01 };
    }
    // 5% headroom measured on the log scale itself, so the highest and lowest bars sit clear of the edges on any
    // range (a linear 5% of $2..$126,000 left the top bars flush against the top edge).
    const k = Math.pow(mx / mn, 0.05);
    return { min: Math.max(1e-9, mn / k), max: mx * k };
  }
  if (mx <= mn) {
    const pad0 = Math.abs(mx) * 0.01 || (isPct ? 0.5 : 0.01);
    mn -= pad0;
    mx += pad0;
  }
  const pad = (mx - mn) * 0.05;
  if (isPct) {
    return { min: mn - pad, max: mx + pad };
  }
  return { min: isNorm ? Math.max(-0.02, mn - pad) : Math.max(0, mn - pad), max: mx + pad };
}

// The auto-fit range of the bars in view (min..max bar index; null = all bars), or null.
function studioAutoPriceRange(chart, min, max) {
  const r = chart && chart.$studioRange;
  if (!r) return null;
  const a = (min === null || min === undefined) ? 0 : Math.floor(min);
  const b = (max === null || max === undefined) ? r.lo.length - 1 : Math.ceil(max);
  const fit = studioPriceRange(r.lo, r.hi, a, b, r.isNorm, r.scaleMode);
  if (!fit) return null;
  if (r.scaleMode === 'log' && fit.min <= 0) fit.min = 1e-6;
  return fit;
}

function studioViewXRange(chart) {
  const xo = (chart && chart.options && chart.options.scales && chart.options.scales.x) || {};
  const ok = (v) => v !== undefined && v !== null;
  return (ok(xo.min) && ok(xo.max)) ? [xo.min, xo.max] : [null, null];
}

// Set the price axis by hand. fixed = true (typed Min / Max, the Auto lock): the range stays put whatever you zoom.
// fixed = false (dragging the chart or the price axis, the wheel over the axis): the range is kept RELATIVE to the
// auto-fit of the bars in view (where it sits and how stretched it is, on the log scale when Log is on), so zooming
// or scrolling in time still shows the graph, moved / stretched the way you set it.
function studioSetManualY(chart, min, max, fixed) {
  if (!chart || !chart.options || !chart.options.scales || !chart.options.scales.y) return;
  if (!Number.isFinite(min) || !Number.isFinite(max) || max <= min) return;
  const isLog = chart.$studioRange && chart.$studioRange.scaleMode === 'log';
  if (isLog && min <= 0) min = Math.max(1e-9, max * 1e-6);
  const m = { min, max, fixed: !!fixed };
  if (!fixed) {
    const [x0, x1] = studioViewXRange(chart);
    const fit = studioAutoPriceRange(chart, x0, x1);
    const t = isLog ? Math.log : (v) => v;
    if (fit && fit.max > fit.min) {
      const A = t(fit.min);
      const S = t(fit.max) - A;
      if (S > 0) m.rel = { lo: (t(min) - A) / S, hi: (t(max) - A) / S };
    }
  }
  chart.$manualYScale = m;
  chart.options.scales.y.min = min;
  chart.options.scales.y.max = max;
}

// TradingView-style auto-scale: fit the price axis to the bars in view (min..max bar index; null = all bars).
// Called by the drawing engine on every zoom / pan, so a zoomed window is not squashed into the whole period's range.
// A range set by hand ($manualYScale) is kept until `resetY` (Auto button, double-click, reset view): a fixed one as
// it is, a dragged one relative to the new auto-fit (studioSetManualY).
function studioFitPriceAxis(chart, min, max, resetY) {
  if (!chart) return;
  if (resetY) chart.$manualYScale = null;
  if (!chart.options || !chart.options.scales || !chart.options.scales.y) return;
  const m = chart.$manualYScale;
  if (m && (m.fixed || !m.rel)) return;
  const fit = studioAutoPriceRange(chart, min, max);
  if (!fit) return;
  if (m && m.rel) {
    const isLog = chart.$studioRange.scaleMode === 'log';
    const t = isLog ? Math.log : (v) => v;
    const inv = isLog ? Math.exp : (v) => v;
    const A = t(fit.min);
    const S = t(fit.max) - A;
    if (S > 0) {
      m.min = inv(A + m.rel.lo * S);
      m.max = inv(A + m.rel.hi * S);
      chart.options.scales.y.min = m.min;
      chart.options.scales.y.max = m.max;
    }
    return;
  }
  chart.options.scales.y.min = fit.min;
  chart.options.scales.y.max = fit.max;
}

/**
 * Compute Heikin Ashi OHLC arrays from input OHLC arrays.
 * HA_Close = (O+H+L+C)/4, HA_Open = (prev_HA_O+prev_HA_C)/2,
 * HA_High = max(H, HA_O, HA_C), HA_Low = min(L, HA_O, HA_C).
 */
function computeHeikinAshi(opens, highs, lows, closes) {
  const n = closes ? closes.length : 0;
  const haOpen = new Array(n).fill(null);
  const haHigh = new Array(n).fill(null);
  const haLow = new Array(n).fill(null);
  const haClose = new Array(n).fill(null);
  let prevHaO = null;
  let prevHaC = null;
  for (let i = 0; i < n; i++) {
    const c = closes[i];
    if (c === null || c === undefined || !Number.isFinite(c)) continue;
    const o = (opens && opens[i] !== null && opens[i] !== undefined && Number.isFinite(opens[i])) ? opens[i] : c;
    const h = (highs && highs[i] !== null && highs[i] !== undefined && Number.isFinite(highs[i])) ? highs[i] : Math.max(o, c);
    const l = (lows && lows[i] !== null && lows[i] !== undefined && Number.isFinite(lows[i])) ? lows[i] : Math.min(o, c);
    const hc = (o + h + l + c) / 4;
    const ho = (prevHaO !== null && prevHaC !== null) ? (prevHaO + prevHaC) / 2 : (o + c) / 2;
    const hh = Math.max(h, ho, hc);
    const hl = Math.min(l, ho, hc);
    haOpen[i] = ho;
    haHigh[i] = hh;
    haLow[i] = hl;
    haClose[i] = hc;
    prevHaO = ho;
    prevHaC = hc;
  }
  return { open: haOpen, high: haHigh, low: haLow, close: haClose };
}

window.studioFmtPrice = studioFmtPrice;
window.studioFmtVolume = studioFmtVolume;
window.studioFitPriceAxis = studioFitPriceAxis;
window.studioSetManualY = studioSetManualY;
window.computeHeikinAshi = computeHeikinAshi;

function calculateEMA(prices, period) {
  if (!prices || prices.length === 0) return [];
  const k = 2 / (period + 1);
  const ema = new Array(prices.length).fill(null);
  let prevEma = null;

  for (let i = 0; i < prices.length; i++) {
    const p = prices[i];
    if (p === null || p === undefined || isNaN(p)) {
      ema[i] = prevEma;
      continue;
    }
    if (prevEma === null) {
      prevEma = p;
    } else {
      prevEma = p * k + prevEma * (1 - k);
    }
    ema[i] = prevEma;
  }
  return ema;
}

function calculateSMA(prices, period) {
  if (!prices || prices.length === 0) return [];
  const sma = new Array(prices.length).fill(null);
  let sum = 0;
  let count = 0;
  for (let i = 0; i < prices.length; i++) {
    const p = prices[i];
    if (p !== null && p !== undefined && !isNaN(p)) {
      sum += p;
      count++;
      if (count > period) {
        sum -= prices[i - period];
        count = period;
      }
      sma[i] = sum / count;
    } else {
      sma[i] = null;
    }
  }
  return sma;
}

function renderStudioMainChart(data, layerConfig = {}) {
  const canvas = document.getElementById('studioMainChart');
  if (!canvas || !data || !data.ohlcv) return;

  const existingMain = (typeof Chart !== 'undefined' && Chart.getChart) ? Chart.getChart(canvas) : null;
  if (existingMain) {
    existingMain.destroy();
  }
  const scaleMode = layerConfig.scaleMode || 'price';
  // A price range the user set by hand (dragging the chart or the price axis) survives a redraw of the same asset on
  // the same scale: adding an indicator or loading more history must not snap the axis back to auto.
  const yKey = `${(window.StudioState && window.StudioState.selectedAsset) || ''}|${scaleMode}`;
  const prevManualY = (studioMainChartInstance && studioMainChartInstance.$manualYScale
    && studioMainChartInstance.$yKey === yKey && typeof studioMainChartInstance.$manualYScale === 'object')
    ? { ...studioMainChartInstance.$manualYScale, rel: studioMainChartInstance.$manualYScale.rel ? { ...studioMainChartInstance.$manualYScale.rel } : undefined } : null;
  if (studioMainChartInstance) {
    studioMainChartInstance.destroy();
    studioMainChartInstance = null;
  }

  const isNorm = (scaleMode === 'norm');
  const isLog = (scaleMode === 'log');
  const isPct = (scaleMode === 'pct');
  const maxPrice = data.max_price || 1.0;
  const histDates = data.dates || [];

  // Extract full OHLC historical series
  const rawOpen = data.ohlcv.open || data.ohlcv.close || [];
  const rawHigh = data.ohlcv.high || data.ohlcv.close || [];
  const rawLow = data.ohlcv.low || data.ohlcv.close || [];
  const rawClose = data.ohlcv.close || [];

  let basePrice = 1.0;
  if (isPct) {
    const firstValid = rawClose.find(p => p !== null && p !== undefined && typeof p === 'number' && Number.isFinite(p) && p !== 0);
    basePrice = (firstValid !== undefined) ? firstValid : 1.0;
  }
  const toPct = (p) => (p !== null && p !== undefined && typeof p === 'number' && Number.isFinite(p)
    ? ((p / basePrice) - 1) * 100
    : null);
  const fmtPct = (v) => {
    const x = Number(v);
    if (!Number.isFinite(x)) return '--';
    const clean = Math.abs(x) < 1e-9 ? 0 : x;
    return `${clean >= 0 ? '+' : ''}${clean.toFixed(2)}%`;
  };

  const histOpen = isNorm ? rawOpen.map(p => (p !== null ? p / maxPrice : null)) : (isPct ? rawOpen.map(toPct) : rawOpen);
  const histHigh = isNorm ? rawHigh.map(p => (p !== null ? p / maxPrice : null)) : (isPct ? rawHigh.map(toPct) : rawHigh);
  const histLow = isNorm ? rawLow.map(p => (p !== null ? p / maxPrice : null)) : (isPct ? rawLow.map(toPct) : rawLow);
  const histClose = isNorm
    ? (data.ohlcv_norm?.close || rawClose.map(p => (p !== null ? p / maxPrice : null)))
    : (isPct ? rawClose.map(toPct) : rawClose);

  const nHist = histDates.length;
  if (nHist === 0) return;

  const chartType = layerConfig.chartType || 'candlestick';
  const isHeikinAshi = (chartType === 'heikin_ashi');
  const isHollowCandles = (chartType === 'hollow_candles');
  const isOhlcBars = (chartType === 'ohlc_bars');
  const isBaseline = (chartType === 'baseline');
  const isLine = (chartType === 'line');
  const isStepLine = (chartType === 'step_line');
  const isColumns = (chartType === 'columns');
  const isHighLow = (chartType === 'high_low');
  const isCandle = (!isLine && !isBaseline && !isOhlcBars && !isStepLine && !isColumns && !isHighLow);
  const fwd = data.forecast;
  const hasCone = !!(layerConfig.cone || (layerConfig.activeIndicators && layerConfig.activeIndicators.some(i => i.id === 'pred_cone' && i.visible !== false)));
  const hasP50 = !!(layerConfig.p50 || (layerConfig.activeIndicators && layerConfig.activeIndicators.some(i => i.id === 'pred_p50' && i.visible !== false)));
  const hasAllAnalogs = !!(layerConfig.analogs || (layerConfig.activeIndicators && layerConfig.activeIndicators.some(i => i.id === 'pred_analogs' && i.visible !== false)));
  
  const highlightedRank = (layerConfig.highlightedAnalogRank !== null && layerConfig.highlightedAnalogRank !== undefined) 
    ? parseInt(layerConfig.highlightedAnalogRank, 10) : null;
  
  const activeAnalogIds = new Set();
  if (layerConfig.activeIndicators) {
    layerConfig.activeIndicators.forEach(ind => {
      if (ind.id && ind.id.startsWith('analog_') && ind.visible !== false) {
        const r = parseInt(ind.id.replace('analog_', ''), 10);
        if (!isNaN(r)) activeAnalogIds.add(r);
      }
    });
  }

  const hasAnyAnalogToPlot = hasAllAnalogs || highlightedRank !== null || activeAnalogIds.size > 0;
  const includeForecast = fwd && (hasCone || hasP50 || hasAnyAnalogToPlot);

  // Combine dates for history + 21 forward forecast days + future breathing room padding
  let allLabels = [...histDates];
  let nFwd = 0;
  let nPad = 0;
  if (includeForecast && fwd.forward_dates) {
    nFwd = fwd.forward_dates.length;
    allLabels = [...histDates, ...fwd.forward_dates];
    // Add 4 future whitespace bars so Day 21 terminal point does not slam into the right price axis
    nPad = 4;
    for (let p = 0; p < nPad; p++) {
      allLabels.push('');
    }
  }

  const totalLen = allLabels.length;

  // X-axis label of bar idx: the date, tagged [Now] on the last real bar and (+nD) on forecast bars.
  const xTickLabel = (idx) => {
    if (idx < 0 || idx >= allLabels.length) return '';
    const dt = allLabels[idx];
    if (!dt) return '';
    if (includeForecast) {
      if (idx === nHist - 1) return `${dt} [Now]`;
      if (idx >= nHist && idx < nHist + nFwd) return `${dt} (+${idx - nHist + 1}D)`;
    }
    return dt;
  };

  // Helper to pad array for historical portion with strict temporal alignment
  const padHist = (arr) => {
    const res = new Array(totalLen).fill(null);
    if (!arr || !Array.isArray(arr) || arr.length === 0) return res;
    if (arr.length === nHist) {
      for (let i = 0; i < nHist; i++) {
        res[i] = (arr[i] !== undefined && arr[i] !== null && !isNaN(arr[i])) ? arr[i] : null;
      }
    } else if (arr.length < nHist) {
      // Right-align so the most recent data points match the latest price bars
      const offset = nHist - arr.length;
      for (let i = 0; i < arr.length; i++) {
        res[offset + i] = (arr[i] !== undefined && arr[i] !== null && !isNaN(arr[i])) ? arr[i] : null;
      }
    } else {
      // arr.length > nHist: take the most recent nHist items
      const offset = arr.length - nHist;
      for (let i = 0; i < nHist; i++) {
        res[i] = (arr[offset + i] !== undefined && arr[offset + i] !== null && !isNaN(arr[offset + i])) ? arr[offset + i] : null;
      }
    }
    return res;
  };

  const datasets = [];
  const ind = data.indicators || {};

  const candleSeries = isHeikinAshi
    ? computeHeikinAshi(histOpen, histHigh, histLow, histClose)
    : { open: histOpen, high: histHigh, low: histLow, close: histClose };

  const firstValidClose = histClose.find(v => v !== null && v !== undefined && Number.isFinite(v));
  const hasExplicitBaseline = (
    layerConfig.baselinePrice !== undefined &&
    layerConfig.baselinePrice !== null &&
    layerConfig.baselinePrice !== '' &&
    Number.isFinite(Number(layerConfig.baselinePrice))
  );
  const staticBaselineVal = hasExplicitBaseline
    ? Number(layerConfig.baselinePrice)
    : (firstValidClose !== undefined ? firstValidClose : 0);
  const getBaselineValue = (chart) => {
    if (hasExplicitBaseline) return staticBaselineVal;
    if (chart && chart.scales && chart.scales.x) {
      const minIdx = Math.max(0, Math.floor(chart.scales.x.min ?? 0));
      for (let i = minIdx; i < nHist; i++) {
        if (histClose[i] !== null && histClose[i] !== undefined && Number.isFinite(histClose[i])) {
          return histClose[i];
        }
      }
    }
    return staticBaselineVal;
  };

  // 1. Base Price: Candlesticks, Heikin Ashi, Hollow Candles, OHLC Bars, Baseline, or Continuous Line
  if (isCandle) {
    const candleData = new Array(totalLen).fill(null);
    const candleBgColors = new Array(totalLen).fill('rgba(0, 230, 118, 0.85)');
    const candleBorderColors = new Array(totalLen).fill('#00E676');

    for (let i = 0; i < nHist; i++) {
      const o = candleSeries.open[i];
      const c = candleSeries.close[i];
      const h = candleSeries.high[i];
      const l = candleSeries.low[i];
      if (o !== null && o !== undefined && c !== null && c !== undefined) {
        const isBull = (c >= o);
        let bMin = Math.min(o, c);
        let bMax = Math.max(o, c);
        if (bMin === bMax) {
          const span = (h !== null && l !== null && h > l)
            ? (h - l) * 0.04
            : (isNorm ? 0.001 : (isPct ? 0.05 : Math.max(0.1, Math.abs(c) * 0.0005)));
          bMax = bMin + span;
        }
        candleData[i] = [bMin, bMax];
        if (isHollowCandles) {
          candleBgColors[i] = isBull ? 'transparent' : 'rgba(255, 23, 68, 0.85)';
        } else {
          candleBgColors[i] = isBull ? 'rgba(0, 230, 118, 0.85)' : 'rgba(255, 23, 68, 0.85)';
        }
        candleBorderColors[i] = isBull ? '#00E676' : '#FF1744';
      }
    }

    const candleLabel = isHeikinAshi
      ? `${data.asset_id} Heikin Ashi`
      : (isHollowCandles ? `${data.asset_id} Hollow Candles` : `${data.asset_id} ${isNorm ? 'Normalized Candlesticks' : (isPct ? 'Candlesticks (%)' : 'Candlesticks (OHLC)')}`);

    datasets.push({
      type: 'bar',
      label: candleLabel,
      data: candleData,
      backgroundColor: candleBgColors,
      borderColor: candleBorderColors,
      borderWidth: isHollowCandles ? 1.5 : 1,
      borderSkipped: false,
      barPercentage: 0.75,
      categoryPercentage: 0.9,
      isCandlestick: true,
      isHeikinAshi: isHeikinAshi,
      isHollowCandle: isHollowCandles,
      ohlcData: candleSeries,
      order: 4,
    });
  } else if (isOhlcBars) {
    const ohlcRangeData = new Array(totalLen).fill(null);
    for (let i = 0; i < nHist; i++) {
      const h = histHigh[i];
      const l = histLow[i];
      const o = histOpen[i];
      const c = histClose[i];
      if (c !== null && c !== undefined) {
        let bMin = (l !== null && l !== undefined) ? l : Math.min(o ?? c, c);
        let bMax = (h !== null && h !== undefined) ? h : Math.max(o ?? c, c);
        if (bMin === bMax) {
          bMax = bMin + (isNorm ? 0.001 : (isPct ? 0.05 : Math.max(0.1, Math.abs(c) * 0.0005)));
        }
        ohlcRangeData[i] = [bMin, bMax];
      }
    }
    datasets.push({
      type: 'bar',
      label: `${data.asset_id} OHLC Bars`,
      data: ohlcRangeData,
      backgroundColor: 'transparent',
      borderColor: 'transparent',
      borderWidth: 0,
      barPercentage: 0.75,
      categoryPercentage: 0.9,
      isOhlcBar: true,
      ohlcData: { open: histOpen, high: histHigh, low: histLow, close: histClose },
      order: 4,
    });
  } else if (isBaseline) {
    const priceData = padHist(histClose);
    datasets.push({
      type: 'line',
      label: `${data.asset_id} ${isNorm ? 'Normalized Baseline' : (isPct ? 'Baseline (%)' : 'Baseline ($)')}`,
      data: priceData,
      isBaseline: true,
      baselineValue: staticBaselineVal,
      borderColor: (context) => {
        const chart = context.chart;
        const { ctx: c, chartArea, scales } = chart || {};
        if (!chartArea || !scales || !scales.y || !c || typeof c.createLinearGradient !== 'function') return '#00E676';
        const bl = getBaselineValue(chart);
        const yBl = scales.y.getPixelForValue(bl);
        const h = chartArea.bottom - chartArea.top;
        if (!(h > 0) || !Number.isFinite(yBl)) return '#00E676';
        const ratio = Math.max(0, Math.min(1, (yBl - chartArea.top) / h));
        const grad = c.createLinearGradient(0, chartArea.top, 0, chartArea.bottom);
        grad.addColorStop(0, '#00E676');
        grad.addColorStop(ratio, '#00E676');
        grad.addColorStop(ratio, '#FF1744');
        grad.addColorStop(1, '#FF1744');
        return grad;
      },
      borderWidth: 2.2,
      backgroundColor: (context) => {
        const chart = context.chart;
        const { ctx: c, chartArea, scales } = chart || {};
        if (!chartArea || !scales || !scales.y || !c || typeof c.createLinearGradient !== 'function') return 'transparent';
        const bl = getBaselineValue(chart);
        const yBl = scales.y.getPixelForValue(bl);
        const h = chartArea.bottom - chartArea.top;
        if (!(h > 0) || !Number.isFinite(yBl)) return 'transparent';
        const ratio = Math.max(0, Math.min(1, (yBl - chartArea.top) / h));
        const grad = c.createLinearGradient(0, chartArea.top, 0, chartArea.bottom);
        grad.addColorStop(0, 'rgba(0, 230, 118, 0.24)');
        grad.addColorStop(ratio, 'rgba(0, 230, 118, 0.03)');
        grad.addColorStop(ratio, 'rgba(255, 23, 68, 0.03)');
        grad.addColorStop(1, 'rgba(255, 23, 68, 0.24)');
        return grad;
      },
      fill: { value: staticBaselineVal },
      pointRadius: (ctx) => (ctx.dataIndex === nHist - 1 ? 5 : 0),
      pointBackgroundColor: '#FFFFFF',
      pointBorderColor: (ctx) => {
        const v = ctx.raw;
        const bl = getBaselineValue(ctx.chart);
        return (v !== null && v !== undefined && v >= bl) ? '#00E676' : '#FF1744';
      },
      pointBorderWidth: 2,
      pointHoverRadius: 6,
      tension: 0.15,
      order: 5,
    });
  } else if (isStepLine) {
    datasets.push({
      type: 'line',
      label: `${data.asset_id} Close (step)`,
      data: padHist(histClose),
      borderColor: '#38BDF8',
      borderWidth: 1.8,
      stepped: 'middle',
      fill: false,
      pointRadius: 0,
      pointHoverRadius: 4,
      order: 5,
    });
  } else if (isColumns) {
    // One column per bar, up to the close, green when the close rose from the previous close
    const colData = padHist(histClose);
    datasets.push({
      type: 'bar',
      label: `${data.asset_id} Close (columns)`,
      data: colData,
      backgroundColor: colData.map((v, i) => {
        if (v === null || v === undefined) return 'transparent';
        const p = i > 0 ? colData[i - 1] : null;
        return (p === null || p === undefined || v >= p) ? 'rgba(0, 230, 118, 0.55)' : 'rgba(255, 23, 68, 0.55)';
      }),
      borderWidth: 0,
      barPercentage: 0.8,
      categoryPercentage: 0.95,
      order: 5,
    });
  } else if (isHighLow) {
    // A thin bar from the low to the high of each bar (no open / close marks)
    const hlData = new Array(totalLen).fill(null);
    for (let i = 0; i < nHist; i++) {
      const h = histHigh[i];
      const l = histLow[i];
      const c = histClose[i];
      if (c === null || c === undefined) continue;
      let lo = (l !== null && l !== undefined) ? l : c;
      let hi = (h !== null && h !== undefined) ? h : c;
      if (lo === hi) hi = lo + (isNorm ? 0.001 : (isPct ? 0.05 : Math.max(0.1, Math.abs(c) * 0.0005)));
      hlData[i] = [lo, hi];
    }
    datasets.push({
      type: 'bar',
      label: `${data.asset_id} High-Low`,
      data: hlData,
      backgroundColor: hlData.map((v, i) => {
        if (!v) return 'transparent';
        const o = histOpen[i];
        const c = histClose[i];
        return (o === null || o === undefined || c >= o) ? '#26A69A' : '#EF5350';
      }),
      borderWidth: 0,
      barPercentage: 0.35,
      categoryPercentage: 0.9,
      isOhlcBar: true,
      order: 4,
    });
  } else {
    const priceData = padHist(histClose);
    const isUp = (rawClose[rawClose.length - 1] >= rawClose[0]);
    const baseColor = isUp ? '#00E676' : '#FF1744';

    datasets.push({
      type: 'line',
      label: `${data.asset_id} ${isNorm ? 'Normalized Price (P/max)' : (isPct ? 'Price Return (%)' : 'Close Price ($)')}`,
      data: priceData,
      borderColor: baseColor,
      borderWidth: 2.2,
      backgroundColor: (context) => {
        const chart = context.chart;
        const { ctx, chartArea } = chart;
        if (!chartArea) return 'transparent';
        const gradient = ctx.createLinearGradient(0, chartArea.top, 0, chartArea.bottom);
        gradient.addColorStop(0, isUp ? 'rgba(0, 230, 118, 0.22)' : 'rgba(255, 23, 68, 0.22)');
        gradient.addColorStop(1, 'rgba(0, 0, 0, 0)');
        return gradient;
      },
      fill: true,
      pointRadius: (ctx) => (ctx.dataIndex === nHist - 1 ? 5 : 0),
      pointBackgroundColor: '#FFFFFF',
      pointBorderColor: baseColor,
      pointBorderWidth: 2,
      pointHoverRadius: 6,
      tension: 0.15,
      order: 5,
    });
  }

  // 2. Dynamic Indicators & Overlays Engine
  // Supports all 222+ make_inputs.m features, trend overlays, and moving averages
  const normAxisId = isNorm ? 'y' : 'yNorm';
  const activeList = layerConfig.activeIndicators || [];

  // Closes for the built-in EMA / SMA / BB lines: the warm-up history before the window (data.history, joined by
  // window.StudioWarmHistory) + the window, in the chart's scale; offset = where the window starts in it.
  const warmClose = (() => {
    const W = (typeof window !== 'undefined') ? window.StudioWarmHistory : null;
    const warm = W ? W.get(data) : null;
    if (!warm) return { close: histClose, offset: 0 };
    const tf = (v) => {
      if (v === null || v === undefined || !Number.isFinite(v)) return null;
      if (isNorm) return v / maxPrice;
      if (isPct) return toPct(v);
      return v;
    };
    return { close: warm.ohlcv.close.map(tf), offset: warm.offset };
  })();

  activeList.forEach((indObj, idx) => {
    if (!indObj || indObj.visible === false) return;
    // CRITICAL: If assigned to Subplot, skip plotting on the main chart
    if (indObj.panel === 'subplot') return;
    const key = indObj.id;
    if (!key || key === 'pred_cone' || key === 'pred_p50' || key === 'pred_analogs') return;

    // A. Bollinger Bands overlay
    if (key === 'bb21') {
      const bbColor = indObj.color || 'rgba(0, 230, 118, 0.45)';
      // computed on the warm-up history + window, so the bands are settled on the first visible bar
      const wc = warmClose.close;
      const bbSma = calculateSMA(wc, 21);
      const fullUp = new Array(wc.length).fill(null);
      const fullLow = new Array(wc.length).fill(null);
      for (let i = 0; i < wc.length; i++) {
        if (bbSma[i] === null) continue;
        const start = Math.max(0, i - 20);
        const slice = wc.slice(start, i + 1).filter(v => v !== null && !isNaN(v));
        if (!slice.length) continue;
        const mean = bbSma[i];
        const variance = slice.reduce((acc, v) => acc + Math.pow(v - mean, 2), 0) / slice.length;
        const std = Math.sqrt(variance);
        fullUp[i] = mean + 2.0 * std;
        fullLow[i] = mean - 2.0 * std;
      }
      const bbUp = padHist(fullUp.slice(warmClose.offset));
      const bbLow = padHist(fullLow.slice(warmClose.offset));
      datasets.push({
        label: 'BB Upper (21, 2)',
        indicatorId: 'bb21',
        data: bbUp,
        borderColor: bbColor,
        borderWidth: 1.2,
        borderDash: [4, 4],
        pointRadius: 0,
        fill: '+1',
        backgroundColor: 'rgba(0, 230, 118, 0.04)',
        tension: 0.2,
        order: 15,
      });
      datasets.push({
        label: 'BB Lower (21, 2)',
        indicatorId: 'bb21',
        data: bbLow,
        borderColor: bbColor,
        borderWidth: 1.2,
        borderDash: [4, 4],
        pointRadius: 0,
        fill: false,
        tension: 0.2,
        order: 16,
      });
      return;
    }

    // B. Price-scale Moving Averages (EMA 21/55/89/233, SMA 21/89)
    // Compute directly from actual price data to guarantee mathematical precision and eliminate any outlier scale blowups
    if (key === 'ema21' || key === 'ema55' || key === 'ema89' || key === 'ema233' || key === 'sma89' || key === 'sma21') {
      let plotArr = null;
      const wc = warmClose.close; // warm-up history + window
      if (key === 'ema21') plotArr = calculateEMA(wc, 21);
      else if (key === 'ema55') plotArr = calculateEMA(wc, 55);
      else if (key === 'ema89') plotArr = calculateEMA(wc, 89);
      else if (key === 'ema233') plotArr = calculateEMA(wc, 233);
      else if (key === 'sma21') plotArr = calculateSMA(wc, 21);
      else if (key === 'sma89') plotArr = calculateSMA(wc, 89);
      if (plotArr) plotArr = plotArr.slice(warmClose.offset);

      if (plotArr) {
        datasets.push({
          label: indObj.name || key.toUpperCase(),
          indicatorId: key,
          data: padHist(plotArr),
          borderColor: indObj.color || '#fbbf24',
          borderWidth: 1.8,
          pointRadius: 0,
          fill: false,
          tension: 0.15,
          order: 12 + idx,
        });
      }
      return;
    }

    // C. Pure Asset Trading Volume (Overlay on Main Chart)
    if (key === 'asset_volume') {
      const vol = (data.ohlcv && data.ohlcv.volume) || [];
      const close = (data.ohlcv && data.ohlcv.close) || histClose || [];
      const open = (data.ohlcv && data.ohlcv.open) || histOpen || close;
      const volColors = vol.map((v, i) => (close[i] >= open[i] ? 'rgba(0, 230, 118, 0.38)' : 'rgba(255, 23, 68, 0.38)'));
      const volBorders = vol.map((v, i) => (close[i] >= open[i] ? '#00E676' : '#FF1744'));

      datasets.push({
        type: 'bar',
        label: `${data.asset_id || ''} Volume`,
        indicatorId: 'asset_volume',
        data: padHist(vol),
        backgroundColor: volColors,
        borderColor: volBorders,
        borderWidth: 0,
        barPercentage: 1.0,
        categoryPercentage: 1.0,
        minBarLength: 2,
        yAxisID: 'yVolMain',
        order: 25,
      });
      return;
    }

    // D. All make_inputs.m Features (over 200 indicators!)
    // Look up series in ind by exact key or lowercase or uppercase
    const series = ind[key] || ind[key.toLowerCase()] || ind[key.toUpperCase()];
    if (series && Array.isArray(series)) {
      const isNormScale = (layerConfig.indicatorScaleMode !== 'raw');
      let mappedData = series;

      if (isNormScale) {
        // Dynamic min-max scaling to [0, 1] over visible slice:
        // Guarantees all 200+ features produce vivid, full-height waves without clipping
        const validVals = series.filter(v => v !== null && v !== undefined && !isNaN(v));
        if (validVals.length > 0) {
          const minV = Math.min(...validVals);
          const maxV = Math.max(...validVals);
          const rangeV = maxV - minV;
          if (rangeV > 1e-7) {
            mappedData = series.map(v => (v !== null && v !== undefined) ? (v - minV) / rangeV : null);
          } else {
            mappedData = series.map(v => (v !== null && v !== undefined) ? 0.5 : null);
          }
        }
      }

      datasets.push({
        label: indObj.name || key,
        indicatorId: key,
        data: padHist(mappedData),
        rawData: padHist(series),
        isNormalizedScale: isNormScale,
        yAxisID: normAxisId,
        borderColor: indObj.color || '#38bdf8',
        borderWidth: 1.8,
        pointRadius: 0,
        fill: false,
        tension: 0.15,
        order: 8,
        isIndicator: true,
      });
    }
  });

  // Backward compatibility for legacy boolean flags if activeList is empty
  if (activeList.length === 0) {
    if (layerConfig.rsi14 && ind.rsi_norm_14) {
      datasets.push({ label: 'RSI_norm_14 (make_inputs)', data: padHist(ind.rsi_norm_14), yAxisID: normAxisId, borderColor: '#38bdf8', borderWidth: 1.8, borderDash: [4, 2], pointRadius: 0, fill: false, tension: 0.15, order: 8, isIndicator: true });
    }
    if (layerConfig.macroYearly && ind.macro_yearly) {
      datasets.push({ label: 'Macro_Yearly (365d pos)', data: padHist(ind.macro_yearly), yAxisID: normAxisId, borderColor: '#fbbf24', borderWidth: 1.8, pointRadius: 0, fill: false, tension: 0.15, order: 9, isIndicator: true });
    }
    if (layerConfig.ema21 && (ind.ema21 || ind.ema21_norm)) {
      const emaSrc = isNorm ? ind.ema21_norm : (isPct && ind.ema21 ? ind.ema21.map(toPct) : ind.ema21);
      datasets.push({ label: 'EMA 21', data: padHist(emaSrc), borderColor: '#00e5ff', borderWidth: 1.6, pointRadius: 0, fill: false, tension: 0.15, order: 11 });
    }
  }

  // 3. Forward 21-Day Forecast Cone & Historical Analogs
  if (includeForecast && fwd) {
    const lastPoint = histClose[nHist - 1];

    const buildFwdSeries = (fwdArr) => {
      const res = new Array(totalLen).fill(null);
      if (!fwdArr || fwdArr.length === 0) return res;
      res[nHist - 1] = lastPoint;
      for (let i = 0; i < nFwd; i++) {
        res[nHist + i] = fwdArr[i] !== undefined ? fwdArr[i] : null;
      }
      return res;
    };

    const mapFwd = (rawArr, normArr) => {
      if (isNorm) return normArr || (rawArr || []).map(v => (v !== null ? v / maxPrice : null));
      if (isPct) return (rawArr || []).map(toPct);
      return rawArr;
    };

    const p5Series = mapFwd(fwd.p5, fwd.p5_norm);
    const p25Series = mapFwd(fwd.p25, fwd.p25_norm);
    const p50Series = mapFwd(fwd.p50, fwd.p50_norm);
    const p75Series = mapFwd(fwd.p75, fwd.p75_norm);
    const p95Series = mapFwd(fwd.p95, fwd.p95_norm);

    if (hasCone) {
      datasets.push({
        label: '90% Upper Tail (P95)',
        data: buildFwdSeries(p95Series),
        borderColor: '#EF4444',
        borderWidth: 1.8,
        borderDash: [5, 4],
        pointRadius: 0,
        fill: false,
        backgroundColor: 'transparent',
        tension: 0.25,
        order: 2,
      });

      datasets.push({
        label: '90% Lower Tail (P5)',
        data: buildFwdSeries(p5Series),
        borderColor: '#EF4444',
        borderWidth: 1.8,
        borderDash: [5, 4],
        pointRadius: 0,
        fill: false,
        backgroundColor: 'transparent',
        tension: 0.25,
        order: 3,
      });

      datasets.push({
        label: '50% Core Upper (P75)',
        data: buildFwdSeries(p75Series),
        borderColor: '#10B981',
        borderWidth: 1.8,
        pointRadius: 0,
        fill: false,
        backgroundColor: 'transparent',
        tension: 0.25,
        order: 2,
      });

      datasets.push({
        label: '50% Core Lower (P25)',
        data: buildFwdSeries(p25Series),
        borderColor: '#10B981',
        borderWidth: 1.8,
        pointRadius: 0,
        fill: false,
        backgroundColor: 'transparent',
        tension: 0.25,
        order: 3,
      });
    }

    if (hasP50 && p50Series) {
      const p50Obj = activeList.find(i => i.id === 'pred_p50');
      const p50Color = p50Obj?.color || '#00F0FF';
      datasets.push({
        label: 'Median Target (P50)',
        indicatorId: 'pred_p50',
        data: buildFwdSeries(p50Series),
        borderColor: p50Color,
        borderWidth: 2.8,
        pointRadius: (ctx) => (ctx.dataIndex === totalLen - 1 ? 5 : 0),
        pointBackgroundColor: p50Color,
        pointBorderColor: '#0E131F',
        pointBorderWidth: 2,
        fill: false,
        tension: 0.2,
        order: 1,
      });
    }

    if (hasAnyAnalogToPlot && Array.isArray(fwd.analogs) && fwd.analogs.length > 0) {
      fwd.analogs.forEach((an, idx) => {
        const rank = an.id || an.rank || (idx + 1);
        const isHighlighted = (highlightedRank === rank);
        const isIndividuallyActive = activeAnalogIds.has(rank);
        
        // Plot if specifically highlighted, or individually active, or all analogs enabled
        const shouldPlot = isHighlighted || isIndividuallyActive || hasAllAnalogs;
        if (!shouldPlot) return;

        // Custom color from indicator tag, stored color, or neon palette
        const indTag = (layerConfig.activeIndicators || []).find(i => i.id === `analog_${rank}` || (hasAllAnalogs && i.id === 'pred_analogs'));
        const defaultColorObj = ANALOG_OVERLAY_COLORS[(rank - 1) % ANALOG_OVERLAY_COLORS.length] || { border: '#00F0FF' };
        const color = indTag?.color || defaultColorObj.border;

        const sim = (an.similarity > 1 ? an.similarity : an.similarity * 100).toFixed(1);
        const matchDt = an.match_date || an.date || 'Historical';
        const termRet = an.terminal_return_pct !== undefined ? an.terminal_return_pct : 0;
        const retSign = termRet >= 0 ? '+' : '';

        let analogFwdPrices = [];
        if (isNorm && Array.isArray(an.trajectory_norm) && an.trajectory_norm.length > 0) {
          analogFwdPrices = an.trajectory_norm;
        } else if (Array.isArray(an.trajectory) && an.trajectory.length > 0) {
          analogFwdPrices = isNorm
            ? an.trajectory.map(v => (v !== null ? v / maxPrice : null))
            : (isPct ? an.trajectory.map(toPct) : an.trajectory);
        } else if (Array.isArray(an.trajectory_returns) && an.trajectory_returns.length > 1) {
          const rawAnchor = rawClose[nHist - 1];
          const rawTraj = an.trajectory_returns.slice(1, 22).map(r => rawAnchor * (1.0 + r / 100.0));
          analogFwdPrices = isNorm
            ? rawTraj.map(v => v / maxPrice)
            : (isPct ? rawTraj.map(toPct) : rawTraj);
        }

        datasets.push({
          label: `Analog #${rank} (${matchDt} | ${sim}% Match | ${retSign}${termRet}%)`,
          indicatorId: `analog_${rank}`,
          data: buildFwdSeries(analogFwdPrices),
          borderColor: color,
          borderWidth: isHighlighted ? 3.5 : 2.0,
          borderDash: isHighlighted ? [] : [6, 4],
          pointRadius: isHighlighted ? 3.5 : 0,
          pointHoverRadius: 6,
          pointBackgroundColor: color,
          pointBorderColor: '#0E131F',
          pointBorderWidth: 1.5,
          fill: false,
          tension: 0.25,
          order: isHighlighted ? 0 : (isIndividuallyActive ? 1 : 4),
        });
      });
    }
  }

  // 4. External Dataset Hooks (window.StudioDatasetHooks)
  if (typeof window !== 'undefined' && Array.isArray(window.StudioDatasetHooks)) {
    const hookHelpers = {
      totalLen,
      nHist,
      nFwd,
      histDates,
      allLabels,
      histOpen,
      histHigh,
      histLow,
      histClose,
      isNorm,
      maxPrice,
      padHist,
      calculateEMA,
      calculateSMA,
      scaleMode,
      isLog,
      isPct,
      basePrice,
    };
    window.StudioDatasetHooks.forEach(hook => {
      if (typeof hook === 'function') {
        try {
          hook(data, layerConfig, datasets, hookHelpers);
        } catch (err) {
          console.warn('StudioDatasetHooks error:', err);
        }
      }
    });
  }

  // Candlestick High/Low Wicks Custom Plugin (supports standard, Heikin Ashi, and Hollow Candles)
  const candlestickWicksPlugin = {
    id: 'candlestickWicks',
    afterDatasetDraw(chart, args) {
      const dataset = chart.data.datasets[args.index];
      if (!dataset || !dataset.isCandlestick) return;
      const meta = chart.getDatasetMeta(args.index);
      if (!meta || !meta.data) return;

      const { ctx, chartArea, scales: { y } } = chart;
      if (!chartArea || !y) return;

      const ohlc = dataset.ohlcData || { open: histOpen, high: histHigh, low: histLow, close: histClose };
      const oArr = ohlc.open || histOpen;
      const hArr = ohlc.high || histHigh;
      const lArr = ohlc.low || histLow;
      const cArr = ohlc.close || histClose;

      ctx.save();
      ctx.beginPath();
      ctx.rect(chartArea.left, chartArea.top, chartArea.width, chartArea.height);
      ctx.clip();
      ctx.lineWidth = 1.2;

      const count = Math.min(nHist, meta.data.length);
      for (let i = 0; i < count; i++) {
        const h = hArr[i];
        const l = lArr[i];
        const o = oArr[i];
        const c = cArr[i];
        if (h === null || l === null || h === undefined || l === undefined) continue;

        const bar = meta.data[i];
        if (!bar) continue;

        const xPos = bar.x;
        if (xPos < chartArea.left - 20 || xPos > chartArea.right + 20) continue;

        const yHigh = y.getPixelForValue(h);
        const yLow = y.getPixelForValue(l);

        const isBull = (c >= o);
        ctx.strokeStyle = isBull ? '#00E676' : '#FF1744';
        ctx.beginPath();
        if (dataset.isHollowCandle && isBull) {
          const yOpen = y.getPixelForValue(o);
          const yClose = y.getPixelForValue(c);
          const yBodyTop = Math.min(yOpen, yClose);
          const yBodyBot = Math.max(yOpen, yClose);
          if (yHigh < yBodyTop) {
            ctx.moveTo(xPos, yHigh);
            ctx.lineTo(xPos, yBodyTop);
          }
          if (yLow > yBodyBot) {
            ctx.moveTo(xPos, yBodyBot);
            ctx.lineTo(xPos, yLow);
          }
        } else {
          ctx.moveTo(xPos, yHigh);
          ctx.lineTo(xPos, yLow);
        }
        ctx.stroke();
      }
      ctx.restore();
    }
  };

  // OHLC Bars Custom Plugin (vertical H-L stem with left Open tick and right Close tick)
  const ohlcBarsPlugin = {
    id: 'studioOhlcBars',
    afterDatasetDraw(chart, args) {
      const dataset = chart.data.datasets[args.index];
      if (!dataset || !dataset.isOhlcBar || !dataset.ohlcData) return;
      const meta = chart.getDatasetMeta(args.index);
      if (!meta || !meta.data) return;

      const { ctx, chartArea, scales: { y } } = chart;
      if (!chartArea || !y) return;

      const oArr = dataset.ohlcData.open || histOpen;
      const hArr = dataset.ohlcData.high || histHigh;
      const lArr = dataset.ohlcData.low || histLow;
      const cArr = dataset.ohlcData.close || histClose;
      const count = Math.min(nHist, meta.data.length);
      const fallbackWidth = (chartArea.width / Math.max(1, count)) * 0.7;

      ctx.save();
      ctx.beginPath();
      ctx.rect(chartArea.left, chartArea.top, chartArea.width, chartArea.height);
      ctx.clip();
      ctx.lineWidth = 1.5;

      for (let i = 0; i < count; i++) {
        const h = hArr[i];
        const l = lArr[i];
        const o = oArr[i];
        const c = cArr[i];
        if (h === null || l === null || h === undefined || l === undefined) continue;

        const bar = meta.data[i];
        if (!bar) continue;

        const xPos = bar.x;
        if (xPos < chartArea.left - 20 || xPos > chartArea.right + 20) continue;

        const halfW = Math.max(2, Math.min(10, (bar.width || fallbackWidth) * 0.45));
        const yHigh = y.getPixelForValue(h);
        const yLow = y.getPixelForValue(l);
        const yOpen = y.getPixelForValue((o !== null && o !== undefined) ? o : c);
        const yClose = y.getPixelForValue((c !== null && c !== undefined) ? c : o);

        const isBull = ((c !== null && c !== undefined ? c : 0) >= (o !== null && o !== undefined ? o : 0));
        ctx.strokeStyle = isBull ? '#00E676' : '#FF1744';
        ctx.beginPath();
        ctx.moveTo(xPos, yHigh);
        ctx.lineTo(xPos, yLow);
        ctx.moveTo(xPos - halfW, yOpen);
        ctx.lineTo(xPos, yOpen);
        ctx.moveTo(xPos, yClose);
        ctx.lineTo(xPos + halfW, yClose);
        ctx.stroke();
      }
      ctx.restore();
    }
  };

  // Baseline Dashed Rule Plugin
  const baselinePlugin = {
    id: 'studioBaselineRule',
    beforeDatasetDraw(chart, args) {
      const ds = chart.data.datasets[args.index];
      if (!ds || !ds.isBaseline) return;
      const bl = getBaselineValue(chart);
      ds.baselineValue = bl;
      if (ds.fill && typeof ds.fill === 'object') {
        ds.fill.value = bl;
      }
    },
    afterDatasetsDraw(chart) {
      const ds = chart.data.datasets.find(d => d && d.isBaseline);
      if (!ds) return;
      const { ctx, chartArea, scales: { y } } = chart;
      if (!chartArea || !y) return;
      const bl = getBaselineValue(chart);
      const yPos = y.getPixelForValue(bl);
      if (!Number.isFinite(yPos) || yPos < chartArea.top || yPos > chartArea.bottom) return;

      ctx.save();
      ctx.beginPath();
      ctx.rect(chartArea.left, chartArea.top, chartArea.width, chartArea.height);
      ctx.clip();
      ctx.setLineDash([5, 5]);
      ctx.lineWidth = 1.2;
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.75)';
      ctx.beginPath();
      ctx.moveTo(chartArea.left, yPos);
      ctx.lineTo(chartArea.right, yPos);
      ctx.stroke();
      ctx.restore();
    }
  };

  // Detect whether any indicator was added to yNorm
  const hasNormIndicators = !isNorm && datasets.some(d => d.yAxisID === 'yNorm');

  // Price-axis range per bar (candle wicks or close, plus every price-scale series: fan, analogs, EMAs, Bollinger
  // Bands). The axis starts fitted to all bars and is refitted to the bars in view on every zoom / pan
  // (studioFitPriceAxis), like TradingView's auto-scale.
  const rangeLo = new Array(totalLen).fill(Infinity);
  const rangeHi = new Array(totalLen).fill(-Infinity);
  const widen = (i, v) => {
    if (v === null || v === undefined || typeof v !== 'number' || !Number.isFinite(v)) return;
    if (!isPct && v <= 0) return;
    if (v < rangeLo[i]) rangeLo[i] = v;
    if (v > rangeHi[i]) rangeHi[i] = v;
  };
  for (let i = 0; i < nHist; i++) {
    if (isCandle) {
      widen(i, candleSeries.low[i]);
      widen(i, candleSeries.high[i]);
    } else if (isOhlcBars || isHighLow) {
      widen(i, histLow[i]);
      widen(i, histHigh[i]);
    } else {
      widen(i, histClose[i]);
    }
  }
  datasets.forEach(ds => {
    if (ds.yAxisID === 'yNorm' || ds.yAxisID === 'yVolMain' || ds.yAxisID === 'yVol') return;
    if (!Array.isArray(ds.data)) return;
    ds.data.forEach((pt, i) => {
      if (i >= totalLen || pt === null || pt === undefined) return;
      if (Array.isArray(pt)) {
        widen(i, pt[0]);
        widen(i, pt[1]);
      } else {
        widen(i, pt);
      }
    });
  });

  const fullRange = studioPriceRange(rangeLo, rangeHi, 0, totalLen - 1, isNorm, scaleMode);
  let yPriceMin = fullRange ? fullRange.min : undefined;
  const yPriceMax = fullRange ? fullRange.max : undefined;
  if (isLog && yPriceMin !== undefined && yPriceMin <= 0) {
    yPriceMin = 1e-6;
  }

  const basePlugins = isCandle
    ? [candlestickWicksPlugin]
    : (isOhlcBars ? [ohlcBarsPlugin] : (isBaseline ? [baselinePlugin] : []));
  const externalPlugins = (typeof window !== 'undefined' && Array.isArray(window.StudioChartPlugins))
    ? window.StudioChartPlugins.filter(p => p && typeof p === 'object')
    : [];
  const chartPlugins = [...basePlugins, ...externalPlugins];

  const ctx = canvas.getContext('2d');
  studioMainChartInstance = new Chart(ctx, {
    type: 'line',
    data: {
      labels: allLabels,
      datasets: datasets,
    },
    plugins: chartPlugins,
    options: {
      responsive: true,
      maintainAspectRatio: false,
      layout: {
        padding: {
          top: 14,
          bottom: 6,
          left: 4,
          right: 4
        }
      },
      interaction: {
        mode: 'index',
        intersect: false,
      },
      plugins: {
        legend: {
          display: true,
          position: 'top',
          labels: {
            boxWidth: 12,
            boxHeight: 12,
            font: { family: 'Outfit', size: 11, weight: '500' },
            color: '#94A3B8',
            padding: 10,
            filter: (item, chartData) => !item.text.includes('Tail') && !item.text.includes('Core')
              && !(chartData && chartData.datasets && chartData.datasets[item.datasetIndex] && chartData.datasets[item.datasetIndex].hideInLegend),
          },
        },
        tooltip: {
          backgroundColor: 'rgba(14, 19, 31, 0.95)',
          titleColor: '#FFFFFF',
          bodyColor: '#CBD5E1',
          borderColor: 'rgba(255, 255, 255, 0.15)',
          borderWidth: 1,
          padding: 12,
          displayColors: true,
          callbacks: {
            title: function(context) {
              if (!context || !context.length) return '';
              const idx = context[0].dataIndex;
              if (idx < 0 || idx >= allLabels.length) return '';
              const dt = allLabels[idx];
              if (!dt) return '';
              if (includeForecast) {
                if (idx >= nHist && idx < nHist + nFwd) {
                  const dayNum = idx - nHist + 1;
                  return `${dt} • Forecast Day +${dayNum} of 21`;
                }
                if (idx === nHist - 1) {
                  return `${dt} • Current Close (Day 0 Anchor)`;
                }
              }
              return dt;
            },
            label: function(context) {
              if (context.dataset.isCandlestick || context.dataset.isOhlcBar) {
                const idx = context.dataIndex;
                const src = context.dataset.isHeikinAshi && context.dataset.ohlcData
                  ? context.dataset.ohlcData
                  : { open: rawOpen, high: rawHigh, low: rawLow, close: rawClose };
                if (isPct) {
                  const pctSrc = context.dataset.ohlcData || { open: histOpen, high: histHigh, low: histLow, close: histClose };
                  const po = pctSrc.open[idx];
                  const ph = pctSrc.high[idx];
                  const pl = pctSrc.low[idx];
                  const pc = pctSrc.close[idx];
                  if (po !== undefined && po !== null && pc !== undefined && pc !== null) {
                    const hdr = context.dataset.isHeikinAshi ? `${data.asset_id} HA (%):` : `${data.asset_id} OHLC (%):`;
                    return [
                      hdr,
                      `  O: ${fmtPct(po)}  H: ${fmtPct(ph)}`,
                      `  L: ${fmtPct(pl)}  C: ${fmtPct(pc)}`
                    ];
                  }
                }
                const o = src.open[idx];
                const h = src.high[idx];
                const l = src.low[idx];
                const c = src.close[idx];
                if (o !== undefined && o !== null && c !== undefined && c !== null) {
                  const fmt = (v) => studioFmtPrice(isNorm && context.dataset.isHeikinAshi ? v * maxPrice : v);
                  const chgPct = o !== 0 ? (((c - o) / o) * 100).toFixed(2) : '0.00';
                  const hdr = context.dataset.isHeikinAshi ? `${data.asset_id} HA OHLC:` : `${data.asset_id} OHLC:`;
                  return [
                    hdr,
                    `  O: ${fmt(o)}  H: ${fmt(h)}`,
                    `  L: ${fmt(l)}  C: ${fmt(c)} (${c >= o ? '+' : ''}${chgPct}%)`
                  ];
                }
              }
              const val = context.parsed.y;
              if (val === null || val === undefined) return null;
              if (context.dataset.isIndicator) {
                const rawArr = context.dataset.rawData;
                const rawVal = rawArr ? rawArr[context.dataIndex] : null;
                const rawStr = (rawVal !== null && rawVal !== undefined) ? Number(rawVal).toFixed(4) : val.toFixed(4);
                if (context.dataset.isNormalizedScale) {
                  return `${context.dataset.label}: ${(val * 100).toFixed(1)}% [0, 1] (raw: ${rawStr})`;
                }
                return `${context.dataset.label}: ${rawStr}`;
              }
              if (isPct) {
                return `${context.dataset.label}: ${fmtPct(val)} (${studioFmtPrice(basePrice * (1 + val / 100))})`;
              }
              if (isNorm) {
                return `${context.dataset.label}: ${val.toFixed(4)} (≈ ${studioFmtPrice(val * maxPrice)})`;
              }
              return `${context.dataset.label}: ${studioFmtPrice(val)}`;
            }
          }
        }
      },
      scales: {
        x: {
          grid: {
            color: 'rgba(255, 255, 255, 0.04)',
            lineWidth: 1,
          },
          ticks: {
            color: (context) => {
              if (!includeForecast) return '#64748B';
              const idx = context.tick?.value;
              if (idx === nHist - 1) return '#00E676';
              if (idx === nHist + nFwd - 1) return '#00F0FF';
              return '#64748B';
            },
            font: (context) => {
              const idx = context.tick?.value;
              if (includeForecast && (idx === nHist - 1 || idx === nHist + nFwd - 1)) {
                return { family: 'JetBrains Mono', size: 10, weight: '700' };
              }
              return { family: 'JetBrains Mono', size: 10, weight: '500' };
            },
            autoSkip: false,
            maxRotation: 0,
            callback: function(val) {
              return xTickLabel(Math.round(val));
            }
          },
          afterBuildTicks: (axis) => {
            const min = (axis.min !== undefined && axis.min !== null) ? axis.min : 0;
            const max = (axis.max !== undefined && axis.max !== null) ? axis.max : (totalLen - 1);
            const totalBars = max - min + 1;
            if (totalBars <= 0) return;

            const ticks = new Set();

            if (!includeForecast) {
              const count = Math.min(10, Math.max(3, Math.floor(totalBars / 14)));
              const step = Math.max(1, Math.floor(totalBars / (count || 1)));
              for (let i = min; i <= max; i += step) {
                ticks.add(i);
              }
              if (max >= 0 && max < totalLen) ticks.add(max);
            } else {
              // Anchor date (Day 0 Now) and Terminal forecast date (Day 21 Exit)
              if (nHist - 1 >= min && nHist - 1 <= max) {
                ticks.add(nHist - 1);
              }
              if (nHist + nFwd - 1 >= min && nHist + nFwd - 1 <= max) {
                ticks.add(nHist + nFwd - 1);
              }

              // Only show intermediate milestone when zoomed in enough to prevent text collision
              if (totalBars <= 65) {
                const mid = nHist + 9; // Day +10
                if (mid >= min && mid <= max) ticks.add(mid);
              }

              // Historical ticks evenly distributed across visible historical segment
              const histStart = Math.max(0, min);
              const histEnd = Math.min(nHist - 2, max);
              if (histEnd > histStart) {
                const histSpan = histEnd - histStart;
                const histCount = Math.min(8, Math.max(2, Math.floor(histSpan / 20)));
                const step = Math.max(1, Math.floor(histSpan / (histCount || 1)));
                for (let i = histStart; i < histEnd; i += step) {
                  if (nHist - 1 - i >= 12) {
                    ticks.add(i);
                  }
                }
              }
            }

            // Drop ticks whose labels would overlap, keeping [Now], +21D and +10D first (on the 1-year view the
            // "[Now]" and "+21D" labels used to print on top of each other). ~6.3 px per character at 10 px mono.
            const chartW = (axis.chart.chartArea && axis.chart.chartArea.width) || axis.chart.width || 800;
            const pxPerBar = chartW / Math.max(1, totalBars);
            const halfW = (v) => (xTickLabel(v).length * 6.3) / 2;
            const kept = [];
            const tryAdd = (v) => {
              if (!xTickLabel(v)) return;
              const clear = kept.every(k => Math.abs(k - v) * pxPerBar >= halfW(k) + halfW(v) + 12);
              if (clear) kept.push(v);
            };
            const priority = includeForecast ? [nHist - 1, nHist + nFwd - 1, nHist + 9] : [max];
            priority.forEach(v => { if (ticks.has(v)) tryAdd(v); });
            Array.from(ticks).sort((a, b) => b - a).forEach(v => { if (!priority.includes(v)) tryAdd(v); });
            axis.ticks = kept.sort((a, b) => a - b).map(v => ({ value: v }));
          }
        },
        y: {
          type: isLog ? 'logarithmic' : 'linear',
          position: 'right',
          beginAtZero: false,
          min: yPriceMin,
          max: yPriceMax,
          grid: { color: 'rgba(255, 255, 255, 0.05)' },
          ticks: {
            color: '#94A3B8',
            font: { family: 'JetBrains Mono', size: 10.5 },
            callback: (v, i, ticks) => {
              if (isNorm) {
                if (v < 0 || v > 1.05) return '';
                return v.toFixed(2);
              }
              if (isPct) {
                return fmtPct(v);
              }
              if (isLog && (!Number.isFinite(v) || v <= 0)) return '';
              // Enough decimals to tell neighbouring ticks apart (EUR_USD steps of 0.005 used to all read $1.15).
              let step = 0;
              if (ticks && ticks.length > 1) {
                if (i + 1 < ticks.length) step = Math.abs(ticks[i + 1].value - ticks[i].value);
                else step = Math.abs(ticks[i].value - ticks[i - 1].value);
              }
              let dec = (step > 0 && step < 1) ? Math.ceil(-Math.log10(step) - 1e-9) : 0;
              if (v < 100) dec = Math.max(dec, 2);
              dec = Math.min(8, dec);
              return `$${Number(v).toLocaleString('en-US', { minimumFractionDigits: dec, maximumFractionDigits: dec })}`;
            },
          },
          title: {
            display: isNorm || isLog || isPct,
            text: isNorm
              ? 'Normalized Scale: P / max(P) [0, 1]'
              : (isLog ? 'Logarithmic Price Scale ($)' : (isPct ? '% Change from Start' : '')),
            color: isNorm ? '#00E676' : (isLog ? '#38bdf8' : '#fbbf24'),
            font: { size: 10, weight: '600' }
          }
        },
        yNorm: {
          type: 'linear',
          position: 'left',
          display: hasNormIndicators,
          min: (layerConfig.indicatorScaleMode === 'raw') ? undefined : -0.08,
          max: (layerConfig.indicatorScaleMode === 'raw') ? undefined : 1.28,
          grid: {
            drawOnChartArea: false,
            color: 'rgba(56, 189, 248, 0.08)',
          },
          ticks: {
            color: '#38bdf8',
            font: { family: 'JetBrains Mono', size: 10 },
            stepSize: 0.2,
            callback: (v) => {
              if (layerConfig.indicatorScaleMode === 'raw') return v.toFixed(2);
              if (v < -0.01 || v > 1.01) return '';
              return `${Math.round(v * 100)}%`;
            },
          },
          title: {
            display: hasNormIndicators,
            text: (layerConfig.indicatorScaleMode === 'raw') ? 'make_inputs Features (Raw)' : 'Indicators [0, 100%]',
            color: '#38bdf8',
            font: { size: 10, weight: '600' },
          }
        },
        yVolMain: {
          position: 'left',
          display: datasets.some(d => d.yAxisID === 'yVolMain'),
          min: 0,
          max: () => {
            const vol = (data.ohlcv && data.ohlcv.volume) || [];
            const valid = vol.filter(v => v !== null && !isNaN(v) && v > 0);
            if (!valid.length) return 1;
            const sorted = [...valid].sort((a, b) => a - b);
            const p98 = sorted[Math.floor(sorted.length * 0.98)] || sorted[sorted.length - 1];
            return p98 * 4.2;
          },
          grid: { display: false },
          ticks: { display: false },
        }
      }
    }
  });
  studioMainChartInstance.$studioRange = { lo: rangeLo, hi: rangeHi, isNorm, scaleMode };
  studioMainChartInstance.$yKey = yKey;
  if (prevManualY && Number.isFinite(prevManualY.min) && Number.isFinite(prevManualY.max)) {
    studioMainChartInstance.$manualYScale = prevManualY;
    studioMainChartInstance.options.scales.y.min = prevManualY.min;
    studioMainChartInstance.options.scales.y.max = prevManualY.max;
    studioFitPriceAxis(studioMainChartInstance, null, null);
    studioMainChartInstance.update('none');
  }
  window.studioMainChartInstance = studioMainChartInstance;
  if (typeof window.studioSyncAutoScaleButton === 'function') window.studioSyncAutoScaleButton();
  if (window.DrawingEngine) {
    if (typeof window.DrawingEngine.updateResetZoomButton === 'function') {
      window.DrawingEngine.updateResetZoomButton(false);
    }
    if (typeof window.DrawingEngine.resize === 'function') {
      setTimeout(() => {
        window.DrawingEngine.resize();
      }, 50);
    }
  }
}

// The subplot card: each pane indicator in its own pane (stacked y-axes)
const STUDIO_PANE_STACK = 'studioPanes';
const STUDIO_PANE_BASE_PX = 160; // the card's canvas height with one pane (style.css .studio-osc-canvas-container)
const STUDIO_PANE_PX = 118;      // each extra pane

function studioFmtPaneValue(v) {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  if (v === 0) return '0';
  const a = Math.abs(v);
  if (a >= 1e9) return `${(v / 1e9).toFixed(2)}B`;
  if (a >= 1e6) return `${(v / 1e6).toFixed(2)}M`;
  if (a >= 1e4) return `${(v / 1e3).toFixed(1)}K`;
  if (a >= 100) return v.toFixed(1);
  if (a >= 1) return v.toFixed(2);
  return v.toFixed(4);
}

// Levels, the shaded zone, the separators and a TradingView-style "name value value" label at the top-left of each pane
// (the value under the crosshair, else the last one). A pane with no data says so.
function makeStudioPanePlugin(panes) {
  return {
    id: 'studioPanes',
    beforeDatasetsDraw(chart) {
      const area = chart.chartArea;
      if (!area) return;
      const ctx = chart.ctx;
      ctx.save();
      panes.forEach((m) => {
        const sc = chart.scales[m.axisId];
        if (!sc) return;
        if (m.band) {
          const y1 = sc.getPixelForValue(m.band[1]);
          const y0 = sc.getPixelForValue(m.band[0]);
          const top = Math.max(sc.top, Math.min(y0, y1));
          const bot = Math.min(sc.bottom, Math.max(y0, y1));
          if (bot > top) {
            ctx.fillStyle = 'rgba(126, 87, 194, 0.07)';
            ctx.fillRect(area.left, top, area.right - area.left, bot - top);
          }
        }
        ctx.setLineDash([4, 4]);
        ctx.lineWidth = 1;
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)';
        (m.levels || []).forEach((lv) => {
          const y = sc.getPixelForValue(lv);
          if (y < sc.top || y > sc.bottom) return;
          ctx.beginPath();
          ctx.moveTo(area.left, y);
          ctx.lineTo(area.right, y);
          ctx.stroke();
        });
        ctx.setLineDash([]);
      });
      ctx.restore();
    },
    afterDatasetsDraw(chart) {
      const area = chart.chartArea;
      if (!area) return;
      const ctx = chart.ctx;
      const active = chart.tooltip && chart.tooltip.getActiveElements ? chart.tooltip.getActiveElements() : [];
      const hoverIdx = active && active.length ? active[0].index : null;
      ctx.save();
      panes.forEach((m, k) => {
        const sc = chart.scales[m.axisId];
        if (!sc) return;
        if (k > 0) {
          ctx.strokeStyle = 'rgba(148, 163, 184, 0.28)';
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(area.left, sc.top + 0.5);
          ctx.lineTo(area.right, sc.top + 0.5);
          ctx.stroke();
        }
        let x = area.left + 6;
        const y = sc.top + 11;
        ctx.font = '600 10.5px "Outfit", sans-serif';
        ctx.textBaseline = 'middle';
        ctx.textAlign = 'left';
        ctx.fillStyle = '#CBD5E1';
        ctx.fillText(m.label, x, y);
        x += ctx.measureText(m.label).width + 8;
        ctx.font = '600 10px "JetBrains Mono", monospace';
        if (m.empty) {
          ctx.fillStyle = '#64748B';
          ctx.fillText('no data for this feature (make_inputs.m does not compute it)', x, y);
          return;
        }
        (m.outs || []).forEach((o) => {
          let v = null;
          if (hoverIdx !== null) v = o.data[hoverIdx];
          if (v === null || v === undefined) {
            for (let i = o.data.length - 1; i >= 0; i--) {
              if (o.data[i] !== null && o.data[i] !== undefined) { v = o.data[i]; break; }
            }
          }
          const t = (o.label ? `${o.label} ` : '') + (o.fmt === 'volume' ? studioFmtVolume(v) : studioFmtPaneValue(v));
          ctx.fillStyle = o.color;
          ctx.fillText(t, x, y);
          x += ctx.measureText(t).width + 8;
        });
      });
      ctx.restore();
    },
  };
}

function renderStudioOscChart(data, oscType = 'none', layerConfig = {}) {
  const canvas = document.getElementById('studioOscillatorChart');
  const card = document.getElementById('studio-oscillator-card');
  const titleEl = document.getElementById('studio-osc-title');
  const valEl = document.getElementById('studio-osc-val');
  if (!canvas || !data || !data.dates) return;

  const activeIndicators = layerConfig.activeIndicators || [];
  const subplotInds = activeIndicators.filter(i => i && (i.panel === 'subplot' || i.panel === 'sub') && i.visible !== false);

  // If no oscillator selected AND no indicators routed to subplot: hide window
  if ((!oscType || oscType === 'none') && subplotInds.length === 0) {
    if (card) card.style.display = 'none';
    if (studioOscChartInstance) {
      studioOscChartInstance.destroy();
      studioOscChartInstance = null;
    }
    // The drawing engine syncs zoom to window.studioOscChartInstance: do not leave it pointing at a destroyed chart
    window.studioOscChartInstance = null;
    return;
  }

  if (card) card.style.display = 'flex';

  const existingOsc = (typeof Chart !== 'undefined' && Chart.getChart) ? Chart.getChart(canvas) : null;
  if (existingOsc) {
    existingOsc.destroy();
  }
  if (studioOscChartInstance) {
    studioOscChartInstance.destroy();
    studioOscChartInstance = null;
  }

  const histDates = data.dates || [];
  const fwd = data.forecast;
  const hasCone = !!(layerConfig.cone || (layerConfig.activeIndicators && layerConfig.activeIndicators.some(i => i.id === 'pred_cone' && i.visible !== false)));
  const hasP50 = !!(layerConfig.p50 || (layerConfig.activeIndicators && layerConfig.activeIndicators.some(i => i.id === 'pred_p50' && i.visible !== false)));
  const hasAllAnalogs = !!(layerConfig.analogs || (layerConfig.activeIndicators && layerConfig.activeIndicators.some(i => i.id === 'pred_analogs' && i.visible !== false)));
  const highlightedRank = (layerConfig.highlightedAnalogRank !== null && layerConfig.highlightedAnalogRank !== undefined) 
    ? parseInt(layerConfig.highlightedAnalogRank, 10) : null;
  const activeAnalogIds = new Set();
  if (layerConfig.activeIndicators) {
    layerConfig.activeIndicators.forEach(ind => {
      if (ind.id && ind.id.startsWith('analog_') && ind.visible !== false) {
        const r = parseInt(ind.id.replace('analog_', ''), 10);
        if (!isNaN(r)) activeAnalogIds.add(r);
      }
    });
  }
  const hasAnyAnalogToPlot = hasAllAnalogs || highlightedRank !== null || activeAnalogIds.size > 0;
  const includeForecast = fwd && (hasCone || hasP50 || hasAnyAnalogToPlot);

  let oscLabels = [...histDates];
  let nFwd = 0;
  let nPad = 0;
  if (includeForecast && fwd.forward_dates) {
    nFwd = fwd.forward_dates.length;
    oscLabels = [...histDates, ...fwd.forward_dates];
    nPad = 4;
    for (let p = 0; p < nPad; p++) {
      oscLabels.push('');
    }
  }

  const dates = oscLabels;
  const ind = data.indicators || {};
  const ohlcv = data.ohlcv || {};
  const datasets = [];

  let yMin = undefined;
  let yMax = undefined;
  let hasVolSeries = false;
  let hasIndSeries = false;

  // Every pane indicator gets its OWN pane (stacked y-axes, real values, its own scale), as in TradingView. `panes`
  // describes them for the label plugin below; the indicator library's hook appends its panes to the same list.
  const panes = [];
  const fitLen = (arr) => {
    if (arr.length < dates.length) return new Array(dates.length - arr.length).fill(null).concat(arr);
    return arr.length > dates.length ? arr.slice(-dates.length) : arr;
  };

  // 1. Process Subplot Indicators
  subplotInds.forEach((indObj, idx) => {
    const key = indObj.id;

    if (key === 'asset_volume') {
      hasVolSeries = true;
      panes.push({ axisId: 'yVol', label: 'Volume', outs: [], levels: [], band: null, isVolume: true });
      const vol = ohlcv.volume || [];
      const close = ohlcv.close || [];
      const open = ohlcv.open || close;

      // Color-coded volume bars: Bullish = emerald, Bearish = rose
      const volColors = vol.map((v, i) => (close[i] >= open[i] ? 'rgba(0, 230, 118, 0.6)' : 'rgba(255, 23, 68, 0.6)'));
      const volBorders = vol.map((v, i) => (close[i] >= open[i] ? '#00E676' : '#FF1744'));

      // Calculate 20-day Volume SMA
      let volSma20 = ind.vol_sma20;
      if (!volSma20 || volSma20.length !== vol.length) {
        volSma20 = [];
        for (let i = 0; i < vol.length; i++) {
          const start = Math.max(0, i - 19);
          let sum = 0;
          for (let k = start; k <= i; k++) sum += (vol[k] || 0);
          volSma20.push(sum / (i - start + 1));
        }
      }

      datasets.push({
        type: 'bar',
        label: 'Trading Volume',
        indicatorId: 'asset_volume',
        data: vol,
        backgroundColor: volColors,
        borderColor: volBorders,
        borderWidth: 0,
        barPercentage: 1.0,
        categoryPercentage: 1.0,
        minBarLength: 2,
        yAxisID: 'yVol',
        order: 2,
      });

      datasets.push({
        type: 'line',
        label: 'Volume SMA (20)',
        indicatorId: 'vol_sma20',
        data: volSma20,
        borderColor: '#00F0FF',
        borderWidth: 1.6,
        pointRadius: 0,
        fill: false,
        tension: 0.15,
        yAxisID: 'yVol',
        order: 1,
      });
      const volPane = panes[panes.length - 1];
      volPane.outs = [
        { label: 'Vol', color: '#CBD5E1', data: fitLen(vol), fmt: 'volume' },
        { label: 'SMA 20', color: '#00F0FF', data: fitLen(volSma20), fmt: 'volume' },
      ];
      return;
    }

    // The indicator library draws its own panes (StudioOscHooks)
    if (window.StudioIndicators && typeof window.StudioIndicators.has === 'function' && window.StudioIndicators.has(key)) return;

    // A make_inputs feature: its own pane, real values on its own axis
    const axisId = `yFeat_${idx}`;
    const series = ind[key] || ind[key.toLowerCase()] || ind[key.toUpperCase()];
    const color = indObj.color || '#38bdf8';
    if (!(series && Array.isArray(series) && series.some(v => v !== null && v !== undefined))) {
      panes.push({ axisId, label: indObj.name || key, outs: [], levels: [], band: null, empty: true });
      return;
    }
    hasIndSeries = true;
    const vals = fitLen(series);
    datasets.push({
      type: 'line',
      label: indObj.name || key,
      indicatorId: key,
      data: vals,
      borderColor: color,
      borderWidth: 1.6,
      pointRadius: 0,
      fill: false,
      tension: 0.1,
      yAxisID: axisId,
      order: 1,
      isIndicator: true,
      hideInLegend: true,
    });
    panes.push({ axisId, label: indObj.name || key, outs: [{ label: '', color, data: vals }], levels: [], band: null });
  });

  // 2. Legacy Oscillators (if selected and not already in subplot)
  if (oscType === 'rsi' && !subplotInds.some(i => i.id === 'rsi14' || i.id === 'RSI_norm_14')) {
    hasIndSeries = true;
    const rsiVals = ind.rsi14 || [];
    datasets.push({
      type: 'line',
      label: 'RSI (14)',
      data: rsiVals,
      borderColor: '#38bdf8',
      borderWidth: 1.8,
      backgroundColor: 'rgba(56, 189, 248, 0.1)',
      fill: true,
      pointRadius: 0,
      tension: 0.1,
      yAxisID: 'y',
      order: 1,
    });
    const n = dates.length;
    datasets.push({
      type: 'line',
      label: 'Overbought (70)',
      data: new Array(n).fill(70),
      borderColor: 'rgba(244, 63, 94, 0.5)',
      borderWidth: 1,
      borderDash: [4, 4],
      pointRadius: 0,
      fill: false,
      yAxisID: 'y',
      order: 3,
    });
    datasets.push({
      type: 'line',
      label: 'Oversold (30)',
      data: new Array(n).fill(30),
      borderColor: 'rgba(0, 230, 118, 0.5)',
      borderWidth: 1,
      borderDash: [4, 4],
      pointRadius: 0,
      fill: false,
      yAxisID: 'y',
      order: 4,
    });
    yMin = 10;
    yMax = 90;
  } else if (oscType === 'macd' && !subplotInds.some(i => i.id === 'macd')) {
    hasIndSeries = true;
    const macdLine = ind.macd_line || [];
    const macdSig = ind.macd_signal || [];
    const macdHist = ind.macd_hist || [];
    datasets.push({
      type: 'bar',
      label: 'MACD Hist',
      data: macdHist,
      backgroundColor: macdHist.map(v => (v >= 0 ? 'rgba(0, 230, 118, 0.6)' : 'rgba(255, 23, 68, 0.6)')),
      borderWidth: 0,
      yAxisID: 'y',
      order: 3,
    });
    datasets.push({
      type: 'line',
      label: 'MACD Line',
      data: macdLine,
      borderColor: '#38bdf8',
      borderWidth: 1.8,
      pointRadius: 0,
      fill: false,
      tension: 0.1,
      yAxisID: 'y',
      order: 1,
    });
    datasets.push({
      type: 'line',
      label: 'Signal Line',
      data: macdSig,
      borderColor: '#fbbf24',
      borderWidth: 1.5,
      pointRadius: 0,
      fill: false,
      tension: 0.1,
      yAxisID: 'y',
      order: 2,
    });
  } else if (oscType === 'volume' && !subplotInds.some(i => i.id === 'asset_volume')) {
    hasVolSeries = true;
    const vol = ohlcv.volume || [];
    const volSma = ind.vol_sma20 || [];
    datasets.push({
      type: 'bar',
      label: 'Volume',
      data: vol,
      backgroundColor: 'rgba(168, 85, 247, 0.4)',
      borderWidth: 0,
      barPercentage: 1.0,
      categoryPercentage: 1.0,
      minBarLength: 2,
      yAxisID: 'yVol',
      order: 2,
    });
    datasets.push({
      type: 'line',
      label: 'Volume SMA (20)',
      data: volSma,
      borderColor: '#00F0FF',
      borderWidth: 1.6,
      pointRadius: 0,
      fill: false,
      tension: 0.15,
      yAxisID: 'yVol',
      order: 1,
    });
  }

  // Update Header Title & Value Readout
  if (titleEl) {
    if (subplotInds.length > 0) {
      titleEl.textContent = `Subplot: ${subplotInds.map(i => i.name).join(' • ')}`;
    } else if (oscType === 'rsi') {
      titleEl.textContent = 'Oscillator: RSI (14 Period)';
    } else if (oscType === 'macd') {
      titleEl.textContent = 'Oscillator: MACD (12, 26, 9)';
    } else if (oscType === 'volume') {
      titleEl.textContent = 'Oscillator: Volume & 20-Day SMA';
    }
  }

  if (valEl) {
    if (hasVolSeries) {
      const vol = ohlcv.volume || [];
      const latestV = vol[vol.length - 1] || 0;
      const vStr = latestV >= 1e9 ? `$${(latestV / 1e9).toFixed(2)}B` : (latestV >= 1e6 ? `$${(latestV / 1e6).toFixed(2)}M` : `$${(latestV / 1e3).toFixed(1)}K`);
      valEl.textContent = `Vol: ${vStr}`;
      valEl.style.color = '#38bdf8';
    } else if (oscType === 'rsi') {
      const rsiVals = ind.rsi14 || [];
      const latestRsi = rsiVals[rsiVals.length - 1];
      if (latestRsi !== undefined) {
        valEl.textContent = `RSI: ${latestRsi.toFixed(1)} ${latestRsi >= 70 ? '⚠️ OVERBOUGHT' : (latestRsi <= 30 ? '🚀 OVERSOLD' : 'NEUTRAL')}`;
        valEl.style.color = latestRsi >= 70 ? '#f43f5e' : (latestRsi <= 30 ? '#00E676' : '#38bdf8');
      }
    } else if (oscType === 'macd') {
      const macdHist = ind.macd_hist || [];
      const latestH = macdHist[macdHist.length - 1] || 0;
      valEl.textContent = `Hist: ${latestH >= 0 ? '+' : ''}${latestH.toFixed(2)}`;
      valEl.style.color = latestH >= 0 ? '#00E676' : '#f43f5e';
    } else if (subplotInds.length > 0) {
      valEl.textContent = `${subplotInds.length} indicator${subplotInds.length > 1 ? 's' : ''} active`;
      valEl.style.color = '#38bdf8';
    }
  }

  // Synchronize X-axis bounds with main chart
  const mainXScale = window.studioMainChartInstance?.options?.scales?.x;
  const xMin = mainXScale?.min !== undefined ? mainXScale.min : undefined;
  const xMax = mainXScale?.max !== undefined ? mainXScale.max : undefined;

  const scalesConfig = {
    x: {
      min: xMin,
      max: xMax,
      grid: { color: 'rgba(255, 255, 255, 0.04)' },
      ticks: { display: false }
    }
  };

  // Calculate robust p98 max for volume to prevent outliers from squashing bars
  let volMax = undefined;
  if (hasVolSeries) {
    const vol = (ohlcv && ohlcv.volume) || [];
    const valid = vol.filter(v => v !== null && !isNaN(v) && v > 0);
    if (valid.length > 0) {
      const sorted = [...valid].sort((a, b) => a - b);
      const p98 = sorted[Math.floor(sorted.length * 0.98)] || sorted[sorted.length - 1];
      volMax = p98 * 1.18;
    }
  }

  // A legacy oscillator (RSI / MACD / volume switch) is one more pane
  const legacyTitle = { rsi: 'RSI 14', macd: 'MACD 12 26 9', volume: 'Volume' }[oscType];
  ['y', 'yVol'].forEach((axisId) => {
    if (panes.some(p => p.axisId === axisId)) return;
    if (datasets.some(d => d.yAxisID === axisId)) {
      panes.push({ axisId, label: legacyTitle || '', outs: [], levels: oscType === 'rsi' ? [30, 70] : [], band: null, isVolume: axisId === 'yVol' });
    }
  });

  // One stacked y-axis per pane (Chart.js stacked scales: same 'stack', listed top to bottom by 'weight')
  const paneAxis = (p, weight) => ({
    type: 'linear',
    position: 'right',
    stack: STUDIO_PANE_STACK,
    stackWeight: 1,
    offset: true,
    weight,
    min: p.isVolume ? 0 : (p.axisId === 'y' ? yMin : (p.empty ? 0 : undefined)),
    max: p.isVolume ? volMax : (p.axisId === 'y' ? yMax : (p.empty ? 1 : undefined)),
    grace: p.isVolume || p.empty ? 0 : '6%',
    grid: { color: 'rgba(255, 255, 255, 0.05)', drawOnChartArea: true },
    border: { display: true, color: 'rgba(148, 163, 184, 0.25)' },
    ticks: {
      display: !p.empty,
      color: '#94A3B8',
      font: { family: 'JetBrains Mono', size: 9 },
      maxTicksLimit: 4,
      callback: (v) => (p.isVolume ? studioFmtVolume(v) : studioFmtPaneValue(Number(v))),
    },
  });
  panes.forEach((p, k) => { scalesConfig[p.axisId] = paneAxis(p, k); });

  // External pane hooks (window.StudioOscHooks, e.g. the indicator library): add datasets, panes and chart plugins.
  // A hook gets (data, layerConfig, datasets, helpers, scalesConfig); it appends its panes to helpers.panes and gives
  // their axes helpers.paneAxis(pane, weight) with weight = helpers.panes.length before the push.
  const oscPlugins = [];
  if (typeof window !== 'undefined' && Array.isArray(window.StudioOscHooks)) {
    const oscHelpers = { dates, nHist: histDates.length, nFwd, plugins: oscPlugins, card, canvas, panes, paneAxis };
    window.StudioOscHooks.forEach(hook => {
      if (typeof hook !== 'function') return;
      try {
        hook(data, layerConfig, datasets, oscHelpers, scalesConfig);
      } catch (err) {
        console.warn('StudioOscHooks error:', err);
      }
    });
  }

  // The card grows with its panes; every pane carries its name and current values (plugin), so no legend
  const canvasBox = canvas.parentElement;
  if (canvasBox) canvasBox.style.height = panes.length > 1 ? `${STUDIO_PANE_BASE_PX + (panes.length - 1) * STUDIO_PANE_PX}px` : '';
  if (panes.length) oscPlugins.push(makeStudioPanePlugin(panes));

  const ctx = canvas.getContext('2d');
  studioOscChartInstance = new Chart(ctx, {
    type: 'line',
    data: {
      labels: dates,
      datasets: datasets,
    },
    plugins: oscPlugins,
    options: {
      responsive: true,
      maintainAspectRatio: false,
      layout: {
        padding: {
          top: 10,
          bottom: 4,
          left: 4,
          right: 4
        }
      },
      interaction: {
        mode: 'index',
        intersect: false,
      },
      plugins: {
        legend: {
          display: panes.length === 0,
          position: 'top',
          labels: {
            filter: (item, chartData) => !(chartData && chartData.datasets && chartData.datasets[item.datasetIndex] && chartData.datasets[item.datasetIndex].hideInLegend),
            boxWidth: 10,
            boxHeight: 10,
            font: { family: 'Outfit', size: 10 },
            color: '#94A3B8',
          }
        },
        tooltip: {
          backgroundColor: 'rgba(14, 19, 31, 0.95)',
          titleColor: '#FFFFFF',
          bodyColor: '#CBD5E1',
          borderColor: 'rgba(255, 255, 255, 0.15)',
          borderWidth: 1,
          padding: 8,
          callbacks: {
            label: function(ctx) {
              const val = ctx.parsed.y;
              if (val === null || val === undefined) return null;
              if (ctx.dataset.yAxisID === 'yVol') {
                return `${ctx.dataset.label}: ${studioFmtVolume(val)}`;
              }
              if (ctx.dataset.isIndicator && ctx.dataset.isNormalizedScale) {
                const rawVal = ctx.dataset.rawData ? ctx.dataset.rawData[ctx.dataIndex] : null;
                const rawStr = (rawVal !== null && rawVal !== undefined) ? Number(rawVal).toFixed(4) : val.toFixed(4);
                return `${ctx.dataset.label}: ${(val * 100).toFixed(1)}% (raw: ${rawStr})`;
              }
              return `${ctx.dataset.label}: ${typeof val === 'number' ? val.toFixed(2) : val}`;
            }
          }
        }
      },
      scales: scalesConfig
    }
  });
  window.studioOscChartInstance = studioOscChartInstance;
  setTimeout(alignStudioPanes, 0);
}

// Line the subplot's plot area up with the main chart's (same left / right edge on the page), so a bar in the subplot
// sits under the same bar above it, as in TradingView's panes. Only padding is added, so both converge in one pass.
function alignStudioPanes() {
  const main = studioMainChartInstance;
  const osc = studioOscChartInstance;
  if (!main || !osc || !main.chartArea || !osc.chartArea || !main.canvas || !osc.canvas) return;
  const mr = main.canvas.getBoundingClientRect();
  const or = osc.canvas.getBoundingClientRect();
  if (!mr.width || !or.width) return;
  const edges = [
    { c: main, l: mr.left + main.chartArea.left, r: mr.left + main.chartArea.right },
    { c: osc, l: or.left + osc.chartArea.left, r: or.left + osc.chartArea.right },
  ];
  const L = Math.max(edges[0].l, edges[1].l);
  const R = Math.min(edges[0].r, edges[1].r);
  edges.forEach(({ c, l, r }) => {
    const raw = c.options.layout && c.options.layout.padding;
    const pad = (typeof raw === 'object' && raw) ? { top: 0, bottom: 0, left: 0, right: 0, ...raw } : { top: raw || 0, bottom: raw || 0, left: raw || 0, right: raw || 0 };
    let changed = false;
    if (L - l > 0.5) { pad.left += L - l; changed = true; }
    if (r - R > 0.5) { pad.right += r - R; changed = true; }
    if (changed) {
      c.options.layout = { ...(c.options.layout || {}), padding: pad };
      c.update('none');
    }
  });
  if (window.DrawingEngine && typeof window.DrawingEngine.redraw === 'function') window.DrawingEngine.redraw();
}
window.alignStudioPanes = alignStudioPanes;

// =========================================================================
// Performance Dashboard Charts: Equity Curve & Underwater Drawdown
// =========================================================================

let perfEquityChartInstance = null;
let perfDrawdownChartInstance = null;

function renderPerformanceEquityChart(equityData, options = {}) {
  const canvas = document.getElementById('perfEquityChart');
  if (!canvas) return;

  const dates = equityData.dates || [];
  const equity = equityData.equity || [];
  const bms = equityData.benchmarks || {};
  const scaleMode = options.scaleMode || 'pct'; // 'pct' (default), 'dual', 'log', 'linear'

  // Determine active benchmarks set
  let activeSet;
  if (options.activeBenchmarks) {
    activeSet = options.activeBenchmarks instanceof Set ? options.activeBenchmarks : new Set(options.activeBenchmarks);
  } else {
    activeSet = new Set();
    if (options.showBtc !== false) activeSet.add('BTC');
    if (options.showSp !== false) activeSet.add('SP500');
  }

  const ctx = canvas.getContext('2d');
  const gradient = ctx.createLinearGradient(0, 0, 0, 360);
  gradient.addColorStop(0, 'rgba(0, 240, 255, 0.35)');
  gradient.addColorStop(0.5, 'rgba(0, 230, 118, 0.12)');
  gradient.addColorStop(1, 'rgba(0, 230, 118, 0.0)');

  // Baseline values for percentage return calculation
  const stratBase = equity.length > 0 ? equity[0] : (equityData.initial_capital || 10000);
  const isPctMode = (scaleMode === 'pct');
  const isDualMode = (scaleMode === 'dual');
  const isLogMode = (scaleMode === 'log');

  const stratData = isPctMode
    ? equity.map(v => Number((((v - stratBase) / (stratBase || 1)) * 100).toFixed(2)))
    : equity;

  const datasets = [
    {
      label: isPctMode ? 'OmniKNN™ Strategy (% Return)' : 'OmniKNN™ Strategy Equity ($)',
      data: stratData,
      borderColor: '#00F0FF',
      borderWidth: 2.8,
      backgroundColor: gradient,
      fill: true,
      tension: 0.25,
      pointRadius: stratData.length > 60 ? 0 : 2,
      pointHoverRadius: 6,
      pointHoverBackgroundColor: '#00E676',
      pointHoverBorderColor: '#FFFFFF',
      yAxisID: isDualMode ? 'yStrategy' : 'y',
      order: 1,
    }
  ];

  // Dynamic multi-asset benchmarks
  if (Object.keys(bms).length > 0) {
    let orderNum = 2;
    for (const [bmId, bm] of Object.entries(bms)) {
      if (activeSet.has(bmId) && Array.isArray(bm.series) && bm.series.length === dates.length) {
        const bmBase = bm.series.length > 0 ? bm.series[0] : (equityData.initial_capital || 10000);
        const bmData = isPctMode
          ? bm.series.map(v => Number((((v - bmBase) / (bmBase || 1)) * 100).toFixed(2)))
          : bm.series;

        datasets.push({
          label: isPctMode ? `${bm.name} Buy & Hold (%)` : `${bm.name} Buy & Hold ($)`,
          data: bmData,
          bmId: bmId,
          borderColor: bm.color || '#FFB300',
          borderWidth: 1.8,
          borderDash: bmId === 'BTC' ? [4, 4] : (bmId === 'SP500' ? [3, 3] : [2, 2]),
          backgroundColor: 'transparent',
          fill: false,
          tension: 0.2,
          pointRadius: 0,
          pointHoverRadius: 5,
          pointHoverBackgroundColor: bm.color || '#FFB300',
          yAxisID: isDualMode ? 'yBenchmarks' : 'y',
          order: orderNum++,
        });
      }
    }
  } else {
    // Legacy fallback
    const btcBench = equityData.btc_benchmark || [];
    const spBench = equityData.sp500_benchmark || [];
    if (activeSet.has('BTC') && btcBench.length === dates.length) {
      const btcBase = btcBench[0] || (equityData.initial_capital || 10000);
      datasets.push({
        label: isPctMode ? 'Bitcoin Buy & Hold (%)' : 'Bitcoin Buy & Hold ($)',
        data: isPctMode ? btcBench.map(v => Number((((v - btcBase) / (btcBase || 1)) * 100).toFixed(2))) : btcBench,
        bmId: 'BTC',
        borderColor: '#FFB300',
        borderWidth: 1.8,
        borderDash: [4, 4],
        backgroundColor: 'transparent',
        fill: false,
        tension: 0.2,
        pointRadius: 0,
        pointHoverRadius: 5,
        pointHoverBackgroundColor: '#FFB300',
        yAxisID: isDualMode ? 'yBenchmarks' : 'y',
        order: 2,
      });
    }
    if (activeSet.has('SP500') && spBench.length === dates.length) {
      const spBase = spBench[0] || (equityData.initial_capital || 10000);
      datasets.push({
        label: isPctMode ? 'S&P 500 Buy & Hold (%)' : 'S&P 500 Buy & Hold ($)',
        data: isPctMode ? spBench.map(v => Number((((v - spBase) / (spBase || 1)) * 100).toFixed(2))) : spBench,
        bmId: 'SP500',
        borderColor: '#B388FF',
        borderWidth: 1.8,
        borderDash: [3, 3],
        backgroundColor: 'transparent',
        fill: false,
        tension: 0.2,
        pointRadius: 0,
        pointHoverRadius: 5,
        pointHoverBackgroundColor: '#B388FF',
        yAxisID: isDualMode ? 'yBenchmarks' : 'y',
        order: 3,
      });
    }
  }

  // Scales Configuration
  let scalesConfig = {
    x: {
      grid: { color: 'rgba(255, 255, 255, 0.04)' },
      ticks: {
        color: '#78909C',
        font: { family: 'JetBrains Mono', size: 10 },
        maxTicksLimit: 12,
      }
    }
  };

  if (isDualMode) {
    scalesConfig.yStrategy = {
      type: 'linear',
      position: 'left',
      grid: { color: 'rgba(0, 240, 255, 0.08)' },
      ticks: {
        color: '#00F0FF',
        font: { family: 'JetBrains Mono', size: 11 },
        callback: function (val) {
          if (val >= 1e6) return `$${(val / 1e6).toFixed(2)}M`;
          if (val >= 1e3) return `$${(val / 1e3).toFixed(1)}k`;
          return `$${val.toFixed(0)}`;
        }
      },
      title: {
        display: true,
        text: 'Strategy Equity ($)',
        color: '#00F0FF',
        font: { family: 'Outfit', size: 11, weight: 600 }
      }
    };
    scalesConfig.yBenchmarks = {
      type: 'linear',
      position: 'right',
      grid: { drawOnChartArea: false },
      ticks: {
        color: '#B0BEC5',
        font: { family: 'JetBrains Mono', size: 11 },
        callback: function (val) {
          if (val >= 1e6) return `$${(val / 1e6).toFixed(2)}M`;
          if (val >= 1e3) return `$${(val / 1e3).toFixed(1)}k`;
          return `$${val.toFixed(0)}`;
        }
      },
      title: {
        display: true,
        text: 'Benchmark Value ($)',
        color: '#B0BEC5',
        font: { family: 'Outfit', size: 11, weight: 600 }
      }
    };
  } else if (isPctMode) {
    scalesConfig.y = {
      position: 'right',
      grid: { color: 'rgba(255, 255, 255, 0.05)' },
      ticks: {
        color: '#00F0FF',
        font: { family: 'JetBrains Mono', size: 11 },
        callback: function (val) {
          return `${val >= 0 ? '+' : ''}${val.toFixed(0)}%`;
        }
      },
      title: {
        display: true,
        text: 'Cumulative Return (%)',
        color: '#00F0FF',
        font: { family: 'Outfit', size: 11, weight: 600 }
      }
    };
  } else if (isLogMode) {
    scalesConfig.y = {
      type: 'logarithmic',
      position: 'right',
      grid: { color: 'rgba(255, 255, 255, 0.05)' },
      ticks: {
        color: '#00F0FF',
        font: { family: 'JetBrains Mono', size: 11 },
        callback: function (val) {
          if (val >= 1e6) return `$${(val / 1e6).toFixed(1)}M`;
          if (val >= 1e3) return `$${(val / 1e3).toFixed(0)}k`;
          return `$${val}`;
        }
      },
      title: {
        display: true,
        text: 'Logarithmic Equity Scale ($)',
        color: '#78909C',
        font: { family: 'Outfit', size: 11, weight: 600 }
      }
    };
  } else {
    // Linear Dollar
    scalesConfig.y = {
      position: 'right',
      grid: { color: 'rgba(255, 255, 255, 0.05)' },
      ticks: {
        color: '#00F0FF',
        font: { family: 'JetBrains Mono', size: 11 },
        callback: function (val) {
          if (val >= 1e6) return `$${(val / 1e6).toFixed(2)}M`;
          if (val >= 1e3) return `$${(val / 1e3).toFixed(1)}k`;
          return `$${val}`;
        }
      },
      title: {
        display: true,
        text: 'Equity / Value ($)',
        color: '#00F0FF',
        font: { family: 'Outfit', size: 11, weight: 600 }
      }
    };
  }

  // Smooth dataset update if chart already exists with same scale mode and labels
  if (perfEquityChartInstance &&
      perfEquityChartInstance._perfScaleMode === scaleMode &&
      perfEquityChartInstance.data.labels &&
      perfEquityChartInstance.data.labels.length === dates.length) {
    perfEquityChartInstance.data.datasets = datasets;
    perfEquityChartInstance.options.scales = scalesConfig;
    perfEquityChartInstance.update();
    return;
  }

  if (perfEquityChartInstance) {
    perfEquityChartInstance.destroy();
    perfEquityChartInstance = null;
  }

  perfEquityChartInstance = new Chart(ctx, {
    type: 'line',
    data: {
      labels: dates,
      datasets: datasets,
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: {
        mode: 'index',
        intersect: false,
      },
      plugins: {
        legend: {
          display: true,
          position: 'top',
          labels: {
            color: '#B0BEC5',
            font: { family: 'Outfit', size: 12, weight: 600 },
            usePointStyle: true,
            boxWidth: 8,
          },
        },
        tooltip: {
          backgroundColor: 'rgba(10, 15, 29, 0.95)',
          titleColor: '#FFFFFF',
          bodyColor: '#ECEFF1',
          borderColor: 'rgba(0, 240, 255, 0.4)',
          borderWidth: 1,
          padding: 12,
          boxPadding: 6,
          usePointStyle: true,
          callbacks: {
            label: function (context) {
              const val = context.raw || 0;
              const idx = context.dataIndex;
              if (isPctMode) {
                let dollarVal = 0;
                if (context.datasetIndex === 0) {
                  dollarVal = equity[idx] || 0;
                } else {
                  const bmId = context.dataset.bmId;
                  if (bmId && bms[bmId] && bms[bmId].series) {
                    dollarVal = bms[bmId].series[idx] || 0;
                  }
                }
                return `${context.dataset.label}: ${val >= 0 ? '+' : ''}${Number(val).toFixed(2)}% ($${Number(dollarVal).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })})`;
              } else {
                const initial = (context.datasetIndex === 0) ? (equity[0] || 10000) : ((context.dataset.bmId && bms[context.dataset.bmId]?.series[0]) || 10000);
                const ret = ((val - initial) / (initial || 1)) * 100;
                return `${context.dataset.label}: $${Number(val).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })} (${ret >= 0 ? '+' : ''}${ret.toFixed(1)}%)`;
              }
            }
          }
        }
      },
      scales: scalesConfig,
    }
  });
  perfEquityChartInstance._perfScaleMode = scaleMode;
}

function renderPerformanceDrawdownChart(drawdownData) {
  const canvas = document.getElementById('perfDrawdownChart');
  if (!canvas) return;

  if (perfDrawdownChartInstance) {
    perfDrawdownChartInstance.destroy();
    perfDrawdownChartInstance = null;
  }

  const dates = drawdownData.dates || [];
  const dd = drawdownData.drawdown || [];

  const ctx = canvas.getContext('2d');
  const ddGradient = ctx.createLinearGradient(0, 0, 0, 120);
  ddGradient.addColorStop(0, 'rgba(255, 23, 68, 0.0)');
  ddGradient.addColorStop(1, 'rgba(255, 23, 68, 0.35)');

  perfDrawdownChartInstance = new Chart(ctx, {
    type: 'line',
    data: {
      labels: dates,
      datasets: [
        {
          label: 'Underwater Drawdown (%)',
          data: dd,
          borderColor: '#FF1744',
          borderWidth: 1.5,
          backgroundColor: ddGradient,
          fill: true,
          tension: 0.15,
          pointRadius: 0,
          pointHoverRadius: 4,
          pointHoverBackgroundColor: '#FF1744',
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: 'rgba(10, 15, 29, 0.95)',
          titleColor: '#FFFFFF',
          bodyColor: '#FF5252',
          borderColor: 'rgba(255, 23, 68, 0.4)',
          borderWidth: 1,
          padding: 8,
          callbacks: {
            label: (ctx) => `Drawdown: ${Number(ctx.raw).toFixed(2)}%`
          }
        }
      },
      scales: {
        x: {
          display: false,
        },
        y: {
          position: 'right',
          max: 0,
          grid: { color: 'rgba(255, 255, 255, 0.04)' },
          ticks: {
            color: '#FF5252',
            font: { family: 'JetBrains Mono', size: 9 },
            callback: (v) => `${v}%`,
          }
        }
      }
    }
  });
}

// --- Risk-Managed Portfolio (Trade Brain) charts -----------------------------------------------------------
let pbEquityChartInstance = null;
let pbDrawdownChartInstance = null;
const PB_COLORS = ['#00F0FF', '#FFB300', '#9E9E9E'];

function pbChartOptions(yTitle, isLog, pctTicks) {
  return {
    responsive: true,
    maintainAspectRatio: false,
    interaction: { mode: 'index', intersect: false },
    plugins: {
      legend: { display: true, position: 'top', labels: { color: '#B0BEC5', font: { family: 'Outfit', size: 12, weight: 600 }, usePointStyle: true, boxWidth: 8 } },
      tooltip: {
        backgroundColor: 'rgba(10, 15, 29, 0.95)', titleColor: '#FFFFFF', bodyColor: '#ECEFF1', borderColor: 'rgba(0, 240, 255, 0.4)', borderWidth: 1, padding: 12,
        callbacks: {
          label: (c) => pctTicks ? `${c.dataset.label}: ${(c.raw * 100).toFixed(1)}%` : `${c.dataset.label}: ${Number(c.raw).toFixed(2)}x`,
        },
      },
    },
    scales: {
      x: { grid: { color: 'rgba(255,255,255,0.04)' }, ticks: { color: '#90A4AE', maxTicksLimit: 10, font: { family: 'JetBrains Mono', size: 10 } } },
      y: {
        type: isLog ? 'logarithmic' : 'linear', position: 'right', grid: { color: 'rgba(255,255,255,0.05)' },
        ticks: { color: '#00F0FF', font: { family: 'JetBrains Mono', size: 11 }, callback: (v) => pctTicks ? `${(v * 100).toFixed(0)}%` : `${v}x` },
        title: { display: true, text: yTitle, color: '#00F0FF', font: { family: 'Outfit', size: 11, weight: 600 } },
      },
    },
  };
}

function renderPortfolioCharts(chart, names) {
  const eqCanvas = document.getElementById('pbEquityChart');
  const ddCanvas = document.getElementById('pbDrawdownChart');
  if (!eqCanvas || !ddCanvas || !chart || !chart.dates) return;
  const mk = (src) => names.map((n, i) => ({
    label: n, data: (src[n] || []), borderColor: PB_COLORS[i % PB_COLORS.length], backgroundColor: 'transparent',
    borderWidth: i === 0 ? 2.4 : 1.6, pointRadius: 0, tension: 0.1, borderDash: i === 2 ? [5, 4] : [],
  }));
  if (pbEquityChartInstance) pbEquityChartInstance.destroy();
  if (pbDrawdownChartInstance) pbDrawdownChartInstance.destroy();
  pbEquityChartInstance = new Chart(eqCanvas.getContext('2d'), {
    type: 'line', data: { labels: chart.dates, datasets: mk(chart.equity) }, options: pbChartOptions('Growth of 1', true, false),
  });
  pbDrawdownChartInstance = new Chart(ddCanvas.getContext('2d'), {
    type: 'line', data: { labels: chart.dates, datasets: mk(chart.drawdown) }, options: pbChartOptions('Drawdown', false, true),
  });
}
