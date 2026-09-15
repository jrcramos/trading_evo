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

  const isLong = signal.direction === 'LONG';
  const isShort = signal.direction === 'SHORT';
  const mainColor = isLong ? '#00E676' : (isShort ? '#FF1744' : '#94A3B8');

  // Base datasets
  const datasets = [
    // 1. P95 Upper Bound (fills down to P5 for the 90% outer cloud)
    {
      label: 'P95 Extreme High',
      data: p95Data,
      borderColor: 'transparent',
      backgroundColor: 'rgba(99, 102, 241, 0.12)',
      fill: '+4', // Fills down to P5 (dataset index 4)
      pointRadius: 0,
      tension: 0.3,
    },
    // 2. P75 Core High (fills down to P25 for the 50% core cloud)
    {
      label: 'P75 Core High',
      data: p75Data,
      borderColor: 'transparent',
      backgroundColor: isLong ? 'rgba(0, 230, 118, 0.22)' : 'rgba(255, 23, 68, 0.20)',
      fill: '+2', // Fills down to P25 (dataset index 3)
      pointRadius: 0,
      tension: 0.3,
    },
    // 3. P50 Median Forecast Line
    {
      label: 'P50 Median Forecast',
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
    // 4. P25 Core Low
    {
      label: 'P25 Core Low',
      data: p25Data,
      borderColor: 'transparent',
      backgroundColor: 'transparent',
      pointRadius: 0,
      tension: 0.3,
    },
    // 5. P5 Extreme Low
    {
      label: 'P5 Extreme Low',
      data: p5Data,
      borderColor: 'transparent',
      backgroundColor: 'transparent',
      pointRadius: 0,
      tension: 0.3,
    },
    // 6. Mean Analog Path
    {
      label: 'Analog Mean Path',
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


