"""Verification tests for Group 1: Studio chart types, 1D/1W/1M aggregation, log/pct scales, plugins/hooks, and axis drag/2D pan."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
NODE = shutil.which("node")

CHARTS_JS = (WEB / "js" / "charts.js").resolve()
SCALES_TYPES_JS = (WEB / "js" / "app" / "14_studio_scales_types.js").resolve()


def test_scales_types_script_is_plain_browser_script():
    assert SCALES_TYPES_JS.exists(), "web/js/app/14_studio_scales_types.js must exist"
    src = SCALES_TYPES_JS.read_text(encoding="utf-8")
    assert not any(
        line.lstrip().startswith(("import ", "export "))
        for line in src.splitlines()
    ), "14_studio_scales_types.js must be a plain browser script without ES module import/export"


@pytest.mark.skipif(NODE is None, reason="Node.js is not installed")
def test_node_check_on_group1_scripts():
    for path in (CHARTS_JS, SCALES_TYPES_JS):
        res = subprocess.run([NODE, "--check", str(path)], capture_output=True, text=True, timeout=60)
        assert res.returncode == 0, f"{path.name} failed node --check:\n{res.stderr or res.stdout}"


@pytest.mark.skipif(NODE is None, reason="Node.js is not installed")
def test_chart_types_scales_hooks_and_plugins_in_node(tmp_path):
    harness = tmp_path / "charts_harness.js"
    harness.write_text(
        f"""
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');

function makeGradientRecorder() {{
  const stops = [];
  return {{
    stops,
    addColorStop(offset, color) {{
      stops.push({{ offset, color }});
    }},
  }};
}}

function makeMockCtx() {{
  const calls = [];
  return {{
    calls,
    strokeStyle: '',
    fillStyle: '',
    lineWidth: 1,
    save() {{ calls.push(['save']); }},
    restore() {{ calls.push(['restore']); }},
    beginPath() {{ calls.push(['beginPath']); }},
    rect(x, y, w, h) {{ calls.push(['rect', x, y, w, h]); }},
    clip() {{ calls.push(['clip']); }},
    setLineDash(d) {{ calls.push(['setLineDash', d]); }},
    moveTo(x, y) {{ calls.push(['moveTo', x, y]); }},
    lineTo(x, y) {{ calls.push(['lineTo', x, y]); }},
    stroke() {{ calls.push(['stroke', this.strokeStyle]); }},
    createLinearGradient(x0, y0, x1, y1) {{
      const g = makeGradientRecorder();
      calls.push(['createLinearGradient', x0, y0, x1, y1, g]);
      return g;
    }},
  }};
}}

const mainCtx = makeMockCtx();
const mainCanvas = {{
  id: 'studioMainChart',
  getContext() {{ return mainCtx; }},
}};

const chartsCreated = [];
class MockChart {{
  constructor(ctx, config) {{
    this.ctx = ctx;
    this.config = config;
    this.data = config.data;
    this.options = config.options;
    this.plugins = config.plugins || [];
    this.chartArea = {{ left: 20, right: 820, top: 20, bottom: 420, width: 800, height: 400 }};
    const yMin = config.options?.scales?.y?.min ?? 10;
    const yMax = config.options?.scales?.y?.max ?? 200;
    const nBars = (config.data?.labels || []).length || 1;
    this.scales = {{
      x: {{
        min: 0,
        max: nBars - 1,
        getPixelForValue: (v) => 20 + (Number(v) / Math.max(1, nBars - 1)) * 800,
      }},
      y: {{
        type: config.options?.scales?.y?.type || 'linear',
        min: yMin,
        max: yMax,
        getPixelForValue: (v) => {{
          if (config.options?.scales?.y?.type === 'logarithmic') {{
            const lo = Math.log(Math.max(1e-6, yMin));
            const hi = Math.log(Math.max(1e-6, yMax));
            return 420 - ((Math.log(Math.max(1e-6, v)) - lo) / Math.max(1e-9, hi - lo)) * 400;
          }}
          return 420 - ((Number(v) - yMin) / Math.max(1e-9, yMax - yMin)) * 400;
        }},
      }},
    }};
    this._metaByIdx = config.data.datasets.map((ds) => ({{
      data: (ds.data || []).map((_, idx) => ({{
        x: 20 + (idx / Math.max(1, nBars - 1)) * 800,
        width: 12,
      }})),
    }}));
    chartsCreated.push(this);
  }}
  getDatasetMeta(idx) {{ return this._metaByIdx[idx]; }}
  update() {{}}
  destroy() {{ this._destroyed = true; }}
  static getChart() {{ return null; }}
}}

const sandbox = {{
  console,
  Math,
  Date,
  JSON,
  Number,
  String,
  Array,
  Set,
  Map,
  Object,
  isNaN,
  isFinite,
  parseInt,
  parseFloat,
  setTimeout: (fn) => fn(),
  Chart: MockChart,
  document: {{
    getElementById: (id) => (id === 'studioMainChart' ? mainCanvas : null),
  }},
}};
sandbox.window = sandbox;
vm.createContext(sandbox);

const chartsCode = fs.readFileSync({json.dumps(str(CHARTS_JS))}, 'utf8');
vm.runInContext(chartsCode, sandbox);

// Sample 5-bar OHLC dataset + forecast
const sampleData = {{
  asset_id: 'TEST',
  max_price: 160,
  dates: ['2025-01-01', '2025-01-02', '2025-01-03', '2025-01-06', '2025-01-07'],
  ohlcv: {{
    open:   [100, 108, 120, 90, 95],
    high:   [112, 124, 125, 105, 115],
    low:    [96,  104, 88,  85,  92],
    close:  [110, 120, 90,  100, 112],
    volume: [1000, 1200, 1500, 1100, 1300],
  }},
  indicators: {{}},
  forecast: {{
    forward_dates: ['2025-01-08', '2025-01-09'],
    p5:  [105, 102],
    p25: [110, 112],
    p50: [115, 121],
    p75: [120, 128],
    p95: [130, 138],
    analogs: [
      {{ rank: 1, match_date: '2020-05-01', similarity: 0.91, terminal_return_pct: 10.0, trajectory: [116, 123.2] }},
    ],
  }},
}};

// 1. Heikin Ashi math verification
const ha = sandbox.computeHeikinAshi(
  sampleData.ohlcv.open,
  sampleData.ohlcv.high,
  sampleData.ohlcv.low,
  sampleData.ohlcv.close
);
// Bar 0: O=100, H=112, L=96, C=110 -> HA_C = 418/4 = 104.5, HA_O = (100+110)/2 = 105
assert.strictEqual(ha.close[0], 104.5);
assert.strictEqual(ha.open[0], 105);
assert.strictEqual(ha.high[0], Math.max(112, 105, 104.5));
assert.strictEqual(ha.low[0], Math.min(96, 105, 104.5));
// Bar 1: O=108, H=124, L=104, C=120 -> HA_C = 456/4 = 114, HA_O = (105+104.5)/2 = 104.75
assert.strictEqual(ha.close[1], 114);
assert.strictEqual(ha.open[1], 104.75);
assert.strictEqual(ha.high[1], 124);
assert.strictEqual(ha.low[1], 104);

sandbox.renderStudioMainChart(sampleData, {{ chartType: 'heikin_ashi', scaleMode: 'price' }});
let chart = sandbox.studioMainChartInstance;
assert.ok(chart, 'Heikin Ashi chart created');
assert.strictEqual(chart.data.datasets[0].isCandlestick, true);
assert.strictEqual(chart.data.datasets[0].isHeikinAshi, true);
assert.deepStrictEqual(Array.from(chart.data.datasets[0].data[0]), [104.5, 105]);
assert.deepStrictEqual(Array.from(chart.data.datasets[0].data[1]), [104.75, 114]);
const wickPluginHA = chart.plugins.find(p => p.id === 'candlestickWicks');
assert.ok(wickPluginHA, 'candlestickWicks plugin included for Heikin Ashi');
mainCtx.calls.length = 0;
wickPluginHA.afterDatasetDraw(chart, {{ index: 0 }});
assert.strictEqual(mainCtx.calls.filter(c => c[0] === 'stroke').length, 5, 'Draws 5 HA wicks');

// 2. Hollow Candles verification
sandbox.renderStudioMainChart(sampleData, {{ chartType: 'hollow_candles', scaleMode: 'price' }});
chart = sandbox.studioMainChartInstance;
const hollowDs = chart.data.datasets[0];
assert.strictEqual(hollowDs.isHollowCandle, true);
assert.strictEqual(hollowDs.borderWidth, 1.5);
assert.strictEqual(hollowDs.borderSkipped, false);
// Bar 0 is bullish (110 >= 100) -> transparent fill + green border
assert.strictEqual(hollowDs.backgroundColor[0], 'transparent');
assert.strictEqual(hollowDs.borderColor[0], '#00E676');
// Bar 2 is bearish (90 < 120) -> solid red fill
assert.notStrictEqual(hollowDs.backgroundColor[2], 'transparent');
assert.strictEqual(hollowDs.borderColor[2], '#FF1744');
const wickPluginHollow = chart.plugins.find(p => p.id === 'candlestickWicks');
mainCtx.calls.length = 0;
wickPluginHollow.afterDatasetDraw(chart, {{ index: 0 }});
// Bullish hollow candle splits into upper + lower wick segments without drawing inside the hollow body
const bar0OpenY = chart.scales.y.getPixelForValue(100);
const bar0CloseY = chart.scales.y.getPixelForValue(110);
const firstTwoMoves = mainCtx.calls.filter(c => c[0] === 'moveTo' || c[0] === 'lineTo').slice(0, 4);
assert.ok(firstTwoMoves.some(c => Math.abs(c[2] - bar0CloseY) < 1e-6), 'Upper wick stops at body top');
assert.ok(firstTwoMoves.some(c => Math.abs(c[2] - bar0OpenY) < 1e-6), 'Lower wick starts at body bottom');

// 3. OHLC Bars plugin verification
sandbox.renderStudioMainChart(sampleData, {{ chartType: 'ohlc_bars', scaleMode: 'price' }});
chart = sandbox.studioMainChartInstance;
assert.strictEqual(chart.data.datasets[0].isOhlcBar, true);
const ohlcPlugin = chart.plugins.find(p => p.id === 'studioOhlcBars');
assert.ok(ohlcPlugin, 'studioOhlcBars plugin attached');
mainCtx.calls.length = 0;
ohlcPlugin.afterDatasetDraw(chart, {{ index: 0 }});
// 5 bars * 3 line segments each (H-L stem, O left tick, C right tick) = 15 moveTo calls
assert.strictEqual(mainCtx.calls.filter(c => c[0] === 'moveTo').length, 15, 'Draws stem + O tick + C tick per bar');
assert.strictEqual(mainCtx.calls.filter(c => c[0] === 'stroke').length, 5);

// 4. Baseline chart verification (explicit baselinePrice and default first visible close)
sandbox.renderStudioMainChart(sampleData, {{ chartType: 'baseline', baselinePrice: 105, scaleMode: 'price' }});
chart = sandbox.studioMainChartInstance;
const blDs = chart.data.datasets[0];
assert.strictEqual(blDs.isBaseline, true);
assert.strictEqual(blDs.baselineValue, 105);
assert.strictEqual(blDs.fill.value, 105);
const borderGrad = blDs.borderColor({{ chart }});
assert.ok(borderGrad.stops.some(s => s.color === '#00E676') && borderGrad.stops.some(s => s.color === '#FF1744'), 'Baseline border gradient has green above and rose below');
const bgGrad = blDs.backgroundColor({{ chart }});
assert.ok(bgGrad.stops.length === 4, 'Baseline fill gradient has 4 split stops');
const blPlugin = chart.plugins.find(p => p.id === 'studioBaselineRule');
assert.ok(blPlugin, 'studioBaselineRule plugin attached');
mainCtx.calls.length = 0;
blPlugin.afterDatasetsDraw(chart);
assert.ok(mainCtx.calls.some(c => c[0] === 'setLineDash' && c[1][0] === 5), 'Draws dashed baseline rule');

// Default baseline falls back to first visible close (110)
sandbox.renderStudioMainChart(sampleData, {{ chartType: 'baseline', scaleMode: 'price' }});
assert.strictEqual(sandbox.studioMainChartInstance.data.datasets[0].baselineValue, 110);

// 5. Log scale verification (including wide 10x range guard min > 0)
const wideLogData = {{
  asset_id: 'WIDE',
  max_price: 1000,
  dates: ['2025-01-01', '2025-01-02', '2025-01-03'],
  ohlcv: {{
    open:  [10, 100, 900],
    high:  [12, 120, 1000],
    low:   [10, 95,  850],
    close: [11, 110, 950],
    volume: [100, 200, 300],
  }},
}};
sandbox.renderStudioMainChart(wideLogData, {{ chartType: 'candlestick', scaleMode: 'log' }});
chart = sandbox.studioMainChartInstance;
assert.strictEqual(chart.options.scales.y.type, 'logarithmic');
assert.ok(chart.options.scales.y.min > 0, 'Log scale min must stay strictly > 0 even on 100x span');
const logTickStr = chart.options.scales.y.ticks.callback(100, 0, [{{ value: 10 }}, {{ value: 100 }}, {{ value: 1000 }}]);
assert.ok(logTickStr.startsWith('$'), 'Log scale ticks formatted in dollars: ' + logTickStr);

// 6. Percentage scale verification (historical + forecast + negative values + ticks + tooltips)
sandbox.renderStudioMainChart(sampleData, {{
  chartType: 'line',
  scaleMode: 'pct',
  cone: true,
  p50: true,
  analogs: true,
}});
chart = sandbox.studioMainChartInstance;
assert.strictEqual(chart.options.scales.y.type, 'linear');
const pctPriceData = chart.data.datasets[0].data;
// baseP = 110 -> bar 0: 0%, bar 1: (120/110-1)*100 = +9.0909%, bar 2: (90/110-1)*100 = -18.1818%
assert.ok(Math.abs(pctPriceData[0] - 0) < 1e-9);
assert.ok(Math.abs(pctPriceData[1] - ((120 / 110 - 1) * 100)) < 1e-6);
assert.ok(Math.abs(pctPriceData[2] - ((90 / 110 - 1) * 100)) < 1e-6);
assert.ok(chart.options.scales.y.min < 0, 'Negative % returns must not be clamped to 0');

// Verify forecast P50 and analog are also indexed to % from baseP = 110
const p50Ds = chart.data.datasets.find(d => d.indicatorId === 'pred_p50');
assert.ok(p50Ds, 'P50 dataset present');
assert.ok(Math.abs(p50Ds.data[5] - ((115 / 110 - 1) * 100)) < 1e-6, 'Forecast Day+1 P50 indexed to %');
assert.ok(Math.abs(p50Ds.data[6] - ((121 / 110 - 1) * 100)) < 1e-6, 'Forecast Day+2 P50 indexed to %');
const analogDs = chart.data.datasets.find(d => d.indicatorId === 'analog_1');
assert.ok(analogDs, 'Analog dataset present');
assert.ok(Math.abs(analogDs.data[5] - ((116 / 110 - 1) * 100)) < 1e-6, 'Analog Day+1 indexed to %');

// Verify Y-axis tick and tooltip formatting as +X.XX%
const pctTickPos = chart.options.scales.y.ticks.callback(12.345);
const pctTickNeg = chart.options.scales.y.ticks.callback(-4.5);
assert.strictEqual(pctTickPos, '+12.35%');
assert.strictEqual(pctTickNeg, '-4.50%');
const ttLine = chart.options.plugins.tooltip.callbacks.label({{
  dataset: chart.data.datasets[0],
  dataIndex: 1,
  parsed: {{ y: pctPriceData[1] }},
}});
assert.ok(ttLine.includes('+9.09%'), 'Tooltip formats pct as +X.XX%, got: ' + ttLine);

// 7. StudioChartPlugins & StudioDatasetHooks verification
let hookCalled = false;
let capturedHelpers = null;
const customPlugin = {{ id: 'customGroupPlugin', afterDraw() {{}} }};
sandbox.StudioChartPlugins = [customPlugin, null, 'invalid'];
sandbox.StudioDatasetHooks = [
  (data, layerConfig, datasets, helpers) => {{
    hookCalled = true;
    capturedHelpers = helpers;
    datasets.push({{ label: 'Hook Overlay', data: helpers.padHist(helpers.calculateSMA(helpers.histClose, 2)), order: 99 }});
  }},
];
sandbox.renderStudioMainChart(sampleData, {{ chartType: 'line', scaleMode: 'price', p50: true }});
chart = sandbox.studioMainChartInstance;
assert.strictEqual(hookCalled, true, 'StudioDatasetHooks invoked');
const expectedHelperKeys = [
  'totalLen', 'nHist', 'nFwd', 'histDates', 'allLabels',
  'histOpen', 'histHigh', 'histLow', 'histClose',
  'isNorm', 'maxPrice', 'padHist', 'calculateEMA', 'calculateSMA',
];
for (const k of expectedHelperKeys) {{
  assert.ok(k in capturedHelpers, 'Missing helper key: ' + k);
}}
assert.strictEqual(capturedHelpers.nHist, 5);
assert.strictEqual(capturedHelpers.nFwd, 2);
assert.strictEqual(capturedHelpers.totalLen, 11); // 5 hist + 2 fwd + 4 padding
assert.ok(chart.data.datasets.some(d => d.label === 'Hook Overlay'), 'Hook dataset appended');
assert.ok(chart.plugins.some(p => p.id === 'customGroupPlugin'), 'Valid StudioChartPlugins included');
assert.ok(!chart.plugins.some(p => p === null || typeof p === 'string'), 'Invalid plugins filtered out');
sandbox.StudioChartPlugins = [];
sandbox.StudioDatasetHooks = [];

// 8. studioFitPriceAxis & $manualYScale guard
chart.$manualYScale = {{ min: 50, max: 250 }};
chart.options.scales.y.min = 50;
chart.options.scales.y.max = 250;
sandbox.studioFitPriceAxis(chart, 1, 3);
assert.strictEqual(chart.options.scales.y.min, 50, 'studioFitPriceAxis skips when $manualYScale is set');
assert.strictEqual(chart.options.scales.y.max, 250);
sandbox.studioFitPriceAxis(chart, null, null, true);
assert.strictEqual(chart.$manualYScale, null, 'studioFitPriceAxis(chart, null, null, true) resets $manualYScale');
assert.notStrictEqual(chart.options.scales.y.min, 50, 'studioFitPriceAxis refits Y after reset');

console.log('CHARTS_OK');
""",
        encoding="utf-8",
    )
    res = subprocess.run([NODE, str(harness)], capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, f"Charts Node harness failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "CHARTS_OK" in res.stdout


@pytest.mark.skipif(NODE is None, reason="Node.js is not installed")
def test_interval_aggregation_dom_and_axis_pan_in_node(tmp_path):
    harness = tmp_path / "studio_scales_types_harness.js"
    harness.write_text(
        f"""
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');

function makeClassList(initial = []) {{
  const set = new Set(initial);
  return {{
    add(...c) {{ c.forEach(x => set.add(x)); }},
    remove(...c) {{ c.forEach(x => set.delete(x)); }},
    toggle(c, force) {{
      if (force === undefined) {{
        if (set.has(c)) {{ set.delete(c); return false; }}
        set.add(c); return true;
      }}
      if (force) set.add(c); else set.delete(c);
      return !!force;
    }},
    contains(c) {{ return set.has(c); }},
  }};
}}

const elementsById = {{}};
function makeEl(tag, id = '', initialClasses = [], attrs = {{}}) {{
  const listeners = {{}};
  const el = {{
    tagName: (tag || 'DIV').toUpperCase(),
    id,
    className: initialClasses.join(' '),
    classList: makeClassList(initialClasses),
    style: {{}},
    children: [],
    parentElement: null,
    _attrs: {{ ...attrs }},
    textContent: '',
    title: '',
    type: '',
    setAttribute(k, v) {{
      this._attrs[k] = String(v);
      if (k === 'id') {{
        this.id = String(v);
        elementsById[this.id] = this;
      }}
    }},
    getAttribute(k) {{
      return (k in this._attrs) ? this._attrs[k] : null;
    }},
    appendChild(child) {{
      child.parentElement = this;
      this.children.push(child);
      if (child.id) elementsById[child.id] = child;
      return child;
    }},
    insertBefore(newNode, refNode) {{
      newNode.parentElement = this;
      const idx = this.children.indexOf(refNode);
      if (idx === -1) this.children.push(newNode);
      else this.children.splice(idx, 0, newNode);
      if (newNode.id) elementsById[newNode.id] = newNode;
      return newNode;
    }},
    get nextSibling() {{
      if (!this.parentElement) return null;
      const idx = this.parentElement.children.indexOf(this);
      return (idx >= 0 && idx + 1 < this.parentElement.children.length) ? this.parentElement.children[idx + 1] : null;
    }},
    addEventListener(ev, fn, capture = false) {{
      const key = ev + (capture ? ':cap' : '');
      if (!listeners[key]) listeners[key] = [];
      listeners[key].push(fn);
    }},
    dispatch(ev, payload = {{}}, capture = null) {{
      let stopped = false;
      const eventObj = {{
        button: 0,
        shiftKey: false,
        pointerId: 1,
        ...payload,
        preventDefault() {{}},
        stopPropagation() {{ stopped = true; }},
        stopImmediatePropagation() {{ stopped = true; }},
      }};
      const runPhase = (capFlag) => {{
        const key = ev + (capFlag ? ':cap' : '');
        for (const fn of (listeners[key] || [])) {{
          if (stopped) break;
          fn(eventObj);
        }}
      }};
      if (capture === true) runPhase(true);
      else if (capture === false) runPhase(false);
      else {{ runPhase(true); if (!stopped) runPhase(false); }}
      return {{ stopped }};
    }},
    click() {{ this.dispatch('click'); }},
    querySelector(sel) {{
      return this.querySelectorAll(sel)[0] || null;
    }},
    querySelectorAll(sel) {{
      const res = [];
      const eqMatch = sel.match(/^\\[([^=]+)="([^"]+)"\\]$/);
      const hasMatch = sel.match(/^\\[([^=\\]]+)\\]$/);
      const walk = (node) => {{
        for (const ch of node.children) {{
          if (eqMatch && ch.getAttribute(eqMatch[1]) === eqMatch[2]) res.push(ch);
          else if (hasMatch && ch.getAttribute(hasMatch[1]) !== null) res.push(ch);
          walk(ch);
        }}
      }};
      walk(this);
      return res;
    }},
    getBoundingClientRect() {{ return {{ left: 0, top: 0, width: 900, height: 500, right: 900, bottom: 500 }}; }},
    setPointerCapture() {{}},
    releasePointerCapture() {{}},
  }};
  if (id) elementsById[id] = el;
  return el;
}}

// Build minimal Studio DOM matching web/index.html
const assetControl = makeEl('div', '', ['studio-asset-control']);
const horizonPills = makeEl('div', 'studio-horizon-pills', ['studio-horizon-pills']);
const scaleSwitch = makeEl('div', 'studio-scale-switch', ['studio-scale-switch']);
const btnScalePrice = makeEl('button', 'btn-scale-price', ['studio-scale-btn', 'active'], {{ 'data-scale': 'price' }});
const btnScaleNorm = makeEl('button', 'btn-scale-norm', ['studio-scale-btn'], {{ 'data-scale': 'norm' }});
scaleSwitch.appendChild(btnScalePrice);
scaleSwitch.appendChild(btnScaleNorm);

const chartTypeSwitch = makeEl('div', 'studio-chart-type-switch', ['studio-chart-type-switch']);
const btnChartCandles = makeEl('button', 'btn-chart-candles', ['studio-chart-type-btn', 'active'], {{ 'data-chart-type': 'candlestick' }});
const btnChartLine = makeEl('button', 'btn-chart-line', ['studio-chart-type-btn'], {{ 'data-chart-type': 'line' }});
chartTypeSwitch.appendChild(btnChartCandles);
chartTypeSwitch.appendChild(btnChartLine);

assetControl.appendChild(horizonPills);
assetControl.appendChild(scaleSwitch);
assetControl.appendChild(chartTypeSwitch);

const drawingCanvas = makeEl('canvas', 'studioDrawingCanvas');

const storage = new Map();
const winListeners = {{}};
let readoutCalls = [];
let reRenderCalls = 0;

// Mock chart instance + studioFitPriceAxis
const mockChart = {{
  chartArea: {{ left: 20, right: 820, top: 20, bottom: 420, width: 800, height: 400 }},
  data: {{ labels: Array.from({{ length: 100 }}, (_, i) => 'D' + i) }},
  options: {{
    scales: {{
      x: {{}},
      y: {{ min: 100, max: 200 }},
    }},
  }},
  scales: {{
    x: {{ min: 0, max: 99 }},
    y: {{ type: 'linear', min: 100, max: 200 }},
  }},
  $studioRange: {{
    lo: new Array(100).fill(100),
    hi: new Array(100).fill(200),
    isNorm: false,
    scaleMode: 'price',
  }},
  updateCount: 0,
  update() {{ this.updateCount++; }},
}};

const sandbox = {{
  console,
  Math,
  Date,
  JSON,
  Number,
  String,
  Array,
  Set,
  Map,
  Object,
  isNaN,
  isFinite,
  parseInt,
  parseFloat,
  setTimeout: (fn) => fn(),
  localStorage: {{
    getItem: (k) => (storage.has(k) ? storage.get(k) : null),
    setItem: (k, v) => storage.set(k, String(v)),
    removeItem: (k) => storage.delete(k),
  }},
  StudioState: {{
    selectedAsset: 'BTC',
    horizon: '1y',
    scaleMode: 'price',
    chartType: 'candlestick',
    data: null,
  }},
  studioMainChartInstance: mockChart,
  studioFitPriceAxis(chart, min, max) {{
    if (!chart) return;
    if (min === null && max === null) {{
      chart.$manualYScale = null;
    }} else if (chart.$manualYScale) {{
      return;
    }}
    chart.options.scales.y.min = 95;
    chart.options.scales.y.max = 205;
  }},
  updateStudioReadouts(d) {{
    readoutCalls.push(d);
  }},
  triggerStudioReRender() {{
    reRenderCalls++;
  }},
  showToast() {{}},
  addEventListener(ev, fn) {{
    if (!winListeners[ev]) winListeners[ev] = [];
    winListeners[ev].push(fn);
  }},
  dispatchWindow(ev, payload = {{}}) {{
    const e = {{ button: 0, shiftKey: false, pointerId: 1, ...payload, preventDefault() {{}}, stopPropagation() {{}}, stopImmediatePropagation() {{}} }};
    for (const fn of (winListeners[ev] || [])) fn(e);
  }},
  document: {{
    readyState: 'complete',
    getElementById: (id) => elementsById[id] || null,
    createElement: (tag) => makeEl(tag),
    querySelector: (sel) => (sel === '#tab-studio .studio-asset-control' ? assetControl : null),
    querySelectorAll: () => [],
    addEventListener() {{}},
  }},
}};
sandbox.window = sandbox;
vm.createContext(sandbox);

const code = fs.readFileSync({json.dumps(str(SCALES_TYPES_JS))}, 'utf8');
vm.runInContext(code, sandbox);

// 1. Verify injected DOM controls and idempotency
assert.ok(elementsById['studio-interval-switch'], '#studio-interval-switch injected');
assert.ok(elementsById['btn-interval-1d'] && elementsById['btn-interval-1w'] && elementsById['btn-interval-1m'], '1D/1W/1M buttons injected');
assert.ok(elementsById['btn-chart-heikin-ashi'], 'Heikin Ashi button injected');
assert.ok(elementsById['btn-chart-hollow'], 'Hollow Candles button injected');
assert.ok(elementsById['btn-chart-ohlc'], 'OHLC Bars button injected');
assert.ok(elementsById['btn-chart-baseline'], 'Baseline button injected');
assert.ok(elementsById['btn-scale-log'], '#btn-scale-log injected');
assert.ok(elementsById['btn-scale-pct'], '#btn-scale-pct injected');
assert.ok(elementsById['btn-scale-auto'], '#btn-scale-auto injected');
const childCountBefore = assetControl.children.length;
sandbox.initStudioScalesAndTypes();
assert.strictEqual(assetControl.children.length, childCountBefore, 'Idempotent DOM injection');

// 2. Verify button clicks sync StudioState, localStorage, and active classes
elementsById['btn-chart-heikin-ashi'].click();
assert.strictEqual(sandbox.StudioState.chartType, 'heikin_ashi');
assert.strictEqual(storage.get('studio_chart_type'), 'heikin_ashi');
assert.ok(elementsById['btn-chart-heikin-ashi'].classList.contains('active'));
assert.ok(!btnChartCandles.classList.contains('active'));

elementsById['btn-scale-log'].click();
assert.strictEqual(sandbox.StudioState.scaleMode, 'log');
assert.strictEqual(storage.get('studio_scale_mode'), 'log');
assert.ok(elementsById['btn-scale-log'].classList.contains('active'));
assert.ok(!btnScalePrice.classList.contains('active'));

elementsById['btn-scale-pct'].click();
assert.strictEqual(sandbox.StudioState.scaleMode, 'pct');
assert.strictEqual(storage.get('studio_scale_mode'), 'pct');
assert.ok(elementsById['btn-scale-pct'].classList.contains('active'));
assert.ok(!elementsById['btn-scale-log'].classList.contains('active'));

// 3. Verify 1W (ISO week, including year boundary 2024-12-30..2025-01-03) and 1M aggregation + _rawDailyData
const dailySample = {{
  asset_id: 'BTC',
  horizon: '1y',
  max_price: 200,
  dates: [
    '2024-12-30', '2024-12-31', '2025-01-02', // ISO 2025-W01 (spans Dec/Jan!)
    '2025-01-06', '2025-01-08',               // ISO 2025-W02 (Jan)
    '2025-02-03', '2025-02-04',               // ISO 2025-W06 (Feb)
  ],
  ohlcv: {{
    open:   [100, 102, 104, 110, 115, 130, 140],
    high:   [105, 108, 120, 118, 125, 145, 150],
    low:    [95,  99,  101, 107, 112, 128, 135],
    close:  [102, 104, 110, 115, 122, 140, 148],
    volume: [10,  20,  30,  40,  50,  60,  70],
  }},
  indicators: {{
    RSI_norm_14: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
    short_tail: [0.8, 0.9], // shorter array right-aligned to last 2 days
  }},
  forecast: {{ p50: [150, 152] }},
}};

const wAgg = sandbox.aggregateStudioData(dailySample, '1w');
assert.strictEqual(wAgg.dates.length, 3, '3 ISO weeks (2025-W01, 2025-W02, 2025-W06)');
assert.deepStrictEqual(Array.from(wAgg.period_keys), ['2025-W01', '2025-W02', '2025-W06']);
assert.strictEqual(wAgg.ohlcv.open[0], 100);
assert.strictEqual(wAgg.ohlcv.high[0], 120);
assert.strictEqual(wAgg.ohlcv.low[0], 95);
assert.strictEqual(wAgg.ohlcv.close[0], 110);
assert.strictEqual(wAgg.ohlcv.volume[0], 60);
assert.deepStrictEqual(Array.from(wAgg.indicators.RSI_norm_14), [0.3, 0.5, 0.7]);
assert.deepStrictEqual(Array.from(wAgg.indicators.short_tail), [null, null, 0.9]);

const mAgg = sandbox.aggregateStudioData(dailySample, '1m');
assert.strictEqual(mAgg.dates.length, 3, '3 YYYY-MM bars (2024-12, 2025-01, 2025-02)');
assert.deepStrictEqual(Array.from(mAgg.period_keys), ['2024-12', '2025-01', '2025-02']);
assert.strictEqual(mAgg.ohlcv.open[1], 104); // 2025-01-02 open
assert.strictEqual(mAgg.ohlcv.high[1], 125); // max of Jan 2, 6, 8
assert.strictEqual(mAgg.ohlcv.low[1], 101);
assert.strictEqual(mAgg.ohlcv.close[1], 122);
assert.strictEqual(mAgg.ohlcv.volume[1], 120); // 30 + 40 + 50

// Test switching 1D -> 1W -> 1M -> 1D preserves _rawDailyData and restores identically
sandbox.StudioState.data = dailySample;
elementsById['btn-interval-1w'].click();
assert.strictEqual(storage.get('studio_bar_interval'), '1w');
assert.strictEqual(sandbox.StudioState._rawDailyData, dailySample);
assert.strictEqual(sandbox.StudioState.data.dates.length, 3);
assert.strictEqual(readoutCalls[readoutCalls.length - 1].dates.length, 3);

elementsById['btn-interval-1m'].click();
assert.strictEqual(storage.get('studio_bar_interval'), '1m');
assert.strictEqual(sandbox.StudioState.data.period_keys[0], '2024-12');

// Simulate loading a brand new asset while 1M is active
const newAssetDaily = {{
  asset_id: 'ETH',
  horizon: '1y',
  max_price: 4000,
  dates: ['2025-03-01', '2025-03-10', '2025-04-01'],
  ohlcv: {{ open: [3000, 3100, 3200], high: [3150, 3250, 3300], low: [2950, 3050, 3150], close: [3100, 3200, 3280], volume: [5, 6, 7] }},
  indicators: {{}},
}};
sandbox.StudioState.data = newAssetDaily;
sandbox.updateStudioReadouts(newAssetDaily);
sandbox.triggerStudioReRender();
assert.strictEqual(sandbox.StudioState._rawDailyData, newAssetDaily, 'New asset daily data cached');
assert.strictEqual(sandbox.StudioState.data.dates.length, 2, 'New asset auto-aggregated to active 1M interval');
assert.strictEqual(readoutCalls[readoutCalls.length - 1].dates.length, 2);

// Switch back to 1D -> restores ETH daily instantaneously
elementsById['btn-interval-1d'].click();
assert.strictEqual(sandbox.StudioState.data, newAssetDaily, 'Switching back to 1D restores _rawDailyData');
assert.strictEqual(sandbox.StudioState.data.dates.length, 3);

// 4. Verify interactive axis drag & 2D pan
// 4a. Right axis vertical drag (pt.x >= chartArea.right = 820)
let axisRes = drawingCanvas.dispatch('pointerdown', {{ clientX: 850, clientY: 200 }});
assert.strictEqual(axisRes.stopped, true, 'Axis drag captures pointerdown before DrawingEngine');
sandbox.dispatchWindow('pointermove', {{ clientX: 850, clientY: 100 }}); // drag UP -> zoom in Y around midpoint 150
assert.ok(mockChart.$manualYScale, 'Sets $manualYScale on right-axis drag');
assert.ok(mockChart.options.scales.y.min > 100 && mockChart.options.scales.y.max < 200, 'Dragging up shrinks Y span');
assert.ok(Math.abs(((mockChart.options.scales.y.min + mockChart.options.scales.y.max) / 2) - 150) < 1e-6, 'Scales symmetrically around midpoint');
assert.ok(!elementsById['btn-scale-auto'].classList.contains('active'), 'Auto button deactivates on manual Y scale');
sandbox.dispatchWindow('pointerup', {{ clientX: 850, clientY: 100 }});

// 4b. Auto button resets $manualYScale and refits Y
elementsById['btn-scale-auto'].click();
assert.strictEqual(mockChart.$manualYScale, null);
assert.strictEqual(mockChart.options.scales.y.min, 95);
assert.strictEqual(mockChart.options.scales.y.max, 205);
assert.ok(elementsById['btn-scale-auto'].classList.contains('active'));

// 4c. Auto button toggle when already auto locks manual Y scale, then right-axis dblclick resets it
elementsById['btn-scale-auto'].click();
assert.ok(mockChart.$manualYScale, 'Auto button toggles manual lock on second click');
let dblRes = drawingCanvas.dispatch('dblclick', {{ clientX: 850, clientY: 200 }});
assert.strictEqual(dblRes.stopped, true, 'Double-click on right axis is intercepted');
assert.strictEqual(mockChart.$manualYScale, null, 'Double-click right axis resets $manualYScale');

// 4d. Bottom date axis horizontal drag (pt.y >= chartArea.bottom = 420)
mockChart.options.scales.x = {{}};
let xAxisRes = drawingCanvas.dispatch('pointerdown', {{ clientX: 400, clientY: 450 }});
assert.strictEqual(xAxisRes.stopped, true, 'Bottom axis drag captures pointerdown');
sandbox.dispatchWindow('pointermove', {{ clientX: 520, clientY: 450 }}); // drag right -> zoom in X window
assert.ok(mockChart.options.scales.x.min > 0 && mockChart.options.scales.x.max < 99, 'Zoomed visible bar window [min, max]');
sandbox.dispatchWindow('pointerup', {{ clientX: 520, clientY: 450 }});

// 4e. 2D Pan with Shift held inside chartArea
mockChart.$manualYScale = null;
mockChart.options.scales.y = {{ min: 100, max: 200 }};
mockChart.options.scales.x = {{ min: 20, max: 60 }};
let panRes = drawingCanvas.dispatch('pointerdown', {{ clientX: 400, clientY: 200, shiftKey: true }});
assert.strictEqual(panRes.stopped, false, 'Canvas drag does not swallow normal plot pointerdown');
sandbox.dispatchWindow('pointermove', {{ clientX: 400, clientY: 240, shiftKey: true }}); // dy = +40 on height 400 -> +10% of 100 = +10
assert.ok(mockChart.$manualYScale, 'Shift-drag sets $manualYScale for vertical pan');
assert.ok(Math.abs(mockChart.options.scales.y.min - 110) < 1e-6, 'Shifts y.min smoothly (+10)');
assert.ok(Math.abs(mockChart.options.scales.y.max - 210) < 1e-6, 'Shifts y.max smoothly (+10)');
sandbox.dispatchWindow('pointerup', {{ clientX: 400, clientY: 240 }});

// 4f. 2D Pan WITHOUT Shift when $manualYScale is already active
mockChart.$manualYScale = {{ min: 110, max: 210 }};
mockChart.options.scales.y = {{ min: 110, max: 210 }};
drawingCanvas.dispatch('pointerdown', {{ clientX: 400, clientY: 200, shiftKey: false }});
sandbox.dispatchWindow('pointermove', {{ clientX: 400, clientY: 160, shiftKey: false }}); // dy = -40 -> -10
assert.ok(Math.abs(mockChart.options.scales.y.min - 100) < 1e-6);
assert.ok(Math.abs(mockChart.options.scales.y.max - 200) < 1e-6);
sandbox.dispatchWindow('pointerup', {{ clientX: 400, clientY: 160 }});

// 4g. Drawing tool mode (activeTool !== 'cursor') must NOT start 2D pan inside plot area
sandbox.DrawingEngine = {{ activeTool: 'trendline', isPanning: false, isDraggingHandle: false, isDraggingBody: false, redraw() {{}} }};
mockChart.$manualYScale = null;
mockChart.options.scales.y = {{ min: 100, max: 200 }};
drawingCanvas.dispatch('pointerdown', {{ clientX: 400, clientY: 200, shiftKey: true }});
sandbox.dispatchWindow('pointermove', {{ clientX: 400, clientY: 250, shiftKey: true }});
assert.strictEqual(mockChart.$manualYScale, null, 'Drawing tool clicks are never hijacked by 2D pan');
sandbox.dispatchWindow('pointerup', {{ clientX: 400, clientY: 250 }});

console.log('SCALES_TYPES_OK');
""",
        encoding="utf-8",
    )
    res = subprocess.run([NODE, str(harness)], capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, f"Scales & Types Node harness failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "SCALES_TYPES_OK" in res.stdout
