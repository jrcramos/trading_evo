"""Tests for Group 3: Bar Replay Mode, Multi-Asset Compare Overlay, On-Chart Trade Journal Markers, PNG Snapshot Export & Fullscreen."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
NODE = shutil.which("node")

pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")


def _node_check(path: Path) -> str:
    res = subprocess.run([NODE, "--check", str(path)], capture_output=True, text=True, timeout=60)
    return "" if res.returncode == 0 else (res.stderr or res.stdout).strip()


def test_group3_scripts_parse_cleanly():
    for rel in ("js/app/12_studio.js", "js/app/16_studio_replay_compare.js"):
        err = _node_check(WEB / rel)
        assert not err, f"{rel} failed node --check:\n{err}"


def test_replay_compare_markers_snapshot_fullscreen_in_node(tmp_path):
    studio_js = (WEB / "js" / "app" / "12_studio.js").resolve()
    replay_js = (WEB / "js" / "app" / "16_studio_replay_compare.js").resolve()

    harness = tmp_path / "harness.js"
    harness.write_text(
        f"""
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');

const elementsById = {{}};
const queryResults = {{}};

function makeClassList(el) {{
  const set = new Set();
  return {{
    add(...cls) {{ cls.forEach(c => c && set.add(c)); }},
    remove(...cls) {{ cls.forEach(c => set.delete(c)); }},
    toggle(c, force) {{
      if (force === undefined) {{
        if (set.has(c)) {{ set.delete(c); return false; }}
        set.add(c); return true;
      }}
      if (force) set.add(c); else set.delete(c);
      return !!force;
    }},
    contains(c) {{ return set.has(c); }},
    _all() {{ return [...set]; }},
  }};
}}

function makeEl(tag, id = '') {{
  const el = {{
    tagName: (tag || 'DIV').toUpperCase(),
    _id: id,
    get id() {{ return this._id; }},
    set id(val) {{
      this._id = val;
      if (val) elementsById[val] = this;
    }},
    className: '',
    textContent: '',
    _innerHTML: '',
    get innerHTML() {{ return this._innerHTML; }},
    set innerHTML(val) {{
      this._innerHTML = String(val);
      if (val === '') this.children = [];
    }},
    value: '',
    type: '',
    checked: false,
    disabled: false,
    title: '',
    download: '',
    href: '',
    width: 900,
    height: 500,
    clientWidth: 900,
    clientHeight: 500,
    offsetHeight: 500,
    style: {{}},
    dataset: {{}},
    attributes: {{}},
    children: [],
    parentElement: null,
    listeners: {{}},
    classList: null,
    addEventListener(evt, fn, opts) {{
      this.listeners[evt] = this.listeners[evt] || [];
      this.listeners[evt].push({{ fn, capture: opts === true || !!(opts && opts.capture) }});
    }},
    dispatchEvent(evt) {{
      evt.target = evt.target || this;
      let stopped = false;
      const origStop = evt.stopImmediatePropagation;
      evt.stopImmediatePropagation = () => {{
        stopped = true;
        if (origStop) origStop();
      }};
      const list = this.listeners[evt.type] || [];
      for (const entry of list) {{
        if (stopped) break;
        entry.fn(evt);
      }}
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
    remove() {{
      if (this.parentElement) {{
        const i = this.parentElement.children.indexOf(this);
        if (i !== -1) this.parentElement.children.splice(i, 1);
      }}
    }},
    contains(target) {{
      if (target === this) return true;
      return this.children.some(c => c.contains && c.contains(target));
    }},
    setAttribute(k, v) {{
      this.attributes[k] = String(v);
      if (k === 'id') this.id = v;
    }},
    getAttribute(k) {{
      if (k in this.attributes) return this.attributes[k];
      if (k.startsWith('data-')) {{
        const camel = k.slice(5).replace(/-([a-z])/g, (_, ch) => ch.toUpperCase());
        if (camel in this.dataset) return this.dataset[camel];
      }}
      return this[k] ?? null;
    }},
    querySelector(sel) {{
      if (sel.startsWith('#')) return elementsById[sel.slice(1)] || null;
      if (sel.startsWith('.')) {{
        const cls = sel.slice(1);
        for (const c of this.children) {{
          if (c.className.split(/\\s+/).includes(cls) || c.classList.contains(cls)) return c;
          const nested = c.querySelector ? c.querySelector(sel) : null;
          if (nested) return nested;
        }}
      }}
      return null;
    }},
    querySelectorAll(sel) {{
      const out = [];
      if (sel.startsWith('.')) {{
        const cls = sel.slice(1);
        for (const c of this.children) {{
          if (c.className.split(/\\s+/).includes(cls) || c.classList.contains(cls)) out.push(c);
          if (c.querySelectorAll) out.push(...c.querySelectorAll(sel));
        }}
      }}
      return out;
    }},
    getBoundingClientRect() {{ return {{ left: 0, top: 0, width: 900, height: 500, right: 900, bottom: 500 }}; }},
    click() {{ this._clicked = true; this.dispatchEvent({{ type: 'click' }}); }},
  }};
  el.classList = makeClassList(el);
  if (id) elementsById[id] = el;
  return el;
}}

// Canvas & 2D drawing spy for PNG Snapshot Export
const snapshotOps = [];
const linksClicked = [];
function makeCtx2d() {{
  return {{
    fillStyle: '',
    strokeStyle: '',
    lineWidth: 1,
    font: '',
    textAlign: 'left',
    textBaseline: 'alphabetic',
    save() {{}},
    restore() {{}},
    scale(x, y) {{ snapshotOps.push(['scale', x, y]); }},
    fillRect(x, y, w, h) {{ snapshotOps.push(['fillRect', this.fillStyle, x, y, w, h]); }},
    beginPath() {{}},
    moveTo() {{}},
    lineTo() {{}},
    stroke() {{}},
    fillText(t, x, y) {{ snapshotOps.push(['fillText', t, x, y]); }},
    drawImage(src, x, y, w, h) {{ snapshotOps.push(['drawImage', src.id || src.tagName, x, y, w, h]); }},
  }};
}}

const forecastActions = makeEl('div');
forecastActions.className = 'forecast-actions';

// Fullscreen lays the whole Studio (top bar, indicators bar, chart card, panes) over the page and puts the whole page
// in browser fullscreen; Fit sizes the chart so that Studio fills the window
const studioRoot = makeEl('div');
studioRoot.className = 'studio-container';
const mainPanel = makeEl('div');
mainPanel.className = 'studio-main-panel';
studioRoot.appendChild(mainPanel);
const chartCard = makeEl('div');
chartCard.className = 'studio-chart-card';
mainPanel.appendChild(chartCard);
let fsRequested = 0;
let fsExited = 0;
const rootEl = makeEl('html');
rootEl.clientHeight = 800;
rootEl.requestFullscreen = () => {{
  fsRequested++;
  doc.fullscreenElement = rootEl;
  return Promise.resolve();
}};

const chartBody = makeEl('div');
chartBody.className = 'studio-chart-body';
chartCard.appendChild(chartBody);
// The Studio = the chart body (top 100, 540 tall) plus 90 px of bars and header above it and 30 px of panes below
studioRoot.getBoundingClientRect = () => ({{ left: 0, top: 10, width: 900, height: 660, right: 900, bottom: 670 }});
chartBody.getBoundingClientRect = () => ({{ left: 0, top: 100, width: 900, height: 540, right: 900, bottom: 640 }});
const fitBtn = makeEl('button', 'btn-studio-chart-fit');
const chartFsBtn = makeEl('button', 'btn-studio-chart-fullscreen');

const topbar = makeEl('div');
topbar.className = 'studio-topbar';

const mainCanvas = makeEl('canvas', 'studioMainChart');
mainCanvas.width = 960;
mainCanvas.height = 500;
mainCanvas.clientWidth = 960;
mainCanvas.clientHeight = 500;

const drawCanvas = makeEl('canvas', 'studioDrawingCanvas');
drawCanvas.width = 960;
drawCanvas.height = 500;

const oscCard = makeEl('div', 'studio-oscillator-card');
oscCard.style.display = 'flex';
const oscCanvas = makeEl('canvas', 'studioOscillatorChart');
oscCanvas.width = 960;
oscCanvas.height = 180;
oscCanvas.clientWidth = 960;
oscCanvas.clientHeight = 180;
oscCanvas.offsetHeight = 180;

const readoutPrice = makeEl('span', 'studio-readout-price');
const readoutChg = makeEl('span', 'studio-readout-change');
const regimeBadge = makeEl('span', 'studio-regime-badge');
const dirBadge = makeEl('span', 'studio-dir-badge');
const barsEl = makeEl('strong', 'studio-bars');

const bodyEl = makeEl('body');
const docListeners = {{}};
const doc = {{
  readyState: 'complete',
  body: bodyEl,
  documentElement: rootEl,
  fullscreenElement: null,
  exitFullscreen() {{
    fsExited++;
    doc.fullscreenElement = null;
    return Promise.resolve();
  }},
  getElementById: (id) => elementsById[id] || null,
  createElement(tag) {{
    const el = makeEl(tag);
    if (tag.toLowerCase() === 'canvas') {{
      el.getContext = () => makeCtx2d();
      el.toDataURL = (mime) => 'data:' + (mime || 'image/png') + ';base64,FAKEPNG';
    }} else if (tag.toLowerCase() === 'a') {{
      el.click = () => {{ linksClicked.push({{ download: el.download, href: el.href }}); }};
    }}
    return el;
  }},
  querySelector(sel) {{
    if (sel === '#tab-studio .forecast-actions') return forecastActions;
    if (sel === '#tab-studio .studio-chart-card' || sel === '.studio-chart-card') return chartCard;
    if (sel === '#tab-studio .studio-container' || sel === '.studio-container') return studioRoot;
    if (sel === '.studio-chart-body') return chartBody;
    if (sel === '#tab-studio .studio-topbar' || sel === '#tab-studio') return topbar;
    return queryResults[sel] || null;
  }},
  querySelectorAll: () => [],
  addEventListener(evt, fn) {{
    docListeners[evt] = docListeners[evt] || [];
    docListeners[evt].push(fn);
  }},
}};

// Synthetic 45-bar dataset for BTC + ETH + GOLD
const dates = [];
const btcOpen = [], btcHigh = [], btcLow = [], btcClose = [], btcVol = [];
const btcCloseNorm = [], btcRsi = [], btcShortInd = [];
const ethDates = [], ethClose = [];
const goldDates = [], goldClose = [];

for (let i = 0; i < 45; i++) {{
  const d = new Date(Date.UTC(2026, 0, 1 + i));
  const ds = d.toISOString().slice(0, 10);
  dates.push(ds);
  const c = 100 + i * 2 + Math.sin(i * 0.3) * 0.5;
  btcOpen.push(c - 0.5);
  btcHigh.push(c + 1.5);
  btcLow.push(c - 1.5);
  btcClose.push(c);
  btcVol.push(1000 + i * 10);
  btcCloseNorm.push(c / 200);
  btcRsi.push(40 + (i % 30));
  if (i >= 20) btcShortInd.push(i * 0.01);

  // ETH perfectly linearly related (y = 2 * x + 10) -> Pearson r ~ +1.0
  ethDates.push(ds);
  ethClose.push(2 * c + 10);

  // GOLD skips weekends (simulate 5-day equity/commodity calendar) and inverse trend (y = 500 - 3 * x)
  const dow = d.getUTCDay();
  if (dow !== 0 && dow !== 6) {{
    goldDates.push(ds);
    goldClose.push(500 - 3 * c);
  }}
}}

const fullStudioPayload = {{
  success: true,
  asset_id: 'BTC',
  horizon: '1y',
  bars_count: 45,
  dates,
  max_price: 200,
  ohlcv: {{ open: btcOpen, high: btcHigh, low: btcLow, close: btcClose, volume: btcVol }},
  ohlcv_norm: {{ open: btcOpen.map(v => v / 200), high: btcHigh.map(v => v / 200), low: btcLow.map(v => v / 200), close: btcCloseNorm }},
  indicators: {{ RSI_norm_14: btcRsi, short_series: btcShortInd }},
  forecast: {{
    direction: 'LONG',
    regime_name: 'Regime 1',
    entry_price: btcClose[44],
    forward_dates: ['2026-02-15', '2026-02-16', '2026-02-17'],
    p50: [190, 192, 195],
    analogs: [{{ rank: 1, similarity: 0.91, match_date: '2023-05-01', terminal_return_pct: 8.5, trajectory: [190, 192, 195] }}],
  }},
}};

const fetchCalls = [];
const journalRecords = [
  {{ id: 't1', asset_id: 'BTC', direction: 'LONG', date: dates[10], entry_price: btcClose[10], exit_date: dates[25], exit_price: btcClose[25], pnl_pct: 12.5, outcome: 'WIN' }},
  {{ id: 't2', asset_id: 'BTC', direction: 'SHORT', entry_date: dates[28], entry_price: btcClose[28], exit_date: dates[35], exit_price: btcClose[35], pnl_pct: -4.2, outcome: 'LOSS' }},
  {{ id: 't3', asset_id: 'BTC', direction: 'LONG', date: dates[40], entry_price: btcClose[40], exit_date: '2026-02-17', outcome: 'ACTIVE', status: 'ACTIVE (+1.00%)' }},
  {{ id: 't4', asset_id: 'BTC', direction: 'ABSTAIN', date: dates[15] }},
];

const storage = new Map();
let mainResizeCount = 0;
let drawingResizeCount = 0;
let renderCalls = [];

// Timer harness for play speed testing
const scheduledIntervals = [];
let nextTimerId = 1;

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
  Promise,
  isNaN,
  isFinite,
  parseInt,
  parseFloat,
  encodeURIComponent,
  devicePixelRatio: 1,
  document: doc,
  localStorage: {{
    getItem: (k) => (storage.has(k) ? storage.get(k) : null),
    setItem: (k, v) => storage.set(k, String(v)),
    removeItem: (k) => storage.delete(k),
  }},
  setTimeout: (fn) => 1,
  setInterval: (fn, ms) => {{
    const id = nextTimerId++;
    scheduledIntervals.push({{ id, fn, ms, cleared: false }});
    return id;
  }},
  clearInterval: (id) => {{
    const item = scheduledIntervals.find(x => x.id === id);
    if (item) item.cleared = true;
  }},
  HubState: {{
    assets: [
      {{ id: 'BTC', name: 'Bitcoin', category: 'Crypto' }},
      {{ id: 'ETH', name: 'Ethereum', category: 'Crypto' }},
      {{ id: 'GOLD', name: 'Gold Futures', category: 'Commodity' }},
    ],
  }},
  ANALOG_OVERLAY_COLORS: [{{ border: '#00E5FF' }}],
  studioFmtPrice: (v) => '$' + Number(v).toFixed(2),
  studioFmtVolume: (v) => String(Math.round(v)),
  showToast() {{}},
  escapeHtml: (s) => String(s),
  fetch: async (url) => {{
    fetchCalls.push(url);
    if (url.includes('/api/assets/BTC/studio')) {{
      return {{ ok: true, json: async () => JSON.parse(JSON.stringify(fullStudioPayload)) }};
    }}
    if (url.includes('/api/assets/ETH/studio')) {{
      return {{
        ok: true,
        json: async () => ({{
          success: true,
          asset_id: 'ETH',
          horizon: '1y',
          dates: ethDates,
          ohlcv: {{ close: ethClose }},
        }}),
      }};
    }}
    if (url.includes('/api/assets/GOLD/studio')) {{
      return {{
        ok: true,
        json: async () => ({{
          success: true,
          asset_id: 'GOLD',
          horizon: '1y',
          dates: goldDates,
          ohlcv: {{ close: goldClose }},
        }}),
      }};
    }}
    if (url.includes('/api/journal')) {{
      return {{ ok: true, json: async () => ({{ records: journalRecords }}) }};
    }}
    throw new Error('Unexpected fetch: ' + url);
  }},
  studioMainChartInstance: {{
    chartArea: {{ left: 20, right: 820, top: 20, bottom: 460, width: 800, height: 440 }},
    data: {{ labels: dates }},
    options: {{ scales: {{ x: {{}} }} }},
    scales: {{
      x: {{
        getPixelForValue: (v) => 20 + (Number(v) / 44) * 800,
        getValueForPixel: (px) => ((px - 20) / 800) * 44,
      }},
      y: {{}},
    }},
    resize() {{ mainResizeCount++; }},
  }},
  studioOscChartInstance: {{
    resize() {{}},
  }},
  DrawingEngine: {{
    switchAsset() {{}},
    redraw() {{}},
    resize() {{ drawingResizeCount++; }},
  }},
  renderStudioMainChart(data, layerConfig) {{
    renderCalls.push({{ data, layerConfig }});
    // Invoke StudioDatasetHooks & StudioChartPlugins like charts.js does
    const datasets = [];
    const nHist = data.dates.length;
    const allLabels = [...data.dates, ...(data.forecast?.forward_dates || [])];
    const helpers = {{
      totalLen: allLabels.length,
      nHist,
      nFwd: data.forecast?.forward_dates?.length || 0,
      histDates: data.dates,
      allLabels,
      histClose: layerConfig.scaleMode === 'norm' ? data.ohlcv_norm.close : data.ohlcv.close,
      isNorm: layerConfig.scaleMode === 'norm',
      maxPrice: data.max_price,
    }};
    (sandbox.StudioDatasetHooks || []).forEach(fn => fn(data, layerConfig, datasets, helpers));
    sandbox.lastRenderedDatasets = datasets;
    const chartMock = {{
      data: {{ labels: allLabels, datasets }},
      options: {{
        scales: {{ x: {{}}, y: {{}}, yNorm: {{ display: false }} }},
        plugins: {{ tooltip: {{ callbacks: {{ label: (ctx) => ctx.dataset.label + ':' + ctx.parsed?.y }} }} }},
      }},
      chartArea: {{ left: 20, right: 820, top: 20, bottom: 460, width: 800, height: 440 }},
      scales: sandbox.studioMainChartInstance.scales,
      resize: sandbox.studioMainChartInstance.resize,
    }};
    (sandbox.StudioChartPlugins || []).forEach(p => {{ if (p.beforeInit) p.beforeInit(chartMock); }});
    sandbox.lastChartMock = chartMock;
  }},
  renderStudioOscChart() {{}},
}};
sandbox.window = sandbox;
vm.createContext(sandbox);

// Pre-register an upstream transform (simulating Group 1 1W/1M transform composition)
let upstreamTransformCalls = 0;
sandbox.applyStudioTransformBeforeRender = (d) => {{
  upstreamTransformCalls++;
  return d;
}};

vm.runInContext(fs.readFileSync({json.dumps(str(studio_js))}, 'utf8'), sandbox);
vm.runInContext(fs.readFileSync({json.dumps(str(replay_js))}, 'utf8'), sandbox);

(async () => {{
  // 1. Check all 5 action buttons injected and idempotent
  const expectedBtns = [
    'btn-studio-replay',
    'btn-studio-compare',
    'btn-studio-journal-markers',
    'btn-studio-snapshot',
    'btn-studio-fullscreen',
  ];
  for (const id of expectedBtns) {{
    assert.ok(elementsById[id], 'Missing injected button #' + id);
  }}
  const countBefore = forecastActions.children.length;
  sandbox._studioReplayCompareInitialized = false;
  sandbox.initStudioReplayCompare();
  assert.strictEqual(forecastActions.children.length, countBefore, 'Buttons must not duplicate');

  // 2. Load studio data via 12_studio.js loadStudioData
  await sandbox.loadStudioData('BTC', '1y');
  assert.ok(sandbox.StudioState._fullData, '_fullData should be stored');
  assert.strictEqual(sandbox.StudioState.data.dates.length, 45);
  assert.ok(upstreamTransformCalls >= 1, 'Chained upstream applyStudioTransformBeforeRender was called');

  // 3. Bar Replay: enter, verify default nHist - 25 = 20 (indices 0..20 => 21 bars), forecast hidden
  elementsById['btn-studio-replay'].click();
  assert.strictEqual(sandbox.ReplayState.active, true);
  assert.strictEqual(sandbox.StudioState.replayActive, true);
  assert.strictEqual(elementsById['studio-replay-bar'].style.display, 'flex');
  assert.strictEqual(sandbox.ReplayState.replayIdx, 20);
  assert.strictEqual(sandbox.StudioState.data.dates.length, 21);
  assert.strictEqual(sandbox.StudioState.data.ohlcv.close.length, 21);
  assert.strictEqual(sandbox.StudioState.data.ohlcv_norm.close.length, 21);
  assert.strictEqual(sandbox.StudioState.data.indicators.RSI_norm_14.length, 21);
  // Shorter right-aligned indicator (offset=20, end=21 => length 1)
  assert.strictEqual(sandbox.StudioState.data.indicators.short_series.length, 1);
  assert.strictEqual(sandbox.StudioState.data.forecast, null);
  assert.strictEqual(sandbox.StudioState._fullData.dates.length, 45, '_fullData must not be mutated');
  assert.ok(sandbox.StudioState._fullData.forecast, '_fullData.forecast must remain intact');
  assert.ok(elementsById['studio-replay-status'].textContent.includes(dates[20]));

  // Step +1 / -1
  elementsById['btn-replay-step-fwd'].click();
  assert.strictEqual(sandbox.ReplayState.replayIdx, 21);
  assert.strictEqual(sandbox.StudioState.data.dates.length, 22);
  elementsById['btn-replay-step-back'].click();
  assert.strictEqual(sandbox.ReplayState.replayIdx, 20);

  // Pick Bar on canvas
  elementsById['btn-replay-pick'].click();
  assert.strictEqual(sandbox.ReplayState.picking, true);
  assert.ok(drawCanvas.classList.contains('replay-picking'));
  let propStopped = false;
  drawCanvas.dispatchEvent({{
    type: 'pointerdown',
    button: 0,
    clientX: 20 + (10 / 44) * 800,
    clientY: 200,
    preventDefault() {{}},
    stopPropagation() {{}},
    stopImmediatePropagation() {{ propStopped = true; }},
  }});
  assert.strictEqual(propStopped, true, 'Picking bar must stop pointerdown propagation');
  assert.strictEqual(sandbox.ReplayState.picking, false);
  assert.strictEqual(sandbox.ReplayState.replayIdx, 10);
  assert.strictEqual(sandbox.StudioState.data.dates.length, 11);

  // Play timer & speed 5x
  const speedSel = elementsById['studio-replay-speed'];
  speedSel.value = '5';
  speedSel.dispatchEvent({{ type: 'change' }});
  elementsById['btn-replay-play'].click();
  assert.strictEqual(sandbox.ReplayState.playing, true);
  const activeTimer = scheduledIntervals[scheduledIntervals.length - 1];
  assert.strictEqual(activeTimer.ms, 140, '5x speed should schedule faster timer');
  activeTimer.fn();
  assert.strictEqual(sandbox.ReplayState.replayIdx, 11);

  // triggerStudioReRender preserves replay state
  sandbox.triggerStudioReRender();
  assert.strictEqual(sandbox.StudioState.data.dates.length, 12);
  assert.strictEqual(sandbox.StudioState.data.forecast, null);

  // Exit replay restores _fullData cleanly
  elementsById['btn-replay-exit'].click();
  assert.strictEqual(sandbox.ReplayState.active, false);
  assert.strictEqual(sandbox.StudioState.replayActive, false);
  assert.strictEqual(sandbox.StudioState.data.dates.length, 45);
  assert.ok(sandbox.StudioState.data.forecast, 'Forecast restored on exit');
  assert.strictEqual(elementsById['studio-replay-bar'].style.display, 'none');

  // 4. Multi-Asset Compare: alignment, correlation math, rebase & pct overlay
  const alignedGold = sandbox.alignCompareSeries(dates, goldDates, goldClose);
  assert.strictEqual(alignedGold.length, 45);
  assert.ok(alignedGold.every(v => v !== null && Number.isFinite(v)), 'Weekend gaps forward-filled cleanly');

  const posCorr = sandbox.computeRollingCorrelation(btcClose, ethClose, 30);
  assert.strictEqual(posCorr.series[28], null);
  assert.ok(Math.abs(posCorr.series[29] - 1.0) < 1e-9, 'Expected r = +1.0 for linear ETH vs BTC');
  assert.ok(Math.abs(posCorr.latest - 1.0) < 1e-9);

  const negCorr = sandbox.computeRollingCorrelation(btcClose, alignedGold, 30);
  assert.ok(negCorr.latest < -0.9, 'Expected strong negative r for inverse GOLD vs BTC, got ' + negCorr.latest);

  assert.strictEqual(sandbox.pearsonCorrelation([5, 5, 5], [1, 2, 3]), 0, 'Zero-variance guarded');

  // Open compare popover & check ETH + GOLD
  elementsById['btn-studio-compare'].click();
  const pop = elementsById['studio-compare-popover'];
  assert.ok(pop.classList.contains('open'));
  const listEl = elementsById['studio-compare-list'];
  assert.strictEqual(listEl.children.length, 3);
  const ethRow = listEl.children.find(r => r.children[0].value === 'ETH');
  const btcRow = listEl.children.find(r => r.children[0].value === 'BTC');
  assert.strictEqual(btcRow.children[0].disabled, true, 'Primary asset disabled in compare list');
  ethRow.children[0].checked = true;
  ethRow.children[0].dispatchEvent({{ type: 'change' }});
  await new Promise(r => setTimeout ? setImmediate(r) : r());
  // Wait microtasks for async fetch
  await Promise.resolve();
  await Promise.resolve();
  await Promise.resolve();

  const rebaseDs = sandbox.lastRenderedDatasets.find(d => d.compareAssetId === 'ETH');
  assert.ok(rebaseDs, 'ETH compare dataset pushed');
  assert.strictEqual(rebaseDs.yAxisID, 'y');
  assert.ok(Math.abs(rebaseDs.data[0] - btcClose[0]) < 1e-9, 'Rebased start equals BTC start');
  assert.ok(rebaseDs.label.includes('r=1.00'), 'Label includes rolling Pearson r: ' + rebaseDs.label);

  // Switch to Normalized % Overlay mode
  const pctModeBtn = pop.querySelectorAll('.studio-compare-mode-btn').find(b => b.getAttribute('data-compare-mode') === 'pct');
  pctModeBtn.click();
  const pctDs = sandbox.lastRenderedDatasets.find(d => d.compareAssetId === 'ETH');
  assert.ok(pctDs, 'ETH compare dataset present in pct mode');
  assert.strictEqual(pctDs.yAxisID, 'yCompare', 'Plugin promoted pct overlay to yCompare');
  assert.ok(sandbox.lastChartMock.options.scales.yCompare, 'yCompare axis configured');
  assert.ok(Math.abs(pctDs.data[0] - 0) < 1e-9, 'Pct overlay starts at 0%');

  // Verify compare cache avoids re-fetching ETH
  const ethFetchesBefore = fetchCalls.filter(u => u.includes('/ETH/studio')).length;
  sandbox.triggerStudioReRender();
  const ethFetchesAfter = fetchCalls.filter(u => u.includes('/ETH/studio')).length;
  assert.strictEqual(ethFetchesBefore, ethFetchesAfter, 'Compare payload cached per asset+horizon');

  // 5. On-Chart Trade Journal Markers
  await sandbox.toggleJournalMarkers();
  assert.strictEqual(sandbox.StudioState.showJournalMarkers, true);
  assert.ok(fetchCalls.some(u => u.includes('/api/journal?asset_id=BTC&filter_type=all&limit=200')));
  const longDs = sandbox.lastRenderedDatasets.find(d => d.markerKind === 'long_entry');
  const shortDs = sandbox.lastRenderedDatasets.find(d => d.markerKind === 'short_entry');
  const exitDs = sandbox.lastRenderedDatasets.find(d => d.markerKind === 'exit');
  assert.ok(longDs && shortDs && exitDs, 'All 3 journal marker datasets pushed');
  assert.strictEqual(longDs.borderColor, '#00E676');
  assert.strictEqual(shortDs.borderColor, '#FF1744');
  assert.strictEqual(shortDs.pointRotation, 180);
  // t1 is at index 10 (LONG), t3 is ACTIVE at index 40 (LONG, no exit)
  assert.strictEqual(longDs.data[10], btcClose[10]);
  assert.strictEqual(longDs.data[40], btcClose[40]);
  assert.strictEqual(shortDs.data[28], btcClose[28]);
  // Exit markers: t1 WIN at index 25 (cyan), t2 LOSS at index 35 (rose), t3 ACTIVE skipped
  assert.strictEqual(exitDs.data[25], btcClose[25]);
  assert.strictEqual(exitDs.pointBorderColor[25], '#00F0FF');
  assert.strictEqual(exitDs.data[35], btcClose[35]);
  assert.strictEqual(exitDs.pointBorderColor[35], '#FF1744');
  assert.strictEqual(exitDs.data.filter(v => v !== null).length, 2, 'Active trade should not emit exit marker');
  assert.ok(exitDs.label.includes('%'), 'Exit dataset label includes realized PnL %');

  // Tooltip check for exit marker
  const ttLabel = sandbox.lastChartMock.options.plugins.tooltip.callbacks.label({{
    dataset: exitDs,
    dataIndex: 25,
    parsed: {{ y: btcClose[25] }},
  }});
  assert.ok(String(ttLabel).includes('+12.50%'), 'Exit tooltip includes realized PnL %');

  // Replay hides future journal markers
  sandbox.enterStudioReplay(20);
  const longInReplay = sandbox.lastRenderedDatasets.find(d => d.markerKind === 'long_entry');
  const exitInReplay = sandbox.lastRenderedDatasets.find(d => d.markerKind === 'exit');
  assert.ok(longInReplay && longInReplay.data[10] === btcClose[10], 'Past trade visible in replay');
  assert.strictEqual(longInReplay.data[40], undefined, 'Future trade excluded in replay');
  assert.strictEqual(exitInReplay, undefined, 'Future exits excluded in replay');
  sandbox.exitStudioReplay(true);

  // 6. PNG Snapshot Export (with visible oscillator, then with hidden oscillator)
  const pngUrl = sandbox.exportStudioSnapshotPng();
  assert.ok(pngUrl.startsWith('data:image/png'), 'PNG data URL generated');
  assert.ok(snapshotOps.some(op => op[0] === 'fillRect' && op[1] === '#0B0F19'), 'Dark #0B0F19 background filled');
  assert.ok(snapshotOps.some(op => op[0] === 'fillText' && String(op[1]).includes('BTC • 1Y • Evo Studio')), 'Title banner drawn');
  assert.ok(snapshotOps.some(op => op[0] === 'drawImage' && op[1] === 'studioMainChart'), 'Main chart composited');
  assert.ok(snapshotOps.some(op => op[0] === 'drawImage' && op[1] === 'studioDrawingCanvas'), 'Drawing canvas composited');
  assert.ok(snapshotOps.some(op => op[0] === 'drawImage' && op[1] === 'studioOscillatorChart'), 'Oscillator chart composited');
  assert.strictEqual(linksClicked.length, 1);
  assert.strictEqual(linksClicked[0].download, 'evo_BTC_' + dates[44] + '.png');

  snapshotOps.length = 0;
  oscCard.style.display = 'none';
  sandbox.exportStudioSnapshotPng();
  assert.ok(!snapshotOps.some(op => op[0] === 'drawImage' && op[1] === 'studioOscillatorChart'), 'Hidden oscillator omitted from snapshot');
  oscCard.style.display = 'flex';

  // Fallback 14-asset compare list when HubState.assets is empty
  const savedAssets = sandbox.HubState.assets;
  sandbox.HubState.assets = [];
  sandbox.setComparePopoverOpen(true);
  assert.strictEqual(elementsById['studio-compare-list'].children.length, 14, 'Fallback list has all 14 assets');
  sandbox.setComparePopoverOpen(false);
  sandbox.HubState.assets = savedAssets;

  // 7. Fullscreen Toggle: the whole Studio (its controls included) over the page, the whole page in browser
  // fullscreen, the chart header's button saying how to leave
  const entered = sandbox.toggleStudioFullscreen();
  assert.strictEqual(entered, true);
  assert.ok(studioRoot.classList.contains('studio-fullscreen-active'));
  assert.ok(bodyEl.classList.contains('studio-has-fullscreen'));
  assert.strictEqual(fsRequested, 1);
  assert.strictEqual(doc.fullscreenElement, rootEl);
  assert.ok(/Exit/.test(chartFsBtn.textContent), 'The chart header button offers to leave fullscreen');
  assert.ok(mainResizeCount >= 1 && drawingResizeCount >= 1);

  const exitedFs = sandbox.toggleStudioFullscreen();
  assert.strictEqual(exitedFs, false);
  assert.ok(!studioRoot.classList.contains('studio-fullscreen-active'));
  assert.ok(!bodyEl.classList.contains('studio-has-fullscreen'));
  assert.strictEqual(fsExited, 1);
  assert.ok(/Fullscreen/.test(chartFsBtn.textContent));

  // Browser fullscreen left with Esc (fullscreenchange) leaves the layout too
  sandbox.toggleStudioFullscreen();
  doc.fullscreenElement = null;
  (docListeners.fullscreenchange || []).forEach(fn => fn({{ type: 'fullscreenchange' }}));
  assert.ok(!studioRoot.classList.contains('studio-fullscreen-active'));

  // 8. Chart size: Fit fills the window (800 - 90 above - 30 below - 16 margin = 664) and caps the panes (the
  // studio-fit-active class), saved; again = normal size
  sandbox.innerHeight = 800;
  sandbox.scrollBy = () => {{}};
  assert.strictEqual(sandbox.toggleStudioChartFit(), true);
  assert.strictEqual(chartBody.style.height, '664px');
  assert.strictEqual(storage.get('studio.chartSize'), 'fit');
  assert.ok(fitBtn.classList.contains('active'));
  assert.ok(studioRoot.classList.contains('studio-fit-active'));
  assert.strictEqual(sandbox.toggleStudioChartFit(), false);
  assert.strictEqual(chartBody.style.height, '');
  assert.ok(!storage.has('studio.chartSize'));
  assert.ok(!fitBtn.classList.contains('active'));
  assert.ok(!studioRoot.classList.contains('studio-fit-active'));
  // A height dragged with the bar under the chart is saved and put back
  storage.set('studio.chartSize', '380');
  sandbox.applyStudioChartSize();
  assert.strictEqual(chartBody.style.height, '380px');
  storage.delete('studio.chartSize');
  sandbox.applyStudioChartSize();
  assert.strictEqual(chartBody.style.height, '');

  console.log('ALL_GROUP3_ASSERTIONS_PASSED');
}})().catch((err) => {{
  console.error(err);
  process.exit(1);
}});
""",
        encoding="utf-8",
    )

    res = subprocess.run([NODE, str(harness)], capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, f"Node harness failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "ALL_GROUP3_ASSERTIONS_PASSED" in res.stdout
