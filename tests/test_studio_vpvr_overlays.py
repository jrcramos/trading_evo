"""Verification tests for Group 2: VPVR, Fixed Range VP tool, Pro Overlays & Indicator Parameter Settings."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
NODE = shutil.which("node")


@pytest.mark.skipif(NODE is None, reason="Node.js is not installed")
def test_group2_scripts_parse_under_node():
    for rel in ("js/drawings.js", "js/app/15_studio_vpvr_overlays.js"):
        res = subprocess.run([NODE, "--check", str(WEB / rel)], capture_output=True, text=True, timeout=60)
        assert res.returncode == 0, f"{rel} syntax check failed:\n{res.stderr or res.stdout}"


@pytest.mark.skipif(NODE is None, reason="Node.js is not installed")
def test_fixed_range_vp_and_context_bar_in_node(tmp_path):
    drawings_js = (WEB / "js" / "drawings.js").resolve()
    harness = tmp_path / "test_frvp.js"
    harness.write_text(
        f"""
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');

function makeEl(tag) {{
  const el = {{
    tagName: (tag || 'DIV').toUpperCase(),
    id: '',
    className: '',
    type: '',
    value: '',
    title: '',
    textContent: '',
    _innerHTML: '',
    style: {{}},
    dataset: {{}},
    children: [],
    parentNode: null,
    listeners: {{}},
    classList: {{
      _set: new Set(),
      add(...c) {{ c.forEach(x => this._set.add(x)); }},
      remove(...c) {{ c.forEach(x => this._set.delete(x)); }},
      toggle(c, force) {{
        if (force === undefined) {{
          if (this._set.has(c)) {{ this._set.delete(c); return false; }}
          this._set.add(c); return true;
        }}
        if (force) this._set.add(c); else this._set.delete(c);
        return !!force;
      }},
      contains(c) {{ return this._set.has(c); }},
    }},
    set innerHTML(v) {{
      this._innerHTML = String(v);
      if (v === '') this.children = [];
    }},
    get innerHTML() {{ return this._innerHTML; }},
    setAttribute(k, v) {{
      if (k === 'data-tool') this.dataset.tool = v;
      this[k] = v;
    }},
    getAttribute(k) {{
      if (k === 'data-tool') return this.dataset.tool || this[k] || null;
      return this[k] !== undefined ? this[k] : null;
    }},
    addEventListener(ev, fn) {{
      if (!this.listeners[ev]) this.listeners[ev] = [];
      this.listeners[ev].push(fn);
    }},
    click() {{
      if (typeof this.onclick === 'function') this.onclick();
      (this.listeners.click || []).forEach(fn => fn({{ stopPropagation() {{}} }}));
    }},
    remove() {{}},
    appendChild(child) {{
      child.parentNode = this;
      this.children.push(child);
      return child;
    }},
    insertBefore(child, ref) {{
      child.parentNode = this;
      const idx = this.children.indexOf(ref);
      if (idx === -1) this.children.push(child);
      else this.children.splice(idx, 0, child);
      return child;
    }},
    querySelector(sel) {{
      if (sel.includes('fixed_range_vp')) {{
        return this.children.find(c => c.dataset && c.dataset.tool === 'fixed_range_vp') || null;
      }}
      if (sel.includes('anchored_vwap')) {{
        return this.children.find(c => c.dataset && c.dataset.tool === 'anchored_vwap') || null;
      }}
      return null;
    }},
    querySelectorAll() {{ return []; }},
    closest() {{ return null; }},
    getBoundingClientRect() {{ return {{ left: 0, top: 0, width: 900, height: 500, right: 900, bottom: 500 }}; }},
    setPointerCapture() {{}},
    releasePointerCapture() {{}},
  }};
  return el;
}}

const ctxCalls = [];
const ctx2d = {{
  save() {{}},
  restore() {{}},
  beginPath() {{}},
  closePath() {{}},
  rect() {{}},
  clip() {{}},
  clearRect() {{}},
  setTransform() {{}},
  scale() {{}},
  setLineDash(d) {{ ctxCalls.push({{ op: 'dash', d }}); }},
  moveTo(x, y) {{ ctxCalls.push({{ op: 'moveTo', x, y }}); }},
  lineTo(x, y) {{ ctxCalls.push({{ op: 'lineTo', x, y }}); }},
  quadraticCurveTo() {{}},
  arc() {{}},
  ellipse() {{}},
  stroke() {{ ctxCalls.push({{ op: 'stroke' }}); }},
  fill() {{ ctxCalls.push({{ op: 'fill' }}); }},
  fillRect(x, y, w, h) {{ ctxCalls.push({{ op: 'fillRect', x, y, w, h }}); }},
  strokeRect(x, y, w, h) {{ ctxCalls.push({{ op: 'strokeRect', x, y, w, h }}); }},
  fillText(t, x, y) {{ ctxCalls.push({{ op: 'text', t, x, y }}); }},
  measureText(t) {{ return {{ width: String(t || '').length * 6 }}; }},
}};

const canvasEl = makeEl('canvas');
canvasEl.id = 'studioDrawingCanvas';
canvasEl.width = 900;
canvasEl.height = 500;
canvasEl.parentElement = makeEl('div');
canvasEl.getContext = () => ctx2d;

const posMenu = makeEl('div');
posMenu.id = 'position-flyout-menu';
const vwapItem = makeEl('div');
vwapItem.className = 'flyout-item';
vwapItem.setAttribute('data-tool', 'anchored_vwap');
posMenu.appendChild(vwapItem);

const contextBar = makeEl('div');
contextBar.id = 'studio-drawing-context-bar';

const elementsById = {{
  studioDrawingCanvas: canvasEl,
  'position-flyout-menu': posMenu,
  'studio-drawing-context-bar': contextBar,
  'studio-fav-tools-bar': makeEl('div'),
  'btn-tool-undo': makeEl('button'),
  'btn-tool-redo': makeEl('button'),
  'btn-tool-object-tree': makeEl('button'),
  'object-tree-count': makeEl('span'),
}};

const labels = [];
const opens = [];
const highs = [];
const lows = [];
const closes = [];
const vols = [];
for (let i = 0; i < 40; i++) {{
  const d = new Date(Date.UTC(2026, 0, 1 + i));
  labels.push(d.toISOString().slice(0, 10));
  // Concentrate heavy volume around price ~110 on bars 10..20
  const base = i >= 10 && i <= 20 ? 110 : (100 + i * 0.8);
  const o = base - (i % 3 === 0 ? 1.0 : -0.8);
  const c = base + (i % 3 === 0 ? 1.2 : -0.6);
  opens.push(o);
  closes.push(c);
  highs.push(Math.max(o, c) + 1.5);
  lows.push(Math.min(o, c) - 1.5);
  vols.push(i >= 10 && i <= 20 ? 10000 : 500);
}}

const storage = new Map();
const toasts = [];
const alertCalls = [];

const sandbox = {{
  console, Math, Date, JSON, Number, String, Array, Set, Map, Object,
  isNaN, isFinite, parseInt, parseFloat,
  devicePixelRatio: 1, innerHeight: 900,
  addEventListener() {{}},
  setTimeout: (fn) => fn(),
  localStorage: {{
    getItem: (k) => (storage.has(k) ? storage.get(k) : null),
    setItem: (k, v) => storage.set(k, String(v)),
    removeItem: (k) => storage.delete(k),
  }},
  document: {{
    readyState: 'complete',
    getElementById: (id) => elementsById[id] || null,
    createElement: (tag) => makeEl(tag),
    querySelector: () => null,
    querySelectorAll: (sel) => {{
      if (sel === '.flyout-item[data-tool]') return posMenu.children;
      return [];
    }},
    addEventListener() {{}},
  }},
  StudioState: {{
    selectedAsset: 'BTC',
    scaleMode: 'price',
    activeIndicators: [],
    data: {{
      asset_id: 'BTC',
      max_price: Math.max(...highs),
      dates: labels,
      ohlcv: {{ open: opens, high: highs, low: lows, close: closes, volume: vols }},
    }},
  }},
  studioFmtPrice: (v) => '$' + Number(v).toFixed(2),
  studioFmtVolume: (v) => Number(v).toFixed(0),
  showToast: (msg, kind) => toasts.push({{ msg, kind }}),
  studioMainChartInstance: {{
    chartArea: {{ left: 20, right: 820, top: 20, bottom: 460, width: 800, height: 440 }},
    data: {{ labels }},
    options: {{ scales: {{ x: {{}} }} }},
    scales: {{
      x: {{
        getPixelForValue: (v) => 20 + (Number(v) / 39) * 800,
        getValueForPixel: (px) => ((px - 20) / 800) * 39,
      }},
      y: {{
        getPixelForValue: (v) => 460 - ((Number(v) - 90) / 50) * 440,
        getValueForPixel: (py) => 90 + ((460 - py) / 440) * 50,
      }},
    }},
  }},
}};
sandbox.window = sandbox;
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync({json.dumps(str(drawings_js))}, 'utf8'), sandbox);

const engine = sandbox.DrawingEngine;
assert.ok(engine, 'DrawingEngine must exist');

// 1. Dynamic flyout injection into #position-flyout-menu
assert.ok(posMenu.querySelector('.flyout-item[data-tool="fixed_range_vp"]'), 'fixed_range_vp injected into #position-flyout-menu');

// 2. Volume Profile math & 70% Value Area
const ohlcv = sandbox.StudioState.data.ohlcv;
const prof = engine.computeVolumeProfileBins(ohlcv, 5, 30, 20);
assert.ok(prof, 'profile computed');
assert.strictEqual(prof.bins.length, 20);
const sumTotal = prof.bins.reduce((s, b) => s + b.total, 0);
const sumBullBear = prof.bins.reduce((s, b) => s + b.bull + b.bear, 0);
assert.ok(Math.abs(sumTotal - sumBullBear) < 1e-6, 'bull + bear sums to total volume');
assert.ok(prof.valPrice < prof.pocPrice && prof.pocPrice < prof.vahPrice, 'VAL < POC < VAH invariant');
assert.ok(Math.abs(prof.pocPrice - 110) < 3.0, 'POC locates around 110 where volume concentrated');
const vaSum = prof.bins.slice(prof.vaLowIdx, prof.vaHighIdx + 1).reduce((s, b) => s + b.total, 0);
assert.ok(vaSum >= prof.totalVol * 0.70 - 1e-6, 'Value Area captures >= 70% of total volume');

// 3. Zero-volume fallback uses weight = 1
const zeroVolOhlcv = {{ open: opens, high: highs, low: lows, close: closes, volume: new Array(40).fill(0) }};
const zeroProf = engine.computeVolumeProfileBins(zeroVolOhlcv, 5, 30, 12);
assert.ok(zeroProf && zeroProf.hasVol === false && zeroProf.totalVol > 0, 'zero-volume fallback produces valid profile');
assert.strictEqual(zeroProf.bins.length, 12);

// 4. Render fixed_range_vp drawing
const vpDrawing = engine.buildDrawing('fixed_range_vp', [
  {{ date: labels[5], timeIndex: 5, price: 104 }},
  {{ date: labels[30], timeIndex: 30, price: 124 }},
], sandbox.studioMainChartInstance);
vpDrawing.id = 'vp_1';
engine.drawings.push(vpDrawing);
ctxCalls.length = 0;
engine.redraw();
assert.ok(ctxCalls.some(c => c.op === 'fillRect'), 'fixed_range_vp renders histogram bars');
assert.ok(ctxCalls.some(c => c.op === 'text' && String(c.t).startsWith('POC ')), 'fixed_range_vp labels POC');
assert.ok(ctxCalls.some(c => c.op === 'text' && String(c.t).startsWith('VAH ')), 'fixed_range_vp labels VAH');
assert.ok(ctxCalls.some(c => c.op === 'text' && String(c.t).startsWith('VAL ')), 'fixed_range_vp labels VAL');

// 5. Context bar bins cycle (20 -> 32 -> 48 -> 12 -> 20)
engine.selectedDrawingId = vpDrawing.id;
engine.showContextBar(vpDrawing);
const findBtn = (prefix) => contextBar.children.find(c => c.textContent && c.textContent.includes(prefix));
let binsBtn = findBtn('bins');
assert.ok(binsBtn, 'bins cycle button shown');
assert.strictEqual(binsBtn.textContent, '20 bins');
binsBtn.click();
assert.strictEqual(vpDrawing.opts.bins, 32);
findBtn('bins').click();
assert.strictEqual(vpDrawing.opts.bins, 48);
findBtn('bins').click();
assert.strictEqual(vpDrawing.opts.bins, 12);
findBtn('bins').click();
assert.strictEqual(vpDrawing.opts.bins, 20);

// 6. Alert button on hline, hray, trendline
for (const lineType of ['hline', 'hray', 'trendline']) {{
  const dLine = engine.buildDrawing(lineType, [
    {{ date: labels[8], timeIndex: 8, price: 112.5 }},
    {{ date: labels[18], timeIndex: 18, price: 118.0 }},
  ], sandbox.studioMainChartInstance);
  dLine.id = 'line_' + lineType;
  engine.showContextBar(dLine);
  const alertBtn = findBtn('Alert');
  assert.ok(alertBtn, lineType + ' shows Alert button');
  // Without modal loaded -> friendly toast
  delete sandbox.openStudioPriceAlertModal;
  const beforeToasts = toasts.length;
  alertBtn.click();
  assert.strictEqual(toasts.length, beforeToasts + 1, 'toast emitted when alert modal missing');
  // With modal loaded -> invokes openStudioPriceAlertModal(price, asset, type)
  sandbox.openStudioPriceAlertModal = (price, asset, type) => alertCalls.push({{ price, asset, type }});
  alertBtn.click();
  assert.deepStrictEqual(alertCalls[alertCalls.length - 1], {{ price: 112.5, asset: 'BTC', type: lineType }});
}}

console.log('FRVP_OK');
""",
        encoding="utf-8",
    )
    res = subprocess.run([NODE, str(harness)], capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, f"FRVP Node test failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "FRVP_OK" in res.stdout


@pytest.mark.skipif(NODE is None, reason="Node.js is not installed")
def test_vpvr_plugin_pro_overlays_catalog_and_params_in_node(tmp_path):
    vpvr_js = (WEB / "js" / "app" / "15_studio_vpvr_overlays.js").resolve()
    harness = tmp_path / "test_vpvr_overlays.js"
    harness.write_text(
        f"""
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');

function makeEl(tag) {{
  const el = {{
    tagName: (tag || 'DIV').toUpperCase(),
    id: '',
    className: '',
    type: '',
    value: '',
    checked: false,
    title: '',
    textContent: '',
    _innerHTML: '',
    style: {{}},
    dataset: {{}},
    children: [],
    parentNode: null,
    listeners: {{}},
    classList: {{
      _set: new Set(),
      add(...c) {{ c.forEach(x => this._set.add(x)); }},
      remove(...c) {{ c.forEach(x => this._set.delete(x)); }},
      toggle(c, force) {{
        if (force === undefined) {{
          if (this._set.has(c)) {{ this._set.delete(c); return false; }}
          this._set.add(c); return true;
        }}
        if (force) this._set.add(c); else this._set.delete(c);
        return !!force;
      }},
      contains(c) {{ return this._set.has(c); }},
    }},
    set innerHTML(v) {{
      this._innerHTML = String(v);
      if (v === '') this.children = [];
    }},
    get innerHTML() {{ return this._innerHTML; }},
    setAttribute(k, v) {{ this[k] = v; }},
    getAttribute(k) {{ return this[k] !== undefined ? this[k] : null; }},
    addEventListener(ev, fn) {{
      if (!this.listeners[ev]) this.listeners[ev] = [];
      this.listeners[ev].push(fn);
    }},
    dispatch(ev) {{
      (this.listeners[ev] || []).forEach(fn => fn({{ target: this, stopPropagation() {{}}, preventDefault() {{}} }}));
    }},
    click() {{ this.dispatch('click'); }},
    remove() {{
      if (this.parentNode && Array.isArray(this.parentNode.children)) {{
        const i = this.parentNode.children.indexOf(this);
        if (i !== -1) this.parentNode.children.splice(i, 1);
      }}
      this.parentNode = null;
    }},
    appendChild(child) {{
      child.parentNode = this;
      this.children.push(child);
      return child;
    }},
    insertBefore(child, ref) {{
      child.parentNode = this;
      const idx = this.children.indexOf(ref);
      if (idx === -1) this.children.push(child);
      else this.children.splice(idx, 0, child);
      return child;
    }},
    querySelector(sel) {{
      return this.querySelectorAll(sel)[0] || null;
    }},
    querySelectorAll(sel) {{
      const res = [];
      const walk = (node) => {{
        for (const c of (node.children || [])) {{
          if (matches(c, sel)) res.push(c);
          walk(c);
        }}
      }};
      const matches = (node, s) => {{
        if (!s) return false;
        if (s.startsWith('#')) return node.id === s.slice(1);
        if (s.startsWith('.')) return String(node.className || '').split(/\\s+/).includes(s.slice(1));
        return node.tagName === s.toUpperCase();
      }};
      walk(this);
      return res;
    }},
    closest() {{ return null; }},
    getBoundingClientRect() {{ return {{ left: 100, top: 80, bottom: 108, right: 180, width: 80, height: 28 }}; }},
  }};
  return el;
}}

const body = makeEl('body');
const activeBar = makeEl('div');
activeBar.id = 'studio-active-indicators-bar';
const barRight = makeEl('div');
barRight.className = 'studio-active-bar-right';
const scaleBtn = makeEl('button');
scaleBtn.id = 'btn-indicator-scale-toggle';
barRight.appendChild(scaleBtn);
activeBar.appendChild(barRight);
const chipsContainer = makeEl('div');
chipsContainer.id = 'active-indicators-chips';
body.appendChild(activeBar);
body.appendChild(chipsContainer);

const findById = (node, id) => {{
  if (node.id === id) return node;
  for (const c of (node.children || [])) {{
    const f = findById(c, id);
    if (f) return f;
  }}
  return null;
}};

const storage = new Map();
let chartUpdateCount = 0;
let reRenderCount = 0;

const dates = [];
const opens = [];
const highs = [];
const lows = [];
const closes = [];
const vols = [];
for (let i = 0; i < 90; i++) {{
  const d = new Date(Date.UTC(2026, 0, 1 + i));
  dates.push(d.toISOString().slice(0, 10));
  // Uptrend first 45 bars, selloff bars 45..70, bounce bars 70..90
  const base = i < 45 ? (100 + i * 1.4) : (i < 70 ? (163 - (i - 45) * 2.5) : (100.5 + (i - 70) * 1.6));
  opens.push(base - 0.5);
  closes.push(base + 0.5);
  highs.push(base + 2.0);
  lows.push(base - 2.0);
  // Heavy volume near ~115 in bars 10..20 and ~145 in bars 35..44
  vols.push((i >= 10 && i <= 20) ? 12000 : ((i >= 35 && i <= 44) ? 20000 : 1000));
}}

const ctxCalls = [];
const chartCtx = {{
  save() {{}}, restore() {{}}, beginPath() {{}}, rect() {{}}, clip() {{}},
  setLineDash() {{}}, moveTo() {{}}, lineTo() {{}}, stroke() {{ ctxCalls.push('stroke'); }},
  fillRect(x, y, w, h) {{ ctxCalls.push({{ op: 'fillRect', x, y, w, h }}); }},
  strokeRect(x, y, w, h) {{ ctxCalls.push({{ op: 'strokeRect', x, y, w, h }}); }},
  fillText(t) {{ ctxCalls.push({{ op: 'text', t }}); }},
  measureText(t) {{ return {{ width: String(t || '').length * 6 }}; }},
}};

const sandbox = {{
  console, Math, Date, JSON, Number, String, Array, Set, Map, Object,
  isNaN, isFinite, parseInt, parseFloat,
  innerWidth: 1280, innerHeight: 800,
  localStorage: {{
    getItem: (k) => (storage.has(k) ? storage.get(k) : null),
    setItem: (k, v) => storage.set(k, String(v)),
    removeItem: (k) => storage.delete(k),
  }},
  document: {{
    readyState: 'complete',
    body,
    getElementById: (id) => findById(body, id),
    createElement: (tag) => makeEl(tag),
    querySelector: (sel) => {{
      if (sel === '#studio-active-indicators-bar .studio-active-bar-right') return barRight;
      return body.querySelector(sel);
    }},
    querySelectorAll: (sel) => body.querySelectorAll(sel),
    addEventListener() {{}},
  }},
  StudioState: {{
    selectedAsset: 'BTC',
    scaleMode: 'price',
    activeIndicators: [],
    indicatorCatalog: [{{ id: 'ema21', name: 'EMA 21', category: 'Trend & Moving Averages' }}],
    catalogCategories: ['Trend & Moving Averages'],
    userFavorites: new Set(['ema21']),
    data: {{
      asset_id: 'BTC',
      max_price: Math.max(...highs),
      dates,
      ohlcv: {{ open: opens, high: highs, low: lows, close: closes, volume: vols }},
    }},
  }},
  studioFmtPrice: (v) => '$' + Number(v).toFixed(2),
  showToast() {{}},
  saveActiveIndicatorsToStorage() {{}},
  triggerStudioReRender() {{ reRenderCount++; }},
  renderCategorySidebar() {{}},
  renderIndicatorList() {{}},
  openIndicatorModal() {{}},
  renderActiveIndicatorsBar() {{
    chipsContainer.innerHTML = '';
    for (const ind of sandbox.StudioState.activeIndicators) {{
      const tag = makeEl('div');
      tag.className = 'active-indicator-tag';
      const inp = makeEl('input');
      inp.className = 'tag-color-input';
      inp.setAttribute('data-id', ind.id);
      const eye = makeEl('button');
      eye.className = 'tag-btn tag-eye-btn';
      tag.appendChild(inp);
      tag.appendChild(eye);
      chipsContainer.appendChild(tag);
    }}
  }},
  updateIndicatorColor(id, val) {{
    const item = sandbox.StudioState.activeIndicators.find(i => i.id === id);
    if (item) item.color = val;
  }},
  studioMainChartInstance: {{
    canvas: {{ id: 'studioMainChart' }},
    ctx: chartCtx,
    chartArea: {{ left: 20, right: 820, top: 20, bottom: 460, width: 800, height: 440 }},
    scales: {{
      x: {{ min: 0, max: 89 }},
      y: {{ getPixelForValue: (v) => 460 - ((Number(v) - 90) / 85) * 440 }},
    }},
    update() {{ chartUpdateCount++; }},
  }},
}};
sandbox.window = sandbox;
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync({json.dumps(str(vpvr_js))}, 'utf8'), sandbox);

const api = sandbox.StudioVpvrOverlays;
assert.ok(api, 'StudioVpvrOverlays exported');

// 1. All 7 Pro Indicators injected into catalog & survive category sidebar re-render
const expectedIds = ['vpvr', 'ichimoku', 'supertrend', 'psar', 'keltner20', 'donchian20', 'pivots_trad'];
sandbox.StudioState.indicatorCatalog = []; // simulate backend refresh wipe
sandbox.renderCategorySidebar();
for (const id of expectedIds) {{
  assert.ok(sandbox.StudioState.indicatorCatalog.some(x => x.id === id), 'Catalog includes ' + id);
}}

// 2. VPVR Plugin registration & toggle button
assert.ok(Array.isArray(sandbox.StudioChartPlugins) && sandbox.StudioChartPlugins.length === 1);
const vpvrPlugin = sandbox.StudioChartPlugins[0];
const vpvrBtn = findById(body, 'btn-studio-vpvr-toggle');
assert.ok(vpvrBtn, '#btn-studio-vpvr-toggle injected');

// Disabled initially -> draws nothing
ctxCalls.length = 0;
vpvrPlugin.afterDatasetsDraw(sandbox.studioMainChartInstance);
assert.strictEqual(ctxCalls.length, 0, 'VPVR draws nothing when disabled');

// Click toggle -> enables vpvrEnabled & updates chart
vpvrBtn.click();
assert.strictEqual(sandbox.StudioState.vpvrEnabled, true);
assert.strictEqual(storage.get('studio_vpvr_enabled'), 'true');
assert.ok(vpvrBtn.classList.contains('active'));
assert.ok(chartUpdateCount >= 1);

// Draw across visible range [0..89] -> bars extend left from chartArea.right (820) and POC drawn
ctxCalls.length = 0;
vpvrPlugin.afterDatasetsDraw(sandbox.studioMainChartInstance);
const rects = ctxCalls.filter(c => c.op === 'fillRect' && Math.abs((c.x + c.w) - 820) < 300 && c.w > 0);
assert.ok(rects.length > 5, 'VPVR renders histogram bars');
assert.ok(ctxCalls.some(c => c.op === 'text' && String(c.t).startsWith('POC ')), 'VPVR renders POC tag');

// Zoom to [0..25] -> POC shifts to ~115 (away from bar 35..44 cluster at ~145)
const fullPocText = ctxCalls.find(c => c.op === 'text' && String(c.t).startsWith('POC ')).t;
sandbox.studioMainChartInstance.scales.x = {{ min: 0, max: 25 }};
ctxCalls.length = 0;
vpvrPlugin.afterDatasetsDraw(sandbox.studioMainChartInstance);
const zoomedPocText = ctxCalls.find(c => c.op === 'text' && String(c.t).startsWith('POC ')).t;
assert.notStrictEqual(fullPocText, zoomedPocText, 'VPVR recomputes POC over visible [x.min..x.max]');
sandbox.studioMainChartInstance.scales.x = {{ min: 0, max: 89 }};

// 3. Mathematical checks on Ichimoku, Supertrend, PSAR, Keltner, Donchian, Pivots
const ich = api.computeIchimoku(highs, lows, closes, {{ tenkan: 9, kijun: 26, senkouB: 52, displacement: 26 }}, 115);
assert.strictEqual(ich.tenkan.length, 115);
assert.strictEqual(ich.tenkan[7], null);
const expTenkan8 = (Math.max(...highs.slice(0, 9)) + Math.min(...lows.slice(0, 9))) / 2;
assert.ok(Math.abs(ich.tenkan[8] - expTenkan8) < 1e-9, 'Ichimoku Tenkan(9) formula exact');
assert.ok(ich.senkouA[51] !== null && ich.senkouA[114] !== null, 'Ichimoku Senkou A shifted +26 into forecast');
assert.ok(ich.senkouB[52 + 26] !== null, 'Ichimoku Senkou B starts after senkouB+disp');
assert.strictEqual(ich.chikou[0], closes[26], 'Ichimoku Chikou shifted -26');

const st = api.computeSupertrend(highs, lows, closes, {{ period: 10, multiplier: 3.0 }});
assert.ok(st.directions.slice(10, 45).includes(1), 'Supertrend detects bullish uptrend');
assert.ok(st.directions.slice(50, 72).includes(-1), 'Supertrend flips bearish during selloff');
assert.ok(st.bullLine.some(v => v !== null) && st.bearLine.some(v => v !== null), 'Bull/bear lines populated');

const psar = api.computeParabolicSAR(highs, lows, closes, {{ step: 0.02, max: 0.20 }});
assert.ok(psar.directions.includes(1) && psar.directions.includes(-1), 'PSAR detects both trend directions');
assert.ok(psar.sar[20] < lows[20] || psar.directions[20] === 1, 'PSAR sits below uptrend');

const kc = api.computeKeltnerChannels(highs, lows, closes, {{ emaPeriod: 20, atrPeriod: 10, multiplier: 2.0 }});
assert.ok(kc.upper[30] > kc.mid[30] && kc.mid[30] > kc.lower[30], 'Keltner upper > mid > lower');

const dc = api.computeDonchianChannels(highs, lows, {{ period: 20 }});
assert.strictEqual(dc.upper[18], null);
assert.strictEqual(dc.upper[19], Math.max(...highs.slice(0, 20)));
assert.strictEqual(dc.lower[19], Math.min(...lows.slice(0, 20)));
assert.strictEqual(dc.mid[19], (dc.upper[19] + dc.lower[19]) / 2);

const pivBar = api.computeTraditionalPivots(dates, highs, lows, closes, {{ mode: 'prior_bar' }});
const expP = (highs[4] + lows[4] + closes[4]) / 3;
assert.ok(Math.abs(pivBar.p[5] - expP) < 1e-9, 'Traditional Pivot P formula exact');
assert.ok(Math.abs(pivBar.r1[5] - (2 * expP - lows[4])) < 1e-9, 'R1 formula exact');
assert.ok(Math.abs(pivBar.s1[5] - (2 * expP - highs[4])) < 1e-9, 'S1 formula exact');
assert.ok(Math.abs(pivBar.r2[5] - (expP + (highs[4] - lows[4]))) < 1e-9, 'R2 formula exact');
assert.ok(Math.abs(pivBar.s2[5] - (expP - (highs[4] - lows[4]))) < 1e-9, 'S2 formula exact');

const pivAuto = api.computeTraditionalPivots(dates, highs, lows, closes, {{ mode: 'auto' }});
assert.strictEqual(pivAuto.resolvedMode, 'prior_month', 'Auto mode picks prior_month across multi-month data');

// 4. StudioDatasetHooks builds datasets for all 6 overlays and skips hidden/subplot
assert.ok(Array.isArray(sandbox.StudioDatasetHooks) && sandbox.StudioDatasetHooks.length === 1);
const datasets = [];
const allOverlayList = [
  {{ id: 'ichimoku', visible: true, panel: 'overlay', color: '#38BDF8' }},
  {{ id: 'supertrend', visible: true, panel: 'overlay', color: '#00E676' }},
  {{ id: 'psar', visible: true, panel: 'overlay', color: '#FBBF24' }},
  {{ id: 'keltner20', visible: true, panel: 'overlay', color: '#2DD4BF' }},
  {{ id: 'donchian20', visible: true, panel: 'overlay', color: '#C084FC' }},
  {{ id: 'pivots_trad', visible: true, panel: 'overlay', color: '#FBBF24' }},
];
sandbox.StudioDatasetHooks[0](sandbox.StudioState.data, {{ activeIndicators: allOverlayList }}, datasets, {{
  totalLen: 115, nHist: 90, nFwd: 21, histDates: dates, histHigh: highs, histLow: lows, histClose: closes,
}});
assert.strictEqual(datasets.length, 5 + 2 + 1 + 3 + 3 + 5, 'Expected total 19 overlay datasets pushed');
const spanA = datasets.find(d => d.label === 'Senkou Span A');
assert.ok(spanA && spanA.fill && spanA.fill.above && spanA.fill.below, 'Ichimoku cloud uses bullish/bearish conditional fill');
const psarDs = datasets.find(d => d.indicatorId === 'psar');
assert.strictEqual(psarDs.showLine, false, 'PSAR renders as dots');

// Subplot / hidden skipped
const skippedDs = [];
sandbox.StudioDatasetHooks[0](sandbox.StudioState.data, {{
  activeIndicators: [
    {{ id: 'donchian20', visible: false, panel: 'overlay' }},
    {{ id: 'keltner20', visible: true, panel: 'subplot' }},
  ],
}}, skippedDs, {{ totalLen: 90, nHist: 90, histHigh: highs, histLow: lows, histClose: closes }});
assert.strictEqual(skippedDs.length, 0, 'Hidden and subplot indicators skipped in main dataset hook');

// 5. Chip gear settings button + popover live update & localStorage persistence
sandbox.StudioState.activeIndicators = [
  {{ id: 'supertrend', name: 'Supertrend', visible: true, panel: 'overlay', color: '#00E676' }},
  {{ id: 'vpvr', name: 'VPVR', visible: true, panel: 'overlay', color: '#38BDF8' }},
];
sandbox.renderActiveIndicatorsBar();
const gearBtns = chipsContainer.querySelectorAll('.tag-settings-btn');
assert.strictEqual(gearBtns.length, 2, 'Gear settings buttons added to configurable indicator chips');
gearBtns[0].click();
const pop = findById(body, 'studio-ind-settings-popover');
assert.ok(pop, '#studio-ind-settings-popover opened');
const multInput = pop.querySelectorAll('input').find(i => i.dataset.paramKey === 'multiplier');
assert.ok(multInput, 'multiplier input rendered in settings popover');
multInput.value = '4.5';
const prevReRender = reRenderCount;
multInput.dispatch('input');
assert.strictEqual(sandbox.StudioState.indicatorParams.supertrend.multiplier, 4.5);
assert.ok(reRenderCount > prevReRender, 'Changing param triggers live chart re-render');
const storedParams = JSON.parse(storage.get('studio_ind_params'));
assert.strictEqual(storedParams.supertrend.multiplier, 4.5, 'Params persisted in localStorage studio_ind_params');

// Reset defaults works
const resetBtn = findById(body, 'btn-ind-settings-reset');
resetBtn.click();
assert.strictEqual(sandbox.StudioState.indicatorParams.supertrend.multiplier, 3.0, 'Reset restores default multiplier');

console.log('VPVR_OVERLAYS_OK');
""",
        encoding="utf-8",
    )
    res = subprocess.run([NODE, str(harness)], capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, f"VPVR overlays Node test failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "VPVR_OVERLAYS_OK" in res.stdout


@pytest.mark.skipif(NODE is None, reason="Node.js is not installed")
def test_full_studio_scripts_integration_no_global_collisions_in_node(tmp_path):
    """Load charts.js + drawings.js + 12_studio.js + 15_studio_vpvr_overlays.js together to verify zero global collisions and live wrapping."""
    charts_js = (WEB / "js" / "charts.js").resolve()
    drawings_js = (WEB / "js" / "drawings.js").resolve()
    studio_js = (WEB / "js" / "app" / "12_studio.js").resolve()
    vpvr_js = (WEB / "js" / "app" / "15_studio_vpvr_overlays.js").resolve()

    harness = tmp_path / "test_integration.js"
    harness.write_text(
        f"""
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');

function makeEl(tag) {{
  const el = {{
    tagName: (tag || 'DIV').toUpperCase(),
    id: '',
    className: '',
    type: '',
    value: '',
    checked: false,
    title: '',
    textContent: '',
    _innerHTML: '',
    style: {{}},
    dataset: {{}},
    children: [],
    parentNode: null,
    listeners: {{}},
    classList: {{
      _set: new Set(),
      add(...c) {{ c.forEach(x => this._set.add(x)); }},
      remove(...c) {{ c.forEach(x => this._set.delete(x)); }},
      toggle(c, force) {{
        if (force === undefined) {{
          if (this._set.has(c)) {{ this._set.delete(c); return false; }}
          this._set.add(c); return true;
        }}
        if (force) this._set.add(c); else this._set.delete(c);
        return !!force;
      }},
      contains(c) {{ return this._set.has(c); }},
    }},
    set innerHTML(v) {{
      this._innerHTML = String(v);
      this.children = [];
      // Minimal parser for 12_studio.js tag chip HTML so querySelector('.tag-*') works
      const idMatch = this._innerHTML.match(/data-id="([^"]+)"/);
      if (idMatch) {{
        const dot = makeEl('span');
        dot.className = 'tag-dot';
        this.appendChild(dot);
        const inp = makeEl('input');
        inp.className = 'tag-color-input';
        inp.setAttribute('data-id', idMatch[1]);
        this.appendChild(inp);
        const panelBtn = makeEl('button');
        panelBtn.className = 'tag-panel-btn';
        this.appendChild(panelBtn);
        const eye = makeEl('button');
        eye.className = 'tag-btn tag-eye-btn';
        this.appendChild(eye);
        const closeBtn = makeEl('button');
        closeBtn.className = 'tag-btn tag-close-btn';
        this.appendChild(closeBtn);
      }}
    }},
    get innerHTML() {{ return this._innerHTML; }},
    setAttribute(k, v) {{
      if (k === 'data-id') this.dataset.id = v;
      if (k === 'data-tool') this.dataset.tool = v;
      this[k] = v;
    }},
    getAttribute(k) {{
      if (k === 'data-id') return this.dataset.id || this[k] || null;
      if (k === 'data-tool') return this.dataset.tool || this[k] || null;
      return this[k] !== undefined ? this[k] : null;
    }},
    addEventListener(ev, fn) {{
      if (!this.listeners[ev]) this.listeners[ev] = [];
      this.listeners[ev].push(fn);
    }},
    dispatch(ev) {{
      (this.listeners[ev] || []).forEach(fn => fn({{ target: this, stopPropagation() {{}}, preventDefault() {{}} }}));
    }},
    click() {{ this.dispatch('click'); }},
    remove() {{
      if (this.parentNode && Array.isArray(this.parentNode.children)) {{
        const i = this.parentNode.children.indexOf(this);
        if (i !== -1) this.parentNode.children.splice(i, 1);
      }}
      this.parentNode = null;
    }},
    appendChild(child) {{ child.parentNode = this; this.children.push(child); return child; }},
    insertBefore(child, ref) {{
      child.parentNode = this;
      const idx = this.children.indexOf(ref);
      if (idx === -1) this.children.push(child);
      else this.children.splice(idx, 0, child);
      return child;
    }},
    querySelector(sel) {{ return this.querySelectorAll(sel)[0] || null; }},
    querySelectorAll(sel) {{
      const res = [];
      const walk = (n) => {{
        for (const c of (n.children || [])) {{
          if (sel.startsWith('#') && c.id === sel.slice(1)) res.push(c);
          else if (sel.startsWith('.') && String(c.className || '').split(/\\s+/).includes(sel.slice(1))) res.push(c);
          walk(c);
        }}
      }};
      walk(this);
      return res;
    }},
    closest() {{ return null; }},
    getBoundingClientRect() {{ return {{ left: 50, top: 50, bottom: 80, right: 200, width: 150, height: 30 }}; }},
    setPointerCapture() {{}},
    releasePointerCapture() {{}},
  }};
  return el;
}}

const body = makeEl('body');
const activeBar = makeEl('div');
activeBar.id = 'studio-active-indicators-bar';
const barRight = makeEl('div');
barRight.className = 'studio-active-bar-right';
const scaleBtn = makeEl('button');
scaleBtn.id = 'btn-indicator-scale-toggle';
barRight.appendChild(scaleBtn);
activeBar.appendChild(barRight);
const chipsContainer = makeEl('div');
chipsContainer.id = 'active-indicators-chips';
const catNav = makeEl('nav');
catNav.id = 'indicator-category-nav';
const indScroll = makeEl('div');
indScroll.id = 'indicator-items-scroll';
const mainCanvas = makeEl('canvas');
mainCanvas.id = 'studioMainChart';
mainCanvas.getContext = () => ({{}});
const drawCanvas = makeEl('canvas');
drawCanvas.id = 'studioDrawingCanvas';
drawCanvas.parentElement = makeEl('div');
drawCanvas.getContext = () => ({{
  save() {{}}, restore() {{}}, beginPath() {{}}, rect() {{}}, clip() {{}}, clearRect() {{}},
  setTransform() {{}}, scale() {{}}, setLineDash() {{}}, moveTo() {{}}, lineTo() {{}},
  stroke() {{}}, fill() {{}}, fillRect() {{}}, strokeRect() {{}}, fillText() {{}},
  measureText: (t) => ({{ width: String(t || '').length * 6 }}),
}});
body.appendChild(activeBar);
body.appendChild(chipsContainer);
body.appendChild(catNav);
body.appendChild(indScroll);
body.appendChild(mainCanvas);
body.appendChild(drawCanvas);

const findById = (node, id) => {{
  if (node.id === id) return node;
  for (const c of (node.children || [])) {{
    const f = findById(c, id);
    if (f) return f;
  }}
  return null;
}};

const storage = new Map();
const sandbox = {{
  console, Math, Date, JSON, Number, String, Array, Set, Map, Object,
  isNaN, isFinite, parseInt, parseFloat, devicePixelRatio: 1, innerWidth: 1280, innerHeight: 800,
  setTimeout: () => 0,
  addEventListener() {{}},
  fetch: async () => ({{ json: async () => ({{ indicators: [], categories: [] }}) }}),
  Chart: class MockChart {{
    static getChart() {{ return null; }}
    constructor(ctx, cfg) {{ this.ctx = ctx; this.config = cfg; this.data = cfg.data; this.options = cfg.options; this.scales = {{ x: {{ min: 0, max: 30 }}, y: {{ getPixelForValue: v => v }} }}; this.chartArea = {{ left: 10, right: 800, top: 10, bottom: 400, width: 790, height: 390 }}; }}
    update() {{}}
    destroy() {{}}
  }},
  escapeHtml: (s) => String(s || ''),
  showToast() {{}},
  localStorage: {{
    getItem: (k) => (storage.has(k) ? storage.get(k) : null),
    setItem: (k, v) => storage.set(k, String(v)),
    removeItem: (k) => storage.delete(k),
  }},
  document: {{
    readyState: 'complete',
    body,
    getElementById: (id) => findById(body, id),
    createElement: (tag) => makeEl(tag),
    querySelector: (sel) => {{
      if (sel === '#studio-active-indicators-bar .studio-active-bar-right') return barRight;
      return body.querySelector(sel);
    }},
    querySelectorAll: (sel) => body.querySelectorAll(sel),
    addEventListener() {{}},
  }},
}};
sandbox.window = sandbox;
vm.createContext(sandbox);

for (const p of [{json.dumps(str(charts_js))}, {json.dumps(str(drawings_js))}, {json.dumps(str(studio_js))}, {json.dumps(str(vpvr_js))}]) {{
  vm.runInContext(fs.readFileSync(p, 'utf8'), sandbox);
}}

// Verify real 12_studio.js + 15_studio_vpvr_overlays.js interaction
assert.ok(sandbox.StudioState, 'StudioState loaded');
assert.ok(sandbox.DrawingEngine, 'DrawingEngine loaded');
assert.ok(sandbox.StudioVpvrOverlays, 'StudioVpvrOverlays loaded');
assert.ok(findById(body, 'btn-studio-vpvr-toggle'), 'VPVR toggle button mounted');

const proItems = sandbox.StudioState.indicatorCatalog.filter(i => ['vpvr','ichimoku','supertrend','psar','keltner20','donchian20','pivots_trad'].includes(i.id));
assert.strictEqual(proItems.length, 7, 'All 7 Pro indicators present in real StudioState.indicatorCatalog');

// Add Ichimoku via real 12_studio.js addIndicator() -> chip gets gear settings button
const ichItem = proItems.find(i => i.id === 'ichimoku');
sandbox.addIndicator(ichItem);
const gearBtns = chipsContainer.querySelectorAll('.tag-settings-btn');
assert.strictEqual(gearBtns.length, 1, 'addIndicator renders chip with gear button');
gearBtns[0].click();
const pop = findById(body, 'studio-ind-settings-popover');
assert.ok(pop && pop.dataset.indId === 'ichimoku', 'Settings popover opens for Ichimoku');

console.log('INTEGRATION_OK');
""",
        encoding="utf-8",
    )
    res = subprocess.run([NODE, str(harness)], capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, f"Integration Node test failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "INTEGRATION_OK" in res.stdout

