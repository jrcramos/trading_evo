"""Verification tests for TradingView Market Studio drawing tools in web/index.html and web/js/drawings.js."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
NODE = shutil.which("node")


def test_every_html_drawing_tool_has_spec_and_renderer():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    js = (WEB / "js" / "drawings.js").read_text(encoding="utf-8")

    flyout_tools = re.findall(r'class="flyout-item[^"]*"[^>]*data-tool="([^"]+)"', html)
    assert len(flyout_tools) >= 40, f"Expected expanded TradingView flyout tools, found {len(flyout_tools)}"
    assert len(flyout_tools) == len(set(flyout_tools)), "Duplicate data-tool entries in flyout menus"

    required_buttons = [
        "btn-tool-cursor",
        "btn-tool-trendline",
        "btn-tool-hline",
        "btn-tool-fib-menu",
        "btn-tool-position-menu",
        "btn-tool-shapes-menu",
        "btn-tool-patterns-menu",
        "btn-tool-measure",
        "btn-tool-undo",
        "btn-tool-redo",
        "btn-tool-object-tree",
        "btn-tool-magnet",
        "btn-tool-draw-mode",
        "btn-tool-lock",
        "btn-tool-eye",
        "btn-tool-trash",
        "studio-fav-tools-bar",
        "btn-studio-plot-signal-rr",
    ]
    for btn_id in required_buttons:
        assert f'id="{btn_id}"' in html, f"Missing expected Studio UI element #{btn_id}"

    all_tools = set(flyout_tools) | {"measure"}
    for tool in sorted(all_tools):
        assert f"'{tool}'" in js, f"Tool '{tool}' missing from TOOL_SPECS in drawings.js"
        assert f"case '{tool}':" in js, f"Tool '{tool}' missing renderSingleDrawing switch case in drawings.js"


@pytest.mark.skipif(NODE is None, reason="Node.js is not installed")
def test_drawing_engine_renders_all_tools_and_undo_redo_in_node(tmp_path):
    drawings_js = (WEB / "js" / "drawings.js").resolve()
    html = (WEB / "index.html").read_text(encoding="utf-8")
    flyout_tools = re.findall(r'class="flyout-item[^"]*"[^>]*data-tool="([^"]+)"', html)
    all_tools = sorted(set(flyout_tools) | {"measure"})

    harness = tmp_path / "harness.js"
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
    style: {{}},
    dataset: {{}},
    children: [],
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
    addEventListener() {{}},
    remove() {{}},
    appendChild(child) {{ this.children.push(child); return child; }},
    querySelector() {{ return null; }},
    querySelectorAll() {{ return []; }},
    closest() {{ return null; }},
    getAttribute(k) {{ return this[k] || null; }},
    getBoundingClientRect() {{ return {{ left: 0, top: 0, width: 900, height: 500, right: 900, bottom: 500 }}; }},
    setPointerCapture() {{}},
    releasePointerCapture() {{}},
    focus() {{}},
    select() {{}},
    blur() {{}},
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
  setLineDash() {{}},
  moveTo() {{}},
  lineTo() {{}},
  quadraticCurveTo() {{}},
  arc() {{}},
  ellipse() {{}},
  stroke() {{ ctxCalls.push('stroke'); }},
  fill() {{ ctxCalls.push('fill'); }},
  fillRect() {{ ctxCalls.push('fillRect'); }},
  strokeRect() {{ ctxCalls.push('strokeRect'); }},
  fillText(t) {{ ctxCalls.push('text:' + t); }},
  measureText(t) {{ return {{ width: String(t || '').length * 6 }}; }},
}};

const canvasEl = makeEl('canvas');
canvasEl.id = 'studioDrawingCanvas';
canvasEl.width = 900;
canvasEl.height = 500;
canvasEl.parentElement = makeEl('div');
canvasEl.getContext = () => ctx2d;

const elementsById = {{
  studioDrawingCanvas: canvasEl,
  'studio-drawing-context-bar': makeEl('div'),
  'studio-fav-tools-bar': makeEl('div'),
  'btn-tool-undo': makeEl('button'),
  'btn-tool-redo': makeEl('button'),
  'btn-tool-object-tree': makeEl('button'),
  'object-tree-count': makeEl('span'),
}};

const labels = [];
const closes = [];
const highs = [];
const lows = [];
const opens = [];
const vols = [];
for (let i = 0; i < 60; i++) {{
  const d = new Date(Date.UTC(2026, 8, 1 + i));
  labels.push(d.toISOString().slice(0, 10));
  const c = 100 + Math.sin(i * 0.25) * 10 + i * 0.4;
  opens.push(c - 0.5);
  highs.push(c + 2.0);
  lows.push(c - 2.0);
  closes.push(c);
  vols.push(1000 + i * 50);
}}

const storage = new Map();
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
  devicePixelRatio: 1,
  innerHeight: 900,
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
    querySelectorAll: () => [],
    addEventListener() {{}},
  }},
  StudioState: {{
    selectedAsset: 'BTC',
    scaleMode: 'price',
    activeIndicators: [],
    data: {{
      asset_id: 'BTC',
      max_price: Math.max(...closes),
      dates: labels.slice(0, 40),
      ohlcv: {{
        open: opens.slice(0, 40),
        high: highs.slice(0, 40),
        low: lows.slice(0, 40),
        close: closes.slice(0, 40),
        volume: vols.slice(0, 40),
      }},
      forecast: {{
        direction: 'LONG',
        entry_price: closes[39],
        signal_entry_price: closes[39],
        take_profit: closes[39] * 1.08,
        stop_loss: closes[39] * 0.96,
        signal_date: labels[39],
        exit_date: labels[59],
        forward_dates: labels.slice(40, 60),
      }},
    }},
  }},
  studioFmtPrice: (v) => '$' + Number(v).toFixed(2),
  studioFmtVolume: (v) => Number(v).toFixed(0),
  showToast() {{}},
  studioMainChartInstance: {{
    chartArea: {{ left: 20, right: 820, top: 20, bottom: 460, width: 800, height: 440 }},
    data: {{ labels }},
    options: {{ scales: {{ x: {{}} }} }},
    scales: {{
      x: {{
        getPixelForValue: (v) => 20 + (Number(v) / 59) * 800,
        getValueForPixel: (px) => ((px - 20) / 800) * 59,
      }},
      y: {{
        getPixelForValue: (v) => 460 - ((Number(v) - 80) / 60) * 440,
        getValueForPixel: (py) => 80 + ((460 - py) / 440) * 60,
      }},
    }},
  }},
}};
sandbox.window = sandbox;
vm.createContext(sandbox);

const code = fs.readFileSync({json.dumps(str(drawings_js))}, 'utf8');
vm.runInContext(code, sandbox);

const engine = sandbox.DrawingEngine;
assert.ok(engine, 'DrawingEngine must be attached to window');

const tools = {json.dumps(all_tools)};
const samplePts = [
  {{ date: labels[5], timeIndex: 5, price: 102 }},
  {{ date: labels[12], timeIndex: 12, price: 115 }},
  {{ date: labels[18], timeIndex: 18, price: 106 }},
  {{ date: labels[24], timeIndex: 24, price: 122 }},
  {{ date: labels[29], timeIndex: 29, price: 112 }},
  {{ date: labels[34], timeIndex: 34, price: 128 }},
  {{ date: labels[38], timeIndex: 38, price: 118 }},
];

for (const tool of tools) {{
  const pts = samplePts.slice(0, tool === 'hline' || tool === 'hray' || tool === 'vline' || tool === 'crossline' || tool === 'anchored_vwap' || tool === 'text_note' || tool === 'price_label' ? 1 : (tool === 'xabcd_pattern' ? 5 : (tool === 'head_shoulders' || tool === 'three_drives' ? 7 : (tool === 'elliott_impulse' || tool === 'elliott_triangle' ? 6 : (tool === 'abcd_pattern' || tool === 'parallel_path' || tool === 'elliott_correction' ? 4 : 3)))));
  const d = engine.buildDrawing(tool, pts, sandbox.studioMainChartInstance);
  d.id = 'test_' + tool;
  engine.drawings.push(d);
}}

// Render in Price ($) mode
engine.redraw();
assert.ok(ctxCalls.length > 50, 'Expected canvas draw calls across all tools');

// Render in Normalized (P/max) mode
sandbox.StudioState.scaleMode = 'norm';
sandbox.studioMainChartInstance.scales.y.getPixelForValue = (v) => 460 - Number(v) * 440;
engine.redraw();
sandbox.StudioState.scaleMode = 'price';
sandbox.studioMainChartInstance.scales.y.getPixelForValue = (v) => 460 - ((Number(v) - 80) / 60) * 440;

// Test Plot Signal R:R
const beforeCount = engine.drawings.length;
engine.plotSignalPositionOnChart();
assert.strictEqual(engine.drawings.length, beforeCount + 1, 'plotSignalPositionOnChart adds one signal R:R box');
engine.plotSignalPositionOnChart();
assert.strictEqual(engine.drawings.length, beforeCount + 1, 'second plotSignalPositionOnChart updates instead of duplicating');

// Test Undo / Redo symmetry and redo clearing
const afterPlotCount = engine.drawings.length;
engine.undo();
assert.strictEqual(engine.drawings.length, beforeCount, 'undo reverts plotted signal box');
engine.redo();
assert.strictEqual(engine.drawings.length, afterPlotCount, 'redo restores plotted signal box');

// Test locked / hidden per-drawing controls
const sigBox = engine.drawings.find(d => d.isSignalPosition);
sigBox.locked = true;
engine.selectedDrawingId = sigBox.id;
engine.deleteSelectedDrawing();
assert.strictEqual(engine.drawings.length, afterPlotCount, 'locked drawing cannot be deleted');
sigBox.locked = false;
const sigPx = engine.dataToPixel(sigBox.points[0], sandbox.studioMainChartInstance);
assert.strictEqual(engine.isPointNearDrawing(sigBox, sigPx, sandbox.studioMainChartInstance), true, 'visible signal box is hit-testable');
sigBox.hidden = true;
assert.strictEqual(engine.isPointNearDrawing(sigBox, sigPx, sandbox.studioMainChartInstance), false, 'hidden drawing is skipped by isPointNearDrawing');
const hitWhenHidden = engine.hitTestDrawings(sigPx, sandbox.studioMainChartInstance);
assert.ok(!hitWhenHidden || hitWhenHidden.id !== sigBox.id, 'hidden drawing is never returned by hitTestDrawings');

// Test Object Tree and Context Bar build cleanly
engine.showObjectTree();
assert.ok(canvasEl.parentElement.children.some(c => c.id === 'studio-object-tree-panel'), 'Object tree panel mounted');
engine.showContextBar(sigBox);
assert.strictEqual(elementsById['studio-drawing-context-bar'].style.display, 'flex');

// Test Harmonic Pattern Classification
assert.strictEqual(engine.classifyHarmonic(0.618, 0.5, 1.27, 0.786, 0), 'Gartley');
assert.strictEqual(engine.classifyHarmonic(0.45, 0.5, 2.0, 0.886, 0), 'Bat');
assert.strictEqual(engine.classifyHarmonic(0.786, 0.618, 1.618, 1.272, 0), 'Butterfly');
assert.strictEqual(engine.classifyHarmonic(0.5, 0.618, 2.618, 1.618, 0), 'Crab');

console.log('ALL_OK:' + tools.length);
""",
        encoding="utf-8",
    )

    res = subprocess.run([NODE, str(harness)], capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, f"Node harness failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "ALL_OK:" in res.stdout
