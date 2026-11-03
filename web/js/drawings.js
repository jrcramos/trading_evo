/**
 * OmniKNN Studio - TradingView-Style Fibonacci & Gann Drawing Engine
 * Full suite of Fibonacci & Gann technical analysis tools with interactive canvas rendering,
 * anchor handle manipulation, and per-asset local persistence.
 */

(function(window) {
  'use strict';

  // Level colours (TradingView's palette, readable on the dark theme)
  const LEVEL_COLORS = {
    0: '#787B86', 0.236: '#F23645', 0.25: '#FF9800', 0.382: '#FF9800', 0.5: '#4CAF50', 0.618: '#089981', 0.75: '#00BCD4',
    0.786: '#00BCD4', 1: '#787B86', 1.272: '#AB47BC', 1.382: '#AB47BC', 1.414: '#7E57C2', 1.618: '#2962FF', 2: '#00E676',
    2.382: '#FF7043', 2.618: '#F23645', 3: '#26A69A', 3.618: '#9C27B0', 4.236: '#E91E63',
  };
  const SEQ_COLORS = ['#787B86', '#F23645', '#FF9800', '#4CAF50', '#089981', '#00BCD4', '#2962FF', '#9C27B0', '#E91E63', '#FF7043', '#26A69A', '#AB47BC', '#7E57C2'];

  // Level list for a tool: [{ value, color, on }]; `off` values start switched off (turn them on under ⚙ Levels).
  function lv(values, off = []) {
    return values.map(v => ({ value: v, color: LEVEL_COLORS[v] || '#38BDF8', on: !off.includes(v) }));
  }

  // "#RRGGBB" -> "rgba(r, g, b, a)" (other colour strings pass through)
  function withAlpha(color, a) {
    const m = /^#?([0-9a-f]{6})$/i.exec(String(color || ''));
    if (!m) return color;
    const n = parseInt(m[1], 16);
    return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${a})`;
  }

  const GANN_FAN_ANGLES = [
    { name: '1x8', angleRatio: 8,   color: '#F43F5E' },
    { name: '1x4', angleRatio: 4,   color: '#FB923C' },
    { name: '1x3', angleRatio: 3,   color: '#FBBF24' },
    { name: '1x2', angleRatio: 2,   color: '#A3E635' },
    { name: '1x1', angleRatio: 1,   color: '#00E676' }, // 45° balance
    { name: '2x1', angleRatio: 0.5, color: '#38BDF8' },
    { name: '3x1', angleRatio: 1/3, color: '#818CF8' },
    { name: '4x1', angleRatio: 0.25,color: '#C084FC' },
    { name: '8x1', angleRatio: 0.125,color:'#F472B6' },
  ];

  // Default levels per tool (TradingView's defaults; the rarer ones start off)
  const DEFAULT_LEVELS = {
    fib_retracement: lv([0, 0.236, 0.382, 0.5, 0.618, 0.786, 1, 1.618, 2.618, 3.618, 4.236], [3.618, 4.236]),
    fib_trend_extension: lv([0, 0.236, 0.382, 0.5, 0.618, 0.786, 1, 1.272, 1.618, 2, 2.618, 3.618, 4.236], [3.618, 4.236]),
    fib_channel: lv([0, 0.236, 0.382, 0.5, 0.618, 0.786, 1, 1.618, 2.618, 3.618, 4.236], [2.618, 3.618, 4.236]),
    fib_time_zone: [0, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233].map((v, i) => ({ value: v, color: SEQ_COLORS[i % SEQ_COLORS.length], on: true })),
    fib_speed_fan: lv([0, 0.25, 0.382, 0.5, 0.618, 0.75, 1]),
    fib_trend_time: lv([0, 0.382, 0.5, 0.618, 1, 1.382, 1.618, 2, 2.382, 2.618, 3, 3.618, 4.236], [2.382, 3, 3.618, 4.236]),
    fib_circles: lv([0.236, 0.382, 0.5, 0.618, 0.786, 1, 1.618, 2.618, 3.618, 4.236], [2.618, 3.618, 4.236]),
    fib_speed_arcs: lv([0.236, 0.382, 0.5, 0.618, 0.786, 1]),
    fib_wedge: lv([0.236, 0.382, 0.5, 0.618, 0.786, 1]),
    pitchfan: lv([0.25, 0.382, 0.5, 0.618, 0.75, 1]),
    gann_box: lv([0, 0.25, 0.382, 0.5, 0.618, 0.75, 1]),
    gann_square_fixed: lv([0, 0.25, 0.382, 0.5, 0.618, 0.75, 1]),
    gann_square: lv([0, 0.25, 0.382, 0.5, 0.618, 0.75, 1]),
    gann_fan: GANN_FAN_ANGLES.map(g => ({ value: g.angleRatio, name: g.name, color: g.color, on: true })),
  };

  // Per-tool options (a drawing keeps its own copy; "Save as default" stores a template per tool)
  const TOOL_DEFAULT_OPTS = {
    fib_retracement: { extend: 'right', prices: true, fill: true, reverse: false },
    fib_trend_extension: { extend: 'right', prices: true, fill: true },
    fib_channel: { extend: 'right', fill: true },
    fib_speed_fan: { fill: true, grid: true },
    fib_circles: { fill: true },
    fib_spiral: { reverse: false },
    fib_speed_arcs: { full: false },
    fib_wedge: { fill: true },
    pitchfan: { fill: true },
    gann_box: { prices: true, fill: true, reverse: false, angles: true },
    gann_square_fixed: { fill: true, reverse: false, arcs: true, fans: true },
    gann_square: { fill: true, reverse: false, arcs: true, fans: true },
    gann_fan: { fill: true },
    trendline: { extend: 'none' },
  };

  // Which switches the floating bar offers for each tool
  const TOOL_FEATURES = {
    fib_retracement: ['levels', 'extend', 'prices', 'fill', 'reverse'],
    fib_trend_extension: ['levels', 'extend', 'prices', 'fill'],
    fib_channel: ['levels', 'extend', 'fill'],
    fib_time_zone: ['levels'],
    fib_speed_fan: ['levels', 'fill', 'grid'],
    fib_trend_time: ['levels'],
    fib_circles: ['levels', 'fill'],
    fib_spiral: ['reverse'],
    fib_speed_arcs: ['levels', 'full'],
    fib_wedge: ['levels', 'fill'],
    pitchfan: ['levels', 'fill'],
    gann_box: ['levels', 'prices', 'fill', 'reverse', 'angles'],
    gann_square_fixed: ['levels', 'fill', 'reverse', 'fans', 'arcs'],
    gann_square: ['levels', 'fill', 'reverse', 'fans', 'arcs'],
    gann_fan: ['levels', 'fill'],
    trendline: ['extend'],
  };

  // Tool Definitions metadata
  const TOOL_SPECS = {
    // Fibonacci
    'fib_retracement':         { name: 'Fib retracement', category: 'Fibonacci', points: 2, shortcut: 'Alt + F' },
    'fib_trend_extension':     { name: 'Trend-based fib extension', category: 'Fibonacci', points: 3 },
    'fib_channel':             { name: 'Fib channel', category: 'Fibonacci', points: 3 },
    'fib_time_zone':           { name: 'Fib time zone', category: 'Fibonacci', points: 2 },
    'fib_speed_fan':           { name: 'Fib speed resistance fan', category: 'Fibonacci', points: 2 },
    'fib_trend_time':          { name: 'Trend-based fib time', category: 'Fibonacci', points: 3 },
    'fib_circles':             { name: 'Fib circles', category: 'Fibonacci', points: 2 },
    'fib_spiral':              { name: 'Fib spiral', category: 'Fibonacci', points: 2 },
    'fib_speed_arcs':          { name: 'Fib speed resistance arcs', category: 'Fibonacci', points: 2 },
    'fib_wedge':               { name: 'Fib wedge', category: 'Fibonacci', points: 3 },
    'pitchfan':                { name: 'Pitchfan', category: 'Fibonacci', points: 3 },

    // Gann
    'gann_box':                { name: 'Gann box', category: 'Gann', points: 2 },
    'gann_square_fixed':       { name: 'Gann square fixed', category: 'Gann', points: 2 },
    'gann_square':             { name: 'Gann square', category: 'Gann', points: 2 },
    'gann_fan':                { name: 'Gann fan', category: 'Gann', points: 2 },

    // Extras
    'trendline':               { name: 'Trend Line', category: 'Lines', points: 2 },
    'hline':                   { name: 'Horizontal line', category: 'Lines', points: 1, shortcut: 'Alt + H' },
    'measure':                 { name: 'Measure', category: 'Utility', points: 2 },
  };

  class DrawingEngineClass {
    constructor() {
      this.canvas = null;
      this.ctx = null;
      this.currentAsset = 'BTC';
      this.activeTool = 'cursor'; // 'cursor' or any tool key
      this.activeToolKey = 'fib_retracement'; // default active tool for the fib/gann flyout
      this.magnetMode = false;
      this.lockDrawings = false;
      this.hideDrawings = false;
      this.stayInDrawMode = false;

      // Storage
      this.drawings = []; // list of active drawings for this asset
      this.selectedDrawingId = null;
      this.activeHandleIndex = -1; // handle being dragged
      this.isDraggingHandle = false;

      // Moving a whole drawing (drag its body in cursor mode)
      this.isDraggingBody = false;
      this.bodyDragMoved = false;
      this.bodyDragStartPx = null;
      this.bodyDragStart = null;
      this.bodyDragOrig = null;

      // Undo (Ctrl/Cmd + Z): snapshots of this asset's drawings before each change
      this.undoStack = [];
      this.pendingUndo = null;

      // In-progress creation points (in data space: { date, timeIndex, price })
      this.creationPoints = [];
      this.tempHoverPoint = null; // live preview point
      this.mousePixel = { x: -1, y: -1 };

      // Pan & Zoom interaction state
      this.isPanning = false;
      this.panStartPt = null;
      this.panStartMin = 0;
      this.panStartMax = 0;
      this.mouseInside = false;

      this._boundResize = this.resize.bind(this);
    }

    init() {
      this.canvas = document.getElementById('studioDrawingCanvas');
      if (!this.canvas) return;
      this.ctx = this.canvas.getContext('2d');

      this.currentAsset = window.StudioState?.selectedAsset || 'BTC';
      this.loadDrawings(this.currentAsset);

      this.attachEvents();
      this.initToolbarUI();
      this.resize();

      // Listen for window resize
      window.addEventListener('resize', this._boundResize);

      // Keyboard shortcuts
      window.addEventListener('keydown', (e) => {
        const tag = e.target && e.target.tagName;
        // Typing in a field or a dropdown (the asset selector) never edits drawings
        if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || (e.target && e.target.isContentEditable)) return;

        // Shortcuts only while the Studio is on screen: Backspace on another tab used to delete the drawing still
        // selected in the Studio.
        const studioVisible = !!document.getElementById('tab-studio')?.classList.contains('active');
        if (!studioVisible) return;

        // Escape closes the levels panel first
        if (e.key === 'Escape' && document.getElementById('studio-levels-panel')) {
          this.hideLevelsPanel();
          return;
        }

        // Alt + F -> Fib Retracement
        if (e.altKey && (e.key === 'f' || e.key === 'F')) {
          e.preventDefault();
          this.setTool('fib_retracement');
          return;
        }

        // Alt + H -> Horizontal line
        if (studioVisible && e.altKey && (e.key === 'h' || e.key === 'H')) {
          e.preventDefault();
          this.setTool('hline');
          return;
        }

        // Ctrl / Cmd + Z -> undo the last drawing change on this chart
        if (studioVisible && (e.ctrlKey || e.metaKey) && !e.shiftKey && (e.key === 'z' || e.key === 'Z')) {
          e.preventDefault();
          this.undo();
          return;
        }

        // Escape -> cancel in-progress drawing or deselect
        if (e.key === 'Escape') {
          if (this.creationPoints.length > 0) {
            this.cancelCurrentDrawing();
          } else if (this.selectedDrawingId) {
            this.selectedDrawingId = null;
            this.hideContextBar();
            this.redraw();
          } else if (this.activeTool !== 'cursor') {
            this.setTool('cursor');
          }
          return;
        }

        // Delete or Backspace -> remove selected drawing
        if ((e.key === 'Delete' || e.key === 'Backspace') && this.selectedDrawingId && !this.lockDrawings) {
          e.preventDefault();
          this.deleteSelectedDrawing();
        }
      });
    }

    initToolbarUI() {
      // 1. Cursor button
      const btnCursor = document.getElementById('btn-tool-cursor');
      if (btnCursor) {
        btnCursor.addEventListener('click', () => {
          this.setTool('cursor');
          this.closeFlyout();
        });
      }

      // 2. Trendline button
      const btnTrendline = document.getElementById('btn-tool-trendline');
      if (btnTrendline) {
        btnTrendline.addEventListener('click', () => {
          this.setTool('trendline');
          this.closeFlyout();
        });
      }

      // 2b. Horizontal line button
      const btnHline = document.getElementById('btn-tool-hline');
      if (btnHline) {
        btnHline.addEventListener('click', () => {
          this.setTool('hline');
          this.closeFlyout();
        });
      }

      // 3. Fib/Gann Flyout button and menu
      const wrapFibMenu = document.getElementById('wrap-tool-fib-menu');
      const btnFibMenu = document.getElementById('btn-tool-fib-menu');
      if (wrapFibMenu && btnFibMenu) {
        btnFibMenu.addEventListener('click', (e) => {
          e.stopPropagation();
          wrapFibMenu.classList.toggle('open');
          if (wrapFibMenu.classList.contains('open')) {
            if (this.activeTool === 'cursor') {
              this.setTool(this.activeToolKey || 'fib_retracement');
            }
          }
        });
      }

      // Flyout items
      const flyoutItems = document.querySelectorAll('.flyout-item[data-tool]');
      flyoutItems.forEach(item => {
        item.addEventListener('click', (e) => {
          e.stopPropagation();
          const toolKey = item.getAttribute('data-tool');
          if (toolKey) {
            this.activeToolKey = toolKey;
            this.setTool(toolKey);
            flyoutItems.forEach(fi => fi.classList.remove('active'));
            item.classList.add('active');
            this.closeFlyout();
          }
        });

        // Favorite star click (remembered in this browser; they used to reset on every reload)
        const star = item.querySelector('.flyout-star');
        if (star) {
          const key = item.getAttribute('data-tool');
          let favs = null;
          try { favs = JSON.parse(localStorage.getItem('studio_fav_tools') || 'null'); } catch (err) { favs = null; }
          if (Array.isArray(favs)) star.classList.toggle('active', favs.includes(key));
          star.addEventListener('click', (e) => {
            e.stopPropagation();
            star.classList.toggle('active');
            const now = Array.from(document.querySelectorAll('.flyout-item[data-tool]'))
              .filter(fi => fi.querySelector('.flyout-star.active'))
              .map(fi => fi.getAttribute('data-tool'));
            try { localStorage.setItem('studio_fav_tools', JSON.stringify(now)); } catch (err) {}
          });
        }
      });

      // Close flyout when clicking outside
      document.addEventListener('click', (e) => {
        if (!e.target.closest('#wrap-tool-fib-menu')) {
          this.closeFlyout();
        }
      });

      // 4. Measure tool
      const btnMeasure = document.getElementById('btn-tool-measure');
      if (btnMeasure) {
        btnMeasure.addEventListener('click', () => {
          this.setTool('measure');
          this.closeFlyout();
        });
      }

      // 5. Magnet mode
      const btnMagnet = document.getElementById('btn-tool-magnet');
      if (btnMagnet) {
        btnMagnet.addEventListener('click', () => {
          this.magnetMode = !this.magnetMode;
          btnMagnet.classList.toggle('active', this.magnetMode);
          if (window.showToast) {
            window.showToast(`Magnet mode ${this.magnetMode ? 'activated (snaps to OHLC)' : 'disabled'}`, 'info');
          }
        });
      }

      // 6. Stay in drawing mode
      const btnDrawMode = document.getElementById('btn-tool-draw-mode');
      if (btnDrawMode) {
        btnDrawMode.addEventListener('click', () => {
          this.stayInDrawMode = !this.stayInDrawMode;
          btnDrawMode.classList.toggle('active', this.stayInDrawMode);
          if (window.showToast) {
            window.showToast(`Stay in drawing mode ${this.stayInDrawMode ? 'enabled' : 'disabled'}`, 'info');
          }
        });
      }

      // 7. Lock drawings
      const btnLock = document.getElementById('btn-tool-lock');
      if (btnLock) {
        btnLock.addEventListener('click', () => {
          this.lockDrawings = !this.lockDrawings;
          btnLock.classList.toggle('active', this.lockDrawings);
          if (this.lockDrawings) {
            this.selectedDrawingId = null;
            this.hideContextBar();
          }
          this.redraw();
          if (window.showToast) {
            window.showToast(`Drawings ${this.lockDrawings ? 'locked' : 'unlocked'}`, 'info');
          }
        });
      }

      // 8. Hide / Unhide drawings
      const btnEye = document.getElementById('btn-tool-eye');
      if (btnEye) {
        btnEye.addEventListener('click', () => {
          this.hideDrawings = !this.hideDrawings;
          btnEye.classList.toggle('active', this.hideDrawings);
          if (this.hideDrawings) {
            this.selectedDrawingId = null;
            this.hideContextBar();
          }
          this.redraw();
          if (window.showToast) {
            window.showToast(`Drawings ${this.hideDrawings ? 'hidden' : 'visible'}`, 'info');
          }
        });
      }

      // 9. Trash / Clear all drawings for current asset
      const btnTrash = document.getElementById('btn-tool-trash');
      if (btnTrash) {
        btnTrash.addEventListener('click', () => {
          this.clearDrawings();
        });
      }

      // 10. Reset Zoom / Pan button
      const btnZoomReset = document.getElementById('studio-zoom-reset-btn');
      if (btnZoomReset) {
        btnZoomReset.addEventListener('click', () => {
          this.applyZoomPan(null, null);
          if (window.showToast) window.showToast('Reset chart view (100%)', 'info');
        });
      }
    }

    closeFlyout() {
      const wrapFibMenu = document.getElementById('wrap-tool-fib-menu');
      if (wrapFibMenu) wrapFibMenu.classList.remove('open');
    }

    resize() {
      if (!this.canvas) return;
      const parent = this.canvas.parentElement;
      if (!parent) return;

      const rect = parent.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const w = Math.round(rect.width);
      const h = Math.round(rect.height);

      if (w === 0 || h === 0) return;

      this.canvas.width = w * dpr;
      this.canvas.height = h * dpr;
      this.canvas.style.width = w + 'px';
      this.canvas.style.height = h + 'px';

      this.ctx.setTransform(1, 0, 0, 1, 0, 0);
      this.ctx.scale(dpr, dpr);

      this.redraw();
    }

    getChart() {
      return window.studioMainChartInstance || null;
    }

    // Convert data coordinate { date, timeIndex, price } to pixel { x, y }
    dataToPixel(point, chart = null) {
      chart = chart || this.getChart();
      if (!chart || !chart.scales || !chart.scales.x || !chart.scales.y) {
        return { x: 0, y: 0, valid: false };
      }
      const xScale = chart.scales.x;
      const yScale = chart.scales.y;

      let xIdx = -1;
      if (point.date && chart.data && chart.data.labels) {
        xIdx = chart.data.labels.indexOf(point.date);
      }
      if (xIdx === -1 && typeof point.timeIndex === 'number') {
        xIdx = point.timeIndex;
      }
      if (xIdx === -1) xIdx = 0;

      const px = xScale.getPixelForValue(xIdx);
      const py = yScale.getPixelForValue(this.toDisplayPrice(point.price));
      return { x: px, y: py, valid: !isNaN(px) && !isNaN(py) };
    }

    // Drawings store real prices; the Normalized view plots P / max(P) of the loaded period. Converting here keeps a
    // drawing on the same price when the scale switch flips (it used to jump off the chart).
    displayFactor() {
      const st = window.StudioState;
      const maxP = Number(st?.data?.max_price);
      return (st?.scaleMode === 'norm' && maxP > 0) ? (1 / maxP) : 1;
    }

    toDisplayPrice(price) {
      return Number(price) * this.displayFactor();
    }

    fromDisplayPrice(v) {
      return Number(v) / this.displayFactor();
    }

    // Convert pixel { x, y } to data coordinate { date, timeIndex, price }
    pixelToData(px, py, chart = null, useMagnet = true) {
      chart = chart || this.getChart();
      if (!chart || !chart.scales || !chart.scales.x || !chart.scales.y) {
        return { date: '', timeIndex: 0, price: 0 };
      }
      const xScale = chart.scales.x;
      const yScale = chart.scales.y;

      let xVal = xScale.getValueForPixel(px);
      let yVal = yScale.getValueForPixel(py);

      const labels = chart.data?.labels || [];
      let idx = Math.round(xVal);
      idx = Math.max(0, Math.min(labels.length - 1, idx));
      const date = labels[idx] || '';

      let price = this.fromDisplayPrice(yVal);

      // Magnet Mode snap to OHLC (candidates are real prices; distances are measured on screen)
      if (useMagnet && this.magnetMode && window.StudioState?.data?.ohlcv) {
        const ohlcv = window.StudioState.data.ohlcv;
        const o = ohlcv.open?.[idx];
        const h = ohlcv.high?.[idx];
        const l = ohlcv.low?.[idx];
        const c = ohlcv.close?.[idx];
        const candidates = [o, h, l, c].filter(v => typeof v === 'number');
        if (candidates.length > 0) {
          let bestCand = candidates[0];
          let bestDist = Math.abs(yScale.getPixelForValue(this.toDisplayPrice(bestCand)) - py);
          for (let i = 1; i < candidates.length; i++) {
            const dist = Math.abs(yScale.getPixelForValue(this.toDisplayPrice(candidates[i])) - py);
            if (dist < bestDist) {
              bestDist = dist;
              bestCand = candidates[i];
            }
          }
          if (bestDist < 35) {
            price = bestCand;
          }
        }
      }

      return { date, timeIndex: idx, price };
    }

    setTool(toolKey) {
      this.activeTool = toolKey;
      if (TOOL_SPECS[toolKey]) {
        this.activeToolKey = toolKey;
        // Update the active icon in the main toolbar button
        this.updateActiveToolbarIcon(toolKey);
      }
      this.creationPoints = [];
      this.tempHoverPoint = null;
      this.selectedDrawingId = null;
      this.hideContextBar();

      // Update cursor class
      if (this.canvas) {
        this.canvas.classList.toggle('drawing-crosshair', toolKey !== 'cursor');
      }

      // Update UI active buttons
      this.updateToolbarActiveButtons();

      this.redraw();
      if (toolKey !== 'cursor') {
        const spec = TOOL_SPECS[toolKey];
        if (spec && window.showToast) {
          const how = spec.points === 1 ? 'Click the chart to place it' : `Click point 1 of ${spec.points}`;
          window.showToast(`Selected: ${spec.name}. ${how}`, 'info');
        }
      }
    }

    updateActiveToolbarIcon(toolKey) {
      const spec = TOOL_SPECS[toolKey];
      if (!spec || (spec.category !== 'Fibonacci' && spec.category !== 'Gann')) return;
      const btn = document.getElementById('btn-tool-fib-menu');
      if (btn) btn.title = `${spec.name} (${spec.category}) — click for all Fibonacci and Gann tools`;
      // Keep the flyout's highlighted item in step (Alt + F used to leave the old tool highlighted)
      document.querySelectorAll('.flyout-item[data-tool]').forEach(fi => {
        fi.classList.toggle('active', fi.getAttribute('data-tool') === toolKey);
      });
    }

    updateToolbarActiveButtons() {
      document.querySelectorAll('.studio-draw-btn').forEach(btn => {
        const t = btn.getAttribute('data-tool');
        if (t === 'fib_menu') {
          btn.classList.toggle('active', this.activeTool !== 'cursor' && this.activeTool !== 'measure');
        } else if (t) {
          btn.classList.toggle('active', this.activeTool === t);
        }
      });
    }

    switchAsset(newAssetId) {
      if (!newAssetId) return;
      // Save current drawings for old asset
      this.saveDrawings(this.currentAsset);
      if (newAssetId !== this.currentAsset) {
        this.undoStack = [];
      }
      this.currentAsset = newAssetId;
      this.creationPoints = [];
      this.selectedDrawingId = null;
      this.hideContextBar();
      this.loadDrawings(newAssetId);
      this.redraw();
    }

    snapshotDrawings() {
      return JSON.stringify(this.drawings);
    }

    pushUndo(snapshot) {
      this.undoStack.push(snapshot !== undefined ? snapshot : this.snapshotDrawings());
      if (this.undoStack.length > 50) this.undoStack.shift();
    }

    undo() {
      if (!this.undoStack.length) {
        if (window.showToast) window.showToast('Nothing to undo', 'info');
        return;
      }
      try {
        this.drawings = JSON.parse(this.undoStack.pop()) || [];
      } catch (err) {
        return;
      }
      this.selectedDrawingId = null;
      this.creationPoints = [];
      this.hideContextBar();
      this.saveDrawings(this.currentAsset);
      this.redraw();
      if (window.showToast) window.showToast('Undone', 'info');
    }

    saveDrawings(assetId) {
      if (!assetId) return;
      try {
        const key = `studio_drawings_${assetId.toUpperCase()}`;
        localStorage.setItem(key, JSON.stringify(this.drawings));
      } catch (err) {
        console.warn('Failed to save drawings for', assetId, err);
      }
    }

    loadDrawings(assetId) {
      if (!assetId) return;
      try {
        const key = `studio_drawings_${assetId.toUpperCase()}`;
        const raw = localStorage.getItem(key);
        if (raw) {
          const parsed = JSON.parse(raw);
          if (Array.isArray(parsed)) {
            this.drawings = parsed;
            return;
          }
        }
      } catch (err) {
        console.warn('Failed to load drawings for', assetId, err);
      }
      this.drawings = [];
    }

    clearDrawings() {
      if (this.drawings.length === 0) return;
      this.pushUndo();
      this.drawings = [];
      this.selectedDrawingId = null;
      this.creationPoints = [];
      this.hideContextBar();
      this.saveDrawings(this.currentAsset);
      this.redraw();
      if (window.showToast) window.showToast(`Cleared all drawings for ${this.currentAsset} (Ctrl+Z to undo)`, 'info');
    }

    deleteSelectedDrawing() {
      if (!this.selectedDrawingId) return;
      const idx = this.drawings.findIndex(d => d.id === this.selectedDrawingId);
      if (idx !== -1) {
        this.pushUndo();
        this.drawings.splice(idx, 1);
        this.selectedDrawingId = null;
        this.hideContextBar();
        this.saveDrawings(this.currentAsset);
        this.redraw();
        if (window.showToast) window.showToast('Drawing removed', 'info');
      }
    }

    cancelCurrentDrawing() {
      this.creationPoints = [];
      this.tempHoverPoint = null;
      if (!this.stayInDrawMode) {
        this.setTool('cursor');
      }
      this.redraw();
    }

    // Event Handling
    attachEvents() {
      if (!this.canvas) return;

      this.canvas.addEventListener('pointerdown', (e) => this.onPointerDown(e));
      this.canvas.addEventListener('pointermove', (e) => this.onPointerMove(e));
      window.addEventListener('pointerup', (e) => this.onPointerUp(e));

      // Interactive Mouse Wheel (Zoom in/out anchored to cursor, or Shift+Wheel for Pan)
      this.canvas.addEventListener('wheel', (e) => this.onWheel(e), { passive: false });

      // Double-click to reset zoom to 100% full view
      this.canvas.addEventListener('dblclick', () => {
        this.applyZoomPan(null, null);
        if (window.showToast) window.showToast('Reset chart view (100%)', 'info');
      });

      this.canvas.addEventListener('mouseenter', () => {
        this.mouseInside = true;
      });

      this.canvas.addEventListener('mouseleave', () => {
        this.mouseInside = false;
        if (this.isPanning) {
          this.isPanning = false;
        }
        if (this.creationPoints.length === 0) {
          this.tempHoverPoint = null; // drop a one-click tool's preview line
        }
        if (window.StudioState?.data && typeof window.updateStudioReadouts === 'function') {
          window.updateStudioReadouts(window.StudioState.data);
        }
        this.redraw();
      });

      // Right click to cancel in-progress drawing
      this.canvas.addEventListener('contextmenu', (e) => {
        if (this.creationPoints.length > 0) {
          e.preventDefault();
          this.cancelCurrentDrawing();
        }
      });
    }

    getRelativePointer(e) {
      const rect = this.canvas.getBoundingClientRect();
      return {
        x: e.clientX - rect.left,
        y: e.clientY - rect.top
      };
    }

    onPointerDown(e) {
      if (e.button !== 0) return; // Only handle primary left-click
      const pt = this.getRelativePointer(e);
      this.mousePixel = pt;

      const chart = this.getChart();
      if (!chart) return;

      // 1. If currently dragging a handle or clicking an existing handle
      if (this.selectedDrawingId && !this.lockDrawings) {
        const selDrawing = this.drawings.find(d => d.id === this.selectedDrawingId);
        if (selDrawing) {
          const handleIdx = this.hitTestHandles(selDrawing, pt, chart);
          if (handleIdx !== -1) {
            this.activeHandleIndex = handleIdx;
            this.isDraggingHandle = true;
            this.pendingUndo = this.snapshotDrawings();
            try { this.canvas.setPointerCapture(e.pointerId); } catch (err) {}
            return;
          }
        }
      }

      // 2. If in Cursor Mode -> Hit-test drawings for selection (and drag to move), or start PANNING
      if (this.activeTool === 'cursor') {
        const hit = this.hitTestDrawings(pt, chart);
        if (hit) {
          this.selectedDrawingId = hit.id;
          this.showContextBar(hit, pt);
          if (!this.lockDrawings) {
            this.isDraggingBody = true;
            this.bodyDragMoved = false;
            this.bodyDragStartPx = pt;
            this.bodyDragStart = this.pixelToData(pt.x, pt.y, chart, false);
            this.bodyDragOrig = JSON.parse(JSON.stringify(hit.points));
            this.pendingUndo = this.snapshotDrawings();
            try { this.canvas.setPointerCapture(e.pointerId); } catch (err) {}
          }
          this.redraw();
          return;
        } else {
          this.selectedDrawingId = null;
          this.hideContextBar();
        }

        // Start Panning
        const total = chart.data.labels ? chart.data.labels.length : 0;
        if (total > 0) {
          this.isPanning = true;
          this.panStartPt = pt;
          this.panStartMin = (chart.options.scales.x.min !== undefined && chart.options.scales.x.min !== null) 
            ? chart.options.scales.x.min : 0;
          this.panStartMax = (chart.options.scales.x.max !== undefined && chart.options.scales.x.max !== null) 
            ? chart.options.scales.x.max : (total - 1);
          try { this.canvas.setPointerCapture(e.pointerId); } catch (err) {}
          this.canvas.style.cursor = 'grabbing';
          this.redraw();
        }
        return;
      }

      // 3. In Drawing Tool Mode -> Add Point
      const dataPoint = this.pixelToData(pt.x, pt.y, chart);
      this.creationPoints.push(dataPoint);

      const spec = TOOL_SPECS[this.activeTool];
      const requiredPoints = spec ? spec.points : 2;

      if (this.creationPoints.length >= requiredPoints) {
        // Drawing completed!
        const newDrawing = this.buildDrawing(this.activeTool, [...this.creationPoints], chart);
        newDrawing.id = 'draw_' + Date.now() + '_' + Math.floor(Math.random() * 1000);
        newDrawing.createdAt = new Date().toISOString();

        this.pushUndo();
        this.drawings.push(newDrawing);
        this.saveDrawings(this.currentAsset);

        this.creationPoints = [];
        this.tempHoverPoint = null;

        if (!this.stayInDrawMode) {
          this.setTool('cursor');
        }
        // Select after setTool (which clears the selection): the context bar's colour / delete act on the selection
        this.selectedDrawingId = newDrawing.id;

        this.showContextBar(newDrawing, pt);
        this.redraw();
        if (window.showToast) window.showToast(`Completed: ${spec.name}`, 'success');
      } else {
        // Intermediate point placed
        const step = this.creationPoints.length + 1;
        if (window.showToast) window.showToast(`Click point ${step} of ${requiredPoints}`, 'info');
        this.redraw();
      }
    }

    onPointerMove(e) {
      const pt = this.getRelativePointer(e);
      this.mousePixel = pt;

      const chart = this.getChart();
      if (!chart) return;

      // Handle Dragging an existing drawing's anchor point
      if (this.isDraggingHandle && this.selectedDrawingId && this.activeHandleIndex !== -1 && !this.lockDrawings) {
        const selDrawing = this.drawings.find(d => d.id === this.selectedDrawingId);
        if (selDrawing && selDrawing.points[this.activeHandleIndex]) {
          const dataPt = this.pixelToData(pt.x, pt.y, chart);
          selDrawing.points[this.activeHandleIndex] = dataPt;
          this.constrainFixedSquare(selDrawing, chart);
          this.redraw();
          return;
        }
      }

      // Moving a whole drawing: shift every anchor by the same bars and price as the pointer
      if (this.isDraggingBody && this.selectedDrawingId && !this.lockDrawings) {
        const selDrawing = this.drawings.find(d => d.id === this.selectedDrawingId);
        if (selDrawing && this.bodyDragStart && this.bodyDragOrig) {
          if (!this.bodyDragMoved && Math.hypot(pt.x - this.bodyDragStartPx.x, pt.y - this.bodyDragStartPx.y) < 4) {
            return; // a click, not a drag yet
          }
          this.bodyDragMoved = true;
          this.hideContextBar();
          const labels = chart.data?.labels || [];
          const cur = this.pixelToData(pt.x, pt.y, chart, false);
          const dIdx = cur.timeIndex - this.bodyDragStart.timeIndex;
          const dPrice = cur.price - this.bodyDragStart.price;
          selDrawing.points = this.bodyDragOrig.map(p => {
            const at = p.date ? labels.indexOf(p.date) : -1;
            let idx = (at !== -1 ? at : (p.timeIndex || 0)) + dIdx;
            idx = Math.max(0, Math.min(labels.length - 1, idx));
            return { date: labels[idx] || '', timeIndex: idx, price: p.price + dPrice };
          });
          this.canvas.style.cursor = 'move';
          this.redraw();
        }
        return;
      }

      // Handle Panning the chart horizontally
      if (this.isPanning) {
        const chartArea = chart.chartArea;
        if (chartArea && chartArea.width > 0) {
          const dx = pt.x - this.panStartPt.x;
          const totalBars = chart.data.labels ? chart.data.labels.length : 1;
          const windowSize = Math.max(5, this.panStartMax - this.panStartMin);
          const pixelsPerBar = chartArea.width / windowSize;
          const barsShift = Math.round(dx / pixelsPerBar);

          let newMin = this.panStartMin - barsShift;
          let newMax = this.panStartMax - barsShift;

          // Clamp
          if (newMin < 0) {
            newMin = 0;
            newMax = newMin + windowSize;
          }
          if (newMax > totalBars - 1) {
            newMax = totalBars - 1;
            newMin = Math.max(0, newMax - windowSize);
          }

          this.applyZoomPan(newMin, newMax);
        }
        return;
      }

      // Active Tool drawing preview (a one-click tool previews before its click)
      if (this.activeTool !== 'cursor' && (this.creationPoints.length > 0 || TOOL_SPECS[this.activeTool]?.points === 1)) {
        this.tempHoverPoint = this.pixelToData(pt.x, pt.y, chart);
        this.redraw();
        return;
      }

      // Cursor hover feedback & dynamic crosshair / OHLC update
      if (this.activeTool === 'cursor') {
        if (this.selectedDrawingId) {
          const selDrawing = this.drawings.find(d => d.id === this.selectedDrawingId);
          if (selDrawing && this.hitTestHandles(selDrawing, pt, chart) !== -1) {
            this.canvas.style.cursor = 'grab';
            this.redraw();
            return;
          }
        }
        if (this.hitTestDrawings(pt, chart)) {
          this.canvas.style.cursor = 'pointer';
        } else {
          this.canvas.style.cursor = 'grab';
        }

        // Live hover updates
        this.updateHoverOhlc(pt, chart);
        this.redraw();
      }
    }

    onPointerUp(e) {
      if (this.isDraggingHandle) {
        this.isDraggingHandle = false;
        this.activeHandleIndex = -1;
        try { this.canvas.releasePointerCapture(e.pointerId); } catch (err) {}
        if (this.pendingUndo !== null && this.pendingUndo !== this.snapshotDrawings()) this.pushUndo(this.pendingUndo);
        this.pendingUndo = null;
        this.saveDrawings(this.currentAsset);
        this.redraw();
      }
      if (this.isDraggingBody) {
        this.isDraggingBody = false;
        try { this.canvas.releasePointerCapture(e.pointerId); } catch (err) {}
        if (this.bodyDragMoved) {
          if (this.pendingUndo !== null) this.pushUndo(this.pendingUndo);
          this.saveDrawings(this.currentAsset);
          const moved = this.drawings.find(d => d.id === this.selectedDrawingId);
          if (moved) this.showContextBar(moved, this.mousePixel);
        }
        this.pendingUndo = null;
        this.bodyDragMoved = false;
        this.bodyDragOrig = null;
        this.canvas.style.cursor = 'pointer';
        this.redraw();
      }
      if (this.isPanning) {
        this.isPanning = false;
        try { this.canvas.releasePointerCapture(e.pointerId); } catch (err) {}
        this.canvas.style.cursor = (this.activeTool === 'cursor') ? 'grab' : 'crosshair';
        this.redraw();
      }
    }

    onWheel(e) {
      e.preventDefault();
      const chart = this.getChart();
      if (!chart || !chart.chartArea || !chart.scales || !chart.scales.x) return;

      const pt = this.getRelativePointer(e);
      const chartArea = chart.chartArea;
      if (pt.x < chartArea.left || pt.x > chartArea.right) return;

      const totalBars = chart.data.labels ? chart.data.labels.length : 0;
      if (totalBars <= 6) return;

      const currentMin = (chart.options.scales.x.min !== undefined && chart.options.scales.x.min !== null) 
        ? chart.options.scales.x.min : 0;
      const currentMax = (chart.options.scales.x.max !== undefined && chart.options.scales.x.max !== null) 
        ? chart.options.scales.x.max : (totalBars - 1);
      const currentWindow = Math.max(5, currentMax - currentMin);

      // If Shift key held, or deltaX is dominant: PAN horizontally
      if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
        const delta = Math.sign(e.deltaX || e.deltaY);
        const shiftBars = Math.max(1, Math.round(currentWindow * 0.08)) * delta;
        let newMin = currentMin + shiftBars;
        let newMax = currentMax + shiftBars;
        if (newMin < 0) {
          newMin = 0;
          newMax = newMin + currentWindow;
        }
        if (newMax > totalBars - 1) {
          newMax = totalBars - 1;
          newMin = Math.max(0, newMax - currentWindow);
        }
        this.applyZoomPan(newMin, newMax);
        return;
      }

      // Normal wheel: ZOOM
      const mouseRatio = Math.max(0, Math.min(1, (pt.x - chartArea.left) / chartArea.width));
      const zoomFactor = e.deltaY < 0 ? 0.82 : 1.22;
      let newWindow = Math.round(currentWindow * zoomFactor);
      newWindow = Math.max(6, Math.min(totalBars, newWindow));

      if (newWindow >= totalBars) {
        this.applyZoomPan(null, null);
        return;
      }

      const focusBar = currentMin + (currentWindow * mouseRatio);
      let newMin = Math.round(focusBar - (newWindow * mouseRatio));
      let newMax = newMin + newWindow;

      if (newMin < 0) {
        newMin = 0;
        newMax = Math.min(totalBars - 1, newMin + newWindow);
      }
      if (newMax >= totalBars) {
        newMax = totalBars - 1;
        newMin = Math.max(0, newMax - newWindow);
      }

      this.applyZoomPan(newMin, newMax);
    }

    applyZoomPan(min, max) {
      const chart = this.getChart();
      if (!chart || !chart.options || !chart.options.scales || !chart.options.scales.x) return;

      if (min === null || max === null) {
        delete chart.options.scales.x.min;
        delete chart.options.scales.x.max;
      } else {
        chart.options.scales.x.min = min;
        chart.options.scales.x.max = max;
      }
      if (typeof window.studioFitPriceAxis === 'function') {
        window.studioFitPriceAxis(chart, min, max);
      }
      chart.update('none');

      // Synchronize oscillator subplot (RSI / MACD / Volume)
      const oscChart = window.studioOscChartInstance;
      if (oscChart && oscChart.options && oscChart.options.scales && oscChart.options.scales.x) {
        if (min === null || max === null) {
          delete oscChart.options.scales.x.min;
          delete oscChart.options.scales.x.max;
        } else {
          oscChart.options.scales.x.min = min;
          oscChart.options.scales.x.max = max;
        }
        oscChart.update('none');
      }

      // Update Reset Zoom button visibility
      this.updateResetZoomButton(min !== null && max !== null);

      this.redraw();
    }

    updateResetZoomButton(isZoomed) {
      const btn = document.getElementById('studio-zoom-reset-btn');
      if (btn) {
        btn.classList.toggle('visible', !!isZoomed);
      }
    }

    focusForecast() {
      const chart = this.getChart();
      if (!chart || !chart.data || !chart.data.labels) return;
      const totalBars = chart.data.labels.length;
      if (totalBars <= 10) return;

      const histLen = window.StudioState?.data?.dates?.length || 0;
      if (histLen <= 0) return;

      // Focus view on the recent 35 historical candles + the entire 21-day forecast window
      const newMin = Math.max(0, histLen - 35);
      const newMax = totalBars - 1;
      this.applyZoomPan(newMin, newMax);
    }

    updateHoverOhlc(pt, chart) {
      if (!chart || !chart.scales || !chart.scales.x) return;
      const chartArea = chart.chartArea;
      if (!chartArea || pt.x < chartArea.left || pt.x > chartArea.right || pt.y < chartArea.top || pt.y > chartArea.bottom) return;

      const idx = Math.round(chart.scales.x.getValueForPixel(pt.x));
      const data = window.StudioState?.data;
      if (!data) return;

      const ohlcv = data.ohlcv;
      const totalHist = data.dates ? data.dates.length : (ohlcv?.close?.length || 0);

      if (ohlcv && idx >= 0 && idx < totalHist) {
        const o = ohlcv.open?.[idx];
        const h = ohlcv.high?.[idx];
        const l = ohlcv.low?.[idx];
        const c = ohlcv.close?.[idx];
        const v = ohlcv.volume?.[idx] || 0;

        const oEl = document.getElementById('studio-o');
        const hEl = document.getElementById('studio-h');
        const lEl = document.getElementById('studio-l');
        const cEl = document.getElementById('studio-c');
        const vEl = document.getElementById('studio-v');
        const fmt = window.studioFmtPrice || ((x) => `$${Number(x).toFixed(2)}`);

        if (o !== undefined && oEl) oEl.textContent = fmt(o);
        if (h !== undefined && hEl) hEl.textContent = fmt(h);
        if (l !== undefined && lEl) lEl.textContent = fmt(l);
        if (c !== undefined && cEl) cEl.textContent = fmt(c);
        if (vEl) vEl.textContent = window.studioFmtVolume ? window.studioFmtVolume(v) : String(v);
      }
    }

    drawCrosshair(ctx, chartArea, pt, chart) {
      if (!chart || !chart.scales || !chart.scales.x || !chart.scales.y) return;

      // The vertical line snaps to the bar under the pointer (TradingView's crosshair), the horizontal one follows it
      const snapIdx = Math.round(chart.scales.x.getValueForPixel(pt.x));
      const snapX = chart.scales.x.getPixelForValue(snapIdx);
      const px = Math.max(chartArea.left, Math.min(chartArea.right, Number.isFinite(snapX) ? snapX : pt.x));
      const py = Math.max(chartArea.top, Math.min(chartArea.bottom, pt.y));

      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1;
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.28)';

      // Vertical crosshair line
      ctx.beginPath();
      ctx.moveTo(px, chartArea.top);
      ctx.lineTo(px, chartArea.bottom);
      ctx.stroke();

      // Horizontal crosshair line
      ctx.beginPath();
      ctx.moveTo(chartArea.left, py);
      ctx.lineTo(chartArea.right, py);
      ctx.stroke();

      // Price badge on the right Y-axis
      const priceVal = chart.scales.y.getValueForPixel(py);
      if (priceVal !== undefined && !isNaN(priceVal)) {
        const isNorm = window.StudioState?.scaleMode === 'norm';
        const priceText = isNorm ? priceVal.toFixed(3) : (window.studioFmtPrice ? window.studioFmtPrice(priceVal) : priceVal.toFixed(2));
        ctx.font = '600 10px "JetBrains Mono", monospace';
        const textW = ctx.measureText(priceText).width;
        const badgeW = textW + 12;
        const badgeH = 18;
        const badgeX = chartArea.right + 2;
        const badgeY = py - badgeH / 2;

        ctx.fillStyle = '#1E293B';
        ctx.strokeStyle = '#38BDF8';
        ctx.lineWidth = 1;
        ctx.setLineDash([]);
        ctx.fillRect(badgeX, badgeY, badgeW, badgeH);
        ctx.strokeRect(badgeX, badgeY, badgeW, badgeH);

        ctx.fillStyle = '#38BDF8';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        ctx.fillText(priceText, badgeX + 6, py);
      }

      // Date badge on bottom X-axis
      const barIdx = Math.round(chart.scales.x.getValueForPixel(px));
      const labels = chart.data?.labels || [];
      const dateText = labels[barIdx];
      if (dateText) {
        const histLen = window.StudioState?.data?.dates?.length || 0;
        let badgeDisplay = dateText;
        let isForecastBar = false;
        if (histLen > 0 && barIdx >= histLen) {
          const fwdDay = barIdx - histLen + 1;
          if (fwdDay <= 21) {
            badgeDisplay = `${dateText} (+${fwdDay}d)`;
            isForecastBar = true;
          }
        } else if (histLen > 0 && barIdx === histLen - 1) {
          badgeDisplay = `${dateText} [Now]`;
          isForecastBar = true;
        }

        ctx.font = '600 10px "JetBrains Mono", monospace';
        const textW = ctx.measureText(badgeDisplay).width;
        const badgeW = textW + 12;
        const badgeH = 18;
        const badgeX = px - badgeW / 2;
        const badgeY = chartArea.bottom + 2;

        ctx.fillStyle = '#1E293B';
        ctx.strokeStyle = isForecastBar ? '#38BDF8' : '#64748B';
        ctx.lineWidth = 1;
        ctx.setLineDash([]);
        ctx.fillRect(badgeX, badgeY, badgeW, badgeH);
        ctx.strokeRect(badgeX, badgeY, badgeW, badgeH);

        ctx.fillStyle = isForecastBar ? '#38BDF8' : '#E2E8F0';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(badgeDisplay, px, badgeY + badgeH / 2);
      }

      ctx.restore();
    }

    hitTestHandles(drawing, pt, chart) {
      if (!drawing || !drawing.points) return -1;
      for (let i = 0; i < drawing.points.length; i++) {
        const pxPt = this.dataToPixel(drawing.points[i], chart);
        if (!pxPt.valid) continue;
        const dist = Math.hypot(pxPt.x - pt.x, pxPt.y - pt.y);
        if (dist <= 8) {
          return i;
        }
      }
      return -1;
    }

    hitTestDrawings(pt, chart) {
      if (this.hideDrawings) return null;
      for (let i = this.drawings.length - 1; i >= 0; i--) {
        const d = this.drawings[i];
        if (this.isPointNearDrawing(d, pt, chart)) {
          return d;
        }
      }
      return null;
    }

    isPointNearDrawing(drawing, pt, chart) {
      if (drawing.type === 'hline') {
        const p = drawing.points[0] ? this.dataToPixel(drawing.points[0], chart) : null;
        const area = chart.chartArea;
        return !!(p && p.valid && area && pt.x >= area.left && pt.x <= area.right && Math.abs(pt.y - p.y) < 6);
      }
      const points = drawing.points.map(p => this.dataToPixel(p, chart)).filter(p => p.valid);
      if (points.length < 2) return false;

      // Near an anchor or the anchor-to-anchor guide
      for (let i = 0; i < points.length - 1; i++) {
        if (this.distToSegment(pt, points[i], points[i + 1]) < 7) return true;
      }

      // Anything the tool drew on the last frame: its level lines, rays, arcs and shaded zones
      const shapes = this._hitShapes && this._hitShapes.get(drawing.id);
      if (shapes) {
        for (const s of shapes) {
          if (s.k === 's' && this.distToSegment(pt, { x: s.x1, y: s.y1 }, { x: s.x2, y: s.y2 }) < 6) return true;
          if (s.k === 'r' && pt.x >= s.x0 && pt.x <= s.x1 && pt.y >= s.y0 && pt.y <= s.y1) return true;
          if (s.k === 'p') {
            for (let i = 1; i < s.pts.length; i++) {
              if (this.distToSegment(pt, s.pts[i - 1], s.pts[i]) < 6) return true;
            }
          }
        }
      }
      return false;
    }

    distToSegment(p, a, b) {
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const lenSq = dx * dx + dy * dy;
      if (lenSq === 0) return Math.hypot(p.x - a.x, p.y - a.y);
      let t = ((p.x - a.x) * dx + (p.y - a.y) * dy) / lenSq;
      t = Math.max(0, Math.min(1, t));
      return Math.hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy));
    }

    // Context Bar UI for active selected drawing
    // Floating bar for the selected drawing: colour, line width, the tool's switches (levels, extend, prices, fill,
    // reverse, grid, fans, arcs...), clone and delete. Rebuilt on every change so the switches show their state.
    showContextBar(drawing, pt) {
      const bar = document.getElementById('studio-drawing-context-bar');
      if (!bar || !drawing) return;
      const panel = document.getElementById('studio-levels-panel');
      if (panel && panel.dataset.drawingId !== drawing.id) this.hideLevelsPanel();

      const make = (tag, cls, text, title) => {
        const n = document.createElement(tag);
        if (cls) n.className = cls;
        if (text !== undefined) n.textContent = text;
        if (title) n.title = title;
        return n;
      };
      const opts = this.toolOpts(drawing);
      const act = (fn) => {
        if (this.lockDrawings) return;
        this.pushUndo();
        fn();
        this.saveDrawings(this.currentAsset);
        this.redraw();
        this.showContextBar(drawing);
      };
      const setOpt = (key, value) => act(() => { drawing.opts = Object.assign({}, opts, drawing.opts || {}, { [key]: value }); });

      bar.innerHTML = '';
      bar.style.display = 'flex';
      bar.appendChild(make('span', 'ctx-tool-name', drawing.name || TOOL_SPECS[drawing.type]?.name || 'Drawing'));
      bar.appendChild(make('div', 'ctx-divider'));

      const picker = make('label', 'ctx-color-picker', undefined, 'Line colour');
      const colorInput = document.createElement('input');
      colorInput.type = 'color';
      colorInput.className = 'ctx-color-input';
      colorInput.value = /^#[0-9a-f]{6}$/i.test(drawing.color || '') ? drawing.color : '#38BDF8';
      let colourUndo = false;
      colorInput.oninput = (e) => {
        if (this.lockDrawings) return;
        if (!colourUndo) { this.pushUndo(); colourUndo = true; }
        drawing.color = e.target.value;
        this.saveDrawings(this.currentAsset);
        this.redraw();
      };
      picker.appendChild(colorInput);
      bar.appendChild(picker);

      const lw = drawing.lineWidth || 1.5;
      const widthBtn = make('button', 'ctx-btn ctx-opt', `━ ${lw}`, 'Line width');
      widthBtn.type = 'button';
      widthBtn.onclick = () => act(() => {
        const steps = [1, 1.5, 2, 3];
        drawing.lineWidth = steps[(steps.indexOf(lw) + 1) % steps.length] || 1.5;
      });
      bar.appendChild(widthBtn);

      const EXT_LABEL = { none: 'No ext', right: 'Ext →', left: '← Ext', both: '↔ Ext' };
      const TOGGLES = {
        prices: ['$ Prices', 'Show the price of each level'],
        fill: ['▦ Fill', 'Shade between the levels'],
        reverse: ['⇅ Reverse', 'Swap the anchors the levels are measured from'],
        grid: ['# Grid', 'Level grid inside the box'],
        full: ['◯ Full', 'Full circles instead of half arcs'],
        angles: ['╳ Angles', 'Corner-to-corner angles'],
        fans: ['⟋ Fans', 'Gann angles (1x8 ... 8x1)'],
        arcs: ['◠ Arcs', 'Gann arcs'],
      };
      (TOOL_FEATURES[drawing.type] || []).forEach(f => {
        let btn;
        if (f === 'levels') {
          btn = make('button', 'ctx-btn ctx-opt', '⚙ Levels', 'Edit, add or switch off levels; save as the default');
          btn.onclick = () => this.toggleLevelsPanel(drawing);
        } else if (f === 'extend') {
          const cur = opts.extend || 'none';
          btn = make('button', `ctx-btn ctx-opt${cur !== 'none' ? ' on' : ''}`, EXT_LABEL[cur] || 'No ext', 'Extend lines: none / right / left / both');
          const order = ['none', 'right', 'left', 'both'];
          btn.onclick = () => setOpt('extend', order[(order.indexOf(cur) + 1) % order.length]);
        } else if (TOGGLES[f]) {
          btn = make('button', `ctx-btn ctx-opt${opts[f] ? ' on' : ''}`, TOGGLES[f][0], TOGGLES[f][1]);
          btn.onclick = () => setOpt(f, !opts[f]);
        }
        if (btn) {
          btn.type = 'button';
          bar.appendChild(btn);
        }
      });

      bar.appendChild(make('div', 'ctx-divider'));
      const cloneBtn = make('button', 'ctx-btn ctx-opt', '⧉', 'Clone (a copy 5 bars to the right)');
      cloneBtn.type = 'button';
      cloneBtn.onclick = () => this.cloneDrawing(drawing);
      bar.appendChild(cloneBtn);
      const delBtn = make('button', 'ctx-btn ctx-btn-delete', '🗑', 'Delete Drawing (Del)');
      delBtn.type = 'button';
      delBtn.onclick = () => this.deleteSelectedDrawing();
      bar.appendChild(delBtn);
    }

    hideContextBar() {
      const bar = document.getElementById('studio-drawing-context-bar');
      if (bar) bar.style.display = 'none';
      this.hideLevelsPanel();
    }

    cloneDrawing(drawing) {
      const chart = this.getChart();
      if (!chart || !drawing) return;
      const labels = chart.data?.labels || [];
      this.pushUndo();
      const copy = JSON.parse(JSON.stringify(drawing));
      copy.id = 'draw_' + Date.now() + '_' + Math.floor(Math.random() * 1000);
      copy.createdAt = new Date().toISOString();
      copy.points = copy.points.map(p => {
        const idx = Math.max(0, Math.min(labels.length - 1, this.pointIdx(p, chart) + 5));
        return { date: labels[idx] || '', timeIndex: idx, price: p.price };
      });
      this.drawings.push(copy);
      this.selectedDrawingId = copy.id;
      this.saveDrawings(this.currentAsset);
      this.redraw();
      this.showContextBar(copy);
      if (window.showToast) window.showToast(`Cloned ${copy.name || 'drawing'}`, 'info');
    }

    toggleLevelsPanel(drawing) {
      const open = document.getElementById('studio-levels-panel');
      if (open && open.dataset.drawingId === drawing.id) {
        this.hideLevelsPanel();
      } else {
        this.showLevelsPanel(drawing);
      }
    }

    hideLevelsPanel() {
      const open = document.getElementById('studio-levels-panel');
      if (open) open.remove();
    }

    // Levels editor: switch levels on/off, edit their values and colours, add / remove levels, the fixed square's
    // price-per-bar; "Save as default" makes these the levels and switches of every new drawing of this tool.
    showLevelsPanel(drawing) {
      const host = this.canvas?.parentElement;
      if (!host || !drawing) return;
      this.hideLevelsPanel();
      if (!Array.isArray(drawing.levels) || !drawing.levels.length) {
        drawing.levels = this.toolLevels(drawing).map(l => ({ ...l }));
      }
      let undoTaken = false;
      const before = () => {
        if (!undoTaken) { this.pushUndo(); undoTaken = true; }
      };
      const after = () => {
        this.saveDrawings(this.currentAsset);
        this.redraw();
      };
      const make = (tag, cls, text) => {
        const n = document.createElement(tag);
        if (cls) n.className = cls;
        if (text !== undefined) n.textContent = text;
        return n;
      };

      const panel = make('div', 'studio-levels-panel');
      panel.id = 'studio-levels-panel';
      panel.dataset.drawingId = drawing.id;

      const head = make('div', 'lvl-head');
      head.appendChild(make('span', '', `${drawing.name || 'Drawing'} · levels`));
      const closeBtn = make('button', 'lvl-btn', '✕');
      closeBtn.type = 'button';
      closeBtn.title = 'Close (Esc)';
      closeBtn.onclick = () => this.hideLevelsPanel();
      head.appendChild(closeBtn);
      panel.appendChild(head);

      const list = make('div', 'lvl-list');
      drawing.levels.forEach((l, i) => {
        const row = make('div', 'lvl-row');
        const on = document.createElement('input');
        on.type = 'checkbox';
        on.checked = l.on !== false;
        on.onchange = () => { before(); drawing.levels[i].on = on.checked; after(); };
        const val = document.createElement('input');
        val.type = 'number';
        val.step = '0.001';
        val.className = 'lvl-value';
        val.value = String(l.value);
        val.onchange = () => {
          const v = parseFloat(val.value);
          if (!Number.isFinite(v)) return;
          before();
          drawing.levels[i].value = v;
          if (drawing.type === 'gann_fan') delete drawing.levels[i].name;
          after();
        };
        const col = document.createElement('input');
        col.type = 'color';
        col.className = 'lvl-color';
        col.value = /^#[0-9a-f]{6}$/i.test(l.color || '') ? l.color : '#38BDF8';
        col.oninput = () => { before(); drawing.levels[i].color = col.value; after(); };
        const del = make('button', 'lvl-btn', '✕');
        del.type = 'button';
        del.title = 'Remove this level';
        del.onclick = () => { before(); drawing.levels.splice(i, 1); after(); this.showLevelsPanel(drawing); };
        row.appendChild(on);
        if (l.name) row.appendChild(make('span', 'lvl-name', l.name));
        row.appendChild(val);
        row.appendChild(col);
        row.appendChild(del);
        list.appendChild(row);
      });
      panel.appendChild(list);

      if (drawing.type === 'gann_square_fixed') {
        const row = make('div', 'lvl-row lvl-ppb');
        row.appendChild(make('span', 'lvl-name', 'Price per bar'));
        const ppb = document.createElement('input');
        ppb.type = 'number';
        ppb.step = 'any';
        ppb.className = 'lvl-value';
        ppb.value = String(Number(drawing.opts?.ppb || this.defaultPricePerBar()).toPrecision(6));
        ppb.onchange = () => {
          const v = parseFloat(ppb.value);
          if (!(v > 0)) return;
          before();
          drawing.opts = Object.assign({}, drawing.opts || {}, { ppb: v });
          this.constrainFixedSquare(drawing);
          after();
        };
        row.appendChild(ppb);
        panel.appendChild(row);
      }

      const foot = make('div', 'lvl-foot');
      const addBtn = make('button', 'lvl-btn', '+ Level');
      addBtn.type = 'button';
      addBtn.onclick = () => {
        before();
        const top = Math.max(0, ...drawing.levels.map(x => Number(x.value) || 0));
        drawing.levels.push({ value: Number((top + 0.5).toFixed(3)), color: '#38BDF8', on: true });
        after();
        this.showLevelsPanel(drawing);
      };
      const saveBtn = make('button', 'lvl-btn', 'Save as default');
      saveBtn.type = 'button';
      saveBtn.title = 'New drawings of this tool start with these levels and switches';
      saveBtn.onclick = () => {
        const opts = Object.assign({}, drawing.opts || {});
        delete opts.ppb;
        const tpl = { levels: drawing.levels.map(x => ({ ...x })), opts };
        try { localStorage.setItem(`studio_tool_template_${drawing.type}`, JSON.stringify(tpl)); } catch (err) {}
        if (!this._templates) this._templates = {};
        this._templates[drawing.type] = tpl;
        if (window.showToast) window.showToast(`Saved as the default for ${drawing.name || drawing.type}`, 'success');
      };
      const resetBtn = make('button', 'lvl-btn', 'Reset');
      resetBtn.type = 'button';
      resetBtn.title = 'Back to the built-in levels and switches (and forget the saved default)';
      resetBtn.onclick = () => {
        before();
        try { localStorage.removeItem(`studio_tool_template_${drawing.type}`); } catch (err) {}
        if (this._templates) this._templates[drawing.type] = null;
        const ppbKeep = drawing.opts?.ppb;
        drawing.levels = (DEFAULT_LEVELS[drawing.type] || []).map(x => ({ ...x }));
        drawing.opts = Object.assign({}, TOOL_DEFAULT_OPTS[drawing.type] || {});
        if (ppbKeep) drawing.opts.ppb = ppbKeep;
        after();
        this.showLevelsPanel(drawing);
        this.showContextBar(drawing);
      };
      foot.appendChild(addBtn);
      foot.appendChild(saveBtn);
      foot.appendChild(resetBtn);
      panel.appendChild(foot);

      host.appendChild(panel);
    }

    // ==========================================
    // RENDERING PIPELINE
    // ==========================================
    redraw() {
      if (!this.canvas || !this.ctx) return;
      const chart = this.getChart();
      if (!chart || !chart.chartArea) return;

      const dpr = window.devicePixelRatio || 1;
      const w = this.canvas.width / dpr;
      const h = this.canvas.height / dpr;

      this.ctx.clearRect(0, 0, w, h);

      const chartArea = chart.chartArea;

      // 0. Last price line + tag on the price axis (shown even when drawings are hidden)
      this.drawLastPriceTag(chart, chartArea);

      if (this.hideDrawings) {
        if (this.activeTool === 'cursor' && this.mouseInside && this.mousePixel &&
            this.mousePixel.x >= chartArea.left && this.mousePixel.x <= chartArea.right &&
            this.mousePixel.y >= chartArea.top && this.mousePixel.y <= chartArea.bottom) {
          this.drawCrosshair(this.ctx, chartArea, this.mousePixel, chart);
        }
        return;
      }

      // 1. Draw confirmed drawings (each records the shapes it drew, for click-selection)
      this._hitShapes = new Map();
      for (const d of this.drawings) {
        const isSelected = (d.id === this.selectedDrawingId);
        this.renderSingleDrawing(d, chart, chartArea, isSelected);
      }

      // 2. Draw in-progress preview
      if (this.activeTool !== 'cursor' && this.tempHoverPoint &&
          (this.creationPoints.length > 0 || TOOL_SPECS[this.activeTool]?.points === 1)) {
        const previewDrawing = this.buildDrawing(this.activeTool, [...this.creationPoints, { ...this.tempHoverPoint }], chart);
        previewDrawing.isPreview = true;
        this.renderSingleDrawing(previewDrawing, chart, chartArea, false);
      }

      // 3. TradingView Dynamic Crosshair
      if (this.activeTool === 'cursor' && this.mouseInside && this.mousePixel && 
          this.mousePixel.x >= chartArea.left && this.mousePixel.x <= chartArea.right && 
          this.mousePixel.y >= chartArea.top && this.mousePixel.y <= chartArea.bottom) {
        this.drawCrosshair(this.ctx, chartArea, this.mousePixel, chart);
      }
    }

    // A new drawing (or the live preview) with its own copy of the tool's levels and options (the saved template or
    // the defaults), so later template changes do not move drawings already on the chart.
    buildDrawing(type, points, chart) {
      const spec = TOOL_SPECS[type] || {};
      const d = {
        type,
        name: spec.name || type,
        points,
        color: '#38BDF8',
        lineWidth: 1.5,
      };
      if (DEFAULT_LEVELS[type]) d.levels = this.toolLevels({ type }).map(l => ({ ...l }));
      d.opts = this.toolOpts({ type });
      if (type === 'gann_square_fixed') {
        if (!(Number(d.opts.ppb) > 0)) d.opts.ppb = this.defaultPricePerBar();
        this.constrainFixedSquare(d, chart);
      }
      return d;
    }

    renderSingleDrawing(drawing, chart, chartArea, isSelected) {
      const ctx = this.ctx;
      const pts = drawing.points.map(p => this.dataToPixel(p, chart)).filter(p => p.valid);
      if (pts.length === 0) return;

      ctx.save();

      // Clip to chartArea so drawings don't bleed onto axis labels
      ctx.beginPath();
      ctx.rect(chartArea.left, chartArea.top, chartArea.width, chartArea.height);
      ctx.clip();

      const baseColor = drawing.color || '#38BDF8';
      ctx.lineWidth = drawing.lineWidth || 1.5;
      ctx.strokeStyle = baseColor;
      this._hit = drawing.isPreview ? null : [];

      switch (drawing.type) {
        case 'fib_retracement':
          this.drawFibRetracement(ctx, pts, drawing, chartArea);
          break;
        case 'fib_trend_extension':
          this.drawFibTrendExtension(ctx, pts, drawing, chartArea);
          break;
        case 'fib_channel':
          this.drawFibChannel(ctx, pts, drawing, chartArea);
          break;
        case 'fib_time_zone':
          this.drawFibTimeZone(ctx, pts, drawing, chartArea);
          break;
        case 'fib_speed_fan':
          this.drawFibSpeedFan(ctx, pts, drawing, chartArea);
          break;
        case 'fib_trend_time':
          this.drawFibTrendTime(ctx, pts, drawing, chartArea);
          break;
        case 'fib_circles':
          this.drawFibCircles(ctx, pts, drawing, chartArea);
          break;
        case 'fib_spiral':
          this.drawFibSpiral(ctx, pts, drawing, chartArea);
          break;
        case 'fib_speed_arcs':
          this.drawFibSpeedArcs(ctx, pts, drawing, chartArea);
          break;
        case 'fib_wedge':
          this.drawFibWedge(ctx, pts, drawing, chartArea);
          break;
        case 'pitchfan':
          this.drawPitchfan(ctx, pts, drawing, chartArea);
          break;
        case 'gann_box':
          this.drawGannBox(ctx, pts, drawing, chartArea);
          break;
        case 'gann_square_fixed':
          this.drawGannSquareFixed(ctx, pts, drawing, chartArea);
          break;
        case 'gann_square':
          this.drawGannSquare(ctx, pts, drawing, chartArea);
          break;
        case 'gann_fan':
          this.drawGannFan(ctx, pts, drawing, chartArea);
          break;
        case 'trendline':
          this.drawTrendline(ctx, pts, drawing);
          break;
        case 'hline':
          this.drawHorizontalLine(ctx, pts, drawing, chartArea);
          break;
        case 'measure':
          this.drawMeasure(ctx, pts, drawing, chart);
          break;
        default:
          this.drawTrendline(ctx, pts, drawing);
          break;
      }

      ctx.restore();
      if (this._hit && drawing.id && this._hitShapes) this._hitShapes.set(drawing.id, this._hit);
      this._hit = null;

      // A horizontal line carries its price on the axis, like TradingView's
      if (drawing.type === 'hline' && pts[0] && pts[0].y >= chartArea.top && pts[0].y <= chartArea.bottom) {
        this.drawAxisTag(pts[0].y, drawing.points[0].price, baseColor, '#0E131F', chartArea);
      }

      // Render Handles on top of drawing
      if (isSelected || drawing.isPreview) {
        this.renderHandles(pts, isSelected);
      }
    }

    renderHandles(pts, isSelected) {
      const ctx = this.ctx;
      pts.forEach((pt, i) => {
        ctx.save();
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, 5, 0, Math.PI * 2);
        ctx.fillStyle = isSelected ? '#00E676' : '#38BDF8';
        ctx.shadowColor = isSelected ? 'rgba(0, 230, 118, 0.6)' : 'rgba(56, 189, 248, 0.6)';
        ctx.shadowBlur = 8;
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = '#0E131F';
        ctx.stroke();
        ctx.restore();
      });
    }

    // =============================================================
    // FIBONACCI & GANN TOOLS (rebuilt 2026-11-03 to TradingView's geometry)
    // Levels are computed in PRICE and BAR space from the stored anchors and only then mapped to pixels, so the price
    // printed on a level is exact and a drawing stays on its prices / bars while the chart zooms, pans or rescales.
    // Each tool records what it drew (segments, arcs, filled zones) for click-selection (hitShapes).
    // =============================================================

    pointIdx(point, chart) {
      const labels = chart.data?.labels || [];
      const at = (point && point.date) ? labels.indexOf(point.date) : -1;
      if (at !== -1) return at;
      return (point && typeof point.timeIndex === 'number') ? point.timeIndex : 0;
    }

    xOfIdx(idx, chart) {
      return chart.scales.x.getPixelForValue(idx);
    }

    yOfPrice(price, chart) {
      return chart.scales.y.getPixelForValue(this.toDisplayPrice(price));
    }

    // Anchors in bar / price space plus their pixels
    anchors(drawing, chart) {
      return drawing.points.map(p => {
        const idx = this.pointIdx(p, chart);
        const price = Number(p.price);
        return { idx, price, x: this.xOfIdx(idx, chart), y: this.yOfPrice(price, chart) };
      });
    }

    savedTemplate(type) {
      if (!this._templates) this._templates = {};
      if (!(type in this._templates)) {
        try {
          this._templates[type] = JSON.parse(localStorage.getItem(`studio_tool_template_${type}`) || 'null');
        } catch (err) {
          this._templates[type] = null;
        }
      }
      return this._templates[type];
    }

    toolOpts(drawing) {
      const tpl = this.savedTemplate(drawing.type);
      return Object.assign({}, TOOL_DEFAULT_OPTS[drawing.type] || {}, (tpl && tpl.opts) || {}, drawing.opts || {});
    }

    toolLevels(drawing) {
      if (Array.isArray(drawing.levels) && drawing.levels.length) return drawing.levels;
      const tpl = this.savedTemplate(drawing.type);
      if (tpl && Array.isArray(tpl.levels) && tpl.levels.length) return tpl.levels.map(l => ({ ...l }));
      return (DEFAULT_LEVELS[drawing.type] || []).map(l => ({ ...l }));
    }

    activeLevels(drawing) {
      return this.toolLevels(drawing)
        .filter(l => l && l.on !== false && Number.isFinite(Number(l.value)))
        .map(l => ({ ...l, value: Number(l.value), color: l.color || '#38BDF8' }));
    }

    // A "1x1" scale for the fixed Gann square: the mean absolute close-to-close move of the loaded bars, so one square
    // is as many average daily moves tall as it is bars wide.
    defaultPricePerBar() {
      const c = window.StudioState?.data?.ohlcv?.close || [];
      let sum = 0;
      let n = 0;
      for (let i = Math.max(1, c.length - 100); i < c.length; i++) {
        if (typeof c[i] === 'number' && typeof c[i - 1] === 'number') {
          sum += Math.abs(c[i] - c[i - 1]);
          n++;
        }
      }
      return n ? (sum / n) || 1e-9 : 1;
    }

    constrainFixedSquare(drawing, chart) {
      if (!drawing || drawing.type !== 'gann_square_fixed' || !drawing.points || drawing.points.length < 2) return;
      chart = chart || this.getChart();
      if (!chart) return;
      const ppb = Number(drawing.opts?.ppb) > 0 ? Number(drawing.opts.ppb) : this.defaultPricePerBar();
      const a = drawing.points[0];
      const b = drawing.points[1];
      const bars = Math.abs(this.pointIdx(b, chart) - this.pointIdx(a, chart));
      if (bars === 0) return;
      const sign = (Number(b.price) >= Number(a.price)) ? 1 : -1;
      b.price = Number(a.price) + sign * bars * ppb;
    }

    // ---- recorded shapes (for selection) and stroke helpers ----
    hitSeg(x1, y1, x2, y2) {
      if (this._hit) this._hit.push({ k: 's', x1, y1, x2, y2 });
    }

    hitPoly(pts) {
      if (this._hit && pts.length > 1) this._hit.push({ k: 'p', pts });
    }

    hitArea(x0, y0, x1, y1) {
      if (this._hit) this._hit.push({ k: 'r', x0: Math.min(x0, x1), y0: Math.min(y0, y1), x1: Math.max(x0, x1), y1: Math.max(y0, y1) });
    }

    strokeSeg(ctx, x1, y1, x2, y2) {
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
      this.hitSeg(x1, y1, x2, y2);
    }

    // Elliptical arc from angle a0 to a1 (radians, canvas orientation), the short or the stated way; recorded as a polyline.
    strokeArc(ctx, cx, cy, rx, ry, a0, a1, ccw = false) {
      if (!(rx > 0.5) || !(ry > 0.5)) return;
      ctx.beginPath();
      ctx.ellipse(cx, cy, rx, ry, 0, a0, a1, ccw);
      ctx.stroke();
      let span = a1 - a0;
      if (!ccw && span < 0) span += Math.PI * 2;
      if (ccw && span > 0) span -= Math.PI * 2;
      if (Math.abs(a1 - a0) >= Math.PI * 2 - 1e-6) span = ccw ? -Math.PI * 2 : Math.PI * 2;
      const pts = [];
      for (let i = 0; i <= 48; i++) {
        const t = a0 + span * (i / 48);
        pts.push({ x: cx + rx * Math.cos(t), y: cy + ry * Math.sin(t) });
      }
      this.hitPoly(pts);
    }

    // Where the ray from (x0, y0) through (x1, y1) leaves the chart area (never short of (x1, y1)).
    rayEnd(x0, y0, x1, y1, area) {
      const dx = x1 - x0;
      const dy = y1 - y0;
      if (Math.abs(dx) < 1e-9 && Math.abs(dy) < 1e-9) return { x: x1, y: y1 };
      let t = Infinity;
      if (dx > 1e-9) t = Math.min(t, (area.right - x0) / dx);
      else if (dx < -1e-9) t = Math.min(t, (area.left - x0) / dx);
      if (dy > 1e-9) t = Math.min(t, (area.bottom - y0) / dy);
      else if (dy < -1e-9) t = Math.min(t, (area.top - y0) / dy);
      if (!Number.isFinite(t) || t < 1) t = 1;
      return { x: x0 + dx * t, y: y0 + dy * t };
    }

    // A segment a-b, extended to the chart edge on the side(s) the extend option names.
    extendSeg(a, b, mode, area) {
      let p = { x: a.x, y: a.y };
      let q = { x: b.x, y: b.y };
      if (q.x < p.x) [p, q] = [q, p];
      const right = (mode === 'right' || mode === 'both');
      const left = (mode === 'left' || mode === 'both');
      const q2 = right ? this.rayEnd(p.x, p.y, q.x, q.y, area) : q;
      const p2 = left ? this.rayEnd(q.x, q.y, p.x, p.y, area) : p;
      return [p2, q2];
    }

    levelText(ctx, text, x, y, color, align = 'left', baseline = 'bottom') {
      ctx.save();
      ctx.fillStyle = color;
      ctx.font = '10px "JetBrains Mono", monospace';
      ctx.textAlign = align;
      ctx.textBaseline = baseline;
      ctx.fillText(text, x, y);
      ctx.restore();
    }

    fmtRatio(v) {
      return String(Number(Number(v).toFixed(3)));
    }

    // Price for a level label: real price in Price ($) view, P / max(P) in the Normalized view
    levelLabel(value, price, showPrice) {
      return showPrice ? `${this.fmtRatio(value)} (${this.axisPriceText(price)})` : this.fmtRatio(value);
    }

    dateLabel(idx, chart) {
      const labels = chart.data?.labels || [];
      const r = Math.round(idx);
      if (r >= 0 && r < labels.length && labels[r]) return labels[r];
      const last = labels.length - 1;
      return r > last ? `+${r - last} bars` : '';
    }

    trendGuide(ctx, a, b, drawing) {
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1;
      ctx.strokeStyle = withAlpha(drawing.color || '#38BDF8', 0.75);
      this.strokeSeg(ctx, a.x, a.y, b.x, b.y);
      ctx.restore();
    }

    // -------------------------------------------------------------
    // 1. Fib Retracement: level 0 on the second anchor, 1 on the first (TradingView's convention: drawn from a swing
    //    low to a swing high, 0.618 is the 61.8% pull-back from the high). "Reverse" swaps the ends.
    // -------------------------------------------------------------
    drawFibRetracement(ctx, pts, drawing, chartArea) {
      const chart = this.getChart();
      const A = this.anchors(drawing, chart);
      if (A.length < 2) return;
      const o = this.toolOpts(drawing);
      const [a, b] = A;
      const start = o.reverse ? b : a;
      const end = o.reverse ? a : b;
      const extL = (o.extend === 'left' || o.extend === 'both');
      const extR = (o.extend === 'right' || o.extend === 'both');
      const left = extL ? chartArea.left : Math.min(a.x, b.x);
      const right = extR ? chartArea.right : Math.max(a.x, b.x);
      this.trendGuide(ctx, a, b, drawing);

      const rows = this.activeLevels(drawing)
        .map(l => {
          const price = end.price + l.value * (start.price - end.price);
          return { l, price, y: this.yOfPrice(price, chart) };
        })
        .sort((p, q) => p.l.value - q.l.value);

      if (o.fill) {
        for (let i = 1; i < rows.length; i++) {
          ctx.fillStyle = withAlpha(rows[i].l.color, 0.09);
          ctx.fillRect(left, rows[i - 1].y, right - left, rows[i].y - rows[i - 1].y);
          this.hitArea(left, rows[i - 1].y, right, rows[i].y);
        }
      }
      const lw = drawing.lineWidth || 1.5;
      rows.forEach(r => {
        ctx.save();
        ctx.strokeStyle = r.l.color;
        ctx.lineWidth = (r.l.value === 0 || r.l.value === 1) ? lw : Math.max(1, lw * 0.75);
        this.strokeSeg(ctx, left, r.y, right, r.y);
        ctx.restore();
        this.levelText(ctx, this.levelLabel(r.l.value, r.price, o.prices), Math.max(left, chartArea.left) + 4, r.y - 2, r.l.color);
      });
    }

    // -------------------------------------------------------------
    // 2. Trend-based Fib Extension: A-B is the impulse, C the pull-back; level v sits at C + v * (B - A).
    // -------------------------------------------------------------
    drawFibTrendExtension(ctx, pts, drawing, chartArea) {
      const chart = this.getChart();
      const A = this.anchors(drawing, chart);
      if (A.length < 2) return;
      const o = this.toolOpts(drawing);
      const [a, b] = A;
      const c = A[2] || b;
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1;
      ctx.strokeStyle = withAlpha(drawing.color || '#38BDF8', 0.75);
      this.strokeSeg(ctx, a.x, a.y, b.x, b.y);
      if (A[2]) this.strokeSeg(ctx, b.x, b.y, c.x, c.y);
      ctx.restore();
      if (!A[2]) return;

      const span = Math.max(Math.abs(b.x - a.x), 30);
      const extL = (o.extend === 'left' || o.extend === 'both');
      const extR = (o.extend === 'right' || o.extend === 'both');
      const left = extL ? chartArea.left : c.x;
      const right = extR ? chartArea.right : c.x + span;
      const rows = this.activeLevels(drawing)
        .map(l => {
          const price = c.price + l.value * (b.price - a.price);
          return { l, price, y: this.yOfPrice(price, chart) };
        })
        .sort((p, q) => p.l.value - q.l.value);
      if (o.fill) {
        for (let i = 1; i < rows.length; i++) {
          ctx.fillStyle = withAlpha(rows[i].l.color, 0.08);
          ctx.fillRect(left, rows[i - 1].y, right - left, rows[i].y - rows[i - 1].y);
          this.hitArea(left, rows[i - 1].y, right, rows[i].y);
        }
      }
      const lw = drawing.lineWidth || 1.5;
      rows.forEach(r => {
        ctx.save();
        ctx.strokeStyle = r.l.color;
        ctx.lineWidth = (r.l.value === 1 || r.l.value === 1.618) ? lw : Math.max(1, lw * 0.75);
        this.strokeSeg(ctx, left, r.y, right, r.y);
        ctx.restore();
        this.levelText(ctx, this.levelLabel(r.l.value, r.price, o.prices), Math.max(left, chartArea.left) + 4, r.y - 2, r.l.color);
      });
    }

    // -------------------------------------------------------------
    // 3. Fib Channel: A-B is the base line, C sets the channel width; parallels at the Fibonacci fractions of it.
    // -------------------------------------------------------------
    drawFibChannel(ctx, pts, drawing, chartArea) {
      const chart = this.getChart();
      const A = this.anchors(drawing, chart);
      if (A.length < 2) return;
      const o = this.toolOpts(drawing);
      const [a, b] = A;
      const c = A[2];
      const slope = (b.idx !== a.idx) ? (b.price - a.price) / (b.idx - a.idx) : 0;
      const width = c ? (c.price - (a.price + slope * (c.idx - a.idx))) : 0;
      const rows = (c ? this.activeLevels(drawing) : [{ value: 0, color: drawing.color || '#38BDF8' }])
        .map(l => {
          const p1 = { x: a.x, y: this.yOfPrice(a.price + l.value * width, chart) };
          const p2 = { x: b.x, y: this.yOfPrice(b.price + l.value * width, chart) };
          const [e1, e2] = this.extendSeg(p1, p2, o.extend, chartArea);
          return { l, p1, e1, e2 };
        })
        .sort((p, q) => p.l.value - q.l.value);
      if (o.fill && c) {
        for (let i = 1; i < rows.length; i++) {
          ctx.fillStyle = withAlpha(rows[i].l.color, 0.08);
          ctx.beginPath();
          ctx.moveTo(rows[i - 1].e1.x, rows[i - 1].e1.y);
          ctx.lineTo(rows[i - 1].e2.x, rows[i - 1].e2.y);
          ctx.lineTo(rows[i].e2.x, rows[i].e2.y);
          ctx.lineTo(rows[i].e1.x, rows[i].e1.y);
          ctx.closePath();
          ctx.fill();
        }
      }
      const lw = drawing.lineWidth || 1.5;
      rows.forEach(r => {
        ctx.save();
        ctx.strokeStyle = r.l.color;
        ctx.lineWidth = (r.l.value === 0 || r.l.value === 1) ? lw : Math.max(1, lw * 0.75);
        this.strokeSeg(ctx, r.e1.x, r.e1.y, r.e2.x, r.e2.y);
        ctx.restore();
        if (c) this.levelText(ctx, this.fmtRatio(r.l.value), Math.max(r.e1.x, chartArea.left) + 4, (r.e1.x < chartArea.left ? r.p1.y : r.e1.y) - 3, r.l.color);
      });
    }

    // -------------------------------------------------------------
    // 4. Fib Time Zone: the A-B distance in bars is the unit; vertical lines at A + n units, n = 0, 1, 2, 3, 5, 8, 13...
    // -------------------------------------------------------------
    drawFibTimeZone(ctx, pts, drawing, chartArea) {
      const chart = this.getChart();
      const A = this.anchors(drawing, chart);
      if (A.length < 2) return;
      const [a, b] = A;
      const unit = (b.idx - a.idx) || 1;
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1;
      ctx.strokeStyle = withAlpha(drawing.color || '#38BDF8', 0.5);
      this.strokeSeg(ctx, a.x, a.y, b.x, b.y);
      ctx.restore();
      this.activeLevels(drawing).forEach(l => {
        const idx = a.idx + l.value * unit;
        const x = this.xOfIdx(idx, chart);
        if (x < chartArea.left - 2 || x > chartArea.right + 2) return;
        ctx.save();
        ctx.strokeStyle = l.color;
        ctx.lineWidth = drawing.lineWidth || 1.25;
        this.strokeSeg(ctx, x, chartArea.top, x, chartArea.bottom);
        ctx.restore();
        this.levelText(ctx, this.fmtRatio(l.value), x + 3, chartArea.top + 12, l.color);
        this.levelText(ctx, this.dateLabel(idx, chart), x + 3, chartArea.bottom - 4, withAlpha(l.color, 0.85));
      });
    }

    // -------------------------------------------------------------
    // 5. Fib Speed Resistance Fan: price rays from A through the levels of the A-B price range on B's bar, time rays
    //    through the levels of the bar range on B's price, and the level grid inside the A-B box.
    // -------------------------------------------------------------
    drawFibSpeedFan(ctx, pts, drawing, chartArea) {
      const chart = this.getChart();
      const A = this.anchors(drawing, chart);
      if (A.length < 2) return;
      const o = this.toolOpts(drawing);
      const [a, b] = A;
      const levels = this.activeLevels(drawing).sort((p, q) => p.value - q.value);
      const lw = drawing.lineWidth || 1.25;

      const priceRays = levels.map(l => {
        const t = { x: b.x, y: this.yOfPrice(b.price + l.value * (a.price - b.price), chart) };
        return { l, t, e: this.rayEnd(a.x, a.y, t.x, t.y, chartArea) };
      });
      const timeRays = levels.map(l => {
        const t = { x: this.xOfIdx(b.idx + l.value * (a.idx - b.idx), chart), y: b.y };
        return { l, t, e: this.rayEnd(a.x, a.y, t.x, t.y, chartArea) };
      });

      if (o.fill) {
        for (let i = 1; i < priceRays.length; i++) {
          ctx.fillStyle = withAlpha(priceRays[i].l.color, 0.07);
          ctx.beginPath();
          ctx.moveTo(a.x, a.y);
          ctx.lineTo(priceRays[i - 1].e.x, priceRays[i - 1].e.y);
          ctx.lineTo(priceRays[i].e.x, priceRays[i].e.y);
          ctx.closePath();
          ctx.fill();
        }
      }
      if (o.grid) {
        ctx.save();
        ctx.lineWidth = 1;
        levels.forEach(l => {
          ctx.strokeStyle = withAlpha(l.color, 0.35);
          const py = this.yOfPrice(b.price + l.value * (a.price - b.price), chart);
          const px = this.xOfIdx(b.idx + l.value * (a.idx - b.idx), chart);
          this.strokeSeg(ctx, a.x, py, b.x, py);
          this.strokeSeg(ctx, px, a.y, px, b.y);
        });
        ctx.restore();
      }
      [...priceRays, ...timeRays].forEach(r => {
        ctx.save();
        ctx.strokeStyle = r.l.color;
        ctx.lineWidth = lw;
        this.strokeSeg(ctx, a.x, a.y, r.e.x, r.e.y);
        ctx.restore();
      });
      const dirX = b.x >= a.x ? 1 : -1;
      const dirY = b.y >= a.y ? 1 : -1;
      priceRays.forEach(r => this.levelText(ctx, this.fmtRatio(r.l.value), b.x + 4 * dirX, r.t.y - 2, r.l.color, dirX > 0 ? 'left' : 'right'));
      timeRays.forEach(r => this.levelText(ctx, this.fmtRatio(r.l.value), r.t.x, b.y + 12 * dirY, r.l.color, 'center', dirY > 0 ? 'top' : 'bottom'));
    }

    // -------------------------------------------------------------
    // 6. Trend-based Fib Time: the A-B bar distance is the cycle; vertical lines at C + v * cycle.
    // -------------------------------------------------------------
    drawFibTrendTime(ctx, pts, drawing, chartArea) {
      const chart = this.getChart();
      const A = this.anchors(drawing, chart);
      if (A.length < 2) return;
      const [a, b] = A;
      const c = A[2];
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1;
      ctx.strokeStyle = withAlpha(drawing.color || '#38BDF8', 0.75);
      this.strokeSeg(ctx, a.x, a.y, b.x, b.y);
      if (c) this.strokeSeg(ctx, b.x, b.y, c.x, c.y);
      ctx.restore();
      if (!c) return;
      const cycle = (b.idx - a.idx) || 1;
      this.activeLevels(drawing).forEach(l => {
        const idx = c.idx + l.value * cycle;
        const x = this.xOfIdx(idx, chart);
        if (x < chartArea.left - 2 || x > chartArea.right + 2) return;
        ctx.save();
        ctx.strokeStyle = l.color;
        ctx.lineWidth = drawing.lineWidth || 1.25;
        this.strokeSeg(ctx, x, chartArea.top, x, chartArea.bottom);
        ctx.restore();
        this.levelText(ctx, this.fmtRatio(l.value), x + 3, chartArea.top + 12, l.color);
        this.levelText(ctx, this.dateLabel(idx, chart), x + 3, chartArea.bottom - 4, withAlpha(l.color, 0.85));
      });
    }

    // -------------------------------------------------------------
    // 7. Fib Circles: both anchors lie on the 1.0 circle (centre = their midpoint); circles at the Fibonacci multiples.
    // -------------------------------------------------------------
    drawFibCircles(ctx, pts, drawing, chartArea) {
      const chart = this.getChart();
      const A = this.anchors(drawing, chart);
      if (A.length < 2) return;
      const o = this.toolOpts(drawing);
      const [a, b] = A;
      const cx = (a.x + b.x) / 2;
      const cy = (a.y + b.y) / 2;
      const r1 = Math.hypot(b.x - a.x, b.y - a.y) / 2;
      this.trendGuide(ctx, a, b, drawing);
      if (r1 < 1) return;
      const levels = this.activeLevels(drawing).sort((p, q) => p.value - q.value);
      if (o.fill) {
        let prev = 0;
        levels.forEach(l => {
          const r = l.value * r1;
          if (r <= prev) return;
          ctx.fillStyle = withAlpha(l.color, 0.07);
          ctx.beginPath();
          ctx.arc(cx, cy, r, 0, Math.PI * 2);
          if (prev > 0) ctx.arc(cx, cy, prev, 0, Math.PI * 2, true);
          ctx.fill('evenodd');
          prev = r;
        });
      }
      levels.forEach(l => {
        const r = l.value * r1;
        ctx.save();
        ctx.strokeStyle = l.color;
        ctx.lineWidth = (l.value === 1) ? (drawing.lineWidth || 1.5) : 1;
        this.strokeArc(ctx, cx, cy, r, r, 0, Math.PI * 2);
        ctx.restore();
        this.levelText(ctx, this.fmtRatio(l.value), cx + r + 3, cy - 2, l.color);
      });
    }

    // -------------------------------------------------------------
    // 8. Fib Spiral: a golden spiral (radius x phi every quarter turn) centred on A and passing through B.
    // -------------------------------------------------------------
    drawFibSpiral(ctx, pts, drawing, chartArea) {
      const chart = this.getChart();
      const A = this.anchors(drawing, chart);
      if (A.length < 2) return;
      const o = this.toolOpts(drawing);
      const [a, b] = A;
      const R = Math.hypot(b.x - a.x, b.y - a.y);
      if (R < 1) return;
      const a0 = Math.atan2(b.y - a.y, b.x - a.x);
      const k = Math.log(1.61803398875) / (Math.PI / 2);
      const dir = o.reverse ? -1 : 1;
      const poly = [];
      for (let th = -Math.PI * 8; th <= Math.PI * 2.5; th += 0.04) {
        const r = R * Math.exp(k * th);
        if (r > 6000) break;
        poly.push({ x: a.x + r * Math.cos(a0 + dir * th), y: a.y + r * Math.sin(a0 + dir * th) });
      }
      ctx.save();
      ctx.strokeStyle = drawing.color || '#E040FB';
      ctx.lineWidth = drawing.lineWidth || 1.5;
      ctx.beginPath();
      poly.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
      ctx.stroke();
      ctx.restore();
      this.hitPoly(poly);
      this.trendGuide(ctx, a, b, drawing);
    }

    // -------------------------------------------------------------
    // 9. Fib Speed Resistance Arcs: arcs centred on A that cut the A-B trend line at the Fibonacci fractions of its
    //    length (half circles on B's side; "Full" draws whole circles).
    // -------------------------------------------------------------
    drawFibSpeedArcs(ctx, pts, drawing, chartArea) {
      const chart = this.getChart();
      const A = this.anchors(drawing, chart);
      if (A.length < 2) return;
      const o = this.toolOpts(drawing);
      const [a, b] = A;
      const L = Math.hypot(b.x - a.x, b.y - a.y);
      this.trendGuide(ctx, a, b, drawing);
      if (L < 1) return;
      const rightSide = b.x >= a.x;
      const a0 = o.full ? 0 : (rightSide ? -Math.PI / 2 : Math.PI / 2);
      const a1 = o.full ? Math.PI * 2 : (rightSide ? Math.PI / 2 : Math.PI * 1.5);
      this.activeLevels(drawing).forEach(l => {
        const r = l.value * L;
        ctx.save();
        ctx.strokeStyle = l.color;
        ctx.lineWidth = (l.value === 0.618 || l.value === 1) ? (drawing.lineWidth || 1.5) : 1;
        this.strokeArc(ctx, a.x, a.y, r, r, a0, a1);
        ctx.restore();
        const lx = a.x + (b.x - a.x) * l.value;
        const ly = a.y + (b.y - a.y) * l.value;
        this.levelText(ctx, this.fmtRatio(l.value), lx + 4, ly - 3, l.color);
      });
    }

    // -------------------------------------------------------------
    // 10. Fib Wedge: apex A; the A-B ray is the first border and sets the radius, the A-C ray the second border;
    //     arcs between the borders at the Fibonacci fractions of A-B.
    // -------------------------------------------------------------
    drawFibWedge(ctx, pts, drawing, chartArea) {
      const chart = this.getChart();
      const A = this.anchors(drawing, chart);
      if (A.length < 2) return;
      const o = this.toolOpts(drawing);
      const [a, b] = A;
      const L = Math.hypot(b.x - a.x, b.y - a.y);
      if (L < 1) return;
      const t1 = Math.atan2(b.y - a.y, b.x - a.x);
      // Old two-point wedges (and the preview before the third click) get a 25-degree opening
      const t2 = A[2] ? Math.atan2(A[2].y - a.y, A[2].x - a.x) : t1 - 0.436;
      let delta = t2 - t1;
      while (delta > Math.PI) delta -= Math.PI * 2;
      while (delta <= -Math.PI) delta += Math.PI * 2;
      const ccw = delta < 0;
      const levels = this.activeLevels(drawing).sort((p, q) => p.value - q.value);
      const maxR = L * Math.max(1, ...levels.map(l => l.value));
      if (o.fill) {
        let prev = 0;
        levels.forEach(l => {
          const r = l.value * L;
          if (r <= prev) return;
          ctx.fillStyle = withAlpha(l.color, 0.08);
          ctx.beginPath();
          ctx.arc(a.x, a.y, r, t1, t1 + delta, ccw);
          ctx.arc(a.x, a.y, prev, t1 + delta, t1, !ccw);
          ctx.closePath();
          ctx.fill();
          prev = r;
        });
      }
      ctx.save();
      ctx.strokeStyle = drawing.color || '#38BDF8';
      ctx.lineWidth = drawing.lineWidth || 1.5;
      this.strokeSeg(ctx, a.x, a.y, a.x + maxR * Math.cos(t1), a.y + maxR * Math.sin(t1));
      this.strokeSeg(ctx, a.x, a.y, a.x + maxR * Math.cos(t1 + delta), a.y + maxR * Math.sin(t1 + delta));
      ctx.restore();
      levels.forEach(l => {
        const r = l.value * L;
        ctx.save();
        ctx.strokeStyle = l.color;
        ctx.lineWidth = (l.value === 1) ? (drawing.lineWidth || 1.5) : 1;
        this.strokeArc(ctx, a.x, a.y, r, r, t1, t1 + delta, ccw);
        ctx.restore();
        this.levelText(ctx, this.fmtRatio(l.value), a.x + r * Math.cos(t1) + 4, a.y + r * Math.sin(t1) - 3, l.color);
      });
    }

    // -------------------------------------------------------------
    // 11. Pitchfan: rays from A through the median of B-C and through the levels on either side of it.
    // -------------------------------------------------------------
    drawPitchfan(ctx, pts, drawing, chartArea) {
      const chart = this.getChart();
      const A = this.anchors(drawing, chart);
      if (A.length < 2) return;
      const o = this.toolOpts(drawing);
      const [a, b] = A;
      const c = A[2];
      if (!c) {
        this.trendGuide(ctx, a, b, drawing);
        return;
      }
      const m = { x: (b.x + c.x) / 2, y: (b.y + c.y) / 2 };
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1;
      ctx.strokeStyle = withAlpha(drawing.color || '#38BDF8', 0.75);
      this.strokeSeg(ctx, b.x, b.y, c.x, c.y);
      ctx.restore();
      const rays = [{ l: { value: 0, color: drawing.color || '#F23645' }, t: m }];
      this.activeLevels(drawing).filter(l => l.value > 0).sort((p, q) => p.value - q.value).forEach(l => {
        rays.push({ l, t: { x: m.x + l.value * (b.x - m.x), y: m.y + l.value * (b.y - m.y) }, side: 1 });
        rays.push({ l, t: { x: m.x + l.value * (c.x - m.x), y: m.y + l.value * (c.y - m.y) }, side: -1 });
      });
      rays.forEach(r => { r.e = this.rayEnd(a.x, a.y, r.t.x, r.t.y, chartArea); });
      if (o.fill) {
        [1, -1].forEach(side => {
          const seq = [rays[0], ...rays.filter(r => r.side === side)];
          for (let i = 1; i < seq.length; i++) {
            ctx.fillStyle = withAlpha(seq[i].l.color, 0.07);
            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(seq[i - 1].e.x, seq[i - 1].e.y);
            ctx.lineTo(seq[i].e.x, seq[i].e.y);
            ctx.closePath();
            ctx.fill();
          }
        });
      }
      rays.forEach(r => {
        ctx.save();
        ctx.strokeStyle = r.l.color;
        ctx.lineWidth = r.l.value === 0 ? (drawing.lineWidth || 1.75) : 1;
        this.strokeSeg(ctx, a.x, a.y, r.e.x, r.e.y);
        ctx.restore();
        if (r.l.value > 0) this.levelText(ctx, this.fmtRatio(r.l.value), r.t.x + 4, r.t.y - 3, r.l.color);
      });
    }

    // -------------------------------------------------------------
    // 12. Gann Box: price levels and time levels across the A-B box (labelled with their prices and dates), shaded
    //     price bands, optional corner-to-corner angles. "Reverse" measures the levels from B instead of A.
    // -------------------------------------------------------------
    drawGannBox(ctx, pts, drawing, chartArea) {
      const chart = this.getChart();
      const A = this.anchors(drawing, chart);
      if (A.length < 2) return;
      const o = this.toolOpts(drawing);
      const [p, q] = A;
      const a = o.reverse ? q : p;
      const b = o.reverse ? p : q;
      const x0 = Math.min(a.x, b.x);
      const x1 = Math.max(a.x, b.x);
      const levels = this.activeLevels(drawing).sort((u, v) => u.value - v.value);
      const prices = levels.map(l => {
        const price = a.price + l.value * (b.price - a.price);
        return { l, price, y: this.yOfPrice(price, chart) };
      });
      const times = levels.map(l => {
        const idx = a.idx + l.value * (b.idx - a.idx);
        return { l, idx, x: this.xOfIdx(idx, chart) };
      });
      const y0 = Math.min(a.y, b.y);
      const y1 = Math.max(a.y, b.y);
      if (o.fill) {
        for (let i = 1; i < prices.length; i++) {
          ctx.fillStyle = withAlpha(prices[i].l.color, 0.08);
          ctx.fillRect(x0, prices[i - 1].y, x1 - x0, prices[i].y - prices[i - 1].y);
        }
        for (let i = 1; i < times.length; i++) {
          ctx.fillStyle = withAlpha(times[i].l.color, 0.04);
          ctx.fillRect(times[i - 1].x, y0, times[i].x - times[i - 1].x, y1 - y0);
        }
        this.hitArea(x0, y0, x1, y1);
      }
      const lw = drawing.lineWidth || 1.25;
      prices.forEach(r => {
        ctx.save();
        ctx.strokeStyle = r.l.color;
        ctx.lineWidth = (r.l.value === 0 || r.l.value === 1) ? lw : 1;
        this.strokeSeg(ctx, x0, r.y, x1, r.y);
        ctx.restore();
        this.levelText(ctx, this.levelLabel(r.l.value, r.price, o.prices), x1 + 4, r.y, r.l.color, 'left', 'middle');
      });
      times.forEach(r => {
        ctx.save();
        ctx.strokeStyle = r.l.color;
        ctx.lineWidth = (r.l.value === 0 || r.l.value === 1) ? lw : 1;
        this.strokeSeg(ctx, r.x, y0, r.x, y1);
        ctx.restore();
        this.levelText(ctx, this.fmtRatio(r.l.value), r.x, y0 - 3, r.l.color, 'center', 'bottom');
        if (r.l.value === 0 || r.l.value === 1 || r.l.value === 0.5) {
          this.levelText(ctx, this.dateLabel(r.idx, chart), r.x, y1 + 3, withAlpha(r.l.color, 0.85), 'center', 'top');
        }
      });
      if (o.angles) {
        ctx.save();
        ctx.strokeStyle = withAlpha(drawing.color || '#FFB300', 0.55);
        ctx.lineWidth = 1;
        this.strokeSeg(ctx, a.x, a.y, b.x, b.y);
        this.strokeSeg(ctx, a.x, b.y, b.x, a.y);
        ctx.restore();
      }
    }

    // -------------------------------------------------------------
    // 13 / 14. Gann Square (free) and Gann Square Fixed (its height is locked to bars x price-per-bar, so it stays a
    //     square in Gann units when resized). Both draw the level grid, the Gann angles from the origin corner
    //     (1x8 ... 8x1, 1x1 = the diagonal) and the arcs. "Reverse" puts the origin on the other diagonal.
    // -------------------------------------------------------------
    drawGannSquareCore(ctx, drawing, chartArea, fixed) {
      const chart = this.getChart();
      const A = this.anchors(drawing, chart);
      if (A.length < 2) return;
      const o = this.toolOpts(drawing);
      const [p, q] = A;
      const ox = p.x;
      const oy = o.reverse ? q.y : p.y;
      const fx = q.x;
      const fy = o.reverse ? p.y : q.y;
      const w = fx - ox;
      const h = fy - oy;
      const x0 = Math.min(ox, fx);
      const x1 = Math.max(ox, fx);
      const y0 = Math.min(oy, fy);
      const y1 = Math.max(oy, fy);
      const color = drawing.color || (fixed ? '#FB923C' : '#38BDF8');
      const levels = this.activeLevels(drawing).sort((u, v) => u.value - v.value);

      if (o.fill) {
        ctx.fillStyle = withAlpha(color, 0.06);
        ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
        this.hitArea(x0, y0, x1, y1);
      }
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = drawing.lineWidth || 1.5;
      this.strokeSeg(ctx, x0, y0, x1, y0);
      this.strokeSeg(ctx, x1, y0, x1, y1);
      this.strokeSeg(ctx, x1, y1, x0, y1);
      this.strokeSeg(ctx, x0, y1, x0, y0);
      ctx.restore();

      // Level grid
      levels.filter(l => l.value > 0 && l.value < 1).forEach(l => {
        ctx.save();
        ctx.strokeStyle = withAlpha(l.color, 0.5);
        ctx.lineWidth = 1;
        this.strokeSeg(ctx, ox + w * l.value, y0, ox + w * l.value, y1);
        this.strokeSeg(ctx, x0, oy + h * l.value, x1, oy + h * l.value);
        ctx.restore();
        this.levelText(ctx, this.fmtRatio(l.value), ox + w * l.value, y0 - 3, l.color, 'center', 'bottom');
      });

      // Gann angles from the origin corner
      if (o.fans) {
        GANN_FAN_ANGLES.forEach(g => {
          const k = g.angleRatio;
          const tx = k >= 1 ? ox + w / k : fx;
          const ty = k >= 1 ? fy : oy + h * k;
          ctx.save();
          ctx.strokeStyle = g.color;
          ctx.lineWidth = g.name === '1x1' ? 1.75 : 1;
          this.strokeSeg(ctx, ox, oy, tx, ty);
          ctx.restore();
          this.levelText(ctx, g.name, tx + (w >= 0 ? 3 : -3), ty, g.color, w >= 0 ? 'left' : 'right', 'middle');
        });
      }

      // Arcs (quarter ellipses inside the square, centred on the origin corner)
      if (o.arcs) {
        const sx = w >= 0 ? 1 : -1;
        const sy = h >= 0 ? 1 : -1;
        const aStart = Math.atan2(0, sx);
        const aEnd = Math.atan2(sy, 0);
        let d = aEnd - aStart;
        while (d > Math.PI) d -= Math.PI * 2;
        while (d <= -Math.PI) d += Math.PI * 2;
        levels.filter(l => l.value > 0).forEach(l => {
          ctx.save();
          ctx.strokeStyle = withAlpha(l.color, 0.85);
          ctx.lineWidth = 1;
          this.strokeArc(ctx, ox, oy, Math.abs(w) * l.value, Math.abs(h) * l.value, aStart, aStart + d, d < 0);
          ctx.restore();
        });
      }
    }

    drawGannSquareFixed(ctx, pts, drawing, chartArea) {
      this.drawGannSquareCore(ctx, drawing, chartArea, true);
    }

    drawGannSquare(ctx, pts, drawing, chartArea) {
      this.drawGannSquareCore(ctx, drawing, chartArea, false);
    }

    // -------------------------------------------------------------
    // 15. Gann Fan: A-B defines the 1x1 angle (price per bar); rays 1x8 ... 8x1 from A in B's direction, to the edge.
    // -------------------------------------------------------------
    drawGannFan(ctx, pts, drawing, chartArea) {
      const chart = this.getChart();
      const A = this.anchors(drawing, chart);
      if (A.length < 2) return;
      const o = this.toolOpts(drawing);
      const [a, b] = A;
      const dIdx = (b.idx - a.idx) || 1;
      const dP = (b.price - a.price) || (Math.abs(a.price) * 0.01 || 1);
      const rays = this.activeLevels(drawing)
        .filter(l => l.value > 0)
        .sort((u, v) => v.value - u.value)
        .map(l => {
          const k = l.value;
          const tIdx = k >= 1 ? a.idx + dIdx / k : a.idx + dIdx;
          const tP = k >= 1 ? a.price + dP : a.price + dP * k;
          const t = { x: this.xOfIdx(tIdx, chart), y: this.yOfPrice(tP, chart) };
          return { l, t, e: this.rayEnd(a.x, a.y, t.x, t.y, chartArea) };
        });
      if (o.fill) {
        for (let i = 1; i < rays.length; i++) {
          ctx.fillStyle = withAlpha(rays[i].l.color, 0.07);
          ctx.beginPath();
          ctx.moveTo(a.x, a.y);
          ctx.lineTo(rays[i - 1].e.x, rays[i - 1].e.y);
          ctx.lineTo(rays[i].e.x, rays[i].e.y);
          ctx.closePath();
          ctx.fill();
        }
      }
      rays.forEach(r => {
        ctx.save();
        ctx.strokeStyle = r.l.color;
        ctx.lineWidth = r.l.value === 1 ? (drawing.lineWidth || 2) : 1.25;
        this.strokeSeg(ctx, a.x, a.y, r.e.x, r.e.y);
        ctx.restore();
        // label just inside where the ray leaves the chart
        const len = Math.hypot(r.e.x - a.x, r.e.y - a.y) || 1;
        const back = Math.min(24, len / 2);
        const lx = r.e.x - (r.e.x - a.x) / len * back;
        const ly = r.e.y - (r.e.y - a.y) / len * back;
        this.levelText(ctx, r.l.name || this.fmtRatio(r.l.value), lx, ly, r.l.color, 'center', 'middle');
      });
    }

    // -------------------------------------------------------------
    // Standard Trendline & Measure
    // -------------------------------------------------------------
    drawHorizontalLine(ctx, pts, drawing, chartArea) {
      if (pts.length < 1) return;
      const y = pts[0].y;
      ctx.save();
      ctx.beginPath();
      ctx.strokeStyle = drawing.color || '#38BDF8';
      ctx.lineWidth = drawing.lineWidth || 1.5;
      ctx.moveTo(chartArea.left, y);
      ctx.lineTo(chartArea.right, y);
      ctx.stroke();
      ctx.restore();
    }

    // Price text for the axis: the real price in Price ($) view, P / max(P) in the Normalized view.
    axisPriceText(price) {
      if (window.StudioState?.scaleMode === 'norm') return this.toDisplayPrice(price).toFixed(3);
      return window.studioFmtPrice ? window.studioFmtPrice(price) : Number(price).toFixed(2);
    }

    // A filled price tag on the right price axis at pixel row y.
    drawAxisTag(y, price, fill, textColor, chartArea) {
      const ctx = this.ctx;
      const text = this.axisPriceText(price);
      ctx.save();
      ctx.font = '600 10px "JetBrains Mono", monospace';
      const badgeW = ctx.measureText(text).width + 12;
      const badgeH = 18;
      const canvasW = this.canvas.width / (window.devicePixelRatio || 1);
      const badgeX = Math.min(chartArea.right + 2, canvasW - badgeW - 1);
      ctx.fillStyle = fill;
      ctx.fillRect(badgeX, y - badgeH / 2, badgeW, badgeH);
      ctx.fillStyle = textColor;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillText(text, badgeX + 6, y);
      ctx.restore();
    }

    // TradingView's current-price line: dotted across the chart, tag on the axis, coloured by the last candle.
    drawLastPriceTag(chart, chartArea) {
      const ohlcv = window.StudioState?.data?.ohlcv;
      const close = ohlcv?.close;
      if (!close || !close.length || !chart.scales?.y) return;
      const n = close.length;
      const last = close[n - 1];
      if (typeof last !== 'number' || !Number.isFinite(last)) return;
      const open = ohlcv.open?.[n - 1];
      const up = (typeof open === 'number') ? last >= open : true;
      const y = chart.scales.y.getPixelForValue(this.toDisplayPrice(last));
      if (!Number.isFinite(y) || y < chartArea.top || y > chartArea.bottom) return;
      const color = up ? '#00E676' : '#FF1744';
      const ctx = this.ctx;
      ctx.save();
      ctx.setLineDash([2, 3]);
      ctx.lineWidth = 1;
      ctx.strokeStyle = up ? 'rgba(0, 230, 118, 0.55)' : 'rgba(255, 23, 68, 0.55)';
      ctx.beginPath();
      ctx.moveTo(chartArea.left, y);
      ctx.lineTo(chartArea.right, y);
      ctx.stroke();
      ctx.restore();
      this.drawAxisTag(y, last, color, '#0E131F', chartArea);
    }

    drawTrendline(ctx, pts, drawing) {
      if (pts.length < 2) return;
      const chart = this.getChart();
      const o = this.toolOpts(drawing);
      const [e1, e2] = (o.extend && o.extend !== 'none' && chart?.chartArea)
        ? this.extendSeg(pts[0], pts[1], o.extend, chart.chartArea)
        : [pts[0], pts[1]];

      ctx.save();
      ctx.strokeStyle = drawing.color || '#38BDF8';
      ctx.lineWidth = drawing.lineWidth || 1.75;
      this.strokeSeg(ctx, e1.x, e1.y, e2.x, e2.y);
      ctx.restore();
    }

    drawMeasure(ctx, pts, drawing, chart) {
      if (pts.length < 2) return;
      const p1 = pts[0];
      const p2 = pts[1];

      const x0 = Math.min(p1.x, p2.x);
      const x1 = Math.max(p1.x, p2.x);
      const y0 = Math.min(p1.y, p2.y);
      const y1 = Math.max(p1.y, p2.y);

      // Shaded measurement box
      ctx.save();
      ctx.fillStyle = 'rgba(56, 189, 248, 0.12)';
      ctx.strokeStyle = '#38BDF8';
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      this.hitArea(x0, y0, x1, y1);

      // Calculate bars and price difference (bars from the anchors' dates, which survive a horizon change)
      const d1 = drawing.points[0];
      const d2 = drawing.points[1];
      const barDiff = Math.abs(this.pointIdx(d2, chart) - this.pointIdx(d1, chart));
      const priceDiff = (d2.price || 0) - (d1.price || 0);
      const pctDiff = d1.price ? (priceDiff / d1.price) * 100 : 0;
      const sign = priceDiff >= 0 ? '+' : '';

      // Info badge in center of box (sized to its text; the price change keeps FX decimals)
      const diffText = window.studioFmtPrice ? window.studioFmtPrice(priceDiff) : `$${priceDiff.toFixed(2)}`;
      const badgeText = `${barDiff} bars | ${priceDiff >= 0 ? '+' : ''}${diffText} (${sign}${pctDiff.toFixed(2)}%)`;
      ctx.setLineDash([]);
      ctx.font = '11px JetBrains Mono, monospace';
      const badgeW = ctx.measureText(badgeText).width + 16;
      ctx.fillStyle = 'rgba(14, 19, 31, 0.85)';
      ctx.fillRect((x0 + x1) / 2 - badgeW / 2, (y0 + y1) / 2 - 12, badgeW, 24);
      ctx.strokeStyle = '#38BDF8';
      ctx.strokeRect((x0 + x1) / 2 - badgeW / 2, (y0 + y1) / 2 - 12, badgeW, 24);

      ctx.fillStyle = priceDiff >= 0 ? '#00E676' : '#FF1744';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(badgeText, (x0 + x1) / 2, (y0 + y1) / 2);
      ctx.restore();
    }
  }

  // Export Singleton to window
  window.DrawingEngine = new DrawingEngineClass();

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', () => {
      window.DrawingEngine.init();
    });
  } else {
    setTimeout(() => {
      window.DrawingEngine.init();
    }, 50);
  }

})(window);
