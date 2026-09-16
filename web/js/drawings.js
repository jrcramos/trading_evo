/**
 * OmniKNN Studio - TradingView-Style Fibonacci & Gann Drawing Engine
 * Full suite of Fibonacci & Gann technical analysis tools with interactive canvas rendering,
 * anchor handle manipulation, and per-asset local persistence.
 */

(function(window) {
  'use strict';

  // Standard Fibonacci Ratios
  const FIB_RETRACEMENT_LEVELS = [
    { ratio: 0.0,   color: '#787B86', fill: null, name: '0.0' },
    { ratio: 0.236, color: '#F23645', fill: 'rgba(242, 54, 69, 0.08)', name: '0.236' },
    { ratio: 0.382, color: '#FF9800', fill: 'rgba(255, 152, 0, 0.08)', name: '0.382' },
    { ratio: 0.5,   color: '#4CAF50', fill: 'rgba(76, 175, 80, 0.08)', name: '0.5' },
    { ratio: 0.618, color: '#089981', fill: 'rgba(8, 153, 129, 0.12)', name: '0.618' },
    { ratio: 0.786, color: '#00BCD4', fill: 'rgba(0, 188, 212, 0.08)', name: '0.786' },
    { ratio: 1.0,   color: '#2962FF', fill: 'rgba(41, 98, 255, 0.08)', name: '1.0' },
    { ratio: 1.618, color: '#E040FB', fill: 'rgba(224, 64, 251, 0.08)', name: '1.618' },
    { ratio: 2.618, color: '#FF5252', fill: null, name: '2.618' },
  ];

  const FIB_EXTENSION_LEVELS = [
    { ratio: 0.0,   color: '#787B86', name: '0.0' },
    { ratio: 0.236, color: '#F23645', name: '0.236' },
    { ratio: 0.382, color: '#FF9800', name: '0.382' },
    { ratio: 0.5,   color: '#4CAF50', name: '0.5' },
    { ratio: 0.618, color: '#089981', name: '0.618' },
    { ratio: 0.786, color: '#00BCD4', name: '0.786' },
    { ratio: 1.0,   color: '#2962FF', name: '1.0' },
    { ratio: 1.272, color: '#AB47BC', name: '1.272' },
    { ratio: 1.618, color: '#E040FB', name: '1.618' },
    { ratio: 2.0,   color: '#00E676', name: '2.0' },
    { ratio: 2.618, color: '#FF5252', name: '2.618' },
  ];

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

  const FIB_TIME_SEQUENCE = [0, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89];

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
    'fib_wedge':               { name: 'Fib wedge', category: 'Fibonacci', points: 2 },
    'pitchfan':                { name: 'Pitchfan', category: 'Fibonacci', points: 3 },

    // Gann
    'gann_box':                { name: 'Gann box', category: 'Gann', points: 2 },
    'gann_square_fixed':       { name: 'Gann square fixed', category: 'Gann', points: 2 },
    'gann_square':             { name: 'Gann square', category: 'Gann', points: 2 },
    'gann_fan':                { name: 'Gann fan', category: 'Gann', points: 2 },

    // Extras
    'trendline':               { name: 'Trend Line', category: 'Lines', points: 2 },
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
        if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;

        // Alt + F -> Fib Retracement
        if (e.altKey && (e.key === 'f' || e.key === 'F')) {
          e.preventDefault();
          this.setTool('fib_retracement');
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

        // Favorite star click
        const star = item.querySelector('.flyout-star');
        if (star) {
          star.addEventListener('click', (e) => {
            e.stopPropagation();
            star.classList.toggle('active');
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
      const py = yScale.getPixelForValue(point.price);
      return { x: px, y: py, valid: !isNaN(px) && !isNaN(py) };
    }

    // Convert pixel { x, y } to data coordinate { date, timeIndex, price }
    pixelToData(px, py, chart = null) {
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

      let price = yVal;

      // Magnet Mode snap to OHLC
      if (this.magnetMode && window.StudioState?.data?.ohlcv) {
        const ohlcv = window.StudioState.data.ohlcv;
        const o = ohlcv.open?.[idx];
        const h = ohlcv.high?.[idx];
        const l = ohlcv.low?.[idx];
        const c = ohlcv.close?.[idx];
        const candidates = [o, h, l, c].filter(v => typeof v === 'number');
        if (candidates.length > 0) {
          let bestCand = candidates[0];
          let bestDist = Math.abs(yScale.getPixelForValue(bestCand) - py);
          for (let i = 1; i < candidates.length; i++) {
            const dist = Math.abs(yScale.getPixelForValue(candidates[i]) - py);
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
          window.showToast(`Selected: ${spec.name}. Click point 1 of ${spec.points}`, 'info');
        }
      }
    }

    updateActiveToolbarIcon(toolKey) {
      const btn = document.getElementById('btn-tool-fib-menu');
      if (btn) {
        const iconSpan = btn.querySelector('.tool-icon');
        const spec = TOOL_SPECS[toolKey];
        if (iconSpan && spec) {
          btn.title = `${spec.name} (${spec.category})`;
        }
      }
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
      this.currentAsset = newAssetId;
      this.creationPoints = [];
      this.selectedDrawingId = null;
      this.hideContextBar();
      this.loadDrawings(newAssetId);
      this.redraw();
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
      this.drawings = [];
      this.selectedDrawingId = null;
      this.creationPoints = [];
      this.hideContextBar();
      this.saveDrawings(this.currentAsset);
      this.redraw();
      if (window.showToast) window.showToast(`Cleared all drawings for ${this.currentAsset}`, 'info');
    }

    deleteSelectedDrawing() {
      if (!this.selectedDrawingId) return;
      const idx = this.drawings.findIndex(d => d.id === this.selectedDrawingId);
      if (idx !== -1) {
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
            try { this.canvas.setPointerCapture(e.pointerId); } catch (err) {}
            return;
          }
        }
      }

      // 2. If in Cursor Mode -> Hit-test drawings for selection, or start PANNING
      if (this.activeTool === 'cursor') {
        const hit = this.hitTestDrawings(pt, chart);
        if (hit) {
          this.selectedDrawingId = hit.id;
          this.showContextBar(hit, pt);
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
        const newDrawing = {
          id: 'draw_' + Date.now() + '_' + Math.floor(Math.random() * 1000),
          type: this.activeTool,
          name: spec.name,
          points: [...this.creationPoints],
          color: '#38BDF8',
          lineWidth: 1.5,
          createdAt: new Date().toISOString()
        };

        this.drawings.push(newDrawing);
        this.selectedDrawingId = newDrawing.id;
        this.saveDrawings(this.currentAsset);

        this.creationPoints = [];
        this.tempHoverPoint = null;

        if (!this.stayInDrawMode) {
          this.setTool('cursor');
        }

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
          this.redraw();
          return;
        }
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

      // Active Tool drawing preview
      if (this.activeTool !== 'cursor' && this.creationPoints.length > 0) {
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
        this.saveDrawings(this.currentAsset);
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

        if (o !== undefined && oEl) oEl.textContent = `$${Number(o).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
        if (h !== undefined && hEl) hEl.textContent = `$${Number(h).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
        if (l !== undefined && lEl) lEl.textContent = `$${Number(l).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
        if (c !== undefined && cEl) cEl.textContent = `$${Number(c).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
        if (vEl) vEl.textContent = v >= 1e6 ? `$${(v / 1e6).toFixed(2)}M` : `$${(v / 1e3).toFixed(1)}K`;
      }
    }

    drawCrosshair(ctx, chartArea, pt, chart) {
      if (!chart || !chart.scales || !chart.scales.x || !chart.scales.y) return;

      const px = Math.max(chartArea.left, Math.min(chartArea.right, pt.x));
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
        const isNorm = window.StudioState?.displayMode === 'norm';
        const priceText = isNorm ? priceVal.toFixed(3) : `$${Number(priceVal).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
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
      const points = drawing.points.map(p => this.dataToPixel(p, chart)).filter(p => p.valid);
      if (points.length < 2) return false;

      // Check distance to bounding box / line segments
      for (let i = 0; i < points.length - 1; i++) {
        if (this.distToSegment(pt, points[i], points[i + 1]) < 8) return true;
      }

      // Check horizontal or level lines for Fibonacci / Gann
      if (drawing.type.startsWith('fib_') || drawing.type.startsWith('gann_')) {
        const p1 = points[0];
        const p2 = points[1];
        const minX = Math.min(p1.x, p2.x) - 10;
        const maxX = Math.max(p1.x, p2.x) + 200; // extended right
        const minY = Math.min(p1.y, p2.y) - 20;
        const maxY = Math.max(p1.y, p2.y) + 20;
        if (pt.x >= minX && pt.x <= maxX && pt.y >= minY && pt.y <= maxY) {
          return true;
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
    showContextBar(drawing, pt) {
      const bar = document.getElementById('studio-drawing-context-bar');
      if (!bar) return;

      bar.style.display = 'flex';
      const nameEl = bar.querySelector('.ctx-tool-name');
      if (nameEl) nameEl.textContent = drawing.name || 'Drawing';

      const colorInput = bar.querySelector('.ctx-color-input');
      if (colorInput) {
        colorInput.value = drawing.color || '#38BDF8';
        colorInput.oninput = (e) => {
          drawing.color = e.target.value;
          this.saveDrawings(this.currentAsset);
          this.redraw();
        };
      }

      const delBtn = bar.querySelector('.ctx-btn-delete');
      if (delBtn) {
        delBtn.onclick = () => this.deleteSelectedDrawing();
      }
    }

    hideContextBar() {
      const bar = document.getElementById('studio-drawing-context-bar');
      if (bar) bar.style.display = 'none';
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

      if (this.hideDrawings) return;

      const chartArea = chart.chartArea;

      // 1. Draw confirmed drawings
      for (const d of this.drawings) {
        const isSelected = (d.id === this.selectedDrawingId);
        this.renderSingleDrawing(d, chart, chartArea, isSelected);
      }

      // 2. Draw in-progress preview
      if (this.activeTool !== 'cursor' && this.creationPoints.length > 0 && this.tempHoverPoint) {
        const previewDrawing = {
          type: this.activeTool,
          name: TOOL_SPECS[this.activeTool]?.name,
          points: [...this.creationPoints, this.tempHoverPoint],
          color: '#38BDF8',
          lineWidth: 1.5,
          isPreview: true
        };
        this.renderSingleDrawing(previewDrawing, chart, chartArea, false);
      }

      // 3. TradingView Dynamic Crosshair
      if (this.activeTool === 'cursor' && this.mouseInside && this.mousePixel && 
          this.mousePixel.x >= chartArea.left && this.mousePixel.x <= chartArea.right && 
          this.mousePixel.y >= chartArea.top && this.mousePixel.y <= chartArea.bottom) {
        this.drawCrosshair(this.ctx, chartArea, this.mousePixel, chart);
      }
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
        case 'measure':
          this.drawMeasure(ctx, pts, drawing, chart);
          break;
        default:
          this.drawTrendline(ctx, pts, drawing);
          break;
      }

      ctx.restore();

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

    // -------------------------------------------------------------
    // 1. Fib Retracement
    // -------------------------------------------------------------
    drawFibRetracement(ctx, pts, drawing, chartArea) {
      if (pts.length < 2) return;
      const p1 = pts[0];
      const p2 = pts[1];

      const startX = Math.min(p1.x, p2.x);
      const endX = chartArea.right; // extend to right edge like TradingView
      const dy = p2.y - p1.y;

      // Base trend dotted connector
      ctx.save();
      ctx.beginPath();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.35)';
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(p2.x, p2.y);
      ctx.stroke();
      ctx.restore();

      const levels = FIB_RETRACEMENT_LEVELS;
      const levelY = [];

      for (let i = 0; i < levels.length; i++) {
        const r = levels[i].ratio;
        const y = p1.y + r * dy;
        levelY.push(y);

        // Horizontal line
        ctx.save();
        ctx.beginPath();
        ctx.strokeStyle = levels[i].color;
        ctx.lineWidth = (r === 0 || r === 0.618 || r === 1.0) ? 1.75 : 1.0;
        ctx.moveTo(startX, y);
        ctx.lineTo(endX, y);
        ctx.stroke();

        // Label
        ctx.fillStyle = levels[i].color;
        ctx.font = '10px JetBrains Mono, monospace';
        ctx.textAlign = 'left';
        ctx.fillText(`${levels[i].name}`, startX + 6, y - 4);
        ctx.restore();
      }

      // Shaded bands between key ratios
      for (let i = 0; i < levels.length - 1; i++) {
        if (levels[i].fill) {
          ctx.save();
          ctx.fillStyle = levels[i].fill;
          ctx.fillRect(startX, levelY[i], endX - startX, levelY[i + 1] - levelY[i]);
          ctx.restore();
        }
      }
    }

    // -------------------------------------------------------------
    // 2. Trend-based Fib Extension
    // -------------------------------------------------------------
    drawFibTrendExtension(ctx, pts, drawing, chartArea) {
      if (pts.length < 2) return;
      const p1 = pts[0];
      const p2 = pts[1];
      const p3 = pts[2] || pts[1];

      // Trend segments
      ctx.save();
      ctx.beginPath();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.4)';
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(p2.x, p2.y);
      if (pts.length >= 3) ctx.lineTo(p3.x, p3.y);
      ctx.stroke();
      ctx.restore();

      const impulse = p2.y - p1.y;
      const startX = p3.x;
      const endX = chartArea.right;

      FIB_EXTENSION_LEVELS.forEach(lvl => {
        const y = p3.y + lvl.ratio * impulse;
        ctx.save();
        ctx.beginPath();
        ctx.strokeStyle = lvl.color;
        ctx.lineWidth = (lvl.ratio === 1.0 || lvl.ratio === 1.618) ? 1.75 : 1.0;
        ctx.moveTo(startX, y);
        ctx.lineTo(endX, y);
        ctx.stroke();

        ctx.fillStyle = lvl.color;
        ctx.font = '10px JetBrains Mono, monospace';
        ctx.textAlign = 'left';
        ctx.fillText(`Ext ${lvl.name}`, startX + 6, y - 4);
        ctx.restore();
      });
    }

    // -------------------------------------------------------------
    // 3. Fib Channel
    // -------------------------------------------------------------
    drawFibChannel(ctx, pts, drawing, chartArea) {
      if (pts.length < 2) return;
      const p1 = pts[0];
      const p2 = pts[1];
      const p3 = pts[2] || { x: p1.x, y: p1.y - 40 };

      const baseDx = p2.x - p1.x;
      const baseDy = p2.y - p1.y;
      const offX = p3.x - p1.x;
      const offY = p3.y - p1.y;

      const ratios = [0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0, 1.618];
      const colors = ['#787B86', '#F23645', '#FF9800', '#4CAF50', '#089981', '#00BCD4', '#2962FF', '#E040FB'];

      ratios.forEach((r, i) => {
        const ox = offX * r;
        const oy = offY * r;
        ctx.save();
        ctx.beginPath();
        ctx.strokeStyle = colors[i % colors.length];
        ctx.lineWidth = (r === 0 || r === 1.0) ? 1.75 : 1.0;
        ctx.moveTo(p1.x + ox - baseDx * 0.5, p1.y + oy - baseDy * 0.5);
        ctx.lineTo(p2.x + ox + baseDx * 2.0, p2.y + oy + baseDy * 2.0);
        ctx.stroke();

        ctx.fillStyle = colors[i % colors.length];
        ctx.font = '10px JetBrains Mono, monospace';
        ctx.fillText(`Ch ${r}`, p1.x + ox + 6, p1.y + oy - 4);
        ctx.restore();
      });
    }

    // -------------------------------------------------------------
    // 4. Fib Time Zone
    // -------------------------------------------------------------
    drawFibTimeZone(ctx, pts, drawing, chartArea) {
      if (pts.length < 2) return;
      const p1 = pts[0];
      const p2 = pts[1];
      const baseDt = Math.abs(p2.x - p1.x) || 30;
      const originX = Math.min(p1.x, p2.x);

      FIB_TIME_SEQUENCE.forEach((fn, idx) => {
        const x = originX + fn * baseDt;
        if (x > chartArea.right + 50) return;

        ctx.save();
        ctx.beginPath();
        ctx.strokeStyle = idx % 2 === 0 ? 'rgba(56, 189, 248, 0.7)' : 'rgba(217, 70, 239, 0.6)';
        ctx.setLineDash([3, 3]);
        ctx.moveTo(x, chartArea.top);
        ctx.lineTo(x, chartArea.bottom);
        ctx.stroke();

        ctx.fillStyle = '#38BDF8';
        ctx.font = '10px JetBrains Mono, monospace';
        ctx.textAlign = 'center';
        ctx.fillText(`T${fn}`, x, chartArea.top + 14);
        ctx.restore();
      });
    }

    // -------------------------------------------------------------
    // 5. Fib Speed Resistance Fan
    // -------------------------------------------------------------
    drawFibSpeedFan(ctx, pts, drawing, chartArea) {
      if (pts.length < 2) return;
      const p1 = pts[0];
      const p2 = pts[1];
      const dx = p2.x - p1.x;
      const dy = p2.y - p1.y;

      const ratios = [0.236, 0.382, 0.5, 0.618, 0.786];
      const colors = ['#F23645', '#FF9800', '#4CAF50', '#089981', '#00BCD4'];

      // Main ray
      ctx.save();
      ctx.beginPath();
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.6)';
      ctx.lineWidth = 1.5;
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(p2.x, p2.y);
      ctx.stroke();
      ctx.restore();

      // Speed rays through vertical subdivisions
      ratios.forEach((r, i) => {
        const targetX = p1.x + dx;
        const targetY = p1.y + dy * r;
        const slope = (targetY - p1.y) / (targetX - p1.x || 1);
        const farX = chartArea.right;
        const farY = p1.y + slope * (farX - p1.x);

        ctx.save();
        ctx.beginPath();
        ctx.strokeStyle = colors[i];
        ctx.moveTo(p1.x, p1.y);
        ctx.lineTo(farX, farY);
        ctx.stroke();

        ctx.fillStyle = colors[i];
        ctx.font = '10px JetBrains Mono, monospace';
        ctx.fillText(`Fan ${r}`, targetX + 4, targetY);
        ctx.restore();
      });
    }

    // -------------------------------------------------------------
    // 6. Trend-based Fib Time
    // -------------------------------------------------------------
    drawFibTrendTime(ctx, pts, drawing, chartArea) {
      if (pts.length < 2) return;
      const p1 = pts[0];
      const p2 = pts[1];
      const p3 = pts[2] || pts[1];
      const cycleT = Math.abs(p2.x - p1.x) || 30;

      const ratios = [0.382, 0.5, 0.618, 1.0, 1.382, 1.618, 2.0, 2.618];
      const colors = ['#FF9800', '#4CAF50', '#089981', '#2962FF', '#AB47BC', '#E040FB', '#00E676', '#FF5252'];

      ratios.forEach((r, i) => {
        const x = p3.x + r * cycleT;
        if (x > chartArea.right + 50) return;

        ctx.save();
        ctx.beginPath();
        ctx.strokeStyle = colors[i % colors.length];
        ctx.setLineDash([4, 4]);
        ctx.moveTo(x, chartArea.top);
        ctx.lineTo(x, chartArea.bottom);
        ctx.stroke();

        ctx.fillStyle = colors[i % colors.length];
        ctx.font = '10px JetBrains Mono, monospace';
        ctx.textAlign = 'center';
        ctx.fillText(`${r}`, x, chartArea.bottom - 8);
        ctx.restore();
      });
    }

    // -------------------------------------------------------------
    // 7. Fib Circles
    // -------------------------------------------------------------
    drawFibCircles(ctx, pts, drawing, chartArea) {
      if (pts.length < 2) return;
      const p1 = pts[0];
      const p2 = pts[1];
      const baseR = Math.hypot(p2.x - p1.x, p2.y - p1.y) || 20;

      const ratios = [0.236, 0.382, 0.5, 0.618, 0.786, 1.0, 1.618];
      const colors = ['#F23645', '#FF9800', '#4CAF50', '#089981', '#00BCD4', '#2962FF', '#E040FB'];

      ratios.forEach((r, i) => {
        const rad = baseR * r;
        ctx.save();
        ctx.beginPath();
        ctx.arc(p1.x, p1.y, rad, 0, Math.PI * 2);
        ctx.strokeStyle = colors[i % colors.length];
        ctx.lineWidth = (r === 0.618 || r === 1.0) ? 1.75 : 1.0;
        ctx.stroke();

        ctx.fillStyle = colors[i % colors.length];
        ctx.font = '9.5px JetBrains Mono, monospace';
        ctx.fillText(`r ${r}`, p1.x + rad + 4, p1.y);
        ctx.restore();
      });
    }

    // -------------------------------------------------------------
    // 8. Fib Spiral (Golden Spiral)
    // -------------------------------------------------------------
    drawFibSpiral(ctx, pts, drawing, chartArea) {
      if (pts.length < 2) return;
      const p1 = pts[0];
      const p2 = pts[1];
      const baseR = Math.hypot(p2.x - p1.x, p2.y - p1.y) || 20;
      const baseAngle = Math.atan2(p2.y - p1.y, p2.x - p1.x);

      ctx.save();
      ctx.beginPath();
      ctx.strokeStyle = '#E040FB';
      ctx.lineWidth = 1.75;

      const phi = 1.61803398875;
      const b = Math.log(phi) / (Math.PI / 2);
      const maxTheta = Math.PI * 5; // 2.5 full rotations

      let first = true;
      for (let theta = 0; theta <= maxTheta; theta += 0.05) {
        const r = (baseR / 5) * Math.exp(b * theta);
        const currentAngle = baseAngle + theta;
        const x = p1.x + r * Math.cos(currentAngle);
        const y = p1.y + r * Math.sin(currentAngle);
        if (first) {
          ctx.moveTo(x, y);
          first = false;
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();
      ctx.restore();
    }

    // -------------------------------------------------------------
    // 9. Fib Speed Resistance Arcs
    // -------------------------------------------------------------
    drawFibSpeedArcs(ctx, pts, drawing, chartArea) {
      if (pts.length < 2) return;
      const p1 = pts[0];
      const p2 = pts[1];
      const totalDist = Math.hypot(p2.x - p1.x, p2.y - p1.y) || 20;

      // Base guide
      ctx.save();
      ctx.beginPath();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.4)';
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(p2.x, p2.y);
      ctx.stroke();
      ctx.restore();

      const ratios = [0.236, 0.382, 0.5, 0.618, 0.786];
      const colors = ['#F23645', '#FF9800', '#4CAF50', '#089981', '#00BCD4'];

      ratios.forEach((r, i) => {
        const rad = totalDist * r;
        ctx.save();
        ctx.beginPath();
        // Upper/lower semicircle around target or origin
        ctx.arc(p2.x, p2.y, rad, -Math.PI / 2, Math.PI / 2);
        ctx.strokeStyle = colors[i];
        ctx.lineWidth = (r === 0.618) ? 1.75 : 1.0;
        ctx.stroke();
        ctx.restore();
      });
    }

    // -------------------------------------------------------------
    // 10. Fib Wedge
    // -------------------------------------------------------------
    drawFibWedge(ctx, pts, drawing, chartArea) {
      if (pts.length < 2) return;
      const p1 = pts[0];
      const p2 = pts[1];
      const dx = p2.x - p1.x;
      const dy = p2.y - p1.y;
      const baseAngle = Math.atan2(dy, dx);
      const dist = Math.hypot(dx, dy);

      const spread = 0.35; // radian angle aperture
      const ratios = [0.236, 0.382, 0.5, 0.618, 0.786, 1.0];
      const colors = ['#F23645', '#FF9800', '#4CAF50', '#089981', '#00BCD4', '#2962FF'];

      // Wedge Ray 1 & Ray 2
      ctx.save();
      ctx.beginPath();
      ctx.strokeStyle = '#38BDF8';
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(p1.x + Math.cos(baseAngle - spread) * dist * 1.5, p1.y + Math.sin(baseAngle - spread) * dist * 1.5);
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(p1.x + Math.cos(baseAngle + spread) * dist * 1.5, p1.y + Math.sin(baseAngle + spread) * dist * 1.5);
      ctx.stroke();

      // Connecting concentric wedge arcs
      ratios.forEach((r, i) => {
        const arcR = dist * r;
        ctx.beginPath();
        ctx.arc(p1.x, p1.y, arcR, baseAngle - spread, baseAngle + spread);
        ctx.strokeStyle = colors[i];
        ctx.stroke();
      });
      ctx.restore();
    }

    // -------------------------------------------------------------
    // 11. Pitchfan
    // -------------------------------------------------------------
    drawPitchfan(ctx, pts, drawing, chartArea) {
      if (pts.length < 2) return;
      const p1 = pts[0];
      const p2 = pts[1];
      const p3 = pts[2] || pts[1];

      const ratios = [0.0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0];
      const colors = ['#787B86', '#F23645', '#FF9800', '#4CAF50', '#089981', '#00BCD4', '#2962FF'];

      ratios.forEach((r, i) => {
        const subX = p2.x + r * (p3.x - p2.x);
        const subY = p2.y + r * (p3.y - p2.y);

        const slopeX = subX - p1.x;
        const slopeY = subY - p1.y;

        ctx.save();
        ctx.beginPath();
        ctx.strokeStyle = colors[i];
        ctx.lineWidth = (r === 0.5) ? 2 : 1;
        ctx.moveTo(p1.x, p1.y);
        ctx.lineTo(p1.x + slopeX * 4, p1.y + slopeY * 4);
        ctx.stroke();
        ctx.restore();
      });
    }

    // -------------------------------------------------------------
    // 12. Gann Box
    // -------------------------------------------------------------
    drawGannBox(ctx, pts, drawing, chartArea) {
      if (pts.length < 2) return;
      const p1 = pts[0];
      const p2 = pts[1];
      const x0 = Math.min(p1.x, p2.x);
      const x1 = Math.max(p1.x, p2.x);
      const y0 = Math.min(p1.y, p2.y);
      const y1 = Math.max(p1.y, p2.y);
      const w = x1 - x0;
      const h = y1 - y0;

      // Outer box
      ctx.save();
      ctx.strokeStyle = '#00E676';
      ctx.lineWidth = 1.75;
      ctx.strokeRect(x0, y0, w, h);

      // Gann 8ths internal grid
      const gannFractions = [0.25, 0.382, 0.5, 0.618, 0.75];
      ctx.lineWidth = 0.75;
      ctx.strokeStyle = 'rgba(0, 230, 118, 0.25)';

      gannFractions.forEach(f => {
        // Vertical lines
        ctx.beginPath();
        ctx.moveTo(x0 + w * f, y0);
        ctx.lineTo(x0 + w * f, y1);
        ctx.stroke();

        // Horizontal lines
        ctx.beginPath();
        ctx.moveTo(x0, y0 + h * f);
        ctx.lineTo(x1, y0 + h * f);
        ctx.stroke();
      });

      // Diagonals (1x1, 2x1, 1x2 cross)
      ctx.strokeStyle = 'rgba(255, 179, 0, 0.45)';
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.moveTo(x0, y1);
      ctx.lineTo(x1, y0);
      ctx.stroke();

      ctx.restore();
    }

    // -------------------------------------------------------------
    // 13. Gann Square Fixed
    // -------------------------------------------------------------
    drawGannSquareFixed(ctx, pts, drawing, chartArea) {
      if (pts.length < 2) return;
      const p1 = pts[0];
      const p2 = pts[1];
      const size = Math.max(Math.abs(p2.x - p1.x), Math.abs(p2.y - p1.y)) || 40;
      const dirX = (p2.x >= p1.x) ? 1 : -1;
      const dirY = (p2.y >= p1.y) ? 1 : -1;

      const x0 = p1.x;
      const y0 = p1.y;
      const x1 = p1.x + dirX * size;
      const y1 = p1.y + dirY * size;

      ctx.save();
      ctx.strokeStyle = '#FB923C';
      ctx.lineWidth = 1.75;
      ctx.strokeRect(Math.min(x0, x1), Math.min(y0, y1), size, size);

      // Harmonic quadrants & center point
      ctx.strokeStyle = 'rgba(251, 146, 60, 0.35)';
      ctx.beginPath();
      ctx.moveTo((x0 + x1) / 2, Math.min(y0, y1));
      ctx.lineTo((x0 + x1) / 2, Math.max(y0, y1));
      ctx.moveTo(Math.min(x0, x1), (y0 + y1) / 2);
      ctx.lineTo(Math.max(x0, x1), (y0 + y1) / 2);
      ctx.stroke();

      // Diagonals
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.moveTo(x0, y1);
      ctx.lineTo(x1, y0);
      ctx.stroke();
      ctx.restore();
    }

    // -------------------------------------------------------------
    // 14. Gann Square
    // -------------------------------------------------------------
    drawGannSquare(ctx, pts, drawing, chartArea) {
      if (pts.length < 2) return;
      const p1 = pts[0];
      const p2 = pts[1];
      const x0 = Math.min(p1.x, p2.x);
      const x1 = Math.max(p1.x, p2.x);
      const y0 = Math.min(p1.y, p2.y);
      const y1 = Math.max(p1.y, p2.y);
      const midX = (x0 + x1) / 2;
      const midY = (y0 + y1) / 2;

      ctx.save();
      // Outer rect
      ctx.strokeStyle = '#38BDF8';
      ctx.lineWidth = 1.75;
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);

      // Inscribed Diamond
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.6)';
      ctx.beginPath();
      ctx.moveTo(midX, y0);
      ctx.lineTo(x1, midY);
      ctx.lineTo(midX, y1);
      ctx.lineTo(x0, midY);
      ctx.closePath();
      ctx.stroke();

      // Diagonals
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.moveTo(x0, y1);
      ctx.lineTo(x1, y0);
      ctx.stroke();
      ctx.restore();
    }

    // -------------------------------------------------------------
    // 15. Gann Fan
    // -------------------------------------------------------------
    drawGannFan(ctx, pts, drawing, chartArea) {
      if (pts.length < 2) return;
      const p1 = pts[0];
      const p2 = pts[1];
      const unitDx = Math.abs(p2.x - p1.x) || 50;
      const unitDy = (p2.y - p1.y) || 50; // positive or negative depending on direction

      GANN_FAN_ANGLES.forEach(g => {
        const targetX = p1.x + unitDx;
        const targetY = p1.y + unitDy * g.angleRatio;
        const slope = (targetY - p1.y) / (targetX - p1.x || 1);

        const farX = chartArea.right;
        const farY = p1.y + slope * (farX - p1.x);

        ctx.save();
        ctx.beginPath();
        ctx.strokeStyle = g.color;
        ctx.lineWidth = (g.name === '1x1') ? 2.0 : 1.25;
        ctx.moveTo(p1.x, p1.y);
        ctx.lineTo(farX, farY);
        ctx.stroke();

        ctx.fillStyle = g.color;
        ctx.font = '10px JetBrains Mono, monospace';
        ctx.fillText(`${g.name}`, targetX + 4, targetY);
        ctx.restore();
      });
    }

    // -------------------------------------------------------------
    // Standard Trendline & Measure
    // -------------------------------------------------------------
    drawTrendline(ctx, pts, drawing) {
      if (pts.length < 2) return;
      const p1 = pts[0];
      const p2 = pts[1];

      ctx.save();
      ctx.beginPath();
      ctx.strokeStyle = drawing.color || '#38BDF8';
      ctx.lineWidth = drawing.lineWidth || 1.75;
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(p2.x, p2.y);
      ctx.stroke();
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

      // Calculate bars and price difference
      const d1 = drawing.points[0];
      const d2 = drawing.points[1];
      const barDiff = Math.abs((d2.timeIndex || 0) - (d1.timeIndex || 0));
      const priceDiff = (d2.price || 0) - (d1.price || 0);
      const pctDiff = d1.price ? (priceDiff / d1.price) * 100 : 0;
      const sign = priceDiff >= 0 ? '+' : '';

      // Info badge in center of box
      const badgeText = `${barDiff} bars | ${sign}$${priceDiff.toFixed(2)} (${sign}${pctDiff.toFixed(2)}%)`;
      ctx.setLineDash([]);
      ctx.fillStyle = 'rgba(14, 19, 31, 0.85)';
      ctx.fillRect((x0 + x1) / 2 - 80, (y0 + y1) / 2 - 12, 160, 24);
      ctx.strokeStyle = '#38BDF8';
      ctx.strokeRect((x0 + x1) / 2 - 80, (y0 + y1) / 2 - 12, 160, 24);

      ctx.fillStyle = priceDiff >= 0 ? '#00E676' : '#FF1744';
      ctx.font = '11px JetBrains Mono, monospace';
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
