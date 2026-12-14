/**
 * Evo Studio - TradingView-Style Fibonacci & Gann Drawing Engine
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
  const PITCHFORK_LEVELS = lv([0.25, 0.382, 0.5, 0.618, 0.75, 1, 1.5, 2], [0.382, 0.618, 1.5, 2]);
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
    pitchfork: PITCHFORK_LEVELS.map(l => ({ ...l })),
    schiff_pitchfork: PITCHFORK_LEVELS.map(l => ({ ...l })),
    mod_schiff_pitchfork: PITCHFORK_LEVELS.map(l => ({ ...l })),
    inside_pitchfork: PITCHFORK_LEVELS.map(l => ({ ...l })),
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
    pitchfork: { fill: true },
    schiff_pitchfork: { fill: true },
    mod_schiff_pitchfork: { fill: true },
    inside_pitchfork: { fill: true },
    gann_box: { prices: true, fill: true, reverse: false, angles: true },
    gann_square_fixed: { fill: true, reverse: false, arcs: true, fans: true },
    gann_square: { fill: true, reverse: false, arcs: true, fans: true },
    gann_fan: { fill: true },
    trendline: { extend: 'none' },
    parallel_channel: { extend: 'none', fill: true, midline: true },
    regression_trend: { extend: 'none', fill: true, prices: true, stdDev: 2 },
    flat_top_bottom: { extend: 'none', fill: true },
    long_position: { prices: true, fill: true },
    short_position: { prices: true, fill: true },
    anchored_vwap: { bands: true, prices: true },
    fixed_range_vp: { fill: true, prices: true, bins: 20 },
    date_price_range: { fill: true },
    bars_pattern: { fill: true },
    rectangle: { extend: 'none', fill: true, midline: false },
    circle: { fill: true },
    triangle: { fill: true },
    arc_shape: { fill: false },
    text_note: { fill: true },
    price_label: { fill: true },
    xabcd_pattern: { fill: true },
    head_shoulders: { fill: true },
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
    pitchfork: ['levels', 'fill'],
    schiff_pitchfork: ['levels', 'fill'],
    mod_schiff_pitchfork: ['levels', 'fill'],
    inside_pitchfork: ['levels', 'fill'],
    gann_box: ['levels', 'prices', 'fill', 'reverse', 'angles'],
    gann_square_fixed: ['levels', 'fill', 'reverse', 'fans', 'arcs'],
    gann_square: ['levels', 'fill', 'reverse', 'fans', 'arcs'],
    gann_fan: ['levels', 'fill'],
    trendline: ['extend', 'text', 'alert'],
    ray: ['text'],
    infoline: [],
    extended_line: ['text'],
    hline: ['text', 'alert'],
    hray: ['text', 'alert'],
    vline: ['text'],
    crossline: ['text'],
    parallel_channel: ['extend', 'fill', 'midline'],
    regression_trend: ['extend', 'fill', 'prices', 'stdDev'],
    flat_top_bottom: ['extend', 'fill'],
    long_position: ['prices', 'fill', 'snapSignal'],
    short_position: ['prices', 'fill', 'snapSignal'],
    anchored_vwap: ['bands', 'prices'],
    fixed_range_vp: ['fill', 'prices', 'bins'],
    date_price_range: ['fill'],
    bars_pattern: ['fill'],
    rectangle: ['extend', 'fill', 'midline', 'text'],
    circle: ['fill'],
    triangle: ['fill'],
    arc_shape: [],
    parallel_path: [],
    text_note: ['text', 'fill'],
    price_label: ['text', 'fill'],
    arrow_marker: ['text'],
    xabcd_pattern: ['fill'],
    abcd_pattern: [],
    head_shoulders: ['fill'],
    three_drives: [],
    elliott_impulse: [],
    elliott_correction: [],
    elliott_triangle: [],
    // 2026-11-24 additions
    trend_angle: ['extend', 'text'],
    disjoint_channel: ['fill'],
    price_range: ['fill'],
    date_range: ['fill'],
    ellipse: ['fill', 'text'],
    rotated_rectangle: ['fill', 'text'],
    callout: ['text', 'fill'],
    flag_mark: ['text'],
    arrow_up: ['text'],
    arrow_down: ['text'],
    cyclic_lines: [],
    time_cycles: ['fill'],
    sine_line: [],
  };

  // Tool Definitions metadata
  const TOOL_SPECS = {
    // Lines & Channels
    'trendline':               { name: 'Trend Line', category: 'Lines', points: 2, shortcut: 'Alt + T', icon: '╱', group: 'lines' },
    'ray':                     { name: 'Ray', category: 'Lines', points: 2, icon: '↗', group: 'lines' },
    'infoline':                { name: 'Info Line', category: 'Lines', points: 2, icon: 'ℹ', group: 'lines' },
    'extended_line':           { name: 'Extended Line', category: 'Lines', points: 2, icon: '⤢', group: 'lines' },
    'hline':                   { name: 'Horizontal Line', category: 'Lines', points: 1, shortcut: 'Alt + H', icon: '─', group: 'lines' },
    'hray':                    { name: 'Horizontal Ray', category: 'Lines', points: 1, shortcut: 'Alt + J', icon: '↦', group: 'lines' },
    'vline':                   { name: 'Vertical Line', category: 'Lines', points: 1, shortcut: 'Alt + V', icon: '│', group: 'lines' },
    'crossline':               { name: 'Cross Line', category: 'Lines', points: 1, icon: '┼', group: 'lines' },
    'parallel_channel':        { name: 'Parallel Channel', category: 'Channels', points: 3, icon: '⫽', group: 'lines' },
    'regression_trend':        { name: 'Regression Trend', category: 'Channels', points: 2, icon: '📉', group: 'lines' },
    'flat_top_bottom':         { name: 'Flat Top/Bottom', category: 'Channels', points: 3, icon: '⏢', group: 'lines' },
    'trend_angle':             { name: 'Trend Angle', category: 'Lines', points: 2, icon: '∠', group: 'lines' },
    'disjoint_channel':        { name: 'Disjoint Channel', category: 'Channels', points: 3, icon: '⋎', group: 'lines' },

    // Fibonacci
    'fib_retracement':         { name: 'Fib retracement', category: 'Fibonacci', points: 2, shortcut: 'Alt + F', icon: '☰', group: 'fib' },
    'fib_trend_extension':     { name: 'Trend-based fib extension', category: 'Fibonacci', points: 3, icon: '☱', group: 'fib' },
    'fib_channel':             { name: 'Fib channel', category: 'Fibonacci', points: 3, icon: '☲', group: 'fib' },
    'fib_time_zone':           { name: 'Fib time zone', category: 'Fibonacci', points: 2, icon: '|||', group: 'fib' },
    'fib_speed_fan':           { name: 'Fib speed resistance fan', category: 'Fibonacci', points: 2, icon: '📐', group: 'fib' },
    'fib_trend_time':          { name: 'Trend-based fib time', category: 'Fibonacci', points: 3, icon: '⏱', group: 'fib' },
    'fib_circles':             { name: 'Fib circles', category: 'Fibonacci', points: 2, icon: '◎', group: 'fib' },
    'fib_spiral':              { name: 'Fib spiral', category: 'Fibonacci', points: 2, icon: '🌀', group: 'fib' },
    'fib_speed_arcs':          { name: 'Fib speed resistance arcs', category: 'Fibonacci', points: 2, icon: '⌒', group: 'fib' },
    'fib_wedge':               { name: 'Fib wedge', category: 'Fibonacci', points: 3, icon: '⊿', group: 'fib' },
    'pitchfan':                { name: 'Pitchfan', category: 'Fibonacci', points: 3, icon: '🔱', group: 'fib' },

    // Pitchforks
    'pitchfork':               { name: "Andrews' Pitchfork", category: 'Pitchforks', points: 3, icon: 'Ψ', group: 'fib' },
    'schiff_pitchfork':        { name: 'Schiff Pitchfork', category: 'Pitchforks', points: 3, icon: '⑂', group: 'fib' },
    'mod_schiff_pitchfork':    { name: 'Modified Schiff Pitchfork', category: 'Pitchforks', points: 3, icon: '⑃', group: 'fib' },
    'inside_pitchfork':        { name: 'Inside Pitchfork', category: 'Pitchforks', points: 3, icon: '⋔', group: 'fib' },

    // Gann
    'gann_box':                { name: 'Gann box', category: 'Gann', points: 2, icon: '⊞', group: 'fib' },
    'gann_square_fixed':       { name: 'Gann square fixed', category: 'Gann', points: 2, icon: '⊡', group: 'fib' },
    'gann_square':             { name: 'Gann square', category: 'Gann', points: 2, icon: '☒', group: 'fib' },
    'gann_fan':                { name: 'Gann fan', category: 'Gann', points: 2, icon: '🪭', group: 'fib' },

    // Position, Volume & Projection
    'long_position':           { name: 'Long Position', category: 'Position', points: 2, shortcut: 'Alt + L', icon: '📈', group: 'position' },
    'short_position':          { name: 'Short Position', category: 'Position', points: 2, shortcut: 'Alt + S', icon: '📉', group: 'position' },
    'anchored_vwap':           { name: 'Anchored VWAP', category: 'Volume', points: 1, shortcut: 'Alt + W', icon: '⚓', group: 'position' },
    'fixed_range_vp':          { name: 'Fixed Range Volume Profile', category: 'Volume', points: 2, icon: '📊', group: 'position' },
    'bars_pattern':            { name: 'Bars Pattern', category: 'Forecasting', points: 2, icon: '👻', group: 'position' },
    'date_price_range':        { name: 'Date & Price Range', category: 'Utility', points: 2, icon: '◫', group: 'position' },
    'price_range':             { name: 'Price Range', category: 'Utility', points: 2, icon: '↕', group: 'position' },
    'date_range':              { name: 'Date Range', category: 'Utility', points: 2, icon: '↔', group: 'position' },

    // Geometric Shapes & Annotations
    'rectangle':               { name: 'Rectangle / Zone', category: 'Shapes', points: 2, shortcut: 'Alt + R', icon: '▭', group: 'shapes' },
    'circle':                  { name: 'Circle / Ellipse', category: 'Shapes', points: 2, icon: '◯', group: 'shapes' },
    'triangle':                { name: 'Triangle', category: 'Shapes', points: 3, icon: '△', group: 'shapes' },
    'arc_shape':               { name: 'Curve / Arc', category: 'Shapes', points: 3, icon: '◠', group: 'shapes' },
    'parallel_path':           { name: 'Polyline Path', category: 'Shapes', points: 4, icon: '〰', group: 'shapes' },
    'text_note':               { name: 'Text Note', category: 'Annotation', points: 1, icon: 'T', group: 'shapes' },
    'price_label':             { name: 'Price Label', category: 'Annotation', points: 1, icon: '🏷', group: 'shapes' },
    'arrow_marker':            { name: 'Trend Arrow', category: 'Annotation', points: 2, icon: '➜', group: 'shapes' },
    'ellipse':                 { name: 'Ellipse', category: 'Shapes', points: 2, icon: '⬭', group: 'shapes' },
    'rotated_rectangle':       { name: 'Rotated Rectangle', category: 'Shapes', points: 3, icon: '⬗', group: 'shapes' },
    'callout':                 { name: 'Callout', category: 'Annotation', points: 2, icon: '💬', group: 'shapes' },
    'flag_mark':               { name: 'Flag Mark', category: 'Annotation', points: 1, icon: '⚑', group: 'shapes' },
    'arrow_up':                { name: 'Arrow Mark Up', category: 'Annotation', points: 1, icon: '⬆', group: 'shapes' },
    'arrow_down':              { name: 'Arrow Mark Down', category: 'Annotation', points: 1, icon: '⬇', group: 'shapes' },

    // Patterns & Elliott Wave
    'xabcd_pattern':           { name: 'XABCD Harmonic', category: 'Patterns', points: 5, icon: '⋈', group: 'patterns' },
    'abcd_pattern':            { name: 'ABCD Pattern', category: 'Patterns', points: 4, icon: '⚡', group: 'patterns' },
    'head_shoulders':          { name: 'Head & Shoulders', category: 'Patterns', points: 7, icon: '⛰', group: 'patterns' },
    'three_drives':            { name: 'Three Drives', category: 'Patterns', points: 7, icon: '⛰', group: 'patterns' },
    'elliott_impulse':         { name: 'Elliott Impulse (12345)', category: 'Elliott', points: 6, icon: '⑤', group: 'patterns' },
    'elliott_correction':      { name: 'Elliott Correction (ABC)', category: 'Elliott', points: 4, icon: 'ⓒ', group: 'patterns' },
    'elliott_triangle':        { name: 'Elliott Triangle (ABCDE)', category: 'Elliott', points: 6, icon: 'ⓔ', group: 'patterns' },

    // Cycles
    'cyclic_lines':            { name: 'Cyclic Lines', category: 'Cycles', points: 2, icon: '⦀', group: 'patterns' },
    'time_cycles':             { name: 'Time Cycles', category: 'Cycles', points: 2, icon: '◠◠', group: 'patterns' },
    'sine_line':               { name: 'Sine Line', category: 'Cycles', points: 2, icon: '∿', group: 'patterns' },

    // Utility
    'measure':                 { name: 'Measure', category: 'Utility', points: 2, icon: '📏', group: 'measure' },
  };

  const FLYOUT_GROUPS = [
    { wrapId: 'wrap-tool-lines-menu', btnId: 'btn-tool-trendline', group: 'lines', defaultTool: 'trendline' },
    { wrapId: 'wrap-tool-fib-menu', btnId: 'btn-tool-fib-menu', group: 'fib', defaultTool: 'fib_retracement' },
    { wrapId: 'wrap-tool-position-menu', btnId: 'btn-tool-position-menu', group: 'position', defaultTool: 'long_position' },
    { wrapId: 'wrap-tool-shapes-menu', btnId: 'btn-tool-shapes-menu', group: 'shapes', defaultTool: 'rectangle' },
    { wrapId: 'wrap-tool-patterns-menu', btnId: 'btn-tool-patterns-menu', group: 'patterns', defaultTool: 'xabcd_pattern' },
  ];

  const KEYBOARD_SHORTCUTS = {
    t: 'trendline',
    h: 'hline',
    j: 'hray',
    v: 'vline',
    f: 'fib_retracement',
    l: 'long_position',
    s: 'short_position',
    w: 'anchored_vwap',
    r: 'rectangle',
  };

  class DrawingEngineClass {
    constructor() {
      this.canvas = null;
      this.ctx = null;
      this.currentAsset = 'BTC';
      this.activeTool = 'cursor'; // 'cursor' or any tool key
      this.activeToolKey = 'fib_retracement'; // default active tool for the fib/gann flyout
      this.activeGroupTools = {
        lines: 'trendline',
        fib: 'fib_retracement',
        position: 'long_position',
        shapes: 'rectangle',
        patterns: 'xabcd_pattern',
      };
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

      // Undo / Redo (Ctrl/Cmd + Z, Ctrl/Cmd + Y / Ctrl+Shift+Z)
      this.undoStack = [];
      this.redoStack = [];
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
      this.refreshDrawingsState(false);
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

        // Escape closes open floating panels first
        if (e.key === 'Escape' && document.getElementById('studio-levels-panel')) {
          this.hideLevelsPanel();
          return;
        }
        if (e.key === 'Escape' && document.getElementById('studio-object-tree-panel')) {
          this.hideObjectTree();
          return;
        }

        // Alt + <key> drawing tool shortcuts
        if (e.altKey && !e.ctrlKey && !e.metaKey) {
          const toolKey = KEYBOARD_SHORTCUTS[String(e.key || '').toLowerCase()];
          if (toolKey) {
            e.preventDefault();
            this.setTool(toolKey);
            return;
          }
        }

        // Ctrl / Cmd + Shift + Z or Ctrl / Cmd + Y -> Redo
        if ((e.ctrlKey || e.metaKey) && ((e.shiftKey && String(e.key).toLowerCase() === 'z') || (!e.shiftKey && String(e.key).toLowerCase() === 'y'))) {
          e.preventDefault();
          this.redo();
          return;
        }

        // Ctrl / Cmd + Z -> undo the last drawing change on this chart
        if ((e.ctrlKey || e.metaKey) && !e.shiftKey && (e.key === 'z' || e.key === 'Z')) {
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

        // Delete or Backspace -> remove selected drawing (unless locked globally or per-drawing)
        if ((e.key === 'Delete' || e.key === 'Backspace') && this.selectedDrawingId && !this.lockDrawings) {
          const sel = this.drawings.find(d => d.id === this.selectedDrawingId);
          if (sel && sel.locked) {
            if (window.showToast) window.showToast('Drawing is locked — unlock it first to delete', 'info');
            return;
          }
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

      // 2. Quick Horizontal Line button
      const btnHline = document.getElementById('btn-tool-hline');
      if (btnHline) {
        btnHline.addEventListener('click', () => {
          this.setTool('hline');
          this.closeFlyout();
        });
      }

      // 3. Multi-flyout toolbar groups (Lines & Channels, Fib/Gann/Pitchforks, Position/VWAP, Shapes, Patterns)
      FLYOUT_GROUPS.forEach(g => {
        const wrap = document.getElementById(g.wrapId);
        const btn = document.getElementById(g.btnId);
        if (!wrap || !btn) return;
        btn.addEventListener('click', (e) => {
          e.stopPropagation();
          const willOpen = !wrap.classList.contains('open');
          this.closeFlyout();
          if (willOpen) {
            wrap.classList.add('open');
            this.positionFlyoutMenu(wrap);
            const curSpec = TOOL_SPECS[this.activeTool];
            if (!curSpec || curSpec.group !== g.group) {
              this.setTool(this.activeGroupTools[g.group] || g.defaultTool);
            }
          } else {
            const curSpec = TOOL_SPECS[this.activeTool];
            if (!curSpec || curSpec.group !== g.group) {
              this.setTool(this.activeGroupTools[g.group] || g.defaultTool);
            }
          }
        });
      });

      // Inject Fixed Range Volume Profile into the Position & Volume flyout if not already present
      const posFlyout = document.getElementById('position-flyout-menu');
      if (posFlyout && typeof posFlyout.querySelector === 'function' && !posFlyout.querySelector('.flyout-item[data-tool="fixed_range_vp"]')) {
        const vpItem = document.createElement('div');
        vpItem.className = 'flyout-item';
        if (typeof vpItem.setAttribute === 'function') vpItem.setAttribute('data-tool', 'fixed_range_vp');
        if (vpItem.dataset) vpItem.dataset.tool = 'fixed_range_vp';
        vpItem.innerHTML =
          '<span class="flyout-icon">📊</span>' +
          '<span class="flyout-label">Fixed Range Volume Profile</span>' +
          '<span class="flyout-star active">★</span>';
        const vwapItem = posFlyout.querySelector('.flyout-item[data-tool="anchored_vwap"]');
        if (vwapItem && vwapItem.parentNode === posFlyout) {
          posFlyout.insertBefore(vpItem, vwapItem.nextSibling);
        } else {
          posFlyout.appendChild(vpItem);
        }
      }

      // Flyout items + Favorites stars
      let savedFavs = null;
      try { savedFavs = JSON.parse(localStorage.getItem('studio_fav_tools') || 'null'); } catch (err) { savedFavs = null; }
      const flyoutItems = document.querySelectorAll('.flyout-item[data-tool]');
      flyoutItems.forEach(item => {
        item.addEventListener('click', (e) => {
          e.stopPropagation();
          const toolKey = item.getAttribute('data-tool');
          if (toolKey) {
            const spec = TOOL_SPECS[toolKey];
            if (spec && spec.group) {
              this.activeGroupTools[spec.group] = toolKey;
              if (spec.group === 'fib') this.activeToolKey = toolKey;
            }
            this.setTool(toolKey);
            const parentMenu = item.closest('.drawing-flyout-menu');
            if (parentMenu) {
              parentMenu.querySelectorAll('.flyout-item[data-tool]').forEach(fi => fi.classList.remove('active'));
            }
            item.classList.add('active');
            this.closeFlyout();
          }
        });

        const star = item.querySelector('.flyout-star');
        if (star) {
          const key = item.getAttribute('data-tool');
          if (Array.isArray(savedFavs)) star.classList.toggle('active', savedFavs.includes(key));
          star.addEventListener('click', (e) => {
            e.stopPropagation();
            star.classList.toggle('active');
            const now = [];
            const seen = new Set();
            document.querySelectorAll('.flyout-item[data-tool]').forEach(fi => {
              const k = fi.getAttribute('data-tool');
              if (k && !seen.has(k) && fi.querySelector('.flyout-star.active')) {
                seen.add(k);
                now.push(k);
              }
            });
            try { localStorage.setItem('studio_fav_tools', JSON.stringify(now)); } catch (err) {}
            this.renderFavoritesBar();
          });
        }
      });

      // Close flyout when clicking outside any flyout wrapper
      document.addEventListener('click', (e) => {
        if (!e.target.closest('.studio-tool-flyout-wrap') && !e.target.closest('.drawing-flyout-menu')) {
          this.closeFlyout();
        }
      });
      // A menu placed on the page would stay behind while the page scrolls: close it
      window.addEventListener('scroll', () => this.closeFlyout(), { passive: true });
      window.addEventListener('resize', () => this.closeFlyout());

      // 4. Measure tool
      const btnMeasure = document.getElementById('btn-tool-measure');
      if (btnMeasure) {
        btnMeasure.addEventListener('click', () => {
          this.setTool('measure');
          this.closeFlyout();
        });
      }

      // 4b. Undo / Redo / Object Tree
      const btnUndo = document.getElementById('btn-tool-undo');
      if (btnUndo) {
        btnUndo.addEventListener('click', () => this.undo());
      }
      const btnRedo = document.getElementById('btn-tool-redo');
      if (btnRedo) {
        btnRedo.addEventListener('click', () => this.redo());
      }
      const btnObjTree = document.getElementById('btn-tool-object-tree');
      if (btnObjTree) {
        btnObjTree.addEventListener('click', () => this.toggleObjectTree());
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
          this.resetView();
        });
      }

      this.renderFavoritesBar();
      this.updateUndoRedoButtons();
    }

    // An open tool menu is moved onto the page (document.body) and placed next to its button with fixed
    // coordinates, inside the window: inside the toolbar it was clipped by the panels above the chart.
    flyoutMenuOf(wrap) {
      if (!wrap) return null;
      if (!wrap._flyoutMenu) {
        const m = wrap.querySelector('.drawing-flyout-menu');
        if (!m) return null;
        wrap._flyoutMenu = m;
        m._flyoutWrap = wrap;
      }
      return wrap._flyoutMenu;
    }

    positionFlyoutMenu(wrap) {
      const menu = this.flyoutMenuOf(wrap);
      const btn = wrap && wrap.querySelector('.studio-draw-btn');
      if (!menu || !btn) return;
      if (menu.parentElement !== document.body) {
        document.body.appendChild(menu);
        menu.classList.add('flyout-portal');
      }
      menu.classList.add('open');
      const vh = window.innerHeight || 900;
      const vw = window.innerWidth || 1400;
      const r = btn.getBoundingClientRect();
      const margin = 8;
      menu.style.maxHeight = `${Math.max(160, Math.min(560, vh - 2 * margin))}px`;
      menu.style.left = `${Math.min(r.right + 8, vw - menu.offsetWidth - margin)}px`;
      menu.style.top = '0px';
      const h = menu.offsetHeight;
      // Open downwards from the button; when it does not fit, slide it up just enough (never above the window)
      let top = r.top;
      if (top + h > vh - margin) top = vh - margin - h;
      menu.style.top = `${Math.max(margin, top)}px`;
    }

    closeFlyout(exceptId = null) {
      document.querySelectorAll('.studio-tool-flyout-wrap.open').forEach(wrap => {
        if (!exceptId || wrap.id !== exceptId) {
          wrap.classList.remove('open');
          const m = this.flyoutMenuOf(wrap);
          if (m) m.classList.remove('open');
        }
      });
    }

    // The starred tools sit in their own ★ menu in the left toolbar (they used to float over the chart)
    renderFavoritesBar() {
      const bar = document.getElementById('studio-fav-tools-bar');
      const wrap = document.getElementById('wrap-tool-fav-menu');
      if (!bar) return;
      const favTools = [];
      const seen = new Set();
      document.querySelectorAll('.flyout-item[data-tool]').forEach(fi => {
        const key = fi.getAttribute('data-tool');
        if (key && !seen.has(key) && fi.querySelector('.flyout-star.active')) {
          seen.add(key);
          favTools.push(key);
        }
      });
      bar.innerHTML = '';
      if (wrap) wrap.style.display = favTools.length ? '' : 'none';
      if (!favTools.length) return;
      const title = document.createElement('div');
      title.className = 'flyout-section-title';
      title.textContent = 'FAVOURITES';
      bar.appendChild(title);
      favTools.forEach(key => {
        const spec = TOOL_SPECS[key];
        if (!spec) return;
        // No data-tool attribute: the menus' handlers and the favourites scan only look at the real menu rows
        const row = document.createElement('div');
        row.className = `flyout-item fav-tool-pill${this.activeTool === key ? ' active' : ''}`;
        row.dataset.favTool = key;
        row.title = spec.shortcut ? `${spec.name} (${spec.shortcut})` : spec.name;
        const iconSpan = document.createElement('span');
        iconSpan.className = 'flyout-icon';
        iconSpan.textContent = spec.icon || '•';
        const lblSpan = document.createElement('span');
        lblSpan.className = 'flyout-label';
        lblSpan.textContent = spec.name.replace(/\s*\(.*?\)/g, '');
        row.appendChild(iconSpan);
        row.appendChild(lblSpan);
        if (spec.shortcut) {
          const sc = document.createElement('span');
          sc.className = 'flyout-shortcut';
          sc.textContent = spec.shortcut;
          row.appendChild(sc);
        }
        row.addEventListener('click', (e) => {
          e.stopPropagation();
          this.setTool(key);
          this.closeFlyout();
        });
        bar.appendChild(row);
      });
      if (wrap && !wrap._favBound) {
        wrap._favBound = true;
        const btn = document.getElementById('btn-tool-fav');
        if (btn) {
          btn.addEventListener('click', (e) => {
            e.stopPropagation();
            const willOpen = !wrap.classList.contains('open');
            this.closeFlyout();
            if (willOpen) {
              wrap.classList.add('open');
              this.positionFlyoutMenu(wrap);
            }
          });
        }
      }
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

      const xIdx = this.pointIdx(point, chart);
      const px = this.xOfIdx(xIdx, chart);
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
        const spec = TOOL_SPECS[toolKey];
        if (spec.group && this.activeGroupTools) {
          this.activeGroupTools[spec.group] = toolKey;
        }
        // Update the active icon/title in the matching flyout button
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

      // Update UI active buttons & favorites pills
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
      if (!spec) return;
      const groupCfg = FLYOUT_GROUPS.find(g => g.group === spec.group);
      if (groupCfg) {
        const btn = document.getElementById(groupCfg.btnId);
        if (btn) btn.title = `${spec.name} (${spec.category}) — click to open tool menu`;
        const wrap = document.getElementById(groupCfg.wrapId);
        if (wrap) {
          wrap.querySelectorAll('.flyout-item[data-tool]').forEach(fi => {
            fi.classList.toggle('active', fi.getAttribute('data-tool') === toolKey);
          });
        }
      }
    }

    updateToolbarActiveButtons() {
      const spec = TOOL_SPECS[this.activeTool];
      const activeGroup = spec ? spec.group : null;
      document.querySelectorAll('.studio-draw-btn').forEach(btn => {
        const t = btn.getAttribute('data-tool');
        const btnGroup = btn.getAttribute('data-tool-group');
        if (btnGroup) {
          btn.classList.toggle('active', this.activeTool !== 'cursor' && activeGroup === btnGroup && !(this.activeTool === 'hline' && btn.id !== 'btn-tool-hline' && activeGroup === 'lines' ? false : false));
        } else if (t) {
          btn.classList.toggle('active', this.activeTool === t);
        }
      });
      if (this.activeTool === 'hline') {
        document.getElementById('btn-tool-hline')?.classList.add('active');
      }
      document.querySelectorAll('#studio-fav-tools-bar .fav-tool-pill').forEach(pill => {
        pill.classList.toggle('active', pill.dataset.favTool === this.activeTool);
      });
    }

    switchAsset(newAssetId) {
      if (!newAssetId) return;
      // Save current drawings for old asset
      this.saveDrawings(this.currentAsset);
      if (newAssetId !== this.currentAsset) {
        this.undoStack = [];
        this.redoStack = [];
      }
      this.currentAsset = newAssetId;
      this.creationPoints = [];
      this.selectedDrawingId = null;
      this.hideContextBar();
      this.loadDrawings(newAssetId);
      this.refreshDrawingsState(false);
      this.redraw();
    }

    snapshotDrawings() {
      return JSON.stringify(this.drawings);
    }

    pushUndo(snapshot) {
      this.undoStack.push(snapshot !== undefined ? snapshot : this.snapshotDrawings());
      if (this.undoStack.length > 50) this.undoStack.shift();
      this.redoStack = [];
      this.updateUndoRedoButtons();
    }

    updateUndoRedoButtons() {
      const u = document.getElementById('btn-tool-undo');
      const r = document.getElementById('btn-tool-redo');
      if (u) u.disabled = this.undoStack.length === 0;
      if (r) r.disabled = this.redoStack.length === 0;
    }

    refreshDrawingsState(save = true) {
      if (save) this.saveDrawings(this.currentAsset);
      const badge = document.getElementById('object-tree-count');
      if (badge) {
        const count = this.drawings.length;
        badge.textContent = String(count);
        badge.style.display = count > 0 ? 'flex' : 'none';
      }
      this.updateUndoRedoButtons();
      this.refreshObjectTreeIfOpen();
    }

    undo() {
      if (!this.undoStack.length) {
        if (window.showToast) window.showToast('Nothing to undo', 'info');
        return;
      }
      const currentSnap = this.snapshotDrawings();
      try {
        const prev = JSON.parse(this.undoStack.pop()) || [];
        this.redoStack.push(currentSnap);
        if (this.redoStack.length > 50) this.redoStack.shift();
        this.drawings = prev;
      } catch (err) {
        return;
      }
      this.selectedDrawingId = null;
      this.creationPoints = [];
      this.hideContextBar();
      this.refreshDrawingsState(true);
      this.redraw();
      if (window.showToast) window.showToast('Undone', 'info');
    }

    redo() {
      if (!this.redoStack.length) {
        if (window.showToast) window.showToast('Nothing to redo', 'info');
        return;
      }
      const currentSnap = this.snapshotDrawings();
      try {
        const next = JSON.parse(this.redoStack.pop()) || [];
        this.undoStack.push(currentSnap);
        if (this.undoStack.length > 50) this.undoStack.shift();
        this.drawings = next;
      } catch (err) {
        return;
      }
      this.selectedDrawingId = null;
      this.creationPoints = [];
      this.hideContextBar();
      this.refreshDrawingsState(true);
      this.redraw();
      if (window.showToast) window.showToast('Redone', 'info');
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
      this.refreshDrawingsState(true);
      this.redraw();
      if (window.showToast) window.showToast(`Cleared all drawings for ${this.currentAsset} (Ctrl+Z to undo)`, 'info');
    }

    deleteSelectedDrawing() {
      if (!this.selectedDrawingId) return;
      const idx = this.drawings.findIndex(d => d.id === this.selectedDrawingId);
      if (idx !== -1) {
        if (this.drawings[idx].locked) {
          if (window.showToast) window.showToast('Drawing is locked — unlock it first', 'info');
          return;
        }
        this.pushUndo();
        this.drawings.splice(idx, 1);
        this.selectedDrawingId = null;
        this.hideContextBar();
        this.refreshDrawingsState(true);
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
        this.resetView();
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
      this.closeFlyout();
      const pt = this.getRelativePointer(e);
      this.mousePixel = pt;

      const chart = this.getChart();
      if (!chart) return;

      // 1. If currently dragging a handle or clicking an existing handle
      if (this.selectedDrawingId && !this.lockDrawings) {
        const selDrawing = this.drawings.find(d => d.id === this.selectedDrawingId);
        if (selDrawing && !selDrawing.locked) {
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
          this.refreshObjectTreeIfOpen();
          if (!this.lockDrawings && !hit.locked) {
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
          this.refreshObjectTreeIfOpen();
        }

        // Start Panning
        const total = chart.data.labels ? chart.data.labels.length : 0;
        if (total > 0) {
          this.isPanning = true;
          this.panStartPt = pt;
          const view = this.viewRange(chart);
          this.panStartMin = view.min;
          this.panStartMax = view.max;
          try { this.canvas.setPointerCapture(e.pointerId); } catch (err) {}
          this.canvas.style.cursor = 'grabbing';
          this.redraw();
        }
        return;
      }

      // 3. In Drawing Tool Mode -> Add Point (Shift snaps the segment from the previous point to 45°)
      const prevPt = this.creationPoints[this.creationPoints.length - 1];
      const placePx = (e.shiftKey && prevPt) ? this.shiftSnap(pt, prevPt, chart) : pt;
      const dataPoint = this.pixelToData(placePx.x, placePx.y, chart, !(e.shiftKey && prevPt));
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
        this.refreshDrawingsState(true);

        this.creationPoints = [];
        this.tempHoverPoint = null;

        if (!this.stayInDrawMode) {
          this.setTool('cursor');
        }
        // Select after setTool (which clears the selection): the context bar's colour / delete act on the selection
        this.selectedDrawingId = newDrawing.id;

        this.showContextBar(newDrawing, pt);
        this.refreshObjectTreeIfOpen();
        this.redraw();
        if (newDrawing.type === 'text_note') {
          const ti = document.querySelector('#studio-drawing-context-bar .ctx-text-input');
          if (ti) { ti.focus(); ti.select(); }
        }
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
        if (selDrawing && !selDrawing.locked && selDrawing.points[this.activeHandleIndex]) {
          // Shift: snap to 45° from the neighbouring anchor
          const hi = this.activeHandleIndex;
          const other = e.shiftKey ? selDrawing.points[hi > 0 ? hi - 1 : 1] : null;
          const dragPx = other ? this.shiftSnap(pt, other, chart) : pt;
          const dataPt = this.pixelToData(dragPx.x, dragPx.y, chart, !other);
          selDrawing.points[this.activeHandleIndex] = dataPt;
          this.constrainDrawing(selDrawing, this.activeHandleIndex, chart);
          this.redraw();
          return;
        }
      }

      // Moving a whole drawing: shift every anchor by the same bars and price as the pointer
      if (this.isDraggingBody && this.selectedDrawingId && !this.lockDrawings) {
        const selDrawing = this.drawings.find(d => d.id === this.selectedDrawingId);
        if (selDrawing && !selDrawing.locked && this.bodyDragStart && this.bodyDragOrig) {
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
            // A point off the loaded window (or between bars) keeps a date, moved by the same number of bars
            const idx = this.pointIdx(p, chart) + dIdx;
            if (dIdx === 0) return { date: p.date, timeIndex: idx, price: p.price + dPrice };
            return { date: this.idxDate(idx, labels) || p.date, timeIndex: idx, price: p.price + dPrice };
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
          this._lastPanPt = pt;

          // Clamp; past the first loaded bar, load more history and keep going. Past the last bar there is empty space
          // (up to maxViewEnd), as in TradingView.
          if (newMin < 0) {
            this.requestMoreHistory(chart, newMin, newMax);
            newMin = 0;
            newMax = newMin + windowSize;
          }
          const maxEnd = this.maxViewEnd(totalBars, windowSize);
          if (newMax > maxEnd) {
            newMax = maxEnd;
            newMin = Math.max(0, newMax - windowSize);
          }

          this.applyZoomPan(newMin, newMax);
        }
        return;
      }

      // Active Tool drawing preview (a one-click tool previews before its click)
      if (this.activeTool !== 'cursor' && (this.creationPoints.length > 0 || TOOL_SPECS[this.activeTool]?.points === 1)) {
        const prevPt = this.creationPoints[this.creationPoints.length - 1];
        const hoverPx = (e.shiftKey && prevPt) ? this.shiftSnap(pt, prevPt, chart) : pt;
        this.tempHoverPoint = this.pixelToData(hoverPx.x, hoverPx.y, chart, !(e.shiftKey && prevPt));
        this.redraw();
        return;
      }

      // Cursor hover feedback & dynamic crosshair / OHLC update
      if (this.activeTool === 'cursor') {
        if (this.selectedDrawingId) {
          const selDrawing = this.drawings.find(d => d.id === this.selectedDrawingId);
          if (selDrawing && !selDrawing.locked && this.hitTestHandles(selDrawing, pt, chart) !== -1) {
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
        this.refreshDrawingsState(true);
        this.redraw();
      }
      if (this.isDraggingBody) {
        this.isDraggingBody = false;
        try { this.canvas.releasePointerCapture(e.pointerId); } catch (err) {}
        if (this.bodyDragMoved) {
          if (this.pendingUndo !== null) this.pushUndo(this.pendingUndo);
          this.refreshDrawingsState(true);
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

    constrainDrawing(drawing, handleIdx, chart) {
      if (!drawing) return;
      if (drawing.type === 'gann_square_fixed') {
        this.constrainFixedSquare(drawing, chart);
        return;
      }
      if ((drawing.type === 'long_position' || drawing.type === 'short_position') && drawing.points?.length >= 3) {
        const [entry, tp, sl] = drawing.points;
        if (handleIdx === 1) {
          sl.date = tp.date;
          sl.timeIndex = tp.timeIndex;
        } else if (handleIdx === 2) {
          tp.date = sl.date;
          tp.timeIndex = sl.timeIndex;
        }
        if (drawing.type === 'long_position') {
          if (handleIdx === 1) tp.price = Math.max(entry.price, tp.price);
          else if (handleIdx === 2) sl.price = Math.min(entry.price, sl.price);
          else if (handleIdx === 0) entry.price = Math.min(tp.price, Math.max(sl.price, entry.price));
        } else {
          if (handleIdx === 1) tp.price = Math.min(entry.price, tp.price);
          else if (handleIdx === 2) sl.price = Math.max(entry.price, sl.price);
          else if (handleIdx === 0) entry.price = Math.max(tp.price, Math.min(sl.price, entry.price));
        }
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

      const view = this.viewRange(chart);
      const currentMin = view.min;
      const currentMax = view.max;
      const currentWindow = Math.max(5, currentMax - currentMin);

      // If Shift key held, or deltaX is dominant: PAN horizontally
      if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
        const delta = Math.sign(e.deltaX || e.deltaY);
        const shiftBars = Math.max(1, Math.round(currentWindow * 0.08)) * delta;
        let newMin = currentMin + shiftBars;
        let newMax = currentMax + shiftBars;
        if (newMin < 0) {
          this.requestMoreHistory(chart, newMin, newMax);
          newMin = 0;
          newMax = newMin + currentWindow;
        }
        const maxEnd = this.maxViewEnd(totalBars, currentWindow);
        if (newMax > maxEnd) {
          newMax = maxEnd;
          newMin = Math.max(0, newMax - currentWindow);
        }
        this.applyZoomPan(newMin, newMax);
        return;
      }

      // Normal wheel: ZOOM
      const mouseRatio = Math.max(0, Math.min(1, (pt.x - chartArea.left) / chartArea.width));
      const zoomFactor = e.deltaY < 0 ? 0.82 : 1.22;
      const wantWindow = Math.max(6, Math.round(currentWindow * zoomFactor));
      const focusBar = currentMin + (currentWindow * mouseRatio);
      // Zooming out past the loaded bars loads more history, then shows the wider view
      if (zoomFactor > 1 && Math.round(focusBar - (wantWindow * mouseRatio)) < 0) {
        const wMin = Math.round(focusBar - (wantWindow * mouseRatio));
        this.requestMoreHistory(chart, wMin, wMin + wantWindow);
      }

      let newWindow = Math.min(totalBars, wantWindow);

      if (newWindow >= totalBars) {
        this.applyZoomPan(null, null);
        return;
      }

      let newMin = Math.round(focusBar - (newWindow * mouseRatio));
      let newMax = newMin + newWindow;
      const maxEnd = this.maxViewEnd(totalBars, newWindow);

      if (newMin < 0) {
        newMin = 0;
        newMax = Math.min(maxEnd, newMin + newWindow);
      }
      if (newMax > maxEnd) {
        newMax = maxEnd;
        newMin = Math.max(0, newMax - newWindow);
      }

      this.applyZoomPan(newMin, newMax);
    }

    // The bars in view as drawn: the axis min / max when zoomed, else the scale's own range (the whole-window view
    // ends a few empty bars after the last one, so the last bar is not used).
    viewRange(chart) {
      const o = (chart && chart.options && chart.options.scales && chart.options.scales.x) || {};
      const s = chart && chart.scales ? chart.scales.x : null;
      const n = chart && chart.data && chart.data.labels ? chart.data.labels.length : 0;
      const set = (v) => v !== undefined && v !== null && Number.isFinite(Number(v));
      const min = set(o.min) ? Number(o.min) : (s && Number.isFinite(s.min) ? s.min : 0);
      const max = set(o.max) ? Number(o.max) : (s && Number.isFinite(s.max) ? s.max : Math.max(0, n - 1));
      return { min, max };
    }

    // The last bar number a view of windowBars may end on: empty space after the last bar, as in TradingView
    maxViewEnd(totalBars, windowBars) {
      if (typeof window.studioMaxViewEnd === 'function') return window.studioMaxViewEnd(totalBars, windowBars);
      return Math.max(0, totalBars - 1);
    }

    // A pan / zoom asked for bars before the first loaded one (wantMin < 0): load a longer horizon, then show the view
    // that was asked for. The old and new windows end on the same bar, so a bar number moves by the bars added.
    // Calls while a load is running only update the wanted view.
    requestMoreHistory(chart, wantMin, wantMax) {
      if (typeof window.studioExtendHistory !== 'function') return;
      this._wantView = { min: wantMin, max: wantMax };
      if (this._extending) return;
      const oldLen = (chart.data?.labels || []).length;
      this._extending = true;
      Promise.resolve(window.studioExtendHistory()).then((ok) => {
        const c = this.getChart();
        if (!ok || !c || !this._wantView) return;
        const n = (c.data?.labels || []).length;
        const delta = n - oldLen;
        const span = Math.max(5, this._wantView.max - this._wantView.min);
        let min = Math.round(this._wantView.min + delta);
        let max = Math.round(this._wantView.max + delta);
        const maxEnd = this.maxViewEnd(n, span);
        if (min < 0) { min = 0; max = Math.min(maxEnd, span); }
        if (max > maxEnd) { max = maxEnd; min = Math.max(0, max - span); }
        if (min === 0 && max >= n - 1) this.applyZoomPan(null, null);
        else this.applyZoomPan(min, max);
        if (this.isPanning && this._lastPanPt) {
          this.panStartPt = this._lastPanPt;
          this.panStartMin = min;
          this.panStartMax = max;
        }
      }).catch((err) => console.warn('Loading more history failed:', err))
        .finally(() => { this._extending = false; this._wantView = null; });
    }

    // resetY: also put the price axis back on auto (reset view); otherwise a price range set by hand is kept.
    applyZoomPan(min, max, resetY) {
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
        window.studioFitPriceAxis(chart, min, max, !!resetY);
        if (resetY && typeof window.studioSyncAutoScaleButton === 'function') window.studioSyncAutoScaleButton();
      }
      chart.update('none');
      if (typeof window.studioSyncYRangeInputs === 'function') window.studioSyncYRangeInputs();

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

    // Reset view (button, double-click): back to the chosen horizon, whole window, price axis on Auto
    resetView() {
      const done = () => { if (window.showToast) window.showToast('Reset view: chosen horizon, Auto price scale', 'info'); };
      if (typeof window.studioResetView === 'function') {
        Promise.resolve(window.studioResetView()).then(done).catch((err) => console.warn('Reset view failed:', err));
      } else {
        this.applyZoomPan(null, null, true);
        done();
      }
    }

    // Shown when zoomed / panned, when scrolling back loaded more history than the chosen horizon, or when the price
    // axis was set by hand
    updateResetZoomButton(isZoomed) {
      const btn = document.getElementById('studio-zoom-reset-btn');
      if (btn) {
        const changed = typeof window.studioViewIsChanged === 'function' && window.studioViewIsChanged();
        btn.classList.toggle('visible', !!isZoomed || changed);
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
        if (d.hidden) continue;
        if (this.isPointNearDrawing(d, pt, chart)) {
          return d;
        }
      }
      return null;
    }

    isPointNearDrawing(drawing, pt, chart) {
      if (drawing.hidden) return false;
      if (drawing.type === 'hline') {
        const p = drawing.points[0] ? this.dataToPixel(drawing.points[0], chart) : null;
        const area = chart.chartArea;
        return !!(p && p.valid && area && pt.x >= area.left && pt.x <= area.right && Math.abs(pt.y - p.y) < 6);
      }
      const points = drawing.points.map(p => this.dataToPixel(p, chart)).filter(p => p.valid);
      for (const p of points) {
        if (Math.hypot(p.x - pt.x, p.y - pt.y) < 8) return true;
      }

      // Near an anchor-to-anchor guide
      for (let i = 0; i < points.length - 1; i++) {
        if (this.distToSegment(pt, points[i], points[i + 1]) < 7) return true;
      }

      // Anything the tool drew on the last frame: its level lines, rays, arcs, curves, and shaded zones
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
    // Floating bar for the selected drawing: colour, line width, line style, inline text, lock,
    // tool-specific switches (levels, extend, prices, fill, reverse, midline, bands, stdDev, snapSignal), clone and delete.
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
        if (this.lockDrawings || drawing.locked) return;
        this.pushUndo();
        fn();
        this.refreshDrawingsState(true);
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
        if (this.lockDrawings || drawing.locked) return;
        if (!colourUndo) { this.pushUndo(); colourUndo = true; }
        drawing.color = e.target.value;
        this.refreshDrawingsState(true);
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

      const STYLE_LABEL = { solid: '───', dashed: '---', dotted: '···' };
      const curStyle = drawing.lineStyle || 'solid';
      const styleBtn = make('button', `ctx-btn ctx-opt${curStyle !== 'solid' ? ' on' : ''}`, STYLE_LABEL[curStyle] || '───', 'Line style: solid / dashed / dotted');
      styleBtn.type = 'button';
      styleBtn.onclick = () => act(() => {
        const order = ['solid', 'dashed', 'dotted'];
        drawing.lineStyle = order[(order.indexOf(curStyle) + 1) % order.length];
      });
      bar.appendChild(styleBtn);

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
        midline: ['┄ Mid', 'Show 50% equilibrium midline'],
        bands: ['±σ Bands', 'Show ±1σ and ±2σ standard deviation bands'],
      };
      (TOOL_FEATURES[drawing.type] || []).forEach(f => {
        let el;
        if (f === 'levels') {
          el = make('button', 'ctx-btn ctx-opt', '⚙ Levels', 'Edit, add or switch off levels; save as the default');
          el.type = 'button';
          el.onclick = () => this.toggleLevelsPanel(drawing);
        } else if (f === 'extend') {
          const cur = opts.extend || 'none';
          el = make('button', `ctx-btn ctx-opt${cur !== 'none' ? ' on' : ''}`, EXT_LABEL[cur] || 'No ext', 'Extend lines: none / right / left / both');
          el.type = 'button';
          const order = ['none', 'right', 'left', 'both'];
          el.onclick = () => setOpt('extend', order[(order.indexOf(cur) + 1) % order.length]);
        } else if (f === 'stdDev') {
          const curSd = Number(opts.stdDev) || 2;
          el = make('button', 'ctx-btn ctx-opt on', `±${curSd}σ`, 'Cycle regression channel band width (1.5σ / 2σ / 2.5σ / 3σ)');
          el.type = 'button';
          const steps = [1.5, 2, 2.5, 3];
          el.onclick = () => setOpt('stdDev', steps[(steps.indexOf(curSd) + 1) % steps.length] || 2);
        } else if (f === 'snapSignal') {
          el = make('button', 'ctx-btn ctx-opt', '🎯 Snap Signal', 'Align Entry, TP, and SL to the active 21-day forecast signal');
          el.type = 'button';
          el.onclick = () => this.snapPositionToSignal(drawing);
        } else if (f === 'bins') {
          const curBins = Number(opts.bins) || 20;
          el = make('button', 'ctx-btn ctx-opt on', `${curBins} bins`, 'Cycle Fixed Range Volume Profile bin count (20 / 32 / 48 / 12)');
          el.type = 'button';
          const steps = [20, 32, 48, 12];
          el.onclick = () => {
            const idx = steps.indexOf(curBins);
            const nextBins = steps[(idx === -1 ? 0 : idx + 1) % steps.length] || 20;
            setOpt('bins', nextBins);
          };
        } else if (f === 'alert') {
          el = make('button', 'ctx-btn ctx-opt', '🔔 Alert', 'Create a price alert at this drawing level');
          el.type = 'button';
          el.onclick = () => {
            const p0Price = drawing.points?.[0]?.price;
            if (typeof window.openStudioPriceAlertModal === 'function') {
              window.openStudioPriceAlertModal(p0Price, this.currentAsset, drawing.type);
            } else if (window.showToast) {
              window.showToast('Price Alerts module is not loaded yet — check 🔔 Alerts in the header.', 'info');
            }
          };
        } else if (f === 'text') {
          const inp = document.createElement('input');
          inp.type = 'text';
          inp.className = 'ctx-text-input';
          inp.placeholder = 'Label / note...';
          inp.value = drawing.text || '';
          inp.disabled = !!(this.lockDrawings || drawing.locked);
          let textUndo = false;
          inp.addEventListener('input', (e) => {
            if (this.lockDrawings || drawing.locked) return;
            if (!textUndo) { this.pushUndo(); textUndo = true; }
            drawing.text = e.target.value;
            this.refreshDrawingsState(true);
            this.redraw();
          });
          inp.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' || e.key === 'Escape') {
              inp.blur();
            }
          });
          el = inp;
        } else if (TOGGLES[f]) {
          el = make('button', `ctx-btn ctx-opt${opts[f] ? ' on' : ''}`, TOGGLES[f][0], TOGGLES[f][1]);
          el.type = 'button';
          el.onclick = () => setOpt(f, !opts[f]);
        }
        if (el) bar.appendChild(el);
      });

      bar.appendChild(make('div', 'ctx-divider'));
      const lockBtn = make('button', `ctx-btn ctx-opt${drawing.locked ? ' on' : ''}`, drawing.locked ? '🔒' : '🔓', drawing.locked ? 'Unlock this drawing' : 'Lock this drawing');
      lockBtn.type = 'button';
      lockBtn.onclick = () => {
        if (this.lockDrawings) return;
        this.pushUndo();
        drawing.locked = !drawing.locked;
        this.refreshDrawingsState(true);
        this.redraw();
        this.showContextBar(drawing);
      };
      bar.appendChild(lockBtn);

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
      copy.locked = false;
      delete copy.isSignalPosition;
      copy.points = copy.points.map(p => {
        const idx = Math.max(0, Math.min(labels.length - 1, this.pointIdx(p, chart) + 5));
        return { date: labels[idx] || '', timeIndex: idx, price: p.price };
      });
      this.drawings.push(copy);
      this.selectedDrawingId = copy.id;
      this.refreshDrawingsState(true);
      this.redraw();
      this.showContextBar(copy);
      if (window.showToast) window.showToast(`Cloned ${copy.name || 'drawing'}`, 'info');
    }

    // -------------------------------------------------------------
    // OBJECT TREE PANEL (Per-Drawing Layers Manager)
    // -------------------------------------------------------------
    toggleObjectTree() {
      const open = document.getElementById('studio-object-tree-panel');
      if (open) {
        this.hideObjectTree();
      } else {
        this.showObjectTree();
      }
    }

    hideObjectTree() {
      const open = document.getElementById('studio-object-tree-panel');
      if (open) open.remove();
      document.getElementById('btn-tool-object-tree')?.classList.remove('active');
    }

    refreshObjectTreeIfOpen() {
      if (document.getElementById('studio-object-tree-panel')) {
        this.showObjectTree();
      }
    }

    showObjectTree() {
      const host = this.canvas?.parentElement;
      if (!host) return;
      const existing = document.getElementById('studio-object-tree-panel');
      if (existing) existing.remove();
      document.getElementById('btn-tool-object-tree')?.classList.add('active');

      const make = (tag, cls, text, title) => {
        const n = document.createElement(tag);
        if (cls) n.className = cls;
        if (text !== undefined) n.textContent = text;
        if (title) n.title = title;
        return n;
      };

      const panel = make('div', 'studio-object-tree-panel');
      panel.id = 'studio-object-tree-panel';

      const head = make('div', 'ot-head');
      head.appendChild(make('span', '', `Object Tree (${this.drawings.length}) · ${this.currentAsset}`));
      const closeBtn = make('button', 'lvl-btn', '✕', 'Close Object Tree (Esc)');
      closeBtn.type = 'button';
      closeBtn.onclick = () => this.hideObjectTree();
      head.appendChild(closeBtn);
      panel.appendChild(head);

      const list = make('div', 'ot-list');
      if (this.drawings.length === 0) {
        list.appendChild(make('div', 'ot-empty', 'No drawings on this chart yet. Pick any tool on the left or click Plot R:R.'));
      } else {
        for (let i = this.drawings.length - 1; i >= 0; i--) {
          const d = this.drawings[i];
          const spec = TOOL_SPECS[d.type] || {};
          const row = make('div', `ot-row${d.id === this.selectedDrawingId ? ' active' : ''}${d.hidden ? ' is-hidden' : ''}`);

          const main = make('div', 'ot-main');
          const ico = make('span', 'ot-icon', spec.icon || '✎');
          ico.style.color = d.color || '#38BDF8';
          const info = make('div', 'ot-info');
          const title = d.text ? `${d.name || spec.name}: ${d.text}` : (d.name || spec.name || d.type);
          info.appendChild(make('span', 'ot-name', title));
          const p0 = d.points?.[0];
          const sub = p0 ? `${p0.date || ''} @ ${this.axisPriceText(p0.price)}` : '';
          info.appendChild(make('span', 'ot-sub', sub));
          main.appendChild(ico);
          main.appendChild(info);
          main.onclick = () => {
            if (d.hidden) {
              this.pushUndo();
              d.hidden = false;
            }
            if (this.activeTool !== 'cursor') this.setTool('cursor');
            this.selectedDrawingId = d.id;
            this.refreshDrawingsState(true);
            this.redraw();
            this.showContextBar(d);
            this.showObjectTree();
          };

          const actions = make('div', 'ot-actions');
          const eyeBtn = make('button', `ot-act-btn${d.hidden ? ' off' : ''}`, d.hidden ? '🚫' : '👁', d.hidden ? 'Show drawing' : 'Hide drawing');
          eyeBtn.type = 'button';
          eyeBtn.onclick = (e) => {
            e.stopPropagation();
            this.pushUndo();
            d.hidden = !d.hidden;
            if (d.hidden && this.selectedDrawingId === d.id) {
              this.selectedDrawingId = null;
              this.hideContextBar();
            }
            this.refreshDrawingsState(true);
            this.redraw();
          };

          const lockBtn = make('button', `ot-act-btn${d.locked ? ' on' : ''}`, d.locked ? '🔒' : '🔓', d.locked ? 'Unlock drawing' : 'Lock drawing');
          lockBtn.type = 'button';
          lockBtn.onclick = (e) => {
            e.stopPropagation();
            this.pushUndo();
            d.locked = !d.locked;
            this.refreshDrawingsState(true);
            this.redraw();
            if (this.selectedDrawingId === d.id) this.showContextBar(d);
          };

          const delBtn = make('button', 'ot-act-btn del', '🗑', 'Delete drawing');
          delBtn.type = 'button';
          delBtn.onclick = (e) => {
            e.stopPropagation();
            if (d.locked || this.lockDrawings) {
              if (window.showToast) window.showToast('Drawing is locked — unlock it first', 'info');
              return;
            }
            this.pushUndo();
            const pos = this.drawings.findIndex(x => x.id === d.id);
            if (pos !== -1) this.drawings.splice(pos, 1);
            if (this.selectedDrawingId === d.id) {
              this.selectedDrawingId = null;
              this.hideContextBar();
            }
            this.refreshDrawingsState(true);
            this.redraw();
          };

          actions.appendChild(eyeBtn);
          actions.appendChild(lockBtn);
          actions.appendChild(delBtn);
          row.appendChild(main);
          row.appendChild(actions);
          list.appendChild(row);
        }
      }
      panel.appendChild(list);

      const foot = make('div', 'ot-foot');
      const plotBtn = make('button', 'lvl-btn', '🎯 Plot Signal R:R', 'Plot active signal Entry / TP / SL box on chart');
      plotBtn.type = 'button';
      plotBtn.onclick = () => this.plotSignalPositionOnChart();
      const clearBtn = make('button', 'lvl-btn', '🗑 Clear All', 'Remove all drawings on this chart');
      clearBtn.type = 'button';
      clearBtn.onclick = () => this.clearDrawings();
      foot.appendChild(plotBtn);
      foot.appendChild(clearBtn);
      panel.appendChild(foot);

      host.appendChild(panel);
    }

    // -------------------------------------------------------------
    // SIGNAL R:R POSITION HELPER (Entry / TP / SL on Chart)
    // -------------------------------------------------------------
    getSignalPositionSpec(chart) {
      const data = window.StudioState?.data;
      const fwd = data?.forecast;
      if (!fwd) return { error: 'No forecast data loaded for this asset yet.' };
      const dir = String(fwd.direction || 'NEUTRAL').toUpperCase();
      if (dir !== 'LONG' && dir !== 'SHORT') {
        return { error: `Signal is ${dir} — no active TP/SL box to plot. Use the Position tool to draw manually.` };
      }
      const num = (v) => (v !== null && v !== undefined && Number.isFinite(Number(v)) && Number(v) > 0) ? Number(v) : null;
      const entry = num(fwd.signal_entry_price) || num(fwd.entry_price);
      const tp = num(fwd.take_profit);
      const sl = num(fwd.stop_loss);
      if (!entry || !tp || !sl) {
        return { error: 'Signal is missing Entry, Take-Profit, or Stop-Loss levels.' };
      }

      // Ensure 21-day forecast bars exist on X-axis if currently hidden
      const histLen = data.dates?.length || 0;
      if (chart?.data?.labels && chart.data.labels.length <= histLen && fwd.forward_dates?.length && window.StudioState) {
        const p50Ind = window.StudioState.activeIndicators.find(i => i.id === 'pred_p50');
        if (p50Ind) {
          p50Ind.visible = true;
        } else {
          window.StudioState.activeIndicators.push({
            id: 'pred_p50',
            name: 'Median Target Trajectory (P50)',
            category: 'OmniKNN Projections',
            color: '#00F0FF',
            type: 'forecast',
            visible: true,
            panel: 'overlay',
          });
        }
        if (typeof window.saveActiveIndicatorsToStorage === 'function') window.saveActiveIndicatorsToStorage();
        if (typeof window.renderActiveIndicatorsBar === 'function') window.renderActiveIndicatorsBar();
        if (typeof window.triggerStudioReRender === 'function') window.triggerStudioReRender();
        chart = this.getChart() || chart;
      }

      const labels = chart?.data?.labels || data.dates || [];
      let startIdx = fwd.signal_date ? labels.indexOf(fwd.signal_date) : -1;
      if (startIdx === -1) startIdx = Math.max(0, histLen - 1);
      let endIdx = fwd.exit_date ? labels.indexOf(fwd.exit_date) : -1;
      if (endIdx === -1 || endIdx <= startIdx) {
        endIdx = Math.min(Math.max(labels.length - 1, startIdx + 21), startIdx + 21);
      }
      const startDate = labels[startIdx] || fwd.signal_date || '';
      const endDate = labels[endIdx] || fwd.exit_date || '';
      const toolType = dir === 'LONG' ? 'long_position' : 'short_position';
      return {
        type: toolType,
        dir,
        points: [
          { date: startDate, timeIndex: startIdx, price: entry },
          { date: endDate, timeIndex: endIdx, price: tp },
          { date: endDate, timeIndex: endIdx, price: sl },
        ],
      };
    }

    snapPositionToSignal(drawing) {
      if (!drawing || this.lockDrawings || drawing.locked) return;
      const chart = this.getChart();
      const spec = this.getSignalPositionSpec(chart);
      if (spec.error) {
        if (window.showToast) window.showToast(spec.error, 'info');
        return;
      }
      this.pushUndo();
      drawing.type = spec.type;
      drawing.name = TOOL_SPECS[spec.type]?.name || drawing.name;
      drawing.points = spec.points;
      drawing.isSignalPosition = true;
      this.refreshDrawingsState(true);
      this.redraw();
      this.showContextBar(drawing);
      if (window.showToast) window.showToast(`Snapped to ${this.currentAsset} ${spec.dir} signal TP/SL`, 'success');
    }

    plotSignalPositionOnChart() {
      const chart = this.getChart();
      const spec = this.getSignalPositionSpec(chart);
      if (spec.error) {
        if (window.showToast) window.showToast(spec.error, 'info');
        return;
      }
      let existing = this.drawings.find(d => d.isSignalPosition);
      if (existing) {
        const unchanged = (
          existing.type === spec.type &&
          !existing.hidden &&
          JSON.stringify(existing.points) === JSON.stringify(spec.points)
        );
        if (!unchanged) {
          this.pushUndo();
          existing.type = spec.type;
          existing.name = TOOL_SPECS[spec.type]?.name || existing.name;
          existing.points = spec.points;
          existing.hidden = false;
        }
      } else {
        this.pushUndo();
        existing = this.buildDrawing(spec.type, spec.points, this.getChart() || chart);
        existing.id = 'draw_' + Date.now() + '_' + Math.floor(Math.random() * 1000);
        existing.createdAt = new Date().toISOString();
        existing.isSignalPosition = true;
        this.drawings.push(existing);
      }
      this.refreshDrawingsState(true);
      if (this.activeTool !== 'cursor') this.setTool('cursor');
      this.selectedDrawingId = existing.id;
      this.showContextBar(existing);
      this.refreshObjectTreeIfOpen();
      this.redraw();
      if (window.showToast) window.showToast(`Plotted ${this.currentAsset} ${spec.dir} R:R box on chart`, 'success');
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
        if (d.hidden) continue;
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
      let pts = points;
      if ((type === 'long_position' || type === 'short_position') && points.length === 2) {
        const [p0, p1] = points;
        const labels = chart?.data?.labels || [];
        const i0 = this.pointIdx(p0, chart);
        let i1 = this.pointIdx(p1, chart);
        if (i1 === i0) i1 = Math.min(Math.max(labels.length - 1, i0 + 14), i0 + 14);
        const endDate = labels[i1] || p1.date || '';
        const entryP = Number(p0.price) || 1;
        const rawDelta = Number(p1.price) - entryP;
        const minSpan = Math.max(Math.abs(entryP) * 0.015, 1e-6);
        let tpPrice, slPrice;
        if (type === 'long_position') {
          if (rawDelta >= minSpan * 0.1) {
            tpPrice = Number(p1.price);
            slPrice = Math.max(1e-9, entryP - (tpPrice - entryP) * 0.5);
          } else if (rawDelta <= -minSpan * 0.1) {
            slPrice = Number(p1.price);
            tpPrice = entryP + (entryP - slPrice) * 2.0;
          } else {
            tpPrice = entryP * 1.04;
            slPrice = Math.max(1e-9, entryP * 0.98);
          }
        } else {
          if (rawDelta <= -minSpan * 0.1) {
            tpPrice = Number(p1.price);
            slPrice = entryP + (entryP - tpPrice) * 0.5;
          } else if (rawDelta >= minSpan * 0.1) {
            slPrice = Number(p1.price);
            tpPrice = Math.max(1e-9, entryP - (slPrice - entryP) * 2.0);
          } else {
            tpPrice = Math.max(1e-9, entryP * 0.96);
            slPrice = entryP * 1.02;
          }
        }
        pts = [
          { date: p0.date, timeIndex: i0, price: entryP },
          { date: endDate, timeIndex: i1, price: tpPrice },
          { date: endDate, timeIndex: i1, price: slPrice },
        ];
      }
      const d = {
        type,
        name: spec.name || type,
        points: pts,
        color: type === 'text_note' ? '#FBBF24' : (type === 'anchored_vwap' ? '#FFB300' : (type === 'bars_pattern' ? '#C084FC' : '#38BDF8')),
        lineWidth: 1.5,
      };
      if (type === 'text_note') d.text = 'Price Note';
      if (type === 'callout') d.text = 'Callout';
      if (type === 'text_note' || type === 'callout') d.color = '#FBBF24';
      if (type === 'arrow_up') d.color = '#00E676';
      if (type === 'arrow_down') d.color = '#FF5252';
      if (type === 'flag_mark') d.color = '#F23645';
      if (DEFAULT_LEVELS[type]) d.levels = this.toolLevels({ type }).map(l => ({ ...l }));
      d.opts = this.toolOpts({ type });
      if (type === 'gann_square_fixed') {
        if (!(Number(d.opts.ppb) > 0)) d.opts.ppb = this.defaultPricePerBar();
        this.constrainFixedSquare(d, chart);
      }
      return d;
    }

    applyLineStyle(ctx, drawing) {
      if (drawing?.lineStyle === 'dashed') ctx.setLineDash([7, 4]);
      else if (drawing?.lineStyle === 'dotted') ctx.setLineDash([2, 3]);
      else ctx.setLineDash([]);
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
      this.applyLineStyle(ctx, drawing);
      this._hit = drawing.isPreview ? null : [];
      drawing._axisTags = null;

      switch (drawing.type) {
        // Fibonacci & Gann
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
        case 'pitchfork':
        case 'schiff_pitchfork':
        case 'mod_schiff_pitchfork':
        case 'inside_pitchfork':
          this.drawPitchforkCore(ctx, pts, drawing, chartArea);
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

        // Lines & Channels
        case 'trendline':
          this.drawTrendline(ctx, pts, drawing);
          break;
        case 'ray':
          this.drawRay(ctx, pts, drawing, chartArea);
          break;
        case 'infoline':
          this.drawInfoLine(ctx, pts, drawing, chart);
          break;
        case 'extended_line':
          this.drawExtendedLine(ctx, pts, drawing, chartArea);
          break;
        case 'hline':
          this.drawHorizontalLine(ctx, pts, drawing, chartArea);
          break;
        case 'hray':
          this.drawHorizontalRay(ctx, pts, drawing, chartArea);
          break;
        case 'vline':
          this.drawVerticalLine(ctx, pts, drawing, chartArea, chart);
          break;
        case 'crossline':
          this.drawCrossLine(ctx, pts, drawing, chartArea, chart);
          break;
        case 'parallel_channel':
          this.drawParallelChannel(ctx, pts, drawing, chartArea);
          break;
        case 'regression_trend':
          this.drawRegressionTrend(ctx, pts, drawing, chartArea, chart);
          break;
        case 'flat_top_bottom':
          this.drawFlatTopBottom(ctx, pts, drawing, chartArea);
          break;

        // Position, Volume & Projection
        case 'long_position':
        case 'short_position':
          this.drawPositionBox(ctx, pts, drawing, chartArea, chart, isSelected);
          break;
        case 'anchored_vwap':
          this.drawAnchoredVwap(ctx, pts, drawing, chartArea, chart);
          break;
        case 'fixed_range_vp':
          this.drawFixedRangeVp(ctx, pts, drawing, chartArea, chart);
          break;
        case 'bars_pattern':
          this.drawBarsPattern(ctx, pts, drawing, chartArea, chart);
          break;
        case 'date_price_range':
          this.drawDatePriceRange(ctx, pts, drawing, chart);
          break;

        // Geometric Shapes & Annotations
        case 'rectangle':
          this.drawRectangle(ctx, pts, drawing, chartArea);
          break;
        case 'circle':
          this.drawCircle(ctx, pts, drawing);
          break;
        case 'triangle':
          this.drawTriangle(ctx, pts, drawing);
          break;
        case 'arc_shape':
          this.drawArcShape(ctx, pts, drawing);
          break;
        case 'parallel_path':
          this.drawParallelPath(ctx, pts, drawing);
          break;
        case 'text_note':
          this.drawTextNote(ctx, pts, drawing);
          break;
        case 'price_label':
          this.drawPriceLabel(ctx, pts, drawing, chartArea);
          break;
        case 'arrow_marker':
          this.drawArrowMarker(ctx, pts, drawing);
          break;

        // Chart Patterns & Elliott Wave
        case 'xabcd_pattern':
          this.drawXabcdPattern(ctx, pts, drawing);
          break;
        case 'abcd_pattern':
          this.drawAbcdPattern(ctx, pts, drawing);
          break;
        case 'head_shoulders':
          this.drawHeadShoulders(ctx, pts, drawing, chartArea);
          break;
        case 'three_drives':
          this.drawThreeDrives(ctx, pts, drawing);
          break;
        case 'elliott_impulse':
        case 'elliott_correction':
        case 'elliott_triangle':
          this.drawElliottWave(ctx, pts, drawing);
          break;

        case 'measure':
          this.drawMeasure(ctx, pts, drawing, chart);
          break;

        // 2026-11-24 additions
        case 'trend_angle':
          this.drawTrendAngle(ctx, pts, drawing);
          break;
        case 'disjoint_channel':
          this.drawDisjointChannel(ctx, pts, drawing);
          break;
        case 'price_range':
          this.drawPriceRange(ctx, pts, drawing);
          break;
        case 'date_range':
          this.drawDateRange(ctx, pts, drawing, chart);
          break;
        case 'ellipse':
          this.drawEllipse(ctx, pts, drawing);
          break;
        case 'rotated_rectangle':
          this.drawRotatedRectangle(ctx, pts, drawing);
          break;
        case 'callout':
          this.drawCallout(ctx, pts, drawing);
          break;
        case 'flag_mark':
          this.drawFlagMark(ctx, pts, drawing);
          break;
        case 'arrow_up':
        case 'arrow_down':
          this.drawArrowMark(ctx, pts, drawing, drawing.type === 'arrow_up');
          break;
        case 'cyclic_lines':
          this.drawCyclicLines(ctx, pts, drawing, chartArea, chart);
          break;
        case 'time_cycles':
          this.drawTimeCycles(ctx, pts, drawing, chartArea, chart);
          break;
        case 'sine_line':
          this.drawSineLine(ctx, pts, drawing, chartArea);
          break;
        default:
          this.drawTrendline(ctx, pts, drawing);
          break;
      }

      ctx.restore();
      if (this._hit && drawing.id && this._hitShapes) this._hitShapes.set(drawing.id, this._hit);
      this._hit = null;

      // Right-axis price tags rendered outside chartArea clip
      if ((drawing.type === 'hline' || drawing.type === 'hray' || drawing.type === 'crossline') &&
          pts[0] && pts[0].y >= chartArea.top && pts[0].y <= chartArea.bottom) {
        this.drawAxisTag(pts[0].y, drawing.points[0].price, baseColor, '#0E131F', chartArea);
      }
      if (Array.isArray(drawing._axisTags)) {
        drawing._axisTags.forEach(tag => {
          if (Number.isFinite(tag.y) && tag.y >= chartArea.top && tag.y <= chartArea.bottom) {
            this.drawAxisTag(tag.y, tag.price, tag.bg, tag.fg || '#0E131F', chartArea);
          }
        });
      }

      // Render Handles on top of drawing
      if (isSelected || drawing.isPreview) {
        this.renderHandles(pts, isSelected, drawing.locked);
      }
    }

    renderHandles(pts, isSelected, isLocked = false) {
      const ctx = this.ctx;
      pts.forEach((pt) => {
        ctx.save();
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, 5, 0, Math.PI * 2);
        ctx.fillStyle = isLocked ? '#94A3B8' : (isSelected ? '#00E676' : '#38BDF8');
        ctx.shadowColor = isLocked ? 'rgba(148, 163, 184, 0.5)' : (isSelected ? 'rgba(0, 230, 118, 0.6)' : 'rgba(56, 189, 248, 0.6)');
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
      const at = (point && point.date) ? this.dateIdx(point.date, labels) : null;
      if (at !== null) return at;
      return (point && typeof point.timeIndex === 'number') ? point.timeIndex : 0;
    }

    // Each dated label's bar number and time in ms (cached per labels array)
    labelMs(labels) {
      if (this._labelMs && this._labelMs.labels === labels) return this._labelMs;
      const idx = [];
      const val = [];
      labels.forEach((l, i) => {
        const v = l ? Date.parse(l) : NaN;
        if (Number.isFinite(v)) { idx.push(i); val.push(v); }
      });
      this._labelMs = { labels, idx, val };
      return this._labelMs;
    }

    // The date at a bar position: the bar's own label, else interpolated / extrapolated like dateIdx (YYYY-MM-DD)
    idxDate(idx, labels) {
      if (!labels || !labels.length) return '';
      if (idx === Math.round(idx) && idx >= 0 && idx < labels.length && labels[idx]) return labels[idx];
      const ms = this.labelMs(labels);
      if (ms.val.length < 2) return '';
      const { idx: ix, val } = ms;
      const n = val.length;
      const perBar = (val[n - 1] - val[0]) / Math.max(1, ix[n - 1] - ix[0]);
      let t;
      if (idx <= ix[0]) t = val[0] - (ix[0] - idx) * perBar;
      else if (idx >= ix[n - 1]) t = val[n - 1] + (idx - ix[n - 1]) * perBar;
      else {
        let k = 0;
        while (k < n - 2 && ix[k + 1] <= idx) k++;
        t = val[k] + (val[k + 1] - val[k]) * (idx - ix[k]) / (ix[k + 1] - ix[k]);
      }
      return Number.isFinite(t) ? new Date(t).toISOString().slice(0, 10) : '';
    }

    // The bar position of a date on the loaded chart, by DATE (a drawing keeps its date whatever window, horizon or bar
    // interval is loaded): the exact bar, a fractional position between two bars (a daily date on a 1W / 1M chart), or
    // a position before the first / after the last bar extrapolated at the chart's average bar spacing (a drawing made
    // on 3Y and viewed on 1Y sits off the left edge and comes into view when you pan back). Its stored timeIndex was
    // the bar number on the chart it was drawn on, so it is only used when the date cannot be read. null = no date.
    dateIdx(date, labels) {
      if (!date || !labels || !labels.length) return null;
      const exact = labels.indexOf(date);
      if (exact !== -1) return exact;
      const t = Date.parse(date);
      if (!Number.isFinite(t)) return null;
      const { idx, val } = this.labelMs(labels);
      const n = val.length;
      if (!n) return null;
      if (n === 1) return idx[0];
      const perBar = (val[n - 1] - val[0]) / Math.max(1, idx[n - 1] - idx[0]);
      if (t <= val[0]) return idx[0] - (val[0] - t) / perBar;
      if (t >= val[n - 1]) return idx[n - 1] + (t - val[n - 1]) / perBar;
      let lo = 0;
      let hi = n - 1;
      while (hi - lo > 1) {
        const mid = (lo + hi) >> 1;
        if (val[mid] <= t) lo = mid; else hi = mid;
      }
      return idx[lo] + (idx[hi] - idx[lo]) * (t - val[lo]) / (val[hi] - val[lo]);
    }

    xOfIdx(idx, chart) {
      const labels = chart.data?.labels || [];
      const n = labels.length;
      if (n >= 2 && idx > n - 1) {
        const xLast = chart.scales.x.getPixelForValue(n - 1);
        const step = xLast - chart.scales.x.getPixelForValue(n - 2);
        return xLast + (idx - (n - 1)) * step;
      }
      if (n >= 2 && idx < 0) {
        const x0 = chart.scales.x.getPixelForValue(0);
        const step = chart.scales.x.getPixelForValue(1) - x0;
        return x0 + idx * step;
      }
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
    // SHARED DRAWING HELPERS
    // -------------------------------------------------------------
    drawPillBadge(ctx, text, cx, cy, bgColor = 'rgba(14, 19, 31, 0.90)', borderColor = '#38BDF8', textColor = '#F8FAFC', font = '600 10.5px "JetBrains Mono", monospace') {
      if (!text) return;
      ctx.save();
      ctx.setLineDash([]);
      ctx.font = font;
      const lines = String(text).split('\n');
      const lineH = 15;
      const padX = 8;
      const padY = 5;
      const w = Math.max(...lines.map(l => ctx.measureText(l).width)) + padX * 2;
      const h = lines.length * lineH + padY * 2 - 2;
      const x0 = cx - w / 2;
      const y0 = cy - h / 2;
      ctx.fillStyle = bgColor;
      ctx.fillRect(x0, y0, w, h);
      if (borderColor) {
        ctx.strokeStyle = borderColor;
        ctx.lineWidth = 1;
        ctx.strokeRect(x0, y0, w, h);
      }
      ctx.fillStyle = textColor;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      lines.forEach((ln, idx) => {
        ctx.fillText(ln, cx, y0 + padY + lineH * idx + (lineH - 2) / 2);
      });
      ctx.restore();
      this.hitArea(x0, y0, x0 + w, y0 + h);
    }

    drawSegmentWithText(ctx, e1, e2, drawing, color) {
      ctx.save();
      ctx.strokeStyle = color || drawing.color || '#38BDF8';
      ctx.lineWidth = drawing.lineWidth || 1.75;
      this.applyLineStyle(ctx, drawing);
      this.strokeSeg(ctx, e1.x, e1.y, e2.x, e2.y);
      ctx.restore();
      if (drawing.text) {
        const mx = (e1.x + e2.x) / 2;
        const my = (e1.y + e2.y) / 2 - 12;
        this.levelText(ctx, drawing.text, mx, my, color || drawing.color || '#38BDF8', 'center', 'bottom');
      }
    }

    drawVertexBadges(ctx, pts, labels, color = '#38BDF8', bgColor = 'rgba(14, 19, 31, 0.92)') {
      pts.forEach((p, i) => {
        const lbl = labels[i];
        if (!lbl) return;
        const prev = pts[i - 1];
        const next = pts[i + 1];
        let isPeak = true;
        if (prev && next) isPeak = p.y <= prev.y && p.y <= next.y ? true : (p.y >= prev.y && p.y >= next.y ? false : p.y < prev.y);
        else if (prev) isPeak = p.y <= prev.y;
        else if (next) isPeak = p.y <= next.y;
        const offY = isPeak ? -14 : 14;
        this.drawPillBadge(ctx, lbl, p.x, p.y + offY, bgColor, color, '#F8FAFC', '700 10px "JetBrains Mono", monospace');
      });
    }

    // -------------------------------------------------------------
    // LINES & CHANNELS
    // -------------------------------------------------------------
    drawHorizontalLine(ctx, pts, drawing, chartArea) {
      if (pts.length < 1) return;
      const y = pts[0].y;
      const color = drawing.color || '#38BDF8';
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = drawing.lineWidth || 1.5;
      this.applyLineStyle(ctx, drawing);
      this.strokeSeg(ctx, chartArea.left, y, chartArea.right, y);
      ctx.restore();
      if (drawing.text) {
        this.levelText(ctx, drawing.text, chartArea.left + 10, y - 4, color, 'left', 'bottom');
      }
    }

    drawHorizontalRay(ctx, pts, drawing, chartArea) {
      if (pts.length < 1) return;
      const p = pts[0];
      const color = drawing.color || '#38BDF8';
      const right = Math.max(p.x, chartArea.right);
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = drawing.lineWidth || 1.5;
      this.applyLineStyle(ctx, drawing);
      this.strokeSeg(ctx, p.x, p.y, right, p.y);
      ctx.restore();
      if (drawing.text) {
        this.levelText(ctx, drawing.text, Math.max(p.x, chartArea.left) + 8, p.y - 4, color, 'left', 'bottom');
      }
    }

    drawVerticalLine(ctx, pts, drawing, chartArea, chart) {
      if (pts.length < 1) return;
      const p = pts[0];
      const color = drawing.color || '#38BDF8';
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = drawing.lineWidth || 1.5;
      this.applyLineStyle(ctx, drawing);
      this.strokeSeg(ctx, p.x, chartArea.top, p.x, chartArea.bottom);
      ctx.restore();
      const idx = this.pointIdx(drawing.points[0], chart);
      const dt = this.dateLabel(idx, chart);
      if (dt) this.drawPillBadge(ctx, dt, p.x, chartArea.bottom - 14, 'rgba(14, 19, 31, 0.9)', color, '#E2E8F0', '600 10px "JetBrains Mono", monospace');
      if (drawing.text) {
        this.levelText(ctx, drawing.text, p.x + 5, chartArea.top + 14, color, 'left', 'top');
      }
    }

    drawCrossLine(ctx, pts, drawing, chartArea, chart) {
      if (pts.length < 1) return;
      const p = pts[0];
      const color = drawing.color || '#38BDF8';
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = drawing.lineWidth || 1.25;
      this.applyLineStyle(ctx, drawing);
      this.strokeSeg(ctx, chartArea.left, p.y, chartArea.right, p.y);
      this.strokeSeg(ctx, p.x, chartArea.top, p.x, chartArea.bottom);
      ctx.restore();
      const idx = this.pointIdx(drawing.points[0], chart);
      const dt = this.dateLabel(idx, chart);
      if (dt) this.drawPillBadge(ctx, dt, p.x, chartArea.bottom - 14, 'rgba(14, 19, 31, 0.9)', color, '#E2E8F0', '600 10px "JetBrains Mono", monospace');
      if (drawing.text) {
        this.levelText(ctx, drawing.text, p.x + 6, p.y - 6, color, 'left', 'bottom');
      }
    }

    drawTrendline(ctx, pts, drawing) {
      if (pts.length < 2) return;
      const chart = this.getChart();
      const o = this.toolOpts(drawing);
      const [e1, e2] = (o.extend && o.extend !== 'none' && chart?.chartArea)
        ? this.extendSeg(pts[0], pts[1], o.extend, chart.chartArea)
        : [pts[0], pts[1]];
      this.drawSegmentWithText(ctx, e1, e2, drawing);
    }

    drawRay(ctx, pts, drawing, chartArea) {
      if (pts.length < 2) return;
      const end = this.rayEnd(pts[0].x, pts[0].y, pts[1].x, pts[1].y, chartArea);
      this.drawSegmentWithText(ctx, pts[0], end, drawing);
    }

    drawExtendedLine(ctx, pts, drawing, chartArea) {
      if (pts.length < 2) return;
      const [e1, e2] = this.extendSeg(pts[0], pts[1], 'both', chartArea);
      this.drawSegmentWithText(ctx, e1, e2, drawing);
    }

    drawInfoLine(ctx, pts, drawing, chart) {
      if (pts.length < 2) return;
      const [p1, p2] = pts;
      const color = drawing.color || '#38BDF8';
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = drawing.lineWidth || 1.75;
      this.applyLineStyle(ctx, drawing);
      this.strokeSeg(ctx, p1.x, p1.y, p2.x, p2.y);
      ctx.restore();

      const d1 = drawing.points[0];
      const d2 = drawing.points[1];
      const barDiff = Math.abs(this.pointIdx(d2, chart) - this.pointIdx(d1, chart));
      const priceDiff = (d2.price || 0) - (d1.price || 0);
      const pctDiff = d1.price ? (priceDiff / d1.price) * 100 : 0;
      const deg = (-Math.atan2(p2.y - p1.y, p2.x - p1.x) * 180 / Math.PI).toFixed(1);
      const pxLen = Math.round(Math.hypot(p2.x - p1.x, p2.y - p1.y));
      const diffTxt = window.studioFmtPrice ? window.studioFmtPrice(priceDiff) : priceDiff.toFixed(2);
      const sign = priceDiff >= 0 ? '+' : '';
      const info = `${sign}${diffTxt} (${sign}${pctDiff.toFixed(2)}%)\n${barDiff} bars · ${deg}° · ${pxLen}px`;
      this.drawPillBadge(ctx, info, (p1.x + p2.x) / 2, (p1.y + p2.y) / 2 - 22, 'rgba(14, 19, 31, 0.92)', color, priceDiff >= 0 ? '#00E676' : '#FF5252');
    }

    drawParallelChannel(ctx, pts, drawing, chartArea) {
      const chart = this.getChart();
      const A = this.anchors(drawing, chart);
      if (A.length < 2) return;
      const o = this.toolOpts(drawing);
      const color = drawing.color || '#38BDF8';
      const [a, b] = A;
      const c = A[2];
      if (!c) {
        this.trendGuide(ctx, a, b, drawing);
        return;
      }
      const slope = (b.idx !== a.idx) ? (b.price - a.price) / (b.idx - a.idx) : 0;
      const width = c.price - (a.price + slope * (c.idx - a.idx));

      const line1A = { x: a.x, y: a.y };
      const line1B = { x: b.x, y: b.y };
      const line2A = { x: a.x, y: this.yOfPrice(a.price + width, chart) };
      const line2B = { x: b.x, y: this.yOfPrice(b.price + width, chart) };
      const [e1a, e1b] = this.extendSeg(line1A, line1B, o.extend, chartArea);
      const [e2a, e2b] = this.extendSeg(line2A, line2B, o.extend, chartArea);

      if (o.fill) {
        ctx.save();
        ctx.fillStyle = withAlpha(color, 0.09);
        ctx.beginPath();
        ctx.moveTo(e1a.x, e1a.y);
        ctx.lineTo(e1b.x, e1b.y);
        ctx.lineTo(e2b.x, e2b.y);
        ctx.lineTo(e2a.x, e2a.y);
        ctx.closePath();
        ctx.fill();
        ctx.restore();
      }
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = drawing.lineWidth || 1.5;
      this.applyLineStyle(ctx, drawing);
      this.strokeSeg(ctx, e1a.x, e1a.y, e1b.x, e1b.y);
      this.strokeSeg(ctx, e2a.x, e2a.y, e2b.x, e2b.y);
      if (o.midline) {
        const midA = { x: a.x, y: this.yOfPrice(a.price + 0.5 * width, chart) };
        const midB = { x: b.x, y: this.yOfPrice(b.price + 0.5 * width, chart) };
        const [ema, emb] = this.extendSeg(midA, midB, o.extend, chartArea);
        ctx.setLineDash([5, 4]);
        ctx.strokeStyle = withAlpha(color, 0.7);
        ctx.lineWidth = 1;
        this.strokeSeg(ctx, ema.x, ema.y, emb.x, emb.y);
      }
      ctx.restore();
    }

    drawRegressionTrend(ctx, pts, drawing, chartArea, chart) {
      const A = this.anchors(drawing, chart);
      if (A.length < 2) return;
      const o = this.toolOpts(drawing);
      const color = drawing.color || '#38BDF8';
      const [a, b] = A;
      const startIdx = Math.min(a.idx, b.idx);
      const endIdx = Math.max(a.idx, b.idx);
      const close = window.StudioState?.data?.ohlcv?.close || [];
      const i0 = Math.max(0, Math.round(startIdx));
      const i1 = Math.min(close.length - 1, Math.round(endIdx));

      let slope = 0;
      let intercept = a.price;
      let sigma = Math.abs(b.price - a.price) * 0.15 || Math.abs(a.price) * 0.01;
      let pearsonR = null;

      const xs = [];
      const ys = [];
      for (let i = i0; i <= i1; i++) {
        if (typeof close[i] === 'number' && Number.isFinite(close[i])) {
          xs.push(i);
          ys.push(close[i]);
        }
      }
      if (xs.length >= 2) {
        const n = xs.length;
        const meanX = xs.reduce((s, v) => s + v, 0) / n;
        const meanY = ys.reduce((s, v) => s + v, 0) / n;
        let num = 0, denX = 0, denY = 0;
        for (let k = 0; k < n; k++) {
          const dx = xs[k] - meanX;
          const dy = ys[k] - meanY;
          num += dx * dy;
          denX += dx * dx;
          denY += dy * dy;
        }
        slope = denX > 1e-12 ? num / denX : 0;
        intercept = meanY - slope * meanX;
        let sqErr = 0;
        for (let k = 0; k < n; k++) {
          const err = ys[k] - (slope * xs[k] + intercept);
          sqErr += err * err;
        }
        sigma = Math.sqrt(sqErr / n);
        pearsonR = (denX > 1e-12 && denY > 1e-12) ? (num / Math.sqrt(denX * denY)) : 0;
      } else if (endIdx !== startIdx) {
        const pLeft = a.idx <= b.idx ? a.price : b.price;
        const pRight = a.idx <= b.idx ? b.price : a.price;
        slope = (pRight - pLeft) / (endIdx - startIdx);
        intercept = pLeft - slope * startIdx;
      }

      const kStd = Number(o.stdDev) || 2;
      const xLeft = this.xOfIdx(startIdx, chart);
      const xRight = this.xOfIdx(endIdx, chart);
      const midP0 = slope * startIdx + intercept;
      const midP1 = slope * endIdx + intercept;

      const upA = { x: xLeft, y: this.yOfPrice(midP0 + kStd * sigma, chart) };
      const upB = { x: xRight, y: this.yOfPrice(midP1 + kStd * sigma, chart) };
      const midA = { x: xLeft, y: this.yOfPrice(midP0, chart) };
      const midB = { x: xRight, y: this.yOfPrice(midP1, chart) };
      const loA = { x: xLeft, y: this.yOfPrice(midP0 - kStd * sigma, chart) };
      const loB = { x: xRight, y: this.yOfPrice(midP1 - kStd * sigma, chart) };

      const [euA, euB] = this.extendSeg(upA, upB, o.extend, chartArea);
      const [emA, emB] = this.extendSeg(midA, midB, o.extend, chartArea);
      const [elA, elB] = this.extendSeg(loA, loB, o.extend, chartArea);

      if (o.fill) {
        ctx.save();
        ctx.fillStyle = withAlpha(color, 0.08);
        ctx.beginPath();
        ctx.moveTo(euA.x, euA.y);
        ctx.lineTo(euB.x, euB.y);
        ctx.lineTo(elB.x, elB.y);
        ctx.lineTo(elA.x, elA.y);
        ctx.closePath();
        ctx.fill();
        ctx.restore();
      }
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = drawing.lineWidth || 1.5;
      this.strokeSeg(ctx, euA.x, euA.y, euB.x, euB.y);
      this.strokeSeg(ctx, elA.x, elA.y, elB.x, elB.y);
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = '#FBBF24';
      this.strokeSeg(ctx, emA.x, emA.y, emB.x, emB.y);
      ctx.restore();

      const badge = pearsonR !== null ? `OLS r=${pearsonR.toFixed(2)} (±${kStd}σ)` : `OLS (±${kStd}σ)`;
      this.drawPillBadge(ctx, badge, (midA.x + midB.x) / 2, upA.y - 14, 'rgba(14, 19, 31, 0.9)', color, '#FBBF24');
      if (o.prices) {
        this.levelText(ctx, `+${kStd}σ ${this.axisPriceText(midP1 + kStd * sigma)}`, xRight + 4, upB.y, color, 'left', 'middle');
        this.levelText(ctx, `OLS ${this.axisPriceText(midP1)}`, xRight + 4, midB.y, '#FBBF24', 'left', 'middle');
        this.levelText(ctx, `-${kStd}σ ${this.axisPriceText(midP1 - kStd * sigma)}`, xRight + 4, loB.y, color, 'left', 'middle');
      }
    }

    drawFlatTopBottom(ctx, pts, drawing, chartArea) {
      const chart = this.getChart();
      const A = this.anchors(drawing, chart);
      if (A.length < 2) return;
      const o = this.toolOpts(drawing);
      const color = drawing.color || '#38BDF8';
      const [a, b] = A;
      const c = A[2];
      if (!c) {
        this.trendGuide(ctx, a, b, drawing);
        return;
      }
      const flatA = { x: a.x, y: c.y };
      const flatB = { x: b.x, y: c.y };
      const [e1a, e1b] = this.extendSeg(a, b, o.extend, chartArea);
      const [e2a, e2b] = this.extendSeg(flatA, flatB, o.extend, chartArea);

      if (o.fill) {
        ctx.save();
        ctx.fillStyle = withAlpha(color, 0.09);
        ctx.beginPath();
        ctx.moveTo(e1a.x, e1a.y);
        ctx.lineTo(e1b.x, e1b.y);
        ctx.lineTo(e2b.x, e2b.y);
        ctx.lineTo(e2a.x, e2a.y);
        ctx.closePath();
        ctx.fill();
        ctx.restore();
      }
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = drawing.lineWidth || 1.5;
      this.applyLineStyle(ctx, drawing);
      this.strokeSeg(ctx, e1a.x, e1a.y, e1b.x, e1b.y);
      this.strokeSeg(ctx, e2a.x, e2a.y, e2b.x, e2b.y);
      ctx.restore();
    }

    // -------------------------------------------------------------
    // PITCHFORKS (Andrews', Schiff, Modified Schiff, Inside)
    // -------------------------------------------------------------
    drawPitchforkCore(ctx, pts, drawing, chartArea) {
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

      let origX = a.x, origY = a.y;
      let targetX = (b.x + c.x) / 2, targetY = (b.y + c.y) / 2;
      let wingOffsetX = b.x - targetX, wingOffsetY = b.y - targetY;

      if (drawing.type === 'schiff_pitchfork') {
        origX = a.x;
        origY = (a.y + b.y) / 2;
      } else if (drawing.type === 'mod_schiff_pitchfork') {
        origX = (a.x + b.x) / 2;
        origY = (a.y + b.y) / 2;
      } else if (drawing.type === 'inside_pitchfork') {
        origX = (a.x + b.x) / 2;
        origY = (a.y + b.y) / 2;
        targetX = c.x;
        targetY = c.y;
        wingOffsetX = b.x - origX;
        wingOffsetY = b.y - origY;
      }

      const vx = targetX - origX;
      const vy = targetY - origY;
      if (Math.hypot(vx, vy) < 0.5) return;

      // Handle stem & BC crossbar
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1;
      ctx.strokeStyle = withAlpha(drawing.color || '#38BDF8', 0.65);
      this.strokeSeg(ctx, a.x, a.y, b.x, b.y);
      if (drawing.type === 'inside_pitchfork') {
        this.strokeSeg(ctx, origX, origY, c.x, c.y);
      } else {
        this.strokeSeg(ctx, b.x, b.y, c.x, c.y);
      }
      ctx.restore();

      const medianEnd = this.rayEnd(origX, origY, targetX, targetY, chartArea);
      const baseOrigin = drawing.type === 'inside_pitchfork' ? { x: origX, y: origY } : { x: targetX, y: targetY };
      const levels = this.activeLevels(drawing).sort((u, v) => u.value - v.value);

      const upperTines = [];
      const lowerTines = [];
      levels.forEach(l => {
        const uStart = { x: baseOrigin.x + wingOffsetX * l.value, y: baseOrigin.y + wingOffsetY * l.value };
        const lStart = { x: baseOrigin.x - wingOffsetX * l.value, y: baseOrigin.y - wingOffsetY * l.value };
        upperTines.push({ l, s: uStart, e: this.rayEnd(uStart.x, uStart.y, uStart.x + vx, uStart.y + vy, chartArea) });
        lowerTines.push({ l, s: lStart, e: this.rayEnd(lStart.x, lStart.y, lStart.x + vx, lStart.y + vy, chartArea) });
      });

      if (o.fill) {
        const fillBand = (seq) => {
          let prev = { s: { x: origX, y: origY }, e: medianEnd };
          seq.filter(r => r.l.value <= 1.001).forEach(r => {
            ctx.fillStyle = withAlpha(r.l.color, 0.06);
            ctx.beginPath();
            ctx.moveTo(prev.s.x, prev.s.y);
            ctx.lineTo(prev.e.x, prev.e.y);
            ctx.lineTo(r.e.x, r.e.y);
            ctx.lineTo(r.s.x, r.s.y);
            ctx.closePath();
            ctx.fill();
            prev = r;
          });
        };
        fillBand(upperTines);
        fillBand(lowerTines);
      }

      // Median Line
      ctx.save();
      ctx.strokeStyle = drawing.color || '#F23645';
      ctx.lineWidth = drawing.lineWidth || 1.75;
      this.strokeSeg(ctx, origX, origY, medianEnd.x, medianEnd.y);
      ctx.restore();

      // Parallel Tines
      [...upperTines, ...lowerTines].forEach(r => {
        ctx.save();
        ctx.strokeStyle = r.l.color;
        ctx.lineWidth = r.l.value === 1 ? (drawing.lineWidth || 1.5) : 1;
        if (r.l.value > 1) ctx.setLineDash([4, 3]);
        this.strokeSeg(ctx, r.s.x, r.s.y, r.e.x, r.e.y);
        ctx.restore();
      });
    }

    // -------------------------------------------------------------
    // POSITION (LONG/SHORT R:R), ANCHORED VWAP, BARS PATTERN & RANGE
    // -------------------------------------------------------------
    drawPositionBox(ctx, pts, drawing, chartArea, chart, isSelected) {
      const A = this.anchors(drawing, chart);
      if (A.length < 3) return;
      const o = this.toolOpts(drawing);
      const isLong = drawing.type === 'long_position';
      const [entry, tp, sl] = A;

      const x0 = Math.min(entry.x, tp.x);
      const x1 = Math.max(entry.x, tp.x);
      const w = Math.max(44, x1 - x0);
      const rightX = x0 + w;

      const yEntry = entry.y;
      const yTp = tp.y;
      const ySl = sl.y;

      // Profit zone
      const tpTop = Math.min(yEntry, yTp);
      const tpH = Math.abs(yTp - yEntry);
      if (o.fill !== false && tpH > 0.5) {
        ctx.fillStyle = 'rgba(0, 230, 118, 0.16)';
        ctx.fillRect(x0, tpTop, w, tpH);
      }
      ctx.save();
      ctx.strokeStyle = '#00E676';
      ctx.lineWidth = 1.25;
      this.strokeSeg(ctx, x0, yTp, rightX, yTp);
      this.strokeSeg(ctx, x0, tpTop, x0, tpTop + tpH);
      this.strokeSeg(ctx, rightX, tpTop, rightX, tpTop + tpH);
      ctx.restore();

      // Loss zone
      const slTop = Math.min(yEntry, ySl);
      const slH = Math.abs(ySl - yEntry);
      if (o.fill !== false && slH > 0.5) {
        ctx.fillStyle = 'rgba(255, 23, 68, 0.16)';
        ctx.fillRect(x0, slTop, w, slH);
      }
      ctx.save();
      ctx.strokeStyle = '#FF1744';
      ctx.lineWidth = 1.25;
      this.strokeSeg(ctx, x0, ySl, rightX, ySl);
      this.strokeSeg(ctx, x0, slTop, x0, slTop + slH);
      this.strokeSeg(ctx, rightX, slTop, rightX, slTop + slH);
      ctx.restore();

      // Entry divider
      ctx.save();
      ctx.strokeStyle = '#38BDF8';
      ctx.lineWidth = 1.75;
      this.strokeSeg(ctx, x0, yEntry, rightX, yEntry);
      ctx.restore();

      this.hitArea(x0, Math.min(yTp, ySl), rightX, Math.max(yTp, ySl));

      const reward = isLong ? (tp.price - entry.price) : (entry.price - tp.price);
      const risk = isLong ? (entry.price - sl.price) : (sl.price - entry.price);
      const rr = risk > 1e-12 ? Math.max(0, reward / risk) : 0;
      const tpPct = entry.price > 0 ? (reward / entry.price) * 100 : 0;
      const slPct = entry.price > 0 ? (risk / entry.price) * 100 : 0;
      const tpDollar = 1000 * (tpPct / 100);
      const slDollar = 1000 * (slPct / 100);
      const barCount = Math.max(1, Math.round(Math.abs(tp.idx - entry.idx)));

      const cx = x0 + w / 2;
      if (o.prices !== false) {
        const tpLbl = `TP ${this.axisPriceText(tp.price)} (+${tpPct.toFixed(2)}% | +$${tpDollar.toFixed(0)} on $1k)`;
        const slLbl = `SL ${this.axisPriceText(sl.price)} (-${slPct.toFixed(2)}% | -$${slDollar.toFixed(0)} on $1k)`;
        this.drawPillBadge(ctx, tpLbl, cx, isLong ? yTp - 13 : yTp + 13, 'rgba(6, 78, 59, 0.92)', '#00E676', '#A7F3D0', '600 10px "JetBrains Mono", monospace');
        this.drawPillBadge(ctx, slLbl, cx, isLong ? ySl + 13 : ySl - 13, 'rgba(127, 29, 29, 0.92)', '#FF1744', '#FECDD3', '600 10px "JetBrains Mono", monospace');
      }

      // Realized historical bar check if box overlaps historical candles
      let statusText = '';
      const ohlcv = window.StudioState?.data?.ohlcv;
      const nHist = ohlcv?.close?.length || 0;
      const startB = Math.max(0, Math.round(entry.idx) + 1);
      const endB = Math.min(nHist - 1, Math.round(tp.idx));
      if (ohlcv && startB <= endB) {
        let outcome = null;
        for (let i = startB; i <= endB; i++) {
          const h = ohlcv.high?.[i];
          const l = ohlcv.low?.[i];
          if (typeof h !== 'number' || typeof l !== 'number') continue;
          const hitSl = isLong ? (l <= sl.price) : (h >= sl.price);
          const hitTp = isLong ? (h >= tp.price) : (l <= tp.price);
          if (hitSl) { outcome = '✕ SL HIT'; break; }
          if (hitTp) { outcome = '✓ TP HIT'; break; }
        }
        if (!outcome && typeof ohlcv.close[endB] === 'number' && entry.price > 0) {
          const mtm = isLong
            ? ((ohlcv.close[endB] - entry.price) / entry.price) * 100
            : ((entry.price - ohlcv.close[endB]) / entry.price) * 100;
          outcome = `MtM ${mtm >= 0 ? '+' : ''}${mtm.toFixed(1)}%`;
        }
        if (outcome) statusText = ` · ${outcome}`;
      }

      const sideTag = isLong ? 'LONG' : 'SHORT';
      const entryBadge = `${drawing.isSignalPosition ? '★ SIGNAL ' : ''}${sideTag} · R:R ${rr.toFixed(2)} : 1 · ${barCount}b${statusText}`;
      this.drawPillBadge(ctx, entryBadge, cx, yEntry, 'rgba(14, 19, 31, 0.94)', '#38BDF8', '#F8FAFC', '700 10px "JetBrains Mono", monospace');

      if (isSelected || drawing.isSignalPosition) {
        drawing._axisTags = [
          { y: yTp, price: tp.price, bg: '#00E676', fg: '#0E131F' },
          { y: yEntry, price: entry.price, bg: '#38BDF8', fg: '#0E131F' },
          { y: ySl, price: sl.price, bg: '#FF1744', fg: '#FFFFFF' },
        ];
      }
    }

    drawAnchoredVwap(ctx, pts, drawing, chartArea, chart) {
      const A = this.anchors(drawing, chart);
      if (A.length < 1) return;
      const o = this.toolOpts(drawing);
      const color = drawing.color || '#FFB300';
      const ohlcv = window.StudioState?.data?.ohlcv;
      const close = ohlcv?.close || [];
      const high = ohlcv?.high || close;
      const low = ohlcv?.low || close;
      const vol = ohlcv?.volume || [];
      const nHist = close.length;
      if (nHist === 0) return;

      const startIdx = Math.max(0, Math.min(nHist - 1, Math.round(A[0].idx)));
      let hasVol = false;
      for (let i = startIdx; i < nHist; i++) {
        if (typeof vol[i] === 'number' && vol[i] > 0) { hasVol = true; break; }
      }

      let cumPV = 0, cumPV2 = 0, cumV = 0;
      const vwapPts = [], up1Pts = [], dn1Pts = [], up2Pts = [], dn2Pts = [];
      let lastVwap = null;

      for (let i = startIdx; i < nHist; i++) {
        const c = close[i];
        if (typeof c !== 'number' || !Number.isFinite(c)) continue;
        const h = (typeof high[i] === 'number' && Number.isFinite(high[i])) ? high[i] : c;
        const l = (typeof low[i] === 'number' && Number.isFinite(low[i])) ? low[i] : c;
        const tp = (h + l + c) / 3;
        const w = hasVol ? Math.max(0, Number(vol[i]) || 0) : 1;
        cumPV += tp * w;
        cumPV2 += tp * tp * w;
        cumV += w;
        if (cumV <= 0) continue;
        const vwap = cumPV / cumV;
        const variance = Math.max(0, cumPV2 / cumV - vwap * vwap);
        const sd = Math.sqrt(variance);
        const x = this.xOfIdx(i, chart);
        vwapPts.push({ x, y: this.yOfPrice(vwap, chart) });
        up1Pts.push({ x, y: this.yOfPrice(vwap + sd, chart) });
        dn1Pts.push({ x, y: this.yOfPrice(vwap - sd, chart) });
        up2Pts.push({ x, y: this.yOfPrice(vwap + 2 * sd, chart) });
        dn2Pts.push({ x, y: this.yOfPrice(vwap - 2 * sd, chart) });
        lastVwap = vwap;
      }

      if (!vwapPts.length) return;
      const drawPoly = (arr) => {
        ctx.beginPath();
        arr.forEach((p, idx) => (idx ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
        ctx.stroke();
      };

      if (o.bands && up1Pts.length > 1) {
        const fillBand = (topArr, botArr, alpha) => {
          ctx.fillStyle = withAlpha(color, alpha);
          ctx.beginPath();
          topArr.forEach((p, idx) => (idx ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
          for (let j = botArr.length - 1; j >= 0; j--) ctx.lineTo(botArr[j].x, botArr[j].y);
          ctx.closePath();
          ctx.fill();
        };
        fillBand(up2Pts, dn2Pts, 0.05);
        fillBand(up1Pts, dn1Pts, 0.08);
        ctx.save();
        ctx.strokeStyle = withAlpha(color, 0.55);
        ctx.lineWidth = 1;
        ctx.setLineDash([4, 3]);
        drawPoly(up1Pts);
        drawPoly(dn1Pts);
        ctx.setLineDash([2, 3]);
        drawPoly(up2Pts);
        drawPoly(dn2Pts);
        ctx.restore();
      }

      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = drawing.lineWidth || 2;
      this.applyLineStyle(ctx, drawing);
      drawPoly(vwapPts);
      ctx.restore();
      this.hitPoly(vwapPts);

      // Anchor dot & label
      ctx.save();
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(vwapPts[0].x, vwapPts[0].y, 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
      this.levelText(ctx, hasVol ? 'AVWAP' : 'AVWAP (eq-w)', vwapPts[0].x + 6, vwapPts[0].y - 6, color);

      if (o.prices !== false && lastVwap !== null) {
        drawing._axisTags = [{ y: vwapPts[vwapPts.length - 1].y, price: lastVwap, bg: color, fg: '#0E131F' }];
      }
    }

    /**
     * Bin OHLCV volume across price levels for [i0 .. i1] and compute POC + 70% Value Area (VAH / VAL).
     */
    computeVolumeProfileBins(ohlcv, i0, i1, numBins = 20) {
      const close = ohlcv?.close || [];
      const open = ohlcv?.open || close;
      const high = ohlcv?.high || close;
      const low = ohlcv?.low || close;
      const vol = ohlcv?.volume || [];
      const nHist = close.length;
      const aIdx = Math.max(0, Math.min(nHist - 1, Math.round(Math.min(i0, i1))));
      const bIdx = Math.max(0, Math.min(nHist - 1, Math.round(Math.max(i0, i1))));
      if (nHist === 0 || bIdx < aIdx) return null;

      let rangeLow = Infinity;
      let rangeHigh = -Infinity;
      let hasVol = false;
      for (let i = aIdx; i <= bIdx; i++) {
        const c = close[i];
        const lo = (typeof low[i] === 'number' && Number.isFinite(low[i])) ? low[i] : c;
        const hi = (typeof high[i] === 'number' && Number.isFinite(high[i])) ? high[i] : c;
        if (typeof lo === 'number' && Number.isFinite(lo) && lo < rangeLow) rangeLow = lo;
        if (typeof hi === 'number' && Number.isFinite(hi) && hi > rangeHigh) rangeHigh = hi;
        if (typeof vol[i] === 'number' && Number.isFinite(vol[i]) && vol[i] > 0) hasVol = true;
      }
      if (!Number.isFinite(rangeLow) || !Number.isFinite(rangeHigh)) return null;
      if (rangeHigh <= rangeLow) {
        const pad = Math.max(Math.abs(rangeHigh) * 0.005, 1e-6);
        rangeLow -= pad;
        rangeHigh += pad;
      }

      const nBins = Math.max(4, Math.min(100, Math.round(Number(numBins) || 20)));
      const step = (rangeHigh - rangeLow) / nBins;
      const bins = Array.from({ length: nBins }, (_, b) => ({
        lo: rangeLow + b * step,
        hi: b === nBins - 1 ? rangeHigh : (rangeLow + (b + 1) * step),
        mid: rangeLow + (b + 0.5) * step,
        bull: 0,
        bear: 0,
        total: 0,
      }));

      for (let i = aIdx; i <= bIdx; i++) {
        const c = close[i];
        const o = (typeof open[i] === 'number' && Number.isFinite(open[i])) ? open[i] : c;
        let lo = (typeof low[i] === 'number' && Number.isFinite(low[i])) ? low[i] : c;
        let hi = (typeof high[i] === 'number' && Number.isFinite(high[i])) ? high[i] : c;
        if (typeof lo !== 'number' || !Number.isFinite(lo) || typeof hi !== 'number' || !Number.isFinite(hi)) continue;
        if (hi < lo) [lo, hi] = [hi, lo];

        const w = hasVol ? Math.max(0, Number(vol[i]) || 0) : 1;
        if (w <= 0) continue;
        const isBull = (typeof c === 'number' && typeof o === 'number') ? (c >= o) : true;

        const bStart = Math.max(0, Math.min(nBins - 1, Math.floor((lo - rangeLow) / step)));
        const bEnd = Math.max(bStart, Math.min(nBins - 1, Math.floor((hi - rangeLow) / step)));
        const barSpan = hi - lo;
        if (bStart === bEnd || barSpan <= 1e-12) {
          bins[bStart].total += w;
          if (isBull) bins[bStart].bull += w;
          else bins[bStart].bear += w;
        } else {
          for (let b = bStart; b <= bEnd; b++) {
            const ov = Math.max(0, Math.min(hi, bins[b].hi) - Math.max(lo, bins[b].lo));
            const share = w * (ov / barSpan);
            bins[b].total += share;
            if (isBull) bins[b].bull += share;
            else bins[b].bear += share;
          }
        }
      }

      let totalVol = 0;
      let maxBinVol = 0;
      let pocIdx = 0;
      for (let b = 0; b < nBins; b++) {
        totalVol += bins[b].total;
        if (bins[b].total > maxBinVol) {
          maxBinVol = bins[b].total;
          pocIdx = b;
        }
      }
      if (totalVol <= 0) return null;

      // Expand outward from POC until >= 70% of total volume is captured
      let vaLowIdx = pocIdx;
      let vaHighIdx = pocIdx;
      let accVol = bins[pocIdx].total;
      const targetVol = totalVol * 0.70;
      while (accVol < targetVol && (vaLowIdx > 0 || vaHighIdx < nBins - 1)) {
        const upVol = vaHighIdx + 1 < nBins ? bins[vaHighIdx + 1].total : -1;
        const dnVol = vaLowIdx - 1 >= 0 ? bins[vaLowIdx - 1].total : -1;
        if (upVol < 0 && dnVol < 0) break;
        if (upVol >= dnVol) {
          vaHighIdx++;
          accVol += bins[vaHighIdx].total;
        } else {
          vaLowIdx--;
          accVol += bins[vaLowIdx].total;
        }
      }

      return {
        bins,
        nBins,
        rangeLow,
        rangeHigh,
        totalVol,
        maxBinVol,
        hasVol,
        pocIdx,
        pocPrice: bins[pocIdx].mid,
        vaLowIdx,
        vaHighIdx,
        valPrice: bins[vaLowIdx].lo,
        vahPrice: bins[vaHighIdx].hi,
      };
    }

    drawFixedRangeVp(ctx, pts, drawing, chartArea, chart) {
      const A = this.anchors(drawing, chart);
      if (A.length < 2) return;
      const o = this.toolOpts(drawing);
      const color = drawing.color || '#38BDF8';
      const [a, b] = A;
      const ohlcv = window.StudioState?.data?.ohlcv;
      const nHist = ohlcv?.close?.length || 0;

      const i0 = Math.max(0, Math.round(Math.min(a.idx, b.idx)));
      const i1 = Math.min(nHist - 1, Math.round(Math.max(a.idx, b.idx)));
      const profile = (nHist > 0 && i1 >= i0)
        ? this.computeVolumeProfileBins(ohlcv, i0, i1, Number(o.bins) || 20)
        : null;

      if (!profile) {
        this.trendGuide(ctx, a, b, drawing);
        return;
      }

      const x0 = Math.min(a.x, b.x);
      const x1 = Math.max(a.x, b.x);
      const boxW = Math.max(24, x1 - x0);
      const boxRight = x0 + boxW;
      const yTopBox = this.yOfPrice(profile.rangeHigh, chart);
      const yBotBox = this.yOfPrice(profile.rangeLow, chart);
      const yPoc = this.yOfPrice(profile.pocPrice, chart);
      const yVah = this.yOfPrice(profile.vahPrice, chart);
      const yVal = this.yOfPrice(profile.valPrice, chart);

      ctx.save();
      if (o.fill !== false) {
        ctx.fillStyle = withAlpha(color, 0.04);
        ctx.fillRect(x0, Math.min(yTopBox, yBotBox), boxW, Math.abs(yBotBox - yTopBox));
        const vaTop = Math.min(yVah, yVal);
        const vaH = Math.abs(yVal - yVah);
        ctx.fillStyle = withAlpha(color, 0.07);
        ctx.fillRect(x0, vaTop, boxW, vaH);
      }
      ctx.strokeStyle = withAlpha(color, 0.35);
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.strokeRect(x0, Math.min(yTopBox, yBotBox), boxW, Math.abs(yBotBox - yTopBox));
      ctx.restore();
      this.hitArea(x0, Math.min(yTopBox, yBotBox), boxRight, Math.max(yTopBox, yBotBox));

      const maxBarW = boxW * 0.82;
      profile.bins.forEach((bin, idx) => {
        const yBTop = this.yOfPrice(bin.hi, chart);
        const yBBot = this.yOfPrice(bin.lo, chart);
        const rowY = Math.min(yBTop, yBBot) + 0.5;
        const rowH = Math.max(1, Math.abs(yBBot - yBTop) - 1);
        const totalW = profile.maxBinVol > 0 ? (bin.total / profile.maxBinVol) * maxBarW : 0;
        if (totalW <= 0) return;

        const inVa = idx >= profile.vaLowIdx && idx <= profile.vaHighIdx;
        const isPoc = idx === profile.pocIdx;
        const bullW = bin.total > 0 ? totalW * (bin.bull / bin.total) : 0;
        const bearW = Math.max(0, totalW - bullW);

        if (bullW > 0) {
          ctx.fillStyle = isPoc ? 'rgba(0, 230, 118, 0.78)' : (inVa ? 'rgba(0, 230, 118, 0.52)' : 'rgba(0, 230, 118, 0.24)');
          ctx.fillRect(x0, rowY, bullW, rowH);
        }
        if (bearW > 0) {
          ctx.fillStyle = isPoc ? 'rgba(255, 23, 68, 0.78)' : (inVa ? 'rgba(255, 23, 68, 0.52)' : 'rgba(255, 23, 68, 0.24)');
          ctx.fillRect(x0 + bullW, rowY, bearW, rowH);
        }
        if (isPoc) {
          ctx.save();
          ctx.strokeStyle = '#FBBF24';
          ctx.lineWidth = 1;
          ctx.strokeRect(x0, rowY, totalW, rowH);
          ctx.restore();
        }
      });

      // Dashed VAH & VAL horizontal lines
      ctx.save();
      ctx.setLineDash([4, 3]);
      ctx.lineWidth = 1.1;
      ctx.strokeStyle = withAlpha(color, 0.85);
      this.strokeSeg(ctx, x0, yVah, boxRight, yVah);
      this.strokeSeg(ctx, x0, yVal, boxRight, yVal);
      ctx.restore();

      // Solid POC horizontal line
      ctx.save();
      ctx.setLineDash([]);
      ctx.strokeStyle = '#FBBF24';
      ctx.lineWidth = 1.75;
      this.strokeSeg(ctx, x0, yPoc, boxRight, yPoc);
      ctx.restore();

      if (o.prices !== false) {
        this.levelText(ctx, `POC ${this.axisPriceText(profile.pocPrice)}`, x0 + 4, yPoc - 3, '#FBBF24', 'left', 'bottom');
        this.levelText(ctx, `VAH ${this.axisPriceText(profile.vahPrice)}`, boxRight - 4, yVah - 2, color, 'right', 'bottom');
        this.levelText(ctx, `VAL ${this.axisPriceText(profile.valPrice)}`, boxRight - 4, yVal + 2, color, 'right', 'top');
        drawing._axisTags = [{ y: yPoc, price: profile.pocPrice, bg: '#FBBF24', fg: '#0E131F' }];
      }
    }

    drawBarsPattern(ctx, pts, drawing, chartArea, chart) {
      const A = this.anchors(drawing, chart);
      if (A.length < 2) return;
      const o = this.toolOpts(drawing);
      const color = drawing.color || '#C084FC';
      const close = window.StudioState?.data?.ohlcv?.close || [];
      const nHist = close.length;
      const [a, b] = A;
      const i0 = Math.max(0, Math.min(a.idx, b.idx));
      const i1 = Math.min(nHist - 1, Math.max(a.idx, b.idx));

      if (i1 <= i0 || !(close[i0] > 0)) {
        this.trendGuide(ctx, a, b, drawing);
        return;
      }

      let lo = Infinity, hi = -Infinity;
      for (let i = i0; i <= i1; i++) {
        if (typeof close[i] === 'number') {
          if (close[i] < lo) lo = close[i];
          if (close[i] > hi) hi = close[i];
        }
      }
      const xSrc0 = this.xOfIdx(i0, chart);
      const xSrc1 = this.xOfIdx(i1, chart);
      const ySrc0 = this.yOfPrice(hi, chart);
      const ySrc1 = this.yOfPrice(lo, chart);

      ctx.save();
      ctx.strokeStyle = withAlpha('#38BDF8', 0.65);
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 3]);
      if (o.fill !== false) {
        ctx.fillStyle = 'rgba(56, 189, 248, 0.07)';
        ctx.fillRect(xSrc0, ySrc0, xSrc1 - xSrc0, ySrc1 - ySrc0);
      }
      ctx.strokeRect(xSrc0, ySrc0, xSrc1 - xSrc0, ySrc1 - ySrc0);
      ctx.restore();
      this.hitArea(xSrc0, ySrc0, xSrc1, ySrc1);

      const baseC = close[i0];
      const ghostPts = [];
      let endPrice = b.price;
      const len = i1 - i0;
      for (let k = 0; k <= len; k++) {
        const c = close[i0 + k];
        if (typeof c !== 'number') continue;
        const projP = b.price * (c / baseC);
        endPrice = projP;
        ghostPts.push({ x: this.xOfIdx(b.idx + k, chart), y: this.yOfPrice(projP, chart) });
      }
      if (ghostPts.length > 1) {
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = drawing.lineWidth || 2;
        this.applyLineStyle(ctx, drawing);
        ctx.beginPath();
        ghostPts.forEach((p, idx) => (idx ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
        ctx.stroke();
        ctx.restore();
        this.hitPoly(ghostPts);

        const last = ghostPts[ghostPts.length - 1];
        const movePct = b.price > 0 ? ((endPrice - b.price) / b.price) * 100 : 0;
        const sign = movePct >= 0 ? '+' : '';
        this.drawPillBadge(ctx, `Pattern ${len}b (${sign}${movePct.toFixed(1)}%)`, last.x, last.y - 16, 'rgba(14, 19, 31, 0.9)', color, '#E9D5FF');
      }
    }

    drawDatePriceRange(ctx, pts, drawing, chart) {
      if (pts.length < 2) return;
      const o = this.toolOpts(drawing);
      const color = drawing.color || '#38BDF8';
      const [p1, p2] = pts;
      const x0 = Math.min(p1.x, p2.x), x1 = Math.max(p1.x, p2.x);
      const y0 = Math.min(p1.y, p2.y), y1 = Math.max(p1.y, p2.y);

      const d1 = drawing.points[0];
      const d2 = drawing.points[1];
      const i1 = this.pointIdx(d1, chart);
      const i2 = this.pointIdx(d2, chart);
      const barDiff = Math.abs(i2 - i1);
      const priceDiff = (d2.price || 0) - (d1.price || 0);
      const pctDiff = d1.price ? (priceDiff / d1.price) * 100 : 0;
      const isUp = priceDiff >= 0;
      const boxCol = isUp ? '#00E676' : '#FF1744';

      ctx.save();
      if (o.fill !== false) {
        ctx.fillStyle = withAlpha(boxCol, 0.11);
        ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
      }
      ctx.strokeStyle = boxCol;
      ctx.lineWidth = 1.25;
      ctx.setLineDash([4, 3]);
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      this.strokeSeg(ctx, p1.x, p1.y, p2.x, p2.y);
      ctx.restore();
      this.hitArea(x0, y0, x1, y1);

      let calDays = '';
      if (d1.date && d2.date) {
        const ms = Math.abs(Date.parse(d2.date) - Date.parse(d1.date));
        if (Number.isFinite(ms)) calDays = ` · ${Math.round(ms / 86400000)}d`;
      }
      const volArr = window.StudioState?.data?.ohlcv?.volume || [];
      let sumVol = 0;
      const v0 = Math.max(0, Math.min(i1, i2));
      const v1 = Math.min(volArr.length - 1, Math.max(i1, i2));
      for (let i = v0; i <= v1; i++) sumVol += (Number(volArr[i]) || 0);
      const volLine = sumVol > 0 ? `\nVol: ${window.studioFmtVolume ? window.studioFmtVolume(sumVol) : sumVol.toLocaleString()}` : '';
      const diffText = window.studioFmtPrice ? window.studioFmtPrice(priceDiff) : priceDiff.toFixed(2);
      const sign = isUp ? '+' : '';
      const txt = `${sign}${diffText} (${sign}${pctDiff.toFixed(2)}%)\n${barDiff} bars${calDays}${volLine}`;
      this.drawPillBadge(ctx, txt, (x0 + x1) / 2, y0 > 55 ? y0 - 22 : y1 + 22, 'rgba(14, 19, 31, 0.92)', boxCol, isUp ? '#00E676' : '#FF5252');
    }

    // -------------------------------------------------------------
    // GEOMETRIC SHAPES & ANNOTATIONS
    // -------------------------------------------------------------
    drawRectangle(ctx, pts, drawing, chartArea) {
      if (pts.length < 2) return;
      const o = this.toolOpts(drawing);
      const color = drawing.color || '#38BDF8';
      let x0 = Math.min(pts[0].x, pts[1].x);
      let x1 = Math.max(pts[0].x, pts[1].x);
      const y0 = Math.min(pts[0].y, pts[1].y);
      const y1 = Math.max(pts[0].y, pts[1].y);
      if (o.extend === 'right' || o.extend === 'both') x1 = chartArea.right;
      if (o.extend === 'left' || o.extend === 'both') x0 = chartArea.left;

      ctx.save();
      if (o.fill !== false) {
        ctx.fillStyle = withAlpha(color, 0.13);
        ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
      }
      ctx.strokeStyle = color;
      ctx.lineWidth = drawing.lineWidth || 1.5;
      this.applyLineStyle(ctx, drawing);
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
      if (o.midline) {
        const my = (y0 + y1) / 2;
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = withAlpha(color, 0.75);
        this.strokeSeg(ctx, x0, my, x1, my);
      }
      ctx.restore();
      this.hitArea(x0, y0, x1, y1);
      if (drawing.text) {
        this.levelText(ctx, drawing.text, (x0 + x1) / 2, (y0 + y1) / 2, '#F8FAFC', 'center', 'middle');
      }
    }

    drawCircle(ctx, pts, drawing) {
      if (pts.length < 2) return;
      const o = this.toolOpts(drawing);
      const color = drawing.color || '#38BDF8';
      const [c, edge] = pts;
      const r = Math.hypot(edge.x - c.x, edge.y - c.y);
      if (r < 1) return;
      ctx.save();
      if (o.fill !== false) {
        ctx.fillStyle = withAlpha(color, 0.11);
        ctx.beginPath();
        ctx.arc(c.x, c.y, r, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.strokeStyle = color;
      ctx.lineWidth = drawing.lineWidth || 1.5;
      this.applyLineStyle(ctx, drawing);
      this.strokeArc(ctx, c.x, c.y, r, r, 0, Math.PI * 2);
      ctx.restore();
      if (o.fill !== false) this.hitArea(c.x - r * 0.7, c.y - r * 0.7, c.x + r * 0.7, c.y + r * 0.7);
    }

    drawTriangle(ctx, pts, drawing) {
      if (pts.length < 2) return;
      const o = this.toolOpts(drawing);
      const color = drawing.color || '#38BDF8';
      if (pts.length < 3) {
        this.trendGuide(ctx, pts[0], pts[1], drawing);
        return;
      }
      const [a, b, c] = pts;
      ctx.save();
      if (o.fill !== false) {
        ctx.fillStyle = withAlpha(color, 0.12);
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.lineTo(c.x, c.y);
        ctx.closePath();
        ctx.fill();
      }
      ctx.strokeStyle = color;
      ctx.lineWidth = drawing.lineWidth || 1.5;
      this.applyLineStyle(ctx, drawing);
      this.strokeSeg(ctx, a.x, a.y, b.x, b.y);
      this.strokeSeg(ctx, b.x, b.y, c.x, c.y);
      this.strokeSeg(ctx, c.x, c.y, a.x, a.y);
      ctx.restore();
    }

    drawArcShape(ctx, pts, drawing) {
      if (pts.length < 2) return;
      if (pts.length < 3) {
        this.trendGuide(ctx, pts[0], pts[1], drawing);
        return;
      }
      const [a, b, c] = pts;
      // Control point so quadratic curve passes directly through apex C at t = 0.5
      const ctrlX = 2 * c.x - 0.5 * (a.x + b.x);
      const ctrlY = 2 * c.y - 0.5 * (a.y + b.y);
      const poly = [];
      for (let i = 0; i <= 32; i++) {
        const t = i / 32;
        const mt = 1 - t;
        poly.push({
          x: mt * mt * a.x + 2 * mt * t * ctrlX + t * t * b.x,
          y: mt * mt * a.y + 2 * mt * t * ctrlY + t * t * b.y,
        });
      }
      ctx.save();
      ctx.strokeStyle = drawing.color || '#38BDF8';
      ctx.lineWidth = drawing.lineWidth || 1.75;
      this.applyLineStyle(ctx, drawing);
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.quadraticCurveTo(ctrlX, ctrlY, b.x, b.y);
      ctx.stroke();
      ctx.restore();
      this.hitPoly(poly);
    }

    drawParallelPath(ctx, pts, drawing) {
      if (pts.length < 2) return;
      const color = drawing.color || '#38BDF8';
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = drawing.lineWidth || 1.75;
      this.applyLineStyle(ctx, drawing);
      for (let i = 1; i < pts.length; i++) {
        this.strokeSeg(ctx, pts[i - 1].x, pts[i - 1].y, pts[i].x, pts[i].y);
      }
      const n = pts.length;
      if (n >= 2) this.drawArrowhead(ctx, pts[n - 2], pts[n - 1], color);
      ctx.restore();
    }

    drawArrowhead(ctx, from, to, color) {
      const ang = Math.atan2(to.y - from.y, to.x - from.x);
      const len = 10;
      ctx.save();
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.moveTo(to.x, to.y);
      ctx.lineTo(to.x - len * Math.cos(ang - Math.PI / 7), to.y - len * Math.sin(ang - Math.PI / 7));
      ctx.lineTo(to.x - len * Math.cos(ang + Math.PI / 7), to.y - len * Math.sin(ang + Math.PI / 7));
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }

    drawArrowMarker(ctx, pts, drawing) {
      if (pts.length < 2) return;
      const color = drawing.color || '#38BDF8';
      this.drawSegmentWithText(ctx, pts[0], pts[1], drawing, color);
      this.drawArrowhead(ctx, pts[0], pts[1], color);
    }

    drawTextNote(ctx, pts, drawing) {
      if (pts.length < 1) return;
      const o = this.toolOpts(drawing);
      const color = drawing.color || '#FBBF24';
      const txt = drawing.text || 'Price Note';
      this.drawPillBadge(
        ctx,
        txt,
        pts[0].x,
        pts[0].y - 16,
        o.fill !== false ? 'rgba(14, 19, 31, 0.92)' : 'transparent',
        o.fill !== false ? color : null,
        color,
        '600 11.5px "Outfit", sans-serif'
      );
      ctx.save();
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(pts[0].x, pts[0].y, 3.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    drawPriceLabel(ctx, pts, drawing) {
      if (pts.length < 1) return;
      const o = this.toolOpts(drawing);
      const color = drawing.color || '#38BDF8';
      const pTxt = this.axisPriceText(drawing.points[0].price);
      const txt = drawing.text ? `${pTxt} · ${drawing.text}` : pTxt;
      this.drawPillBadge(
        ctx,
        txt,
        pts[0].x + 48,
        pts[0].y - 14,
        o.fill !== false ? color : 'rgba(14, 19, 31, 0.92)',
        color,
        o.fill !== false ? '#0E131F' : color,
        '700 10.5px "JetBrains Mono", monospace'
      );
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.5;
      this.strokeSeg(ctx, pts[0].x, pts[0].y, pts[0].x + 14, pts[0].y - 10);
      ctx.restore();
    }

    // -------------------------------------------------------------
    // CHART PATTERNS & ELLIOTT WAVE
    // -------------------------------------------------------------
    classifyHarmonic(rAB, rBC, rCD, rAD, rCD_XC) {
      if (rAB >= 0.55 && rAB <= 0.68 && rAD >= 0.73 && rAD <= 0.84) return 'Gartley';
      if (rAB >= 0.35 && rAB <= 0.55 && rAD >= 0.84 && rAD <= 0.94) return 'Bat';
      if (rAB >= 0.73 && rAB <= 0.84 && rAD >= 1.20 && rAD <= 1.68) return 'Butterfly';
      if (rAB >= 0.35 && rAB <= 0.65 && rAD >= 1.55 && rAD <= 1.72) return 'Crab';
      if (rAB >= 0.82 && rAB <= 0.92 && rAD >= 1.55 && rAD <= 1.72) return 'Deep Crab';
      if (rAB >= 0.35 && rAB <= 0.65 && rCD_XC >= 0.73 && rCD_XC <= 0.84) return 'Cypher';
      return 'XABCD';
    }

    drawXabcdPattern(ctx, pts, drawing) {
      if (pts.length < 2) return;
      const o = this.toolOpts(drawing);
      const color = drawing.color || '#38BDF8';
      if (o.fill !== false) {
        if (pts.length >= 3) {
          ctx.fillStyle = withAlpha(color, 0.14);
          ctx.beginPath();
          ctx.moveTo(pts[0].x, pts[0].y);
          ctx.lineTo(pts[1].x, pts[1].y);
          ctx.lineTo(pts[2].x, pts[2].y);
          ctx.closePath();
          ctx.fill();
        }
        if (pts.length >= 5) {
          ctx.fillStyle = withAlpha('#C084FC', 0.14);
          ctx.beginPath();
          ctx.moveTo(pts[2].x, pts[2].y);
          ctx.lineTo(pts[3].x, pts[3].y);
          ctx.lineTo(pts[4].x, pts[4].y);
          ctx.closePath();
          ctx.fill();
        }
      }
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = drawing.lineWidth || 1.75;
      for (let i = 1; i < pts.length; i++) {
        this.strokeSeg(ctx, pts[i - 1].x, pts[i - 1].y, pts[i].x, pts[i].y);
      }
      ctx.setLineDash([4, 3]);
      ctx.lineWidth = 1;
      ctx.strokeStyle = withAlpha('#FBBF24', 0.8);
      if (pts.length >= 3) this.strokeSeg(ctx, pts[0].x, pts[0].y, pts[2].x, pts[2].y);
      if (pts.length >= 4) this.strokeSeg(ctx, pts[1].x, pts[1].y, pts[3].x, pts[3].y);
      if (pts.length >= 5) {
        this.strokeSeg(ctx, pts[2].x, pts[2].y, pts[4].x, pts[4].y);
        this.strokeSeg(ctx, pts[0].x, pts[0].y, pts[4].x, pts[4].y);
      }
      ctx.restore();

      const P = drawing.points;
      const xa = P[1] ? Math.abs(P[1].price - P[0].price) : 0;
      const ab = P[2] ? Math.abs(P[2].price - P[1].price) : 0;
      const bc = P[3] ? Math.abs(P[3].price - P[2].price) : 0;
      const cd = P[4] ? Math.abs(P[4].price - P[3].price) : 0;
      const ad = P[4] ? Math.abs(P[4].price - P[1].price) : 0;
      const xc = P[3] ? Math.abs(P[3].price - P[0].price) : 0;

      if (pts.length >= 3 && xa > 0) this.levelText(ctx, (ab / xa).toFixed(3), (pts[0].x + pts[2].x) / 2, (pts[0].y + pts[2].y) / 2, '#FBBF24', 'center', 'middle');
      if (pts.length >= 4 && ab > 0) this.levelText(ctx, (bc / ab).toFixed(3), (pts[1].x + pts[3].x) / 2, (pts[1].y + pts[3].y) / 2, '#FBBF24', 'center', 'middle');
      if (pts.length >= 5 && bc > 0) this.levelText(ctx, (cd / bc).toFixed(3), (pts[2].x + pts[4].x) / 2, (pts[2].y + pts[4].y) / 2, '#FBBF24', 'center', 'middle');
      if (pts.length >= 5 && xa > 0) {
        const rAB = ab / xa, rBC = ab > 0 ? bc / ab : 0, rCD = bc > 0 ? cd / bc : 0, rAD = ad / xa, rCD_XC = xc > 0 ? cd / xc : 0;
        const name = this.classifyHarmonic(rAB, rBC, rCD, rAD, rCD_XC);
        this.drawPillBadge(ctx, `${name} (${rAD.toFixed(3)})`, pts[4].x, pts[4].y + (pts[4].y < pts[3].y ? -28 : 28), 'rgba(14, 19, 31, 0.92)', '#C084FC', '#E9D5FF');
      }
      this.drawVertexBadges(ctx, pts, ['X', 'A', 'B', 'C', 'D'], color);
    }

    drawAbcdPattern(ctx, pts, drawing) {
      if (pts.length < 2) return;
      const color = drawing.color || '#38BDF8';
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = drawing.lineWidth || 1.75;
      for (let i = 1; i < pts.length; i++) {
        this.strokeSeg(ctx, pts[i - 1].x, pts[i - 1].y, pts[i].x, pts[i].y);
      }
      ctx.setLineDash([4, 3]);
      ctx.lineWidth = 1;
      ctx.strokeStyle = withAlpha('#FBBF24', 0.8);
      if (pts.length >= 3) this.strokeSeg(ctx, pts[0].x, pts[0].y, pts[2].x, pts[2].y);
      if (pts.length >= 4) this.strokeSeg(ctx, pts[1].x, pts[1].y, pts[3].x, pts[3].y);
      ctx.restore();

      const P = drawing.points;
      const ab = P[1] ? Math.abs(P[1].price - P[0].price) : 0;
      const bc = P[2] ? Math.abs(P[2].price - P[1].price) : 0;
      const cd = P[3] ? Math.abs(P[3].price - P[2].price) : 0;
      if (pts.length >= 3 && ab > 0) this.levelText(ctx, (bc / ab).toFixed(3), (pts[0].x + pts[2].x) / 2, (pts[0].y + pts[2].y) / 2, '#FBBF24', 'center', 'middle');
      if (pts.length >= 4 && bc > 0) this.levelText(ctx, (cd / bc).toFixed(3), (pts[1].x + pts[3].x) / 2, (pts[1].y + pts[3].y) / 2, '#FBBF24', 'center', 'middle');
      this.drawVertexBadges(ctx, pts, ['A', 'B', 'C', 'D'], color);
    }

    drawHeadShoulders(ctx, pts, drawing, chartArea) {
      if (pts.length < 2) return;
      const o = this.toolOpts(drawing);
      const color = drawing.color || '#38BDF8';
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = drawing.lineWidth || 1.75;
      for (let i = 1; i < pts.length; i++) {
        this.strokeSeg(ctx, pts[i - 1].x, pts[i - 1].y, pts[i].x, pts[i].y);
      }
      // Neckline connecting P2 and P4
      if (pts.length >= 5) {
        const [n1, n2] = this.extendSeg(pts[2], pts[4], 'right', chartArea);
        ctx.setLineDash([6, 4]);
        ctx.strokeStyle = '#FBBF24';
        ctx.lineWidth = 1.5;
        this.strokeSeg(ctx, pts[2].x, pts[2].y, n2.x, n2.y);
        if (o.fill !== false && pts.length >= 7) {
          const fillTri = (a, b, c, alpha) => {
            ctx.fillStyle = withAlpha(color, alpha);
            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(b.x, b.y);
            ctx.lineTo(c.x, c.y);
            ctx.closePath();
            ctx.fill();
          };
          fillTri(pts[0], pts[1], pts[2], 0.11);
          fillTri(pts[2], pts[3], pts[4], 0.16);
          fillTri(pts[4], pts[5], pts[6], 0.11);
        }
      }
      ctx.restore();
      this.drawVertexBadges(ctx, pts, ['', 'LS', '', 'HEAD', '', 'RS', ''], color);
    }

    drawThreeDrives(ctx, pts, drawing) {
      if (pts.length < 2) return;
      const color = drawing.color || '#38BDF8';
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = drawing.lineWidth || 1.75;
      for (let i = 1; i < pts.length; i++) {
        this.strokeSeg(ctx, pts[i - 1].x, pts[i - 1].y, pts[i].x, pts[i].y);
      }
      ctx.setLineDash([4, 3]);
      ctx.lineWidth = 1;
      ctx.strokeStyle = withAlpha('#FBBF24', 0.8);
      if (pts.length >= 4) this.strokeSeg(ctx, pts[1].x, pts[1].y, pts[3].x, pts[3].y);
      if (pts.length >= 6) this.strokeSeg(ctx, pts[3].x, pts[3].y, pts[5].x, pts[5].y);
      ctx.restore();
      this.drawVertexBadges(ctx, pts, ['0', 'D1', '', 'D2', '', 'D3', ''], color);
    }

    drawElliottWave(ctx, pts, drawing) {
      if (pts.length < 2) return;
      const color = drawing.color || '#00F0FF';
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = drawing.lineWidth || 1.75;
      for (let i = 1; i < pts.length; i++) {
        this.strokeSeg(ctx, pts[i - 1].x, pts[i - 1].y, pts[i].x, pts[i].y);
      }
      if (drawing.type === 'elliott_triangle' && pts.length >= 4) {
        ctx.setLineDash([4, 3]);
        ctx.lineWidth = 1;
        ctx.strokeStyle = withAlpha('#FBBF24', 0.8);
        this.strokeSeg(ctx, pts[1].x, pts[1].y, pts[3].x, pts[3].y);
        if (pts.length >= 6) this.strokeSeg(ctx, pts[3].x, pts[3].y, pts[5].x, pts[5].y);
        if (pts.length >= 5) this.strokeSeg(ctx, pts[2].x, pts[2].y, pts[4].x, pts[4].y);
      }
      ctx.restore();

      const P = drawing.points;
      if (drawing.type === 'elliott_impulse' && P.length >= 3) {
        const w1 = Math.abs(P[1].price - P[0].price);
        if (w1 > 0) {
          if (pts[2]) this.levelText(ctx, `${(Math.abs(P[2].price - P[1].price) / w1).toFixed(2)}`, (pts[1].x + pts[2].x) / 2, (pts[1].y + pts[2].y) / 2, '#FBBF24', 'center', 'middle');
          if (pts[3]) this.levelText(ctx, `${(Math.abs(P[3].price - P[2].price) / w1).toFixed(2)}`, (pts[2].x + pts[3].x) / 2, (pts[2].y + pts[3].y) / 2, '#00E676', 'center', 'middle');
        }
      }

      const LABELS = {
        elliott_impulse: ['(0)', '(1)', '(2)', '(3)', '(4)', '(5)'],
        elliott_correction: ['(0)', '(A)', '(B)', '(C)'],
        elliott_triangle: ['(0)', '(A)', '(B)', '(C)', '(D)', '(E)'],
      };
      this.drawVertexBadges(ctx, pts, LABELS[drawing.type] || [], color);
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
      this.drawPillBadge(ctx, badgeText, (x0 + x1) / 2, (y0 + y1) / 2, 'rgba(14, 19, 31, 0.88)', '#38BDF8', priceDiff >= 0 ? '#00E676' : '#FF1744', '11px "JetBrains Mono", monospace');
      ctx.restore();
    }

    // -------------------------------------------------------------
    // 2026-11-24 ADDITIONS: trend angle, disjoint channel, price / date range, ellipse, rotated rectangle,
    // callout, flag and arrow marks, cyclic lines, time cycles, sine line
    // -------------------------------------------------------------
    drawTrendAngle(ctx, pts, drawing) {
      if (pts.length < 2) return;
      this.drawTrendline(ctx, pts, drawing);
      const [a, b] = pts;
      const color = drawing.color || '#38BDF8';
      const len = Math.hypot(b.x - a.x, b.y - a.y);
      if (len < 4) return;
      const dir = b.x >= a.x ? 1 : -1;
      const base = dir === 1 ? 0 : Math.PI;
      const t = Math.atan2(b.y - a.y, b.x - a.x);
      let diff = t - base;
      while (diff > Math.PI) diff -= 2 * Math.PI;
      while (diff <= -Math.PI) diff += 2 * Math.PI;
      const r = Math.min(46, Math.max(18, len * 0.35));
      ctx.save();
      ctx.strokeStyle = withAlpha(color, 0.75);
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      this.strokeSeg(ctx, a.x, a.y, a.x + dir * (r + 16), a.y);
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.arc(a.x, a.y, r, base, t, diff < 0);
      ctx.stroke();
      ctx.restore();
      const deg = -diff * 180 / Math.PI * dir;
      const mid = base + diff / 2;
      this.drawPillBadge(ctx, `${deg >= 0 ? '+' : ''}${deg.toFixed(1)}°`, a.x + Math.cos(mid) * (r + 22), a.y + Math.sin(mid) * (r + 10),
        'rgba(14, 19, 31, 0.9)', color, '#F8FAFC', '600 10px "JetBrains Mono", monospace');
    }

    // Two lines with mirrored slopes over the same bars (a widening or narrowing channel): A-B, then C-D from C
    drawDisjointChannel(ctx, pts, drawing) {
      if (pts.length < 2) return;
      if (pts.length < 3) {
        this.drawSegmentWithText(ctx, pts[0], pts[1], drawing);
        return;
      }
      const o = this.toolOpts(drawing);
      const color = drawing.color || '#38BDF8';
      const [a, b, c] = pts;
      const d = { x: c.x + (b.x - a.x), y: c.y - (b.y - a.y) };
      ctx.save();
      if (o.fill !== false) {
        ctx.fillStyle = withAlpha(color, 0.1);
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.lineTo(d.x, d.y);
        ctx.lineTo(c.x, c.y);
        ctx.closePath();
        ctx.fill();
      }
      ctx.strokeStyle = color;
      ctx.lineWidth = drawing.lineWidth || 1.5;
      this.applyLineStyle(ctx, drawing);
      this.strokeSeg(ctx, a.x, a.y, b.x, b.y);
      this.strokeSeg(ctx, c.x, c.y, d.x, d.y);
      ctx.restore();
    }

    rangeArrow(ctx, from, to, color) {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.5;
      this.strokeSeg(ctx, from.x, from.y, to.x, to.y);
      ctx.restore();
      if (Math.hypot(to.x - from.x, to.y - from.y) > 12) this.drawArrowhead(ctx, from, to, color);
    }

    drawPriceRange(ctx, pts, drawing) {
      if (pts.length < 2) return;
      const o = this.toolOpts(drawing);
      const [p1, p2] = pts;
      const d1 = drawing.points[0];
      const d2 = drawing.points[1];
      const diff = (Number(d2.price) || 0) - (Number(d1.price) || 0);
      const pct = d1.price ? diff / d1.price * 100 : 0;
      const color = diff >= 0 ? '#2962FF' : '#F23645';
      let x0 = Math.min(p1.x, p2.x);
      let x1 = Math.max(p1.x, p2.x);
      if (x1 - x0 < 30) { const m = (x0 + x1) / 2; x0 = m - 15; x1 = m + 15; }
      const y0 = Math.min(p1.y, p2.y);
      const y1 = Math.max(p1.y, p2.y);
      ctx.save();
      if (o.fill !== false) {
        ctx.fillStyle = withAlpha(color, 0.12);
        ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
      }
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.25;
      this.strokeSeg(ctx, x0, p1.y, x1, p1.y);
      this.strokeSeg(ctx, x0, p2.y, x1, p2.y);
      ctx.restore();
      this.hitArea(x0, y0, x1, y1);
      const xm = (x0 + x1) / 2;
      this.rangeArrow(ctx, { x: xm, y: p1.y }, { x: xm, y: p2.y }, color);
      const diffTxt = window.studioFmtPrice ? window.studioFmtPrice(diff) : diff.toFixed(2);
      const sign = diff >= 0 ? '+' : '';
      const above = p2.y <= p1.y;
      this.drawPillBadge(ctx, `${sign}${diffTxt} (${sign}${pct.toFixed(2)}%)`, xm, above ? y0 - 16 : y1 + 16, color, color, '#FFFFFF');
    }

    drawDateRange(ctx, pts, drawing, chart) {
      if (pts.length < 2) return;
      const o = this.toolOpts(drawing);
      const [p1, p2] = pts;
      const d1 = drawing.points[0];
      const d2 = drawing.points[1];
      const bars = this.pointIdx(d2, chart) - this.pointIdx(d1, chart);
      const color = bars >= 0 ? '#2962FF' : '#F23645';
      const x0 = Math.min(p1.x, p2.x);
      const x1 = Math.max(p1.x, p2.x);
      let y0 = Math.min(p1.y, p2.y);
      let y1 = Math.max(p1.y, p2.y);
      if (y1 - y0 < 30) { const m = (y0 + y1) / 2; y0 = m - 15; y1 = m + 15; }
      ctx.save();
      if (o.fill !== false) {
        ctx.fillStyle = withAlpha(color, 0.12);
        ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
      }
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.25;
      this.strokeSeg(ctx, p1.x, y0, p1.x, y1);
      this.strokeSeg(ctx, p2.x, y0, p2.x, y1);
      ctx.restore();
      this.hitArea(x0, y0, x1, y1);
      const ym = (y0 + y1) / 2;
      this.rangeArrow(ctx, { x: p1.x, y: ym }, { x: p2.x, y: ym }, color);
      let days = '';
      if (d1.date && d2.date) {
        const ms = Date.parse(d2.date) - Date.parse(d1.date);
        if (Number.isFinite(ms)) days = `, ${Math.round(ms / 86400000)}d`;
      }
      this.drawPillBadge(ctx, `${bars} bars${days}`, (x0 + x1) / 2, y1 + 16, color, color, '#FFFFFF');
    }

    drawEllipse(ctx, pts, drawing) {
      if (pts.length < 2) return;
      const o = this.toolOpts(drawing);
      const color = drawing.color || '#38BDF8';
      const [a, b] = pts;
      const cx = (a.x + b.x) / 2;
      const cy = (a.y + b.y) / 2;
      const rx = Math.abs(b.x - a.x) / 2;
      const ry = Math.abs(b.y - a.y) / 2;
      if (rx < 1 || ry < 1) {
        this.trendGuide(ctx, a, b, drawing);
        return;
      }
      ctx.save();
      if (o.fill !== false) {
        ctx.fillStyle = withAlpha(color, 0.12);
        ctx.beginPath();
        ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.strokeStyle = color;
      ctx.lineWidth = drawing.lineWidth || 1.5;
      this.applyLineStyle(ctx, drawing);
      this.strokeArc(ctx, cx, cy, rx, ry, 0, Math.PI * 2);
      ctx.restore();
      if (o.fill !== false) this.hitArea(cx - rx * 0.7, cy - ry * 0.7, cx + rx * 0.7, cy + ry * 0.7);
      if (drawing.text) this.levelText(ctx, drawing.text, cx, cy, '#F8FAFC', 'center', 'middle');
    }

    // A-B is one side; C sets the width (its distance from A-B, measured square to it)
    drawRotatedRectangle(ctx, pts, drawing) {
      if (pts.length < 2) return;
      if (pts.length < 3) {
        this.trendGuide(ctx, pts[0], pts[1], drawing);
        return;
      }
      const o = this.toolOpts(drawing);
      const color = drawing.color || '#38BDF8';
      const [a, b, c] = pts;
      const len = Math.hypot(b.x - a.x, b.y - a.y) || 1;
      const nx = -(b.y - a.y) / len;
      const ny = (b.x - a.x) / len;
      const w = (c.x - a.x) * nx + (c.y - a.y) * ny;
      const corners = [a, b, { x: b.x + nx * w, y: b.y + ny * w }, { x: a.x + nx * w, y: a.y + ny * w }];
      ctx.save();
      if (o.fill !== false) {
        ctx.fillStyle = withAlpha(color, 0.12);
        ctx.beginPath();
        corners.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
        ctx.closePath();
        ctx.fill();
      }
      ctx.strokeStyle = color;
      ctx.lineWidth = drawing.lineWidth || 1.5;
      this.applyLineStyle(ctx, drawing);
      for (let i = 0; i < 4; i++) {
        const p = corners[i];
        const q = corners[(i + 1) % 4];
        this.strokeSeg(ctx, p.x, p.y, q.x, q.y);
      }
      ctx.restore();
      if (drawing.text) {
        const cx = corners.reduce((s, p) => s + p.x, 0) / 4;
        const cy = corners.reduce((s, p) => s + p.y, 0) / 4;
        this.levelText(ctx, drawing.text, cx, cy, '#F8FAFC', 'center', 'middle');
      }
    }

    // A pointer from the anchored price / bar (A) to a text bubble (B)
    drawCallout(ctx, pts, drawing) {
      if (pts.length < 1) return;
      const o = this.toolOpts(drawing);
      const color = drawing.color || '#FBBF24';
      const a = pts[0];
      const b = pts[1] || { x: a.x + 60, y: a.y - 40 };
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.25;
      this.strokeSeg(ctx, a.x, a.y, b.x, b.y);
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(a.x, a.y, 3, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
      this.drawPillBadge(ctx, drawing.text || 'Callout', b.x, b.y,
        o.fill !== false ? withAlpha(color, 0.92) : 'rgba(14, 19, 31, 0.92)', color,
        o.fill !== false ? '#0E131F' : color, '600 11.5px "Outfit", sans-serif');
    }

    drawFlagMark(ctx, pts, drawing) {
      if (pts.length < 1) return;
      const color = drawing.color || '#F23645';
      const p = pts[0];
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.75;
      this.strokeSeg(ctx, p.x, p.y, p.x, p.y - 30);
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.moveTo(p.x, p.y - 30);
      ctx.lineTo(p.x + 18, p.y - 25);
      ctx.lineTo(p.x, p.y - 19);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
      this.hitArea(p.x - 3, p.y - 31, p.x + 19, p.y + 2);
      if (drawing.text) this.levelText(ctx, drawing.text, p.x + 22, p.y - 25, color, 'left', 'middle');
    }

    // Up arrow drawn under the anchored price (pointing at it), down arrow above it
    drawArrowMark(ctx, pts, drawing, up) {
      if (pts.length < 1) return;
      const color = drawing.color || (up ? '#00E676' : '#FF5252');
      const p = pts[0];
      const s = up ? 1 : -1;
      const tip = { x: p.x, y: p.y + s * 4 };
      const shape = [
        tip,
        { x: p.x + 9, y: tip.y + s * 11 },
        { x: p.x + 3.5, y: tip.y + s * 11 },
        { x: p.x + 3.5, y: tip.y + s * 26 },
        { x: p.x - 3.5, y: tip.y + s * 26 },
        { x: p.x - 3.5, y: tip.y + s * 11 },
        { x: p.x - 9, y: tip.y + s * 11 },
      ];
      ctx.save();
      ctx.fillStyle = color;
      ctx.beginPath();
      shape.forEach((q, i) => (i ? ctx.lineTo(q.x, q.y) : ctx.moveTo(q.x, q.y)));
      ctx.closePath();
      ctx.fill();
      ctx.restore();
      this.hitArea(p.x - 10, Math.min(tip.y, tip.y + s * 27), p.x + 10, Math.max(tip.y, tip.y + s * 27));
      if (drawing.text) this.levelText(ctx, drawing.text, p.x, tip.y + s * 30, color, 'center', up ? 'top' : 'bottom');
    }

    // Vertical lines every (B - A) bars from A, to the right edge
    drawCyclicLines(ctx, pts, drawing, chartArea, chart) {
      if (pts.length < 2) return;
      const i0 = this.pointIdx(drawing.points[0], chart);
      const step = Math.abs(this.pointIdx(drawing.points[1], chart) - i0);
      const color = drawing.color || '#38BDF8';
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = drawing.lineWidth || 1.25;
      this.applyLineStyle(ctx, drawing);
      if (step < 1) {
        this.strokeSeg(ctx, pts[0].x, chartArea.top, pts[0].x, chartArea.bottom);
        ctx.restore();
        return;
      }
      for (let k = 0; k < 400; k++) {
        const x = this.xOfIdx(i0 + k * step, chart);
        if (x > chartArea.right + 1) break;
        if (x < chartArea.left - 1) continue;
        this.strokeSeg(ctx, x, chartArea.top, x, chartArea.bottom);
      }
      ctx.restore();
      this.levelText(ctx, `${step} bars`, pts[0].x + 4, chartArea.top + 12, color, 'left', 'top');
    }

    // Half-ellipses spanning each (B - A)-bar cycle from A, as tall as the price move from A to B
    drawTimeCycles(ctx, pts, drawing, chartArea, chart) {
      if (pts.length < 2) return;
      const o = this.toolOpts(drawing);
      const i0 = this.pointIdx(drawing.points[0], chart);
      const step = Math.abs(this.pointIdx(drawing.points[1], chart) - i0);
      if (step < 1) return;
      const color = drawing.color || '#38BDF8';
      const baseY = pts[0].y;
      const up = pts[1].y <= baseY;
      const ry = Math.max(8, Math.abs(pts[1].y - baseY));
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = drawing.lineWidth || 1.25;
      this.applyLineStyle(ctx, drawing);
      for (let k = 0; k < 200; k++) {
        const xa = this.xOfIdx(i0 + k * step, chart);
        const xb = this.xOfIdx(i0 + (k + 1) * step, chart);
        if (xa > chartArea.right) break;
        if (xb < chartArea.left) continue;
        const cx = (xa + xb) / 2;
        const rx = (xb - xa) / 2;
        const a0 = up ? Math.PI : 0;
        const a1 = up ? 2 * Math.PI : Math.PI;
        if (o.fill !== false) {
          ctx.fillStyle = withAlpha(color, k % 2 ? 0.05 : 0.1);
          ctx.beginPath();
          ctx.ellipse(cx, baseY, rx, ry, 0, a0, a1);
          ctx.closePath();
          ctx.fill();
        }
        this.strokeArc(ctx, cx, baseY, rx, ry, a0, a1);
      }
      ctx.restore();
    }

    // A sine wave with A and B as consecutive extremes (half a period apart), across the whole chart
    drawSineLine(ctx, pts, drawing, chartArea) {
      if (pts.length < 2) return;
      const [a, b] = pts;
      const half = b.x - a.x;
      if (Math.abs(half) < 2) {
        this.trendGuide(ctx, a, b, drawing);
        return;
      }
      const mid = (a.y + b.y) / 2;
      const amp = (a.y - b.y) / 2;
      const poly = [];
      for (let x = chartArea.left; x <= chartArea.right; x += 2) {
        poly.push({ x, y: mid + amp * Math.cos(Math.PI * (x - a.x) / half) });
      }
      ctx.save();
      ctx.strokeStyle = drawing.color || '#38BDF8';
      ctx.lineWidth = drawing.lineWidth || 1.5;
      this.applyLineStyle(ctx, drawing);
      ctx.beginPath();
      poly.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
      ctx.stroke();
      ctx.restore();
      this.hitPoly(poly);
    }

    // Shift while placing or dragging a point: snap the segment from the anchor to the nearest 45° on screen
    shiftSnap(pt, anchor, chart) {
      if (!anchor) return pt;
      const ap = this.dataToPixel(anchor, chart);
      if (!ap || !ap.valid) return pt;
      const dx = pt.x - ap.x;
      const dy = pt.y - ap.y;
      if (Math.hypot(dx, dy) < 2) return pt;
      const step = Math.PI / 4;
      const k = Math.round(Math.atan2(dy, dx) / step);
      const ang = k * step;
      if (k % 2 === 0) {
        // horizontal (same price) or vertical (same bar)
        return (k % 4 === 0) ? { x: pt.x, y: ap.y } : { x: ap.x, y: pt.y };
      }
      // diagonal: stay on the pointer's bar, move the price onto the 45° line
      return { x: pt.x, y: ap.y + Math.tan(ang) * dx };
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
