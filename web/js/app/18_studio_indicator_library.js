// =========================================================================
// STUDIO INDICATOR LIBRARY: 100+ indicators (web/js/studio_indicators.js) in the indicator picker, plotted as
// overlays on the price chart or each in its own stacked pane under it, with editable settings (⚙ on the chip).
// Plain browser script (not an ES module); runs after 15_studio_vpvr_overlays.js, whose catalog, settings popover and
// saved parameters ('studio_ind_params') it reuses.
// =========================================================================

(function (window) {
  'use strict';

  const Lib = window.StudioIndicators;
  if (!Lib) {
    console.warn('Studio indicator library: studio_indicators.js did not load');
    return;
  }

  const FAVORITES = ['lib_rsi', 'lib_macd', 'lib_bbands', 'lib_ema', 'lib_adx', 'lib_obv', 'lib_stoch', 'lib_atr'];

  function overlays() {
    return window.StudioVpvrOverlays || null;
  }

  // ---------------------------------------------------------------------------
  // 0. Warm-up history: the server sends the daily bars BEFORE the visible window (data.history). Indicators run on
  //    those bars + the window (resampled to 1W / 1M like the chart), so they start at the asset's first bar and are
  //    settled on the first visible bar whatever the horizon. The window itself is used as it is (replay cut, live
  //    last bar), so nothing after the last visible bar is ever used. Shared with charts.js and the pro overlays.
  // ---------------------------------------------------------------------------
  const warmCache = new WeakMap();
  function warmHistory(data) {
    if (!data || !data.ohlcv || !Array.isArray(data.ohlcv.close) || !Array.isArray(data.dates)) return null;
    const cached = warmCache.get(data.ohlcv);
    if (cached !== undefined) return cached;
    let res = null;
    try {
      res = buildWarm(data);
    } catch (err) {
      console.warn('Studio warm-up history failed:', err);
      res = null;
    }
    warmCache.set(data.ohlcv, res);
    return res;
  }

  function buildWarm(data) {
    const h = data.history;
    const n = data.dates.length;
    if (!h || !Array.isArray(h.dates) || !h.dates.length || !n || data.ohlcv.close.length !== n) return null;
    const iv = String(data.interval || data._aggregatedInterval || '1d').toLowerCase();
    const aggregated = iv === '1w' || iv === '1m';

    // Daily history bars that lie wholly before the window's first bar (its first period for 1W / 1M)
    let cut = 0;
    if (aggregated) {
      const keyOf = window.getStudioPeriodKey;
      const firstKey = (data.period_keys && data.period_keys[0]) || (keyOf ? keyOf(data.dates[0], iv) : null);
      if (!keyOf || !firstKey) return null;
      while (cut < h.dates.length && keyOf(h.dates[cut], iv) < firstKey) cut++;
    } else {
      while (cut < h.dates.length && h.dates[cut] < data.dates[0]) cut++;
    }
    if (!cut) return null;
    const pick = (k) => (Array.isArray(h[k]) && h[k].length === h.dates.length ? h[k].slice(0, cut) : null);
    let pre = { dates: h.dates.slice(0, cut), open: pick('open'), high: pick('high'), low: pick('low'), close: pick('close'), volume: pick('volume') };
    if (!pre.close) return null;
    if (aggregated) {
      if (typeof window.aggregateStudioData !== 'function') return null;
      const agg = window.aggregateStudioData({
        dates: pre.dates,
        max_price: 1,
        ohlcv: { open: pre.open || pre.close, high: pre.high || pre.close, low: pre.low || pre.close, close: pre.close, volume: pre.volume || [] },
      }, iv);
      if (!agg || !agg.ohlcv) return null;
      pre = { dates: agg.dates, open: agg.ohlcv.open, high: agg.ohlcv.high, low: agg.ohlcv.low, close: agg.ohlcv.close, volume: agg.ohlcv.volume };
    }
    const offset = pre.dates.length;
    const o = data.ohlcv;
    const join = (a, b) => (Array.isArray(b) && b.length === n ? (Array.isArray(a) && a.length === offset ? a : new Array(offset).fill(null)).concat(b) : null);
    const ohlcv = {
      open: join(pre.open, o.open) || join(pre.close, o.close),
      high: join(pre.high, o.high) || join(pre.close, o.close),
      low: join(pre.low, o.low) || join(pre.close, o.close),
      close: join(pre.close, o.close),
      volume: (Array.isArray(o.volume) && o.volume.length === n) ? join(pre.volume, o.volume) : [],
    };
    return { ohlcv, dates: pre.dates.concat(data.dates), offset, n: offset + n };
  }

  // Cut a full-history result back to the visible window: every array of `fullLen` values keeps its last part
  function sliceToWindow(values, offset, fullLen) {
    if (Array.isArray(values)) return values.length === fullLen ? values.slice(offset) : values;
    if (!values || typeof values !== 'object') return values;
    const out = {};
    Object.keys(values).forEach((k) => {
      const v = values[k];
      out[k] = Array.isArray(v) && v.length === fullLen ? v.slice(offset) : v;
    });
    return out;
  }

  window.StudioWarmHistory = { get: warmHistory, sliceToWindow };

  // ---------------------------------------------------------------------------
  // 1. Register every library indicator in the shared catalog / settings schemas
  // ---------------------------------------------------------------------------
  function registerLibrary() {
    const ov = overlays();
    if (!ov || !Array.isArray(ov.PRO_CATALOG_ITEMS)) return false;
    const have = new Set(ov.PRO_CATALOG_ITEMS.map((i) => i && i.id));
    Lib.LIBRARY.forEach((spec) => {
      if (!have.has(spec.id)) {
        ov.PRO_CATALOG_ITEMS.push({
          id: spec.id,
          name: spec.name,
          category: spec.category,
          description: `${spec.description} ${spec.overlay ? '(on the price chart)' : '(own pane below the chart)'}`,
          type: 'library',
          defaultColor: (spec.outputs[0] && spec.outputs[0].color) || '#38BDF8',
          defaultPanel: spec.overlay ? 'overlay' : 'subplot',
          favorite: FAVORITES.includes(spec.id),
        });
      }
      ov.PRO_PARAM_SCHEMAS[spec.id] = spec.params.map((f) => Object.assign({}, f));
      ov.DEFAULT_INDICATOR_PARAMS[spec.id] = Lib.defaults(spec.id);
    });
    if (typeof ov.ensureProIndicatorsInCatalog === 'function') ov.ensureProIndicatorsInCatalog();
    return true;
  }

  function paramsOf(id) {
    const ov = overlays();
    if (ov && typeof ov.getIndicatorParams === 'function') return Object.assign(Lib.defaults(id), ov.getIndicatorParams(id));
    return Lib.defaults(id);
  }

  // ---------------------------------------------------------------------------
  // 2. Computation cache (per OHLCV object, so a new asset / horizon / bar interval / replay step recomputes).
  //    Computed on the warm-up history + window, then cut back to the window.
  // ---------------------------------------------------------------------------
  const cache = new WeakMap();
  function computeFor(data, id) {
    const ohlcv = data && data.ohlcv;
    if (!ohlcv || !Array.isArray(ohlcv.close)) return null;
    const params = paramsOf(id);
    const key = `${id}|${JSON.stringify(params)}|${ohlcv.close.length}`;
    let m = cache.get(ohlcv);
    if (!m) {
      m = new Map();
      cache.set(ohlcv, m);
    }
    if (!m.has(key)) {
      try {
        const warm = warmHistory(data);
        m.set(key, warm
          ? sliceToWindow(Lib.compute(id, warm.ohlcv, params), warm.offset, warm.n)
          : Lib.compute(id, ohlcv, params));
      } catch (err) {
        console.warn(`Indicator ${id} failed:`, err);
        m.set(key, {});
      }
    }
    return { values: m.get(key), params, label: Lib.label(id, params) };
  }

  function withAlpha(color, a) {
    const m = /^#?([0-9a-f]{6})$/i.exec(String(color || ''));
    if (!m) return color;
    const n = parseInt(m[1], 16);
    return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${a})`;
  }

  // Right-align a series of nHist values into an array of `total` slots (the rest null)
  function place(arr, nHist, total) {
    const out = new Array(total).fill(null);
    if (!Array.isArray(arr)) return out;
    const off = nHist - arr.length;
    for (let i = 0; i < arr.length; i++) {
      const j = i + off;
      if (j >= 0 && j < nHist && j < total) out[j] = arr[i];
    }
    return out;
  }

  function outputColor(indObj, out, idx) {
    return idx === 0 && indObj.color ? indObj.color : out.color;
  }

  // Chart.js dataset for one output line / histogram / dots
  function makeDataset(indObj, spec, out, idx, values, extra) {
    const color = outputColor(indObj, out, idx);
    const ds = Object.assign({
      label: idx === 0 ? extra.label : `${extra.label} · ${out.label}`,
      indicatorId: indObj.id,
      libOutput: out.key,
      data: values,
      borderColor: color,
      backgroundColor: color,
      borderWidth: out.width || 1.5,
      pointRadius: 0,
      pointHoverRadius: 0,
      fill: false,
      tension: 0,
      spanGaps: !!out.spanGaps,
      order: 9,
      hideInLegend: idx > 0,
    }, extra.dataset || {});
    if (out.dash) ds.borderDash = out.dash;
    if (out.style === 'step') ds.stepped = true;
    if (out.style === 'dots') {
      ds.showLine = false;
      ds.pointRadius = out.radius || 2;
      ds.pointHoverRadius = (out.radius || 2) + 1;
      ds.pointStyle = out.triangle ? 'triangle' : 'circle';
      if (out.triangle === 'down') ds.rotation = 180;
      ds.pointBackgroundColor = color;
      ds.pointBorderColor = color;
    }
    if (out.style === 'area') {
      ds.fill = { target: { value: 0 } };
      ds.backgroundColor = withAlpha(color, 0.18);
    }
    if (out.style === 'hist') {
      ds.type = 'bar';
      ds.borderWidth = 0;
      ds.barPercentage = 1.0;
      ds.categoryPercentage = 0.9;
      const neg = out.colorNeg || out.colorFalling || null;
      ds.backgroundColor = values.map((v, i) => {
        if (v === null || v === undefined) return 'transparent';
        if (out.colorFalling) {
          const p = values[i - 1];
          return withAlpha(p !== null && p !== undefined && v < p ? out.colorFalling : color, 0.75);
        }
        return withAlpha(neg && v < 0 ? neg : color, 0.7);
      });
    }
    return ds;
  }

  // ---------------------------------------------------------------------------
  // 3. Price chart: overlays (and pane indicators the user moved onto the chart, scaled to 0-100%)
  // ---------------------------------------------------------------------------
  function mainChartHook(data, layerConfig, datasets, helpers) {
    const list = (layerConfig && layerConfig.activeIndicators) || [];
    if (!list.length || !data || !data.ohlcv) return;
    const nHist = helpers.nHist || (data.dates || []).length;
    const total = helpers.totalLen || nHist;
    const maxPrice = helpers.maxPrice || data.max_price || 1;
    const base = helpers.basePrice || 1;
    const toDisplay = (v) => {
      if (v === null || v === undefined) return null;
      if (helpers.isNorm) return v / maxPrice;
      if (helpers.isPct) return (v / base - 1) * 100;
      if (helpers.isLog && v <= 0) return null;
      return v;
    };

    list.forEach((indObj) => {
      if (!indObj || indObj.visible === false || !Lib.has(indObj.id)) return;
      if (indObj.panel === 'subplot' || indObj.panel === 'sub') return;
      const spec = Lib.get(indObj.id);
      const res = computeFor(data, indObj.id);
      if (!res) return;

      if (spec.overlay) {
        const startIdx = datasets.length;
        const keyIndex = {};
        spec.outputs.forEach((out, idx) => {
          const raw = res.values[out.key];
          if (!raw) return;
          keyIndex[out.key] = datasets.length;
          datasets.push(makeDataset(indObj, spec, out, idx, place(raw.map(toDisplay), nHist, total), { label: res.label }));
        });
        (spec.fills || []).forEach((f) => {
          const a = keyIndex[f.from];
          const b = keyIndex[f.to];
          if (a === undefined || b === undefined) return;
          datasets[a].fill = { target: b };
          datasets[a].backgroundColor = indObj.color ? withAlpha(indObj.color, 0.07) : f.color;
        });
        if (datasets.length === startIdx) return;
        return;
      }

      // A pane indicator moved onto the price chart: min-max scaled like the other indicator features
      const outs = spec.outputs.filter((o) => Array.isArray(res.values[o.key]));
      let lo = Infinity;
      let hi = -Infinity;
      outs.forEach((o) => res.values[o.key].forEach((v) => {
        if (v !== null && Number.isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
      }));
      if (!(hi > lo)) return;
      outs.forEach((out, idx) => {
        const raw = res.values[out.key];
        const scaled = raw.map((v) => (v === null ? null : (v - lo) / (hi - lo)));
        const ds = makeDataset(indObj, spec, out, idx, place(scaled, nHist, total), {
          label: res.label,
          dataset: { yAxisID: helpers.isNorm ? 'y' : 'yNorm', isIndicator: true, isNormalizedScale: true, rawData: place(raw, nHist, total) },
        });
        if (ds.type === 'bar') ds.type = 'line';
        datasets.push(ds);
      });
    });
  }

  // ---------------------------------------------------------------------------
  // 4. Subplot card: every library indicator gets its own stacked pane (Chart.js stacked y-axes)
  // ---------------------------------------------------------------------------
  function paneHook(data, layerConfig, datasets, helpers, scales) {
    const list = ((layerConfig && layerConfig.activeIndicators) || []).filter((i) => i && i.visible !== false && Lib.has(i.id) && (i.panel === 'subplot' || i.panel === 'sub'));
    if (!list.length || !helpers.panes || !helpers.paneAxis) return;
    const total = (helpers.dates || []).length;
    const nHist = helpers.nHist || total;

    // charts.js owns the pane list (volume, model features, these), their axes, the labels and the card height
    list.forEach((indObj, k) => {
      const spec = Lib.get(indObj.id);
      const res = computeFor(data, indObj.id);
      if (!res) return;
      const axisId = `yLib_${k}`;
      const outs = [];
      spec.outputs.forEach((out, idx) => {
        const raw = res.values[out.key];
        if (!raw) return;
        const ds = makeDataset(indObj, spec, out, idx, place(raw, nHist, total), {
          label: res.label,
          dataset: { yAxisID: axisId, hideInLegend: true, order: out.style === 'hist' ? 2 : 1 },
        });
        datasets.push(ds);
        outs.push({ label: out.label, color: outputColor(indObj, out, idx), data: ds.data });
      });
      const pane = { axisId, label: res.label, outs, levels: spec.levels || [], band: spec.band || null };
      const axis = helpers.paneAxis(pane, helpers.panes.length);
      if (spec.range) Object.assign(axis, { min: spec.range[0], max: spec.range[1], grace: 0 });
      scales[axisId] = axis;
      helpers.panes.push(pane);
    });
  }


  // ---------------------------------------------------------------------------
  // 5. Install
  // ---------------------------------------------------------------------------
  window.StudioDatasetHooks = window.StudioDatasetHooks || [];
  if (!window.StudioDatasetHooks.some((fn) => fn && fn._isIndicatorLibraryHook)) {
    mainChartHook._isIndicatorLibraryHook = true;
    window.StudioDatasetHooks.push(mainChartHook);
  }
  window.StudioOscHooks = window.StudioOscHooks || [];
  if (!window.StudioOscHooks.some((fn) => fn && fn._isIndicatorLibraryHook)) {
    paneHook._isIndicatorLibraryHook = true;
    window.StudioOscHooks.push(paneHook);
  }

  if (!registerLibrary() && typeof document !== 'undefined') {
    document.addEventListener('DOMContentLoaded', registerLibrary);
  }

  window.StudioIndicatorLibrary = { registerLibrary, computeFor, mainChartHook, paneHook };
})(window);
