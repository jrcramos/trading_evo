// =========================================================================
// STUDIO CHART TYPES, 1D/1W/1M AGGREGATION, LOG/PCT SCALES & AXIS DRAG/PAN
// =========================================================================

(function initStudioScalesTypesModule() {
  const BAR_INTERVAL_STORAGE_KEY = 'studio_bar_interval';
  const VALID_INTERVALS = new Set(['1d', '1w', '1m']);
  const VALID_SCALE_MODES = new Set(['price', 'norm', 'log', 'pct']);
  const VALID_CHART_TYPES = new Set([
    'candlestick',
    'line',
    'heikin_ashi',
    'hollow_candles',
    'ohlc_bars',
    'baseline',
    'step_line',
    'columns',
    'high_low',
  ]);

  function getStoredInterval() {
    try {
      const saved = String(localStorage.getItem(BAR_INTERVAL_STORAGE_KEY) || '1d').toLowerCase();
      return VALID_INTERVALS.has(saved) ? saved : '1d';
    } catch (e) {
      return '1d';
    }
  }

  function getStudioBarInterval() {
    const st = (typeof window !== 'undefined') ? window.StudioState : null;
    if (st && st.barInterval && VALID_INTERVALS.has(String(st.barInterval).toLowerCase())) {
      return String(st.barInterval).toLowerCase();
    }
    return getStoredInterval();
  }

  function getIsoWeekKey(dateStr) {
    const m = String(dateStr || '').match(/^(\d{4})-(\d{2})-(\d{2})/);
    if (!m) return String(dateStr || '');
    const d = new Date(Date.UTC(Number(m[1]), Number(m[2]) - 1, Number(m[3])));
    const dayNum = d.getUTCDay() || 7;
    d.setUTCDate(d.getUTCDate() + 4 - dayNum);
    const yearStart = new Date(Date.UTC(d.getUTCFullYear(), 0, 1));
    const weekNo = Math.ceil((((d - yearStart) / 86400000) + 1) / 7);
    return `${d.getUTCFullYear()}-W${String(weekNo).padStart(2, '0')}`;
  }

  function getMonthKey(dateStr) {
    const m = String(dateStr || '').match(/^(\d{4}-\d{2})/);
    return m ? m[1] : String(dateStr || '');
  }

  function alignSeriesToLength(arr, targetLen) {
    const out = new Array(targetLen).fill(null);
    if (!Array.isArray(arr) || arr.length === 0) return out;
    if (arr.length === targetLen) {
      for (let i = 0; i < targetLen; i++) {
        out[i] = (arr[i] !== undefined && arr[i] !== null && !Number.isNaN(arr[i])) ? arr[i] : null;
      }
    } else if (arr.length < targetLen) {
      const offset = targetLen - arr.length;
      for (let i = 0; i < arr.length; i++) {
        out[offset + i] = (arr[i] !== undefined && arr[i] !== null && !Number.isNaN(arr[i])) ? arr[i] : null;
      }
    } else {
      const offset = arr.length - targetLen;
      for (let i = 0; i < targetLen; i++) {
        out[i] = (arr[offset + i] !== undefined && arr[offset + i] !== null && !Number.isNaN(arr[offset + i])) ? arr[offset + i] : null;
      }
    }
    return out;
  }

  function aggregateStudioData(rawData, interval) {
    if (!rawData || !Array.isArray(rawData.dates) || rawData.dates.length === 0 || !rawData.ohlcv) {
      return rawData;
    }
    const iv = String(interval || '1d').toLowerCase();
    if (iv !== '1w' && iv !== '1m') {
      return rawData;
    }

    const keyFn = (iv === '1w') ? getIsoWeekKey : getMonthKey;
    const rawDates = rawData.dates;
    const nDaily = rawDates.length;
    const rawClose = rawData.ohlcv.close || [];
    const rawOpen = rawData.ohlcv.open || rawClose;
    const rawHigh = rawData.ohlcv.high || rawClose;
    const rawLow = rawData.ohlcv.low || rawClose;
    const rawVol = rawData.ohlcv.volume || [];

    const buckets = [];
    const bucketMap = new Map();
    for (let i = 0; i < nDaily; i++) {
      const key = keyFn(rawDates[i]);
      let b = bucketMap.get(key);
      if (!b) {
        b = { key, indices: [] };
        bucketMap.set(key, b);
        buckets.push(b);
      }
      b.indices.push(i);
    }

    const aggDates = [];
    const periodKeys = [];
    const aggOpen = [];
    const aggHigh = [];
    const aggLow = [];
    const aggClose = [];
    const aggVol = [];

    buckets.forEach((b) => {
      const idxs = b.indices;
      aggDates.push(rawDates[idxs[idxs.length - 1]]);
      periodKeys.push(b.key);

      let bOpen = null;
      let bHigh = -Infinity;
      let bLow = Infinity;
      let bClose = null;
      let bVol = 0;
      let hasVol = false;

      for (let j = 0; j < idxs.length; j++) {
        const idx = idxs[j];
        const c = rawClose[idx];
        const o = (rawOpen[idx] !== undefined && rawOpen[idx] !== null) ? rawOpen[idx] : c;
        const h = (rawHigh[idx] !== undefined && rawHigh[idx] !== null) ? rawHigh[idx] : (Number.isFinite(o) && Number.isFinite(c) ? Math.max(o, c) : (o ?? c));
        const l = (rawLow[idx] !== undefined && rawLow[idx] !== null) ? rawLow[idx] : (Number.isFinite(o) && Number.isFinite(c) ? Math.min(o, c) : (o ?? c));
        const v = rawVol[idx];

        if (bOpen === null && o !== null && o !== undefined && Number.isFinite(Number(o))) {
          bOpen = Number(o);
        }
        if (h !== null && h !== undefined && Number.isFinite(Number(h)) && Number(h) > bHigh) {
          bHigh = Number(h);
        }
        if (l !== null && l !== undefined && Number.isFinite(Number(l)) && Number(l) < bLow) {
          bLow = Number(l);
        }
        if (c !== null && c !== undefined && Number.isFinite(Number(c))) {
          bClose = Number(c);
        }
        if (v !== null && v !== undefined && Number.isFinite(Number(v))) {
          bVol += Number(v);
          hasVol = true;
        }
      }

      if (bOpen === null) bOpen = bClose;
      if (bClose === null) bClose = bOpen;
      const finalHigh = Number.isFinite(bHigh) ? bHigh : (bClose ?? bOpen);
      const finalLow = Number.isFinite(bLow) ? bLow : (bClose ?? bOpen);

      aggOpen.push(bOpen);
      aggHigh.push(finalHigh);
      aggLow.push(finalLow);
      aggClose.push(bClose);
      aggVol.push(hasVol ? bVol : (rawVol.length > 0 ? 0 : null));
    });

    const validCloses = aggClose.filter(v => v !== null && v !== undefined && Number.isFinite(v));
    const computedMax = validCloses.length > 0 ? Math.max(...validCloses) : 1.0;
    const maxPrice = (rawData.max_price && rawData.max_price > 0) ? rawData.max_price : (computedMax > 0 ? computedMax : 1.0);
    const norm = (v) => (v !== null && v !== undefined && Number.isFinite(v) ? Number((v / maxPrice).toFixed(5)) : null);

    const aggIndicators = {};
    if (rawData.indicators && typeof rawData.indicators === 'object') {
      Object.keys(rawData.indicators).forEach((k) => {
        const src = rawData.indicators[k];
        if (!Array.isArray(src)) {
          aggIndicators[k] = src;
          return;
        }
        const aligned = alignSeriesToLength(src, nDaily);
        const resampled = new Array(buckets.length).fill(null);
        for (let bi = 0; bi < buckets.length; bi++) {
          const idxs = buckets[bi].indices;
          let lastVal = null;
          for (let j = idxs.length - 1; j >= 0; j--) {
            const val = aligned[idxs[j]];
            if (val !== null && val !== undefined && !Number.isNaN(val)) {
              lastVal = val;
              break;
            }
          }
          resampled[bi] = lastVal;
        }
        aggIndicators[k] = resampled;
      });
    }

    return {
      ...rawData,
      bars_count: aggDates.length,
      dates: aggDates,
      period_keys: periodKeys,
      interval: iv,
      max_price: maxPrice,
      ohlcv: {
        open: aggOpen,
        high: aggHigh,
        low: aggLow,
        close: aggClose,
        volume: rawVol.length > 0 ? aggVol : [],
      },
      ohlcv_norm: {
        open: aggOpen.map(norm),
        high: aggHigh.map(norm),
        low: aggLow.map(norm),
        close: aggClose.map(norm),
      },
      indicators: aggIndicators,
      _isAggregated: true,
      _aggregatedInterval: iv,
      _sourceRaw: rawData,
    };
  }

  function ensureStudioIntervalData() {
    const st = (typeof window !== 'undefined') ? window.StudioState : null;
    if (!st || !st.data || !Array.isArray(st.data.dates)) return null;
    const cur = st.data;
    const isReplayActive = !!(
      cur._isReplaySlice ||
      (typeof window !== 'undefined' && window.ReplayState && window.ReplayState.active)
    );
    if (!cur._isAggregated && !isReplayActive) {
      st._rawDailyData = cur;
    }
    const raw = cur._isAggregated ? (cur._sourceRaw || st._rawDailyData || cur) : cur;
    if (!isReplayActive && !raw._isAggregated) {
      st._rawDailyData = raw;
    }
    const iv = getStudioBarInterval();
    st.barInterval = iv;

    if (iv === '1d') {
      if (st.data !== raw) {
        st.data = raw;
      }
      return raw;
    }
    if (cur._isAggregated && cur._aggregatedInterval === iv && cur._sourceRaw === raw) {
      return cur;
    }
    const agg = aggregateStudioData(raw, iv);
    st.data = agg;
    return agg;
  }

  function syncIntervalButtons() {
    if (typeof document === 'undefined') return;
    const iv = getStudioBarInterval();
    const wrap = document.getElementById('studio-interval-switch');
    if (!wrap) return;
    wrap.querySelectorAll('[data-interval]').forEach((btn) => {
      const bIv = String(btn.getAttribute('data-interval') || '').toLowerCase();
      btn.classList.toggle('active', bIv === iv);
    });
  }

  function syncChartTypeButtons() {
    if (typeof document === 'undefined') return;
    const st = (typeof window !== 'undefined') ? window.StudioState : null;
    const activeType = (st && VALID_CHART_TYPES.has(st.chartType)) ? st.chartType : 'candlestick';
    const wrap = document.getElementById('studio-chart-type-switch');
    if (!wrap) return;
    wrap.querySelectorAll('[data-chart-type]').forEach((btn) => {
      const bt = btn.getAttribute('data-chart-type');
      btn.classList.toggle('active', bt === activeType);
    });
  }

  function syncAutoScaleButton() {
    if (typeof document === 'undefined') return;
    const btnAuto = document.getElementById('btn-scale-auto');
    if (!btnAuto) return;
    const chart = (typeof window !== 'undefined') ? window.studioMainChartInstance : null;
    const isManual = !!(chart && chart.$manualYScale);
    btnAuto.classList.toggle('active', !isManual);
    syncYRangeInputs();
    const de = window.DrawingEngine;
    if (chart && de && typeof de.updateResetZoomButton === 'function') {
      const xo = chart.options?.scales?.x || {};
      de.updateResetZoomButton(xo.min !== undefined && xo.min !== null);
    }
  }
  if (typeof window !== 'undefined') window.studioSyncAutoScaleButton = syncAutoScaleButton;

  function syncScaleButtons() {
    if (typeof document === 'undefined') return;
    const st = (typeof window !== 'undefined') ? window.StudioState : null;
    const activeScale = (st && VALID_SCALE_MODES.has(st.scaleMode)) ? st.scaleMode : 'price';
    const wrap = document.getElementById('studio-scale-switch');
    if (!wrap) return;
    wrap.querySelectorAll('[data-scale]').forEach((btn) => {
      const bs = btn.getAttribute('data-scale');
      btn.classList.toggle('active', bs === activeScale);
    });
    syncAutoScaleButton();
  }

  function syncAllToolbarStates() {
    syncIntervalButtons();
    syncChartTypeButtons();
    syncScaleButtons();
  }

  function setStudioBarInterval(interval) {
    const iv = VALID_INTERVALS.has(String(interval || '').toLowerCase())
      ? String(interval).toLowerCase()
      : '1d';
    try {
      localStorage.setItem(BAR_INTERVAL_STORAGE_KEY, iv);
    } catch (e) {}

    const st = (typeof window !== 'undefined') ? window.StudioState : null;
    if (st) {
      st.barInterval = iv;
      if (st.data && st.data._isAggregated && st.data._sourceRaw) {
        st.data = st.data._sourceRaw;
      } else if (!st.data && st._rawDailyData && !st._rawDailyData._isAggregated) {
        st.data = st._rawDailyData;
      }
      if (window.studioMainChartInstance) {
        window.studioMainChartInstance.$studioViewKey = null;
      }
      ensureStudioIntervalData();
    }

    syncIntervalButtons();

    if (st && st.data) {
      if (typeof window.updateStudioReadouts === 'function') {
        window.updateStudioReadouts(st.data);
      }
      if (typeof window.triggerStudioReRender === 'function') {
        window.triggerStudioReRender();
      }
    }
    if (typeof window.showToast === 'function') {
      window.showToast(`Bar interval set to ${iv.toUpperCase()}`, 'info');
    }
  }

  function setStudioChartType(chartType) {
    const ct = VALID_CHART_TYPES.has(chartType) ? chartType : 'candlestick';
    const st = (typeof window !== 'undefined') ? window.StudioState : null;
    if (st) {
      st.chartType = ct;
    }
    try {
      localStorage.setItem('studio_chart_type', ct);
    } catch (e) {}
    syncChartTypeButtons();
    if (typeof window.triggerStudioReRender === 'function') {
      window.triggerStudioReRender();
    }
  }

  function setStudioScaleMode(scaleMode) {
    const sm = VALID_SCALE_MODES.has(scaleMode) ? scaleMode : 'price';
    const st = (typeof window !== 'undefined') ? window.StudioState : null;
    if (st) {
      st.scaleMode = sm;
    }
    try {
      localStorage.setItem('studio_scale_mode', sm);
    } catch (e) {}
    if (typeof window !== 'undefined' && window.studioMainChartInstance) {
      window.studioMainChartInstance.$manualYScale = null;
    }
    syncScaleButtons();
    if (typeof window.triggerStudioReRender === 'function') {
      window.triggerStudioReRender();
    }
  }

  function toggleAutoYScale() {
    const chart = (typeof window !== 'undefined') ? window.studioMainChartInstance : null;
    if (!chart) return;
    const yOpts = chart.options?.scales?.y;
    const yScale = chart.scales?.y;

    if (chart.$manualYScale) {
      chart.$manualYScale = null;
      const xOpts = chart.options?.scales?.x;
      const hasXBounds = !!(
        xOpts &&
        xOpts.min !== undefined && xOpts.min !== null &&
        xOpts.max !== undefined && xOpts.max !== null
      );
      if (typeof window.studioFitPriceAxis === 'function') {
        if (hasXBounds) {
          window.studioFitPriceAxis(chart, xOpts.min, xOpts.max);
        } else {
          window.studioFitPriceAxis(chart, null, null);
        }
      }
      if (typeof chart.update === 'function') chart.update('none');
      if (window.DrawingEngine && typeof window.DrawingEngine.redraw === 'function') {
        window.DrawingEngine.redraw();
      }
      if (typeof window.showToast === 'function') {
        window.showToast('Auto Y price scale enabled', 'info');
      }
    } else {
      const curMin = (yOpts && yOpts.min !== undefined && yOpts.min !== null) ? Number(yOpts.min) : Number(yScale?.min);
      const curMax = (yOpts && yOpts.max !== undefined && yOpts.max !== null) ? Number(yOpts.max) : Number(yScale?.max);
      if (Number.isFinite(curMin) && Number.isFinite(curMax)) {
        setManualY(chart, curMin, curMax, true);
      } else {
        chart.$manualYScale = { fixed: true };
      }
      if (typeof window.showToast === 'function') {
        window.showToast('Locked manual Y price scale', 'info');
      }
    }
    syncAutoScaleButton();
  }

  function injectStudioToolbarControls() {
    if (typeof document === 'undefined') return;
    const assetControl = document.querySelector('#tab-studio .studio-asset-control');
    if (!assetControl) return;

    // 1. Interval switch: 1D / 1W / 1M
    if (!document.getElementById('studio-interval-switch')) {
      const ivSwitch = document.createElement('div');
      ivSwitch.className = 'studio-interval-switch studio-horizon-pills';
      ivSwitch.id = 'studio-interval-switch';

      const intervals = [
        { id: 'btn-interval-1d', val: '1d', label: '1D', title: 'Daily bars (1D)', def: true },
        { id: 'btn-interval-1w', val: '1w', label: '1W', title: 'Weekly bars (1W)', def: false },
        { id: 'btn-interval-1m', val: '1m', label: '1M', title: 'Monthly bars (1M)', def: false },
      ];
      intervals.forEach((item) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = `studio-interval-btn studio-hz-btn${item.def ? ' active' : ''}`;
        btn.id = item.id;
        btn.setAttribute('data-interval', item.val);
        btn.title = item.title;
        btn.textContent = item.label;
        btn.addEventListener('click', () => setStudioBarInterval(item.val));
        ivSwitch.appendChild(btn);
      });

      const horizonPills = document.getElementById('studio-horizon-pills');
      if (horizonPills && horizonPills.parentElement === assetControl) {
        if (horizonPills.nextSibling) {
          assetControl.insertBefore(ivSwitch, horizonPills.nextSibling);
        } else {
          assetControl.appendChild(ivSwitch);
        }
      } else {
        assetControl.appendChild(ivSwitch);
      }
    }

    // 2. Extra Chart Type buttons inside #studio-chart-type-switch
    const chartTypeSwitch = document.getElementById('studio-chart-type-switch');
    if (chartTypeSwitch) {
      const extraTypes = [
        { id: 'btn-chart-heikin-ashi', type: 'heikin_ashi', label: 'Heikin Ashi', title: 'Heikin Ashi smoothed candlesticks' },
        { id: 'btn-chart-hollow', type: 'hollow_candles', label: 'Hollow', title: 'Hollow Candlesticks' },
        { id: 'btn-chart-ohlc', type: 'ohlc_bars', label: 'OHLC Bars', title: 'OHLC Bar Chart' },
        { id: 'btn-chart-baseline', type: 'baseline', label: 'Baseline', title: 'Baseline Split Area Chart' },
        { id: 'btn-chart-step', type: 'step_line', label: 'Step', title: 'Step Line (close held flat until the next bar)' },
        { id: 'btn-chart-columns', type: 'columns', label: 'Columns', title: 'Columns: one bar per close, green up / red down' },
        { id: 'btn-chart-highlow', type: 'high_low', label: 'High-Low', title: 'High-Low bars (range of each bar)' },
      ];
      extraTypes.forEach((t) => {
        if (!chartTypeSwitch.querySelector(`[data-chart-type="${t.type}"]`)) {
          const btn = document.createElement('button');
          btn.type = 'button';
          btn.className = 'studio-chart-type-btn';
          btn.id = t.id;
          btn.setAttribute('data-chart-type', t.type);
          btn.title = t.title;
          btn.textContent = t.label;
          btn.addEventListener('click', () => setStudioChartType(t.type));
          chartTypeSwitch.appendChild(btn);
        }
      });

      // Keep built-in Candles/Line buttons synced too when clicked directly
      if (!chartTypeSwitch._studioSyncBound) {
        chartTypeSwitch._studioSyncBound = true;
        chartTypeSwitch.addEventListener('click', () => {
          setTimeout(syncChartTypeButtons, 0);
        });
      }
    }

    // 3. Extra Scale buttons inside #studio-scale-switch
    const scaleSwitch = document.getElementById('studio-scale-switch');
    if (scaleSwitch) {
      if (!document.getElementById('btn-scale-log')) {
        const btnLog = document.createElement('button');
        btnLog.type = 'button';
        btnLog.className = 'studio-scale-btn';
        btnLog.id = 'btn-scale-log';
        btnLog.setAttribute('data-scale', 'log');
        btnLog.title = 'Logarithmic Price Scale';
        btnLog.textContent = 'Log';
        btnLog.addEventListener('click', () => setStudioScaleMode('log'));
        scaleSwitch.appendChild(btnLog);
      }
      if (!document.getElementById('btn-scale-pct')) {
        const btnPct = document.createElement('button');
        btnPct.type = 'button';
        btnPct.className = 'studio-scale-btn';
        btnPct.id = 'btn-scale-pct';
        btnPct.setAttribute('data-scale', 'pct');
        btnPct.title = 'Percentage Change Scale (%)';
        btnPct.textContent = '%';
        btnPct.addEventListener('click', () => setStudioScaleMode('pct'));
        scaleSwitch.appendChild(btnPct);
      }
      if (!document.getElementById('btn-scale-auto')) {
        const btnAuto = document.createElement('button');
        btnAuto.type = 'button';
        btnAuto.className = 'studio-scale-btn studio-scale-auto-btn active';
        btnAuto.id = 'btn-scale-auto';
        btnAuto.setAttribute('data-scale-auto', 'true');
        btnAuto.title = 'Toggle / Reset Auto Y Price Scale';
        btnAuto.textContent = 'Auto';
        btnAuto.addEventListener('click', toggleAutoYScale);
        scaleSwitch.appendChild(btnAuto);
      }
      if (!document.getElementById('studio-y-range')) {
        const wrap = document.createElement('span');
        wrap.className = 'studio-y-range';
        wrap.id = 'studio-y-range';
        wrap.title = 'Price axis Min / Max: type a value and press Enter to fix the range (stays when you zoom). Auto puts it back.';
        ['min', 'max'].forEach((k) => {
          const inp = document.createElement('input');
          inp.type = 'text';
          inp.inputMode = 'decimal';
          inp.id = `studio-y-${k}`;
          inp.className = 'studio-y-range-input';
          inp.placeholder = k === 'min' ? 'Min' : 'Max';
          inp.setAttribute('aria-label', `Price axis ${k}`);
          inp.addEventListener('keydown', (ev) => {
            ev.stopPropagation();
            if (ev.key === 'Enter') { applyTypedYRange(); inp.blur(); }
            if (ev.key === 'Escape') { inp.blur(); syncYRangeInputs(); }
          });
          inp.addEventListener('change', applyTypedYRange);
          wrap.appendChild(inp);
        });
        scaleSwitch.appendChild(wrap);
      }

      if (!scaleSwitch._studioSyncBound) {
        scaleSwitch._studioSyncBound = true;
        scaleSwitch.addEventListener('click', () => {
          setTimeout(syncScaleButtons, 0);
        });
      }
    }
  }

  // The last bar number a view of windowBars may end on (empty space after the last bar, charts.js)
  function studioMaxViewEndOf(totalBars, windowBars) {
    if (typeof window.studioMaxViewEnd === 'function') return window.studioMaxViewEnd(totalBars, windowBars);
    return Math.max(0, totalBars - 1);
  }

  function applyXWindowToChart(chart, min, max) {
    if (!chart || !chart.options || !chart.options.scales || !chart.options.scales.x) return;
    if (window.DrawingEngine && typeof window.DrawingEngine.applyZoomPan === 'function') {
      window.DrawingEngine.applyZoomPan(min, max);
      return;
    }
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
    if (typeof chart.update === 'function') {
      chart.update('none');
    }
    const oscChart = window.studioOscChartInstance;
    if (oscChart && oscChart.options && oscChart.options.scales && oscChart.options.scales.x) {
      if (min === null || max === null) {
        delete oscChart.options.scales.x.min;
        delete oscChart.options.scales.x.max;
      } else {
        oscChart.options.scales.x.min = min;
        oscChart.options.scales.x.max = max;
      }
      if (typeof oscChart.update === 'function') {
        oscChart.update('none');
      }
    }
  }

  function setManualY(chart, min, max, fixed) {
    if (typeof window.studioSetManualY === 'function') {
      window.studioSetManualY(chart, min, max, fixed);
    } else {
      chart.$manualYScale = { min, max, fixed: !!fixed };
      chart.options.scales.y.min = min;
      chart.options.scales.y.max = max;
    }
  }

  // Typed Min / Max: a fixed price range (blank = keep that end as it is now). Auto puts the axis back.
  function applyTypedYRange() {
    const chart = window.studioMainChartInstance;
    if (!chart || !chart.scales || !chart.scales.y) return;
    const parse = (id) => {
      const el = document.getElementById(id);
      const v = el ? parseFloat(String(el.value).replace(/[$,\s]/g, '')) : NaN;
      return Number.isFinite(v) ? v : null;
    };
    const tMin = parse('studio-y-min');
    const tMax = parse('studio-y-max');
    if (tMin === null && tMax === null) return;
    const min = tMin !== null ? tMin : Number(chart.scales.y.min);
    const max = tMax !== null ? tMax : Number(chart.scales.y.max);
    if (!(max > min)) {
      if (typeof window.showToast === 'function') window.showToast('Max must be above Min', 'warning');
      return;
    }
    if (chart.$studioRange && chart.$studioRange.scaleMode === 'log' && min <= 0) {
      if (typeof window.showToast === 'function') window.showToast('On Log the Min must be above 0', 'warning');
      return;
    }
    setManualY(chart, min, max, true);
    chart.update('none');
    if (window.DrawingEngine && typeof window.DrawingEngine.redraw === 'function') window.DrawingEngine.redraw();
    syncAutoScaleButton();
  }

  // Show the axis range in the Min / Max boxes (not while one is being typed in)
  function syncYRangeInputs() {
    const chart = window.studioMainChartInstance;
    if (!chart || !chart.scales || !chart.scales.y) return;
    const fmt = (v) => {
      if (!Number.isFinite(v)) return '';
      const a = Math.abs(v);
      return String(Number(v.toPrecision(a >= 1000 ? 6 : 5)));
    };
    [['studio-y-min', chart.scales.y.min], ['studio-y-max', chart.scales.y.max]].forEach(([id, v]) => {
      const el = document.getElementById(id);
      if (el && document.activeElement !== el) el.value = fmt(Number(v));
    });
  }
  if (typeof window !== 'undefined') window.studioSyncYRangeInputs = syncYRangeInputs;

  function computeScaledYBounds(startMin, startMax, factor, isLog) {
    if (isLog) {
      const lo = Math.max(1e-9, startMin);
      const hi = Math.max(lo * 1.0001, startMax);
      const logMin = Math.log(lo);
      const logMax = Math.log(hi);
      const logMid = (logMin + logMax) / 2;
      const logHalf = ((logMax - logMin) / 2) * factor;
      return {
        min: Math.max(1e-9, Math.exp(logMid - logHalf)),
        max: Math.exp(logMid + logHalf),
      };
    }
    const mid = (startMin + startMax) / 2;
    const halfSpan = ((startMax - startMin) / 2) * factor;
    return {
      min: mid - halfSpan,
      max: mid + halfSpan,
    };
  }

  function computePannedYBounds(startMin, startMax, dy, areaHeight, isLog) {
    if (isLog) {
      const lo = Math.max(1e-9, startMin);
      const hi = Math.max(lo * 1.0001, startMax);
      const logMin = Math.log(lo);
      const logMax = Math.log(hi);
      const dLog = (dy / areaHeight) * (logMax - logMin);
      return {
        min: Math.max(1e-9, Math.exp(logMin + dLog)),
        max: Math.exp(logMax + dLog),
      };
    }
    const deltaVal = (dy / areaHeight) * (startMax - startMin);
    return {
      min: startMin + deltaVal,
      max: startMax + deltaVal,
    };
  }

  function attachInteractiveAxisAndPanListeners() {
    if (typeof document === 'undefined') return;
    const canvas = document.getElementById('studioDrawingCanvas');
    if (!canvas || canvas._studioAxisDragAttached) return;
    canvas._studioAxisDragAttached = true;

    let dragState = null;

    function getRelPoint(e) {
      const rect = (typeof canvas.getBoundingClientRect === 'function')
        ? canvas.getBoundingClientRect()
        : { left: 0, top: 0 };
      const clientX = (e.clientX !== undefined && e.clientX !== null) ? e.clientX : ((e.offsetX || 0) + rect.left);
      const clientY = (e.clientY !== undefined && e.clientY !== null) ? e.clientY : ((e.offsetY || 0) + rect.top);
      return {
        x: clientX - rect.left,
        y: clientY - rect.top,
      };
    }

    function onCapturePointerDown(e) {
      if (e.button !== undefined && e.button !== 0) return;
      const chart = (typeof window !== 'undefined') ? window.studioMainChartInstance : null;
      if (!chart || !chart.chartArea || !chart.scales || !chart.scales.y || !chart.scales.x) return;

      const pt = getRelPoint(e);
      const area = chart.chartArea;

      // 1. Right price axis vertical drag -> scale Y around midpoint
      if (pt.x >= area.right && pt.y <= area.bottom) {
        if (typeof e.stopImmediatePropagation === 'function') e.stopImmediatePropagation();
        if (typeof e.preventDefault === 'function') e.preventDefault();

        const yOpts = chart.options?.scales?.y || {};
        const yScale = chart.scales.y;
        const startMin = (yOpts.min !== undefined && yOpts.min !== null) ? Number(yOpts.min) : Number(yScale.min);
        const startMax = (yOpts.max !== undefined && yOpts.max !== null) ? Number(yOpts.max) : Number(yScale.max);
        if (!Number.isFinite(startMin) || !Number.isFinite(startMax) || startMax <= startMin) return;

        dragState = {
          mode: 'yAxis',
          startY: pt.y,
          startMin,
          startMax,
          isLog: yScale.type === 'logarithmic' || window.StudioState?.scaleMode === 'log',
          pointerId: e.pointerId,
        };
        if (typeof canvas.setPointerCapture === 'function' && e.pointerId !== undefined) {
          try { canvas.setPointerCapture(e.pointerId); } catch (err) {}
        }
        return;
      }

      // 2. Bottom date axis horizontal drag -> zoom visible X window
      if (pt.y >= area.bottom && pt.x >= area.left && pt.x < area.right) {
        if (typeof e.stopImmediatePropagation === 'function') e.stopImmediatePropagation();
        if (typeof e.preventDefault === 'function') e.preventDefault();

        const totalBars = chart.data?.labels ? chart.data.labels.length : 0;
        if (totalBars <= 6) return;

        const xOpts = chart.options?.scales?.x || {};
        const xScale = chart.scales.x;
        const startMin = (xOpts.min !== undefined && xOpts.min !== null)
          ? Number(xOpts.min)
          : (Number.isFinite(Number(xScale.min)) ? Number(xScale.min) : 0);
        const startMax = (xOpts.max !== undefined && xOpts.max !== null)
          ? Number(xOpts.max)
          : (Number.isFinite(Number(xScale.max)) ? Number(xScale.max) : (totalBars - 1));

        dragState = {
          mode: 'xAxis',
          startX: pt.x,
          startMin,
          startMax,
          totalBars,
          pointerId: e.pointerId,
        };
        if (typeof canvas.setPointerCapture === 'function' && e.pointerId !== undefined) {
          try { canvas.setPointerCapture(e.pointerId); } catch (err) {}
        }
      }
    }

    function onBubblePointerDown(e) {
      if (dragState) return;
      if (e.button !== undefined && e.button !== 0) return;
      const chart = (typeof window !== 'undefined') ? window.studioMainChartInstance : null;
      if (!chart || !chart.chartArea || !chart.scales || !chart.scales.y || !chart.scales.x) return;

      const pt = getRelPoint(e);
      const area = chart.chartArea;
      if (pt.x < area.left || pt.x >= area.right || pt.y < area.top || pt.y >= area.bottom) return;

      const de = (typeof window !== 'undefined') ? window.DrawingEngine : null;
      if (de) {
        if (de.activeTool && de.activeTool !== 'cursor') return;
        if (de.isDraggingHandle || de.isDraggingBody) return;
      }

      const totalBars = chart.data?.labels ? chart.data.labels.length : 0;
      const xOpts = chart.options?.scales?.x || {};
      const yOpts = chart.options?.scales?.y || {};
      const xScale = chart.scales.x;
      const yScale = chart.scales.y;

      const startXMin = (xOpts.min !== undefined && xOpts.min !== null)
        ? Number(xOpts.min)
        : (Number.isFinite(Number(xScale.min)) ? Number(xScale.min) : 0);
      const startXMax = (xOpts.max !== undefined && xOpts.max !== null)
        ? Number(xOpts.max)
        : (Number.isFinite(Number(xScale.max)) ? Number(xScale.max) : Math.max(0, totalBars - 1));
      const startYMin = (yOpts.min !== undefined && yOpts.min !== null) ? Number(yOpts.min) : Number(yScale.min);
      const startYMax = (yOpts.max !== undefined && yOpts.max !== null) ? Number(yOpts.max) : Number(yScale.max);

      dragState = {
        mode: 'pan2d',
        startX: pt.x,
        startY: pt.y,
        startXMin,
        startXMax,
        startYMin,
        startYMax,
        totalBars,
        isLog: yScale.type === 'logarithmic' || window.StudioState?.scaleMode === 'log',
        hadManualY: !!chart.$manualYScale,
        hasDrawingEnginePan: !!(de && de.isPanning),
        pointerId: e.pointerId,
      };
    }

    function onWindowPointerMove(e) {
      if (!dragState) return;
      const chart = (typeof window !== 'undefined') ? window.studioMainChartInstance : null;
      if (!chart || !chart.chartArea || !chart.options || !chart.options.scales || !chart.options.scales.y) return;

      const pt = getRelPoint(e);
      const area = chart.chartArea;

      if (dragState.mode === 'yAxis') {
        const dy = pt.y - dragState.startY;
        const factor = Math.max(0.05, Math.min(20, Math.exp(dy * 0.006)));
        const bounds = computeScaledYBounds(dragState.startMin, dragState.startMax, factor, dragState.isLog);
        setManualY(chart, bounds.min, bounds.max, false);
        syncAutoScaleButton();
        if (typeof chart.update === 'function') chart.update('none');
        if (window.DrawingEngine && typeof window.DrawingEngine.redraw === 'function') {
          window.DrawingEngine.redraw();
        }
        return;
      }

      if (dragState.mode === 'xAxis') {
        const dx = pt.x - dragState.startX;
        const startWin = Math.max(5, dragState.startMax - dragState.startMin);
        const factor = Math.max(0.1, Math.min(10, Math.exp(-dx * 0.006)));
        const newWin = Math.max(6, Math.min(dragState.totalBars - 1, Math.round(startWin * factor)));

        if (newWin >= dragState.totalBars - 1) {
          applyXWindowToChart(chart, null, null);
        } else {
          const center = (dragState.startMin + dragState.startMax) / 2;
          let newMin = Math.round(center - newWin / 2);
          let newMax = newMin + newWin;
          const maxEnd = studioMaxViewEndOf(dragState.totalBars, newWin);
          if (newMin < 0) {
            newMin = 0;
            newMax = Math.min(maxEnd, newWin);
          }
          if (newMax > maxEnd) {
            newMax = maxEnd;
            newMin = Math.max(0, newMax - newWin);
          }
          applyXWindowToChart(chart, newMin, newMax);
        }
        return;
      }

      if (dragState.mode === 'pan2d') {
        // Fallback horizontal pan when DrawingEngine is absent
        if (!dragState.hasDrawingEnginePan && area.width > 0 && dragState.totalBars > 5) {
          const dx = pt.x - dragState.startX;
          const windowSize = Math.max(5, dragState.startXMax - dragState.startXMin);
          const pxPerBar = area.width / windowSize;
          const barsShift = Math.round(dx / pxPerBar);
          let newXMin = dragState.startXMin - barsShift;
          let newXMax = dragState.startXMax - barsShift;
          if (newXMin < 0) {
            newXMin = 0;
            newXMax = newXMin + windowSize;
          }
          const maxEnd = studioMaxViewEndOf(dragState.totalBars, windowSize);
          if (newXMax > maxEnd) {
            newXMax = maxEnd;
            newXMin = Math.max(0, newXMax - windowSize);
          }
          applyXWindowToChart(chart, newXMin, newXMax);
        }

        // Vertical pan, as in TradingView: dragging the chart up or down moves the prices too and turns Auto off (the
        // Auto button or a double-click on the price axis puts it back). A mostly sideways drag (under 8 px up/down)
        // leaves the axis on auto. No limit: the range can go past the highest and lowest bars.
        const dyNow = pt.y - dragState.startY;
        const deNow = window.DrawingEngine;
        if (deNow && (deNow.isDraggingHandle || deNow.isDraggingBody || (deNow.activeTool && deNow.activeTool !== 'cursor'))) return;
        if (!dragState.yPanOn && (e.shiftKey || chart.$manualYScale || Math.abs(dyNow) >= 8)) dragState.yPanOn = true;
        if (dragState.yPanOn && area.height > 0 && Number.isFinite(dragState.startYMin) && Number.isFinite(dragState.startYMax)) {
          const dy = dyNow;
          if (Math.abs(dy) >= 1 || dragState.hadManualY) {
            const bounds = computePannedYBounds(dragState.startYMin, dragState.startYMax, dy, area.height, dragState.isLog);
            setManualY(chart, bounds.min, bounds.max, false);
            syncAutoScaleButton();
            if (typeof chart.update === 'function') chart.update('none');
            if (window.DrawingEngine && typeof window.DrawingEngine.redraw === 'function') {
              window.DrawingEngine.redraw();
            }
          }
        }
      }
    }

    function onWindowPointerUp(e) {
      if (!dragState) return;
      const pid = dragState.pointerId;
      dragState = null;
      if (typeof canvas.releasePointerCapture === 'function' && pid !== undefined) {
        try { canvas.releasePointerCapture(pid); } catch (err) {}
      }
    }

    function onCanvasHoverMove(e) {
      if (dragState) return;
      const chart = (typeof window !== 'undefined') ? window.studioMainChartInstance : null;
      if (!chart || !chart.chartArea) return;
      const de = (typeof window !== 'undefined') ? window.DrawingEngine : null;
      if (de && (de.isPanning || de.isDraggingHandle || de.isDraggingBody || (de.activeTool && de.activeTool !== 'cursor'))) {
        return;
      }
      const pt = getRelPoint(e);
      const area = chart.chartArea;
      if (pt.x >= area.right && pt.y <= area.bottom) {
        canvas.style.cursor = 'ns-resize';
      } else if (pt.y >= area.bottom && pt.x >= area.left && pt.x < area.right) {
        canvas.style.cursor = 'ew-resize';
      }
    }

    function onCaptureDblClick(e) {
      const chart = (typeof window !== 'undefined') ? window.studioMainChartInstance : null;
      if (!chart || !chart.chartArea) return;
      const pt = getRelPoint(e);
      if (pt.x >= chart.chartArea.right) {
        if (typeof e.stopImmediatePropagation === 'function') e.stopImmediatePropagation();
        if (typeof e.preventDefault === 'function') e.preventDefault();

        chart.$manualYScale = null;
        const xOpts = chart.options?.scales?.x;
        const hasXBounds = !!(
          xOpts &&
          xOpts.min !== undefined && xOpts.min !== null &&
          xOpts.max !== undefined && xOpts.max !== null
        );
        if (typeof window.studioFitPriceAxis === 'function') {
          if (hasXBounds) {
            window.studioFitPriceAxis(chart, xOpts.min, xOpts.max);
          } else {
            window.studioFitPriceAxis(chart, null, null);
          }
        }
        if (typeof chart.update === 'function') chart.update('none');
        if (window.DrawingEngine && typeof window.DrawingEngine.redraw === 'function') {
          window.DrawingEngine.redraw();
        }
        syncAutoScaleButton();
        if (typeof window.showToast === 'function') {
          window.showToast('Reset Y price axis to Auto', 'info');
        }
      }
    }

    canvas.addEventListener('pointerdown', onCapturePointerDown, true);
    canvas.addEventListener('pointerdown', onBubblePointerDown, false);
    canvas.addEventListener('pointermove', onCanvasHoverMove, false);
    canvas.addEventListener('dblclick', onCaptureDblClick, true);
    // Wheel over the price axis zooms the prices (around the middle, on the log scale when Log is on)
    canvas.addEventListener('wheel', (e) => {
      const chart = window.studioMainChartInstance;
      if (!chart || !chart.chartArea || !chart.scales || !chart.scales.y) return;
      const pt = getRelPoint(e);
      const area = chart.chartArea;
      if (!(pt.x >= area.right && pt.y <= area.bottom)) return;
      e.preventDefault();
      e.stopImmediatePropagation();
      const factor = e.deltaY > 0 ? 1.15 : 1 / 1.15;
      const isLog = chart.scales.y.type === 'logarithmic';
      const b = computeScaledYBounds(Number(chart.scales.y.min), Number(chart.scales.y.max), factor, isLog);
      setManualY(chart, b.min, b.max, false);
      chart.update('none');
      if (window.DrawingEngine && typeof window.DrawingEngine.redraw === 'function') window.DrawingEngine.redraw();
      syncAutoScaleButton();
    }, { passive: false, capture: true });
    if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
      window.addEventListener('pointermove', onWindowPointerMove, false);
      window.addEventListener('pointerup', onWindowPointerUp, false);
      window.addEventListener('pointercancel', onWindowPointerUp, false);
    }
  }

  function wrapStudioHooks() {
    if (typeof window === 'undefined') return;

    if (typeof window.updateStudioReadouts === 'function' && !window.updateStudioReadouts.__studioIntervalWrapped) {
      const origUpdateReadouts = window.updateStudioReadouts;
      const wrappedUpdateReadouts = function (dataArg) {
        const st = window.StudioState;
        let payload = dataArg;
        const isReplayActive = !!(
          (dataArg && dataArg._isReplaySlice) ||
          (window.ReplayState && window.ReplayState.active)
        );
        if (dataArg && !dataArg._isAggregated) {
          if (st) {
            if (!isReplayActive) {
              st._rawDailyData = dataArg;
            }
            if (!st.data || st.data === dataArg) {
              st.data = dataArg;
              payload = ensureStudioIntervalData() || dataArg;
            } else if (getStudioBarInterval() !== '1d') {
              payload = aggregateStudioData(dataArg, getStudioBarInterval());
            }
          } else if (getStudioBarInterval() !== '1d') {
            payload = aggregateStudioData(dataArg, getStudioBarInterval());
          }
        } else if (st && st.data) {
          payload = ensureStudioIntervalData() || dataArg;
        }
        return origUpdateReadouts.call(this, payload);
      };
      wrappedUpdateReadouts.__studioIntervalWrapped = true;
      window.updateStudioReadouts = wrappedUpdateReadouts;
    }

    if (typeof window.triggerStudioReRender === 'function' && !window.triggerStudioReRender.__studioIntervalWrapped) {
      const origTriggerReRender = window.triggerStudioReRender;
      const wrappedTriggerReRender = function () {
        ensureStudioIntervalData();
        syncAllToolbarStates();
        const res = origTriggerReRender.apply(this, arguments);
        syncAutoScaleButton();
        return res;
      };
      wrappedTriggerReRender.__studioIntervalWrapped = true;
      window.triggerStudioReRender = wrappedTriggerReRender;
    }
  }

  function initStudioScalesAndTypes() {
    const st = (typeof window !== 'undefined') ? window.StudioState : null;
    if (st) {
      st.barInterval = getStudioBarInterval();
    }
    wrapStudioHooks();
    injectStudioToolbarControls();
    ensureStudioIntervalData();
    syncAllToolbarStates();
    attachInteractiveAxisAndPanListeners();
  }

  if (typeof window !== 'undefined') {
    window.getStudioBarInterval = getStudioBarInterval;
    window.setStudioBarInterval = setStudioBarInterval;
    window.setStudioChartType = setStudioChartType;
    window.setStudioScaleMode = setStudioScaleMode;
    window.toggleAutoYScale = toggleAutoYScale;
    window.aggregateStudioData = aggregateStudioData;
    window.getStudioPeriodKey = (dateStr, iv) => (String(iv).toLowerCase() === '1w' ? getIsoWeekKey(dateStr) : getMonthKey(dateStr));
    window.ensureStudioIntervalData = ensureStudioIntervalData;
    window.initStudioScalesAndTypes = initStudioScalesAndTypes;
  }

  if (typeof document !== 'undefined') {
    if (document.readyState === 'loading') {
      document.addEventListener('DOMContentLoaded', initStudioScalesAndTypes);
    } else {
      initStudioScalesAndTypes();
    }
  }
})();
