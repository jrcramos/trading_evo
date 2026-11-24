// =========================================================================
// OmniKNN Market Studio — Group 2: VPVR, Pro Overlays & Indicator Parameters
// Plain browser script (NOT ES module). Must parse cleanly under `node --check`.
// =========================================================================

(function (window) {
  'use strict';

  const IND_PARAMS_STORAGE_KEY = 'studio_ind_params';
  const VPVR_ENABLED_STORAGE_KEY = 'studio_vpvr_enabled';

  const DEFAULT_INDICATOR_PARAMS = {
    vpvr: { bins: 24, widthPct: 22, showValueArea: true },
    ichimoku: { tenkan: 9, kijun: 26, senkouB: 52, displacement: 26 },
    supertrend: { period: 10, multiplier: 3.0 },
    psar: { step: 0.02, max: 0.20 },
    keltner20: { emaPeriod: 20, atrPeriod: 10, multiplier: 2.0 },
    donchian20: { period: 20 },
    pivots_trad: { mode: 'auto', window: 20 },
  };

  const PRO_PARAM_SCHEMAS = {
    vpvr: [
      { key: 'bins', label: 'Histogram Bins', type: 'number', min: 6, max: 80, step: 2, defaultVal: 24 },
      { key: 'widthPct', label: 'Profile Width (%)', type: 'number', min: 10, max: 45, step: 2, defaultVal: 22 },
      { key: 'showValueArea', label: 'Shade Value Area (70%)', type: 'checkbox', defaultVal: true },
    ],
    ichimoku: [
      { key: 'tenkan', label: 'Tenkan-sen Period', type: 'number', min: 2, max: 60, step: 1, defaultVal: 9 },
      { key: 'kijun', label: 'Kijun-sen Period', type: 'number', min: 5, max: 120, step: 1, defaultVal: 26 },
      { key: 'senkouB', label: 'Senkou Span B Period', type: 'number', min: 10, max: 200, step: 1, defaultVal: 52 },
      { key: 'displacement', label: 'Cloud Displacement', type: 'number', min: 1, max: 60, step: 1, defaultVal: 26 },
    ],
    supertrend: [
      { key: 'period', label: 'ATR Period', type: 'number', min: 2, max: 100, step: 1, defaultVal: 10 },
      { key: 'multiplier', label: 'ATR Multiplier', type: 'number', min: 0.5, max: 10, step: 0.1, defaultVal: 3.0 },
    ],
    psar: [
      { key: 'step', label: 'AF Step', type: 'number', min: 0.005, max: 0.2, step: 0.005, defaultVal: 0.02 },
      { key: 'max', label: 'AF Max', type: 'number', min: 0.05, max: 0.5, step: 0.01, defaultVal: 0.20 },
    ],
    keltner20: [
      { key: 'emaPeriod', label: 'EMA Period', type: 'number', min: 2, max: 120, step: 1, defaultVal: 20 },
      { key: 'atrPeriod', label: 'ATR Period', type: 'number', min: 2, max: 60, step: 1, defaultVal: 10 },
      { key: 'multiplier', label: 'ATR Multiplier', type: 'number', min: 0.5, max: 6, step: 0.1, defaultVal: 2.0 },
    ],
    donchian20: [
      { key: 'period', label: 'Channel Period', type: 'number', min: 2, max: 120, step: 1, defaultVal: 20 },
    ],
    pivots_trad: [
      {
        key: 'mode',
        label: 'Pivot Basis',
        type: 'select',
        options: [
          { value: 'auto', label: 'Auto (Prior Month / Week / Bar)' },
          { value: 'prior_bar', label: 'Prior Bar' },
          { value: 'prior_week', label: 'Prior Week' },
          { value: 'prior_month', label: 'Prior Month' },
          { value: 'prior_window', label: 'Prior N-Bar Window' },
        ],
        defaultVal: 'auto',
      },
      { key: 'window', label: 'Window Bars (N-Bar)', type: 'number', min: 2, max: 100, step: 1, defaultVal: 20 },
    ],
  };

  const PRO_CATALOG_ITEMS = [
    {
      id: 'vpvr',
      name: 'Volume Profile Visible Range (VPVR)',
      category: 'Volume & Order Flow',
      description: 'Visible-range bull/bear volume histogram on right edge with POC and 70% Value Area (VAH-VAL)',
      type: 'vpvr',
      defaultColor: '#38BDF8',
      defaultPanel: 'overlay',
      favorite: true,
    },
    {
      id: 'ichimoku',
      name: 'Ichimoku Cloud (9, 26, 52)',
      category: 'Trend & Moving Averages',
      description: 'Tenkan-sen (9), Kijun-sen (26), shaded Senkou Span A/B Kumo cloud, and Chikou Span',
      type: 'price_overlay',
      defaultColor: '#38BDF8',
      defaultPanel: 'overlay',
      favorite: true,
    },
    {
      id: 'supertrend',
      name: 'Supertrend (ATR 10, 3.0)',
      category: 'Trend & Moving Averages',
      description: 'ATR trailing stop-and-reverse trend line colored emerald (bullish) and rose (bearish)',
      type: 'price_overlay',
      defaultColor: '#00E676',
      defaultPanel: 'overlay',
      favorite: true,
    },
    {
      id: 'psar',
      name: 'Parabolic SAR (0.02, 0.20)',
      category: 'Trend & Moving Averages',
      description: 'Wilder Parabolic Stop and Reverse acceleration dots above/below price bars',
      type: 'price_overlay',
      defaultColor: '#FBBF24',
      defaultPanel: 'overlay',
      favorite: false,
    },
    {
      id: 'keltner20',
      name: 'Keltner Channels (20, 2x ATR)',
      category: 'Volatility & Bands',
      description: 'EMA(20) centerline with +/- 2 x ATR(10) volatility channel bands',
      type: 'price_overlay',
      defaultColor: '#2DD4BF',
      defaultPanel: 'overlay',
      favorite: false,
    },
    {
      id: 'donchian20',
      name: 'Donchian Channels (20)',
      category: 'Volatility & Bands',
      description: '20-bar highest high, lowest low, and equilibrium midline breakout bands',
      type: 'price_overlay',
      defaultColor: '#C084FC',
      defaultPanel: 'overlay',
      favorite: false,
    },
    {
      id: 'pivots_trad',
      name: 'Traditional Pivot Points (P, R1-R2, S1-S2)',
      category: 'Trend & Moving Averages',
      description: 'Classic floor-trader Pivot (P), R1/R2 resistance, and S1/S2 support levels from prior period H/L/C',
      type: 'price_overlay',
      defaultColor: '#FBBF24',
      defaultPanel: 'overlay',
      favorite: false,
    },
  ];

  // =========================================================================
  // Color & State Helpers
  // =========================================================================

  function withAlpha(color, alpha) {
    const c = String(color || '').trim();
    const hex6 = /^#?([0-9a-f]{6})$/i.exec(c);
    if (hex6) {
      const n = parseInt(hex6[1], 16);
      return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`;
    }
    const hex3 = /^#?([0-9a-f]{3})$/i.exec(c);
    if (hex3) {
      const r = parseInt(hex3[1][0] + hex3[1][0], 16);
      const g = parseInt(hex3[1][1] + hex3[1][1], 16);
      const b = parseInt(hex3[1][2] + hex3[1][2], 16);
      return `rgba(${r}, ${g}, ${b}, ${alpha})`;
    }
    const rgb = /^rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)/i.exec(c);
    if (rgb) {
      return `rgba(${rgb[1]}, ${rgb[2]}, ${rgb[3]}, ${alpha})`;
    }
    return `rgba(56, 189, 248, ${alpha})`;
  }

  function escapeText(str) {
    if (typeof window.escapeHtml === 'function') return window.escapeHtml(str);
    return String(str || '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function cloneDefaults() {
    const out = {};
    Object.keys(DEFAULT_INDICATOR_PARAMS).forEach((k) => {
      out[k] = Object.assign({}, DEFAULT_INDICATOR_PARAMS[k]);
    });
    return out;
  }

  function loadIndicatorParams() {
    const merged = cloneDefaults();
    try {
      const raw = window.localStorage ? window.localStorage.getItem(IND_PARAMS_STORAGE_KEY) : null;
      if (raw) {
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed === 'object') {
          Object.keys(parsed).forEach((k) => {
            if (parsed[k] && typeof parsed[k] === 'object') {
              merged[k] = Object.assign({}, merged[k] || {}, parsed[k]);
            }
          });
        }
      }
    } catch (e) {}
    return merged;
  }

  function ensureStudioStateParams() {
    const st = window.StudioState = window.StudioState || {};
    const defaults = loadIndicatorParams();
    if (!st.indicatorParams || typeof st.indicatorParams !== 'object') {
      st.indicatorParams = defaults;
    } else {
      Object.keys(defaults).forEach((k) => {
        st.indicatorParams[k] = Object.assign({}, defaults[k], st.indicatorParams[k] || {});
      });
    }
    if (st.vpvrEnabled === undefined) {
      try {
        st.vpvrEnabled = window.localStorage ? (window.localStorage.getItem(VPVR_ENABLED_STORAGE_KEY) === 'true') : false;
      } catch (e) {
        st.vpvrEnabled = false;
      }
    }
    return st;
  }

  function saveIndicatorParams() {
    const st = ensureStudioStateParams();
    try {
      if (window.localStorage) {
        window.localStorage.setItem(IND_PARAMS_STORAGE_KEY, JSON.stringify(st.indicatorParams));
      }
    } catch (e) {}
  }

  function getIndicatorParams(id) {
    const st = ensureStudioStateParams();
    return Object.assign({}, DEFAULT_INDICATOR_PARAMS[id] || {}, st.indicatorParams[id] || {});
  }

  function isVpvrActive() {
    const st = window.StudioState;
    if (!st) return false;
    if (st.vpvrEnabled) return true;
    return Array.isArray(st.activeIndicators) && st.activeIndicators.some((i) => i && i.id === 'vpvr' && i.visible !== false);
  }

  // =========================================================================
  // Mathematical Indicator & Volume Profile Computation
  // =========================================================================

  function fallbackSMA(prices, period) {
    const p = Math.max(1, Math.round(period));
    const n = prices.length;
    const out = new Array(n).fill(null);
    let sum = 0;
    let count = 0;
    for (let i = 0; i < n; i++) {
      const v = prices[i];
      if (typeof v === 'number' && Number.isFinite(v)) {
        sum += v;
        count++;
        if (count > p) {
          sum -= prices[i - p];
          count = p;
        }
        out[i] = sum / count;
      }
    }
    return out;
  }

  function fallbackEMA(prices, period) {
    const p = Math.max(1, Math.round(period));
    const k = 2 / (p + 1);
    const out = new Array(prices.length).fill(null);
    let prev = null;
    for (let i = 0; i < prices.length; i++) {
      const v = prices[i];
      if (typeof v !== 'number' || !Number.isFinite(v)) {
        out[i] = prev;
        continue;
      }
      prev = (prev === null) ? v : (v * k + prev * (1 - k));
      out[i] = prev;
    }
    return out;
  }

  function computeATR(high, low, close, period = 10) {
    const n = close.length;
    const p = Math.max(1, Math.round(period));
    const tr = new Array(n).fill(null);
    const atr = new Array(n).fill(null);
    if (n === 0) return atr;

    for (let i = 0; i < n; i++) {
      const h = (typeof high[i] === 'number' && Number.isFinite(high[i])) ? high[i] : close[i];
      const l = (typeof low[i] === 'number' && Number.isFinite(low[i])) ? low[i] : close[i];
      const prevC = (i > 0 && typeof close[i - 1] === 'number' && Number.isFinite(close[i - 1])) ? close[i - 1] : null;
      if (typeof h !== 'number' || typeof l !== 'number' || !Number.isFinite(h) || !Number.isFinite(l)) continue;
      if (prevC === null) {
        tr[i] = Math.max(0, h - l);
      } else {
        tr[i] = Math.max(h - l, Math.abs(h - prevC), Math.abs(l - prevC));
      }
    }

    if (n < p) return atr;
    let sum = 0;
    let validCount = 0;
    for (let i = 0; i < p; i++) {
      if (typeof tr[i] === 'number' && Number.isFinite(tr[i])) {
        sum += tr[i];
        validCount++;
      }
    }
    if (validCount === 0) return atr;
    atr[p - 1] = sum / validCount;
    for (let i = p; i < n; i++) {
      const curTr = (typeof tr[i] === 'number' && Number.isFinite(tr[i])) ? tr[i] : atr[i - 1];
      atr[i] = ((atr[i - 1] * (p - 1)) + curTr) / p;
    }
    return atr;
  }

  function computeVisibleVolumeProfile(ohlcv, i0, i1, numBins = 24) {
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

    const nBins = Math.max(4, Math.min(100, Math.round(Number(numBins) || 24)));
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

  function computeDonchianChannels(high, low, params = {}) {
    const n = high.length;
    const period = Math.max(1, Math.round(Number(params.period) || 20));
    const upper = new Array(n).fill(null);
    const lower = new Array(n).fill(null);
    const mid = new Array(n).fill(null);

    for (let i = period - 1; i < n; i++) {
      let hi = -Infinity;
      let lo = Infinity;
      for (let k = i - period + 1; k <= i; k++) {
        if (typeof high[k] === 'number' && Number.isFinite(high[k]) && high[k] > hi) hi = high[k];
        if (typeof low[k] === 'number' && Number.isFinite(low[k]) && low[k] < lo) lo = low[k];
      }
      if (Number.isFinite(hi) && Number.isFinite(lo)) {
        upper[i] = hi;
        lower[i] = lo;
        mid[i] = (hi + lo) / 2;
      }
    }
    return { upper, mid, lower };
  }

  function computeIchimoku(high, low, close, params = {}, totalLen = null) {
    const nHist = close.length;
    const len = totalLen || nHist;
    const tenkanP = Math.max(1, Math.round(Number(params.tenkan) || 9));
    const kijunP = Math.max(1, Math.round(Number(params.kijun) || 26));
    const senkouBP = Math.max(1, Math.round(Number(params.senkouB) || 52));
    const disp = Math.max(1, Math.round(Number(params.displacement) || kijunP));

    const tenkanRaw = computeDonchianChannels(high, low, { period: tenkanP }).mid;
    const kijunRaw = computeDonchianChannels(high, low, { period: kijunP }).mid;
    const senkouBRaw = computeDonchianChannels(high, low, { period: senkouBP }).mid;

    const tenkan = new Array(len).fill(null);
    const kijun = new Array(len).fill(null);
    const senkouA = new Array(len).fill(null);
    const senkouB = new Array(len).fill(null);
    const chikou = new Array(len).fill(null);

    for (let i = 0; i < nHist; i++) {
      if (i < len) {
        tenkan[i] = tenkanRaw[i];
        kijun[i] = kijunRaw[i];
      }
      const fwdIdx = i + disp;
      if (fwdIdx >= 0 && fwdIdx < len) {
        if (tenkanRaw[i] !== null && kijunRaw[i] !== null) {
          senkouA[fwdIdx] = (tenkanRaw[i] + kijunRaw[i]) / 2;
        }
        if (senkouBRaw[i] !== null) {
          senkouB[fwdIdx] = senkouBRaw[i];
        }
      }
      const backIdx = i - disp;
      if (backIdx >= 0 && backIdx < len && typeof close[i] === 'number' && Number.isFinite(close[i])) {
        chikou[backIdx] = close[i];
      }
    }

    return { tenkan, kijun, senkouA, senkouB, chikou, params: { tenkan: tenkanP, kijun: kijunP, senkouB: senkouBP, displacement: disp } };
  }

  function computeSupertrend(high, low, close, params = {}) {
    const n = close.length;
    const period = Math.max(2, Math.round(Number(params.period) || 10));
    const mult = Math.max(0.1, Number(params.multiplier) || 3.0);
    const atr = computeATR(high, low, close, period);

    const values = new Array(n).fill(null);
    const directions = new Array(n).fill(0); // 1 = bullish, -1 = bearish
    const bullLine = new Array(n).fill(null);
    const bearLine = new Array(n).fill(null);

    if (n < period) {
      return { values, directions, bullLine, bearLine, atr };
    }

    let prevUpper = null;
    let prevLower = null;
    let prevTrend = 1;

    for (let i = period - 1; i < n; i++) {
      const a = atr[i];
      const h = high[i];
      const l = low[i];
      const c = close[i];
      if (a === null || !Number.isFinite(a) || !Number.isFinite(h) || !Number.isFinite(l) || !Number.isFinite(c)) continue;

      const hl2 = (h + l) / 2;
      const basicUpper = hl2 + mult * a;
      const basicLower = hl2 - mult * a;

      let finalUpper;
      let finalLower;
      let trend;

      if (prevUpper === null || prevLower === null) {
        finalUpper = basicUpper;
        finalLower = basicLower;
        trend = (c >= hl2) ? 1 : -1;
      } else {
        const prevC = close[i - 1];
        finalUpper = (basicUpper < prevUpper || prevC > prevUpper) ? basicUpper : prevUpper;
        finalLower = (basicLower > prevLower || prevC < prevLower) ? basicLower : prevLower;
        if (prevTrend === 1) {
          trend = (c < finalLower) ? -1 : 1;
        } else {
          trend = (c > finalUpper) ? 1 : -1;
        }
      }

      const stVal = (trend === 1) ? finalLower : finalUpper;
      values[i] = stVal;
      directions[i] = trend;
      if (trend === 1) bullLine[i] = stVal;
      else bearLine[i] = stVal;

      prevUpper = finalUpper;
      prevLower = finalLower;
      prevTrend = trend;
    }

    return { values, directions, bullLine, bearLine, atr };
  }

  function computeParabolicSAR(high, low, close, params = {}) {
    const n = close.length;
    const step = Math.max(0.001, Math.min(0.5, Number(params.step) || 0.02));
    const maxAf = Math.max(step, Math.min(1.0, Number(params.max) || 0.20));

    const sar = new Array(n).fill(null);
    const directions = new Array(n).fill(0);
    if (n < 2) return { sar, directions };

    let isUp = (close[1] >= close[0]);
    let curSar = isUp ? low[0] : high[0];
    let ep = isUp ? Math.max(high[0], high[1]) : Math.min(low[0], low[1]);
    let af = step;

    sar[1] = curSar;
    directions[1] = isUp ? 1 : -1;

    for (let i = 2; i < n; i++) {
      let nextSar = curSar + af * (ep - curSar);
      if (isUp) {
        nextSar = Math.min(nextSar, low[i - 1], low[i - 2]);
        if (low[i] < nextSar) {
          isUp = false;
          curSar = Math.max(ep, high[i - 1], high[i]);
          ep = low[i];
          af = step;
        } else {
          curSar = nextSar;
          if (high[i] > ep) {
            ep = high[i];
            af = Math.min(maxAf, af + step);
          }
        }
      } else {
        nextSar = Math.max(nextSar, high[i - 1], high[i - 2]);
        if (high[i] > nextSar) {
          isUp = true;
          curSar = Math.min(ep, low[i - 1], low[i]);
          ep = high[i];
          af = step;
        } else {
          curSar = nextSar;
          if (low[i] < ep) {
            ep = low[i];
            af = Math.min(maxAf, af + step);
          }
        }
      }
      sar[i] = curSar;
      directions[i] = isUp ? 1 : -1;
    }

    return { sar, directions };
  }

  function computeKeltnerChannels(high, low, close, params = {}, calcEMA = null) {
    const emaPeriod = Math.max(2, Math.round(Number(params.emaPeriod) || 20));
    const atrPeriod = Math.max(2, Math.round(Number(params.atrPeriod) || 10));
    const mult = Math.max(0.1, Number(params.multiplier) || 2.0);
    const emaFn = typeof calcEMA === 'function' ? calcEMA : fallbackEMA;

    const mid = emaFn(close, emaPeriod);
    const atr = computeATR(high, low, close, atrPeriod);
    const n = close.length;
    const upper = new Array(n).fill(null);
    const lower = new Array(n).fill(null);

    for (let i = 0; i < n; i++) {
      if (mid[i] !== null && atr[i] !== null && Number.isFinite(mid[i]) && Number.isFinite(atr[i])) {
        upper[i] = mid[i] + mult * atr[i];
        lower[i] = mid[i] - mult * atr[i];
      }
    }
    return { upper, mid, lower };
  }

  function getIsoWeekKey(dateStr) {
    const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(String(dateStr || ''));
    if (!m) return null;
    const d = new Date(Date.UTC(Number(m[1]), Number(m[2]) - 1, Number(m[3])));
    if (Number.isNaN(d.getTime())) return null;
    const dayNum = d.getUTCDay() || 7;
    d.setUTCDate(d.getUTCDate() + 4 - dayNum);
    const yearStart = new Date(Date.UTC(d.getUTCFullYear(), 0, 1));
    const weekNo = Math.ceil((((d - yearStart) / 86400000) + 1) / 7);
    return `${d.getUTCFullYear()}-W${String(weekNo).padStart(2, '0')}`;
  }

  function calcPivotLevelsFromHLC(h, l, c) {
    const p = (h + l + c) / 3;
    const span = h - l;
    return {
      p,
      r1: 2 * p - l,
      s1: 2 * p - h,
      r2: p + span,
      s2: p - span,
    };
  }

  function computeTraditionalPivots(dates, high, low, close, params = {}) {
    const n = close.length;
    const pArr = new Array(n).fill(null);
    const r1Arr = new Array(n).fill(null);
    const r2Arr = new Array(n).fill(null);
    const s1Arr = new Array(n).fill(null);
    const s2Arr = new Array(n).fill(null);
    if (n < 2) return { p: pArr, r1: r1Arr, r2: r2Arr, s1: s1Arr, s2: s2Arr };

    let mode = params.mode || 'auto';
    const winBars = Math.max(2, Math.round(Number(params.window) || 20));

    const monthKeys = new Set();
    const weekKeys = new Set();
    for (let i = 0; i < n; i++) {
      const ds = String(dates?.[i] || '');
      if (/^\d{4}-\d{2}/.test(ds)) monthKeys.add(ds.slice(0, 7));
      const wk = getIsoWeekKey(ds);
      if (wk) weekKeys.add(wk);
    }

    if (mode === 'auto') {
      if (monthKeys.size >= 2) mode = 'prior_month';
      else if (weekKeys.size >= 2) mode = 'prior_week';
      else mode = 'prior_bar';
    } else if (mode === 'prior_month' && monthKeys.size < 2) {
      mode = weekKeys.size >= 2 ? 'prior_week' : 'prior_bar';
    } else if (mode === 'prior_week' && weekKeys.size < 2) {
      mode = 'prior_bar';
    }

    const assign = (idx, lvl) => {
      if (!lvl) return;
      pArr[idx] = lvl.p;
      r1Arr[idx] = lvl.r1;
      r2Arr[idx] = lvl.r2;
      s1Arr[idx] = lvl.s1;
      s2Arr[idx] = lvl.s2;
    };

    if (mode === 'prior_bar') {
      for (let i = 1; i < n; i++) {
        const h = high[i - 1];
        const l = low[i - 1];
        const c = close[i - 1];
        if (Number.isFinite(h) && Number.isFinite(l) && Number.isFinite(c)) {
          assign(i, calcPivotLevelsFromHLC(h, l, c));
        }
      }
      return { p: pArr, r1: r1Arr, r2: r2Arr, s1: s1Arr, s2: s2Arr, resolvedMode: mode };
    }

    const keyFor = (i) => {
      if (mode === 'prior_window') return Math.floor(i / winBars);
      if (mode === 'prior_week') return getIsoWeekKey(dates?.[i]) || Math.floor(i / 5);
      return String(dates?.[i] || '').slice(0, 7) || Math.floor(i / 21);
    };

    let prevKey = keyFor(0);
    let curH = -Infinity;
    let curL = Infinity;
    let curC = null;
    let activePivots = null;

    for (let i = 0; i < n; i++) {
      const k = keyFor(i);
      if (k !== prevKey) {
        if (Number.isFinite(curH) && Number.isFinite(curL) && Number.isFinite(curC)) {
          activePivots = calcPivotLevelsFromHLC(curH, curL, curC);
        }
        prevKey = k;
        curH = -Infinity;
        curL = Infinity;
        curC = null;
      }
      if (activePivots) assign(i, activePivots);

      const h = high[i];
      const l = low[i];
      const c = close[i];
      if (typeof h === 'number' && Number.isFinite(h) && h > curH) curH = h;
      if (typeof l === 'number' && Number.isFinite(l) && l < curL) curL = l;
      if (typeof c === 'number' && Number.isFinite(c)) curC = c;
    }

    return { p: pArr, r1: r1Arr, r2: r2Arr, s1: s1Arr, s2: s2Arr, resolvedMode: mode };
  }

  // =========================================================================
  // Chart.js Plugin: Visible Range Volume Profile (VPVR)
  // =========================================================================

  const vpvrChartPlugin = {
    id: 'studioVpvrPlugin',
    afterDatasetsDraw(chart) {
      if (!chart || (chart.canvas && chart.canvas.id && chart.canvas.id !== 'studioMainChart')) return;
      const st = window.StudioState;
      if (!st || !st.data || !st.data.ohlcv || !isVpvrActive()) return;

      const chartArea = chart.chartArea;
      const xScale = chart.scales && chart.scales.x;
      const yScale = chart.scales && chart.scales.y;
      const ctx = chart.ctx;
      if (!chartArea || !xScale || !yScale || !ctx) return;

      const ohlcv = st.data.ohlcv;
      const close = ohlcv.close || [];
      const nHist = close.length;
      if (nHist === 0) return;

      const rawMin = Number.isFinite(xScale.min) ? xScale.min : 0;
      const rawMax = Number.isFinite(xScale.max) ? xScale.max : (nHist - 1);
      const i0 = Math.max(0, Math.floor(rawMin));
      const i1 = Math.min(nHist - 1, Math.ceil(rawMax));
      if (i1 < i0) return;

      const vpvrParams = getIndicatorParams('vpvr');
      const nBins = Math.max(4, Math.min(100, Math.round(Number(vpvrParams.bins) || 24)));
      const widthPct = Math.max(8, Math.min(45, Number(vpvrParams.widthPct) || 22)) / 100;
      const profile = computeVisibleVolumeProfile(ohlcv, i0, i1, nBins);
      if (!profile) return;

      const scaleMode = st.scaleMode || 'price';
      const maxP = Number(st.data.max_price) || 1;
      let baseP = null;
      if (scaleMode === 'pct') {
        for (let k = 0; k < close.length; k++) {
          if (typeof close[k] === 'number' && Number.isFinite(close[k]) && close[k] > 0) {
            baseP = close[k];
            break;
          }
        }
      }
      const toYVal = (rawPrice) => {
        if (scaleMode === 'norm' && maxP > 0) return rawPrice / maxP;
        if (scaleMode === 'pct' && baseP) return ((rawPrice / baseP) - 1) * 100;
        return rawPrice;
      };
      const fmtPoc = (rawPrice) => {
        const yv = toYVal(rawPrice);
        if (scaleMode === 'norm') return yv.toFixed(3);
        if (scaleMode === 'pct') return `${yv >= 0 ? '+' : ''}${yv.toFixed(2)}%`;
        return (typeof window.studioFmtPrice === 'function') ? window.studioFmtPrice(rawPrice) : `$${Number(rawPrice).toFixed(2)}`;
      };

      const yPoc = yScale.getPixelForValue(toYVal(profile.pocPrice));
      const yVah = yScale.getPixelForValue(toYVal(profile.vahPrice));
      const yVal = yScale.getPixelForValue(toYVal(profile.valPrice));
      const maxBarW = Math.max(32, chartArea.width * widthPct);

      ctx.save();
      ctx.beginPath();
      ctx.rect(chartArea.left, chartArea.top, chartArea.width, chartArea.height);
      ctx.clip();

      // 1. Shade Value Area (VAH - VAL)
      if (vpvrParams.showValueArea !== false && Number.isFinite(yVah) && Number.isFinite(yVal)) {
        const vaTop = Math.min(yVah, yVal);
        const vaH = Math.abs(yVal - yVah);
        ctx.fillStyle = 'rgba(56, 189, 248, 0.055)';
        ctx.fillRect(chartArea.left, vaTop, chartArea.width, vaH);
      }

      // 2. Horizontal Bull/Bear Bars extending left from chartArea.right
      profile.bins.forEach((bin, idx) => {
        const yTop = yScale.getPixelForValue(toYVal(bin.hi));
        const yBot = yScale.getPixelForValue(toYVal(bin.lo));
        if (!Number.isFinite(yTop) || !Number.isFinite(yBot)) return;
        const rowY = Math.min(yTop, yBot) + 0.5;
        const rowH = Math.max(1, Math.abs(yBot - yTop) - 1);
        const totalW = profile.maxBinVol > 0 ? (bin.total / profile.maxBinVol) * maxBarW : 0;
        if (totalW <= 0) return;

        const inVa = idx >= profile.vaLowIdx && idx <= profile.vaHighIdx;
        const isPoc = idx === profile.pocIdx;
        const bullW = bin.total > 0 ? totalW * (bin.bull / bin.total) : 0;
        const bearW = Math.max(0, totalW - bullW);

        // Bear segment on outer left, Bull segment anchored against chartArea.right
        if (bearW > 0) {
          ctx.fillStyle = isPoc ? 'rgba(255, 23, 68, 0.72)' : (inVa ? 'rgba(255, 23, 68, 0.45)' : 'rgba(255, 23, 68, 0.20)');
          ctx.fillRect(chartArea.right - totalW, rowY, bearW, rowH);
        }
        if (bullW > 0) {
          ctx.fillStyle = isPoc ? 'rgba(0, 230, 118, 0.72)' : (inVa ? 'rgba(0, 230, 118, 0.45)' : 'rgba(0, 230, 118, 0.20)');
          ctx.fillRect(chartArea.right - bullW, rowY, bullW, rowH);
        }
        if (isPoc) {
          ctx.strokeStyle = '#FBBF24';
          ctx.lineWidth = 1;
          ctx.strokeRect(chartArea.right - totalW, rowY, totalW, rowH);
        }
      });

      // 3. Dashed VAH & VAL horizontal lines
      ctx.setLineDash([5, 4]);
      ctx.lineWidth = 1;
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.65)';
      if (Number.isFinite(yVah)) {
        ctx.beginPath();
        ctx.moveTo(chartArea.left, yVah);
        ctx.lineTo(chartArea.right, yVah);
        ctx.stroke();
      }
      if (Number.isFinite(yVal)) {
        ctx.beginPath();
        ctx.moveTo(chartArea.left, yVal);
        ctx.lineTo(chartArea.right, yVal);
        ctx.stroke();
      }

      // 4. Solid POC horizontal line + tag
      if (Number.isFinite(yPoc)) {
        ctx.setLineDash([]);
        ctx.strokeStyle = '#FBBF24';
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(chartArea.left, yPoc);
        ctx.lineTo(chartArea.right, yPoc);
        ctx.stroke();

        const tagText = `POC ${fmtPoc(profile.pocPrice)}`;
        ctx.font = '700 10px "JetBrains Mono", monospace';
        const tw = ctx.measureText(tagText).width;
        const badgeW = tw + 12;
        const badgeH = 17;
        const badgeX = Math.max(chartArea.left + 4, chartArea.right - badgeW - 6);
        const badgeY = Math.max(chartArea.top + 2, Math.min(chartArea.bottom - badgeH - 2, yPoc - badgeH / 2));

        ctx.fillStyle = 'rgba(14, 19, 31, 0.92)';
        ctx.fillRect(badgeX, badgeY, badgeW, badgeH);
        ctx.strokeStyle = '#FBBF24';
        ctx.lineWidth = 1;
        ctx.strokeRect(badgeX, badgeY, badgeW, badgeH);

        ctx.fillStyle = '#FBBF24';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        ctx.fillText(tagText, badgeX + 6, badgeY + badgeH / 2);
      }

      ctx.restore();
    },
  };

  window.StudioChartPlugins = window.StudioChartPlugins || [];
  if (!window.StudioChartPlugins.some((p) => p && p.id === vpvrChartPlugin.id)) {
    window.StudioChartPlugins.push(vpvrChartPlugin);
  }

  // =========================================================================
  // Dataset Builder Hook: Ichimoku, Supertrend, PSAR, Keltner, Donchian, Pivots
  // =========================================================================

  function buildProOverlayDatasets(data, layerConfig = {}, datasets = [], helpers = {}) {
    if (!data || !data.ohlcv || !Array.isArray(datasets)) return;

    const activeList = layerConfig.activeIndicators || window.StudioState?.activeIndicators || [];
    if (!Array.isArray(activeList) || activeList.length === 0) return;

    const histClose = helpers.histClose || data.ohlcv.close || [];
    const histHigh = helpers.histHigh || data.ohlcv.high || histClose;
    const histLow = helpers.histLow || data.ohlcv.low || histClose;
    const histDates = helpers.histDates || data.dates || [];
    const nHist = helpers.nHist ?? histClose.length;
    const totalLen = helpers.totalLen ?? (helpers.allLabels?.length || nHist);
    if (nHist === 0) return;

    const padHist = typeof helpers.padHist === 'function'
      ? helpers.padHist
      : (arr) => {
          const out = new Array(totalLen).fill(null);
          for (let i = 0; i < Math.min(nHist, arr.length); i++) {
            out[i] = (arr[i] !== undefined && arr[i] !== null && Number.isFinite(arr[i])) ? arr[i] : null;
          }
          return out;
        };
    const calcEMA = helpers.calculateEMA || fallbackEMA;

    activeList.forEach((indObj, idx) => {
      if (!indObj || indObj.visible === false) return;
      if (indObj.panel === 'subplot') return;
      const key = indObj.id;
      const params = getIndicatorParams(key);
      const baseColor = indObj.color || '#38BDF8';

      if (key === 'ichimoku') {
        const ich = computeIchimoku(histHigh, histLow, histClose, params, totalLen);
        datasets.push({
          label: `Tenkan (${ich.params.tenkan})`,
          indicatorId: 'ichimoku',
          data: ich.tenkan,
          borderColor: baseColor,
          borderWidth: 1.5,
          pointRadius: 0,
          fill: false,
          tension: 0.15,
          order: 11 + idx,
        });
        datasets.push({
          label: `Kijun (${ich.params.kijun})`,
          proIndicatorId: 'ichimoku',
          data: ich.kijun,
          borderColor: '#FB923C',
          borderWidth: 1.5,
          pointRadius: 0,
          fill: false,
          tension: 0.15,
          order: 11 + idx,
        });
        datasets.push({
          label: 'Senkou Span A',
          proIndicatorId: 'ichimoku',
          data: ich.senkouA,
          borderColor: 'rgba(0, 230, 118, 0.75)',
          borderWidth: 1.1,
          pointRadius: 0,
          fill: {
            target: '+1',
            above: 'rgba(0, 230, 118, 0.16)',
            below: 'rgba(255, 23, 68, 0.16)',
          },
          tension: 0.15,
          order: 14 + idx,
        });
        datasets.push({
          label: `Senkou Span B (${ich.params.senkouB})`,
          proIndicatorId: 'ichimoku',
          data: ich.senkouB,
          borderColor: 'rgba(255, 23, 68, 0.75)',
          borderWidth: 1.1,
          pointRadius: 0,
          fill: false,
          tension: 0.15,
          order: 15 + idx,
        });
        datasets.push({
          label: `Chikou Span (${ich.params.displacement})`,
          proIndicatorId: 'ichimoku',
          data: ich.chikou,
          borderColor: '#C084FC',
          borderWidth: 1.2,
          borderDash: [3, 3],
          pointRadius: 0,
          fill: false,
          tension: 0.15,
          order: 16 + idx,
        });
        return;
      }

      if (key === 'supertrend') {
        const stRes = computeSupertrend(histHigh, histLow, histClose, params);
        const bullData = padHist(stRes.bullLine);
        const bearData = padHist(stRes.bearLine);
        // reads the dataset's own data (the warm-up wrapper cuts it back to the window after this runs)
        const makeFlipPointRadius = () => (c) => {
          const arr = (c.dataset && c.dataset.data) || [];
          const i = c.dataIndex;
          return (arr[i] !== null && arr[i - 1] === null && arr[i + 1] === null) ? 3 : 0;
        };
        [
          { label: `Supertrend Bull (${params.period}, ${params.multiplier})`, data: bullData, color: '#00E676' },
          { label: `Supertrend Bear (${params.period}, ${params.multiplier})`, data: bearData, color: '#FF1744' },
        ].forEach((side) => {
          datasets.push({
            label: side.label,
            proIndicatorId: 'supertrend',
            data: side.data,
            borderColor: side.color,
            borderWidth: 2,
            spanGaps: false,
            pointRadius: makeFlipPointRadius(side.data),
            pointBackgroundColor: side.color,
            fill: false,
            tension: 0,
            order: 10 + idx,
          });
        });
        return;
      }

      if (key === 'psar') {
        const psarRes = computeParabolicSAR(histHigh, histLow, histClose, params);
        const padded = padHist(psarRes.sar);
        const ptColors = padded.map((v, i) => (
          i < psarRes.directions.length && psarRes.directions[i] < 0 ? '#FF1744' : '#00E676'
        ));
        datasets.push({
          label: `Parabolic SAR (${params.step}, ${params.max})`,
          indicatorId: 'psar',
          data: padded,
          borderColor: baseColor,
          backgroundColor: baseColor,
          showLine: false,
          pointRadius: 2.5,
          pointHoverRadius: 5,
          pointBackgroundColor: ptColors,
          pointBorderColor: '#0E131F',
          pointBorderWidth: 1,
          fill: false,
          order: 9 + idx,
        });
        return;
      }

      if (key === 'keltner20') {
        const kc = computeKeltnerChannels(histHigh, histLow, histClose, params, calcEMA);
        datasets.push({
          label: `Keltner Upper (${params.emaPeriod}, ${params.multiplier}x)`,
          indicatorId: 'keltner20',
          data: padHist(kc.upper),
          borderColor: baseColor,
          borderWidth: 1.3,
          borderDash: [4, 3],
          pointRadius: 0,
          fill: '+1',
          backgroundColor: withAlpha(baseColor, 0.06),
          tension: 0.18,
          order: 13 + idx,
        });
        datasets.push({
          label: `Keltner Lower (${params.emaPeriod}, ${params.multiplier}x)`,
          indicatorId: 'keltner20',
          data: padHist(kc.lower),
          borderColor: baseColor,
          borderWidth: 1.3,
          borderDash: [4, 3],
          pointRadius: 0,
          fill: false,
          tension: 0.18,
          order: 14 + idx,
        });
        datasets.push({
          label: `Keltner EMA (${params.emaPeriod})`,
          indicatorId: 'keltner20',
          data: padHist(kc.mid),
          borderColor: baseColor,
          borderWidth: 1.6,
          pointRadius: 0,
          fill: false,
          tension: 0.18,
          order: 15 + idx,
        });
        return;
      }

      if (key === 'donchian20') {
        const dc = computeDonchianChannels(histHigh, histLow, params);
        datasets.push({
          label: `Donchian Upper (${params.period})`,
          indicatorId: 'donchian20',
          data: padHist(dc.upper),
          borderColor: baseColor,
          borderWidth: 1.3,
          pointRadius: 0,
          fill: '+1',
          backgroundColor: withAlpha(baseColor, 0.06),
          tension: 0,
          order: 13 + idx,
        });
        datasets.push({
          label: `Donchian Lower (${params.period})`,
          indicatorId: 'donchian20',
          data: padHist(dc.lower),
          borderColor: baseColor,
          borderWidth: 1.3,
          pointRadius: 0,
          fill: false,
          tension: 0,
          order: 14 + idx,
        });
        datasets.push({
          label: `Donchian Mid (${params.period})`,
          indicatorId: 'donchian20',
          data: padHist(dc.mid),
          borderColor: withAlpha(baseColor, 0.8),
          borderWidth: 1.1,
          borderDash: [4, 4],
          pointRadius: 0,
          fill: false,
          tension: 0,
          order: 15 + idx,
        });
        return;
      }

      if (key === 'pivots_trad') {
        const piv = computeTraditionalPivots(histDates, histHigh, histLow, histClose, params);
        const extendSeries = (arr) => {
          const out = padHist(arr);
          const nFwd = helpers.nFwd || 0;
          if (nFwd > 0 && nHist > 0) {
            const lastV = arr[nHist - 1];
            if (typeof lastV === 'number' && Number.isFinite(lastV)) {
              for (let k = nHist; k < Math.min(totalLen, nHist + nFwd); k++) {
                out[k] = lastV;
              }
            }
          }
          return out;
        };
        const specs = [
          { lbl: 'Pivot P', arr: piv.p, color: baseColor, dash: [], width: 1.5 },
          { lbl: 'Pivot R1', arr: piv.r1, color: '#F43F5E', dash: [4, 3], width: 1.2 },
          { lbl: 'Pivot R2', arr: piv.r2, color: '#FB7185', dash: [2, 3], width: 1.1 },
          { lbl: 'Pivot S1', arr: piv.s1, color: '#00E676', dash: [4, 3], width: 1.2 },
          { lbl: 'Pivot S2', arr: piv.s2, color: '#34D399', dash: [2, 3], width: 1.1 },
        ];
        specs.forEach((s, si) => {
          datasets.push({
            label: s.lbl,
            proIndicatorId: 'pivots_trad',
            data: extendSeries(s.arr),
            borderColor: s.color,
            borderWidth: s.width,
            borderDash: s.dash,
            pointRadius: 0,
            fill: false,
            spanGaps: false,
            tension: 0,
            order: 16 + idx + si,
          });
        });
      }
    });
  }

  // Run the pro overlays on the warm-up history + window (window.StudioWarmHistory, 18_studio_indicator_library.js), so
  // Ichimoku, Supertrend, PSAR, Keltner ... are settled on the first visible bar; then cut every series back to the window.
  function buildProOverlayDatasetsWarm(data, layerConfig = {}, datasets = [], helpers = {}) {
    const W = window.StudioWarmHistory;
    const warm = W && data ? W.get(data) : null;
    if (!warm || !Array.isArray(datasets) || helpers.nHist === undefined || helpers.totalLen === undefined) {
      return buildProOverlayDatasets(data, layerConfig, datasets, helpers);
    }
    const maxPrice = helpers.maxPrice || 1;
    const base = helpers.basePrice || 1;
    const tf = (v) => {
      if (v === null || v === undefined || !Number.isFinite(v)) return null;
      if (helpers.isNorm) return v / maxPrice;
      if (helpers.isPct) return (v / base - 1) * 100;
      return v;
    };
    const fullHist = warm.n;
    const extra = helpers.totalLen - helpers.nHist; // forecast + padding bars after the last bar
    const fullTotal = fullHist + extra;
    const padFull = (arr) => {
      const out = new Array(fullTotal).fill(null);
      if (!Array.isArray(arr)) return out;
      const off = fullHist - Math.min(arr.length, fullHist);
      const src = arr.length > fullHist ? arr.slice(arr.length - fullHist) : arr;
      for (let i = 0; i < src.length; i++) {
        const v = src[i];
        out[off + i] = (v !== undefined && v !== null && Number.isFinite(v)) ? v : null;
      }
      return out;
    };
    const fullHelpers = Object.assign({}, helpers, {
      histOpen: warm.ohlcv.open.map(tf),
      histHigh: warm.ohlcv.high.map(tf),
      histLow: warm.ohlcv.low.map(tf),
      histClose: warm.ohlcv.close.map(tf),
      histDates: warm.dates,
      nHist: fullHist,
      totalLen: fullTotal,
      padHist: padFull,
    });
    delete fullHelpers.allLabels;
    const tmp = [];
    buildProOverlayDatasets(data, layerConfig, tmp, fullHelpers);
    tmp.forEach((ds) => {
      Object.keys(ds).forEach((k) => {
        if (Array.isArray(ds[k]) && ds[k].length === fullTotal) ds[k] = ds[k].slice(warm.offset);
      });
      datasets.push(ds);
    });
  }

  window.StudioDatasetHooks = window.StudioDatasetHooks || [];
  if (!window.StudioDatasetHooks.some((fn) => fn && fn._isProOverlayHook)) {
    buildProOverlayDatasetsWarm._isProOverlayHook = true;
    window.StudioDatasetHooks.push(buildProOverlayDatasetsWarm);
  }

  // =========================================================================
  // Catalog Injection & Modal Wrapping
  // =========================================================================

  function ensureProIndicatorsInCatalog() {
    const st = ensureStudioStateParams();
    if (!Array.isArray(st.indicatorCatalog)) st.indicatorCatalog = [];
    if (!Array.isArray(st.catalogCategories)) st.catalogCategories = [];

    const existingIds = new Set(st.indicatorCatalog.map((i) => i && i.id));
    PRO_CATALOG_ITEMS.forEach((item) => {
      if (!existingIds.has(item.id)) {
        st.indicatorCatalog.push(Object.assign({}, item));
        existingIds.add(item.id);
      }
      if (item.category && !st.catalogCategories.includes(item.category)) {
        st.catalogCategories.push(item.category);
      }
    });

    // Seed Pro favorites only if user has not saved custom favorites yet
    try {
      const hasSavedFavs = window.localStorage && window.localStorage.getItem('studio_user_favorites') !== null;
      if (!hasSavedFavs && st.userFavorites instanceof Set) {
        PRO_CATALOG_ITEMS.forEach((item) => {
          if (item.favorite) st.userFavorites.add(item.id);
        });
      }
    } catch (e) {}
  }

  function installCatalogWrappers() {
    ['renderCategorySidebar', 'renderIndicatorList', 'openIndicatorModal'].forEach((fnName) => {
      const orig = window[fnName];
      if (typeof orig === 'function' && !orig._vpvrProWrapped) {
        const wrapped = function () {
          ensureProIndicatorsInCatalog();
          return orig.apply(this, arguments);
        };
        wrapped._vpvrProWrapped = true;
        window[fnName] = wrapped;
      }
    });
  }

  // =========================================================================
  // UI: VPVR Toggle Button, Chip Settings Button & Settings Popover
  // =========================================================================

  function syncVpvrButtonState() {
    if (typeof document === 'undefined') return;
    const btn = document.getElementById('btn-studio-vpvr-toggle');
    if (btn) {
      const active = isVpvrActive();
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    }
  }

  function refreshChartLive(indId) {
    if (indId === 'vpvr' && window.studioMainChartInstance && typeof window.studioMainChartInstance.update === 'function') {
      window.studioMainChartInstance.update('none');
      return;
    }
    if (typeof window.triggerStudioReRender === 'function') {
      window.triggerStudioReRender();
    } else if (window.studioMainChartInstance && typeof window.studioMainChartInstance.update === 'function') {
      window.studioMainChartInstance.update('none');
    }
  }

  function injectVpvrToggleButton() {
    if (typeof document === 'undefined') return null;
    const existing = document.getElementById('btn-studio-vpvr-toggle');
    if (existing) {
      syncVpvrButtonState();
      return existing;
    }
    const barRight = document.querySelector('#studio-active-indicators-bar .studio-active-bar-right');
    if (!barRight) return null;

    const btn = document.createElement('button');
    btn.type = 'button';
    btn.id = 'btn-studio-vpvr-toggle';
    btn.className = 'btn btn-outline btn-sm btn-vpvr-toggle';
    btn.title = 'Toggle Visible Range Volume Profile (VPVR) — right-click to configure bins';
    btn.textContent = '📊 VPVR';

    btn.addEventListener('click', () => {
      const st = ensureStudioStateParams();
      const currentlyActive = isVpvrActive();
      const next = !currentlyActive;
      st.vpvrEnabled = next;
      try {
        if (window.localStorage) {
          window.localStorage.setItem(VPVR_ENABLED_STORAGE_KEY, next ? 'true' : 'false');
        }
      } catch (e) {}

      if (Array.isArray(st.activeIndicators)) {
        const vpInd = st.activeIndicators.find((i) => i && i.id === 'vpvr');
        if (vpInd) {
          vpInd.visible = next;
          if (typeof window.saveActiveIndicatorsToStorage === 'function') window.saveActiveIndicatorsToStorage();
          if (typeof window.renderActiveIndicatorsBar === 'function') window.renderActiveIndicatorsBar();
        }
      }

      syncVpvrButtonState();
      refreshChartLive('vpvr');
      if (typeof window.showToast === 'function') {
        window.showToast(`VPVR Volume Profile ${next ? 'enabled' : 'disabled'}`, 'info');
      }
    });

    btn.addEventListener('contextmenu', (e) => {
      e.preventDefault();
      openIndicatorSettingsPopover('vpvr', btn);
    });

    const scaleToggle = document.getElementById('btn-indicator-scale-toggle');
    if (scaleToggle && scaleToggle.parentNode === barRight) {
      barRight.insertBefore(btn, scaleToggle);
    } else {
      barRight.appendChild(btn);
    }
    syncVpvrButtonState();
    return btn;
  }

  function closeIndicatorSettingsPopover() {
    if (typeof document === 'undefined') return;
    const pop = document.getElementById('studio-ind-settings-popover');
    if (pop) pop.remove();
  }

  function openIndicatorSettingsPopover(indId, anchorEl = null) {
    if (typeof document === 'undefined') return null;
    const schema = PRO_PARAM_SCHEMAS[indId];
    if (!schema) return null;

    const existingPop = document.getElementById('studio-ind-settings-popover');
    const prevTop = existingPop && existingPop.style ? existingPop.style.top : null;
    const prevLeft = existingPop && existingPop.style ? existingPop.style.left : null;
    closeIndicatorSettingsPopover();

    const st = ensureStudioStateParams();
    const meta = PRO_CATALOG_ITEMS.find((i) => i.id === indId) || { id: indId, name: indId, defaultColor: '#38BDF8' };
    const activeItem = Array.isArray(st.activeIndicators) ? st.activeIndicators.find((i) => i && i.id === indId) : null;
    const params = getIndicatorParams(indId);

    const pop = document.createElement('div');
    pop.id = 'studio-ind-settings-popover';
    pop.className = 'studio-ind-settings-popover';
    pop.dataset.indId = indId;

    // Position cleanly near anchor button (or preserve / fallback for detached or headless DOM)
    let top = 120;
    let left = 120;
    let positioned = false;
    if (anchorEl && typeof anchorEl.getBoundingClientRect === 'function') {
      const r = anchorEl.getBoundingClientRect();
      if (r && (r.bottom || r.left || r.width)) {
        const vw = window.innerWidth || 1280;
        const vh = window.innerHeight || 800;
        top = Math.min(vh - 280, Math.max(12, r.bottom + 8));
        left = Math.min(vw - 290, Math.max(12, r.left));
        positioned = true;
      }
    }
    if (!positioned && prevTop && prevLeft) {
      top = parseFloat(prevTop) || 120;
      left = parseFloat(prevLeft) || 120;
    }
    pop.style.position = 'fixed';
    pop.style.top = `${top}px`;
    pop.style.left = `${left}px`;
    pop.style.zIndex = '10020';

    const head = document.createElement('div');
    head.className = 'ind-settings-head';
    head.innerHTML = `<span class="ind-settings-title">⚙ ${escapeText(meta.name)}</span>`;
    const closeBtn = document.createElement('button');
    closeBtn.type = 'button';
    closeBtn.id = 'btn-close-ind-settings';
    closeBtn.className = 'ind-settings-close';
    closeBtn.textContent = '✕';
    closeBtn.title = 'Close';
    closeBtn.addEventListener('click', closeIndicatorSettingsPopover);
    head.appendChild(closeBtn);
    pop.appendChild(head);

    const body = document.createElement('div');
    body.className = 'ind-settings-body';

    schema.forEach((field) => {
      const row = document.createElement('div');
      row.className = 'ind-settings-row';

      const lbl = document.createElement('label');
      lbl.className = 'ind-settings-label';
      lbl.textContent = field.label;

      let ctrl;
      if (field.type === 'select') {
        ctrl = document.createElement('select');
        ctrl.className = 'ind-settings-select';
        (field.options || []).forEach((opt) => {
          const o = document.createElement('option');
          o.value = opt.value;
          o.textContent = opt.label;
          ctrl.appendChild(o);
        });
        ctrl.value = String(params[field.key] ?? field.defaultVal);
        ctrl.addEventListener('change', () => {
          st.indicatorParams[indId][field.key] = ctrl.value;
          saveIndicatorParams();
          refreshChartLive(indId);
        });
      } else if (field.type === 'checkbox') {
        ctrl = document.createElement('input');
        ctrl.type = 'checkbox';
        ctrl.className = 'ind-settings-checkbox';
        ctrl.checked = params[field.key] !== undefined ? Boolean(params[field.key]) : Boolean(field.defaultVal);
        ctrl.addEventListener('change', () => {
          st.indicatorParams[indId][field.key] = ctrl.checked;
          saveIndicatorParams();
          refreshChartLive(indId);
        });
      } else {
        ctrl = document.createElement('input');
        ctrl.type = 'number';
        ctrl.className = 'ind-settings-input';
        if (field.min !== undefined) ctrl.min = String(field.min);
        if (field.max !== undefined) ctrl.max = String(field.max);
        if (field.step !== undefined) ctrl.step = String(field.step);
        ctrl.value = String(params[field.key] ?? field.defaultVal);
        const applyNum = () => {
          const v = parseFloat(ctrl.value);
          if (!Number.isFinite(v)) return;
          const clamped = Math.max(field.min ?? -Infinity, Math.min(field.max ?? Infinity, v));
          st.indicatorParams[indId][field.key] = clamped;
          saveIndicatorParams();
          refreshChartLive(indId);
        };
        ctrl.addEventListener('input', applyNum);
        ctrl.addEventListener('change', () => {
          applyNum();
          ctrl.value = String(st.indicatorParams[indId][field.key]);
        });
      }

      ctrl.dataset.paramKey = field.key;
      row.appendChild(lbl);
      row.appendChild(ctrl);
      body.appendChild(row);
    });

    // Color picker row
    const colorRow = document.createElement('div');
    colorRow.className = 'ind-settings-row';
    const colorLbl = document.createElement('label');
    colorLbl.className = 'ind-settings-label';
    colorLbl.textContent = 'Line / Accent Color';
    const colorInput = document.createElement('input');
    colorInput.type = 'color';
    colorInput.className = 'ind-settings-color';
    const curCol = activeItem?.color || meta.defaultColor || '#38BDF8';
    colorInput.value = /^#[0-9a-f]{6}$/i.test(curCol) ? curCol : '#38BDF8';
    const applyColor = (val) => {
      if (typeof window.updateIndicatorColor === 'function') {
        window.updateIndicatorColor(indId, val);
      } else if (activeItem) {
        activeItem.color = val;
        refreshChartLive(indId);
      }
      if (typeof window.renderActiveIndicatorsBar === 'function') {
        window.renderActiveIndicatorsBar();
      }
    };
    colorInput.addEventListener('input', () => applyColor(colorInput.value));
    colorInput.addEventListener('change', () => applyColor(colorInput.value));
    colorRow.appendChild(colorLbl);
    colorRow.appendChild(colorInput);
    body.appendChild(colorRow);

    pop.appendChild(body);

    const foot = document.createElement('div');
    foot.className = 'ind-settings-foot';

    const resetBtn = document.createElement('button');
    resetBtn.type = 'button';
    resetBtn.id = 'btn-ind-settings-reset';
    resetBtn.className = 'ind-settings-btn';
    resetBtn.textContent = 'Reset Defaults';
    resetBtn.addEventListener('click', () => {
      st.indicatorParams[indId] = Object.assign({}, DEFAULT_INDICATOR_PARAMS[indId] || {});
      saveIndicatorParams();
      refreshChartLive(indId);
      openIndicatorSettingsPopover(indId, anchorEl);
      if (typeof window.showToast === 'function') {
        window.showToast(`Reset ${meta.name} parameters to defaults`, 'info');
      }
    });

    const doneBtn = document.createElement('button');
    doneBtn.type = 'button';
    doneBtn.id = 'btn-ind-settings-done';
    doneBtn.className = 'ind-settings-btn ind-settings-btn-primary';
    doneBtn.textContent = 'Done';
    doneBtn.addEventListener('click', closeIndicatorSettingsPopover);

    foot.appendChild(resetBtn);
    foot.appendChild(doneBtn);
    pop.appendChild(foot);

    if (document.body && typeof document.body.appendChild === 'function') {
      document.body.appendChild(pop);
    }
    return pop;
  }

  function enhanceActiveIndicatorChips() {
    if (typeof document === 'undefined') return;
    syncVpvrButtonState();

    const chips = document.getElementById('active-indicators-chips');
    if (!chips || typeof chips.querySelectorAll !== 'function') return;

    const tags = chips.querySelectorAll('.active-indicator-tag');
    const activeList = window.StudioState?.activeIndicators || [];

    tags.forEach((tag, idx) => {
      const colorInp = typeof tag.querySelector === 'function' ? tag.querySelector('.tag-color-input') : null;
      const indId = (colorInp && colorInp.getAttribute && colorInp.getAttribute('data-id'))
        || (colorInp && colorInp.dataset && colorInp.dataset.id)
        || (activeList[idx] && activeList[idx].id);
      if (!indId || !PRO_PARAM_SCHEMAS[indId]) return;
      if (typeof tag.querySelector === 'function' && tag.querySelector('.tag-settings-btn')) return;

      const gearBtn = document.createElement('button');
      gearBtn.type = 'button';
      gearBtn.className = 'tag-btn tag-settings-btn';
      gearBtn.title = 'Configure parameters & color';
      gearBtn.textContent = '⚙';
      if (gearBtn.dataset) gearBtn.dataset.indId = indId;
      gearBtn.addEventListener('click', (e) => {
        if (e && e.stopPropagation) e.stopPropagation();
        const openPop = document.getElementById('studio-ind-settings-popover');
        if (openPop && openPop.dataset && openPop.dataset.indId === indId) {
          closeIndicatorSettingsPopover();
        } else {
          openIndicatorSettingsPopover(indId, gearBtn);
        }
      });

      const eyeBtn = typeof tag.querySelector === 'function' ? tag.querySelector('.tag-eye-btn') : null;
      if (eyeBtn && eyeBtn.parentNode === tag) {
        tag.insertBefore(gearBtn, eyeBtn);
      } else {
        tag.appendChild(gearBtn);
      }
    });
  }

  function installActiveBarWrapper() {
    const orig = window.renderActiveIndicatorsBar;
    if (typeof orig === 'function' && !orig._vpvrProWrapped) {
      const wrapped = function () {
        const res = orig.apply(this, arguments);
        enhanceActiveIndicatorChips();
        return res;
      };
      wrapped._vpvrProWrapped = true;
      window.renderActiveIndicatorsBar = wrapped;
    }
  }

  let _globalListenersInstalled = false;
  function setupVpvrAndOverlays() {
    ensureStudioStateParams();
    ensureProIndicatorsInCatalog();
    installCatalogWrappers();
    installActiveBarWrapper();
    injectVpvrToggleButton();
    enhanceActiveIndicatorChips();

    if (!_globalListenersInstalled && typeof document !== 'undefined' && typeof document.addEventListener === 'function') {
      _globalListenersInstalled = true;
      document.addEventListener('click', (e) => {
        const target = e && e.target;
        const pop = document.getElementById('studio-ind-settings-popover');
        if (!pop) return;
        if (target && typeof target.closest === 'function') {
          if (target.closest('#studio-ind-settings-popover') || target.closest('.tag-settings-btn') || target.closest('#btn-studio-vpvr-toggle')) {
            return;
          }
        }
        closeIndicatorSettingsPopover();
      });
      document.addEventListener('keydown', (e) => {
        if (e && e.key === 'Escape') {
          closeIndicatorSettingsPopover();
        }
      });
    }
  }

  // Install wrappers immediately on script evaluation so bootstrapApp/initStudio see them on first run
  ensureStudioStateParams();
  ensureProIndicatorsInCatalog();
  installCatalogWrappers();
  installActiveBarWrapper();

  if (typeof document !== 'undefined') {
    if (document.readyState === 'loading') {
      document.addEventListener('DOMContentLoaded', setupVpvrAndOverlays);
    } else {
      setupVpvrAndOverlays();
    }
  }

  // Export clean namespace for inspection & testing
  window.StudioVpvrOverlays = {
    PRO_CATALOG_ITEMS,
    PRO_PARAM_SCHEMAS,
    DEFAULT_INDICATOR_PARAMS,
    vpvrChartPlugin,
    buildProOverlayDatasets,
    ensureProIndicatorsInCatalog,
    getIndicatorParams,
    saveIndicatorParams,
    openIndicatorSettingsPopover,
    closeIndicatorSettingsPopover,
    setupVpvrAndOverlays,
    computeVisibleVolumeProfile,
    computeATR,
    computeIchimoku,
    computeSupertrend,
    computeParabolicSAR,
    computeKeltnerChannels,
    computeDonchianChannels,
    computeTraditionalPivots,
  };
})(window);
