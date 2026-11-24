/**
 * OmniKNN Studio — technical indicator library (pure maths, no DOM).
 *
 * Every indicator here is written from its published formula (Wilder, Appel, Lane, Bollinger, Chande, Ehlers, Kaufman,
 * Tillson, Arnaud Legoux, Pring, Elder, Williams, Chaikin, Granville, Klinger, ...). The selection follows the
 * everget/tradingview-pinescript-indicators collection (https://github.com/everget/tradingview-pinescript-indicators),
 * which is GPL-3.0: none of its Pine code is copied or translated here, it was used only as the list of which
 * indicators to offer. See docs/STUDIO.md ("Sources and licences").
 *
 * Conventions (the same as TradingView's Pine v5 built-ins):
 *   - EMA and Wilder's RMA start from the SMA of their first `length` values (ta.ema / ta.rma).
 *   - Standard deviation is the population one (ta.stdev, divide by n).
 *   - A value that cannot be computed yet (warm-up, missing input, division by zero) is null.
 *
 * Loaded as a plain browser script (window.StudioIndicators) and as a CommonJS module for the Node test
 * (tests/js/test_studio_indicators.js).
 */
(function (root) {
  'use strict';

  const NaNv = Number.NaN;

  // ---------------------------------------------------------------------------
  // Array helpers (all work on plain arrays of numbers, NaN = missing)
  // ---------------------------------------------------------------------------
  function toNum(arr, n) {
    const out = new Array(n);
    for (let i = 0; i < n; i++) {
      const v = arr ? arr[i] : undefined;
      out[i] = (v === null || v === undefined || v === '') ? NaNv : Number(v);
      if (!Number.isFinite(out[i])) out[i] = NaNv;
    }
    return out;
  }
  const fin = (v) => typeof v === 'number' && Number.isFinite(v);
  const nanArr = (n) => new Array(n).fill(NaNv);
  const map2 = (a, b, f) => a.map((v, i) => (fin(v) && fin(b[i]) ? f(v, b[i]) : NaNv));
  const map1 = (a, f) => a.map((v, i) => (fin(v) ? f(v, i) : NaNv));
  const sub = (a, b) => map2(a, b, (x, y) => x - y);
  const add = (a, b) => map2(a, b, (x, y) => x + y);
  const mul = (a, b) => map2(a, b, (x, y) => x * y);
  const div = (a, b) => map2(a, b, (x, y) => (y !== 0 ? x / y : NaNv));
  const scale = (a, k) => map1(a, (x) => x * k);

  // Value `k` bars back (NaN before the start)
  function lag(a, k) {
    const out = nanArr(a.length);
    for (let i = k; i < a.length; i++) out[i] = a[i - k];
    return out;
  }
  function change(a, k = 1) {
    return sub(a, lag(a, k));
  }

  // Rolling window helper: f(windowValues) when the last `n` values are all finite
  function rolling(a, n, f) {
    const out = nanArr(a.length);
    n = Math.max(1, Math.round(n));
    let run = 0;
    for (let i = 0; i < a.length; i++) {
      run = fin(a[i]) ? run + 1 : 0;
      if (run >= n) out[i] = f(a, i - n + 1, i);
    }
    return out;
  }

  function sma(a, n) {
    n = Math.max(1, Math.round(n));
    const out = nanArr(a.length);
    let sum = 0;
    let run = 0;
    for (let i = 0; i < a.length; i++) {
      if (!fin(a[i])) { run = 0; sum = 0; continue; }
      run++;
      sum += a[i];
      if (run > n) sum -= a[i - n];
      if (run >= n) out[i] = sum / n;
    }
    return out;
  }
  function sum(a, n) {
    return scale(sma(a, n), Math.max(1, Math.round(n)));
  }

  // Exponential average with smoothing alpha, seeded by the SMA of the first n values (restarts after a gap)
  function emaAlpha(a, n, alpha) {
    n = Math.max(1, Math.round(n));
    const out = nanArr(a.length);
    let prev = NaNv;
    let run = 0;
    let seed = 0;
    for (let i = 0; i < a.length; i++) {
      const v = a[i];
      if (!fin(v)) { prev = NaNv; run = 0; seed = 0; continue; }
      if (fin(prev)) {
        prev = alpha * v + (1 - alpha) * prev;
        out[i] = prev;
        continue;
      }
      run++;
      seed += v;
      if (run >= n) {
        prev = seed / n;
        out[i] = prev;
      }
    }
    return out;
  }
  const ema = (a, n) => emaAlpha(a, n, 2 / (Math.max(1, Math.round(n)) + 1));
  const rma = (a, n) => emaAlpha(a, n, 1 / Math.max(1, Math.round(n)));

  function wma(a, n) {
    n = Math.max(1, Math.round(n));
    const den = n * (n + 1) / 2;
    return rolling(a, n, (x, s, e) => {
      let acc = 0;
      for (let j = s, w = 1; j <= e; j++, w++) acc += x[j] * w;
      return acc / den;
    });
  }
  function weighted(a, weights) {
    const n = weights.length;
    const den = weights.reduce((p, q) => p + q, 0);
    return rolling(a, n, (x, s) => {
      let acc = 0;
      for (let j = 0; j < n; j++) acc += x[s + j] * weights[j];
      return den !== 0 ? acc / den : NaNv;
    });
  }
  function stdev(a, n) {
    return rolling(a, n, (x, s, e) => {
      const m = e - s + 1;
      let mean = 0;
      for (let j = s; j <= e; j++) mean += x[j];
      mean /= m;
      let v = 0;
      for (let j = s; j <= e; j++) v += (x[j] - mean) * (x[j] - mean);
      return Math.sqrt(v / m);
    });
  }
  // Mean absolute deviation around the window mean (ta.dev)
  function meanDev(a, n) {
    return rolling(a, n, (x, s, e) => {
      const m = e - s + 1;
      let mean = 0;
      for (let j = s; j <= e; j++) mean += x[j];
      mean /= m;
      let v = 0;
      for (let j = s; j <= e; j++) v += Math.abs(x[j] - mean);
      return v / m;
    });
  }
  const highest = (a, n) => rolling(a, n, (x, s, e) => { let m = -Infinity; for (let j = s; j <= e; j++) if (x[j] > m) m = x[j]; return m; });
  const lowest = (a, n) => rolling(a, n, (x, s, e) => { let m = Infinity; for (let j = s; j <= e; j++) if (x[j] < m) m = x[j]; return m; });
  // Bars since the highest / lowest value in the window (0 = this bar), the most recent one on ties
  const highestBars = (a, n) => rolling(a, n, (x, s, e) => { let m = -Infinity; let k = e; for (let j = s; j <= e; j++) if (x[j] >= m) { m = x[j]; k = j; } return e - k; });
  const lowestBars = (a, n) => rolling(a, n, (x, s, e) => { let m = Infinity; let k = e; for (let j = s; j <= e; j++) if (x[j] <= m) { m = x[j]; k = j; } return e - k; });

  function percentile(sorted, p) {
    if (!sorted.length) return NaNv;
    const pos = (sorted.length - 1) * p;
    const lo = Math.floor(pos);
    const hi = Math.ceil(pos);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
  }
  const rollingPct = (a, n, p) => rolling(a, n, (x, s, e) => percentile(x.slice(s, e + 1).sort((u, v) => u - v), p));
  const median = (a, n) => rollingPct(a, n, 0.5);

  // Least-squares line over the last n values, evaluated `offset` bars back from the newest (ta.linreg)
  function linreg(a, n, offset = 0) {
    return rolling(a, n, (x, s, e) => {
      const m = e - s + 1;
      let sx = 0, sy = 0, sxy = 0, sxx = 0;
      for (let j = 0; j < m; j++) {
        const y = x[s + j];
        sx += j; sy += y; sxy += j * y; sxx += j * j;
      }
      const den = m * sxx - sx * sx;
      const slope = den !== 0 ? (m * sxy - sx * sy) / den : 0;
      const intercept = (sy - slope * sx) / m;
      return intercept + slope * (m - 1 - offset);
    });
  }
  function linregSlope(a, n) {
    return rolling(a, n, (x, s, e) => {
      const m = e - s + 1;
      let sx = 0, sy = 0, sxy = 0, sxx = 0;
      for (let j = 0; j < m; j++) {
        const y = x[s + j];
        sx += j; sy += y; sxy += j * y; sxx += j * j;
      }
      const den = m * sxx - sx * sx;
      return den !== 0 ? (m * sxy - sx * sy) / den : 0;
    });
  }

  function trueRange(h, l, c) {
    const out = nanArr(c.length);
    for (let i = 0; i < c.length; i++) {
      if (!fin(h[i]) || !fin(l[i])) continue;
      const pc = i > 0 ? c[i - 1] : NaNv;
      out[i] = fin(pc) ? Math.max(h[i] - l[i], Math.abs(h[i] - pc), Math.abs(l[i] - pc)) : h[i] - l[i];
    }
    return out;
  }
  const atr = (h, l, c, n) => rma(trueRange(h, l, c), n);

  function rsi(src, n) {
    const ch = change(src);
    const up = rma(map1(ch, (v) => Math.max(v, 0)), n);
    const dn = rma(map1(ch, (v) => Math.max(-v, 0)), n);
    return map2(up, dn, (u, d) => (d === 0 ? (u === 0 ? 50 : 100) : 100 - 100 / (1 + u / d)));
  }
  // Raw stochastic of a series against its own n-bar range (0-100)
  function stochOf(src, h, l, n) {
    const hh = highest(h, n);
    const ll = lowest(l, n);
    return src.map((v, i) => (fin(v) && fin(hh[i]) && fin(ll[i]) && hh[i] !== ll[i] ? 100 * (v - ll[i]) / (hh[i] - ll[i]) : NaNv));
  }
  // Recursive filter over a series (f gets the value, the previous output and the index); NaN input resets
  function recurse(a, f, seed) {
    const out = nanArr(a.length);
    let prev = NaNv;
    for (let i = 0; i < a.length; i++) {
      if (!fin(a[i])) { prev = NaNv; continue; }
      prev = fin(prev) ? f(a[i], prev, i) : (seed ? seed(a[i], i) : a[i]);
      out[i] = prev;
    }
    return out;
  }

  // Moving average by name (for indicators with an MA-type setting)
  function maByType(type, a, n, v) {
    switch (String(type || 'sma').toLowerCase()) {
      case 'ema': return ema(a, n);
      case 'wma': return wma(a, n);
      case 'rma': return rma(a, n);
      case 'hma': return hma(a, n);
      case 'vwma': return v ? div(sma(mul(a, v), n), sma(v, n)) : sma(a, n);
      default: return sma(a, n);
    }
  }
  function hma(a, n) {
    n = Math.max(2, Math.round(n));
    const half = wma(a, Math.max(1, Math.floor(n / 2)));
    const full = wma(a, n);
    return wma(map2(half, full, (x, y) => 2 * x - y), Math.max(1, Math.floor(Math.sqrt(n))));
  }

  // ---------------------------------------------------------------------------
  // Source selection
  // ---------------------------------------------------------------------------
  function source(d, name) {
    switch (name) {
      case 'open': return d.open;
      case 'high': return d.high;
      case 'low': return d.low;
      case 'hl2': return d.hl2;
      case 'hlc3': return d.hlc3;
      case 'ohlc4': return d.ohlc4;
      default: return d.close;
    }
  }
  function prepare(ohlcv) {
    const close = ohlcv.close || [];
    const n = close.length;
    const c = toNum(close, n);
    const o = ohlcv.open ? toNum(ohlcv.open, n) : c.slice();
    const h = ohlcv.high ? toNum(ohlcv.high, n) : c.slice();
    const l = ohlcv.low ? toNum(ohlcv.low, n) : c.slice();
    const v = ohlcv.volume ? toNum(ohlcv.volume, n) : nanArr(n);
    const d = { open: o, high: h, low: l, close: c, volume: v, n };
    d.hl2 = map2(h, l, (x, y) => (x + y) / 2);
    d.hlc3 = h.map((x, i) => (fin(x) && fin(l[i]) && fin(c[i]) ? (x + l[i] + c[i]) / 3 : NaNv));
    d.ohlc4 = h.map((x, i) => (fin(x) && fin(l[i]) && fin(c[i]) && fin(o[i]) ? (o[i] + x + l[i] + c[i]) / 4 : NaNv));
    return d;
  }

  // ---------------------------------------------------------------------------
  // Parameter schema helpers
  // ---------------------------------------------------------------------------
  const P = {
    len: (def, label = 'Length', min = 1, max = 500) => ({ key: 'length', label, type: 'number', min, max, step: 1, defaultVal: def }),
    num: (key, label, def, min, max, step = 1) => ({ key, label, type: 'number', min, max, step, defaultVal: def }),
    src: (def = 'close') => ({
      key: 'source', label: 'Source', type: 'select', defaultVal: def,
      options: ['close', 'open', 'high', 'low', 'hl2', 'hlc3', 'ohlc4'].map((s) => ({ value: s, label: s })),
    }),
    ma: (key, label, def = 'sma') => ({
      key, label, type: 'select', defaultVal: def,
      options: [['sma', 'SMA'], ['ema', 'EMA'], ['wma', 'WMA'], ['rma', 'RMA (Wilder)'], ['hma', 'HMA']].map(([value, lbl]) => ({ value, label: lbl })),
    }),
  };

  const C = {
    blue: '#2962FF', orange: '#FF6D00', red: '#F23645', green: '#089981', teal: '#26A69A', purple: '#9C27B0',
    yellow: '#FBBF24', sky: '#38BDF8', pink: '#E91E63', lime: '#A3E635', grey: '#787B86', cyan: '#00BCD4', violet: '#7E57C2',
  };

  // ---------------------------------------------------------------------------
  // The library. Each entry:
  //   id, name, short (pane label), category, overlay (true = on the price chart), description,
  //   params: [schema...], outputs: [{ key, label, color, style: line|hist|dots|step|area, width, dash }],
  //   fills: [{ from, to, color }] (shade between two outputs), levels: [values] (pane reference lines),
  //   band: [lo, hi] (shaded pane zone), range: [min, max] (fixed pane scale), compute(d, p) -> { key: array }
  // ---------------------------------------------------------------------------
  const CAT = {
    ma: 'Library: Moving Averages',
    bands: 'Library: Bands, Channels & Stops',
    osc: 'Library: Oscillators',
    trend: 'Library: Trend & Direction',
    vol: 'Library: Volume',
    stat: 'Library: Volatility & Statistics',
  };

  const LIB = [];
  function def(spec) {
    spec.params = spec.params || [];
    spec.outputs = spec.outputs || [{ key: 'v', label: spec.short || spec.name, color: C.sky }];
    LIB.push(spec);
  }
  // A one-line moving average on a chosen source
  function defMA(id, name, short, description, fn, extraParams = [], color = C.blue, defLen = 20) {
    def({
      id, name, short, description, category: CAT.ma, overlay: true,
      params: [P.len(defLen), P.src(), ...extraParams],
      outputs: [{ key: 'ma', label: short, color, width: 1.8 }],
      compute: (d, p) => ({ ma: fn(source(d, p.source), p, d) }),
    });
  }

  // ===== Moving averages =====
  defMA('lib_sma', 'Simple Moving Average (SMA)', 'SMA', 'Arithmetic mean of the last N values.', (s, p) => sma(s, p.length), [], C.blue, 20);
  defMA('lib_ema', 'Exponential Moving Average (EMA)', 'EMA', 'Weights recent values exponentially, alpha = 2 / (N + 1).', (s, p) => ema(s, p.length), [], C.orange, 20);
  defMA('lib_wma', 'Weighted Moving Average (WMA)', 'WMA', 'Linearly weighted mean (newest weight N, oldest 1).', (s, p) => wma(s, p.length), [], C.teal, 20);
  defMA('lib_rma', "Wilder's Smoothed MA (RMA / SMMA)", 'RMA', "Wilder's smoothing, alpha = 1 / N (used inside RSI, ATR and ADX).", (s, p) => rma(s, p.length), [], C.purple, 14);
  defMA('lib_dema', 'Double Exponential MA (DEMA)', 'DEMA', 'Mulloy: 2 x EMA - EMA(EMA); less lag than an EMA.', (s, p) => {
    const e1 = ema(s, p.length);
    return map2(e1, ema(e1, p.length), (a, b) => 2 * a - b);
  }, [], C.pink, 20);
  defMA('lib_tema', 'Triple Exponential MA (TEMA)', 'TEMA', 'Mulloy: 3 x EMA - 3 x EMA2 + EMA3.', (s, p) => {
    const e1 = ema(s, p.length);
    const e2 = ema(e1, p.length);
    const e3 = ema(e2, p.length);
    return e1.map((a, i) => (fin(a) && fin(e2[i]) && fin(e3[i]) ? 3 * a - 3 * e2[i] + e3[i] : NaNv));
  }, [], C.cyan, 20);
  defMA('lib_hma', 'Hull Moving Average (HMA)', 'HMA', 'Alan Hull: WMA(2 x WMA(N/2) - WMA(N), sqrt N); smooth and fast.', (s, p) => hma(s, p.length), [], C.yellow, 21);
  defMA('lib_vwma', 'Volume-Weighted Moving Average (VWMA)', 'VWMA', 'SMA of price x volume divided by SMA of volume.', (s, p, d) => div(sma(mul(s, d.volume), p.length), sma(d.volume, p.length)), [], C.lime, 20);
  defMA('lib_alma', 'Arnaud Legoux Moving Average (ALMA)', 'ALMA', 'Gaussian-weighted MA; offset moves the peak weight, sigma sets its width.', (s, p) => {
    const n = Math.max(1, Math.round(p.length));
    const m = p.offset * (n - 1);
    const sg = n / p.sigma;
    const w = [];
    for (let i = 0; i < n; i++) w.push(Math.exp(-((i - m) * (i - m)) / (2 * sg * sg)));
    return weighted(s, w);
  }, [P.num('offset', 'Offset', 0.85, 0, 1, 0.01), P.num('sigma', 'Sigma', 6, 0.5, 20, 0.5)], C.violet, 9);
  defMA('lib_kama', 'Kaufman Adaptive Moving Average (KAMA)', 'KAMA', 'Speeds up in trends and slows in noise using the efficiency ratio.', (s, p) => {
    const n = Math.max(1, Math.round(p.length));
    const fast = 2 / (p.fast + 1);
    const slow = 2 / (p.slow + 1);
    const out = nanArr(s.length);
    let prev = NaNv;
    for (let i = 0; i < s.length; i++) {
      if (i < n || !fin(s[i]) || !fin(s[i - n])) { if (!fin(s[i])) prev = NaNv; continue; }
      let noise = 0;
      let ok = true;
      for (let j = i - n + 1; j <= i; j++) { if (!fin(s[j]) || !fin(s[j - 1])) { ok = false; break; } noise += Math.abs(s[j] - s[j - 1]); }
      if (!ok) continue;
      const er = noise !== 0 ? Math.abs(s[i] - s[i - n]) / noise : 0;
      const sc = Math.pow(er * (fast - slow) + slow, 2);
      if (!fin(prev)) prev = s[i - 1]; // seeds from the previous price
      prev = prev + sc * (s[i] - prev);
      out[i] = prev;
    }
    return out;
  }, [P.num('fast', 'Fast Length', 2, 1, 50), P.num('slow', 'Slow Length', 30, 2, 200)], C.green, 10);
  defMA('lib_t3', 'Tillson T3 Moving Average', 'T3', 'Six chained EMAs blended by the volume factor (Tillson, 1998).', (s, p) => {
    const n = p.length;
    const v = p.vfactor;
    const e1 = ema(s, n), e2 = ema(e1, n), e3 = ema(e2, n), e4 = ema(e3, n), e5 = ema(e4, n), e6 = ema(e5, n);
    const c1 = -v * v * v;
    const c2 = 3 * v * v + 3 * v * v * v;
    const c3 = -6 * v * v - 3 * v - 3 * v * v * v;
    const c4 = 1 + 3 * v + v * v * v + 3 * v * v;
    return e6.map((x, i) => (fin(x) && fin(e5[i]) && fin(e4[i]) && fin(e3[i]) ? c1 * x + c2 * e5[i] + c3 * e4[i] + c4 * e3[i] : NaNv));
  }, [P.num('vfactor', 'Volume Factor', 0.7, 0, 1, 0.05)], C.red, 5);
  defMA('lib_zlema', 'Zero-Lag Exponential MA (ZLEMA)', 'ZLEMA', 'EMA of price + (price - price lag), lag = (N - 1) / 2 (Ehlers & Way).', (s, p) => {
    const lg = Math.floor((Math.round(p.length) - 1) / 2);
    return ema(map2(s, lag(s, lg), (a, b) => a + (a - b)), p.length);
  }, [], C.sky, 21);
  defMA('lib_trima', 'Triangular Moving Average (TRIMA)', 'TRIMA', 'SMA of an SMA: the middle of the window weighs most.', (s, p) => {
    const n = Math.max(1, Math.round(p.length));
    return sma(sma(s, Math.ceil(n / 2)), Math.floor(n / 2) + 1);
  }, [], C.grey, 20);
  defMA('lib_lsma', 'Least Squares Moving Average (LSMA)', 'LSMA', 'End point of the N-bar linear regression line (ta.linreg).', (s, p) => linreg(s, p.length, p.offset), [P.num('offset', 'Offset', 0, 0, 100)], C.pink, 25);
  defMA('lib_mcginley', 'McGinley Dynamic', 'McGinley', 'MD = MD[1] + (P - MD[1]) / (N x (P / MD[1])^4); tracks price without whipsaws.', (s, p) => {
    const n = Math.max(1, p.length);
    const seed = ema(s, n);
    const out = nanArr(s.length);
    let prev = NaNv;
    for (let i = 0; i < s.length; i++) {
      if (!fin(s[i])) { prev = NaNv; continue; }
      if (!fin(prev)) { if (fin(seed[i])) prev = seed[i]; out[i] = prev; continue; }
      const ratio = s[i] / prev;
      prev = prev + (s[i] - prev) / (n * Math.pow(ratio, 4));
      out[i] = prev;
    }
    return out;
  }, [], C.yellow, 14);
  defMA('lib_vidya', 'Variable Index Dynamic Average (VIDYA)', 'VIDYA', 'Chande: an EMA whose speed scales with |CMO|.', (s, p) => {
    const alpha = 2 / (Math.max(1, p.length) + 1);
    const k = map1(cmo(s, p.cmo), (x) => Math.abs(x) / 100);
    const out = nanArr(s.length);
    let prev = NaNv;
    for (let i = 0; i < s.length; i++) {
      if (!fin(s[i]) || !fin(k[i])) { if (!fin(s[i])) prev = NaNv; continue; }
      prev = fin(prev) ? alpha * k[i] * s[i] + (1 - alpha * k[i]) * prev : s[i];
      out[i] = prev;
    }
    return out;
  }, [P.num('cmo', 'CMO Length', 9, 2, 100)], C.teal, 20);
  defMA('lib_frama', 'Fractal Adaptive Moving Average (FRAMA)', 'FRAMA', "Ehlers: alpha from the fractal dimension of the last N bars.", (s, p, d) => {
    let n = Math.max(4, Math.round(p.length));
    if (n % 2) n += 1;
    const h = n / 2;
    const out = nanArr(s.length);
    let prev = NaNv;
    for (let i = 0; i < s.length; i++) {
      if (!fin(s[i])) { prev = NaNv; continue; }
      if (i < n - 1) continue;
      let h1 = -Infinity, l1 = Infinity, h2 = -Infinity, l2 = Infinity, ok = true;
      for (let j = i - n + 1; j <= i; j++) {
        const hi = d.high[j], lo = d.low[j];
        if (!fin(hi) || !fin(lo)) { ok = false; break; }
        if (j <= i - h) { h1 = Math.max(h1, hi); l1 = Math.min(l1, lo); } else { h2 = Math.max(h2, hi); l2 = Math.min(l2, lo); }
      }
      if (!ok) continue;
      const n1 = (h1 - l1) / h;
      const n2 = (h2 - l2) / h;
      const n3 = (Math.max(h1, h2) - Math.min(l1, l2)) / n;
      let dim = 1;
      if (n1 > 0 && n2 > 0 && n3 > 0) dim = (Math.log(n1 + n2) - Math.log(n3)) / Math.log(2);
      const alpha = Math.min(1, Math.max(0.01, Math.exp(-4.6 * (dim - 1))));
      prev = fin(prev) ? alpha * s[i] + (1 - alpha) * prev : s[i];
      out[i] = prev;
    }
    return out;
  }, [], C.orange, 16);
  defMA('lib_supersmoother', 'Ehlers Super Smoother Filter', 'SuperSmoother', 'Two-pole Butterworth low-pass filter with almost no aliasing (Ehlers).', (s, p) => {
    const n = Math.max(2, p.length);
    const a1 = Math.exp(-1.414 * Math.PI / n);
    const b1 = 2 * a1 * Math.cos(1.414 * Math.PI / n);
    const c2 = b1, c3 = -a1 * a1, c1 = 1 - c2 - c3;
    const out = nanArr(s.length);
    for (let i = 0; i < s.length; i++) {
      if (!fin(s[i])) continue;
      const s1 = fin(s[i - 1]) ? s[i - 1] : s[i];
      const f1 = fin(out[i - 1]) ? out[i - 1] : s[i];
      const f2 = fin(out[i - 2]) ? out[i - 2] : f1;
      out[i] = c1 * (s[i] + s1) / 2 + c2 * f1 + c3 * f2;
    }
    return out;
  }, [], C.violet, 10);
  defMA('lib_laguerre', 'Laguerre Filter', 'Laguerre', 'Ehlers four-element Laguerre filter; gamma sets the damping.', (s, p) => {
    const g = p.gamma;
    const out = nanArr(s.length);
    let L0 = NaNv, L1 = NaNv, L2 = NaNv, L3 = NaNv;
    for (let i = 0; i < s.length; i++) {
      if (!fin(s[i])) { L0 = L1 = L2 = L3 = NaNv; continue; }
      if (!fin(L0)) { L0 = L1 = L2 = L3 = s[i]; out[i] = s[i]; continue; }
      const p0 = L0, p1 = L1, p2 = L2;
      L0 = (1 - g) * s[i] + g * p0;
      L1 = -g * L0 + p0 + g * p1;
      L2 = -g * L1 + p1 + g * p2;
      L3 = -g * L2 + p2 + g * L3;
      out[i] = (L0 + 2 * L1 + 2 * L2 + L3) / 6;
    }
    return out;
  }, [P.num('gamma', 'Gamma', 0.8, 0, 0.99, 0.01)], C.lime, 1);
  defMA('lib_median', 'Moving Median', 'Median', 'Median of the last N values; ignores single spikes.', (s, p) => median(s, p.length), [], C.grey, 20);
  defMA('lib_gmean', 'Moving Geometric Mean', 'GeoMean', 'exp(SMA(ln price)); the compounding-rate average.', (s, p) => map1(sma(map1(s, (x) => (x > 0 ? Math.log(x) : NaNv)), p.length), Math.exp), [], C.cyan, 20);
  defMA('lib_hmean', 'Moving Harmonic Mean', 'HarmMean', 'N / sum(1 / price).', (s, p) => map1(sma(map1(s, (x) => (x !== 0 ? 1 / x : NaNv)), p.length), (x) => (x !== 0 ? 1 / x : NaNv)), [], C.purple, 20);
  defMA('lib_swma', 'Sine-Weighted Moving Average', 'SineWMA', 'Weights follow half a sine wave, the middle of the window weighs most.', (s, p) => {
    const n = Math.max(1, Math.round(p.length));
    const w = [];
    for (let i = 0; i < n; i++) w.push(Math.sin(Math.PI * (i + 1) / (n + 1)));
    return weighted(s, w);
  }, [], C.red, 21);

  def({
    id: 'lib_ma_cross', name: 'Moving Average Cross (fast / slow)', short: 'MA Cross', category: CAT.ma, overlay: true,
    description: 'Two moving averages of any type; the fast one crossing the slow one is the classic trend signal.',
    params: [P.num('fast', 'Fast Length', 9, 1, 500), P.num('slow', 'Slow Length', 21, 2, 500), P.ma('type', 'MA Type', 'ema'), P.src()],
    outputs: [{ key: 'fast', label: 'Fast', color: C.yellow, width: 1.6 }, { key: 'slow', label: 'Slow', color: C.blue, width: 1.8 }],
    compute: (d, p) => {
      const s = source(d, p.source);
      return { fast: maByType(p.type, s, p.fast, d.volume), slow: maByType(p.type, s, p.slow, d.volume) };
    },
  });
  def({
    id: 'lib_ma_ribbon', name: 'Moving Average Ribbon (EMA 20-50-100-200)', short: 'EMA Ribbon', category: CAT.ma, overlay: true,
    description: 'Four EMAs (20, 50, 100, 200 by default); a fanned-out ribbon marks a strong trend.',
    params: [P.num('l1', 'Length 1', 20, 1, 500), P.num('l2', 'Length 2', 50, 1, 500), P.num('l3', 'Length 3', 100, 1, 500), P.num('l4', 'Length 4', 200, 1, 1000), P.ma('type', 'MA Type', 'ema')],
    outputs: [
      { key: 'm1', label: 'MA 1', color: '#FFEB3B', width: 1.3 }, { key: 'm2', label: 'MA 2', color: '#FF9800', width: 1.3 },
      { key: 'm3', label: 'MA 3', color: '#F44336', width: 1.3 }, { key: 'm4', label: 'MA 4', color: '#2196F3', width: 1.6 },
    ],
    compute: (d, p) => ({ m1: maByType(p.type, d.close, p.l1), m2: maByType(p.type, d.close, p.l2), m3: maByType(p.type, d.close, p.l3), m4: maByType(p.type, d.close, p.l4) }),
  });

  // ===== Bands, channels & trailing stops =====
  def({
    id: 'lib_bbands', name: 'Bollinger Bands', short: 'BB', category: CAT.bands, overlay: true,
    description: 'SMA basis with bands at +/- k standard deviations (John Bollinger).',
    params: [P.len(20), P.num('mult', 'StdDev Multiplier', 2, 0.1, 10, 0.1), P.ma('type', 'Basis MA', 'sma'), P.src()],
    outputs: [{ key: 'upper', label: 'Upper', color: C.teal, width: 1.2 }, { key: 'basis', label: 'Basis', color: C.orange, width: 1.2 }, { key: 'lower', label: 'Lower', color: C.teal, width: 1.2 }],
    fills: [{ from: 'upper', to: 'lower', color: 'rgba(38, 166, 154, 0.07)' }],
    compute: (d, p) => {
      const s = source(d, p.source);
      const basis = maByType(p.type, s, p.length, d.volume);
      const sd = stdev(s, p.length);
      return { basis, upper: map2(basis, sd, (b, x) => b + p.mult * x), lower: map2(basis, sd, (b, x) => b - p.mult * x) };
    },
  });
  def({
    id: 'lib_envelope', name: 'Moving Average Envelope', short: 'Envelope', category: CAT.bands, overlay: true,
    description: 'A moving average with bands a fixed percentage above and below it.',
    params: [P.len(20), P.num('pct', 'Percent', 2.5, 0.1, 50, 0.1), P.ma('type', 'MA Type', 'sma'), P.src()],
    outputs: [{ key: 'upper', label: 'Upper', color: C.blue, width: 1.1 }, { key: 'basis', label: 'Basis', color: C.orange, width: 1.1 }, { key: 'lower', label: 'Lower', color: C.blue, width: 1.1 }],
    fills: [{ from: 'upper', to: 'lower', color: 'rgba(41, 98, 255, 0.06)' }],
    compute: (d, p) => {
      const basis = maByType(p.type, source(d, p.source), p.length, d.volume);
      return { basis, upper: scale(basis, 1 + p.pct / 100), lower: scale(basis, 1 - p.pct / 100) };
    },
  });
  def({
    id: 'lib_accbands', name: 'Acceleration Bands (Headley)', short: 'AccBands', category: CAT.bands, overlay: true,
    description: 'Price Headley: SMA of high x (1 + 4 x (H-L)/(H+L)) and the mirror for lows.',
    params: [P.len(20), P.num('factor', 'Width Factor', 4, 0.5, 20, 0.5)],
    outputs: [{ key: 'upper', label: 'Upper', color: C.purple, width: 1.1 }, { key: 'mid', label: 'Middle', color: C.grey, width: 1.1 }, { key: 'lower', label: 'Lower', color: C.purple, width: 1.1 }],
    fills: [{ from: 'upper', to: 'lower', color: 'rgba(156, 39, 176, 0.05)' }],
    compute: (d, p) => {
      const w = map2(d.high, d.low, (h, l) => (h + l !== 0 ? (h - l) / (h + l) : NaNv));
      return {
        upper: sma(map2(d.high, w, (h, x) => h * (1 + p.factor * x)), p.length),
        lower: sma(map2(d.low, w, (l, x) => l * (1 - p.factor * x)), p.length),
        mid: sma(d.close, p.length),
      };
    },
  });
  def({
    id: 'lib_madbands', name: 'Mean Absolute Deviation Bands', short: 'MAD Bands', category: CAT.bands, overlay: true,
    description: 'SMA +/- k x mean absolute deviation; less sensitive to outliers than Bollinger Bands.',
    params: [P.len(20), P.num('mult', 'Multiplier', 2, 0.1, 10, 0.1), P.src()],
    outputs: [{ key: 'upper', label: 'Upper', color: C.cyan, width: 1.1 }, { key: 'basis', label: 'Basis', color: C.grey, width: 1.1 }, { key: 'lower', label: 'Lower', color: C.cyan, width: 1.1 }],
    fills: [{ from: 'upper', to: 'lower', color: 'rgba(0, 188, 212, 0.05)' }],
    compute: (d, p) => {
      const s = source(d, p.source);
      const basis = sma(s, p.length);
      const md = meanDev(s, p.length);
      return { basis, upper: map2(basis, md, (b, x) => b + p.mult * x), lower: map2(basis, md, (b, x) => b - p.mult * x) };
    },
  });
  def({
    id: 'lib_starc', name: 'STARC Bands (Stoller)', short: 'STARC', category: CAT.bands, overlay: true,
    description: 'Manning Stoller: SMA(6) +/- k x ATR(15).',
    params: [P.len(6, 'SMA Length'), P.num('atrLen', 'ATR Length', 15, 1, 200), P.num('mult', 'ATR Multiplier', 2, 0.1, 10, 0.1)],
    outputs: [{ key: 'upper', label: 'Upper', color: C.red, width: 1.1 }, { key: 'mid', label: 'Middle', color: C.grey, width: 1.1 }, { key: 'lower', label: 'Lower', color: C.green, width: 1.1 }],
    fills: [{ from: 'upper', to: 'lower', color: 'rgba(120, 123, 134, 0.06)' }],
    compute: (d, p) => {
      const mid = sma(d.close, p.length);
      const a = atr(d.high, d.low, d.close, p.atrLen);
      return { mid, upper: map2(mid, a, (m, x) => m + p.mult * x), lower: map2(mid, a, (m, x) => m - p.mult * x) };
    },
  });
  def({
    id: 'lib_lrc', name: 'Linear Regression Bands', short: 'LinReg Bands', category: CAT.bands, overlay: true,
    description: 'Rolling least-squares line with bands at +/- k standard deviations.',
    params: [P.len(50), P.num('mult', 'StdDev Multiplier', 2, 0.1, 10, 0.1), P.src()],
    outputs: [{ key: 'upper', label: 'Upper', color: C.blue, width: 1.1 }, { key: 'mid', label: 'Regression', color: C.red, width: 1.3 }, { key: 'lower', label: 'Lower', color: C.blue, width: 1.1 }],
    fills: [{ from: 'upper', to: 'lower', color: 'rgba(41, 98, 255, 0.05)' }],
    compute: (d, p) => {
      const s = source(d, p.source);
      const mid = linreg(s, p.length, 0);
      const sd = stdev(s, p.length);
      return { mid, upper: map2(mid, sd, (m, x) => m + p.mult * x), lower: map2(mid, sd, (m, x) => m - p.mult * x) };
    },
  });
  def({
    id: 'lib_ma_channel', name: 'Moving Average Channel (High / Low)', short: 'MA Channel', category: CAT.bands, overlay: true,
    description: 'A moving average of the highs and one of the lows.',
    params: [P.len(20), P.ma('type', 'MA Type', 'sma')],
    outputs: [{ key: 'upper', label: 'High MA', color: C.green, width: 1.1 }, { key: 'lower', label: 'Low MA', color: C.red, width: 1.1 }],
    fills: [{ from: 'upper', to: 'lower', color: 'rgba(8, 153, 129, 0.06)' }],
    compute: (d, p) => ({ upper: maByType(p.type, d.high, p.length), lower: maByType(p.type, d.low, p.length) }),
  });
  def({
    id: 'lib_iqr_bands', name: 'Interquartile Range Bands', short: 'IQR Bands', category: CAT.bands, overlay: true,
    description: 'Rolling median with bands at Q3 + k x IQR and Q1 - k x IQR (Tukey fences).',
    params: [P.len(20), P.num('mult', 'IQR Multiplier', 1.5, 0, 5, 0.1), P.src()],
    outputs: [{ key: 'upper', label: 'Upper Fence', color: C.orange, width: 1.1 }, { key: 'mid', label: 'Median', color: C.grey, width: 1.1 }, { key: 'lower', label: 'Lower Fence', color: C.orange, width: 1.1 }],
    fills: [{ from: 'upper', to: 'lower', color: 'rgba(255, 109, 0, 0.05)' }],
    compute: (d, p) => {
      const s = source(d, p.source);
      const q1 = rollingPct(s, p.length, 0.25);
      const q3 = rollingPct(s, p.length, 0.75);
      return { mid: median(s, p.length), upper: map2(q3, q1, (a, b) => a + p.mult * (a - b)), lower: map2(q1, q3, (a, b) => a - p.mult * (b - a)) };
    },
  });
  def({
    id: 'lib_vwap_roll', name: 'Rolling VWAP', short: 'rVWAP', category: CAT.bands, overlay: true,
    description: 'Volume-weighted average of the typical price over the last N bars, with optional deviation bands.',
    params: [P.len(20), P.num('mult', 'Band StdDev (0 = off)', 1, 0, 5, 0.5)],
    outputs: [{ key: 'upper', label: 'Upper', color: C.green, width: 1, dash: [4, 3] }, { key: 'vwap', label: 'VWAP', color: '#FFB300', width: 1.8 }, { key: 'lower', label: 'Lower', color: C.green, width: 1, dash: [4, 3] }],
    compute: (d, p) => {
      const vw = div(sum(mul(d.hlc3, d.volume), p.length), sum(d.volume, p.length));
      if (!(p.mult > 0)) return { vwap: vw };
      const dev2 = div(sum(mul(d.volume, map2(d.hlc3, vw, (x, m) => (x - m) * (x - m))), p.length), sum(d.volume, p.length));
      const sd = map1(dev2, Math.sqrt);
      return { vwap: vw, upper: map2(vw, sd, (m, x) => m + p.mult * x), lower: map2(vw, sd, (m, x) => m - p.mult * x) };
    },
  });
  def({
    id: 'lib_chandelier', name: 'Chandelier Exit', short: 'Chandelier', category: CAT.bands, overlay: true,
    description: 'Chuck LeBeau: long stop = highest high - k x ATR, short stop = lowest low + k x ATR.',
    params: [P.len(22), P.num('mult', 'ATR Multiplier', 3, 0.1, 10, 0.1)],
    outputs: [{ key: 'long', label: 'Long Stop', color: C.green, style: 'dots' }, { key: 'short', label: 'Short Stop', color: C.red, style: 'dots' }],
    compute: (d, p) => {
      const a = atr(d.high, d.low, d.close, p.length);
      return { long: map2(highest(d.high, p.length), a, (h, x) => h - p.mult * x), short: map2(lowest(d.low, p.length), a, (l, x) => l + p.mult * x) };
    },
  });
  def({
    id: 'lib_atr_stop', name: 'ATR Trailing Stop', short: 'ATR Stop', category: CAT.bands, overlay: true,
    description: 'A ratcheting stop k x ATR from the close that flips side when price crosses it.',
    params: [P.len(14, 'ATR Length'), P.num('mult', 'ATR Multiplier', 3, 0.1, 10, 0.1)],
    outputs: [{ key: 'up', label: 'Long Stop', color: C.green, style: 'step', width: 1.6 }, { key: 'dn', label: 'Short Stop', color: C.red, style: 'step', width: 1.6 }],
    compute: (d, p) => {
      const a = atr(d.high, d.low, d.close, p.length);
      const n = d.n;
      const up = nanArr(n), dn = nanArr(n);
      let stop = NaNv, dir = 1;
      for (let i = 0; i < n; i++) {
        const c = d.close[i];
        if (!fin(c) || !fin(a[i])) { stop = NaNv; continue; }
        const loss = p.mult * a[i];
        if (!fin(stop)) { stop = c - loss; dir = 1; } else if (dir === 1) {
          if (c < stop) { dir = -1; stop = c + loss; } else stop = Math.max(stop, c - loss);
        } else if (c > stop) { dir = 1; stop = c - loss; } else stop = Math.min(stop, c + loss);
        if (dir === 1) up[i] = stop; else dn[i] = stop;
      }
      return { up, dn };
    },
  });
  def({
    id: 'lib_alligator', name: 'Williams Alligator', short: 'Alligator', category: CAT.bands, overlay: true,
    description: 'Bill Williams: jaw / teeth / lips = smoothed MAs of the median price shifted 8 / 5 / 3 bars forward.',
    params: [P.num('jaw', 'Jaw Length', 13, 1, 200), P.num('teeth', 'Teeth Length', 8, 1, 200), P.num('lips', 'Lips Length', 5, 1, 200)],
    outputs: [{ key: 'jaw', label: 'Jaw', color: C.blue, width: 1.4 }, { key: 'teeth', label: 'Teeth', color: C.red, width: 1.4 }, { key: 'lips', label: 'Lips', color: C.green, width: 1.4 }],
    compute: (d, p) => ({ jaw: lag(rma(d.hl2, p.jaw), 8), teeth: lag(rma(d.hl2, p.teeth), 5), lips: lag(rma(d.hl2, p.lips), 3) }),
  });
  def({
    id: 'lib_fractals', name: 'Williams Fractals', short: 'Fractals', category: CAT.bands, overlay: true,
    description: 'A bar whose high (low) is above (below) the N bars on each side; marked on that bar once confirmed.',
    params: [P.num('periods', 'Bars Each Side', 2, 1, 10)],
    outputs: [{ key: 'up', label: 'Up Fractal', color: C.red, style: 'dots', radius: 3.5, triangle: 'down' }, { key: 'dn', label: 'Down Fractal', color: C.green, style: 'dots', radius: 3.5, triangle: 'up' }],
    compute: (d, p) => {
      const k = Math.max(1, Math.round(p.periods));
      const up = nanArr(d.n), dn = nanArr(d.n);
      for (let i = k; i < d.n - k; i++) {
        let isUp = fin(d.high[i]), isDn = fin(d.low[i]);
        for (let j = 1; j <= k && (isUp || isDn); j++) {
          if (!(d.high[i] > d.high[i - j] && d.high[i] > d.high[i + j])) isUp = false;
          if (!(d.low[i] < d.low[i - j] && d.low[i] < d.low[i + j])) isDn = false;
        }
        if (isUp) up[i] = d.high[i];
        if (isDn) dn[i] = d.low[i];
      }
      return { up, dn };
    },
  });
  def({
    id: 'lib_zigzag', name: 'Zig Zag', short: 'ZigZag', category: CAT.bands, overlay: true,
    description: 'Joins swing highs and lows that reverse by at least the deviation %. The last leg redraws until it is confirmed.',
    params: [P.num('dev', 'Deviation (%)', 5, 0.1, 50, 0.1)],
    outputs: [{ key: 'zz', label: 'ZigZag', color: C.yellow, width: 1.6, spanGaps: true }],
    compute: (d, p) => {
      const th = p.dev / 100;
      const out = nanArr(d.n);
      let trend = 0, candI = -1, candP = NaNv;
      for (let i = 0; i < d.n; i++) {
        const h = d.high[i], l = d.low[i];
        if (!fin(h) || !fin(l)) continue;
        if (candI < 0) { candI = i; candP = fin(d.close[i]) ? d.close[i] : h; out[i] = candP; continue; }
        if (trend === 0) {
          if (h >= candP * (1 + th)) { trend = 1; candI = i; candP = h; } else if (l <= candP * (1 - th)) { trend = -1; candI = i; candP = l; }
        } else if (trend === 1) {
          if (h > candP) { candI = i; candP = h; } else if (l <= candP * (1 - th)) { out[candI] = candP; trend = -1; candI = i; candP = l; }
        } else if (l < candP) { candI = i; candP = l; } else if (h >= candP * (1 + th)) { out[candI] = candP; trend = 1; candI = i; candP = h; }
      }
      if (candI >= 0) out[candI] = candP;
      return { zz: out };
    },
  });

  // ===== Oscillators =====
  function cmo(s, n) {
    const ch = change(s);
    const su = sum(map1(ch, (v) => Math.max(v, 0)), n);
    const sd = sum(map1(ch, (v) => Math.max(-v, 0)), n);
    return map2(su, sd, (u, x) => (u + x !== 0 ? 100 * (u - x) / (u + x) : 0));
  }
  def({
    id: 'lib_rsi', name: 'Relative Strength Index (RSI)', short: 'RSI', category: CAT.osc, overlay: false,
    description: "Wilder's RSI: 100 - 100 / (1 + average gain / average loss). Above 70 overbought, below 30 oversold.",
    params: [P.len(14), P.src(), P.num('maLen', 'Signal MA Length (0 = off)', 0, 0, 200)],
    outputs: [{ key: 'rsi', label: 'RSI', color: '#7E57C2', width: 1.6 }, { key: 'ma', label: 'MA', color: C.yellow, width: 1.1 }],
    levels: [30, 50, 70], band: [30, 70], range: [0, 100],
    compute: (d, p) => {
      const r = rsi(source(d, p.source), p.length);
      return p.maLen > 0 ? { rsi: r, ma: sma(r, p.maLen) } : { rsi: r };
    },
  });
  def({
    id: 'lib_stoch', name: 'Stochastic Oscillator', short: 'Stoch', category: CAT.osc, overlay: false,
    description: 'George Lane: %K = where the close sits in the N-bar range (smoothed), %D = SMA of %K.',
    params: [P.num('k', '%K Length', 14, 1, 200), P.num('smoothK', '%K Smoothing', 3, 1, 50), P.num('d', '%D Smoothing', 3, 1, 50)],
    outputs: [{ key: 'k', label: '%K', color: C.blue, width: 1.5 }, { key: 'd', label: '%D', color: C.orange, width: 1.2 }],
    levels: [20, 50, 80], band: [20, 80], range: [0, 100],
    compute: (d, p) => {
      const k = sma(stochOf(d.close, d.high, d.low, p.k), p.smoothK);
      return { k, d: sma(k, p.d) };
    },
  });
  def({
    id: 'lib_stochrsi', name: 'Stochastic RSI', short: 'Stoch RSI', category: CAT.osc, overlay: false,
    description: 'Chande & Kroll: the stochastic of RSI, smoothed into %K and %D.',
    params: [P.num('rsiLen', 'RSI Length', 14, 1, 200), P.num('stochLen', 'Stochastic Length', 14, 1, 200), P.num('k', '%K Smoothing', 3, 1, 50), P.num('d', '%D Smoothing', 3, 1, 50), P.src()],
    outputs: [{ key: 'k', label: '%K', color: C.blue, width: 1.5 }, { key: 'd', label: '%D', color: C.orange, width: 1.2 }],
    levels: [20, 50, 80], band: [20, 80], range: [0, 100],
    compute: (d, p) => {
      const r = rsi(source(d, p.source), p.rsiLen);
      const k = sma(stochOf(r, r, r, p.stochLen), p.k);
      return { k, d: sma(k, p.d) };
    },
  });
  def({
    id: 'lib_macd', name: 'MACD (Moving Average Convergence Divergence)', short: 'MACD', category: CAT.osc, overlay: false,
    description: 'Gerald Appel: fast EMA - slow EMA, a signal EMA of it, and the histogram between them.',
    params: [P.num('fast', 'Fast Length', 12, 1, 200), P.num('slow', 'Slow Length', 26, 2, 400), P.num('signal', 'Signal Length', 9, 1, 100), P.src()],
    outputs: [{ key: 'hist', label: 'Histogram', color: C.teal, style: 'hist', colorNeg: C.red }, { key: 'macd', label: 'MACD', color: C.blue, width: 1.5 }, { key: 'signal', label: 'Signal', color: C.orange, width: 1.2 }],
    levels: [0],
    compute: (d, p) => {
      const s = source(d, p.source);
      const m = sub(ema(s, p.fast), ema(s, p.slow));
      const sig = ema(m, p.signal);
      return { macd: m, signal: sig, hist: sub(m, sig) };
    },
  });
  def({
    id: 'lib_cci', name: 'Commodity Channel Index (CCI)', short: 'CCI', category: CAT.osc, overlay: false,
    description: 'Donald Lambert: (typical price - SMA) / (0.015 x mean deviation).',
    params: [P.len(20), P.src('hlc3')],
    outputs: [{ key: 'cci', label: 'CCI', color: C.sky, width: 1.5 }],
    levels: [-100, 0, 100], band: [-100, 100],
    compute: (d, p) => {
      const s = source(d, p.source);
      const m = sma(s, p.length);
      const md = meanDev(s, p.length);
      return { cci: s.map((v, i) => (fin(v) && fin(m[i]) && fin(md[i]) && md[i] !== 0 ? (v - m[i]) / (0.015 * md[i]) : NaNv)) };
    },
  });
  def({
    id: 'lib_willr', name: 'Williams %R', short: '%R', category: CAT.osc, overlay: false,
    description: 'Larry Williams: -100 x (highest high - close) / (highest high - lowest low).',
    params: [P.len(14)],
    outputs: [{ key: 'r', label: '%R', color: C.violet, width: 1.5 }],
    levels: [-80, -50, -20], band: [-80, -20], range: [-100, 0],
    compute: (d, p) => ({ r: map1(stochOf(d.close, d.high, d.low, p.length), (x) => x - 100) }),
  });
  def({
    id: 'lib_roc', name: 'Rate of Change (ROC)', short: 'ROC', category: CAT.osc, overlay: false,
    description: '100 x (price - price N bars ago) / price N bars ago.',
    params: [P.len(9), P.src()],
    outputs: [{ key: 'roc', label: 'ROC', color: C.blue, width: 1.5 }], levels: [0],
    compute: (d, p) => {
      const s = source(d, p.source);
      return { roc: map2(s, lag(s, Math.round(p.length)), (a, b) => (b !== 0 ? 100 * (a - b) / b : NaNv)) };
    },
  });
  def({
    id: 'lib_mom', name: 'Momentum', short: 'Mom', category: CAT.osc, overlay: false,
    description: 'Price minus the price N bars ago.',
    params: [P.len(10), P.src()],
    outputs: [{ key: 'mom', label: 'Momentum', color: C.sky, width: 1.5 }], levels: [0],
    compute: (d, p) => ({ mom: change(source(d, p.source), Math.round(p.length)) }),
  });
  def({
    id: 'lib_trix', name: 'TRIX', short: 'TRIX', category: CAT.osc, overlay: false,
    description: 'Jack Hutson: 1-bar % change of a triple-smoothed EMA, with a signal line.',
    params: [P.len(18), P.num('signal', 'Signal Length', 9, 1, 100)],
    outputs: [{ key: 'trix', label: 'TRIX', color: C.red, width: 1.5 }, { key: 'signal', label: 'Signal', color: C.blue, width: 1.1 }], levels: [0],
    compute: (d, p) => {
      const e3 = ema(ema(ema(d.close, p.length), p.length), p.length);
      const t = map2(e3, lag(e3, 1), (a, b) => (b !== 0 ? 100 * (a - b) / b : NaNv));
      return { trix: t, signal: ema(t, p.signal) };
    },
  });
  def({
    id: 'lib_tsi', name: 'True Strength Index (TSI)', short: 'TSI', category: CAT.osc, overlay: false,
    description: 'William Blau: double-smoothed momentum over double-smoothed absolute momentum.',
    params: [P.num('long', 'Long Length', 25, 1, 200), P.num('short', 'Short Length', 13, 1, 200), P.num('signal', 'Signal Length', 13, 1, 100)],
    outputs: [{ key: 'tsi', label: 'TSI', color: C.blue, width: 1.5 }, { key: 'signal', label: 'Signal', color: C.red, width: 1.1 }], levels: [-25, 0, 25],
    compute: (d, p) => {
      const m = change(d.close);
      const t = map2(ema(ema(m, p.long), p.short), ema(ema(map1(m, Math.abs), p.long), p.short), (a, b) => (b !== 0 ? 100 * a / b : NaNv));
      return { tsi: t, signal: ema(t, p.signal) };
    },
  });
  def({
    id: 'lib_ppo', name: 'Percentage Price Oscillator (PPO)', short: 'PPO', category: CAT.osc, overlay: false,
    description: 'MACD expressed as a % of the slow EMA, so assets of any price compare.',
    params: [P.num('fast', 'Fast Length', 12, 1, 200), P.num('slow', 'Slow Length', 26, 2, 400), P.num('signal', 'Signal Length', 9, 1, 100)],
    outputs: [{ key: 'hist', label: 'Histogram', color: C.teal, style: 'hist', colorNeg: C.red }, { key: 'ppo', label: 'PPO', color: C.blue, width: 1.5 }, { key: 'signal', label: 'Signal', color: C.orange, width: 1.1 }], levels: [0],
    compute: (d, p) => {
      const sl = ema(d.close, p.slow);
      const v = map2(sub(ema(d.close, p.fast), sl), sl, (a, b) => (b !== 0 ? 100 * a / b : NaNv));
      const sig = ema(v, p.signal);
      return { ppo: v, signal: sig, hist: sub(v, sig) };
    },
  });
  def({
    id: 'lib_cmo', name: 'Chande Momentum Oscillator (CMO)', short: 'CMO', category: CAT.osc, overlay: false,
    description: 'Tushar Chande: 100 x (sum of gains - sum of losses) / (sum of gains + sum of losses).',
    params: [P.len(9), P.src()],
    outputs: [{ key: 'cmo', label: 'CMO', color: C.sky, width: 1.5 }], levels: [-50, 0, 50], range: [-100, 100],
    compute: (d, p) => ({ cmo: cmo(source(d, p.source), p.length) }),
  });
  def({
    id: 'lib_dpo', name: 'Detrended Price Oscillator (DPO)', short: 'DPO', category: CAT.osc, overlay: false,
    description: 'Close minus the SMA shifted N/2 + 1 bars back: removes the trend to show cycles.',
    params: [P.len(21)],
    outputs: [{ key: 'dpo', label: 'DPO', color: C.teal, width: 1.5 }], levels: [0],
    compute: (d, p) => ({ dpo: sub(d.close, lag(sma(d.close, p.length), Math.floor(Math.round(p.length) / 2) + 1)) }),
  });
  def({
    id: 'lib_ao', name: 'Awesome Oscillator', short: 'AO', category: CAT.osc, overlay: false,
    description: 'Bill Williams: SMA(5) - SMA(34) of the median price; green bars rising, red falling.',
    params: [P.num('fast', 'Fast Length', 5, 1, 100), P.num('slow', 'Slow Length', 34, 2, 300)],
    outputs: [{ key: 'ao', label: 'AO', color: C.teal, style: 'hist', colorFalling: C.red }], levels: [0],
    compute: (d, p) => ({ ao: sub(sma(d.hl2, p.fast), sma(d.hl2, p.slow)) }),
  });
  def({
    id: 'lib_ac', name: 'Accelerator Oscillator', short: 'AC', category: CAT.osc, overlay: false,
    description: 'Bill Williams: Awesome Oscillator minus its 5-bar SMA.',
    params: [P.num('fast', 'Fast Length', 5, 1, 100), P.num('slow', 'Slow Length', 34, 2, 300), P.num('smooth', 'Smoothing', 5, 1, 50)],
    outputs: [{ key: 'ac', label: 'AC', color: C.teal, style: 'hist', colorFalling: C.red }], levels: [0],
    compute: (d, p) => {
      const ao = sub(sma(d.hl2, p.fast), sma(d.hl2, p.slow));
      return { ac: sub(ao, sma(ao, p.smooth)) };
    },
  });
  def({
    id: 'lib_uo', name: 'Ultimate Oscillator', short: 'UO', category: CAT.osc, overlay: false,
    description: 'Larry Williams: weighted buying pressure over 7, 14 and 28 bars.',
    params: [P.num('l1', 'Fast Length', 7, 1, 100), P.num('l2', 'Middle Length', 14, 1, 200), P.num('l3', 'Slow Length', 28, 1, 400)],
    outputs: [{ key: 'uo', label: 'UO', color: C.red, width: 1.5 }], levels: [30, 50, 70], band: [30, 70], range: [0, 100],
    compute: (d, p) => {
      const pc = lag(d.close, 1);
      const bp = d.close.map((c, i) => (fin(c) && fin(d.low[i]) && fin(pc[i]) ? c - Math.min(d.low[i], pc[i]) : NaNv));
      const tr = d.close.map((c, i) => (fin(d.high[i]) && fin(d.low[i]) && fin(pc[i]) ? Math.max(d.high[i], pc[i]) - Math.min(d.low[i], pc[i]) : NaNv));
      const a1 = div(sum(bp, p.l1), sum(tr, p.l1));
      const a2 = div(sum(bp, p.l2), sum(tr, p.l2));
      const a3 = div(sum(bp, p.l3), sum(tr, p.l3));
      return { uo: a1.map((x, i) => (fin(x) && fin(a2[i]) && fin(a3[i]) ? 100 * (4 * x + 2 * a2[i] + a3[i]) / 7 : NaNv)) };
    },
  });
  def({
    id: 'lib_fisher', name: 'Fisher Transform', short: 'Fisher', category: CAT.osc, overlay: false,
    description: 'John Ehlers: turns the position in the N-bar range into a near-Gaussian oscillator with sharp turns.',
    params: [P.len(9)],
    outputs: [{ key: 'fish', label: 'Fisher', color: C.blue, width: 1.5 }, { key: 'trig', label: 'Trigger', color: C.orange, width: 1.1 }], levels: [-1.5, 0, 1.5],
    compute: (d, p) => {
      const hh = highest(d.hl2, p.length);
      const ll = lowest(d.hl2, p.length);
      const fish = nanArr(d.n);
      let val = 0, f = 0;
      for (let i = 0; i < d.n; i++) {
        if (!fin(d.hl2[i]) || !fin(hh[i]) || !fin(ll[i])) continue;
        const rng = hh[i] - ll[i];
        val = 0.66 * (rng !== 0 ? (d.hl2[i] - ll[i]) / rng - 0.5 : 0) + 0.67 * val;
        val = Math.max(-0.999, Math.min(0.999, val));
        f = 0.5 * Math.log((1 + val) / (1 - val)) + 0.5 * f;
        fish[i] = f;
      }
      return { fish, trig: lag(fish, 1) };
    },
  });
  def({
    id: 'lib_stc', name: 'Schaff Trend Cycle (STC)', short: 'STC', category: CAT.osc, overlay: false,
    description: 'Doug Schaff: a double stochastic of the MACD line; fast 0-100 trend cycle.',
    params: [P.num('cycle', 'Cycle Length', 10, 2, 100), P.num('fast', 'Fast Length', 23, 1, 200), P.num('slow', 'Slow Length', 50, 2, 400), P.num('factor', 'Smoothing Factor', 0.5, 0.05, 1, 0.05)],
    outputs: [{ key: 'stc', label: 'STC', color: C.yellow, width: 1.6 }], levels: [25, 75], band: [25, 75], range: [0, 100],
    compute: (d, p) => {
      const m = sub(ema(d.close, p.fast), ema(d.close, p.slow));
      const smoothStoch = (src) => {
        const st = stochOf(src, src, src, p.cycle);
        return recurse(st, (v, prev) => prev + p.factor * (v - prev));
      };
      return { stc: smoothStoch(smoothStoch(m)) };
    },
  });
  def({
    id: 'lib_smi', name: 'Stochastic Momentum Index (SMI)', short: 'SMI', category: CAT.osc, overlay: false,
    description: 'William Blau: distance of the close from the middle of the N-bar range, double-smoothed.',
    params: [P.num('k', '%K Length', 10, 1, 200), P.num('d', '%D Length', 3, 1, 50), P.num('ema', 'Signal EMA', 10, 1, 100)],
    outputs: [{ key: 'smi', label: 'SMI', color: C.blue, width: 1.5 }, { key: 'signal', label: 'Signal', color: C.orange, width: 1.1 }], levels: [-40, 0, 40], range: [-100, 100],
    compute: (d, p) => {
      const hh = highest(d.high, p.k);
      const ll = lowest(d.low, p.k);
      const rel = d.close.map((c, i) => (fin(c) && fin(hh[i]) ? c - (hh[i] + ll[i]) / 2 : NaNv));
      const rng = sub(hh, ll);
      const ds = (x) => ema(ema(x, p.d), p.d);
      const smi = map2(ds(rel), ds(rng), (a, b) => (b !== 0 ? 200 * a / b : NaNv));
      return { smi, signal: ema(smi, p.ema) };
    },
  });
  def({
    id: 'lib_crsi', name: 'Connors RSI', short: 'CRSI', category: CAT.osc, overlay: false,
    description: 'Larry Connors: average of RSI(3), RSI of the up/down streak (2) and the % rank of the 1-bar return (100).',
    params: [P.num('rsiLen', 'RSI Length', 3, 1, 100), P.num('streakLen', 'Streak RSI Length', 2, 1, 100), P.num('rankLen', 'Percent Rank Length', 100, 2, 500)],
    outputs: [{ key: 'crsi', label: 'CRSI', color: C.violet, width: 1.5 }], levels: [10, 50, 90], band: [10, 90], range: [0, 100],
    compute: (d, p) => {
      const c = d.close;
      const streak = nanArr(d.n);
      let s = 0;
      for (let i = 0; i < d.n; i++) {
        if (!fin(c[i])) { s = 0; continue; }
        if (i === 0 || !fin(c[i - 1])) s = 0;
        else if (c[i] > c[i - 1]) s = s > 0 ? s + 1 : 1;
        else if (c[i] < c[i - 1]) s = s < 0 ? s - 1 : -1;
        else s = 0;
        streak[i] = s;
      }
      const ret = map2(c, lag(c, 1), (a, b) => (b !== 0 ? (a - b) / b : NaNv));
      const n = Math.round(p.rankLen);
      const rank = nanArr(d.n);
      for (let i = n; i < d.n; i++) {
        if (!fin(ret[i])) continue;
        let cnt = 0, tot = 0;
        for (let j = i - n; j < i; j++) { if (fin(ret[j])) { tot++; if (ret[j] < ret[i]) cnt++; } }
        if (tot > 0) rank[i] = 100 * cnt / tot;
      }
      const r1 = rsi(c, p.rsiLen);
      const r2 = rsi(streak, p.streakLen);
      return { crsi: r1.map((x, i) => (fin(x) && fin(r2[i]) && fin(rank[i]) ? (x + r2[i] + rank[i]) / 3 : NaNv)) };
    },
  });
  def({
    id: 'lib_laguerre_rsi', name: 'Laguerre RSI', short: 'LaguerreRSI', category: CAT.osc, overlay: false,
    description: 'John Ehlers: an RSI built on a four-element Laguerre filter; fast with little noise (0-1).',
    params: [P.num('gamma', 'Gamma', 0.5, 0, 0.99, 0.01)],
    outputs: [{ key: 'lrsi', label: 'LRSI', color: C.red, width: 1.5 }], levels: [0.2, 0.5, 0.8], band: [0.2, 0.8], range: [0, 1],
    compute: (d, p) => {
      const g = p.gamma;
      const out = nanArr(d.n);
      let L0 = NaNv, L1 = NaNv, L2 = NaNv, L3 = NaNv;
      for (let i = 0; i < d.n; i++) {
        const s = d.close[i];
        if (!fin(s)) { L0 = L1 = L2 = L3 = NaNv; continue; }
        if (!fin(L0)) { L0 = L1 = L2 = L3 = s; continue; }
        const p0 = L0, p1 = L1, p2 = L2;
        L0 = (1 - g) * s + g * p0;
        L1 = -g * L0 + p0 + g * p1;
        L2 = -g * L1 + p1 + g * p2;
        L3 = -g * L2 + p2 + g * L3;
        let cu = 0, cd = 0;
        [[L0, L1], [L1, L2], [L2, L3]].forEach(([a, b]) => { if (a >= b) cu += a - b; else cd += b - a; });
        out[i] = cu + cd !== 0 ? cu / (cu + cd) : 0;
      }
      return { lrsi: out };
    },
  });
  def({
    id: 'lib_rvgi', name: 'Relative Vigor Index (RVGI)', short: 'RVGI', category: CAT.osc, overlay: false,
    description: 'John Ehlers: close - open against high - low, symmetric-weighted, over N bars, with a signal line.',
    params: [P.len(10)],
    outputs: [{ key: 'rvi', label: 'RVGI', color: C.green, width: 1.5 }, { key: 'signal', label: 'Signal', color: C.red, width: 1.1 }], levels: [0],
    compute: (d, p) => {
      const swma = (x) => weighted(x, [1, 2, 2, 1]);
      const rvi = div(sum(swma(sub(d.close, d.open)), p.length), sum(swma(sub(d.high, d.low)), p.length));
      return { rvi, signal: swma(rvi) };
    },
  });
  def({
    id: 'lib_demarker', name: 'DeMarker', short: 'DeM', category: CAT.osc, overlay: false,
    description: 'Tom DeMark: SMA of up-moves in highs over SMA of up-moves in highs plus down-moves in lows (0-1).',
    params: [P.len(14)],
    outputs: [{ key: 'dem', label: 'DeMarker', color: C.sky, width: 1.5 }], levels: [0.3, 0.5, 0.7], band: [0.3, 0.7], range: [0, 1],
    compute: (d, p) => {
      const up = map1(change(d.high), (v) => Math.max(v, 0));
      const dn = map1(change(d.low), (v) => Math.max(-v, 0));
      const su = sma(up, p.length);
      return { dem: map2(su, sma(dn, p.length), (a, b) => (a + b !== 0 ? a / (a + b) : NaNv)) };
    },
  });
  def({
    id: 'lib_kairi', name: 'Kairi Relative Index', short: 'Kairi', category: CAT.osc, overlay: false,
    description: '% distance of the close from its moving average (also called the disparity index).',
    params: [P.len(14), P.ma('type', 'MA Type', 'sma')],
    outputs: [{ key: 'kri', label: 'Kairi', color: C.orange, width: 1.5 }], levels: [0],
    compute: (d, p) => {
      const m = maByType(p.type, d.close, p.length);
      return { kri: map2(d.close, m, (c, x) => (x !== 0 ? 100 * (c - x) / x : NaNv)) };
    },
  });
  def({
    id: 'lib_mass', name: 'Mass Index', short: 'Mass', category: CAT.osc, overlay: false,
    description: 'Donald Dorsey: sum of EMA(H-L) / EMA(EMA(H-L)); a "reversal bulge" above 27 then below 26.5.',
    params: [P.num('ema', 'EMA Length', 9, 1, 100), P.len(25, 'Sum Length')],
    outputs: [{ key: 'mi', label: 'Mass', color: C.purple, width: 1.5 }], levels: [26.5, 27],
    compute: (d, p) => {
      const r = sub(d.high, d.low);
      const e1 = ema(r, p.ema);
      return { mi: sum(div(e1, ema(e1, p.ema)), p.length) };
    },
  });
  def({
    id: 'lib_coppock', name: 'Coppock Curve', short: 'Coppock', category: CAT.osc, overlay: false,
    description: 'Edwin Coppock: WMA(10) of ROC(14) + ROC(11); long-term bottoms when it turns up below zero.',
    params: [P.num('wma', 'WMA Length', 10, 1, 100), P.num('long', 'Long ROC', 14, 1, 100), P.num('short', 'Short ROC', 11, 1, 100)],
    outputs: [{ key: 'cc', label: 'Coppock', color: C.blue, width: 1.5 }], levels: [0],
    compute: (d, p) => {
      const roc = (n) => map2(d.close, lag(d.close, Math.round(n)), (a, b) => (b !== 0 ? 100 * (a - b) / b : NaNv));
      return { cc: wma(add(roc(p.long), roc(p.short)), p.wma) };
    },
  });
  def({
    id: 'lib_kst', name: 'Know Sure Thing (KST)', short: 'KST', category: CAT.osc, overlay: false,
    description: 'Martin Pring: weighted sum of four smoothed rates of change (10/15/20/30), with a 9-bar signal.',
    params: [P.num('signal', 'Signal Length', 9, 1, 100)],
    outputs: [{ key: 'kst', label: 'KST', color: C.green, width: 1.5 }, { key: 'signal', label: 'Signal', color: C.red, width: 1.1 }], levels: [0],
    compute: (d, p) => {
      const roc = (n) => map2(d.close, lag(d.close, n), (a, b) => (b !== 0 ? 100 * (a - b) / b : NaNv));
      const r1 = sma(roc(10), 10), r2 = sma(roc(15), 10), r3 = sma(roc(20), 10), r4 = sma(roc(30), 15);
      const k = r1.map((x, i) => (fin(x) && fin(r2[i]) && fin(r3[i]) && fin(r4[i]) ? x + 2 * r2[i] + 3 * r3[i] + 4 * r4[i] : NaNv));
      return { kst: k, signal: sma(k, p.signal) };
    },
  });
  def({
    id: 'lib_rmi', name: 'Relative Momentum Index (RMI)', short: 'RMI', category: CAT.osc, overlay: false,
    description: 'Roger Altman: an RSI that measures change over M bars instead of 1.',
    params: [P.len(20), P.num('mom', 'Momentum Bars', 5, 1, 50)],
    outputs: [{ key: 'rmi', label: 'RMI', color: C.pink, width: 1.5 }], levels: [30, 50, 70], band: [30, 70], range: [0, 100],
    compute: (d, p) => {
      const ch = change(d.close, Math.round(p.mom));
      const up = rma(map1(ch, (v) => Math.max(v, 0)), p.length);
      const dn = rma(map1(ch, (v) => Math.max(-v, 0)), p.length);
      return { rmi: map2(up, dn, (u, x) => (u + x !== 0 ? 100 * u / (u + x) : 50)) };
    },
  });
  def({
    id: 'lib_rvi', name: 'Relative Volatility Index (RVI)', short: 'RVI', category: CAT.osc, overlay: false,
    description: 'Donald Dorsey: an RSI built on the 10-bar standard deviation of up and down closes.',
    params: [P.num('stdLen', 'StdDev Length', 10, 2, 100), P.len(14, 'Smoothing')],
    outputs: [{ key: 'rvi', label: 'RVI', color: C.cyan, width: 1.5 }], levels: [20, 50, 80], band: [20, 80], range: [0, 100],
    compute: (d, p) => {
      const sd = stdev(d.close, p.stdLen);
      const ch = change(d.close);
      const u = ema(map2(ch, sd, (c, s) => (c > 0 ? s : 0)), p.length);
      const l = ema(map2(ch, sd, (c, s) => (c <= 0 ? s : 0)), p.length);
      return { rvi: map2(u, l, (a, b) => (a + b !== 0 ? 100 * a / (a + b) : 50)) };
    },
  });
  def({
    id: 'lib_cog', name: 'Center of Gravity (Ehlers)', short: 'COG', category: CAT.osc, overlay: false,
    description: 'John Ehlers: -sum(price x position) / sum(price); turns with almost no lag.',
    params: [P.len(10), P.src('hl2')],
    outputs: [{ key: 'cog', label: 'COG', color: C.blue, width: 1.5 }, { key: 'trig', label: 'Trigger', color: C.orange, width: 1.1 }],
    compute: (d, p) => {
      const c = rolling(source(d, p.source), p.length, (x, s, e) => {
        let num = 0, den = 0;
        for (let j = e, k = 1; j >= s; j--, k++) { num += k * x[j]; den += x[j]; }
        return den !== 0 ? -num / den : NaNv;
      });
      return { cog: c, trig: lag(c, 1) };
    },
  });
  def({
    id: 'lib_qstick', name: 'QStick', short: 'QStick', category: CAT.osc, overlay: false,
    description: 'Tushar Chande: moving average of close - open (candle body bias).',
    params: [P.len(8), P.ma('type', 'MA Type', 'sma')],
    outputs: [{ key: 'q', label: 'QStick', color: C.teal, style: 'hist', colorNeg: C.red }], levels: [0],
    compute: (d, p) => ({ q: maByType(p.type, sub(d.close, d.open), p.length) }),
  });
  def({
    id: 'lib_bop', name: 'Balance of Power', short: 'BOP', category: CAT.osc, overlay: false,
    description: 'Igor Livshin: (close - open) / (high - low), smoothed.',
    params: [P.len(14, 'Smoothing')],
    outputs: [{ key: 'bop', label: 'BOP', color: C.red, width: 1.5 }], levels: [0], range: [-1, 1],
    compute: (d, p) => ({ bop: sma(d.close.map((c, i) => (fin(c) && fin(d.open[i]) && d.high[i] !== d.low[i] ? (c - d.open[i]) / (d.high[i] - d.low[i]) : (fin(c) ? 0 : NaNv))), p.length) }),
  });
  def({
    id: 'lib_elder_ray', name: 'Elder-Ray Bull / Bear Power', short: 'Elder Ray', category: CAT.osc, overlay: false,
    description: 'Alexander Elder: high - EMA (bull power) and low - EMA (bear power).',
    params: [P.len(13)],
    outputs: [{ key: 'bull', label: 'Bull Power', color: C.green, style: 'hist' }, { key: 'bear', label: 'Bear Power', color: C.red, style: 'hist' }], levels: [0],
    compute: (d, p) => {
      const e = ema(d.close, p.length);
      return { bull: sub(d.high, e), bear: sub(d.low, e) };
    },
  });
  def({
    id: 'lib_tii', name: 'Trend Intensity Index', short: 'TII', category: CAT.osc, overlay: false,
    description: 'M. H. Pee: share of the last N/2 bars that closed above their SMA, weighted by distance (0-100).',
    params: [P.len(60, 'SMA Length')],
    outputs: [{ key: 'tii', label: 'TII', color: C.orange, width: 1.5 }], levels: [20, 50, 80], range: [0, 100],
    compute: (d, p) => {
      const m = sma(d.close, p.length);
      const dev = sub(d.close, m);
      const half = Math.max(1, Math.round(p.length / 2));
      const pos = sum(map1(dev, (v) => Math.max(v, 0)), half);
      const neg = sum(map1(dev, (v) => Math.max(-v, 0)), half);
      return { tii: map2(pos, neg, (a, b) => (a + b !== 0 ? 100 * a / (a + b) : 50)) };
    },
  });
  def({
    id: 'lib_apo', name: 'Price Oscillator (APO)', short: 'APO', category: CAT.osc, overlay: false,
    description: 'Absolute price oscillator: fast MA - slow MA in price units.',
    params: [P.num('fast', 'Fast Length', 10, 1, 200), P.num('slow', 'Slow Length', 21, 2, 400), P.ma('type', 'MA Type', 'ema')],
    outputs: [{ key: 'apo', label: 'APO', color: C.sky, width: 1.5 }], levels: [0],
    compute: (d, p) => ({ apo: sub(maByType(p.type, d.close, p.fast), maByType(p.type, d.close, p.slow)) }),
  });

  // ===== Trend & direction =====
  def({
    id: 'lib_adx', name: 'ADX / Directional Movement (DMI)', short: 'DMI', category: CAT.trend, overlay: false,
    description: "Welles Wilder: +DI and -DI, and the ADX trend-strength line (above 25 = trending).",
    params: [P.len(14, 'DI Length'), P.num('adx', 'ADX Smoothing', 14, 1, 100)],
    outputs: [{ key: 'adx', label: 'ADX', color: C.red, width: 1.7 }, { key: 'plus', label: '+DI', color: C.green, width: 1.2 }, { key: 'minus', label: '-DI', color: C.orange, width: 1.2 }],
    levels: [20, 25], range: [0, 100],
    compute: (d, p) => {
      const upM = change(d.high);
      const dnM = map1(change(d.low), (v) => -v);
      const plusDM = map2(upM, dnM, (u, x) => (u > x && u > 0 ? u : 0));
      const minusDM = map2(dnM, upM, (x, u) => (x > u && x > 0 ? x : 0));
      const tr = rma(trueRange(d.high, d.low, d.close), p.length);
      const plus = map2(rma(plusDM, p.length), tr, (a, t) => (t !== 0 ? 100 * a / t : NaNv));
      const minus = map2(rma(minusDM, p.length), tr, (a, t) => (t !== 0 ? 100 * a / t : NaNv));
      const dx = map2(plus, minus, (a, b) => (a + b !== 0 ? 100 * Math.abs(a - b) / (a + b) : 0));
      return { adx: rma(dx, p.adx), plus, minus };
    },
  });
  def({
    id: 'lib_aroon', name: 'Aroon', short: 'Aroon', category: CAT.trend, overlay: false,
    description: 'Tushar Chande: how recently the N-bar high (Up) and low (Down) happened, 0-100.',
    params: [P.len(14)],
    outputs: [{ key: 'up', label: 'Aroon Up', color: C.orange, width: 1.5 }, { key: 'down', label: 'Aroon Down', color: C.blue, width: 1.5 }],
    levels: [30, 50, 70], range: [0, 100],
    compute: (d, p) => {
      const n = Math.round(p.length);
      return { up: map1(highestBars(d.high, n + 1), (b) => 100 * (n - b) / n), down: map1(lowestBars(d.low, n + 1), (b) => 100 * (n - b) / n) };
    },
  });
  def({
    id: 'lib_aroon_osc', name: 'Aroon Oscillator', short: 'Aroon Osc', category: CAT.trend, overlay: false,
    description: 'Aroon Up - Aroon Down (-100 to 100).',
    params: [P.len(14)],
    outputs: [{ key: 'osc', label: 'Aroon Osc', color: C.purple, style: 'area', width: 1.4 }], levels: [-50, 0, 50], range: [-100, 100],
    compute: (d, p) => {
      const n = Math.round(p.length);
      return { osc: map2(highestBars(d.high, n + 1), lowestBars(d.low, n + 1), (bu, bd) => 100 * (n - bu) / n - 100 * (n - bd) / n) };
    },
  });
  def({
    id: 'lib_vortex', name: 'Vortex Indicator', short: 'VI', category: CAT.trend, overlay: false,
    description: 'Botes & Siepman: VI+ and VI- from the up and down "vortex" movement over N bars.',
    params: [P.len(14)],
    outputs: [{ key: 'plus', label: 'VI+', color: C.blue, width: 1.5 }, { key: 'minus', label: 'VI-', color: C.pink, width: 1.5 }], levels: [1],
    compute: (d, p) => {
      const vmp = map2(d.high, lag(d.low, 1), (h, l) => Math.abs(h - l));
      const vmm = map2(d.low, lag(d.high, 1), (l, h) => Math.abs(l - h));
      const st = sum(trueRange(d.high, d.low, d.close), p.length);
      return { plus: div(sum(vmp, p.length), st), minus: div(sum(vmm, p.length), st) };
    },
  });
  def({
    id: 'lib_chop', name: 'Choppiness Index', short: 'CHOP', category: CAT.trend, overlay: false,
    description: 'E. W. Dreiss: 100 x log10(sum ATR(1) / N-bar range) / log10(N). High = choppy, low = trending.',
    params: [P.len(14)],
    outputs: [{ key: 'chop', label: 'CHOP', color: C.blue, width: 1.5 }], levels: [38.2, 61.8], band: [38.2, 61.8], range: [0, 100],
    compute: (d, p) => {
      const n = Math.round(p.length);
      const s = sum(trueRange(d.high, d.low, d.close), n);
      const rng = sub(highest(d.high, n), lowest(d.low, n));
      return { chop: map2(s, rng, (a, r) => (r > 0 && a > 0 ? 100 * Math.log10(a / r) / Math.log10(n) : NaNv)) };
    },
  });
  def({
    id: 'lib_vhf', name: 'Vertical Horizontal Filter', short: 'VHF', category: CAT.trend, overlay: false,
    description: 'Adam White: N-bar range / sum of absolute closes changes; rising = trending.',
    params: [P.len(28)],
    outputs: [{ key: 'vhf', label: 'VHF', color: C.orange, width: 1.5 }],
    compute: (d, p) => ({ vhf: div(sub(highest(d.close, p.length), lowest(d.close, p.length)), sum(map1(change(d.close), Math.abs), p.length)) }),
  });
  def({
    id: 'lib_rwi', name: 'Random Walk Index', short: 'RWI', category: CAT.trend, overlay: false,
    description: 'Michael Poulos: compares each move with the range a random walk would make (above 1 = trend).',
    params: [P.len(14)],
    outputs: [{ key: 'hi', label: 'RWI High', color: C.green, width: 1.5 }, { key: 'lo', label: 'RWI Low', color: C.red, width: 1.5 }], levels: [1],
    compute: (d, p) => {
      const n = Math.max(2, Math.round(p.length));
      const a = atr(d.high, d.low, d.close, n);
      const den = (x) => x * Math.sqrt(n);
      return {
        hi: d.high.map((h, i) => (fin(h) && fin(d.low[i - n]) && fin(a[i]) && a[i] !== 0 ? (h - d.low[i - n]) / den(a[i]) : NaNv)),
        lo: d.low.map((l, i) => (fin(l) && fin(d.high[i - n]) && fin(a[i]) && a[i] !== 0 ? (d.high[i - n] - l) / den(a[i]) : NaNv)),
      };
    },
  });
  def({
    id: 'lib_linreg_slope', name: 'Linear Regression Slope', short: 'LR Slope', category: CAT.trend, overlay: false,
    description: 'Slope of the N-bar least-squares line, as % of price per bar.',
    params: [P.len(20), P.src()],
    outputs: [{ key: 'slope', label: 'Slope %', color: C.teal, style: 'hist', colorNeg: C.red }], levels: [0],
    compute: (d, p) => {
      const s = source(d, p.source);
      return { slope: map2(linregSlope(s, p.length), s, (a, b) => (b !== 0 ? 100 * a / b : NaNv)) };
    },
  });
  def({
    id: 'lib_mayer', name: 'Mayer Multiple', short: 'Mayer', category: CAT.trend, overlay: false,
    description: 'Trace Mayer: price / its 200-bar SMA. Above 2.4 has marked bubbles; below 1 is below trend.',
    params: [P.len(200)],
    outputs: [{ key: 'mm', label: 'Mayer', color: C.yellow, width: 1.5 }], levels: [1, 2.4],
    compute: (d, p) => ({ mm: div(d.close, sma(d.close, p.length)) }),
  });
  def({
    id: 'lib_drawdown', name: 'Drawdown from All-Time High (%)', short: 'Drawdown', category: CAT.trend, overlay: false,
    description: '% below the highest close so far on the chart.',
    params: [],
    outputs: [{ key: 'dd', label: 'Drawdown %', color: C.red, style: 'area', width: 1.3 }], levels: [0, -20, -50],
    compute: (d) => {
      let peak = -Infinity;
      return { dd: d.close.map((c) => { if (!fin(c)) return NaNv; peak = Math.max(peak, c); return peak > 0 ? 100 * (c / peak - 1) : NaNv; }) };
    },
  });

  // ===== Volume =====
  function adLine(d) {
    let acc = 0;
    return d.close.map((c, i) => {
      const h = d.high[i], l = d.low[i], v = d.volume[i];
      if (!fin(c) || !fin(h) || !fin(l) || !fin(v)) return fin(c) ? acc : NaNv;
      const mfm = h !== l ? ((c - l) - (h - c)) / (h - l) : 0;
      acc += mfm * v;
      return acc;
    });
  }
  function cumulative(a) {
    let acc = 0;
    let started = false;
    return a.map((x) => { if (!fin(x)) return started ? acc : NaNv; started = true; acc += x; return acc; });
  }
  def({
    id: 'lib_obv', name: 'On-Balance Volume (OBV)', short: 'OBV', category: CAT.vol, overlay: false,
    description: 'Joe Granville: running total of volume, added on up closes and subtracted on down closes.',
    params: [P.num('maLen', 'Signal MA (0 = off)', 0, 0, 200)],
    outputs: [{ key: 'obv', label: 'OBV', color: C.blue, width: 1.5 }, { key: 'ma', label: 'MA', color: C.yellow, width: 1.1 }],
    compute: (d, p) => {
      const ch = change(d.close);
      const o = cumulative(ch.map((c, i) => (fin(c) && fin(d.volume[i]) ? Math.sign(c) * d.volume[i] : (i === 0 ? 0 : NaNv))));
      return p.maLen > 0 ? { obv: o, ma: sma(o, p.maLen) } : { obv: o };
    },
  });
  def({
    id: 'lib_adl', name: 'Accumulation / Distribution Line', short: 'A/D', category: CAT.vol, overlay: false,
    description: 'Marc Chaikin: running total of volume x close location value ((C-L) - (H-C)) / (H-L).',
    params: [],
    outputs: [{ key: 'ad', label: 'A/D', color: C.teal, width: 1.5 }],
    compute: (d) => ({ ad: adLine(d) }),
  });
  def({
    id: 'lib_cmf', name: 'Chaikin Money Flow (CMF)', short: 'CMF', category: CAT.vol, overlay: false,
    description: 'Marc Chaikin: sum of money-flow volume / sum of volume over N bars (-1 to 1).',
    params: [P.len(20)],
    outputs: [{ key: 'cmf', label: 'CMF', color: C.green, style: 'area', width: 1.4 }], levels: [0],
    compute: (d, p) => {
      const mfv = d.close.map((c, i) => {
        const h = d.high[i], l = d.low[i];
        if (!fin(c) || !fin(h) || !fin(l) || !fin(d.volume[i])) return NaNv;
        return h !== l ? (((c - l) - (h - c)) / (h - l)) * d.volume[i] : 0;
      });
      return { cmf: div(sum(mfv, p.length), sum(d.volume, p.length)) };
    },
  });
  def({
    id: 'lib_chaikin_osc', name: 'Chaikin Oscillator', short: 'ChaikinOsc', category: CAT.vol, overlay: false,
    description: 'Marc Chaikin: EMA(3) - EMA(10) of the Accumulation / Distribution line.',
    params: [P.num('fast', 'Fast Length', 3, 1, 100), P.num('slow', 'Slow Length', 10, 2, 200)],
    outputs: [{ key: 'co', label: 'Chaikin Osc', color: C.red, width: 1.5 }], levels: [0],
    compute: (d, p) => {
      const ad = adLine(d);
      return { co: sub(ema(ad, p.fast), ema(ad, p.slow)) };
    },
  });
  def({
    id: 'lib_mfi', name: 'Money Flow Index (MFI)', short: 'MFI', category: CAT.vol, overlay: false,
    description: 'Gene Quong & Avrum Soudack: a volume-weighted RSI of the typical price.',
    params: [P.len(14)],
    outputs: [{ key: 'mfi', label: 'MFI', color: C.violet, width: 1.5 }], levels: [20, 50, 80], band: [20, 80], range: [0, 100],
    compute: (d, p) => {
      const tp = d.hlc3;
      const ch = change(tp);
      const raw = mul(tp, d.volume);
      const pos = sum(map2(raw, ch, (r, c) => (c > 0 ? r : 0)), p.length);
      const neg = sum(map2(raw, ch, (r, c) => (c < 0 ? r : 0)), p.length);
      return { mfi: map2(pos, neg, (a, b) => (b === 0 ? (a === 0 ? 50 : 100) : 100 - 100 / (1 + a / b))) };
    },
  });
  def({
    id: 'lib_force', name: 'Elder Force Index', short: 'EFI', category: CAT.vol, overlay: false,
    description: 'Alexander Elder: EMA of price change x volume.',
    params: [P.len(13)],
    outputs: [{ key: 'efi', label: 'Force', color: C.red, width: 1.5 }], levels: [0],
    compute: (d, p) => ({ efi: ema(mul(change(d.close), d.volume), p.length) }),
  });
  def({
    id: 'lib_eom', name: 'Ease of Movement (EOM)', short: 'EOM', category: CAT.vol, overlay: false,
    description: 'Richard Arms: change in the mid-price per unit of volume-to-range, smoothed.',
    params: [P.len(14), P.num('divisor', 'Divisor', 10000, 1, 1e9, 1)],
    outputs: [{ key: 'eom', label: 'EOM', color: C.green, width: 1.5 }], levels: [0],
    compute: (d, p) => {
      const mid = change(d.hl2);
      const box = d.volume.map((v, i) => (fin(v) && fin(d.high[i]) && d.high[i] !== d.low[i] ? (v / p.divisor) / (d.high[i] - d.low[i]) : NaNv));
      return { eom: sma(div(mid, box), p.length) };
    },
  });
  def({
    id: 'lib_pvt', name: 'Price Volume Trend (PVT)', short: 'PVT', category: CAT.vol, overlay: false,
    description: 'Running total of volume x % price change.',
    params: [],
    outputs: [{ key: 'pvt', label: 'PVT', color: C.blue, width: 1.5 }],
    compute: (d) => {
      const pc = lag(d.close, 1);
      return { pvt: cumulative(d.close.map((c, i) => (fin(c) && fin(pc[i]) && pc[i] !== 0 && fin(d.volume[i]) ? d.volume[i] * (c - pc[i]) / pc[i] : (i === 0 ? 0 : NaNv)))) };
    },
  });
  function volumeIndex(d, negative) {
    const out = nanArr(d.n);
    let idx = 1000;
    for (let i = 0; i < d.n; i++) {
      if (!fin(d.close[i])) continue;
      if (i > 0 && fin(d.close[i - 1]) && fin(d.volume[i]) && fin(d.volume[i - 1]) && d.close[i - 1] !== 0) {
        const cond = negative ? d.volume[i] < d.volume[i - 1] : d.volume[i] > d.volume[i - 1];
        if (cond) idx *= d.close[i] / d.close[i - 1];
      }
      out[i] = idx;
    }
    return out;
  }
  def({
    id: 'lib_nvi', name: 'Negative Volume Index (NVI)', short: 'NVI', category: CAT.vol, overlay: false,
    description: 'Paul Dysart / Norman Fosback: moves with price only on days volume falls ("smart money"), with an EMA signal.',
    params: [P.len(255, 'Signal EMA')],
    outputs: [{ key: 'nvi', label: 'NVI', color: C.blue, width: 1.5 }, { key: 'sig', label: 'EMA', color: C.orange, width: 1.1 }],
    compute: (d, p) => { const v = volumeIndex(d, true); return { nvi: v, sig: ema(v, p.length) }; },
  });
  def({
    id: 'lib_pvi', name: 'Positive Volume Index (PVI)', short: 'PVI', category: CAT.vol, overlay: false,
    description: 'Moves with price only on days volume rises ("crowd"), with an EMA signal.',
    params: [P.len(255, 'Signal EMA')],
    outputs: [{ key: 'pvi', label: 'PVI', color: C.green, width: 1.5 }, { key: 'sig', label: 'EMA', color: C.orange, width: 1.1 }],
    compute: (d, p) => { const v = volumeIndex(d, false); return { pvi: v, sig: ema(v, p.length) }; },
  });
  def({
    id: 'lib_klinger', name: 'Klinger Volume Oscillator', short: 'KVO', category: CAT.vol, overlay: false,
    description: 'Stephen Klinger: EMA(34) - EMA(55) of trend-signed volume, with a 13-bar signal.',
    params: [P.num('fast', 'Fast Length', 34, 1, 200), P.num('slow', 'Slow Length', 55, 2, 400), P.num('signal', 'Signal Length', 13, 1, 100)],
    outputs: [{ key: 'kvo', label: 'KVO', color: C.blue, width: 1.5 }, { key: 'signal', label: 'Signal', color: C.green, width: 1.1 }], levels: [0],
    compute: (d, p) => {
      const ch = change(d.hlc3);
      const sv = map2(ch, d.volume, (c, v) => (c >= 0 ? v : -v));
      const k = sub(ema(sv, p.fast), ema(sv, p.slow));
      return { kvo: k, signal: ema(k, p.signal) };
    },
  });
  def({
    id: 'lib_pvo', name: 'Percentage Volume Oscillator (PVO)', short: 'PVO', category: CAT.vol, overlay: false,
    description: '(EMA fast - EMA slow) of volume as % of the slow EMA, with a signal line.',
    params: [P.num('fast', 'Fast Length', 12, 1, 200), P.num('slow', 'Slow Length', 26, 2, 400), P.num('signal', 'Signal Length', 9, 1, 100)],
    outputs: [{ key: 'hist', label: 'Histogram', color: C.teal, style: 'hist', colorNeg: C.red }, { key: 'pvo', label: 'PVO', color: C.blue, width: 1.5 }, { key: 'signal', label: 'Signal', color: C.orange, width: 1.1 }], levels: [0],
    compute: (d, p) => {
      const sl = ema(d.volume, p.slow);
      const v = map2(sub(ema(d.volume, p.fast), sl), sl, (a, b) => (b !== 0 ? 100 * a / b : NaNv));
      const sig = ema(v, p.signal);
      return { pvo: v, signal: sig, hist: sub(v, sig) };
    },
  });
  def({
    id: 'lib_vwmacd', name: 'Volume-Weighted MACD', short: 'VW-MACD', category: CAT.vol, overlay: false,
    description: 'Buff Dormeier: MACD built from volume-weighted moving averages.',
    params: [P.num('fast', 'Fast Length', 12, 1, 200), P.num('slow', 'Slow Length', 26, 2, 400), P.num('signal', 'Signal Length', 9, 1, 100)],
    outputs: [{ key: 'hist', label: 'Histogram', color: C.teal, style: 'hist', colorNeg: C.red }, { key: 'macd', label: 'VW-MACD', color: C.blue, width: 1.5 }, { key: 'signal', label: 'Signal', color: C.orange, width: 1.1 }], levels: [0],
    compute: (d, p) => {
      const vwma = (n) => div(sma(mul(d.close, d.volume), n), sma(d.volume, n));
      const m = sub(vwma(p.fast), vwma(p.slow));
      const sig = ema(m, p.signal);
      return { macd: m, signal: sig, hist: sub(m, sig) };
    },
  });
  def({
    id: 'lib_net_volume', name: 'Net Volume', short: 'NetVol', category: CAT.vol, overlay: false,
    description: 'Volume signed by the direction of the close (+ up bars, - down bars).',
    params: [],
    outputs: [{ key: 'nv', label: 'Net Volume', color: C.teal, style: 'hist', colorNeg: C.red }], levels: [0],
    compute: (d) => ({ nv: map2(change(d.close), d.volume, (c, v) => Math.sign(c) * v) }),
  });

  // ===== Volatility & statistics =====
  def({
    id: 'lib_atr', name: 'Average True Range (ATR)', short: 'ATR', category: CAT.stat, overlay: false,
    description: "Welles Wilder: smoothed true range (the bar's full range including gaps).",
    params: [P.len(14), P.ma('type', 'Smoothing', 'rma')],
    outputs: [{ key: 'atr', label: 'ATR', color: C.red, width: 1.5 }],
    compute: (d, p) => ({ atr: maByType(p.type, trueRange(d.high, d.low, d.close), p.length) }),
  });
  def({
    id: 'lib_natr', name: 'Normalized ATR (% of price)', short: 'NATR', category: CAT.stat, overlay: false,
    description: 'ATR as a % of the close, comparable across assets and time.',
    params: [P.len(14)],
    outputs: [{ key: 'natr', label: 'NATR %', color: C.orange, width: 1.5 }],
    compute: (d, p) => ({ natr: map2(atr(d.high, d.low, d.close, p.length), d.close, (a, c) => (c !== 0 ? 100 * a / c : NaNv)) }),
  });
  def({
    id: 'lib_hv', name: 'Historical Volatility (annualised %)', short: 'HV', category: CAT.stat, overlay: false,
    description: 'Standard deviation of log returns over N bars x sqrt(bars per year) x 100.',
    params: [P.len(20), P.num('annual', 'Bars per Year', 365, 1, 400)],
    outputs: [{ key: 'hv', label: 'HV %', color: C.purple, width: 1.5 }],
    compute: (d, p) => {
      const r = map2(d.close, lag(d.close, 1), (a, b) => (a > 0 && b > 0 ? Math.log(a / b) : NaNv));
      return { hv: map1(stdev(r, p.length), (s) => 100 * s * Math.sqrt(p.annual)) };
    },
  });
  def({
    id: 'lib_bbpct', name: 'Bollinger %B', short: '%B', category: CAT.stat, overlay: false,
    description: 'Where the close sits between the Bollinger Bands (0 = lower band, 1 = upper band).',
    params: [P.len(20), P.num('mult', 'StdDev Multiplier', 2, 0.1, 10, 0.1)],
    outputs: [{ key: 'b', label: '%B', color: C.teal, width: 1.5 }], levels: [0, 0.5, 1], band: [0, 1],
    compute: (d, p) => {
      const m = sma(d.close, p.length);
      const sd = stdev(d.close, p.length);
      return { b: d.close.map((c, i) => (fin(c) && fin(m[i]) && sd[i] > 0 ? (c - (m[i] - p.mult * sd[i])) / (2 * p.mult * sd[i]) : NaNv)) };
    },
  });
  def({
    id: 'lib_bbw', name: 'Bollinger BandWidth', short: 'BBW', category: CAT.stat, overlay: false,
    description: '(upper - lower) / basis x 100; a low reading is the "squeeze" before a breakout.',
    params: [P.len(20), P.num('mult', 'StdDev Multiplier', 2, 0.1, 10, 0.1)],
    outputs: [{ key: 'bbw', label: 'BBW %', color: C.blue, width: 1.5 }],
    compute: (d, p) => ({ bbw: map2(stdev(d.close, p.length), sma(d.close, p.length), (s, m) => (m !== 0 ? 100 * 2 * p.mult * s / m : NaNv)) }),
  });
  def({
    id: 'lib_ulcer', name: 'Ulcer Index', short: 'Ulcer', category: CAT.stat, overlay: false,
    description: 'Peter Martin: root-mean-square of the % drawdown from the N-bar high (downside risk only).',
    params: [P.len(14)],
    outputs: [{ key: 'ui', label: 'Ulcer', color: C.red, width: 1.5 }],
    compute: (d, p) => {
      const hh = highest(d.close, p.length);
      const dd2 = map2(d.close, hh, (c, h) => (h > 0 ? Math.pow(100 * (c - h) / h, 2) : NaNv));
      return { ui: map1(sma(dd2, p.length), Math.sqrt) };
    },
  });
  def({
    id: 'lib_chaikin_vol', name: 'Chaikin Volatility', short: 'ChaikinVol', category: CAT.stat, overlay: false,
    description: 'Marc Chaikin: % change over N bars of the EMA of the high-low range.',
    params: [P.num('ema', 'EMA Length', 10, 1, 100), P.len(10, 'ROC Length')],
    outputs: [{ key: 'cv', label: 'Chaikin Vol', color: C.orange, width: 1.5 }], levels: [0],
    compute: (d, p) => {
      const e = ema(sub(d.high, d.low), p.ema);
      return { cv: map2(e, lag(e, Math.round(p.length)), (a, b) => (b !== 0 ? 100 * (a - b) / b : NaNv)) };
    },
  });
  def({
    id: 'lib_stdev', name: 'Standard Deviation', short: 'StdDev', category: CAT.stat, overlay: false,
    description: 'Population standard deviation of the source over N bars.',
    params: [P.len(20), P.src()],
    outputs: [{ key: 'sd', label: 'StdDev', color: C.sky, width: 1.5 }],
    compute: (d, p) => ({ sd: stdev(source(d, p.source), p.length) }),
  });
  def({
    id: 'lib_zscore', name: 'Z-Score', short: 'Z', category: CAT.stat, overlay: false,
    description: 'How many standard deviations the close is from its N-bar mean.',
    params: [P.len(20), P.src()],
    outputs: [{ key: 'z', label: 'Z-Score', color: C.yellow, style: 'area', width: 1.4 }], levels: [-2, 0, 2], band: [-2, 2],
    compute: (d, p) => {
      const s = source(d, p.source);
      const m = sma(s, p.length);
      const sd = stdev(s, p.length);
      return { z: s.map((v, i) => (fin(v) && fin(m[i]) && sd[i] > 0 ? (v - m[i]) / sd[i] : NaNv)) };
    },
  });
  def({
    id: 'lib_kurtosis', name: 'Rolling Kurtosis & Skew', short: 'Kurt/Skew', category: CAT.stat, overlay: false,
    description: 'Excess kurtosis (fat tails) and skewness of the 1-bar log returns over N bars.',
    params: [P.len(50)],
    outputs: [{ key: 'kurt', label: 'Excess Kurtosis', color: C.purple, width: 1.5 }, { key: 'skew', label: 'Skew', color: C.green, width: 1.2 }], levels: [0],
    compute: (d, p) => {
      const r = map2(d.close, lag(d.close, 1), (a, b) => (a > 0 && b > 0 ? Math.log(a / b) : NaNv));
      const moments = (k) => rolling(r, p.length, (x, s, e) => {
        const m = e - s + 1;
        let mean = 0;
        for (let j = s; j <= e; j++) mean += x[j];
        mean /= m;
        let m2 = 0, mk = 0;
        for (let j = s; j <= e; j++) { const dv = x[j] - mean; m2 += dv * dv; mk += Math.pow(dv, k); }
        m2 /= m; mk /= m;
        if (!(m2 > 0)) return NaNv;
        return k === 4 ? mk / (m2 * m2) - 3 : mk / Math.pow(m2, 1.5);
      });
      return { kurt: moments(4), skew: moments(3) };
    },
  });

  // ---------------------------------------------------------------------------
  // Public API
  // ---------------------------------------------------------------------------
  const BY_ID = {};
  LIB.forEach((s) => { BY_ID[s.id] = s; });

  function defaults(id) {
    const s = BY_ID[id];
    const out = {};
    if (s) s.params.forEach((f) => { out[f.key] = f.defaultVal; });
    return out;
  }

  // Compute an indicator on { open, high, low, close, volume } arrays. Returns { outputKey: [number|null] }.
  function compute(id, ohlcv, params) {
    const spec = BY_ID[id];
    if (!spec || !ohlcv || !ohlcv.close) return {};
    const p = Object.assign(defaults(id), params || {});
    spec.params.forEach((f) => {
      if (f.type === 'number') {
        const v = Number(p[f.key]);
        p[f.key] = Number.isFinite(v) ? v : f.defaultVal;
      }
    });
    const d = prepare(ohlcv);
    const raw = spec.compute(d, p) || {};
    const out = {};
    Object.keys(raw).forEach((k) => {
      out[k] = raw[k].map((v) => (fin(v) ? v : null));
    });
    return out;
  }

  // Short legend label with the numeric settings, e.g. "RSI 14" or "BB 20 2"
  function label(id, params) {
    const spec = BY_ID[id];
    if (!spec) return id;
    const p = Object.assign(defaults(id), params || {});
    // an optional setting switched off ('... (0 = off)' at 0) is left out of the label
    const nums = spec.params.filter((f) => f.type === 'number' && !(/0 = off/.test(f.label) && Number(p[f.key]) === 0)).map((f) => p[f.key]);
    const strs = spec.params.filter((f) => f.type === 'select' && p[f.key] !== f.defaultVal).map((f) => p[f.key]);
    return [spec.short || spec.name, ...nums, ...strs].join(' ');
  }

  const api = {
    LIBRARY: LIB,
    CATEGORIES: Object.values(CAT),
    get: (id) => BY_ID[id] || null,
    has: (id) => Object.prototype.hasOwnProperty.call(BY_ID, id),
    defaults,
    compute,
    label,
    // Exposed for tests and for other Studio modules
    math: { sma, ema, rma, wma, hma, stdev, meanDev, highest, lowest, linreg, trueRange, atr, rsi, median, cmo },
  };

  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  if (root) root.StudioIndicators = api;
})(typeof window !== 'undefined' ? window : (typeof globalThis !== 'undefined' ? globalThis : this));
