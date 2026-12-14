// =========================================================================
// STUDIO PRO TOOLS: BAR REPLAY, MULTI-ASSET COMPARE, TRADE MARKERS,
// PNG SNAPSHOT EXPORT & FULLSCREEN MODE
// =========================================================================

(function (window) {
  'use strict';

  const FALLBACK_ASSETS = [
    { id: 'BTC', name: 'Bitcoin', category: 'Crypto' },
    { id: 'ETH', name: 'Ethereum', category: 'Crypto' },
    { id: 'NVDA', name: 'NVIDIA Corp.', category: 'Equity' },
    { id: 'SP500', name: 'S&P 500 Index', category: 'Index' },
    { id: 'GOLD', name: 'Gold Futures', category: 'Commodity' },
    { id: 'JPY_USD', name: 'JPY / USD Forex', category: 'Forex' },
    { id: 'GOOGL', name: 'Alphabet Inc. (Google)', category: 'Equity' },
    { id: 'BRK_B', name: 'Berkshire Hathaway Inc.', category: 'Equity' },
    { id: 'WTOIL', name: 'WTI Crude Oil Futures', category: 'Commodity' },
    { id: 'US10Y', name: '10-Year US Treasury Note Futures', category: 'Commodity' },
    { id: 'EUR_USD', name: 'EUR / USD Forex', category: 'Forex' },
    { id: 'COPPER', name: 'Copper Futures', category: 'Commodity' },
    { id: 'NIKKEI', name: 'Nikkei 225 Index', category: 'Index' },
    { id: 'NASDAQ', name: 'Nasdaq-100 Index', category: 'Index' },
  ];

  const COMPARE_PALETTE = [
    '#38BDF8', '#FBBF24', '#C084FC', '#FB923C', '#22D3EE',
    '#E879F9', '#A3E635', '#F472B6', '#60A5FA', '#FCD34D',
    '#818CF8', '#2DD4BF', '#FB7185', '#34D399'
  ];

  const REPLAY_SPEED_MS = {
    1: 700,
    2: 350,
    5: 140,
  };

  function safeGetStorage(key, fallback = null) {
    try {
      const v = localStorage.getItem(key);
      return v !== null ? v : fallback;
    } catch (e) {
      return fallback;
    }
  }

  function safeSetStorage(key, val) {
    try {
      localStorage.setItem(key, String(val));
    } catch (e) {}
  }

  function notifyToast(msg, type = 'info') {
    if (typeof window.showToast === 'function') {
      window.showToast(msg, type);
    }
  }

  function getStudioAssetsList() {
    if (window.HubState && Array.isArray(window.HubState.assets) && window.HubState.assets.length > 0) {
      return window.HubState.assets.map((a) => ({
        id: String(a.id || '').toUpperCase(),
        name: a.name || a.id,
        category: a.category || 'Asset',
      }));
    }
    const sel = document.getElementById('studio-asset-select');
    if (sel && sel.options && sel.options.length > 0) {
      return Array.from(sel.options).map((opt) => ({
        id: String(opt.value || '').toUpperCase(),
        name: (opt.textContent || opt.value).replace(/^[A-Z0-9_]+\s*[•-]\s*/, ''),
        category: 'Asset',
      }));
    }
    return FALLBACK_ASSETS;
  }

  function getCompareAssetColor(assetId, idx = 0) {
    const clean = String(assetId || '').toUpperCase();
    if (CompareState.colors[clean]) return CompareState.colors[clean];
    const all = getStudioAssetsList();
    const foundIdx = all.findIndex((a) => a.id === clean);
    const palIdx = foundIdx >= 0 ? foundIdx : idx;
    const color = COMPARE_PALETTE[palIdx % COMPARE_PALETTE.length];
    CompareState.colors[clean] = color;
    return color;
  }

  // =========================================================================
  // STATE OBJECTS
  // =========================================================================

  const ReplayState = {
    active: false,
    picking: false,
    playing: false,
    replayIdx: -1,
    replayDate: null,
    speed: 1,
    timerId: null,
    assetId: null,
    _sourceData: null,
  };
  window.ReplayState = ReplayState;

  const CompareState = {
    selectedAssets: new Set(),
    mode: safeGetStorage('studio_compare_mode', 'rebase') === 'pct' ? 'pct' : 'rebase',
    cache: {},
    pending: {},
    colors: {},
    popoverOpen: false,
  };
  window.CompareState = CompareState;

  const JournalMarkersState = {
    cache: {},
    pending: {},
  };
  window.JournalMarkersState = JournalMarkersState;

  if (window.StudioState) {
    if (window.StudioState.showJournalMarkers === undefined) {
      window.StudioState.showJournalMarkers = safeGetStorage('studio_show_journal_markers', '0') === '1';
    }
    if (window.StudioState.replayActive === undefined) {
      window.StudioState.replayActive = false;
    }
  }

  // =========================================================================
  // 1. BAR REPLAY ENGINE
  // =========================================================================

  function sliceStudioDataForReplay(fullData, replayIdx) {
    if (!fullData || !Array.isArray(fullData.dates)) return fullData;
    const nTotal = fullData.dates.length;
    if (nTotal === 0) {
      return { ...fullData, forecast: null, _isReplaySlice: true };
    }

    const idx = Math.max(0, Math.min(nTotal - 1, Math.floor(Number(replayIdx) || 0)));
    const end = idx + 1;

    const slicedOhlcv = {};
    if (fullData.ohlcv && typeof fullData.ohlcv === 'object') {
      Object.keys(fullData.ohlcv).forEach((k) => {
        const arr = fullData.ohlcv[k];
        slicedOhlcv[k] = Array.isArray(arr) ? arr.slice(0, end) : arr;
      });
    }

    let slicedNorm = fullData.ohlcv_norm;
    if (fullData.ohlcv_norm && typeof fullData.ohlcv_norm === 'object') {
      slicedNorm = {};
      Object.keys(fullData.ohlcv_norm).forEach((k) => {
        const arr = fullData.ohlcv_norm[k];
        slicedNorm[k] = Array.isArray(arr) ? arr.slice(0, end) : arr;
      });
    }

    let slicedInd = fullData.indicators;
    if (fullData.indicators && typeof fullData.indicators === 'object') {
      slicedInd = {};
      Object.keys(fullData.indicators).forEach((k) => {
        const arr = fullData.indicators[k];
        if (!Array.isArray(arr)) {
          slicedInd[k] = arr;
          return;
        }
        if (arr.length === nTotal) {
          slicedInd[k] = arr.slice(0, end);
        } else if (arr.length > nTotal) {
          const start = arr.length - nTotal;
          slicedInd[k] = arr.slice(start, start + end);
        } else {
          // Right-aligned shorter indicator series
          const offset = nTotal - arr.length;
          slicedInd[k] = end <= offset ? [] : arr.slice(0, end - offset);
        }
      });
    }

    return {
      ...fullData,
      bars_count: end,
      dates: fullData.dates.slice(0, end),
      ohlcv: slicedOhlcv,
      ohlcv_norm: slicedNorm,
      indicators: slicedInd,
      forecast: null,
      _isReplaySlice: true,
    };
  }
  window.sliceStudioDataForReplay = sliceStudioDataForReplay;

  const _prevStudioTransform = (typeof window.applyStudioTransformBeforeRender === 'function')
    ? window.applyStudioTransformBeforeRender
    : null;

  function applyStudioTransformBeforeRender(data) {
    let base = data;
    if (_prevStudioTransform && _prevStudioTransform !== applyStudioTransformBeforeRender) {
      const out = _prevStudioTransform(data);
      if (out) base = out;
    }
    if (!base) return base;
    if (!ReplayState.active) return base;

    const dates = Array.isArray(base.dates) ? base.dates : [];
    if (dates.length === 0) return { ...base, forecast: null, _isReplaySlice: true };

    ReplayState._sourceData = base;
    let idx = ReplayState.replayIdx;
    if (ReplayState.replayDate) {
      const exact = dates.indexOf(ReplayState.replayDate);
      if (exact !== -1) {
        idx = exact;
      } else if (ReplayState.replayDate >= dates[0]) {
        let best = 0;
        for (let i = 0; i < dates.length; i++) {
          if (dates[i] <= ReplayState.replayDate) best = i;
          else break;
        }
        idx = best;
      }
    }
    if (!Number.isFinite(idx) || idx < 0) {
      idx = dates.length > 25 ? dates.length - 25 : Math.max(0, Math.floor(dates.length / 2));
    }
    idx = Math.max(0, Math.min(dates.length - 1, Math.floor(idx)));
    ReplayState.replayIdx = idx;
    ReplayState.replayDate = dates[idx] || null;
    return sliceStudioDataForReplay(base, idx);
  }
  window.applyStudioTransformBeforeRender = applyStudioTransformBeforeRender;

  let _replayBarEl = null;
  let _comparePopEl = null;

  function updateReplayUI() {
    const bar = document.getElementById('studio-replay-bar') || _replayBarEl;
    const refs = bar?._refs || {};
    const btnMain = document.getElementById('btn-studio-replay');
    const btnPick = document.getElementById('btn-replay-pick') || refs.btnPick;
    const btnPlay = document.getElementById('btn-replay-play') || refs.btnPlay;
    const statusEl = document.getElementById('studio-replay-status') || refs.statusEl;
    const canvas = document.getElementById('studioDrawingCanvas');
    const speedSel = document.getElementById('studio-replay-speed') || refs.speedSel;

    if (btnMain) btnMain.classList.toggle('active', ReplayState.active);
    if (bar) bar.style.display = ReplayState.active ? 'flex' : 'none';
    if (btnPick) btnPick.classList.toggle('active', ReplayState.picking);
    if (btnPlay) {
      btnPlay.classList.toggle('active', ReplayState.playing);
      btnPlay.textContent = ReplayState.playing ? '⏸ Pause' : '▶ Play';
    }
    if (speedSel && String(speedSel.value) !== String(ReplayState.speed)) {
      speedSel.value = String(ReplayState.speed);
    }
    if (canvas) {
      canvas.classList.toggle('replay-picking', !!(ReplayState.active && ReplayState.picking));
    }
    if (statusEl) {
      const source = ReplayState._sourceData || window.StudioState?._fullData || window.StudioState?.data;
      const total = source?.dates?.length || 0;
      const barNum = ReplayState.replayIdx >= 0 ? ReplayState.replayIdx + 1 : 0;
      const dt = ReplayState.replayDate || '--';
      if (ReplayState.picking) {
        statusEl.textContent = `🎯 Click chart bar (${dt})`;
      } else {
        statusEl.textContent = `${dt} • Bar ${barNum}/${total}`;
      }
    }
  }

  function applyReplayAt(idx) {
    const st = window.StudioState;
    if (!st) return;
    const source = ReplayState._sourceData || st._fullData || st.data;
    if (!source || !Array.isArray(source.dates) || source.dates.length === 0) return;

    const clamped = Math.max(0, Math.min(source.dates.length - 1, Math.floor(idx)));
    ReplayState.replayIdx = clamped;
    ReplayState.replayDate = source.dates[clamped] || null;

    const sliced = sliceStudioDataForReplay(source, clamped);
    st.data = sliced;
    st.replayActive = true;

    updateReplayUI();
    if (typeof window.updateStudioReadouts === 'function') {
      window.updateStudioReadouts(sliced);
    }
    if (typeof window.triggerStudioReRender === 'function') {
      window.triggerStudioReRender();
    }
    if (typeof window.renderStudioSidebarAnalogs === 'function') {
      window.renderStudioSidebarAnalogs([]);
    }
  }

  function pauseReplay() {
    if (ReplayState.timerId !== null) {
      clearInterval(ReplayState.timerId);
      ReplayState.timerId = null;
    }
    ReplayState.playing = false;
    updateReplayUI();
  }

  function playReplay() {
    const st = window.StudioState;
    const source = ReplayState._sourceData || st?._fullData || st?.data;
    if (!source || !Array.isArray(source.dates) || source.dates.length === 0) return;

    if (ReplayState.replayIdx >= source.dates.length - 1) {
      notifyToast('Reached latest bar — step back or Pick Bar to replay', 'info');
      return;
    }
    pauseReplay();
    ReplayState.picking = false;
    ReplayState.playing = true;
    const delayMs = REPLAY_SPEED_MS[ReplayState.speed] || REPLAY_SPEED_MS[1];
    ReplayState.timerId = setInterval(() => {
      stepReplay(1);
    }, delayMs);
    updateReplayUI();
  }

  function togglePlayReplay() {
    if (ReplayState.playing) pauseReplay();
    else playReplay();
  }

  function stepReplay(delta) {
    if (!ReplayState.active) return;
    const st = window.StudioState;
    const source = ReplayState._sourceData || st?._fullData || st?.data;
    if (!source || !Array.isArray(source.dates) || source.dates.length === 0) return;

    const nextIdx = ReplayState.replayIdx + delta;
    if (nextIdx >= source.dates.length - 1) {
      applyReplayAt(source.dates.length - 1);
      if (ReplayState.playing) {
        pauseReplay();
        notifyToast('Bar Replay reached the latest historical bar', 'info');
      }
      return;
    }
    applyReplayAt(Math.max(0, nextIdx));
  }

  function enterStudioReplay(startIdx = null) {
    const st = window.StudioState;
    if (!st) return;
    if (!st._fullData && st.data) {
      st._fullData = st.data;
    }
    const source = (st.data && !st.data._isReplaySlice) ? st.data : st._fullData;
    if (!source || !Array.isArray(source.dates) || source.dates.length === 0) {
      notifyToast('Load a Studio chart before starting Bar Replay', 'info');
      return;
    }

    ReplayState._sourceData = source;
    ReplayState.active = true;
    ReplayState.picking = false;
    ReplayState.playing = false;
    ReplayState.assetId = st.selectedAsset || source.asset_id || 'BTC';
    st.replayActive = true;

    const nHist = source.dates.length;
    const initialIdx = (startIdx !== null && startIdx !== undefined && Number.isFinite(Number(startIdx)))
      ? Number(startIdx)
      : (nHist > 25 ? nHist - 25 : Math.max(0, Math.floor(nHist / 2)));

    ensureReplayBarMounted();
    applyReplayAt(initialIdx);
    notifyToast('Bar Replay started — step bars or click 🎯 Pick Bar', 'info');
  }
  window.enterStudioReplay = enterStudioReplay;

  function exitStudioReplay(shouldRender = true) {
    pauseReplay();
    ReplayState.active = false;
    ReplayState.picking = false;
    ReplayState.playing = false;
    ReplayState.replayIdx = -1;
    ReplayState.replayDate = null;
    ReplayState.assetId = null;

    const st = window.StudioState;
    const restored = st?._fullData || ReplayState._sourceData || st?.data || null;
    ReplayState._sourceData = null;

    if (st) {
      st.replayActive = false;
      if (shouldRender && restored) {
        st.data = restored;
      }
    }

    updateReplayUI();

    if (shouldRender && restored && st) {
      if (typeof window.updateStudioReadouts === 'function') {
        window.updateStudioReadouts(restored);
      }
      if (typeof window.triggerStudioReRender === 'function') {
        window.triggerStudioReRender();
      }
      if (typeof window.renderStudioSidebarAnalogs === 'function') {
        window.renderStudioSidebarAnalogs(restored.forecast ? restored.forecast.analogs : []);
      }
      notifyToast('Exited Bar Replay — full chart & forecast restored', 'info');
    }
  }
  window.exitStudioReplay = exitStudioReplay;

  function toggleStudioReplay() {
    if (ReplayState.active) exitStudioReplay(true);
    else enterStudioReplay();
  }
  window.toggleStudioReplay = toggleStudioReplay;

  function ensureReplayBarMounted() {
    const existing = document.getElementById('studio-replay-bar') || _replayBarEl;
    if (existing) return existing;

    const card = document.querySelector('#tab-studio .studio-chart-card') || document.querySelector('.studio-chart-card');
    if (!card) return null;

    const mkBtn = (id, cls, text, title) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.id = id;
      b.className = cls;
      b.textContent = text;
      b.title = title;
      return b;
    };

    const bar = document.createElement('div');
    bar.id = 'studio-replay-bar';
    bar.className = 'studio-replay-bar';
    bar.style.display = 'none';

    const controls = document.createElement('div');
    controls.className = 'studio-replay-controls';

    const lbl = document.createElement('span');
    lbl.className = 'studio-replay-label';
    lbl.textContent = '⏪ BAR REPLAY';
    controls.appendChild(lbl);

    const btnPick = mkBtn('btn-replay-pick', 'studio-replay-btn', '🎯 Pick Bar', 'Click a bar on the chart to jump replay position');
    const btnBack = mkBtn('btn-replay-step-back', 'studio-replay-btn', '⏮ -1', 'Step back 1 bar');
    const btnPlay = mkBtn('btn-replay-play', 'studio-replay-btn studio-replay-play-btn', '▶ Play', 'Play / Pause Bar Replay');
    const btnFwd = mkBtn('btn-replay-step-fwd', 'studio-replay-btn', '⏭ +1', 'Step forward 1 bar');

    const speedSel = document.createElement('select');
    speedSel.id = 'studio-replay-speed';
    speedSel.className = 'studio-replay-speed';
    speedSel.title = 'Replay playback speed';
    [1, 2, 5].forEach((sp) => {
      const opt = document.createElement('option');
      opt.value = String(sp);
      opt.textContent = `${sp}x`;
      speedSel.appendChild(opt);
    });

    controls.appendChild(btnPick);
    controls.appendChild(btnBack);
    controls.appendChild(btnPlay);
    controls.appendChild(btnFwd);
    controls.appendChild(speedSel);

    const meta = document.createElement('div');
    meta.className = 'studio-replay-meta';

    const statusEl = document.createElement('span');
    statusEl.id = 'studio-replay-status';
    statusEl.className = 'studio-replay-status';
    statusEl.textContent = '--';

    const btnExit = mkBtn('btn-replay-exit', 'studio-replay-btn studio-replay-exit-btn', '✕ Exit', 'Exit Bar Replay and restore forecast');

    meta.appendChild(statusEl);
    meta.appendChild(btnExit);

    bar.appendChild(controls);
    bar.appendChild(meta);
    bar._refs = { btnPick, btnBack, btnPlay, btnFwd, speedSel, statusEl, btnExit };
    _replayBarEl = bar;

    const body = card.querySelector('.studio-chart-body');
    if (body && typeof card.insertBefore === 'function') {
      card.insertBefore(bar, body);
    } else {
      card.appendChild(bar);
    }

    btnPick.addEventListener('click', () => {
      if (!ReplayState.active) return;
      if (ReplayState.playing) pauseReplay();
      ReplayState.picking = !ReplayState.picking;
      updateReplayUI();
      if (ReplayState.picking) {
        notifyToast('Click any bar on the chart to jump replay there', 'info');
      }
    });
    btnBack.addEventListener('click', () => { pauseReplay(); stepReplay(-1); });
    btnPlay.addEventListener('click', togglePlayReplay);
    btnFwd.addEventListener('click', () => { pauseReplay(); stepReplay(1); });
    speedSel.addEventListener('change', () => {
      const sp = parseInt(speedSel.value, 10);
      ReplayState.speed = REPLAY_SPEED_MS[sp] ? sp : 1;
      if (ReplayState.playing) playReplay();
    });
    btnExit.addEventListener('click', () => exitStudioReplay(true));

    return bar;
  }

  let _lastReplayPickTs = 0;

  function handleCanvasPickBar(e) {
    if (!ReplayState.active || !ReplayState.picking) return;
    const canvas = document.getElementById('studioDrawingCanvas');
    const chart = window.studioMainChartInstance;
    if (!canvas || !chart || !chart.scales || !chart.scales.x) return;

    const rect = canvas.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    const area = chart.chartArea;
    if (area && (px < area.left || px > area.right || py < area.top || py > area.bottom)) {
      return;
    }

    if (typeof e.preventDefault === 'function') e.preventDefault();
    if (typeof e.stopImmediatePropagation === 'function') e.stopImmediatePropagation();
    if (typeof e.stopPropagation === 'function') e.stopPropagation();

    const rawVal = chart.scales.x.getValueForPixel(px);
    if (!Number.isFinite(rawVal)) return;

    const source = ReplayState._sourceData || window.StudioState?._fullData || window.StudioState?.data;
    const nHist = source?.dates?.length || 1;
    const pickedIdx = Math.max(0, Math.min(nHist - 1, Math.round(rawVal)));

    _lastReplayPickTs = Date.now();
    ReplayState.picking = false;
    applyReplayAt(pickedIdx);
  }

  function attachReplayCanvasPicker() {
    const canvas = document.getElementById('studioDrawingCanvas');
    if (!canvas || canvas._replayPickerBound) return;
    canvas._replayPickerBound = true;

    canvas.addEventListener('pointerdown', (e) => {
      if (e.button !== undefined && e.button !== 0) return;
      handleCanvasPickBar(e);
    }, true);

    canvas.addEventListener('click', (e) => {
      // Swallow stray click right after pointerdown pick, or handle synthetic click in tests
      if (Date.now() - _lastReplayPickTs < 350) {
        if (typeof e.preventDefault === 'function') e.preventDefault();
        if (typeof e.stopImmediatePropagation === 'function') e.stopImmediatePropagation();
        if (typeof e.stopPropagation === 'function') e.stopPropagation();
        return;
      }
      handleCanvasPickBar(e);
    }, true);
  }

  // =========================================================================
  // 2. MULTI-ASSET COMPARE OVERLAY
  // =========================================================================

  function parseIsoDateDays(dateStr) {
    if (!dateStr || typeof dateStr !== 'string') return NaN;
    const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(dateStr.trim());
    if (!m) return NaN;
    return Math.floor(Date.UTC(Number(m[1]), Number(m[2]) - 1, Number(m[3])) / 86400000);
  }

  function alignCompareSeries(primaryDates, compDates, compCloses, maxCarryDays = 7) {
    if (!Array.isArray(primaryDates) || primaryDates.length === 0) return [];
    if (!Array.isArray(compDates) || !Array.isArray(compCloses) || compDates.length === 0) {
      return new Array(primaryDates.length).fill(null);
    }

    const exactMap = new Map();
    const pairs = [];
    const n = Math.min(compDates.length, compCloses.length);
    for (let i = 0; i < n; i++) {
      const dt = compDates[i];
      const val = compCloses[i];
      if (dt && val !== null && val !== undefined && Number.isFinite(Number(val))) {
        const numVal = Number(val);
        exactMap.set(dt, numVal);
        pairs.push({ date: dt, day: parseIsoDateDays(dt), close: numVal });
      }
    }

    pairs.sort((a, b) => (a.date < b.date ? -1 : (a.date > b.date ? 1 : 0)));

    const aligned = new Array(primaryDates.length).fill(null);
    let ptr = 0;
    for (let i = 0; i < primaryDates.length; i++) {
      const targetDate = primaryDates[i];
      if (!targetDate) continue;
      if (exactMap.has(targetDate)) {
        aligned[i] = exactMap.get(targetDate);
        continue;
      }
      // Forward-fill from most recent earlier bar within maxCarryDays (handles crypto 7d vs equity 5d calendars)
      while (ptr < pairs.length && pairs[ptr].date <= targetDate) {
        ptr++;
      }
      if (ptr > 0) {
        const prev = pairs[ptr - 1];
        const targetDay = parseIsoDateDays(targetDate);
        if (Number.isFinite(targetDay) && Number.isFinite(prev.day)) {
          const diff = targetDay - prev.day;
          if (diff >= 0 && diff <= maxCarryDays) {
            aligned[i] = prev.close;
          }
        }
      }
    }
    return aligned;
  }
  window.alignCompareSeries = alignCompareSeries;

  function pearsonCorrelation(xs, ys) {
    if (!Array.isArray(xs) || !Array.isArray(ys)) return null;
    const n = Math.min(xs.length, ys.length);
    if (n < 2) return null;

    let sumX = 0;
    let sumY = 0;
    let count = 0;
    for (let i = 0; i < n; i++) {
      const x = xs[i];
      const y = ys[i];
      if (x !== null && x !== undefined && y !== null && y !== undefined && Number.isFinite(x) && Number.isFinite(y)) {
        sumX += x;
        sumY += y;
        count++;
      }
    }
    if (count < 2) return null;

    const meanX = sumX / count;
    const meanY = sumY / count;
    let num = 0;
    let denX = 0;
    let denY = 0;
    for (let i = 0; i < n; i++) {
      const x = xs[i];
      const y = ys[i];
      if (x !== null && x !== undefined && y !== null && y !== undefined && Number.isFinite(x) && Number.isFinite(y)) {
        const dx = x - meanX;
        const dy = y - meanY;
        num += dx * dy;
        denX += dx * dx;
        denY += dy * dy;
      }
    }
    const den = Math.sqrt(denX * denY);
    if (!Number.isFinite(den) || den <= 1e-12) return 0;
    return Math.max(-1, Math.min(1, num / den));
  }
  window.pearsonCorrelation = pearsonCorrelation;

  function computeRollingCorrelation(seriesA, seriesB, windowSize = 30) {
    if (!Array.isArray(seriesA) || !Array.isArray(seriesB)) {
      return { series: [], latest: null };
    }
    const n = Math.min(seriesA.length, seriesB.length);
    const w = Math.max(2, Math.floor(windowSize || 30));
    const series = new Array(n).fill(null);

    for (let i = w - 1; i < n; i++) {
      const sliceA = [];
      const sliceB = [];
      for (let k = i - w + 1; k <= i; k++) {
        const a = seriesA[k];
        const b = seriesB[k];
        if (a !== null && a !== undefined && b !== null && b !== undefined && Number.isFinite(a) && Number.isFinite(b)) {
          sliceA.push(a);
          sliceB.push(b);
        }
      }
      if (sliceA.length >= Math.min(w, 5)) {
        series[i] = pearsonCorrelation(sliceA, sliceB);
      }
    }

    let latest = null;
    for (let i = n - 1; i >= 0; i--) {
      if (series[i] !== null && Number.isFinite(series[i])) {
        latest = series[i];
        break;
      }
    }
    // Fallback for short horizons (< windowSize bars, e.g. 7D or 30D)
    if (latest === null && n >= 3) {
      const tailA = [];
      const tailB = [];
      for (let k = Math.max(0, n - w); k < n; k++) {
        const a = seriesA[k];
        const b = seriesB[k];
        if (a !== null && a !== undefined && b !== null && b !== undefined && Number.isFinite(a) && Number.isFinite(b)) {
          tailA.push(a);
          tailB.push(b);
        }
      }
      if (tailA.length >= 3) {
        latest = pearsonCorrelation(tailA, tailB);
      }
    }

    return { series, latest };
  }
  window.computeRollingCorrelation = computeRollingCorrelation;

  function buildCompareDatasets(data, layerConfig = {}, helpers = {}) {
    if (!CompareState.selectedAssets || CompareState.selectedAssets.size === 0) return [];
    if (!data || !Array.isArray(data.dates) || data.dates.length === 0) return [];

    const primaryAsset = String(data.asset_id || window.StudioState?.selectedAsset || '').toUpperCase();
    const horizon = String(data.horizon || window.StudioState?.horizon || '1y');
    const histDates = helpers.histDates || data.dates || [];
    const nHist = helpers.nHist ?? histDates.length;
    const totalLen = helpers.totalLen ?? (helpers.allLabels ? helpers.allLabels.length : nHist);
    const rawPrimaryClose = data.ohlcv?.close || helpers.histClose || [];
    const isNorm = helpers.isNorm ?? (layerConfig.scaleMode === 'norm');
    const scaleMode = layerConfig.scaleMode || window.StudioState?.scaleMode || 'price';
    const maxPrice = helpers.maxPrice ?? data.max_price ?? 1;
    const displayPrimaryClose = helpers.histClose || (
      isNorm
        ? (data.ohlcv_norm?.close || rawPrimaryClose.map((p) => (p != null ? p / maxPrice : null)))
        : rawPrimaryClose
    );

    const outDatasets = [];
    let colorIdx = 0;

    CompareState.selectedAssets.forEach((rawCompId) => {
      const compId = String(rawCompId || '').toUpperCase();
      if (!compId || compId === primaryAsset) return;

      const cacheKey = `${compId}_${horizon}`;
      const compData = CompareState.cache[cacheKey];
      if (!compData || !Array.isArray(compData.dates) || !compData.ohlcv?.close) return;

      const alignedComp = alignCompareSeries(histDates, compData.dates, compData.ohlcv.close);

      // Find first bar where both primary and comparison close are valid > 0
      let firstIdx = -1;
      for (let i = 0; i < nHist; i++) {
        const p = rawPrimaryClose[i];
        const c = alignedComp[i];
        if (p !== null && p !== undefined && Number.isFinite(p) && p > 0 &&
            c !== null && c !== undefined && Number.isFinite(c) && c > 0) {
          firstIdx = i;
          break;
        }
      }
      if (firstIdx === -1) return;

      const baseComp = alignedComp[firstIdx];
      const baseDisplayPrimary = (displayPrimaryClose[firstIdx] !== null && displayPrimaryClose[firstIdx] !== undefined && displayPrimaryClose[firstIdx] > 0)
        ? displayPrimaryClose[firstIdx]
        : (isNorm ? rawPrimaryClose[firstIdx] / maxPrice : rawPrimaryClose[firstIdx]);

      const mode = CompareState.mode === 'pct' ? 'pct' : 'rebase';
      const plotSeries = new Array(totalLen).fill(null);
      const paddedRawComp = new Array(totalLen).fill(null);
      const paddedPct = new Array(totalLen).fill(null);

      for (let i = 0; i < nHist; i++) {
        const c = alignedComp[i];
        if (c === null || c === undefined || !Number.isFinite(c)) continue;
        paddedRawComp[i] = c;
        const pctVal = ((c / baseComp) - 1) * 100;
        paddedPct[i] = pctVal;

        if (scaleMode === 'pct') {
          plotSeries[i] = pctVal;
        } else if (mode === 'pct') {
          plotSeries[i] = pctVal;
        } else {
          plotSeries[i] = baseDisplayPrimary * (c / baseComp);
        }
      }

      const rolling = computeRollingCorrelation(rawPrimaryClose.slice(0, nHist), alignedComp, 30);
      const rText = rolling.latest !== null && Number.isFinite(rolling.latest)
        ? ` | r=${rolling.latest.toFixed(2)}`
        : '';
      const modeTag = (mode === 'pct' || scaleMode === 'pct') ? '%' : 'Rebased';
      const color = getCompareAssetColor(compId, colorIdx++);

      // In 'pct' overlay mode when primary scale is not 'pct', start on 'yNorm' so charts.js skips
      // widening the right price rangeLo/rangeHi; studioReplayComparePlugin promotes it to 'yCompare'.
      const isPctDualAxis = (mode === 'pct' && scaleMode !== 'pct');

      outDatasets.push({
        type: 'line',
        label: `${compId} (${modeTag}${rText})`,
        data: plotSeries,
        borderColor: color,
        borderWidth: 2,
        borderDash: [4, 2],
        backgroundColor: 'transparent',
        pointRadius: 0,
        pointHoverRadius: 4,
        tension: 0.15,
        fill: false,
        spanGaps: true,
        yAxisID: isPctDualAxis ? 'yNorm' : 'y',
        order: 6,
        isCompareOverlay: true,
        isComparePctOverlay: isPctDualAxis,
        compareAssetId: compId,
        compareMode: mode,
        rawComparePrices: paddedRawComp,
        pctReturnSeries: paddedPct,
        rollingCorrelation: rolling.series,
        latestCorrelation: rolling.latest,
      });
    });

    return outDatasets;
  }
  window.buildCompareDatasets = buildCompareDatasets;

  async function fetchCompareAssetData(compId, horizon) {
    const cleanId = String(compId || '').toUpperCase();
    const hz = String(horizon || window.StudioState?.horizon || '1y');
    const key = `${cleanId}_${hz}`;
    if (CompareState.cache[key]) return CompareState.cache[key];
    if (CompareState.pending[key]) return CompareState.pending[key];

    const promise = (async () => {
      try {
        const res = await fetch(`/api/assets/${encodeURIComponent(cleanId)}/studio?horizon=${encodeURIComponent(hz)}`);
        const json = await res.json();
        if (json && json.success && Array.isArray(json.dates)) {
          CompareState.cache[key] = json;
          return json;
        }
      } catch (err) {
        console.warn(`Compare fetch failed for ${cleanId} (${hz}):`, err);
      } finally {
        delete CompareState.pending[key];
      }
      return null;
    })();

    CompareState.pending[key] = promise;
    return promise;
  }

  async function refreshActiveCompareOverlays() {
    const st = window.StudioState;
    if (!st || !CompareState.selectedAssets.size) return;
    const targetAsset = st.selectedAsset;
    const targetHorizon = st.horizon || '1y';
    const tasks = [];
    CompareState.selectedAssets.forEach((compId) => {
      if (String(compId).toUpperCase() === String(targetAsset).toUpperCase()) return;
      if (!CompareState.cache[`${String(compId).toUpperCase()}_${targetHorizon}`]) {
        tasks.push(fetchCompareAssetData(compId, targetHorizon));
      }
    });
    if (tasks.length === 0) return;
    await Promise.all(tasks);
    if (st.selectedAsset === targetAsset && st.horizon === targetHorizon) {
      renderComparePopoverList();
      if (typeof window.triggerStudioReRender === 'function') {
        window.triggerStudioReRender();
      }
    }
  }

  function renderComparePopoverList() {
    const pop = document.getElementById('studio-compare-popover') || _comparePopEl;
    const listEl = document.getElementById('studio-compare-list') || pop?._listEl;
    if (!listEl) return;

    const st = window.StudioState;
    const primaryAsset = String(st?.selectedAsset || 'BTC').toUpperCase();
    const horizon = String(st?.horizon || '1y');
    const primaryDates = st?.data?.dates || [];
    const primaryClose = st?.data?.ohlcv?.close || [];
    const assets = getStudioAssetsList();

    listEl.innerHTML = '';
    assets.forEach((asset, idx) => {
      const id = String(asset.id || '').toUpperCase();
      const isPrimary = id === primaryAsset;
      const isChecked = !isPrimary && CompareState.selectedAssets.has(id);
      const color = getCompareAssetColor(id, idx);

      const row = document.createElement('label');
      row.className = `studio-compare-item ${isPrimary ? 'is-disabled' : ''} ${isChecked ? 'is-selected' : ''}`;

      const cb = document.createElement('input');
      cb.type = 'checkbox';
      cb.className = 'studio-compare-checkbox';
      cb.value = id;
      cb.checked = isChecked;
      cb.disabled = isPrimary;

      const dot = document.createElement('span');
      dot.className = 'studio-compare-dot';
      dot.style.background = color;

      const idSpan = document.createElement('span');
      idSpan.className = 'studio-compare-id';
      idSpan.textContent = id;

      const nameSpan = document.createElement('span');
      nameSpan.className = 'studio-compare-name';
      nameSpan.textContent = asset.name || id;

      row.appendChild(cb);
      row.appendChild(dot);
      row.appendChild(idSpan);
      row.appendChild(nameSpan);

      if (isPrimary || isChecked) {
        const corrSpan = document.createElement('span');
        if (isPrimary) {
          corrSpan.className = 'studio-compare-corr is-base';
          corrSpan.textContent = 'BASE';
        } else {
          const compData = CompareState.cache[`${id}_${horizon}`];
          if (compData && primaryDates.length > 0 && primaryClose.length > 0) {
            const aligned = alignCompareSeries(primaryDates, compData.dates, compData.ohlcv?.close || []);
            const { latest } = computeRollingCorrelation(primaryClose, aligned, 30);
            corrSpan.className = 'studio-compare-corr';
            corrSpan.textContent = (latest !== null && Number.isFinite(latest)) ? `r=${latest.toFixed(2)}` : '--';
          } else {
            corrSpan.className = 'studio-compare-corr';
            corrSpan.textContent = '...';
          }
        }
        row.appendChild(corrSpan);
      }

      if (!isPrimary) {
        cb.addEventListener('change', async () => {
          if (cb.checked) {
            CompareState.selectedAssets.add(id);
            updateCompareButtonBadge();
            await fetchCompareAssetData(id, st?.horizon || '1y');
            renderComparePopoverList();
            if (typeof window.triggerStudioReRender === 'function') {
              window.triggerStudioReRender();
            }
          } else {
            CompareState.selectedAssets.delete(id);
            updateCompareButtonBadge();
            renderComparePopoverList();
            if (typeof window.triggerStudioReRender === 'function') {
              window.triggerStudioReRender();
            }
          }
        });
      }

      listEl.appendChild(row);
    });
  }

  function updateCompareButtonBadge() {
    const btn = document.getElementById('btn-studio-compare');
    if (!btn) return;
    const primaryAsset = String(window.StudioState?.selectedAsset || '').toUpperCase();
    let activeCount = 0;
    CompareState.selectedAssets.forEach((id) => {
      if (String(id).toUpperCase() !== primaryAsset) activeCount++;
    });
    btn.classList.toggle('active', activeCount > 0 || CompareState.popoverOpen);
    btn.textContent = activeCount > 0 ? `⊕ Compare (${activeCount})` : '⊕ Compare';
  }

  function ensureComparePopoverMounted() {
    const existing = document.getElementById('studio-compare-popover') || _comparePopEl;
    if (existing) return existing;

    const topbar = document.querySelector('#tab-studio .studio-topbar') ||
                   document.querySelector('#tab-studio') ||
                   document.body;
    if (!topbar) return null;

    const pop = document.createElement('div');
    pop.id = 'studio-compare-popover';
    pop.className = 'studio-compare-popover';
    pop.style.display = 'none';

    const header = document.createElement('div');
    header.className = 'studio-compare-header';
    const titleSpan = document.createElement('span');
    titleSpan.className = 'studio-compare-title';
    titleSpan.textContent = '⊕ Compare Assets';
    const clearBtn = document.createElement('button');
    clearBtn.type = 'button';
    clearBtn.id = 'btn-studio-compare-clear';
    clearBtn.className = 'studio-compare-clear-btn';
    clearBtn.title = 'Clear all compared assets';
    clearBtn.textContent = 'Clear';
    header.appendChild(titleSpan);
    header.appendChild(clearBtn);

    const modeWrap = document.createElement('div');
    modeWrap.className = 'studio-compare-mode-toggle';
    const btnRebase = document.createElement('button');
    btnRebase.type = 'button';
    btnRebase.className = `studio-compare-mode-btn ${CompareState.mode === 'rebase' ? 'active' : ''}`;
    btnRebase.dataset.compareMode = 'rebase';
    btnRebase.setAttribute('data-compare-mode', 'rebase');
    btnRebase.textContent = 'Rebase to Start Price';

    const btnPct = document.createElement('button');
    btnPct.type = 'button';
    btnPct.className = `studio-compare-mode-btn ${CompareState.mode === 'pct' ? 'active' : ''}`;
    btnPct.dataset.compareMode = 'pct';
    btnPct.setAttribute('data-compare-mode', 'pct');
    btnPct.textContent = 'Normalized % Overlay';

    modeWrap.appendChild(btnRebase);
    modeWrap.appendChild(btnPct);

    const listEl = document.createElement('div');
    listEl.id = 'studio-compare-list';
    listEl.className = 'studio-compare-list';

    pop.appendChild(header);
    pop.appendChild(modeWrap);
    pop.appendChild(listEl);
    pop._listEl = listEl;
    _comparePopEl = pop;

    topbar.appendChild(pop);

    [btnRebase, btnPct].forEach((btn) => {
      btn.addEventListener('click', () => {
        const mode = btn.getAttribute('data-compare-mode') === 'pct' ? 'pct' : 'rebase';
        CompareState.mode = mode;
        safeSetStorage('studio_compare_mode', mode);
        [btnRebase, btnPct].forEach((b) => {
          b.classList.toggle('active', b.getAttribute('data-compare-mode') === mode);
        });
        if (typeof window.triggerStudioReRender === 'function') {
          window.triggerStudioReRender();
        }
      });
    });

    clearBtn.addEventListener('click', () => {
      CompareState.selectedAssets.clear();
      updateCompareButtonBadge();
      renderComparePopoverList();
      if (typeof window.triggerStudioReRender === 'function') {
        window.triggerStudioReRender();
      }
    });

    return pop;
  }

  function setComparePopoverOpen(open) {
    const pop = ensureComparePopoverMounted();
    if (!pop) return;
    CompareState.popoverOpen = !!open;
    pop.classList.toggle('open', CompareState.popoverOpen);
    pop.style.display = CompareState.popoverOpen ? 'flex' : 'none';
    if (CompareState.popoverOpen) {
      renderComparePopoverList();
    }
    updateCompareButtonBadge();
  }
  window.setComparePopoverOpen = setComparePopoverOpen;

  // =========================================================================
  // 3. ON-CHART TRADE JOURNAL MARKERS
  // =========================================================================

  function findLabelIndexForDate(allLabels, dateStr) {
    const clean = String(dateStr || '').trim().slice(0, 10);
    if (!clean || !Array.isArray(allLabels) || allLabels.length === 0) return -1;

    const exact = allLabels.indexOf(clean);
    if (exact !== -1) return exact;

    let firstIdx = -1;
    let lastIdx = -1;
    for (let i = 0; i < allLabels.length; i++) {
      if (allLabels[i]) {
        if (firstIdx === -1) firstIdx = i;
        lastIdx = i;
      }
    }
    if (firstIdx === -1) return -1;
    if (clean < allLabels[firstIdx] || clean > allLabels[lastIdx]) return -1;

    let best = -1;
    for (let i = firstIdx; i <= lastIdx; i++) {
      const lbl = allLabels[i];
      if (!lbl) continue;
      if (lbl <= clean) best = i;
      else break;
    }
    return best;
  }
  window.findLabelIndexForDate = findLabelIndexForDate;

  function buildJournalMarkerDatasets(data, layerConfig = {}, helpers = {}, explicitRecords = null) {
    const st = window.StudioState;
    const enabled = !!(layerConfig.showJournalMarkers !== undefined ? layerConfig.showJournalMarkers : st?.showJournalMarkers);
    if (!enabled || !data || !Array.isArray(data.dates)) return [];

    const assetId = String(data.asset_id || st?.selectedAsset || '').toUpperCase();
    const records = Array.isArray(explicitRecords)
      ? explicitRecords
      : (JournalMarkersState.cache[assetId] || []);
    if (!records.length) return [];

    const allLabels = helpers.allLabels || data.dates || [];
    const totalLen = helpers.totalLen ?? allLabels.length;
    const isNorm = helpers.isNorm ?? (layerConfig.scaleMode === 'norm');
    const scaleMode = layerConfig.scaleMode || st?.scaleMode || 'price';
    const maxPrice = helpers.maxPrice ?? data.max_price ?? 1;
    const rawClose = data.ohlcv?.close || [];

    let basePrimary = null;
    for (let i = 0; i < rawClose.length; i++) {
      if (rawClose[i] !== null && rawClose[i] !== undefined && Number.isFinite(rawClose[i]) && rawClose[i] > 0) {
        basePrimary = rawClose[i];
        break;
      }
    }

    const toChartY = (rawPrice, idx) => {
      let p = (rawPrice !== null && rawPrice !== undefined && Number.isFinite(Number(rawPrice)) && Number(rawPrice) > 0)
        ? Number(rawPrice)
        : (rawClose[idx] ?? null);
      if (p === null || p === undefined || !Number.isFinite(p)) return null;
      if (scaleMode === 'pct') {
        return (basePrimary && basePrimary > 0) ? ((p / basePrimary) - 1) * 100 : null;
      }
      if (isNorm) {
        return p / (maxPrice || 1);
      }
      return p;
    };

    const longArr = new Array(totalLen).fill(null);
    const shortArr = new Array(totalLen).fill(null);
    const exitArr = new Array(totalLen).fill(null);
    const exitColors = new Array(totalLen).fill('#00F0FF');

    const longMeta = {};
    const shortMeta = {};
    const exitMeta = {};

    let longCount = 0;
    let shortCount = 0;
    let exitCount = 0;
    let exitPnlSum = 0;
    let exitPnlCount = 0;

    records.forEach((rec) => {
      if (!rec) return;
      const dir = String(rec.direction || '').trim().toUpperCase();
      if (dir !== 'LONG' && dir !== 'SHORT') return;
      if (rec.asset_id && String(rec.asset_id).trim().toUpperCase() !== assetId) return;

      const entryDate = rec.entry_date || rec.date || (rec.logged_at ? String(rec.logged_at).slice(0, 10) : '');
      const entryIdx = findLabelIndexForDate(allLabels, entryDate);
      if (entryIdx >= 0 && entryIdx < totalLen) {
        const yVal = toChartY(rec.entry_price, entryIdx);
        if (yVal !== null) {
          const entryMeta = {
            direction: dir,
            date: String(entryDate).slice(0, 10),
            price: Number(rec.entry_price || rawClose[entryIdx] || 0),
            outcome: rec.outcome || rec.status || '',
            pnl_pct: rec.pnl_pct != null ? Number(rec.pnl_pct) : null,
          };
          if (dir === 'LONG') {
            longArr[entryIdx] = yVal;
            longMeta[entryIdx] = longMeta[entryIdx] || [];
            longMeta[entryIdx].push(entryMeta);
            longCount++;
          } else {
            shortArr[entryIdx] = yVal;
            shortMeta[entryIdx] = shortMeta[entryIdx] || [];
            shortMeta[entryIdx].push(entryMeta);
            shortCount++;
          }
        }
      }

      const outcomeUpper = String(rec.outcome || '').trim().toUpperCase();
      const statusUpper = String(rec.status || '').trim().toUpperCase();
      const isActive = outcomeUpper === 'ACTIVE' || (/ACTIVE/.test(statusUpper) && !/WIN|LOSS|CLOSED/.test(statusUpper));
      const exitDate = rec.exit_date ? String(rec.exit_date).slice(0, 10) : '';

      if (!isActive && exitDate) {
        const exitIdx = findLabelIndexForDate(allLabels, exitDate);
        if (exitIdx >= 0 && exitIdx < totalLen) {
          const yExit = toChartY(rec.exit_price, exitIdx);
          if (yExit !== null) {
            const pnl = rec.pnl_pct != null && Number.isFinite(Number(rec.pnl_pct)) ? Number(rec.pnl_pct) : null;
            const isWin = pnl !== null ? pnl >= 0 : outcomeUpper === 'WIN';
            exitArr[exitIdx] = yExit;
            exitColors[exitIdx] = isWin ? '#00F0FF' : '#FF1744';
            exitMeta[exitIdx] = exitMeta[exitIdx] || [];
            exitMeta[exitIdx].push({
              direction: dir,
              date: exitDate,
              price: Number(rec.exit_price || rawClose[exitIdx] || 0),
              pnl_pct: pnl,
              outcome: outcomeUpper || (isWin ? 'WIN' : 'LOSS'),
            });
            exitCount++;
            if (pnl !== null) {
              exitPnlSum += pnl;
              exitPnlCount++;
            }
          }
        }
      }
    });

    const out = [];
    if (longCount > 0) {
      out.push({
        type: 'line',
        label: `LONG Entry ▲ (${longCount})`,
        data: longArr,
        borderColor: '#00E676',
        backgroundColor: '#00E676',
        pointBackgroundColor: '#00E676',
        pointBorderColor: '#0B0F19',
        pointBorderWidth: 1.5,
        pointStyle: 'triangle',
        pointRotation: 0,
        pointRadius: 7,
        pointHoverRadius: 9,
        showLine: false,
        fill: false,
        spanGaps: false,
        yAxisID: 'y',
        order: 0,
        isJournalMarker: true,
        markerKind: 'long_entry',
        tradeMetaByIndex: longMeta,
      });
    }

    if (shortCount > 0) {
      out.push({
        type: 'line',
        label: `SHORT Entry ▼ (${shortCount})`,
        data: shortArr,
        borderColor: '#FF1744',
        backgroundColor: '#FF1744',
        pointBackgroundColor: '#FF1744',
        pointBorderColor: '#0B0F19',
        pointBorderWidth: 1.5,
        pointStyle: 'triangle',
        pointRotation: 180,
        pointRadius: 7,
        pointHoverRadius: 9,
        showLine: false,
        fill: false,
        spanGaps: false,
        yAxisID: 'y',
        order: 0,
        isJournalMarker: true,
        markerKind: 'short_entry',
        tradeMetaByIndex: shortMeta,
      });
    }

    if (exitCount > 0) {
      let pnlSummary = '';
      if (exitPnlCount > 0) {
        const avg = exitPnlSum / exitPnlCount;
        pnlSummary = `, avg ${avg >= 0 ? '+' : ''}${avg.toFixed(2)}%`;
      }
      out.push({
        type: 'line',
        label: `Trade Exit ◎ (${exitCount}${pnlSummary})`,
        data: exitArr,
        borderColor: '#00F0FF',
        backgroundColor: '#0B0F19',
        pointBackgroundColor: '#0B0F19',
        pointBorderColor: exitColors,
        pointBorderWidth: 2.5,
        pointStyle: 'circle',
        pointRadius: 6,
        pointHoverRadius: 8,
        showLine: false,
        fill: false,
        spanGaps: false,
        yAxisID: 'y',
        order: 0,
        isJournalMarker: true,
        markerKind: 'exit',
        tradeMetaByIndex: exitMeta,
      });
    }

    return out;
  }
  window.buildJournalMarkerDatasets = buildJournalMarkerDatasets;

  async function fetchJournalMarkersForAsset(assetId) {
    const cleanId = String(assetId || window.StudioState?.selectedAsset || 'BTC').toUpperCase();
    if (JournalMarkersState.pending[cleanId]) return JournalMarkersState.pending[cleanId];

    const p = (async () => {
      try {
        const res = await fetch(`/api/journal?asset_id=${encodeURIComponent(cleanId)}&filter_type=all&limit=200`);
        const json = await res.json();
        const records = Array.isArray(json?.records) ? json.records : (Array.isArray(json) ? json : []);
        JournalMarkersState.cache[cleanId] = records;
        return records;
      } catch (err) {
        console.warn(`Failed to load journal markers for ${cleanId}:`, err);
        return [];
      } finally {
        delete JournalMarkersState.pending[cleanId];
      }
    })();

    JournalMarkersState.pending[cleanId] = p;
    return p;
  }

  async function toggleJournalMarkers() {
    const st = window.StudioState;
    if (!st) return;
    st.showJournalMarkers = !st.showJournalMarkers;
    safeSetStorage('studio_show_journal_markers', st.showJournalMarkers ? '1' : '0');

    const btn = document.getElementById('btn-studio-journal-markers');
    if (btn) btn.classList.toggle('active', !!st.showJournalMarkers);

    if (st.showJournalMarkers) {
      const asset = String(st.selectedAsset || 'BTC').toUpperCase();
      const recs = await fetchJournalMarkersForAsset(asset);
      const tradesCount = recs.filter((r) => {
        const d = String(r?.direction || '').toUpperCase();
        return d === 'LONG' || d === 'SHORT';
      }).length;
      notifyToast(
        tradesCount > 0
          ? `Showing ${tradesCount} journal trade marker${tradesCount === 1 ? '' : 's'} for ${asset}`
          : `Trade markers enabled (0 recorded trades for ${asset})`,
        'info'
      );
    } else {
      notifyToast('Trade journal markers hidden', 'info');
    }

    if (typeof window.triggerStudioReRender === 'function') {
      window.triggerStudioReRender();
    }
  }
  window.toggleJournalMarkers = toggleJournalMarkers;

  // =========================================================================
  // 4. CHART.JS HOOK & PLUGIN REGISTRATION
  // =========================================================================

  window.StudioDatasetHooks = window.StudioDatasetHooks || [];
  window.StudioDatasetHooks.push((data, layerConfig, datasets, helpers) => {
    if (!Array.isArray(datasets)) return;
    const compareSets = buildCompareDatasets(data, layerConfig, helpers);
    compareSets.forEach((ds) => datasets.push(ds));

    const markerSets = buildJournalMarkerDatasets(data, layerConfig, helpers);
    markerSets.forEach((ds) => datasets.push(ds));
  });

  function formatChartPrice(v) {
    if (typeof window.studioFmtPrice === 'function') return window.studioFmtPrice(v);
    const num = Number(v);
    return Number.isFinite(num) ? `$${num.toFixed(2)}` : '--';
  }

  window.StudioChartPlugins = window.StudioChartPlugins || [];
  window.StudioChartPlugins.push({
    id: 'studioReplayComparePlugin',
    beforeInit(chart) {
      const dsList = chart?.data?.datasets || [];
      let hasPctCompare = false;
      dsList.forEach((ds) => {
        if (ds && ds.isComparePctOverlay) {
          ds.yAxisID = 'yCompare';
          hasPctCompare = true;
        }
      });

      if (chart?.options?.scales) {
        if (hasPctCompare) {
          chart.options.scales.yCompare = {
            type: 'linear',
            position: 'left',
            display: true,
            grid: { drawOnChartArea: false },
            ticks: {
              color: '#38BDF8',
              font: { family: 'JetBrains Mono', size: 10 },
              callback: (v) => `${Number(v) >= 0 ? '+' : ''}${Number(v).toFixed(1)}%`,
            },
            title: {
              display: true,
              text: 'Compare (% Return)',
              color: '#38BDF8',
              font: { size: 10, weight: '600' },
            },
          };
          if (chart.options.scales.yNorm) {
            const isNorm = window.StudioState?.scaleMode === 'norm';
            chart.options.scales.yNorm.display = !isNorm && dsList.some((d) => d.yAxisID === 'yNorm');
          }
        }
      }

      const ttCallbacks = chart?.options?.plugins?.tooltip?.callbacks;
      if (ttCallbacks && !ttCallbacks._replayCompareWrapped) {
        const origLabel = ttCallbacks.label;
        ttCallbacks.label = function (context) {
          const ds = context?.dataset;
          if (!ds) return origLabel ? origLabel.call(this, context) : null;

          if (ds.isCompareOverlay) {
            const idx = context.dataIndex;
            const rawP = ds.rawComparePrices?.[idx];
            const pct = ds.pctReturnSeries?.[idx];
            const r = ds.rollingCorrelation?.[idx] ?? ds.latestCorrelation;
            const parts = [];
            if (rawP !== null && rawP !== undefined && Number.isFinite(rawP)) {
              parts.push(formatChartPrice(rawP));
            }
            if (pct !== null && pct !== undefined && Number.isFinite(pct)) {
              parts.push(`${pct >= 0 ? '+' : ''}${pct.toFixed(2)}%`);
            }
            if (r !== null && r !== undefined && Number.isFinite(r)) {
              parts.push(`r=${r.toFixed(2)}`);
            }
            return `${ds.compareAssetId || ds.label}: ${parts.join(' • ')}`;
          }

          if (ds.isJournalMarker) {
            const idx = context.dataIndex;
            const metas = ds.tradeMetaByIndex?.[idx];
            if (!Array.isArray(metas) || metas.length === 0) return null;
            return metas.map((m) => {
              const pStr = formatChartPrice(m.price);
              if (ds.markerKind === 'exit') {
                const pnlStr = m.pnl_pct !== null && Number.isFinite(m.pnl_pct)
                  ? ` (${m.pnl_pct >= 0 ? '+' : ''}${m.pnl_pct.toFixed(2)}%)`
                  : '';
                return `◎ ${m.direction} ${m.outcome || 'EXIT'}: ${pStr}${pnlStr}`;
              }
              const icon = m.direction === 'SHORT' ? '▼' : '▲';
              return `${icon} ${m.direction} Entry: ${pStr}`;
            });
          }

          return origLabel ? origLabel.call(this, context) : undefined;
        };
        ttCallbacks._replayCompareWrapped = true;
      }
    },
  });

  // =========================================================================
  // 5. PNG SNAPSHOT EXPORT
  // =========================================================================

  function exportStudioSnapshotPng() {
    const st = window.StudioState;
    const asset = String(st?.selectedAsset || st?.data?.asset_id || 'BTC').toUpperCase();
    const horizon = String(st?.horizon || st?.data?.horizon || '1y').toUpperCase();
    const dates = st?.data?.dates || [];
    const lastDate = dates.length > 0 ? dates[dates.length - 1] : new Date().toISOString().slice(0, 10);

    const mainCanvas = document.getElementById('studioMainChart');
    const drawCanvas = document.getElementById('studioDrawingCanvas');
    const oscCanvas = document.getElementById('studioOscillatorChart');
    const oscCard = document.getElementById('studio-oscillator-card');

    if (!mainCanvas) {
      notifyToast('Chart canvas unavailable for snapshot', 'error');
      return null;
    }

    const oscVisible = !!(
      oscCanvas &&
      oscCanvas.width > 0 &&
      oscCanvas.height > 0 &&
      (!oscCard || oscCard.style.display !== 'none') &&
      (window.studioOscChartInstance || (oscCanvas.offsetHeight || 0) > 0)
    );

    const mainW = mainCanvas.clientWidth || mainCanvas.width || 1000;
    const mainH = mainCanvas.clientHeight || mainCanvas.height || 520;
    const oscW = oscVisible ? (oscCanvas.clientWidth || oscCanvas.width || mainW) : 0;
    const oscH = oscVisible ? (oscCanvas.clientHeight || oscCanvas.height || 180) : 0;

    const bannerH = 44;
    const pad = 12;
    const logicalW = Math.max(mainW, oscW) + pad * 2;
    const logicalH = bannerH + mainH + (oscVisible ? pad + oscH : 0) + pad;
    const dpr = Math.min(2, window.devicePixelRatio || 1);

    const out = document.createElement('canvas');
    out.width = Math.round(logicalW * dpr);
    out.height = Math.round(logicalH * dpr);
    const ctx = out.getContext('2d');
    if (!ctx) return null;

    ctx.save();
    if (typeof ctx.scale === 'function') ctx.scale(dpr, dpr);

    // Dark Obsidian background
    ctx.fillStyle = '#0B0F19';
    ctx.fillRect(0, 0, logicalW, logicalH);

    // Title Banner
    ctx.fillStyle = '#111827';
    ctx.fillRect(0, 0, logicalW, bannerH);
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.35)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, bannerH - 0.5);
    ctx.lineTo(logicalW, bannerH - 0.5);
    ctx.stroke();

    const replayTag = ReplayState.active ? ' [REPLAY]' : '';
    const titleText = `${asset} • ${horizon} • Evo Studio${replayTag}`;
    ctx.fillStyle = '#F8FAFC';
    ctx.font = '700 14px "Outfit", sans-serif';
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    ctx.fillText(titleText, pad, bannerH / 2);

    const closes = st?.data?.ohlcv?.close || [];
    const lastClose = closes.length > 0 ? closes[closes.length - 1] : null;
    const rightMeta = lastClose != null ? `${formatChartPrice(lastClose)}  •  ${lastDate}` : String(lastDate);
    ctx.fillStyle = '#94A3B8';
    ctx.font = '600 12px "JetBrains Mono", monospace';
    ctx.textAlign = 'right';
    ctx.fillText(rightMeta, logicalW - pad, bannerH / 2);

    // Main chart + drawings overlay
    try {
      ctx.drawImage(mainCanvas, pad, bannerH, mainW, mainH);
    } catch (e) {}
    if (drawCanvas && drawCanvas.width > 0 && drawCanvas.height > 0) {
      try {
        ctx.drawImage(drawCanvas, pad, bannerH, mainW, mainH);
      } catch (e) {}
    }

    // Oscillator subplot (if visible)
    if (oscVisible) {
      try {
        ctx.drawImage(oscCanvas, pad, bannerH + mainH + pad, oscW, oscH);
      } catch (e) {}
    }

    ctx.restore();

    const safeAsset = asset.replace(/[^A-Za-z0-9_-]/g, '_');
    const safeDate = String(lastDate).replace(/[^0-9A-Za-z_-]/g, '_');
    const filename = `evo_${safeAsset}_${safeDate}.png`;
    const dataUrl = typeof out.toDataURL === 'function' ? out.toDataURL('image/png') : '';

    const link = document.createElement('a');
    link.download = filename;
    link.href = dataUrl;
    if (document.body && typeof document.body.appendChild === 'function') {
      document.body.appendChild(link);
      if (typeof link.click === 'function') link.click();
      if (typeof link.remove === 'function') link.remove();
    } else if (typeof link.click === 'function') {
      link.click();
    }

    notifyToast(`Exported chart snapshot: ${filename}`, 'success');
    return dataUrl;
  }
  window.exportStudioSnapshotPng = exportStudioSnapshotPng;

  // =========================================================================
  // 6. FULLSCREEN AND CHART SIZE
  // =========================================================================
  // Fullscreen lays the whole Studio (its top bar with the asset, horizon, scale and chart type, the indicators bar,
  // the chart and its RSI / MACD / Volume panes) over the page and puts the whole page in browser fullscreen, so the
  // indicator dialogs, menus and toasts, which live outside the Studio, still show. The chart takes the room left; the
  // panes are capped (style.css). Esc, the ✕ button in the chart header or the ⛶ button in the top bar leave it.
  // Chart size: drag the bar under the chart for any height, or Fit to fill the window height with the Studio, top bar
  // to panes (nothing to scroll to change the asset or see the whole chart; follows the window when it is resized; the
  // panes are capped as in fullscreen). Saved in this browser.

  const CHART_SIZE_KEY = 'studio.chartSize'; // 'fit', or the chart's height in px (its panes not counted)
  const CHART_MIN_PX = 220;
  const CHART_MAX_PX = 2400;
  let studioFsRequested = false; // browser fullscreen asked for by us (left with ours)

  // What fullscreen and Fit size: the Studio from its top bar to its panes
  function studioRoot() {
    return document.querySelector('#tab-studio .studio-container') || document.querySelector('.studio-container');
  }

  function studioChartBody() {
    const root = studioRoot();
    return (root && typeof root.querySelector === 'function' && root.querySelector('.studio-chart-body'))
      || document.querySelector('.studio-chart-body');
  }

  function isStudioFullscreen() {
    const root = studioRoot();
    return !!(root && root.classList && root.classList.contains('studio-fullscreen-active'));
  }

  function readChartSize() {
    try {
      const v = window.localStorage ? window.localStorage.getItem(CHART_SIZE_KEY) : null;
      if (v === 'fit') return 'fit';
      const n = Math.round(Number(v));
      return (v !== null && Number.isFinite(n) && n >= CHART_MIN_PX) ? Math.min(CHART_MAX_PX, n) : null;
    } catch (e) {
      return null;
    }
  }

  function saveChartSize(v) {
    try {
      if (!window.localStorage) return;
      if (v === null) window.localStorage.removeItem(CHART_SIZE_KEY);
      else window.localStorage.setItem(CHART_SIZE_KEY, String(v));
    } catch (e) {}
  }

  // The chart height that fills the window: the window less everything else in the Studio (top bar, indicators bar,
  // the chart card's header and padding, the panes below)
  function fitChartHeight() {
    const root = studioRoot();
    const body = studioChartBody();
    if (!root || !body || typeof body.getBoundingClientRect !== 'function') return null;
    const r = root.getBoundingClientRect();
    const b = body.getBoundingClientRect();
    if (!r.height || !b.height) return null; // the Studio tab is hidden
    const around = (b.top - r.top) + (r.bottom - b.bottom);
    const vh = window.innerHeight || (document.documentElement && document.documentElement.clientHeight) || 0;
    if (!vh) return null;
    return Math.max(CHART_MIN_PX, Math.floor(vh - around - 16));
  }

  // Put the saved size on the chart (fullscreen sizes it by CSS and is left alone)
  function applyStudioChartSize() {
    const body = studioChartBody();
    const size = readChartSize();
    const fitBtn = document.getElementById('btn-studio-chart-fit');
    if (fitBtn && fitBtn.classList) fitBtn.classList.toggle('active', size === 'fit');
    // Caps the panes as in fullscreen (style.css), before the room left for the chart is measured
    const root = studioRoot();
    if (root && root.classList) root.classList.toggle('studio-fit-active', size === 'fit');
    if (!body || !body.style || isStudioFullscreen()) return;
    let h = null;
    if (size === 'fit') {
      h = fitChartHeight();
      if (h === null) return;
    } else if (typeof size === 'number') {
      h = size;
    }
    const want = h ? `${h}px` : '';
    if (body.style.height !== want) {
      body.style.height = want;
      resizeStudioAfterFullscreen();
    }
  }
  window.applyStudioChartSize = applyStudioChartSize;

  // Fit button: fit the chart to the window (and scroll it into view), or back to the normal size
  function toggleStudioChartFit() {
    const on = readChartSize() !== 'fit';
    saveChartSize(on ? 'fit' : null);
    applyStudioChartSize();
    if (on && !isStudioFullscreen()) {
      const root = studioRoot();
      if (root && typeof root.getBoundingClientRect === 'function' && typeof window.scrollBy === 'function') {
        window.scrollBy({ top: root.getBoundingClientRect().top - 8, behavior: 'smooth' });
      }
    }
    return on;
  }
  window.toggleStudioChartFit = toggleStudioChartFit;

  // The bar under the chart: drag for any height (saved), double-click for the normal size
  function bindChartResizeGrip() {
    const grip = document.getElementById('studio-chart-resize-grip');
    if (!grip || grip._bound) return;
    grip._bound = true;
    let drag = null;
    let frame = 0;
    const onMove = (e) => {
      if (!drag) return;
      const h = Math.max(CHART_MIN_PX, Math.min(CHART_MAX_PX, Math.round(drag.startH + (e.clientY - drag.startY))));
      drag.h = h;
      drag.body.style.height = `${h}px`;
      if (!frame) {
        frame = requestAnimationFrame(() => { frame = 0; resizeStudioAfterFullscreen(); });
      }
    };
    const onUp = () => {
      if (!drag) return;
      const h = drag.h;
      drag = null;
      grip.classList.remove('dragging');
      if (document.body?.classList) document.body.classList.remove('studio-resizing-chart');
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      window.removeEventListener('pointercancel', onUp);
      if (h) saveChartSize(h);
      applyStudioChartSize();
      resizeStudioAfterFullscreen();
    };
    grip.addEventListener('pointerdown', (e) => {
      if (e.button !== undefined && e.button !== 0) return;
      const body = studioChartBody();
      if (!body || isStudioFullscreen()) return;
      e.preventDefault();
      drag = { startY: e.clientY, startH: body.getBoundingClientRect().height, body, h: null };
      grip.classList.add('dragging');
      if (document.body?.classList) document.body.classList.add('studio-resizing-chart');
      window.addEventListener('pointermove', onMove);
      window.addEventListener('pointerup', onUp);
      window.addEventListener('pointercancel', onUp);
    });
    grip.addEventListener('dblclick', () => {
      saveChartSize(null);
      applyStudioChartSize();
    });
  }

  // Fit follows the window and the panes (adding RSI, a pane, the Studio tab shown); resizing to the same height
  // does nothing, so this does not loop.
  function watchStudioChartSize() {
    if (window._studioChartSizeWatched) return;
    window._studioChartSizeWatched = true;
    let frame = 0;
    const later = () => {
      if (frame) return;
      frame = requestAnimationFrame(() => { frame = 0; if (readChartSize() === 'fit') applyStudioChartSize(); });
    };
    if (typeof window.addEventListener === 'function') window.addEventListener('resize', later);
    const root = studioRoot();
    if (root && typeof ResizeObserver === 'function') {
      try { new ResizeObserver(later).observe(root); } catch (e) {}
    }
  }

  function syncFullscreenButtons(on) {
    const top = document.getElementById('btn-studio-fullscreen');
    if (top && top.classList) top.classList.toggle('active', on);
    const inChart = document.getElementById('btn-studio-chart-fullscreen');
    if (inChart) {
      if (inChart.classList) inChart.classList.toggle('active', on);
      inChart.textContent = on ? '✕ Exit fullscreen' : '⛶ Fullscreen';
      inChart.title = on
        ? 'Leave fullscreen (Esc)'
        : 'Fullscreen: the Studio fills the screen, its controls on top, the chart and its panes below (Esc to leave)';
    }
  }

  function setStudioFullscreenLayout(root, on) {
    root.classList.toggle('studio-fullscreen-active', on);
    if (document.body?.classList) document.body.classList.toggle('studio-has-fullscreen', on);
    syncFullscreenButtons(on);
    if (!on) applyStudioChartSize();
    resizeStudioAfterFullscreen();
    setTimeout(resizeStudioAfterFullscreen, 80);
  }

  function resizeStudioAfterFullscreen() {
    if (window.studioMainChartInstance && typeof window.studioMainChartInstance.resize === 'function') {
      window.studioMainChartInstance.resize();
    }
    if (window.studioOscChartInstance && typeof window.studioOscChartInstance.resize === 'function') {
      window.studioOscChartInstance.resize();
    }
    if (window.DrawingEngine && typeof window.DrawingEngine.resize === 'function') {
      window.DrawingEngine.resize();
    }
  }

  function toggleStudioFullscreen() {
    const root = studioRoot();
    if (!root) return false;
    const on = !isStudioFullscreen();
    setStudioFullscreenLayout(root, on);

    const page = document.documentElement;
    if (on) {
      // The layout above works without browser fullscreen too (a browser may refuse it)
      if (!document.fullscreenElement && page && typeof page.requestFullscreen === 'function') {
        try {
          studioFsRequested = true;
          const p = page.requestFullscreen();
          if (p && typeof p.catch === 'function') p.catch(() => { studioFsRequested = false; });
        } catch (e) {
          studioFsRequested = false;
        }
      }
    } else if (studioFsRequested) {
      studioFsRequested = false;
      if (document.fullscreenElement && typeof document.exitFullscreen === 'function') {
        try {
          const p = document.exitFullscreen();
          if (p && typeof p.catch === 'function') p.catch(() => {});
        } catch (e) {}
      }
    }
    return on;
  }
  window.toggleStudioFullscreen = toggleStudioFullscreen;

  // =========================================================================
  // 7. DOM INJECTION & EVENT WIRING
  // =========================================================================

  function injectStudioProButtons() {
    const container = document.querySelector('#tab-studio .forecast-actions');
    if (!container) return;

    const specs = [
      { id: 'btn-studio-replay', text: '⏪ Replay', title: 'Toggle Bar Replay Mode' },
      { id: 'btn-studio-compare', text: '⊕ Compare', title: 'Overlay & Correlate Other Assets' },
      { id: 'btn-studio-journal-markers', text: '📍 Trades', title: 'Toggle On-Chart Trade Journal Markers' },
      { id: 'btn-studio-snapshot', text: '📷 PNG', title: 'Export Chart Snapshot as PNG' },
      { id: 'btn-studio-fullscreen', text: '⛶', title: 'Toggle Studio Chart Fullscreen' },
    ];

    specs.forEach((sp) => {
      if (document.getElementById(sp.id)) return;
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.id = sp.id;
      btn.className = 'btn btn-outline btn-sm studio-pro-action-btn';
      btn.textContent = sp.text;
      btn.title = sp.title;
      container.appendChild(btn);
    });

    const btnReplay = document.getElementById('btn-studio-replay');
    if (btnReplay && !btnReplay._bound) {
      btnReplay._bound = true;
      btnReplay.addEventListener('click', toggleStudioReplay);
    }

    const btnCompare = document.getElementById('btn-studio-compare');
    if (btnCompare && !btnCompare._bound) {
      btnCompare._bound = true;
      btnCompare.addEventListener('click', (e) => {
        if (typeof e.stopPropagation === 'function') e.stopPropagation();
        setComparePopoverOpen(!CompareState.popoverOpen);
      });
    }

    const btnMarkers = document.getElementById('btn-studio-journal-markers');
    if (btnMarkers && !btnMarkers._bound) {
      btnMarkers._bound = true;
      btnMarkers.classList.toggle('active', !!window.StudioState?.showJournalMarkers);
      btnMarkers.addEventListener('click', toggleJournalMarkers);
    }

    const btnSnap = document.getElementById('btn-studio-snapshot');
    if (btnSnap && !btnSnap._bound) {
      btnSnap._bound = true;
      btnSnap.addEventListener('click', exportStudioSnapshotPng);
    }

    const btnFs = document.getElementById('btn-studio-fullscreen');
    if (btnFs && !btnFs._bound) {
      btnFs._bound = true;
      btnFs.addEventListener('click', toggleStudioFullscreen);
    }

    // The chart header's own Fit and Fullscreen buttons (in the page, index.html)
    const btnChartFs = document.getElementById('btn-studio-chart-fullscreen');
    if (btnChartFs && !btnChartFs._bound) {
      btnChartFs._bound = true;
      btnChartFs.addEventListener('click', toggleStudioFullscreen);
    }
    const btnFit = document.getElementById('btn-studio-chart-fit');
    if (btnFit && !btnFit._bound) {
      btnFit._bound = true;
      btnFit.addEventListener('click', toggleStudioChartFit);
    }
    bindChartResizeGrip();
  }

  function wrapLoadStudioData() {
    if (typeof window.loadStudioData !== 'function' || window.loadStudioData._replayCompareWrapped) return;
    const origLoad = window.loadStudioData;
    const wrapped = async function (assetId, horizon, force) {
      const targetAsset = assetId || window.StudioState?.selectedAsset || 'BTC';
      const targetHz = horizon || window.StudioState?.horizon || '1y';
      const promises = [origLoad.apply(this, arguments)];

      if (window.StudioState?.showJournalMarkers) {
        promises.push(fetchJournalMarkersForAsset(targetAsset));
      }
      const res = await promises[0];
      if (promises.length > 1) {
        await promises[1];
      }

      if (CompareState.selectedAssets.size > 0) {
        refreshActiveCompareOverlays();
      }
      if (CompareState.popoverOpen) {
        renderComparePopoverList();
      }
      updateCompareButtonBadge();
      if (ReplayState.active) {
        updateReplayUI();
      }

      if (window.StudioState?.showJournalMarkers &&
          String(window.StudioState.selectedAsset).toUpperCase() === String(targetAsset).toUpperCase() &&
          String(window.StudioState.horizon) === String(targetHz) &&
          typeof window.triggerStudioReRender === 'function') {
        window.triggerStudioReRender();
      }
      return res;
    };
    wrapped._replayCompareWrapped = true;
    window.loadStudioData = wrapped;
  }

  function initStudioReplayCompare() {
    if (window._studioReplayCompareInitialized) return;
    window._studioReplayCompareInitialized = true;

    injectStudioProButtons();
    ensureReplayBarMounted();
    ensureComparePopoverMounted();
    attachReplayCanvasPicker();
    wrapLoadStudioData();

    if (!window._studioReplayCompareDocListeners) {
      window._studioReplayCompareDocListeners = true;

      document.addEventListener('click', (e) => {
        if (!CompareState.popoverOpen) return;
        const pop = document.getElementById('studio-compare-popover');
        const btn = document.getElementById('btn-studio-compare');
        const target = e.target;
        if (pop && !pop.contains(target) && (!btn || !btn.contains(target))) {
          setComparePopoverOpen(false);
        }
      });

      document.addEventListener('keydown', (e) => {
        if (e.key !== 'Escape') return;
        if (CompareState.popoverOpen) {
          setComparePopoverOpen(false);
        }
        // Browser fullscreen takes Esc itself (fullscreenchange below); this one is for the layout alone
        if (isStudioFullscreen() && !document.fullscreenElement) {
          toggleStudioFullscreen();
        }
      });

      document.addEventListener('fullscreenchange', () => {
        const root = studioRoot();
        if (root && !document.fullscreenElement && studioFsRequested && isStudioFullscreen()) {
          // Esc (or the browser's own exit) left browser fullscreen: leave the layout with it
          studioFsRequested = false;
          setStudioFullscreenLayout(root, false);
        } else if (root && isStudioFullscreen()) {
          resizeStudioAfterFullscreen();
          setTimeout(resizeStudioAfterFullscreen, 80);
        }
      });
    }

    applyStudioChartSize();
    watchStudioChartSize();

    if (window.StudioState?.showJournalMarkers) {
      fetchJournalMarkersForAsset(window.StudioState.selectedAsset).then(() => {
        if (window.StudioState?.data && typeof window.triggerStudioReRender === 'function') {
          window.triggerStudioReRender();
        }
      });
    }
  }
  window.initStudioReplayCompare = initStudioReplayCompare;

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initStudioReplayCompare);
  } else {
    initStudioReplayCompare();
  }
})(window);
