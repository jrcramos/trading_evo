/**
 * OmniKNN™ Trading Prediction Hub — Master Client Application
 * Handles state, API communication, tab switching, and orchestration.
 */

// --- Security & API Key Interceptor ---
const _origFetch = window.fetch;
window.fetch = async function(resource, init = {}) {
  try {
    const url = typeof resource === 'string' ? resource : (resource?.url || '');
    // Only this hub's own API gets the key: a third-party URL that merely contains "/api/" (Binance's public REST
    // paths do) must never receive it.
    let sameOrigin = false;
    try { sameOrigin = new URL(url, window.location.href).origin === window.location.origin; } catch (e) { sameOrigin = false; }
    if (sameOrigin && url.includes('/api/')) {
      init = init || {};
      const key = HubState.apiKey || localStorage.getItem('omniknn_api_key');
      if (key) {
        if (!init.headers) {
          init.headers = { 'X-API-Key': key };
        } else if (init.headers instanceof Headers) {
          if (!init.headers.has('X-API-Key')) init.headers.set('X-API-Key', key);
        } else if (Array.isArray(init.headers)) {
          if (!init.headers.some(([k]) => k.toLowerCase() === 'x-api-key')) {
            init.headers.push(['X-API-Key', key]);
          }
        } else if (typeof init.headers === 'object') {
          if (!init.headers['X-API-Key'] && !init.headers['x-api-key']) {
            init.headers['X-API-Key'] = key;
          }
        }
      }
    }
  } catch (e) {
    console.warn('Error in fetch auth interceptor:', e);
  }
  return _origFetch.apply(window, [resource, init]);
};

// State Object
const HubState = {
  assets: [],
  signalsCache: {},
  activeTab: 'tab-dashboard',
  selectedAsset: 'BTC',
  selectedScenario: 1,
  selectedTargetAssets: new Set(),
  _targetUserManuallyChanged: false,
  activeHorizon: 'forecast',
  settings: {},
  activeFilter: 'all',
  activeOverlays: new Set(),
  apiKey: localStorage.getItem('omniknn_api_key') || '',
};
window.HubState = HubState;

// Available Themes (14 distinct institutional themes)
const THEMES = [
  { id: 'cyberpunk-neon', name: 'Cyberpunk Neon', icon: '⚡', swatches: ['#38bdf8', '#c084fc', '#06090e'] },
  { id: 'studio-white', name: 'Studio White', icon: '☀️', swatches: ['#ffffff', '#0284c7', '#0f172a'] },
  { id: 'qled-pure-black', name: 'QLED Quantum', icon: '🌌', swatches: ['#000000', '#00f0ff', '#ff007f'] },
  { id: 'tokyo-synthwave', name: 'Tokyo Synthwave', icon: '🌆', swatches: ['#ec4899', '#06b6d4', '#090614'] },
  { id: 'matrix-terminal', name: 'Matrix Terminal', icon: '💻', swatches: ['#10b981', '#34d399', '#030804'] },
  { id: 'deep-space-nebula', name: 'Deep Space', icon: '🪐', swatches: ['#a855f7', '#3b82f6', '#050512'] },
  { id: 'solar-flare', name: 'Solar Flare', icon: '🔥', swatches: ['#f97316', '#ef4444', '#0e0704'] },
  { id: 'nordic-frost', name: 'Nordic Frost', icon: '❄️', swatches: ['#67e8f9', '#38bdf8', '#050c14'] },
  { id: 'emerald-oasis', name: 'Emerald Oasis', icon: '🌿', swatches: ['#22c55e', '#10b981', '#030c08'] },
  { id: 'blood-moon', name: 'Blood Moon', icon: '🌑', swatches: ['#ef4444', '#f43f5e', '#0c0406'] },
  { id: 'dracula-royale', name: 'Dracula Royale', icon: '🧛', swatches: ['#bd93f9', '#8be9fd', '#10121a'] },
  { id: 'luxury-gold', name: 'Luxury Gold', icon: '👑', swatches: ['#fbbf24', '#f59e0b', '#090703'] },
  { id: 'monochrome-stealth', name: 'Carbon Stealth', icon: '🕶️', swatches: ['#ffffff', '#94a3b8', '#0a0a0a'] },
  { id: 'abyssal-ocean', name: 'Abyssal Ocean', icon: '🌊', swatches: ['#2dd4bf', '#0284c7', '#020912'] }
];

// Expose themes to window for direct access
window.THEMES = THEMES;
window.setTheme = setTheme;
window.initTheme = initTheme;

// --- Authentication & API Key Management ---
async function initAuth() {
  const savedKey = localStorage.getItem('omniknn_api_key');
  if (savedKey) {
    HubState.apiKey = savedKey;
  }
  // Always sync with loopback token endpoint on localhost so a regenerated key never leaves localStorage stale
  try {
    const res = await _origFetch('/api/auth/token', { signal: AbortSignal.timeout ? AbortSignal.timeout(3000) : undefined });
    if (res.ok) {
      const data = await res.json();
      if (data.api_key) {
        HubState.apiKey = data.api_key;
        localStorage.setItem('omniknn_api_key', data.api_key);
      }
    }
  } catch (err) {
    if (!savedKey) console.warn('Could not auto-fetch local API key:', err);
  }

  const keyInput = document.getElementById('cfg-api-key');
  if (keyInput && HubState.apiKey) {
    keyInput.value = HubState.apiKey;
  }
}

// --- Initialization ---
async function bootstrapApp() {
  if (window._hubAppInitialized) return;
  window._hubAppInitialized = true;

  // 1. Immediately initialize DOM UI components (themes, tabs, clocks, controls) so UI renders instantly (0ms)
  initTheme();
  initLiveClock();
  initTabs();
  initEventListeners();
  initTargetAssetPicker();
  initHorizonToolbars();
  initLivePriceBoard();
  initJobTracker();
  initReadingsNotice();
  initStudio();
  initPerformanceControls();
  initPortfolioControls();

  // 2. Fetch data in parallel without blocking the UI rendering
  initAuth();
  loadSettings();
  loadAssetsMatrix();
  loadJournal();
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', bootstrapApp);
} else {
  bootstrapApp();
}

// --- Theme Selector Management ---
function initTheme() {
  renderThemeDropdown();
  const savedTheme = localStorage.getItem('omniknn_theme') || localStorage.getItem('ideiahub_theme') || 'cyberpunk-neon';
  setTheme(savedTheme, false);

  const btnToggle = document.getElementById('btnThemeToggle');
  const menu = document.getElementById('themeDropdownMenu');
  const wrapper = document.getElementById('themeSelectorWrapper');

  if (btnToggle && menu && !btnToggle._themeBound) {
    btnToggle._themeBound = true;
    btnToggle.addEventListener('click', (e) => {
      e.stopPropagation();
      const isOpen = menu.classList.toggle('open');
      if (wrapper) wrapper.classList.toggle('open', isOpen);
    });

    document.addEventListener('click', (e) => {
      if (wrapper && !wrapper.contains(e.target)) {
        menu.classList.remove('open');
        wrapper.classList.remove('open');
      }
    });

    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && menu.classList.contains('open')) {
        menu.classList.remove('open');
        if (wrapper) wrapper.classList.remove('open');
      }
    });
  }
}

function renderThemeDropdown() {
  const menu = document.getElementById('themeDropdownMenu');
  if (!menu) return;
  menu.innerHTML = THEMES.map(t => `
    <button class="theme-item" data-theme-id="${t.id}" title="${t.name}">
      <div class="theme-item-left">
        <span>${t.icon}</span>
        <span>${t.name}</span>
      </div>
      <div class="theme-swatches">
        ${t.swatches.map(color => `<span class="swatch" style="background: ${color};"></span>`).join('')}
      </div>
    </button>
  `).join('');

  menu.querySelectorAll('.theme-item').forEach(btn => {
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      const themeId = btn.dataset.themeId;
      setTheme(themeId, true);
      menu.classList.remove('open');
      const wrapper = document.getElementById('themeSelectorWrapper');
      if (wrapper) wrapper.classList.remove('open');
    });
  });
}

function setTheme(themeId, notify = false) {
  const found = THEMES.find(t => t.id === themeId) || THEMES[0];
  document.documentElement.setAttribute('data-theme', found.id);
  localStorage.setItem('omniknn_theme', found.id);

  const iconEl = document.getElementById('themeCurrentIcon');
  const nameEl = document.getElementById('themeCurrentName');
  if (iconEl) iconEl.textContent = found.icon;
  if (nameEl) nameEl.textContent = found.name;

  const menu = document.getElementById('themeDropdownMenu');
  if (menu) {
    menu.querySelectorAll('.theme-item').forEach(item => {
      item.classList.toggle('active', item.dataset.themeId === found.id);
    });
  }

  if (typeof updateChartsTheme === 'function') {
    updateChartsTheme(found.id);
  }

  if (notify && typeof showToast === 'function') {
    showToast(`Theme switched to ${found.name}`, 'info');
  }
}


// --- UTC Live Clock & NYSE Market Session Countdown ---
const NYSE_TIMEZONE = 'America/New_York';
const NYSE_HOLIDAYS = new Set([
  // 2025
  '2025-01-01', '2025-01-20', '2025-02-17', '2025-04-18', '2025-05-26',
  '2025-06-19', '2025-07-04', '2025-09-01', '2025-11-27', '2025-12-25',
  // 2026 (matches core/horizon.py)
  '2026-01-01', '2026-01-19', '2026-02-16', '2026-04-03', '2026-05-25',
  '2026-06-19', '2026-07-03', '2026-09-07', '2026-11-26', '2026-12-25',
  // 2027 (matches core/horizon.py)
  '2027-01-01', '2027-01-18', '2027-02-15', '2027-03-26', '2027-05-31',
  '2027-06-18', '2027-07-05', '2027-09-06', '2027-11-25', '2027-12-24',
  // 2028
  '2028-01-17', '2028-02-21', '2028-04-14', '2028-05-29', '2028-06-19',
  '2028-07-04', '2028-09-04', '2028-11-23', '2028-12-25',
]);
const NYSE_EARLY_CLOSES = new Set([
  '2025-07-03', '2025-11-28', '2025-12-24',
  '2026-11-27', '2026-12-24',
  '2027-11-26',
]);

let _temporalPolyfillPromise = null;
async function ensureTemporalApi() {
  if (typeof Temporal !== 'undefined') return true;
  if (!_temporalPolyfillPromise) {
    _temporalPolyfillPromise = (async () => {
      try {
        const module = await import('https://esm.sh/temporal-polyfill');
        globalThis.Temporal = module.Temporal;
        Date.prototype.toTemporalInstant = module.toTemporalInstant;
        return true;
      } catch (err) {
        console.warn('Temporal polyfill unavailable, using Intl fallback:', err);
        return false;
      }
    })();
  }
  return _temporalPolyfillPromise;
}

function resolveNyseZonedTime(dateStr, timeStr) {
  const inputStr = `${dateStr}T${timeStr}[${NYSE_TIMEZONE}]`;
  let hasDstConflict = false;
  try {
    Temporal.ZonedDateTime.from(inputStr, { disambiguation: 'reject' });
  } catch (e) {
    if (e instanceof RangeError) {
      hasDstConflict = true;
    }
  }
  const resolved = Temporal.PlainDate.from(dateStr)
    .toPlainDateTime(timeStr)
    .toZonedDateTime(NYSE_TIMEZONE, { disambiguation: 'compatible' });
  return { zdt: resolved, hasDstConflict };
}

function isNyseTradingDay(plainDate) {
  const dow = plainDate.dayOfWeek; // 1 = Monday .. 7 = Sunday
  return dow >= 1 && dow <= 5 && !NYSE_HOLIDAYS.has(plainDate.toString());
}

function getNextNyseTradingDate(fromPlainDate) {
  let cursor = fromPlainDate.add({ days: 1 });
  for (let i = 0; i < 10; i++) {
    if (isNyseTradingDay(cursor)) return cursor;
    cursor = cursor.add({ days: 1 });
  }
  return cursor;
}

function getNyseMarketStatus() {
  if (typeof Temporal !== 'undefined') {
    const nowNy = Temporal.Now.zonedDateTimeISO(NYSE_TIMEZONE);
    const todayDate = nowNy.toPlainDate();
    const todayStr = todayDate.toString();
    const tradingToday = isNyseTradingDay(todayDate);

    let isOpen = false;
    let pillClass = 'is-closed';
    let stateLabel = 'NYSE CLOSED';
    let sessionTag = '';
    let countdownPrefix = 'Opens in';
    let targetBell = null;
    let elapsedText = '';

    if (tradingToday) {
      const preOpen = resolveNyseZonedTime(todayStr, '04:00:00').zdt;
      const openBell = resolveNyseZonedTime(todayStr, '09:30:00').zdt;
      const closeTimeStr = NYSE_EARLY_CLOSES.has(todayStr) ? '13:00:00' : '16:00:00';
      const closeBell = resolveNyseZonedTime(todayStr, closeTimeStr).zdt;
      const afterClose = resolveNyseZonedTime(todayStr, '20:00:00').zdt;

      const untilOpen = nowNy.until(openBell);
      const untilClose = nowNy.until(closeBell);

      if (untilOpen.sign > 0) {
        isOpen = false;
        targetBell = openBell;
        countdownPrefix = 'Opens in';
        if (nowNy.until(preOpen).sign <= 0) {
          sessionTag = 'PRE-MKT';
          pillClass = 'is-extended';
        }
      } else if (untilClose.sign > 0) {
        isOpen = true;
        pillClass = 'is-open';
        stateLabel = 'NYSE OPEN';
        sessionTag = NYSE_EARLY_CLOSES.has(todayStr) ? 'EARLY 1PM' : '';
        targetBell = closeBell;
        countdownPrefix = 'Closes in';
        const timeActive = nowNy.since(openBell, { largestUnit: 'hour', smallestUnit: 'minute' });
        elapsedText = `Open for ${timeActive.toLocaleString('en-US', { style: 'narrow' })}`;
      } else {
        isOpen = false;
        const nextTradingDate = getNextNyseTradingDate(todayDate);
        targetBell = resolveNyseZonedTime(nextTradingDate.toString(), '09:30:00').zdt;
        countdownPrefix = 'Opens in';
        if (nowNy.until(afterClose).sign > 0) {
          sessionTag = 'AFTER-HRS';
          pillClass = 'is-extended';
        }
      }
    } else {
      const nextTradingDate = getNextNyseTradingDate(todayDate);
      targetBell = resolveNyseZonedTime(nextTradingDate.toString(), '09:30:00').zdt;
      countdownPrefix = 'Opens in';
      sessionTag = NYSE_HOLIDAYS.has(todayStr) ? 'HOLIDAY' : 'WKND';
    }

    const timeRemaining = nowNy.until(targetBell, { largestUnit: 'day', smallestUnit: 'second' });
    const countdownDisplay = timeRemaining.toLocaleString('en-US', { style: 'narrow' });
    const countdownIso = timeRemaining.toString();
    const nyClockDisplay = `${nowNy.toLocaleString('en-US', { hour: 'numeric', minute: '2-digit' })} ET`;

    const userTz = Temporal.Now.timeZoneId();
    const targetInUserTz = targetBell.withTimeZone(userTz);
    const localBellStr = targetInUserTz.toLocaleString('en-US', {
      weekday: 'short',
      hour: 'numeric',
      minute: '2-digit',
    });
    const nyBellStr = targetBell.toLocaleString('en-US', {
      weekday: 'short',
      hour: 'numeric',
      minute: '2-digit',
    });

    const tooltipParts = [
      `New York Stock Exchange (${stateLabel}${sessionTag ? ` • ${sessionTag}` : ''})`,
      `Regular Hours: Mon–Fri 9:30 AM – 4:00 PM ET`,
      `${isOpen ? 'Closes' : 'Next Open'}: ${nyBellStr} ET (${localBellStr} your local time — ${userTz})`,
      `Current NY Time: ${nowNy.toLocaleString('en-US', { weekday: 'short', hour: 'numeric', minute: '2-digit', second: '2-digit' })} ET`,
    ];
    if (elapsedText) tooltipParts.splice(2, 0, elapsedText);

    return {
      isOpen,
      pillClass,
      stateLabel,
      sessionTag,
      countdownPrefix,
      countdownDisplay,
      countdownIso,
      nyClockDisplay,
      tooltip: tooltipParts.join(' | '),
    };
  }

  // Lightweight synchronous fallback while temporal-polyfill is loading
  const now = new Date();
  const nyParts = new Intl.DateTimeFormat('en-US', {
    timeZone: NYSE_TIMEZONE,
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    weekday: 'short',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hour12: false,
  }).formatToParts(now);
  const map = {};
  nyParts.forEach(p => { map[p.type] = p.value; });
  const dateStr = `${map.year}-${map.month}-${map.day}`;
  const hr = Number(map.hour) % 24;
  const min = Number(map.minute);
  const sec = Number(map.second);
  const minsOfDay = hr * 60 + min;
  const isWknd = map.weekday === 'Sat' || map.weekday === 'Sun';
  const isHol = NYSE_HOLIDAYS.has(dateStr);
  const closeMins = NYSE_EARLY_CLOSES.has(dateStr) ? 13 * 60 : 16 * 60;
  const isOpen = !isWknd && !isHol && minsOfDay >= 9 * 60 + 30 && minsOfDay < closeMins;
  const nyClockDisplay = new Intl.DateTimeFormat('en-US', {
    timeZone: NYSE_TIMEZONE,
    hour: 'numeric',
    minute: '2-digit',
  }).format(now) + ' ET';

  let diffSec = 0;
  if (isOpen) {
    diffSec = Math.max(0, closeMins * 60 - (minsOfDay * 60 + sec));
  } else if (!isWknd && !isHol && minsOfDay < 9 * 60 + 30) {
    diffSec = Math.max(0, (9 * 60 + 30) * 60 - (minsOfDay * 60 + sec));
  } else {
    let daysAhead = 1;
    if (map.weekday === 'Fri') daysAhead = 3;
    else if (map.weekday === 'Sat') daysAhead = 2;
    diffSec = Math.max(0, daysAhead * 86400 + (9 * 60 + 30) * 60 - (minsOfDay * 60 + sec));
  }
  const d = Math.floor(diffSec / 86400);
  const h = Math.floor((diffSec % 86400) / 3600);
  const m = Math.floor((diffSec % 3600) / 60);
  const s = diffSec % 60;
  const countdownDisplay = d > 0 ? `${d}d ${h}h ${m}m ${s}s` : `${h}h ${m}m ${s}s`;

  return {
    isOpen,
    pillClass: isOpen ? 'is-open' : 'is-closed',
    stateLabel: isOpen ? 'NYSE OPEN' : 'NYSE CLOSED',
    sessionTag: isHol ? 'HOLIDAY' : (isWknd ? 'WKND' : ''),
    countdownPrefix: isOpen ? 'Closes in' : 'Opens in',
    countdownDisplay,
    countdownIso: `PT${diffSec}S`,
    nyClockDisplay,
    tooltip: `NYSE Regular Hours: Mon–Fri 9:30 AM – 4:00 PM ET | Current NY Time: ${nyClockDisplay}`,
  };
}
window.getNyseMarketStatus = getNyseMarketStatus;

function initLiveClock() {
  const clockEl = document.getElementById('live-utc-clock');
  const nysePillEl = document.getElementById('nyse-status-pill');
  const nyseStateEl = document.getElementById('nyse-state-label');
  const nyseTagEl = document.getElementById('nyse-session-tag');
  const nysePrefixEl = document.getElementById('nyse-countdown-prefix');
  const nyseTimeEl = document.getElementById('nyse-countdown-time');
  const nyseEtEl = document.getElementById('nyse-et-clock');

  function updateTime() {
    const now = new Date();
    const utcStr = now.toISOString().substring(11, 19) + ' UTC';
    if (clockEl) clockEl.textContent = utcStr;

    if (nysePillEl) {
      try {
        const st = getNyseMarketStatus();
        nysePillEl.className = `nyse-status-pill ${st.pillClass}`;
        nysePillEl.title = st.tooltip;
        if (nyseStateEl) nyseStateEl.textContent = st.stateLabel;
        if (nyseTagEl) {
          if (st.sessionTag) {
            nyseTagEl.textContent = st.sessionTag;
            nyseTagEl.style.display = 'inline-block';
          } else {
            nyseTagEl.textContent = '';
            nyseTagEl.style.display = 'none';
          }
        }
        if (nysePrefixEl) nysePrefixEl.textContent = st.countdownPrefix;
        if (nyseTimeEl) {
          nyseTimeEl.textContent = st.countdownDisplay;
          nyseTimeEl.setAttribute('datetime', st.countdownIso);
        }
        if (nyseEtEl) nyseEtEl.textContent = st.nyClockDisplay;
      } catch (err) {
        console.warn('Error updating NYSE status clock:', err);
      }
    }
  }

  updateTime();
  ensureTemporalApi().then(() => updateTime());
  setInterval(updateTime, 1000);
}

// --- Tabs Management ---
function initTabs() {
  const tabs = document.querySelectorAll('.nav-tab');
  tabs.forEach(tab => {
    tab.addEventListener('click', () => {
      const targetId = tab.getAttribute('data-tab');
      switchTab(targetId);
    });
  });
}

function switchTab(targetId) {
  HubState.activeTab = targetId;

  document.querySelectorAll('.nav-tab').forEach(t => {
    t.classList.toggle('active', t.getAttribute('data-tab') === targetId);
  });

  document.querySelectorAll('.tab-pane').forEach(p => {
    p.classList.toggle('active', p.id === targetId);
  });

  // Refresh charts if entering tab
  if (targetId === 'tab-forecast') {
    loadForecast(HubState.selectedAsset);
  } else if (targetId === 'tab-studio') {
    if (typeof loadStudioData === 'function') {
      const ast = StudioState ? StudioState.selectedAsset : HubState.selectedAsset;
      const hz = StudioState ? StudioState.horizon : '1y';
      loadStudioData(ast, hz);
    }
  } else if (targetId === 'tab-backtest') {
    const selBt = document.getElementById('bt-asset-select');
    if (selBt) loadCachedBacktest(selBt.value);
  } else if (targetId === 'tab-journal') {
    loadJournal();
  } else if (targetId === 'tab-performance') {
    loadPerformanceDashboard();
  } else if (targetId === 'tab-portfolio') {
    loadPortfolioBrain();
  }
}

// --- Scenario Synchronization & Target State Coordination ---
function syncScenarioSelectors(scenario) {
  const scNum = parseInt(scenario) === 2 ? 2 : 1;   // only two modes: 1 = today's prediction, 2 = full reset
  HubState.selectedScenario = scNum;

  const globalSel = document.getElementById('global-scenario-select');
  if (globalSel && parseInt(globalSel.value) !== scNum) {
    globalSel.value = String(scNum);
  }

  const fcSel = document.getElementById('forecast-scenario-select');
  if (fcSel && parseInt(fcSel.value) !== scNum) {
    fcSel.value = String(scNum);
  }

  const refreshLabel = document.getElementById('btn-refresh-forecast-label');
  const refreshBtn = document.getElementById('btn-refresh-forecast');

  if (scNum === 1) {
    if (refreshLabel) refreshLabel.textContent = "Today's Prediction";
    if (refreshBtn) refreshBtn.title = "Execute Scenario 1: today's prediction with the newest data and the current volatility regime";
  } else {
    if (refreshLabel) refreshLabel.textContent = 'Full Reset';
    if (refreshBtn) refreshBtn.title = 'Execute Scenario 2: full reset - rebuild the 63-model ensemble, recalibrate, backtest, then predict';
  }

  updateRunButtonState();
}

// --- Target Assets Scope Selector Logic ---
function initTargetAssetPicker() {
  const btnToggle = document.getElementById('btn-target-picker');
  const dropdown = document.getElementById('targetPickerDropdown');
  const wrapper = document.getElementById('targetPickerWrapper');
  const btnDone = document.getElementById('btn-target-confirm');

  if (btnToggle && dropdown && !btnToggle._targetPickerBound) {
    btnToggle._targetPickerBound = true;

    btnToggle.addEventListener('click', (e) => {
      e.stopPropagation();
      const isVisible = dropdown.style.display !== 'none';
      if (isVisible) {
        closeTargetDropdown();
      } else {
        openTargetDropdown();
      }
    });

    if (dropdown) {
      dropdown.addEventListener('click', (e) => {
        e.stopPropagation();
      });
    }

    if (btnDone) {
      btnDone.addEventListener('click', (e) => {
        e.stopPropagation();
        closeTargetDropdown();
      });
    }

    document.addEventListener('click', (e) => {
      if (wrapper && !wrapper.contains(e.target)) {
        closeTargetDropdown();
      }
    });

    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        closeTargetDropdown();
      }
    });
  }

  // Presets
  const btnAll = document.getElementById('preset-all');
  if (btnAll) {
    btnAll.addEventListener('click', (e) => {
      e.stopPropagation();
      selectAllTargets();
    });
  }

  const btnTrading = document.getElementById('preset-trading');
  if (btnTrading) {
    btnTrading.addEventListener('click', (e) => {
      e.stopPropagation();
      selectTradedTargets();
    });
  }

  const btnCrypto = document.getElementById('preset-crypto');
  if (btnCrypto) {
    btnCrypto.addEventListener('click', (e) => {
      e.stopPropagation();
      selectCategoryTargets(['crypto', 'cryptocurrency'], ['BTC', 'ETH', 'SOL']);
    });
  }

  const btnEquities = document.getElementById('preset-equities');
  if (btnEquities) {
    btnEquities.addEventListener('click', (e) => {
      e.stopPropagation();
      selectCategoryTargets(['equity', 'equities', 'index', 'etf'], ['NVDA', 'SP500', 'BRK_B', 'GOOGL']);
    });
  }

  const btnActive = document.getElementById('preset-active');
  if (btnActive) {
    btnActive.addEventListener('click', (e) => {
      e.stopPropagation();
      selectSingleTarget(HubState.selectedAsset || 'BTC');
    });
  }

  const btnClear = document.getElementById('preset-clear');
  if (btnClear) {
    btnClear.addEventListener('click', (e) => {
      e.stopPropagation();
      clearAllTargets();
    });
  }
}

function openTargetDropdown() {
  const dropdown = document.getElementById('targetPickerDropdown');
  const btnToggle = document.getElementById('btn-target-picker');
  if (dropdown) dropdown.style.display = 'flex';
  if (btnToggle) btnToggle.classList.add('open');
}

function closeTargetDropdown() {
  const dropdown = document.getElementById('targetPickerDropdown');
  const btnToggle = document.getElementById('btn-target-picker');
  if (dropdown) dropdown.style.display = 'none';
  if (btnToggle) btnToggle.classList.remove('open');
}

function isWeekendDay(date = new Date()) {
  const day = date.getDay(); // 0 = Sunday, 6 = Saturday
  return day === 0 || day === 6;
}

function isCryptoAsset(asset) {
  if (!asset) return false;
  const cat = (asset.category || '').toLowerCase();
  const id = (asset.id || '').toUpperCase();
  const knownCrypto = ['BTC', 'ETH', 'SOL', 'XRP', 'DOGE', 'ADA', 'AVAX', 'BNB', 'LINK', 'DOT'];
  return cat.includes('crypto') || knownCrypto.includes(id);
}

function getCryptoAssets() {
  const matched = HubState.assets.filter(a => isCryptoAsset(a));
  if (matched.length > 0) return matched;
  return HubState.assets.filter(a => ['BTC', 'ETH', 'SOL'].includes(a.id.toUpperCase()));
}

// Settings 'Trading' (2026-11-23): the assets the user trades (asset.traded from /api/assets). The run target defaults to them, like
// the scheduled daily run; an older hub without the flag counts every asset as traded.
function getTradedAssets() {
  return HubState.assets.filter(a => a.traded !== false);
}

function isTradedSelection() {
  const traded = getTradedAssets();
  return traded.length > 0 && traded.length < HubState.assets.length
    && HubState.selectedTargetAssets.size === traded.length && traded.every(a => HubState.selectedTargetAssets.has(a.id));
}

function applyScheduleAwareDefaultTargets() {
  HubState.selectedTargetAssets.clear();
  const isWeekend = isWeekendDay();
  const traded = new Set(getTradedAssets().map(a => a.id));
  if (isWeekend) {
    // Weekend default: traditional markets are closed, run only the traded 24/7 crypto
    getCryptoAssets().filter(a => traded.has(a.id)).forEach(a => HubState.selectedTargetAssets.add(a.id));
  } else {
    // Weekday default: the assets ticked under Settings 'Trading'
    traded.forEach(id => HubState.selectedTargetAssets.add(id));
  }
}

function selectTradedTargets() {
  HubState._targetUserManuallyChanged = true;
  HubState.selectedTargetAssets.clear();
  getTradedAssets().forEach(a => HubState.selectedTargetAssets.add(a.id));
  syncTargetSelectorUI();
}

// Called after Settings is saved: the Trading ticks reach the main page without a reload.
function applyTradedFromSettings(tradedIds) {
  if (!Array.isArray(tradedIds)) return;
  const on = new Set(tradedIds.map(t => String(t).toUpperCase()));
  HubState.assets.forEach(a => { a.traded = on.has(String(a.id).toUpperCase()); });
  if (!HubState._targetUserManuallyChanged) applyScheduleAwareDefaultTargets();
  renderTargetAssetsChecklist();
  syncTargetSelectorUI();
}

function selectAllTargets() {
  HubState._targetUserManuallyChanged = true;
  HubState.selectedTargetAssets.clear();
  HubState.assets.forEach(a => HubState.selectedTargetAssets.add(a.id));
  syncTargetSelectorUI();
}

function selectSingleTarget(assetId) {
  HubState._targetUserManuallyChanged = true;
  HubState.selectedTargetAssets.clear();
  if (assetId) HubState.selectedTargetAssets.add(assetId);
  syncTargetSelectorUI();
}

function selectCategoryTargets(categories, fallbackTickers = []) {
  HubState._targetUserManuallyChanged = true;
  HubState.selectedTargetAssets.clear();
  const matched = HubState.assets.filter(a => {
    const cat = (a.category || '').toLowerCase();
    return categories.some(c => cat.includes(c)) || fallbackTickers.includes(a.id.toUpperCase());
  });
  if (matched.length > 0) {
    matched.forEach(a => HubState.selectedTargetAssets.add(a.id));
  } else {
    fallbackTickers.forEach(t => {
      if (HubState.assets.some(a => a.id.toUpperCase() === t)) {
        HubState.selectedTargetAssets.add(t);
      }
    });
  }
  syncTargetSelectorUI();
}

function clearAllTargets() {
  HubState._targetUserManuallyChanged = true;
  HubState.selectedTargetAssets.clear();
  syncTargetSelectorUI();
}

function toggleTargetAsset(assetId) {
  HubState._targetUserManuallyChanged = true;
  if (HubState.selectedTargetAssets.has(assetId)) {
    HubState.selectedTargetAssets.delete(assetId);
  } else {
    HubState.selectedTargetAssets.add(assetId);
  }
  syncTargetSelectorUI();
}

function getTargetParam() {
  const total = HubState.assets.length;
  const count = HubState.selectedTargetAssets.size;
  if (count === 0) return '';
  if (count === total) return 'ALL';
  return Array.from(HubState.selectedTargetAssets).join(',');
}

function updateActivePresetLabel() {
  const el = document.getElementById('preset-active-ticker');
  if (el) el.textContent = HubState.selectedAsset || 'BTC';
}

function updateRunButtonState() {
  const btnRunAll = document.getElementById('btn-run-all');
  const runAllLabel = document.getElementById('btn-run-all-label');
  if (!btnRunAll) return;

  const scNum = HubState.selectedScenario || 1;
  const count = HubState.selectedTargetAssets.size;
  const total = HubState.assets.length;

  if (count === 0) {
    btnRunAll.disabled = true;
    if (runAllLabel) runAllLabel.textContent = 'Select Assets to Run';
    btnRunAll.title = 'Please select at least one asset to run';
    return;
  }

  // If a job is currently running, keep it disabled
  if (_currentJobId && _jobPollInterval) {
    return;
  }

  btnRunAll.disabled = false;

  let targetDesc = 'All';
  const cryptoAssets = getCryptoAssets();
  const isCryptoOnly = count > 0 &&
    cryptoAssets.length > 0 &&
    count === cryptoAssets.length &&
    cryptoAssets.every(a => HubState.selectedTargetAssets.has(a.id));

  if (count === 1) {
    targetDesc = Array.from(HubState.selectedTargetAssets)[0];
  } else if (isTradedSelection()) {
    targetDesc = `Trading (${count})`;
  } else if (isCryptoOnly) {
    targetDesc = 'Crypto';
  } else if (count < total) {
    targetDesc = `${count} Assets`;
  }

  const scenarioNames = {
    1: "Today's Prediction",
    2: 'Full Reset'
  };

  const scName = scenarioNames[scNum] || 'Pipeline';
  if (runAllLabel) {
    runAllLabel.textContent = `Run ${targetDesc} (${scName})`;
  }
  btnRunAll.title = `Execute Scenario ${scNum} (${scName}) across ${targetDesc}`;
}

function syncTargetSelectorUI() {
  const total = HubState.assets.length;
  const count = HubState.selectedTargetAssets.size;

  // 1. Dropdown checklist state
  const checklist = document.getElementById('targetAssetsChecklist');
  if (checklist) {
    checklist.querySelectorAll('.target-asset-item').forEach(item => {
      const assetId = item.getAttribute('data-asset');
      const chk = item.querySelector('.target-asset-checkbox');
      const isSelected = HubState.selectedTargetAssets.has(assetId);
      if (chk) chk.checked = isSelected;
      item.classList.toggle('selected', isSelected);
    });
  }

  // 2. Summary text & Title with Weekend / Weekday badge
  const summaryEl = document.getElementById('targetSelectionSummary');
  if (summaryEl) {
    summaryEl.textContent = `${count} of ${total} assets selected`;
  }

  const titleEl = document.querySelector('.target-dropdown-title');
  if (titleEl) {
    const isWeekend = isWeekendDay();
    titleEl.innerHTML = `Select Assets to Run <span style="font-size: 0.68rem; font-weight: 500; opacity: 0.85; margin-left: 6px; padding: 2px 7px; border-radius: 4px; background: ${isWeekend ? 'rgba(56, 189, 248, 0.18); color: var(--color-cyan, #38bdf8);' : 'rgba(255, 255, 255, 0.08); color: var(--text-muted);'}">${isWeekend ? 'Weekend: traded crypto' : 'Weekday: traded assets'} (Settings &gt; Trading)</span>`;
  }

  // 3. Preset pills
  const btnAll = document.getElementById('preset-all');
  const btnCrypto = document.getElementById('preset-crypto');
  const btnEquities = document.getElementById('preset-equities');
  const btnActive = document.getElementById('preset-active');
  const btnClear = document.getElementById('preset-clear');

  const cryptoAssets = getCryptoAssets();
  const isCryptoOnly = count > 0 &&
    cryptoAssets.length > 0 &&
    count === cryptoAssets.length &&
    cryptoAssets.every(a => HubState.selectedTargetAssets.has(a.id));

  const equityTickers = ['NVDA', 'SP500', 'BRK_B', 'GOOGL', 'NASDAQ', 'INTEL', 'AAPL', 'AMD', 'META'];
  const isEquitiesOnly = count > 0 && Array.from(HubState.selectedTargetAssets).every(t => equityTickers.includes(t)) && equityTickers.every(t => !HubState.assets.some(a => a.id === t) || HubState.selectedTargetAssets.has(t));

  const isActiveOnly = count === 1 && HubState.selectedTargetAssets.has(HubState.selectedAsset);

  if (btnAll) btnAll.classList.toggle('active', count === total && total > 0);
  const btnTrading = document.getElementById('preset-trading');
  if (btnTrading) btnTrading.classList.toggle('active', isTradedSelection() || (count === total && total > 0 && getTradedAssets().length === total));
  if (btnCrypto) btnCrypto.classList.toggle('active', isCryptoOnly);
  if (btnEquities) btnEquities.classList.toggle('active', isEquitiesOnly);
  if (btnActive) btnActive.classList.toggle('active', isActiveOnly);
  if (btnClear) btnClear.classList.toggle('active', count === 0);

  // 4. Trigger button label & icon
  const iconEl = document.getElementById('target-picker-icon');
  const labelEl = document.getElementById('target-picker-label');
  if (iconEl && labelEl) {
    if (total === 0) {
      iconEl.textContent = '🌐';
      labelEl.textContent = 'All Assets';
    } else if (count === total) {
      iconEl.textContent = '🌐';
      labelEl.textContent = `All Assets (${total})`;
    } else if (count === 0) {
      iconEl.textContent = '⚠️';
      labelEl.textContent = 'No Assets';
    } else if (isTradedSelection()) {
      iconEl.textContent = '💼';
      labelEl.textContent = `Trading (${count})`;
    } else if (isCryptoOnly) {
      iconEl.textContent = '🪙';
      labelEl.textContent = `Crypto (${count})`;
    } else if (count === 1) {
      const single = Array.from(HubState.selectedTargetAssets)[0];
      iconEl.textContent = '🎯';
      labelEl.textContent = `${single} (1 Asset)`;
    } else if (count <= 3) {
      iconEl.textContent = '☑️';
      labelEl.textContent = `${Array.from(HubState.selectedTargetAssets).join(', ')}`;
    } else {
      iconEl.textContent = '☑️';
      labelEl.textContent = `${count} Assets (${Array.from(HubState.selectedTargetAssets).slice(0, 2).join(', ')}...)`;
    }
  }

  // 5. Update Run All button text/state
  updateRunButtonState();

  // 6. Update card target buttons & ring highlight in the asset grid
  document.querySelectorAll('.asset-card').forEach(card => {
    const assetId = card.id ? card.id.replace('card-asset-', '') : null;
    if (assetId) {
      const isTargeted = HubState.selectedTargetAssets.has(assetId);
      card.classList.toggle('asset-card-targeted', isTargeted && count < total);
      const btn = card.querySelector('.asset-card-select-btn');
      if (btn) {
        btn.classList.toggle('selected', isTargeted);
        btn.textContent = isTargeted ? '✓ Target' : '+ Target';
      }
    }
  });

  updateActivePresetLabel();
}

function renderTargetAssetsChecklist() {
  const checklist = document.getElementById('targetAssetsChecklist');
  if (!checklist) return;

  if (!HubState.assets || HubState.assets.length === 0) {
    checklist.innerHTML = '<div style="padding: 12px; text-align: center; color: var(--text-dim); font-size: 11px;">Loading assets...</div>';
    return;
  }

  // If selectedTargetAssets is empty or untouched, initialize with weekend/weekday defaults
  if (HubState.selectedTargetAssets.size === 0 && !HubState._targetUserManuallyChanged) {
    applyScheduleAwareDefaultTargets();
  }

  checklist.innerHTML = HubState.assets.map(asset => {
    const isChecked = HubState.selectedTargetAssets.has(asset.id);
    return `
      <label class="target-asset-item ${isChecked ? 'selected' : ''}" data-asset="${escapeHtml(asset.id)}">
        <input type="checkbox" class="target-asset-checkbox" value="${escapeHtml(asset.id)}" ${isChecked ? 'checked' : ''} />
        <div class="target-asset-info">
          <span class="target-asset-ticker">${escapeHtml(asset.id)}</span>
          <span class="target-asset-name">${escapeHtml(asset.name || '')}</span>
          <span class="target-asset-cat">${escapeHtml((asset.category || '').toUpperCase())}${asset.traded === false ? ' · NOT TRADED' : ''}</span>
        </div>
      </label>
    `;
  }).join('');

  // Attach change listener to checkboxes
  checklist.querySelectorAll('.target-asset-checkbox').forEach(chk => {
    chk.addEventListener('change', (e) => {
      HubState._targetUserManuallyChanged = true;
      const assetId = e.target.value;
      if (e.target.checked) {
        HubState.selectedTargetAssets.add(assetId);
      } else {
        HubState.selectedTargetAssets.delete(assetId);
      }
      syncTargetSelectorUI();
    });
  });

  syncTargetSelectorUI();
}

// --- Event Listeners ---
function initEventListeners() {
  // Scenario Selectors
  const globalScenarioSel = document.getElementById('global-scenario-select');
  if (globalScenarioSel) {
    globalScenarioSel.addEventListener('change', (e) => {
      syncScenarioSelectors(e.target.value);
    });
  }

  const fcScenarioSel = document.getElementById('forecast-scenario-select');
  if (fcScenarioSel) {
    fcScenarioSel.addEventListener('change', (e) => {
      syncScenarioSelectors(e.target.value);
    });
  }

  // Initialize button labels according to default scenario
  syncScenarioSelectors(HubState.selectedScenario || 1);

  // Run All Pipelines
  const btnRunAll = document.getElementById('btn-run-all');
  if (btnRunAll) {
    btnRunAll.addEventListener('click', runAllForecasts);
  }

  // Filter Pills in Matrix
  const filterPills = document.querySelectorAll('.filter-pill');
  filterPills.forEach(pill => {
    pill.addEventListener('click', () => {
      filterPills.forEach(p => p.classList.remove('active'));
      pill.classList.add('active');
      HubState.activeFilter = pill.getAttribute('data-filter');
      renderAssetsGrid();
    });
  });

  // Forecast Asset Select
  const fcSelect = document.getElementById('forecast-asset-select');
  if (fcSelect) {
    fcSelect.addEventListener('change', (e) => {
      HubState.selectedAsset = e.target.value;
      updateActivePresetLabel();
      loadForecast(e.target.value);
    });
  }

  // Analog Overlay Quick Action Buttons
  const btnOverlayTop1 = document.getElementById('btn-overlay-top1');
  if (btnOverlayTop1) {
    btnOverlayTop1.addEventListener('click', () => {
      const sig = HubState.signalsCache[HubState.selectedAsset];
      if (!sig || !sig.primary_analogs || sig.primary_analogs.length === 0) return;
      handleToggleAnalogOverlay(1, sig);
    });
  }

  const btnOverlayTop3 = document.getElementById('btn-overlay-top3');
  if (btnOverlayTop3) {
    btnOverlayTop3.addEventListener('click', () => {
      const sig = HubState.signalsCache[HubState.selectedAsset];
      if (!sig || !sig.primary_analogs) return;
      if (HubState.activeHorizon !== 'forecast') {
        const forecastBtn = document.querySelector('.tf-btn[data-tf="forecast"]');
        if (forecastBtn) forecastBtn.click();
      }
      [1, 2, 3].forEach(rank => {
        if (!HubState.activeOverlays.has(rank)) {
          HubState.activeOverlays.add(rank);
          const ana = sig.primary_analogs.find(a => a.rank === rank);
          if (ana) toggleAnalogOverlayOnChart(ana, sig.entry_price, true);
        }
      });
      updateAnalogTableOverlayStates();
      updateActiveOverlaysLegend(sig);
    });
  }

  const btnClearOverlays = document.getElementById('btn-clear-overlays');
  if (btnClearOverlays) {
    btnClearOverlays.addEventListener('click', () => {
      const sig = HubState.signalsCache[HubState.selectedAsset];
      HubState.activeOverlays.clear();
      clearAllAnalogOverlaysFromChart();
      updateAnalogTableOverlayStates();
      updateActiveOverlaysLegend(sig);
    });
  }

  // Backtest Asset Select
  const btSelect = document.getElementById('bt-asset-select');
  if (btSelect) {
    btSelect.addEventListener('change', (e) => {
      HubState.selectedAsset = e.target.value;
      updateActivePresetLabel();
      const optSel = document.getElementById('cfg-opt-asset-select');
      if (optSel) optSel.value = e.target.value;
      updateTuningBadge(e.target.value);
      loadCachedBacktest(e.target.value);
    });
  }

  // Settings Optimization Asset Select
  const optSelect = document.getElementById('cfg-opt-asset-select');
  if (optSelect) {
    optSelect.addEventListener('change', (e) => {
      HubState.selectedAsset = e.target.value;
      updateActivePresetLabel();
      const btSel = document.getElementById('bt-asset-select');
      if (btSel) btSel.value = e.target.value;
      updateTuningBadge(e.target.value);
    });
  }

  // Refresh Forecast Button
  const btnRefreshFc = document.getElementById('btn-refresh-forecast');
  if (btnRefreshFc) {
    // Runs as a background job like Run All: progress banner with Cancel, and never alongside another run
    btnRefreshFc.addEventListener('click', () => {
      startBackgroundJob(HubState.selectedScenario || 1, HubState.selectedAsset);
    });
  }

  // Copy Trade Card
  const btnCopyCard = document.getElementById('btn-copy-trade-card');
  if (btnCopyCard) {
    btnCopyCard.addEventListener('click', copyTradeCardToClipboard);
  }

  // Dispatch to Discord
  const btnDiscord = document.getElementById('btn-dispatch-discord-active');
  if (btnDiscord) {
    btnDiscord.addEventListener('click', () => {
      dispatchDiscord(HubState.selectedAsset);
    });
  }

  // Backtest Run Button
  const btnBacktest = document.getElementById('btn-run-backtest');
  if (btnBacktest) {
    btnBacktest.addEventListener('click', executeBacktest);
  }

  // Model Optimization Buttons (both Studio and Settings)
  const btnOptimize = document.getElementById('btn-optimize-model');
  if (btnOptimize) {
    btnOptimize.addEventListener('click', () => {
      const asset = document.getElementById('bt-asset-select')?.value;
      executeModelOptimization(asset);
    });
  }

  const btnSettingsOptimize = document.getElementById('btn-settings-optimize-model');
  if (btnSettingsOptimize) {
    btnSettingsOptimize.addEventListener('click', () => {
      const asset = document.getElementById('cfg-opt-asset-select')?.value;
      executeModelOptimization(asset);
    });
  }

  const btnSettingsGoStudio = document.getElementById('btn-settings-go-studio');
  if (btnSettingsGoStudio) {
    btnSettingsGoStudio.addEventListener('click', () => {
      const asset = document.getElementById('cfg-opt-asset-select')?.value;
      if (asset) {
        HubState.selectedAsset = asset;
        const selBt = document.getElementById('bt-asset-select');
        if (selBt) selBt.value = asset;
        updateTuningBadge(asset);
        loadCachedBacktest(asset);
      }
      switchTab('tab-backtest');
    });
  }

  // Refresh Journal Button
  const btnRefreshJ = document.getElementById('btn-refresh-journal');
  if (btnRefreshJ) {
    btnRefreshJ.addEventListener('click', loadJournal);
  }

  // Settings Forms
  const formPortfolio = document.getElementById('form-settings-portfolio');
  if (formPortfolio) {
    formPortfolio.addEventListener('submit', savePortfolioSettings);
  }

  const formDiscord = document.getElementById('form-settings-discord');
  if (formDiscord) {
    formDiscord.addEventListener('submit', saveDiscordSettings);
  }

  const btnAddChannel = document.getElementById('btn-add-discord-channel');
  if (btnAddChannel) {
    btnAddChannel.addEventListener('click', addDiscordChannel);
  }

  // API Security & Key Management Handlers
  initApiSecurityHandlers();

  // Automated Backups & System Snapshots Handlers
  initBackupsHandlers();

  // Add Asset Modal
  const btnOpenAdd = document.getElementById('btn-add-asset-modal');
  const modalAdd = document.getElementById('modal-add-asset');
  const btnCloseAdd = document.getElementById('btn-close-modal');
  const btnCancelAdd = document.getElementById('btn-cancel-add');
  const formAdd = document.getElementById('form-add-asset');

  if (btnOpenAdd && modalAdd) {
    btnOpenAdd.addEventListener('click', () => modalAdd.classList.add('active'));
    btnCloseAdd.addEventListener('click', () => modalAdd.classList.remove('active'));
    btnCancelAdd.addEventListener('click', () => modalAdd.classList.remove('active'));
    formAdd.addEventListener('submit', handleAddAsset);
  }

  // Card Viewer Modal
  const modalViewer = document.getElementById('modal-card-viewer');
  const btnCloseViewer = document.getElementById('btn-close-viewer');
  const btnCloseViewerBtn = document.getElementById('btn-close-viewer-btn');
  const btnCopyViewer = document.getElementById('btn-copy-viewer');

  if (modalViewer) {
    btnCloseViewer.addEventListener('click', () => modalViewer.classList.remove('active'));
    btnCloseViewerBtn.addEventListener('click', () => modalViewer.classList.remove('active'));
    btnCopyViewer.addEventListener('click', () => {
      const text = document.getElementById('viewer-card-text').textContent;
      navigator.clipboard.writeText(text).then(() => showToast('Trade card copied to clipboard!'));
    });
  }

  // Multi-Timeframe History Viewer Modal
  const modalHist = document.getElementById('modal-history-viewer');
  const btnCloseHist = document.getElementById('btn-close-hist-modal');
  const btnCloseHistBtn = document.getElementById('btn-close-hist-modal-btn');
  const btnJumpForecast = document.getElementById('btn-jump-to-forecast');

  if (modalHist) {
    if (btnCloseHist) btnCloseHist.addEventListener('click', () => modalHist.classList.remove('active'));
    if (btnCloseHistBtn) btnCloseHistBtn.addEventListener('click', () => modalHist.classList.remove('active'));
    if (btnJumpForecast) {
      btnJumpForecast.addEventListener('click', () => {
        modalHist.classList.remove('active');
        HubState.selectedAsset = modalActiveAsset;
        const sel = document.getElementById('forecast-asset-select');
        if (sel) sel.value = modalActiveAsset;
        switchTab('tab-forecast');
      });
    }
  }

  // Brand Logo / Home Navigation
  const btnBrandHome = document.getElementById('btn-brand-home');
  if (btnBrandHome) {
    const goHome = () => {
      switchTab('tab-dashboard');
      // Reset filter pills to All
      const filterPills = document.querySelectorAll('.filter-pill');
      filterPills.forEach(p => p.classList.toggle('active', p.getAttribute('data-filter') === 'all'));
      renderAssetsGrid('all');
      window.scrollTo({ top: 0, behavior: 'smooth' });
    };
    btnBrandHome.addEventListener('click', goHome);
    btnBrandHome.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        goHome();
      }
    });
  }

  // --- How It Works / Quantitative Guide Interactions ---
  const btnOpenGuideHeader = document.getElementById('btn-open-guide-header');
  if (btnOpenGuideHeader) {
    btnOpenGuideHeader.addEventListener('click', () => {
      switchTab('tab-guide');
      window.scrollTo({ top: 0, behavior: 'smooth' });
    });
  }

  // Guide Quick-Jump Navigation Pills
  const quickNavBtns = document.querySelectorAll('.guide-quicknav-btn');
  quickNavBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      quickNavBtns.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const targetId = btn.getAttribute('data-target');
      const el = document.getElementById(targetId);
      if (el) {
        const offset = 80;
        const bodyRect = document.body.getBoundingClientRect().top;
        const elementRect = el.getBoundingClientRect().top;
        const elementPosition = elementRect - bodyRect;
        const offsetPosition = elementPosition - offset;
        window.scrollTo({
          top: offsetPosition,
          behavior: 'smooth'
        });
      }
    });
  });

  // Guide CTA Jump Buttons
  const btnGuideJumpForecast = document.getElementById('btn-guide-jump-forecast');
  if (btnGuideJumpForecast) {
    btnGuideJumpForecast.addEventListener('click', () => switchTab('tab-forecast'));
  }
  const btnGuideJumpBacktest = document.getElementById('btn-guide-jump-backtest');
  if (btnGuideJumpBacktest) {
    btnGuideJumpBacktest.addEventListener('click', () => switchTab('tab-backtest'));
  }
  const btnGuideJumpDashboard = document.getElementById('btn-guide-jump-dashboard');
  if (btnGuideJumpDashboard) {
    btnGuideJumpDashboard.addEventListener('click', () => switchTab('tab-dashboard'));
  }

  // --- API Explorer & Live Sandbox Interactions ---
  initApiExplorer();
}

