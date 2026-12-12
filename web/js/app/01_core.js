/**
 * Evo Trading Hub — Master Client Application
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
  initHistoryModalToolbar();
  initLivePriceBoard();
  initJobTracker();
  initReadingsNotice();
  initStudio();
  initPerformanceControls();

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
// US equities now trade 23 hours a session, five sessions a week on NYSE Arca (23/5, from the session that opened Sunday
// 2026-12-06 9:00 PM ET; NYSE release 2026-12-07). A session runs from 9:00 PM ET on the evening before its trade date to
// 8:00 PM ET on the trade date, with a pre-set 8:00-9:00 PM ET break between sessions; trades from 9:00 PM to midnight
// carry the next day's trade date. The core session (9:30 AM - 4:00 PM ET) and the closing auction that sets the official
// close (the close every daily bar and signal of this app uses) are unchanged. Phases of the session for trade date D (ET):
//   overnight    9:00 PM (D-1) - 4:00 AM
//   pre-market   4:00 AM - 9:30 AM
//   core         9:30 AM - 4:00 PM   (1:00 PM on early-close days)
//   after-hours  to 8:00 PM          (5:00 PM on early-close days, NYSE Arca's early-close rule)
// So the market is open from Sunday 9:00 PM to Friday 8:00 PM ET, except the daily break and full-day holidays (no session
// carries a holiday's trade date).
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

const _nyseWallFmt = new Intl.DateTimeFormat('en-US', {
  timeZone: NYSE_TIMEZONE,
  hourCycle: 'h23',
  year: 'numeric',
  month: '2-digit',
  day: '2-digit',
  hour: '2-digit',
  minute: '2-digit',
  second: '2-digit',
});
const _nyseBellFmt = new Intl.DateTimeFormat('en-US', { timeZone: NYSE_TIMEZONE, weekday: 'short', hour: 'numeric', minute: '2-digit' });
const _nyseClockFmt = new Intl.DateTimeFormat('en-US', { timeZone: NYSE_TIMEZONE, hour: 'numeric', minute: '2-digit' });
const _nyseNowFmt = new Intl.DateTimeFormat('en-US', { timeZone: NYSE_TIMEZONE, weekday: 'short', hour: 'numeric', minute: '2-digit', second: '2-digit' });
const _nyseTradeDateFmt = new Intl.DateTimeFormat('en-US', { timeZone: 'UTC', weekday: 'short', month: 'short', day: 'numeric' });

// New York wall clock of an instant: { date: 'YYYY-MM-DD', h, m, s }
function nyseWallClock(ms) {
  const map = {};
  _nyseWallFmt.formatToParts(new Date(ms)).forEach(p => { map[p.type] = p.value; });
  return { date: `${map.year}-${map.month}-${map.day}`, h: Number(map.hour) % 24, m: Number(map.minute), s: Number(map.second) };
}

function _isoDateParts(dateStr) {
  const [y, m, d] = dateStr.split('-').map(Number);
  return [y, m - 1, d];
}

// Epoch ms of a New York wall-clock time, with the UTC offset in force on that date (EST or EDT). Session times never
// fall in the 2-3 AM daylight-saving gap.
function nyseWallToMs(dateStr, hh, mm) {
  const target = Date.UTC(..._isoDateParts(dateStr), hh, mm);
  let ms = target;
  for (let i = 0; i < 3; i++) {
    const w = nyseWallClock(ms);
    const diff = target - Date.UTC(..._isoDateParts(w.date), w.h, w.m, w.s);
    if (diff === 0) break;
    ms += diff;
  }
  return ms;
}

function nyseAddDays(dateStr, n) {
  return new Date(Date.UTC(..._isoDateParts(dateStr)) + n * 86400000).toISOString().slice(0, 10);
}

function isNyseTradingDay(dateStr) {
  const dow = new Date(Date.UTC(..._isoDateParts(dateStr))).getUTCDay(); // 0 = Sunday .. 6 = Saturday
  return dow >= 1 && dow <= 5 && !NYSE_HOLIDAYS.has(dateStr);
}

function getNextNyseTradingDate(dateStr) {
  let cursor = nyseAddDays(dateStr, 1);
  for (let i = 0; i < 14 && !isNyseTradingDay(cursor); i++) cursor = nyseAddDays(cursor, 1);
  return cursor;
}

// Boundaries (epoch ms) of the 23-hour session that carries trade date `tradeDate`.
function nyseSession(tradeDate) {
  const early = NYSE_EARLY_CLOSES.has(tradeDate);
  return {
    tradeDate,
    early,
    start: nyseWallToMs(nyseAddDays(tradeDate, -1), 21, 0),
    preMarket: nyseWallToMs(tradeDate, 4, 0),
    open: nyseWallToMs(tradeDate, 9, 30),
    close: nyseWallToMs(tradeDate, early ? 13 : 16, 0),
    end: nyseWallToMs(tradeDate, early ? 17 : 20, 0),
  };
}

function formatNyseCountdown(totalSec) {
  const d = Math.floor(totalSec / 86400);
  const h = Math.floor((totalSec % 86400) / 3600);
  const m = Math.floor((totalSec % 3600) / 60);
  const s = totalSec % 60;
  const display = d > 0 ? `${d}d ${h}h ${m}m ${s}s` : (h > 0 ? `${h}h ${m}m ${s}s` : `${m}m ${s}s`);
  const iso = d > 0 ? `P${d}DT${h}H${m}M${s}S` : `PT${h}H${m}M${s}S`;
  return { display, iso };
}

// Market state at `now` (a Date; defaults to the current time).
//   phase: 'core' | 'overnight' | 'pre' | 'after' | 'closed'
//   tradeDate: the trade date of the session in progress, or of the next session when closed
function getNyseMarketStatus(now = new Date()) {
  const nowMs = now.getTime();
  const today = nyseWallClock(nowMs).date;

  // The session in progress, or the next one: the first trade date from today on whose session has not ended yet.
  let tradeDate = today;
  for (let i = 0; i < 14 && !(isNyseTradingDay(tradeDate) && nowMs < nyseSession(tradeDate).end); i++) {
    tradeDate = nyseAddDays(tradeDate, 1);
  }
  const s = nyseSession(tradeDate);

  let phase;
  if (nowMs < s.start) phase = 'closed';
  else if (nowMs < s.preMarket) phase = 'overnight';
  else if (nowMs < s.open) phase = 'pre';
  else if (nowMs < s.close) phase = 'core';
  else phase = 'after';

  let isOpen = false;
  let pillClass = 'is-extended';
  let stateLabel = 'NYSE ARCA';
  let sessionTag = '';
  let countdownPrefix = 'Core opens in';
  let targetLabel = 'Core opens';
  let targetMs = s.open;
  let elapsedText = '';

  if (phase === 'core') {
    isOpen = true;
    pillClass = 'is-open';
    stateLabel = 'NYSE OPEN';
    sessionTag = s.early ? 'EARLY 1PM' : '';
    countdownPrefix = 'Closes in';
    targetLabel = 'Core closes';
    targetMs = s.close;
    const mins = Math.floor((nowMs - s.open) / 60000);
    elapsedText = `Open for ${Math.floor(mins / 60)}h ${mins % 60}m`;
  } else if (phase === 'overnight') {
    sessionTag = 'OVERNIGHT';
  } else if (phase === 'pre') {
    sessionTag = 'PRE-MKT';
  } else if (phase === 'after') {
    sessionTag = 'AFTER-HRS';
    targetMs = s.end;
    // A break when the next session opens tonight at 9:00 PM; otherwise the market closes for a weekend or holiday.
    const breakOnly = getNextNyseTradingDate(tradeDate) === nyseAddDays(tradeDate, 1);
    countdownPrefix = breakOnly ? 'Break in' : 'Closes in';
    targetLabel = breakOnly ? 'Daily break (8-9 PM ET)' : 'Session ends';
  } else {
    pillClass = 'is-closed';
    stateLabel = 'NYSE CLOSED';
    countdownPrefix = 'Opens in';
    targetLabel = 'Next session opens (overnight)';
    targetMs = s.start;
    const dow = new Date(Date.UTC(..._isoDateParts(today))).getUTCDay();
    if (tradeDate === nyseAddDays(today, 1) && isNyseTradingDay(today)) sessionTag = 'BREAK';
    else if (dow === 0 || dow === 6) sessionTag = 'WKND';
    else if (NYSE_HOLIDAYS.has(today) || NYSE_HOLIDAYS.has(nyseAddDays(today, 1))) sessionTag = 'HOLIDAY';
    else sessionTag = 'WKND';
  }

  const remaining = formatNyseCountdown(Math.max(0, Math.floor((targetMs - nowMs) / 1000)));
  const nyClockDisplay = `${_nyseClockFmt.format(now)} ET`;
  const userTz = Intl.DateTimeFormat().resolvedOptions().timeZone;
  const localBellStr = new Intl.DateTimeFormat('en-US', { weekday: 'short', hour: 'numeric', minute: '2-digit' }).format(new Date(targetMs));
  const tradeDateLabel = _nyseTradeDateFmt.format(new Date(Date.UTC(..._isoDateParts(tradeDate))));

  const tooltipParts = [
    `New York Stock Exchange (${stateLabel}${sessionTag ? ` • ${sessionTag}` : ''})`,
    'Core Hours: Mon–Fri 9:30 AM – 4:00 PM ET',
    'NYSE Arca 23/5: Sun 9:00 PM – Fri 8:00 PM ET, daily break 8:00–9:00 PM ET',
  ];
  if (elapsedText) tooltipParts.push(elapsedText);
  tooltipParts.push(`${targetLabel}: ${_nyseBellFmt.format(new Date(targetMs))} ET (${localBellStr} your local time — ${userTz})`);
  tooltipParts.push(phase === 'closed' ? `Next trade date: ${tradeDateLabel}` : `Session trade date: ${tradeDateLabel}`);
  tooltipParts.push(`Current NY Time: ${_nyseNowFmt.format(now)} ET`);

  return {
    isOpen,
    phase,
    tradeDate,
    pillClass,
    stateLabel,
    sessionTag,
    countdownPrefix,
    countdownDisplay: remaining.display,
    countdownIso: remaining.iso,
    nyClockDisplay,
    tooltip: tooltipParts.join(' | '),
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
  if (targetId === 'tab-studio') {
    if (typeof loadStudioData === 'function') {
      const ast = StudioState ? StudioState.selectedAsset : HubState.selectedAsset;
      const hz = StudioState ? StudioState.horizon : '1y';
      loadStudioData(ast, hz);
    }
  } else if (targetId === 'tab-journal') {
    loadJournal();
  } else if (targetId === 'tab-performance') {
    loadPerformanceDashboard();
  } else if (targetId === 'tab-evo') {
    if (typeof loadEvoStrategies === 'function') loadEvoStrategies();
    if (typeof loadEvoRetrain === 'function') loadEvoRetrain();
  }
}

// --- Scenario Synchronization & Target State Coordination ---
function syncScenarioSelectors(scenario) {
  const scNum = parseInt(scenario) === 2 ? 2 : 1;   // only two modes: 1 = today's reading, 2 = full reset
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
    if (refreshLabel) refreshLabel.textContent = "Today's Reading";
    if (refreshBtn) refreshBtn.title = "Scenario 1: today's reading of the strategy from the newest prices";
  } else {
    if (refreshLabel) refreshLabel.textContent = 'Full Reset';
    if (refreshBtn) refreshBtn.title = "Scenario 2: full reset - every price bar downloaded again, then today's reading";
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
    1: "Today's Reading",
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

  // Refresh Forecast Button
  const btnRefreshFc = document.getElementById('btn-refresh-forecast');
  if (btnRefreshFc) {
    // Runs as a background job like Run All: progress banner with Cancel, and never alongside another run
    btnRefreshFc.addEventListener('click', () => {
      startBackgroundJob(HubState.selectedScenario || 1, HubState.selectedAsset);
    });
  }

  // Dispatch to Discord
  const btnDiscord = document.getElementById('btn-dispatch-discord-active');
  if (btnDiscord) {
    btnDiscord.addEventListener('click', () => {
      dispatchDiscord(HubState.selectedAsset);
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
        switchTab('tab-evo');
        if (typeof selectEvoAsset === 'function') selectEvoAsset(modalActiveAsset);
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
    btnGuideJumpForecast.addEventListener('click', () => switchTab('tab-evo'));
  }
  const btnGuideJumpBacktest = document.getElementById('btn-guide-jump-backtest');
  if (btnGuideJumpBacktest) {
    btnGuideJumpBacktest.addEventListener('click', () => switchTab('tab-studio'));
  }
  const btnGuideJumpDashboard = document.getElementById('btn-guide-jump-dashboard');
  if (btnGuideJumpDashboard) {
    btnGuideJumpDashboard.addEventListener('click', () => switchTab('tab-dashboard'));
  }

  // --- API Explorer & Live Sandbox Interactions ---
}

