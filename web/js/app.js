/**
 * OmniKNN™ Trading Prediction Hub — Master Client Application
 * Handles state, API communication, tab switching, and orchestration.
 */

// --- Security & API Key Interceptor ---
const _origFetch = window.fetch;
window.fetch = async function(resource, init = {}) {
  try {
    const url = typeof resource === 'string' ? resource : (resource?.url || '');
    if (url.includes('/api/')) {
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
  } else {
    // Attempt auto-discovery via loopback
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
      console.warn('Could not auto-fetch local API key:', err);
    }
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


// --- UTC Live Clock ---
function initLiveClock() {
  const clockEl = document.getElementById('live-utc-clock');
  function updateTime() {
    const now = new Date();
    const utcStr = now.toISOString().substring(11, 19) + ' UTC';
    if (clockEl) clockEl.textContent = utcStr;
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

function applyScheduleAwareDefaultTargets() {
  HubState.selectedTargetAssets.clear();
  const isWeekend = isWeekendDay();
  if (isWeekend) {
    // Weekend default: traditional equity/commodity/forex markets are closed, run only 24/7 crypto
    const cryptos = getCryptoAssets();
    cryptos.forEach(a => HubState.selectedTargetAssets.add(a.id));
  } else {
    // Weekday default: all enabled assets
    HubState.assets.forEach(a => HubState.selectedTargetAssets.add(a.id));
  }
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
    titleEl.innerHTML = `Select Assets to Run <span style="font-size: 0.68rem; font-weight: 500; opacity: 0.85; margin-left: 6px; padding: 2px 7px; border-radius: 4px; background: ${isWeekend ? 'rgba(56, 189, 248, 0.18); color: var(--color-cyan, #38bdf8);' : 'rgba(255, 255, 255, 0.08); color: var(--text-muted);'}">${isWeekend ? 'Weekend: Crypto Default' : 'Weekday: All Assets Default'}</span>`;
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

  const equityTickers = ['NVDA', 'SP500', 'BRK_B', 'GOOGL'];
  const isEquitiesOnly = count > 0 && Array.from(HubState.selectedTargetAssets).every(t => equityTickers.includes(t)) && equityTickers.every(t => !HubState.assets.some(a => a.id === t) || HubState.selectedTargetAssets.has(t));

  const isActiveOnly = count === 1 && HubState.selectedTargetAssets.has(HubState.selectedAsset);

  if (btnAll) btnAll.classList.toggle('active', count === total && total > 0);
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
          <span class="target-asset-cat">${escapeHtml((asset.category || '').toUpperCase())}</span>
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

// --- Interactive API Explorer & Code Snippets ---
const API_ENDPOINTS_DATA = {
  'predict-single': {
    title: 'GET /api/v1/predict/{asset_id} — Single-Date or Live Analog Prediction',
    desc: 'Query walk-forward safe KNN analog predictions for any historical date or today\'s live market. If `date` is omitted, the endpoint automatically returns the latest live prediction with full KNN metrics and TimesFM forecast.',
    params: [
      { name: 'asset_id', loc: 'Path', type: 'string', req: true, def: '—', desc: 'Asset ticker symbol (e.g. BTC, ETH, NVDA, GOLD)' },
      { name: 'date', loc: 'Query', type: 'string', req: false, def: 'Latest Day', desc: 'Target query date in YYYY-MM-DD format (if omitted, automatically defaults to latest available trading day)' },
      { name: 'lookback', loc: 'Query', type: 'integer', req: false, def: '28', desc: 'Query feature pattern window length (7 to 120 bars)' },
      { name: 'forecast_len', loc: 'Query', type: 'integer', req: false, def: '21', desc: 'Forward forecasting horizon (5 to 60 days)' },
      { name: 'n_top', loc: 'Query', type: 'integer', req: false, def: '10', desc: 'Number of top closest historical analogs to return (3 to 50)' },
    ],
    code: {
      python: `import requests

# 1. Quickest: Query latest live market prediction for Bitcoin (no date required!)
# Try it directly in your browser: http://localhost:8000/api/v1/predict/BTC
response = requests.get("http://localhost:8000/api/v1/predict/BTC")
data = response.json()

print(f"Asset: {data['asset_id']} | Date: {data['query_date']}")
print(f"Direction: {data['predicted_direction']} | Median Return: {data['predicted_median_return']}%")
print(f"Bullish Analog Ratio: {data['analog_bullish_pct']}% | Regime: {data['regime_name']}")

# 2. Or query a specific historical date (walk-forward safe, includes ground truth):
res_hist = requests.get("http://localhost:8000/api/v1/predict/BTC", params={"date": "2024-03-15", "n_top": 10}).json()
print("Historical prediction for March 15, 2024:", res_hist['predicted_direction'])`,
      pandas: `import pandas as pd
import requests

# Query live prediction directly
res = requests.get("http://localhost:8000/api/v1/predict/BTC").json()

# Extract top analogs as a DataFrame
analogs_df = pd.DataFrame(res["analogs"])
print(analogs_df[["rank", "date", "similarity", "direction", "terminal_return_pct"]])`,
      js: `// 1. Fetch live prediction (no date param needed)
const res = await fetch("http://localhost:8000/api/v1/predict/BTC");
const data = await res.json();
console.log(\`Predicted: \${data.predicted_direction} (\${data.predicted_median_return}%)\`);
console.log(\`Regime: \${data.regime_name} | Bullish Ratio: \${data.analog_bullish_pct}%\`);

// 2. Or query a specific historical date:
const histRes = await fetch("http://localhost:8000/api/v1/predict/BTC?date=2024-03-15&n_top=10");
const histData = await histRes.json();`,
      curl: `# 1. Query latest live market prediction for Bitcoin
curl "http://localhost:8000/api/v1/predict/BTC"

# 2. Query specific historical date
curl "http://localhost:8000/api/v1/predict/BTC?date=2024-03-15&n_top=10"`
    }
  },
  'predict-latest': {
    title: 'GET /api/v1/predict/{asset_id}/latest — Today\'s Live Prediction',
    desc: 'Shorthand endpoint to obtain the latest real-time analog forecast and market regime for the current trading day without needing to supply a date parameter.',
    params: [
      { name: 'asset_id', loc: 'Path', type: 'string', req: true, def: '—', desc: 'Asset ticker symbol (e.g. BTC, ETH, SP500)' },
      { name: 'n_top', loc: 'Query', type: 'integer', req: false, def: '10', desc: 'Number of top closest historical analogs to return' },
    ],
    code: {
      python: `import requests

# Get latest live prediction for Ethereum
res = requests.get("http://localhost:8000/api/v1/predict/ETH/latest").json()

print(f"Asset: {res['asset_id']}")
print(f"Latest Signal: {res['predicted_direction']} (Median: {res['predicted_median_return']}%)")
print(f"Confidence: {res['analog_bullish_pct']}% Bullish | Regime: {res['regime_name']}")`,
      pandas: `import requests
import pandas as pd

# Query today's live signals across multiple assets
assets = ["BTC", "ETH", "NVDA", "GOLD", "SP500"]
signals = [requests.get(f"http://localhost:8000/api/v1/predict/{a}/latest").json() for a in assets]

df = pd.DataFrame(signals)
print(df[["asset_id", "close", "predicted_direction", "predicted_median_return", "regime_name"]])`,
      js: `// Fetch today's live prediction for NVDA
const res = await fetch("http://localhost:8000/api/v1/predict/NVDA/latest");
const signal = await res.json();
console.log(\`NVDA Today: \${signal.predicted_direction} | 21D Target: \${signal.predicted_median_return}%\`);`,
      curl: `# Today's live market signal
curl "http://localhost:8000/api/v1/predict/BTC/latest"`
    }
  },
  'predict-range': {
    title: 'GET /api/v1/predict/{asset_id}/range — Batch Historical Series for ML Training',
    desc: 'Generates step-wise historical walk-forward signals over a multi-year date range. Ideal for direct ingestion into pandas DataFrames as features for external ML models or backtesting.',
    params: [
      { name: 'asset_id', loc: 'Path', type: 'string', req: true, def: '—', desc: 'Asset ticker symbol' },
      { name: 'start_date', loc: 'Query', type: 'string', req: true, def: '—', desc: 'Start date in YYYY-MM-DD format' },
      { name: 'end_date', loc: 'Query', type: 'string', req: true, def: '—', desc: 'End date in YYYY-MM-DD format' },
      { name: 'step', loc: 'Query', type: 'integer', req: false, def: '21', desc: 'Sampling interval in days (e.g. 21 for non-overlapping cycles, 1 for rolling daily)' },
      { name: 'format', loc: 'Query', type: 'string', req: false, def: 'json', desc: 'Output format: "json" or "csv"' },
    ],
    code: {
      python: `import requests

# Query batch walk-forward predictions over 2 years
url = "http://localhost:8000/api/v1/predict/BTC/range"
params = {
    "start_date": "2022-01-01",
    "end_date": "2024-01-01",
    "step": 21,
    "format": "json"
}

res = requests.get(url, params=params).json()
print(f"Retrieved {len(res['predictions'])} historical walk-forward predictions.")`,
      pandas: `import pandas as pd

# Download CSV directly into a pandas DataFrame
url = "http://localhost:8000/api/v1/predict/BTC/range?start_date=2022-01-01&end_date=2024-01-01&step=21&format=csv"
df = pd.read_csv(url)

print(df[['date', 'close', 'regime', 'predicted_direction', 'predicted_median_return', 'actual_return_21d']].head())`,
      js: `// Fetch batch range predictions
const res = await fetch("http://localhost:8000/api/v1/predict/BTC/range?start_date=2023-01-01&end_date=2023-12-31&step=21");
const data = await res.json();
console.log(\`Loaded \${data.predictions.length} historical cycle predictions.\`);`,
      curl: `# Download batch predictions directly as CSV
curl "http://localhost:8000/api/v1/predict/BTC/range?start_date=2023-01-01&end_date=2024-01-01&step=21&format=csv" -o btc_predictions.csv`
    }
  },
  'assets-catalog': {
    title: 'GET /api/v1/assets — Supported Asset Catalog',
    desc: 'Returns the list of registered asset tickers, display names, categories, default leverage, and available historical date ranges.',
    params: [],
    code: {
      python: `import requests

res = requests.get("http://localhost:8000/api/v1/assets").json()
for asset in res.get("assets", []):
    print(f"[{asset['id']}] {asset['name']} ({asset['category']}) — Leverage: {asset.get('default_leverage', 1)}x")`,
      pandas: `import requests, pandas as pd

res = requests.get("http://localhost:8000/api/v1/assets").json()
df = pd.DataFrame(res["assets"])
print(df[["id", "name", "category", "symbol", "default_leverage"]])`,
      js: `const res = await fetch("http://localhost:8000/api/v1/assets");
const data = await res.json();
console.log("Registered assets:", data.assets.map(a => a.id));`,
      curl: `# List all supported assets and date ranges
curl "http://localhost:8000/api/v1/assets"`
    }
  },
  'live-prices': {
    title: 'GET /api/live-prices — Real-Time Streaming Ticker Quotes',
    desc: 'Returns current live market prices, 24h percentage changes, 24h High/Low ranges, and volume for all monitored assets, synced every 8 seconds.',
    params: [],
    code: {
      python: `import requests

res = requests.get("http://localhost:8000/api/live-prices").json()
for asset_id, quote in res.get("prices", {}).items():
    print(f"{asset_id}: \${quote['price']:,.2f} ({quote['change_24h_pct']:+.2f}%)")`,
      pandas: `import requests, pandas as pd

res = requests.get("http://localhost:8000/api/live-prices").json()
df = pd.DataFrame.from_dict(res["prices"], orient="index")
print(df[["price", "change_24h_pct", "high_24h", "low_24h"]])`,
      js: `const res = await fetch("http://localhost:8000/api/live-prices");
const data = await res.json();
console.log("Live BTC Price:", data.prices.BTC?.price);`,
      curl: `# Real-time live quotes
curl "http://localhost:8000/api/live-prices"`
    }
  }
};

let currentSelectedEp = 'predict-single';
let currentSelectedLang = 'python';

function initApiExplorer() {
  const epPills = document.querySelectorAll('.api-endpoint-pill');
  epPills.forEach(pill => {
    pill.addEventListener('click', () => {
      epPills.forEach(p => p.classList.remove('active'));
      pill.classList.add('active');
      currentSelectedEp = pill.getAttribute('data-ep');
      renderApiEndpointDetails();
    });
  });

  const langTabs = document.querySelectorAll('.api-lang-tab');
  langTabs.forEach(tab => {
    tab.addEventListener('click', () => {
      langTabs.forEach(t => t.classList.remove('active'));
      tab.classList.add('active');
      currentSelectedLang = tab.getAttribute('data-lang');
      renderApiCodeSnippet();
    });
  });

  const btnCopyCode = document.getElementById('btn-copy-api-code');
  if (btnCopyCode) {
    btnCopyCode.addEventListener('click', () => {
      const code = document.getElementById('api-code-content').textContent;
      navigator.clipboard.writeText(code).then(() => showToast('Code snippet copied to clipboard!'));
    });
  }

  // Live Sandbox Runner & Dynamic URL Updates
  const btnRunSb = document.getElementById('btn-run-sandbox');
  if (btnRunSb) {
    btnRunSb.addEventListener('click', runSandboxApiRequest);
  }

  const updateSb = () => {
    const sbEp = document.getElementById('sb-endpoint-select')?.value;
    const dateGroup = document.getElementById('sb-date-group');
    if (dateGroup) {
      dateGroup.style.display = sbEp === 'single' ? 'block' : 'none';
    }
    updateSandboxUrlPreview();
  };

  const sbEpSel = document.getElementById('sb-endpoint-select');
  if (sbEpSel) sbEpSel.addEventListener('change', updateSb);

  const sbAssetSel = document.getElementById('sb-asset-select');
  if (sbAssetSel) sbAssetSel.addEventListener('change', updateSb);

  const sbDateInp = document.getElementById('sb-date-input');
  if (sbDateInp) sbDateInp.addEventListener('input', updateSb);

  updateSb();
}

function getSandboxTargetUrl() {
  const asset = document.getElementById('sb-asset-select')?.value || 'BTC';
  const ep = document.getElementById('sb-endpoint-select')?.value || 'direct';
  const date = document.getElementById('sb-date-input')?.value || '2024-03-15';

  if (ep === 'direct') {
    return `/api/v1/predict/${encodeURIComponent(asset)}`;
  } else if (ep === 'single') {
    return `/api/v1/predict/${encodeURIComponent(asset)}?date=${encodeURIComponent(date)}&n_top=5`;
  } else if (ep === 'latest') {
    return `/api/v1/predict/${encodeURIComponent(asset)}/latest?n_top=5`;
  } else if (ep === 'hybrid') {
    return `/api/v1/predict/${encodeURIComponent(asset)}/hybrid`;
  } else if (ep === 'catalog') {
    return `/api/v1/assets`;
  } else if (ep === 'schema') {
    return `/api/v1/schema`;
  } else if (ep === 'live') {
    return `/api/live-prices`;
  }
  return `/api/v1/predict/${encodeURIComponent(asset)}`;
}

function updateSandboxUrlPreview() {
  const urlEl = document.getElementById('sb-request-url');
  if (!urlEl) return;
  const path = getSandboxTargetUrl();
  const fullUrl = `http://localhost:8000${path}`;
  urlEl.textContent = fullUrl;
  urlEl.href = path;
}

function renderApiEndpointDetails() {
  const data = API_ENDPOINTS_DATA[currentSelectedEp];
  if (!data) return;

  const titleEl = document.getElementById('api-ep-title');
  const descEl = document.getElementById('api-ep-desc');
  const bodyEl = document.getElementById('api-ep-params-body');

  if (titleEl) titleEl.textContent = data.title;
  if (descEl) descEl.textContent = data.desc;

  if (bodyEl) {
    if (data.params.length === 0) {
      bodyEl.innerHTML = '<tr><td colspan="6" style="text-align: center; color: var(--text-dim); padding: 12px;">No query or body parameters required.</td></tr>';
    } else {
      bodyEl.innerHTML = data.params.map(p => `
        <tr>
          <td><code>${p.name}</code></td>
          <td>${p.loc}</td>
          <td><code>${p.type}</code></td>
          <td>${p.req ? '<span class="badge badge-rose">Required</span>' : '<span class="badge badge-emerald" style="opacity:0.9">Optional</span>'}</td>
          <td><code>${p.def}</code></td>
          <td>${p.desc}</td>
        </tr>
      `).join('');
    }
  }

  renderApiCodeSnippet();
}

function renderApiCodeSnippet() {
  const data = API_ENDPOINTS_DATA[currentSelectedEp];
  if (!data || !data.code) return;

  const snippet = data.code[currentSelectedLang] || data.code.python || '';
  const codeEl = document.getElementById('api-code-content');
  if (codeEl) {
    codeEl.textContent = snippet;
  }
}

async function runSandboxApiRequest() {
  const targetUrl = getSandboxTargetUrl();
  const resPre = document.getElementById('sb-response-pre');
  const statusBadge = document.getElementById('sb-status-badge');
  const timeLabel = document.getElementById('sb-time-label');

  if (resPre) {
    resPre.textContent = `// Fetching ${targetUrl}...`;
  }

  const startTime = performance.now();
  try {
    const res = await fetch(targetUrl);
    const duration = Math.round(performance.now() - startTime);

    if (timeLabel) timeLabel.textContent = `${duration} ms`;

    if (statusBadge) {
      statusBadge.style.display = 'inline-block';
      statusBadge.textContent = `${res.status} ${res.statusText || 'OK'}`;
      statusBadge.className = res.ok ? 'badge badge-emerald' : 'badge badge-rose';
    }

    const json = await res.json();
    if (resPre) {
      resPre.textContent = JSON.stringify(json, null, 2);
    }
  } catch (err) {
    const duration = Math.round(performance.now() - startTime);
    if (timeLabel) timeLabel.textContent = `${duration} ms`;
    if (statusBadge) {
      statusBadge.style.display = 'inline-block';
      statusBadge.textContent = 'Error';
      statusBadge.className = 'badge badge-rose';
    }
    if (resPre) {
      resPre.textContent = `// Request Failed: ${err.message}`;
    }
  }
}




// --- API Calls & Data Loaders ---

async function loadAssetsMatrix() {
  try {
    const res = await fetch('/api/assets');
    const data = await res.json();
    HubState.assets = data.assets || [];
    trackReadingsRefresh(data.readings_refresh);
    populateJournalAssetFilter();

    // Immediately populate signalsCache with each asset's last saved signal from disk/MATLAB
    HubState.assets.forEach(a => {
      if (a.last_signal) {
        HubState.signalsCache[a.id] = a.last_signal;
      }
    });

    // Populate dropdowns
    populateAssetSelects();

    // Populate target assets checklist
    renderTargetAssetsChecklist();

    // Render cards immediately with full cached signals
    renderAssetsGrid();
    updateHeaderStats();

    // If current selected asset has a cached signal, render its forecast & trade card immediately
    if (HubState.signalsCache[HubState.selectedAsset]) {
      renderForecastSignal(HubState.signalsCache[HubState.selectedAsset]);
    }
  } catch (err) {
    console.error('Failed to load assets:', err);
    showToast('Failed to load assets matrix', 'error');
  }
}

// --- Background refresh of today's readings ---
// The page shows the saved readings at once. While the hub refreshes them in the background (prices, market
// context, range) a notice says so; once newer readings are in, the page reloads them and warns that it was updated.
let _readingsPoll = null;

function showReadingsNotice(state, text) {
  const box = document.getElementById('readings-notice');
  const label = document.getElementById('readings-notice-text');
  const icon = document.getElementById('readings-notice-icon');
  if (!box || !label) return;
  box.classList.toggle('is-running', state === 'running');
  box.classList.toggle('is-updated', state === 'updated');
  if (icon) icon.textContent = state === 'updated' ? '⚠' : '⟳';
  label.textContent = text;
  box.style.display = 'flex';
}

function hideReadingsNotice() {
  const box = document.getElementById('readings-notice');
  if (box) box.style.display = 'none';
}

function initReadingsNotice() {
  const btn = document.getElementById('btn-dismiss-readings-notice');
  if (btn) btn.addEventListener('click', hideReadingsNotice);
}

function trackReadingsRefresh(status) {
  if (!status || !status.running) return;
  showReadingsNotice('running', "Updating today's readings in the background (prices, market context, range). The page shows the saved ones until then.");
  if (!_readingsPoll) _readingsPoll = setInterval(pollReadingsRefresh, 5000);
}

async function pollReadingsRefresh() {
  try {
    const res = await fetch('/api/readings/refresh-status');
    if (!res.ok) return;
    const status = await res.json();
    if (status.running) return;
    clearInterval(_readingsPoll);
    _readingsPoll = null;
    if (!status.updated) {
      hideReadingsNotice();
      return;
    }
    await loadAssetsMatrix();
    const at = status.finished_at
      ? new Date(status.finished_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
      : '';
    showReadingsNotice('updated', `Readings updated at ${at}: ${status.message}. The page now shows the new readings.`);
    showToast('Readings updated in the background', 'warn');
  } catch (err) {
    // Network glitch: retry on the next tick
  }
}

function populateAssetSelects() {
  const selects = ['forecast-asset-select', 'bt-asset-select', 'cfg-opt-asset-select'];
  selects.forEach(selId => {
    const el = document.getElementById(selId);
    if (!el) return;
    const currentVal = el.value;
    el.innerHTML = '';
    HubState.assets.forEach(a => {
      const opt = document.createElement('option');
      opt.value = a.id;
      opt.textContent = `${a.id} • ${a.name}`;
      el.appendChild(opt);
    });
    if (currentVal && HubState.assets.some(a => a.id === currentVal)) {
      el.value = currentVal;
    } else if (HubState.selectedAsset && HubState.assets.some(a => a.id === HubState.selectedAsset)) {
      el.value = HubState.selectedAsset;
    }
  });

  const activeAsset = document.getElementById('bt-asset-select')?.value || HubState.selectedAsset;
  updateTuningBadge(activeAsset);
  updateActivePresetLabel();
}

function updateTuningBadge(assetId) {
  const badge = document.getElementById('asset-tuning-status-badge');
  if (!badge) return;
  const tunedAssets = ['BTC', 'ETH', 'NVDA', 'SP500', 'GOLD', 'JPY_USD', 'GOOGL', 'BRK_B'];
  if (tunedAssets.includes(assetId)) {
    badge.textContent = `Model: ${assetId} Native Tuned (63 Models)`;
    badge.style.color = 'var(--emerald)';
    badge.style.borderColor = 'rgba(0, 230, 118, 0.3)';
    badge.style.background = 'rgba(0, 230, 118, 0.1)';
  } else {
    badge.textContent = `Model: Baseline (Ready to Tune)`;
    badge.style.color = '#a5b4fc';
    badge.style.borderColor = 'rgba(99, 102, 241, 0.3)';
    badge.style.background = 'rgba(99, 102, 241, 0.1)';
  }
}

function updateHeaderStats() {
  const total = HubState.assets.length;
  document.getElementById('stat-total-assets').textContent = total;

  let activeCount = 0;
  let abstainCount = 0;
  let sumAcc = 0;
  let countAcc = 0;
  let provenCount = 0;

  HubState.assets.forEach(asset => {
    const sig = HubState.signalsCache[asset.id];
    const isBlocked = !!(sig && sig.position_blocked);
    if (sig && (sig.direction === 'LONG' || sig.direction === 'SHORT') && !isBlocked) {
      activeCount++;
    } else {
      abstainCount++;
    }

    // Walk-forward accuracy only: the tuned-block backtest figure was measured on the data used to choose the
    // thresholds, so averaging it under an "out-of-sample" label overstated the model.
    const acc = asset.historical_accuracy || (sig ? sig.historical_accuracy : null);
    if (acc && acc.available && acc.walk_forward_accuracy_pct != null) {
      sumAcc += Number(acc.walk_forward_accuracy_pct);
      countAcc++;
      if (acc.edge_proven) provenCount++;
    }
  });

  document.getElementById('stat-active-signals').textContent = activeCount;
  document.getElementById('stat-abstain-signals').textContent = abstainCount;

  const avgAccEl = document.getElementById('stat-avg-accuracy');
  if (avgAccEl) {
    avgAccEl.textContent = countAcc > 0 ? `${(sumAcc / countAcc).toFixed(1)}%` : '--%';
  }
  const avgAccSub = document.getElementById('stat-avg-accuracy-sub');
  if (avgAccSub) avgAccSub.textContent = countAcc > 0 ? `${provenCount} of ${countAcc} assets beat their baseline with confidence` : 'Out-of-sample; compare with always-long';
}


// Per-asset tuned direction (core/gate_tuner.py, picked by every Scenario 2): which directions the asset trades, its backtest and
// the unseen-half check; any other gate the file sets (older files) is listed too.
function tunedGatesStrip(t) {
  if (!t) return '';
  if (!t.trade || !t.params) {
    return `<div class="asset-tuned-strip" title="No setting made money on this asset's walk-forward history, so it is set to not trade until the next Scenario 2.">
      <div class="acc-badge"><span class="acc-icon">⚙️</span><span class="acc-title">Tuned gates</span><strong class="acc-value text-slate">not traded</strong></div></div>`;
  }
  const p = t.params, b = t.backtest || {}, d = t.defaults_backtest || {}, ck = t.check || {};
  const onoff = (v) => (v ? 'on' : 'off');
  const dirs = { both: 'LONG + SHORT', long: 'LONG only', short: 'SHORT only' }[p.directions] || p.directions;
  const parts = [];
  if (p.conf_gate_by_regime) parts.push(`conf ${p.conf_gate_by_regime.map(onoff).join('/')}`);
  if (p.min_rr != null) parts.push(`R:R ≥ ${p.min_rr}`);
  if (p.tp_cap_pct != null) parts.push(p.tp_cap_pct > 0 ? `TP ${p.tp_cap_pct}%` : 'TP fan');
  if (p.min_agree != null) parts.push(`${p.min_agree}/7 agree`);
  const pick = ck.pick_on_second_half || {}, dflt = ck.defaults_on_second_half || {};
  const unseen = (pick.final_from_100 != null && dflt.final_from_100 != null)
    ? `<span class="acc-detail ${pick.final_from_100 >= dflt.final_from_100 ? 'text-emerald' : 'text-rose'}">unseen half $${Math.round(pick.final_from_100)} vs $${Math.round(dflt.final_from_100)} long+short</span>` : '';
  const tip = `Picked by Scenario 2 (${(t.tuned_at || '').slice(0, 10)}) on this asset's walk-forward history ${(t.window || []).join(' to ')}: `
    + `${dirs}${parts.length ? ' (' + parts.join(', ') + ')' : ', every other gate at the global settings'}. `
    + `Backtest $100 -> $${b.final_from_100} (LONG + SHORT $${d.final_from_100}, holding $${b.hold_from_100}), ${b.trades} trades, ${b.win_rate_pct}% won. `
    + `The unseen-half check picks on the first half and trades the second: the realistic preview.`;
  return `
    <div class="asset-tuned-strip" title="${tip}">
      <div class="acc-badge">
        <span class="acc-icon">⚙️</span>
        <span class="acc-title">Tuned: ${dirs}</span>
        <strong class="acc-value ${b.final_from_100 >= b.hold_from_100 ? 'text-emerald' : 'text-amber'}">$100 → $${Math.round(b.final_from_100)}</strong>
        <span class="acc-detail">hold $${Math.round(b.hold_from_100)}</span>
      </div>
      ${parts.length ? `<div class="acc-meta">${parts.map(x => `<span class="acc-detail">${x}</span>`).join('<span class="acc-sep">•</span>')}</div>` : ''}
      <div class="acc-meta">
        <span class="acc-detail">${b.trades} trades, ${b.win_rate_pct}% won</span>
        ${unseen ? `<span class="acc-sep">•</span>${unseen}` : ''}
      </div>
    </div>`;
}

function renderAssetsGrid() {
  const container = document.getElementById('assets-grid');
  if (!container) return;

  const filtered = HubState.assets.filter(a => {
    if (HubState.activeFilter === 'all') return true;
    return (a.category || '').toLowerCase() === HubState.activeFilter.toLowerCase();
  });

  if (filtered.length === 0) {
    container.innerHTML = '<div class="loading-state"><p>No assets match this category filter.</p></div>';
    return;
  }

  container.innerHTML = '';
  filtered.forEach(asset => {
    const sig = HubState.signalsCache[asset.id];
    const mkt = asset.market || {};
    const price = mkt.current_price ? `$${mkt.current_price.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}` : '$--';
    const chg = mkt.change_24h_pct || 0;
    const chgClass = chg >= 0 ? 'text-emerald' : 'text-rose';
    const chgSign = chg >= 0 ? '+' : '';

    const dir = sig ? sig.direction : 'ABSTAIN';
    const isBlocked = !!(sig && sig.position_blocked);
    const blockCode = sig ? sig.position_block_code : null;
    const isRiskGate = sig && dir === 'ABSTAIN' && (sig.risk_gate || sig.status_badge === 'ABSTAIN (Risk Gate)');

    let sigClass = 'sig-abstain';
    let badgeClass = 'badge-abstain';
    let dirIcon = '⚪';
    let badgeLabel = dir;
    let badgeTitle = '';

    if (isBlocked) {
      if (blockCode === 'already_open' || (sig && sig.already_open)) {
        sigClass = 'sig-hold';
        badgeClass = 'badge-hold';
        dirIcon = '🛡️';
        badgeLabel = 'HOLD';
        badgeTitle = sig.governance_note || 'Position already open in trade journal';
      } else if (blockCode === 'cluster_cap') {
        sigClass = 'sig-blocked';
        badgeClass = 'badge-blocked';
        dirIcon = '⚪';
        badgeLabel = 'BLOCKED (Cluster Full)';
        badgeTitle = sig.governance_note || 'Correlated cluster capacity reached (entry blocked)';
      } else if (blockCode === 'opposite_open') {
        sigClass = 'sig-blocked';
        badgeClass = 'badge-warn';
        dirIcon = '⚠️';
        badgeLabel = 'CLOSE ADVICE';
        badgeTitle = sig.governance_note || 'Opposite trade open in trade journal';
      } else {
        sigClass = 'sig-blocked';
        badgeClass = 'badge-blocked';
        dirIcon = '⚪';
        badgeLabel = 'BLOCKED (Limit)';
        badgeTitle = sig.governance_note || 'Blocked by position limits';
      }
    } else if (isRiskGate) {
      sigClass = 'sig-abstain';
      badgeClass = 'badge-abstain badge-risk-gate';
      dirIcon = '⚪';
      badgeLabel = 'ABSTAIN (Risk Gate)';
      badgeTitle = sig.risk_gate || 'Risk:Reward below threshold';
    } else if (dir === 'LONG') {
      sigClass = 'sig-long';
      badgeClass = 'badge-long';
      dirIcon = '🟢';
      badgeLabel = 'LONG';
    } else if (dir === 'SHORT') {
      sigClass = 'sig-short';
      badgeClass = 'badge-short';
      dirIcon = '🔴';
      badgeLabel = 'SHORT';
    } else {
      sigClass = 'sig-abstain';
      badgeClass = 'badge-abstain';
      dirIcon = '⚪';
      badgeLabel = 'ABSTAIN';
    }

    const sigDate = sig && sig.date ? sig.date : 'Recent';
    const targetDate = (sig && sig.dates && sig.dates.length > 0) ? sig.dates[sig.dates.length - 1] : '+21D';
    let timelineInfo = '';
    if (isBlocked) {
      if (blockCode === 'already_open' || (sig && sig.already_open)) {
        timelineInfo = 'Existing trade open';
      } else if (blockCode === 'cluster_cap') {
        timelineInfo = 'Cluster cap full (not entered)';
      } else if (blockCode === 'opposite_open') {
        timelineInfo = 'Opposite trade open';
      } else {
        timelineInfo = 'Entry blocked by risk rules';
      }
    } else if (isRiskGate) {
      timelineInfo = 'Vetoed: Negative EV / R:R';
    } else if (dir === 'LONG') {
      timelineInfo = `Target: ${targetDate} (21D)`;
    } else if (dir === 'SHORT') {
      timelineInfo = `Target: ${targetDate} (21D)`;
    } else {
      timelineInfo = `Capital Preserved`;
    }

    // Format price levels
    const entryVal = (sig && sig.entry_price) ? sig.entry_price : (mkt.current_price || 0);
    const entryStr = entryVal > 0 
      ? (entryVal > 1000 ? `$${entryVal.toLocaleString(undefined, {minimumFractionDigits: 0, maximumFractionDigits: 0})}` : `$${entryVal.toFixed(entryVal < 1 ? 3 : 2)}`)
      : '--';

    // The averaged-fan bracket takes profit at the fan's P95 (P5 for a short), not at the median.
    const fanTp = sig && sig.bracket_rule === 'fan_p95_p5';
    const capTp = fanTp && sig.tp_capped;
    const tpLbl = capTp ? `TP (${dir === 'SHORT' ? '-' : '+'}${sig.tp_cap_pct}% cap)` : (fanTp ? (dir === 'SHORT' ? 'TP (P5)' : 'TP (P95)') : 'TP (P50)');
    const tpTitle = capTp ? `21-day take-profit capped at ${sig.tp_cap_pct}% from the entry (fan ${dir === 'SHORT' ? 'P5' : 'P95'}: ${sig.tp_fan_price})`
      : (fanTp ? '21-day take-profit: outer line of the averaged fan (P95 long / P5 short)' : '21-Day Median Target (P50)');
    const tpStr = (sig && sig.take_profit && (dir !== 'ABSTAIN' || isRiskGate))
      ? (sig.take_profit > 1000 ? `$${Number(sig.take_profit).toLocaleString(undefined, {minimumFractionDigits: 0, maximumFractionDigits: 0})}` : `$${Number(sig.take_profit).toFixed(2)}`)
      : '--';

    const slStr = (sig && sig.stop_loss && (dir !== 'ABSTAIN' || isRiskGate))
      ? (sig.stop_loss > 1000 ? `$${Number(sig.stop_loss).toLocaleString(undefined, {minimumFractionDigits: 0, maximumFractionDigits: 0})}` : `$${Number(sig.stop_loss).toFixed(2)}`)
      : '--';

    const rrStr = (sig && sig.risk_reward && (dir !== 'ABSTAIN' || isRiskGate))
      ? (isRiskGate ? `1 : ${sig.risk_reward} ⚠️` : `1 : ${sig.risk_reward}`)
      : '--';

    // Historical Accuracy & Causal Backtest Performance
    const acc = asset.historical_accuracy || (sig ? sig.historical_accuracy : null) || {};
    let accHtml = '';
    if (acc && acc.available && (acc.walk_forward_accuracy_pct != null || acc.directional_accuracy_pct > 0)) {
      const wf = acc.walk_forward_accuracy_pct;
      const base = acc.walk_forward_baseline_pct;
      // green only when the edge is statistically proven; amber when merely above the blind-guess baseline
      const accColor = wf == null ? 'text-slate' : (acc.edge_proven ? 'text-emerald' : (base != null && wf > base ? 'text-amber' : 'text-rose'));
      accHtml = `
        <div class="asset-accuracy-strip" title="Walk-forward: the daily KNN's direction calls, thresholds re-tuned only on data before each cutoff, scored on non-overlapping 21-day trades. Changes only after a Scenario 2.">
          <div class="acc-badge">
            <span class="acc-icon">🎯</span>
            <span class="acc-title">Walk-forward accuracy</span>
            <strong class="acc-value ${accColor}">${wf != null ? Number(wf).toFixed(1) + '%' : 'n/a'}</strong>
          </div>
          <div class="acc-meta">
            ${acc.walk_forward_independent_trades != null ? `<span class="acc-detail">${acc.walk_forward_independent_trades} trades</span><span class="acc-sep">•</span>` : ''}
            <span class="acc-detail">blind guess ${base != null ? base + '%' : '--'}</span>
          </div>
        </div>
        ${tunedGatesStrip(acc.tuned_gates)}
      `;
    } else {
      accHtml = `
        <div class="asset-accuracy-strip" title="21-Day causal walk-forward model calibration">
          <div class="acc-badge">
            <span class="acc-icon">🎯</span>
            <span class="acc-title">Causal Accuracy:</span>
            <strong class="acc-value text-slate">Calibrating...</strong>
          </div>
          <div class="acc-meta">
            <span class="acc-detail">21D Regime Adaptive</span>
          </div>
        </div>
      `;
    }

    const isTargeted = HubState.selectedTargetAssets.has(asset.id);
    const targetRingClass = (HubState.selectedTargetAssets.size < HubState.assets.length && isTargeted) ? 'asset-card-targeted' : '';

    const card = document.createElement('div');
    card.className = `asset-card ${sigClass} ${targetRingClass}`;
    card.id = `card-asset-${asset.id}`;

    card.innerHTML = `
      <div class="asset-card-top">
        <div class="asset-title-group">
          <h3>
            ${asset.id} <span class="category-tag">${asset.category}</span>
            <button type="button" class="asset-card-select-btn ${isTargeted ? 'selected' : ''}" data-target-asset="${asset.id}" title="Toggle ${asset.id} for batch runs">
              ${isTargeted ? '✓ Target' : '+ Target'}
            </button>
          </h3>
          <span class="asset-name">${asset.name}</span>
        </div>
        <div class="asset-price-box">
          <div class="asset-price">${price}</div>
          <div class="asset-change ${chgClass}">${chgSign}${chg.toFixed(2)}%</div>
        </div>
      </div>

      <div class="asset-card-signal-row">
        <span class="direction-badge ${badgeClass}" ${badgeTitle ? `title="${escapeHtml(badgeTitle)}"` : ''}>${dirIcon} ${badgeLabel}</span>
        <div class="confidence-metric">
          <span class="text-dim">Confidence:</span>
          <span class="conf-val ${!isBlocked && dir === 'LONG' ? 'text-emerald' : (!isBlocked && dir === 'SHORT' ? 'text-rose' : (isBlocked ? 'text-amber' : 'text-slate'))}">
            ${sig ? sig.confidence : '--'}%
          </span>
        </div>
      </div>

      <div class="asset-levels-grid">
        <div class="level-col" title="Baseline entry reference price at signal generation">
          <span class="lvl-lbl">ENTRY</span>
          <span class="lvl-val text-slate">${entryStr}</span>
        </div>
        <div class="level-col" title="${tpTitle}">
          <span class="lvl-lbl">${tpLbl}</span>
          <span class="lvl-val ${isRiskGate ? 'text-slate' : 'text-emerald'}">${tpStr}</span>
        </div>
        <div class="level-col" title="Adverse Tail Stop-Loss">
          <span class="lvl-lbl">SL (TAIL)</span>
          <span class="lvl-val ${isRiskGate ? 'text-slate' : 'text-rose'}">${slStr}</span>
        </div>
        <div class="level-col" title="${isRiskGate && sig.risk_gate ? escapeHtml(sig.risk_gate) : 'Risk to Reward Ratio'}">
          <span class="lvl-lbl">R : R</span>
          <span class="lvl-val ${isRiskGate ? 'text-amber' : 'text-indigo'}">${rrStr}</span>
        </div>
      </div>

      ${accHtml}

      <div class="asset-timeline-bar">
        <div class="timeline-item" title="Prediction generation date">
          <span class="t-icon">📅</span>
          <span class="t-text">Made: ${sigDate}</span>
        </div>
        <div class="timeline-item ${!isBlocked && dir === 'LONG' ? 'text-emerald' : (!isBlocked && dir === 'SHORT' ? 'text-rose' : (isBlocked ? 'text-amber' : 'text-slate'))}" title="${badgeTitle ? escapeHtml(badgeTitle) : '21-Day forecast target horizon'}">
          <span class="t-icon">${isBlocked ? '🛡️' : (isRiskGate ? '⚠️' : '⏱️')}</span>
          <span class="t-text">${timelineInfo}</span>
        </div>
      </div>

      <div class="asset-card-actions">
        <button class="btn btn-secondary btn-sm btn-view-fc" data-asset="${asset.id}">Forecast</button>
        <button class="btn btn-view-studio btn-sm btn-card-studio" data-asset="${asset.id}" title="Optimize native features and backtest in Model Studio">🔬 Studio</button>
        <button class="btn btn-history btn-sm btn-view-hist" data-asset="${asset.id}">📈 History</button>
        <button class="btn btn-discord btn-sm btn-dispatch-card" data-asset="${asset.id}" title="Send signal card to Discord">💬 Post</button>
      </div>
    `;

    // Target Selection button
    const btnTarget = card.querySelector('.asset-card-select-btn');
    if (btnTarget) {
      btnTarget.addEventListener('click', (e) => {
        e.stopPropagation();
        toggleTargetAsset(asset.id);
      });
    }

    // Attach button events
    card.querySelector('.btn-view-fc').addEventListener('click', () => {
      HubState.selectedAsset = asset.id;
      updateActivePresetLabel();
      const sel = document.getElementById('forecast-asset-select');
      if (sel) sel.value = asset.id;
      switchTab('tab-forecast');
    });

    card.querySelector('.btn-card-studio').addEventListener('click', () => {
      HubState.selectedAsset = asset.id;
      updateActivePresetLabel();
      const selBt = document.getElementById('bt-asset-select');
      if (selBt) selBt.value = asset.id;
      const selOpt = document.getElementById('cfg-opt-asset-select');
      if (selOpt) selOpt.value = asset.id;
      updateTuningBadge(asset.id);
      loadCachedBacktest(asset.id);
      switchTab('tab-backtest');
    });

    const accStrip = card.querySelector('.asset-accuracy-strip');
    if (accStrip) {
      accStrip.style.cursor = 'pointer';
      accStrip.title = 'Click to open Backtest & Model Studio for this asset';
      accStrip.addEventListener('click', () => {
        HubState.selectedAsset = asset.id;
        updateActivePresetLabel();
        const selBt = document.getElementById('bt-asset-select');
        if (selBt) selBt.value = asset.id;
        const selOpt = document.getElementById('cfg-opt-asset-select');
        if (selOpt) selOpt.value = asset.id;
        updateTuningBadge(asset.id);
        loadCachedBacktest(asset.id);
        switchTab('tab-backtest');
      });
    }

    card.querySelector('.btn-view-hist').addEventListener('click', () => {
      openHistoryModal(asset.id);
    });

    card.querySelector('.btn-dispatch-card').addEventListener('click', () => {
      dispatchDiscord(asset.id);
    });

    container.appendChild(card);
  });
}

// --- Forecast & Trade Card Engine ---

// --- Forecast & Trade Card Engine ---

let _allocInFlight = false;
async function renderAllocationWidget() {
  const summaryEl = document.getElementById('alloc-summary');
  const rowsEl = document.getElementById('alloc-rows');
  const notesEl = document.getElementById('alloc-notes');
  if (!summaryEl || !rowsEl || _allocInFlight) return;
  _allocInFlight = true;
  try {
    const res = await fetch('/api/allocation');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const a = await res.json();
    const s = a.summary || {};
    const usd = (v) => `$${Number(v || 0).toLocaleString(undefined, { maximumFractionDigits: 2 })}`;
    rowsEl.replaceChildren();
    if (!a.allocations || a.allocations.length === 0) {
      summaryEl.textContent = `No active trades to size. Keep ${usd(a.capital)} in cash.`;
    } else {
      summaryEl.textContent =
        `Margin ${usd(s.total_margin_usd)} of ${usd(a.capital)} (${usd(s.cash_reserve_usd)} cash) | ` +
        `worst case if all stops hit: -${usd(s.portfolio_heat_usd)} (${s.portfolio_heat_pct}%) | ` +
        `expected 21d: ${usd(s.expected_return_usd_21d)}`;
      a.allocations.forEach((r) => {
        const row = document.createElement('div');
        row.className = 'k-metric';
        const lbl = document.createElement('span');
        lbl.className = 'k-lbl';
        lbl.textContent = `${r.asset_id} ${r.direction}${r.edge_proven ? '' : ' (probe, edge unproven)'}`;
        const val = document.createElement('span');
        val.className = 'k-val text-emerald';
        val.textContent = `${usd(r.margin_usd)} margin`;
        const sub = document.createElement('span');
        sub.className = 'k-sub';
        sub.textContent = `notional ${usd(r.notional_usd)} | risk ${usd(r.risk_usd)} (${r.risk_pct}%) | p_win ${(r.p_win_used * 100).toFixed(1)}%`;
        row.append(lbl, val, sub);
        rowsEl.appendChild(row);
      });
    }
    if (notesEl) {
      const bind = (s.binding_constraints || []).join('; ');
      notesEl.textContent = (bind ? `Limits hit: ${bind}. ` : '') + (a.assumptions || '');
    }
  } catch (e) {
    summaryEl.textContent = `Allocation unavailable: ${e.message}`;
  } finally {
    _allocInFlight = false;
  }
}

// Forecast range: since 2026-10-02 the calibrated 21-day band from volatility-routed experts IS the fan's P5 / P25 / P75 / P95 and the card's stop-loss
// (signal.range_source === 'moe'); the KNN's old band is shown for comparison. Scored on the forward ledger.
function renderMoeCard(signal) {
  const card = document.getElementById('moe-card');
  const legend = document.getElementById('legend-moe');
  const moe = signal && signal.moe_forecast;
  if (!card) return;
  renderRangeLegend(signal);
  if (!moe || !moe.terminal_pct) {
    card.style.display = 'none';
    return;
  }
  const f = (x, d = 1) => (typeof x === 'number' && isFinite(x)) ? `${x >= 0 ? '+' : ''}${x.toFixed(d)}%` : 'n/a';
  const usedByFan = signal.range_source === 'moe';
  const avgFan = signal.range_source === 'timescales';
  const srcTag = document.getElementById('moe-source-tag');
  if (srcTag) srcTag.textContent = usedByFan ? 'mixture of experts: the range the fan, the stop-loss and the card use'
    : (avgFan ? 'mixture of experts (shown for comparison: the fan and the stop-loss use the average of the KNNs)' : 'mixture of experts (shown for comparison: this run kept the KNN band)');
  const t = moe.terminal_pct;
  const set = (id, html) => { const el = document.getElementById(id); if (el) el.innerHTML = html; };
  set('moe-range-line', `5%: <strong>${f(t.p5)}</strong> &nbsp;|&nbsp; 25%: ${f(t.p25)} &nbsp;|&nbsp; median <strong>${f(t.p50)}</strong> &nbsp;|&nbsp; 75%: ${f(t.p75)} &nbsp;|&nbsp; 95%: <strong>${f(t.p95)}</strong> &nbsp;<span style="color:#94A3B8">(from the last closed bar ${moe.as_of}; a 90% range, not a forecast of direction)</span>`);
  const k = moe.knn_band;
  if (k && typeof k.p5_pct === 'number') {
    const ratio = (moe.width_vs_knn != null) ? ` The KNN fan is ${moe.width_vs_knn >= 1 ? 'narrower' : 'wider'} by a factor of ${(moe.width_vs_knn >= 1 ? moe.width_vs_knn : 1 / moe.width_vs_knn).toFixed(2)}.` : '';
    const above = k.p5_pct > 0 ? ' <strong style="color:#FBBF24">Its 5% line was above today\'s price: it claimed a 95% chance of a rise.</strong>' : '';
    const why = (usedByFan || avgFan) ? '' : ` <strong style="color:#FBBF24">This run kept the KNN band${signal.range_note ? ` (${signal.range_note})` : ''}.</strong>`;
    set('moe-vs-knn-line', `${usedByFan ? 'Previous KNN band' : (avgFan ? 'Daily KNN&#39;s own band' : 'KNN band')} (p5 to p95): ${f(k.p5_pct)} to ${f(k.p95_pct)}.${ratio}${above}${why}`);
  } else {
    set('moe-vs-knn-line', '');
  }
  const r = moe.regime || {};
  const g = (moe.experts && moe.experts.groups) || {};
  const names = { A: 'plain analogs', T: 'trust-weighted analogs', N: 'neural', B: 'empirical shape', V: 'volatility model' };
  const mix = Object.entries(g).sort((a, b) => b[1] - a[1]).map(([key, w]) => `${names[key] || key} ${(w * 100).toFixed(0)}%`).join(', ');
  const pct = (x) => (typeof x === 'number') ? `${Math.round(x * 100)}th pct` : 'n/a';
  set('moe-regime-line', `Volatility regime: ${assetLabel(signal)} <strong>${r.asset_regime || 'n/a'}</strong> (${pct(r.asset_pct)}), market <strong>${r.global_regime || 'n/a'}</strong> (${pct(r.global_pct)}) &nbsp;|&nbsp; experts called: ${mix || 'n/a'}${moe.stale ? ' &nbsp;|&nbsp; <strong style="color:#FBBF24">stale: retrain</strong>' : ''}`);
  const ev = moe.evidence || {};
  const pooled = ev.pooled, asset = ev.asset;
  const parts = [];
  if (asset && typeof asset.cov90_pct === 'number') {
    parts.push(`${signal.asset_id || 'this asset'}, out of time ${ev.years || ''}: the 90% band held ${asset.cov90_pct.toFixed(0)}% of outcomes${typeof asset.knn_cov90_pct === 'number' ? ` (plain-KNN-style band: ${asset.knn_cov90_pct.toFixed(0)}%)` : ''}`);
  }
  if (pooled && typeof pooled.pinball_gain_vs_knn_pct === 'number') {
    parts.push(`all nine assets: ${pooled.pinball_gain_vs_knn_pct >= 0 ? '+' : ''}${pooled.pinball_gain_vs_knn_pct.toFixed(1)}% better range score than the plain KNN band`);
  }
  const rs = signal.regime_context && signal.regime_context.live_track && signal.regime_context.live_track.range_scorecard;
  if (rs && rs.rows > 0 && rs.moe && rs.knn) {
    parts.push(`live since go-live: ${rs.independent_windows} independent windows resolved, the 90% band held ${rs.moe.coverage90_pct}% (KNN fan ${rs.knn.coverage90_pct}%), verdict ${String(rs.verdict).startsWith('withheld') ? 'withheld until 100 windows' : 'available'}`);
  } else {
    parts.push('live record: nothing resolved yet (the first outcomes arrive about 2026-10-31)');
  }
  parts.push(avgFan ? '<em>a range, not a direction; this run the fan, take-profit and stop-loss come from the average of the KNNs</em>'
    : '<em>a range, not a direction: no direction skill; the KNN still makes the call and sets the take-profit</em>');
  set('moe-evidence-line', parts.join(' &nbsp;|&nbsp; '));
  const body = document.getElementById('moe-analogs-body');
  if (body) {
    const sim = (x) => (typeof x === 'number') ? x.toFixed(2) : '–';
    body.innerHTML = (moe.analogs || []).map(a => `<tr style="border-top: 1px solid rgba(255,255,255,0.06);"><td style="padding: 3px 6px;">${a.asset}</td><td style="padding: 3px 6px;">${a.date}</td><td style="padding: 3px 6px;">${a.trust_pct}%</td><td style="padding: 3px 6px;">${sim(a.sim_shape)}</td><td style="padding: 3px 6px;">${sim(a.sim_indicators)}</td><td style="padding: 3px 6px;">${sim(a.sim_context)}</td><td style="padding: 3px 6px;">${f(a.fwd21_pct)}</td></tr>`).join('');
  }
  card.style.display = 'block';
}

// Legend for the fan's lines: where the band comes from this run (the KNN average, the mixture of experts or the daily KNN's own band).
function renderRangeLegend(signal) {
  const src = signal && signal.range_source;
  const n = (signal && signal.fan_knns && signal.fan_knns.length) || 0;
  const tag = src === 'timescales' ? `, average of ${n} KNNs` : (src === 'moe' ? ', mixture of experts' : '');
  const l90 = document.getElementById('legend-range-90');
  const l50 = document.getElementById('legend-range-50');
  const lmed = document.getElementById('legend-median');
  if (l90) l90.textContent = `90% Limits (P5 / P95)${tag}`;
  if (l50) l50.textContent = `50% Core (P25 / P75)${tag}`;
  if (lmed) lmed.textContent = src === 'timescales' ? `Median (P50), average of ${n} KNNs` : 'Median (P50)';
  const legend = document.getElementById('legend-moe');
  const lbl = document.getElementById('legend-moe-label');
  if (legend) legend.style.display = (src === 'moe' || src === 'timescales') && signal.knn_fan ? 'inline-flex' : 'none';
  if (lbl) lbl.textContent = src === 'timescales' ? 'Daily KNN alone (median, P5 / P95)' : 'Previous KNN band (P5 / P95)';
}

// Timescale KNNs (MATLAB multiscale_knn.m / stride_knn.m): weekly (Friday closes) and 2- to 6-bar (every k-th daily close), their
// agreement, and each one's walk-forward record for this asset. When signal.range_source === 'timescales' the fan is their average.
function renderMultiscaleBar(signal) {
  const bar = document.getElementById('multiscale-info-bar');
  const ms = signal && signal.multiscale_knn;
  const f = (x) => (typeof x === 'number' && isFinite(x)) ? `${x >= 0 ? '+' : ''}${x.toFixed(1)}%` : 'n/a';
  const set = (id, html) => { const el = document.getElementById(id); if (el) el.innerHTML = html; };
  const show = (id, on) => { const el = document.getElementById(id); if (el) el.style.display = on ? 'inline-flex' : 'none'; };
  if (!ms) { if (bar) bar.style.display = 'none'; show('legend-ms-weekly', false); show('legend-ms-strides', false); return; }

  const w = ms.weekly;
  const wOk = !!(w && w.available);
  show('legend-ms-weekly', wOk);
  if (wOk) {
    const knots = (w.knot_dates || []).map((d, i) => `${d} ${Number(w.knot_mean[i]).toLocaleString(undefined, { maximumFractionDigits: 2 })}`).join(', ');
    set('multiscale-weekly-line', `<strong style="color:${MULTISCALE_STYLES.weekly.color}">Weekly</strong> (Friday closes, ${w.k} closest of ${w.library} past windows): `
      + `mean <strong>${f(w.ret_mean_pct)}</strong> / median <strong>${f(w.ret_median_pct)}</strong>, 90% band ${f(w.ret_p5_pct)} to ${f(w.ret_p95_pct)}, ${Math.round(w.analogs_up_pct)}% of analogs up`
      + `<span style="color:#94A3B8"> &nbsp;|&nbsp; predicted Friday closes (mean): ${knots}</span>`);
  } else {
    set('multiscale-weekly-line', w ? `<strong>Weekly</strong>: not available (${w.note || 'too little history'})` : '');
  }

  const strides = [2, 3, 4, 5, 6].map(k => [k, ms[`s${k}`]]).filter(([, r]) => r);
  const sOk = strides.filter(([, r]) => r.available);
  show('legend-ms-strides', sOk.length > 0);
  set('multiscale-strides-line', sOk.length
    ? `<strong style="color:${MULTISCALE_STYLES.strides.color}">2- to 6-bar</strong> (every k-th daily close, 20 analogs each, at least 21 bars apart): `
      + sOk.map(([k, r]) => `${k}-bar <strong>${f(r.ret_mean_pct)}</strong> <span style="color:#94A3B8">(median ${f(r.ret_median_pct)}, 90% ${f(r.ret_p5_pct)} to ${f(r.ret_p95_pct)})</span>`).join(' &nbsp;·&nbsp; ')
    : (strides.length ? `<strong>2- to 6-bar</strong>: not available (${strides[0][1].note || 'too little history'})` : ''));

  const ag = ms.agreement;
  const names = { daily: 'daily', weekly: 'weekly', s2: '2-bar', s3: '3-bar', s4: '4-bar', s5: '5-bar', s6: '6-bar' };
  let agTxt = '';
  if (ag && ag.n_voices) {
    const votes = (ag.voices || []).map((v, i) => `${names[v] || v} ${ag.votes[i] > 0 ? '▲' : (ag.votes[i] < 0 ? '▼' : '–')}`).join(', ');
    agTxt = `Agreement: <strong>${ag.n_up} of ${ag.n_voices}</strong> KNNs point up${ag.all_agree ? ' (all agree)' : ''} <span style="color:#94A3B8">(${votes})</span>`;
  }
  const gateOn = !(HubState.settings && HubState.settings.timescale_agreement_gate === false);
  const fanTxt = (signal.range_source === 'timescales'
    ? ` &nbsp;|&nbsp; <strong>The fan is the average of ${(signal.fan_knns || []).length} KNNs' lines; take-profit = its P95 (P5 for a short), stop = its P5 (P95), minimum risk:reward 1:1.0</strong>`
    : ` &nbsp;|&nbsp; the fan does not use them this run${signal.range_note ? ` (${signal.range_note})` : ''}`)
    + (gateOn ? ' &nbsp;|&nbsp; <strong>agreement gate on</strong>: the daily vote becomes a trade only when all 7 point its way'
      : ' &nbsp;|&nbsp; agreement gate off: the daily vote decides alone');
  set('multiscale-agreement-line', agTxt + fanTxt);

  const ev = [];
  [['weekly', 'weekly'], ...[2, 3, 4, 5, 6].map(k => [`s${k}`, `${k}-bar`])].forEach(([key, label]) => {
    const e = ms[key] && ms[key].evidence;
    const m = e && e.mean;
    if (m && m.available) {
      const band = (typeof e.band90_held_pct === 'number') ? `, 90% band held ${e.band90_held_pct}%` : '';
      ev.push(`${label} ${m.accuracy_pct}% vs ${m.always_long_pct}%${band}`);
    }
  });
  set('multiscale-evidence-line', (ev.length ? `Walk-forward, ${assetLabel(signal)} (right on direction vs always long): ${ev.join(' &nbsp;·&nbsp; ')} &nbsp;|&nbsp; ` : '')
    + '<em>scored live on the forward ledger</em>');
  if (bar) bar.style.display = (wOk || sOk.length) ? 'flex' : 'none';
}

function assetLabel(signal) {
  return signal && signal.asset_id ? signal.asset_id : 'asset';
}

function renderForecastSignal(signal) {
  if (!signal) return;
  const assetId = signal.asset_id || HubState.selectedAsset;
  const panelTitle = document.getElementById('fc-panel-title');
  const regimeBadge = document.getElementById('fc-regime-badge');
  const asciiDisplay = document.getElementById('ascii-card-display');
  const cardGlow = document.getElementById('trade-card-glow');
  const dirBadge = document.getElementById('card-dir-badge');

  if (panelTitle) panelTitle.textContent = `${assetId} Analog Trajectory Projection`;
  if (regimeBadge) {
    regimeBadge.textContent = `${signal.regime_name || 'Regime ' + signal.regime} (Regime ${signal.regime})`;
    regimeBadge.className = `badge ${signal.regime === 1 ? 'badge-neutral' : (signal.regime === 2 ? 'badge-long' : 'badge-short')}`;
  }

  // 1. Update Prediction Timeline & Horizon Metadata
  const sigDate = signal.date || new Date().toISOString().substring(0, 10);
  const exitDate = (signal.dates && signal.dates.length > 0) ? signal.dates[signal.dates.length - 1] : '+21 Days';
  const entryPr = signal.entry_price ? `$${Number(signal.entry_price).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}` : '$--';

  const cardTsPill = document.getElementById('card-timestamp-pill');
  if (cardTsPill) cardTsPill.textContent = `📅 Prediction: ${sigDate}`;

  const fcTsPill = document.getElementById('fc-timestamp-pill');
  const fcTimesfmPill = document.getElementById('fc-timesfm-pill');
  const legendTimesfm = document.getElementById('legend-timesfm');

  if (signal.timesfm_validation && fcTimesfmPill) {
    const tfmDesc = document.getElementById('timesfm-status-desc');
    const val = signal.timesfm_validation;
    if (tfmDesc) {
      const sign = val.blended_return_pct >= 0 ? '+' : '';
      const agreeText = val.agreement.includes('AGREE') ? 'Strong Consensus Confirmation' : (val.agreement.includes('SHORT') ? 'Contrarian Short flag (information only, not a veto)' : 'Model Divergence');
      tfmDesc.innerHTML = `OmniKNN 70% + TimesFM 30% Blended Return: <strong>${sign}${val.blended_return_pct}%</strong> | Stance: <strong>${val.agreement}</strong> (${agreeText}) | Conviction Multiplier: <strong>${val.confidence_multiplier}x</strong>`;
    }
    const sign = val.blended_return_pct >= 0 ? '+' : '';
    const agreeIcon = val.agreement.includes('AGREE') ? '🟢' : '⚠️';
    fcTimesfmPill.textContent = `🤖 TimesFM 70/30: ${sign}${val.blended_return_pct}% ${agreeIcon} (${val.agreement})`;
    fcTimesfmPill.style.display = 'inline-flex';
  } else if (fcTimesfmPill) {
    fcTimesfmPill.style.display = 'none';
  }

  // Pretrained global network: a third voice next to the KNN and TimesFM. Information only; judged on the forward ledger.
  const nnBar = document.getElementById('nn-info-bar');
  const nnDesc = document.getElementById('nn-status-desc');
  if (nnBar && nnDesc) {
    const nn = signal.nn_forecast;
    if (nn && typeof nn.p_up === 'number') {
      const stale = nn.stale ? ' | <strong>stale: retrain</strong>' : '';
      nnDesc.innerHTML = `P(up over 21 bars) <strong>${(nn.p_up * 100).toFixed(1)}%</strong> (${nn.direction}; ${nn.n_models} models, trained on data to ${nn.trained_through || '?'})${stale} | <em>information only: no demonstrated timing skill, scored on the forward ledger</em>`;
      nnBar.style.display = 'flex';
    } else {
      nnBar.style.display = 'none';
    }
  }

  renderMoeCard(signal);
  renderMultiscaleBar(signal);

  if (legendTimesfm) {
    legendTimesfm.style.display = (signal.timesfm_forecast && signal.timesfm_forecast.trajectory) ? 'inline-flex' : 'none';
  }
  if (fcTsPill) fcTsPill.textContent = `📅 Prediction: ${sigDate} (21D Horizon)`;

  const metaDate = document.getElementById('meta-sig-date');
  if (metaDate) metaDate.textContent = sigDate;

  const metaHorizon = document.getElementById('meta-sig-horizon');
  if (metaHorizon) metaHorizon.textContent = '21 Days';

  const metaExit = document.getElementById('meta-sig-exit');
  if (metaExit) metaExit.textContent = exitDate;

  const metaEntry = document.getElementById('meta-sig-entry');
  if (metaEntry) metaEntry.textContent = entryPr;

  const acc = signal.historical_accuracy || {};
  const metaAcc = document.getElementById('meta-sig-accuracy');
  const fcAccPill = document.getElementById('fc-accuracy-pill');
  if (acc && acc.available && acc.directional_accuracy_pct > 0) {
    if (metaAcc) {
      metaAcc.textContent = `${acc.directional_accuracy_pct.toFixed(1)}%`;
      const level = acc.edge_status && acc.edge_status.level;
      // Green only when the walk-forward check also supports an edge; a bare backtest number is not enough.
      metaAcc.className = `exec-val ${level === 'supported' ? 'text-emerald' : (level === 'no_edge' ? 'text-rose' : 'text-amber')}`;
      metaAcc.title = `Backtest on ${acc.active_trades} trades over the last 20% of history (PF: ${acc.profit_factor}); `
        + 'thresholds were tuned on earlier data, but the sample is small and one lucky stretch can dominate. '
        + 'See Walk-Forward Accuracy for the honest figure.';
    }
    if (fcAccPill) {
      const wfTxt = (acc.walk_forward_accuracy_pct != null)
        ? ` · Walk-forward ${Number(acc.walk_forward_accuracy_pct).toFixed(1)}% (${acc.walk_forward_independent_trades ?? '?'} trades)`
        : '';
      fcAccPill.textContent = `🎯 Backtest ${acc.directional_accuracy_pct.toFixed(1)}% (${acc.active_trades} trades)${wfTxt}`;
      fcAccPill.title = 'Backtest = last 20% of history, thresholds tuned earlier. Walk-forward = thresholds re-tuned before each test block; the honest figure. Compare with a direction-blind caller before trusting either.';
    }
  } else {
    if (metaAcc) {
      metaAcc.textContent = 'Calibrating...';
      metaAcc.className = 'exec-val text-slate';
    }
    if (fcAccPill) {
      fcAccPill.textContent = '🎯 Backtest Accuracy: not available yet';
    }
  }
  renderTrustStrip(acc, signal.regime_context);

  const metaStatus = document.getElementById('meta-sig-status');
  if (metaStatus) {
    if (signal.position_blocked) {
      if (signal.position_block_code === 'already_open' || signal.already_open) {
        metaStatus.textContent = 'Position Already Open (HOLD)';
        metaStatus.className = 'exec-val text-amber';
      } else if (signal.position_block_code === 'cluster_cap') {
        metaStatus.textContent = 'Blocked (Cluster Full)';
        metaStatus.className = 'exec-val text-slate';
      } else {
        metaStatus.textContent = signal.status_badge || 'Blocked (Limit)';
        metaStatus.className = 'exec-val text-slate';
      }
    } else if (signal.direction === 'ABSTAIN') {
      if (signal.risk_gate || signal.status_badge === 'ABSTAIN (Risk Gate)') {
        metaStatus.textContent = 'Abstain (Risk Gate)';
        metaStatus.className = 'exec-val text-amber';
      } else {
        metaStatus.textContent = 'Abstaining (Safe)';
        metaStatus.className = 'exec-val text-slate';
      }
    } else if (signal.direction === 'LONG') {
      metaStatus.textContent = 'Active LONG ▲';
      metaStatus.className = 'exec-val text-emerald';
    } else if (signal.direction === 'SHORT') {
      metaStatus.textContent = 'Active SHORT ▼';
      metaStatus.className = 'exec-val text-rose';
    } else {
      metaStatus.textContent = 'Abstaining (Safe)';
      metaStatus.className = 'exec-val text-slate';
    }
  }

  // Clear overlays if asset switched
  if (HubState._lastRenderedAsset && HubState._lastRenderedAsset !== assetId) {
    HubState.activeOverlays.clear();
    clearAllAnalogOverlaysFromChart();
  }
  HubState._lastRenderedAsset = assetId;

  // 2. Render Fan Chart if in forecast mode
  if (HubState.activeHorizon === 'forecast') {
    renderForecastChart(signal, HubState.activeOverlays);
  }
  updateActiveOverlaysLegend(signal);

  // 3. Render ASCII Card
  if (asciiDisplay) {
    asciiDisplay.textContent = signal.card_text || 'No trade card available.';
  }

  // 4. Update Direction Badge & Glow
  const dir = signal.direction || 'ABSTAIN';
  const isBlocked = !!signal.position_blocked;
  const isRiskGate = dir === 'ABSTAIN' && (signal.risk_gate || signal.status_badge === 'ABSTAIN (Risk Gate)');

  if (dirBadge) {
    if (isBlocked) {
      const bText = (signal.position_block_code === 'already_open' || signal.already_open) ? '[HOLD]' : (signal.position_block_code === 'cluster_cap' ? '[BLOCKED (Cluster)]' : '[BLOCKED]');
      dirBadge.textContent = bText;
      dirBadge.className = `card-direction-badge ${(signal.position_block_code === 'already_open' || signal.already_open) ? 'badge-hold' : 'badge-blocked'}`;
      dirBadge.title = signal.governance_note || '';
    } else if (isRiskGate) {
      dirBadge.textContent = '[ABSTAIN (Risk Gate)]';
      dirBadge.className = 'card-direction-badge badge-abstain badge-risk-gate';
      dirBadge.title = signal.risk_gate || '';
    } else {
      dirBadge.textContent = `[${dir}]`;
      dirBadge.className = `card-direction-badge ${dir === 'LONG' ? 'badge-long' : (dir === 'SHORT' ? 'badge-short' : 'badge-abstain')}`;
      dirBadge.title = '';
    }
  }
  if (cardGlow) {
    if (isBlocked) {
      cardGlow.className = `card-glow-border ${(signal.position_block_code === 'already_open' || signal.already_open) ? 'glow-hold' : 'glow-blocked'}`;
    } else if (isRiskGate) {
      cardGlow.className = 'card-glow-border';
    } else {
      cardGlow.className = `card-glow-border ${dir === 'LONG' ? 'glow-long' : (dir === 'SHORT' ? 'glow-short' : '')}`;
    }
  }

  // 5. Position size: margin as % of capital (Settings), and what the stop-loss / take-profit do to the capital
  const ps = signal.position_size || null;
  const pctTxt = (v) => `${v > 0 ? '+' : ''}${Number(v || 0).toFixed(1)}%`;
  const elKPosUsd = document.getElementById('k-pos-usd');
  if (elKPosUsd) elKPosUsd.textContent = ps ? `${ps.margin_pct}%` : 'No trade';
  const elKPosPct = document.getElementById('k-pos-pct');
  if (elKPosPct) elKPosPct.textContent = ps
    ? `of capital | notional ${ps.notional_pct}%${ps.short_probe_scale ? ' (short probe)' : ''}${ps.trend_label ? ` | base ${ps.base_margin_pct}% x${ps.trend_mult} ${ps.trend_mult >= 1 ? 'with' : 'against'} the 200-day trend` : ''}`
    : 'Capital stays in cash';
  const elKRiskUsd = document.getElementById('k-risk-usd');
  if (elKRiskUsd) elKRiskUsd.textContent = ps ? pctTxt(ps.loss_at_stop_pct) : '--';
  const elKRiskPct = document.getElementById('k-risk-pct');
  if (elKRiskPct) elKRiskPct.textContent = ps ? `of capital (take-profit ${pctTxt(ps.gain_at_tp_pct)})` : 'of capital';
  const elKLev = document.getElementById('k-leverage');
  if (elKLev) elKLev.textContent = ps ? `${ps.leverage}x` : '--';

  renderAllocationWidget();

  // 6. Update Fakeout Radar
  const fakeout = signal.fakeout_analysis || {};
  const foBadge = document.getElementById('fakeout-badge');
  const foDesc = document.getElementById('fakeout-desc');
  if (foBadge) {
    foBadge.textContent = fakeout.active ? fakeout.direction : 'NORMAL';
    foBadge.className = `badge ${fakeout.active ? (fakeout.direction?.includes('BULLISH') ? 'badge-long' : 'badge-short') : 'badge-neutral'}`;
  }
  if (foDesc) {
    foDesc.textContent = fakeout.description || 'Normal market structure.';
  }
  const elFoRsi = document.getElementById('fakeout-rsi');
  if (elFoRsi) elFoRsi.textContent = `RSI(14): ${fakeout.rsi_14 || '--'}`;
  const elFoBbUp = document.getElementById('fakeout-bb-up');
  if (elFoBbUp) elFoBbUp.textContent = `Upper BB: $${(fakeout.upper_bb || 0).toLocaleString()}`;
  const elFoBbDn = document.getElementById('fakeout-bb-dn');
  if (elFoBbDn) elFoBbDn.textContent = `Lower BB: $${(fakeout.lower_bb || 0).toLocaleString()}`;

  // 7. Update Top Analogs Table
  const analogsTbody = document.getElementById('analogs-table-body');
  if (analogsTbody && signal.primary_analogs) {
    analogsTbody.innerHTML = '';
    signal.primary_analogs.forEach(ana => {
      const isOverlaid = HubState.activeOverlays.has(ana.rank);
      const colorObj = getAnalogOverlayColor(ana.rank);
      const tr = document.createElement('tr');
      tr.className = `analog-row ${isOverlaid ? 'row-overlaid' : ''}`;
      tr.style.setProperty('--row-accent', colorObj.border);
      tr.setAttribute('data-rank', String(ana.rank));

      const retCls = ana.terminal_return_pct >= 0 ? 'text-emerald' : 'text-rose';
      const retSign = ana.terminal_return_pct >= 0 ? '+' : '';
      const simVal = (ana.similarity > 1 ? ana.similarity : ana.similarity * 100).toFixed(1);

      tr.innerHTML = `
        <td class="td-overlay-action">
          <button type="button" class="btn-analog-overlay ${isOverlaid ? 'active' : ''}" data-rank="${ana.rank}" style="${isOverlaid ? `--overlay-accent: ${colorObj.border};` : ''}" title="${isOverlaid ? 'Remove trajectory overlay from chart' : 'Overlay 21-day historical trajectory onto chart'}">
            <span class="overlay-icon">${isOverlaid ? '✓' : '+'}</span>
            <span class="overlay-txt">${isOverlaid ? 'Overlaid' : 'Overlay'}</span>
          </button>
        </td>
        <td><strong>#${ana.rank}</strong></td>
        <td><strong>${ana.date}</strong></td>
        <td><span class="text-indigo font-mono">${simVal}%</span></td>
        <td class="${retCls} font-mono">${retSign}${ana.terminal_return_pct.toFixed(2)}%</td>
        <td><span class="badge ${ana.terminal_return_pct >= 0 ? 'badge-long' : 'badge-short'}">${ana.terminal_return_pct >= 0 ? 'UP ↗' : 'DOWN ↘'}</span></td>
      `;

      // Clicking button or row toggles overlay
      const btn = tr.querySelector('.btn-analog-overlay');
      if (btn) {
        btn.addEventListener('click', (e) => {
          e.stopPropagation();
          handleToggleAnalogOverlay(ana.rank, signal);
        });
      }

      tr.addEventListener('click', (e) => {
        handleToggleAnalogOverlay(ana.rank, signal);
      });

      analogsTbody.appendChild(tr);
    });
  }
}

function handleToggleAnalogOverlay(rank, signal) {
  if (!signal) {
    signal = HubState.signalsCache[HubState.selectedAsset];
  }
  if (!signal || !signal.primary_analogs) return;

  const ana = signal.primary_analogs.find(a => a.rank === rank);
  if (!ana) return;

  const entryPrice = signal.entry_price || 0;
  const isCurrentlyOverlaid = HubState.activeOverlays.has(rank);

  if (isCurrentlyOverlaid) {
    HubState.activeOverlays.delete(rank);
    toggleAnalogOverlayOnChart(ana, entryPrice, false);
  } else {
    // If not in forecast view, switch to forecast horizon so user can see it!
    if (HubState.activeHorizon !== 'forecast') {
      const forecastBtn = document.querySelector('.tf-btn[data-tf="forecast"]');
      if (forecastBtn) forecastBtn.click();
    }
    HubState.activeOverlays.add(rank);
    toggleAnalogOverlayOnChart(ana, entryPrice, true);
  }

  updateAnalogTableOverlayStates();
  updateActiveOverlaysLegend(signal);
}

function updateAnalogTableOverlayStates() {
  const rows = document.querySelectorAll('#analogs-table-body tr.analog-row');
  rows.forEach(tr => {
    const rank = parseInt(tr.getAttribute('data-rank'));
    const isOverlaid = HubState.activeOverlays.has(rank);
    const btn = tr.querySelector('.btn-analog-overlay');
    const icon = tr.querySelector('.overlay-icon');
    const txt = tr.querySelector('.overlay-txt');
    const colorObj = getAnalogOverlayColor(rank);

    if (isOverlaid) {
      tr.classList.add('row-overlaid');
      if (btn) {
        btn.classList.add('active');
        btn.style.setProperty('--overlay-accent', colorObj.border);
        btn.title = 'Remove trajectory overlay from chart';
        if (icon) icon.textContent = '✓';
        if (txt) txt.textContent = 'Overlaid';
      }
    } else {
      tr.classList.remove('row-overlaid');
      if (btn) {
        btn.classList.remove('active');
        btn.style.removeProperty('--overlay-accent');
        btn.title = 'Overlay 21-day historical trajectory onto chart';
        if (icon) icon.textContent = '+';
        if (txt) txt.textContent = 'Overlay';
      }
    }
  });
}

/**
 * Honest track record + market context strip on the trade card.
 * `acc` is the signal's historical_accuracy (edge_status, walk-forward numbers), `ctx` its regime_context.
 * Everything shown is walk-forward and always next to the number it has to beat.
 */
function renderTrustStrip(acc, ctx) {
  const set = (id, text, cls, title) => {
    const el = document.getElementById(id);
    if (!el) return;
    el.textContent = text;
    el.className = `exec-val exec-wrap ${cls}`;
    el.title = title || '';
  };
  const levelCls = { no_edge: 'text-rose', unproven: 'text-amber', supported: 'text-emerald' };

  const edge = acc && acc.edge_status;
  if (edge) {
    set('meta-edge-status', edge.label, levelCls[edge.level] || 'text-slate', edge.reason);
  } else {
    set('meta-edge-status', '--', 'text-slate', 'Run a Scenario 2 full reset to build the walk-forward validation.');
  }

  if (acc && acc.walk_forward_accuracy_pct != null) {
    const ci = acc.walk_forward_ci95 || {};
    const blind = acc.walk_forward_baseline_pct;
    set('meta-wf-accuracy',
      `${Number(acc.walk_forward_accuracy_pct).toFixed(1)}% on ${acc.walk_forward_independent_trades} trades (blind guess: ${blind != null ? blind + '%' : '--'})`,
      edge ? (levelCls[edge.level] || 'text-slate') : 'text-slate',
      `95% CI ${ci.low}-${ci.high}%. Always long would have scored ${acc.always_long_pct ?? '--'}% over the same period.`);
  } else {
    set('meta-wf-accuracy', '--', 'text-slate', 'No walk-forward result yet.');
  }

  if (!ctx) {
    set('meta-context', 'Not built yet', 'text-slate', 'The market-context model is fitted after each Scenario 2 (full reset) run.');
    set('meta-context-record', '--', 'text-slate', '');
    return;
  }
  const pUp = (ctx.p_up_context * 100).toFixed(0);
  const fav = ctx.context === 'FAVORABLE';
  set('meta-context', `${fav ? 'Favorable' : 'Neutral'} · P(up) ${pUp}%`, fav ? 'text-emerald' : 'text-slate',
    `Model P(up in 21 days) from volatility, credit, curve, dollar and rotation as of ${ctx.panel_date}. `
    + `Favorable = top 30% of this asset's own history. ${ctx.note}`);

  // Live forward test (journal/forward_ledger.csv): what happened to readings logged since the model was fitted.
  const lt = ctx.live_track || {};
  let liveTxt = '';
  if (lt.resolved_rows > 0 && lt.favorable && lt.favorable.rows > 0 && lt.all_rows) {
    liveTxt = ` Live since ${lt.first_logged}: favorable rose ${lt.favorable.up_rate_pct}% (${lt.favorable.rows} rows, ~${lt.favorable.independent_trades} independent) vs ${lt.all_rows.up_rate_pct}% for all. ${lt.status || ''}`;
  } else if (lt.logged_rows > 0) {
    liveTxt = ` Live forward test running: ${lt.logged_rows} readings logged since ${lt.first_logged}, first outcomes expected ${lt.first_resolved_expected}.`;
  }

  const up = ctx.historical_up_rate_pct;
  const n = ctx.historical_independent_trades;
  const ci = ctx.historical_ci95 || {};
  const base = ctx.base_rate_pct;
  const scope = ctx.historical_scope ? ` [${ctx.historical_scope}]` : '';
  const tierLabel = { HIGH: 'Context + KNN long', CONTEXT_ONLY: 'Context favorable', NONE: 'No alignment' }[ctx.tier] || ctx.tier;
  if (up == null) {
    set('meta-context-record', tierLabel, 'text-slate', liveTxt.trim());
  } else {
    const better = base != null && up > base + 2;
    set('meta-context-record',
      `${tierLabel}: rose ${up}% (~${n} trades${scope}) vs ${base != null ? base + '%' : '--'} base rate`,
      ctx.tier === 'NONE' ? 'text-slate' : (better ? 'text-emerald' : 'text-amber'),
      `95% CI ${ci.low}-${ci.high}%. Long-side only; past hit rate, not a promise.${liveTxt}`);
  }
}

function updateActiveOverlaysLegend(signal) {
  const container = document.getElementById('active-overlays-legend');
  if (!container) return;

  if (!HubState.activeOverlays || HubState.activeOverlays.size === 0) {
    container.style.display = 'none';
    container.innerHTML = '';
    return;
  }

  container.style.display = 'inline-flex';
  container.innerHTML = '';

  const ranks = Array.from(HubState.activeOverlays).sort((a, b) => a - b);
  ranks.forEach(rank => {
    const ana = signal?.primary_analogs?.find(a => a.rank === rank);
    const colorObj = getAnalogOverlayColor(rank);
    const dateStr = ana?.date || `Analog #${rank}`;

    const chip = document.createElement('span');
    chip.className = 'overlay-legend-chip';
    chip.style.setProperty('--chip-color', colorObj.border);
    chip.innerHTML = `
      <span class="chip-dot" style="background: ${colorObj.border};"></span>
      <span class="chip-label">#${rank} (${dateStr})</span>
      <button type="button" class="chip-remove" title="Remove overlay" data-rank="${rank}">✕</button>
    `;

    chip.querySelector('.chip-remove').addEventListener('click', (e) => {
      e.stopPropagation();
      handleToggleAnalogOverlay(rank, signal);
    });

    container.appendChild(chip);
  });
}

// Shows an asset's saved forecast. Runs (and their Discord posts) only go through background jobs
// (Run All / Refresh Forecast), so opening an asset never starts one.
async function loadForecast(assetId) {
  if (HubState.signalsCache[assetId]) {
    renderForecastSignal(HubState.signalsCache[assetId]);
    loadCachedBacktest(assetId);
    return;
  }

  const asciiDisplay = document.getElementById('ascii-card-display');
  if (asciiDisplay) {
    asciiDisplay.textContent = `Loading the saved forecast for ${assetId}...`;
  }

  try {
    const url = `/api/pipeline/run/${assetId}?force_refresh=false&scenario=1&dispatch_discord=false`;
    const res = await fetch(url, { method: 'POST' });
    const data = await res.json();

    if (!data.success || !data.signal) {
      throw new Error(data.detail || 'Failed to load forecast.');
    }

    const signal = data.signal;
    HubState.signalsCache[assetId] = signal;
    updateHeaderStats();
    renderForecastSignal(signal);
    renderAssetsGrid();
    loadCachedBacktest(assetId);
  } catch (err) {
    console.error('Forecast failed:', err);
    if (asciiDisplay) asciiDisplay.textContent = `Error: ${err.message}`;
    showToast(`Forecast failed for ${assetId}: ${err.message}`, 'error');
  }
}

// =========================================================================
// Real-Time Live Price Board Engine
// =========================================================================
let liveBoardInterval = null;
const previousPrices = {};
let quotesWs = null;
let quotesWsReconnectTimer = null;
let quotesWsActive = false;

async function initLivePriceBoard() {
  const wrapper = document.getElementById('ticker-marquee-wrapper');
  const track = document.getElementById('ticker-track');
  if (wrapper && track) {
    wrapper.addEventListener('mouseenter', () => { track.style.animationPlayState = 'paused'; });
    wrapper.addEventListener('mouseleave', () => { track.style.animationPlayState = 'running'; });
    wrapper.addEventListener('touchstart', () => { track.style.animationPlayState = 'paused'; }, { passive: true });
    wrapper.addEventListener('touchend', () => { track.style.animationPlayState = 'running'; }, { passive: true });
  }

  // Connect to persistent WebSocket stream
  initQuotesWebSocket();

  // Initial fetch so prices populate instantly while WebSocket connects
  await updateLivePriceBoard();
}

function updateWsStatusIndicator(isLive) {
  const syncLabel = document.getElementById('ticker-last-sync');
  if (!syncLabel) return;
  if (isLive) {
    const now = new Date();
    syncLabel.innerHTML = `<span class="ws-live-indicator">⚡ WS LIVE</span> ${now.toISOString().substring(11, 19)} UTC`;
    syncLabel.title = "Real-time streaming via WebSocket (/ws/live-quotes) — zero HTTP polling";
  } else {
    syncLabel.innerHTML = `Auto-Sync: 8s`;
    syncLabel.title = "Polling fallback active";
  }
}

function ensureHttpFallbackPolling() {
  if (quotesWsActive) return;
  if (!liveBoardInterval) {
    liveBoardInterval = setInterval(updateLivePriceBoard, 8000);
  }
}

function initQuotesWebSocket() {
  if (quotesWs) {
    try { quotesWs.close(); } catch (e) {}
    quotesWs = null;
  }

  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const host = window.location.host;
  const wsUrl = `${protocol}//${host}/ws/live-quotes`;

  try {
    quotesWs = new WebSocket(wsUrl);

    quotesWs.onopen = () => {
      quotesWsActive = true;
      console.log('⚡ Connected to Live Quotes WebSocket (/ws/live-quotes)');
      if (liveBoardInterval) {
        clearInterval(liveBoardInterval);
        liveBoardInterval = null;
      }
      updateWsStatusIndicator(true);
    };

    quotesWs.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        if (data.type === 'quotes' || data.type === 'quotes_snapshot') {
          applyLiveQuotesToDOM(data.board || [], data.timestamp);
        }
      } catch (err) {
        console.debug('Error parsing WebSocket quote message:', err);
      }
    };

    quotesWs.onerror = (err) => {
      console.warn('Quotes WebSocket error, falling back to HTTP:', err);
      quotesWsActive = false;
      updateWsStatusIndicator(false);
      ensureHttpFallbackPolling();
    };

    quotesWs.onclose = () => {
      quotesWsActive = false;
      updateWsStatusIndicator(false);
      ensureHttpFallbackPolling();
      if (!quotesWsReconnectTimer) {
        quotesWsReconnectTimer = setTimeout(() => {
          quotesWsReconnectTimer = null;
          initQuotesWebSocket();
        }, 3000);
      }
    };
  } catch (e) {
    console.warn('Could not initialize Quotes WebSocket:', e);
    ensureHttpFallbackPolling();
  }
}

function createTickerItemNode(item, flashClass = '') {
  const chg = item.change_24h_pct || 0;
  const chgClass = chg >= 0 ? 'text-emerald' : 'text-rose';
  const chgSign = chg >= 0 ? '+' : '';
  const formattedPrice = item.price > 1000 
    ? `$${item.price.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
    : `$${item.price.toFixed(item.price < 1 ? 4 : 2)}`;

  const bidStr = item.bid ? `$${item.bid > 1000 ? Math.round(item.bid).toLocaleString() : item.bid.toFixed(2)}` : '';
  const askStr = item.ask ? `$${item.ask > 1000 ? Math.round(item.ask).toLocaleString() : item.ask.toFixed(2)}` : '';
  const spreadLabel = item.spread_pct ? `Spr: ${item.spread_pct.toFixed(2)}%` : '';
  const tooltip = `${item.name || item.id} | Price: ${formattedPrice}${bidStr ? ` | Bid: ${bidStr} / Ask: ${askStr}` : ''}${spreadLabel ? ` | ${spreadLabel}` : ''}`;

  const tickerDiv = document.createElement('div');
  tickerDiv.className = 'ticker-item';
  tickerDiv.title = tooltip;
  tickerDiv.dataset.asset = item.id;
  tickerDiv.innerHTML = `
    <span class="ticker-sym">${item.id}</span>
    <span class="ticker-price ${flashClass}">${formattedPrice}</span>
    <span class="ticker-chg ${chgClass}">${chgSign}${chg.toFixed(2)}%</span>
    <span class="ticker-range">H: $${Math.round(item.high_24h)} L: $${Math.round(item.low_24h)}</span>
    ${spreadLabel ? `<span class="ticker-spread-badge" title="Bid: ${bidStr} / Ask: ${askStr}">${spreadLabel}</span>` : ''}
  `;

  tickerDiv.addEventListener('click', () => {
    HubState.selectedAsset = item.id;
    const sel = document.getElementById('forecast-asset-select');
    if (sel) sel.value = item.id;
    switchTab('tab-forecast');
  });

  return tickerDiv;
}

function applyLiveQuotesToDOM(board, timestampStr) {
  const container = document.getElementById('ticker-items-container');
  const cloneContainer = document.getElementById('ticker-items-clone');
  const syncLabel = document.getElementById('ticker-last-sync');
  if (!container || !board || board.length === 0) return;

  if (syncLabel) {
    const timeDisplay = timestampStr ? timestampStr.substring(11, 19) + ' UTC' : new Date().toISOString().substring(11, 19) + ' UTC';
    if (quotesWsActive) {
      syncLabel.innerHTML = `<span class="ws-live-indicator">⚡ WS LIVE</span> ${timeDisplay}`;
      syncLabel.title = "Real-time streaming via WebSocket (/ws/live-quotes) — zero HTTP polling";
    } else {
      syncLabel.textContent = `Sync: ${timeDisplay}`;
    }
  }

  // Check if we need initial build or in-place DOM update
  const needsBuild = container.children.length !== board.length;

  if (needsBuild) {
    container.innerHTML = '';
    if (cloneContainer) cloneContainer.innerHTML = '';

    board.forEach(item => {
      previousPrices[item.id] = item.price;
      container.appendChild(createTickerItemNode(item, ''));
      if (cloneContainer) {
        cloneContainer.appendChild(createTickerItemNode(item, ''));
      }
    });
  } else {
    // In-place update to preserve seamless scrolling animation without DOM reset
    board.forEach((item, idx) => {
      const prevPrice = previousPrices[item.id];
      let flashClass = '';
      if (prevPrice !== undefined && item.price !== prevPrice) {
        flashClass = item.price > prevPrice ? 'flash-up' : 'flash-down';
      }
      previousPrices[item.id] = item.price;

      const chg = item.change_24h_pct || 0;
      const chgClass = chg >= 0 ? 'text-emerald' : 'text-rose';
      const chgSign = chg >= 0 ? '+' : '';
      const formattedPrice = item.price > 1000 
        ? `$${item.price.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
        : `$${item.price.toFixed(item.price < 1 ? 4 : 2)}`;

      const bidStr = item.bid ? `$${item.bid > 1000 ? Math.round(item.bid).toLocaleString() : item.bid.toFixed(2)}` : '';
      const askStr = item.ask ? `$${item.ask > 1000 ? Math.round(item.ask).toLocaleString() : item.ask.toFixed(2)}` : '';
      const spreadLabel = item.spread_pct ? `Spr: ${item.spread_pct.toFixed(2)}%` : '';

      const targets = [container.children[idx]];
      if (cloneContainer && cloneContainer.children[idx]) {
        targets.push(cloneContainer.children[idx]);
      }

      targets.forEach(el => {
        if (!el) return;
        const priceEl = el.querySelector('.ticker-price');
        const chgEl = el.querySelector('.ticker-chg');
        const rangeEl = el.querySelector('.ticker-range');
        const spreadEl = el.querySelector('.ticker-spread-badge');
        if (priceEl) {
          priceEl.textContent = formattedPrice;
          if (flashClass) {
            priceEl.className = `ticker-price ${flashClass}`;
            setTimeout(() => { if (priceEl) priceEl.className = 'ticker-price'; }, 1200);
          }
        }
        if (chgEl) {
          chgEl.textContent = `${chgSign}${chg.toFixed(2)}%`;
          chgEl.className = `ticker-chg ${chgClass}`;
        }
        if (rangeEl) {
          rangeEl.textContent = `H: $${Math.round(item.high_24h)} L: $${Math.round(item.low_24h)}`;
        }
        if (spreadEl && spreadLabel) {
          spreadEl.textContent = spreadLabel;
          spreadEl.title = `Bid: ${bidStr} / Ask: ${askStr}`;
        }
      });
    });
  }

  // Flash and update corresponding Market Matrix Card Price
  board.forEach(item => {
    const prevPrice = previousPrices[item.id];
    let flashClass = '';
    if (prevPrice !== undefined && item.price !== prevPrice) {
      flashClass = item.price > prevPrice ? 'flash-up' : 'flash-down';
    }
    const chg = item.change_24h_pct || 0;
    const chgClass = chg >= 0 ? 'text-emerald' : 'text-rose';
    const chgSign = chg >= 0 ? '+' : '';
    const formattedPrice = item.price > 1000 
      ? `$${item.price.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
      : `$${item.price.toFixed(item.price < 1 ? 4 : 2)}`;

    const cardPriceEl = document.querySelector(`#card-asset-${item.id} .asset-price`);
    const cardChgEl = document.querySelector(`#card-asset-${item.id} .asset-change`);
    if (cardPriceEl) {
      cardPriceEl.textContent = formattedPrice;
      if (flashClass) {
        cardPriceEl.classList.add(flashClass);
        setTimeout(() => cardPriceEl.classList.remove(flashClass), 1200);
      }
    }
    if (cardChgEl) {
      cardChgEl.textContent = `${chgSign}${chg.toFixed(2)}%`;
      cardChgEl.className = `asset-change ${chgClass}`;
    }
  });

  if (HubState.activeTab === 'tab-performance') {
    updatePerformanceLiveTicks(board);
  }
}

async function updateLivePriceBoard() {
  try {
    const res = await fetch('/api/live-prices');
    const data = await res.json();
    const board = data.board || [];
    applyLiveQuotesToDOM(board, new Date().toISOString());
  } catch (err) {
    console.error('Failed to update live price board:', err);
  }
}

// =========================================================================
// Multi-Timeframe Horizon Handlers (1D, 7D, 30D, 1Y, ALL)
// =========================================================================
let modalActiveAsset = 'BTC';

function initHorizonToolbars() {
  const pills = document.querySelectorAll('#forecast-tf-pills .tf-btn');
  pills.forEach(btn => {
    btn.addEventListener('click', async () => {
      pills.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const tf = btn.getAttribute('data-tf');
      HubState.activeHorizon = tf;
      await switchForecastHorizon(tf);
    });
  });

  const modalPills = document.querySelectorAll('#modal-tf-pills .tf-btn');
  modalPills.forEach(btn => {
    btn.addEventListener('click', async () => {
      modalPills.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const tf = btn.getAttribute('data-tf');
      await loadModalHistory(modalActiveAsset, tf);
    });
  });
}

async function switchForecastHorizon(tf) {
  const statsBanner = document.getElementById('tf-stats-banner');
  const legend = document.querySelector('.chart-legend-custom');
  const assetId = HubState.selectedAsset;

  if (tf === 'forecast') {
    if (statsBanner) statsBanner.style.display = 'none';
    if (legend) legend.style.display = 'flex';
    const sig = HubState.signalsCache[assetId];
    if (sig) {
      renderForecastChart(sig);
    } else {
      loadForecast(assetId);
    }
    return;
  }

  // Display historical time series
  if (statsBanner) statsBanner.style.display = 'flex';
  if (legend) legend.style.display = 'none';

  try {
    const res = await fetch(`/api/assets/${assetId}/history?timeframe=${tf}`);
    const data = await res.json();
    if (data.success && data.history) {
      const h = data.history;
      renderHistoricalChart('forecastChart', h);

      const labels = { '1d': 'Last 24 Hours (15m)', '7d': 'Last 7 Days (1h)', '30d': 'Last 30 Days', '1y': 'Last 1 Year', 'all': 'All History' };
      document.getElementById('tf-stat-horizon').textContent = labels[tf] || tf.toUpperCase();
      const chg = h.change_pct || 0;
      const chgEl = document.getElementById('tf-stat-change');
      chgEl.textContent = `${chg >= 0 ? '+' : ''}${chg.toFixed(2)}%`;
      chgEl.className = chg >= 0 ? 'text-emerald' : 'text-rose';
      document.getElementById('tf-stat-high').textContent = `$${h.high.toLocaleString()}`;
      document.getElementById('tf-stat-low').textContent = `$${h.low.toLocaleString()}`;
      document.getElementById('tf-stat-volume').textContent = `$${Math.round(h.volume_total).toLocaleString()}`;
    }
  } catch (err) {
    showToast(`Failed to load ${tf} history for ${assetId}`, 'error');
  }
}

async function openHistoryModal(assetId) {
  modalActiveAsset = assetId;
  const modal = document.getElementById('modal-history-viewer');
  const title = document.getElementById('hist-modal-title');
  const sub = document.getElementById('hist-modal-sub');
  if (title) title.textContent = `${assetId} Historical Price Action`;
  if (sub) sub.textContent = `Multi-Timeframe OHLCV & Volume (${assetId})`;

  document.querySelectorAll('#modal-tf-pills .tf-btn').forEach(b => {
    b.classList.toggle('active', b.getAttribute('data-tf') === '30d');
  });

  if (modal) modal.classList.add('active');
  await loadModalHistory(assetId, '30d');
}

async function loadModalHistory(assetId, tf) {
  try {
    const res = await fetch(`/api/assets/${assetId}/history?timeframe=${tf}`);
    const data = await res.json();
    if (data.success && data.history) {
      const h = data.history;
      renderHistoricalChart('modalHistoryChart', h);

      document.getElementById('modal-stat-price').textContent = `$${h.current_price.toLocaleString()}`;
      const chg = h.change_pct || 0;
      const chgEl = document.getElementById('modal-stat-change');
      chgEl.textContent = `${chg >= 0 ? '+' : ''}${chg.toFixed(2)}%`;
      chgEl.className = chg >= 0 ? 'text-emerald' : 'text-rose';
      document.getElementById('modal-stat-high').textContent = `$${h.high.toLocaleString()}`;
      document.getElementById('modal-stat-low').textContent = `$${h.low.toLocaleString()}`;
      document.getElementById('modal-stat-volume').textContent = `$${Math.round(h.volume_total).toLocaleString()}`;
    }
  } catch (err) {
    showToast(`Failed to load history for ${assetId}`, 'error');
  }
}


function copyTradeCardToClipboard() {
  const cardText = document.getElementById('ascii-card-display').textContent;
  if (!cardText || cardText.startsWith('Select an asset')) {
    showToast('No trade card available to copy', 'error');
    return;
  }
  navigator.clipboard.writeText(cardText).then(() => {
    showToast('Trade Signal Card copied to clipboard!');
  }).catch(() => {
    showToast('Failed to copy to clipboard', 'error');
  });
}

// --- Dispatch to Discord ---
async function dispatchDiscord(assetId) {
  showToast(`Dispatching ${assetId} signal to Discord...`);
  try {
    const res = await fetch(`/api/signals/dispatch/${assetId}`, { method: 'POST' });
    const data = await res.json();
    if (data.success) {
      showToast(`Signal successfully broadcast to Discord!`);
    } else {
      showToast(data.message || 'Discord dispatch failed', 'error');
    }
  } catch (err) {
    showToast('Failed to connect to Discord endpoint', 'error');
  }
}

// --- Persistent Background Job Engine & Progress Banner ---
let _jobPollInterval = null;
let _currentJobId = null;
let pipelineWs = null;
let pipelineWsReconnectTimer = null;
let pipelineWsActive = false;

function escapeHtml(str) {
  if (!str) return '';
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');
}

function initPipelineWebSocket() {
  if (pipelineWs) {
    try { pipelineWs.close(); } catch (e) {}
    pipelineWs = null;
  }

  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const host = window.location.host;
  const wsUrl = `${protocol}//${host}/ws/pipeline`;

  try {
    pipelineWs = new WebSocket(wsUrl);

    pipelineWs.onopen = () => {
      pipelineWsActive = true;
      console.log('⚡ Connected to Pipeline WebSocket (/ws/pipeline)');
      if (_jobPollInterval) {
        clearInterval(_jobPollInterval);
        _jobPollInterval = null;
      }
    };

    pipelineWs.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        if (data.type === 'job_snapshot' || data.type === 'job_progress' || data.type === 'job_started') {
          if (data.job) {
            _currentJobId = data.job.id;
            renderJobState(data.job);
          }
        } else if (data.type === 'job_completed') {
          if (data.job) {
            _currentJobId = data.job.id;
            renderJobState(data.job);
            showToast(`✅ Scenario ${data.job.scenario} execution completed!`, 'success');
            loadAssetsMatrix();
          }
        } else if (data.type === 'job_failed') {
          if (data.job) {
            _currentJobId = data.job.id;
            renderJobState(data.job);
            showToast(`❌ Scenario ${data.job.scenario} failed: ${data.job.error || 'Check logs'}`, 'error');
          }
        } else if (data.type === 'job_cancelled') {
          if (data.job) {
            _currentJobId = data.job.id;
            renderJobState(data.job);
            showToast(`⚠️ Scenario ${data.job.scenario} cancelled.`, 'warn');
          }
        }
      } catch (err) {
        console.debug('Error parsing Pipeline WebSocket message:', err);
      }
    };

    pipelineWs.onerror = (err) => {
      pipelineWsActive = false;
      ensureHttpJobPolling();
    };

    pipelineWs.onclose = () => {
      pipelineWsActive = false;
      ensureHttpJobPolling();
      if (!pipelineWsReconnectTimer) {
        pipelineWsReconnectTimer = setTimeout(() => {
          pipelineWsReconnectTimer = null;
          initPipelineWebSocket();
        }, 3000);
      }
    };
  } catch (e) {
    console.warn('Could not initialize Pipeline WebSocket:', e);
    ensureHttpJobPolling();
  }
}

function ensureHttpJobPolling() {
  if (pipelineWsActive) return;
  if (!_jobPollInterval && _currentJobId) {
    _jobPollInterval = setInterval(pollActiveJob, 1500);
  }
}

function initJobTracker() {
  const btnToggleLogs = document.getElementById('btn-toggle-job-logs');
  const logsDrawer = document.getElementById('job-logs-drawer');
  const btnCancel = document.getElementById('btn-cancel-job');
  const btnDismiss = document.getElementById('btn-dismiss-job');

  if (btnToggleLogs && logsDrawer) {
    btnToggleLogs.addEventListener('click', () => {
      const isHidden = logsDrawer.style.display === 'none';
      logsDrawer.style.display = isHidden ? 'block' : 'none';
      const label = document.getElementById('btn-toggle-logs-text');
      if (label) label.textContent = isHidden ? 'Hide Logs' : 'Logs';
    });
  }

  if (btnCancel) {
    btnCancel.addEventListener('click', async () => {
      if (!_currentJobId) return;
      if (!confirm('Cancel every running scenario job? Their MATLAB runs are stopped and nothing more is journaled or posted to Discord.')) return;
      try {
        btnCancel.disabled = true;
        btnCancel.textContent = 'Cancelling...';
        const res = await fetch(`/api/jobs/${_currentJobId}/cancel`, { method: 'POST' });
        const data = await res.json();
        if (data.success) {
          showToast('All running jobs cancelled: nothing more is posted.', 'warn');
        }
      } catch (err) {
        showToast(`Failed to cancel job: ${err.message}`, 'error');
      } finally {
        btnCancel.disabled = false;
        btnCancel.innerHTML = '<span class="btn-icon">✕</span> Cancel';
      }
    });
  }

  if (btnDismiss) {
    btnDismiss.addEventListener('click', async () => {
      const banner = document.getElementById('job-progress-banner');
      if (banner) banner.style.display = 'none';
      const jobIdToDismiss = _currentJobId;
      if (jobIdToDismiss) {
        try {
          sessionStorage.setItem(`omniknn_dismissed_job_${jobIdToDismiss}`, '1');
        } catch (e) {}
      }
      _currentJobId = null;
      if (_jobPollInterval) {
        clearInterval(_jobPollInterval);
        _jobPollInterval = null;
      }
      resetRunAllButton();
      try {
        await fetch(jobIdToDismiss ? `/api/jobs/dismiss?job_id=${encodeURIComponent(jobIdToDismiss)}` : '/api/jobs/dismiss', { method: 'POST' });
      } catch (e) {}
    });
  }

  // Connect to persistent pipeline WebSocket for zero-delay progress
  initPipelineWebSocket();

  // Initial HTTP check on startup (restores state on page refresh)
  pollActiveJob();
}

async function startBackgroundJob(scenario, targetAsset = 'ALL') {
  const btn = document.getElementById('btn-run-all');
  const btnLabel = document.getElementById('btn-run-all-label');
  const originalText = btnLabel ? btnLabel.textContent : 'Run All Forecasts';

  if (btn) {
    btn.disabled = true;
    btn.innerHTML = `<span class="spinner" style="width:14px;height:14px;margin:0 4px;"></span> Launching...`;
  }

  const scenarioTitles = {
    1: "Today's Prediction",
    2: 'Full Reset (63-Model Rebuild)'
  };

  const targetDesc = targetAsset === 'ALL' ? 'all assets' : targetAsset;
  showToast(`🚀 Launching Scenario ${scenario} (${scenarioTitles[scenario] || 'Job'}) across ${targetDesc}...`);

  try {
    const url = `/api/jobs/start?scenario=${scenario}&asset_id=${encodeURIComponent(targetAsset)}&force_refresh=true&dispatch_discord=true`;
    const res = await fetch(url, { method: 'POST' });
    const data = await res.json();

    if (!res.ok || !data.success) {
      throw new Error(data.detail || data.error || 'Failed to start job');
    }

    _currentJobId = data.job.id;
    renderJobState(data.job);
    if (!pipelineWsActive) {
      startJobPolling();
    }
  } catch (err) {
    showToast(`Could not start job: ${err.message}`, 'error');
    if (btn) {
      btn.disabled = false;
      btn.innerHTML = `<span class="btn-icon">▶</span> <span id="btn-run-all-label">${originalText}</span>`;
    }
  }
}

function startJobPolling() {
  if (_jobPollInterval) clearInterval(_jobPollInterval);
  _jobPollInterval = setInterval(pollActiveJob, 1500);
}

async function pollActiveJob() {
  try {
    const res = await fetch('/api/jobs/active');
    if (!res.ok) return;
    const data = await res.json();

    if (data.active && data.job) {
      _currentJobId = data.job.id;
      renderJobState(data.job);
      if (!pipelineWsActive && !_jobPollInterval) {
        startJobPolling();
      }
    } else if (data.job && (data.job.status === 'COMPLETED' || data.job.status === 'FAILED' || data.job.status === 'CANCELLED')) {
      const isDismissed = sessionStorage.getItem(`omniknn_dismissed_job_${data.job.id}`);
      if (!isDismissed) {
        _currentJobId = data.job.id;
        renderJobState(data.job);
      } else {
        const banner = document.getElementById('job-progress-banner');
        if (banner) banner.style.display = 'none';
        _currentJobId = null;
        resetRunAllButton();
      }
      if (_jobPollInterval) {
        clearInterval(_jobPollInterval);
        _jobPollInterval = null;
      }
    } else {
      const banner = document.getElementById('job-progress-banner');
      if (banner && _currentJobId) {
        banner.style.display = 'none';
      }
      _currentJobId = null;
      if (_jobPollInterval) {
        clearInterval(_jobPollInterval);
        _jobPollInterval = null;
      }
      resetRunAllButton();
    }
  } catch (err) {
    // Network glitch: retry silently on next interval
  }
}

function renderJobState(job) {
  const banner = document.getElementById('job-progress-banner');
  if (!banner) return;

  banner.style.display = 'block';

  // Status dot
  const dot = document.getElementById('job-status-dot');
  if (dot) {
    dot.className = 'job-pulse-dot';
    if (job.status === 'RUNNING') dot.classList.add('dot-running');
    else if (job.status === 'COMPLETED') dot.classList.add('dot-completed');
    else if (job.status === 'FAILED') dot.classList.add('dot-failed');
    else if (job.status === 'CANCELLED') dot.classList.add('dot-cancelled');
  }

  // Scenario badge
  const scBadge = document.getElementById('job-scenario-badge');
  if (scBadge) {
    scBadge.textContent = `SCENARIO ${job.scenario}`;
  }

  // Title
  const title = document.getElementById('job-banner-title');
  if (title) {
    if (job.status === 'RUNNING') {
      title.textContent = `Pipeline Execution in Progress (Scenario ${job.scenario})`;
    } else if (job.status === 'COMPLETED') {
      title.textContent = `✅ Scenario ${job.scenario} Execution Completed`;
    } else if (job.status === 'FAILED') {
      title.textContent = `❌ Pipeline Execution Failed: ${job.error || 'Check logs'}`;
    } else if (job.status === 'CANCELLED') {
      title.textContent = `⚠️ Pipeline Execution Cancelled`;
    }
  }

  // Asset Tag
  const assetTag = document.getElementById('job-banner-asset-tag');
  if (assetTag) {
    if (job.target_asset === 'ALL' || (job.total_assets && job.total_assets > 1)) {
      assetTag.textContent = `[${job.asset_index || 0}/${job.total_assets || 1}] ${job.current_asset || '--'}`;
    } else {
      assetTag.textContent = `${job.target_asset}`;
    }
  }

  // Step info
  const stepLabel = document.getElementById('job-step-label');
  if (stepLabel) {
    stepLabel.textContent = job.current_step || 'Processing...';
  }

  // Percentage & fill
  const pctLabel = document.getElementById('job-pct-label');
  if (pctLabel) {
    pctLabel.textContent = `${Math.round(job.progress_pct || 0)}%`;
  }
  const fill = document.getElementById('job-progress-fill');
  if (fill) {
    fill.style.width = `${Math.min(100, Math.max(0, job.progress_pct || 0))}%`;
  }

  // Actions
  const btnCancel = document.getElementById('btn-cancel-job');
  const btnDismiss = document.getElementById('btn-dismiss-job');
  if (job.status === 'RUNNING') {
    if (btnCancel) btnCancel.style.display = 'inline-flex';
    if (btnDismiss) btnDismiss.style.display = 'none';
  } else {
    if (btnCancel) btnCancel.style.display = 'none';
    if (btnDismiss) btnDismiss.style.display = 'inline-flex';
  }

  // Update Logs Terminal
  const terminal = document.getElementById('job-logs-terminal');
  const logsCount = document.getElementById('job-logs-count');
  if (terminal && job.logs) {
    if (logsCount) logsCount.textContent = `${job.logs.length} lines`;
    const wasNearBottom = terminal.scrollHeight - terminal.scrollTop - terminal.clientHeight < 60;
    terminal.innerHTML = job.logs.map(l => {
      let cls = 'job-log-msg';
      const msg = l.message || '';
      if (msg.includes('completed successfully') || msg.includes('COMPLETED') || msg.includes('finished successfully')) cls += ' log-success';
      else if (msg.includes('Starting') || msg.includes('--- Step') || msg.includes('SCENARIO')) cls += ' log-highlight';
      else if (msg.includes('Error') || msg.includes('failed') || msg.includes('fatal')) cls += ' log-err';
      else if (msg.includes('Warning') || msg.includes('Notice') || msg.includes('cancelled')) cls += ' log-warn';
      return `<div class="job-log-line"><span class="job-log-time">[${l.time || ''}]</span><span class="${cls}">${escapeHtml(msg)}</span></div>`;
    }).join('');
    if (wasNearBottom) {
      terminal.scrollTop = terminal.scrollHeight;
    }
  }

  // If new results arrived, update signals cache and refresh cards in real time
  if (job.results && job.results.length > 0) {
    let updatedAny = false;
    job.results.forEach(r => {
      if (r.asset_id && r.signal) {
        if (!HubState.signalsCache[r.asset_id] || HubState.signalsCache[r.asset_id].date !== r.signal.date) {
          HubState.signalsCache[r.asset_id] = r.signal;
          updatedAny = true;
          if (r.asset_id === HubState.selectedAsset) {
            renderForecastSignal(r.signal);
            if (job.scenario > 1) {
              loadCachedBacktest(r.asset_id);
            }
          }
        }
      }
    });
    if (updatedAny) {
      renderAssetsGrid();
      updateHeaderStats();
    }
  }

  // Update Run All Button state
  const btnRunAll = document.getElementById('btn-run-all');
  if (btnRunAll) {
    if (job.status === 'RUNNING') {
      btnRunAll.disabled = true;
      btnRunAll.innerHTML = `<span class="spinner" style="width:14px;height:14px;margin:0 4px;"></span> Running (${Math.round(job.progress_pct)}%)...`;
    } else {
      resetRunAllButton();
    }
  }

  // Trigger full reload once completed
  if (job.status === 'COMPLETED' && !job._clientHandledComplete) {
    job._clientHandledComplete = true;
    loadAssetsMatrix();
    const targetDesc = job.target_asset === 'ALL' ? 'all' : job.target_asset;
    showToast(`✅ Successfully finished Scenario ${job.scenario} across ${targetDesc} (${job.total_assets || 1} asset${(job.total_assets || 1) > 1 ? 's' : ''})!`);
  }
}

function resetRunAllButton() {
  const btn = document.getElementById('btn-run-all');
  if (btn) {
    btn.disabled = false;
    btn.innerHTML = `<span class="btn-icon">▶</span> <span id="btn-run-all-label"></span>`;
  }
  updateRunButtonState();
}

// Master Run Forecasts delegator: utilizes server-side persistent background JobManager
async function runAllForecasts() {
  const scenario = HubState.selectedScenario || parseInt(document.getElementById('global-scenario-select')?.value || '1');
  const targetParam = getTargetParam();
  if (!targetParam) {
    showToast('Please select at least one asset to run.', 'warn');
    return;
  }
  await startBackgroundJob(scenario, targetParam);
}

// --- Backtest Runner & Cached Loader ---
async function loadCachedBacktest(assetId) {
  if (!assetId) return;
  try {
    const res = await fetch(`/api/backtest/${assetId}`);
    if (res.ok) {
      const data = await res.json();
      if (data.success && data.backtest) {
        renderBacktestData(data.backtest);
      }
    }
  } catch (err) {
    // Non-blocking: no cached backtest exists yet
  }
}

// The backtest figures below were measured on the block used to choose the abstention thresholds. Say so, and put the
// walk-forward result (thresholds re-tuned before each cutoff) and the trivial baselines next to them.
async function loadBacktestHonestyNote(assetId) {
  const el = document.getElementById('bt-honesty-note');
  if (!el || !assetId) return;
  try {
    const res = await fetch(`/api/validation/${encodeURIComponent(assetId)}`);
    if (!res.ok) throw new Error(String(res.status));
    const v = await res.json();
    const wf = v.walk_forward && v.walk_forward.accuracy;
    el.textContent = '';
    const lead = document.createElement('strong');
    lead.textContent = 'Optimistic: these figures come from the block used to choose the thresholds. ';
    el.appendChild(lead);
    if (wf && wf.available) {
      const es = v.edge_status || {};
      el.appendChild(document.createTextNode(
        `Walk-forward for ${assetId}: ${wf.accuracy_pct}% on ${wf.independent_trades} independent trades (95% CI ${wf.ci95.low}% to ${wf.ci95.high}%) `
        + `versus always long ${v.walk_forward.always_long_pct}% and a direction-blind caller ${v.walk_forward.baseline_same_mix_pct}%. Verdict: ${es.label || 'n/a'}.`));
    } else {
      el.appendChild(document.createTextNode('No walk-forward result is available for this asset yet.'));
    }
    el.style.display = '';
  } catch (err) {
    el.style.display = 'none';
  }
}

function renderBacktestData(bt) {
  if (!bt) return;
  const elWinRate = document.getElementById('bt-win-rate');
  if (elWinRate) elWinRate.textContent = `${bt.win_rate_pct}%`;
  const elWinCounts = document.getElementById('bt-win-counts');
  if (elWinCounts) elWinCounts.textContent = `${bt.active_trades - Math.round(bt.active_trades * (1 - bt.win_rate_pct / 100))} Wins / ${bt.active_trades} Trades`;
  const elPF = document.getElementById('bt-profit-factor');
  if (elPF) elPF.textContent = bt.profit_factor;
  const elMaxDD = document.getElementById('bt-max-dd');
  if (elMaxDD) elMaxDD.textContent = `${bt.max_drawdown_pct}%`;
  const elCov = document.getElementById('bt-coverage');
  if (elCov) elCov.textContent = `${bt.coverage_pct}%`;
  const elAbstain = document.getElementById('bt-abstain-counts');
  if (elAbstain) elAbstain.textContent = `${bt.abstain_trades} Abstentions Filtered`;

  // Render Equity Chart
  renderBacktestChart(bt.equity_curve);
  loadBacktestHonestyNote(bt.asset_id);

  // Render Trades Table
  const tbody = document.getElementById('bt-trades-tbody');
  if (tbody && bt.recent_trades) {
    tbody.innerHTML = '';
    bt.recent_trades.forEach(t => {
      const tr = document.createElement('tr');
      const pnl = Number(t.pnl_pct || 0);
      const pnlCls = pnl >= 0 ? 'text-emerald' : 'text-rose';
      const pnlSign = pnl >= 0 ? '+' : '';
      const regStr = t.regime !== undefined ? `Regime ${t.regime}` : 'Active';
      const confStr = t.confidence !== undefined ? `${t.confidence}%` : '--%';
      const threshStr = t.threshold !== undefined ? `${t.threshold}%` : '--%';
      const dollarStr = (t.dollar_pnl !== undefined && t.dollar_pnl !== null) ? ` (${Number(t.dollar_pnl) < 0 ? '-' : '+'}$${Math.abs(Number(t.dollar_pnl)).toFixed(2)})` : '';
      tr.innerHTML = `
        <td>${t.date || '--'}</td>
        <td>${regStr}</td>
        <td><span class="direction-badge ${t.direction === 'LONG' ? 'badge-long' : 'badge-short'}">${t.direction || '--'}</span></td>
        <td>${confStr}</td>
        <td>${threshStr}</td>
        <td class="${pnlCls} font-mono">${pnlSign}${pnl.toFixed(2)}%${dollarStr}</td>
        <td><span class="badge ${t.result === 'WIN' ? 'badge-long' : 'badge-short'}">${t.result || 'DONE'}</span></td>
      `;
      tbody.appendChild(tr);
    });
  }
}

async function executeBacktest() {
  const assetId = document.getElementById('bt-asset-select').value;
  const testFrac = parseFloat(document.getElementById('bt-fraction-select').value);
  const btn = document.getElementById('btn-run-backtest');

  if (btn) {
    btn.disabled = true;
    btn.innerHTML = '<span class="spinner" style="width:14px;height:14px;margin:0 4px;"></span> Testing...';
  }
  showToast(`Running causal walk-forward backtest on ${assetId}...`);

  try {
    const res = await fetch(`/api/backtest/${assetId}?test_fraction=${testFrac}&force_rerun=true`, { method: 'POST' });
    const data = await res.json();
    if (!data.success || !data.backtest) {
      throw new Error(data.detail || 'Backtest failed');
    }

    renderBacktestData(data.backtest);
    showToast(`Backtest complete! Profit Factor: ${data.backtest.profit_factor}, Win Rate: ${data.backtest.win_rate_pct}%`);
  } catch (err) {
    console.error('Backtest error:', err);
    showToast(`Backtest error: ${err.message}`, 'error');
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.innerHTML = '<span class="btn-icon">⚡</span> Execute Backtest';
    }
  }
}

async function executeModelOptimization(targetAssetId = null) {
  const assetId = targetAssetId || document.getElementById('bt-asset-select')?.value || document.getElementById('cfg-opt-asset-select')?.value || 'BTC';
  
  // Keep dropdowns in sync
  const selBt = document.getElementById('bt-asset-select');
  if (selBt) selBt.value = assetId;
  const selOpt = document.getElementById('cfg-opt-asset-select');
  if (selOpt) selOpt.value = assetId;

  const btnStudio = document.getElementById('btn-optimize-model');
  const btnSettings = document.getElementById('btn-settings-optimize-model');
  const badge = document.getElementById('asset-tuning-status-badge');

  [btnStudio, btnSettings].forEach(btn => {
    if (btn) {
      btn.disabled = true;
      btn.innerHTML = '<span class="spinner" style="width:14px;height:14px;margin:0 4px;"></span> Optimizing 196 Features...';
    }
  });

  if (badge) {
    badge.textContent = `Model: Optimizing ${assetId} (~60-90s)...`;
    badge.style.color = '#f59e0b';
    badge.style.borderColor = 'rgba(245, 158, 11, 0.4)';
    badge.style.background = 'rgba(245, 158, 11, 0.1)';
  }

  showToast(`Starting native feature screening & 63-model ensemble optimization for ${assetId}... This takes ~60-90s.`, 'info');

  try {
    const res = await fetch(`/api/pipeline/optimize/${assetId}`, { method: 'POST' });
    const data = await res.json();
    if (!data.success) {
      throw new Error(data.detail || 'Model optimization failed');
    }

    if (data.backtest && Object.keys(data.backtest).length > 0) {
      renderBacktestData(data.backtest);
    }
    showToast(`Native optimization for ${assetId} complete! New Accuracy: ${data.historical_accuracy?.directional_accuracy_pct || '--'}% (PF: ${data.historical_accuracy?.profit_factor || '--'})`);
    
    // Update tuning badge
    if (badge) {
      badge.textContent = `Model: ${assetId} Native Tuned (63 Models)`;
      badge.style.color = 'var(--emerald)';
      badge.style.borderColor = 'rgba(0, 230, 118, 0.3)';
      badge.style.background = 'rgba(0, 230, 118, 0.1)';
    }

    // Refresh Market Matrix to display updated accuracy badges
    loadAssetsMatrix();
  } catch (err) {
    console.error('Optimization error:', err);
    showToast(`Optimization error: ${err.message}`, 'error');
    if (badge) {
      badge.textContent = `Model: Optimization Failed`;
      badge.style.color = 'var(--rose)';
      badge.style.borderColor = 'rgba(255, 23, 68, 0.3)';
    }
  } finally {
    [btnStudio, btnSettings].forEach(btn => {
      if (btn) {
        btn.disabled = false;
        btn.innerHTML = '<span class="btn-icon">🔬</span> Optimize Native Features';
      }
    });
  }
}

// --- Trade Journal ---
// Active journal filter state
let _journalFilterType = 'closed';
let _journalAssetFilter = 'ALL';
let _journalDirectionFilter = 'ALL';
let _journalInitialized = false;

// Fills the asset dropdown from HubState.assets. Safe to call repeatedly: it only rebuilds when the asset list changed
// and keeps the current selection. (The journal is first loaded before /api/assets has answered.)
function populateJournalAssetFilter() {
  const sel = document.getElementById('journal-asset-filter');
  if (!sel || !HubState.assets || !HubState.assets.length) return;
  const ids = HubState.assets.map(a => a.id);
  const have = [...sel.options].map(o => o.value).filter(v => v !== 'ALL');
  if (have.length === ids.length && ids.every((id, i) => id === have[i])) return;
  const keep = sel.value;
  sel.textContent = '';
  sel.add(new Option('All Assets', 'ALL'));
  ids.forEach(id => sel.add(new Option(id, id)));
  sel.value = ids.includes(keep) ? keep : 'ALL';
  _journalAssetFilter = sel.value;
}

function initJournalFilters() {
  if (_journalInitialized) return;
  _journalInitialized = true;

  // Filter type pills
  const pills = document.querySelectorAll('[data-journal-filter]');
  pills.forEach(pill => {
    pill.addEventListener('click', () => {
      pills.forEach(p => p.classList.remove('active'));
      pill.classList.add('active');
      _journalFilterType = pill.getAttribute('data-journal-filter');
      loadJournal();
    });
  });

  // Asset filter select (options are filled by populateJournalAssetFilter, which runs on every load)
  const assetSel = document.getElementById('journal-asset-filter');
  if (assetSel) {
    populateJournalAssetFilter();
    assetSel.addEventListener('change', () => {
      _journalAssetFilter = assetSel.value;
      loadJournal();
    });
  }

  // Direction filter select
  const dirSel = document.getElementById('journal-direction-filter');
  if (dirSel) {
    dirSel.addEventListener('change', () => {
      _journalDirectionFilter = dirSel.value;
      loadJournal();
    });
  }
}

async function loadJournal() {
  initJournalFilters();
  populateJournalAssetFilter();

  const tbody = document.getElementById('journal-tbody');
  if (!tbody) return;

  // Build query params
  const params = new URLSearchParams({ limit: '200', filter_type: _journalFilterType });
  if (_journalAssetFilter && _journalAssetFilter !== 'ALL') {
    params.set('asset_id', _journalAssetFilter);
  }
  if (_journalDirectionFilter && _journalDirectionFilter !== 'ALL') {
    params.set('direction', _journalDirectionFilter);
  }

  try {
    const res = await fetch(`/api/journal?${params.toString()}`);
    const data = await res.json();
    const records = data.records || [];
    const summary = data.summary || {};

    // --- Populate KPI stat cards ---
    const elTotal = document.getElementById('journal-stat-total');
    const elRatio = document.getElementById('journal-stat-ratio');
    const elWinRate = document.getElementById('journal-stat-winrate');
    const elWinLoss = document.getElementById('journal-stat-winloss');
    const elPnl = document.getElementById('journal-stat-pnl');
    const elAvgPnl = document.getElementById('journal-stat-avg-pnl');
    const elRange = document.getElementById('journal-stat-range');

    // --- KPI cards: every filter says exactly what its numbers are (realized results are never mixed with floating ones) ---
    const lblTotal = document.getElementById('journal-stat-label-total');
    const lblWinRate = document.getElementById('journal-stat-label-winrate');
    const lblPnl = document.getElementById('journal-stat-label-pnl');
    const lblPnlSub = document.getElementById('journal-stat-pnl-sub');
    const lblAvg = document.getElementById('journal-stat-label-avg-pnl');
    const thExitPrice = document.getElementById('journal-th-exit-price');
    const money = (v) => `${v >= 0 ? '+' : '-'}$${Math.abs(v).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
    const signed = (v) => `${v >= 0 ? '+' : ''}${v.toFixed(2)}%`;
    const MIN_JUDGE = 30;

    if (_journalFilterType === 'abstain') {
      const top = (summary.abstain_reasons || [])[0];
      const abstained = summary.abstained_count ?? 0;
      const logged = summary.logged_readings ?? 0;
      if (lblTotal) lblTotal.textContent = 'Abstained Readings';
      if (elTotal) elTotal.textContent = abstained;
      if (elRatio) elRatio.textContent = 'times the model chose not to trade';
      if (lblWinRate) lblWinRate.textContent = 'Abstain Rate';
      if (elWinRate) { elWinRate.textContent = logged ? `${(abstained / logged * 100).toFixed(1)}%` : '--'; elWinRate.className = 'stat-value text-cyan'; }
      if (elWinLoss) elWinLoss.textContent = `of ${logged} logged readings`;
      if (lblPnl) lblPnl.textContent = 'Most Common Reason';
      if (elPnl) { elPnl.textContent = top ? `${top.count}x` : '--'; elPnl.className = 'stat-value text-amber'; }
      if (lblPnlSub) lblPnlSub.textContent = top ? top.reason : 'no reason recorded';
      if (lblAvg) lblAvg.textContent = 'Scoring';
      if (elAvgPnl) { elAvgPnl.textContent = 'n/a'; elAvgPnl.className = 'stat-value text-cyan'; }
      if (elRange) elRange.textContent = 'An abstention is not scored as a win or a loss.';
      if (thExitPrice) thExitPrice.textContent = 'Reference Price';
    } else {
      const active = _journalFilterType === 'active';
      const n = summary.total_trades ?? 0;
      if (lblTotal) lblTotal.textContent = active ? 'Open Trades' : 'Closed Real Trades';
      if (elTotal) elTotal.textContent = n;
      if (elRatio) elRatio.textContent = `${summary.long_trades ?? 0} Long / ${summary.short_trades ?? 0} Short`;
      if (lblWinRate) lblWinRate.textContent = active ? 'In Profit Right Now' : 'Win Rate (real trades)';
      if (elWinRate) {
        const wr = summary.win_rate ?? 0;
        elWinRate.textContent = active ? `${summary.wins ?? 0} / ${n}` : `${wr.toFixed(1)}%`;
        // Below ~30 independent trades a win rate is mostly luck, so it is not coloured as good or bad.
        elWinRate.className = `stat-value ${active || n < MIN_JUDGE ? 'text-cyan' : (wr >= 55 ? 'text-emerald' : (wr >= 45 ? 'text-amber' : 'text-rose'))}`;
      }
      if (elWinLoss) {
        elWinLoss.textContent = active
          ? 'floating only: none of these has closed'
          : `${summary.wins ?? 0} Wins / ${summary.losses ?? 0} Losses${n < MIN_JUDGE ? ' (too few to judge)' : ''}`;
      }
      if (lblPnl) lblPnl.textContent = active ? 'Floating P&L' : 'Realized P&L';
      if (elPnl) {
        const pnl = summary.total_dollar_pnl ?? 0;
        elPnl.textContent = money(pnl);
        elPnl.className = `stat-value ${pnl >= 0 ? 'text-emerald' : 'text-rose'}`;
      }
      if (lblPnlSub) {
        lblPnlSub.textContent = active
          ? 'Mark-to-market at recorded sizes'
          : (_journalFilterType === 'all' && (summary.active_count ?? 0) > 0
            ? `Closed only. Floating ${money(summary.floating_dollar_pnl ?? 0)} on ${summary.active_count} open`
            : 'At each trade\'s recorded size');
      }
      if (lblAvg) lblAvg.textContent = active ? 'Avg Floating Return' : 'Avg Return / Trade';
      if (elAvgPnl) {
        const avg = summary.avg_pnl_pct ?? 0;
        elAvgPnl.textContent = signed(avg);
        elAvgPnl.className = `stat-value ${avg >= 0 ? 'text-cyan' : 'text-rose'}`;
      }
      if (elRange) elRange.textContent = `Best: ${signed(summary.best_pnl_pct ?? 0)} | Worst: ${signed(summary.worst_pnl_pct ?? 0)}`;
      if (thExitPrice) thExitPrice.textContent = active ? 'Mark Price (Live)' : (_journalFilterType === 'all' ? 'Exit / Mark Price' : 'Exit Price');
    }

    const banner = document.getElementById('journal-truth-banner');
    if (banner) {
      banner.innerHTML = `<strong>Real forward trades only.</strong> ${summary.realized_count_all ?? 0} closed and ${summary.active_count_all ?? 0} open trades are counted`
        + `. Judging the model needs about ${MIN_JUDGE} independent closed trades &mdash; see the Live Scoreboard in the Performance tab.`;
    }
    const countNote = document.getElementById('journal-count-note');
    if (countNote) countNote.textContent = (data.count ?? records.length) > records.length ? `Showing the newest ${records.length} of ${data.count} records.` : '';

    // --- Populate table rows ---
    if (records.length === 0) {
      tbody.innerHTML = '<tr><td colspan="12" class="text-center">No trades found for the selected filters.</td></tr>';
      return;
    }

    tbody.innerHTML = '';
    records.forEach(r => {
      const tr = document.createElement('tr');
      const dirCls = r.direction === 'LONG' ? 'badge-long' : (r.direction === 'SHORT' ? 'badge-short' : 'badge-abstain');

      // Entry / Exit dates
      const entryDate = r.date || (r.logged_at ? r.logged_at.substring(0, 10) : '--');
      const exitDate = r.exit_date ? (outcomeIsActive(r) ? `${r.exit_date} (scheduled)` : r.exit_date) : '--';

      // Confidence
      const confStr = (r.confidence != null) ? `${Number(r.confidence).toFixed(1)}%` : '--';

      // Prices
      const fmtPrice = (p) => {
        if (!p && p !== 0) return '--';
        const v = Number(p);
        if (v >= 10) return `$${v.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
        if (v >= 0.1) return `$${v.toFixed(4)}`;
        return `$${v.toFixed(6)}`;
      };

      // PnL
      const pnlPct = r.pnl_pct != null ? Number(r.pnl_pct) : null;
      const pnlStr = pnlPct != null ? `${pnlPct >= 0 ? '+' : ''}${pnlPct.toFixed(2)}%` : '--';
      const pnlCls = pnlPct != null ? (pnlPct >= 0 ? 'text-emerald' : 'text-rose') : '';

      const dollarPnl = r.dollar_pnl != null ? Number(r.dollar_pnl) : null;
      const dollarStr = dollarPnl != null ? `${dollarPnl < 0 ? '-' : (dollarPnl > 0 ? '+' : '')}$${Math.abs(dollarPnl).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}` : '--';
      const dollarCls = dollarPnl != null ? (dollarPnl >= 0 ? 'text-emerald' : 'text-rose') : '';

      // Outcome badge
      const outcome = r.outcome || r.result || '--';
      let outcomeCls = 'badge-neutral';
      if (outcome === 'WIN') outcomeCls = 'badge-emerald';
      else if (outcome === 'LOSS') outcomeCls = 'badge-rose';
      else if (outcome === 'ACTIVE') outcomeCls = 'badge-indigo';
      const outcomeIcon = outcome === 'WIN' ? '✅' : (outcome === 'LOSS' ? '❌' : (outcome === 'ACTIVE' ? '⏳' : ''));

      // Era
      const era = r.era || (r.is_historical ? 'HISTORICAL' : 'LIVE FORWARD');

      tr.innerHTML = `
        <td>${escapeHtml(entryDate)}</td>
        <td>${escapeHtml(exitDate)}</td>
        <td><strong>${escapeHtml(r.asset_id || '--')}</strong></td>
        <td><span class="direction-badge ${dirCls}">${escapeHtml(r.direction || 'ABSTAIN')}</span></td>
        <td>${confStr}</td>
        <td>${fmtPrice(r.entry_price)}</td>
        <td>${fmtPrice(r.exit_price)}</td>
        <td class="${pnlCls}"><strong>${pnlStr}</strong></td>
        <td class="${dollarCls}"><strong>${dollarStr}</strong></td>
        <td><span class="badge ${outcomeCls}">${outcomeIcon} ${escapeHtml(outcome)}</span></td>
        <td><span class="badge badge-neutral">${escapeHtml(era)}</span></td>
        <td><button class="btn btn-outline btn-sm btn-view-journal-card" data-idx="${escapeHtml(r.id || '')}">View Card</button>
          ${outcomeIsActive(r) && (r.direction === 'LONG' || r.direction === 'SHORT') ? '<button class="btn btn-outline btn-sm btn-close-journal-trade">Close Trade</button>' : ''}</td>
      `;

      const closeBtn = tr.querySelector('.btn-close-journal-trade');
      if (closeBtn) closeBtn.addEventListener('click', async () => {
        const mark = r.exit_price != null ? ` at the current mark (${fmtPrice(r.exit_price)})` : '';
        const typed = prompt(`Close ${r.direction} ${r.asset_id} opened ${entryDate}${mark}?
Enter an exit price, or leave empty to use the mark.`, '');
        if (typed === null) return;
        const qs = typed.trim() ? `?exit_price=${encodeURIComponent(typed.trim())}` : '';
        closeBtn.disabled = true;
        try {
          const res = await fetch(`/api/journal/${encodeURIComponent(r.id)}/close${qs}`, { method: 'POST' });
          const body = await res.json().catch(() => ({}));
          if (!res.ok) throw new Error(body.detail || `HTTP ${res.status}`);
          loadJournal();
        } catch (e) {
          closeBtn.disabled = false;
          alert(`Could not close the trade: ${e.message}`);
        }
      });

      tr.querySelector('.btn-view-journal-card').addEventListener('click', () => {
        showCardViewerModal(r);
      });

      tbody.appendChild(tr);
    });
  } catch (err) {
    console.error('Failed to load trade journal:', err);
    tbody.innerHTML = '<tr><td colspan="12" class="text-center text-rose">Failed to load trade journal.</td></tr>';
  }
}

function outcomeIsActive(r) {
  return String(r.outcome || '').toUpperCase() === 'ACTIVE' || /ACTIVE/i.test(String(r.status || '')) && !/WIN|LOSS/i.test(String(r.status || ''));
}

function showCardViewerModal(record) {
  const modal = document.getElementById('modal-card-viewer');
  const title = document.getElementById('viewer-title');
  const body = document.getElementById('viewer-card-text');

  if (modal && title && body) {
    title.textContent = `${record.asset_id} Trade Card (${record.date || ''})`;
    body.textContent = record.card_text || 'Card text unavailable.';

    // Populate metadata strip
    const metaDate = document.getElementById('viewer-meta-date');
    if (metaDate) metaDate.textContent = record.date || '--';

    const metaDir = document.getElementById('viewer-meta-dir');
    if (metaDir) {
      metaDir.textContent = record.direction || 'ABSTAIN';
      metaDir.className = `exec-val ${record.direction === 'LONG' ? 'text-emerald' : (record.direction === 'SHORT' ? 'text-rose' : 'text-slate')}`;
    }

    const metaEntry = document.getElementById('viewer-meta-entry');
    if (metaEntry) {
      metaEntry.textContent = record.entry_price ? `$${Number(record.entry_price).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}` : '$--';
    }

    const metaTp = document.getElementById('viewer-meta-tp');
    if (metaTp) {
      metaTp.textContent = (record.take_profit && record.direction !== 'ABSTAIN')
        ? `$${Number(record.take_profit).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
        : '--';
    }

    const metaSl = document.getElementById('viewer-meta-sl');
    if (metaSl) {
      metaSl.textContent = (record.stop_loss && record.direction !== 'ABSTAIN')
        ? `$${Number(record.stop_loss).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
        : '--';
    }

    const metaAcc = document.getElementById('viewer-meta-acc');
    const acc = record.historical_accuracy || {};
    if (metaAcc) {
      if (acc && acc.available && acc.directional_accuracy_pct > 0) {
        metaAcc.textContent = `${acc.directional_accuracy_pct.toFixed(1)}%`;
        metaAcc.className = `exec-val ${acc.directional_accuracy_pct >= 60 ? 'text-emerald' : 'text-amber'}`;
      } else {
        metaAcc.textContent = '--%';
        metaAcc.className = 'exec-val text-slate';
      }
    }

    modal.classList.add('active');
  }
}

// =========================================================================
// TAB 5: Live PnL & Performance Studio
// =========================================================================

let _perfTimeframe = '1Y';
let _perfAssetFilter = 'ALL';
let _perfScaleMode = 'pct';
let _activeBenchmarks = new Set(['BTC', 'SP500']);
let _perfDataCache = null;

function initPerformanceControls() {
  const pills = document.querySelectorAll('#perf-timeframe-pills button');
  pills.forEach(btn => {
    btn.addEventListener('click', () => {
      pills.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      _perfTimeframe = btn.getAttribute('data-perf-tf') || '1Y';
      loadPerformanceDashboard(true);
    });
  });

  const scalePills = document.querySelectorAll('#perf-scale-mode-pills button');
  scalePills.forEach(btn => {
    btn.addEventListener('click', () => {
      scalePills.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      _perfScaleMode = btn.getAttribute('data-scale-mode') || 'pct';
      updateBenchmarkChart();
    });
  });

  const assetFilter = document.getElementById('perf-asset-filter');
  if (assetFilter) {
    assetFilter.value = _perfAssetFilter;
    assetFilter.addEventListener('change', () => {
      _perfAssetFilter = assetFilter.value;
      loadPerformanceDashboard(true);
    });
  }

  const btnDefaults = document.getElementById('btn-perf-bench-defaults');
  if (btnDefaults) {
    btnDefaults.addEventListener('click', () => {
      _activeBenchmarks = new Set(['BTC', 'SP500']);
      syncBenchmarkChipClasses();
      updateBenchmarkChart();
    });
  }

  const btnAll = document.getElementById('btn-perf-bench-all');
  if (btnAll) {
    btnAll.addEventListener('click', () => {
      if (_perfDataCache && _perfDataCache.equity_curve && _perfDataCache.equity_curve.benchmarks) {
        _activeBenchmarks = new Set(Object.keys(_perfDataCache.equity_curve.benchmarks));
      } else {
        _activeBenchmarks = new Set(['BTC', 'SP500', 'ETH', 'NVDA', 'GOLD', 'SOL', 'GOOGL', 'BRK_B', 'JPY_USD']);
      }
      syncBenchmarkChipClasses();
      updateBenchmarkChart();
    });
  }

  const btnClear = document.getElementById('btn-perf-bench-clear');
  if (btnClear) {
    btnClear.addEventListener('click', () => {
      _activeBenchmarks.clear();
      syncBenchmarkChipClasses();
      updateBenchmarkChart();
    });
  }

  const btnRefresh = document.getElementById('btn-refresh-performance');
  if (btnRefresh) {
    btnRefresh.addEventListener('click', () => loadPerformanceDashboard(true));
  }
}

function syncBenchmarkChipClasses() {
  const container = document.getElementById('perf-benchmark-chips');
  if (!container) return;
  container.querySelectorAll('.perf-bench-chip').forEach(chip => {
    const aid = chip.getAttribute('data-bench-id');
    if (_activeBenchmarks.has(aid)) {
      chip.classList.add('active');
    } else {
      chip.classList.remove('active');
    }
  });
}

function updateBenchmarkChart() {
  if (_perfDataCache && _perfDataCache.equity_curve && typeof renderPerformanceEquityChart === 'function') {
    renderPerformanceEquityChart(_perfDataCache.equity_curve, {
      activeBenchmarks: _activeBenchmarks,
      scaleMode: _perfScaleMode,
    });
  }
}

function renderBenchmarkChips(benchmarks = {}) {
  const container = document.getElementById('perf-benchmark-chips');
  if (!container) return;

  container.innerHTML = '';
  const entries = Object.entries(benchmarks);
  if (entries.length === 0) {
    container.innerHTML = '<span style="font-size: 0.75rem; color: var(--text-muted);">No benchmark data available</span>';
    return;
  }

  entries.forEach(([aid, bm]) => {
    const chip = document.createElement('button');
    chip.type = 'button';
    chip.className = `perf-bench-chip ${_activeBenchmarks.has(aid) ? 'active' : ''}`;
    chip.setAttribute('data-bench-id', aid);
    chip.style.setProperty('--chip-color', bm.color || '#00F0FF');
    chip.style.setProperty('--chip-glow', `${bm.color || '#00F0FF'}44`);

    const retVal = bm.latest_return_pct ?? 0;
    const retSign = retVal >= 0 ? '+' : '';
    const retColor = retVal >= 0 ? 'text-emerald' : 'text-rose';

    chip.innerHTML = `
      <span class="chip-dot"></span>
      <span>${escapeHtml(bm.name || aid)}</span>
      <span class="chip-ret ${retColor}">${retSign}${retVal.toFixed(1)}%</span>
    `;

    chip.addEventListener('click', () => {
      if (_activeBenchmarks.has(aid)) {
        _activeBenchmarks.delete(aid);
        chip.classList.remove('active');
      } else {
        _activeBenchmarks.add(aid);
        chip.classList.add('active');
      }
      updateBenchmarkChart();
    });

    container.appendChild(chip);
  });
}

// Where the live price sits on the SL -> TP band, how far it has travelled from entry toward the take-profit
// (negative = toward the stop) and the result in R (multiples of the stop distance). Mirrors core/portfolio_analytics.py.
function tpslCalc(p, price) {
  const entry = Number(p.entry_price), tp = Number(p.take_profit), sl = Number(p.stop_loss);
  const sgn = p.direction === 'LONG' ? 1 : -1;
  const band = sgn * (tp - sl);
  const unreal = entry > 0 ? sgn * (price - entry) / entry * 100 : 0;
  const tpDist = entry > 0 ? Math.abs(tp - entry) / entry * 100 : 0;
  const slDist = entry > 0 ? Math.abs(entry - sl) / entry * 100 : 0;
  const clamp = (v) => Math.max(0, Math.min(100, v));
  return {
    unrealizedPct: unreal,
    gauge: band > 0 ? clamp(sgn * (price - sl) / band * 100) : 50,
    entryGauge: band > 0 ? clamp(sgn * (entry - sl) / band * 100) : 50,
    progressToTp: tpDist > 0 ? unreal / tpDist * 100 : 0,
    r: slDist > 0 ? unreal / slDist : 0,
  };
}

// The bar runs from the ENTRY marker to the needle: green toward the take-profit, red toward the stop.
function applyGauge(tr, p) {
  const fill = tr.querySelector('.tpsl-fill');
  const needle = tr.querySelector('.tpsl-needle');
  const tick = tr.querySelector('.tpsl-entry-tick');
  const label = tr.querySelector('.tpsl-label-pct');
  const sub = tr.querySelector('.tpsl-sub');
  const g = Number(p.gauge_pct), e = Number(p.entry_gauge_pct ?? 50);
  if (fill) {
    fill.style.left = `${Math.min(g, e)}%`;
    fill.style.width = `${Math.abs(g - e)}%`;
    fill.className = `tpsl-fill ${p.unrealized_pct >= 0 ? 'tpsl-fill-win' : 'tpsl-fill-loss'}`;
  }
  if (needle) needle.style.left = `${g}%`;
  if (tick) tick.style.left = `${e}%`;
  const prog = Number(p.progress_to_tp_pct ?? 0), r = Number(p.r_multiple ?? 0);
  if (label) {
    label.textContent = `${prog >= 0 ? '+' : ''}${prog.toFixed(0)}% to TP`;
    label.classList.toggle('tpsl-away', prog < 0);
  }
  if (sub) sub.textContent = `${r >= 0 ? '+' : ''}${r.toFixed(2)}R  (1R = distance to stop)`;
}

function renderScoreboard(sb) {
  if (!sb) return;
  const $ = (id) => document.getElementById(id);
  const closed = sb.closed || {}, base = sb.baselines || {}, dirs = sb.by_direction || {}, verdict = sb.verdict || {}, open = sb.open || {};
  const pct = (v) => (v == null ? '--' : `${Number(v).toFixed(1)}%`);
  const signed = (v) => (v == null ? '--' : `${v >= 0 ? '+' : ''}${Number(v).toFixed(2)}%`);
  const money = (v) => `${v >= 0 ? '+' : '-'}$${Math.abs(v).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  const set = (id, text) => { const el = $(id); if (el) el.textContent = text; };

  const badge = $('sb-verdict-badge');
  if (badge) {
    badge.textContent = verdict.label || '--';
    badge.className = `badge ${verdict.level === 'supported' ? 'badge-emerald' : (verdict.level === 'no_edge' ? 'badge-rose' : 'badge-neutral')}`;
  }
  set('sb-closed', closed.n ?? 0);
  set('sb-closed-sub', `${closed.independent ?? 0} independent; ${verdict.needed_independent ?? 30} needed to judge`);
  set('sb-winrate', closed.n ? pct(closed.win_rate_pct) : '--');
  set('sb-winrate-sub', closed.n && closed.ci95 ? `95% CI ${closed.ci95.low}% to ${closed.ci95.high}% (${closed.wins}W / ${closed.losses}L)` : 'no closed trades yet');
  set('sb-always-long', pct(base.always_long_win_pct));
  set('sb-blind', pct(base.blind_same_mix_win_pct));
  set('sb-bar-sub', base.bar_pct != null ? `bar to beat: ${base.bar_pct}% (best of this, always-long, 50%)` : 'the bar is the best of this, always-long and 50%');
  set('sb-mean', closed.n ? signed(closed.mean_pnl_pct) : '--');
  set('sb-mean-sub', base.always_long_mean_pct != null ? `holding the market over the same windows: ${signed(base.always_long_mean_pct)}` : ' ');
  set('sb-open', `${open.count ?? 0} in ${open.distinct_assets ?? 0} assets`);
  const clusters = Object.entries(open.by_cluster || {}).map(([k, v]) => `${k} x${v}`).join(', ');
  set('sb-open-sub', `${open.count ? money(open.floating_dollar_pnl ?? 0) + ' floating. ' : ''}${clusters}`.trim() || ' ');

  const l = dirs.long || {}, sh = dirs.short || {};
  const sideTxt = (name, d) => (d.n ? `${name}: ${d.n} closed, ${pct(d.win_rate_pct)} won (the market moved that way in ${pct(d.market_moved_that_way_pct)} of those windows).` : `${name}: none closed yet.`);
  set('sb-verdict-text', `${verdict.reason || ''} ${sideTxt('Longs', l)} ${sideTxt('Shorts', sh)} ${sb.open && sb.open.note ? sb.open.note : ''}`.trim());

  const fl = sb.forward_ledger;
  set('sb-ledger', fl
    ? `Forward test of the market-context filter: ${fl.logged_rows ?? 0} readings logged, ${fl.resolved_rows ?? 0} resolved; ${fl.favorable_independent ?? 0} of ${fl.min_independent_favorable ?? 30} independent favorable trades needed before any verdict (${fl.status || ''}${fl.first_resolved_expected ? '; first outcomes expected ' + fl.first_resolved_expected : ''}).`
    : '');

  const tbody = $('sb-trades-tbody');
  if (tbody) {
    const rows = sb.trades || [];
    if (!rows.length) {
      tbody.innerHTML = '<tr><td colspan="7" class="text-center">No closed real trades yet.</td></tr>';
    } else {
      tbody.innerHTML = '';
      rows.slice().reverse().forEach((t) => {
        const tr = document.createElement('tr');
        const cls = (v) => (v == null ? '' : (v >= 0 ? 'text-emerald' : 'text-rose'));
        tr.innerHTML = `
          <td><strong>${escapeHtml(t.asset_id)}</strong></td>
          <td><span class="direction-badge ${t.direction === 'LONG' ? 'badge-long' : 'badge-short'}">${escapeHtml(t.direction)}</span></td>
          <td>${escapeHtml(t.entry_date)}</td>
          <td>${escapeHtml(t.exit_date)}</td>
          <td class="${cls(t.pnl_pct)}"><strong>${signed(t.pnl_pct)}</strong></td>
          <td class="${cls(t.market_move_pct)}">${signed(t.market_move_pct)}</td>
          <td class="${cls(t.vs_always_long_pct)}">${signed(t.vs_always_long_pct)}</td>`;
        tbody.appendChild(tr);
      });
    }
  }
}

async function loadPerformanceDashboard(forceReload = false) {
  const tbody = document.getElementById('perf-active-tbody');
  if (!tbody) return;

  try {
    const url = `/api/performance?timeframe=${_perfTimeframe}${_perfAssetFilter && _perfAssetFilter !== 'ALL' ? `&asset_id=${_perfAssetFilter}` : ''}`;
    const res = await fetch(url);
    const data = await res.json();
    if (!data || !data.success) return;

    _perfDataCache = data;
    renderScoreboard(data.scoreboard);
    const kpis = data.kpis || {};
    const kpiNote = document.getElementById('perf-kpi-note');
    if (kpiNote) {
      const sbc = (data.scoreboard && data.scoreboard.closed) || {};
      kpiNote.innerHTML = `<strong>These statistics describe ${kpis.total_closed_trades ?? 0} closed real trade${(kpis.total_closed_trades ?? 0) === 1 ? '' : 's'} (${sbc.independent ?? 0} independent).</strong> `
        + 'Sharpe, profit factor, drawdown and expectancy are not meaningful below about 30 independent trades; treat them as a log, not evidence.';
    }
    const active = data.active_positions || [];
    const equity = data.equity_curve || {};
    const attribution = data.asset_attribution || [];
    const dir = data.direction_breakdown || {};

    // 1. Populate KPI Cards
    const elRealized = document.getElementById('perf-stat-realized-pnl');
    const elClosedTrades = document.getElementById('perf-stat-closed-trades');
    const elFloating = document.getElementById('perf-stat-floating-pnl');
    const elActiveCount = document.getElementById('perf-stat-active-count');
    const elSharpe = document.getElementById('perf-stat-sharpe');
    const elSortino = document.getElementById('perf-stat-sortino');
    const elPF = document.getElementById('perf-stat-profit-factor');
    const elWR = document.getElementById('perf-stat-winrate');
    const elWL = document.getElementById('perf-stat-winloss');
    const elMaxDD = document.getElementById('perf-stat-max-dd');
    const elExp = document.getElementById('perf-stat-expectancy');
    const elPayoff = document.getElementById('perf-stat-payoff');

    const fmtMoney = (v) => `${v >= 0 ? '+' : '-'}$${Math.abs(v).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;

    if (elRealized) {
      const val = kpis.total_realized_dollar ?? 0;
      elRealized.textContent = fmtMoney(val);
      elRealized.className = `stat-value ${val >= 0 ? 'text-emerald' : 'text-rose'}`;
    }
    if (elClosedTrades) elClosedTrades.textContent = `${kpis.total_closed_trades ?? '--'} Closed Trades`;

    if (elFloating) {
      const val = kpis.floating_dollar_pnl ?? 0;
      elFloating.textContent = fmtMoney(val);
      elFloating.className = `stat-value ${val >= 0 ? 'text-cyan' : 'text-rose'}`;
    }
    if (elActiveCount) elActiveCount.textContent = `${kpis.active_positions_count ?? 0} Active Positions (${kpis.floating_pct ?? 0}%)`;

    if (elSharpe) {
      const s = kpis.sharpe_ratio ?? 0;
      elSharpe.textContent = `${s.toFixed(2)}`;
      elSharpe.className = `stat-value ${s >= 1.5 ? 'text-emerald' : (s >= 1.0 ? 'text-cyan' : 'text-amber')}`;
    }
    if (elSortino) elSortino.textContent = `${(kpis.sortino_ratio ?? 0).toFixed(2)}`;

    if (elPF) {
      const pf = kpis.profit_factor ?? 0;
      elPF.textContent = `${pf.toFixed(2)}`;
      elPF.className = `stat-value ${pf >= 2.0 ? 'text-emerald' : (pf >= 1.2 ? 'text-cyan' : 'text-rose')}`;
    }

    if (elWR) {
      const wr = kpis.win_rate ?? 0;
      elWR.textContent = `${wr.toFixed(1)}%`;
      elWR.className = `stat-value ${wr >= 60 ? 'text-emerald' : (wr >= 50 ? 'text-amber' : 'text-rose')}`;
    }
    if (elWL) elWL.textContent = `${kpis.winning_trades ?? 0} Wins / ${kpis.losing_trades ?? 0} Losses`;

    if (elMaxDD) {
      const dd = kpis.max_drawdown_pct ?? 0;
      elMaxDD.textContent = `-${dd.toFixed(2)}%`;
      elMaxDD.className = `stat-value ${dd <= 25 ? 'text-emerald' : (dd <= 45 ? 'text-amber' : 'text-rose')}`;
    }

    const elUW = document.getElementById('perf-stat-underwater');
    if (elUW) elUW.textContent = `Under water: ${kpis.current_days_under_water ?? 0} days (longest ${kpis.longest_days_under_water ?? 0} days)`;

    if (elExp) {
      const exp = kpis.expectancy_pct ?? 0;
      elExp.textContent = `${exp >= 0 ? '+' : ''}${exp.toFixed(2)}%`;
      elExp.className = `stat-value ${exp >= 0 ? 'text-cyan' : 'text-rose'}`;
    }

    if (elPayoff) elPayoff.textContent = `${(kpis.payoff_ratio ?? 0).toFixed(2)}`;

    // 2. Populate Active Mark-to-Market Positions
    const activeBadge = document.getElementById('perf-active-badge');
    if (activeBadge) activeBadge.textContent = `${active.length} Open ${active.length === 1 ? 'Trade' : 'Trades'}`;

    if (active.length === 0) {
      tbody.innerHTML = '<tr><td colspan="10" class="text-center" style="padding: 24px; color: var(--text-muted);">🛡️ No active trades currently open. 100% capital preserved in collateral.</td></tr>';
    } else {
      tbody.innerHTML = '';
      active.forEach(p => {
        const tr = document.createElement('tr');
        tr.setAttribute('data-asset-id', p.asset_id);
        if (p.id) tr.setAttribute('data-trade-id', p.id);
        const dirCls = p.direction === 'LONG' ? 'badge-long' : 'badge-short';
        const unPnlCls = p.unrealized_pct >= 0 ? 'text-emerald' : 'text-rose';
        const unDollarCls = p.unrealized_dollar >= 0 ? 'text-emerald' : 'text-rose';

        const fmtP = (num) => {
          if (!num && num !== 0) return '--';
          const v = Number(num);
          if (v >= 10) return `$${v.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
          return `$${v.toFixed(4)}`;
        };

        tr.innerHTML = `
          <td>
            <div><strong>${escapeHtml(p.asset_id)}</strong> <small style="color: var(--text-muted); font-size: 0.75rem;">${escapeHtml(p.asset_name)}</small></div>
            <div style="font-size: 0.72rem; color: var(--color-cyan); margin-top: 2px;">Entry: ${escapeHtml(p.entry_date || '--')}</div>
          </td>
          <td><span class="direction-badge ${dirCls}">${escapeHtml(p.direction)}</span></td>
          <td>${fmtP(p.entry_price)}</td>
          <td><strong style="color: var(--color-cyan);" class="perf-live-price">${fmtP(p.current_price)}</strong></td>
          <td class="perf-cell-pct"><strong class="perf-unrealized-pct ${unPnlCls}">${p.unrealized_pct >= 0 ? '+' : ''}${p.unrealized_pct.toFixed(2)}%</strong></td>
          <td class="perf-cell-dollar"><strong class="perf-unrealized-dollar ${unDollarCls}">${p.unrealized_dollar >= 0 ? '+' : '-'}$${Math.abs(p.unrealized_dollar).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</strong></td>
          <td>
            <div class="tpsl-progress-wrapper" title="SL: ${fmtP(p.stop_loss)} | Entry: ${fmtP(p.entry_price)} | Current: ${fmtP(p.current_price)} | TP: ${fmtP(p.take_profit)}">
              <div class="tpsl-labels">
                <span class="tpsl-label-sl">SL ${fmtP(p.stop_loss)}</span>
                <span class="tpsl-label-pct"></span>
                <span class="tpsl-label-tp">TP ${fmtP(p.take_profit)}</span>
              </div>
              <div class="tpsl-track">
                <div class="tpsl-fill"></div>
                <div class="tpsl-entry-tick" title="Entry"></div>
                <div class="tpsl-needle"></div>
              </div>
              <span class="tpsl-sub"></span>
            </div>
          </td>
          <td><span class="badge badge-neutral">Day ${p.days_active}/21</span></td>
          <td>${fmtP(p.position_size_usd)}<span class="pos-size-sub">margin ${fmtP(p.margin_usd)} x ${Number(p.leverage || 1).toFixed(0)}</span></td>
          <td><span class="badge badge-indigo" style="font-size: 0.75rem;">${escapeHtml(p.regime_name)}</span></td>
        `;
        applyGauge(tr, p);
        tbody.appendChild(tr);
      });
    }

    // 3. Render Benchmark Selector & Charts
    renderBenchmarkChips(equity.benchmarks || {});

    if (typeof renderPerformanceEquityChart === 'function') {
      renderPerformanceEquityChart(equity, {
        activeBenchmarks: _activeBenchmarks,
        scaleMode: _perfScaleMode,
      });
    }
    if (typeof renderPerformanceDrawdownChart === 'function') {
      renderPerformanceDrawdownChart(equity);
    }

    const currentDdLabel = document.getElementById('perf-current-dd');
    if (currentDdLabel && equity.drawdown && equity.drawdown.length) {
      const lastDd = equity.drawdown[equity.drawdown.length - 1];
      currentDdLabel.textContent = `${lastDd.toFixed(2)}% from peak`;
    }

    // 4. Asset Profit Attribution Table
    const attrTbody = document.getElementById('perf-attribution-tbody');
    if (attrTbody) {
      if (attribution.length === 0) {
        attrTbody.innerHTML = '<tr><td colspan="5" class="text-center">No closed trades for attribution.</td></tr>';
      } else {
        attrTbody.innerHTML = '';
        attribution.forEach(a => {
          const row = document.createElement('tr');
          const pnlCls = a.total_dollar_pnl >= 0 ? 'text-emerald' : 'text-rose';
          row.innerHTML = `
            <td><strong>${escapeHtml(a.asset_id)}</strong> <small style="color: var(--text-muted);">${escapeHtml(a.asset_name)}</small></td>
            <td>${a.trades} (${a.wins}W / ${a.losses}L)</td>
            <td><strong class="${a.win_rate >= 55 ? 'text-emerald' : 'text-amber'}">${a.win_rate.toFixed(1)}%</strong></td>
            <td class="${a.avg_return_pct >= 0 ? 'text-cyan' : 'text-rose'}">${a.avg_return_pct >= 0 ? '+' : ''}${a.avg_return_pct.toFixed(2)}%</td>
            <td class="${pnlCls}"><strong>${a.total_dollar_pnl >= 0 ? '+' : '-'}$${Math.abs(a.total_dollar_pnl).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</strong></td>
          `;
          attrTbody.appendChild(row);
        });
      }
    }

    // 5. Directional Breakdown
    if (dir.long) {
      const elLPnl = document.getElementById('perf-long-pnl');
      const elLWr = document.getElementById('perf-long-wr');
      const elLCnt = document.getElementById('perf-long-count');
      if (elLPnl) elLPnl.textContent = fmtMoney(dir.long.total_dollar_pnl);
      if (elLWr) elLWr.textContent = `${dir.long.win_rate.toFixed(1)}%`;
      if (elLCnt) elLCnt.textContent = `${dir.long.count} trades`;
    }
    if (dir.short) {
      const elSPnl = document.getElementById('perf-short-pnl');
      const elSWr = document.getElementById('perf-short-wr');
      const elSCnt = document.getElementById('perf-short-count');
      if (elSPnl) elSPnl.textContent = fmtMoney(dir.short.total_dollar_pnl);
      if (elSWr) elSWr.textContent = `${dir.short.win_rate.toFixed(1)}%`;
      if (elSCnt) elSCnt.textContent = `${dir.short.count} trades`;
    }
  } catch (err) {
    console.error('Failed to load performance dashboard:', err);
  }
}

function updatePerformanceLiveTicks(board) {
  if (!board || !Array.isArray(board) || !_perfDataCache) return;
  const tbody = document.getElementById('perf-active-tbody');
  if (!tbody) return;

  const quoteMap = {};
  board.forEach(item => {
    if (item && item.id && item.price) {
      quoteMap[item.id.toUpperCase()] = Number(item.price);
    }
  });

  const active = _perfDataCache.active_positions || [];
  if (active.length === 0) return;

  let totalFloatingDollar = 0;
  let hasUpdatedAny = false;

  active.forEach(p => {
    const aid = (p.asset_id || '').toUpperCase();
    const liveP = quoteMap[aid];
    if (liveP && liveP > 0) {
      p.current_price = liveP;
      const m = tpslCalc(p, liveP);
      p.unrealized_pct = m.unrealizedPct;
      p.unrealized_dollar = Number((p.position_size_usd * (p.unrealized_pct / 100.0)).toFixed(2));
      p.gauge_pct = m.gauge;
      p.entry_gauge_pct = m.entryGauge;
      p.progress_to_tp_pct = m.progressToTp;
      p.r_multiple = m.r;
      hasUpdatedAny = true;
    }
    totalFloatingDollar += (p.unrealized_dollar || 0);
  });

  if (!hasUpdatedAny) return;

  // In-place DOM update for table rows
  const rows = tbody.querySelectorAll('tr[data-trade-id], tr[data-asset-id]');
  rows.forEach(tr => {
    const tid = tr.getAttribute('data-trade-id');
    const aid = tr.getAttribute('data-asset-id');
    const p = (tid ? active.find(item => String(item.id) === String(tid)) : null) || active.find(item => item.asset_id === aid);
    if (!p) return;

    const fmtP = (num) => {
      if (!num && num !== 0) return '--';
      const v = Number(num);
      if (v >= 10) return `$${v.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
      return `$${v.toFixed(4)}`;
    };

    const priceCell = tr.querySelector('.perf-live-price');
    if (priceCell) priceCell.textContent = fmtP(p.current_price);

    const retCell = tr.querySelector('.perf-unrealized-pct');
    if (retCell) {
      retCell.textContent = `${p.unrealized_pct >= 0 ? '+' : ''}${p.unrealized_pct.toFixed(2)}%`;
      retCell.className = `perf-unrealized-pct ${p.unrealized_pct >= 0 ? 'text-emerald' : 'text-rose'}`;
    }

    const dollarCell = tr.querySelector('.perf-unrealized-dollar');
    if (dollarCell) {
      dollarCell.textContent = `${p.unrealized_dollar >= 0 ? '+' : '-'}$${Math.abs(p.unrealized_dollar).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
      dollarCell.className = `perf-unrealized-dollar ${p.unrealized_dollar >= 0 ? 'text-emerald' : 'text-rose'}`;
    }

    applyGauge(tr, p);

    const wrapper = tr.querySelector('.tpsl-progress-wrapper');
    if (wrapper) wrapper.title = `SL: ${fmtP(p.stop_loss)} | Entry: ${fmtP(p.entry_price)} | Current: ${fmtP(p.current_price)} | TP: ${fmtP(p.take_profit)}`;
  });

  // Update floating PnL stat card and active count % without re-rendering everything
  const elFloating = document.getElementById('perf-stat-floating-pnl');
  if (elFloating) {
    const fmtMoney = (v) => `${v >= 0 ? '+' : '-'}$${Math.abs(v).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
    elFloating.textContent = fmtMoney(totalFloatingDollar);
    elFloating.className = `stat-value ${totalFloatingDollar >= 0 ? 'text-cyan' : 'text-rose'}`;
  }

  const elActiveCount = document.getElementById('perf-stat-active-count');
  if (elActiveCount && _perfDataCache) {
    const initCap = (_perfDataCache.meta && _perfDataCache.meta.initial_capital) ? _perfDataCache.meta.initial_capital : 1000.0;
    const floatPct = initCap > 0 ? ((totalFloatingDollar / initCap) * 100.0).toFixed(2) : '0.00';
    elActiveCount.textContent = `${active.length} Active Positions (${floatPct}%)`;
  }
}

// --- Settings & Webhooks ---
async function loadSettings() {
  try {
    const res = await fetch('/api/settings');
    const data = await res.json();
    HubState.settings = data.settings || {};

    const cfgCap = document.getElementById('cfg-capital');
    const cfgLev = document.getElementById('cfg-leverage');
    const cfgRisk = document.getElementById('cfg-risk-pct');
    const cfgBot = document.getElementById('cfg-bot-name');
    const cfgAvatar = document.getElementById('cfg-avatar-url');
    const cfgAutoEnabled = document.getElementById('cfg-auto-run-enabled');
    const cfgAutoTime = document.getElementById('cfg-auto-run-time');
    const cfgTradeMonEnabled = document.getElementById('cfg-trade-monitor-enabled');
    const cfgTradeMonInterval = document.getElementById('cfg-trade-monitor-interval');

    if (cfgCap && HubState.settings.capital) cfgCap.value = HubState.settings.capital;
    if (cfgLev && HubState.settings.default_leverage) cfgLev.value = HubState.settings.default_leverage;
    if (cfgRisk && HubState.settings.risk_per_trade_pct) cfgRisk.value = HubState.settings.risk_per_trade_pct;
    const cfgMargin = document.getElementById('cfg-margin-pct');
    const cfgCryptoMargin = document.getElementById('cfg-crypto-margin-pct');
    if (cfgMargin && HubState.settings.margin_pct_per_trade) cfgMargin.value = HubState.settings.margin_pct_per_trade;
    if (cfgCryptoMargin && HubState.settings.crypto_margin_pct_per_trade) cfgCryptoMargin.value = HubState.settings.crypto_margin_pct_per_trade;
    const cfgTrendOn = document.getElementById('cfg-trend-sizing');
    const cfgTrendUp = document.getElementById('cfg-trend-up');
    const cfgTrendDown = document.getElementById('cfg-trend-down');
    if (cfgTrendOn) cfgTrendOn.checked = HubState.settings.trend_sizing_enabled !== false;
    if (cfgTrendUp && HubState.settings.trend_size_up != null) cfgTrendUp.value = HubState.settings.trend_size_up;
    if (cfgTrendDown && HubState.settings.trend_size_down != null) cfgTrendDown.value = HubState.settings.trend_size_down;
    const cfgCluster = document.getElementById('cfg-max-open-cluster');
    const cfgShorts = document.getElementById('cfg-shorts-mode');
    const cfgProbe = document.getElementById('cfg-short-probe-scale');
    if (cfgCluster && HubState.settings.max_open_per_cluster) cfgCluster.value = HubState.settings.max_open_per_cluster;
    if (cfgShorts && HubState.settings.shorts_mode) cfgShorts.value = HubState.settings.shorts_mode;
    if (cfgProbe && HubState.settings.short_probe_scale) cfgProbe.value = Math.round(HubState.settings.short_probe_scale * 100);
    renderDiscordChannels(HubState.settings.discord_channels || []);
    if (cfgBot && HubState.settings.discord_bot_name) cfgBot.value = HubState.settings.discord_bot_name;
    if (cfgAvatar && HubState.settings.discord_avatar_url) cfgAvatar.value = HubState.settings.discord_avatar_url;
    if (cfgAutoEnabled) cfgAutoEnabled.checked = Boolean(HubState.settings.auto_run_enabled);
    if (cfgAutoTime && HubState.settings.auto_run_time) cfgAutoTime.value = HubState.settings.auto_run_time;
    if (cfgTradeMonEnabled) cfgTradeMonEnabled.checked = HubState.settings.trade_monitor_enabled !== false;
    if (cfgTradeMonInterval && HubState.settings.trade_monitor_interval_minutes) cfgTradeMonInterval.value = HubState.settings.trade_monitor_interval_minutes;
    const cfgTsFan = document.getElementById('cfg-timescale-fan');
    const cfgTsGate = document.getElementById('cfg-timescale-gate');
    if (cfgTsFan) cfgTsFan.checked = HubState.settings.timescale_fan_enabled !== false;
    if (cfgTsGate) cfgTsGate.checked = HubState.settings.timescale_agreement_gate !== false;
    const cfgFanRr = document.getElementById('cfg-fan-min-rr');
    if (cfgFanRr && HubState.settings.fan_min_risk_reward != null) cfgFanRr.value = HubState.settings.fan_min_risk_reward;
    const cfgTuned = document.getElementById('cfg-tuned-gates');
    if (cfgTuned) cfgTuned.checked = HubState.settings.tuned_gates_enabled !== false;
    const cfgTpCap = document.getElementById('cfg-tp-cap');
    if (cfgTpCap && HubState.settings.take_profit_cap_pct != null) cfgTpCap.value = HubState.settings.take_profit_cap_pct;
    const cfgTrainMethod = document.getElementById('cfg-training-method');
    if (cfgTrainMethod && HubState.settings.training_method) cfgTrainMethod.value = HubState.settings.training_method;
    const cfgTestYears = document.getElementById('cfg-training-test-years');
    if (cfgTestYears && Array.isArray(HubState.settings.training_test_years)) cfgTestYears.value = HubState.settings.training_test_years.join(', ');
    const cfgValYears = document.getElementById('cfg-training-val-years');
    if (cfgValYears && Array.isArray(HubState.settings.training_validation_years)) cfgValYears.value = HubState.settings.training_validation_years.join(', ');

    const cfgKey = document.getElementById('cfg-api-key');
    if (cfgKey) {
      cfgKey.value = HubState.apiKey || HubState.settings.api_key || '';
    }
  } catch (err) {
    console.error('Failed to load settings:', err);
  }
}

async function savePortfolioSettings(e) {
  e.preventDefault();
  const capital = parseFloat(document.getElementById('cfg-capital').value);
  const leverage = parseFloat(document.getElementById('cfg-leverage').value);
  const risk = parseFloat(document.getElementById('cfg-risk-pct').value);
  const clampPct = (v, d) => (Number.isFinite(v) ? Math.min(Math.max(v, 1), 100) : d);
  const marginPct = clampPct(parseFloat(document.getElementById('cfg-margin-pct')?.value), 30);
  const cryptoMarginPct = clampPct(parseFloat(document.getElementById('cfg-crypto-margin-pct')?.value), 10);
  const autoEnabled = document.getElementById('cfg-auto-run-enabled')?.checked || false;
  const autoTime = document.getElementById('cfg-auto-run-time')?.value || '18:00';
  const tradeMonEnabled = document.getElementById('cfg-trade-monitor-enabled')?.checked ?? true;
  const tradeMonInterval = parseInt(document.getElementById('cfg-trade-monitor-interval')?.value || '30', 10);
  const maxOpenCluster = parseInt(document.getElementById('cfg-max-open-cluster')?.value || '2', 10);
  const shortsMode = document.getElementById('cfg-shorts-mode')?.value || 'probe';
  const shortProbeScale = Math.min(Math.max(parseFloat(document.getElementById('cfg-short-probe-scale')?.value || '50'), 5), 100) / 100;
  const timescaleFan = document.getElementById('cfg-timescale-fan')?.checked ?? true;
  const timescaleGate = document.getElementById('cfg-timescale-gate')?.checked ?? true;
  const fanMinRr = Math.min(Math.max(parseFloat(document.getElementById('cfg-fan-min-rr')?.value || '1'), 0.1), 5);
  const tunedGates = document.getElementById('cfg-tuned-gates')?.checked ?? true;
  const parseYears = (id) => (document.getElementById(id)?.value || '').split(/[ ,;]+/).map((x) => parseInt(x, 10)).filter((y) => y >= 1999 && y <= 2100);
  const trainingMethod = document.getElementById('cfg-training-method')?.value || 'holdout_years';
  const trainingTestYears = parseYears('cfg-training-test-years');
  const trainingValYears = parseYears('cfg-training-val-years');
  const trendOn = document.getElementById('cfg-trend-sizing')?.checked ?? true;
  const trendUpRaw = parseFloat(document.getElementById('cfg-trend-up')?.value ?? '1.5');
  const trendDownRaw = parseFloat(document.getElementById('cfg-trend-down')?.value ?? '0.5');
  const trendUp = Number.isFinite(trendUpRaw) ? Math.min(Math.max(trendUpRaw, 0.1), 3) : 1.5;
  const trendDown = Number.isFinite(trendDownRaw) ? Math.min(Math.max(trendDownRaw, 0.1), 3) : 0.5;
  const tpCapRaw = parseFloat(document.getElementById('cfg-tp-cap')?.value ?? '5');
  const tpCap = Number.isFinite(tpCapRaw) ? Math.min(Math.max(tpCapRaw, 0), 100) : 5;

  try {
    const res = await fetch('/api/settings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        capital,
        default_leverage: leverage,
        risk_per_trade_pct: risk,
        margin_pct_per_trade: marginPct,
        crypto_margin_pct_per_trade: cryptoMarginPct,
        auto_run_enabled: autoEnabled,
        auto_run_time: autoTime,
        trade_monitor_enabled: tradeMonEnabled,
        trade_monitor_interval_minutes: tradeMonInterval,
        max_open_per_cluster: maxOpenCluster,
        shorts_mode: shortsMode,
        short_probe_scale: shortProbeScale,
        timescale_fan_enabled: timescaleFan,
        timescale_agreement_gate: timescaleGate,
        fan_min_risk_reward: fanMinRr,
        take_profit_cap_pct: tpCap,
        tuned_gates_enabled: tunedGates,
        trend_sizing_enabled: trendOn,
        training_method: trainingMethod,
        training_test_years: trainingTestYears,
        training_validation_years: trainingValYears,
        trend_size_up: trendUp,
        trend_size_down: trendDown,
      }),
    });
    const data = await res.json();
    if (data.success) {
      HubState.settings = data.settings;
      showToast('System and portfolio settings saved!');
    } else {
      showToast(data.detail ? `Settings not saved: ${JSON.stringify(data.detail)}` : 'Settings not saved', 'error');
    }
  } catch (err) {
    showToast('Failed to save settings', 'error');
  }
}

const DISCORD_PURPOSES = [
  { key: 'all_signals', label: 'All trade cards (incl. no-trade updates)' },
  { key: 'active_signals', label: 'Active LONG/SHORT entries only' },
  { key: 'closed_trades', label: 'Closed trades (TP / SL / expiry)' },
];

function renderDiscordChannels(channels) {
  const list = document.getElementById('discord-channels-list');
  if (!list) return;
  list.textContent = '';
  if (!channels.length) {
    const empty = document.createElement('div');
    empty.className = 'dc-empty';
    empty.textContent = 'No Discord channels yet - nothing will be posted. Click "+ Add channel".';
    list.appendChild(empty);
    return;
  }
  channels.forEach((ch) => list.appendChild(buildDiscordChannelRow(ch)));
}

function buildDiscordChannelRow(ch) {
  const box = document.createElement('div');
  box.className = 'dc-channel';
  box.dataset.channelId = ch.id || '';

  const top = document.createElement('div');
  top.className = 'dc-row';

  const toggle = document.createElement('label');
  toggle.className = 'dc-toggle';
  const cbOn = document.createElement('input');
  cbOn.type = 'checkbox';
  cbOn.className = 'dc-enabled';
  cbOn.checked = ch.enabled !== false;
  cbOn.addEventListener('change', () => box.classList.toggle('dc-off', !cbOn.checked));
  toggle.appendChild(cbOn);
  toggle.appendChild(document.createTextNode(' On'));
  top.appendChild(toggle);

  const name = document.createElement('input');
  name.type = 'text';
  name.className = 'text-input dc-name';
  name.placeholder = 'Channel name (e.g. #vip-signals)';
  name.maxLength = 40;
  name.value = ch.name || '';
  top.appendChild(name);

  const test = document.createElement('button');
  test.type = 'button';
  test.className = 'btn btn-outline';
  test.textContent = '⚡ Test';
  test.addEventListener('click', () => testDiscordWebhook(url.value.trim(), name.value.trim() || 'this channel'));
  top.appendChild(test);

  const del = document.createElement('button');
  del.type = 'button';
  del.className = 'btn btn-outline';
  del.textContent = 'Remove';
  del.addEventListener('click', () => box.remove());
  top.appendChild(del);
  box.appendChild(top);

  const url = document.createElement('input');
  url.type = 'url';
  url.className = 'text-input dc-url';
  url.style.width = '100%';
  url.placeholder = 'https://discord.com/api/webhooks/...';
  url.value = ch.webhook_url || '';
  box.appendChild(url);

  const purposes = document.createElement('div');
  purposes.className = 'dc-purposes';
  DISCORD_PURPOSES.forEach((p) => {
    const lab = document.createElement('label');
    const cb = document.createElement('input');
    cb.type = 'checkbox';
    cb.className = 'dc-purpose';
    cb.value = p.key;
    cb.checked = (ch.purposes || []).includes(p.key);
    lab.appendChild(cb);
    lab.appendChild(document.createTextNode(' ' + p.label));
    purposes.appendChild(lab);
  });
  box.appendChild(purposes);

  box.classList.toggle('dc-off', !cbOn.checked);
  return box;
}

function collectDiscordChannels() {
  return Array.from(document.querySelectorAll('#discord-channels-list .dc-channel')).map((box) => ({
    id: box.dataset.channelId || null,
    name: box.querySelector('.dc-name').value.trim(),
    webhook_url: box.querySelector('.dc-url').value.trim(),
    enabled: box.querySelector('.dc-enabled').checked,
    purposes: Array.from(box.querySelectorAll('.dc-purpose:checked')).map((c) => c.value),
  }));
}

function addDiscordChannel() {
  const list = document.getElementById('discord-channels-list');
  if (!list) return;
  const empty = list.querySelector('.dc-empty');
  if (empty) empty.remove();
  list.appendChild(buildDiscordChannelRow({ name: '', webhook_url: '', purposes: ['active_signals'], enabled: true }));
}

async function saveDiscordSettings(e) {
  e.preventDefault();
  const channels = collectDiscordChannels();
  const botName = document.getElementById('cfg-bot-name').value.trim();
  const avatarUrl = document.getElementById('cfg-avatar-url').value.trim();

  try {
    const res = await fetch('/api/settings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        discord_channels: channels,
        discord_bot_name: botName,
        discord_avatar_url: avatarUrl,
      }),
    });
    const data = await res.json();
    if (data.success) {
      HubState.settings = data.settings;
      renderDiscordChannels(HubState.settings.discord_channels || []);
      const on = channels.filter((c) => c.enabled && c.webhook_url).length;
      showToast(`Discord settings saved (${on} channel${on === 1 ? '' : 's'} active)`);
    } else {
      showToast(data.detail || 'Failed to save Discord settings', 'error');
    }
  } catch (err) {
    showToast('Failed to save Discord settings', 'error');
  }
}

async function testDiscordWebhook(urlOverride, targetName = 'Primary webhook') {
  const url = urlOverride;
  const resultDiv = document.getElementById('webhook-test-result');
  if (!url) {
    showToast(`Please enter a URL for ${targetName} first`, 'error');
    return;
  }

  if (resultDiv) {
    resultDiv.textContent = `Testing ${targetName} connection...`;
    resultDiv.className = 'test-feedback text-slate';
  }

  try {
    const res = await fetch('/api/settings/test-webhook', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ webhook_url: url }),
    });
    const data = await res.json();

    if (data.success) {
      if (resultDiv) {
        resultDiv.textContent = '✅ Success! Verified test alert posted to Discord.';
        resultDiv.className = 'test-feedback text-emerald';
      }
      showToast('Verified test ping delivered to Discord!');
    } else {
      if (resultDiv) {
        resultDiv.textContent = `❌ Failed: ${data.error || 'Check webhook URL'}`;
        resultDiv.className = 'test-feedback text-rose';
      }
      showToast('Webhook test failed', 'error');
    }
  } catch (err) {
    if (resultDiv) {
      resultDiv.textContent = '❌ Failed to reach API server.';
      resultDiv.className = 'test-feedback text-rose';
    }
  }
}

// --- API Security & Key Management Handlers ---
function initApiSecurityHandlers() {
  const keyInput = document.getElementById('cfg-api-key');
  const toggleBtn = document.getElementById('btn-toggle-key-visibility');
  const copyBtn = document.getElementById('btn-copy-api-key');
  const saveBtn = document.getElementById('btn-save-api-key');
  const regenBtn = document.getElementById('btn-regenerate-api-key');
  const feedbackDiv = document.getElementById('api-key-feedback');

  if (toggleBtn && keyInput) {
    toggleBtn.addEventListener('click', () => {
      if (keyInput.type === 'password') {
        keyInput.type = 'text';
        toggleBtn.textContent = '🔒';
      } else {
        keyInput.type = 'password';
        toggleBtn.textContent = '👁️';
      }
    });
  }

  if (copyBtn && keyInput) {
    copyBtn.addEventListener('click', async () => {
      const val = keyInput.value.trim();
      if (!val) {
        showToast('No API key to copy', 'error');
        return;
      }
      try {
        await navigator.clipboard.writeText(val);
        showToast('API key copied to clipboard!');
      } catch (e) {
        keyInput.select();
        document.execCommand('copy');
        showToast('API key copied to clipboard!');
      }
    });
  }

  if (saveBtn && keyInput) {
    saveBtn.addEventListener('click', async () => {
      const newKey = keyInput.value.trim();
      if (!newKey) {
        showToast('API key cannot be empty', 'error');
        return;
      }
      try {
        const res = await fetch('/api/settings', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ api_key: newKey }),
        });
        const data = await res.json();
        if (data.success) {
          HubState.apiKey = newKey;
          localStorage.setItem('omniknn_api_key', newKey);
          if (feedbackDiv) {
            feedbackDiv.textContent = '✅ API key saved and verified.';
            feedbackDiv.className = 'test-feedback text-emerald';
          }
          showToast('API key updated and saved successfully!');
        } else {
          showToast(data.detail || 'Failed to save API key', 'error');
        }
      } catch (err) {
        showToast('Failed to save API key: ' + err.message, 'error');
      }
    });
  }

  if (regenBtn) {
    regenBtn.addEventListener('click', async () => {
      if (!confirm('Are you sure you want to regenerate the API key? Any external clients will need the new key.')) {
        return;
      }
      try {
        const res = await fetch('/api/auth/regenerate-key', { method: 'POST' });
        const data = await res.json();
        if (data.success && data.api_key) {
          HubState.apiKey = data.api_key;
          localStorage.setItem('omniknn_api_key', data.api_key);
          if (keyInput) keyInput.value = data.api_key;
          if (feedbackDiv) {
            feedbackDiv.textContent = '✅ New API key generated and stored.';
            feedbackDiv.className = 'test-feedback text-emerald';
          }
          showToast('New API key generated successfully!');
        } else {
          showToast(data.detail || 'Failed to regenerate API key', 'error');
        }
      } catch (err) {
        showToast('Error regenerating key: ' + err.message, 'error');
      }
    });
  }
}

// --- Automated Backups & System Snapshots Handlers ---
function initBackupsHandlers() {
  const typeSelect = document.getElementById('cfg-backup-type');
  const assetGroup = document.getElementById('cfg-backup-asset-group');
  const assetSelect = document.getElementById('cfg-backup-asset');
  const noteInput = document.getElementById('cfg-backup-note');
  const createBtn = document.getElementById('btn-create-backup');
  const refreshBtn = document.getElementById('btn-refresh-backups');
  const listBody = document.getElementById('backups-list-body');
  const feedback = document.getElementById('backup-status-feedback');

  if (typeSelect && assetGroup) {
    typeSelect.addEventListener('change', () => {
      assetGroup.style.display = typeSelect.value === 'models' ? 'block' : 'none';
    });
  }

  async function loadBackups() {
    if (!listBody) return;
    try {
      const res = await fetch('/api/backups');
      const data = await res.json();
      if (!Array.isArray(data) || data.length === 0) {
        listBody.innerHTML = `
          <tr>
            <td colspan="7" style="text-align: center; padding: 18px; color: var(--text-muted);">
              No backup snapshots found in backups/ directory. Click 'Create Snapshot' above to create one.
            </td>
          </tr>`;
        return;
      }

      listBody.innerHTML = data.map(b => {
        const typeBadge = b.backup_type === 'essential' 
          ? '<span class="badge" style="background: rgba(6, 182, 212, 0.2); color: #06b6d4; border: 1px solid rgba(6, 182, 212, 0.4); padding: 2px 6px; border-radius: 4px; font-size: 0.75rem;">ESSENTIAL</span>'
          : b.backup_type === 'models'
          ? '<span class="badge" style="background: rgba(168, 85, 247, 0.2); color: #c084fc; border: 1px solid rgba(168, 85, 247, 0.4); padding: 2px 6px; border-radius: 4px; font-size: 0.75rem;">MODELS</span>'
          : '<span class="badge" style="background: rgba(16, 185, 129, 0.2); color: #10b981; border: 1px solid rgba(16, 185, 129, 0.4); padding: 2px 6px; border-radius: 4px; font-size: 0.75rem;">FULL</span>';
        
        const dateStr = (b.created_at || b.modified_at || '').substring(0, 19).replace('T', ' ');

        return `
          <tr style="border-bottom: 1px solid var(--border-subtle);">
            <td style="padding: 10px 12px; font-family: monospace; font-weight: 600; color: var(--text-normal);">
              ${escapeHtml(b.filename)}
            </td>
            <td style="padding: 10px 12px;">${typeBadge}</td>
            <td style="padding: 10px 12px; font-family: monospace;">${b.size_mb} MB</td>
            <td style="padding: 10px 12px;">${b.files_count} files</td>
            <td style="padding: 10px 12px; font-size: 0.8rem; color: var(--text-muted);">${dateStr}</td>
            <td style="padding: 10px 12px; font-size: 0.85rem; color: var(--text-muted);">${escapeHtml(b.note || '—')}</td>
            <td style="padding: 10px 12px; text-align: right; white-space: nowrap;">
              <a href="/api/backups/download/${encodeURIComponent(b.filename)}" class="btn btn-outline btn-xs" style="text-decoration: none; padding: 4px 8px; margin-right: 4px;" title="Download ZIP archive">
                📥 Download
              </a>
              <button type="button" class="btn btn-secondary btn-xs btn-restore-backup" data-filename="${escapeHtml(b.filename)}" style="padding: 4px 8px; margin-right: 4px;">
                ↺ Restore
              </button>
              <button type="button" class="btn btn-outline btn-xs btn-delete-backup" data-filename="${escapeHtml(b.filename)}" style="padding: 4px 8px; color: #ef4444; border-color: rgba(239, 68, 68, 0.4);" title="Delete archive">
                🗑️
              </button>
            </td>
          </tr>
        `;
      }).join('');

      // Wire restore buttons
      listBody.querySelectorAll('.btn-restore-backup').forEach(btn => {
        btn.addEventListener('click', async () => {
          const fn = btn.dataset.filename;
          if (!confirm(`Are you sure you want to restore system state from '${fn}'?\n\nAn automatic pre-restore safety snapshot will be created before applying.`)) {
            return;
          }
          btn.disabled = true;
          btn.textContent = 'Restoring...';
          try {
            const resp = await fetch('/api/backups/restore', {
              method: 'POST',
              headers: { 
                'Content-Type': 'application/json',
                ...(HubState.apiKey ? { 'X-API-Key': HubState.apiKey } : {})
              },
              body: JSON.stringify({ filename: fn, safety_snapshot: true }),
            });
            const resData = await resp.json();
            if (resData.success) {
              showToast(`Restored ${resData.restored_count} files from ${fn}!`);
              loadBackups();
            } else {
              showToast(resData.detail || 'Restoration failed', 'error');
            }
          } catch (err) {
            showToast('Error restoring: ' + err.message, 'error');
          } finally {
            btn.disabled = false;
            btn.textContent = '↺ Restore';
          }
        });
      });

      // Wire delete buttons
      listBody.querySelectorAll('.btn-delete-backup').forEach(btn => {
        btn.addEventListener('click', async () => {
          const fn = btn.dataset.filename;
          if (!confirm(`Permanently delete backup snapshot '${fn}'?`)) return;
          try {
            const resp = await fetch(`/api/backups/${encodeURIComponent(fn)}`, {
              method: 'DELETE',
              headers: {
                ...(HubState.apiKey ? { 'X-API-Key': HubState.apiKey } : {})
              }
            });
            const resData = await resp.json();
            if (resData.success) {
              showToast(`Deleted snapshot ${fn}`);
              loadBackups();
            } else {
              showToast(resData.detail || 'Delete failed', 'error');
            }
          } catch (err) {
            showToast('Error deleting backup: ' + err.message, 'error');
          }
        });
      });
    } catch (e) {
      if (listBody) {
        listBody.innerHTML = `<tr><td colspan="7" style="text-align: center; color: #ef4444; padding: 14px;">Failed to load backups: ${escapeHtml(e.message)}</td></tr>`;
      }
    }
  }

  if (refreshBtn) {
    refreshBtn.addEventListener('click', loadBackups);
  }

  if (createBtn) {
    createBtn.addEventListener('click', async () => {
      const backupType = typeSelect ? typeSelect.value : 'essential';
      const assetId = (typeSelect && typeSelect.value === 'models' && assetSelect) ? assetSelect.value : null;
      const note = noteInput ? noteInput.value.trim() : '';

      createBtn.disabled = true;
      createBtn.innerHTML = '<span>⏳ Creating Snapshot...</span>';
      if (feedback) {
        feedback.textContent = 'Generating archive and computing SHA256 checksums...';
        feedback.className = 'test-feedback';
      }

      try {
        const resp = await fetch('/api/backups/create', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            ...(HubState.apiKey ? { 'X-API-Key': HubState.apiKey } : {})
          },
          body: JSON.stringify({
            backup_type: backupType,
            asset_id: assetId === 'ALL' ? null : assetId,
            note: note
          })
        });
        const resData = await resp.json();
        if (resp.ok && resData.success) {
          showToast(`Snapshot created: ${resData.filename} (${resData.size_mb} MB)`);
          if (noteInput) noteInput.value = '';
          if (feedback) {
            feedback.textContent = `✅ Successfully created snapshot '${resData.filename}' (${resData.files_count} files, ${resData.size_mb} MB).`;
            feedback.className = 'test-feedback text-emerald';
          }
          loadBackups();
        } else {
          const errMsg = resData.detail || 'Failed to create backup';
          showToast(errMsg, 'error');
          if (feedback) {
            feedback.textContent = `❌ ${errMsg}`;
            feedback.className = 'test-feedback text-rose';
          }
        }
      } catch (err) {
        showToast('Error creating backup: ' + err.message, 'error');
        if (feedback) {
          feedback.textContent = `❌ Network error: ${err.message}`;
          feedback.className = 'test-feedback text-rose';
        }
      } finally {
        createBtn.disabled = false;
        createBtn.innerHTML = '<span>⚡ Create Snapshot</span>';
      }
    });
  }

  // Load backups list immediately on tab switch or initialization
  loadBackups();
}

// --- Add Asset Handler ---
async function handleAddAsset(e) {
  e.preventDefault();
  const id = document.getElementById('add-id').value.trim().toUpperCase();
  const name = document.getElementById('add-name').value.trim();
  const symbol = document.getElementById('add-symbol').value.trim();
  const category = document.getElementById('add-category').value;
  const leverage = parseFloat(document.getElementById('add-leverage').value);

  try {
    const res = await fetch('/api/assets', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ id, name, symbol, category, default_leverage: leverage }),
    });
    const data = await res.json();

    if (data.success) {
      document.getElementById('modal-add-asset').classList.remove('active');
      document.getElementById('form-add-asset').reset();
      showToast(`Asset ${id} registered successfully!`);
      loadAssetsMatrix();
    } else {
      showToast(data.detail || 'Failed to add asset', 'error');
    }
  } catch (err) {
    showToast('Failed to add asset', 'error');
  }
}

// --- Toast System ---
function showToast(message, type = 'success') {
  const toast = document.getElementById('toast');
  if (!toast) return;

  toast.textContent = message;
  toast.style.borderColor = type === 'error' ? 'var(--crimson)' : 'var(--emerald)';
  toast.classList.add('show');

  setTimeout(() => {
    toast.classList.remove('show');
  }, 3500);
}

// =========================================================================
// TRADINGVIEW PRO MARKET STUDIO & ANALOG EXPLORER CONTROLLER
// =========================================================================

function loadSavedActiveIndicators() {
  try {
    const raw = localStorage.getItem('studio_active_indicators');
    if (raw !== null) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed)) {
        return parsed.map(i => ({
          id: i.id,
          name: i.name || i.id,
          category: i.category || 'General',
          color: getStoredIndicatorColor(i.id, i.color || '#38bdf8'),
          type: i.type || 'normalized',
          visible: i.visible !== false,
          panel: i.panel || (i.id === 'asset_volume' ? 'subplot' : 'overlay'),
        }));
      }
    }
  } catch (e) {
    console.warn('Failed to parse saved active indicators:', e);
  }
  return null;
}

function saveActiveIndicatorsToStorage() {
  try {
    const toSave = StudioState.activeIndicators.map(i => ({
      id: i.id,
      name: i.name,
      category: i.category,
      color: i.color,
      type: i.type,
      visible: i.visible !== false,
      panel: i.panel || (i.id === 'asset_volume' ? 'subplot' : 'overlay'),
    }));
    localStorage.setItem('studio_active_indicators', JSON.stringify(toSave));
  } catch (e) {
    console.warn('Failed to save active indicators to storage:', e);
  }
}

function loadSavedFavorites() {
  try {
    const raw = localStorage.getItem('studio_user_favorites');
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed) && parsed.length > 0) {
        return new Set(parsed);
      }
    }
  } catch (e) {}
  return new Set([
    'pred_cone', 'pred_p50', 'pred_analogs', 'asset_volume',
    'RSI_norm_14', 'RSI_norm_34', 'Macro_Yearly', 'Macro_Monthly',
    'Momentum_Acceleration', 'BB_Dist_21', 'Drawdown_233', 'NATR_21',
    'EMA_Dist_21', 'EMA_Dist_55', 'EMA_Dist_89', 'MACD_Hist_Short',
    'ema21', 'ema55', 'bb21'
  ]);
}

function saveFavoritesToStorage() {
  try {
    localStorage.setItem('studio_user_favorites', JSON.stringify([...StudioState.userFavorites]));
  } catch (e) {}
}

const _savedActiveInds = loadSavedActiveIndicators();

const StudioState = {
  selectedAsset: localStorage.getItem('studio_selected_asset') || 'BTC',
  horizon: localStorage.getItem('studio_horizon') || '1y',
  scaleMode: localStorage.getItem('studio_scale_mode') || 'price', // 'price' ($) or 'norm' (P / max(P))
  chartType: localStorage.getItem('studio_chart_type') || 'candlestick', // 'candlestick' or 'line'
  data: null,
  highlightedAnalogRank: null,

  // Dynamic Active Indicators (persisted across sessions, assets, and reloads)
  activeIndicators: _savedActiveInds !== null ? _savedActiveInds : [
    { id: 'pred_cone', name: '21-Day Analog Fan (P5-P95)', category: 'OmniKNN Projections', color: '#00E676', type: 'forecast', visible: true, panel: 'overlay' },
    { id: 'pred_p50', name: 'Median Target Trajectory (P50)', category: 'OmniKNN Projections', color: '#00F0FF', type: 'forecast', visible: true, panel: 'overlay' }
  ],
  indicatorScaleMode: localStorage.getItem('studio_ind_scale_mode') || 'norm', // 'norm' [0, 100%] or 'raw'

  // Catalog loaded from /api/studio/indicators/catalog
  indicatorCatalog: [],
  catalogCategories: [],
  selectedCategory: 'Favorites',
  searchQuery: '',
  userFavorites: loadSavedFavorites(),

  layers: {
    osc: 'none',
  }
};
window.StudioState = StudioState;

function normalizeHex(color) {
  if (!color) return '#38bdf8';
  color = String(color).trim();
  if (color.startsWith('#')) {
    if (color.length === 4) {
      return '#' + color[1] + color[1] + color[2] + color[2] + color[3] + color[3];
    }
    if (color.length >= 7) {
      return color.substring(0, 7);
    }
    return '#38bdf8';
  }
  const m = color.match(/\d+/g);
  if (m && m.length >= 3) {
    const r = Math.min(255, parseInt(m[0], 10)).toString(16).padStart(2, '0');
    const g = Math.min(255, parseInt(m[1], 10)).toString(16).padStart(2, '0');
    const b = Math.min(255, parseInt(m[2], 10)).toString(16).padStart(2, '0');
    return `#${r}${g}${b}`;
  }
  return '#38bdf8';
}

function getStoredIndicatorColor(id, fallbackColor) {
  try {
    const saved = localStorage.getItem(`studio_ind_color_${id}`);
    if (saved && saved.startsWith('#')) return saved;
  } catch (e) {}
  return fallbackColor || '#38bdf8';
}

function updateIndicatorColor(id, newColor) {
  const normColor = normalizeHex(newColor);
  // 1. Update in StudioState.activeIndicators
  const item = StudioState.activeIndicators.find(i => i.id === id);
  if (item) {
    item.color = normColor;
  }
  // 2. Persist in localStorage
  try {
    localStorage.setItem(`studio_ind_color_${id}`, normColor);
  } catch (e) {}
  saveActiveIndicatorsToStorage();

  // 3. Fast live update in Chart.js instance without reloading
  if (window.studioMainChartInstance && window.studioMainChartInstance.data) {
    let updated = false;
    window.studioMainChartInstance.data.datasets.forEach(ds => {
      if (ds.indicatorId === id) {
        ds.borderColor = normColor;
        if (ds.pointBackgroundColor && ds.pointBackgroundColor !== '#0E131F') {
          ds.pointBackgroundColor = normColor;
        }
        updated = true;
      }
    });
    if (updated) {
      window.studioMainChartInstance.update('none');
    } else {
      triggerStudioReRender();
    }
  } else {
    triggerStudioReRender();
  }
}

function initStudio() {
  const assetSelect = document.getElementById('studio-asset-select');
  if (assetSelect) {
    assetSelect.value = StudioState.selectedAsset;
    assetSelect.addEventListener('change', (e) => {
      StudioState.selectedAsset = e.target.value;
      try { localStorage.setItem('studio_selected_asset', e.target.value); } catch (err) {}
      loadStudioData(StudioState.selectedAsset, StudioState.horizon);
    });
  }

  // Horizon Buttons
  const hzBtns = document.querySelectorAll('#studio-horizon-pills .studio-hz-btn[data-hz]');
  hzBtns.forEach(btn => {
    if (btn.getAttribute('data-hz') === StudioState.horizon) {
      hzBtns.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
    }
    btn.addEventListener('click', () => {
      hzBtns.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      StudioState.horizon = btn.getAttribute('data-hz') || '1y';
      try { localStorage.setItem('studio_horizon', StudioState.horizon); } catch (err) {}
      loadStudioData(StudioState.selectedAsset, StudioState.horizon);
    });
  });

  // Dedicated Focus 21D Forecast View button
  const btnFocus21D = document.getElementById('studio-focus-forecast-btn');
  if (btnFocus21D) {
    btnFocus21D.addEventListener('click', () => {
      if (window.DrawingEngine && typeof window.DrawingEngine.focusForecast === 'function') {
        window.DrawingEngine.focusForecast();
        if (typeof showToast === 'function') {
          showToast('Zoomed view: recent price action + full 21-day forecast', 'info');
        }
      }
    });
  }

  // Scale Switch: Price ($) vs Normalized (P / max(P))
  const btnScalePrice = document.getElementById('btn-scale-price');
  const btnScaleNorm = document.getElementById('btn-scale-norm');
  if (btnScalePrice && btnScaleNorm) {
    if (StudioState.scaleMode === 'norm') {
      btnScaleNorm.classList.add('active');
      btnScalePrice.classList.remove('active');
    } else {
      btnScalePrice.classList.add('active');
      btnScaleNorm.classList.remove('active');
    }

    btnScalePrice.addEventListener('click', () => {
      btnScalePrice.classList.add('active');
      btnScaleNorm.classList.remove('active');
      StudioState.scaleMode = 'price';
      try { localStorage.setItem('studio_scale_mode', 'price'); } catch (err) {}
      triggerStudioReRender();
      showToast('Switched Studio to Standard Price Scale ($)', 'info');
    });

    btnScaleNorm.addEventListener('click', () => {
      btnScaleNorm.classList.add('active');
      btnScalePrice.classList.remove('active');
      StudioState.scaleMode = 'norm';
      try { localStorage.setItem('studio_scale_mode', 'norm'); } catch (err) {}
      triggerStudioReRender();
      showToast('Switched Studio to Normalized Scale [0, 1] (make_inputs norm)', 'info');
    });
  }

  // Chart Style Switch: Candlesticks vs Continuous Line
  const btnChartCandles = document.getElementById('btn-chart-candles');
  const btnChartLine = document.getElementById('btn-chart-line');
  if (btnChartCandles && btnChartLine) {
    if (StudioState.chartType === 'line') {
      btnChartLine.classList.add('active');
      btnChartCandles.classList.remove('active');
    } else {
      btnChartCandles.classList.add('active');
      btnChartLine.classList.remove('active');
    }

    btnChartCandles.addEventListener('click', () => {
      btnChartCandles.classList.add('active');
      btnChartLine.classList.remove('active');
      StudioState.chartType = 'candlestick';
      try { localStorage.setItem('studio_chart_type', 'candlestick'); } catch (err) {}
      triggerStudioReRender();
      showToast('Switched to Japanese Candlesticks (OHLC)', 'info');
    });

    btnChartLine.addEventListener('click', () => {
      btnChartLine.classList.add('active');
      btnChartCandles.classList.remove('active');
      StudioState.chartType = 'line';
      try { localStorage.setItem('studio_chart_type', 'line'); } catch (err) {}
      triggerStudioReRender();
      showToast('Switched to Continuous Price Line', 'info');
    });
  }

  // Indicator Scale Mode Toggle: Norm [0, 1] vs Raw
  const btnScaleToggle = document.getElementById('btn-indicator-scale-toggle');
  const scaleLabel = document.getElementById('scale-mode-label');
  if (btnScaleToggle) {
    const updateScaleBtnUI = () => {
      const isNormScale = (StudioState.indicatorScaleMode !== 'raw');
      if (scaleLabel) {
        scaleLabel.textContent = isNormScale ? 'Norm [0, 1]' : 'Raw Z-Score';
      }
      btnScaleToggle.classList.toggle('active-raw', !isNormScale);
      btnScaleToggle.title = isNormScale 
        ? 'Current: Normalized [0, 100%] (Click to switch to Raw make_inputs scale)'
        : 'Current: Raw make_inputs Scale (Click to switch to Normalized [0, 100%])';
    };
    updateScaleBtnUI();
    btnScaleToggle.addEventListener('click', () => {
      StudioState.indicatorScaleMode = (StudioState.indicatorScaleMode === 'raw') ? 'norm' : 'raw';
      try { localStorage.setItem('studio_ind_scale_mode', StudioState.indicatorScaleMode); } catch (e) {}
      updateScaleBtnUI();
      triggerStudioReRender();
      showToast(
        StudioState.indicatorScaleMode === 'raw' 
          ? 'Switched indicators to Raw make_inputs values' 
          : 'Switched indicators to Normalized [0, 100%] auto-fit scale'
      );
    });
  }

  // Presets
  const btnPresetAll = document.getElementById('btn-studio-preset-all');
  if (btnPresetAll) {
    btnPresetAll.addEventListener('click', () => {
      applyStudioPreset([
        'pred_cone', 'pred_p50', 'pred_analogs',
        'RSI_norm_14', 'Macro_Yearly', 'ema21', 'bb21'
      ]);
      showToast('Applied Preset: make_inputs + Analogs');
    });
  }

  const btnPresetAnalogs = document.getElementById('btn-studio-preset-analogs');
  if (btnPresetAnalogs) {
    btnPresetAnalogs.addEventListener('click', () => {
      applyStudioPreset(['pred_cone', 'pred_p50', 'pred_analogs']);
      showToast('Applied Preset: Analog Projections Only');
    });
  }

  const btnPresetClean = document.getElementById('btn-studio-preset-clean');
  if (btnPresetClean) {
    btnPresetClean.addEventListener('click', () => {
      clearAllActiveIndicators();
      showToast('Applied Preset: Clean Price Action');
    });
  }

  const btnRefresh = document.getElementById('btn-studio-refresh');
  if (btnRefresh) {
    btnRefresh.addEventListener('click', () => {
      loadStudioData(StudioState.selectedAsset, StudioState.horizon, true);
      showToast(`Synchronized real-time series for ${StudioState.selectedAsset}`);
    });
  }

  // TradingView Indicator Modal Triggers
  const btnOpenModal = document.getElementById('btn-open-indicator-modal');
  if (btnOpenModal) btnOpenModal.addEventListener('click', openIndicatorModal);

  const btnEmptyPrompt = document.getElementById('btn-empty-prompt');
  if (btnEmptyPrompt) btnEmptyPrompt.addEventListener('click', openIndicatorModal);

  const btnCloseModal = document.getElementById('btn-close-indicator-modal');
  if (btnCloseModal) btnCloseModal.addEventListener('click', closeIndicatorModal);

  const btnDoneModal = document.getElementById('btn-done-indicators-modal');
  if (btnDoneModal) btnDoneModal.addEventListener('click', closeIndicatorModal);

  const modalOverlay = document.getElementById('modal-studio-indicators');
  if (modalOverlay) {
    modalOverlay.addEventListener('click', (e) => {
      if (e.target === modalOverlay) closeIndicatorModal();
    });
  }

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && modalOverlay && modalOverlay.classList.contains('active')) {
      closeIndicatorModal();
    }
  });

  // Search input & clear button
  const searchInput = document.getElementById('indicator-search-input');
  const clearSearchBtn = document.getElementById('btn-clear-indicator-search');
  if (searchInput) {
    searchInput.addEventListener('input', () => {
      StudioState.searchQuery = searchInput.value;
      if (clearSearchBtn) {
        clearSearchBtn.style.display = searchInput.value ? 'flex' : 'none';
      }
      renderIndicatorList();
    });
  }

  if (clearSearchBtn && searchInput) {
    clearSearchBtn.addEventListener('click', () => {
      searchInput.value = '';
      StudioState.searchQuery = '';
      clearSearchBtn.style.display = 'none';
      renderIndicatorList();
      searchInput.focus();
    });
  }

  // Clear all button in active bar and in modal
  const btnClearBar = document.getElementById('btn-clear-all-indicators');
  if (btnClearBar) btnClearBar.addEventListener('click', clearAllActiveIndicators);

  const btnModalClear = document.getElementById('btn-modal-clear-all');
  if (btnModalClear) btnModalClear.addEventListener('click', clearAllActiveIndicators);

  // Hook up oscillator radio group
  const oscRadios = document.querySelectorAll('input[name="studio-osc"]');
  oscRadios.forEach(radio => {
    radio.addEventListener('change', () => {
      if (radio.checked) {
        StudioState.layers.osc = radio.value;
        oscRadios.forEach(r => {
          const lbl = r.closest('.studio-chip');
          if (lbl) lbl.classList.toggle('active', r.checked);
        });
        if (StudioState.data && typeof renderStudioOscChart === 'function') {
          renderStudioOscChart(StudioState.data, StudioState.layers.osc);
        }
      }
    });
  });

  // Preload catalog and render active bar
  loadIndicatorCatalog();
  renderActiveIndicatorsBar();
}

async function loadIndicatorCatalog() {
  try {
    const res = await fetch('/api/studio/indicators/catalog');
    const d = await res.json();
    if (d && d.indicators) {
      StudioState.indicatorCatalog = d.indicators;
      StudioState.catalogCategories = d.categories || [];
      renderCategorySidebar();
      renderIndicatorList();
    }
  } catch (err) {
    console.error('Failed to load indicator catalog:', err);
  }
}

function openIndicatorModal() {
  const modal = document.getElementById('modal-studio-indicators');
  if (!modal) return;
  modal.classList.add('active');
  if (!StudioState.indicatorCatalog.length) {
    loadIndicatorCatalog();
  } else {
    renderCategorySidebar();
    renderIndicatorList();
  }
  const searchInput = document.getElementById('indicator-search-input');
  if (searchInput) {
    setTimeout(() => searchInput.focus(), 50);
  }
}

function closeIndicatorModal() {
  const modal = document.getElementById('modal-studio-indicators');
  if (modal) modal.classList.remove('active');
}

function renderCategorySidebar() {
  const nav = document.getElementById('indicator-category-nav');
  if (!nav) return;
  nav.innerHTML = '';

  const categories = StudioState.catalogCategories.length ? StudioState.catalogCategories : [
    'Favorites', 'Momentum & Oscillators', 'Trend & Moving Averages',
    'Volatility & Bands', 'Cycles & Entropy', 'Volume & Order Flow',
    'Drawdowns & Regimes', 'Macro & Cross-Asset', 'OmniKNN Projections'
  ];

  const allCats = ['Favorites', ...categories.filter(c => c !== 'Favorites'), 'All Indicators'];
  const uniqueCats = [...new Set(allCats)];

  uniqueCats.forEach(cat => {
    let count = 0;
    if (cat === 'Favorites') {
      count = StudioState.indicatorCatalog.filter(i => StudioState.userFavorites.has(i.id)).length;
    } else if (cat === 'All Indicators') {
      count = StudioState.indicatorCatalog.length;
    } else {
      count = StudioState.indicatorCatalog.filter(i => i.category === cat).length;
    }

    const item = document.createElement('div');
    item.className = `category-nav-item ${StudioState.selectedCategory === cat ? 'active' : ''}`;
    item.innerHTML = `
      <span>${getCategoryIcon(cat)} ${cat}</span>
      <span class="category-count-badge">${count}</span>
    `;
    item.addEventListener('click', () => {
      StudioState.selectedCategory = cat;
      renderCategorySidebar();
      renderIndicatorList();
    });
    nav.appendChild(item);
  });
}

function getCategoryIcon(cat) {
  switch (cat) {
    case 'Favorites': return '⭐';
    case 'Momentum & Oscillators': return '📈';
    case 'Trend & Moving Averages': return '📐';
    case 'Volatility & Bands': return '📊';
    case 'Cycles & Entropy': return '🔄';
    case 'Volume & Order Flow': return '🌊';
    case 'Drawdowns & Regimes': return '🛡️';
    case 'Macro & Cross-Asset': return '🌐';
    case 'OmniKNN Projections': return '🎯';
    default: return '🗂️';
  }
}

function renderIndicatorList() {
  const container = document.getElementById('indicator-items-scroll');
  const countEl = document.getElementById('indicator-counter-text');
  if (!container) return;
  container.innerHTML = '';

  const query = (StudioState.searchQuery || '').trim().toLowerCase();
  const selectedCat = StudioState.selectedCategory;

  let filtered = StudioState.indicatorCatalog.filter(item => {
    if (selectedCat === 'Favorites') {
      if (!StudioState.userFavorites.has(item.id)) return false;
    } else if (selectedCat !== 'All Indicators') {
      if (item.category !== selectedCat) return false;
    }

    if (query) {
      const matchName = item.name.toLowerCase().includes(query);
      const matchDesc = (item.description || '').toLowerCase().includes(query);
      const matchCat = (item.category || '').toLowerCase().includes(query);
      return matchName || matchDesc || matchCat;
    }
    return true;
  });

  if (countEl) {
    countEl.textContent = `Showing ${filtered.length} of ${StudioState.indicatorCatalog.length} indicators`;
  }

  if (filtered.length === 0) {
    container.innerHTML = `
      <div style="padding: 40px 20px; text-align: center; color: var(--text-dim);">
        <p style="font-size: 14px; margin-bottom: 6px;">No indicators found matching "<strong>${escapeHtml(query)}</strong>"</p>
        <span style="font-size: 12px;">Try searching for RSI, EMA, BB, MACD, NATR, or select another category.</span>
      </div>
    `;
    return;
  }

  const activeSet = new Set(StudioState.activeIndicators.map(i => i.id));

  filtered.forEach(item => {
    const isAdded = activeSet.has(item.id);
    const isFav = StudioState.userFavorites.has(item.id);
    const activeItem = StudioState.activeIndicators.find(i => i.id === item.id);
    const itemColor = activeItem?.color || getStoredIndicatorColor(item.id, item.defaultColor || '#38bdf8');
    const hexColor = normalizeHex(itemColor);

    const isSub = (activeItem?.panel || item.defaultPanel || (item.id === 'asset_volume' ? 'subplot' : 'overlay')) === 'subplot';

    const row = document.createElement('div');
    row.className = `indicator-item-row ${isAdded ? 'is-active' : ''}`;
    row.innerHTML = `
      <div class="indicator-cell-main">
        <button type="button" class="btn-star-fav ${isFav ? 'is-fav' : ''}" title="${isFav ? 'Remove from favorites' : 'Add to favorites'}">
          ${isFav ? '★' : '☆'}
        </button>
        <label class="modal-ind-color-wrapper" title="Customize color (${escapeHtml(item.name)})">
          <span class="modal-ind-color-dot" style="background: ${itemColor}; box-shadow: 0 0 6px ${itemColor}88;"></span>
          <input type="color" class="modal-ind-color-input" value="${hexColor}" data-id="${item.id}" title="Pick custom color">
        </label>
        <div class="indicator-title-desc">
          <strong>${escapeHtml(item.name)}</strong>
          <span>${escapeHtml(item.description || '')}</span>
        </div>
      </div>
      <div class="indicator-cell-cat">
        <span class="cat-pill">${escapeHtml(item.category)}</span>
      </div>
      <div class="indicator-cell-action">
        <button type="button" class="indicator-panel-toggle-btn ${isSub ? 'is-subplot' : 'is-overlay'}" title="Switch destination: Overlay on main chart vs Subplot window below">
          ${isSub ? '⧉ Subplot' : '⧈ Overlay'}
        </button>
        <button type="button" class="btn-action-add ${isAdded ? 'is-added' : ''}">
          ${isAdded ? '✓ Added' : '+ Add'}
        </button>
      </div>
    `;

    // Destination panel toggle in modal
    const panelToggleBtn = row.querySelector('.indicator-panel-toggle-btn');
    if (panelToggleBtn) {
      panelToggleBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        if (isAdded) {
          toggleIndicatorPanel(item.id);
        } else {
          item.defaultPanel = (item.defaultPanel === 'subplot') ? 'overlay' : 'subplot';
        }
        renderIndicatorList();
      });
    }

    // Color picker in modal
    const colorInput = row.querySelector('.modal-ind-color-input');
    const colorDot = row.querySelector('.modal-ind-color-dot');
    colorInput.addEventListener('click', (e) => e.stopPropagation());
    colorInput.addEventListener('input', (e) => {
      e.stopPropagation();
      const val = e.target.value;
      colorDot.style.background = val;
      item.defaultColor = val;
      updateIndicatorColor(item.id, val);
      renderActiveIndicatorsBar();
    });
    colorInput.addEventListener('change', (e) => {
      e.stopPropagation();
      item.defaultColor = e.target.value;
      updateIndicatorColor(item.id, e.target.value);
      renderActiveIndicatorsBar();
    });

    // Star favorite click
    const starBtn = row.querySelector('.btn-star-fav');
    starBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      if (StudioState.userFavorites.has(item.id)) {
        StudioState.userFavorites.delete(item.id);
      } else {
        StudioState.userFavorites.add(item.id);
      }
      saveFavoritesToStorage();
      renderCategorySidebar();
      renderIndicatorList();
    });

    // Row / Add click
    const addBtn = row.querySelector('.btn-action-add');
    const handleToggle = () => {
      if (activeSet.has(item.id)) {
        removeIndicator(item.id);
      } else {
        addIndicator(item);
      }
      renderIndicatorList();
    };

    addBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      handleToggle();
    });
    row.addEventListener('click', handleToggle);

    container.appendChild(row);
  });
}

function addIndicator(item, forcedPanel = null) {
  const existing = StudioState.activeIndicators.find(i => i.id === item.id);
  if (existing) {
    existing.visible = true;
    if (forcedPanel) {
      existing.panel = forcedPanel;
    } else if (item.defaultPanel && existing.panel !== item.defaultPanel) {
      existing.panel = item.defaultPanel;
    }
    saveActiveIndicatorsToStorage();
    renderActiveIndicatorsBar();
    renderStudioSidebarAnalogs(StudioState.data?.forecast?.analogs || []);
    triggerStudioReRender();
    showToast(`Activated indicator: ${existing.name} (${existing.panel === 'subplot' ? 'Subplot' : 'Overlay'})`);
    return;
  }
  const userColor = getStoredIndicatorColor(item.id, item.defaultColor || '#38bdf8');
  const panel = forcedPanel || item.defaultPanel || (item.id === 'asset_volume' ? 'subplot' : 'overlay');
  StudioState.activeIndicators.push({
    id: item.id,
    name: item.name,
    category: item.category,
    color: userColor,
    type: item.type || 'normalized',
    visible: true,
    panel: panel
  });
  if (item.id && item.id.startsWith('analog_')) {
    const r = parseInt(item.id.replace('analog_', ''), 10);
    if (!isNaN(r)) StudioState.highlightedAnalogRank = r;
  }
  saveActiveIndicatorsToStorage();
  renderActiveIndicatorsBar();
  renderStudioSidebarAnalogs(StudioState.data?.forecast?.analogs || []);
  triggerStudioReRender();
  showToast(`Added indicator: ${item.name} (${panel === 'subplot' ? 'Subplot' : 'Overlay'})`);
}

function toggleIndicatorPanel(id) {
  const item = StudioState.activeIndicators.find(i => i.id === id);
  if (item) {
    item.panel = (item.panel === 'subplot') ? 'overlay' : 'subplot';
    saveActiveIndicatorsToStorage();
    renderActiveIndicatorsBar();
    triggerStudioReRender();
    showToast(`${item.name} moved to ${item.panel === 'subplot' ? 'Subplot window' : 'Overlay on main chart'}`);
  }
}

function removeIndicator(id) {
  const idx = StudioState.activeIndicators.findIndex(i => i.id === id);
  if (idx !== -1) {
    const removed = StudioState.activeIndicators.splice(idx, 1)[0];
    if (id && id.startsWith('analog_')) {
      const r = parseInt(id.replace('analog_', ''), 10);
      if (StudioState.highlightedAnalogRank === r) {
        StudioState.highlightedAnalogRank = null;
      }
    }
    saveActiveIndicatorsToStorage();
    renderActiveIndicatorsBar();
    renderStudioSidebarAnalogs(StudioState.data?.forecast?.analogs || []);
    triggerStudioReRender();
    showToast(`Removed indicator: ${removed.name}`, 'info');
  }
}

function toggleIndicatorVisibility(id) {
  const item = StudioState.activeIndicators.find(i => i.id === id);
  if (item) {
    item.visible = (item.visible === false) ? true : false;
    saveActiveIndicatorsToStorage();
    renderActiveIndicatorsBar();
    renderStudioSidebarAnalogs(StudioState.data?.forecast?.analogs || []);
    triggerStudioReRender();
  }
}

function clearAllActiveIndicators() {
  if (StudioState.activeIndicators.length === 0) return;
  StudioState.activeIndicators = [];
  StudioState.highlightedAnalogRank = null;
  saveActiveIndicatorsToStorage();
  renderActiveIndicatorsBar();
  renderStudioSidebarAnalogs(StudioState.data?.forecast?.analogs || []);
  triggerStudioReRender();
  if (document.getElementById('modal-studio-indicators')?.classList.contains('active')) {
    renderIndicatorList();
  }
  showToast('Cleared all active indicators');
}

function applyStudioPreset(indicatorIds) {
  StudioState.activeIndicators = [];
  indicatorIds.forEach(id => {
    let meta = StudioState.indicatorCatalog.find(i => i.id === id);
    if (!meta) {
      meta = { id: id, name: id, defaultColor: '#38bdf8', type: 'normalized' };
    }
    const userColor = getStoredIndicatorColor(meta.id, meta.defaultColor || '#38bdf8');
    const panel = meta.defaultPanel || (meta.id === 'asset_volume' ? 'subplot' : 'overlay');
    StudioState.activeIndicators.push({
      id: meta.id,
      name: meta.name,
      category: meta.category,
      color: userColor,
      type: meta.type || 'normalized',
      visible: true,
      panel: panel
    });
  });
  saveActiveIndicatorsToStorage();
  renderActiveIndicatorsBar();
  triggerStudioReRender();
  if (document.getElementById('modal-studio-indicators')?.classList.contains('active')) {
    renderIndicatorList();
  }
}

function renderActiveIndicatorsBar() {
  const chipsContainer = document.getElementById('active-indicators-chips');
  const countBadge = document.getElementById('fx-active-count');
  const clearBtn = document.getElementById('btn-clear-all-indicators');
  const total = StudioState.activeIndicators.length;

  if (countBadge) {
    countBadge.textContent = total;
    countBadge.style.display = total > 0 ? 'inline-block' : 'none';
  }

  if (clearBtn) {
    clearBtn.style.display = total > 0 ? 'inline-flex' : 'none';
  }

  if (!chipsContainer) return;
  chipsContainer.innerHTML = '';

  if (total === 0) {
    chipsContainer.innerHTML = `
      <span class="active-empty-placeholder" id="active-empty-placeholder">
        No indicators added. Click <strong style="color:var(--accent-cyan); cursor:pointer;" id="btn-empty-prompt">[ 𝑓𝑥 Indicators ]</strong> to choose from 222+ <code style="color:var(--accent-cyan);">make_inputs.m</code> features.
      </span>
    `;
    const prompt = document.getElementById('btn-empty-prompt');
    if (prompt) prompt.addEventListener('click', openIndicatorModal);
    return;
  }

  StudioState.activeIndicators.forEach(ind => {
    const tag = document.createElement('div');
    const isHidden = (ind.visible === false);
    const isSub = (ind.panel === 'subplot');
    const currColor = ind.color || '#38bdf8';
    const hexColor = normalizeHex(currColor);
    tag.className = `active-indicator-tag ${isHidden ? 'is-hidden' : ''}`;
    tag.innerHTML = `
      <label class="tag-dot-wrapper" title="Click to customize line color (${escapeHtml(ind.name)})">
        <span class="tag-dot" style="background: ${currColor}; box-shadow: 0 0 8px ${currColor}99; border-color: ${currColor};"></span>
        <input type="color" class="tag-color-input" value="${hexColor}" data-id="${ind.id}" title="Pick custom color">
      </label>
      <span class="tag-name">${escapeHtml(ind.name)}</span>
      <button type="button" class="tag-panel-btn ${isSub ? 'is-subplot' : 'is-overlay'}" title="Switch between Overlay on main chart and Subplot window below">${isSub ? '⧉ Sub' : '⧈ Main'}</button>
      <button type="button" class="tag-btn tag-eye-btn" title="${isHidden ? 'Show indicator' : 'Hide indicator'}">${isHidden ? '👁‍🗨' : '👁'}</button>
      <button type="button" class="tag-btn tag-close-btn" title="Remove ${escapeHtml(ind.name)}">✕</button>
    `;

    // Live color picker interaction
    const colorInput = tag.querySelector('.tag-color-input');
    const dotSpan = tag.querySelector('.tag-dot');
    colorInput.addEventListener('click', (e) => e.stopPropagation());
    colorInput.addEventListener('input', (e) => {
      e.stopPropagation();
      const val = e.target.value;
      dotSpan.style.background = val;
      dotSpan.style.borderColor = val;
      dotSpan.style.boxShadow = `0 0 8px ${val}99`;
      updateIndicatorColor(ind.id, val);
    });
    colorInput.addEventListener('change', (e) => {
      e.stopPropagation();
      updateIndicatorColor(ind.id, e.target.value);
    });

    const panelBtn = tag.querySelector('.tag-panel-btn');
    if (panelBtn) {
      panelBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        toggleIndicatorPanel(ind.id);
        if (document.getElementById('modal-studio-indicators')?.classList.contains('active')) {
          renderIndicatorList();
        }
      });
    }

    const eyeBtn = tag.querySelector('.tag-eye-btn');
    eyeBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      toggleIndicatorVisibility(ind.id);
    });

    const closeBtn = tag.querySelector('.tag-close-btn');
    closeBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      removeIndicator(ind.id);
      if (document.getElementById('modal-studio-indicators')?.classList.contains('active')) {
        renderIndicatorList();
      }
    });

    chipsContainer.appendChild(tag);
  });
}

async function loadStudioData(assetId = 'BTC', horizon = '1y', force = false) {
  const assetSelect = document.getElementById('studio-asset-select');
  if (assetSelect && assetSelect.value !== assetId) {
    assetSelect.value = assetId;
  }
  StudioState.selectedAsset = assetId;
  StudioState.horizon = horizon;
  if (window.DrawingEngine && typeof window.DrawingEngine.switchAsset === 'function') {
    window.DrawingEngine.switchAsset(assetId);
  }
  try {
    const cacheBuster = `&_t=${Date.now()}`;
    const res = await fetch(`/api/assets/${assetId}/studio?horizon=${horizon}${cacheBuster}`);
    const data = await res.json();
    if (!data || !data.success) {
      console.warn(`Failed to fetch studio data for ${assetId}:`, data);
      return;
    }

    StudioState.data = data;
    updateStudioReadouts(data);
    triggerStudioReRender();
    renderStudioSidebarAnalogs(data.forecast ? data.forecast.analogs : []);

  } catch (err) {
    console.error(`Error loading studio dataset for ${assetId}:`, err);
  }
}

function triggerStudioReRender() {
  if (!StudioState.data) return;
  const layerConfig = {
    ...StudioState.layers,
    chartType: StudioState.chartType || 'candlestick',
    activeIndicators: StudioState.activeIndicators,
    scaleMode: StudioState.scaleMode,
    indicatorScaleMode: StudioState.indicatorScaleMode || 'norm',
    highlightedAnalogRank: StudioState.highlightedAnalogRank,
  };

  if (typeof renderStudioMainChart === 'function') {
    renderStudioMainChart(StudioState.data, layerConfig);
  }
  if (typeof renderStudioOscChart === 'function') {
    renderStudioOscChart(StudioState.data, StudioState.layers.osc, layerConfig);
  }
  if (window.DrawingEngine && typeof window.DrawingEngine.redraw === 'function') {
    setTimeout(() => window.DrawingEngine.redraw(), 60);
  }
}

function updateStudioReadouts(data) {
  if (!data || !data.ohlcv || !data.ohlcv.close) return;
  const cArr = data.ohlcv.close;
  const oArr = data.ohlcv.open;
  const hArr = data.ohlcv.high;
  const lArr = data.ohlcv.low;
  const vArr = data.ohlcv.volume;
  const n = cArr.length;
  if (n === 0) return;

  const lastC = cArr[n - 1] || 0;
  const firstC = cArr[0] || lastC;
  const chgPct = firstC > 0 ? ((lastC - firstC) / firstC) * 100 : 0;
  const isPositive = chgPct >= 0;

  const priceEl = document.getElementById('studio-readout-price');
  const chgEl = document.getElementById('studio-readout-change');
  const regimeEl = document.getElementById('studio-regime-badge');
  const dirEl = document.getElementById('studio-dir-badge');

  if (priceEl) priceEl.textContent = `$${lastC.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  if (chgEl) {
    chgEl.textContent = `${isPositive ? '+' : ''}${chgPct.toFixed(2)}% (${StudioState.horizon.toUpperCase()})`;
    chgEl.className = `studio-readout-change ${isPositive ? 'text-emerald' : 'text-rose'}`;
  }

  const fwd = data.forecast;
  if (regimeEl && fwd) {
    regimeEl.textContent = fwd.regime_name || 'Regime 2';
  }
  if (dirEl && fwd) {
    const dir = fwd.direction || 'NEUTRAL';
    dirEl.textContent = `Forecast: ${dir}`;
    dirEl.className = `badge ${dir === 'LONG' ? 'badge-emerald' : (dir === 'SHORT' ? 'badge-rose' : 'badge-neutral')}`;
  }

  // OHLC Banner
  const oEl = document.getElementById('studio-o');
  const hEl = document.getElementById('studio-h');
  const lEl = document.getElementById('studio-l');
  const cEl = document.getElementById('studio-c');
  const vEl = document.getElementById('studio-v');
  const barsEl = document.getElementById('studio-bars');

  if (oEl) oEl.textContent = `$${(oArr[n - 1] || lastC).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  if (hEl) hEl.textContent = `$${(hArr[n - 1] || lastC).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  if (lEl) lEl.textContent = `$${(lArr[n - 1] || lastC).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  if (cEl) cEl.textContent = `$${lastC.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  if (vEl) {
    const lastV = vArr[n - 1] || 0;
    vEl.textContent = lastV >= 1e6 ? `$${(lastV / 1e6).toFixed(2)}M` : `$${(lastV / 1e3).toFixed(1)}K`;
  }
  if (barsEl) barsEl.textContent = n.toString();
}

function renderStudioSidebarAnalogs(analogs = []) {
  const container = document.getElementById('studio-analogs-list');
  if (!container) return;

  if (!analogs || analogs.length === 0) {
    container.innerHTML = `
      <div style="padding: 16px; text-align: center; color: var(--text-dim); font-size: 12px;">
        No active analog trajectories available for this horizon.
      </div>
    `;
    return;
  }

  const hasAllAnalogs = StudioState.activeIndicators.some(i => i.id === 'pred_analogs' && i.visible !== false);

  const listHtml = analogs.map((an, idx) => {
    const rank = an.id || an.rank || (idx + 1);
    const indId = `analog_${rank}`;
    const sim = (an.similarity > 1 ? an.similarity : an.similarity * 100).toFixed(1);
    const isHighlighted = (StudioState.highlightedAnalogRank === rank);
    const activeInd = StudioState.activeIndicators.find(i => i.id === indId && i.visible !== false);
    const isIndividuallyActive = !!activeInd;
    const isPlotted = isHighlighted || isIndividuallyActive || hasAllAnalogs;

    const defaultColor = (ANALOG_OVERLAY_COLORS[(rank - 1) % ANALOG_OVERLAY_COLORS.length] || { border: '#00F0FF' }).border;
    const itemColor = activeInd?.color || getStoredIndicatorColor(indId, defaultColor);

    // Calculate terminal return if trajectory present
    let retPct = an.terminal_return_pct;
    if (retPct === undefined && Array.isArray(an.trajectory) && an.trajectory.length > 0) {
      const p0 = an.trajectory[0];
      const pEnd = an.trajectory[an.trajectory.length - 1];
      retPct = p0 > 0 ? ((pEnd - p0) / p0) * 100.0 : 0.0;
    }
    const retVal = retPct !== undefined ? retPct : 0.0;
    const isUp = retVal >= 0;

    let badgeText = '+ PLOT';
    let badgeClass = 'badge-off';
    if (isHighlighted) {
      badgeText = '★ HIGHLIGHT';
      badgeClass = 'badge-on';
    } else if (isPlotted) {
      badgeText = '● PLOTTED';
      badgeClass = 'badge-on';
    }

    return `
      <div class="studio-analog-item ${isPlotted ? 'highlighted' : ''} ${isHighlighted ? 'active-highlight' : ''}" 
           data-analog-rank="${rank}" 
           style="border-left: 3px solid ${itemColor};" 
           title="Click to toggle plotting and highlighting Analog #${rank} on chart">
        <div class="studio-analog-meta">
          <div style="display: flex; align-items: center; gap: 6px;">
            <span class="studio-analog-rank" style="color: ${itemColor};">ANALOG #${rank}</span>
            <span class="studio-analog-badge ${badgeClass}">${badgeText}</span>
          </div>
          <span class="studio-analog-date">${an.match_date || an.date || 'Historical'}</span>
        </div>
        <div class="studio-analog-stats">
          <span class="studio-analog-ret ${isUp ? 'text-emerald' : 'text-rose'}">
            ${isUp ? '+' : ''}${retVal.toFixed(2)}%
          </span>
          <span class="studio-analog-sim">${sim}% Match</span>
        </div>
      </div>
    `;
  }).join('');

  container.innerHTML = listHtml;

  // Add click handlers to toggle plotting and highlight specific analog trajectory on main chart
  container.querySelectorAll('.studio-analog-item').forEach(item => {
    item.addEventListener('click', () => {
      const rank = parseInt(item.getAttribute('data-analog-rank'), 10);
      const indId = `analog_${rank}`;
      const existingIndIdx = StudioState.activeIndicators.findIndex(i => i.id === indId);
      const isAlreadyHighlighted = (StudioState.highlightedAnalogRank === rank);

      if (isAlreadyHighlighted) {
        // Toggle off highlight and remove tag
        StudioState.highlightedAnalogRank = null;
        if (existingIndIdx !== -1) {
          StudioState.activeIndicators.splice(existingIndIdx, 1);
          saveActiveIndicatorsToStorage();
          renderActiveIndicatorsBar();
        }
        showToast(`Removed Analog #${rank} from chart view`, 'info');
      } else {
        // Activate and highlight this analog
        StudioState.highlightedAnalogRank = rank;
        if (existingIndIdx === -1) {
          const an = analogs.find(a => (a.id || a.rank) === rank) || {};
          const sim = (an.similarity > 1 ? an.similarity : an.similarity * 100).toFixed(1);
          const defaultColor = (ANALOG_OVERLAY_COLORS[(rank - 1) % ANALOG_OVERLAY_COLORS.length] || { border: '#00F0FF' }).border;
          const userColor = getStoredIndicatorColor(indId, defaultColor);
          StudioState.activeIndicators.push({
            id: indId,
            name: `Analog #${rank} (${an.match_date || an.date || 'Historical'}, ${sim}% Match)`,
            category: 'OmniKNN Projections',
            color: userColor,
            type: 'projection',
            visible: true,
            rank: rank,
          });
          saveActiveIndicatorsToStorage();
          renderActiveIndicatorsBar();
        } else {
          StudioState.activeIndicators[existingIndIdx].visible = true;
          saveActiveIndicatorsToStorage();
          renderActiveIndicatorsBar();
        }
        const an = analogs.find(a => (a.id || a.rank) === rank) || {};
        const sim = (an.similarity > 1 ? an.similarity : an.similarity * 100).toFixed(1);
        showToast(`Plotted & highlighted Analog #${rank} (${sim}% Match)`);
      }
      renderStudioSidebarAnalogs(analogs);
      triggerStudioReRender();
    });
  });
}

// =====================================================================================================
// Risk-Managed Portfolio (Trade Brain): long-only, volatility-budgeted, forecasts nothing
// =====================================================================================================
const PB_STORE = 'omniknn_portfolio_controls';

function pbReadControls() {
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem(PB_STORE) || '{}') || {}; } catch (e) { saved = {}; }
  return saved;
}

function pbSaveControls(c) {
  try { localStorage.setItem(PB_STORE, JSON.stringify(c)); } catch (e) { /* private window: the page still works */ }
}

function initPortfolioControls() {
  const saved = pbReadControls();
  const cap = document.getElementById('pb-capital');
  const tv = document.getElementById('pb-target-vol');
  const tr = document.getElementById('pb-trend');
  const gd = document.getElementById('pb-gold');
  if (cap && saved.capital) cap.value = saved.capital;
  if (tv && saved.target_vol) tv.value = saved.target_vol;
  if (tr) tr.checked = ('trend' in saved) ? !!saved.trend : true;      // defensive mode is the default until the user chooses otherwise
  if (gd) gd.checked = !!saved.gold;
  const reload = () => loadPortfolioBrain(true);
  ['pb-capital', 'pb-target-vol', 'pb-trend', 'pb-gold'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.addEventListener('change', reload);
  });
  const btn = document.getElementById('btn-refresh-portfolio');
  if (btn) btn.addEventListener('click', reload);
}

async function loadPortfolioBrain(force = false) {
  const tbody = document.getElementById('pb-holdings-tbody');
  if (!tbody) return;
  const cap = document.getElementById('pb-capital');
  const tv = document.getElementById('pb-target-vol');
  const tr = document.getElementById('pb-trend');
  const gd = document.getElementById('pb-gold');
  const params = new URLSearchParams();
  const capital = cap && cap.value ? parseFloat(cap.value) : null;
  if (capital && capital > 0) params.set('capital', String(capital));
  params.set('target_vol', tv ? tv.value : '0.10');
  if (tr && tr.checked) params.set('trend_filter', 'true');
  if (gd && gd.checked) params.set('include', 'GOLD');
  pbSaveControls({ capital: capital || '', target_vol: tv ? tv.value : '0.10', trend: !!(tr && tr.checked), gold: !!(gd && gd.checked) });
  try {
    const res = await fetch(`/api/portfolio/trade-brain?${params.toString()}`);
    const d = await res.json();
    if (!res.ok || !d.success) {
      tbody.innerHTML = `<tr><td colspan="9" class="text-center">${(d && d.detail) || 'The portfolio could not be computed.'}</td></tr>`;
      return;
    }
    if (cap && !cap.value) cap.value = d.capital;
    renderPortfolioBrain(d);
  } catch (e) {
    tbody.innerHTML = `<tr><td colspan="9" class="text-center">Could not reach the server: ${e.message}</td></tr>`;
  }
}

const pbPct = (v, nd = 1) => (v === null || v === undefined || Number.isNaN(v)) ? '--' : `${(v * 100).toFixed(nd)}%`;
const pbSigned = (v, nd = 1) => (v === null || v === undefined || Number.isNaN(v)) ? '--' : `${v >= 0 ? '+' : ''}${(v * 100).toFixed(nd)}%`;
const pbNum = (v, nd = 2) => (v === null || v === undefined || Number.isNaN(v)) ? '--' : Number(v).toFixed(nd);
const pbMoney = (v) => (v === null || v === undefined) ? '--' : `$${Number(v).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;

function renderPortfolioBrain(d) {
  const set = (id, html) => { const el = document.getElementById(id); if (el) el.innerHTML = html; };
  set('pb-honesty', (d.caveats || []).slice(0, 2).join(' ') + ' It does not use the KNN, TimesFM or the pretrained network.');
  set('pb-asof', d.as_of);
  set('pb-asof-sub', `holdings set at the ${d.last_rebalance} close`);
  set('pb-invested', `${d.invested_pct}%`);
  set('pb-invested-sub', `${pbMoney(d.capital * d.invested_pct / 100)} of ${pbMoney(d.capital)}`);
  set('pb-cash', `${d.cash_pct}%`);
  set('pb-target-show', `${d.target_vol_pct}%`);
  set('pb-npos', String((d.positions || []).length));
  set('pb-excluded-sub', (d.excluded || []).length ? `${d.excluded.length} left out (below)` : 'none left out');
  set('pb-rebalance', d.is_rebalance_day ? 'Today' : d.next_rebalance);
  set('pb-rebalance-sub', d.is_rebalance_day
    ? 'last trading day of the week: set the new weights, trade at the next close'
    : 'next weekly rebalance (last trading day of the week)');

  const rows = (d.positions || []).map(p => {
    const w = p.weight || 0, t = p.target_today || 0;
    const delta = t - w;
    const sig = p.signal || '--';
    const sigCls = sig === 'LONG' ? 'text-emerald' : (sig === 'SHORT' ? 'text-rose' : 'text-slate');
    const note = p.note ? `<br><small title="${p.note}">${p.note}</small>` : '';
    return `<tr>
      <td><strong>${p.asset_id}</strong><br><small>${p.name || ''}</small>${note}</td>
      <td>${p.class || ''}</td>
      <td><strong>${pbPct(w)}</strong></td>
      <td>${pbMoney(p.dollars)}</td>
      <td>${pbPct(t)}</td>
      <td class="${Math.abs(delta) < 0.005 ? 'text-slate' : (delta > 0 ? 'text-emerald' : 'text-rose')}">${Math.abs(delta) < 0.0005 ? '0.0 pp' : `${delta > 0 ? '+' : ''}${(delta * 100).toFixed(1)} pp`}</td>
      <td>${pbPct(p.volatility_63d)}</td>
      <td class="${(p.return_12m || 0) >= 0 ? 'text-emerald' : 'text-rose'}">${pbSigned(p.return_12m)}</td>
      <td class="${sigCls}">${sig}</td>
    </tr>`;
  });
  rows.push(`<tr><td><strong>Cash</strong></td><td></td><td><strong>${d.cash_pct}%</strong></td><td>${pbMoney(d.capital * d.cash_pct / 100)}</td><td colspan="5"></td></tr>`);
  set('pb-holdings-tbody', rows.join(''));
  set('pb-excluded', (d.excluded || []).length
    ? '<strong>Not held:</strong> ' + d.excluded.map(e => `${e.asset_id} (${e.reason})`).join('; ') + '.'
    : '');

  // backtest table
  const statRows = [];
  (d.stats || []).forEach(row => {
    (d.series_names || []).forEach((name, i) => {
      const m = row[name] || {};
      statRows.push(`<tr>${i === 0 ? `<td rowspan="${d.series_names.length}"><strong>${row.period}</strong><br><small>${(row[name] || {}).days ?? 0} trading days</small></td>` : ''}
        <td>${name}</td><td>${pbSigned(m.cagr)}</td><td>${pbPct(m.volatility)}</td><td>${pbNum(m.sharpe)}</td><td>${pbPct(m.max_drawdown)}</td></tr>`);
    });
  });
  set('pb-stats-tbody', statRows.join(''));
  const fwd = d.forward_days || 0;
  set('pb-chart-sub', `Since ${d.chart.start}, weekly points. Forward test since go-live (${d.go_live}): ${fwd} trading day${fwd === 1 ? '' : 's'} so far.`);

  // survivor-free method check
  const mc = d.method_check;
  if (mc && mc.periods) {
    const labels = { trade_brain: 'Trade Brain (10% vol)', trade_brain_defensive: 'Trade Brain, defensive mode', equal_weight_industries: '49 industries, no risk control', market: 'Market buy & hold' };
    const keys = Object.keys(labels).filter(k => mc.periods[0] && mc.periods[0][k]);
    const mrows = [];
    mc.periods.forEach(row => {
      keys.forEach((k, i) => {
        const m = row[k] || {};
        mrows.push(`<tr>${i === 0 ? `<td rowspan="${keys.length}"><strong>${row.period}</strong></td>` : ''}<td>${labels[k]}</td><td>${pbSigned(m.cagr)}</td><td>${pbPct(m.volatility)}</td><td>${pbNum(m.sharpe)}</td><td>${pbPct(m.max_drawdown)}</td></tr>`);
      });
    });
    set('pb-method-tbody', mrows.join(''));
    set('pb-method-sub', `${mc.universe}. ${mc.assumptions}.`);
    set('pb-stress-tbody', (mc.stress || []).map(s => `<tr><td>${s.window}</td>${['trade_brain', 'trade_brain_defensive', 'equal_weight_industries', 'market'].map(k => s[k]
      ? `<td>${pbSigned(s[k].return)} <small>(worst ${pbPct(s[k].max_drawdown)})</small></td>` : '<td>--</td>').join('')}</tr>`).join(''));
  }
  set('pb-caveats', (d.caveats || []).map(c => `<li>${c}</li>`).join('') +
    (mc ? `<li>On the survivor-free data the Trade Brain was on average ${mc.average_invested_pct}% invested${mc.average_invested_pct_defensive != null ? ` (defensive mode ${mc.average_invested_pct_defensive}%)` : ''} and fully invested on ${mc.share_of_days_fully_invested}% of days: it gives up return in strong bull markets in exchange for much shallower drawdowns.</li>` : ''));

  if (typeof renderPortfolioCharts === 'function') renderPortfolioCharts(d.chart, d.series_names || []);
}
