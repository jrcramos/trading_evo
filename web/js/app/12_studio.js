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
  // The horizon the user picked; `horizon` can grow past it when scrolling back loads more history
  chosenHorizon: localStorage.getItem('studio_horizon') || '1y',
  scaleMode: localStorage.getItem('studio_scale_mode') || 'price', // 'price' ($) or 'norm' (P / max(P))
  chartType: localStorage.getItem('studio_chart_type') || 'candlestick', // 'candlestick' or 'line'
  data: null,
  _fullData: null,
  replayActive: false,
  showJournalMarkers: false,
  highlightedAnalogRank: null,

  // Dynamic Active Indicators (persisted across sessions, assets, and reloads)
  // the KNN forecast layers (fan, median, analog paths) were removed with the KNN: dropped from a saved list too
  activeIndicators: _savedActiveInds !== null
    ? _savedActiveInds.filter(i => i && i.type !== 'forecast' && i.type !== 'projection' && i.category !== 'OmniKNN Projections')
    : [],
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
      // A new asset opens on the horizon you picked, not on the history scrolling back loaded for the last one
      StudioState.horizon = StudioState.chosenHorizon || StudioState.horizon;
      setStudioHorizonPill(StudioState.horizon);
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
      StudioState.chosenHorizon = StudioState.horizon;
      if (window.studioMainChartInstance) window.studioMainChartInstance.$manualYScale = null;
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

  // Plot current signal Entry / TP / SL as an interactive R:R Position box
  const btnPlotSignalRR = document.getElementById('btn-studio-plot-signal-rr');
  if (btnPlotSignalRR) {
    btnPlotSignalRR.addEventListener('click', () => {
      if (window.DrawingEngine && typeof window.DrawingEngine.plotSignalPositionOnChart === 'function') {
        window.DrawingEngine.plotSignalPositionOnChart();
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
      applyStudioPreset(['RSI_norm_14', 'Macro_Yearly', 'ema21', 'bb21']);
      showToast('Applied Preset: make_inputs indicators');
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
      // A reload of the chart: the price file itself refreshes on its own once it is more than 8 hours old
      showToast(`Reloaded ${StudioState.selectedAsset} (prices refresh automatically when the file is over 8 hours old)`);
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
      if (normalizeIndicatorPanels()) {
        renderActiveIndicatorsBar();
        if (StudioState.data) triggerStudioReRender();
      } else {
        renderActiveIndicatorsBar();
      }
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

    const isSub = (activeItem?.panel || naturalPanel(item)) === 'subplot';
    const noData = studioFeatureHasNoData(item);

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
        ${noData ? '<span class="indicator-place-tag is-nodata" title="make_inputs.m does not compute this feature: nothing to draw">no data</span>' : ''}
        <span class="indicator-place-tag" title="${isSub ? 'Opens in its own pane under the chart' : 'Draws on the price chart'}">${isSub ? '⧉ pane' : '⧈ chart'}</span>
        <button type="button" class="btn-action-add ${isAdded ? 'is-added' : ''}">
          ${isAdded ? '✓ Added' : '+ Add'}
        </button>
      </div>
    `;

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

// Where an indicator goes when added: its own pane for oscillator-like values (model features, volume, library
// oscillators), the price chart for price-scale lines (moving averages, bands, projections, pro overlays).
function naturalPanel(item) {
  if (!item) return 'overlay';
  if (item.defaultPanel) return item.defaultPanel;
  if (item.id === 'asset_volume' || item.type === 'normalized' || item.type === 'volume') return 'subplot';
  return 'overlay';
}

function studioCatalogItem(id) {
  return (StudioState.indicatorCatalog || []).find(i => i.id === id) || null;
}

// Only indicators that make sense in both places can move: model features (scaled 0-100% on the price chart) and the
// library's indicators. Price-scale lines, projections, volume and the pro overlays stay where they are.
function canMoveIndicator(ind) {
  if (!ind || ind.id === 'asset_volume') return false;
  if (window.StudioIndicators && typeof window.StudioIndicators.has === 'function' && window.StudioIndicators.has(ind.id)) return true;
  const meta = studioCatalogItem(ind.id);
  return (meta ? meta.type : ind.type) === 'normalized';
}

// A model feature the loaded asset's data does not carry (make_inputs.m no longer computes it)
function studioFeatureHasNoData(item) {
  const ind = StudioState.data && StudioState.data.indicators;
  if (!ind || !item || item.type !== 'normalized') return false;
  if (window.StudioIndicators && typeof window.StudioIndicators.has === 'function' && window.StudioIndicators.has(item.id)) return false;
  return !(item.id in ind) && !(String(item.id).toLowerCase() in ind);
}

// An indicator that cannot move but was saved in the other place (the old switch allowed it, and it then drew nothing)
// goes back where it belongs. Returns true when something changed.
function normalizeIndicatorPanels() {
  let changed = false;
  StudioState.activeIndicators.forEach(ind => {
    if (canMoveIndicator(ind)) return;
    const meta = studioCatalogItem(ind.id);
    if (!meta && ind.id !== 'asset_volume') return;
    const want = naturalPanel(meta || ind);
    if (ind.panel !== want) { ind.panel = want; changed = true; }
  });
  if (changed) saveActiveIndicatorsToStorage();
  return changed;
}

function addIndicator(item, forcedPanel = null) {
  const existing = StudioState.activeIndicators.find(i => i.id === item.id);
  if (existing) {
    existing.visible = true;
    if (forcedPanel) existing.panel = forcedPanel;
    saveActiveIndicatorsToStorage();
    renderActiveIndicatorsBar();
    renderStudioSidebarAnalogs(StudioState.data?.forecast?.analogs || []);
    triggerStudioReRender();
    showToast(`Activated indicator: ${existing.name} (${existing.panel === 'subplot' ? 'own pane' : 'price chart'})`);
    return;
  }
  const userColor = getStoredIndicatorColor(item.id, item.defaultColor || '#38bdf8');
  const panel = forcedPanel || naturalPanel(item);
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
  showToast(studioFeatureHasNoData(item)
    ? `${item.name}: no data (make_inputs.m does not compute this feature)`
    : `Added ${item.name} (${panel === 'subplot' ? 'own pane' : 'price chart'})`, studioFeatureHasNoData(item) ? 'info' : undefined);
}

function toggleIndicatorPanel(id) {
  const item = StudioState.activeIndicators.find(i => i.id === id);
  if (item && canMoveIndicator(item)) {
    item.panel = (item.panel === 'subplot') ? 'overlay' : 'subplot';
    saveActiveIndicatorsToStorage();
    renderActiveIndicatorsBar();
    triggerStudioReRender();
    showToast(`${item.name} moved to ${item.panel === 'subplot' ? 'its own pane' : 'the price chart'}`);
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
    const panel = naturalPanel(meta);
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
      ${canMoveIndicator(ind) ? `<button type="button" class="tag-panel-btn ${isSub ? 'is-subplot' : 'is-overlay'}" title="${isSub ? 'In its own pane under the chart. Click to draw it on the price chart instead' : 'On the price chart. Click to give it its own pane instead'}">${isSub ? '⧉ Pane' : '⧈ Chart'}</button>` : ''}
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
  if (StudioState.replayActive && StudioState.selectedAsset && StudioState.selectedAsset !== assetId) {
    if (typeof window.exitStudioReplay === 'function') {
      window.exitStudioReplay(false);
    } else {
      StudioState.replayActive = false;
    }
  }
  StudioState.selectedAsset = assetId;
  StudioState.horizon = horizon;
  if (window.DrawingEngine && typeof window.DrawingEngine.switchAsset === 'function') {
    window.DrawingEngine.switchAsset(assetId);
  }
  // Only the latest request may draw: a large asset's feed takes seconds, and a slow earlier response (another asset
  // or horizon clicked before it) used to land last and overwrite the chart the user had switched to.
  const requestId = (StudioState._loadSeq = (StudioState._loadSeq || 0) + 1);
  try {
    const cacheBuster = `&_t=${Date.now()}`;
    const res = await fetch(`/api/assets/${assetId}/studio?horizon=${horizon}${cacheBuster}`);
    const data = await res.json();
    if (requestId !== StudioState._loadSeq) return;
    if (!data || !data.success) {
      console.warn(`Failed to fetch studio data for ${assetId}:`, data);
      return;
    }

    StudioState._fullData = data;
    const renderData = (typeof window.applyStudioTransformBeforeRender === 'function')
      ? (window.applyStudioTransformBeforeRender(data) || data)
      : data;
    StudioState.data = renderData;
    updateStudioReadouts(renderData);
    triggerStudioReRender();
    renderStudioSidebarAnalogs(renderData.forecast ? renderData.forecast.analogs : []);

  } catch (err) {
    console.error(`Error loading studio dataset for ${assetId}:`, err);
  }
}

function setStudioHorizonPill(hz) {
  document.querySelectorAll('#studio-horizon-pills .studio-hz-btn[data-hz]').forEach(b => {
    b.classList.toggle('active', b.getAttribute('data-hz') === hz);
  });
}

// Panning or zooming out past the first loaded bar loads the next longer horizon (1 YEAR -> 3 YEARS -> ALL), as
// TradingView loads more history while you scroll back. The drawing engine keeps the view (both windows end on the same
// bar). The horizon you picked stays your saved default; only this view grows. Not in replay (its window is the replay's).
window.studioExtendHistory = async function () {
  if (StudioState.replayActive || !StudioState.data) return false;
  const order = ['7d', '30d', '90d', '180d', '1y', '3y', 'all'];
  const i = order.indexOf(String(StudioState.horizon || '').toLowerCase());
  if (i < 0 || i >= order.length - 1) return false;
  const next = order[i + 1];
  const asset = StudioState.selectedAsset;
  const before = (StudioState.data.dates || []).length;
  setStudioHorizonPill(next);
  await loadStudioData(asset, next);
  const d = StudioState.data;
  if (!d || StudioState.selectedAsset !== asset || String(d.horizon || '').toLowerCase() !== next) return false;
  // An asset with less history than the step adds no bars: try the next step at once
  if ((d.dates || []).length <= before && next !== 'all') return window.studioExtendHistory();
  return (d.dates || []).length > before;
};

// True when the view differs from a fresh open of the chosen horizon: more history loaded by scrolling back, or the
// price axis set by hand. The Reset view button shows then (and when zoomed / panned).
window.studioViewIsChanged = function () {
  if (StudioState.replayActive) return false;
  const c = window.studioMainChartInstance;
  const loaded = String(StudioState.horizon || '').toLowerCase();
  const chosen = String(StudioState.chosenHorizon || loaded).toLowerCase();
  return loaded !== chosen || !!(c && c.$manualYScale);
};

// Reset view: back to the horizon you picked (unloading the history that scrolling back added), the whole window in
// view and the price axis on Auto. In replay it only resets the zoom and the price axis.
window.studioResetView = async function () {
  const c = window.studioMainChartInstance;
  if (c) c.$manualYScale = null;
  const chosen = StudioState.chosenHorizon || StudioState.horizon || '1y';
  if (!StudioState.replayActive && StudioState.data &&
      String(StudioState.horizon || '').toLowerCase() !== String(chosen).toLowerCase()) {
    setStudioHorizonPill(chosen);
    await loadStudioData(StudioState.selectedAsset, chosen);
  }
  if (window.DrawingEngine && typeof window.DrawingEngine.applyZoomPan === 'function') {
    window.DrawingEngine.applyZoomPan(null, null, true);
  }
  if (typeof window.studioSyncAutoScaleButton === 'function') window.studioSyncAutoScaleButton();
};

function triggerStudioReRender() {
  if (!StudioState.data) return;
  // Keep the zoom / pan when only the layers change (an indicator, an analog, candles vs line, the scale): the chart
  // is rebuilt from scratch and used to jump back to the full period every time.
  let d = StudioState.data;
  if (StudioState.replayActive && typeof window.applyStudioTransformBeforeRender === 'function' && !d._isReplaySlice) {
    d = window.applyStudioTransformBeforeRender(d) || d;
    StudioState.data = d;
  }
  const viewKey = StudioState.replayActive
    ? `${d.asset_id}|${d.horizon}|${(d.dates || [])[0]}|REPLAY`
    : `${d.asset_id}|${d.horizon}|${(d.dates || [])[0]}|${(d.dates || []).slice(-1)[0]}`;
  const prev = window.studioMainChartInstance;
  let keepView = null;
  let prevLen = 0;
  if (prev && prev.$studioViewKey === viewKey && prev.options?.scales?.x &&
      prev.options.scales.x.min !== undefined && prev.options.scales.x.min !== null) {
    keepView = { min: prev.options.scales.x.min, max: prev.options.scales.x.max };
    prevLen = prev.data?.labels?.length || 0;
  }
  const layerConfig = {
    ...StudioState.layers,
    chartType: StudioState.chartType || 'candlestick',
    activeIndicators: StudioState.activeIndicators,
    scaleMode: StudioState.scaleMode,
    indicatorScaleMode: StudioState.indicatorScaleMode || 'norm',
    highlightedAnalogRank: StudioState.highlightedAnalogRank,
    replayActive: !!StudioState.replayActive,
    showJournalMarkers: !!StudioState.showJournalMarkers,
  };

  if (typeof renderStudioMainChart === 'function') {
    renderStudioMainChart(StudioState.data, layerConfig);
    if (window.studioMainChartInstance) window.studioMainChartInstance.$studioViewKey = viewKey;
  }
  if (typeof renderStudioOscChart === 'function') {
    renderStudioOscChart(StudioState.data, StudioState.layers.osc, layerConfig);
  }
  if (keepView && window.studioMainChartInstance && window.DrawingEngine?.applyZoomPan) {
    const n = window.studioMainChartInstance.data.labels.length;
    let kMin = keepView.min;
    let kMax = keepView.max;
    if (StudioState.replayActive && prevLen > 0 && n !== prevLen) {
      const delta = n - prevLen;
      if (delta > 0 && kMax >= prevLen - 2) {
        kMin += delta;
        kMax += delta;
      } else if (delta < 0 && kMax > n - 1) {
        const span = kMax - kMin;
        kMax = n - 1;
        kMin = Math.max(0, kMax - span);
      }
    }
    // A view that ends in the empty space after the last bar keeps it
    const maxEnd = typeof window.studioMaxViewEnd === 'function' ? window.studioMaxViewEnd(n, kMax - kMin) : n - 1;
    const max = Math.min(kMax, maxEnd);
    const min = Math.max(0, Math.min(kMin, max - 5));
    if (max - min >= 5 && !(min === 0 && max === n - 1)) window.DrawingEngine.applyZoomPan(min, max);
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

  const fmtP = (typeof studioFmtPrice === 'function') ? studioFmtPrice : (v) => `$${Number(v).toFixed(2)}`;
  if (priceEl) priceEl.textContent = fmtP(lastC);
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

  if (oEl) oEl.textContent = fmtP(oArr[n - 1] || lastC);
  if (hEl) hEl.textContent = fmtP(hArr[n - 1] || lastC);
  if (lEl) lEl.textContent = fmtP(lArr[n - 1] || lastC);
  if (cEl) cEl.textContent = fmtP(lastC);
  if (vEl) {
    const lastV = (vArr && vArr[n - 1]) || 0;
    vEl.textContent = (typeof studioFmtVolume === 'function') ? studioFmtVolume(lastV) : String(lastV);
  }
  if (barsEl) barsEl.textContent = n.toString();

  updateStudioRiskPanel(fwd, fmtP);
}

// "21-Day Risk & Target Levels" side card: the latest signal's levels (nothing filled it before; it always read "--").
function updateStudioRiskPanel(fwd, fmtP) {
  const set = (id, text, cls) => {
    const el = document.getElementById(id);
    if (!el) return;
    el.textContent = text;
    if (cls !== undefined) el.className = cls;
  };
  if (!fwd) {
    ['studio-target-dir', 'studio-target-entry', 'studio-target-tp', 'studio-target-sl', 'studio-target-exit', 'studio-regime-val']
      .forEach(id => set(id, '--'));
    set('studio-confidence-val', '--%');
    return;
  }
  const dir = String(fwd.direction || 'NEUTRAL').toUpperCase();
  const isTrade = (dir === 'LONG' || dir === 'SHORT');
  const num = (v) => (v !== null && v !== undefined && Number.isFinite(Number(v)) && Number(v) > 0) ? Number(v) : null;
  const pct = (v) => (v !== null && v !== undefined && Number.isFinite(Number(v))) ? ` (${Number(v).toFixed(1)}%)` : '';

  set('studio-target-dir', isTrade ? dir : `${dir} (no trade)`,
    dir === 'LONG' ? 'text-emerald' : (dir === 'SHORT' ? 'text-rose' : 'text-muted'));
  const entry = num(fwd.signal_entry_price) || num(fwd.entry_price);
  set('studio-target-entry', entry ? `${fmtP(entry)}${fwd.signal_date ? ` on ${fwd.signal_date}` : ''}` : '--');
  const tp = num(fwd.take_profit);
  const sl = num(fwd.stop_loss);
  set('studio-target-tp', isTrade && tp ? `${fmtP(tp)}${pct(fwd.tp_pct)}` : '--');
  set('studio-target-sl', isTrade && sl ? `${fmtP(sl)}${pct(fwd.sl_pct)}` : '--');
  set('studio-target-exit', fwd.exit_date || '--');
  const conf = Number(fwd.confidence_pct);
  set('studio-confidence-val', Number.isFinite(conf) && fwd.confidence_pct !== null ? `${conf.toFixed(1)}%` : '--%');
  set('studio-regime-val', fwd.regime_name || '--');

  const btnPlotRR = document.getElementById('btn-studio-plot-signal-rr');
  if (btnPlotRR) {
    const canPlot = isTrade && entry && tp && sl;
    btnPlotRR.classList.toggle('is-neutral', !canPlot);
    btnPlotRR.title = canPlot
      ? `Plot ${dir} Entry / TP / SL R:R Position box on chart`
      : 'Signal is not an active LONG/SHORT with TP & SL levels';
  }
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

window.loadStudioData = loadStudioData;
window.triggerStudioReRender = triggerStudioReRender;
window.updateStudioReadouts = updateStudioReadouts;
window.renderStudioSidebarAnalogs = renderStudioSidebarAnalogs;

