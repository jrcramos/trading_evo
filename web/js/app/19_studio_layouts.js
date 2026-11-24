// =========================================================================
// STUDIO CHART LAYOUTS: save the current chart setup (indicators with their settings, chart type, price scale,
// bar interval) under a name and load it back on any asset, plus a few ready-made layouts. Stored in the browser
// (localStorage 'studio_layouts'); drawings stay per asset and are not part of a layout.
// =========================================================================

(function (window, document) {
  'use strict';

  const STORE_KEY = 'studio_layouts';

  const ind = (id, panel, color) => ({ id, panel, color });
  const PRESETS = [
    {
      name: 'Trend: EMA ribbon + Supertrend + ADX',
      chartType: 'candlestick',
      indicators: [ind('lib_ma_ribbon', 'overlay'), ind('supertrend', 'overlay', '#00E676'), ind('lib_adx', 'subplot', '#F23645')],
    },
    {
      name: 'Momentum: RSI + MACD + Stochastic',
      chartType: 'candlestick',
      indicators: [ind('lib_ema', 'overlay', '#FF6D00'), ind('lib_rsi', 'subplot', '#7E57C2'), ind('lib_macd', 'subplot', '#26A69A'), ind('lib_stoch', 'subplot', '#2962FF')],
    },
    {
      name: 'Volatility: Bollinger + Keltner + ATR',
      chartType: 'candlestick',
      indicators: [ind('lib_bbands', 'overlay', '#26A69A'), ind('keltner20', 'overlay', '#2DD4BF'), ind('lib_bbw', 'subplot', '#2962FF'), ind('lib_atr', 'subplot', '#F23645')],
    },
    {
      name: 'Volume: rolling VWAP + OBV + CMF + MFI',
      chartType: 'candlestick',
      indicators: [ind('lib_vwap_roll', 'overlay', '#089981'), ind('lib_obv', 'subplot', '#2962FF'), ind('lib_cmf', 'subplot', '#089981'), ind('lib_mfi', 'subplot', '#7E57C2')],
    },
    {
      name: 'Bill Williams: Alligator + Fractals + AO + AC',
      chartType: 'candlestick',
      indicators: [ind('lib_alligator', 'overlay', '#2962FF'), ind('lib_fractals', 'overlay', '#F23645'), ind('lib_ao', 'subplot', '#26A69A'), ind('lib_ac', 'subplot', '#26A69A')],
    },
  ];

  function esc(s) {
    if (typeof window.escapeHtml === 'function') return window.escapeHtml(s);
    return String(s == null ? '' : s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#039;' }[c]));
  }
  function toast(msg, type) {
    if (typeof window.showToast === 'function') window.showToast(msg, type || 'success');
  }

  function loadLayouts() {
    try {
      const raw = localStorage.getItem(STORE_KEY);
      const arr = raw ? JSON.parse(raw) : [];
      return Array.isArray(arr) ? arr.filter((l) => l && l.name && Array.isArray(l.indicators)) : [];
    } catch (e) {
      return [];
    }
  }
  function storeLayouts(list) {
    try {
      localStorage.setItem(STORE_KEY, JSON.stringify(list));
    } catch (e) {
      toast('Could not save the layout (browser storage is full)', 'error');
    }
  }

  function catalogItem(id) {
    const st = window.StudioState || {};
    return (st.indicatorCatalog || []).find((i) => i && i.id === id)
      || ((window.StudioVpvrOverlays && window.StudioVpvrOverlays.PRO_CATALOG_ITEMS) || []).find((i) => i && i.id === id)
      || null;
  }

  // The current chart setup
  function captureLayout(name) {
    const st = window.StudioState || {};
    const inds = (st.activeIndicators || []).map((i) => ({
      id: i.id, name: i.name, category: i.category, color: i.color, type: i.type, visible: i.visible !== false, panel: i.panel || 'overlay',
    }));
    const params = {};
    inds.forEach((i) => {
      if (st.indicatorParams && st.indicatorParams[i.id]) params[i.id] = Object.assign({}, st.indicatorParams[i.id]);
    });
    return {
      name,
      savedAt: new Date().toISOString(),
      chartType: st.chartType || 'candlestick',
      scaleMode: st.scaleMode || 'price',
      barInterval: typeof window.getStudioBarInterval === 'function' ? window.getStudioBarInterval() : '1d',
      indicators: inds,
      params,
    };
  }

  function applyLayout(layout) {
    const st = window.StudioState;
    if (!st || !layout) return;
    const inds = [];
    (layout.indicators || []).forEach((l) => {
      const meta = catalogItem(l.id);
      if (!meta && !l.name) return; // unknown indicator (e.g. removed): skip it
      inds.push({
        id: l.id,
        name: l.name || meta.name,
        category: l.category || (meta && meta.category) || '',
        color: l.color || (meta && meta.defaultColor) || '#38BDF8',
        type: l.type || (meta && meta.type) || 'normalized',
        visible: l.visible !== false,
        panel: l.panel || (meta && meta.defaultPanel) || 'overlay',
      });
    });
    st.activeIndicators = inds;
    if (layout.params && typeof layout.params === 'object') {
      st.indicatorParams = st.indicatorParams || {};
      Object.keys(layout.params).forEach((id) => {
        st.indicatorParams[id] = Object.assign({}, st.indicatorParams[id] || {}, layout.params[id]);
      });
      try {
        if (window.StudioVpvrOverlays && window.StudioVpvrOverlays.saveIndicatorParams) window.StudioVpvrOverlays.saveIndicatorParams();
      } catch (e) {}
    }
    if (typeof window.saveActiveIndicatorsToStorage === 'function') window.saveActiveIndicatorsToStorage();
    if (typeof window.renderActiveIndicatorsBar === 'function') window.renderActiveIndicatorsBar();
    if (layout.scaleMode && typeof window.setStudioScaleMode === 'function' && layout.scaleMode !== st.scaleMode) window.setStudioScaleMode(layout.scaleMode);
    if (layout.barInterval && typeof window.setStudioBarInterval === 'function' && typeof window.getStudioBarInterval === 'function'
        && layout.barInterval !== window.getStudioBarInterval()) {
      window.setStudioBarInterval(layout.barInterval);
    }
    if (layout.chartType && typeof window.setStudioChartType === 'function') window.setStudioChartType(layout.chartType);
    else if (typeof window.triggerStudioReRender === 'function') window.triggerStudioReRender();
    toast(`Layout loaded: ${layout.name}`);
  }

  // ---------------------------------------------------------------------------
  // Menu
  // ---------------------------------------------------------------------------
  function closeMenu() {
    const m = document.getElementById('studio-layouts-menu');
    if (m) m.remove();
  }

  function openMenu(anchor) {
    closeMenu();
    const menu = document.createElement('div');
    menu.id = 'studio-layouts-menu';
    menu.className = 'studio-ind-settings-popover studio-layouts-menu';
    const r = anchor.getBoundingClientRect();
    menu.style.top = `${Math.min(window.innerHeight - 360, r.bottom + 6)}px`;
    menu.style.left = `${Math.max(8, Math.min(window.innerWidth - 300, r.left))}px`;

    const saved = loadLayouts();
    menu.innerHTML = `
      <div class="ind-settings-head"><span class="ind-settings-title">▦ Chart Layouts</span>
        <button type="button" class="ind-settings-close" data-act="close" title="Close">✕</button></div>
      <div class="ind-settings-body">
        <div class="layouts-save-row">
          <input type="text" class="ind-settings-input layouts-name-input" maxlength="60" placeholder="Name this layout" id="studio-layout-name">
          <button type="button" class="ind-settings-btn ind-settings-btn-primary" data-act="save">Save</button>
        </div>
        <div class="layouts-section-title">My layouts</div>
        ${saved.length ? saved.map((l, i) => `
          <div class="layouts-row">
            <button type="button" class="layouts-load" data-act="load" data-idx="${i}" title="Load this layout">${esc(l.name)}
              <span class="layouts-sub">${l.indicators.length} indicator${l.indicators.length === 1 ? '' : 's'} · ${esc(l.chartType || 'candlestick')}</span></button>
            <button type="button" class="layouts-del" data-act="del" data-idx="${i}" title="Delete this layout">✕</button>
          </div>`).join('') : '<div class="layouts-empty">No saved layouts yet. Set up the chart, name it and press Save.</div>'}
        <div class="layouts-section-title">Ready-made</div>
        ${PRESETS.map((l, i) => `
          <div class="layouts-row">
            <button type="button" class="layouts-load" data-act="preset" data-idx="${i}">${esc(l.name)}</button>
          </div>`).join('')}
      </div>`;
    document.body.appendChild(menu);

    const nameInput = menu.querySelector('#studio-layout-name');
    const doSave = () => {
      const name = (nameInput.value || '').trim();
      if (!name) {
        nameInput.focus();
        toast('Type a name for the layout first', 'info');
        return;
      }
      const list = loadLayouts().filter((l) => l.name !== name);
      list.unshift(captureLayout(name));
      storeLayouts(list.slice(0, 40));
      toast(`Layout saved: ${name}`);
      openMenu(anchor);
    };
    nameInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') doSave();
      e.stopPropagation();
    });
    menu.addEventListener('click', (e) => {
      e.stopPropagation();
      const btn = e.target.closest('[data-act]');
      if (!btn) return;
      const act = btn.getAttribute('data-act');
      const idx = Number(btn.getAttribute('data-idx'));
      if (act === 'close') closeMenu();
      else if (act === 'save') doSave();
      else if (act === 'load') { applyLayout(loadLayouts()[idx]); closeMenu(); }
      else if (act === 'preset') { applyLayout(PRESETS[idx]); closeMenu(); }
      else if (act === 'del') {
        const list = loadLayouts();
        const gone = list.splice(idx, 1)[0];
        storeLayouts(list);
        if (gone) toast(`Layout deleted: ${gone.name}`, 'info');
        openMenu(anchor);
      }
    });
  }

  function injectButton() {
    if (document.getElementById('btn-studio-layouts')) return;
    const fx = document.getElementById('btn-open-indicator-modal');
    if (!fx || !fx.parentNode) return;
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.id = 'btn-studio-layouts';
    btn.className = 'btn-fx-indicators btn-studio-layouts';
    btn.title = 'Chart layouts: save the indicators, their settings and the chart type under a name, and load them on any asset';
    btn.innerHTML = '<span class="fx-icon">▦</span><span class="fx-text">Layouts</span>';
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      if (document.getElementById('studio-layouts-menu')) closeMenu();
      else openMenu(btn);
    });
    fx.parentNode.insertBefore(btn, fx.nextSibling);
  }

  function setup() {
    injectButton();
    document.addEventListener('click', (e) => {
      if (!e.target.closest || !e.target.closest('#studio-layouts-menu')) closeMenu();
    });
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') closeMenu();
    });
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', setup);
  else setup();

  window.StudioLayouts = { PRESETS, loadLayouts, captureLayout, applyLayout, openMenu, closeMenu };
})(window, document);
