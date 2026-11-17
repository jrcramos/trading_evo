// =========================================================================
// OmniKNN Hub Pro Tools:
// 1. Position, Margin & Liquidation Calculator (#modal-pos-calculator)
// 2. Custom Price Alerts Manager & Live 30s Monitor (#modal-price-alerts)
// 3. Cross-Asset Correlation & Regime Heatmap (#pb-correlation-card)
// =========================================================================

(function (window, document) {
  'use strict';

  const DEFAULT_ASSET_IDS = [
    'BTC', 'SP500', 'GOLD', 'JPY_USD', 'ETH', 'NVDA', 'GOOGL',
    'BRK_B', 'WTOIL', 'US10Y', 'EUR_USD', 'COPPER', 'NIKKEI', 'NASDAQ'
  ];

  let _proToolsInitialized = false;
  let _alertsCache = [];
  let _alertsTimer = null;
  const _toastedAlertIds = new Set();
  let _corrWindow = 90;
  let _corrLastLoadedAt = 0;

  function _esc(str) {
    if (typeof window.escapeHtml === 'function') return window.escapeHtml(str);
    if (str === null || str === undefined) return '';
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#039;');
  }

  function _toast(msg, type) {
    if (typeof window.showToast === 'function') {
      window.showToast(msg, type || 'success');
    }
  }

  function _fmtPrice(v) {
    const x = Number(v);
    if (!Number.isFinite(x) || x <= 0) return '--';
    if (typeof window.fmtPriceLevel === 'function') return window.fmtPriceLevel(x);
    const dec = Math.max(2, 5 - Math.floor(Math.log10(x)));
    return '$' + x.toLocaleString(undefined, { minimumFractionDigits: dec, maximumFractionDigits: dec });
  }

  function _fmtUsd(v, signed) {
    const x = Number(v);
    if (!Number.isFinite(x)) return '--';
    const absStr = Math.abs(x).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
    if (signed) {
      return `${x >= 0 ? '+' : '-'}$${absStr}`;
    }
    return `${x < 0 ? '-' : ''}$${absStr}`;
  }

  function _getAssetList() {
    const assets = (window.HubState && Array.isArray(window.HubState.assets) && window.HubState.assets.length)
      ? window.HubState.assets
      : DEFAULT_ASSET_IDS.map(id => ({ id: id, name: id, default_leverage: 2 }));
    return assets;
  }

  function _getCurrentAssetPrice(assetId) {
    const clean = String(assetId || '').trim().toUpperCase();
    if (!clean) return null;
    const assets = (window.HubState && Array.isArray(window.HubState.assets)) ? window.HubState.assets : [];
    const found = assets.find(a => String(a.id || '').toUpperCase() === clean);
    if (found && found.market && Number(found.market.current_price) > 0) {
      return Number(found.market.current_price);
    }
    const sig = window.HubState && window.HubState.signalsCache ? window.HubState.signalsCache[clean] : null;
    if (sig && Number(sig.entry_price) > 0) {
      return Number(sig.entry_price);
    }
    return null;
  }

  async function _authFetch(url, options) {
    let res = await fetch(url, options);
    if (res.status === 401 && typeof window.initAuth === 'function') {
      try {
        await window.initAuth();
        res = await fetch(url, options);
      } catch (e) {}
    }
    return res;
  }

  // -------------------------------------------------------------------------
  // Injected CSS
  // -------------------------------------------------------------------------
  function ensureProToolsStyles() {
    if (document.getElementById('hub-pro-tools-styles')) return;
    const style = document.createElement('style');
    style.id = 'hub-pro-tools-styles';
    style.textContent = `
      .pro-header-btn {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        position: relative;
      }
      .alerts-count-badge {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        min-width: 18px;
        height: 18px;
        padding: 0 5px;
        border-radius: 999px;
        font-size: 10px;
        font-weight: 700;
        font-family: var(--font-mono, monospace);
        background: rgba(56, 189, 248, 0.2);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.4);
      }
      .alerts-count-badge.has-triggered {
        background: rgba(0, 230, 118, 0.22);
        color: var(--emerald, #00E676);
        border-color: rgba(0, 230, 118, 0.5);
        animation: pulseGlowAlert 1.8s infinite;
      }
      @keyframes pulseGlowAlert {
        0%, 100% { box-shadow: 0 0 0 0 rgba(0, 230, 118, 0.35); }
        50% { box-shadow: 0 0 0 5px rgba(0, 230, 118, 0); }
      }
      #modal-pos-calculator,
      #modal-price-alerts {
        z-index: 9995;
      }
      .pro-calc-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 12px;
      }
      .pro-calc-side-pills {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 6px;
      }
      .pro-side-btn {
        padding: 8px 10px;
        border-radius: 8px;
        border: 1px solid rgba(255, 255, 255, 0.12);
        background: rgba(255, 255, 255, 0.04);
        color: var(--text-muted, #94A3B8);
        font-weight: 700;
        cursor: pointer;
        transition: all 0.15s ease;
      }
      .pro-side-btn.active-long {
        background: rgba(0, 230, 118, 0.16);
        border-color: var(--emerald, #00E676);
        color: var(--emerald, #00E676);
      }
      .pro-side-btn.active-short {
        background: rgba(255, 23, 68, 0.16);
        border-color: var(--crimson, #FF1744);
        color: var(--crimson, #FF1744);
      }
      .pro-lev-row {
        display: flex;
        align-items: center;
        gap: 10px;
      }
      .pro-lev-row input[type="range"] {
        flex: 1;
        accent-color: #38bdf8;
      }
      .pro-calc-outputs {
        margin-top: 16px;
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 10px;
      }
      .pro-calc-kpi {
        background: rgba(15, 23, 42, 0.6);
        border: 1px solid var(--slate-border, rgba(255, 255, 255, 0.08));
        border-radius: 10px;
        padding: 10px 12px;
      }
      .pro-calc-kpi .kpi-lbl {
        display: block;
        font-size: 10.5px;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: var(--text-muted, #94A3B8);
        margin-bottom: 4px;
      }
      .pro-calc-kpi .kpi-val {
        font-family: var(--font-mono, monospace);
        font-size: 14px;
        font-weight: 700;
        color: var(--text-main, #F8FAFC);
      }
      .pro-calc-warning {
        margin-top: 12px;
        padding: 9px 12px;
        border-radius: 8px;
        background: rgba(245, 158, 11, 0.12);
        border: 1px solid rgba(245, 158, 11, 0.4);
        color: #fbbf24;
        font-size: 12px;
        display: none;
      }
      .pro-alerts-form-grid {
        display: grid;
        grid-template-columns: 1fr 1fr 1fr;
        gap: 10px;
        margin-bottom: 10px;
      }
      .pro-alerts-list {
        margin-top: 14px;
        display: flex;
        flex-direction: column;
        gap: 8px;
        max-height: 320px;
        overflow-y: auto;
      }
      .pro-alert-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
        padding: 10px 12px;
        border-radius: 10px;
        background: rgba(15, 23, 42, 0.55);
        border: 1px solid rgba(255, 255, 255, 0.08);
      }
      .pro-alert-row.is-triggered {
        border-color: rgba(0, 230, 118, 0.5);
        background: rgba(0, 230, 118, 0.08);
      }
      .pro-alert-main {
        display: flex;
        flex-direction: column;
        gap: 3px;
        min-width: 0;
      }
      .pro-alert-top {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 6px;
        font-size: 13px;
      }
      .pro-alert-sub {
        font-size: 11.5px;
        color: var(--text-muted, #94A3B8);
        font-family: var(--font-mono, monospace);
      }
      .corr-heatmap-wrap {
        overflow-x: auto;
        margin-top: 10px;
      }
      .corr-heatmap-table {
        width: 100%;
        border-collapse: collapse;
        font-family: var(--font-mono, monospace);
        font-size: 11.5px;
        text-align: center;
      }
      .corr-heatmap-table th,
      .corr-heatmap-table td {
        padding: 7px 6px;
        border: 1px solid rgba(255, 255, 255, 0.07);
        white-space: nowrap;
      }
      .corr-heatmap-table th {
        background: rgba(255, 255, 255, 0.04);
        color: var(--text-muted, #94A3B8);
        font-weight: 700;
        font-size: 10.5px;
      }
      .corr-heatmap-table th.corr-row-head {
        text-align: left;
        padding-left: 10px;
        color: var(--text-main, #F8FAFC);
        position: sticky;
        left: 0;
        background: var(--bg-panel, #0E131F);
        z-index: 2;
      }
      .corr-regimes-grid {
        margin-top: 14px;
        display: grid;
        grid-template-columns: repeat(auto-fill, minmax(175px, 1fr));
        gap: 8px;
      }
      .corr-regime-chip {
        padding: 8px 10px;
        border-radius: 8px;
        background: rgba(15, 23, 42, 0.5);
        border: 1px solid rgba(255, 255, 255, 0.08);
        font-size: 11.5px;
      }
      .corr-regime-chip .rc-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-weight: 700;
        margin-bottom: 3px;
      }
      .corr-regime-chip .rc-sub {
        font-family: var(--font-mono, monospace);
        font-size: 11px;
        color: var(--text-muted, #94A3B8);
        display: flex;
        justify-content: space-between;
        gap: 6px;
      }
      @media (max-width: 720px) {
        .pro-calc-grid,
        .pro-calc-outputs,
        .pro-alerts-form-grid {
          grid-template-columns: 1fr;
        }
      }
      html[data-theme="studio-white"] .pro-calc-kpi,
      html[data-theme="studio-white"] .pro-alert-row,
      html[data-theme="studio-white"] .corr-regime-chip {
        background: #F8FAFC;
        border-color: #CBD5E1;
      }
      html[data-theme="studio-white"] .pro-calc-kpi .kpi-val,
      html[data-theme="studio-white"] .corr-heatmap-table th.corr-row-head {
        color: #0F172A;
        background: #FFFFFF;
      }
      html[data-theme="studio-white"] .corr-heatmap-table th,
      html[data-theme="studio-white"] .corr-heatmap-table td {
        border-color: #E2E8F0;
      }
    `;
    document.head.appendChild(style);
  }

  // -------------------------------------------------------------------------
  // Header Buttons Injection
  // -------------------------------------------------------------------------
  function injectHeaderButtons() {
    const actions =
      document.querySelector('.hub-header .header-actions') ||
      document.querySelector('.hub-header .header-controls');
    if (!actions) return;

    const anchor = document.getElementById('btn-open-guide-header');

    if (!document.getElementById('btn-open-pos-calc')) {
      const calcBtn = document.createElement('button');
      calcBtn.type = 'button';
      calcBtn.id = 'btn-open-pos-calc';
      calcBtn.className = 'btn btn-outline pro-header-btn';
      calcBtn.title = 'Open Position, Margin & Liquidation Calculator';
      calcBtn.innerHTML = '<span class="btn-icon">🧮</span> Calc';
      calcBtn.addEventListener('click', () => openPositionCalculatorModal());
      if (anchor && anchor.parentNode === actions) {
        actions.insertBefore(calcBtn, anchor);
      } else {
        actions.appendChild(calcBtn);
      }
    }

    if (!document.getElementById('btn-open-price-alerts')) {
      const alertBtn = document.createElement('button');
      alertBtn.type = 'button';
      alertBtn.id = 'btn-open-price-alerts';
      alertBtn.className = 'btn btn-outline pro-header-btn';
      alertBtn.title = 'Manage Custom Price Alerts';
      alertBtn.innerHTML = '<span class="btn-icon">🔔</span> Alerts <span id="alerts-header-badge" class="alerts-count-badge" style="display:none;">0</span>';
      alertBtn.addEventListener('click', () => openPriceAlertsModal());
      if (anchor && anchor.parentNode === actions) {
        actions.insertBefore(alertBtn, anchor);
      } else {
        actions.appendChild(alertBtn);
      }
    }
  }

  // -------------------------------------------------------------------------
  // 1. Position, Margin & Liquidation Calculator Modal
  // -------------------------------------------------------------------------
  function populateCalcAssets() {
    const sel = document.getElementById('calc-asset');
    if (!sel) return;
    const assets = _getAssetList();
    const prev = sel.value || (window.HubState && window.HubState.selectedAsset) || 'BTC';
    sel.innerHTML = '';
    assets.forEach(a => {
      const opt = new Option(`${a.id}${a.name && a.name !== a.id ? ' • ' + a.name : ''}`, a.id);
      sel.appendChild(opt);
    });
    if (assets.some(a => a.id === prev)) {
      sel.value = prev;
    } else if (assets.length) {
      sel.value = assets[0].id;
    }
  }

  function syncCalcSideUI() {
    const sideSel = document.getElementById('calc-side');
    const btnLong = document.getElementById('btn-calc-side-long');
    const btnShort = document.getElementById('btn-calc-side-short');
    if (!sideSel) return;
    const isShort = String(sideSel.value).toUpperCase() === 'SHORT';
    if (btnLong) btnLong.className = `pro-side-btn ${!isShort ? 'active-long' : ''}`;
    if (btnShort) btnShort.className = `pro-side-btn ${isShort ? 'active-short' : ''}`;
  }

  function recalculatePositionOutputs() {
    const capital = parseFloat(document.getElementById('calc-capital')?.value);
    const side = String(document.getElementById('calc-side')?.value || 'LONG').toUpperCase();
    const entry = parseFloat(document.getElementById('calc-entry')?.value);
    const sl = parseFloat(document.getElementById('calc-sl')?.value);
    const tp = parseFloat(document.getElementById('calc-tp')?.value);
    const levRaw = parseFloat(document.getElementById('calc-leverage')?.value);
    const lev = Number.isFinite(levRaw) ? Math.min(50, Math.max(1, levRaw)) : 1;
    const sizingMode = document.getElementById('calc-sizing-mode')?.value || 'risk';
    const riskPctInput = parseFloat(document.getElementById('calc-risk-pct')?.value);
    const marginPctInput = parseFloat(document.getElementById('calc-margin-pct')?.value);

    const setVal = (id, text, cls) => {
      const el = document.getElementById(id);
      if (!el) return;
      el.textContent = text;
      if (cls !== undefined) el.className = `kpi-val ${cls}`;
    };

    const warnEl = document.getElementById('calc-warning-box');
    const warnings = [];

    if (!Number.isFinite(capital) || capital <= 0 || !Number.isFinite(entry) || entry <= 0) {
      setVal('calc-out-units', '--', '');
      setVal('calc-out-notional', '--', '');
      setVal('calc-out-margin', '--', '');
      setVal('calc-out-risk', '--', '');
      setVal('calc-out-reward', '--', '');
      setVal('calc-out-rr', '--', '');
      setVal('calc-out-liq', '--', '');
      if (warnEl) { warnEl.style.display = 'none'; warnEl.textContent = ''; }
      return;
    }

    const liqPrice = side === 'LONG' ? entry * (1 - 1 / lev) : entry * (1 + 1 / lev);
    const hasValidSl = Number.isFinite(sl) && sl > 0 && ((side === 'LONG' && sl < entry) || (side === 'SHORT' && sl > entry));
    const hasValidTp = Number.isFinite(tp) && tp > 0 && ((side === 'LONG' && tp > entry) || (side === 'SHORT' && tp < entry));

    if (Number.isFinite(sl) && sl > 0 && !hasValidSl) {
      warnings.push(side === 'LONG'
        ? 'Stop-Loss should be below Entry for a LONG position.'
        : 'Stop-Loss should be above Entry for a SHORT position.');
    }
    if (Number.isFinite(tp) && tp > 0 && !hasValidTp) {
      warnings.push(side === 'LONG'
        ? 'Take-Profit should be above Entry for a LONG position.'
        : 'Take-Profit should be below Entry for a SHORT position.');
    }

    let notional = 0;
    let marginReq = 0;
    let units = 0;

    if (sizingMode === 'risk' && hasValidSl) {
      const rPct = (Number.isFinite(riskPctInput) && riskPctInput > 0) ? riskPctInput : 2;
      const riskUsdTarget = capital * (rPct / 100);
      const slDistFrac = Math.abs(entry - sl) / entry;
      notional = slDistFrac > 0 ? riskUsdTarget / slDistFrac : capital * lev;
      marginReq = notional / lev;
      units = notional / entry;
    } else {
      const mPct = (Number.isFinite(marginPctInput) && marginPctInput > 0) ? marginPctInput : 100;
      marginReq = capital * (mPct / 100);
      notional = marginReq * lev;
      units = notional / entry;
    }

    const riskUsd = hasValidSl ? units * Math.abs(entry - sl) : null;
    const riskPctOfCap = riskUsd !== null ? (riskUsd / capital) * 100 : null;
    const rewardUsd = hasValidTp ? units * Math.abs(tp - entry) : null;
    const rewardPctOfCap = rewardUsd !== null ? (rewardUsd / capital) * 100 : null;
    const rr = (hasValidSl && hasValidTp) ? Math.abs(tp - entry) / Math.abs(entry - sl) : null;

    if (marginReq > capital + 1e-6) {
      warnings.push(`Margin Required (${_fmtUsd(marginReq)}) exceeds Capital (${_fmtUsd(capital)}) at ${lev}x leverage.`);
    }
    if (hasValidSl && lev > 1) {
      if ((side === 'LONG' && sl <= liqPrice) || (side === 'SHORT' && sl >= liqPrice)) {
        warnings.push(`Stop-Loss (${_fmtPrice(sl)}) is beyond Estimated Isolated Liquidation (${_fmtPrice(liqPrice)})!`);
      }
    }

    const unitsStr = units >= 100
      ? units.toLocaleString(undefined, { maximumFractionDigits: 2 })
      : units >= 1
        ? units.toLocaleString(undefined, { maximumFractionDigits: 4 })
        : units.toFixed(6);

    setVal('calc-out-units', unitsStr, '');
    setVal('calc-out-notional', _fmtUsd(notional), '');
    setVal('calc-out-margin', _fmtUsd(marginReq), marginReq > capital ? 'text-amber' : '');
    setVal(
      'calc-out-risk',
      riskUsd !== null ? `-${_fmtUsd(riskUsd)} (-${riskPctOfCap.toFixed(2)}%)` : '--',
      riskUsd !== null ? 'text-rose' : ''
    );
    setVal(
      'calc-out-reward',
      rewardUsd !== null ? `+${_fmtUsd(rewardUsd)} (+${rewardPctOfCap.toFixed(2)}%)` : '--',
      rewardUsd !== null ? 'text-emerald' : ''
    );
    setVal(
      'calc-out-rr',
      rr !== null ? `1 : ${rr.toFixed(2)}` : '--',
      rr !== null ? (rr >= 1.5 ? 'text-emerald' : rr >= 1.0 ? 'text-amber' : 'text-rose') : ''
    );
    setVal('calc-out-liq', _fmtPrice(liqPrice), 'text-amber');

    if (warnEl) {
      if (warnings.length) {
        warnEl.textContent = '⚠ ' + warnings.join(' ');
        warnEl.style.display = 'block';
      } else {
        warnEl.textContent = '';
        warnEl.style.display = 'none';
      }
    }
  }

  async function loadActiveSignalIntoCalculator() {
    const assetSel = document.getElementById('calc-asset');
    const assetId = (assetSel && assetSel.value) || (window.HubState && window.HubState.selectedAsset) || 'BTC';
    let sig = (window.HubState && window.HubState.signalsCache) ? window.HubState.signalsCache[assetId] : null;
    if (!sig) {
      try {
        const res = await fetch(`/api/assets/${encodeURIComponent(assetId)}/signal`);
        if (res.ok) {
          const data = await res.json();
          sig = data.last_signal || null;
          if (sig && window.HubState && window.HubState.signalsCache) {
            window.HubState.signalsCache[assetId] = sig;
          }
        }
      } catch (e) {}
    }

    if (!sig) {
      _toast(`No cached signal found for ${assetId}`, 'error');
      return;
    }

    const dir = String(sig.direction || '').toUpperCase();
    const rawDir = String(sig.raw_matlab_direction || '').toUpperCase();
    const effectiveSide = (dir === 'LONG' || dir === 'SHORT') ? dir : ((rawDir === 'LONG' || rawDir === 'SHORT') ? rawDir : 'LONG');
    const sideSel = document.getElementById('calc-side');
    if (sideSel) sideSel.value = effectiveSide;
    syncCalcSideUI();

    const entryEl = document.getElementById('calc-entry');
    const slEl = document.getElementById('calc-sl');
    const tpEl = document.getElementById('calc-tp');
    const levRange = document.getElementById('calc-leverage');
    const levInput = document.getElementById('calc-leverage-input');

    if (entryEl && Number(sig.entry_price) > 0) entryEl.value = Number(sig.entry_price);
    if (tpEl) tpEl.value = Number(sig.take_profit) > 0 ? Number(sig.take_profit) : '';
    if (slEl) slEl.value = Number(sig.stop_loss) > 0 ? Number(sig.stop_loss) : '';

    const sigLev = Number(
      (sig.position_size && sig.position_size.leverage) ||
      (sig.kelly_sizing && sig.kelly_sizing.effective_leverage) ||
      2
    );
    const clampedLev = Math.min(50, Math.max(1, Math.round(sigLev)));
    if (levRange) levRange.value = clampedLev;
    if (levInput) levInput.value = clampedLev;

    recalculatePositionOutputs();
    if (dir === 'ABSTAIN') {
      _toast(`${assetId} signal is currently ABSTAIN — loaded reference levels`, 'info');
    } else {
      _toast(`Loaded ${assetId} ${dir} signal into calculator`);
    }
  }

  function ensurePositionCalculatorModal() {
    ensureProToolsStyles();
    let modal = document.getElementById('modal-pos-calculator');
    if (modal) return modal;

    modal = document.createElement('div');
    modal.id = 'modal-pos-calculator';
    modal.className = 'modal-overlay';
    modal.innerHTML = `
      <div class="modal-card modal-lg">
        <div class="modal-header">
          <div>
            <h3>Position, Margin &amp; Liquidation Calculator</h3>
            <span class="text-muted" style="font-size:12px;">Live sizing, isolated liquidation estimate &amp; risk/reward check</span>
          </div>
          <button type="button" class="modal-close" id="btn-close-pos-calc" aria-label="Close">&times;</button>
        </div>
        <div class="modal-body">
          <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:12px;">
            <div style="display:flex; align-items:center; gap:8px;">
              <label for="calc-sizing-mode" style="font-size:12px; color:var(--text-muted);">Sizing Mode:</label>
              <select id="calc-sizing-mode" class="select-input" style="padding:4px 8px; font-size:12px;">
                <option value="risk" selected>By Risk % at Stop-Loss</option>
                <option value="margin">By Capital Margin %</option>
              </select>
              <span id="calc-risk-wrap" style="display:inline-flex; align-items:center; gap:4px; font-size:12px;">
                Risk %:
                <input type="number" id="calc-risk-pct" class="text-input" value="2" min="0.1" max="100" step="0.25" style="width:70px; padding:4px 6px;">
              </span>
              <span id="calc-margin-wrap" style="display:none; align-items:center; gap:4px; font-size:12px;">
                Margin %:
                <input type="number" id="calc-margin-pct" class="text-input" value="100" min="1" max="100" step="5" style="width:74px; padding:4px 6px;">
              </span>
            </div>
            <button type="button" id="btn-calc-load-signal" class="btn btn-secondary btn-sm">🎯 Load Active Signal</button>
          </div>

          <div class="pro-calc-grid">
            <div class="form-group">
              <label for="calc-capital">Account Capital ($)</label>
              <input type="number" id="calc-capital" class="text-input" min="1" step="any" value="1000">
            </div>
            <div class="form-group">
              <label for="calc-asset">Asset</label>
              <select id="calc-asset" class="select-input"></select>
            </div>
            <div class="form-group">
              <label for="calc-side">Side (LONG / SHORT)</label>
              <select id="calc-side" class="select-input" style="display:none;">
                <option value="LONG">LONG</option>
                <option value="SHORT">SHORT</option>
              </select>
              <div class="pro-calc-side-pills">
                <button type="button" id="btn-calc-side-long" class="pro-side-btn active-long">LONG ▲</button>
                <button type="button" id="btn-calc-side-short" class="pro-side-btn">SHORT ▼</button>
              </div>
            </div>
            <div class="form-group">
              <label for="calc-leverage">Leverage (1x – 50x)</label>
              <div class="pro-lev-row">
                <input type="range" id="calc-leverage" min="1" max="50" step="1" value="5">
                <input type="number" id="calc-leverage-input" class="text-input" min="1" max="50" step="1" value="5" style="width:68px; padding:5px 8px;">
              </div>
            </div>
            <div class="form-group">
              <label for="calc-entry">Entry Price ($)</label>
              <input type="number" id="calc-entry" class="text-input" min="0" step="any" placeholder="0.00">
            </div>
            <div class="form-group">
              <label for="calc-sl">Stop-Loss ($)</label>
              <input type="number" id="calc-sl" class="text-input" min="0" step="any" placeholder="Optional">
            </div>
            <div class="form-group">
              <label for="calc-tp">Take-Profit ($)</label>
              <input type="number" id="calc-tp" class="text-input" min="0" step="any" placeholder="Optional">
            </div>
          </div>

          <div class="pro-calc-outputs">
            <div class="pro-calc-kpi">
              <span class="kpi-lbl">Units / Contracts</span>
              <span class="kpi-val" id="calc-out-units">--</span>
            </div>
            <div class="pro-calc-kpi">
              <span class="kpi-lbl">Notional ($)</span>
              <span class="kpi-val" id="calc-out-notional">--</span>
            </div>
            <div class="pro-calc-kpi">
              <span class="kpi-lbl">Margin Required ($)</span>
              <span class="kpi-val" id="calc-out-margin">--</span>
            </div>
            <div class="pro-calc-kpi">
              <span class="kpi-lbl">Est. Isolated Liq.</span>
              <span class="kpi-val text-amber" id="calc-out-liq">--</span>
            </div>
            <div class="pro-calc-kpi">
              <span class="kpi-lbl">Risk at SL ($ &amp; %)</span>
              <span class="kpi-val text-rose" id="calc-out-risk">--</span>
            </div>
            <div class="pro-calc-kpi">
              <span class="kpi-lbl">Reward at TP</span>
              <span class="kpi-val text-emerald" id="calc-out-reward">--</span>
            </div>
            <div class="pro-calc-kpi">
              <span class="kpi-lbl">R:R Ratio</span>
              <span class="kpi-val" id="calc-out-rr">--</span>
            </div>
          </div>
          <div id="calc-warning-box" class="pro-calc-warning"></div>
        </div>
        <div class="modal-footer">
          <button type="button" class="btn btn-primary" id="btn-close-pos-calc-footer">Close</button>
        </div>
      </div>
    `;
    document.body.appendChild(modal);

    populateCalcAssets();

    const closeCalc = () => modal.classList.remove('active');
    document.getElementById('btn-close-pos-calc').addEventListener('click', closeCalc);
    document.getElementById('btn-close-pos-calc-footer').addEventListener('click', closeCalc);
    modal.addEventListener('click', (e) => {
      if (e.target === modal) closeCalc();
    });
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && modal.classList.contains('active')) closeCalc();
    });

    const sideSel = document.getElementById('calc-side');
    document.getElementById('btn-calc-side-long').addEventListener('click', () => {
      sideSel.value = 'LONG';
      syncCalcSideUI();
      recalculatePositionOutputs();
    });
    document.getElementById('btn-calc-side-short').addEventListener('click', () => {
      sideSel.value = 'SHORT';
      syncCalcSideUI();
      recalculatePositionOutputs();
    });

    const levRange = document.getElementById('calc-leverage');
    const levNum = document.getElementById('calc-leverage-input');
    levRange.addEventListener('input', () => {
      levNum.value = levRange.value;
      recalculatePositionOutputs();
    });
    levNum.addEventListener('input', () => {
      const v = Math.min(50, Math.max(1, parseFloat(levNum.value) || 1));
      levRange.value = v;
      recalculatePositionOutputs();
    });

    const modeSel = document.getElementById('calc-sizing-mode');
    modeSel.addEventListener('change', () => {
      const isRisk = modeSel.value === 'risk';
      document.getElementById('calc-risk-wrap').style.display = isRisk ? 'inline-flex' : 'none';
      document.getElementById('calc-margin-wrap').style.display = isRisk ? 'none' : 'inline-flex';
      recalculatePositionOutputs();
    });

    document.getElementById('calc-asset').addEventListener('change', (e) => {
      const aid = e.target.value;
      const assetObj = _getAssetList().find(a => String(a.id) === String(aid));
      if (assetObj && assetObj.default_leverage) {
        const l = Math.min(50, Math.max(1, Number(assetObj.default_leverage)));
        levRange.value = l;
        levNum.value = l;
      }
      const p = _getCurrentAssetPrice(aid);
      if (p) {
        document.getElementById('calc-entry').value = p;
      }
      recalculatePositionOutputs();
    });

    ['calc-capital', 'calc-entry', 'calc-sl', 'calc-tp', 'calc-risk-pct', 'calc-margin-pct'].forEach(id => {
      const el = document.getElementById(id);
      if (el) el.addEventListener('input', recalculatePositionOutputs);
    });

    document.getElementById('btn-calc-load-signal').addEventListener('click', loadActiveSignalIntoCalculator);
    return modal;
  }

  function openPositionCalculatorModal(presetAssetId) {
    const modal = ensurePositionCalculatorModal();
    populateCalcAssets();
    const assetSel = document.getElementById('calc-asset');
    const targetAsset = presetAssetId || (window.HubState && window.HubState.selectedAsset) || 'BTC';
    if (assetSel && [...assetSel.options].some(o => o.value === targetAsset)) {
      assetSel.value = targetAsset;
    }

    const capEl = document.getElementById('calc-capital');
    const settingsCap = window.HubState && window.HubState.settings && Number(window.HubState.settings.capital);
    if (capEl && settingsCap > 0 && (!capEl.value || capEl.value === '1000')) {
      capEl.value = settingsCap;
    }

    const riskEl = document.getElementById('calc-risk-pct');
    const settingsRisk = window.HubState && window.HubState.settings && Number(window.HubState.settings.risk_per_trade_pct);
    if (riskEl && settingsRisk > 0 && !riskEl.dataset.userEdited) {
      riskEl.value = settingsRisk;
    }

    const entryEl = document.getElementById('calc-entry');
    if (entryEl && !entryEl.value) {
      const liveP = _getCurrentAssetPrice(assetSel ? assetSel.value : targetAsset);
      if (liveP) entryEl.value = liveP;
    }

    syncCalcSideUI();
    recalculatePositionOutputs();
    modal.classList.add('active');
  }

  // -------------------------------------------------------------------------
  // 2. Price Alerts Manager Modal & 30s Live Check
  // -------------------------------------------------------------------------
  function populateAlertAssets() {
    const sel = document.getElementById('alert-asset-select');
    if (!sel) return;
    const prev = sel.value;
    const assets = _getAssetList();
    sel.innerHTML = '';
    assets.forEach(a => {
      sel.appendChild(new Option(`${a.id}${a.name && a.name !== a.id ? ' • ' + a.name : ''}`, a.id));
    });
    if (prev && assets.some(a => a.id === prev)) {
      sel.value = prev;
    }
  }

  function updateAlertCurrentPriceHint() {
    const hint = document.getElementById('alert-current-price-hint');
    const sel = document.getElementById('alert-asset-select');
    if (!hint || !sel) return;
    const p = _getCurrentAssetPrice(sel.value);
    hint.textContent = p ? `Current ${sel.value}: ${_fmtPrice(p)}` : `Current ${sel.value}: --`;
  }

  function updateHeaderAlertsBadge(alerts) {
    const badge = document.getElementById('alerts-header-badge');
    if (!badge) return;
    const list = Array.isArray(alerts) ? alerts : _alertsCache;
    const total = list.length;
    const triggered = list.filter(a => a.triggered).length;
    if (total === 0) {
      badge.style.display = 'none';
      badge.classList.remove('has-triggered');
      return;
    }
    badge.style.display = 'inline-flex';
    badge.textContent = triggered > 0 ? `${triggered}/${total}` : String(total);
    badge.classList.toggle('has-triggered', triggered > 0);
  }

  function renderPriceAlertsList(alerts) {
    const container = document.getElementById('price-alerts-list');
    if (!container) return;
    const list = Array.isArray(alerts) ? alerts : [];
    if (!list.length) {
      container.innerHTML = '<div style="text-align:center; padding:20px; color:var(--text-muted); font-size:13px;">No custom price alerts configured yet.</div>';
      return;
    }

    container.innerHTML = list.map(a => {
      const trig = Boolean(a.triggered);
      const condIcon = a.condition === 'above' ? '▲ ABOVE' : '▼ BELOW';
      const condCls = a.condition === 'above' ? 'badge-emerald' : 'badge-rose';
      const statusBadge = trig
        ? '<span class="badge badge-emerald">🔔 TRIGGERED</span>'
        : '<span class="badge badge-neutral">⏳ Watching</span>';
      const distStr = (a.distance_pct !== null && a.distance_pct !== undefined && Number.isFinite(Number(a.distance_pct)))
        ? `${Number(a.distance_pct) >= 0 ? '+' : ''}${Number(a.distance_pct).toFixed(2)}%`
        : '--';
      const currStr = a.current_price ? _fmtPrice(a.current_price) : '--';
      const noteHtml = a.note ? `<span>• ${_esc(a.note)}</span>` : '';
      const discordHtml = a.notify_discord ? '<span class="badge badge-indigo">Discord</span>' : '';
      const srcHtml = a.source && a.source !== 'manual' ? `<span class="badge badge-neutral">${_esc(a.source)}</span>` : '';

      return `
        <div class="pro-alert-row ${trig ? 'is-triggered' : ''}" data-alert-id="${_esc(a.id)}">
          <div class="pro-alert-main">
            <div class="pro-alert-top">
              <strong>${_esc(a.asset_id)}</strong>
              <span class="badge ${condCls}">${condIcon}</span>
              <strong>${_fmtPrice(a.target_price)}</strong>
              ${statusBadge}
              ${discordHtml}
              ${srcHtml}
            </div>
            <div class="pro-alert-sub">
              Now: ${currStr} | Distance: ${distStr} ${noteHtml}
            </div>
          </div>
          <button type="button" class="btn btn-outline btn-xs btn-delete-price-alert" data-alert-id="${_esc(a.id)}" title="Delete alert" style="color:var(--crimson,#FF1744); border-color:rgba(255,23,68,0.35);">🗑</button>
        </div>
      `;
    }).join('');

    container.querySelectorAll('.btn-delete-price-alert').forEach(btn => {
      btn.addEventListener('click', async () => {
        const id = btn.getAttribute('data-alert-id');
        if (!id) return;
        btn.disabled = true;
        try {
          const res = await _authFetch(`/api/alerts/${encodeURIComponent(id)}`, { method: 'DELETE' });
          const data = await res.json().catch(() => ({}));
          if (!res.ok || !data.success) {
            throw new Error(data.detail || `HTTP ${res.status}`);
          }
          _toastedAlertIds.delete(id);
          _toast('Price alert deleted');
          await refreshPriceAlerts(false);
        } catch (err) {
          _toast(`Delete failed: ${err.message}`, 'error');
          btn.disabled = false;
        }
      });
    });
  }

  async function refreshPriceAlerts(fireToasts) {
    try {
      const res = await fetch('/api/alerts');
      if (!res.ok) return;
      const data = await res.json();
      const alerts = Array.isArray(data.alerts) ? data.alerts : [];
      _alertsCache = alerts;
      updateHeaderAlertsBadge(alerts);

      const modal = document.getElementById('modal-price-alerts');
      if (modal && modal.classList.contains('active')) {
        renderPriceAlertsList(alerts);
      }

      if (fireToasts) {
        alerts.forEach(a => {
          if (a.triggered && !_toastedAlertIds.has(a.id)) {
            _toastedAlertIds.add(a.id);
            const dirTxt = a.condition === 'above' ? 'above' : 'below';
            _toast(
              `🔔 Alert Triggered: ${a.asset_id} ${dirTxt} ${_fmtPrice(a.target_price)} (Now ${_fmtPrice(a.current_price)})`,
              'success'
            );
          } else if (!a.triggered && _toastedAlertIds.has(a.id)) {
            _toastedAlertIds.delete(a.id);
          }
        });
      }
    } catch (err) {
      console.debug('Price alerts check skipped:', err);
    }
  }

  function ensurePriceAlertsModal() {
    ensureProToolsStyles();
    let modal = document.getElementById('modal-price-alerts');
    if (modal) return modal;

    modal = document.createElement('div');
    modal.id = 'modal-price-alerts';
    modal.className = 'modal-overlay';
    modal.innerHTML = `
      <div class="modal-card modal-lg">
        <div class="modal-header">
          <div>
            <h3>Custom Price Alerts Manager</h3>
            <span class="text-muted" style="font-size:12px;">Live threshold monitoring (checked every 30s) &amp; optional Discord notifications</span>
          </div>
          <button type="button" class="modal-close" id="btn-close-price-alerts" aria-label="Close">&times;</button>
        </div>
        <div class="modal-body">
          <form id="form-price-alert">
            <div class="pro-alerts-form-grid">
              <div class="form-group" style="margin-bottom:0;">
                <label for="alert-asset-select">Asset</label>
                <select id="alert-asset-select" class="select-input"></select>
              </div>
              <div class="form-group" style="margin-bottom:0;">
                <label for="alert-condition">Condition</label>
                <select id="alert-condition" class="select-input">
                  <option value="above">Crosses Above (≥)</option>
                  <option value="below">Crosses Below (≤)</option>
                </select>
              </div>
              <div class="form-group" style="margin-bottom:0;">
                <label for="alert-target-price">Target Price ($)</label>
                <input type="number" id="alert-target-price" class="text-input" step="any" min="0" required placeholder="0.00">
              </div>
            </div>
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:10px;">
              <span id="alert-current-price-hint" class="text-muted" style="font-size:12px; font-family:var(--font-mono);">Current: --</span>
              <span id="alert-source-pill" class="badge badge-neutral" style="display:none;">Source: manual</span>
            </div>
            <div style="display:flex; gap:10px; align-items:center; flex-wrap:wrap;">
              <input type="text" id="alert-note" class="text-input" placeholder="Optional note (e.g. Resistance breakout, Fib 0.618)" style="flex:1; min-width:200px;">
              <label style="display:inline-flex; align-items:center; gap:6px; font-size:12.5px; cursor:pointer; white-space:nowrap;">
                <input type="checkbox" id="alert-notify-discord"> Notify Discord
              </label>
              <input type="hidden" id="alert-source" value="manual">
              <button type="submit" id="btn-create-price-alert" class="btn btn-primary btn-sm">+ Add Alert</button>
            </div>
          </form>

          <div style="margin-top:16px; display:flex; justify-content:space-between; align-items:center;">
            <strong style="font-size:12.5px; text-transform:uppercase; letter-spacing:0.04em; color:var(--text-muted);">Configured Alerts</strong>
            <button type="button" id="btn-refresh-price-alerts" class="btn btn-outline btn-xs">↻ Refresh Live Prices</button>
          </div>
          <div id="price-alerts-list" class="pro-alerts-list">
            <div style="text-align:center; padding:18px; color:var(--text-muted);">Loading alerts...</div>
          </div>
        </div>
        <div class="modal-footer">
          <button type="button" class="btn btn-outline" id="btn-close-price-alerts-footer">Close</button>
        </div>
      </div>
    `;
    document.body.appendChild(modal);

    populateAlertAssets();

    const closeModal = () => modal.classList.remove('active');
    document.getElementById('btn-close-price-alerts').addEventListener('click', closeModal);
    document.getElementById('btn-close-price-alerts-footer').addEventListener('click', closeModal);
    modal.addEventListener('click', (e) => {
      if (e.target === modal) closeModal();
    });
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && modal.classList.contains('active')) closeModal();
    });

    document.getElementById('alert-asset-select').addEventListener('change', updateAlertCurrentPriceHint);
    document.getElementById('btn-refresh-price-alerts').addEventListener('click', () => refreshPriceAlerts(true));

    document.getElementById('form-price-alert').addEventListener('submit', async (e) => {
      e.preventDefault();
      const submitBtn = document.getElementById('btn-create-price-alert');
      const assetId = document.getElementById('alert-asset-select').value;
      const condition = document.getElementById('alert-condition').value;
      const targetPrice = parseFloat(document.getElementById('alert-target-price').value);
      const note = document.getElementById('alert-note').value.trim();
      const notifyDiscord = Boolean(document.getElementById('alert-notify-discord').checked);
      const source = document.getElementById('alert-source').value || 'manual';

      if (!Number.isFinite(targetPrice) || targetPrice <= 0) {
        _toast('Target price must be greater than 0', 'error');
        return;
      }

      if (submitBtn) submitBtn.disabled = true;
      try {
        const res = await _authFetch('/api/alerts', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            asset_id: assetId,
            target_price: targetPrice,
            condition: condition,
            note: note,
            notify_discord: notifyDiscord,
            source: source,
          }),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok || !data.success) {
          throw new Error(data.detail || `HTTP ${res.status}`);
        }
        document.getElementById('alert-note').value = '';
        document.getElementById('alert-source').value = 'manual';
        const srcPill = document.getElementById('alert-source-pill');
        if (srcPill) srcPill.style.display = 'none';
        _toast(`Price alert created for ${assetId}`);
        await refreshPriceAlerts(true);
      } catch (err) {
        _toast(`Failed to create alert: ${err.message}`, 'error');
      } finally {
        if (submitBtn) submitBtn.disabled = false;
      }
    });

    return modal;
  }

  function openPriceAlertsModal(opts) {
    const modal = ensurePriceAlertsModal();
    populateAlertAssets();

    const cfg = opts || {};
    const assetSel = document.getElementById('alert-asset-select');
    const condSel = document.getElementById('alert-condition');
    const priceInput = document.getElementById('alert-target-price');
    const noteInput = document.getElementById('alert-note');
    const sourceInput = document.getElementById('alert-source');
    const srcPill = document.getElementById('alert-source-pill');

    const desiredAsset = String(
      cfg.assetId ||
      (window.StudioState && window.StudioState.selectedAsset) ||
      (window.HubState && window.HubState.selectedAsset) ||
      'BTC'
    ).trim().toUpperCase();

    if (assetSel && [...assetSel.options].some(o => o.value === desiredAsset)) {
      assetSel.value = desiredAsset;
    }

    const currP = _getCurrentAssetPrice(assetSel ? assetSel.value : desiredAsset);
    const numPrice = Number(cfg.price);
    if (priceInput) {
      if (Number.isFinite(numPrice) && numPrice > 0) {
        priceInput.value = Number(numPrice.toPrecision(6));
      } else if (!priceInput.value && currP) {
        priceInput.value = currP;
      }
    }

    if (condSel && Number.isFinite(numPrice) && numPrice > 0 && currP && currP > 0) {
      condSel.value = numPrice >= currP ? 'above' : 'below';
    }

    const src = cfg.source ? String(cfg.source) : 'manual';
    if (sourceInput) sourceInput.value = src;
    if (srcPill) {
      if (cfg.source) {
        srcPill.textContent = `From Studio: ${src}`;
        srcPill.style.display = 'inline-block';
      } else {
        srcPill.style.display = 'none';
      }
    }
    if (noteInput && cfg.source && !noteInput.value) {
      noteInput.value = `Studio ${src} level`;
    }

    updateAlertCurrentPriceHint();
    modal.classList.add('active');
    refreshPriceAlerts(false);
  }

  function openStudioPriceAlertModal(price, assetId, source) {
    openPriceAlertsModal({
      price: price,
      assetId: assetId || (window.StudioState && window.StudioState.selectedAsset) || (window.HubState && window.HubState.selectedAsset),
      source: source || 'studio_drawing',
    });
  }

  // -------------------------------------------------------------------------
  // 3. Cross-Asset Correlation & Regime Matrix Card (#pb-correlation-card)
  // -------------------------------------------------------------------------
  function _corrCellStyle(r, isDiag) {
    if (isDiag) {
      return 'background: rgba(148, 163, 184, 0.16); font-weight: 700;';
    }
    const clamped = Math.max(-1, Math.min(1, Number(r) || 0));
    const mag = Math.abs(clamped);
    const alpha = (0.06 + 0.54 * mag).toFixed(3);
    if (clamped >= 0) {
      return `background: rgba(0, 230, 118, ${alpha});`;
    }
    return `background: rgba(255, 23, 68, ${alpha});`;
  }

  function renderCorrelationMatrix(data) {
    const wrap = document.getElementById('pb-corr-matrix-wrap');
    const regimesEl = document.getElementById('pb-corr-regimes');
    const subEl = document.getElementById('pb-corr-subtitle');
    if (!wrap) return;

    const ids = Array.isArray(data.asset_ids) ? data.asset_ids : [];
    const matrix = Array.isArray(data.matrix) ? data.matrix : [];
    const assets = Array.isArray(data.assets) ? data.assets : [];

    if (subEl) {
      const span = (data.start_date && data.end_date) ? `${data.start_date} → ${data.end_date}` : `${data.window || _corrWindow}D`;
      subEl.textContent = `Pairwise Pearson correlation of daily returns over ${data.aligned_dates || 0} aligned dates (${span}).`;
    }

    if (!ids.length || !matrix.length) {
      wrap.innerHTML = '<div class="text-center text-muted" style="padding:18px;">Insufficient overlapping price data for correlation matrix.</div>';
      if (regimesEl) regimesEl.innerHTML = '';
      return;
    }

    const headCells = ids.map(id => `<th title="${_esc(id)}">${_esc(id)}</th>`).join('');
    const bodyRows = ids.map((rowId, i) => {
      const rowArr = Array.isArray(matrix[i]) ? matrix[i] : [];
      const cells = ids.map((colId, j) => {
        const val = Number(rowArr[j] !== undefined ? rowArr[j] : (i === j ? 1.0 : 0.0));
        const safeVal = Number.isFinite(val) ? val : 0.0;
        const styleAttr = _corrCellStyle(safeVal, i === j);
        const cellCls = i === j ? 'corr-cell corr-diag' : (safeVal >= 0 ? 'corr-cell corr-pos' : 'corr-cell corr-neg');
        return `<td class="${cellCls}" style="${styleAttr}" title="${_esc(rowId)} vs ${_esc(colId)}: r = ${safeVal.toFixed(3)}">${safeVal.toFixed(2)}</td>`;
      }).join('');
      return `<tr><th class="corr-row-head">${_esc(rowId)}</th>${cells}</tr>`;
    }).join('');

    wrap.innerHTML = `
      <table class="corr-heatmap-table">
        <thead>
          <tr><th class="corr-row-head">Asset</th>${headCells}</tr>
        </thead>
        <tbody>
          ${bodyRows}
        </tbody>
      </table>
    `;

    if (regimesEl) {
      regimesEl.innerHTML = assets.map(a => {
        const volStr = (a.ann_vol_pct !== null && a.ann_vol_pct !== undefined) ? `${Number(a.ann_vol_pct).toFixed(1)}% vol` : '-- vol';
        const retVal = a.return_21d_pct;
        const retStr = (retVal !== null && retVal !== undefined) ? `${Number(retVal) >= 0 ? '+' : ''}${Number(retVal).toFixed(1)}% 21D` : '-- 21D';
        const retCls = retVal == null ? '' : (Number(retVal) >= 0 ? 'text-emerald' : 'text-rose');
        const regName = String(a.regime_name || 'UNKNOWN');
        const regBadgeCls = regName.includes('HIGH')
          ? 'badge-rose'
          : regName.includes('MEDIUM')
            ? 'badge-indigo'
            : regName.includes('LOW')
              ? 'badge-emerald'
              : 'badge-neutral';
        const shortReg = regName.replace(' VOLATILITY', ' VOL');
        return `
          <div class="corr-regime-chip">
            <div class="rc-top">
              <span>${_esc(a.id)}</span>
              <span class="badge ${regBadgeCls}">${_esc(shortReg)}</span>
            </div>
            <div class="rc-sub">
              <span>${volStr}</span>
              <span class="${retCls}">${retStr}</span>
            </div>
          </div>
        `;
      }).join('');
    }
  }

  async function loadCorrelationMatrix(force) {
    const card = document.getElementById('pb-correlation-card');
    const wrap = document.getElementById('pb-corr-matrix-wrap');
    if (!card || !wrap) return;
    const now = Date.now();
    if (!force && _corrLastLoadedAt && (now - _corrLastLoadedAt) < 15000) {
      return;
    }
    try {
      const res = await fetch(`/api/analytics/correlation-matrix?window=${encodeURIComponent(_corrWindow)}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      _corrLastLoadedAt = Date.now();
      renderCorrelationMatrix(data);
    } catch (err) {
      wrap.innerHTML = `<div class="text-center text-rose" style="padding:14px;">Could not load correlation matrix: ${_esc(err.message)}</div>`;
    }
  }

  function injectCorrelationCard() {
    ensureProToolsStyles();
    const tabPortfolio = document.getElementById('tab-portfolio');
    if (!tabPortfolio || document.getElementById('pb-correlation-card')) return;

    const card = document.createElement('div');
    card.id = 'pb-correlation-card';
    card.className = 'panel-box';
    card.style.marginBottom = '24px';
    card.innerHTML = `
      <div class="panel-header" style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
        <div>
          <h3 style="margin:0;">Cross-Asset Correlation &amp; Volatility Regime Matrix</h3>
          <p class="section-desc" id="pb-corr-subtitle" style="margin:4px 0 0 0;">Loading pairwise Pearson correlation matrix...</p>
        </div>
        <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
          <div class="journal-filter-pills" id="pb-corr-window-pills">
            <button type="button" class="preset-pill" data-corr-window="30">30D</button>
            <button type="button" class="preset-pill active" data-corr-window="90">90D</button>
            <button type="button" class="preset-pill" data-corr-window="365">1Y</button>
          </div>
          <button type="button" id="btn-refresh-corr-matrix" class="btn btn-outline btn-xs">↻ Refresh</button>
        </div>
      </div>
      <div id="pb-corr-matrix-wrap" class="corr-heatmap-wrap">
        <div class="text-center text-muted" style="padding:18px;">Loading correlation matrix...</div>
      </div>
      <div id="pb-corr-regimes" class="corr-regimes-grid"></div>
    `;

    const holdingsTable = document.getElementById('pb-holdings-table');
    const holdingsCard = holdingsTable ? holdingsTable.closest('.panel-box') : null;
    if (holdingsCard && holdingsCard.parentNode === tabPortfolio) {
      holdingsCard.insertAdjacentElement('afterend', card);
    } else {
      tabPortfolio.appendChild(card);
    }

    const pills = card.querySelectorAll('#pb-corr-window-pills .preset-pill');
    pills.forEach(pill => {
      pill.addEventListener('click', () => {
        pills.forEach(p => p.classList.remove('active'));
        pill.classList.add('active');
        _corrWindow = parseInt(pill.getAttribute('data-corr-window') || '90', 10) || 90;
        loadCorrelationMatrix(true);
      });
    });

    const refreshBtn = document.getElementById('btn-refresh-corr-matrix');
    if (refreshBtn) {
      refreshBtn.addEventListener('click', () => loadCorrelationMatrix(true));
    }
  }

  // -------------------------------------------------------------------------
  // Lifecycle Bootstrap
  // -------------------------------------------------------------------------
  function initHubProTools() {
    if (_proToolsInitialized) return;
    _proToolsInitialized = true;

    ensureProToolsStyles();
    injectHeaderButtons();
    injectCorrelationCard();

    // Hook into portfolio tab loads
    const origLoadPortfolioBrain = window.loadPortfolioBrain;
    if (typeof origLoadPortfolioBrain === 'function') {
      window.loadPortfolioBrain = async function () {
        const res = origLoadPortfolioBrain.apply(this, arguments);
        loadCorrelationMatrix(true);
        return res;
      };
    }
    const navPortfolio = document.getElementById('nav-tab-portfolio');
    if (navPortfolio) {
      navPortfolio.addEventListener('click', () => loadCorrelationMatrix(false));
    }
    const btnPortfolioRefresh = document.getElementById('btn-refresh-portfolio');
    if (btnPortfolioRefresh) {
      btnPortfolioRefresh.addEventListener('click', () => loadCorrelationMatrix(true));
    }
    if (typeof window.switchTab === 'function') {
      const origSwitchTab = window.switchTab;
      window.switchTab = function (targetId) {
        const res = origSwitchTab.apply(this, arguments);
        if (targetId === 'tab-portfolio') {
          loadCorrelationMatrix(false);
        }
        return res;
      };
    }

    // Initial alert fetch & 30s live-price monitor
    refreshPriceAlerts(false);
    if (!_alertsTimer) {
      _alertsTimer = setInterval(() => refreshPriceAlerts(true), 30000);
    }
  }

  // Expose public globals
  window.openPositionCalculatorModal = openPositionCalculatorModal;
  window.openPriceAlertsModal = openPriceAlertsModal;
  window.openStudioPriceAlertModal = openStudioPriceAlertModal;
  window.loadCorrelationMatrix = loadCorrelationMatrix;
  window.refreshPriceAlerts = refreshPriceAlerts;
  window.initHubProTools = initHubProTools;

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initHubProTools);
  } else {
    initHubProTools();
  }
})(window, document);
