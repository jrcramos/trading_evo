// --- Trade Journal ---
// Active journal filter state
let _journalFilterType = 'closed';
let _journalAssetFilter = 'ALL';
let _journalDirectionFilter = 'ALL';
let _journalInitialized = false;
let _journalFills = {};
let _journalFillActiveRecord = null;

function _journalEsc(str) {
  if (typeof escapeHtml === 'function') return escapeHtml(str);
  if (!str) return '';
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');
}

function _journalToast(msg, type = 'success') {
  if (typeof showToast === 'function') showToast(msg, type);
}

function ensureJournalFillStyles() {
  if (document.getElementById('journal-fill-styles')) return;
  const style = document.createElement('style');
  style.id = 'journal-fill-styles';
  style.textContent = `
    .journal-fill-meta {
      margin-top: 3px;
      font-size: 11px;
      color: var(--text-muted, #94a3b8);
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 4px;
    }
    .journal-slippage-badge {
      font-size: 10px;
      padding: 1px 6px;
      border-radius: 4px;
      font-weight: 700;
      font-family: var(--font-mono, monospace);
    }
    .journal-fill-actions-wrap {
      display: flex;
      flex-wrap: wrap;
      gap: 4px;
      align-items: center;
    }
    .journal-fill-summary-strip {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 8px;
      padding: 10px 12px;
      background: rgba(15, 23, 42, 0.45);
      border: 1px solid var(--slate-border, rgba(255,255,255,0.08));
      border-radius: 8px;
      margin-bottom: 14px;
      font-size: 12px;
    }
    .journal-fill-summary-strip .lbl {
      display: block;
      font-size: 10px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--text-muted, #94a3b8);
    }
    .journal-fill-slip-preview {
      margin-top: 6px;
      font-size: 12px;
      font-family: var(--font-mono, monospace);
      color: var(--text-muted, #94a3b8);
    }
    #modal-journal-fill {
      z-index: 9995;
    }
    html[data-theme="studio-white"] .journal-fill-summary-strip {
      background: #F8FAFC;
      border-color: #CBD5E1;
    }
  `;
  document.head.appendChild(style);
}

function buildJournalExportQuery(format) {
  const params = new URLSearchParams({
    format: format,
    filter_type: _journalFilterType || 'all',
    asset_id: _journalAssetFilter || 'ALL',
    direction: _journalDirectionFilter || 'ALL',
  });
  return `/api/journal/export?${params.toString()}`;
}

async function downloadJournalExport(format) {
  const fmt = format === 'json' ? 'json' : 'csv';
  const btnId = fmt === 'json' ? 'btn-export-journal-json' : 'btn-export-journal-csv';
  const btn = document.getElementById(btnId);
  if (btn) btn.disabled = true;
  try {
    const res = await fetch(buildJournalExportQuery(fmt));
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const errBody = await res.json();
        detail = errBody.detail || detail;
      } catch (e) {}
      throw new Error(detail);
    }
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `omniknn_journal_${_journalFilterType || 'all'}.${fmt}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    _journalToast(`Exported journal as ${fmt.toUpperCase()}`);
  } catch (err) {
    console.error(`Journal ${fmt} export failed:`, err);
    _journalToast(`Export failed: ${err.message}`, 'error');
  } finally {
    if (btn) btn.disabled = false;
  }
}

function ensureJournalExportButtons() {
  const actions = document.querySelector('#tab-journal .toolbar-actions');
  if (!actions) return;

  if (!document.getElementById('btn-export-journal-csv')) {
    const csvBtn = document.createElement('button');
    csvBtn.type = 'button';
    csvBtn.id = 'btn-export-journal-csv';
    csvBtn.className = 'btn btn-outline';
    csvBtn.title = 'Export current journal view as CSV';
    csvBtn.textContent = '📥 CSV';
    csvBtn.addEventListener('click', () => downloadJournalExport('csv'));
    actions.appendChild(csvBtn);
  }

  if (!document.getElementById('btn-export-journal-json')) {
    const jsonBtn = document.createElement('button');
    jsonBtn.type = 'button';
    jsonBtn.id = 'btn-export-journal-json';
    jsonBtn.className = 'btn btn-outline';
    jsonBtn.title = 'Export current journal view as JSON';
    jsonBtn.textContent = '📥 JSON';
    jsonBtn.addEventListener('click', () => downloadJournalExport('json'));
    actions.appendChild(jsonBtn);
  }
}

function _formatJournalPrice(p) {
  if (!p && p !== 0) return '--';
  const v = Number(p);
  if (!Number.isFinite(v)) return '--';
  if (v >= 10) return `$${v.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
  if (v >= 0.1) return `$${v.toFixed(4)}`;
  return `$${v.toFixed(6)}`;
}

function updateJournalFillSlippagePreview() {
  const preview = document.getElementById('journal-fill-slippage-preview');
  const entryInput = document.getElementById('journal-fill-entry-input');
  if (!preview || !entryInput || !_journalFillActiveRecord) return;
  const r = _journalFillActiveRecord;
  const recEntry = Number(r.entry_price);
  const actual = parseFloat(entryInput.value);
  if (!Number.isFinite(actual) || actual <= 0 || !Number.isFinite(recEntry) || recEntry <= 0) {
    preview.textContent = 'Slippage vs recorded entry: --';
    preview.className = 'journal-fill-slip-preview';
    return;
  }
  const dir = String(r.direction || '').toUpperCase();
  const rawPct = ((actual - recEntry) / recEntry) * 100;
  const slip = dir === 'SHORT' ? -rawPct : rawPct;
  const sign = slip >= 0 ? '+' : '';
  preview.textContent = `Entry Slippage: ${sign}${slip.toFixed(3)}% (${slip > 0 ? 'adverse' : slip < 0 ? 'favorable' : 'exact'})`;
  preview.className = `journal-fill-slip-preview ${slip > 0 ? 'text-rose' : slip < 0 ? 'text-emerald' : ''}`;
}

function closeJournalFillModal() {
  const modal = document.getElementById('modal-journal-fill');
  if (modal) modal.classList.remove('active');
  _journalFillActiveRecord = null;
}

function ensureJournalFillModal() {
  ensureJournalFillStyles();
  let modal = document.getElementById('modal-journal-fill');
  if (modal) return modal;

  modal = document.createElement('div');
  modal.id = 'modal-journal-fill';
  modal.className = 'modal-overlay';
  modal.innerHTML = `
    <div class="modal-card">
      <div class="modal-header">
        <h3 id="journal-fill-modal-title">Record Custom Execution Fill</h3>
        <button type="button" class="modal-close" id="btn-close-journal-fill" aria-label="Close">&times;</button>
      </div>
      <form id="form-journal-fill" class="modal-body">
        <div class="journal-fill-summary-strip">
          <div><span class="lbl">Asset / Side</span><strong id="jf-meta-asset">--</strong></div>
          <div><span class="lbl">Signal Entry</span><strong id="jf-meta-entry">--</strong></div>
          <div><span class="lbl">Recorded Exit</span><strong id="jf-meta-exit">--</strong></div>
        </div>
        <div class="form-group">
          <label for="journal-fill-entry-input">Actual Entry Fill Price ($)</label>
          <input type="number" id="journal-fill-entry-input" class="text-input" step="any" min="0" placeholder="Leave blank if unchanged">
          <div id="journal-fill-slippage-preview" class="journal-fill-slip-preview">Slippage vs recorded entry: --</div>
        </div>
        <div class="form-group">
          <label for="journal-fill-exit-input">Actual Exit Fill Price ($)</label>
          <input type="number" id="journal-fill-exit-input" class="text-input" step="any" min="0" placeholder="Optional exit fill price">
        </div>
        <div class="form-group">
          <label for="journal-fill-notes-input">Execution Notes</label>
          <textarea id="journal-fill-notes-input" class="text-input" rows="3" placeholder="Exchange, order type, slippage notes..."></textarea>
        </div>
        <div id="journal-fill-error" class="text-rose" style="font-size: 12px; display: none; margin-bottom: 8px;"></div>
        <div class="modal-footer">
          <button type="button" class="btn btn-outline" id="btn-cancel-journal-fill">Cancel</button>
          <button type="submit" class="btn btn-primary" id="btn-save-journal-fill">Save Fill</button>
        </div>
      </form>
    </div>
  `;
  document.body.appendChild(modal);

  document.getElementById('btn-close-journal-fill').addEventListener('click', closeJournalFillModal);
  document.getElementById('btn-cancel-journal-fill').addEventListener('click', closeJournalFillModal);
  modal.addEventListener('click', (e) => {
    if (e.target === modal) closeJournalFillModal();
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && modal.classList.contains('active')) {
      closeJournalFillModal();
    }
  });
  document.getElementById('journal-fill-entry-input').addEventListener('input', updateJournalFillSlippagePreview);

  document.getElementById('form-journal-fill').addEventListener('submit', async (e) => {
    e.preventDefault();
    if (!_journalFillActiveRecord || !_journalFillActiveRecord.id) return;

    const errEl = document.getElementById('journal-fill-error');
    const saveBtn = document.getElementById('btn-save-journal-fill');
    const entryRaw = document.getElementById('journal-fill-entry-input').value.trim();
    const exitRaw = document.getElementById('journal-fill-exit-input').value.trim();
    const notesRaw = document.getElementById('journal-fill-notes-input').value;

    const payload = { user_notes: notesRaw };
    if (entryRaw !== '') {
      const val = parseFloat(entryRaw);
      if (!Number.isFinite(val) || val <= 0) {
        if (errEl) { errEl.textContent = 'Actual entry fill price must be greater than 0.'; errEl.style.display = 'block'; }
        return;
      }
      payload.user_fill_price = val;
    } else {
      payload.user_fill_price = null;
    }

    if (exitRaw !== '') {
      const val = parseFloat(exitRaw);
      if (!Number.isFinite(val) || val <= 0) {
        if (errEl) { errEl.textContent = 'Actual exit fill price must be greater than 0.'; errEl.style.display = 'block'; }
        return;
      }
      payload.user_exit_fill_price = val;
    } else {
      payload.user_exit_fill_price = null;
    }

    if (errEl) errEl.style.display = 'none';
    if (saveBtn) saveBtn.disabled = true;

    try {
      const url = `/api/journal/${encodeURIComponent(_journalFillActiveRecord.id)}/fill`;
      let res = await fetch(url, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (res.status === 401 && typeof initAuth === 'function') {
        await initAuth();
        res = await fetch(url, {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });
      }
      const data = await res.json().catch(() => ({}));
      if (!res.ok || !data.success) {
        throw new Error(data.detail || data.error || `HTTP ${res.status}`);
      }
      if (data.fill) {
        _journalFills[_journalFillActiveRecord.id] = data.fill;
      }
      closeJournalFillModal();
      _journalToast('Execution fill recorded!');
      loadJournal();
    } catch (err) {
      if (errEl) {
        errEl.textContent = `Could not save fill: ${err.message}`;
        errEl.style.display = 'block';
      }
      _journalToast(`Failed to save fill: ${err.message}`, 'error');
    } finally {
      if (saveBtn) saveBtn.disabled = false;
    }
  });

  return modal;
}

function openJournalFillModal(record) {
  if (!record || !record.id) {
    _journalToast('Trade record ID unavailable', 'error');
    return;
  }
  const modal = ensureJournalFillModal();
  _journalFillActiveRecord = record;
  const existing = _journalFills[record.id] || {};

  const titleEl = document.getElementById('journal-fill-modal-title');
  if (titleEl) {
    titleEl.textContent = `Execution Fill — ${record.asset_id || '--'} (${record.date || '--'})`;
  }
  const metaAsset = document.getElementById('jf-meta-asset');
  if (metaAsset) metaAsset.textContent = `${record.asset_id || '--'} ${record.direction || ''}`.trim();
  const metaEntry = document.getElementById('jf-meta-entry');
  if (metaEntry) metaEntry.textContent = _formatJournalPrice(record.entry_price);
  const metaExit = document.getElementById('jf-meta-exit');
  if (metaExit) metaExit.textContent = _formatJournalPrice(record.exit_price);

  const entryInput = document.getElementById('journal-fill-entry-input');
  const exitInput = document.getElementById('journal-fill-exit-input');
  const notesInput = document.getElementById('journal-fill-notes-input');
  const errEl = document.getElementById('journal-fill-error');

  if (entryInput) entryInput.value = existing.user_fill_price != null ? existing.user_fill_price : '';
  if (exitInput) exitInput.value = existing.user_exit_fill_price != null ? existing.user_exit_fill_price : '';
  if (notesInput) notesInput.value = existing.user_notes || '';
  if (errEl) errEl.style.display = 'none';

  updateJournalFillSlippagePreview();
  modal.classList.add('active');
}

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
  ensureJournalFillStyles();
  ensureJournalExportButtons();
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
    const [res, fillsRes] = await Promise.all([
      fetch(`/api/journal?${params.toString()}`),
      fetch('/api/journal/fills').catch(() => null),
    ]);
    const data = await res.json();
    _journalFills = {};
    if (fillsRes && fillsRes.ok) {
      try {
        const fillsPayload = await fillsRes.json();
        if (fillsPayload && fillsPayload.fills && typeof fillsPayload.fills === 'object') {
          _journalFills = fillsPayload.fills;
        } else if (fillsPayload && typeof fillsPayload === 'object' && !Array.isArray(fillsPayload)) {
          _journalFills = fillsPayload;
        }
      } catch (e) {
        console.warn('Could not parse /api/journal/fills response:', e);
      }
    }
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
      const exitDate = r.exit_date ? (outcomeIsActive(r) ? `${r.exit_date} (scheduled)` : r.exit_date)
        : (r.trade_module === 'evo' && outcomeIsActive(r) ? 'when the strategy exits' : '--');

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
      const fill = (r.id && _journalFills && _journalFills[r.id]) ? _journalFills[r.id] : null;

      let entryFillHtml = '';
      if (fill && fill.user_fill_price != null) {
        let slipBadge = '';
        if (fill.slippage_pct != null && Number.isFinite(Number(fill.slippage_pct))) {
          const sp = Number(fill.slippage_pct);
          const slipCls = sp > 0 ? 'badge-rose' : (sp < 0 ? 'badge-emerald' : 'badge-neutral');
          const slipSign = sp >= 0 ? '+' : '';
          slipBadge = `<span class="badge journal-slippage-badge ${slipCls}" title="Entry slippage vs recorded signal price">${slipSign}${sp.toFixed(2)}% slip</span>`;
        }
        entryFillHtml = `<div class="journal-fill-meta">Fill: <strong>${fmtPrice(fill.user_fill_price)}</strong>${slipBadge}</div>`;
      }

      let exitFillHtml = '';
      if (fill && fill.user_exit_fill_price != null) {
        let exitSlipBadge = '';
        if (fill.exit_slippage_pct != null && Number.isFinite(Number(fill.exit_slippage_pct))) {
          const esp = Number(fill.exit_slippage_pct);
          const eCls = esp > 0 ? 'badge-rose' : (esp < 0 ? 'badge-emerald' : 'badge-neutral');
          const eSign = esp >= 0 ? '+' : '';
          exitSlipBadge = `<span class="badge journal-slippage-badge ${eCls}" title="Exit slippage vs recorded exit price">${eSign}${esp.toFixed(2)}% slip</span>`;
        }
        exitFillHtml = `<div class="journal-fill-meta">Fill: <strong>${fmtPrice(fill.user_exit_fill_price)}</strong>${exitSlipBadge}</div>`;
      }

      // Evolved-strategy size changes (2026-11-24): a REDUCE is its own closed row; an open trade that changed size shows its
      // average entry and the size it holds now
      let sizeHtml = '';
      let partialBadge = '';
      if (r.partial_close) {
        partialBadge = `<div><span class="badge badge-neutral" title="${_journalEsc(r.card_text || '')}">partial close ${Number(r.closed_fraction_pct || 0).toFixed(0)}%</span></div>`;
      } else if (r.trade_module === 'evo' && Array.isArray(r.evo_size_events) && r.evo_size_events.length) {
        const ev = r.evo_size_events.map(e => `${e.bar_date}: ${e.kind === 'add' ? 'ADD' : 'REDUCE'} ${Number(e.from_x).toFixed(2)}x -> ${Number(e.to_x).toFixed(2)}x at ${fmtPrice(e.price)}`).join('\n');
        const held = r.held_notional_usd != null ? ` · holds $${Number(r.held_notional_usd).toFixed(2)}` : '';
        sizeHtml = `<div class="journal-fill-meta" title="${_journalEsc(ev)}">avg ${fmtPrice(r.avg_entry_price)}${held} · ${r.evo_size_events.length} size change${r.evo_size_events.length > 1 ? 's' : ''}</div>`;
      }

      const hasNotesBadge = (fill && fill.user_notes)
        ? `<span class="badge badge-neutral" title="${_journalEsc(fill.user_notes)}">📝</span>`
        : '';

      tr.innerHTML = `
        <td>${_journalEsc(entryDate)}</td>
        <td>${_journalEsc(exitDate)}</td>
        <td><strong>${_journalEsc(r.asset_id || '--')}</strong>${partialBadge}</td>
        <td><span class="direction-badge ${dirCls}">${_journalEsc(r.direction || 'ABSTAIN')}</span></td>
        <td>${confStr}</td>
        <td>${fmtPrice(r.entry_price)}${sizeHtml}${entryFillHtml}</td>
        <td>${fmtPrice(r.exit_price)}${exitFillHtml}</td>
        <td class="${pnlCls}"><strong>${pnlStr}</strong></td>
        <td class="${dollarCls}"><strong>${dollarStr}</strong></td>
        <td><span class="badge ${outcomeCls}">${outcomeIcon} ${_journalEsc(outcome)}</span></td>
        <td><span class="badge badge-neutral">${_journalEsc(era)}</span></td>
        <td><div class="journal-fill-actions-wrap"><button class="btn btn-outline btn-sm btn-view-journal-card" data-idx="${_journalEsc(r.id || '')}">View Card</button>
          ${r.id ? `<button type="button" class="btn btn-outline btn-sm btn-edit-journal-fill" data-trade-id="${_journalEsc(r.id)}" title="Record custom fill price & notes">✎ Fill</button>` : ''}
          ${hasNotesBadge}
          ${outcomeIsActive(r) && (r.direction === 'LONG' || r.direction === 'SHORT') ? '<button class="btn btn-outline btn-sm btn-close-journal-trade">Close Trade</button>' : ''}</div></td>
      `;

      const fillBtn = tr.querySelector('.btn-edit-journal-fill');
      if (fillBtn) {
        fillBtn.addEventListener('click', () => openJournalFillModal(r));
      }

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


// The open trades' marks follow the live quotes (2026-11-23: the journal only refreshed on a tab switch or the Refresh button).
// Every 30 s while the Journal tab is on screen, not while the Fill dialog is open, never two loads at once.
let _journalAutoBusy = false;
setInterval(async () => {
  const pane = document.getElementById('tab-journal');
  if (!pane || !pane.classList.contains('active') || document.hidden || _journalAutoBusy) return;
  if (document.getElementById('modal-journal-fill')?.classList.contains('active')) return;
  _journalAutoBusy = true;
  try { await loadJournal(); } finally { _journalAutoBusy = false; }
}, 30000);
