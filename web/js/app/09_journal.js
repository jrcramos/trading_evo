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

