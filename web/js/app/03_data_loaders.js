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
  initCodeNotice();
}

// --- The app's code was updated while it runs ---
// The page (static files) is always the newest, but the server keeps its Python code from when it started: after an update its cards
// lack the new fields (2026-11-16: the strategy cards showed a 0.00% order). The notice says so and restarts the app from the page.
let _codeNoticeHidden = false;

async function checkCodeStatus() {
  try {
    const res = await fetch('/api/system/code-status');
    const box = document.getElementById('code-notice');
    const label = document.getElementById('code-notice-text');
    const restartBtn = document.getElementById('btn-restart-hub');
    if (res.status === 404) {
      // a server from before this check existed: it cannot restart itself yet
      if (box && label && !_codeNoticeHidden) {
        label.textContent = 'The app is running code from before an update (older than this page), so some cards may miss numbers. '
          + 'Close its black window and start run_hub.bat again, once; from then on this notice can restart it for you.';
        if (restartBtn) restartBtn.style.display = 'none';
        box.style.display = 'flex';
      }
      return null;
    }
    if (!res.ok) return null;
    const st = await res.json();
    if (restartBtn) restartBtn.style.display = '';
    if (box && label) {
      if (!st.stale || _codeNoticeHidden) {
        box.style.display = 'none';
      } else {
        const at = (iso) => new Date(iso).toLocaleString([], { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit' });
        const files = st.changed.slice(0, 3).join(', ') + (st.n_changed > 3 ? ` and ${st.n_changed - 3} more` : '');
        label.textContent = `The app's code was updated (${at(st.changed_at)}) after the app started (${at(st.started_at)}): ${files}. `
          + 'This page is already the new one, but the app still builds the cards with the old code until it restarts.';
        box.style.display = 'flex';
      }
    }
    return st;
  } catch (err) {
    return null;
  }
}

async function restartHub() {
  const before = await checkCodeStatus();
  if (!window.confirm('Restart the app now?\n\nIt takes about half a minute; this page reloads by itself when the app is back. '
    + 'Nothing is lost: the journal, settings and saved cards stay as they are. A run in progress must finish first.')) return;
  const btn = document.getElementById('btn-restart-hub');
  const label = document.getElementById('code-notice-text');
  try {
    const res = await fetch('/api/system/restart', { method: 'POST' });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      showToast(`Not restarted: ${data.detail || res.status}`, 'warn');
      return;
    }
  } catch (err) {
    showToast('Restart request failed', 'error');
    return;
  }
  if (btn) btn.disabled = true;
  if (label) label.textContent = 'Restarting the app... this page reloads by itself when it is back.';
  const oldStart = before && before.started_at;
  const t0 = Date.now();
  const poll = setInterval(async () => {
    try {
      const r = await fetch('/api/system/code-status', { cache: 'no-store' });
      if (r.ok) {
        const st = await r.json();
        if (st.started_at !== oldStart) {
          clearInterval(poll);
          location.reload();
        }
      }
    } catch (err) {
      // still restarting
    }
    if (Date.now() - t0 > 180000) {
      clearInterval(poll);
      if (label) label.textContent = 'The app did not come back within 3 minutes: start it again with run_hub.bat.';
      if (btn) btn.disabled = false;
    }
  }, 2000);
}

function initCodeNotice() {
  const restart = document.getElementById('btn-restart-hub');
  if (restart) restart.addEventListener('click', restartHub);
  const later = document.getElementById('btn-dismiss-code-notice');
  if (later) later.addEventListener('click', () => {
    _codeNoticeHidden = true;
    const box = document.getElementById('code-notice');
    if (box) box.style.display = 'none';
  });
  checkCodeStatus();
  setInterval(checkCodeStatus, 10 * 60 * 1000);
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
  updateActivePresetLabel();
}

function updateHeaderStats() {
  const total = HubState.assets.length;
  document.getElementById('stat-total-assets').textContent = total;

  let activeCount = 0;
  let abstainCount = 0;
  let provenCount = 0;

  HubState.assets.forEach(asset => {
    const sig = HubState.signalsCache[asset.id];
    const isBlocked = !!(sig && sig.position_blocked);
    const isHold = isBlocked && (sig.position_block_code === 'already_open' || sig.already_open);
    if (sig && (sig.direction === 'LONG' || sig.direction === 'SHORT') && (!isBlocked || isHold)) {
      activeCount++;
    } else {
      abstainCount++;
    }

    if (sig && sig.evo_strategy && sig.evo_strategy.passes_fair_bar) provenCount++;
  });

  document.getElementById('stat-active-signals').textContent = activeCount;
  document.getElementById('stat-abstain-signals').textContent = abstainCount;

  const avgAccEl = document.getElementById('stat-avg-accuracy');
  if (avgAccEl) avgAccEl.textContent = `${provenCount} / ${total}`;
  const avgAccSub = document.getElementById('stat-avg-accuracy-sub');
  if (avgAccSub) avgAccSub.textContent = 'strategies that beat hold and their own average size on train, validation and test years';
}


function matrixSideColor(dir, isBlocked) {
  if (isBlocked) return 'text-amber';
  return dir === 'LONG' ? 'text-emerald' : (dir === 'SHORT' ? 'text-rose' : 'text-slate');
}

// Whole dollars above $1,000 (the matrix card is narrow); below that enough decimals for FX and copper (EUR_USD showed $1.12).
function matrixLevel(v) {
  return Number(v) > 1000 ? `$${Number(v).toLocaleString(undefined, {minimumFractionDigits: 0, maximumFractionDigits: 0})}` : fmtPriceLevel(v);
}

function evoOrderNumbers(sig) {
  const ps = Object.assign({}, (sig && sig.position_size) || {});
  if (ps.order_pct == null && ps.notional_pct != null) {
    const r2 = (v) => Math.round(v * 100) / 100;
    const lev = Number(ps.exchange_leverage || 1);
    const share = Number(ps.share_pct || ps.margin_pct || 0);
    const order = Number(ps.notional_pct);
    const orderMargin = order / lev;
    const total = lev > 1 ? Math.max(share, orderMargin) : orderMargin;
    Object.assign(ps, { order_pct: r2(order), order_margin_pct: r2(orderMargin), total_margin_pct: r2(total),
      add_margin_pct: r2(Math.max(0, total - orderMargin)), share_pct: r2(share) });
  }
  return ps;
}

// A % of capital in dollars on the capital (Settings, $1,000): 17.73 -> '$177.30'. Cards give both (user 2026-11-17).
function capUsd(pct, capital) {
  const v = Number(capital || 1000) * Math.round(Number(pct || 0) * 100) / 10000;   // the % as shown (2 decimals) x the capital
  return `${v < -0.005 ? '-' : ''}$${Math.abs(v).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

// How far today's order changes the open one, in % of itself (+80 = add 80% to it); from the server's scale_pct, else derived
function evoScalePct(ps, today) {
  if (today && today.scale_pct != null) return Number(today.scale_pct);
  const now = Number(ps.order_pct || 0);
  const prev = Number(ps.prev_order_pct) || (now - Number((today && today.delta_pct) || 0));
  return prev > 0 ? 100 * (now / prev - 1) : 0;
}

function evoCardBody(asset, sig, c) {
  const { dir, isBlocked, blockCode, mkt } = c;
  const e = (sig && sig.evo_strategy) || {};
  const ps = evoOrderNumbers(sig);
  const today = e.today || {};
  const problem = !sig || !!e.problem;
  const trade = !problem && (dir === 'LONG' || dir === 'SHORT');
  const status = String((sig && sig.status_badge) || '');
  const closing = /^CLOSED? (LONG|SHORT)/.exec(status);
  const reason = (sig && (sig.close_recommendation || sig.governance_note || sig.actionable_reason)) || '';
  const pct = (v) => `${Number(v || 0).toFixed(2)}%`;
  const usd = (v) => capUsd(v, ps.capital);
  const yr = (v) => (v == null ? '--' : `${Number(v) >= 0 ? '+' : ''}${Number(v).toFixed(1)}%`);
  const color = matrixSideColor(dir, isBlocked);
  // how the asset's strategy was trained (2026-12-11: the Retrain trains both and keeps the best); cards made before carry no kind
  const isNet = e.strategy_kind === 'network';
  const kindName = isNet ? 'Network' : 'Evolved';
  const kindHow = isNet ? 'a network trained by Adam' : 'an evolved strategy (REvo)';

  // LONG / SHORT / HOLD / CLOSE ADVICE come from the shared badge rules; the strategy's own no-position states are named here.
  let badge = null;
  if (!isBlocked) {
    if (problem) {
      badge = { sigClass: 'sig-abstain', badgeClass: 'badge-abstain', dirIcon: '⚪', badgeLabel: 'NO TRADE (no reading)',
        badgeTitle: reason || 'No strategy reading yet: run the asset' };
    } else if (closing) {
      badge = { sigClass: 'sig-blocked', badgeClass: 'badge-warn', dirIcon: '⚠️', badgeLabel: `CLOSE ${closing[1]}`, badgeTitle: reason };
    } else if (!trade) {
      badge = { sigClass: 'sig-abstain', badgeClass: 'badge-abstain', dirIcon: '⚪', badgeLabel: 'FLAT',
        badgeTitle: reason || 'The strategy holds no position' };
    }
  }

  const entryVal = (sig && sig.entry_price) ? sig.entry_price : (mkt.current_price || 0);
  const stopSet = trade && Number(sig.stop_loss) > 0;
  const lev = Number(ps.exchange_leverage || 1);
  const levels = [
    { lbl: 'ENTRY', val: entryVal > 0 ? matrixLevel(entryVal) : '--', cls: 'text-slate', title: 'The close the strategy read: the price its order is sized at' },
    { lbl: 'SET LEV', val: trade ? `${lev}x` : '--', cls: 'text-indigo', title: 'Leverage to set on the exchange, isolated margin' },
    { lbl: 'MARGIN', val: trade ? pct(ps.total_margin_pct) : '--', cls: 'text-amber',
      title: !trade ? '' : (Number(ps.add_margin_pct) > 0.005
        ? `Margin in total: ${pct(ps.total_margin_pct)} = ${usd(ps.total_margin_pct)} of capital. A new ${lev}x order takes ${pct(ps.order_margin_pct)} (${usd(ps.order_margin_pct)}); add ${pct(ps.add_margin_pct)} (${usd(ps.add_margin_pct)}) to the position's margin so the stop comes before liquidation. An open position that changes size: add or remove margin until it holds ${usd(ps.total_margin_pct)}.`
        : `Margin: ${pct(ps.total_margin_pct)} = ${usd(ps.total_margin_pct)} of capital, the order itself at 1x; nothing to add`) },
    { lbl: 'STOP', val: stopSet ? matrixLevel(sig.stop_loss) : (trade ? 'none' : '--'), cls: 'text-rose',
      title: stopSet ? `Stop: a ${Number(sig.sl_pct).toFixed(1)}% move against the position takes the asset's whole share. No take-profit: the position ends when the strategy goes flat or changes side.`
        : (trade ? "No stop: the position is smaller than the asset's share. No take-profit: the position ends when the strategy goes flat or changes side." : '') },
  ];

  // Record on the held-out years (yearly growth with costs and funding; the test years were never used in the fit)
  const st = e.stats || {};
  const v = st.validation || {};
  const t = st.test || {};
  let strips = '';
  if (t.growth != null) {
    const beats = (x) => x.growth != null && x.hold != null && x.growth > x.hold;
    const recColor = beats(t) && beats(v) ? 'text-emerald' : (t.growth > 0 ? 'text-amber' : 'text-rose');
    strips += `
      <div class="asset-accuracy-strip" title="Yearly growth with trading costs and funding, against holding the asset. This asset trades ${kindHow}; it was fitted on the train years and picked on the validation years; the test years were never used in the fit.">
        <div class="acc-badge">
          <span class="acc-icon">🧬</span>
          <span class="acc-title">${kindName} · held-out years</span>
          <strong class="acc-value ${recColor}">test ${yr(t.growth)}/yr</strong>
        </div>
        <div class="acc-meta">
          <span class="acc-detail">hold ${yr(t.hold)}/yr on test</span><span class="acc-sep">•</span>
          <span class="acc-detail">validation ${yr(v.growth)}/yr (hold ${yr(v.hold)})</span>
        </div>
        <div class="acc-meta">
          <span class="acc-detail">largest fall on test ${Number(t.drawdown || 0).toFixed(0)}% (hold ${Number(t.hold_drawdown || 0).toFixed(0)}%)</span>
        </div>
      </div>`;
  }
  if (e.passes_fair_bar === false) {
    strips += `
      <div class="asset-tuned-strip evo-weak-strip" title="Best strategy found for this asset, but it did not beat holding and its own constant average size on the train, validation AND test years.">
        <div class="acc-badge">
          <span class="acc-icon">⚠️</span>
          <span class="acc-title">Fair bar</span>
          <strong class="acc-value text-amber">not passed</strong>
        </div>
        <div class="acc-meta"><span class="acc-detail acc-wrap">Best strategy found so far; trade it only if you accept that.</span></div>
      </div>`;
  }
  // What to trade today, and how long the strategy has held this side
  // a resize names how far to scale the OPEN order (ADD 80% = make it 1.8 times as large), not a % of capital (user 2026-11-17)
  const scale = evoScalePct(ps, today);
  const scaleTxt = `${Math.abs(scale) >= 9.95 ? Math.abs(scale).toFixed(0) : Math.abs(scale).toFixed(1)}%`;
  const todayCode = { open: 'OPEN', flip: 'FLIP', close: 'CLOSE', flat: 'STAY OUT', hold: 'KEEP', none: '--' }[today.code]
    || (today.code === 'resize' ? `${scale > 0 ? 'ADD' : 'REDUCE'} ${scaleTxt}` : '--');
  const held = (trade && e.since) ? `${dir} since ${e.since} (${e.bars_in_side} bar${Number(e.bars_in_side) === 1 ? '' : 's'})` : '';
  const nFlips = Math.round(Number(t.flips_per_year));
  const flips = t.flips_per_year != null ? `${nFlips} side change${nFlips === 1 ? '' : 's'} a year` : '';
  // The strategy's largest size in % of capital (its top position x the asset's share), not an "x" that reads like a leverage
  const share = Number(ps.share_pct || (e.sizing || {}).share_pct || 0);
  const largest = (e.max_leverage != null && share > 0) ? `largest order ${(Number(e.max_leverage) * share).toFixed(0)}% of capital` : '';
  const extra = [held, largest, flips].filter(Boolean);
  const todayText = problem ? (e.problem ? `Strategy: ${e.problem}` : 'No strategy reading yet: run the asset') : (today.text || reason);
  strips += `
    <div class="asset-tuned-strip" title="${escapeHtml(reason)}">
      <div class="acc-badge">
        <span class="acc-icon">🔁</span>
        <span class="acc-title">Today</span>
        <strong class="acc-value ${problem ? 'text-slate' : color}">${todayCode}</strong>
      </div>
      <div class="acc-meta"><span class="acc-detail acc-wrap">${escapeHtml(todayText)}</span></div>
      ${extra.length ? `<div class="acc-meta">${extra.map(x => `<span class="acc-detail">${x}</span>`).join('<span class="acc-sep">•</span>')}</div>` : ''}
    </div>`;

  let timeline;
  if (problem) timeline = { text: 'Run the asset for a reading', cls: 'text-amber', icon: '⚠️' };
  else if (closing) timeline = { text: `Close the whole ${closing[1]}`, cls: 'text-amber', icon: '⚠️' };
  else if (isBlocked) timeline = { text: blockCode === 'opposite_open' ? 'Opposite trade open' : 'Existing trade open', cls: 'text-amber', icon: '🛡️' };
  else if (trade) timeline = { text: 'Exit: flat or flip', cls: color, icon: '🔁' };
  else timeline = { text: 'Re-reads each close', cls: 'text-slate', icon: '⏸️' };
  timeline.title = 'No target date: the strategy re-reads every closed bar; the position ends when it goes flat or changes side.';

  return {
    badge,
    metric: trade
      ? `<span class="text-dim">Order:</span> <span class="conf-val ${color}">${pct(ps.order_pct)}</span> <span class="text-dim">= ${usd(ps.order_pct)}</span>`
      : '<span class="text-dim">Order:</span> <span class="conf-val text-slate">none</span>',
    metricTitle: trade ? `${dir} ${pct(ps.order_pct)} of capital = ${usd(ps.order_pct)} of ${usd(100)}: the position's value, the size you type in on the exchange (${Math.abs(Number(e.position || 0)).toFixed(2)}x of the asset's ${pct(ps.share_pct)} share)` : 'No position',
    levels,
    strips,
    timeline,
    madeTitle: `Card date; the strategy read the close of ${e.bar_date || '--'}`,
  };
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
    const price = mkt.current_price ? fmtPriceLevel(mkt.current_price) : '$--';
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
        badgeLabel = (dir === 'LONG' || dir === 'SHORT') ? `HOLD ${dir}` : 'HOLD';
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
      // Name the rule that blocked the call (Below 200d SMA, Shorts Off, or MATLAB's own "TIMESCALE GATE: ...", "RISK GATE: ...");
      // the hover text is the card's reason.
      badgeTitle = (sig && (sig.actionable_reason || sig.governance_note)) || '';
      const rule = badgeTitle.match(/^([A-Z][A-Z -]+):/);
      badgeLabel = (sig && /^ABSTAIN \(/.test(sig.status_badge || '')) ? sig.status_badge
        : (rule ? `ABSTAIN (${rule[1].toLowerCase().replace(/\b\w/g, (c) => c.toUpperCase())})` : 'ABSTAIN');
    }

    // The card's body: the asset's strategy (evolved or network)
    const body = evoCardBody(asset, sig, { dir, isBlocked, blockCode, isRiskGate, mkt, badgeTitle });
    if (body.badge) ({ sigClass, badgeClass, dirIcon, badgeLabel, badgeTitle } = body.badge);
    const sigDate = sig && sig.date ? sig.date : 'Recent';

    // Not ticked in Settings 'Trading': the daily run skips it, so its saved card is an old call. Say so instead of
    // showing that old LONG/SHORT as if it were today's order.
    const untraded = asset.traded === false;
    if (untraded) {
      const lastCall = (sig && sig.direction) ? sig.direction : 'none';
      sigClass = 'sig-untraded';
      badgeClass = 'badge-untraded';
      dirIcon = '⏸';
      badgeLabel = 'NOT TRADED';
      badgeTitle = `${asset.id} is not ticked in Settings > Trading, so the daily run skips it and this card is not updated. Tick it there to trade it again.`;
      body.metric = `<span class="text-slate">Last call: ${escapeHtml(lastCall)} · ${escapeHtml(String(sigDate))}</span>`;
      body.metricTitle = 'The last card made for this asset. It is old: nothing is run, journaled or posted for an asset you do not trade.';
      body.levels = [];
      body.strips = `<div class="untraded-note">Not run daily, no orders. Tick <strong>${escapeHtml(asset.id)}</strong> in Settings &gt; Trading to trade it again, then run it from the Target bar.</div>`;
      body.timeline = { cls: 'text-slate', icon: '⏸', text: 'Not updated daily', title: badgeTitle };
    }

    const isTargeted = HubState.selectedTargetAssets.has(asset.id);
    const targetRingClass = (HubState.selectedTargetAssets.size < HubState.assets.length && isTargeted) ? 'asset-card-targeted' : '';

    const card = document.createElement('div');
    card.className = `asset-card ${sigClass} ${targetRingClass} ${untraded ? 'asset-card-untraded' : ''}`;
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
        <div class="confidence-metric" ${body.metricTitle ? `title="${escapeHtml(body.metricTitle)}"` : ''}>${body.metric}</div>
      </div>

      <div class="asset-levels-grid" ${body.levels.length ? '' : 'style="display:none"'}>
        ${body.levels.map(l => `<div class="level-col" title="${escapeHtml(l.title || '')}"><span class="lvl-lbl">${l.lbl}</span><span class="lvl-val ${l.cls || 'text-slate'}">${l.val}</span></div>`).join('')}
      </div>

      ${body.strips}

      <div class="asset-timeline-bar">
        <div class="timeline-item" title="${escapeHtml(body.madeTitle || '')}">
          <span class="t-icon">📅</span>
          <span class="t-text">Made: ${sigDate}</span>
        </div>
        <div class="timeline-item ${body.timeline.cls}" title="${escapeHtml(body.timeline.title || '')}">
          <span class="t-icon">${body.timeline.icon}</span>
          <span class="t-text">${body.timeline.text}</span>
        </div>
      </div>

      <div class="asset-card-actions">
        <button class="btn btn-secondary btn-sm btn-view-fc" data-asset="${asset.id}" title="How this asset's strategy (evolved or network) decides">🧬 Strategy</button>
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
      switchTab('tab-evo');
      if (typeof selectEvoAsset === 'function') selectEvoAsset(asset.id);
    });

    card.querySelector('.btn-view-hist').addEventListener('click', () => {
      openHistoryModal(asset.id);
    });

    card.querySelector('.btn-dispatch-card').addEventListener('click', () => {
      dispatchDiscord(asset.id);
    });

    container.appendChild(card);
  });
}

