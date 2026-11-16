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
  const tunedAssets = (HubState.assets || []).map(a => String(a.id).toUpperCase());   // the registry (config/assets.json)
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
    const isHold = isBlocked && (sig.position_block_code === 'already_open' || sig.already_open);
    if (sig && (sig.direction === 'LONG' || sig.direction === 'SHORT') && (!isBlocked || isHold)) {
      activeCount++;
    } else {
      abstainCount++;
    }

    // Walk-forward accuracy only: the tuned-block backtest figure was measured on the data used to choose the
    // thresholds, so averaging it under an "out-of-sample" label overstated the model.
    // KNN-traded assets only: an asset on another module (evolved strategy) is not traded on the KNN's calls.
    if (matrixCardModule(sig) !== 'knn') return;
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
  if (avgAccSub) avgAccSub.textContent = countAcc > 0 ? `KNN-traded assets: ${provenCount} of ${countAcc} beat their baseline with confidence` : 'No asset is traded by the KNN';
}


// Per-asset gate file (core/gate_tuner.py, written by every Scenario 2): the directions (both since 2026-10-23), the backtest and each
// direction's replay on the held-out years; any other gate the file sets (older files) is listed too.
function tunedGatesStrip(t) {
  if (!t) return '';
  if (!t.trade || !t.params) {
    return `<div class="asset-tuned-strip" title="No setting made money on this asset's walk-forward history, so it is set to not trade until the next Scenario 2.">
      <div class="acc-badge"><span class="acc-icon">⚙️</span><span class="acc-title">Tuned gates</span><strong class="acc-value text-slate">not traded</strong></div></div>`;
  }
  const p = t.params, b = t.backtest || {};
  const onoff = (v) => (v ? 'on' : 'off');
  const dirs = { both: 'LONG + SHORT', long: 'LONG only', short: 'SHORT only' }[p.directions] || p.directions;
  const parts = [];
  if (p.conf_gate_by_regime) parts.push(`conf ${p.conf_gate_by_regime.map(onoff).join('/')}`);
  if (p.min_rr != null) parts.push(`R:R ≥ ${p.min_rr}`);
  if (p.tp_cap_pct != null) parts.push(p.tp_cap_pct > 0 ? `TP ${p.tp_cap_pct}%` : 'TP fan');
  if (p.min_agree != null) parts.push(`${p.min_agree}/7 agree`);
  const rp = t.directions_replay || {};
  const unseen = (rp.long && rp.short)
    ? `<span class="acc-detail">held-out years: LONG $${Math.round(rp.long.final_from_100)}, SHORT $${Math.round(rp.short.final_from_100)}, both $${Math.round((rp.both || {}).final_from_100)}</span>` : '';
  const tip = `Scenario 2 (${(t.tuned_at || '').slice(0, 10)}), walk-forward history ${(t.window || []).join(' to ')}: `
    + `${dirs}${parts.length ? ' (' + parts.join(', ') + ')' : ', every other gate at the global settings'}. `
    + `Backtest $100 -> $${b.final_from_100} (holding $${b.hold_from_100}), ${b.trades} trades, ${b.win_rate_pct}% won. `
    + `Every asset trades LONG and SHORT since 2026-10-23 (the per-asset LONG / SHORT-only pick lost money on test years); `
    + `the held-out figures replay each direction alone, for information.`;
  return `
    <div class="asset-tuned-strip" title="${tip}">
      <div class="acc-badge">
        <span class="acc-icon">⚙️</span>
        <span class="acc-title">Gates: ${dirs}</span>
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

// --- Matrix card per trade module ---
// Each asset is traded by one module (Settings: KNN or the evolved strategy; the pipeline sets sig.trade_module). The card's header,
// badge and buttons are shared; the size slot, the four levels, the record strips and the timeline come from that module, so a card
// shows only its own module's numbers. A new module adds an entry here (an unknown one shows the KNN body).
const MATRIX_CARD_MODULES = {
  knn: {
    tag: '<span class="module-tag module-knn" title="Traded by the KNN (Settings)">KNN</span>',
    body: knnCardBody,
  },
  evo: {
    tag: '<span class="module-tag module-evo" title="Traded by the evolved strategy (Settings); the KNN only draws the ranges">🧬 Strategy</span>',
    body: evoCardBody,
  },
};

function matrixCardModule(sig) {
  const m = String((sig && sig.trade_module) || 'knn').toLowerCase();
  return MATRIX_CARD_MODULES[m] ? m : 'knn';
}

function matrixSideColor(dir, isBlocked) {
  if (isBlocked) return 'text-amber';
  return dir === 'LONG' ? 'text-emerald' : (dir === 'SHORT' ? 'text-rose' : 'text-slate');
}

// Whole dollars above $1,000 (the matrix card is narrow); below that enough decimals for FX and copper (EUR_USD showed $1.12).
function matrixLevel(v) {
  return Number(v) > 1000 ? `$${Number(v).toLocaleString(undefined, {minimumFractionDigits: 0, maximumFractionDigits: 0})}` : fmtPriceLevel(v);
}

// KNN: confidence, the 21-day fan bracket (TP / SL / R:R), held-out accuracy and the per-asset gates, a 21-day target date.
function knnCardBody(asset, sig, c) {
  const { dir, isBlocked, blockCode, isRiskGate, mkt, badgeTitle } = c;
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
  } else if (dir === 'LONG' || dir === 'SHORT') {
    timelineInfo = `Target: ${targetDate} (21D)`;
  } else {
    timelineInfo = `Capital Preserved`;
  }

  const entryVal = (sig && sig.entry_price) ? sig.entry_price : (mkt.current_price || 0);
  const entryStr = entryVal > 0 ? matrixLevel(entryVal) : '--';

  // The averaged-fan bracket takes profit at the fan's P95 (P5 for a short), not at the median.
  const fanTp = sig && sig.bracket_rule === 'fan_p95_p5';
  const capTp = fanTp && sig.tp_capped;
  const tpLbl = capTp ? `TP (${dir === 'SHORT' ? '-' : '+'}${sig.tp_cap_pct}% cap)` : (fanTp ? (dir === 'SHORT' ? 'TP (P5)' : 'TP (P95)') : 'TP (P50)');
  const tpTitle = capTp ? `21-day take-profit capped at ${sig.tp_cap_pct}% from the entry (fan ${dir === 'SHORT' ? 'P5' : 'P95'}: ${sig.tp_fan_price})`
    : (fanTp ? (sig.bracket_source === 'slow6_bar21'
      ? '21-day take-profit: P95 (long) / P5 (short) of the 6 slower KNNs at bar 21, the rule the gate backtest replays'
      : '21-day take-profit: outer line of the averaged fan (P95 long / P5 short)') : '21-Day Median Target (P50)');
  const tpStr = (sig && sig.take_profit && (dir !== 'ABSTAIN' || isRiskGate)) ? matrixLevel(sig.take_profit) : '--';
  const slStr = (sig && sig.stop_loss && (dir !== 'ABSTAIN' || isRiskGate)) ? matrixLevel(sig.stop_loss) : '--';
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
      <div class="asset-accuracy-strip" title="Held-out years: the daily KNN's calls as MATLAB traded them (thresholds tuned on the TRAIN years only), scored on the validation + test years of this asset's picked year permutation, one trade per 21 days. Changes only after a Scenario 2.">
        <div class="acc-badge">
          <span class="acc-icon">🎯</span>
          <span class="acc-title">Held-out accuracy</span>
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

  const color = matrixSideColor(dir, isBlocked);
  return {
    metric: `<span class="text-dim">Confidence:</span> <span class="conf-val ${color}">${sig ? sig.confidence : '--'}%</span>`,
    levels: [
      { lbl: 'ENTRY', val: entryStr, cls: 'text-slate', title: 'Baseline entry reference price at signal generation' },
      { lbl: tpLbl, val: tpStr, cls: isRiskGate ? 'text-slate' : 'text-emerald', title: tpTitle },
      { lbl: 'SL (TAIL)', val: slStr, cls: isRiskGate ? 'text-slate' : 'text-rose', title: 'Adverse Tail Stop-Loss' },
      { lbl: 'R : R', val: rrStr, cls: isRiskGate ? 'text-amber' : 'text-indigo', title: isRiskGate && sig.risk_gate ? sig.risk_gate : 'Risk to Reward Ratio' },
    ],
    strips: accHtml,
    timeline: { text: timelineInfo, cls: color, icon: isBlocked ? '🛡️' : (isRiskGate ? '⚠️' : '⏱️'), title: badgeTitle || '21-Day forecast target horizon' },
    madeTitle: 'Prediction generation date',
    recordOpensBacktest: true,
  };
}

// Evolved strategy: the order in % of capital, the leverage to set, the margin and the stop; its record on the held-out years
// against holding the asset; what to trade today. No take-profit and no target date: it re-reads every closed bar and the
// position ends when it goes flat or changes side.
function evoCardBody(asset, sig, c) {
  const { dir, isBlocked, blockCode, mkt } = c;
  const e = (sig && sig.evo_strategy) || {};
  const ps = (sig && sig.position_size) || {};
  const today = e.today || {};
  const problem = !sig || !!e.problem;
  const trade = !problem && (dir === 'LONG' || dir === 'SHORT');
  const status = String((sig && sig.status_badge) || '');
  const closing = /^CLOSED? (LONG|SHORT)/.exec(status);
  const reason = (sig && (sig.close_recommendation || sig.governance_note || sig.actionable_reason)) || '';
  const pct = (v) => `${Number(v || 0).toFixed(2)}%`;
  const yr = (v) => (v == null ? '--' : `${Number(v) >= 0 ? '+' : ''}${Number(v).toFixed(1)}%`);
  const color = matrixSideColor(dir, isBlocked);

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
        ? `Margin in total, % of capital: the ${lev}x order takes ${pct(ps.order_margin_pct)}; add ${pct(ps.add_margin_pct)} to the position's margin so the stop comes before liquidation`
        : 'Margin, % of capital: the order itself at 1x; nothing to add') },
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
      <div class="asset-accuracy-strip" title="Yearly growth with trading costs and funding, against holding the asset. The strategy was fitted on the train years and picked on the validation years; the test years were never used.">
        <div class="acc-badge">
          <span class="acc-icon">🧬</span>
          <span class="acc-title">Held-out years</span>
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
  // What to trade today, and how long the strategy has held this side
  const todayCode = { open: 'OPEN', flip: 'FLIP', close: 'CLOSE', flat: 'STAY OUT', hold: 'KEEP', none: '--' }[today.code]
    || (today.code === 'resize' ? `${Number(today.delta_pct) > 0 ? 'ADD' : 'REDUCE'} ${Math.abs(Number(today.delta_pct || 0)).toFixed(2)}%` : '--');
  const held = (trade && e.since) ? `${dir} since ${e.since} (${e.bars_in_side} bar${Number(e.bars_in_side) === 1 ? '' : 's'})` : '';
  const nFlips = Math.round(Number(t.flips_per_year));
  const flips = t.flips_per_year != null ? `${nFlips} side change${nFlips === 1 ? '' : 's'} a year` : '';
  // The strategy's largest size in % of capital (its top position x the asset's share), not an "x" that reads like a leverage
  const share = Number(ps.share_pct || (e.sizing || {}).share_pct || 0);
  const largest = (e.max_leverage != null && share > 0) ? `largest order ${(Number(e.max_leverage) * share).toFixed(0)}% of capital` : '';
  const extra = [held, largest, flips].filter(Boolean);
  const todayText = problem ? (e.problem ? `Evolved strategy: ${e.problem}` : 'No strategy reading yet: run the asset') : (today.text || reason);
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
      ? `<span class="text-dim">Order:</span> <span class="conf-val ${color}">${pct(ps.order_pct)}</span> <span class="text-dim">of capital</span>`
      : '<span class="text-dim">Order:</span> <span class="conf-val text-slate">none</span>',
    metricTitle: trade ? `${dir} ${pct(ps.order_pct)} of capital: the position's value, the size you type in on the exchange (${Math.abs(Number(e.position || 0)).toFixed(2)}x of the asset's ${pct(ps.share_pct)} share)` : 'No position',
    levels,
    strips,
    timeline,
    madeTitle: `Card date; the strategy read the close of ${e.bar_date || '--'}`,
    recordOpensBacktest: false,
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

    // The card's body comes from the module that trades the asset (KNN, evolved strategy, ...)
    const mod = matrixCardModule(sig);
    const body = MATRIX_CARD_MODULES[mod].body(asset, sig, { dir, isBlocked, blockCode, isRiskGate, mkt, badgeTitle });
    if (body.badge) ({ sigClass, badgeClass, dirIcon, badgeLabel, badgeTitle } = body.badge);
    const sigDate = sig && sig.date ? sig.date : 'Recent';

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
          <span class="asset-name">${asset.name} ${MATRIX_CARD_MODULES[mod].tag}</span>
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

      <div class="asset-levels-grid">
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
    if (accStrip && body.recordOpensBacktest) {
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

