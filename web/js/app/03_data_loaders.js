// --- API Calls & Data Loaders ---

async function loadAssetsMatrix() {
  try {
    const [res] = await Promise.all([fetch('/api/assets'), loadModuleRows()]);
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
// shows only its own module's numbers. A new module adds an entry here (an unknown one shows the KNN body) and a way to save the choice
// in switchTradeModule (today the choice is Settings' evo_assets: an asset is on the strategy when listed, else on the KNN).
const MATRIX_CARD_MODULES = {
  knn: {
    label: 'KNN',
    name: 'the KNN',
    body: knnCardBody,
    available: () => true,
  },
  evo: {
    label: '🧬 Strategy',
    name: 'the evolved strategy',
    body: evoCardBody,
    // an asset with no strategy file (NIKKEI) cannot be put on it
    available: (assetId) => { const r = (HubState.evoRows || {})[assetId]; return !r || !!r.has_strategy; },
  },
};

// The module selector under the asset's name: who trades the asset, changed right here (the same setting as Settings' table)
function matrixModuleSwitch(assetId, mod) {
  const opts = Object.entries(MATRIX_CARD_MODULES).map(([key, m]) => {
    const ok = key === mod || m.available(assetId);
    return `<option value="${key}" ${key === mod ? 'selected' : ''} ${ok ? '' : 'disabled'}>${m.label}${ok ? '' : ' (none on file)'}</option>`;
  }).join('');
  return `<select class="module-tag module-select module-${mod}" data-module-asset="${assetId}" aria-label="Who trades ${assetId}"
    title="Who trades ${assetId}: ${MATRIX_CARD_MODULES[mod].name}. Change it here or in Settings.">${opts}</select>`;
}

// Who trades each asset (GET /api/evo/strategies): has a strategy file, picked, and both modules' record on the held-out years
async function loadModuleRows() {
  try {
    const res = await fetch('/api/evo/strategies');
    if (!res.ok) return;
    const data = await res.json();
    HubState.evoRows = {};
    (data.strategies || []).forEach((r) => { HubState.evoRows[r.asset] = r; });
  } catch (err) {
    // the selector then allows every module; the server refuses an asset without a strategy file
  }
}

async function switchTradeModule(assetId, to, sel) {
  const rows = HubState.evoRows || {};
  const evo = new Set(Object.values(rows).filter((x) => x.selected).map((x) => x.asset));
  if (!Object.keys(rows).length) {
    HubState.assets.forEach((a) => { if (matrixCardModule(HubState.signalsCache[a.id]) === 'evo') evo.add(a.id); });
  }
  const from = evo.has(assetId) ? 'evo' : 'knn';
  if (from === to) return;
  if (to === 'evo') evo.add(assetId); else evo.delete(assetId);
  const r = rows[assetId] || {};
  const pct = (v) => (v == null ? 'n/a' : `${v > 0 ? '+' : ''}${Number(v).toFixed(1)}%`);
  const rec = (m) => `validation ${pct(((r[m] || {}).validation || {}).growth)}, test ${pct(((r[m] || {}).test || {}).growth)}`;
  const lines = [];
  if (r.evo || r.knn) {
    lines.push('Growth a year on its held-out years:', `  Strategy: ${rec('evo')}`, `  KNN: ${rec('knn')}`);
    if (r.hold) lines.push(`  Hold: validation ${pct(r.hold.validation)}, test ${pct(r.hold.test)}`);
    lines.push(`  Better on both: ${{ evo: 'the strategy', knn: 'the KNN', mixed: 'neither (mixed)' }[r.verdict] || 'not compared yet'}`, '');
  }
  const effect = to === 'evo'
    ? `The card changes now. From the next run the strategy trades ${assetId}: an open KNN trade on it is handed to the strategy. `
      + 'Until the asset is run, its card may say NO TRADE (the strategy must have read the last closed bar).'
    : `The card changes now. From the next run the KNN trades ${assetId}. An open strategy trade on it is still closed by the `
      + "strategy's own rule (when it goes flat or changes side).";
  // the capital is split evenly over the strategy assets, so every strategy card's order changes with their number
  const nOld = evo.size + (to === 'evo' ? -1 : 1);
  const share = (n) => (n > 0 ? `${(100 / n).toFixed(2)}%` : '-');
  const split = `Strategy assets: ${nOld} -> ${evo.size}, so each one's share of the capital goes from ${share(nOld)} to ${share(evo.size)} `
    + '(every strategy card resizes).';
  const ok = window.confirm(`Trade ${assetId} with ${MATRIX_CARD_MODULES[to].name} instead of ${MATRIX_CARD_MODULES[from].name}?\n\n`
    + `${lines.join('\n')}\n${effect}\n\n${split}`);
  if (!ok) {
    if (sel) sel.value = from;
    return;
  }
  if (sel) sel.disabled = true;
  try {
    const res = await fetch('/api/settings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ trade_module: evo.size ? 'evo' : 'knn', evo_assets: [...evo] }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || res.status);
    if (data.settings) HubState.settings = data.settings;
    if (rows[assetId]) rows[assetId].selected = to === 'evo';
    // this card at once; the others follow in the background (their share of the capital changed; ~45 s for all assets)
    try {
      const one = await (await fetch(`/api/assets/${encodeURIComponent(assetId)}/signal`)).json();
      if (one && one.last_signal) HubState.signalsCache[assetId] = one.last_signal;
      const a = HubState.assets.find((x) => x.id === assetId);
      if (a && one && one.historical_accuracy) a.historical_accuracy = one.historical_accuracy;
      renderAssetsGrid();
      updateHeaderStats();
    } catch (err) {
      // the full reload below redraws it
    }
    showToast(`${assetId} is now traded by ${MATRIX_CARD_MODULES[to].name}. The other strategy cards update in the background.`);
    loadAssetsMatrix();
    if (typeof loadEvoStrategies === 'function') loadEvoStrategies();     // keep the Settings table in step
  } catch (err) {
    showToast(`Not changed: ${err.message || err}`, 'error');
    if (sel) {
      sel.value = from;
      sel.disabled = false;
    }
  }
}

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
// The strategy's order as placed, in % of capital. A signal built by a server that predates these fields (running since before an
// update) has no order_pct / total_margin_pct: derive them from the position's value and the leverage to set (margin = the order
// itself at 1x or less, else up to the asset's whole share), so the card never shows a 0.00% order.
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
      ? `<span class="text-dim">Order:</span> <span class="conf-val ${color}">${pct(ps.order_pct)}</span> <span class="text-dim">= ${usd(ps.order_pct)}</span>`
      : '<span class="text-dim">Order:</span> <span class="conf-val text-slate">none</span>',
    metricTitle: trade ? `${dir} ${pct(ps.order_pct)} of capital = ${usd(ps.order_pct)} of ${usd(100)}: the position's value, the size you type in on the exchange (${Math.abs(Number(e.position || 0)).toFixed(2)}x of the asset's ${pct(ps.share_pct)} share)` : 'No position',
    levels,
    strips,
    timeline,
    madeTitle: `Card date; the strategy read the close of ${e.bar_date || '--'}`,
    recordOpensBacktest: false,
  };
}

// The line under the matrix title: which module trades how many assets, and where to change it
function renderModuleSummary() {
  const el = document.getElementById('matrix-module-summary');
  if (!el) return;
  const by = {};
  HubState.assets.forEach((a) => {
    const m = matrixCardModule(HubState.signalsCache[a.id]);
    (by[m] = by[m] || []).push(a.id);
  });
  const parts = Object.keys(MATRIX_CARD_MODULES).filter((m) => by[m]).sort((a, b) => by[b].length - by[a].length).map((m) => {
    const ids = by[m];
    const list = ids.length <= 4 ? ` (${ids.join(', ')})` : '';
    return `<strong>${MATRIX_CARD_MODULES[m].label}</strong> on ${ids.length} asset${ids.length === 1 ? '' : 's'}${list}`;
  });
  el.innerHTML = `Trade modules: ${parts.join(' · ') || 'none yet'}. Change an asset's module with the selector under its name `
    + `(or in Settings). <a href="#guide-sec-evo" onclick="switchTab('tab-guide')" class="matrix-module-link">How the modules work &rarr;</a>`;
}

function renderAssetsGrid() {
  const container = document.getElementById('assets-grid');
  if (!container) return;
  renderModuleSummary();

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
          <span class="asset-name">${asset.name} ${matrixModuleSwitch(asset.id, mod)}</span>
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

    const modSel = card.querySelector('.module-select');
    if (modSel) modSel.addEventListener('change', () => switchTradeModule(asset.id, modSel.value, modSel));

    card.querySelector('.btn-dispatch-card').addEventListener('click', () => {
      dispatchDiscord(asset.id);
    });

    container.appendChild(card);
  });
}

