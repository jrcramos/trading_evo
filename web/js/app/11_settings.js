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
    const cfgCapAsset = document.getElementById('cfg-capital-per-asset');
    if (cfgCapAsset && HubState.settings.capital_per_asset) cfgCapAsset.value = HubState.settings.capital_per_asset;
    const cfgMinLev = document.getElementById('cfg-min-exchange-leverage');
    if (cfgMinLev && HubState.settings.min_exchange_leverage) cfgMinLev.value = HubState.settings.min_exchange_leverage;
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
    const cfgTrendFilter = document.getElementById('cfg-trend-filter');
    if (cfgTrendFilter) cfgTrendFilter.checked = HubState.settings.trend_filter_enabled === true;
    loadEvoStrategies();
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
    const cfgAutoBkOn = document.getElementById('cfg-auto-backup-enabled');
    const cfgAutoBkJob = document.getElementById('cfg-auto-backup-on-job');
    const cfgAutoBkType = document.getElementById('cfg-auto-backup-type');
    const cfgAutoBkKeep = document.getElementById('cfg-auto-backup-keep');
    if (cfgAutoBkOn) cfgAutoBkOn.checked = HubState.settings.auto_backup_enabled !== false;
    if (cfgAutoBkJob) cfgAutoBkJob.checked = HubState.settings.auto_backup_on_job_complete !== false;
    if (cfgAutoBkType && HubState.settings.auto_backup_type) cfgAutoBkType.value = HubState.settings.auto_backup_type;
    if (cfgAutoBkKeep && HubState.settings.auto_backup_keep_count != null) cfgAutoBkKeep.value = HubState.settings.auto_backup_keep_count;

    const cfgKey = document.getElementById('cfg-api-key');
    if (cfgKey) {
      cfgKey.value = HubState.apiKey || HubState.settings.api_key || '';
    }
  } catch (err) {
    console.error('Failed to load settings:', err);
  }
}

// Who trades each asset (GET /api/evo/strategies): one row per asset with a KNN / strategy choice, both modules' growth on the
// validation and test years and the verdict (core/evo_compare.py). trade_module is derived on save: 'evo' when any asset is on it.
function renderEvoTable(data) {
  const body = document.getElementById('cfg-evo-assets');
  const note = document.getElementById('cfg-evo-compare-note');
  if (!body) return;
  const rows = data.strategies || [];
  const pct = v => (v == null ? 'n/a' : `${v > 0 ? '+' : ''}${Number(v).toFixed(1)}%`);
  const cmp = data.compare;
  if (note) {
    if (!cmp) {
      note.textContent = 'No comparison yet: press "Recompute the comparison" (about 30 seconds).';
    } else {
      const k = cmp.knn_setup || {};
      note.textContent = `Comparison of ${String(cmp.built_at || '').slice(0, 10)}. KNN replayed at ${k.leverage}x, margin ${k.margin_pct}% `
        + `(crypto ${k.crypto_margin_pct}%)${k.trend_sizing ? ' with trend sizing' : ''}${k.longs_only ? ', longs only (shorts are off)' : ''}.`
        + (data.compare_stale ? ' A strategy file changed since: recompute it.' : '')
        + ` The strategy is better on both held-out sets for: ${(data.recommended || []).join(', ') || 'none'}.`;
    }
  }
  body.textContent = '';
  rows.forEach(r => {
    const tr = document.createElement('tr');
    const td = (text, title) => {
      const c = document.createElement('td');
      c.textContent = text;
      if (title) c.title = title;
      tr.appendChild(c);
      return c;
    };
    td(r.asset);
    // Currently trading (2026-11-21): only the ticked assets run in the daily Scenario 1, journal and post
    const trCell = document.createElement('td');
    trCell.style.textAlign = 'center';
    const chk = document.createElement('input');
    chk.type = 'checkbox';
    chk.className = 'cfg-traded-asset';
    chk.dataset.asset = r.asset;
    chk.checked = r.traded !== false;
    chk.style.cssText = 'accent-color: var(--color-cyan); width: 16px; height: 16px;';
    trCell.appendChild(chk);
    tr.appendChild(trCell);
    const selCell = document.createElement('td');
    const sel = document.createElement('select');
    sel.className = 'text-input cfg-evo-asset';
    sel.dataset.asset = r.asset;
    // A best-so-far strategy that fails the fair bar (2026-11-23) is never picked by "Use the better module": only by hand.
    const fails = r.has_strategy && r.passes_fair_bar === false;
    sel.dataset.verdict = fails ? 'fails' : (r.verdict || '');
    sel.style.cssText = 'min-width: 150px; padding: 4px 6px;';
    const optK = new Option('KNN', 'knn');
    const optE = new Option('Evolved strategy', 'evo');
    sel.add(optK);
    sel.add(optE);
    if (!r.has_strategy) {
      optE.disabled = true;
      optE.text = 'Evolved strategy (none on file)';
    } else if (fails) {
      optE.text = 'Evolved strategy (fails the bar)';
    }
    sel.value = r.selected ? 'evo' : 'knn';
    selCell.appendChild(sel);
    tr.appendChild(selCell);
    // one line per module, the larger of strategy / KNN in bold
    const lines = (cell, items) => {
      cell.style.whiteSpace = 'nowrap';
      items.forEach(([label, text, bold, color]) => {
        const div = document.createElement('div');
        div.textContent = `${label} ${text}`;
        if (bold) div.style.fontWeight = '700';
        if (color) div.style.color = color;
        cell.appendChild(div);
      });
    };
    ['validation', 'test'].forEach(role => {
      const e = ((r.evo || {})[role] || {}).growth;
      const k = ((r.knn || {})[role] || {}).growth;
      const h = (r.hold || {})[role];
      const c = td('', `Growth a year on the ${role} years`);
      const eWins = r.has_strategy && e != null && k != null && e > k;
      lines(c, [['Strategy', r.has_strategy ? pct(e) : '—', eWins], ['KNN', pct(k), !eWins && k != null && r.has_strategy],
                ['Hold', h == null ? '—' : pct(h), false, 'var(--text-muted)']]);
    });
    const v = r.verdict;
    const vCell = td(v === 'evo' ? 'Strategy' : v === 'knn' ? 'KNN' : v === 'mixed' ? 'Mixed' : '—',
      v === 'mixed' ? 'Each module wins one of the two held-out sets' : '');
    if (v === 'evo' && !fails) vCell.style.color = 'var(--emerald)';
    vCell.style.fontWeight = '600';
    if (fails) {
      const w = document.createElement('div');
      w.textContent = 'Fails the bar';
      w.style.cssText = 'color: var(--amber, #f59e0b); font-weight: 600; font-size: 0.85em;';
      w.title = 'Best strategy found so far, but it did not beat holding the asset on the train, validation and test years without '
        + 'a deeper fall. It trades only if you pick it here.';
      vCell.appendChild(w);
    }
    const rd = r.reading;
    const nowCell = td('');
    if (rd && r.has_strategy) {
      lines(nowCell, [[rd.direction, `${Number(rd.position).toFixed(2)}x`, false,
        rd.direction === 'LONG' ? 'var(--emerald)' : rd.direction === 'SHORT' ? 'var(--crimson)' : ''],
        ['bar', String(rd.bar_date || '').slice(5), false, 'var(--text-muted)']]);
    } else {
      nowCell.textContent = '—';
    }
    body.appendChild(tr);
  });
}

async function loadEvoStrategies() {
  try {
    const res = await fetch('/api/evo/strategies');
    renderEvoTable(await res.json());
  } catch (err) {
    console.error('Failed to load the evolved strategies:', err);
  }
}

document.addEventListener('click', async (e) => {
  if (e.target && e.target.id === 'cfg-evo-use-better') {
    document.querySelectorAll('.cfg-evo-asset').forEach(sel => {
      sel.value = sel.dataset.verdict === 'evo' ? 'evo' : 'knn';
    });
    showToast('Picked the better module on every asset. Press Save to keep it.');
  }
  if (e.target && e.target.id === 'cfg-evo-rebuild') {
    const btn = e.target;
    btn.disabled = true;
    const label = btn.textContent;
    btn.textContent = 'Recomputing...';
    try {
      const res = await fetch('/api/evo/compare', { method: 'POST' });
      const data = await res.json();
      if (res.ok) {
        // keep the choices on screen that are not saved yet
        const chosen = {};
        document.querySelectorAll('.cfg-evo-asset').forEach(sel => { chosen[sel.dataset.asset] = sel.value; });
        renderEvoTable(data);
        document.querySelectorAll('.cfg-evo-asset').forEach(sel => {
          if (chosen[sel.dataset.asset] && !sel.querySelector(`option[value="${chosen[sel.dataset.asset]}"]`).disabled) {
            sel.value = chosen[sel.dataset.asset];
          }
        });
      } else {
        showToast(`Comparison failed: ${data.detail || res.status}`);
      }
    } catch (err) {
      console.error('Comparison failed:', err);
    } finally {
      btn.disabled = false;
      btn.textContent = label;
    }
  }
});

async function savePortfolioSettings(e) {
  e.preventDefault();
  const evoAssets = Array.from(document.querySelectorAll('.cfg-evo-asset')).filter(c => c.value === 'evo').map(c => c.dataset.asset);
  const tradeModule = evoAssets.length ? 'evo' : 'knn';     // one choice per asset: the module is on when any asset uses it
  const capital = parseFloat(document.getElementById('cfg-capital').value);
  const tradedBoxes = Array.from(document.querySelectorAll('.cfg-traded-asset'));
  const tradedAssets = tradedBoxes.filter(c => c.checked).map(c => c.dataset.asset);
  const capPerAssetRaw = parseFloat(document.getElementById('cfg-capital-per-asset')?.value ?? '100');
  const capitalPerAsset = Number.isFinite(capPerAssetRaw) && capPerAssetRaw > 0 ? capPerAssetRaw : 100;
  const minLevRaw = parseInt(document.getElementById('cfg-min-exchange-leverage')?.value ?? '2', 10);
  const minExchangeLeverage = Number.isFinite(minLevRaw) ? Math.min(Math.max(minLevRaw, 1), 10) : 2;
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
  const trendOn = document.getElementById('cfg-trend-sizing')?.checked ?? true;
  const trendFilter = document.getElementById('cfg-trend-filter')?.checked ?? false;
  const trendUpRaw = parseFloat(document.getElementById('cfg-trend-up')?.value ?? '1.5');
  const trendDownRaw = parseFloat(document.getElementById('cfg-trend-down')?.value ?? '0.5');
  const trendUp = Number.isFinite(trendUpRaw) ? Math.min(Math.max(trendUpRaw, 0.1), 3) : 1.5;
  const trendDown = Number.isFinite(trendDownRaw) ? Math.min(Math.max(trendDownRaw, 0.1), 3) : 0.5;
  const tpCapRaw = parseFloat(document.getElementById('cfg-tp-cap')?.value ?? '0');
  const tpCap = Number.isFinite(tpCapRaw) ? Math.min(Math.max(tpCapRaw, 0), 100) : 0;
  const autoBkEnabled = document.getElementById('cfg-auto-backup-enabled')?.checked ?? true;
  const autoBkOnJob = document.getElementById('cfg-auto-backup-on-job')?.checked ?? true;
  const autoBkType = document.getElementById('cfg-auto-backup-type')?.value || 'essential';
  const autoBkKeepRaw = parseInt(document.getElementById('cfg-auto-backup-keep')?.value || '14', 10);
  const autoBkKeep = Number.isFinite(autoBkKeepRaw) ? Math.min(Math.max(autoBkKeepRaw, 1), 365) : 14;

  try {
    const res = await fetch('/api/settings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        capital,
        capital_per_asset: capitalPerAsset,
        min_exchange_leverage: minExchangeLeverage,
        ...(tradedBoxes.length ? { traded_assets: tradedAssets } : {}),
        default_leverage: leverage,
        risk_per_trade_pct: risk,
        margin_pct_per_trade: marginPct,
        crypto_margin_pct_per_trade: cryptoMarginPct,
        auto_run_enabled: autoEnabled,
        auto_run_time: autoTime,
        trade_monitor_enabled: tradeMonEnabled,
        trade_monitor_interval_minutes: tradeMonInterval,
        auto_backup_enabled: autoBkEnabled,
        auto_backup_on_job_complete: autoBkOnJob,
        auto_backup_type: autoBkType,
        auto_backup_keep_count: autoBkKeep,
        max_open_per_cluster: maxOpenCluster,
        shorts_mode: shortsMode,
        short_probe_scale: shortProbeScale,
        timescale_fan_enabled: timescaleFan,
        timescale_agreement_gate: timescaleGate,
        fan_min_risk_reward: fanMinRr,
        take_profit_cap_pct: tpCap,
        tuned_gates_enabled: tunedGates,
        trend_sizing_enabled: trendOn,
        trend_filter_enabled: trendFilter,
        trend_size_up: trendUp,
        trend_size_down: trendDown,
        trade_module: tradeModule,
        evo_assets: evoAssets,
      }),
    });
    const data = await res.json();
    if (data.success) {
      HubState.settings = data.settings;
      loadEvoStrategies();
      if (tradedBoxes.length && typeof applyTradedFromSettings === 'function') applyTradedFromSettings(tradedAssets);
      showToast('System and portfolio settings saved!');
    } else {
      // FastAPI's validation errors are a list of { loc, msg }: name the field and the rule, not raw JSON
      const detail = Array.isArray(data.detail)
        ? data.detail.map(d => `${(d.loc || []).slice(-1)[0] || 'value'}: ${d.msg}`).join('; ')
        : (typeof data.detail === 'string' ? data.detail : (data.detail ? JSON.stringify(data.detail) : ''));
      showToast(detail ? `Settings not saved: ${detail}` : 'Settings not saved', 'error');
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
  const statusBadge = document.getElementById('auto-backup-status-badge');
  const savePolicyBtn = document.getElementById('btn-save-auto-backup-policy');
  const runAutoNowBtn = document.getElementById('btn-run-auto-backup-now');
  const uploadInput = document.getElementById('input-upload-backup');

  if (typeSelect && assetGroup) {
    typeSelect.addEventListener('change', () => {
      assetGroup.style.display = typeSelect.value === 'models' ? 'block' : 'none';
    });
  }

  async function loadBackupPolicy() {
    if (!statusBadge) return;
    try {
      const res = await fetch('/api/backups/policy');
      if (!res.ok) return;
      const p = await res.json();
      const enabled = p.auto_backup_enabled !== false;
      const lastDate = p.last_backup_date || 'Pending today';
      statusBadge.textContent = enabled
        ? `Auto-Backup: Active (${p.auto_backups_count || 0}/${p.auto_backup_keep_count || 14} kept • Last: ${lastDate})`
        : 'Auto-Backup: Disabled';
      statusBadge.style.background = enabled ? 'rgba(16, 185, 129, 0.16)' : 'rgba(148, 163, 184, 0.16)';
      statusBadge.style.color = enabled ? '#10b981' : '#94a3b8';
      statusBadge.style.borderColor = enabled ? 'rgba(16, 185, 129, 0.35)' : 'rgba(148, 163, 184, 0.35)';
    } catch (e) {
      // Ignore transient status fetch error
    }
  }

  async function loadBackups() {
    if (!listBody) return;
    loadBackupPolicy();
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
        const isAuto = String(b.note || '').startsWith('[Auto]');
        const autoTag = isAuto
          ? ' <span class="badge" style="background: rgba(56, 189, 248, 0.14); color: #38bdf8; border: 1px solid rgba(56, 189, 248, 0.35); padding: 1px 5px; border-radius: 4px; font-size: 0.7rem;">AUTO</span>'
          : '';
        
        const dateStr = (b.created_at || b.modified_at || '').substring(0, 19).replace('T', ' ');

        return `
          <tr style="border-bottom: 1px solid var(--border-subtle);">
            <td style="padding: 10px 12px; font-family: monospace; font-weight: 600; color: var(--text-normal);">
              ${escapeHtml(b.filename)}
            </td>
            <td style="padding: 10px 12px;">${typeBadge}${autoTag}</td>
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

  if (savePolicyBtn) {
    savePolicyBtn.addEventListener('click', async () => {
      const autoBkEnabled = document.getElementById('cfg-auto-backup-enabled')?.checked ?? true;
      const autoBkOnJob = document.getElementById('cfg-auto-backup-on-job')?.checked ?? true;
      const autoBkType = document.getElementById('cfg-auto-backup-type')?.value || 'essential';
      const autoBkKeepRaw = parseInt(document.getElementById('cfg-auto-backup-keep')?.value || '14', 10);
      const autoBkKeep = Number.isFinite(autoBkKeepRaw) ? Math.min(Math.max(autoBkKeepRaw, 1), 365) : 14;
      savePolicyBtn.disabled = true;
      try {
        const resp = await fetch('/api/settings', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            ...(HubState.apiKey ? { 'X-API-Key': HubState.apiKey } : {})
          },
          body: JSON.stringify({
            auto_backup_enabled: autoBkEnabled,
            auto_backup_on_job_complete: autoBkOnJob,
            auto_backup_type: autoBkType,
            auto_backup_keep_count: autoBkKeep,
          })
        });
        const data = await resp.json();
        if (resp.ok && data.success) {
          HubState.settings = data.settings;
          showToast('Automated backup policy saved!');
          loadBackupPolicy();
        } else {
          showToast(data.detail || 'Failed to save backup policy', 'error');
        }
      } catch (err) {
        showToast('Error saving backup policy: ' + err.message, 'error');
      } finally {
        savePolicyBtn.disabled = false;
      }
    });
  }

  if (runAutoNowBtn) {
    runAutoNowBtn.addEventListener('click', async () => {
      runAutoNowBtn.disabled = true;
      runAutoNowBtn.textContent = '⏳ Running...';
      try {
        const resp = await fetch('/api/backups/auto-run', {
          method: 'POST',
          headers: {
            ...(HubState.apiKey ? { 'X-API-Key': HubState.apiKey } : {})
          }
        });
        const data = await resp.json();
        if (resp.ok && data.success) {
          showToast(`Auto-backup created: ${data.filename} (${data.size_mb} MB)`);
          if (feedback) {
            const prunedMsg = data.pruned_count ? `, pruned ${data.pruned_count} older auto snapshot(s)` : '';
            feedback.textContent = `✅ Automated snapshot '${data.filename}' created (${data.files_count} files, ${data.size_mb} MB${prunedMsg}).`;
            feedback.className = 'test-feedback text-emerald';
          }
          loadBackups();
        } else {
          showToast(data.detail || 'Auto-backup failed', 'error');
        }
      } catch (err) {
        showToast('Error running auto-backup: ' + err.message, 'error');
      } finally {
        runAutoNowBtn.disabled = false;
        runAutoNowBtn.textContent = '▶ Run Auto-Backup Now';
      }
    });
  }

  if (uploadInput) {
    uploadInput.addEventListener('change', async () => {
      const file = uploadInput.files && uploadInput.files[0];
      if (!file) return;
      const formData = new FormData();
      formData.append('file', file);
      try {
        const resp = await fetch('/api/backups/upload', {
          method: 'POST',
          headers: {
            ...(HubState.apiKey ? { 'X-API-Key': HubState.apiKey } : {})
          },
          body: formData
        });
        const data = await resp.json();
        if (resp.ok && data.success) {
          showToast(`Imported backup: ${data.filename} (${data.size_mb} MB)`);
          loadBackups();
        } else {
          showToast(data.detail || 'Failed to upload backup', 'error');
        }
      } catch (err) {
        showToast('Error uploading backup: ' + err.message, 'error');
      } finally {
        uploadInput.value = '';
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

