// ============================================================================================================
// Strategies tab, evolved and network (user 2026-12-03: "a tab that clearly shows each evolutionary algo trained for each asset and what it does
// and how it works ... i have no clue how long short are decided").
// Data: GET /api/evo/explain (core/evo_explain.py), chart: GET /api/evo/{asset}/chart.png. Read-only.
// Since 2026-12-11 an asset's strategy may be a network (the Retrain trains both and keeps the best): same rule, a network in place
// of the weight per input; structure.kind says which, and the texts below follow it.
// ============================================================================================================

const EvoTab = { data: null, selected: null };

function evoEsc(s) {
  return String(s == null ? '' : s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
const evoPct = (x, d = 1) => (x == null || !isFinite(x) ? '--' : `${x >= 0 ? '+' : ''}${Number(x).toFixed(d)}%`);
const evoSideColor = (d) => (d === 'LONG' ? '#10B981' : d === 'SHORT' ? '#F43F5E' : '#94A3B8');
const evoIsNet = (a) => ((a && a.structure) || {}).kind === 'network';
const evoNetForm = (s) => {
  const h = (s.hidden_units || [])[0];
  return h ? `one hidden layer of ${h} units` : 'linear (one weight per input)';
};

async function loadEvoStrategies(force = false) {
  const root = document.getElementById('evo-tab-body');
  if (!root) return;
  if (!EvoTab.data || force) {
    root.innerHTML = '<div style="padding: 24px; color: #94A3B8;">Loading the strategies...</div>';
    try {
      const res = await fetch('/api/evo/explain');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      EvoTab.data = (await res.json()).assets || [];
    } catch (e) {
      root.innerHTML = `<div style="padding: 24px; color: #F43F5E;">Could not load the strategies (${evoEsc(e.message)}).</div>`;
      return;
    }
  }
  const list = EvoTab.data;
  if (!list.length) {
    root.innerHTML = '<div style="padding: 24px; color: #94A3B8;">No asset has a strategy file yet (models/evo). Train one: tick the asset and press Retrain (evolution and networks).</div>';
    return;
  }
  if (!EvoTab.selected || !list.find((a) => a.asset === EvoTab.selected)) {
    EvoTab.selected = (list.find((a) => a.on_module) || list[0]).asset;
  }
  root.innerHTML = evoOverviewHtml(list) + '<div id="evo-detail"></div>';
  renderEvoDetail();
}

function selectEvoAsset(a) {
  EvoTab.selected = a;
  document.querySelectorAll('.evo-row').forEach((r) => r.classList.toggle('evo-row-active', r.dataset.asset === a));
  renderEvoDetail();
  const d = document.getElementById('evo-detail');
  if (d) d.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function evoOverviewHtml(list) {
  const rows = list.map((a) => {
    const r = a.reading || {};
    const t = (a.stats || {}).test || {};
    const beat = t.growth != null && t.hold != null && t.growth > t.hold;
    const fam = (a.drivers && a.drivers.families) ? Object.entries(a.drivers.families)[0] : null;
    const pos = r.position == null ? '--' : `${r.position >= 0 ? '+' : ''}${Number(r.position).toFixed(2)}x`;
    return `<tr class="evo-row${a.asset === EvoTab.selected ? ' evo-row-active' : ''}" data-asset="${evoEsc(a.asset)}" onclick="selectEvoAsset('${evoEsc(a.asset)}')">
      <td><strong>${evoEsc(a.asset)}</strong></td>
      <td>${a.traded ? '<span class="evo-chip evo-chip-on">Traded</span>' : '<span class="evo-chip">not traded</span>'}${evoIsNet(a) ? ' <span class="evo-chip" title="trained by Adam on the same rule">network</span>' : ''}${a.passes_fair_bar ? '' : ' <span class="evo-chip evo-chip-weak">fails the bar</span>'}</td>
      <td style="color: ${evoSideColor(r.direction)}; font-weight: 700;">${a.reading_note ? `<span style="color:#F59E0B; font-weight:600;" title="${evoEsc(a.reading_note)}">run the asset</span>` : evoEsc(r.direction || '--')}</td>
      <td>${pos}</td>
      <td>${evoEsc(r.since || '--')}${r.bars_in_side ? ` <span style="color:#64748B;">(${r.bars_in_side} bars)</span>` : ''}</td>
      <td style="color: ${beat ? '#10B981' : '#F59E0B'};">${evoPct(t.growth)} <span style="color:#64748B;">vs hold ${evoPct(t.hold)}</span></td>
      <td>${(a.structure || {}).n_members || 1}</td>
      <td>${fam ? `${evoEsc(fam[0])} <span style="color:${fam[1] >= 0 ? '#10B981' : '#F43F5E'};">${fam[1] >= 0 ? 'long' : 'short'}</span>` : '<span style="color:#64748B;">after the next run</span>'}</td>
    </tr>`;
  }).join('');
  return `<div class="panel-box" style="margin-bottom: 18px;">
    <h3 class="evo-h3">Every asset's strategy today <span class="evo-sub">click a row for how it decided</span></h3>
    <div style="overflow-x: auto;"><table class="evo-table">
      <thead><tr><th>Asset</th><th>Module</th><th>Side</th><th>Position</th><th>Since</th><th>Test years (a year)</th><th>Members</th><th>Strongest push today</th></tr></thead>
      <tbody>${rows}</tbody></table></div>
    <p class="evo-note">Position = size in units of the asset's own capital (+0.80x = a long worth 80% of it; 2.0x = twice it, needs 2x leverage). Test years were never used to fit or pick the strategy.</p>
  </div>`;
}

function evoBar(value, maxAbs, label, sub) {
  const w = maxAbs > 0 ? Math.min(50, Math.abs(value) / maxAbs * 50) : 0;
  const col = value >= 0 ? '#10B981' : '#F43F5E';
  const left = value >= 0 ? 50 : 50 - w;
  return `<div class="evo-bar-row"><div class="evo-bar-label" title="${evoEsc(sub || '')}">${label}</div>
    <div class="evo-bar-track"><div class="evo-bar-mid"></div><div style="position:absolute; left:${left}%; width:${w}%; top:3px; bottom:3px; background:${col}; border-radius:3px;"></div></div>
    <div class="evo-bar-val" style="color:${col};">${value >= 0 ? '+' : ''}${value.toFixed(3)}</div></div>`;
}

function renderEvoDetail() {
  const host = document.getElementById('evo-detail');
  const a = (EvoTab.data || []).find((x) => x.asset === EvoTab.selected);
  if (!host || !a) return;
  const r = a.reading || {};
  const s = a.structure || {};
  const d = a.drivers;
  const st = a.stats || {};
  const side = a.reading ? (r.direction || 'FLAT') : '--';      // no reading (or the replaced strategy's): no side to show

  // 1. today's decision in words
  const members = (d && d.members) || [];
  const nL = members.filter((m) => m.position > 0).length;
  const nS = members.filter((m) => m.position < 0).length;
  const nF = members.length - nL - nS;
  const posTxt = r.position == null ? '--' : `${r.position >= 0 ? '+' : ''}${Number(r.position).toFixed(2)}x`;
  const decision = `<div class="evo-decision" style="border-color:${evoSideColor(side)};">
    <div style="font-size: 1.5rem; font-weight: 800; color:${evoSideColor(side)};">${evoEsc(a.asset)}: ${evoEsc(side)} ${posTxt}</div>
    ${a.reading ? `<div style="color:#CBD5E1; margin-top: 4px;">After the close of <strong>${evoEsc(r.bar_date || '--')}</strong>; ${evoEsc(side)} since ${evoEsc(r.since || '--')} (${r.bars_in_side || 0} bars); the bar before ${r.previous_position == null ? '--' : (r.previous_position >= 0 ? '+' : '') + Number(r.previous_position).toFixed(2) + 'x'}.</div>`
      : `<div style="color:#F59E0B; margin-top: 4px;">${evoEsc(a.reading_note || 'No reading yet: run the asset.')}</div>`}
    ${members.length > 1 ? `<div style="color:#CBD5E1; margin-top: 4px;">The ${members.length} members vote: <span style="color:#10B981;">${nL} long</span>, <span style="color:#F43F5E;">${nS} short</span>${nF ? `, ${nF} flat` : ''}. The trade is the <em>average of their positions</em>, so a few large votes can outweigh many small ones.</div>` : ''}
    <div style="color:#94A3B8; margin-top: 4px; font-size: 0.8rem;">${evoIsNet(a) ? `Network strategy (${evoEsc(s.candidate || '')}, trained by Adam)` : 'Evolved strategy'} ${evoEsc(a.strategy_id)} made ${evoEsc(a.created || '--')} &middot; ${a.traded ? 'traded (Settings: Trading)' : 'not traded (tick it in Settings: Trading)'} &middot; ${a.passes_fair_bar ? 'passed the fair bar on train, validation and test' : '<span style="color:#F59E0B;">did NOT pass the fair bar (exported as the best found)</span>'}</div>
  </div>`;

  // 2. why: members, families, inputs
  let why = '<div class="panel-box"><h3 class="evo-h3">Why it reads this today</h3><p class="evo-note">After the next run of this asset the reading stores the split; until then it is worked out from the last exported inputs, if any.</p></div>';
  if (d) {
    const memMax = Math.max(1e-9, ...members.map((m) => Math.abs(m.position)));
    const famEntries = Object.entries(d.families || {});
    const famMax = Math.max(1e-9, ...famEntries.map((e) => Math.abs(e[1])));
    const topMax = Math.max(1e-9, ...(d.top || []).map((x) => Math.abs(x.part)));
    why = `<div class="evo-grid2">
      <div class="panel-box">
        <h3 class="evo-h3">Score ${d.score >= 0 ? '+' : ''}${Number(d.score).toFixed(3)} <span class="evo-sub">= the inputs' pushes + lean ${d.lean >= 0 ? '+' : ''}${Number(d.lean).toFixed(3)}</span></h3>
        ${d.network
          ? `<p class="evo-note">A network has no fixed weight per input: each input's push is its share of the network's score today, measured from a day with every input at its train-year average (whose score is the lean), smoothed the same way (integrated gradients). Green pushes LONG, red pushes SHORT. They add up to the score to within ${Math.abs(Number(d.residual || 0)).toExponential(0)}.</p>`
          : `<p class="evo-note">Each input's push = how unusual it is today (z, in train-year standard deviations) &times; its weight, smoothed. Green pushes LONG, red pushes SHORT. These add up exactly to the score.</p>`}
        <h4 class="evo-h4">By family of inputs</h4>
        ${famEntries.map(([f, v]) => evoBar(v, famMax, evoEsc(f))).join('')}
        ${members.length > 1 ? `<h4 class="evo-h4">Members' positions (the trade = their average, ${posTxt})</h4>
          ${members.map((m, i) => evoBar(m.position, memMax, `Member ${i + 1}`, `score ${m.score.toFixed(3)}`)).join('')}` : ''}
      </div>
      <div class="panel-box">
        <h3 class="evo-h3">The ${(d.top || []).length} inputs that pushed hardest today</h3>
        <table class="evo-table evo-table-tight"><thead><tr><th>Input</th><th>What it is</th><th>Today (z)</th><th>Push</th></tr></thead><tbody>
        ${(d.top || []).map((x) => `<tr>
          <td><code>${evoEsc(x.input)}</code><div style="color:#64748B; font-size:0.72rem;">${evoEsc(x.family)}</div></td>
          <td style="color:#CBD5E1; font-size:0.78rem;">${evoEsc(x.what)}</td>
          <td>${x.z >= 0 ? '+' : ''}${Number(x.z).toFixed(2)} <span style="color:#64748B; font-size:0.72rem;">${Math.abs(x.z) < 0.5 ? 'normal' : (x.z > 0 ? 'high' : 'low')}</span></td>
          <td style="min-width: 150px;">${evoBar(x.part, topMax, '', '')}</td></tr>`).join('')}
        </tbody></table>
      </div></div>`;
  }

  // 3. record on the year sets
  const roles = [['train', 'Train years (fitted)'], ['validation', 'Validation years (picked)'], ['test', 'Test years (never used)']];
  const record = `<div class="panel-box"><h3 class="evo-h3">Record <span class="evo-sub">yearly growth after costs and funding, on this asset's fixed year split</span></h3>
    <table class="evo-table"><thead><tr><th></th><th>Strategy</th><th>Hold the asset</th><th>Largest fall</th><th>Hold's largest fall</th><th>Long / short / flat</th><th>Side changes a year</th><th>Average size</th></tr></thead><tbody>
    ${roles.map(([k, lbl]) => { const x = st[k] || {}; const beat = x.growth != null && x.hold != null && x.growth > x.hold; return `<tr><td>${lbl}</td>
      <td style="color:${beat ? '#10B981' : '#F59E0B'}; font-weight:700;">${evoPct(x.growth)}</td><td>${evoPct(x.hold)}</td>
      <td>${x.drawdown == null ? '--' : Number(x.drawdown).toFixed(0) + '%'}</td><td>${x.hold_drawdown == null ? '--' : Number(x.hold_drawdown).toFixed(0) + '%'}</td>
      <td>${x.long_pct == null ? '--' : `${Number(x.long_pct).toFixed(0)} / ${Number(x.short_pct).toFixed(0)} / ${Number(x.flat_pct).toFixed(0)}%`}</td>
      <td>${x.flips_per_year == null ? '--' : Number(x.flips_per_year).toFixed(0)}</td><td>${x.avg_size == null ? '--' : Number(x.avg_size).toFixed(2) + 'x'}</td></tr>`; }).join('')}
    </tbody></table></div>`;

  // 4. what it is made of
  const hl = s.half_life_bars || [0, 0];
  const rng = (p, k = 3) => (p && p.length === 2 ? (Math.abs(p[0] - p[1]) < 1e-9 ? Number(p[0]).toFixed(k) : `${Number(p[0]).toFixed(k)} to ${Number(p[1]).toFixed(k)}`) : '--');
  const famShare = (s.families || []);
  const famShareMax = Math.max(1e-9, ...famShare.map((f) => f.share_pct));
  const made = `<div class="evo-grid2">
    <div class="panel-box"><h3 class="evo-h3">Its settings <span class="evo-sub">${evoIsNet(a) ? 'trained by Adam' : 'found by the evolution'}, fixed in models/evo/${evoEsc(a.asset)}.json</span></h3>
      <table class="evo-table evo-table-tight"><tbody>
        <tr><td>Inputs</td><td>${s.n_inputs} (${s.n_used} with a usable spread)${(a.input_groups || []).length ? `; extra groups: ${evoEsc(a.input_groups.join(', '))}` : ''}</td><td class="evo-why">price signals, Fibonacci readings${(a.input_groups || []).length ? ' and the extra groups' : ''}</td></tr>
        ${evoIsNet(a)
          ? `<tr><td>Members</td><td>${s.n_members}</td><td class="evo-why">${s.n_members > 1 ? 'networks' : 'one network'} (${evoNetForm(s)}) trained separately by Adam to beat holding on the train and validation years${s.n_members > 1 ? '; the trade is their average position' : ''}</td></tr>
        <tr><td>Lean</td><td>${rng(s.bias)}</td><td class="evo-why">the score of a day with every input at its train-year average: above 0 tilts it towards LONG</td></tr>`
          : `<tr><td>Members</td><td>${s.n_members}</td><td class="evo-why">${s.n_members > 1 ? 'separately evolved strategies; the trade is their average position (steadier than any one)' : 'a single evolved strategy'}</td></tr>
        <tr><td>Lean (bias)</td><td>${rng(s.bias)}</td><td class="evo-why">added to the score every day: above 0 tilts it towards LONG</td></tr>`}
        <tr><td>Smoothing</td><td>${rng(s.smoothing)} (half-life ${hl[0] === hl[1] ? hl[0] : hl[0] + ' to ' + hl[1]} bars)</td><td class="evo-why">how much yesterday's score carries over; 0 = reacts fully to each day</td></tr>
        <tr><td>Dead band</td><td>${rng(s.dead_band, 4)}</td><td class="evo-why">a score closer to 0 than this means FLAT (no position)</td></tr>
        <tr><td>Gain</td><td>${rng(s.gain, 2)}</td><td class="evo-why">position grows by this much per unit of score past the dead band</td></tr>
        <tr><td>Size limit</td><td>${Number(s.emax).toFixed(1)} &times; ${Number(s.lev).toFixed(3)} = ${Number(s.max_position).toFixed(2)}x</td><td class="evo-why">the largest position, in units of the asset's capital (leverage factor sets every asset to the same daily risk as BTC at 2x)</td></tr>
      </tbody></table></div>
    <div class="panel-box"><h3 class="evo-h3">What it listens to <span class="evo-sub">${evoIsNet(a) ? "share of the inputs' average effect on the score (train years), by family" : 'share of all weight, by family'}</span></h3>
      ${famShare.map((f) => `<div class="evo-bar-row"><div class="evo-bar-label">${evoEsc(f.family)}</div><div class="evo-bar-track"><div style="position:absolute; left:0; width:${f.share_pct / famShareMax * 100}%; top:3px; bottom:3px; background:#6366F1; border-radius:3px;"></div></div><div class="evo-bar-val">${f.share_pct.toFixed(1)}%</div></div>`).join('')}
      ${evoIsNet(a)
        ? '<p class="evo-note">A network can weigh an input differently on different days (its effect depends on the other inputs); this is the average over the train years. What decided today is in the table above.</p>'
        : '<p class="evo-note">Most weights sit at the box edge (+1 or &minus;1): the strategy is close to a vote of all its inputs, each saying "high value = long" or "high value = short". What decides a day is which inputs are unusual that day (table above).</p>'}
    </div></div>`;

  const chart = `<div class="panel-box"><h3 class="evo-h3">Its last 120 bars <span class="evo-sub">price coloured by the side held, position below</span></h3>
    <img src="/api/evo/${encodeURIComponent(a.asset)}/chart.png?b=${encodeURIComponent(r.bar_date || '')}" alt="Strategy chart of ${evoEsc(a.asset)}" style="max-width: 100%; border-radius: 8px; background: #fff;" onerror="this.replaceWith(Object.assign(document.createElement('p'), {className: 'evo-note', textContent: 'No chart: the asset has no reading yet.'}))"></div>`;

  host.innerHTML = decision + why + record + chart + made;
}

window.loadEvoStrategies = loadEvoStrategies;
window.selectEvoAsset = selectEvoAsset;
