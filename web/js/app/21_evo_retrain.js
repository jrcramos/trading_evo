// ============================================================================================================
// Strategies tab: Retrain (user 2026-12-04: "there is no option in the app to manually re run evo training and picking new
// strategy if it beats the old"). Starts scripts/research/evo/retrain_pick.py through /api/evo/retrain (core/evo_retrain.py): the
// group test (10 input sets, per input and per family) and the chooser; a new strategy replaces the old one only when it passes the
// fair bar and beats it. Runs as its own process (a hub restart does not stop it); this panel polls its status.
// Since 2026-12-11 (user: "When an asset is trained then it should train network and evolved and pick the best") it also trains
// networks on the same rule (scripts/research/nn/retrain_nn.py) and one chooser takes the best of the old strategy, the evolution's
// candidates and the networks'.
// ============================================================================================================

const EvoRetrain = { st: null, timer: null, picked: null, logOpen: false };

const erEsc = (s) => String(s == null ? '' : s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const erScore = (x) => (x == null || !isFinite(x) ? '--' : `${x >= 0 ? '+' : ''}${Number(x).toFixed(3)}`);
const erKind = (k) => (k === 'network' ? 'network' : k === 'evolved' ? 'evolved' : 'old');
const erBest = (c) => (c ? `${erEsc(c.candidate)} worst ${erScore(c.worst)} ${c.passes ? '<span style="color:#10B981;">passes</span>' : '<span style="color:#F59E0B;">fails the bar</span>'}` : 'none');

function erElapsed(st) {
  if (!st || !st.started_at) return '';
  const end = st.finished_at ? new Date(st.finished_at) : new Date();
  const m = Math.max(0, Math.round((end - new Date(st.started_at)) / 60000));
  return m >= 60 ? `${Math.floor(m / 60)} h ${m % 60} min` : `${m} min`;
}

async function loadEvoRetrain() {
  try {
    const res = await fetch('/api/evo/retrain/status');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    EvoRetrain.st = await res.json();
  } catch (e) {
    EvoRetrain.st = { error: e.message };
  }
  renderEvoRetrain();
  clearTimeout(EvoRetrain.timer);
  if (EvoRetrain.st && EvoRetrain.st.running) EvoRetrain.timer = setTimeout(loadEvoRetrain, 15000);
}

function renderEvoRetrain() {
  const host = document.getElementById('evo-retrain');
  if (!host) return;
  const d = EvoRetrain.st || {};
  if (d.error && !d.assets) {
    host.innerHTML = `<div class="panel-box" style="margin-bottom: 18px; color: #F43F5E;">Retrain: could not read its status (${erEsc(d.error)}).</div>`;
    return;
  }
  const st = d.status || {};
  const running = !!d.running;
  if (!EvoRetrain.picked) EvoRetrain.picked = new Set();
  const boxes = (d.assets || []).map((a) => `<label class="er-asset${(d.traded || []).includes(a) ? ' er-traded' : ''}">
      <input type="checkbox" value="${erEsc(a)}" ${EvoRetrain.picked.has(a) ? 'checked' : ''} ${running ? 'disabled' : ''} onchange="erToggle(this)"> ${erEsc(a)}</label>`).join('');

  let state = '';
  if (st.state) {
    const col = { RUNNING: '#6366F1', COMPLETED: '#10B981', FAILED: '#F43F5E', CANCELLED: '#94A3B8' }[st.state] || '#94A3B8';
    const results = Object.entries(st.results || {}).map(([a, r]) => {
      const rep = r.outcome === 'replaced';
      const txt = rep
        ? `NEW ${erKind(r.pick_kind)} strategy <strong>${erEsc(r.pick)}</strong>${r.set ? ` (inputs ${erEsc(r.set)})` : ''}: worst score ${erScore(r.pick_worst)} vs the old ${erScore(r.live_worst)}. The app uses it from the next run of the asset (until then its card and Strategies row say to run it).`
        : r.outcome === 'export_failed' ? 'the new strategy did not pass the check that the app trades it exactly as it was trained: the old one stays (see the log)'
          : `old ${r.live_kind === 'network' ? 'network ' : ''}strategy kept: ${erEsc(r.reason || '')}${r.live_worst != null ? ` (old worst ${erScore(r.live_worst)})` : ''}`;
      const both = (r.best_evolved || r.best_network)
        ? `<div style="color:#94A3B8; font-size:0.78rem; margin-top:2px;">Best evolved: ${erBest(r.best_evolved)} &middot; best network: ${erBest(r.best_network)}</div>` : '';
      return `<tr><td><strong>${erEsc(a)}</strong></td><td style="color:${rep ? '#10B981' : '#CBD5E1'};">${txt}${both}</td></tr>`;
    }).join('');
    state = `<div style="margin-top: 12px; border-left: 3px solid ${col}; padding: 6px 10px; background: rgba(255,255,255,0.03); border-radius: 6px;">
      <div><strong style="color:${col};">${erEsc(st.state)}</strong> &middot; ${erEsc((st.assets || []).join(', '))} &middot; ${erEsc(st.step || '')}
        &middot; ${erElapsed(st)}${st.seed != null ? ` &middot; seed ${st.seed}` : ''}${st.backup ? ` &middot; backup ${erEsc(st.backup)}` : ''}</div>
      ${st.error ? `<div style="color:#F43F5E; margin-top: 4px;">${erEsc(st.error)}</div>` : ''}
      ${results ? `<table class="evo-table evo-table-tight" style="margin-top: 6px;"><tbody>${results}</tbody></table>` : ''}
      <details ${EvoRetrain.logOpen ? 'open' : ''} ontoggle="EvoRetrain.logOpen = this.open" style="margin-top: 6px;"><summary style="cursor:pointer; color:#94A3B8; font-size: 0.78rem;">Log (last lines)</summary>
        <pre class="er-log">${erEsc((d.log || []).join('\n'))}</pre></details>
    </div>`;
  }
  const n = EvoRetrain.picked.size;
  host.innerHTML = `<div class="panel-box" style="margin-bottom: 18px;">
    <h3 class="evo-h3">Retrain <span class="evo-sub">new evolution and networks for the ticked assets; a strategy is replaced only if the best new one passes the fair bar and beats it</span></h3>
    <div class="er-assets">${boxes}</div>
    <div class="btn-row" style="margin-top: 10px; align-items: center; gap: 10px; flex-wrap: wrap;">
      <button type="button" class="btn btn-secondary" onclick="erPickTraded()" ${running ? 'disabled' : ''}>Tick the traded assets</button>
      <button type="button" class="btn btn-secondary" onclick="erPickNone()" ${running ? 'disabled' : ''}>Clear</button>
      <label style="color:#CBD5E1; font-size: 0.82rem;">Restarts per input set <input type="number" id="er-restarts" min="2" max="32" value="12" style="width: 60px;" ${running ? 'disabled' : ''}></label>
      <label style="color:#CBD5E1; font-size: 0.82rem;">MATLAB processes <select id="er-procs" ${running ? 'disabled' : ''}><option>1</option><option>2</option></select></label>
      ${running
        ? '<button type="button" class="btn btn-danger" onclick="erCancel()">Cancel retrain</button>'
        : `<button type="button" class="btn btn-primary" onclick="erStart()" ${n ? '' : 'disabled'}>Retrain ${n || ''} asset${n === 1 ? '' : 's'}</button>`}
    </div>
    <p class="evo-note">About 2-4.5 hours per asset with 12 restarts and one MATLAB process; a longer history takes longer (AAPL's 45 years: 4.2 hours). Two processes take about half, with 2 GB more RAM, then about 5-15 minutes per asset for the networks. Each asset runs 10 input sets of the evolution (a weight per input, or per family of inputs) and 9 network forms (12 networks each, trained by Adam on the same rule: the score is FLAT inside the dead band, LONG or SHORT outside it). One chooser compares the live strategy with the evolution's best restart and averages and each network form's best network and averages, on train, validation and test years; the old file is backed up before a new one is written. Closing the page or restarting the app does not stop it.</p>
    ${state}
  </div>`;
}

function erToggle(el) {
  if (el.checked) EvoRetrain.picked.add(el.value); else EvoRetrain.picked.delete(el.value);
  renderEvoRetrain();
}
function erPickTraded() { EvoRetrain.picked = new Set((EvoRetrain.st || {}).traded || []); renderEvoRetrain(); }
function erPickNone() { EvoRetrain.picked = new Set(); renderEvoRetrain(); }

async function erStart() {
  const assets = [...EvoRetrain.picked];
  if (!assets.length) return;
  const restarts = Number((document.getElementById('er-restarts') || {}).value || 12);
  const procs = Number((document.getElementById('er-procs') || {}).value || 1);
  const hours = (assets.length * 3 * (restarts / 12) / Math.min(procs, assets.length) + assets.length * 0.2).toFixed(1);
  if (!confirm(`Retrain ${assets.join(', ')}? About ${hours} hours (evolution, then networks). A strategy is replaced only if the best new one, evolved or network, passes the fair bar and beats it.`)) return;
  try {
    const res = await fetch(`/api/evo/retrain?assets=${encodeURIComponent(assets.join(','))}&restarts=${restarts}&procs=${procs}`, { method: 'POST' });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.detail || `HTTP ${res.status}`);
  } catch (e) {
    alert(`Retrain not started: ${e.message}`);
  }
  loadEvoRetrain();
}

async function erCancel() {
  if (!confirm('Cancel the retrain? Its MATLAB processes are stopped and every live strategy stays as it is.')) return;
  try {
    const res = await fetch('/api/evo/retrain/cancel', { method: 'POST' });
    const body = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(body.detail || `HTTP ${res.status}`);
  } catch (e) {
    alert(`Cancel failed: ${e.message}`);
  }
  loadEvoRetrain();
}

window.loadEvoRetrain = loadEvoRetrain;
window.erToggle = erToggle;
window.erPickTraded = erPickTraded;
window.erPickNone = erPickNone;
window.erStart = erStart;
window.erCancel = erCancel;
