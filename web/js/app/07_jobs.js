// --- Dispatch to Discord ---
async function dispatchDiscord(assetId) {
  showToast(`Dispatching ${assetId} signal to Discord...`);
  try {
    const res = await fetch(`/api/signals/dispatch/${assetId}`, { method: 'POST' });
    const data = await res.json();
    if (data.success) {
      showToast(`Signal successfully broadcast to Discord!`);
    } else {
      showToast(data.message || 'Discord dispatch failed', 'error');
    }
  } catch (err) {
    showToast('Failed to connect to Discord endpoint', 'error');
  }
}

// --- Persistent Background Job Engine & Progress Banner ---
let _jobPollInterval = null;
let _currentJobId = null;
let pipelineWs = null;
let pipelineWsReconnectTimer = null;
let pipelineWsActive = false;

function escapeHtml(str) {
  if (!str) return '';
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');
}

// A price level with 6 significant digits and at least 2 decimals: $4,381.26, $157.394, $1.11862 (EUR_USD used to show $1.12).
function fmtPriceLevel(v) {
  const x = Number(v);
  if (!Number.isFinite(x) || x <= 0) return '--';
  const dec = Math.max(2, 5 - Math.floor(Math.log10(x)));
  return '$' + x.toLocaleString(undefined, { minimumFractionDigits: dec, maximumFractionDigits: dec });
}

function initPipelineWebSocket() {
  if (pipelineWs) {
    try { pipelineWs.close(); } catch (e) {}
    pipelineWs = null;
  }

  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const host = window.location.host;
  const wsUrl = `${protocol}//${host}/ws/pipeline`;

  try {
    pipelineWs = new WebSocket(wsUrl);

    pipelineWs.onopen = () => {
      pipelineWsActive = true;
      console.log('⚡ Connected to Pipeline WebSocket (/ws/pipeline)');
      if (_jobPollInterval) {
        clearInterval(_jobPollInterval);
        _jobPollInterval = null;
      }
    };

    pipelineWs.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        if (data.type === 'job_snapshot' || data.type === 'job_progress' || data.type === 'job_started') {
          if (data.job) {
            _currentJobId = data.job.id;
            renderJobState(data.job);
          }
        } else if (data.type === 'job_completed') {
          if (data.job) {
            _currentJobId = data.job.id;
            renderJobState(data.job);
            showToast(`✅ Scenario ${data.job.scenario} execution completed!`, 'success');
            loadAssetsMatrix();
          }
        } else if (data.type === 'job_failed') {
          if (data.job) {
            _currentJobId = data.job.id;
            renderJobState(data.job);
            showToast(`❌ Scenario ${data.job.scenario} failed: ${data.job.error || 'Check logs'}`, 'error');
          }
        } else if (data.type === 'job_cancelled') {
          if (data.job) {
            _currentJobId = data.job.id;
            renderJobState(data.job);
            showToast(`⚠️ Scenario ${data.job.scenario} cancelled.`, 'warn');
          }
        }
      } catch (err) {
        console.debug('Error parsing Pipeline WebSocket message:', err);
      }
    };

    pipelineWs.onerror = (err) => {
      pipelineWsActive = false;
      ensureHttpJobPolling();
    };

    pipelineWs.onclose = () => {
      pipelineWsActive = false;
      ensureHttpJobPolling();
      if (!pipelineWsReconnectTimer) {
        pipelineWsReconnectTimer = setTimeout(() => {
          pipelineWsReconnectTimer = null;
          initPipelineWebSocket();
        }, 3000);
      }
    };
  } catch (e) {
    console.warn('Could not initialize Pipeline WebSocket:', e);
    ensureHttpJobPolling();
  }
}

function ensureHttpJobPolling() {
  if (pipelineWsActive) return;
  if (!_jobPollInterval && _currentJobId) {
    _jobPollInterval = setInterval(pollActiveJob, 1500);
  }
}

function initJobTracker() {
  const btnToggleLogs = document.getElementById('btn-toggle-job-logs');
  const logsDrawer = document.getElementById('job-logs-drawer');
  const btnCancel = document.getElementById('btn-cancel-job');
  const btnDismiss = document.getElementById('btn-dismiss-job');

  if (btnToggleLogs && logsDrawer) {
    btnToggleLogs.addEventListener('click', () => {
      const isHidden = logsDrawer.style.display === 'none';
      logsDrawer.style.display = isHidden ? 'block' : 'none';
      const label = document.getElementById('btn-toggle-logs-text');
      if (label) label.textContent = isHidden ? 'Hide Logs' : 'Logs';
    });
  }

  if (btnCancel) {
    btnCancel.addEventListener('click', async () => {
      if (!_currentJobId) return;
      if (!confirm('Cancel every running scenario job? Their MATLAB runs are stopped and nothing more is journaled or posted to Discord.')) return;
      try {
        btnCancel.disabled = true;
        btnCancel.textContent = 'Cancelling...';
        const res = await fetch(`/api/jobs/${_currentJobId}/cancel`, { method: 'POST' });
        const data = await res.json();
        if (data.success) {
          showToast('All running jobs cancelled: nothing more is posted.', 'warn');
        }
      } catch (err) {
        showToast(`Failed to cancel job: ${err.message}`, 'error');
      } finally {
        btnCancel.disabled = false;
        btnCancel.innerHTML = '<span class="btn-icon">✕</span> Cancel';
      }
    });
  }

  if (btnDismiss) {
    btnDismiss.addEventListener('click', async () => {
      const banner = document.getElementById('job-progress-banner');
      if (banner) banner.style.display = 'none';
      const jobIdToDismiss = _currentJobId;
      if (jobIdToDismiss) {
        try {
          sessionStorage.setItem(`omniknn_dismissed_job_${jobIdToDismiss}`, '1');
        } catch (e) {}
      }
      _currentJobId = null;
      if (_jobPollInterval) {
        clearInterval(_jobPollInterval);
        _jobPollInterval = null;
      }
      resetRunAllButton();
      try {
        await fetch(jobIdToDismiss ? `/api/jobs/dismiss?job_id=${encodeURIComponent(jobIdToDismiss)}` : '/api/jobs/dismiss', { method: 'POST' });
      } catch (e) {}
    });
  }

  // Connect to persistent pipeline WebSocket for zero-delay progress
  initPipelineWebSocket();

  // Initial HTTP check on startup (restores state on page refresh)
  pollActiveJob();
}

async function startBackgroundJob(scenario, targetAsset = 'ALL') {
  const btn = document.getElementById('btn-run-all');
  const btnLabel = document.getElementById('btn-run-all-label');
  const originalText = btnLabel ? btnLabel.textContent : 'Run All Forecasts';

  if (btn) {
    btn.disabled = true;
    btn.innerHTML = `<span class="spinner" style="width:14px;height:14px;margin:0 4px;"></span> Launching...`;
  }

  const scenarioTitles = {
    1: "Today's Prediction",
    2: 'Full Reset (63-Model Rebuild)'
  };

  const targetDesc = targetAsset === 'ALL' ? 'all assets' : targetAsset;
  showToast(`🚀 Launching Scenario ${scenario} (${scenarioTitles[scenario] || 'Job'}) across ${targetDesc}...`);

  try {
    const url = `/api/jobs/start?scenario=${scenario}&asset_id=${encodeURIComponent(targetAsset)}&force_refresh=true&dispatch_discord=true`;
    const res = await fetch(url, { method: 'POST' });
    const data = await res.json();

    if (!res.ok || !data.success) {
      throw new Error(data.detail || data.error || 'Failed to start job');
    }

    _currentJobId = data.job.id;
    renderJobState(data.job);
    if (!pipelineWsActive) {
      startJobPolling();
    }
  } catch (err) {
    showToast(`Could not start job: ${err.message}`, 'error');
    if (btn) {
      btn.disabled = false;
      btn.innerHTML = `<span class="btn-icon">▶</span> <span id="btn-run-all-label">${originalText}</span>`;
    }
  }
}

function startJobPolling() {
  if (_jobPollInterval) clearInterval(_jobPollInterval);
  _jobPollInterval = setInterval(pollActiveJob, 1500);
}

async function pollActiveJob() {
  try {
    const res = await fetch('/api/jobs/active');
    if (!res.ok) return;
    const data = await res.json();

    if (data.active && data.job) {
      _currentJobId = data.job.id;
      renderJobState(data.job);
      if (!pipelineWsActive && !_jobPollInterval) {
        startJobPolling();
      }
    } else if (data.job && (data.job.status === 'COMPLETED' || data.job.status === 'FAILED' || data.job.status === 'CANCELLED')) {
      const isDismissed = sessionStorage.getItem(`omniknn_dismissed_job_${data.job.id}`);
      if (!isDismissed) {
        _currentJobId = data.job.id;
        renderJobState(data.job);
      } else {
        const banner = document.getElementById('job-progress-banner');
        if (banner) banner.style.display = 'none';
        _currentJobId = null;
        resetRunAllButton();
      }
      if (_jobPollInterval) {
        clearInterval(_jobPollInterval);
        _jobPollInterval = null;
      }
    } else {
      const banner = document.getElementById('job-progress-banner');
      if (banner && _currentJobId) {
        banner.style.display = 'none';
      }
      _currentJobId = null;
      if (_jobPollInterval) {
        clearInterval(_jobPollInterval);
        _jobPollInterval = null;
      }
      resetRunAllButton();
    }
  } catch (err) {
    // Network glitch: retry silently on next interval
  }
}

function renderJobState(job) {
  const banner = document.getElementById('job-progress-banner');
  if (!banner) return;

  banner.style.display = 'block';

  // Status dot
  const dot = document.getElementById('job-status-dot');
  if (dot) {
    dot.className = 'job-pulse-dot';
    if (job.status === 'RUNNING') dot.classList.add('dot-running');
    else if (job.status === 'COMPLETED') dot.classList.add('dot-completed');
    else if (job.status === 'FAILED') dot.classList.add('dot-failed');
    else if (job.status === 'CANCELLED') dot.classList.add('dot-cancelled');
  }

  // Scenario badge
  const scBadge = document.getElementById('job-scenario-badge');
  if (scBadge) {
    scBadge.textContent = `SCENARIO ${job.scenario}`;
  }

  // Title
  const title = document.getElementById('job-banner-title');
  if (title) {
    if (job.status === 'RUNNING') {
      title.textContent = `Pipeline Execution in Progress (Scenario ${job.scenario})`;
    } else if (job.status === 'COMPLETED') {
      title.textContent = `✅ Scenario ${job.scenario} Execution Completed`;
    } else if (job.status === 'FAILED') {
      title.textContent = `❌ Pipeline Execution Failed: ${job.error || 'Check logs'}`;
    } else if (job.status === 'CANCELLED') {
      title.textContent = `⚠️ Pipeline Execution Cancelled`;
    }
  }

  // Asset Tag
  const assetTag = document.getElementById('job-banner-asset-tag');
  if (assetTag) {
    if (job.target_asset === 'ALL' || (job.total_assets && job.total_assets > 1)) {
      assetTag.textContent = `[${job.asset_index || 0}/${job.total_assets || 1}] ${job.current_asset || '--'}`;
    } else {
      assetTag.textContent = `${job.target_asset}`;
    }
  }

  // Step info
  const stepLabel = document.getElementById('job-step-label');
  if (stepLabel) {
    stepLabel.textContent = job.current_step || 'Processing...';
  }

  // Percentage & fill
  const pctLabel = document.getElementById('job-pct-label');
  if (pctLabel) {
    pctLabel.textContent = `${Math.round(job.progress_pct || 0)}%`;
  }
  const fill = document.getElementById('job-progress-fill');
  if (fill) {
    fill.style.width = `${Math.min(100, Math.max(0, job.progress_pct || 0))}%`;
  }

  // Actions
  const btnCancel = document.getElementById('btn-cancel-job');
  const btnDismiss = document.getElementById('btn-dismiss-job');
  if (job.status === 'RUNNING') {
    if (btnCancel) btnCancel.style.display = 'inline-flex';
    if (btnDismiss) btnDismiss.style.display = 'none';
  } else {
    if (btnCancel) btnCancel.style.display = 'none';
    if (btnDismiss) btnDismiss.style.display = 'inline-flex';
  }

  // Update Logs Terminal
  const terminal = document.getElementById('job-logs-terminal');
  const logsCount = document.getElementById('job-logs-count');
  if (terminal && job.logs) {
    if (logsCount) logsCount.textContent = `${job.logs.length} lines`;
    const wasNearBottom = terminal.scrollHeight - terminal.scrollTop - terminal.clientHeight < 60;
    terminal.innerHTML = job.logs.map(l => {
      let cls = 'job-log-msg';
      const msg = l.message || '';
      if (msg.includes('completed successfully') || msg.includes('COMPLETED') || msg.includes('finished successfully')) cls += ' log-success';
      else if (msg.includes('Starting') || msg.includes('--- Step') || msg.includes('SCENARIO')) cls += ' log-highlight';
      else if (msg.includes('Error') || msg.includes('failed') || msg.includes('fatal')) cls += ' log-err';
      else if (msg.includes('Warning') || msg.includes('Notice') || msg.includes('cancelled')) cls += ' log-warn';
      return `<div class="job-log-line"><span class="job-log-time">[${l.time || ''}]</span><span class="${cls}">${escapeHtml(msg)}</span></div>`;
    }).join('');
    if (wasNearBottom) {
      terminal.scrollTop = terminal.scrollHeight;
    }
  }

  // If new results arrived, update signals cache and refresh cards in real time
  if (job.results && job.results.length > 0) {
    let updatedAny = false;
    job.results.forEach(r => {
      if (r.asset_id && r.signal) {
        if (!HubState.signalsCache[r.asset_id] || HubState.signalsCache[r.asset_id].date !== r.signal.date) {
          HubState.signalsCache[r.asset_id] = r.signal;
          updatedAny = true;
          if (r.asset_id === HubState.selectedAsset) {
            renderForecastSignal(r.signal);
            if (job.scenario > 1) {
              loadCachedBacktest(r.asset_id);
            }
          }
        }
      }
    });
    if (updatedAny) {
      renderAssetsGrid();
      updateHeaderStats();
    }
  }

  // Update Run All Button state
  const btnRunAll = document.getElementById('btn-run-all');
  if (btnRunAll) {
    if (job.status === 'RUNNING') {
      btnRunAll.disabled = true;
      btnRunAll.innerHTML = `<span class="spinner" style="width:14px;height:14px;margin:0 4px;"></span> Running (${Math.round(job.progress_pct)}%)...`;
    } else {
      resetRunAllButton();
    }
  }

  // Trigger full reload once completed
  if (job.status === 'COMPLETED' && !job._clientHandledComplete) {
    job._clientHandledComplete = true;
    loadAssetsMatrix();
    const targetDesc = job.target_asset === 'ALL' ? 'all' : job.target_asset;
    showToast(`✅ Successfully finished Scenario ${job.scenario} across ${targetDesc} (${job.total_assets || 1} asset${(job.total_assets || 1) > 1 ? 's' : ''})!`);
  }
}

function resetRunAllButton() {
  const btn = document.getElementById('btn-run-all');
  if (btn) {
    btn.disabled = false;
    btn.innerHTML = `<span class="btn-icon">▶</span> <span id="btn-run-all-label"></span>`;
  }
  updateRunButtonState();
}

// Master Run Forecasts delegator: utilizes server-side persistent background JobManager
async function runAllForecasts() {
  const scenario = HubState.selectedScenario || parseInt(document.getElementById('global-scenario-select')?.value || '1');
  const targetParam = getTargetParam();
  if (!targetParam) {
    showToast('Please select at least one asset to run.', 'warn');
    return;
  }
  await startBackgroundJob(scenario, targetParam);
}

