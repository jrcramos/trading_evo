/**
 * OmniKNN™ UI & Navigation Helpers Module
 * Provides toast alerts, live UTC clock, tab switching, and modal controls.
 */

import { HubState } from './state.js';

export function showToast(message, type = 'success') {
  const toast = document.getElementById('toast');
  if (!toast) return;

  toast.textContent = message;
  toast.style.borderColor = type === 'error' ? 'var(--crimson)' : (type === 'warn' ? 'var(--amber)' : 'var(--emerald)');
  toast.classList.add('show');

  setTimeout(() => {
    toast.classList.remove('show');
  }, 3500);
}

export function initLiveClock() {
  const clockEl = document.getElementById('live-utc-clock');
  function updateTime() {
    const now = new Date();
    const utcStr = now.toISOString().substring(11, 19) + ' UTC';
    if (clockEl) clockEl.textContent = utcStr;
  }
  updateTime();
  setInterval(updateTime, 1000);
}

export function initTabs() {
  const tabs = document.querySelectorAll('.nav-tab');
  tabs.forEach(tab => {
    tab.addEventListener('click', () => {
      const targetId = tab.getAttribute('data-tab');
      switchTab(targetId);
    });
  });
}

export function switchTab(targetId) {
  HubState.activeTab = targetId;

  document.querySelectorAll('.nav-tab').forEach(t => {
    t.classList.toggle('active', t.getAttribute('data-tab') === targetId);
  });

  document.querySelectorAll('.tab-pane').forEach(p => {
    p.classList.toggle('active', p.id === targetId);
  });

  // Refresh dynamic charts upon entering tab
  if (targetId === 'tab-forecast') {
    if (typeof window.loadForecast === 'function') window.loadForecast(HubState.selectedAsset);
  } else if (targetId === 'tab-studio') {
    if (typeof window.loadStudioData === 'function') {
      const ast = window.StudioState ? window.StudioState.selectedAsset : HubState.selectedAsset;
      const hz = window.StudioState ? window.StudioState.horizon : '1y';
      window.loadStudioData(ast, hz);
    }
  } else if (targetId === 'tab-backtest') {
    const selBt = document.getElementById('bt-asset-select');
    if (selBt && typeof window.loadCachedBacktest === 'function') window.loadCachedBacktest(selBt.value);
  } else if (targetId === 'tab-journal') {
    if (typeof window.loadJournal === 'function') window.loadJournal();
  } else if (targetId === 'tab-performance') {
    if (typeof window.loadPerformanceDashboard === 'function') window.loadPerformanceDashboard();
  }
}

// Global backward compatibility bindings
if (typeof window !== 'undefined') {
  window.showToast = showToast;
  window.initLiveClock = initLiveClock;
  window.initTabs = initTabs;
  window.switchTab = switchTab;
}
