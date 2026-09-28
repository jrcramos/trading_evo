/**
 * OmniKNN™ Master Client State & Theme Management Module
 */

export const HubState = {
  assets: [],
  signalsCache: {},
  activeTab: 'tab-dashboard',
  selectedAsset: 'BTC',
  selectedScenario: 1,
  selectedTargetAssets: new Set(),
  _targetUserManuallyChanged: false,
  activeHorizon: 'forecast',
  settings: {},
  activeFilter: 'all',
  activeOverlays: new Set(),
  apiKey: localStorage.getItem('omniknn_api_key') || '',
};

// 14 Institutional Color Themes
export const THEMES = [
  { id: 'cyberpunk-neon', name: 'Cyberpunk Neon', icon: '⚡', swatches: ['#38bdf8', '#c084fc', '#06090e'] },
  { id: 'studio-white', name: 'Studio White', icon: '☀️', swatches: ['#ffffff', '#0284c7', '#0f172a'] },
  { id: 'qled-pure-black', name: 'QLED Quantum', icon: '🌌', swatches: ['#000000', '#00f0ff', '#ff007f'] },
  { id: 'tokyo-synthwave', name: 'Tokyo Synthwave', icon: '🌆', swatches: ['#ec4899', '#06b6d4', '#090614'] },
  { id: 'matrix-terminal', name: 'Matrix Terminal', icon: '💻', swatches: ['#10b981', '#34d399', '#030804'] },
  { id: 'deep-space-nebula', name: 'Deep Space', icon: '🪐', swatches: ['#a855f7', '#3b82f6', '#050512'] },
  { id: 'solar-flare', name: 'Solar Flare', icon: '🔥', swatches: ['#f97316', '#ef4444', '#0e0704'] },
  { id: 'nordic-frost', name: 'Nordic Frost', icon: '❄️', swatches: ['#67e8f9', '#38bdf8', '#050c14'] },
  { id: 'emerald-oasis', name: 'Emerald Oasis', icon: '🌿', swatches: ['#22c55e', '#10b981', '#030c08'] },
  { id: 'blood-moon', name: 'Blood Moon', icon: '🌑', swatches: ['#ef4444', '#f43f5e', '#0c0406'] },
  { id: 'dracula-royale', name: 'Dracula Royale', icon: '🧛', swatches: ['#bd93f9', '#8be9fd', '#10121a'] },
  { id: 'luxury-gold', name: 'Luxury Gold', icon: '👑', swatches: ['#fbbf24', '#f59e0b', '#090703'] },
  { id: 'monochrome-stealth', name: 'Carbon Stealth', icon: '🕶️', swatches: ['#ffffff', '#94a3b8', '#0a0a0a'] },
  { id: 'abyssal-ocean', name: 'Abyssal Ocean', icon: '🌊', swatches: ['#2dd4bf', '#0284c7', '#020912'] }
];

export function setTheme(themeId, notify = false) {
  const found = THEMES.find(t => t.id === themeId) || THEMES[0];
  document.documentElement.setAttribute('data-theme', found.id);
  localStorage.setItem('omniknn_theme', found.id);

  const iconEl = document.getElementById('themeCurrentIcon');
  const nameEl = document.getElementById('themeCurrentName');
  if (iconEl) iconEl.textContent = found.icon;
  if (nameEl) nameEl.textContent = found.name;

  const menu = document.getElementById('themeDropdownMenu');
  if (menu) {
    menu.querySelectorAll('.theme-item').forEach(item => {
      item.classList.toggle('active', item.dataset.themeId === found.id);
    });
  }

  if (typeof window.updateChartsTheme === 'function') {
    window.updateChartsTheme(found.id);
  }

  if (notify && typeof window.showToast === 'function') {
    window.showToast(`Theme switched to ${found.name}`, 'info');
  }
}

export function renderThemeDropdown() {
  const menu = document.getElementById('themeDropdownMenu');
  if (!menu) return;
  menu.innerHTML = THEMES.map(t => `
    <button class="theme-item" data-theme-id="${t.id}" title="${t.name}">
      <div class="theme-item-left">
        <span>${t.icon}</span>
        <span>${t.name}</span>
      </div>
      <div class="theme-swatches">
        ${t.swatches.map(color => `<span class="swatch" style="background: ${color};"></span>`).join('')}
      </div>
    </button>
  `).join('');

  menu.querySelectorAll('.theme-item').forEach(btn => {
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      const themeId = btn.dataset.themeId;
      setTheme(themeId, true);
      menu.classList.remove('open');
      const wrapper = document.getElementById('themeSelectorWrapper');
      if (wrapper) wrapper.classList.remove('open');
    });
  });
}

export function initTheme() {
  renderThemeDropdown();
  const savedTheme = localStorage.getItem('omniknn_theme') || localStorage.getItem('ideiahub_theme') || 'cyberpunk-neon';
  setTheme(savedTheme, false);

  const btnToggle = document.getElementById('btnThemeToggle');
  const menu = document.getElementById('themeDropdownMenu');
  const wrapper = document.getElementById('themeSelectorWrapper');

  if (btnToggle && menu && !btnToggle._themeBound) {
    btnToggle._themeBound = true;
    btnToggle.addEventListener('click', (e) => {
      e.stopPropagation();
      const isOpen = menu.classList.toggle('open');
      if (wrapper) wrapper.classList.toggle('open', isOpen);
    });

    document.addEventListener('click', (e) => {
      if (wrapper && !wrapper.contains(e.target)) {
        menu.classList.remove('open');
        wrapper.classList.remove('open');
      }
    });

    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && menu.classList.contains('open')) {
        menu.classList.remove('open');
        if (wrapper) wrapper.classList.remove('open');
      }
    });
  }
}

// Global backward compatibility bindings
if (typeof window !== 'undefined') {
  window.HubState = HubState;
  window.THEMES = THEMES;
  window.setTheme = setTheme;
  window.initTheme = initTheme;
}
