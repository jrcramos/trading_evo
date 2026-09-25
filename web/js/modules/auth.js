/**
 * OmniKNN™ Authentication & Security Interceptor Module
 * Manages API key storage, local auto-discovery, and outbound request interception.
 */

import { HubState } from './state.js';

export function setupAuthInterceptor() {
  if (window._authInterceptorSetup) return;
  window._authInterceptorSetup = true;

  const origFetch = window.fetch;
  window.fetch = async function(resource, init = {}) {
    try {
      const url = typeof resource === 'string' ? resource : (resource?.url || '');
      if (url.includes('/api/')) {
        init = init || {};
        const key = HubState.apiKey || localStorage.getItem('omniknn_api_key');
        if (key) {
          if (!init.headers) {
            init.headers = { 'X-API-Key': key };
          } else if (init.headers instanceof Headers) {
            if (!init.headers.has('X-API-Key')) init.headers.set('X-API-Key', key);
          } else if (Array.isArray(init.headers)) {
            if (!init.headers.some(([k]) => k.toLowerCase() === 'x-api-key')) {
              init.headers.push(['X-API-Key', key]);
            }
          } else if (typeof init.headers === 'object') {
            if (!init.headers['X-API-Key'] && !init.headers['x-api-key']) {
              init.headers['X-API-Key'] = key;
            }
          }
        }
      }
    } catch (e) {
      console.warn('Error in fetch auth interceptor:', e);
    }
    return origFetch.apply(window, [resource, init]);
  };
}

export async function initAuth() {
  setupAuthInterceptor();
  const savedKey = localStorage.getItem('omniknn_api_key');
  if (savedKey) {
    HubState.apiKey = savedKey;
  } else {
    // Attempt auto-discovery via local loopback
    try {
      const res = await window.fetch('/api/auth/token', {
        signal: AbortSignal.timeout ? AbortSignal.timeout(3000) : undefined
      });
      if (res.ok) {
        const data = await res.json();
        if (data.api_key) {
          HubState.apiKey = data.api_key;
          localStorage.setItem('omniknn_api_key', data.api_key);
        }
      }
    } catch (err) {
      console.warn('Could not auto-fetch local API key:', err);
    }
  }

  const keyInput = document.getElementById('cfg-api-key');
  if (keyInput && HubState.apiKey) {
    keyInput.value = HubState.apiKey;
  }
}

// Global backward compatibility bindings
if (typeof window !== 'undefined') {
  window.initAuth = initAuth;
  window.setupAuthInterceptor = setupAuthInterceptor;
}
