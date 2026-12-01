/**
 * Centralized API configuration for the ContractLens frontend.
 *
 * Every request goes through apiFetch, which attaches the user's access key
 * (X-API-Key). The key is entered once by the user and kept in sessionStorage;
 * it is never bundled into the build.
 */

export const API_BASE = import.meta.env.VITE_API_BASE || 'http://127.0.0.1:8000';

const KEY_STORAGE = 'contractlens_api_key';

function readKey() {
  try { return sessionStorage.getItem(KEY_STORAGE) || ''; } catch (_) { return ''; }
}

function writeKey(key) {
  try {
    if (key) sessionStorage.setItem(KEY_STORAGE, key);
    else sessionStorage.removeItem(KEY_STORAGE);
  } catch (_) { /* storage unavailable: key lives for this call only */ }
}

export function clearApiKey() {
  writeKey('');
}

export async function apiFetch(url, options = {}) {
  const attempt = (key) => {
    const headers = new Headers(options.headers || {});
    if (key) headers.set('X-API-Key', key);
    return fetch(url, { ...options, headers });
  };
  let key = readKey();
  let res = await attempt(key);
  if (res.status === 401 && typeof window !== 'undefined') {
    const entered = window.prompt('ContractLens access key required:');
    if (entered && entered.trim()) {
      writeKey(entered.trim());
      res = await attempt(entered.trim());
    }
  }
  return res;
}
