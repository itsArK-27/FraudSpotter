/**
 * FraudSpotter — MV3 Background Service Worker
 * Handles API communication, 24h local caching, recent history tracking,
 * and sliding-window rate limiting (max 5 requests/sec).
 */

const DEFAULT_SETTINGS = {
  apiUrl: "http://localhost:7860",
  modelKey: "distilbert_kaggle",
  autoScan: true,
  maxHeadlines: 20,
};

const CACHE_PREFIX = "fs_cache_";
const HISTORY_KEY = "fs_history";
const MAX_HISTORY_ITEMS = 5;
const CACHE_TTL_MS = 24 * 60 * 60 * 1000; // 24 hours
const MAX_REQUESTS_PER_SEC = 5;
const RATE_WINDOW_MS = 1000;
const QUICK_TIMEOUT_MS = 15000;
const DEEP_TIMEOUT_MS = 45000;

// ─── Pure-JS MD5 (RFC 1321) ──────────────────────────────────────────────────

function md5(input) {
  const bytes = new TextEncoder().encode(input);
  const bitLen = bytes.length * 8;
  const withPadLen = ((bytes.length + 8) >> 6 << 6) + 64;
  const buf = new Uint8Array(withPadLen);
  buf.set(bytes);
  buf[bytes.length] = 0x80;

  const view = new DataView(buf.buffer);
  view.setUint32(withPadLen - 8, bitLen >>> 0, true);
  view.setUint32(withPadLen - 4, Math.floor(bitLen / 0x100000000), true);

  const K = new Uint32Array(64);
  for (let i = 0; i < 64; i++) {
    K[i] = Math.floor(Math.abs(Math.sin(i + 1)) * 0x100000000) >>> 0;
  }

  const S = [
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
    5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
    4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
    6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
  ];

  let a0 = 0x67452301;
  let b0 = 0xefcdab89;
  let c0 = 0x98badcfe;
  let d0 = 0x10325476;

  const rotl = (x, c) => ((x << c) | (x >>> (32 - c))) >>> 0;

  for (let offset = 0; offset < withPadLen; offset += 64) {
    const M = new Uint32Array(16);
    for (let j = 0; j < 16; j++) {
      M[j] = view.getUint32(offset + j * 4, true);
    }

    let A = a0;
    let B = b0;
    let C = c0;
    let D = d0;

    for (let i = 0; i < 64; i++) {
      let f;
      let g;
      if (i < 16) {
        f = (B & C) | (~B & D);
        g = i;
      } else if (i < 32) {
        f = (D & B) | (~D & C);
        g = (5 * i + 1) % 16;
      } else if (i < 48) {
        f = B ^ C ^ D;
        g = (3 * i + 5) % 16;
      } else {
        f = C ^ (B | ~D);
        g = (7 * i) % 16;
      }

      const temp = D;
      D = C;
      C = B;
      const sum = (A + f + K[i] + M[g]) >>> 0;
      B = (B + rotl(sum, S[i])) >>> 0;
      A = temp;
    }

    a0 = (a0 + A) >>> 0;
    b0 = (b0 + B) >>> 0;
    c0 = (c0 + C) >>> 0;
    d0 = (d0 + D) >>> 0;
  }

  const out = new Uint8Array(16);
  const outView = new DataView(out.buffer);
  outView.setUint32(0, a0, true);
  outView.setUint32(4, b0, true);
  outView.setUint32(8, c0, true);
  outView.setUint32(12, d0, true);

  return Array.from(out, (b) => b.toString(16).padStart(2, "0")).join("");
}

// ─── Settings & Helpers ──────────────────────────────────────────────────────

function normalizeText(text) {
  return String(text || "").replace(/\s+/g, " ").trim();
}

function sanitizeApiUrl(url) {
  const trimmed = String(url || DEFAULT_SETTINGS.apiUrl).trim();
  return (trimmed || DEFAULT_SETTINGS.apiUrl).replace(/\/+$/, "");
}

async function getSettings() {
  const stored = await chrome.storage.sync.get(DEFAULT_SETTINGS);
  return {
    apiUrl: sanitizeApiUrl(stored.apiUrl),
    modelKey: stored.modelKey || DEFAULT_SETTINGS.modelKey,
    autoScan: stored.autoScan !== undefined ? Boolean(stored.autoScan) : true,
    maxHeadlines: Number(stored.maxHeadlines) > 0 ? Number(stored.maxHeadlines) : 20,
  };
}

function buildCacheKey(mode, text, modelKey) {
  const normalized = normalizeText(text).toLowerCase();
  return `${CACHE_PREFIX}${mode}_${md5(`${modelKey}::${normalized}`)}`;
}

// ─── Rate-Limited Async Queue (Max 5 req/sec) ────────────────────────────────

const requestQueue = [];
const recentDispatchTimestamps = [];
const inFlightRequests = new Map();
let isProcessingQueue = false;

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function enqueueRateLimited(taskFn) {
  return new Promise((resolve, reject) => {
    requestQueue.push({ taskFn, resolve, reject });
    processQueue();
  });
}

async function processQueue() {
  if (isProcessingQueue) return;
  isProcessingQueue = true;

  try {
    while (requestQueue.length > 0) {
      const now = Date.now();
      while (
        recentDispatchTimestamps.length > 0 &&
        now - recentDispatchTimestamps[0] >= RATE_WINDOW_MS
      ) {
        recentDispatchTimestamps.shift();
      }

      if (recentDispatchTimestamps.length >= MAX_REQUESTS_PER_SEC) {
        const waitMs = RATE_WINDOW_MS - (now - recentDispatchTimestamps[0]) + 10;
        await sleep(Math.max(10, waitMs));
        continue;
      }

      const item = requestQueue.shift();
      recentDispatchTimestamps.push(Date.now());

      // Run task without blocking the slot timer for slow responses,
      // while strictly limiting dispatch rate to <= 5 requests per second.
      Promise.resolve()
        .then(() => item.taskFn())
        .then(item.resolve)
        .catch(item.reject);
    }
  } finally {
    isProcessingQueue = false;
  }
}

// ─── Storage Cache & History ─────────────────────────────────────────────────

async function getCachedResult(cacheKey) {
  const stored = await chrome.storage.local.get(cacheKey);
  const entry = stored[cacheKey];
  if (!entry) return null;

  if (Date.now() - Number(entry.timestamp || 0) > CACHE_TTL_MS) {
    await chrome.storage.local.remove(cacheKey);
    return null;
  }
  return entry;
}

async function setCachedResult(cacheKey, label, confidence, data) {
  const entry = {
    label,
    confidence,
    timestamp: Date.now(),
    data,
  };
  await chrome.storage.local.set({ [cacheKey]: entry });
  return entry;
}

async function recordHistory(entrySummary) {
  const stored = await chrome.storage.local.get({ [HISTORY_KEY]: [] });
  const existing = Array.isArray(stored[HISTORY_KEY]) ? stored[HISTORY_KEY] : [];
  const normalized = normalizeText(entrySummary.text).toLowerCase();

  const filtered = existing.filter(
    (item) => normalizeText(item.text).toLowerCase() !== normalized
  );
  filtered.unshift(entrySummary);
  await chrome.storage.local.set({
    [HISTORY_KEY]: filtered.slice(0, MAX_HISTORY_ITEMS),
  });
}

// ─── API Calls ───────────────────────────────────────────────────────────────

async function fetchJsonWithTimeout(url, options, timeoutMs) {
  const controller = new AbortController();
  const timerId = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(url, {
      ...options,
      signal: controller.signal,
    });
    if (!response.ok) {
      const errText = await response.text().catch(() => "");
      throw new Error(`HTTP ${response.status}: ${errText || response.statusText}`);
    }
    return await response.json();
  } finally {
    clearTimeout(timerId);
  }
}

function summarizeVerdict(mode, payload) {
  if (mode === "deep") {
    const finalVerdict = String(payload.final_verdict || "UNVERIFIABLE").toUpperCase();
    const confidence = Number(payload.final_confidence ?? 0.5);
    let label = "UNCERTAIN";
    if (finalVerdict.includes("REAL")) label = "REAL";
    else if (finalVerdict.includes("FAKE")) label = "FAKE";

    return {
      label,
      confidence,
      confidence_pct: Math.round(confidence * 1000) / 10,
      final_verdict: finalVerdict,
      credibility_grade: payload.credibility_grade || "",
    };
  }

  const label = String(payload.label || "UNCERTAIN").toUpperCase();
  const confidence = Number(payload.confidence ?? 0.5);
  return {
    label,
    confidence,
    confidence_pct: payload.confidence_pct ?? Math.round(confidence * 1000) / 10,
    final_verdict: label,
    credibility_grade: "",
  };
}

async function handleVerifyRequest(mode, rawText, requestedModelKey, skipHistory = false) {
  const text = normalizeText(rawText);
  if (!text || text.length < 5) {
    throw new Error("Headline text is too short.");
  }

  const settings = await getSettings();
  const modelKey = requestedModelKey || settings.modelKey;
  const cacheKey = buildCacheKey(mode, text, modelKey);

  // 1. Check 24h local cache
  const cached = await getCachedResult(cacheKey);
  if (cached && cached.data) {
    const summary = summarizeVerdict(mode, cached.data);
    if (!skipHistory) {
      await recordHistory({
        text,
        model_key: cached.data.model_key || modelKey,
        mode,
        timestamp: Date.now(),
        ...summary,
      });
    }
    return {
      ok: true,
      mode,
      cached: true,
      result: cached.data,
    };
  }

  // 2. Deduplicate concurrent identical requests
  if (inFlightRequests.has(cacheKey)) {
    return inFlightRequests.get(cacheKey);
  }

  const promise = (async () => {
    const endpoint = mode === "deep" ? "/api/verify" : "/api/predict";
    const body =
      mode === "deep"
        ? { text, model_key: modelKey }
        : { text, model_key: modelKey, run_shap: false, run_ai_analysis: false };
    const timeoutMs = mode === "deep" ? DEEP_TIMEOUT_MS : QUICK_TIMEOUT_MS;

    const data = await enqueueRateLimited(() =>
      fetchJsonWithTimeout(
        `${settings.apiUrl}${endpoint}`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        },
        timeoutMs
      )
    );

    const summary = summarizeVerdict(mode, data);
    await setCachedResult(cacheKey, summary.label, summary.confidence, data);

    if (!skipHistory) {
      await recordHistory({
        text,
        model_key: data.model_key || modelKey,
        mode,
        timestamp: Date.now(),
        ...summary,
      });
    }

    return {
      ok: true,
      mode,
      cached: false,
      result: data,
    };
  })();

  inFlightRequests.set(cacheKey, promise);
  try {
    return await promise;
  } finally {
    inFlightRequests.delete(cacheKey);
  }
}

async function handleHealthCheck(overrideUrl) {
  const settings = await getSettings();
  const baseUrl = sanitizeApiUrl(overrideUrl || settings.apiUrl);
  const data = await fetchJsonWithTimeout(
    `${baseUrl}/api/health`,
    { method: "GET" },
    5000
  );
  return { ok: true, apiUrl: baseUrl, health: data };
}

async function handleClearCache() {
  const all = await chrome.storage.local.get(null);
  const keysToRemove = Object.keys(all).filter(
    (k) => k.startsWith(CACHE_PREFIX) || k === HISTORY_KEY
  );
  if (keysToRemove.length > 0) {
    await chrome.storage.local.remove(keysToRemove);
  }
  return { ok: true, removed: keysToRemove.length };
}

// ─── Lifecycle & Message Listener ────────────────────────────────────────────

chrome.runtime.onInstalled.addListener(async () => {
  const existing = await chrome.storage.sync.get(null);
  const toSet = {};
  for (const [key, value] of Object.entries(DEFAULT_SETTINGS)) {
    if (existing[key] === undefined) {
      toSet[key] = value;
    }
  }
  if (Object.keys(toSet).length > 0) {
    await chrome.storage.sync.set(toSet);
  }
});

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (!message || typeof message.type !== "string") {
    return false;
  }

  (async () => {
    try {
      switch (message.type) {
        case "VERIFY_HEADLINE": {
          const resp = await handleVerifyRequest(
            "quick",
            message.text,
            message.modelKey,
            Boolean(message.skipHistory)
          );
          sendResponse(resp);
          break;
        }
        case "DEEP_VERIFY_HEADLINE": {
          const resp = await handleVerifyRequest(
            "deep",
            message.text,
            message.modelKey,
            Boolean(message.skipHistory)
          );
          sendResponse(resp);
          break;
        }
        case "CHECK_HEALTH": {
          const resp = await handleHealthCheck(message.apiUrl);
          sendResponse(resp);
          break;
        }
        case "CLEAR_CACHE": {
          const resp = await handleClearCache();
          sendResponse(resp);
          break;
        }
        default:
          sendResponse({ ok: false, error: `Unknown message type: ${message.type}` });
      }
    } catch (err) {
      const msg =
        err && err.name === "AbortError"
          ? "Request timed out while contacting FraudSpotter API."
          : (err && err.message) || "Failed to contact FraudSpotter API.";
      sendResponse({ ok: false, error: msg });
    }
  })();

  return true;
});
