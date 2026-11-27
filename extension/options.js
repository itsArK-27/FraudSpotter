/**
 * FraudSpotter — Options Page Script
 * Persists user preferences in chrome.storage.sync and tests backend connectivity.
 */

const DEFAULT_SETTINGS = {
  apiUrl: "http://localhost:7860",
  modelKey: "distilbert_kaggle",
  autoScan: true,
  maxHeadlines: 20,
};

const optionsForm = document.getElementById("options-form");
const apiUrlInput = document.getElementById("api-url");
const modelKeySelect = document.getElementById("model-key");
const maxHeadlinesInput = document.getElementById("max-headlines");
const autoScanCheckbox = document.getElementById("auto-scan");
const saveBtn = document.getElementById("save-btn");
const testBtn = document.getElementById("test-btn");
const clearCacheBtn = document.getElementById("clear-cache-btn");
const statusBox = document.getElementById("status-box");

function sanitizeApiUrl(raw) {
  const trimmed = String(raw || DEFAULT_SETTINGS.apiUrl).trim();
  return (trimmed || DEFAULT_SETTINGS.apiUrl).replace(/\/+$/, "");
}

function showStatus(type, message) {
  statusBox.className = `status-box status-box--visible status-box--${type}`;
  statusBox.textContent = message;
}

async function loadSettings() {
  const stored = await chrome.storage.sync.get(DEFAULT_SETTINGS);
  apiUrlInput.value = sanitizeApiUrl(stored.apiUrl);
  modelKeySelect.value = stored.modelKey || DEFAULT_SETTINGS.modelKey;
  maxHeadlinesInput.value =
    Number(stored.maxHeadlines) > 0 ? Number(stored.maxHeadlines) : 20;
  autoScanCheckbox.checked =
    stored.autoScan !== undefined ? Boolean(stored.autoScan) : true;
}

async function saveSettings(e) {
  e.preventDefault();

  const apiUrl = sanitizeApiUrl(apiUrlInput.value);
  if (!/^https?:\/\/.+/i.test(apiUrl)) {
    showStatus("error", "Please enter a valid http:// or https:// API server URL.");
    return;
  }

  const maxHeadlines = Math.max(
    1,
    Math.min(100, parseInt(maxHeadlinesInput.value, 10) || 20)
  );
  const settings = {
    apiUrl,
    modelKey: modelKeySelect.value || DEFAULT_SETTINGS.modelKey,
    maxHeadlines,
    autoScan: Boolean(autoScanCheckbox.checked),
  };

  saveBtn.disabled = true;
  try {
    await chrome.storage.sync.set(settings);
    apiUrlInput.value = apiUrl;
    maxHeadlinesInput.value = String(maxHeadlines);
    showStatus("success", "Settings saved successfully.");
  } catch (err) {
    showStatus("error", `Failed to save settings: ${(err && err.message) || err}`);
  } finally {
    saveBtn.disabled = false;
  }
}

async function testConnection() {
  const apiUrl = sanitizeApiUrl(apiUrlInput.value);
  if (!/^https?:\/\/.+/i.test(apiUrl)) {
    showStatus("error", "Please enter a valid http:// or https:// URL before testing.");
    return;
  }

  testBtn.disabled = true;
  showStatus("info", `Testing connection to ${apiUrl}/api/health ...`);

  try {
    const resp = await chrome.runtime.sendMessage({
      type: "CHECK_HEALTH",
      apiUrl,
    });
    if (!resp || !resp.ok || !resp.health) {
      throw new Error((resp && resp.error) || "Health endpoint did not respond.");
    }

    const h = resp.health;
    const loadedModels = Object.entries(h.models_available || {})
      .filter(([, ok]) => Boolean(ok))
      .map(([name]) => name);
    const judgeStatus = h.llm_judge_available ? "enabled" : "disabled";
    const modelSummary = loadedModels.length > 0 ? loadedModels.join(", ") : "none";

    showStatus(
      "success",
      `Connected to ${h.service || "FraudSpotter"} (v${h.version || "?"}) • Models: ${modelSummary} • AI Judge: ${judgeStatus}`
    );
  } catch (err) {
    showStatus(
      "error",
      `Connection failed: ${(err && err.message) || "Server unreachable"}`
    );
  } finally {
    testBtn.disabled = false;
  }
}

async function clearCache() {
  clearCacheBtn.disabled = true;
  try {
    const resp = await chrome.runtime.sendMessage({ type: "CLEAR_CACHE" });
    if (!resp || !resp.ok) {
      throw new Error((resp && resp.error) || "Unable to clear cache.");
    }
    showStatus("success", `Cleared ${resp.removed || 0} cached item(s) and history.`);
  } catch (err) {
    showStatus("error", `Failed to clear cache: ${(err && err.message) || err}`);
  } finally {
    clearCacheBtn.disabled = false;
  }
}

optionsForm.addEventListener("submit", saveSettings);
testBtn.addEventListener("click", testConnection);
clearCacheBtn.addEventListener("click", clearCache);

loadSettings();
