/**
 * FraudSpotter — Toolbar Popup Script
 * Provides manual headline verification, API health status, and recent check history.
 */

const HISTORY_KEY = "fs_history";

const statusBadge = document.getElementById("status-badge");
const optionsBtn = document.getElementById("options-btn");
const optionsLink = document.getElementById("options-link");
const verifyForm = document.getElementById("verify-form");
const headlineInput = document.getElementById("headline-input");
const quickBtn = document.getElementById("quick-btn");
const deepBtn = document.getElementById("deep-btn");
const resultSection = document.getElementById("result-section");
const historyList = document.getElementById("history-list");

function createEl(tag, className, text) {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (text !== undefined && text !== null) el.textContent = String(text);
  return el;
}

function clearEl(el) {
  while (el.firstChild) {
    el.removeChild(el.firstChild);
  }
}

function formatRelativeTime(timestamp) {
  const diffSec = Math.max(0, Math.floor((Date.now() - Number(timestamp || 0)) / 1000));
  if (diffSec < 60) return "just now";
  if (diffSec < 3600) return `${Math.floor(diffSec / 60)}m ago`;
  if (diffSec < 86400) return `${Math.floor(diffSec / 3600)}h ago`;
  return `${Math.floor(diffSec / 86400)}d ago`;
}

function getVariant(label, confidence) {
  const norm = String(label || "").toUpperCase();
  const conf = Number(confidence ?? 0);
  if (norm.includes("REAL") && conf > 0.7) return "real";
  if (norm.includes("FAKE") && conf > 0.7) return "fake";
  return "uncertain";
}

function openOptions(e) {
  if (e) e.preventDefault();
  if (chrome.runtime.openOptionsPage) {
    chrome.runtime.openOptionsPage();
  }
}

async function checkServerStatus() {
  statusBadge.className = "status-badge";
  statusBadge.textContent = "Checking...";

  try {
    const resp = await chrome.runtime.sendMessage({ type: "CHECK_HEALTH" });
    if (resp && resp.ok && resp.health && resp.health.status === "online") {
      statusBadge.className = "status-badge status-badge--online";
      statusBadge.textContent = "🟢 Connected";
      statusBadge.title = `Connected to ${resp.apiUrl}`;
    } else {
      throw new Error((resp && resp.error) || "Offline");
    }
  } catch {
    statusBadge.className = "status-badge status-badge--offline";
    statusBadge.textContent = "🔴 Server offline";
    statusBadge.title = "Start FraudSpotter backend or update API URL in Settings.";
  }
}

function renderResult(mode, data) {
  clearEl(resultSection);
  resultSection.classList.remove("hidden");

  if (mode === "deep") {
    const verdict = String(data.final_verdict || "UNVERIFIABLE");
    const conf = Number(data.final_confidence ?? 0.5);
    const pct = Math.round(conf * 1000) / 10;
    const variant = getVariant(verdict, conf);
    const icon = variant === "real" ? "✅" : variant === "fake" ? "🚨" : "⚠️";

    const topRow = createEl("div", "result-top");
    topRow.appendChild(
      createEl("span", `result-verdict result-verdict--${variant}`, `${icon} ${verdict}`)
    );
    if (data.credibility_grade) {
      topRow.appendChild(createEl("span", "grade-pill", `Grade ${data.credibility_grade}`));
    }
    resultSection.appendChild(topRow);

    const track = createEl("div", "bar-track");
    const fill = createEl("div", `bar-fill bar-fill--${variant}`);
    fill.style.width = `${Math.max(4, Math.min(100, pct))}%`;
    track.appendChild(fill);
    resultSection.appendChild(track);

    resultSection.appendChild(
      createEl(
        "div",
        "result-meta",
        `Confidence: ${pct}% • Model: ${data.model_key || "distilbert_kaggle"} • ${
          data.total_elapsed_ms ?? 0
        }ms`
      )
    );

    const reasoning = data.layers?.llm_judge?.verdict_reasoning;
    if (reasoning) {
      resultSection.appendChild(createEl("p", "result-detail", reasoning));
    }
    if (data.recommendation) {
      resultSection.appendChild(
        createEl("p", "result-detail", `Recommendation: ${data.recommendation}`)
      );
    }
    return;
  }

  // Quick Scan
  const label = String(data.label || "UNCERTAIN").toUpperCase();
  const conf = Number(data.confidence ?? 0.5);
  const pct = data.confidence_pct ?? Math.round(conf * 1000) / 10;
  const variant = getVariant(label, conf);
  const icon = variant === "real" ? "✅" : variant === "fake" ? "🚨" : "⚠️";
  const verdictLabel =
    variant === "uncertain" ? `⚠️ UNCERTAIN (${label})` : `${icon} ${label}`;

  const topRow = createEl("div", "result-top");
  topRow.appendChild(
    createEl("span", `result-verdict result-verdict--${variant}`, verdictLabel)
  );
  resultSection.appendChild(topRow);

  const track = createEl("div", "bar-track");
  const fill = createEl("div", `bar-fill bar-fill--${variant}`);
  fill.style.width = `${Math.max(4, Math.min(100, pct))}%`;
  track.appendChild(fill);
  resultSection.appendChild(track);

  resultSection.appendChild(
    createEl(
      "div",
      "result-meta",
      `Confidence: ${pct}% • Model: ${data.model_key || "distilbert_kaggle"} • ${
        data.elapsed_ms ?? 0
      }ms`
    )
  );

  if (Array.isArray(data.top_predictors) && data.top_predictors.length > 0) {
    const signals = data.top_predictors
      .slice(0, 5)
      .map((p) => `${p.token} (${p.direction})`)
      .join(", ");
    resultSection.appendChild(
      createEl("p", "result-detail", `Top style signals: ${signals}`)
    );
  }
}

function renderError(message) {
  clearEl(resultSection);
  resultSection.classList.remove("hidden");
  resultSection.appendChild(createEl("p", "result-error", message));
}

async function runManualCheck(mode) {
  const text = headlineInput.value.trim();
  if (text.length < 10) {
    renderError("Please enter a headline of at least 10 characters.");
    return;
  }

  quickBtn.disabled = true;
  deepBtn.disabled = true;
  const activeBtn = mode === "deep" ? deepBtn : quickBtn;
  const prevLabel = activeBtn.textContent;
  activeBtn.textContent = mode === "deep" ? "⏳ Verifying..." : "⏳ Scanning...";

  try {
    const resp = await chrome.runtime.sendMessage({
      type: mode === "deep" ? "DEEP_VERIFY_HEADLINE" : "VERIFY_HEADLINE",
      text,
    });
    if (!resp || !resp.ok) {
      renderError((resp && resp.error) || "Verification request failed.");
    } else {
      renderResult(mode, resp.result);
      await loadHistory();
    }
  } catch (err) {
    renderError((err && err.message) || "Extension communication failed.");
  } finally {
    quickBtn.disabled = false;
    deepBtn.disabled = false;
    activeBtn.textContent = prevLabel;
  }
}

async function loadHistory() {
  const stored = await chrome.storage.local.get({ [HISTORY_KEY]: [] });
  const items = Array.isArray(stored[HISTORY_KEY]) ? stored[HISTORY_KEY] : [];

  clearEl(historyList);

  if (items.length === 0) {
    historyList.appendChild(
      createEl(
        "li",
        "history-empty",
        "No headlines checked yet. Browse a news site or scan one above."
      )
    );
    return;
  }

  for (const item of items.slice(0, 5)) {
    const li = createEl("li", "history-item");
    li.title = item.text;

    const top = createEl("div", "history-item__top");
    const variant = getVariant(item.final_verdict || item.label, item.confidence);
    const pct = Math.round(Number(item.confidence ?? 0) * 100);
    const labelText = item.final_verdict || item.label || "CHECKED";
    const gradeText = item.credibility_grade ? ` • ${item.credibility_grade}` : "";
    const pill = createEl(
      "span",
      `history-pill history-pill--${variant}`,
      `${labelText} ${pct}%${gradeText}`
    );
    const timeEl = createEl("span", "history-time", formatRelativeTime(item.timestamp));

    top.appendChild(pill);
    top.appendChild(timeEl);

    const textEl = createEl("div", "history-text", item.text);

    li.appendChild(top);
    li.appendChild(textEl);

    li.addEventListener("click", () => {
      headlineInput.value = item.text;
      headlineInput.focus();
    });

    historyList.appendChild(li);
  }
}

verifyForm.addEventListener("submit", (e) => {
  e.preventDefault();
  runManualCheck("quick");
});

deepBtn.addEventListener("click", () => {
  runManualCheck("deep");
});

optionsBtn.addEventListener("click", openOptions);
optionsLink.addEventListener("click", openOptions);

chrome.storage.onChanged.addListener((changes, area) => {
  if (area === "local" && changes[HISTORY_KEY]) {
    loadHistory();
  }
});

checkServerStatus();
loadHistory();
