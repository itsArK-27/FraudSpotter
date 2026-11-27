/**
 * FraudSpotter — Content Script
 * Detects headlines on news & social feeds, queries background.js with stagger,
 * injects non-intrusive trust badges, and renders safe interactive detail popups.
 */

(() => {
  if (window.__fraudSpotterLoaded) return;
  window.__fraudSpotterLoaded = true;

  const HEADLINE_SELECTOR = [
    "h1",
    "h2",
    "h3",
    "article h1",
    "article h2",
    "[data-testid='tweetText']",
    ".card-title",
    ".story-title",
    "a[href] > h2",
    "a[href] > h3",
  ].join(", ");

  const MIN_TEXT_LENGTH = 20;
  const STAGGER_MS = 200;
  const MUTATION_DEBOUNCE_MS = 500;
  const CONFIDENCE_THRESHOLD = 0.7;

  const DEFAULT_SETTINGS = {
    autoScan: true,
    maxHeadlines: 20,
    modelKey: "distilbert_kaggle",
  };

  let settings = { ...DEFAULT_SETTINGS };
  let processedCount = 0;
  let pendingElements = [];
  let isDrainingHeadlines = false;
  let mutationTimer = null;
  let activePopup = null;
  let activeBadge = null;

  // ─── Utilities ─────────────────────────────────────────────────────────────

  function sleep(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  function normalizeText(text) {
    return String(text || "").replace(/\s+/g, " ").trim();
  }

  function isSafeHttpUrl(url) {
    return typeof url === "string" && /^https?:\/\//i.test(url.trim());
  }

  function isInExcludedContainer(el) {
    if (!el || !el.closest) return true;
    if (el.closest(".fs-popup, .fs-badge")) return true;

    const structuralSkip = el.closest(
      "nav, footer, aside, [role='navigation'], [role='contentinfo'], [role='complementary'], .sidebar, .nav, .navbar, .menu, .footer, .widget"
    );
    if (structuralSkip) return true;

    const headerEl = el.closest("header, [role='banner']");
    if (headerEl) {
      // Allow main article headline inside <article><header><h1>...</h1></header></article>
      const insideArticle = Boolean(el.closest("article, main"));
      const isPrimaryHeading = el.tagName === "H1";
      if (!(insideArticle && isPrimaryHeading)) {
        return true;
      }
    }

    return false;
  }

  function isElementVisible(el) {
    if (!el || el.offsetHeight === 0 || el.offsetWidth === 0) return false;
    const style = window.getComputedStyle(el);
    return style.display !== "none" && style.visibility !== "hidden";
  }

  function extractHeadlineText(el) {
    // Clone without any injected FraudSpotter badges so text stays pure
    const clone = el.cloneNode(true);
    clone.querySelectorAll(".fs-badge").forEach((node) => node.remove());
    return normalizeText(clone.innerText || clone.textContent);
  }

  function isEligibleHeadline(el) {
    if (!el || el.nodeType !== Node.ELEMENT_NODE) return false;
    if (el.hasAttribute("data-fraudspotter-checked")) return false;
    if (el.querySelector(".fs-badge, [data-fraudspotter-checked]")) return false;
    if (el.closest("[data-fraudspotter-checked]")) return false;
    if (isInExcludedContainer(el)) return false;
    if (!isElementVisible(el)) return false;

    const text = extractHeadlineText(el);
    return text.length >= MIN_TEXT_LENGTH;
  }

  // ─── Badge Classification & Rendering ──────────────────────────────────────

  function classifyResult(state) {
    if (state.error) {
      return {
        variant: "error",
        icon: "⚠️",
        shortLabel: "Offline",
        verdictText: "API Unavailable",
        confidence: 0,
        confidencePct: 0,
        tooltip: `${state.error} • Click for details`,
      };
    }

    if (state.mode === "deep" && state.deep) {
      const verdict = String(state.deep.final_verdict || "UNVERIFIABLE").toUpperCase();
      const conf = Number(state.deep.final_confidence ?? 0.5);
      const pct = Math.round(conf * 100);
      const grade = state.deep.credibility_grade ? ` (${state.deep.credibility_grade})` : "";

      if (verdict.includes("REAL") && conf > CONFIDENCE_THRESHOLD) {
        return {
          variant: "real",
          icon: "✅",
          shortLabel: `REAL ${pct}%${grade}`,
          verdictText: verdict,
          confidence: conf,
          confidencePct: Math.round(conf * 1000) / 10,
          tooltip: `${verdict} (${pct}%) • Click for details`,
        };
      }
      if (verdict.includes("FAKE") && conf > CONFIDENCE_THRESHOLD) {
        return {
          variant: "fake",
          icon: "🚨",
          shortLabel: `FAKE ${pct}%${grade}`,
          verdictText: verdict,
          confidence: conf,
          confidencePct: Math.round(conf * 1000) / 10,
          tooltip: `${verdict} (${pct}%) • Click for details`,
        };
      }
      return {
        variant: "uncertain",
        icon: "⚠️",
        shortLabel: `${verdict === "UNVERIFIABLE" ? "UNVERIFIED" : "UNCERTAIN"} ${pct}%${grade}`,
        verdictText: verdict,
        confidence: conf,
        confidencePct: Math.round(conf * 1000) / 10,
        tooltip: `${verdict} (${pct}%) • Click for details`,
      };
    }

    const quick = state.quick || {};
    const label = String(quick.label || "UNCERTAIN").toUpperCase();
    const conf = Number(quick.confidence ?? 0.5);
    const pct = Math.round(conf * 100);
    const pctDetail = quick.confidence_pct ?? Math.round(conf * 1000) / 10;

    if (label === "REAL" && conf > CONFIDENCE_THRESHOLD) {
      return {
        variant: "real",
        icon: "✅",
        shortLabel: `REAL ${pct}%`,
        verdictText: "LIKELY REAL (Style)",
        confidence: conf,
        confidencePct: pctDetail,
        tooltip: `Confidence: ${pctDetail}% REAL • Click for details`,
      };
    }
    if (label === "FAKE" && conf > CONFIDENCE_THRESHOLD) {
      return {
        variant: "fake",
        icon: "🚨",
        shortLabel: `FAKE ${pct}%`,
        verdictText: "LIKELY FAKE (Style)",
        confidence: conf,
        confidencePct: pctDetail,
        tooltip: `Confidence: ${pctDetail}% FAKE • Click for details`,
      };
    }
    return {
      variant: "uncertain",
      icon: "⚠️",
      shortLabel: `UNCERTAIN ${pct}%`,
      verdictText: `UNCERTAIN (${label})`,
      confidence: conf,
      confidencePct: pctDetail,
      tooltip: `Confidence: ${pctDetail}% (${label}) • Click for details`,
    };
  }

  function applyBadgeState(badge, state) {
    badge.className = "fs-badge";
    if (state.loading) {
      badge.classList.add("fs-badge--loading");
      badge.textContent = "⏳ Checking...";
      badge.title = "FraudSpotter is analyzing this headline...";
      return;
    }

    const view = classifyResult(state);
    badge.classList.add(`fs-badge--${view.variant}`);
    badge.textContent = `${view.icon} ${view.shortLabel}`;
    badge.title = view.tooltip;
  }

  // ─── Safe Detail Popup Panel ───────────────────────────────────────────────

  function closePopup() {
    if (activePopup && activePopup.parentNode) {
      activePopup.parentNode.removeChild(activePopup);
    }
    activePopup = null;
    activeBadge = null;
  }

  function createEl(tag, className, text) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (text !== undefined && text !== null) el.textContent = String(text);
    return el;
  }

  function getGradeClass(grade) {
    const g = String(grade || "").toUpperCase();
    if (g === "A" || g === "B") return "fs-popup__grade--good";
    if (g === "C") return "fs-popup__grade--mid";
    return "fs-popup__grade--bad";
  }

  function renderPopupContents(popup, badge, state) {
    while (popup.firstChild) {
      popup.removeChild(popup.firstChild);
    }

    // Header
    const header = createEl("div", "fs-popup__header");
    const brand = createEl("span", "fs-popup__brand", "🛡️ FraudSpotter");
    const closeBtn = createEl("button", "fs-popup__close", "×");
    closeBtn.type = "button";
    closeBtn.setAttribute("aria-label", "Close FraudSpotter details");
    closeBtn.addEventListener("click", (e) => {
      e.preventDefault();
      e.stopPropagation();
      closePopup();
    });
    header.appendChild(brand);
    header.appendChild(closeBtn);
    popup.appendChild(header);

    // Headline preview
    const previewText =
      state.text.length > 160 ? `${state.text.slice(0, 157)}...` : state.text;
    popup.appendChild(createEl("div", "fs-popup__headline", previewText));

    if (state.error) {
      popup.appendChild(
        createEl(
          "div",
          "fs-popup__error",
          `Could not reach FraudSpotter API: ${state.error}`
        )
      );
    } else {
      const view = classifyResult(state);

      // Verdict + optional Grade
      const verdictRow = createEl("div", "fs-popup__verdict-row");
      const verdictEl = createEl(
        "span",
        `fs-popup__verdict fs-popup__verdict--${view.variant}`,
        `${view.icon} ${view.verdictText}`
      );
      verdictRow.appendChild(verdictEl);

      if (state.deep && state.deep.credibility_grade) {
        const gradeEl = createEl(
          "span",
          `fs-popup__grade ${getGradeClass(state.deep.credibility_grade)}`,
          `Grade ${state.deep.credibility_grade}`
        );
        verdictRow.appendChild(gradeEl);
      }
      popup.appendChild(verdictRow);

      // Confidence bar
      const track = createEl("div", "fs-popup__bar-track");
      const fill = createEl("div", `fs-popup__bar-fill fs-popup__bar-fill--${view.variant}`);
      fill.style.width = `${Math.max(4, Math.min(100, view.confidencePct))}%`;
      track.appendChild(fill);
      popup.appendChild(track);

      // Meta line
      const elapsed =
        state.mode === "deep" && state.deep
          ? state.deep.total_elapsed_ms
          : state.quick?.elapsed_ms;
      const modelName =
        (state.mode === "deep" ? state.deep?.model_key : state.quick?.model_key) ||
        settings.modelKey;
      const metaText = `Confidence: ${view.confidencePct}% • Model: ${modelName}${
        elapsed !== undefined ? ` • ${elapsed}ms` : ""
      }`;
      popup.appendChild(createEl("div", "fs-popup__meta", metaText));

      // Top style predictors (from quick scan or deep layer 1)
      const predictors =
        state.deep?.layers?.style_classifier?.top_predictors ||
        state.quick?.top_predictors ||
        [];
      if (Array.isArray(predictors) && predictors.length > 0) {
        const predSec = createEl("div", "fs-popup__section");
        predSec.appendChild(createEl("div", "fs-popup__section-title", "Key Style Signals"));
        const tokenWrap = createEl("div", "fs-popup__tokens");
        for (const item of predictors.slice(0, 6)) {
          const dir = String(item.direction || "").toUpperCase() === "REAL" ? "real" : "fake";
          const chip = createEl(
            "span",
            `fs-popup__token fs-popup__token--${dir}`,
            `${item.token} (${dir})`
          );
          tokenWrap.appendChild(chip);
        }
        predSec.appendChild(tokenWrap);
        popup.appendChild(predSec);
      }

      // Deep Verification layers
      if (state.deep) {
        const judge = state.deep.layers?.llm_judge;
        const evidence = state.deep.layers?.evidence_retrieval;

        if (judge && judge.verdict_reasoning) {
          const judgeSec = createEl("div", "fs-popup__section");
          judgeSec.appendChild(createEl("div", "fs-popup__section-title", "AI Judge Reasoning"));
          judgeSec.appendChild(createEl("p", "fs-popup__text", judge.verdict_reasoning));
          popup.appendChild(judgeSec);
        }

        if (evidence) {
          const evSec = createEl("div", "fs-popup__section");
          evSec.appendChild(createEl("div", "fs-popup__section-title", "Evidence Summary"));

          const factChecks = Array.isArray(evidence.fact_checks) ? evidence.fact_checks : [];
          const articles = Array.isArray(evidence.corroborating_articles)
            ? evidence.corroborating_articles
            : [];
          const similar = Array.isArray(evidence.similar_past_claims)
            ? evidence.similar_past_claims
            : [];

          if (factChecks.length === 0 && articles.length === 0 && similar.length === 0) {
            evSec.appendChild(
              createEl(
                "p",
                "fs-popup__text",
                "No external fact-checks or corroborating articles found."
              )
            );
          } else {
            const list = createEl("ul", "fs-popup__list");

            for (const fc of factChecks.slice(0, 3)) {
              const li = createEl("li", "fs-popup__list-item");
              const prefix = createEl(
                "span",
                null,
                `Fact-check (${fc.publisher || "Source"}): ${fc.rating || "Reviewed"} `
              );
              li.appendChild(prefix);
              if (isSafeHttpUrl(fc.url)) {
                const link = createEl("a", "fs-popup__link", "View");
                link.href = fc.url;
                link.target = "_blank";
                link.rel = "noopener noreferrer";
                li.appendChild(link);
              }
              list.appendChild(li);
            }

            for (const art of articles.slice(0, 3)) {
              const li = createEl("li", "fs-popup__list-item");
              const titleText = `${art.source || "News"}: ${art.title || "Related article"} `;
              li.appendChild(createEl("span", null, titleText));
              if (isSafeHttpUrl(art.url)) {
                const link = createEl("a", "fs-popup__link", "Read");
                link.href = art.url;
                link.target = "_blank";
                link.rel = "noopener noreferrer";
                li.appendChild(link);
              }
              list.appendChild(li);
            }

            if (similar.length > 0) {
              const topSim = similar[0];
              list.appendChild(
                createEl(
                  "li",
                  "fs-popup__list-item",
                  `Similar past claim (${topSim.verdict || "Checked"}): ${topSim.claim || ""}`
                )
              );
            }

            evSec.appendChild(list);
          }
          popup.appendChild(evSec);
        }

        if (state.deep.recommendation) {
          const recSec = createEl("div", "fs-popup__section");
          recSec.appendChild(createEl("div", "fs-popup__section-title", "Recommendation"));
          recSec.appendChild(createEl("p", "fs-popup__text", state.deep.recommendation));
          popup.appendChild(recSec);
        }
      }
    }

    // Deep Verify button (shown when deep result hasn't been fetched yet)
    if (!state.deep) {
      const deepBtn = createEl(
        "button",
        "fs-popup__deep-btn",
        state.deepLoading
          ? "⏳ Running Evidence + AI Judge..."
          : "🔍 Deep Verify (Evidence + AI Judge)"
      );
      deepBtn.type = "button";
      deepBtn.disabled = Boolean(state.deepLoading);
      deepBtn.addEventListener("click", async (e) => {
        e.preventDefault();
        e.stopPropagation();
        if (state.deepLoading) return;

        state.deepLoading = true;
        renderPopupContents(popup, badge, state);

        try {
          const response = await chrome.runtime.sendMessage({
            type: "DEEP_VERIFY_HEADLINE",
            text: state.text,
          });

          if (!response || !response.ok) {
            state.error = (response && response.error) || "Deep verification failed.";
          } else {
            state.error = null;
            state.mode = "deep";
            state.deep = response.result;
            applyBadgeState(badge, state);
          }
        } catch (err) {
          state.error = (err && err.message) || "Extension communication error.";
        } finally {
          state.deepLoading = false;
          if (popup.isConnected) {
            renderPopupContents(popup, badge, state);
            positionPopup(popup, badge);
          }
        }
      });
      popup.appendChild(deepBtn);
    }
  }

  function positionPopup(popup, badge) {
    const rect = badge.getBoundingClientRect();
    const margin = 12;
    const popupWidth = 320;
    const popupHeight = Math.min(popup.offsetHeight || 340, 400);

    let top = rect.bottom + 8;
    if (top + popupHeight > window.innerHeight - margin) {
      top = Math.max(margin, rect.top - popupHeight - 8);
    }

    let left = rect.left;
    if (left + popupWidth > window.innerWidth - margin) {
      left = Math.max(margin, window.innerWidth - popupWidth - margin);
    }
    left = Math.max(margin, left);

    popup.style.top = `${Math.round(top)}px`;
    popup.style.left = `${Math.round(left)}px`;
  }

  function openPopupForBadge(badge, state) {
    if (activeBadge === badge && activePopup) {
      closePopup();
      return;
    }

    closePopup();
    const popup = createEl("div", "fs-popup");
    popup.setAttribute("role", "dialog");
    popup.setAttribute("aria-label", "FraudSpotter verification details");
    popup.addEventListener("click", (e) => e.stopPropagation());

    renderPopupContents(popup, badge, state);
    document.body.appendChild(popup);
    positionPopup(popup, badge);

    activePopup = popup;
    activeBadge = badge;
  }

  // Close popup on outside click or Escape
  document.addEventListener("click", (e) => {
    if (!activePopup) return;
    const target = e.target;
    if (target instanceof Node && (activePopup.contains(target) || (activeBadge && activeBadge.contains(target)))) {
      return;
    }
    closePopup();
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && activePopup) {
      closePopup();
    }
  });

  // ─── Headline Queue & Scanning ─────────────────────────────────────────────

  async function processSingleHeadline(el, text) {
    const state = {
      text,
      mode: "quick",
      loading: true,
      quick: null,
      deep: null,
      deepLoading: false,
      error: null,
    };

    const badge = createEl("span", "fs-badge fs-badge--loading", "⏳ Checking...");
    badge.setAttribute("role", "button");
    badge.setAttribute("tabindex", "0");
    applyBadgeState(badge, state);

    const handleToggle = (e) => {
      e.preventDefault();
      e.stopPropagation();
      if (state.loading) return;
      openPopupForBadge(badge, state);
    };

    badge.addEventListener("click", handleToggle);
    badge.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        handleToggle(e);
      }
    });

    el.appendChild(badge);

    try {
      const response = await chrome.runtime.sendMessage({
        type: "VERIFY_HEADLINE",
        text,
      });

      state.loading = false;
      if (!response || !response.ok) {
        state.error = (response && response.error) || "Verification failed.";
      } else {
        state.quick = response.result;
      }
    } catch (err) {
      state.loading = false;
      state.error = (err && err.message) || "Could not contact FraudSpotter extension.";
    }

    applyBadgeState(badge, state);
  }

  async function drainHeadlineQueue() {
    if (isDrainingHeadlines) return;
    isDrainingHeadlines = true;

    try {
      while (pendingElements.length > 0 && processedCount < settings.maxHeadlines) {
        const el = pendingElements.shift();
        if (!el || !el.isConnected) continue;
        if (!isEligibleHeadline(el)) continue;

        const text = extractHeadlineText(el);
        if (text.length < MIN_TEXT_LENGTH) continue;

        el.setAttribute("data-fraudspotter-checked", "true");
        processedCount += 1;

        // Fire verification without awaiting completion of previous item's network latency,
        // while staggering dispatch by 200ms.
        processSingleHeadline(el, text);

        if (pendingElements.length > 0 && processedCount < settings.maxHeadlines) {
          await sleep(STAGGER_MS);
        }
      }
    } finally {
      isDrainingHeadlines = false;
    }
  }

  function scanRoot(root) {
    if (!settings.autoScan) return;
    if (processedCount >= settings.maxHeadlines) return;
    if (!root || root.nodeType !== Node.ELEMENT_NODE) return;

    const candidates = [];
    if (root.matches && root.matches(HEADLINE_SELECTOR)) {
      candidates.push(root);
    }
    if (root.querySelectorAll) {
      candidates.push(...root.querySelectorAll(HEADLINE_SELECTOR));
    }

    for (const el of candidates) {
      if (processedCount + pendingElements.length >= settings.maxHeadlines) break;
      if (isEligibleHeadline(el) && !pendingElements.includes(el)) {
        pendingElements.push(el);
      }
    }

    if (pendingElements.length > 0) {
      drainHeadlineQueue();
    }
  }

  // ─── MutationObserver (Infinite Scroll / Dynamic Feeds) ────────────────────

  function setupMutationObserver() {
    if (!document.body) return;

    const observer = new MutationObserver((mutations) => {
      if (!settings.autoScan) return;
      if (processedCount >= settings.maxHeadlines) return;

      let hasRelevantAdditions = false;
      for (const mutation of mutations) {
        for (const node of mutation.addedNodes) {
          if (node.nodeType !== Node.ELEMENT_NODE) continue;
          if (
            node.classList &&
            (node.classList.contains("fs-badge") || node.classList.contains("fs-popup"))
          ) {
            continue;
          }
          hasRelevantAdditions = true;
          break;
        }
        if (hasRelevantAdditions) break;
      }

      if (!hasRelevantAdditions) return;

      clearTimeout(mutationTimer);
      mutationTimer = setTimeout(() => {
        scanRoot(document.body);
      }, MUTATION_DEBOUNCE_MS);
    });

    observer.observe(document.body, {
      childList: true,
      subtree: true,
    });
  }

  // ─── Initialization ────────────────────────────────────────────────────────

  async function init() {
    try {
      const stored = await chrome.storage.sync.get(DEFAULT_SETTINGS);
      settings = {
        autoScan: stored.autoScan !== undefined ? Boolean(stored.autoScan) : true,
        maxHeadlines: Number(stored.maxHeadlines) > 0 ? Number(stored.maxHeadlines) : 20,
        modelKey: stored.modelKey || DEFAULT_SETTINGS.modelKey,
      };
    } catch {
      settings = { ...DEFAULT_SETTINGS };
    }

    chrome.storage.onChanged.addListener((changes, area) => {
      if (area !== "sync") return;
      if (changes.autoScan) {
        settings.autoScan = Boolean(changes.autoScan.newValue);
        if (settings.autoScan) scanRoot(document.body);
      }
      if (changes.maxHeadlines && Number(changes.maxHeadlines.newValue) > 0) {
        settings.maxHeadlines = Number(changes.maxHeadlines.newValue);
      }
      if (changes.modelKey && changes.modelKey.newValue) {
        settings.modelKey = changes.modelKey.newValue;
      }
    });

    if (settings.autoScan && document.body) {
      scanRoot(document.body);
    }
    setupMutationObserver();
  }

  init();
})();
