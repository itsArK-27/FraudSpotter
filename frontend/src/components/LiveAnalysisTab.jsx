import React, { useState } from 'react';
import { 
  ShieldCheck, 
  AlertTriangle, 
  Sparkles, 
  Zap, 
  Search, 
  RotateCcw, 
  Cpu, 
  BarChart3,
  Info
} from 'lucide-react';

export default function LiveAnalysisTab({ 
  models, 
  presets, 
  onScan, 
  onClearResult,
  loading, 
  result, 
  activeModel, 
  setActiveModel 
}) {
  const [inputText, setInputText] = useState("");
  const [runShap, setRunShap] = useState(false);
  const [hoveredToken, setHoveredToken] = useState(null);

  const handlePresetClick = (preset) => {
    setInputText(preset.text);
    if (preset.model_key) {
      setActiveModel(preset.model_key);
    }
    onScan(preset.text, preset.model_key || activeModel, runShap);
  };

  const handleClear = () => {
    setInputText("");
    if (onClearResult) {
      onClearResult();
    }
  };

  const handleSubmit = (e) => {
    e?.preventDefault();
    if (!inputText.trim()) return;
    onScan(inputText, activeModel, runShap);
  };

  const isReal = result?.label === "REAL";
  const probReal = result?.scores?.REAL ? (result.scores.REAL * 100).toFixed(1) : "50.0";
  const probFake = result?.scores?.FAKE ? (result.scores.FAKE * 100).toFixed(1) : "50.0";
  const certainty = result?.confidence_pct || 50.0;

  return (
    <div className="tab-pane-full">
      {/* Top Section: Full-Width Input Hub */}
      <section className="glass-panel input-hub-card">
        <div className="card-header-row">
          <div className="header-titles">
            <h2 className="section-title">
              <Search size={20} className="title-icon" />
              Live Headline Veracity Scanner
            </h2>
            <p className="section-desc">
              Input any news headline, breaking claim, or political statement for deep contextual analysis and explainability.
            </p>
          </div>

          <div className="controls-group">
            {/* Model Selector Dropdown */}
            <div className="control-item">
              <label className="control-label">
                <Cpu size={14} /> Backbone Model
              </label>
              <select 
                value={activeModel}
                onChange={(e) => setActiveModel(e.target.value)}
                className="select-dropdown"
              >
                {models.map((m) => (
                  <option key={m.key} value={m.key}>
                    {m.name} ({m.accuracy})
                  </option>
                ))}
              </select>
            </div>

            {/* Explainability Mode Toggle */}
            <div className="control-item">
              <label className="control-label">
                <Sparkles size={14} /> Explainability Engine
              </label>
              <button 
                type="button"
                onClick={() => setRunShap(!runShap)}
                className={`toggle-btn ${runShap ? 'active' : ''}`}
                title="SHAP computes exact Shapley values via Kernel Explainer"
              >
                <Zap size={14} />
                <span>{runShap ? "Deep SHAP (Rigorous)" : "Instant Salience (Fast)"}</span>
              </button>
            </div>
          </div>
        </div>

        {/* Text Area */}
        <form onSubmit={handleSubmit} className="input-form">
          <div className="textarea-wrapper">
            <textarea
              value={inputText}
              onChange={(e) => setInputText(e.target.value)}
              placeholder="Paste a headline, article lead, or viral claim here (e.g. 'BREAKING: Secret documents reveal...')"
              className="headline-textarea"
              rows={3}
            />
            <div className="textarea-footer">
              <span className="char-counter">
                {inputText.trim().split(/\s+/).filter(Boolean).length} words · {inputText.length} characters
              </span>
              <div className="textarea-actions">
                {inputText && (
                  <button 
                    type="button" 
                    onClick={handleClear} 
                    className="btn-icon" 
                    title="Clear input"
                  >
                    <RotateCcw size={15} />
                    <span>Clear</span>
                  </button>
                )}
                <button 
                  type="submit" 
                  disabled={loading || !inputText.trim()} 
                  className="btn-primary scan-btn"
                >
                  {loading ? (
                    <>
                      <div className="spinner-sm"></div>
                      <span>Analyzing Neural Weights...</span>
                    </>
                  ) : (
                    <>
                      <ShieldCheck size={18} />
                      <span>Scan Veracity Now</span>
                    </>
                  )}
                </button>
              </div>
            </div>
          </div>
        </form>

        {/* 1-Click Scenario Preset Cards */}
        <div className="presets-wrapper">
          <div className="presets-label">
            <Sparkles size={14} className="sparkle-icon" />
            <span>1-Click Test Scenarios:</span>
          </div>
          <div className="presets-grid">
            {presets.map((preset) => (
              <button
                key={preset.id}
                type="button"
                onClick={() => handlePresetClick(preset)}
                className="preset-chip"
                title={preset.note}
              >
                <span className={`preset-tag ${preset.tag === 'REAL' ? 'tag-real' : 'tag-fake'}`}>
                  {preset.tag}
                </span>
                <span className="preset-title">{preset.title}</span>
              </button>
            ))}
          </div>
        </div>
      </section>

      {/* Bottom Section: Veracity Dossier & Attribution Results or Loading State */}
      {loading ? (
        <section className="glass-panel scanning-dossier-card" aria-live="polite">
          <div className="scanning-header-row">
            <div className="scanning-icon-container">
              <Cpu size={24} className="spinning-cpu-icon" />
              <div className="scanning-pulse-ring"></div>
            </div>
            <div className="scanning-titles">
              <h3 className="scanning-title">Analyzing Neural Attention & Veracity Weights...</h3>
              <p className="scanning-subtitle">
                Computing transformer forward pass and token-level credibility attributions
              </p>
            </div>
          </div>

          <div className="scanning-track">
            <div className="scanning-beam"></div>
          </div>

          <div className="skeleton-grid">
            <div className="skeleton-shimmer skeleton-cell" />
            <div className="skeleton-shimmer skeleton-cell" />
            <div className="skeleton-shimmer skeleton-cell" />
            <div className="skeleton-shimmer skeleton-cell" />
          </div>

          <div className="skeleton-tokens">
            <div className="skeleton-shimmer skeleton-chip" style={{ width: '85px' }} />
            <div className="skeleton-shimmer skeleton-chip" style={{ width: '130px' }} />
            <div className="skeleton-shimmer skeleton-chip" style={{ width: '95px' }} />
            <div className="skeleton-shimmer skeleton-chip" style={{ width: '150px' }} />
            <div className="skeleton-shimmer skeleton-chip" style={{ width: '75px' }} />
            <div className="skeleton-shimmer skeleton-chip" style={{ width: '115px' }} />
          </div>
        </section>
      ) : result ? (
        <section className={`glass-panel result-dossier-card ${isReal ? 'dossier-real' : 'dossier-fake'}`}>
          {/* Main Verdict Banner */}
          <div className="verdict-banner">
            <div className="verdict-left">
              <div className={`verdict-glow-icon ${isReal ? 'icon-real' : 'icon-fake'}`}>
                {isReal ? <ShieldCheck size={38} /> : <AlertTriangle size={38} />}
              </div>
              <div className="verdict-details">
                <div className="verdict-eyebrow">
                  AUTOMATED VERACITY VERDICT · {result.model_key?.toUpperCase()}
                </div>
                <h1 className="verdict-title">
                  {isReal ? "VERIFIED AUTHENTIC NEWS" : "DISINFORMATION / FAKE NEWS DETECTED"}
                </h1>
                <p className="verdict-summary">
                  {isReal 
                    ? "Neutral journalistic structure, formal attribution, and factual reporting patterns detected."
                    : "Elevated emotional language, conspiratorial hooks, or sensationalist framing detected."}
                </p>
              </div>
            </div>

            <div className="verdict-right">
              <div className="certainty-gauge-box">
                <span className="certainty-value">{certainty}%</span>
                <span className="certainty-label">Model Certainty</span>
              </div>
            </div>
          </div>

          {/* Probability Distribution Meter */}
          <div className="prob-meter-container">
            <div className="prob-labels-row">
              <span className="prob-label-fake">
                🚨 Disinformation Probability: <strong>{probFake}%</strong>
              </span>
              <span className="prob-label-real">
                🛡️ Credibility Probability: <strong>{probReal}%</strong>
              </span>
            </div>
            <div className="meter-track-multi">
              <div 
                className="meter-bar-fake" 
                style={{ width: `${probFake}%` }}
                title={`Fake Probability: ${probFake}%`}
              ></div>
              <div 
                className="meter-bar-real" 
                style={{ width: `${probReal}%` }}
                title={`Real Probability: ${probReal}%`}
              ></div>
            </div>
          </div>

          {/* Quick Diagnostics Strip */}
          <div className="diagnostics-grid">
            <div className="diag-cell">
              <span className="diag-title">Assessment Severity</span>
              <span className={`diag-value ${isReal ? 'text-real' : 'text-fake'}`}>
                {isReal ? "LOW RISK · CREDIBLE JOURNALISM" : "HIGH RISK · POTENTIALLY FABRICATED"}
              </span>
            </div>
            <div className="diag-cell">
              <span className="diag-title">Inference Latency</span>
              <span className="diag-value font-mono">⚡ {result.elapsed_ms} ms</span>
            </div>
            <div className="diag-cell">
              <span className="diag-title">Active Checkpoint</span>
              <span className="diag-value">{models.find(m => m.key === result.model_key)?.name || result.model_key}</span>
            </div>
            <div className="diag-cell">
              <span className="diag-title">Attribution Technique</span>
              <span className="diag-value">
                {result.is_shap ? "Kernel SHAP Values" : "Instant Lexical Salience"}
              </span>
            </div>
          </div>

          {/* Word-Level Attribution Map */}
          <div className="attribution-section">
            <div className="attribution-header-bar">
              <div className="attr-title-group">
                <Sparkles size={17} className="sparkle-icon" />
                <h3 className="attr-heading">Word-Level Credibility Attribution Map</h3>
                <span className="attr-badge">
                  {result.is_shap ? "⚡ SHAP Kernel Active" : "⚡ Lexical Salience Active"}
                </span>
              </div>
              <div className="attr-legend">
                <span className="legend-chip legend-real">
                  <span className="dot dot-real"></span> Credibility Signal (Real)
                </span>
                <span className="legend-chip legend-fake">
                  <span className="dot dot-fake"></span> Disinformation Trigger (Fake)
                </span>
              </div>
            </div>

            {/* Token Chips */}
            <div className="tokens-cloud">
              {result.tokens?.map((token, idx) => {
                const val = result.values?.[idx] || 0;
                const isPositive = val > 0.005;
                const isNegative = val < -0.005;
                const absVal = Math.abs(val);
                const opacity = Math.min(1, Math.max(0.3, absVal * 2.5 + 0.2));

                let tokenClass = "token-neutral";
                let style = {};

                if (isPositive) {
                  tokenClass = "token-real";
                  style = {
                    backgroundColor: `rgba(16, 185, 129, ${opacity * 0.4})`,
                    borderColor: `rgba(16, 185, 129, ${opacity * 0.9})`,
                    color: '#a7f3d0',
                  };
                } else if (isNegative) {
                  tokenClass = "token-fake";
                  style = {
                    backgroundColor: `rgba(244, 63, 94, ${opacity * 0.4})`,
                    borderColor: `rgba(244, 63, 94, ${opacity * 0.9})`,
                    color: '#fecdd3',
                  };
                }

                return (
                  <span
                    key={idx}
                    className={`token-chip ${tokenClass}`}
                    style={style}
                    onMouseEnter={() => setHoveredToken({ token, val, idx })}
                    onMouseLeave={() => setHoveredToken(null)}
                    title={`${token}: ${val > 0 ? '+' : ''}${val.toFixed(4)} impact on authenticity`}
                  >
                    {token}
                  </span>
                );
              })}
            </div>

            <div className="attribution-footer-note">
              <Info size={13} />
              <span>
                {hoveredToken ? (
                  <strong>
                    "{hoveredToken.token}": {hoveredToken.val > 0 ? `+${hoveredToken.val.toFixed(4)} pushes towards REAL` : `${hoveredToken.val.toFixed(4)} pushes towards FAKE`}
                  </strong>
                ) : (
                  "Hover over individual words to inspect their mathematical contribution to the verdict."
                )}
              </span>
            </div>
          </div>

          {/* Top Predictors Horizontal Bar Chart */}
          {result.top_predictors && result.top_predictors.length > 0 && (
            <div className="predictors-chart-section">
              <div className="chart-header">
                <BarChart3 size={17} className="chart-icon" />
                <h3 className="chart-title">Key Linguistic Indicators (Top Predictors)</h3>
              </div>
              <div className="predictors-grid">
                {result.top_predictors.map((item, i) => {
                  const isPos = item.impact > 0;
                  const pctWidth = Math.min(100, Math.max(12, Math.abs(item.impact) * 140));
                  return (
                    <div key={i} className="predictor-row">
                      <div className="predictor-token-name font-mono">{item.token}</div>
                      <div className="predictor-bar-track">
                        <div 
                          className={`predictor-bar-fill ${isPos ? 'fill-real' : 'fill-fake'}`}
                          style={{ width: `${pctWidth}%` }}
                        ></div>
                      </div>
                      <div className={`predictor-impact-val font-mono ${isPos ? 'text-real' : 'text-fake'}`}>
                        {isPos ? `+${item.impact.toFixed(3)}` : item.impact.toFixed(3)}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </section>
      ) : (
        <section className="glass-panel ready-state-card animate-fade-in">
          <div className="ready-icon-halo">
            <ShieldCheck size={32} />
          </div>
          <h3 className="ready-title">Awaiting News Headline for Verification</h3>
          <p className="ready-desc">
            Type or paste a claim into the scanner above and click <strong>Scan Veracity Now</strong>, or select any of the 1-click test scenarios to evaluate credibility in real time.
          </p>
          <div className="ready-features-row">
            <span className="ready-feature-item">
              <Zap size={13} className="text-indigo" /> Sub-50ms Inference
            </span>
            <span className="ready-feature-item">
              <Sparkles size={13} className="text-indigo" /> Word-Level Attributions
            </span>
            <span className="ready-feature-item">
              <Cpu size={13} className="text-indigo" /> Multi-Model Architecture
            </span>
          </div>
        </section>
      )}
    </div>
  );
}
