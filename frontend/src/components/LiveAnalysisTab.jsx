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
  Info,
  Brain,
  Eye,
  Flag,
  CheckCircle,
  XCircle,
  Loader,
  Scale
} from 'lucide-react';
import VerifyReportCard from './VerifyReportCard';

export default function LiveAnalysisTab({ 
  models, 
  presets, 
  onScan, 
  onVerify,
  onClearResult,
  loading, 
  result, 
  verifyResult,
  verifyLoading,
  activeModel, 
  setActiveModel,
  aiAnalysis,
  aiLoading,
  aiAvailable,
  onAiAnalyze
}) {
  const [inputText, setInputText] = useState("");
  const [runShap, setRunShap] = useState(false);
  const [forceBackup, setForceBackup] = useState(false);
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

  const handleVerifySubmit = () => {
    if (!inputText.trim() || !onVerify) return;
    onVerify(inputText, activeModel, forceBackup);
  };

  const isUnavailable = !result?.label || result.label === "Model Unavailable";
  const isReal = result?.label === "REAL";
  const probReal = result?.scores?.REAL != null ? (Number(result.scores.REAL) * 100).toFixed(1) : "0.0";
  const probFake = result?.scores?.FAKE != null ? (Number(result.scores.FAKE) * 100).toFixed(1) : "0.0";
  const certainty = result?.confidence_pct != null ? result.confidence_pct : 0;

  return (
    <div className="tab-pane-full">
      {/* Top Section: Full-Width Input Hub */}
      <section className="glass-panel input-hub-card" id="section-live-input">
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

            {/* Dual-Track Demo Toggle */}
            <div className="control-item">
              <label className="control-label">
                <Scale size={14} /> Verification Track
              </label>
              <button
                type="button"
                role="switch"
                aria-checked={forceBackup}
                onClick={() => setForceBackup(!forceBackup)}
                className={`toggle-btn ${forceBackup ? 'active-amber' : ''}`}
                title="Toggle to simulate Track 2 Cold-Start Backup (3-Layer DistilBERT Stack) side-by-side"
              >
                <span className={`track-switch-dot ${forceBackup ? 'on' : ''}`} />
                <span>Simulate Cold-Start Backup</span>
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
                  disabled={loading || verifyLoading || !inputText.trim()} 
                  className="btn-primary scan-btn"
                  title="Fast BERT style prediction and token attribution"
                >
                  {loading ? (
                    <>
                      <div className="spinner-sm"></div>
                      <span>Analyzing Neural Weights...</span>
                    </>
                  ) : (
                    <>
                      <ShieldCheck size={18} />
                      <span>Quick Scan</span>
                    </>
                  )}
                </button>
                <button
                  type="button"
                  onClick={handleVerifySubmit}
                  disabled={loading || verifyLoading || !inputText.trim()}
                  className="btn-deep-verify scan-btn"
                  title="Full 3-layer verification: BERT Style + Web Evidence + AI Judge"
                >
                  {verifyLoading ? (
                    <>
                      <div className="spinner-sm"></div>
                      <span>Deep Verifying...</span>
                    </>
                  ) : (
                    <>
                      <Scale size={18} />
                      <span>Deep Verify</span>
                    </>
                  )}
                </button>
              </div>
            </div>
          </div>
        </form>

        {/* 1-Click Scenario Preset Cards */}
        <div className="presets-wrapper" id="section-live-presets">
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

      {/* Bottom Section: Single Unified Output View (Deep Verify OR Quick Scan) */}
      {verifyLoading ? (
        <section className="glass-panel scanning-dossier-card" id="section-live-verify" aria-live="polite">
          <div className="scanning-header-row">
            <div className="scanning-icon-container">
              <Scale size={24} className="spinning-cpu-icon" />
              <div className="scanning-pulse-ring"></div>
            </div>
            <div className="scanning-titles">
              <h3 className="scanning-title">Running Unified Deep Verification Pipeline...</h3>
              <p className="scanning-subtitle">
                Evaluating BERT style weights, live web grounding, crowd bridging consensus, and AI Judge synthesis
              </p>
            </div>
          </div>
          <div className="scanning-track">
            <div className="scanning-beam"></div>
          </div>
        </section>
      ) : verifyResult ? (
        <VerifyReportCard verifyResult={verifyResult} models={models} />
      ) : loading ? (
        <section className="glass-panel scanning-dossier-card" id="section-live-loading" aria-live="polite">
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
        <section className={`glass-panel result-dossier-card ${isReal ? 'dossier-real' : 'dossier-fake'}`} id="section-live-verdict">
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
                  {isUnavailable
                    ? "MODEL CHECKPOINT UNAVAILABLE"
                    : isReal
                      ? "VERIFIED AUTHENTIC NEWS"
                      : "DISINFORMATION / FAKE NEWS DETECTED"}
                </h1>
                <p className="verdict-summary">
                  {isUnavailable
                    ? "No trained checkpoint could be loaded for this model key. Verify model files or choose another backbone."
                    : isReal 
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
          <div className="attribution-section" id="section-live-attribution">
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
            <div className="predictors-chart-section" id="section-live-predictors">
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

          {/* ═══ Next-Step Upgrade & Inline Groq Check ═══ */}
          <div className="ai-analysis-section" id="section-live-ai">
            {!aiAnalysis && !aiLoading && (
              <div className="quick-scan-upgrade-row">
                {aiAvailable && (
                  <button
                    type="button"
                    onClick={onAiAnalyze}
                    className="btn-ai-analyze"
                    disabled={!result || verifyLoading}
                    title="Quick LLM style & manipulation check without web scraping"
                  >
                    <Brain size={18} />
                    <span>Groq Quick Check</span>
                    <span className="ai-badge">LLM Style</span>
                  </button>
                )}
                {onVerify && (
                  <button
                    type="button"
                    onClick={() => onVerify(result.text || inputText, result.model_key || activeModel, forceBackup)}
                    className="btn-deep-verify scan-btn"
                    disabled={loading || verifyLoading}
                    title="Replace with full unified Deep Verification (Web Grounding + Evidence + AI Judge)"
                  >
                    <Scale size={18} />
                    <span>Upgrade to Full Deep Verify</span>
                  </button>
                )}
              </div>
            )}

            {aiLoading && (
              <div className="ai-loading-state">
                <div className="ai-loading-header">
                  <Loader size={20} className="spinning-icon" />
                  <span>Running Groq contextual analysis...</span>
                </div>
                <div className="scanning-track">
                  <div className="scanning-beam"></div>
                </div>
              </div>
            )}

            {aiAnalysis && !aiLoading && (
              <div className="ai-analysis-card">
                <div className="ai-card-header">
                  <div className="ai-header-left">
                    <Brain size={20} className="ai-icon" />
                    <div>
                      <h3 className="ai-card-title">Groq Contextual Insight (Style Check)</h3>
                      <span className="ai-card-subtitle">
                        LLM reasoning supplement — upgrade to Deep Verify for live web grounding &amp; citations
                      </span>
                    </div>
                  </div>
                  <div className="ai-header-right">
                    <span className={`ai-verdict-pill ${
                      aiAnalysis.ai_verdict === 'LIKELY REAL' ? 'verdict-real' :
                      aiAnalysis.ai_verdict === 'LIKELY FAKE' ? 'verdict-fake' : 'verdict-uncertain'
                    }`}>
                      {aiAnalysis.ai_verdict === 'LIKELY REAL' ? <CheckCircle size={14} /> :
                       aiAnalysis.ai_verdict === 'LIKELY FAKE' ? <XCircle size={14} /> :
                       <Eye size={14} />}
                      {aiAnalysis.ai_verdict}
                    </span>
                    {aiAnalysis._meta?.latency_ms && (
                      <span className="ai-latency-pill">
                        ⚡ {aiAnalysis._meta.latency_ms}ms
                      </span>
                    )}
                  </div>
                </div>

                {/* Risk Summary */}
                <div className="ai-risk-summary">
                  <p>{aiAnalysis.risk_summary}</p>
                </div>

                {/* Analysis Grid */}
                <div className="ai-grid">
                  {/* Language Tone */}
                  <div className="ai-grid-cell">
                    <span className="ai-cell-label">Language Tone</span>
                    <span className={`ai-cell-value tone-${(aiAnalysis.language_tone || '').toLowerCase()}`}>
                      {aiAnalysis.language_tone || 'N/A'}
                    </span>
                  </div>

                  {/* Source Quality */}
                  <div className="ai-grid-cell">
                    <span className="ai-cell-label">Source Quality</span>
                    <span className={`ai-cell-value quality-${(aiAnalysis.source_quality || '').toLowerCase()}`}>
                      {aiAnalysis.source_quality || 'N/A'}
                    </span>
                  </div>

                  {/* Confidence Reasoning */}
                  <div className="ai-grid-cell ai-cell-wide">
                    <span className="ai-cell-label">Confidence Reasoning</span>
                    <span className="ai-cell-value">{aiAnalysis.confidence_reasoning}</span>
                  </div>
                </div>

                {/* Red Flags & Trust Signals */}
                <div className="ai-signals-row">
                  {aiAnalysis.key_red_flags?.length > 0 && (
                    <div className="ai-signal-group signal-red">
                      <div className="signal-header">
                        <Flag size={14} />
                        <span>Red Flags Detected</span>
                      </div>
                      <div className="signal-chips">
                        {aiAnalysis.key_red_flags.map((flag, i) => (
                          <span key={i} className="signal-chip chip-red">{flag}</span>
                        ))}
                      </div>
                    </div>
                  )}
                  {aiAnalysis.key_trust_signals?.length > 0 && (
                    <div className="ai-signal-group signal-green">
                      <div className="signal-header">
                        <CheckCircle size={14} />
                        <span>Trust Signals Found</span>
                      </div>
                      <div className="signal-chips">
                        {aiAnalysis.key_trust_signals.map((sig, i) => (
                          <span key={i} className="signal-chip chip-green">{sig}</span>
                        ))}
                      </div>
                    </div>
                  )}
                </div>

                {/* Manipulation Techniques */}
                {aiAnalysis.manipulation_techniques?.length > 0 && (
                  <div className="ai-techniques">
                    <div className="signal-header">
                      <AlertTriangle size={14} />
                      <span>Manipulation Techniques Identified</span>
                    </div>
                    <div className="signal-chips">
                      {aiAnalysis.manipulation_techniques.map((tech, i) => (
                        <span key={i} className="signal-chip chip-amber">{tech}</span>
                      ))}
                    </div>
                  </div>
                )}

                {/* Fact Check Suggestion */}
                {aiAnalysis.fact_check_suggestion && (
                  <div className="ai-fact-check">
                    <Info size={14} />
                    <span><strong>Fact-Check Suggestion:</strong> {aiAnalysis.fact_check_suggestion}</span>
                  </div>
                )}

                {/* Source Reasoning */}
                {aiAnalysis.source_reasoning && (
                  <div className="ai-source-reasoning">
                    <Eye size={14} />
                    <span><strong>Source Assessment:</strong> {aiAnalysis.source_reasoning}</span>
                  </div>
                )}

                {onVerify && (
                  <div className="quick-scan-upgrade-row">
                    <button
                      type="button"
                      onClick={() => onVerify(result.text || inputText, result.model_key || activeModel, forceBackup)}
                      className="btn-deep-verify scan-btn"
                      disabled={loading || verifyLoading}
                    >
                      <Scale size={18} />
                      <span>Upgrade to Full Deep Verify (Web + Fact-Checks)</span>
                    </button>
                  </div>
                )}
              </div>
            )}
          </div>
        </section>
      ) : null}
    </div>
  );
}
