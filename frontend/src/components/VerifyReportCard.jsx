import React from 'react';
import {
  ShieldCheck,
  AlertTriangle,
  Scale,
  Newspaper,
  FileSearch,
  ExternalLink,
  CheckCircle,
  XCircle,
  HelpCircle,
  Sparkles,
  Cpu,
  Clock,
  Flag,
  Info,
  History,
  BarChart3,
} from 'lucide-react';

function getGradeTheme(grade) {
  const g = (grade || 'C').toUpperCase();
  if (g === 'A' || g === 'B') return 'grade-high';
  if (g === 'C') return 'grade-medium';
  return 'grade-low';
}

function getVerdictTheme(verdict) {
  const v = (verdict || '').toUpperCase();
  if (v.includes('REAL')) return 'verdict-real';
  if (v.includes('FAKE')) return 'verdict-fake';
  return 'verdict-uncertain';
}

function formatDate(dateStr) {
  if (!dateStr) return '';
  try {
    const parsed = new Date(dateStr);
    if (Number.isNaN(parsed.getTime())) return dateStr;
    return parsed.toLocaleDateString(undefined, {
      year: 'numeric',
      month: 'short',
      day: 'numeric',
    });
  } catch {
    return dateStr;
  }
}

export default function VerifyReportCard({ verifyResult, models = [] }) {
  if (!verifyResult) return null;

  const {
    model_key: modelKey,
    layers = {},
    final_verdict: finalVerdict = 'UNVERIFIABLE',
    final_confidence: finalConfidence = 0,
    credibility_grade: credibilityGrade = 'C',
    recommendation = '',
    total_elapsed_ms: totalElapsedMs = 0,
  } = verifyResult;

  const styleLayer = layers?.style_classifier || null;
  const evidenceLayer = layers?.evidence_retrieval || null;
  const judgeLayer = layers?.llm_judge || null;

  const gradeClass = getGradeTheme(credibilityGrade);
  const verdictClass = getVerdictTheme(finalVerdict);
  const confidencePct = (Number(finalConfidence || 0) * 100).toFixed(1);
  const modelName = models.find((m) => m.key === modelKey)?.name || modelKey;

  const factChecks = evidenceLayer?.fact_checks || [];
  const articles = evidenceLayer?.corroborating_articles || [];
  const similarClaims = evidenceLayer?.similar_past_claims || [];

  const styleIsReal = styleLayer?.label === 'REAL';
  const probReal = styleLayer?.scores?.REAL != null ? (styleLayer.scores.REAL * 100).toFixed(1) : '50.0';
  const probFake = styleLayer?.scores?.FAKE != null ? (styleLayer.scores.FAKE * 100).toFixed(1) : '50.0';

  const judgeStyle = judgeLayer?.style_analysis || {};
  const judgeEvidence = judgeLayer?.evidence_summary || {};

  return (
    <section
      className={`glass-panel verify-report-card ${gradeClass}`}
      id="section-live-verify"
      aria-label="3-Layer Deep Verification Report"
    >
      {/* Top Banner: Credibility Grade + Final Verdict */}
      <div className="verify-header-banner">
        <div className="verify-header-left">
          <div
            className={`verify-grade-badge ${gradeClass}`}
            title={`Credibility Grade: ${credibilityGrade}`}
          >
            <span className="verify-grade-letter">{credibilityGrade}</span>
            <span className="verify-grade-label">GRADE</span>
          </div>

          <div className="verify-title-block">
            <div className="verify-eyebrow">
              <Scale size={13} />
              <span>3-LAYER DEEP VERIFICATION REPORT · {modelName?.toUpperCase()}</span>
            </div>
            <div className="verify-verdict-row">
              <h2 className="verify-final-verdict">{finalVerdict}</h2>
              <span className={`ai-verdict-pill ${verdictClass}`}>
                {verdictClass === 'verdict-real' ? (
                  <CheckCircle size={14} />
                ) : verdictClass === 'verdict-fake' ? (
                  <XCircle size={14} />
                ) : (
                  <HelpCircle size={14} />
                )}
                <span>{confidencePct}% Confidence</span>
              </span>
            </div>
            {recommendation && (
              <div className="verify-recommendation-bar">
                <Info size={15} />
                <span>
                  <strong>Recommendation:</strong> {recommendation}
                </span>
              </div>
            )}
          </div>
        </div>

        <div className="verify-header-meta">
          <div className="verify-latency-pill font-mono">
            <Clock size={13} />
            <span>{totalElapsedMs} ms total</span>
          </div>
        </div>
      </div>

      {/* 3-Layer Stack */}
      <div className="verify-layers-grid">
        {/* LAYER 1: Style Analysis (BERT) */}
        <div className="verify-layer-panel">
          <div className="verify-layer-header">
            <div className="verify-layer-title-group">
              <span className="verify-layer-num font-mono">LAYER 1</span>
              <Cpu size={17} className="title-icon" />
              <h3 className="verify-layer-title">Style Analysis (BERT Classifier)</h3>
            </div>
            {styleLayer && (
              <div className="verify-layer-badges">
                <span className={`ai-verdict-pill ${styleIsReal ? 'verdict-real' : 'verdict-fake'}`}>
                  {styleIsReal ? <ShieldCheck size={13} /> : <AlertTriangle size={13} />}
                  <span>
                    {styleLayer.label} ({styleLayer.confidence_pct}%)
                  </span>
                </span>
                <span className="ai-latency-pill">⚡ {styleLayer.elapsed_ms} ms</span>
              </div>
            )}
          </div>

          {styleLayer ? (
            <div className="verify-layer-body">
              <div className="prob-meter-container">
                <div className="prob-labels-row">
                  <span className="prob-label-fake">
                    Disinformation Style: <strong>{probFake}%</strong>
                  </span>
                  <span className="prob-label-real">
                    Credible Style: <strong>{probReal}%</strong>
                  </span>
                </div>
                <div className="meter-track-multi">
                  <div className="meter-bar-fake" style={{ width: `${probFake}%` }} />
                  <div className="meter-bar-real" style={{ width: `${probReal}%` }} />
                </div>
              </div>

              {styleLayer.top_predictors && styleLayer.top_predictors.length > 0 && (
                <div className="verify-predictors-wrap">
                  <div className="verify-sublabel">
                    <BarChart3 size={14} />
                    <span>Top Style Predictor Tokens</span>
                  </div>
                  <div className="predictors-grid">
                    {styleLayer.top_predictors.map((item, idx) => {
                      const isPos = item.impact > 0;
                      const pctWidth = Math.min(100, Math.max(12, Math.abs(item.impact) * 140));
                      return (
                        <div key={idx} className="predictor-row">
                          <div className="predictor-token-name font-mono">{item.token}</div>
                          <div className="predictor-bar-track">
                            <div
                              className={`predictor-bar-fill ${isPos ? 'fill-real' : 'fill-fake'}`}
                              style={{ width: `${pctWidth}%` }}
                            />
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
            </div>
          ) : (
            <div className="verify-empty-state">Style classifier output was unavailable.</div>
          )}
        </div>

        {/* LAYER 2: Evidence Found */}
        <div className="verify-layer-panel">
          <div className="verify-layer-header">
            <div className="verify-layer-title-group">
              <span className="verify-layer-num font-mono">LAYER 2</span>
              <FileSearch size={17} className="title-icon" />
              <h3 className="verify-layer-title">Evidence Retrieval</h3>
            </div>
            {evidenceLayer && (
              <div className="verify-layer-badges">
                <span className="verify-stat-pill">
                  Fact-Checks: <strong>{factChecks.length}</strong>
                </span>
                <span className="verify-stat-pill">
                  News Sources: <strong>{evidenceLayer.source_count || 0}</strong>
                </span>
                <span className="verify-stat-pill">
                  Past Claims: <strong>{similarClaims.length}</strong>
                </span>
                <span className="ai-latency-pill">⚡ {evidenceLayer.retrieval_time_ms} ms</span>
              </div>
            )}
          </div>

          {evidenceLayer ? (
            <div className="verify-layer-body verify-evidence-sections">
              {/* Fact-Checks */}
              <div className="verify-evidence-group">
                <div className="verify-sublabel">
                  <ShieldCheck size={14} />
                  <span>External Fact-Checks ({factChecks.length})</span>
                </div>
                {factChecks.length > 0 ? (
                  <ul className="verify-evidence-list">
                    {factChecks.map((fc, idx) => (
                      <li key={idx} className="verify-evidence-item">
                        <div className="verify-evidence-item-top">
                          <span className="verify-publisher-tag">{fc.publisher || 'Fact-Checker'}</span>
                          <span className="verify-rating-pill">{fc.rating || 'Reviewed'}</span>
                          {fc.review_date && (
                            <span className="verify-date-text">{formatDate(fc.review_date)}</span>
                          )}
                        </div>
                        {fc.claim_reviewed && (
                          <p className="verify-evidence-text">"{fc.claim_reviewed}"</p>
                        )}
                        {fc.url && (
                          <a
                            href={fc.url}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="verify-source-link"
                          >
                            <span>Read Fact-Check</span>
                            <ExternalLink size={12} />
                          </a>
                        )}
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="verify-muted-note">No matching entries found in fact-check databases.</p>
                )}
              </div>

              {/* Corroborating News Articles */}
              <div className="verify-evidence-group">
                <div className="verify-sublabel">
                  <Newspaper size={14} />
                  <span>Corroborating News Articles ({articles.length})</span>
                </div>
                {articles.length > 0 ? (
                  <ul className="verify-evidence-list">
                    {articles.map((art, idx) => (
                      <li key={idx} className="verify-evidence-item">
                        <div className="verify-evidence-item-top">
                          <span className="verify-publisher-tag">{art.source || 'News Source'}</span>
                          {art.published_at && (
                            <span className="verify-date-text">{formatDate(art.published_at)}</span>
                          )}
                        </div>
                        {art.url ? (
                          <a
                            href={art.url}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="verify-article-title-link"
                          >
                            <span>{art.title || art.url}</span>
                            <ExternalLink size={13} />
                          </a>
                        ) : (
                          <p className="verify-evidence-text">{art.title}</p>
                        )}
                        {art.snippet && <p className="verify-evidence-snippet">{art.snippet}</p>}
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="verify-muted-note">No corroborating recent news articles retrieved.</p>
                )}
              </div>

              {/* Similar Past Claims */}
              <div className="verify-evidence-group">
                <div className="verify-sublabel">
                  <History size={14} />
                  <span>Similar Previously Verified Claims ({similarClaims.length})</span>
                </div>
                {similarClaims.length > 0 ? (
                  <ul className="verify-evidence-list">
                    {similarClaims.map((item, idx) => (
                      <li key={idx} className="verify-evidence-item">
                        <div className="verify-evidence-item-top">
                          <span className="verify-rating-pill">{item.verdict || 'UNKNOWN'}</span>
                          <span className="verify-date-text font-mono">
                            {((Number(item.similarity || 0)) * 100).toFixed(1)}% match
                          </span>
                          {item.date && <span className="verify-date-text">{item.date}</span>}
                        </div>
                        <p className="verify-evidence-text">"{item.claim}"</p>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="verify-muted-note">No similar claims in local verification history.</p>
                )}
              </div>
            </div>
          ) : (
            <div className="verify-empty-state">
              Evidence retrieval was skipped or unavailable for this verification run.
            </div>
          )}
        </div>

        {/* LAYER 3: AI Judge Verdict */}
        <div className="verify-layer-panel">
          <div className="verify-layer-header">
            <div className="verify-layer-title-group">
              <span className="verify-layer-num font-mono">LAYER 3</span>
              <Sparkles size={17} className="sparkle-icon" />
              <h3 className="verify-layer-title">AI Judge Verdict & Reasoning</h3>
            </div>
            {judgeLayer && (
              <div className="verify-layer-badges">
                <span className={`verify-mini-grade ${gradeClass}`}>Grade {credibilityGrade}</span>
                {judgeLayer._meta?.latency_ms != null && (
                  <span className="ai-latency-pill">⚡ {judgeLayer._meta.latency_ms} ms</span>
                )}
              </div>
            )}
          </div>

          {judgeLayer ? (
            <div className="verify-layer-body">
              {judgeLayer.verdict_reasoning && (
                <div className="verify-judge-reasoning">
                  <p>{judgeLayer.verdict_reasoning}</p>
                </div>
              )}

              <div className="ai-grid verify-judge-grid">
                <div className="ai-grid-cell">
                  <span className="ai-cell-label">Language Tone</span>
                  <span className={`ai-cell-value tone-${(judgeStyle.language_tone || '').toLowerCase()}`}>
                    {judgeStyle.language_tone || 'N/A'}
                  </span>
                </div>

                <div className="ai-grid-cell">
                  <span className="ai-cell-label">Fact-Check Consensus</span>
                  <span className="ai-cell-value">
                    {judgeEvidence.factcheck_consensus || 'None found'}
                  </span>
                </div>

                <div className="ai-grid-cell">
                  <span className="ai-cell-label">Notable Reporting Sources</span>
                  <span className="ai-cell-value">
                    {judgeEvidence.notable_sources?.length > 0
                      ? judgeEvidence.notable_sources.join(', ')
                      : 'None found'}
                  </span>
                </div>

                <div className="ai-grid-cell">
                  <span className="ai-cell-label">BERT Style Alignment</span>
                  <span className="ai-cell-value">
                    {judgeStyle.bert_style_score || `${styleLayer?.label || 'N/A'}`}
                  </span>
                </div>
              </div>

              {(judgeStyle.key_red_flags?.length > 0 || judgeStyle.key_trust_signals?.length > 0) && (
                <div className="ai-signals-row verify-signals-row">
                  {judgeStyle.key_red_flags?.length > 0 && (
                    <div className="ai-signal-group signal-red">
                      <div className="signal-header">
                        <Flag size={14} />
                        <span>Red Flags Detected</span>
                      </div>
                      <div className="signal-chips">
                        {judgeStyle.key_red_flags.map((flag, i) => (
                          <span key={i} className="signal-chip chip-red">
                            {flag}
                          </span>
                        ))}
                      </div>
                    </div>
                  )}

                  {judgeStyle.key_trust_signals?.length > 0 && (
                    <div className="ai-signal-group signal-green">
                      <div className="signal-header">
                        <CheckCircle size={14} />
                        <span>Trust Signals Found</span>
                      </div>
                      <div className="signal-chips">
                        {judgeStyle.key_trust_signals.map((sig, i) => (
                          <span key={i} className="signal-chip chip-green">
                            {sig}
                          </span>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}

              {judgeStyle.manipulation_techniques?.length > 0 && (
                <div className="ai-techniques">
                  <div className="signal-header">
                    <AlertTriangle size={14} />
                    <span>Manipulation Techniques Identified</span>
                  </div>
                  <div className="signal-chips">
                    {judgeStyle.manipulation_techniques.map((tech, i) => (
                      <span key={i} className="signal-chip chip-amber">
                        {tech}
                      </span>
                    ))}
                  </div>
                </div>
              )}

              {judgeLayer._meta?.groq_model && (
                <div className="verify-judge-meta font-mono">
                  <span>Judge Model: {judgeLayer._meta.groq_model}</span>
                  {judgeLayer._meta.tokens_used > 0 && (
                    <span>· {judgeLayer._meta.tokens_used} tokens</span>
                  )}
                </div>
              )}
            </div>
          ) : (
            <div className="verify-empty-state">
              AI Judge reasoning was skipped or unavailable — the overall grade and verdict above were
              synthesized from the BERT style classifier and any retrieved evidence.
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
