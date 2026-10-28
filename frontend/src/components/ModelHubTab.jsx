import React, { useState } from 'react';
import { 
  Cpu, 
  BarChart2, 
  CheckCircle2,
  Maximize2, 
  X,
  GitCommit
} from 'lucide-react';

export default function ModelHubTab({ models }) {
  const [selectedModelKey, setSelectedModelKey] = useState("distilbert_kaggle");
  const [zoomImage, setZoomImage] = useState(null);

  const figures = [
    { id: 'confusion_matrix.png', title: 'Confusion Matrix', desc: 'True vs Predicted label distributions on held-out test data.' },
    { id: 'roc_curve.png', title: 'ROC-AUC Curve', desc: 'Receiver Operating Characteristic assessing sensitivity vs specificity.' },
    { id: 'shap_summary.png', title: 'Global SHAP Summary', desc: 'Dataset-wide feature importance and token value impact beeswarm plot.' },
  ];

  return (
    <div className="tab-pane-full">
      {/* Section 1: Benchmark Architecture Comparison */}
      <section className="glass-panel model-hub-card" id="section-model-leaderboard">
        <div className="section-header-block">
          <div className="header-titles">
            <h2 className="section-title">
              <Cpu size={20} className="title-icon" />
              Neural Architecture & Empirical Benchmark Leaderboard
            </h2>
            <p className="section-desc">
              Rigorous comparative evaluation across distilled and full-scale bidirectional transformer backbones fine-tuned on the 44,898 article Kaggle news wire dataset and PolitiFact LIAR political statements.
            </p>
          </div>
        </div>

        {/* 4 Model Cards Grid */}
        <div className="models-leaderboard-grid">
          {models.map((model) => {
            const isSelected = selectedModelKey === model.key;
            const isFeatured = model.tag === "RECOMMENDED";
            return (
              <div
                key={model.key}
                onClick={() => setSelectedModelKey(model.key)}
                className={`model-card-item ${isSelected ? 'selected' : ''} ${isFeatured ? 'featured' : ''}`}
              >
                <div className="model-card-top">
                  <div className="model-name-group">
                    <h3 className="model-display-name">{model.name}</h3>
                    <span className="model-subtitle">{model.subtitle}</span>
                  </div>
                  <span className={`pill-badge ${isFeatured ? 'badge-indigo' : ''}`}>
                    {model.tag}
                  </span>
                </div>

                <p className="model-card-desc">{model.description}</p>

                <div className="model-stats-strip">
                  <div className="stat-pill">
                    <span className="stat-val text-real font-mono">{model.accuracy}</span>
                    <span className="stat-lbl">Accuracy</span>
                  </div>
                  <div className="stat-pill">
                    <span className="stat-val font-mono">{model.f1_score}</span>
                    <span className="stat-lbl">F1 Score</span>
                  </div>
                  <div className="stat-pill">
                    <span className="stat-val text-indigo font-mono">{model.avg_latency}</span>
                    <span className="stat-lbl">Latency</span>
                  </div>
                </div>

                <div className="model-card-footer">
                  <span className="dataset-label font-mono">Dataset: {model.dataset}</span>
                  {isSelected && (
                    <span className="inspecting-badge">
                      <CheckCircle2 size={13} /> Active Inspection
                    </span>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Section 2: Visual Empirical Evaluation Gallery */}
      <section className="glass-panel gallery-section" id="section-model-gallery">
        <div className="gallery-header-row">
          <div className="header-titles">
            <h3 className="gallery-section-title">
              <BarChart2 size={18} className="title-icon" />
              Empirical Evaluation Gallery — {models.find(m => m.key === selectedModelKey)?.name}
            </h3>
            <p className="section-desc">
              Inspect the exact confusion matrices, ROC-AUC curves, and global SHAP summary visualizations produced during test evaluation.
            </p>
          </div>

          <div className="gallery-model-switcher">
            {models.map((m) => (
              <button
                key={m.key}
                type="button"
                onClick={() => setSelectedModelKey(m.key)}
                className={`switch-tab-btn ${selectedModelKey === m.key ? 'active' : ''}`}
              >
                {m.name.split(' ')[0]} ({m.key.includes('kaggle') ? 'Kaggle' : 'LIAR'})
              </button>
            ))}
          </div>
        </div>

        {/* 3 Figures Display */}
        <div className="figures-grid">
          {figures.map((fig) => {
            const imgUrl = `/api/figures/${selectedModelKey}/${fig.id}`;
            return (
              <div key={fig.id} className="figure-card">
                <div className="figure-header">
                  <div>
                    <h4 className="fig-title">{fig.title}</h4>
                    <p className="fig-desc">{fig.desc}</p>
                  </div>
                  <button
                    type="button"
                    onClick={() => setZoomImage({ url: imgUrl, title: fig.title })}
                    className="btn-zoom"
                    title="Zoom Fullscreen"
                  >
                    <Maximize2 size={15} />
                  </button>
                </div>

                <div 
                  className="figure-image-wrap" 
                  onClick={() => setZoomImage({ url: imgUrl, title: fig.title })}
                >
                  <img
                    src={imgUrl}
                    alt={`${selectedModelKey} ${fig.title}`}
                    className="figure-img"
                    onError={(e) => {
                      e.target.style.display = 'none';
                      e.target.nextSibling.style.display = 'flex';
                    }}
                  />
                  <div className="figure-fallback" style={{ display: 'none' }}>
                    <span>Figure artifact available upon training run</span>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Section 3: Technical Pipeline Architecture */}
      <section className="glass-panel pipeline-arch-card" id="section-model-pipeline">
        <h3 className="pipeline-title">
          <GitCommit size={18} className="title-icon" />
          End-to-End Deep Learning Architecture
        </h3>

        <div className="pipeline-steps-flow">
          <div className="arch-step">
            <span className="step-num font-mono">01</span>
            <span className="step-name">Raw Input Text</span>
            <span className="step-detail">News headline or political assertion</span>
          </div>

          <div className="arch-arrow">➔</div>

          <div className="arch-step">
            <span className="step-num font-mono">02</span>
            <span className="step-name">WordPiece Tokenizer</span>
            <span className="step-detail">128 max tokens, attention masks</span>
          </div>

          <div className="arch-arrow">➔</div>

          <div className="arch-step">
            <span className="step-num font-mono">03</span>
            <span className="step-name">Transformer Encoders</span>
            <span className="step-detail">6/12 layers, 12 heads, 768 hidden</span>
          </div>

          <div className="arch-arrow">➔</div>

          <div className="arch-step">
            <span className="step-num font-mono">04</span>
            <span className="step-name">[CLS] Head & Softmax</span>
            <span className="step-detail">Dropout(0.2) + Linear(768 ➔ 2)</span>
          </div>

          <div className="arch-arrow">➔</div>

          <div className="arch-step arch-step-highlight">
            <span className="step-num font-mono">05</span>
            <span className="step-name">SHAP Explainability</span>
            <span className="step-detail">KernelExplainer token attributions</span>
          </div>
        </div>
      </section>

      {/* Lightbox Modal */}
      {zoomImage && (
        <div className="modal-backdrop" onClick={() => setZoomImage(null)}>
          <div className="modal-content" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <h4 className="modal-title">{zoomImage.title}</h4>
              <button 
                type="button" 
                onClick={() => setZoomImage(null)} 
                className="btn-close-modal"
              >
                <X size={20} />
              </button>
            </div>
            <div className="modal-body">
              <img src={zoomImage.url} alt={zoomImage.title} className="modal-img" />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
