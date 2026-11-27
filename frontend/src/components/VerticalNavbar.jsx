import React, { useState, useEffect, useRef } from 'react';
import { 
  ChevronLeft, 
  ChevronRight, 
  PanelLeftClose, 
  PanelLeftOpen,
  Search, 
  Sparkles, 
  ShieldCheck, 
  AlertTriangle, 
  BarChart3, 
  Layers, 
  Upload, 
  FileCheck2, 
  Cpu, 
  BarChart2, 
  GitCommit, 
  Code2, 
  Terminal, 
  ArrowUp,
  RotateCcw,
  Compass,
  Zap,
  Activity,
  Scale
} from 'lucide-react';

export default function VerticalNavbar({
  activeTab,
  isCollapsed,
  setIsCollapsed,
  isBooting,
  scanResult,
  scanLoading,
  verifyResult,
  verifyLoading,
  batchData,
  batchLoading,
  models = [],
  presets = [],
  activeModel,
  onClearLive,
  onClearBatch
}) {
  const [activeSectionId, setActiveSectionId] = useState('');
  const [hoveredSectionId, setHoveredSectionId] = useState(null);
  const observerRef = useRef(null);

  // Define smart sections dynamically per page
  const getSections = () => {
    switch (activeTab) {
      case 'live': {
        const sections = [
          {
            id: 'section-live-input',
            title: 'Veracity Scanner',
            subtitle: 'Headline & Model Input',
            icon: Search,
            badge: 'Ready',
            badgeType: 'neutral'
          },
          {
            id: 'section-live-presets',
            title: 'Test Scenarios',
            subtitle: '1-Click Presets',
            icon: Sparkles,
            badge: `${presets.length || 5} Presets`,
            badgeType: 'indigo'
          }
        ];

        // SMART: Show loading indicator section if currently scanning
        if (scanLoading) {
          sections.push({
            id: 'section-live-loading',
            title: 'Neural Inference',
            subtitle: 'Analyzing Weights',
            icon: Cpu,
            badge: 'Scanning...',
            badgeType: 'scanning',
            isScanning: true
          });
        }

        // SMART: Only show results sections if a scan result actually exists!
        if (scanResult) {
          const isReal = scanResult.label === 'REAL';
          sections.push({
            id: 'section-live-verdict',
            title: 'Veracity Verdict',
            subtitle: `${scanResult.confidence_pct}% Certainty`,
            icon: isReal ? ShieldCheck : AlertTriangle,
            badge: isReal ? 'AUTHENTIC' : 'DISINFORMATION',
            badgeType: isReal ? 'real' : 'fake',
            isResultItem: true
          });

          sections.push({
            id: 'section-live-attribution',
            title: 'Attribution Map',
            subtitle: scanResult.is_shap ? 'Exact Kernel SHAP' : 'Lexical Salience',
            icon: Sparkles,
            badge: scanResult.is_shap ? 'SHAP' : 'Salience',
            badgeType: 'indigo',
            isResultItem: true
          });

          if (scanResult.top_predictors && scanResult.top_predictors.length > 0) {
            sections.push({
              id: 'section-live-predictors',
              title: 'Key Predictors',
              subtitle: 'Linguistic Triggers',
              icon: BarChart3,
              badge: `${scanResult.top_predictors.length} Tokens`,
              badgeType: 'cyan',
              isResultItem: true
            });
          }
        }

        if (verifyLoading) {
          sections.push({
            id: 'section-live-verify',
            title: 'Deep Verification',
            subtitle: 'Running 3-Layer Pipeline',
            icon: Scale,
            badge: 'Verifying...',
            badgeType: 'scanning',
            isScanning: true
          });
        } else if (verifyResult) {
          const grade = verifyResult.credibility_grade || 'C';
          sections.push({
            id: 'section-live-verify',
            title: 'Deep Verify Report',
            subtitle: verifyResult.final_verdict || '3-Layer Report',
            icon: Scale,
            badge: `Grade ${grade}`,
            badgeType: grade === 'A' || grade === 'B' ? 'real' : grade === 'C' ? 'indigo' : 'fake',
            isResultItem: true
          });
        }

        return sections;
      }

      case 'batch': {
        const sections = [
          {
            id: 'section-batch-upload',
            title: 'Dataset Ingestion',
            subtitle: 'CSV File Dropzone',
            icon: Upload,
            badge: 'Upload',
            badgeType: 'neutral'
          },
          {
            id: 'section-batch-demo',
            title: 'Evaluation Dataset',
            subtitle: 'Pre-packaged 15 Samples',
            icon: Sparkles,
            badge: '1-Click Demo',
            badgeType: 'indigo'
          }
        ];

        // SMART: Show batch inference state if actively computing
        if (batchLoading) {
          sections.push({
            id: 'section-batch-loading',
            title: 'Batch Inference',
            subtitle: 'High-Throughput Encoders',
            icon: Cpu,
            badge: 'Tokenizing...',
            badgeType: 'scanning',
            isScanning: true
          });
        }

        // SMART: Only show batch analytics results if batchData is present!
        if (batchData) {
          sections.push({
            id: 'section-batch-kpis',
            title: 'Executive KPIs',
            subtitle: `${batchData.total} Headlines Audited`,
            icon: FileCheck2,
            badge: `${batchData.fake_pct}% Fake`,
            badgeType: 'fake',
            isResultItem: true
          });

          sections.push({
            id: 'section-batch-table',
            title: 'Classified Records',
            subtitle: 'Interactive Audit Table',
            icon: Layers,
            badge: `${batchData.rows?.length || 0} Records`,
            badgeType: 'cyan',
            isResultItem: true
          });
        }

        return sections;
      }

      case 'models': {
        return [
          {
            id: 'section-model-leaderboard',
            title: 'Benchmark Leaderboard',
            subtitle: 'DistilBERT vs BERT Backbones',
            icon: Cpu,
            badge: `${models.length || 4} Models`,
            badgeType: 'indigo'
          },
          {
            id: 'section-model-gallery',
            title: 'Evaluation Gallery',
            subtitle: 'ROC, Confusion Matrix, SHAP',
            icon: BarChart2,
            badge: '3 Figures',
            badgeType: 'cyan'
          },
          {
            id: 'section-model-pipeline',
            title: 'DL Architecture Flow',
            subtitle: 'Tokenizer to SHAP Attributions',
            icon: GitCommit,
            badge: '5 Stages',
            badgeType: 'neutral'
          }
        ];
      }

      case 'api': {
        return [
          {
            id: 'section-api-overview',
            title: 'API Integration',
            subtitle: 'REST Architecture & Setup',
            icon: Code2,
            badge: 'v1.0 REST',
            badgeType: 'neutral'
          },
          {
            id: 'section-api-endpoints',
            title: 'Endpoints Directory',
            subtitle: 'Health, Predict & Batch Routes',
            icon: Terminal,
            badge: '7 Routes',
            badgeType: 'indigo'
          },
          {
            id: 'section-api-code',
            title: 'Code Quickstarts',
            subtitle: 'cURL & Python SDK Integration',
            icon: Sparkles,
            badge: 'Ready to Run',
            badgeType: 'cyan'
          }
        ];
      }

      default:
        return [];
    }
  };

  const sections = getSections();

  // Page metadata
  const pageMeta = {
    live: { name: 'Live Scanner', badge: 'REAL-TIME SCAN', icon: Search },
    batch: { name: 'Batch Analytics', badge: 'HIGH-THROUGHPUT', icon: Layers },
    models: { name: 'Model Hub', badge: 'BENCHMARK LEADERBOARD', icon: Cpu },
    api: { name: 'API & Docs', badge: 'INTEGRATION', icon: Code2 }
  }[activeTab] || { name: 'Page Index', badge: 'NAV', icon: Compass };

  // Scrollspy: Track active section on scroll
  useEffect(() => {
    if (sections.length === 0) return;

    // Default to first section initially if none selected
    if (!activeSectionId && sections[0]) {
      setActiveSectionId(sections[0].id);
    }

    const handleScroll = () => {
      const threshold = 180;
      let matchedId = null;

      for (let i = sections.length - 1; i >= 0; i--) {
        const sec = sections[i];
        const el = document.getElementById(sec.id);
        if (el) {
          const rect = el.getBoundingClientRect();
          if (rect.top <= threshold) {
            matchedId = sec.id;
            break;
          }
        }
      }

      if (matchedId) {
        setActiveSectionId(matchedId);
      } else if (sections[0]) {
        setActiveSectionId(sections[0].id);
      }
    };

    window.addEventListener('scroll', handleScroll, { passive: true });
    handleScroll();

    return () => window.removeEventListener('scroll', handleScroll);
  }, [sections]);

  // Smooth scroll to section
  const handleScrollTo = (sectionId) => {
    setActiveSectionId(sectionId);
    const element = document.getElementById(sectionId);
    if (element) {
      element.scrollIntoView({ behavior: 'smooth', block: 'start' });

      // Add a momentary subtle spotlight pulse
      element.classList.add('section-highlight-pulse');
      setTimeout(() => {
        element.classList.remove('section-highlight-pulse');
      }, 1200);
    }
  };

  const scrollToTop = () => {
    window.scrollTo({ top: 0, behavior: 'smooth' });
    if (sections[0]) {
      setActiveSectionId(sections[0].id);
    }
  };

  // Find label of active section for collapsed pill
  const activeSectionObj = sections.find((s) => s.id === activeSectionId) || sections[0];

  return (
    <>
      {/* Floating Expand Dock Pill (Shown when vertical navbar is collapsed and finished booting) */}
      {isCollapsed && !isBooting && (
        <aside className="vnav-expand-dock" aria-label="Page Navigation Controls">
          <button
            type="button"
            onClick={() => setIsCollapsed(false)}
            className="vnav-expand-pill"
            title="Expand Page Navigator (Alt+V)"
            aria-label="Expand Page Navigator"
          >
            <div className="vnav-expand-pill-icon">
              <Compass size={14} className="compass-icon" />
            </div>
            <div className="vnav-expand-pill-text">
              <span className="vnav-pill-pagename">{pageMeta.name}</span>
              <span className="vnav-pill-sep">·</span>
              <span className="vnav-pill-active">{activeSectionObj?.title || 'Overview'}</span>
            </div>
            <ChevronRight size={14} className="vnav-pill-chevron" />
          </button>
        </aside>
      )}

      {/* Main Page Specific Vertical Navigation Bar */}
      <aside
        className={`vertical-nav-root ${isCollapsed ? 'vertical-nav-collapsed' : 'vertical-nav-expanded'} ${
          isBooting ? 'vertical-nav-booting' : ''
        }`}
        aria-label={`${pageMeta.name} Navigation`}
      >
        {/* Luminous cyber laser beam along the vertical edge during boot animation */}
        {isBooting && <div className="vnav-boot-laser" aria-hidden="true" />}

        {/* Vertical Accent Glow Rail */}
        <div className="vnav-glow-rail" aria-hidden="true" />

        <div className="vnav-inner">
          {/* Header Block: Current Page Title & Collapse Action */}
          <div className="vnav-header">
            <div className="vnav-title-group">
              <div className="vnav-icon-badge">
                <pageMeta.icon size={15} className="vnav-header-icon" />
                <span className="vnav-beacon-dot" />
              </div>
              <div className="vnav-titles">
                <span className="vnav-category-badge">{pageMeta.badge}</span>
                <h4 className="vnav-page-title">{pageMeta.name}</h4>
              </div>
            </div>

            {/* Collapse Button */}
            <button
              type="button"
              onClick={() => setIsCollapsed(true)}
              className="vnav-collapse-btn"
              title="Collapse Page Navigator (Alt+V)"
              aria-label="Collapse Page Navigator"
            >
              <PanelLeftClose size={16} />
            </button>
          </div>

          {/* Section Navigation Items */}
          <nav className="vnav-items-container" aria-label="Section shortcuts">
            <div className="vnav-section-label">
              <span>PAGE SECTIONS</span>
              <span className="vnav-section-count font-mono">{sections.length}</span>
            </div>

            <ul className="vnav-list">
              {sections.map((section, idx) => {
                const Icon = section.icon;
                const isActive = activeSectionId === section.id;
                const isHovered = hoveredSectionId === section.id;

                return (
                  <li 
                    key={section.id} 
                    className="vnav-list-item"
                    style={{ '--item-index': idx }}
                  >
                    <button
                      type="button"
                      onClick={() => handleScrollTo(section.id)}
                      onMouseEnter={() => setHoveredSectionId(section.id)}
                      onMouseLeave={() => setHoveredSectionId(null)}
                      className={`vnav-item-btn ${isActive ? 'active' : ''} ${
                        section.isResultItem ? 'vnav-item-result' : ''
                      } ${section.isScanning ? 'vnav-item-scanning' : ''}`}
                      aria-current={isActive ? 'location' : undefined}
                    >
                      {/* Active Indicator Strip */}
                      <span className="vnav-active-bar" />

                      {/* Icon */}
                      <div className={`vnav-item-icon-box ${isActive ? 'active' : ''}`}>
                        <Icon size={16} className={section.isScanning ? 'vnav-spin-icon' : ''} />
                      </div>

                      {/* Text */}
                      <div className="vnav-item-content">
                        <div className="vnav-item-top">
                          <span className="vnav-item-title">{section.title}</span>
                          {section.badge && (
                            <span className={`vnav-badge vnav-badge-${section.badgeType || 'neutral'}`}>
                              {section.badge}
                            </span>
                          )}
                        </div>
                        <span className="vnav-item-sub">{section.subtitle}</span>
                      </div>
                    </button>
                  </li>
                );
              })}
            </ul>
          </nav>

          {/* Dynamic Status / Actions Strip */}
          <div className="vnav-footer">
            {activeTab === 'live' && (scanResult || verifyResult) && onClearLive && (
              <button
                type="button"
                onClick={onClearLive}
                className="vnav-action-btn vnav-clear-btn"
                title="Clear current scan results and reset view"
              >
                <RotateCcw size={13} />
                <span>Reset Results</span>
              </button>
            )}

            <div className="vnav-footer-row">
              <button
                type="button"
                onClick={scrollToTop}
                className="vnav-action-btn vnav-scroll-top-btn"
                title="Scroll smoothly back to top"
              >
                <ArrowUp size={13} />
                <span>Top of Page</span>
              </button>

              <span className="vnav-shortcut-hint font-mono" title="Shortcut to toggle page navigator">
                Alt+V
              </span>
            </div>
          </div>
        </div>
      </aside>
    </>
  );
}
