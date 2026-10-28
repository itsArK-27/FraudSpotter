import React, { useRef, useState, useEffect } from 'react';
import { 
  ShieldCheck, 
  Layers, 
  Cpu, 
  Code2, 
  Sparkles,
  ChevronUp,
  ChevronDown,
} from 'lucide-react';

export default function Navbar({ 
  activeTab, 
  setActiveTab, 
  serverOnline, 
  activeModel,
  models = [],
  isCollapsed = false,
  setIsCollapsed,
  isBooting = false
}) {
  const navRef = useRef(null);
  const [navHeight, setNavHeight] = useState(65);

  const tabs = [
    { 
      id: 'live', 
      label: 'Live Scanner', 
      icon: ShieldCheck, 
      isLive: true 
    },
    { 
      id: 'batch', 
      label: 'Batch Analytics', 
      icon: Layers 
    },
    { 
      id: 'models', 
      label: 'Model Hub', 
      icon: Cpu 
    },
    { 
      id: 'api', 
      label: 'API & Docs', 
      icon: Code2 
    },
  ];

  // Dynamically track navbar height for silky-smooth margin transition
  useEffect(() => {
    const updateHeight = () => {
      if (navRef.current) {
        const h = navRef.current.offsetHeight;
        if (h > 0) setNavHeight(h);
      }
    };
    updateHeight();
    window.addEventListener('resize', updateHeight);
    return () => window.removeEventListener('resize', updateHeight);
  }, []);

  // Derive friendly model name and benchmark accuracy
  const currentModel = models.find((m) => m.key === activeModel);
  const modelDisplayName = currentModel?.name 
    ? currentModel.name.replace(/\s*\(.*?\)\s*/g, '') 
    : (activeModel?.toLowerCase().includes('distilbert') ? 'DistilBERT' : (activeModel?.toLowerCase().includes('bert') ? 'BERT-Base' : 'Transformer'));
  const modelAccuracy = currentModel?.accuracy || '99.98%';
  const currentTabObj = tabs.find((t) => t.id === activeTab) || tabs[0];

  return (
    <>
      {/* Top Edge Boot-Up Laser Beam (active during initial load sequence) */}
      {isBooting && <div className="boot-laser-indicator" aria-hidden="true" />}

      {/* Floating Expand Trigger Pill (visible when navbar is collapsed and finished booting) */}
      {isCollapsed && !isBooting && (
        <aside className="nav-expand-dock" aria-label="Navigation Controls">
          <button
            type="button"
            onClick={() => setIsCollapsed && setIsCollapsed(false)}
            className="nav-expand-pill"
            title="Expand Navigation Bar (Alt+N)"
            aria-label="Expand Navigation Bar"
          >
            <div className="expand-pill-icon-box">
              <ShieldCheck size={14} className="expand-pill-icon" />
            </div>
            <span className="expand-pill-brand">
              Fraud<span className="brand-highlight">Spotter</span>
            </span>
            <span className="expand-pill-sep">/</span>
            <span className="expand-pill-tab">{currentTabObj.label}</span>
            <ChevronDown size={14} className="expand-pill-chevron" />
          </button>
        </aside>
      )}

      {/* Main Collapsible Instrument Navigation Header */}
      <header 
        ref={navRef}
        className={`navbar-root ${isCollapsed ? 'navbar-collapsed' : ''} ${isBooting ? 'navbar-booting' : ''}`}
        style={isCollapsed ? { marginTop: `-${navHeight}px` } : { marginTop: '0px' }}
      >
        {/* Luminous hairline top/bottom border accents */}
        <div className="navbar-glow-line" />

        <div className="navbar-inner">
          {/* Brand Identity */}
          <div 
            className="brand-group" 
            onClick={() => setActiveTab('live')}
            role="button"
            tabIndex={0}
            title="FraudSpotter Enterprise AI"
          >
            <div className="brand-logo-box">
              <ShieldCheck size={22} className="brand-icon" />
              <span className="brand-corner-dot" />
            </div>
            <div className="brand-text">
              <div className="brand-title-row">
                <span className="brand-name">
                  Fraud<span className="brand-highlight">Spotter</span>
                </span>
                <span className="brand-badge">ENTERPRISE</span>
              </div>
              <span className="brand-sub">AI Veracity Intelligence</span>
            </div>
          </div>

          {/* Floating Glass Navigation Track */}
          <nav className="nav-tabs-container" aria-label="Primary Navigation">
            {tabs.map((tab) => {
              const Icon = tab.icon;
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  onClick={() => setActiveTab(tab.id)}
                  className={`nav-tab-btn ${isActive ? 'active' : ''}`}
                  aria-current={isActive ? 'page' : undefined}
                >
                  <Icon size={16} className="tab-icon" />
                  <span className="tab-label">{tab.label}</span>
                  {tab.isLive && (
                    <span className="live-status-dot-wrap" title="Real-Time Detection Engine Ready">
                      <span className="live-status-dot" />
                      <span className="live-status-ping" />
                    </span>
                  )}
                </button>
              );
            })}
          </nav>

          {/* Telemetry Indicators & Quick Actions */}
          <div className="navbar-actions">
            {/* Active Transformer Engine Pill */}
            <button 
              type="button"
              className="status-pill model-indicator"
              onClick={() => setActiveTab('models')}
              title={`Active Transformer: ${currentModel?.name || activeModel} • Click to configure in Model Hub`}
            >
              <div className="sparkle-wrap">
                <Sparkles size={13} className="sparkle-icon" />
              </div>
              <div className="model-info-text">
                <span className="engine-name">{modelDisplayName}</span>
                <span className="engine-meta font-mono">{modelAccuracy}</span>
              </div>
            </button>

            {/* Engine Connectivity Status */}
            <div 
              className={`status-pill server-indicator ${serverOnline ? 'online' : 'offline'}`}
              title={serverOnline ? "FastAPI & PyTorch Inference Pipeline Connected" : "Connecting to inference server..."}
            >
              <span className="status-dot-container">
                <span className="status-dot" />
                {serverOnline && <span className="status-dot-glow" />}
              </span>
              <span className="status-text">{serverOnline ? 'Engine Online' : 'Connecting...'}</span>
            </div>

            <div className="navbar-divider" />

            {/* GitHub Repository Quick Link */}
            <a
              href="https://github.com/itsArK-27/FraudSpotter"
              target="_blank"
              rel="noopener noreferrer"
              className="nav-icon-btn"
              title="GitHub Repository"
              aria-label="GitHub Repository"
            >
              <svg width="17" height="17" viewBox="0 0 24 24" fill="currentColor">
                <path fillRule="evenodd" clipRule="evenodd" d="M12 2C6.477 2 2 6.484 2 12.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483 0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466-.908-.62.069-.608.069-.608 1.003.07 1.53 1.032 1.53 1.032.892 1.53 2.341 1.088 2.91.832.092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688-.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0112 6.844c.85.004 1.705.115 2.504.337 1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.202 2.398.1 2.651.64.7 1.028 1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.943.359.309.678.92.678 1.855 0 1.338-.012 2.419-.012 2.747 0 .268.18.58.688.482A10.019 10.019 0 0022 12.017C22 6.484 17.522 2 12 2z" />
              </svg>
            </a>

            {/* Collapse Navigation Bar Toggle Button */}
            <button
              type="button"
              onClick={() => setIsCollapsed && setIsCollapsed(true)}
              className="nav-icon-btn nav-collapse-btn"
              title="Collapse Navigation Bar (Alt+N)"
              aria-label="Collapse Navigation Bar"
            >
              <ChevronUp size={16} />
            </button>
          </div>
        </div>
      </header>
    </>
  );
}
