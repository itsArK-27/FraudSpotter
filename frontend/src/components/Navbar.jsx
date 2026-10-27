import React from 'react';
import { 
  ShieldCheck, 
  Layers, 
  Cpu, 
  Code2, 
  CheckCircle2, 
  Activity,
  Sparkles
} from 'lucide-react';

export default function Navbar({ activeTab, setActiveTab, serverOnline, activeModel }) {
  const tabs = [
    { id: 'live', label: 'Live Headline Dossier', icon: ShieldCheck, badge: 'Real-Time' },
    { id: 'batch', label: 'Batch CSV Analytics', icon: Layers, badge: 'Enterprise' },
    { id: 'models', label: 'Model Hub & Benchmarks', icon: Cpu },
    { id: 'api', label: 'REST API & Docs', icon: Code2 },
  ];

  return (
    <header className="navbar-root">
      <div className="navbar-inner">
        {/* Brand Identity */}
        <div className="brand-group" onClick={() => setActiveTab('live')}>
          <div className="brand-logo-glow">
            <ShieldCheck size={26} className="brand-icon" />
          </div>
          <div className="brand-text">
            <div className="brand-title-row">
              <span className="brand-name">FraudSpotter</span>
              <span className="brand-badge">Enterprise AI</span>
            </div>
            <span className="brand-sub">Veracity & Disinformation Intelligence Suite</span>
          </div>
        </div>

        {/* Navigation Tabs */}
        <nav className="nav-tabs-container">
          {tabs.map((tab) => {
            const Icon = tab.icon;
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`nav-tab-btn ${isActive ? 'active' : ''}`}
              >
                <Icon size={17} className="tab-icon" />
                <span className="tab-label">{tab.label}</span>
                {tab.badge && (
                  <span className={`tab-badge ${isActive ? 'tab-badge-active' : ''}`}>
                    {tab.badge}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        {/* Status Indicators */}
        <div className="navbar-actions">
          <div className="status-pill model-indicator" title="Active Transformer Backbone">
            <Sparkles size={14} className="sparkle-icon" />
            <span className="engine-name">DistilBERT / BERT</span>
          </div>

          <div className={`status-pill server-indicator ${serverOnline ? 'online' : 'offline'}`}>
            <span className="status-dot"></span>
            <span>{serverOnline ? 'Engine Ready' : 'Connecting...'}</span>
          </div>
        </div>
      </div>
    </header>
  );
}
