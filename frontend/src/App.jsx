import React, { useState, useEffect } from 'react';
import Navbar from './components/Navbar';
import VerticalNavbar from './components/VerticalNavbar';
import LiveAnalysisTab from './components/LiveAnalysisTab';
import BatchAnalyticsTab from './components/BatchAnalyticsTab';
import ModelHubTab from './components/ModelHubTab';
import ApiDocsTab from './components/ApiDocsTab';
import './App.css';

export default function App() {
  const [activeTab, setActiveTab] = useState('live');
  const handleTabChange = (tabId) => {
    setActiveTab(tabId);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };
  const [models, setModels] = useState([]);
  const [presets, setPresets] = useState([]);
  const [activeModel, setActiveModel] = useState('distilbert_kaggle');
  const [serverOnline, setServerOnline] = useState(false);
  const [scanResult, setScanResult] = useState(null);
  const [scanLoading, setScanLoading] = useState(false);

  // Batch analysis state
  const [batchData, setBatchData] = useState(null);
  const [batchLoading, setBatchLoading] = useState(false);

  // Top Navigation Bar Collapse & Booting State
  const [isNavCollapsed, setIsNavCollapsed] = useState(true);
  const [isBooting, setIsBooting] = useState(true);

  // Page-Specific Vertical Navigation Bar Collapse & Booting State
  // "When the page loads, nav bar is closed but opens in a sec to act as booting up animation. It should feel smooth."
  const [isVNavCollapsed, setIsVNavCollapsed] = useState(true);
  const [isVNavBooting, setIsVNavBooting] = useState(true);

  useEffect(() => {
    // Top bar boots down
    const bootTimer = setTimeout(() => {
      setIsNavCollapsed(false);
      setIsBooting(false);
    }, 900);

    // Vertical nav bar boots open in ~1s
    const vnavBootTimer = setTimeout(() => {
      setIsVNavCollapsed(false);
      setIsVNavBooting(false);
    }, 1000);

    return () => {
      clearTimeout(bootTimer);
      clearTimeout(vnavBootTimer);
    };
  }, []);

  // Keyboard shortcut listener (Alt+N for top nav, Alt+V for vertical nav)
  useEffect(() => {
    const handleKeyDown = (e) => {
      const isInput = ['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName);
      if (!isInput) {
        if (e.altKey && e.key.toLowerCase() === 'n') {
          e.preventDefault();
          setIsNavCollapsed((prev) => !prev);
        } else if (e.altKey && e.key.toLowerCase() === 'v') {
          e.preventDefault();
          setIsVNavCollapsed((prev) => !prev);
        }
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, []);

  // Fetch initial system data
  useEffect(() => {
    async function init() {
      try {
        const [modelsRes, presetsRes] = await Promise.all([
          fetch('/api/models'),
          fetch('/api/presets')
        ]);

        if (modelsRes.ok) {
          const mData = await modelsRes.json();
          setModels(mData.models || []);
          if (mData.default) setActiveModel(mData.default);
        }

        if (presetsRes.ok) {
          const pData = await presetsRes.json();
          setPresets(pData.presets || []);
        }

        setServerOnline(true);
      } catch (err) {
        console.warn("Could not reach backend API server:", err);
        setServerOnline(false);
      }
    }

    init();
    const interval = setInterval(init, 30000);
    return () => clearInterval(interval);
  }, []);

  // Handler for scanning single headline
  const handleScan = async (text, modelKey, runShap) => {
    setScanLoading(true);
    try {
      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text,
          model_key: modelKey || activeModel,
          run_shap: runShap,
        }),
      });

      if (!res.ok) {
        const errorText = await res.text();
        throw new Error(errorText || "Prediction failed");
      }

      const data = await res.json();
      setScanResult(data);
    } catch (err) {
      console.error("Scan error:", err);
      alert("Inference request failed: " + err.message);
    } finally {
      setScanLoading(false);
    }
  };

  return (
    <div className={`fraudspotter-app ${isNavCollapsed ? 'nav-is-collapsed' : 'nav-is-expanded'} ${isBooting ? 'is-booting' : ''}`}>
      {/* Top Full-Width Navigation */}
      <Navbar 
        activeTab={activeTab} 
        setActiveTab={handleTabChange} 
        serverOnline={serverOnline}
        activeModel={activeModel}
        models={models}
        isCollapsed={isNavCollapsed}
        setIsCollapsed={setIsNavCollapsed}
        isBooting={isBooting}
      />

      {/* Main Application Body with Page-Specific Vertical Sidebar and Content Area */}
      <div className={`app-body-wrapper ${isVNavCollapsed ? 'vnav-is-collapsed' : 'vnav-is-expanded'} ${isVNavBooting ? 'vnav-is-booting' : ''}`}>
        <VerticalNavbar
          activeTab={activeTab}
          isCollapsed={isVNavCollapsed}
          setIsCollapsed={setIsVNavCollapsed}
          isBooting={isVNavBooting}
          scanResult={scanResult}
          scanLoading={scanLoading}
          batchData={batchData}
          batchLoading={batchLoading}
          models={models}
          presets={presets}
          activeModel={activeModel}
          onClearLive={() => setScanResult(null)}
          onClearBatch={() => setBatchData(null)}
        />

        {/* Dedicated Main Content Column with Full-Height Stretch & Pinned Footer */}
        <div className="app-main-column">
          <main className="app-container">
            {activeTab === 'live' && (
              <LiveAnalysisTab
                models={models}
                presets={presets}
                onScan={handleScan}
                onClearResult={() => setScanResult(null)}
                loading={scanLoading}
                result={scanResult}
                activeModel={activeModel}
                setActiveModel={setActiveModel}
              />
            )}

            {activeTab === 'batch' && (
              <BatchAnalyticsTab
                models={models}
                activeModel={activeModel}
                setActiveModel={setActiveModel}
                batchData={batchData}
                setBatchData={setBatchData}
                loading={batchLoading}
                setLoading={setBatchLoading}
              />
            )}

            {activeTab === 'models' && (
              <ModelHubTab
                models={models}
              />
            )}

            {activeTab === 'api' && (
              <ApiDocsTab />
            )}
          </main>

          {/* Edge-to-Edge System Footer */}
          <footer className="app-footer">
            <div className="footer-content">
              <div className="footer-left">
                <span className="footer-brand">FraudSpotter Enterprise AI</span>
                <span className="footer-sep">·</span>
                <span className="footer-desc">
                  Transformers for Veracity & Disinformation Intelligence
                </span>
              </div>

              <div className="footer-right font-mono">
                <span>PyTorch 2.0 · HuggingFace Transformers · SHAP Kernel · React 19</span>
              </div>
            </div>
          </footer>
        </div>
      </div>
    </div>
  );
}
