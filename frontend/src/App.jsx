import React, { useState, useEffect } from 'react';
import Navbar from './components/Navbar';
import LiveAnalysisTab from './components/LiveAnalysisTab';
import BatchAnalyticsTab from './components/BatchAnalyticsTab';
import ModelHubTab from './components/ModelHubTab';
import ApiDocsTab from './components/ApiDocsTab';
import './App.css';

export default function App() {
  const [activeTab, setActiveTab] = useState('live');
  const [models, setModels] = useState([]);
  const [presets, setPresets] = useState([]);
  const [activeModel, setActiveModel] = useState('distilbert_kaggle');
  const [serverOnline, setServerOnline] = useState(false);
  const [scanResult, setScanResult] = useState(null);
  const [scanLoading, setScanLoading] = useState(false);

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
    <div className="fraudspotter-app">
      {/* Top Full-Width Navigation */}
      <Navbar 
        activeTab={activeTab} 
        setActiveTab={setActiveTab} 
        serverOnline={serverOnline}
        activeModel={activeModel}
        models={models}
      />

      {/* Full-Screen Main Content Body with Balanced Padding */}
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
  );
}
