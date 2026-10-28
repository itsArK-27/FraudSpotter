import React, { useState } from 'react';
import { Code2, Terminal, Copy, Check } from 'lucide-react';

export default function ApiDocsTab() {
  const [copiedKey, setCopiedKey] = useState(null);

  const handleCopy = (code, key) => {
    navigator.clipboard.writeText(code);
    setCopiedKey(key);
    setTimeout(() => setCopiedKey(null), 2000);
  };

  const curlExample = `curl -X POST "http://localhost:7860/api/predict" \\
  -H "Content-Type: application/json" \\
  -d '{
    "text": "Washington (Reuters) - The Federal Reserve held interest rates steady on Wednesday.",
    "model_key": "distilbert_kaggle",
    "run_shap": true
  }'`;

  const pythonExample = `import requests

url = "http://localhost:7860/api/predict"
payload = {
    "text": "BREAKING: Secret documents reveal shocking coverup!",
    "model_key": "distilbert_kaggle",
    "run_shap": True
}

response = requests.post(url, json=payload)
data = response.json()

print(f"Verdict: {data['label']}")
print(f"Confidence: {data['confidence_pct']}%")
print(f"Latency: {data['elapsed_ms']} ms")
print(f"Key Triggers: {[p['token'] for p in data['top_predictors']]}")`;

  const endpoints = [
    { method: "GET", path: "/api/health", desc: "System health check and active checkpoint discovery." },
    { method: "GET", path: "/api/models", desc: "List benchmarked transformer architectures, parameters, and metrics." },
    { method: "GET", path: "/api/presets", desc: "Retrieve curated evaluation scenarios and real/fake test pairs." },
    { method: "POST", path: "/api/predict", desc: "Execute single-sequence classification and SHAP attribution." },
    { method: "POST", path: "/api/batch/upload", desc: "Stream CSV file for parallel enterprise classification." },
    { method: "GET", path: "/api/batch/demo", desc: "Run verification on pre-packaged 15-sample test dataset." },
    { method: "GET", path: "/api/figures/{model}/{fig}", desc: "Directly retrieve confusion matrix, ROC-AUC, or SHAP png." },
  ];

  return (
    <div className="tab-pane-full">
      <section className="glass-panel api-docs-card" id="section-api-overview">
        <div className="section-header-block">
          <div className="header-titles">
            <h2 className="section-title">
              <Code2 size={20} className="title-icon" />
              Developer API & System Integration
            </h2>
            <p className="section-desc">
              Embed FraudSpotter's veracity inference directly into browser extensions, CMS editorial workflows, social media monitors, and disinformation research crawlers.
            </p>
          </div>
        </div>

        {/* Endpoints Table */}
        <div className="api-endpoints-block" id="section-api-endpoints">
          <h3 className="sub-heading">RESTful Endpoints</h3>
          <div className="endpoints-table-wrap">
            <table className="endpoints-table">
              <thead>
                <tr>
                  <th style={{ width: '12%' }}>Method</th>
                  <th style={{ width: '38%' }}>Endpoint</th>
                  <th style={{ width: '50%' }}>Description</th>
                </tr>
              </thead>
              <tbody>
                {endpoints.map((ep, i) => (
                  <tr key={i}>
                    <td>
                      <span className={`method-tag ${ep.method === 'POST' ? 'method-post' : 'method-get'}`}>
                        {ep.method}
                      </span>
                    </td>
                    <td className="font-mono ep-path">{ep.path}</td>
                    <td className="text-secondary">{ep.desc}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Code Snippets */}
        <div className="code-snippets-grid" id="section-api-code">
          {/* cURL */}
          <div className="code-snippet-box" id="section-api-curl">
            <div className="code-header">
              <div className="code-title">
                <Terminal size={15} />
                <span>cURL Quickstart</span>
              </div>
              <button 
                type="button" 
                onClick={() => handleCopy(curlExample, 'curl')} 
                className="btn-copy"
              >
                {copiedKey === 'curl' ? <Check size={14} className="text-real" /> : <Copy size={14} />}
                <span>{copiedKey === 'curl' ? 'Copied' : 'Copy'}</span>
              </button>
            </div>
            <pre className="code-block font-mono">
              <code>{curlExample}</code>
            </pre>
          </div>

          {/* Python */}
          <div className="code-snippet-box" id="section-api-python">
            <div className="code-header">
              <div className="code-title">
                <Code2 size={15} />
                <span>Python Integration (requests)</span>
              </div>
              <button 
                type="button" 
                onClick={() => handleCopy(pythonExample, 'python')} 
                className="btn-copy"
              >
                {copiedKey === 'python' ? <Check size={14} className="text-real" /> : <Copy size={14} />}
                <span>{copiedKey === 'python' ? 'Copied' : 'Copy'}</span>
              </button>
            </div>
            <pre className="code-block font-mono">
              <code>{pythonExample}</code>
            </pre>
          </div>
        </div>
      </section>
    </div>
  );
}
