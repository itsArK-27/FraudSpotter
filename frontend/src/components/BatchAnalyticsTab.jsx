import React, { useState } from 'react';
import { 
  Layers, 
  Upload, 
  FileSpreadsheet, 
  Download, 
  Search, 
  AlertTriangle, 
  ShieldCheck, 
  Zap, 
  FileCheck2, 
  Sparkles
} from 'lucide-react';

export default function BatchAnalyticsTab({ 
  models, 
  activeModel, 
  setActiveModel,
  batchData: externalBatchData,
  setBatchData: externalSetBatchData,
  loading: externalLoading,
  setLoading: externalSetLoading
}) {
  const [file, setFile] = useState(null);
  const [internalLoading, setInternalLoading] = useState(false);
  const [internalBatchData, setInternalBatchData] = useState(null);

  const batchData = externalBatchData !== undefined ? externalBatchData : internalBatchData;
  const setBatchData = externalSetBatchData || setInternalBatchData;
  const loading = externalLoading !== undefined ? externalLoading : internalLoading;
  const setLoading = externalSetLoading || setInternalLoading;

  const [filterType, setFilterType] = useState('ALL'); // ALL, FAKE, REAL
  const [searchQuery, setSearchQuery] = useState('');

  // Handle local CSV file selection
  const handleFileChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      setFile(e.target.files[0]);
    }
  };

  // Run batch analysis on uploaded file
  const handleUploadAndRun = async () => {
    if (!file) return;
    setLoading(true);
    try {
      const formData = new FormData();
      formData.append('file', file);
      formData.append('model_key', activeModel);

      const res = await fetch('/api/batch/upload', {
        method: 'POST',
        body: formData,
      });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      setBatchData(data);
    } catch (err) {
      alert("Error processing batch file: " + err.message);
    } finally {
      setLoading(false);
    }
  };

  // 1-Click Load Demo CSV
  const handleLoadDemoCSV = async () => {
    setLoading(true);
    try {
      const res = await fetch(`/api/batch/demo?model_key=${activeModel}`);
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      setBatchData(data);
      setFile({ name: 'demo_sample_batch.csv' });
    } catch (err) {
      alert("Error running demo CSV: " + err.message);
    } finally {
      setLoading(false);
    }
  };

  // Export results as downloadable CSV
  const handleExportCSV = () => {
    if (!batchData || !batchData.rows) return;
    const headers = ["ID", "Headline", "Prediction", "Confidence", "Prob_Real", "Latency_ms"];
    const csvRows = [headers.join(',')];

    for (const row of batchData.rows) {
      const escapedText = `"${row.text.replace(/"/g, '""')}"`;
      csvRows.push([
        row.id,
        escapedText,
        row.prediction,
        `${row.confidence}%`,
        row.prob_real,
        row.latency_ms
      ].join(','));
    }

    const blob = new Blob([csvRows.join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.setAttribute('download', `fraudspotter_batch_${activeModel}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  // Filter rows
  const filteredRows = (batchData?.rows || []).filter((row) => {
    if (filterType === 'FAKE' && row.prediction !== 'FAKE') return false;
    if (filterType === 'REAL' && row.prediction !== 'REAL') return false;
    if (searchQuery.trim()) {
      return row.text.toLowerCase().includes(searchQuery.toLowerCase());
    }
    return true;
  });

  return (
    <div className="tab-pane-full">
      {/* Upload & Controls Section */}
      <section className="glass-panel batch-controls-card" id="section-batch-upload">
        <div className="batch-header-row">
          <div className="header-titles">
            <h2 className="section-title">
              <Layers size={20} className="title-icon" />
              Enterprise Batch Intelligence Hub
            </h2>
            <p className="section-desc">
              Upload multi-headline CSV datasets to run bulk veracity audits, detect coordinated disinformation campaigns, and export structured analytics.
            </p>
          </div>

          <div className="batch-model-select">
            <label className="control-label">Backbone Engine</label>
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
        </div>

        {/* Upload Zone & Demo Trigger */}
        <div className="batch-dropzone-grid">
          <div className="dropzone-box">
            <input 
              type="file" 
              accept=".csv" 
              id="csv-file-input" 
              onChange={handleFileChange} 
              className="hidden-file-input" 
            />
            <label htmlFor="csv-file-input" className="dropzone-label">
              <Upload size={32} className="dropzone-icon" />
              <span className="dropzone-text">
                {file ? file.name : "Click to select CSV file or drag & drop here"}
              </span>
              <span className="dropzone-sub">
                Supports standard comma-separated text files (headline / text column)
              </span>
            </label>
          </div>

          <div className="batch-quick-actions">
            <div className="demo-box" id="section-batch-demo">
              <div className="demo-box-header">
                <Sparkles size={16} className="sparkle-icon" />
                <span className="demo-box-title">Instant Evaluation Dataset</span>
              </div>
              <p className="demo-box-desc">
                Test with our pre-packaged evaluation dataset containing 15 diverse real Reuters cables, political claims, and viral fabrications.
              </p>
              <button
                type="button"
                onClick={handleLoadDemoCSV}
                disabled={loading}
                className="btn-secondary demo-load-btn"
              >
                <FileSpreadsheet size={16} />
                <span>Run Demo Test CSV (15 Samples)</span>
              </button>
            </div>

            {file && file.name !== 'demo_sample_batch.csv' && (
              <button
                type="button"
                onClick={handleUploadAndRun}
                disabled={loading}
                className="btn-primary batch-run-btn"
              >
                {loading ? "Classifying Headlines..." : "Process Uploaded CSV"}
              </button>
            )}
          </div>
        </div>
      </section>

      {/* Loading State */}
      {loading && (
        <div className="glass-panel batch-loading-card" id="section-batch-loading">
          <div className="batch-spinner"></div>
          <h3 className="loading-title">Processing High-Throughput Batch Inference</h3>
          <p className="loading-desc">
            Tokenizing sequences through transformer encoders and computing veracity confidence distributions...
          </p>
        </div>
      )}

      {/* Results Hub */}
      {batchData && !loading && (
        <section className="glass-panel batch-results-section animate-fade-in" id="section-batch-results">
          {/* Executive KPI Metric Cards */}
          <div className="batch-kpi-grid" id="section-batch-kpis">
            <div className="kpi-card">
              <div className="kpi-icon-wrap icon-neutral">
                <FileCheck2 size={22} />
              </div>
              <div className="kpi-content">
                <span className="kpi-number font-mono">{batchData.total}</span>
                <span className="kpi-label">Total Headlines Audited</span>
              </div>
            </div>

            <div className="kpi-card kpi-card-fake">
              <div className="kpi-icon-wrap icon-fake">
                <AlertTriangle size={22} />
              </div>
              <div className="kpi-content">
                <div className="kpi-val-row">
                  <span className="kpi-number font-mono text-fake">{batchData.fake_count}</span>
                  <span className="kpi-pct-badge badge-fake">{batchData.fake_pct}%</span>
                </div>
                <span className="kpi-label">Flagged Disinformation</span>
              </div>
            </div>

            <div className="kpi-card kpi-card-real">
              <div className="kpi-icon-wrap icon-real">
                <ShieldCheck size={22} />
              </div>
              <div className="kpi-content">
                <div className="kpi-val-row">
                  <span className="kpi-number font-mono text-real">{batchData.real_count}</span>
                  <span className="kpi-pct-badge badge-real">{batchData.real_pct}%</span>
                </div>
                <span className="kpi-label">Verified Authentic</span>
              </div>
            </div>

            <div className="kpi-card">
              <div className="kpi-icon-wrap icon-indigo">
                <Zap size={22} />
              </div>
              <div className="kpi-content">
                <span className="kpi-number font-mono">{batchData.avg_latency_ms} ms</span>
                <span className="kpi-label">Avg Latency per Headline</span>
              </div>
            </div>
          </div>

          {/* Table Toolbar: Search, Filters, and Export */}
          <div className="table-toolbar">
            <div className="filter-pill-group">
              <button
                type="button"
                onClick={() => setFilterType('ALL')}
                className={`filter-pill ${filterType === 'ALL' ? 'active' : ''}`}
              >
                All Headlines ({batchData.total})
              </button>
              <button
                type="button"
                onClick={() => setFilterType('FAKE')}
                className={`filter-pill pill-fake ${filterType === 'FAKE' ? 'active' : ''}`}
              >
                Flagged Fake ({batchData.fake_count})
              </button>
              <button
                type="button"
                onClick={() => setFilterType('REAL')}
                className={`filter-pill pill-real ${filterType === 'REAL' ? 'active' : ''}`}
              >
                Authentic ({batchData.real_count})
              </button>
            </div>

            <div className="search-and-export">
              <div className="search-input-box">
                <Search size={15} className="search-icon" />
                <input
                  type="text"
                  placeholder="Filter by keyword..."
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  className="search-input"
                />
              </div>

              <button
                type="button"
                onClick={handleExportCSV}
                className="btn-secondary export-btn"
                title="Download complete audited CSV file"
              >
                <Download size={16} />
                <span>Export Classified CSV</span>
              </button>
            </div>
          </div>

          {/* Full-Width Interactive Data Table */}
          <div className="table-container" id="section-batch-table">
            <table className="batch-table">
              <thead>
                <tr>
                  <th style={{ width: '4%' }}>#</th>
                  <th style={{ width: '56%' }}>Headline Text</th>
                  <th style={{ width: '14%' }}>Verdict</th>
                  <th style={{ width: '14%' }}>Confidence</th>
                  <th style={{ width: '12%' }}>Latency</th>
                </tr>
              </thead>
              <tbody>
                {filteredRows.map((row) => {
                  const isFake = row.prediction === 'FAKE';
                  return (
                    <tr key={row.id} className={isFake ? 'row-fake' : 'row-real'}>
                      <td className="font-mono text-muted">{row.id}</td>
                      <td className="headline-cell">{row.text}</td>
                      <td>
                        <span className={`pill-badge ${isFake ? 'badge-fake' : 'badge-real'}`}>
                          {isFake ? <AlertTriangle size={12} /> : <ShieldCheck size={12} />}
                          <span>{row.prediction}</span>
                        </span>
                      </td>
                      <td>
                        <div className="confidence-cell">
                          <span className="font-mono">{row.confidence}%</span>
                          <div className="mini-conf-track">
                            <div 
                              className={`mini-conf-fill ${isFake ? 'fill-fake' : 'fill-real'}`}
                              style={{ width: `${row.confidence}%` }}
                            ></div>
                          </div>
                        </div>
                      </td>
                      <td className="font-mono text-muted">{row.latency_ms} ms</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
