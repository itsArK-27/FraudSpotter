"""
FraudSpotter — High-Performance FastAPI Backend Server
======================================================
Serves REST API endpoints for veracity prediction, SHAP token attribution,
batch CSV analytics, and static evaluation figures.
Integrates with existing ML pipelines in src/ and app/demo.py.
"""

import os
import sys
import time
import io
import tempfile
import logging
from pathlib import Path
from typing import Optional, List, Dict, Any

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import pandas as pd
import numpy as np

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import load_config, clean_text
from src import groq_service
import app.demo as demo

# Load .env for GROQ_API_KEY (and Kaggle creds)
try:
    from dotenv import load_dotenv
    load_dotenv(str(PROJECT_ROOT / ".env"))
except ImportError:
    pass

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("fraudspotter.api")

# Initialize global config and model availability
CFG = load_config(str(PROJECT_ROOT / "config.yaml"))
demo.CFG = CFG
demo.AVAILABLE_MODELS = demo.check_available_models(CFG)

app = FastAPI(
    title="FraudSpotter API",
    description="Enterprise AI Veracity & Disinformation Detection Suite",
    version="2.0.0",
)

# Enable CORS for local development (Vite dev server)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Pydantic Request & Response Schemas ─────────────────────────────────────

class PredictionRequest(BaseModel):
    text: str
    model_key: str = "distilbert_kaggle"
    run_shap: bool = False
    run_ai_analysis: bool = False


class AIAnalysisRequest(BaseModel):
    text: str
    model_prediction: str = ""
    model_confidence: float = 0.0
    model_key: str = ""

class PresetItem(BaseModel):
    id: int
    title: str
    tag: str
    model_key: str
    text: str
    note: str

# ─── API Routes ──────────────────────────────────────────────────────────────

@app.get("/api/health")
def health_check():
    return {
        "status": "online",
        "service": "FraudSpotter Enterprise AI",
        "version": "2.0.0",
        "models_available": demo.AVAILABLE_MODELS,
        "ai_analysis_available": groq_service.is_available(),
    }


@app.get("/api/models")
def get_models():
    """Return list of supported models with metadata, parameters, and status."""
    model_specs = [
        {
            "key": "distilbert_kaggle",
            "name": "DistilBERT (Kaggle)",
            "subtitle": "⚡ Recommended Engine",
            "tag": "RECOMMENDED",
            "architecture": "DistilBERT (6 layers, 768 hidden, 66M params)",
            "dataset": "Kaggle Wire News (44k+ articles)",
            "accuracy": "98.35%",
            "f1_score": "0.9828",
            "avg_latency": "3.8 ms",
            "available": demo.AVAILABLE_MODELS.get("distilbert_kaggle", False),
            "description": "6-layer distilled transformer. 40% parameter reduction, 2x inference throughput with near-lossless Kaggle accuracy."
        },
        {
            "key": "bert_kaggle",
            "name": "BERT-Base (Kaggle)",
            "subtitle": "🧠 Full Capacity Engine",
            "tag": "110M PARAMS",
            "architecture": "BERT-Base (12 layers, 768 hidden, 110M params)",
            "dataset": "Kaggle Wire News (44k+ articles)",
            "accuracy": "99.97%",
            "f1_score": "0.9997",
            "avg_latency": "8.2 ms",
            "available": demo.AVAILABLE_MODELS.get("bert_kaggle", False),
            "description": "12-layer bidirectional encoder representation with full self-attention depth for complex linguistic structures."
        },
        {
            "key": "distilbert_liar",
            "name": "DistilBERT (LIAR)",
            "subtitle": "🏛️ Political Fact-Check",
            "tag": "POLITICAL BENCHMARK",
            "architecture": "DistilBERT (6 layers, 768 hidden, 66M params)",
            "dataset": "LIAR Political Statements (PolitiFact)",
            "accuracy": "63.11%",
            "f1_score": "0.6799",
            "avg_latency": "3.9 ms",
            "available": demo.AVAILABLE_MODELS.get("distilbert_liar", False),
            "description": "Fine-tuned on PolitiFact statements to evaluate subtle political nuance, claims, and context."
        },
        {
            "key": "bert_liar",
            "name": "BERT-Base (LIAR)",
            "subtitle": "🏛️ Political Deep Context",
            "tag": "POLITICAL BENCHMARK",
            "architecture": "BERT-Base (12 layers, 768 hidden, 110M params)",
            "dataset": "LIAR Political Statements (PolitiFact)",
            "accuracy": "63.37%",
            "f1_score": "0.6907",
            "avg_latency": "8.5 ms",
            "available": demo.AVAILABLE_MODELS.get("bert_liar", False),
            "description": "Full-scale BERT fine-tuned on LIAR's binarized statements for capturing longer multi-clause dependencies."
        },
    ]
    return {
        "models": model_specs,
        "default": "distilbert_kaggle",
    }


@app.get("/api/presets")
def get_presets():
    """Return curated test questions/presets."""
    presets = []
    for idx, item in enumerate(demo.SAMPLE_PRESETS):
        presets.append({
            "id": idx,
            "title": item["title"],
            "tag": item["tag"],
            "model_key": item["model_key"],
            "text": item["text"],
            "note": item["note"],
        })
    return {"presets": presets}


@app.post("/api/predict")
def predict_headline(payload: PredictionRequest):
    """
    Run prediction on single headline text with word-level attribution.
    Uses existing ML logic from demo.py and src/ without alteration.
    """
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    model_key = payload.model_key
    if model_key not in demo.AVAILABLE_MODELS:
        model_key = "distilbert_kaggle"

    # 1. Run model prediction
    label, confidence, scores, elapsed_ms = demo.run_prediction(text, model_key)

    # 2. Compute attribution (SHAP or Fast Salience)
    tokens: List[str] = []
    values: List[float] = []
    is_shap = False

    if payload.run_shap:
        try:
            toks, vals = demo.compute_shap_explanation(text, model_key)
            if toks is not None and len(toks) > 0:
                tokens = [str(t) for t in toks]
                values = [round(float(v), 5) for v in vals]
                is_shap = True
        except Exception as e:
            logger.warning(f"SHAP explanation exception: {e}")

    # Fallback to fast salience if SHAP wasn't requested or failed
    if not tokens:
        toks, vals = demo.fast_heuristic_salience(text)
        tokens = [str(t) for t in toks]
        values = [round(float(v), 5) for v in vals]
        is_shap = False

    # Top predictors for the chart
    top_predictors = []
    if tokens and len(tokens) == len(values):
        pairs = list(zip(tokens, values))
        # Sort by absolute impact descending
        pairs.sort(key=lambda p: abs(p[1]), reverse=True)
        for tok, val in pairs[:14]:
            if abs(val) > 0.001:
                top_predictors.append({
                    "token": tok.strip(),
                    "impact": val,
                    "direction": "REAL" if val > 0 else "FAKE",
                })

    # 3. Optional AI analysis via Groq
    ai_analysis = None
    if payload.run_ai_analysis and groq_service.is_available():
        try:
            ai_analysis = groq_service.analyze_headline(
                text=text,
                model_prediction=label,
                model_confidence=confidence,
                model_key=model_key,
            )
        except Exception as e:
            logger.warning(f"AI analysis failed: {e}")

    return {
        "text": text,
        "model_key": model_key,
        "label": label,
        "confidence": round(confidence, 4),
        "confidence_pct": round(confidence * 100, 1),
        "scores": {
            "REAL": round(scores.get("REAL", 0.5), 4),
            "FAKE": round(scores.get("FAKE", 0.5), 4),
        },
        "elapsed_ms": round(elapsed_ms, 2),
        "tokens": tokens,
        "values": values,
        "is_shap": is_shap,
        "top_predictors": top_predictors,
        "ai_analysis": ai_analysis,
    }


@app.post("/api/ai-analyze")
def ai_analyze_headline(payload: AIAnalysisRequest):
    """
    Standalone endpoint for AI-powered analysis via Groq LLM.
    Can be called independently after getting a prediction result.
    """
    if not groq_service.is_available():
        raise HTTPException(
            status_code=503,
            detail="AI analysis unavailable. Set GROQ_API_KEY in .env file.",
        )

    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    try:
        analysis = groq_service.analyze_headline(
            text=text,
            model_prediction=payload.model_prediction,
            model_confidence=payload.model_confidence,
            model_key=payload.model_key,
        )
        if analysis is None:
            raise HTTPException(status_code=500, detail="AI analysis returned no result.")
        return {"ai_analysis": analysis}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"AI analysis endpoint error: {e}")
        raise HTTPException(status_code=500, detail=f"AI analysis failed: {str(e)}")


@app.get("/api/ai-status")
def ai_status():
    """Check if AI analysis (Groq) is available."""
    return {
        "available": groq_service.is_available(),
        "provider": "groq",
    }


@app.post("/api/batch/upload")
async def batch_upload_analyze(
    file: UploadFile = File(...),
    model_key: str = Form("distilbert_kaggle"),
):
    """Process uploaded CSV file for batch classification."""
    try:
        content = await file.read()
        df = pd.read_csv(io.BytesIO(content))
        return process_dataframe_batch(df, model_key)
    except Exception as e:
        logger.error(f"Error in batch upload: {e}")
        raise HTTPException(status_code=400, detail=f"Failed to process CSV: {str(e)}")


@app.get("/api/batch/demo")
def batch_demo_analyze(model_key: str = Query("distilbert_kaggle")):
    """Run batch analysis directly on the pre-packaged sample CSV."""
    sample_path = PROJECT_ROOT / "data" / "demo_sample_batch.csv"
    if not sample_path.exists():
        raise HTTPException(status_code=404, detail="Demo sample CSV not found.")
    
    df = pd.read_csv(sample_path)
    return process_dataframe_batch(df, model_key)


def process_dataframe_batch(df: pd.DataFrame, model_key: str) -> dict:
    """Helper to run batch predictions across a DataFrame."""
    if model_key not in demo.AVAILABLE_MODELS:
        model_key = "distilbert_kaggle"

    text_col = "text" if "text" in df.columns else df.columns[0]
    total_rows = len(df)
    if total_rows == 0:
        raise HTTPException(status_code=400, detail="CSV file contains no rows.")

    rows = []
    latencies = []
    fake_count = 0
    real_count = 0

    for idx, row_text in enumerate(df[text_col].tolist()):
        text_str = str(row_text)
        lbl, conf, sc, ms = demo.run_prediction(text_str, model_key)
        latencies.append(ms)

        is_fake = (lbl == "FAKE")
        if is_fake:
            fake_count += 1
        else:
            real_count += 1

        rows.append({
            "id": idx + 1,
            "text": text_str,
            "prediction": lbl,
            "confidence": round(conf * 100, 1),
            "prob_real": round(sc.get("REAL", 0.5), 4),
            "prob_fake": round(sc.get("FAKE", 0.5), 4),
            "latency_ms": round(ms, 1),
        })

    avg_latency = float(np.mean(latencies)) if latencies else 0.0
    fake_pct = round((fake_count / total_rows) * 100, 1)
    real_pct = round((real_count / total_rows) * 100, 1)

    return {
        "model_key": model_key,
        "total": total_rows,
        "fake_count": fake_count,
        "real_count": real_count,
        "fake_pct": fake_pct,
        "real_pct": real_pct,
        "avg_latency_ms": round(avg_latency, 2),
        "rows": rows,
    }


@app.get("/api/figures/{model_key}/{figure_name}")
def get_figure(model_key: str, figure_name: str):
    """Serve evaluation figures (confusion_matrix.png, roc_curve.png, shap_summary.png)."""
    allowed_figures = {"confusion_matrix.png", "roc_curve.png", "shap_summary.png"}
    if figure_name not in allowed_figures:
        raise HTTPException(status_code=400, detail="Invalid figure requested.")

    fig_path = PROJECT_ROOT / "outputs" / "figures" / model_key / figure_name
    if not fig_path.exists():
        raise HTTPException(status_code=404, detail="Figure not found for this model.")

    return FileResponse(str(fig_path), media_type="image/png")


# ─── Static Files & SPA Fallback ─────────────────────────────────────────────

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
else:
    @app.get("/")
    def index_fallback():
        return HTMLResponse(
            """
            <!DOCTYPE html>
            <html>
            <head><title>FraudSpotter API Server</title></head>
            <body style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #0b0f19; color: #f1f5f9; padding: 40px; text-align: center;">
                <h1 style="color: #6366f1;">FraudSpotter API Server is Active</h1>
                <p style="color: #94a3b8; max-width: 600px; margin: 0 auto 20px;">Frontend production bundle (<code>frontend/dist</code>) is not yet generated.</p>
                <div style="background: #111827; border: 1px solid #1f2937; padding: 16px 24px; border-radius: 8px; display: inline-block; text-align: left; font-family: monospace; font-size: 14px; line-height: 1.6;">
                    <span style="color: #6ee7b7;"># Build the React frontend:</span><br>
                    cd frontend<br>
                    npm install<br>
                    npm run build
                </div>
                <p style="margin-top: 25px;"><a href="/docs" style="color: #38bdf8; text-decoration: none; font-weight: bold;">Explore Interactive API Docs (/docs) &rarr;</a></p>
            </body>
            </html>
            """
        )


if __name__ == "__main__":
    import uvicorn
    port = int(CFG.get("demo", {}).get("server_port", 7860))
    print(f"\n=======================================================")
    print(f">> Launching FraudSpotter FastAPI Server on http://localhost:{port}")
    print(f"=======================================================\n")
    uvicorn.run("app.api_server:app", host="0.0.0.0", port=port, reload=False)
