"""
FraudSpotter — High-Performance FastAPI Backend Server
======================================================
Serves REST API endpoints for veracity prediction, SHAP token attribution,
batch CSV analytics, and static evaluation figures.
Integrates with existing ML pipelines in src/ and app/demo.py.
"""

import asyncio
import concurrent.futures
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
from src.evidence_service import retrieve_evidence, _get_claim_store
from src.groq_service import (
    judge_headline,
    is_judge_available,
    build_deterministic_community_note,
)
from src.web_scraper_service import get_web_scraper_service, WebEvidenceResult
from src.bridging_service import get_bridging_service, BridgingConsensusResult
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


class VerifyRequest(BaseModel):
    text: str
    model_key: str = "distilbert_kaggle"
    skip_evidence: bool = False
    skip_llm_judge: bool = False
    enable_web_scraping: bool = True
    enable_bridging: bool = True
    force_backup: bool = False
    external_interactions: Optional[List[Dict[str, Any]]] = None


class StyleClassifierLayer(BaseModel):
    label: str
    confidence: float
    confidence_pct: float
    scores: Dict[str, float]
    elapsed_ms: float
    top_predictors: List[Dict[str, Any]]
    tokens: List[str] = []
    values: List[float] = []


class EvidenceRetrievalLayer(BaseModel):
    fact_checks: List[Dict[str, Any]] = []
    corroborating_articles: List[Dict[str, Any]] = []
    similar_past_claims: List[Dict[str, Any]] = []
    source_count: int = 0
    has_existing_factcheck: bool = False
    retrieval_time_ms: float = 0.0
    errors: List[str] = []


class VerifyLayers(BaseModel):
    style_classifier: StyleClassifierLayer
    evidence_retrieval: Optional[EvidenceRetrievalLayer] = None
    llm_judge: Optional[Dict[str, Any]] = None


class VerifyResponse(BaseModel):
    text: str
    model_key: str
    track_used: str = "cold_start_backup"
    routing_reason: str = ""
    layers: VerifyLayers
    web_grounding: Optional[Dict[str, Any]] = None
    bridging_consensus: Optional[Dict[str, Any]] = None
    community_note: Optional[Dict[str, Any]] = None
    final_verdict: str
    final_confidence: float
    credibility_grade: str
    recommendation: str
    total_elapsed_ms: float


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
        "evidence_sources": {
            "google_factcheck": bool(os.environ.get("GOOGLE_FACTCHECK_API_KEY", "").strip()),
            "newsapi": bool(os.environ.get("NEWSAPI_KEY", "").strip()),
            "claim_similarity": True,
            "live_web_scraping": True,
            "bridging_consensus": True,
        },
        "llm_judge_available": is_judge_available(),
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


def _resolve_model_key(model_key: str) -> str:
    """Validate and resolve a requested model key, preferring available checkpoints."""
    if demo.AVAILABLE_MODELS.get(model_key, False):
        return model_key
    for fallback_key in ("distilbert_kaggle", "bert_kaggle", "distilbert_liar", "bert_liar"):
        if demo.AVAILABLE_MODELS.get(fallback_key, False):
            return fallback_key
    if model_key in demo.AVAILABLE_MODELS:
        return model_key
    return "distilbert_kaggle"


def _compute_token_attributions(
    text: str,
    model_key: str,
    run_shap: bool = False,
) -> tuple[List[str], List[float], bool, List[Dict[str, Any]]]:
    """Compute token-level attributions (SHAP or fast salience) and top predictors."""
    tokens: List[str] = []
    values: List[float] = []
    is_shap = False

    if run_shap:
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

    top_predictors: List[Dict[str, Any]] = []
    if tokens and len(tokens) == len(values):
        pairs = list(zip(tokens, values))
        pairs.sort(key=lambda p: abs(p[1]), reverse=True)
        for tok, val in pairs[:14]:
            if abs(val) > 0.001:
                top_predictors.append({
                    "token": tok.strip(),
                    "impact": val,
                    "direction": "REAL" if val > 0 else "FAKE",
                })

    return tokens, values, is_shap, top_predictors


def _format_scores(scores: Dict[str, float]) -> Dict[str, float]:
    """Round REAL/FAKE probability scores consistently."""
    return {
        "REAL": round(float(scores.get("REAL", 0.5)), 4),
        "FAKE": round(float(scores.get("FAKE", 0.5)), 4),
    }


def _run_coro_sync(coro):
    """Execute an async coroutine cleanly from a sync handler or worker thread."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _compute_verify_fallback(
    label: str,
    confidence: float,
    evidence_layer: Optional[Dict[str, Any]],
    web_grounding: Optional[Dict[str, Any]] = None,
    bridging_consensus: Optional[Dict[str, Any]] = None,
) -> tuple[str, float, str, str]:
    """Compute fallback verdict, confidence, grade, and recommendation when LLM judge is unavailable."""
    normalized_label = (label or "").strip().upper()
    if normalized_label == "REAL":
        final_verdict = "LIKELY REAL"
        credibility_grade = "B" if confidence >= 0.8 else "C"
        style_note = f"Style classifier leans credible ({confidence:.0%})."
    elif normalized_label == "FAKE":
        final_verdict = "LIKELY FAKE"
        credibility_grade = "F" if confidence >= 0.85 else "D"
        style_note = f"Style classifier detected sensational or disinformation patterns ({confidence:.0%}); verify before sharing."
    else:
        final_verdict = "UNVERIFIABLE"
        credibility_grade = "C"
        style_note = "Automated style classification was unavailable."

    # Incorporate Track 1 BMF bridging consensus if cross-partisan agreement exists
    if isinstance(bridging_consensus, dict) and bridging_consensus.get("cross_partisan_agreement"):
        score = float(bridging_consensus.get("bridging_score", 0.0) or 0.0)
        if score > 0:
            final_verdict = "LIKELY REAL"
            credibility_grade = "B"
            confidence = max(float(confidence), min(0.92, 0.55 + abs(score) * 0.4))
            style_note = f"Cross-partisan bridging consensus supports this claim (i_n={score:+.2f})."
        elif score < 0:
            final_verdict = "LIKELY FAKE"
            credibility_grade = "F" if abs(score) >= 0.6 else "D"
            confidence = max(float(confidence), min(0.92, 0.55 + abs(score) * 0.4))
            style_note = f"Cross-partisan bridging consensus refutes this claim (i_n={score:+.2f})."

    notes: List[str] = []
    if isinstance(web_grounding, dict) and web_grounding.get("passages"):
        notes.append(
            f"Live web grounding found {len(web_grounding['passages'])} passage(s) across "
            f"{int(web_grounding.get('distinct_domains_count', 0))} qualified domain(s)."
        )

    if evidence_layer is None:
        notes.append("Layer 2 evidence retrieval was skipped.")
    else:
        fc_count = len(evidence_layer.get("fact_checks", []))
        art_count = len(evidence_layer.get("corroborating_articles", []))
        sim_count = len(evidence_layer.get("similar_past_claims", []))
        if fc_count or art_count or sim_count:
            notes.append(
                f"Evidence found ({fc_count} fact-check(s), {art_count} news article(s), "
                f"{sim_count} similar claim(s)) — review retrieved sources (AI judge unavailable)."
            )
        elif not notes:
            notes.append(
                "No external fact-checks or corroborating news articles were found "
                "(AI judge unavailable)."
            )

    return final_verdict, round(float(confidence), 4), credibility_grade, f"{style_note} {' '.join(notes)}"


@app.post("/api/predict")
def predict_headline(payload: PredictionRequest):
    """
    Run prediction on single headline text with word-level attribution.
    Uses existing ML logic from demo.py and src/ without alteration.
    """
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    model_key = _resolve_model_key(payload.model_key)

    # 1. Run model prediction
    label, confidence, scores, elapsed_ms = demo.run_prediction(text, model_key)

    # 2. Compute attribution (SHAP or Fast Salience)
    tokens, values, is_shap, top_predictors = _compute_token_attributions(
        text, model_key, run_shap=payload.run_shap
    )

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
        "scores": _format_scores(scores),
        "elapsed_ms": round(elapsed_ms, 2),
        "tokens": tokens,
        "values": values,
        "is_shap": is_shap,
        "top_predictors": top_predictors,
        "ai_analysis": ai_analysis,
    }


async def _run_track1_probes(
    text: str,
    enable_web_scraping: bool,
    enable_bridging: bool,
    external_interactions: Optional[List[Dict[str, Any]]],
    run_layer2_evidence: bool,
) -> tuple[Optional[WebEvidenceResult], Optional[BridgingConsensusResult], Any]:
    """Run live web scraping, BMF bridging, and (optionally) Layer 2 evidence concurrently."""
    scraper_task = (
        get_web_scraper_service().async_scrape_claim(text)
        if enable_web_scraping
        else asyncio.sleep(0, result=None)
    )
    bridging_task = (
        get_bridging_service().async_evaluate_claim(
            text,
            external_interactions=external_interactions,
        )
        if enable_bridging
        else asyncio.sleep(0, result=None)
    )
    evidence_task = (
        asyncio.to_thread(retrieve_evidence, text)
        if run_layer2_evidence
        else asyncio.sleep(0, result=None)
    )
    return await asyncio.gather(scraper_task, bridging_task, evidence_task, return_exceptions=True)


def _format_evidence_layer(evidence_packet: Any) -> Optional[Dict[str, Any]]:
    """Serialize an EvidencePacket into the API evidence_retrieval dict."""
    if evidence_packet is None:
        return None
    evidence_dict = (
        evidence_packet.to_dict()
        if hasattr(evidence_packet, "to_dict")
        else dict(evidence_packet)
    )
    return {
        "fact_checks": evidence_dict.get("fact_checks", []),
        "corroborating_articles": evidence_dict.get("corroborating_articles", []),
        "similar_past_claims": evidence_dict.get("similar_past_claims", []),
        "source_count": int(evidence_dict.get("source_count", 0)),
        "has_existing_factcheck": bool(evidence_dict.get("has_existing_factcheck", False)),
        "retrieval_time_ms": round(float(evidence_dict.get("retrieval_time_ms", 0.0)), 2),
        "errors": evidence_dict.get("errors", []),
    }


@app.post("/api/verify", response_model=VerifyResponse)
def verify_headline(payload: VerifyRequest):
    """
    FraudSpotter 2.0 Dual-Track Hybrid Verification Router:
      Data-Sufficiency Gate ->
        Track 1 (primary_web_bridging): Live Web Scraping + BMF Bridging Consensus + LLM Judge + Community Note
        Track 2 (cold_start_backup): 3-Layer Cold-Start Stack (DistilBERT + FactCheck/NewsAPI/VectorStore + LLM Judge)
    """
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    total_t0 = time.perf_counter()
    model_key = _resolve_model_key(payload.model_key)

    v2_cfg = CFG.get("v2_pipeline", {}) if isinstance(CFG, dict) else {}
    scraper_cfg = v2_cfg.get("scraper", {}) if isinstance(v2_cfg, dict) else {}
    bridging_cfg = v2_cfg.get("bridging", {}) if isinstance(v2_cfg, dict) else {}
    min_domains_req = int(scraper_cfg.get("min_distinct_domains", 3))
    min_sim_req = float(scraper_cfg.get("min_similarity", 0.65))
    min_interactions_req = int(bridging_cfg.get("min_interactions", 15))

    # Layer 1 — Fast BERT style classifier + token salience (~4ms auxiliary telemetry & cold-start backbone)
    label, confidence, scores, bert_elapsed_ms = demo.run_prediction(text, model_key)
    tokens, values, _, top_predictors = _compute_token_attributions(
        text, model_key, run_shap=False
    )
    style_classifier_layer = {
        "label": label,
        "confidence": round(confidence, 4),
        "confidence_pct": round(confidence * 100, 1),
        "scores": _format_scores(scores),
        "elapsed_ms": round(bert_elapsed_ms, 2),
        "top_predictors": top_predictors,
        "tokens": tokens,
        "values": values,
    }

    web_result: Optional[WebEvidenceResult] = None
    bridging_result: Optional[BridgingConsensusResult] = None
    evidence_packet = None

    if payload.force_backup:
        track_used = "cold_start_backup"
        routing_reason = (
            "Cold-start backup forced via request flag (force_backup=True); "
            "routed to 3-layer DistilBERT + Evidence + LLM Judge stack."
        )
        if not payload.skip_evidence:
            try:
                evidence_packet = retrieve_evidence(text)
            except Exception as exc:
                logger.warning("Evidence retrieval failed: %s", exc)
    else:
        # Run Live Web Scraping, Crowd Bridging, and Layer 2 Evidence concurrently
        raw_web, raw_bridging, raw_evidence = _run_coro_sync(
            _run_track1_probes(
                text=text,
                enable_web_scraping=payload.enable_web_scraping,
                enable_bridging=payload.enable_bridging,
                external_interactions=payload.external_interactions,
                run_layer2_evidence=not payload.skip_evidence,
            )
        )

        if isinstance(raw_web, Exception):
            logger.warning("Live web scraping failed: %s", raw_web)
        else:
            web_result = raw_web

        if isinstance(raw_bridging, Exception):
            logger.warning("Bridging consensus failed: %s", raw_bridging)
        else:
            bridging_result = raw_bridging

        if isinstance(raw_evidence, Exception):
            logger.warning("Evidence retrieval failed: %s", raw_evidence)
        else:
            evidence_packet = raw_evidence

        web_sufficient = bool(web_result and getattr(web_result, "sufficient", False))
        bridging_sufficient = bool(bridging_result and getattr(bridging_result, "sufficient", False))
        dom_count = int(getattr(web_result, "distinct_domains_count", 0) or 0) if web_result else 0
        int_count = int(getattr(bridging_result, "interaction_count", 0) or 0) if bridging_result else 0

        if web_sufficient or bridging_sufficient:
            track_used = "primary_web_bridging"
            reasons: List[str] = []
            if web_sufficient:
                reasons.append(
                    f"live web grounding found {dom_count}/{min_domains_req}+ qualified domains (sim >= {min_sim_req:.2f})"
                )
            if bridging_sufficient:
                reasons.append(
                    f"crowd bridging mined {int_count}/{min_interactions_req}+ stance interactions"
                )
            routing_reason = "Primary Track selected: " + " and ".join(reasons) + "."
        else:
            track_used = "cold_start_backup"
            routing_reason = (
                f"Cold-start backup triggered: web domains ({dom_count}/{min_domains_req} >= {min_sim_req:.2f}) "
                f"and crowd interactions ({int_count}/{min_interactions_req}) below sufficiency gate."
            )

    evidence_layer = _format_evidence_layer(evidence_packet)
    if evidence_layer is not None:
        logger.info(
            "Evidence retrieval finished in %sms (fact_checks=%d, articles=%d, similar=%d)",
            evidence_layer["retrieval_time_ms"],
            len(evidence_layer["fact_checks"]),
            len(evidence_layer["corroborating_articles"]),
            len(evidence_layer["similar_past_claims"]),
        )

    web_grounding_dict = (
        web_result.to_dict()
        if web_result is not None and hasattr(web_result, "to_dict")
        else (web_result if isinstance(web_result, dict) else None)
    )
    bridging_dict = (
        bridging_result.to_dict()
        if bridging_result is not None and hasattr(bridging_result, "to_dict")
        else (bridging_result if isinstance(bridging_result, dict) else None)
    )

    # Layer 3 — LLM Judge (supports both Track 1 & Track 2)
    llm_judge_layer = None
    if not payload.skip_llm_judge and is_judge_available():
        try:
            llm_judge_layer = judge_headline(
                text=text,
                bert_prediction=label,
                bert_confidence=confidence,
                model_key=model_key,
                evidence=evidence_packet,
                scraped_evidence=web_grounding_dict,
                bridging_consensus=bridging_dict,
                track_used=track_used,
            )
        except Exception as e:
            logger.warning(f"LLM judge failed: {e}")

    # Synthesize final top-level verdict (LLM judge or deterministic Track 1/2 fallback)
    fallback_verdict, fallback_confidence, fallback_grade, fallback_rec = _compute_verify_fallback(
        label,
        confidence,
        evidence_layer,
        web_grounding=web_grounding_dict,
        bridging_consensus=bridging_dict,
    )

    if llm_judge_layer:
        judge_errored = bool((llm_judge_layer.get("_meta") or {}).get("error"))
        raw_verdict = str(llm_judge_layer.get("final_verdict") or "").strip()
        final_verdict = (
            fallback_verdict
            if (judge_errored or not raw_verdict)
            else raw_verdict
        )
        raw_conf = llm_judge_layer.get("confidence")
        if not judge_errored and isinstance(raw_conf, (int, float)) and (
            float(raw_conf) > 0.0 or final_verdict.upper() in {"UNVERIFIABLE", "INSUFFICIENT EVIDENCE"}
        ):
            final_confidence = round(max(0.0, min(1.0, float(raw_conf))), 4)
        else:
            final_confidence = fallback_confidence
        raw_grade = str(llm_judge_layer.get("credibility_grade") or "").strip().upper()
        credibility_grade = (
            fallback_grade
            if (judge_errored or raw_grade not in {"A", "B", "C", "D", "F"})
            else raw_grade
        )
        recommendation = (
            fallback_rec
            if judge_errored
            else str(llm_judge_layer.get("recommendation") or fallback_rec)
        )
        community_note = llm_judge_layer.get("community_note") or build_deterministic_community_note(
            verdict=final_verdict,
            bert_prediction=label,
            bert_confidence=confidence,
            evidence=evidence_packet,
            scraped_evidence=web_grounding_dict,
            bridging_consensus=bridging_dict,
        )
    else:
        final_verdict = fallback_verdict
        final_confidence = fallback_confidence
        credibility_grade = fallback_grade
        recommendation = fallback_rec
        community_note = build_deterministic_community_note(
            verdict=final_verdict,
            bert_prediction=label,
            bert_confidence=confidence,
            evidence=evidence_packet,
            scraped_evidence=web_grounding_dict,
            bridging_consensus=bridging_dict,
        )

    # Closed-loop ClaimVectorStore persistence when Groq didn't already persist
    if llm_judge_layer is None and final_verdict.strip().upper() in {"VERIFIED REAL", "VERIFIED FAKE"}:
        try:
            store = _get_claim_store()
            if store is not None:
                store.add_claim(text, final_verdict.strip().upper())
        except Exception as store_exc:
            logger.warning("Failed to persist verified claim to ClaimVectorStore: %s", store_exc)

    total_elapsed_ms = round((time.perf_counter() - total_t0) * 1000, 2)

    return {
        "text": text,
        "model_key": model_key,
        "track_used": track_used,
        "routing_reason": routing_reason,
        "layers": {
            "style_classifier": style_classifier_layer,
            "evidence_retrieval": evidence_layer,
            "llm_judge": llm_judge_layer,
        },
        "web_grounding": web_grounding_dict,
        "bridging_consensus": bridging_dict,
        "community_note": community_note,
        "final_verdict": final_verdict,
        "final_confidence": final_confidence,
        "credibility_grade": credibility_grade,
        "recommendation": recommendation,
        "total_elapsed_ms": total_elapsed_ms,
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


# ─── Bot Webhooks ────────────────────────────────────────────────────────────

from bots.whatsapp_bot import whatsapp_router

app.include_router(whatsapp_router)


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
    port = int(os.environ.get("PORT") or CFG.get("demo", {}).get("server_port", 7860))
    print(f"\n=======================================================")
    print(f">> Launching FraudSpotter FastAPI Server on http://localhost:{port}")
    print(f"=======================================================\n")
    uvicorn.run("app.api_server:app", host="0.0.0.0", port=port, reload=False)
