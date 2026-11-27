"""
FraudSpotter — Groq LLM Analysis Service (Local Enhancement Layer)
==================================================================
Provides advanced AI-powered analysis of news headlines using Groq's
ultra-fast LLM inference. This augments the existing BERT/DistilBERT
predictions with richer contextual reasoning, source credibility
assessment, and manipulation technique identification.

This module is for LOCAL DEVELOPMENT / DEMO purposes only.
"""

import os
import json
import logging
import re
import time
from typing import Optional, Dict, Any

from src.evidence_service import EvidencePacket, _get_claim_store

logger = logging.getLogger("fraudspotter.groq")

# Lazy-load the Groq client
_groq_client = None


def _get_client():
    """Lazily initialize the Groq client."""
    global _groq_client
    if _groq_client is not None:
        return _groq_client

    api_key = os.environ.get("GROQ_API_KEY", "")
    if not api_key:
        logger.warning("GROQ_API_KEY not set — AI analysis will be unavailable.")
        return None

    try:
        from groq import Groq
        _groq_client = Groq(api_key=api_key)
        logger.info("Groq client initialized successfully.")
        return _groq_client
    except ImportError:
        logger.warning("groq package not installed. Run: pip install groq")
        return None
    except Exception as e:
        logger.error(f"Failed to initialize Groq client: {e}")
        return None


def is_available() -> bool:
    """Check if Groq AI analysis is available."""
    return _get_client() is not None


def is_judge_available() -> bool:
    """Check if the full judge pipeline (Groq + evidence) is available."""
    return is_available()


def _parse_llm_json(raw_content: str) -> Dict[str, Any]:
    """Strip reasoning blocks/code fences and parse the first JSON object."""
    json_str = raw_content.strip()

    # Strip <think>...</think> blocks emitted by reasoning models (e.g. Qwen 3.x)
    json_str = re.sub(r"<think>.*?</think>", "", json_str, flags=re.DOTALL).strip()

    # Remove ```json ... ``` wrapper
    if json_str.startswith("```"):
        lines = json_str.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        json_str = "\n".join(lines).strip()

    # Extract the first JSON object if there's leading/trailing text
    brace_match = re.search(r"\{.*\}", json_str, flags=re.DOTALL)
    if brace_match:
        json_str = brace_match.group(0)

    parsed = json.loads(json_str)
    if not isinstance(parsed, dict):
        raise json.JSONDecodeError("Expected JSON object", json_str, 0)
    return parsed


ANALYSIS_SYSTEM_PROMPT = """You are an expert media analyst and fact-checking specialist. 
Your task is to analyze a news headline/text and provide a structured credibility assessment.

You will also receive the prediction from a fine-tuned BERT/DistilBERT model. Use this as 
additional context but form your OWN independent assessment.

Respond ONLY with valid JSON in this exact structure (no markdown, no code fences):
{
  "ai_verdict": "LIKELY REAL" or "LIKELY FAKE" or "UNCERTAIN",
  "confidence_reasoning": "1-2 sentences explaining your confidence level",
  "manipulation_techniques": ["list of identified manipulation techniques, if any"],
  "credibility_signals": ["list of credibility indicators found, if any"],
  "source_quality": "HIGH" or "MEDIUM" or "LOW" or "UNKNOWN",
  "source_reasoning": "Brief explanation of source quality assessment",
  "fact_check_suggestion": "What would you recommend checking to verify this claim?",
  "risk_summary": "2-3 sentence executive summary of the overall risk assessment",
  "language_tone": "NEUTRAL" or "SENSATIONAL" or "EMOTIONALLY_CHARGED" or "FORMAL" or "CONSPIRATORIAL",
  "key_red_flags": ["specific words or phrases that are red flags, if any"],
  "key_trust_signals": ["specific words or phrases that build trust, if any"]
}"""


JUDGE_SYSTEM_PROMPT = """You are an expert fact-checking judge. You receive three inputs:
1. A news headline or claim
2. A style analysis score from a fine-tuned BERT model (indicates writing style: sensational vs. formal)
3. Retrieved evidence: existing fact-checks from Snopes/PolitiFact/AFP, corroborating news articles, and similar past claims

Your job is to REASON over the evidence and produce a final verdict. The BERT style score is just one signal — a headline can be written formally yet be false, or be sensational yet be true.

CRITICAL RULES:
- If existing fact-checks were found, weight them heavily — professional fact-checkers have already verified the claim.
- If multiple reputable news sources report the same story, it's more likely real.
- If no evidence is found either way, say so honestly — do NOT guess.
- Always cite your reasoning. For each point, say which evidence source supports it.

Respond ONLY with valid JSON (no markdown, no code fences):
{
  "final_verdict": "VERIFIED REAL" or "VERIFIED FAKE" or "LIKELY REAL" or "LIKELY FAKE" or "UNVERIFIABLE" or "INSUFFICIENT EVIDENCE",
  "confidence": 0.0 to 1.0,
  "verdict_reasoning": "2-4 sentences explaining the verdict with citations to evidence sources",
  "evidence_summary": {
    "factchecks_found": 0,
    "factcheck_consensus": "summary of fact-checker ratings or 'None found'",
    "news_sources_reporting": 0,
    "notable_sources": ["list of reputable source names reporting this"],
    "similar_past_claims": "summary or 'None found'"
  },
  "style_analysis": {
    "bert_style_score": "what the BERT model found",
    "language_tone": "NEUTRAL" or "SENSATIONAL" or "EMOTIONALLY_CHARGED" or "FORMAL" or "CONSPIRATORIAL",
    "manipulation_techniques": ["list of identified manipulation techniques, if any"],
    "key_red_flags": ["specific words or phrases that are red flags"],
    "key_trust_signals": ["specific words or phrases that build trust"]
  },
  "recommendation": "What should the reader do? (e.g. 'Trust with normal caution', 'Verify before sharing', 'Do not share — debunked by multiple fact-checkers')",
  "credibility_grade": "A" or "B" or "C" or "D" or "F"
}"""


def analyze_headline(
    text: str,
    model_prediction: str = "",
    model_confidence: float = 0.0,
    model_key: str = "",
    groq_model: str = "openai/gpt-oss-20b",
) -> Optional[Dict[str, Any]]:
    """
    Run enhanced AI analysis on a headline using Groq LLM.

    Args:
        text: The headline/article text to analyze.
        model_prediction: The BERT/DistilBERT prediction label ("REAL" or "FAKE").
        model_confidence: The model's confidence score (0-1).
        model_key: Which model was used (e.g., "distilbert_kaggle").
        groq_model: Which Groq model to use for analysis.

    Returns:
        Dict with structured analysis, or None if unavailable.
    """
    client = _get_client()
    if client is None:
        return None

    user_prompt = f"""Analyze this news text for credibility and disinformation signals:

TEXT: "{text}"

BERT MODEL PREDICTION: {model_prediction} (confidence: {model_confidence:.1%})
MODEL USED: {model_key}

Provide your independent expert assessment as JSON."""

    raw_content = ""
    elapsed_ms = 0.0
    try:
        t0 = time.perf_counter()

        chat_completion = client.chat.completions.create(
            messages=[
                {"role": "system", "content": ANALYSIS_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            model=groq_model,
            temperature=0.3,
            max_tokens=1024,
            top_p=0.9,
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000
        raw_content = (chat_completion.choices[0].message.content or "").strip()
        analysis = _parse_llm_json(raw_content)

        # Add metadata
        analysis["_meta"] = {
            "groq_model": groq_model,
            "latency_ms": round(elapsed_ms, 1),
            "tokens_used": getattr(chat_completion.usage, "total_tokens", 0) or 0,
        }

        logger.info(
            f"Groq analysis complete in {elapsed_ms:.0f}ms "
            f"(model={groq_model}, tokens={analysis['_meta']['tokens_used']})"
        )
        return analysis

    except json.JSONDecodeError as e:
        logger.warning(f"Groq response was not valid JSON: {e}")
        # Return a minimal fallback
        return {
            "ai_verdict": "UNCERTAIN",
            "confidence_reasoning": "AI analysis response could not be parsed.",
            "manipulation_techniques": [],
            "credibility_signals": [],
            "source_quality": "UNKNOWN",
            "source_reasoning": "",
            "fact_check_suggestion": "Manual review recommended.",
            "risk_summary": raw_content[:300] if raw_content else "Analysis unavailable.",
            "language_tone": "UNKNOWN",
            "key_red_flags": [],
            "key_trust_signals": [],
            "_meta": {"groq_model": groq_model, "latency_ms": round(elapsed_ms, 1), "error": str(e)},
        }
    except Exception as e:
        logger.error(f"Groq analysis failed: {e}")
        return {
            "ai_verdict": "UNCERTAIN",
            "confidence_reasoning": f"AI analysis encountered an error: {str(e)[:200]}",
            "manipulation_techniques": [],
            "credibility_signals": [],
            "source_quality": "UNKNOWN",
            "source_reasoning": "",
            "fact_check_suggestion": "Manual review recommended.",
            "risk_summary": "AI analysis could not be completed. Please try again.",
            "language_tone": "UNKNOWN",
            "key_red_flags": [],
            "key_trust_signals": [],
            "_meta": {"groq_model": groq_model, "error": str(e)[:200]},
        }


def _build_judge_fallback(
    bert_prediction: str,
    bert_confidence: float,
    evidence: Optional[EvidencePacket],
    groq_model: str,
    verdict_reasoning: str,
    error: str,
    latency_ms: Optional[float] = None,
) -> Dict[str, Any]:
    """Construct a schema-compliant fallback response when judge inference fails."""
    factchecks_found = len(evidence.fact_checks) if evidence is not None else 0
    news_sources_reporting = evidence.source_count if evidence is not None else 0
    notable_sources = (
        sorted({art.source for art in evidence.corroborating_articles if art.source})
        if evidence is not None
        else []
    )
    meta: Dict[str, Any] = {
        "groq_model": groq_model,
        "tokens_used": 0,
        "error": error[:200],
    }
    if latency_ms is not None:
        meta["latency_ms"] = round(latency_ms, 1)

    bert_summary = (
        f"{bert_prediction} ({bert_confidence:.1%})"
        if bert_prediction
        else "Unavailable"
    )

    return {
        "final_verdict": "UNVERIFIABLE",
        "confidence": 0.0,
        "verdict_reasoning": verdict_reasoning,
        "evidence_summary": {
            "factchecks_found": factchecks_found,
            "factcheck_consensus": "None found" if factchecks_found == 0 else "See retrieved fact-checks",
            "news_sources_reporting": news_sources_reporting,
            "notable_sources": notable_sources,
            "similar_past_claims": (
                "None found"
                if evidence is None or not evidence.similar_past_claims
                else f"{len(evidence.similar_past_claims)} similar claim(s) retrieved"
            ),
        },
        "style_analysis": {
            "bert_style_score": bert_summary,
            "language_tone": "UNKNOWN",
            "manipulation_techniques": [],
            "key_red_flags": [],
            "key_trust_signals": [],
        },
        "recommendation": "Manual review recommended before sharing.",
        "credibility_grade": "D",
        "_meta": meta,
    }


def judge_headline(
    text: str,
    bert_prediction: str = "",
    bert_confidence: float = 0.0,
    model_key: str = "",
    evidence: Optional[EvidencePacket] = None,
    groq_model: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Evidence-based LLM judge combining BERT style classification with retrieved evidence.

    Args:
        text: The headline or claim to evaluate.
        bert_prediction: Style classifier label ("REAL" or "FAKE").
        bert_confidence: Style classifier confidence score (0-1).
        model_key: Identifier of the BERT/DistilBERT model used.
        evidence: Retrieved EvidencePacket (optional; degrades gracefully if None).
        groq_model: Groq chat model identifier (defaults to GROQ_JUDGE_MODEL or openai/gpt-oss-120b).

    Returns:
        Structured verdict dict matching the judge schema, or None if Groq is unavailable.
    """
    client = _get_client()
    if client is None:
        return None

    groq_model = groq_model or os.environ.get("GROQ_JUDGE_MODEL", "openai/gpt-oss-120b")

    evidence_context = (
        evidence.to_llm_context()
        if evidence is not None
        else "No external evidence provided."
    )
    bert_display = (
        f"{bert_prediction} (confidence: {bert_confidence:.1%})"
        if bert_prediction
        else f"N/A (confidence: {bert_confidence:.1%})"
    )

    user_prompt = f"""Evaluate this news headline/claim and produce a cited JSON verdict:

HEADLINE / CLAIM: "{text}"

BERT STYLE CLASSIFIER: {bert_display}
BERT MODEL USED: {model_key or "unknown"}

RETRIEVED EVIDENCE:
{evidence_context}

Provide your evidence-based verdict as valid JSON."""

    raw_content = ""
    elapsed_ms = 0.0
    try:
        t0 = time.perf_counter()

        chat_completion = client.chat.completions.create(
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            model=groq_model,
            temperature=0.2,
            max_tokens=1500,
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000
        raw_content = (chat_completion.choices[0].message.content or "").strip()
        judgement = _parse_llm_json(raw_content)

        tokens_used = getattr(chat_completion.usage, "total_tokens", 0) or 0
        judgement["_meta"] = {
            "groq_model": groq_model,
            "latency_ms": round(elapsed_ms, 1),
            "tokens_used": tokens_used,
        }

        verdict = str(judgement.get("final_verdict", "")).strip().upper()
        if verdict in {"VERIFIED REAL", "VERIFIED FAKE"}:
            try:
                store = _get_claim_store()
                if store is not None:
                    store.add_claim(text, verdict)
            except Exception as store_exc:
                logger.warning("Failed to persist verified claim to claim store: %s", store_exc)

        logger.info(
            "Groq judge complete in %.0fms (model=%s, verdict=%s, tokens=%s)",
            elapsed_ms,
            groq_model,
            judgement.get("final_verdict", "UNKNOWN"),
            tokens_used,
        )
        return judgement

    except json.JSONDecodeError as e:
        logger.warning("Groq judge response was not valid JSON: %s", e)
        reasoning = (
            raw_content[:300]
            if raw_content
            else "Judge response could not be parsed as valid JSON."
        )
        return _build_judge_fallback(
            bert_prediction=bert_prediction,
            bert_confidence=bert_confidence,
            evidence=evidence,
            groq_model=groq_model,
            verdict_reasoning=reasoning,
            error=str(e),
            latency_ms=elapsed_ms,
        )
    except Exception as e:
        logger.error("Groq judge failed: %s", e)
        return _build_judge_fallback(
            bert_prediction=bert_prediction,
            bert_confidence=bert_confidence,
            evidence=evidence,
            groq_model=groq_model,
            verdict_reasoning=f"Judge evaluation encountered an error: {str(e)[:200]}",
            error=str(e),
        )

