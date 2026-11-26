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
        raw_content = chat_completion.choices[0].message.content.strip()

        # Parse JSON response — strip thinking blocks and markdown code fences
        json_str = raw_content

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

        analysis = json.loads(json_str)

        # Add metadata
        analysis["_meta"] = {
            "groq_model": groq_model,
            "latency_ms": round(elapsed_ms, 1),
            "tokens_used": getattr(chat_completion.usage, "total_tokens", 0),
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

