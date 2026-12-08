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
from typing import Optional, Dict, Any, List
from urllib.parse import urlparse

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


JUDGE_SYSTEM_PROMPT = """You are an expert fact-checking judge. You receive up to five inputs:
1. A news headline or claim
2. A style analysis score from a fine-tuned BERT model (indicates writing style: sensational vs. formal)
3. Retrieved evidence: existing fact-checks from Snopes/PolitiFact/AFP, corroborating news articles, and similar past claims
4. Live scraped web passages ranked by dense semantic similarity (when available on Track 1)
5. X-Style Biased Matrix Factorization (BMF) crowd bridging consensus metrics: bridging intercept i_n, polarity factor f_n, and cross_partisan_agreement (when available on Track 1)

Your job is to REASON over the evidence and produce a final verdict. The BERT style score is just one signal — a headline can be written formally yet be false, or be sensational yet be true.

CRITICAL RULES:
- Ground every factual statement strictly in the provided Top-5 scraped passages and/or retrieved fact-check/news evidence — NEVER hallucinate unsupported facts or URLs.
- When Track 1 BMF bridging consensus is provided, weigh bridging_score (i_n) and cross_partisan_agreement explicitly in your reasoning (high |i_n| with cross_partisan_agreement=true indicates broad cross-faction agreement; low |i_n| with high |f_n| indicates echo-chamber polarization).
- If existing fact-checks were found, weight them heavily — professional fact-checkers have already verified the claim.
- If no external web passages or fact-checks are found (cold-start), do NOT invent fake citations, but DO weigh the headline's linguistic credibility/manipulation signals alongside the BERT style score to distinguish obvious sensational clickbait/conspiracy hoaxes (`LIKELY FAKE`) or credible wire-style reporting (`LIKELY REAL`) from genuinely ambiguous claims (`UNVERIFIABLE`), and set `confidence` proportionally (0.55-0.80 for style-backed `LIKELY` verdicts, lower only when genuinely ambiguous).
- Always cite your reasoning and generate a neutral, reader-friendly Automated Community Note.

Respond ONLY with valid JSON (no markdown, no code fences):
{
  "final_verdict": "VERIFIED REAL" or "VERIFIED FAKE" or "LIKELY REAL" or "LIKELY FAKE" or "UNVERIFIABLE" or "INSUFFICIENT EVIDENCE",
  "confidence": 0.0 to 1.0,
  "verdict_reasoning": "2-4 sentences explaining the verdict with citations to evidence sources and BMF bridging consensus if present",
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
  "community_note": {
    "shown": true,
    "title": "Readers added context they thought people might want to know",
    "body": "Neutral 2-3 sentence summary explaining what is true/false based strictly on cited sources.",
    "citations": [{"domain": "example.com", "url": "https://example.com/..."}],
    "status": "BRIDGING_CONSENSUS" or "EVIDENCE_GROUNDED" or "COLD_START_ADVISORY"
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


def _to_plain_dict(obj: Any) -> Dict[str, Any]:
    """Convert a dataclass/object with to_dict() or dict into a plain dict."""
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return obj.to_dict()
    return {}


def _extract_domain_from_url(url: str) -> str:
    """Extract a clean host label from a URL."""
    try:
        host = urlparse(url).netloc.lower().strip()
        if host.startswith("www."):
            host = host[4:]
        return host or "source"
    except Exception:
        return "source"


def _collect_source_citations(
    evidence: Optional[EvidencePacket] = None,
    scraped_evidence: Optional[Any] = None,
    max_citations: int = 5,
) -> List[Dict[str, str]]:
    """Gather deduplicated citation dicts {domain, url} strictly from retrieved sources."""
    citations: List[Dict[str, str]] = []
    seen_urls = set()

    scraped_dict = _to_plain_dict(scraped_evidence)
    for passage in scraped_dict.get("passages") or []:
        if not isinstance(passage, dict):
            continue
        url = str(passage.get("url") or "").strip()
        if not url or url in seen_urls:
            continue
        domain = str(passage.get("domain") or _extract_domain_from_url(url)).strip()
        seen_urls.add(url)
        citations.append({"domain": domain, "url": url})
        if len(citations) >= max_citations:
            return citations

    if evidence is not None:
        for fc in evidence.fact_checks:
            url = str(fc.url or "").strip()
            if not url or url in seen_urls:
                continue
            domain = str(fc.publisher or _extract_domain_from_url(url)).strip()
            seen_urls.add(url)
            citations.append({"domain": domain, "url": url})
            if len(citations) >= max_citations:
                return citations

        for art in evidence.corroborating_articles:
            url = str(art.url or "").strip()
            if not url or url in seen_urls:
                continue
            domain = str(art.source or _extract_domain_from_url(url)).strip()
            seen_urls.add(url)
            citations.append({"domain": domain, "url": url})
            if len(citations) >= max_citations:
                return citations

    return citations


def build_deterministic_community_note(
    verdict: str = "UNVERIFIABLE",
    bert_prediction: str = "",
    bert_confidence: float = 0.0,
    evidence: Optional[EvidencePacket] = None,
    scraped_evidence: Optional[Any] = None,
    bridging_consensus: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Construct a schema-compliant Automated Community Note deterministically from
    available scraped passages, BMF bridging scores, and Layer 2 evidence.
    """
    scraped_dict = _to_plain_dict(scraped_evidence)
    bridging_dict = _to_plain_dict(bridging_consensus)
    citations = _collect_source_citations(evidence=evidence, scraped_evidence=scraped_dict)

    passages = scraped_dict.get("passages") or []
    cross_partisan = bool(bridging_dict.get("cross_partisan_agreement", False))
    bridging_score = float(bridging_dict.get("bridging_score", 0.0) or 0.0)
    consensus_status = str(bridging_dict.get("consensus_status") or "INSUFFICIENT_INTERACTIONS")
    interaction_count = int(bridging_dict.get("interaction_count", 0) or 0)

    if cross_partisan:
        status = "BRIDGING_CONSENSUS"
    elif passages or (evidence is not None and (evidence.fact_checks or evidence.corroborating_articles)):
        status = "EVIDENCE_GROUNDED"
    else:
        status = "COLD_START_ADVISORY"

    sentences: List[str] = []
    if cross_partisan:
        direction = "corroborates" if bridging_score > 0 else "refutes"
        sentences.append(
            f"Cross-partisan crowd bridging consensus ({interaction_count} interactions, "
            f"i_n={bridging_score:+.2f}) {direction} this claim ({consensus_status})."
        )
    elif interaction_count > 0:
        sentences.append(
            f"Public discussion ({interaction_count} interactions, i_n={bridging_score:+.2f}) "
            f"did not reach cross-partisan bridging consensus ({consensus_status})."
        )

    if passages:
        top_domains = ", ".join(dict.fromkeys(str(p.get("domain", "")) for p in passages[:3] if p.get("domain")))
        top_sim = float(passages[0].get("similarity", 0.0) or 0.0)
        sentences.append(
            f"Live web grounding retrieved {len(passages)} relevant passage(s) across {top_domains or 'web sources'} "
            f"(top semantic match: {top_sim:.2f})."
        )
    elif evidence is not None and (evidence.fact_checks or evidence.corroborating_articles):
        sentences.append(
            f"Retrieved {len(evidence.fact_checks)} fact-check(s) and "
            f"{len(evidence.corroborating_articles)} news report(s) for context."
        )
    else:
        bert_note = f"{bert_prediction} ({bert_confidence:.0%})" if bert_prediction else "unavailable"
        sentences.append(
            f"Insufficient live web coverage or cross-partisan ratings were available; "
            f"cold-start style assessment ({bert_note}) suggests verifying primary sources before sharing."
        )

    return {
        "shown": True,
        "title": "Readers added context they thought people might want to know",
        "body": " ".join(sentences),
        "citations": citations,
        "status": status,
    }


def _normalize_community_note(
    raw_note: Any,
    verdict: str,
    bert_prediction: str,
    bert_confidence: float,
    evidence: Optional[EvidencePacket],
    scraped_evidence: Optional[Any],
    bridging_consensus: Optional[Any],
) -> Dict[str, Any]:
    """Ensure LLM-emitted community_note adheres to the strict schema and uses real citations."""
    fallback_note = build_deterministic_community_note(
        verdict=verdict,
        bert_prediction=bert_prediction,
        bert_confidence=bert_confidence,
        evidence=evidence,
        scraped_evidence=scraped_evidence,
        bridging_consensus=bridging_consensus,
    )
    if not isinstance(raw_note, dict):
        return fallback_note

    allowed_statuses = {"BRIDGING_CONSENSUS", "EVIDENCE_GROUNDED", "COLD_START_ADVISORY"}
    raw_status = str(raw_note.get("status") or "").strip().upper()
    status = raw_status if raw_status in allowed_statuses else fallback_note["status"]

    title = str(raw_note.get("title") or fallback_note["title"]).strip()
    body = str(raw_note.get("body") or fallback_note["body"]).strip()
    shown = bool(raw_note.get("shown", True))

    # Prefer verified retrieved URLs; keep valid LLM citations only if URL is http(s)
    valid_citations: List[Dict[str, str]] = []
    seen_urls = set()
    for item in raw_note.get("citations") or []:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        if not url.startswith(("http://", "https://")) or url in seen_urls:
            continue
        domain = str(item.get("domain") or _extract_domain_from_url(url)).strip()
        seen_urls.add(url)
        valid_citations.append({"domain": domain, "url": url})

    if not valid_citations:
        valid_citations = fallback_note["citations"]

    return {
        "shown": shown,
        "title": title,
        "body": body,
        "citations": valid_citations[:5],
        "status": status,
    }


def _build_judge_fallback(
    bert_prediction: str,
    bert_confidence: float,
    evidence: Optional[EvidencePacket],
    groq_model: str,
    verdict_reasoning: str,
    error: str,
    latency_ms: Optional[float] = None,
    scraped_evidence: Optional[Any] = None,
    bridging_consensus: Optional[Any] = None,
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
    community_note = build_deterministic_community_note(
        verdict="UNVERIFIABLE",
        bert_prediction=bert_prediction,
        bert_confidence=bert_confidence,
        evidence=evidence,
        scraped_evidence=scraped_evidence,
        bridging_consensus=bridging_consensus,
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
        "community_note": community_note,
        "recommendation": "Manual review recommended before sharing.",
        "credibility_grade": "D",
        "_meta": meta,
    }


def _format_scraped_context(scraped_evidence: Optional[Any]) -> str:
    """Format scraped web evidence for the judge prompt."""
    if scraped_evidence is None:
        return "Live web scraping not executed or no passages available."
    if hasattr(scraped_evidence, "to_llm_context") and callable(scraped_evidence.to_llm_context):
        return scraped_evidence.to_llm_context()
    data = _to_plain_dict(scraped_evidence)
    passages = data.get("passages") or []
    if not passages:
        return f'Live Web Grounding Query: "{data.get("query", "")}"\nNo high-similarity live web passages retrieved.'
    lines = [
        f'Live Web Grounding Query: "{data.get("query", "")}" '
        f'(distinct_domains>={data.get("distinct_domains_count", 0)}, sufficient={data.get("sufficient", False)}):'
    ]
    for idx, p in enumerate(passages, start=1):
        lines.append(
            f"  {idx}. [{p.get('domain', 'web')} | sim={float(p.get('similarity', 0.0)):.3f}] {p.get('title', '')}\n"
            f'     Excerpt: "{p.get("snippet", "")}"\n'
            f"     URL: {p.get('url', '')}"
        )
    return "\n".join(lines)


def _format_bridging_context(bridging_consensus: Optional[Any]) -> str:
    """Format BMF bridging consensus for the judge prompt."""
    if bridging_consensus is None:
        return "Crowd bridging consensus not executed or unavailable."
    if hasattr(bridging_consensus, "to_llm_context") and callable(bridging_consensus.to_llm_context):
        return bridging_consensus.to_llm_context()
    data = _to_plain_dict(bridging_consensus)
    return (
        f"X-Style Biased Matrix Factorization (BMF) Bridging Consensus:\n"
        f"  - Interactions: {data.get('interaction_count', 0)} (unique users: {data.get('unique_users', 0)})\n"
        f"  - Bridging Intercept (i_n): {float(data.get('bridging_score', 0.0)):+.4f}\n"
        f"  - Polarity Factor (f_n): {float(data.get('polarity_factor', 0.0)):+.4f}\n"
        f"  - Cross-Partisan Agreement: {bool(data.get('cross_partisan_agreement', False))}\n"
        f"  - Consensus Status: {data.get('consensus_status', 'INSUFFICIENT_INTERACTIONS')}"
    )


def judge_headline(
    text: str,
    bert_prediction: str = "",
    bert_confidence: float = 0.0,
    model_key: str = "",
    evidence: Optional[EvidencePacket] = None,
    groq_model: Optional[str] = None,
    scraped_evidence: Optional[Any] = None,
    bridging_consensus: Optional[Any] = None,
    track_used: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Evidence-based LLM judge combining BERT style classification with retrieved evidence,
    live scraped web passages, and X-style BMF bridging consensus.

    Args:
        text: The headline or claim to evaluate.
        bert_prediction: Style classifier label ("REAL" or "FAKE").
        bert_confidence: Style classifier confidence score (0-1).
        model_key: Identifier of the BERT/DistilBERT model used.
        evidence: Retrieved EvidencePacket (optional; degrades gracefully if None).
        groq_model: Groq chat model identifier (defaults to GROQ_JUDGE_MODEL or openai/gpt-oss-120b).
        scraped_evidence: Optional WebEvidenceResult or dict from LiveWebScraperService.
        bridging_consensus: Optional BridgingConsensusResult or dict from BridgingService.
        track_used: Optional routing track ("primary_web_bridging" or "cold_start_backup").

    Returns:
        Structured verdict dict matching the judge schema (including `community_note`),
        or None if Groq is unavailable.
    """
    client = _get_client()
    if client is None:
        return None

    groq_model = groq_model or os.environ.get("GROQ_JUDGE_MODEL", "openai/gpt-oss-120b")

    evidence_context = (
        evidence.to_llm_context()
        if evidence is not None
        else "No Layer 2 FactCheck/NewsAPI evidence provided."
    )
    scraped_context = _format_scraped_context(scraped_evidence)
    bridging_context = _format_bridging_context(bridging_consensus)
    bert_display = (
        f"{bert_prediction} (confidence: {bert_confidence:.1%})"
        if bert_prediction
        else f"N/A (confidence: {bert_confidence:.1%})"
    )
    track_label = track_used or (
        "primary_web_bridging"
        if (scraped_evidence is not None or bridging_consensus is not None)
        else "cold_start_backup"
    )

    user_prompt = f"""Evaluate this news headline/claim and produce a cited JSON verdict with an Automated Community Note:

ROUTING TRACK: {track_label}
HEADLINE / CLAIM: "{text}"

BERT STYLE CLASSIFIER: {bert_display}
BERT MODEL USED: {model_key or "unknown"}

LIVE WEB SCRAPED EVIDENCE (TOP-5 PASSAGES):
{scraped_context}

BRIDGING CONSENSUS (X-STYLE BMF):
{bridging_context}

RETRIEVED FACT-CHECK / NEWSAPI / VECTOR STORE EVIDENCE:
{evidence_context}

Provide your strictly evidence-grounded verdict and `community_note` as valid JSON."""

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
            "track_used": track_label,
        }

        verdict = str(judgement.get("final_verdict", "")).strip().upper()
        judgement["community_note"] = _normalize_community_note(
            judgement.get("community_note"),
            verdict=verdict or "UNVERIFIABLE",
            bert_prediction=bert_prediction,
            bert_confidence=bert_confidence,
            evidence=evidence,
            scraped_evidence=scraped_evidence,
            bridging_consensus=bridging_consensus,
        )

        if verdict in {"VERIFIED REAL", "VERIFIED FAKE"}:
            try:
                store = _get_claim_store()
                if store is not None:
                    store.add_claim(text, verdict)
            except Exception as store_exc:
                logger.warning("Failed to persist verified claim to claim store: %s", store_exc)

        logger.info(
            "Groq judge complete in %.0fms (track=%s, model=%s, verdict=%s, tokens=%s)",
            elapsed_ms,
            track_label,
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
            scraped_evidence=scraped_evidence,
            bridging_consensus=bridging_consensus,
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
            scraped_evidence=scraped_evidence,
            bridging_consensus=bridging_consensus,
        )

