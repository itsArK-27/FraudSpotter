"""
FraudSpotter WhatsApp Bot (via Twilio)
=======================================
Webhook router for Twilio WhatsApp Sandbox / Business API.
Users send a WhatsApp message -> Twilio webhook -> FastAPI endpoint -> TwiML reply.

Routes:
  - GET  /api/whatsapp/status
  - POST /api/whatsapp/webhook
"""

import base64
import hashlib
import hmac
import html
import logging
import os
from typing import Any, Dict, List
from urllib.parse import urlsplit, urlunsplit

from fastapi import APIRouter, Form, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

logger = logging.getLogger("fraudspotter.whatsapp")

whatsapp_router = APIRouter(prefix="/api/whatsapp", tags=["whatsapp"])

DEFAULT_MODEL_KEY = "distilbert_kaggle"
MIN_HEADLINE_LENGTH = 10
MAX_WHATSAPP_CHARS = 1580

MODEL_DISPLAY_NAMES = {
    "distilbert_kaggle": "DistilBERT (Kaggle)",
    "bert_kaggle": "BERT-Base (Kaggle)",
    "distilbert_liar": "DistilBERT (LIAR)",
    "bert_liar": "BERT-Base (LIAR)",
}


def _get_twilio_auth_token() -> str:
    """Return configured TWILIO_AUTH_TOKEN or empty string when unset."""
    return os.environ.get("TWILIO_AUTH_TOKEN", "").strip()


def _candidate_request_urls(request: Request) -> List[str]:
    """Build candidate URLs for Twilio signature validation (handles reverse proxies)."""
    primary = str(request.url)
    urls = [primary]

    fwd_proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip()
    fwd_host = request.headers.get("x-forwarded-host", "").split(",")[0].strip()
    if fwd_proto or fwd_host:
        parts = urlsplit(primary)
        scheme = fwd_proto or parts.scheme
        netloc = fwd_host or parts.netloc
        forwarded = urlunsplit((scheme, netloc, parts.path, parts.query, parts.fragment))
        if forwarded not in urls:
            urls.append(forwarded)

    return urls


def _hmac_twilio_validate(
    auth_token: str,
    url: str,
    params: Dict[str, str],
    signature: str,
) -> bool:
    """Pure-Python fallback implementing Twilio's HMAC-SHA1 signature check."""
    payload = url + "".join(f"{k}{params[k]}" for k in sorted(params.keys()))
    digest = hmac.new(
        auth_token.encode("utf-8"),
        payload.encode("utf-8"),
        hashlib.sha1,
    ).digest()
    expected = base64.b64encode(digest).decode("utf-8")
    return hmac.compare_digest(expected, signature)


def _validate_twilio_signature(
    request: Request,
    params: Dict[str, str],
    auth_token: str,
) -> bool:
    """Validate X-Twilio-Signature using twilio.request_validator.RequestValidator."""
    signature = request.headers.get("X-Twilio-Signature", "").strip()
    if not signature:
        return False

    candidate_urls = _candidate_request_urls(request)

    try:
        from twilio.request_validator import RequestValidator

        validator = RequestValidator(auth_token)
        return any(validator.validate(url, params, signature) for url in candidate_urls)
    except ImportError:
        logger.debug("twilio package not installed; using HMAC-SHA1 signature validator fallback.")
        return any(
            _hmac_twilio_validate(auth_token, url, params, signature)
            for url in candidate_urls
        )


def _build_twiml_response(message_text: str) -> Response:
    """Serialize reply text into TwiML XML using Twilio SDK or XML-escaped fallback."""
    if len(message_text) > MAX_WHATSAPP_CHARS:
        message_text = message_text[: MAX_WHATSAPP_CHARS - 3].rstrip() + "..."

    try:
        from twilio.twiml.messaging_response import MessagingResponse

        twiml = MessagingResponse()
        twiml.message(message_text)
        xml_body = str(twiml)
    except ImportError:
        escaped = html.escape(message_text, quote=False)
        xml_body = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            f"<Response><Message>{escaped}</Message></Response>"
        )

    return Response(content=xml_body, media_type="application/xml")


def _truncate(text: str, limit: int = 80) -> str:
    """Truncate text cleanly to a maximum length."""
    cleaned = " ".join(text.split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3].rstrip() + "..."


def _verdict_emoji(verdict: str) -> str:
    """Return status emoji matching a classifier or judge verdict."""
    norm = (verdict or "").strip().upper()
    if "REAL" in norm:
        return "✅"
    if "FAKE" in norm:
        return "🚨"
    return "⚠️"


def _format_help_message() -> str:
    """Return WhatsApp-formatted usage guidance for short or empty messages."""
    return (
        "👋 *Welcome to FraudSpotter!*\n\n"
        f"Please send a longer news headline _(at least {MIN_HEADLINE_LENGTH} characters)_ to analyze.\n\n"
        "🔍 *Quick Scan:* Send any headline directly\n"
        "📋 *Deep Verify:* Send `verify <headline>` for 3-layer web evidence & AI judge analysis\n\n"
        "_Example:_ `verify NASA confirms water found on Mars`"
    )


def _format_quick_scan_reply(result: Dict[str, Any]) -> str:
    """Format a quick-scan prediction result using WhatsApp markdown."""
    headline = _truncate(str(result.get("text", "")), 80)
    label = str(result.get("label", "UNKNOWN")).upper()
    confidence_pct = float(result.get("confidence_pct", 0.0))
    model_key = str(result.get("model_key", DEFAULT_MODEL_KEY))
    model_name = MODEL_DISPLAY_NAMES.get(model_key, model_key)
    elapsed_ms = float(result.get("elapsed_ms", 0.0))
    emoji = _verdict_emoji(label)

    lines = [
        "🔍 *FraudSpotter Quick Scan*",
        "",
        f'📰 "{headline}"',
        "",
        f"*Verdict:* {emoji} *{label}* ({confidence_pct:.1f}%)",
        f"*Model:* {model_name}",
        f"*Speed:* {elapsed_ms:.1f}ms",
        "",
        "_💡 For deep verification with web evidence & AI judge, send:_",
        "`verify <headline>`",
    ]
    return "\n".join(lines)


def _format_deep_verify_reply(result: Dict[str, Any]) -> str:
    """Format a 3-layer verification result using WhatsApp markdown."""
    headline = _truncate(str(result.get("text", "")), 90)
    layers = result.get("layers") or {}
    style_layer = layers.get("style_classifier") or {}
    evidence_layer = layers.get("evidence_retrieval")
    judge_layer = layers.get("llm_judge")

    bert_label = str(style_layer.get("label", "UNKNOWN")).upper()
    bert_conf_pct = float(style_layer.get("confidence_pct", 0.0))
    bert_emoji = _verdict_emoji(bert_label)

    top_predictors = style_layer.get("top_predictors") or []
    signal_parts = []
    for pred in top_predictors[:4]:
        tok = str(pred.get("token", "")).strip()
        direction = str(pred.get("direction", "")).upper()
        if tok:
            tag = "trust" if direction == "REAL" else "red flag"
            signal_parts.append(f'"{tok}" ({tag})')

    lines = [
        "🔍 *FraudSpotter Deep Verification*",
        "",
        f'📰 *Headline:* "{headline}"',
        "",
        "*── Layer 1: Style Analysis ──*",
        f"BERT Verdict: {bert_emoji} *{bert_label}* ({bert_conf_pct:.1f}%)",
    ]
    if signal_parts:
        lines.append(f"_Key signals:_ {', '.join(signal_parts)}")

    lines.append("")
    lines.append("*── Layer 2: Evidence ──*")
    if evidence_layer is None:
        lines.append("_⏭️ Evidence Retrieval: Skipped (service unavailable)_")
    else:
        fact_checks = evidence_layer.get("fact_checks") or []
        articles = evidence_layer.get("corroborating_articles") or []
        similar = evidence_layer.get("similar_past_claims") or []
        source_count = int(evidence_layer.get("source_count", 0))

        if not fact_checks and not articles and not similar:
            lines.append("_No external fact-checks or corroborating news articles found._")
        else:
            if fact_checks:
                lines.append(f"📋 Fact-checks found: *{len(fact_checks)}*")
                for fc in fact_checks[:2]:
                    pub = fc.get("publisher", "Fact-Checker")
                    rating = fc.get("rating", "Reviewed")
                    lines.append(f'  • *{pub}:* "{rating}"')
            if articles:
                sources = []
                for art in articles:
                    src = art.get("source")
                    if src and src not in sources:
                        sources.append(src)
                src_label = ", ".join(sources[:4])
                count_display = source_count or len(sources)
                suffix = f" ({src_label})" if src_label else ""
                lines.append(f"📰 News sources reporting: *{count_display}*{suffix}")
            if similar:
                lines.append(f"🗂️ Similar past claims matched: *{len(similar)}*")

    final_verdict = str(result.get("final_verdict", "UNVERIFIABLE"))
    final_confidence = float(result.get("final_confidence", 0.0))
    credibility_grade = str(result.get("credibility_grade", "C"))
    recommendation = str(result.get("recommendation", "Verify before sharing."))
    total_elapsed_ms = float(result.get("total_elapsed_ms", 0.0))
    final_emoji = _verdict_emoji(final_verdict)

    lines.append("")
    lines.append("*── Layer 3: AI Judge Verdict ──*")
    if judge_layer is None:
        lines.append("_⏭️ AI Judge: Skipped (service unavailable)_")
    lines.append(
        f"{final_emoji} *{final_verdict}* (Grade: *{credibility_grade}*, {final_confidence:.0%})"
    )
    if judge_layer and judge_layer.get("verdict_reasoning"):
        reasoning = _truncate(str(judge_layer["verdict_reasoning"]), 240)
        lines.append(f"_{reasoning}_")

    lines.append("")
    lines.append(f"📌 *Recommendation:* {recommendation}")
    lines.append(f"_⏱️ Total time: {total_elapsed_ms:.0f}ms_")
    return "\n".join(lines)


def _run_quick_scan(text: str) -> Dict[str, Any]:
    """Run quick scan directly via internal FastAPI handler (no self-HTTP call)."""
    from app import api_server

    payload = api_server.PredictionRequest(text=text, model_key=DEFAULT_MODEL_KEY)
    return api_server.predict_headline(payload)


def _run_deep_verify(text: str) -> Dict[str, Any]:
    """Run full 3-layer verification directly via internal handler (no self-HTTP call)."""
    from app import api_server

    payload = api_server.VerifyRequest(text=text, model_key=DEFAULT_MODEL_KEY)
    return api_server.verify_headline(payload)


@whatsapp_router.get("/status")
def whatsapp_status() -> Dict[str, Any]:
    """Report WhatsApp webhook readiness and Twilio signature validation state."""
    return {
        "status": "active",
        "provider": "twilio",
        "signature_validation": bool(_get_twilio_auth_token()),
    }


@whatsapp_router.post("/webhook")
async def whatsapp_webhook(
    request: Request,
    Body: str = Form(""),
    From: str = Form(""),
    To: str = Form(""),
) -> Response:
    """Receive incoming Twilio WhatsApp messages and reply with TwiML XML."""
    form_data = await request.form()
    params = {str(k): str(v) for k, v in form_data.items()}

    auth_token = _get_twilio_auth_token()
    if auth_token:
        if not _validate_twilio_signature(request, params, auth_token):
            logger.warning(
                "Rejected WhatsApp webhook request due to invalid Twilio signature (From=%s).",
                From or params.get("From", "unknown"),
            )
            raise HTTPException(status_code=403, detail="Invalid Twilio signature.")

    raw_body = (Body or params.get("Body", "")).strip()
    sender = From or params.get("From", "unknown")
    recipient = To or params.get("To", "")
    logger.info(
        "Received WhatsApp message from=%s to=%s length=%d",
        sender,
        recipient,
        len(raw_body),
    )

    if not raw_body:
        return _build_twiml_response(_format_help_message())

    lowered = raw_body.lower()
    if lowered == "verify":
        return _build_twiml_response(_format_help_message())

    try:
        if lowered.startswith("verify "):
            headline = raw_body[7:].strip()
            if len(headline) < MIN_HEADLINE_LENGTH:
                return _build_twiml_response(_format_help_message())
            result = await run_in_threadpool(_run_deep_verify, headline)
            reply_text = _format_deep_verify_reply(result)
        else:
            if len(raw_body) < MIN_HEADLINE_LENGTH:
                return _build_twiml_response(_format_help_message())
            result = await run_in_threadpool(_run_quick_scan, raw_body)
            reply_text = _format_quick_scan_reply(result)
    except Exception as exc:
        logger.exception("WhatsApp webhook processing error: %s", exc)
        reply_text = (
            "⚠️ *FraudSpotter* encountered an error processing your request. "
            "Please try again in a moment."
        )

    return _build_twiml_response(reply_text)
