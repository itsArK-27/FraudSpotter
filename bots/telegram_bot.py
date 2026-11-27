"""
FraudSpotter Telegram Bot
==========================
Users send a headline -> bot calls the FraudSpotter FastAPI backend -> returns formatted verdict.

Setup:
  1. Talk to @BotFather on Telegram, create a bot, get the token
  2. Set TELEGRAM_BOT_TOKEN in .env
  3. Ensure the FraudSpotter API server is running (default: http://localhost:7860)
  4. Run: python bots/telegram_bot.py

Dependencies:
  pip install python-telegram-bot>=21.0 aiohttp>=3.9.0
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import aiohttp

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load .env if python-dotenv is installed
try:
    from dotenv import load_dotenv

    load_dotenv(str(PROJECT_ROOT / ".env"))
except ImportError:
    pass

# Guard python-telegram-bot imports so formatting helpers and unit tests remain
# importable even when python-telegram-bot is not installed in the test env.
try:
    from telegram import Update
    from telegram.constants import ChatAction
    from telegram.ext import (
        Application,
        CommandHandler,
        ContextTypes,
        MessageHandler,
        filters,
    )

    _TELEGRAM_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised when PTB is absent
    Update = Any  # type: ignore[assignment,misc]
    ChatAction = None  # type: ignore[assignment]
    Application = None  # type: ignore[assignment]
    CommandHandler = None  # type: ignore[assignment]
    MessageHandler = None  # type: ignore[assignment]
    filters = None  # type: ignore[assignment]

    class _FallbackContextTypes:
        DEFAULT_TYPE = Any

    ContextTypes = _FallbackContextTypes  # type: ignore[assignment,misc]
    _TELEGRAM_AVAILABLE = False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("fraudspotter.telegram")

# ─── Configuration & Constants ───────────────────────────────────────────────

DEFAULT_API_BASE_URL = "http://localhost:7860"
API_BASE_URL = (
    os.environ.get("FRAUDSPOTTER_API_URL", DEFAULT_API_BASE_URL).strip().rstrip("/")
    or DEFAULT_API_BASE_URL
)
DEFAULT_MODEL_KEY = "distilbert_kaggle"
MIN_HEADLINE_LENGTH = 10
MAX_TELEGRAM_MESSAGE_LENGTH = 4096
PREDICT_TIMEOUT_SECONDS = 15.0
VERIFY_TIMEOUT_SECONDS = 45.0

MODEL_DISPLAY_NAMES: Dict[str, str] = {
    "distilbert_kaggle": "DistilBERT (Kaggle)",
    "bert_kaggle": "BERT-Base (Kaggle)",
    "distilbert_liar": "DistilBERT (LIAR)",
    "bert_liar": "BERT-Base (LIAR)",
}

WELCOME_MESSAGE = (
    "👋 Welcome to FraudSpotter!\n\n"
    "Send me any news headline and I'll verify it for you.\n\n"
    "🔍 Quick Scan: Just send the headline text\n"
    "📋 Deep Verify: Send /verify followed by the headline\n\n"
    "Example: /verify NASA confirms water found on Mars"
)

HELP_MESSAGE = (
    f"{WELCOME_MESSAGE}\n\n"
    "── How Deep Verification Works ──\n"
    "1️⃣ Layer 1 (Style Analysis): Fine-tuned DistilBERT/BERT classifies writing style "
    "and highlights key trust signals & red flags.\n"
    "2️⃣ Layer 2 (Evidence Retrieval): Searches Google Fact Check, NewsAPI, and past "
    "verified claims for corroboration.\n"
    "3️⃣ Layer 3 (AI Judge): Reasons over the style score and retrieved evidence to "
    "produce a final verdict, credibility grade (A–F), and recommendation.\n\n"
    "Commands:\n"
    "• /start — Welcome message\n"
    "• /help — Detailed guide\n"
    "• /verify <headline> — Full 3-layer verification\n"
    "• <any text> — Fast BERT quick scan"
)


# ─── Custom Exceptions ───────────────────────────────────────────────────────

class ApiConnectionError(Exception):
    """Raised when the FraudSpotter backend cannot be reached or times out."""


class ApiHttpError(Exception):
    """Raised when the FraudSpotter backend returns a non-success HTTP status or bad payload."""

    def __init__(self, status: int, detail: str = "") -> None:
        self.status = status
        self.detail = detail
        super().__init__(f"HTTP {status}: {detail}" if detail else f"HTTP {status}")


# ─── Formatting & Utility Helpers ────────────────────────────────────────────

def _truncate(text: str, max_chars: int) -> str:
    """Collapse excessive whitespace and truncate to max_chars with ellipsis."""
    normalized = " ".join((text or "").split())
    if len(normalized) <= max_chars:
        return normalized
    if max_chars <= 3:
        return normalized[:max_chars]
    return normalized[: max_chars - 3].rstrip() + "..."


def _verdict_emoji(verdict: str) -> str:
    """Choose a status emoji for a REAL/FAKE/UNVERIFIABLE verdict string."""
    upper = (verdict or "").upper()
    if "FAKE" in upper or "FALSE" in upper:
        return "🚨"
    if "REAL" in upper or "TRUE" in upper:
        return "✅"
    return "⚠️"


def _to_confidence_pct(raw_pct: Any, raw_ratio: Any) -> float:
    """Convert either a 0-100 percentage or 0-1 ratio into a 0-100 float."""
    if isinstance(raw_pct, (int, float)):
        return float(raw_pct)
    if isinstance(raw_ratio, (int, float)):
        val = float(raw_ratio)
        return val * 100.0 if val <= 1.0 else val
    return 0.0


def _to_confidence_ratio(raw_ratio: Any) -> float:
    """Normalize a confidence value into a 0-1 ratio."""
    if isinstance(raw_ratio, (int, float)):
        val = float(raw_ratio)
        if val > 1.0:
            val /= 100.0
        return max(0.0, min(1.0, val))
    return 0.0


def split_telegram_message(
    text: str,
    max_length: int = MAX_TELEGRAM_MESSAGE_LENGTH,
) -> List[str]:
    """
    Split a long message into chunks each <= max_length characters.

    Prefers splitting on paragraph breaks, then line breaks, then spaces,
    falling back to a hard cut when a single token exceeds max_length.
    """
    if max_length < 1:
        raise ValueError("max_length must be >= 1")
    if not text:
        return [""]
    if len(text) <= max_length:
        return [text]

    chunks: List[str] = []
    remaining = text

    while len(remaining) > max_length:
        window = remaining[:max_length]
        split_at = -1

        for sep in ("\n\n", "\n", " "):
            idx = window.rfind(sep)
            if idx > 0:
                split_at = idx + len(sep)
                break

        if split_at <= 0:
            split_at = max_length

        chunk = remaining[:split_at].rstrip()
        if not chunk:
            chunk = remaining[:max_length]
            split_at = max_length

        chunks.append(chunk)
        remaining = remaining[split_at:].lstrip("\n")

    if remaining:
        chunks.append(remaining)

    return chunks


def _extract_verify_headline(message_text: str, args: Optional[List[str]] = None) -> str:
    """Extract the headline argument following /verify or /verify@BotName."""
    if message_text:
        stripped = re.sub(r"^/verify(?:@\S+)?\s*", "", message_text.strip(), count=1)
        return stripped.strip()
    if args:
        return " ".join(args).strip()
    return ""


def _format_style_signals(
    style_layer: Dict[str, Any],
    judge_layer: Optional[Dict[str, Any]],
) -> Optional[str]:
    """Build a concise summary of key trust signals and red flags."""
    trust_tokens: List[str] = []
    fake_tokens: List[str] = []

    for item in style_layer.get("top_predictors") or []:
        if not isinstance(item, dict):
            continue
        token = str(item.get("token") or "").strip()
        direction = str(item.get("direction") or "").upper()
        if not token:
            continue
        if direction == "REAL" and token not in trust_tokens:
            trust_tokens.append(token)
        elif direction == "FAKE" and token not in fake_tokens:
            fake_tokens.append(token)

    if not trust_tokens and not fake_tokens and isinstance(judge_layer, dict):
        judge_style = judge_layer.get("style_analysis") or {}
        if isinstance(judge_style, dict):
            trust_tokens = [str(t).strip() for t in (judge_style.get("key_trust_signals") or []) if str(t).strip()]
            fake_tokens = [str(t).strip() for t in (judge_style.get("key_red_flags") or []) if str(t).strip()]

    parts: List[str] = []
    if trust_tokens:
        quoted = ", ".join(f'"{t}"' for t in trust_tokens[:3])
        parts.append(f"{quoted} (trust)")
    if fake_tokens:
        quoted = ", ".join(f'"{t}"' for t in fake_tokens[:3])
        parts.append(f"{quoted} (red flag)")

    return ", ".join(parts) if parts else None


def format_quick_scan_result(data: Dict[str, Any], headline: str = "") -> str:
    """Format a /api/predict JSON payload into a Telegram Quick Scan message."""
    display_headline = _truncate(str(data.get("text") or headline), 80)
    label = str(data.get("label") or "UNKNOWN").strip().upper()
    confidence_pct = _to_confidence_pct(data.get("confidence_pct"), data.get("confidence"))
    model_key = str(data.get("model_key") or DEFAULT_MODEL_KEY)
    model_name = MODEL_DISPLAY_NAMES.get(model_key, model_key)
    elapsed_ms = float(data.get("elapsed_ms") or 0.0)
    emoji = _verdict_emoji(label)

    return (
        "🔍 Quick Scan Result\n\n"
        f'📰 "{display_headline}"\n\n'
        f"Verdict: {emoji} {label} ({confidence_pct:.1f}%)\n"
        f"Model: {model_name}\n"
        f"Speed: {elapsed_ms:.1f}ms\n\n"
        "💡 For deep verification with evidence, use:\n"
        "/verify <headline>"
    )


def format_verify_report(data: Dict[str, Any], headline: str = "") -> str:
    """Format a /api/verify 3-layer JSON payload into a clean Telegram report."""
    display_headline = _truncate(str(data.get("text") or headline), 240)
    layers = data.get("layers") or {}
    style_layer = layers.get("style_classifier")
    evidence_layer = layers.get("evidence_retrieval")
    judge_layer = layers.get("llm_judge")

    lines: List[str] = [
        "🔍 FraudSpotter Deep Verification",
        "═══════════════════════════════",
        "",
        f'📰 Headline: "{display_headline}"',
        "",
        "── Layer 1: Style Analysis ──",
    ]

    # Layer 1: Style Classifier
    if not isinstance(style_layer, dict):
        lines.append("⏭️ Style Analysis: Skipped (service unavailable)")
    else:
        bert_label = str(style_layer.get("label") or "UNKNOWN").strip().upper()
        bert_pct = _to_confidence_pct(style_layer.get("confidence_pct"), style_layer.get("confidence"))
        lines.append(f"BERT Verdict: {_verdict_emoji(bert_label)} {bert_label} ({bert_pct:.1f}%)")
        signals_summary = _format_style_signals(style_layer, judge_layer if isinstance(judge_layer, dict) else None)
        if signals_summary:
            lines.append(f"Key signals: {signals_summary}")

    # Layer 2: Evidence Retrieval
    lines.extend(["", "── Layer 2: Evidence ──"])
    if not isinstance(evidence_layer, dict):
        lines.append("⏭️ Evidence Retrieval: Skipped (service unavailable)")
    else:
        fact_checks = evidence_layer.get("fact_checks") or []
        articles = evidence_layer.get("corroborating_articles") or []
        similar_claims = evidence_layer.get("similar_past_claims") or []
        source_count = int(evidence_layer.get("source_count") or 0)

        if not fact_checks and not articles and not similar_claims:
            lines.append("No external fact-checks or corroborating articles found.")
        else:
            lines.append(f"📋 Fact-checks found: {len(fact_checks)}")
            for fc in fact_checks[:5]:
                if not isinstance(fc, dict):
                    continue
                publisher = str(fc.get("publisher") or "Fact-Checker").strip()
                rating = str(fc.get("rating") or "Reviewed").strip()
                url = str(fc.get("url") or "").strip()
                bullet = f'  • {publisher}: "{rating}"'
                if url:
                    bullet += f" ({url})"
                lines.append(bullet)

            unique_sources: List[str] = []
            for art in articles:
                if isinstance(art, dict):
                    src = str(art.get("source") or "").strip()
                    if src and src not in unique_sources:
                        unique_sources.append(src)

            reported_count = source_count or len(unique_sources) or len(articles)
            if unique_sources:
                shown = ", ".join(unique_sources[:5])
                if len(unique_sources) > 5:
                    shown += ", ..."
                lines.append(f"📰 News sources reporting: {reported_count} ({shown})")
            else:
                lines.append(f"📰 News sources reporting: {reported_count}")

            if similar_claims:
                top_sim = similar_claims[0] if isinstance(similar_claims[0], dict) else {}
                sim_verdict = str(top_sim.get("verdict") or "Unknown").strip()
                sim_score = top_sim.get("similarity")
                sim_suffix = (
                    f" (top match: {sim_verdict}, {float(sim_score):.0%} similarity)"
                    if isinstance(sim_score, (int, float))
                    else f" (top match: {sim_verdict})"
                )
                lines.append(f"🗂️ Similar past claims: {len(similar_claims)}{sim_suffix}")

    # Layer 3: AI Judge Verdict
    lines.extend(["", "── Layer 3: AI Judge Verdict ──"])
    top_verdict = str(data.get("final_verdict") or "UNVERIFIABLE").strip()
    top_grade = str(data.get("credibility_grade") or "C").strip().upper()
    top_conf = _to_confidence_ratio(data.get("final_confidence"))
    top_rec = str(data.get("recommendation") or "").strip()

    if not isinstance(judge_layer, dict):
        lines.append("⏭️ AI Judge Verdict: Skipped (service unavailable)")
        lines.append(f"{_verdict_emoji(top_verdict)} Fallback Verdict: {top_verdict} (Grade: {top_grade}, {top_conf:.0%})")
        if top_rec:
            lines.extend(["", f"📌 Recommendation: {top_rec}"])
    else:
        verdict = str(judge_layer.get("final_verdict") or top_verdict).strip()
        grade = str(judge_layer.get("credibility_grade") or top_grade).strip().upper()
        conf = _to_confidence_ratio(judge_layer.get("confidence", top_conf))
        reasoning = str(judge_layer.get("verdict_reasoning") or "").strip()
        recommendation = str(judge_layer.get("recommendation") or top_rec).strip()

        lines.append(f"{_verdict_emoji(verdict)} {verdict} (Grade: {grade}, {conf:.0%})")
        if reasoning:
            lines.append(f'"{reasoning}"')
        if recommendation:
            lines.extend(["", f"📌 Recommendation: {recommendation}"])

    total_elapsed_ms = data.get("total_elapsed_ms")
    if isinstance(total_elapsed_ms, (int, float)):
        lines.extend(["", f"⏱️ Completed in {float(total_elapsed_ms):.1f}ms"])

    return "\n".join(lines)


# ─── Async HTTP Client ───────────────────────────────────────────────────────

async def post_api_json(
    endpoint: str,
    payload: Dict[str, Any],
    timeout_seconds: float,
    api_base_url: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Send an async POST JSON request to the FraudSpotter FastAPI backend.

    Raises:
        ApiConnectionError: When the backend is unreachable or times out.
        ApiHttpError: When the backend responds with a non-2xx status or invalid JSON.
    """
    base_url = (api_base_url or API_BASE_URL).strip().rstrip("/")
    url = f"{base_url}{endpoint}"
    timeout = aiohttp.ClientTimeout(total=timeout_seconds)

    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(url, json=payload) as response:
                if response.status >= 400:
                    detail = ""
                    try:
                        err_body = await response.json(content_type=None)
                        if isinstance(err_body, dict):
                            detail = str(err_body.get("detail") or err_body.get("message") or "")
                    except Exception:
                        detail = (await response.text())[:200]
                    raise ApiHttpError(response.status, detail)

                try:
                    data = await response.json(content_type=None)
                except Exception as exc:
                    raise ApiHttpError(response.status, f"Invalid JSON response: {exc}") from exc

                if not isinstance(data, dict):
                    raise ApiHttpError(response.status, "Unexpected non-object JSON response")
                return data
    except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
        raise ApiConnectionError(str(exc)) from exc


async def _reply_in_chunks(message: Any, text: str) -> None:
    """Reply to a Telegram message, splitting across multiple messages if needed."""
    for chunk in split_telegram_message(text, MAX_TELEGRAM_MESSAGE_LENGTH):
        await message.reply_text(chunk)


async def _send_typing_action(update: Any) -> None:
    """Best-effort typing indicator so users see activity during verification."""
    chat = getattr(update, "effective_chat", None)
    if chat is None or not hasattr(chat, "send_action"):
        return
    action = getattr(ChatAction, "TYPING", "typing") if ChatAction is not None else "typing"
    try:
        await chat.send_action(action=action)
    except Exception:
        pass


async def _call_and_reply(
    update: Any,
    endpoint: str,
    headline: str,
    timeout_seconds: float,
    formatter: Any,
    operation_name: str,
) -> None:
    """Call a backend endpoint, format the result, and handle API errors uniformly."""
    await _send_typing_action(update)
    try:
        data = await post_api_json(
            endpoint,
            {"text": headline, "model_key": DEFAULT_MODEL_KEY},
            timeout_seconds=timeout_seconds,
        )
        formatted = formatter(data, headline=headline)
        await _reply_in_chunks(update.message, formatted)
    except ApiConnectionError as exc:
        logger.warning("API connection error during %s: %s", operation_name, exc)
        await update.message.reply_text("⚠️ FraudSpotter server is offline. Please try again later.")
    except ApiHttpError as exc:
        logger.warning("API HTTP error during %s: %s", operation_name, exc)
        if exc.status == 400 and exc.detail:
            await update.message.reply_text(f"⚠️ Invalid request: {exc.detail}")
        else:
            await update.message.reply_text(
                f"⚠️ FraudSpotter server returned an error (HTTP {exc.status}). Please try again later."
            )
    except Exception:
        logger.exception("Unexpected error during %s", operation_name)
        await update.message.reply_text("⚠️ An unexpected error occurred. Please try again later.")


# ─── Telegram Handlers ───────────────────────────────────────────────────────

async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /start by sending the onboarding welcome message."""
    if update.message is None:
        return
    await update.message.reply_text(WELCOME_MESSAGE)


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /help by explaining commands and the 3 verification layers."""
    if update.message is None:
        return
    await _reply_in_chunks(update.message, HELP_MESSAGE)


async def verify_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /verify <headline> by calling POST /api/verify and returning the 3-layer report."""
    if update.message is None:
        return

    headline = _extract_verify_headline(
        getattr(update.message, "text", "") or "",
        getattr(context, "args", None),
    )
    if not headline:
        await update.message.reply_text(
            "Please provide a headline after /verify.\n"
            "Example: /verify NASA confirms water found on Mars"
        )
        return

    if len(headline) < MIN_HEADLINE_LENGTH:
        await update.message.reply_text(
            f"Please send a longer headline (at least {MIN_HEADLINE_LENGTH} characters)."
        )
        return

    await _call_and_reply(
        update=update,
        endpoint="/api/verify",
        headline=headline,
        timeout_seconds=VERIFY_TIMEOUT_SECONDS,
        formatter=format_verify_report,
        operation_name="/verify",
    )


async def handle_text_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle plain text messages as Quick Scan requests via POST /api/predict."""
    if update.message is None or not getattr(update.message, "text", None):
        return

    headline = update.message.text.strip()
    if len(headline) < MIN_HEADLINE_LENGTH:
        await update.message.reply_text(
            f"Please send a longer headline (at least {MIN_HEADLINE_LENGTH} characters)."
        )
        return

    await _call_and_reply(
        update=update,
        endpoint="/api/predict",
        headline=headline,
        timeout_seconds=PREDICT_TIMEOUT_SECONDS,
        formatter=format_quick_scan_result,
        operation_name="quick scan",
    )


# ─── Application Builder & Entrypoint ────────────────────────────────────────

def build_application(token: str) -> Any:
    """Construct and configure the Telegram Application with all bot handlers."""
    if not _TELEGRAM_AVAILABLE:
        raise RuntimeError(
            "python-telegram-bot>=21.0 is not installed. "
            "Install it with: pip install python-telegram-bot>=21.0"
        )

    application = Application.builder().token(token).build()
    application.add_handler(CommandHandler("start", start_command))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(CommandHandler("verify", verify_command))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text_message))
    return application


def main() -> None:
    """Validate configuration and start Telegram long-polling."""
    if not _TELEGRAM_AVAILABLE:
        logger.error(
            "python-telegram-bot>=21.0 is required to run the Telegram bot. "
            "Install it with: pip install python-telegram-bot>=21.0"
        )
        sys.exit(1)

    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        logger.error(
            "TELEGRAM_BOT_TOKEN is not set. Add TELEGRAM_BOT_TOKEN=<your-bot-token> "
            "to your .env file or environment before running bots/telegram_bot.py."
        )
        sys.exit(1)

    logger.info("Starting FraudSpotter Telegram bot (API: %s)", API_BASE_URL)
    application = build_application(token)
    application.run_polling()


if __name__ == "__main__":
    main()
