"""Unit tests for FraudSpotter Telegram Bot (bots/telegram_bot.py)."""

from __future__ import annotations

import asyncio
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bots import telegram_bot


def _make_update(text: str = "") -> MagicMock:
    """Create a mock Telegram Update with async message.reply_text and chat.send_action."""
    message = MagicMock()
    message.text = text
    message.reply_text = AsyncMock()

    chat = MagicMock()
    chat.send_action = AsyncMock()

    update = MagicMock()
    update.message = message
    update.effective_chat = chat
    return update


def _make_context(args: list[str] | None = None) -> MagicMock:
    """Create a mock Telegram CallbackContext."""
    context = MagicMock()
    context.args = args or []
    return context


class TestFormattingHelpers(unittest.TestCase):
    """Tests for message formatting and chunking helpers."""

    def test_format_quick_scan_real_truncates_long_headline(self) -> None:
        long_headline = "A" * 100
        payload = {
            "text": long_headline,
            "model_key": "distilbert_kaggle",
            "label": "REAL",
            "confidence": 0.9532,
            "confidence_pct": 95.3,
            "elapsed_ms": 4.2,
        }
        result = telegram_bot.format_quick_scan_result(payload)
        self.assertIn("🔍 Quick Scan Result", result)
        self.assertIn("✅ REAL (95.3%)", result)
        self.assertIn("Model: DistilBERT (Kaggle)", result)
        self.assertIn("Speed: 4.2ms", result)
        self.assertIn(f'"{("A" * 77)}..."', result)
        self.assertIn("/verify <headline>", result)

    def test_format_quick_scan_fake_computes_pct_fallback(self) -> None:
        payload = {
            "text": "Shocking secret cure doctors do not want you to know",
            "model_key": "bert_liar",
            "label": "FAKE",
            "confidence": 0.872,
            "elapsed_ms": 8.5,
        }
        result = telegram_bot.format_quick_scan_result(payload)
        self.assertIn("🚨 FAKE (87.2%)", result)
        self.assertIn("Model: BERT-Base (LIAR)", result)

    def test_format_verify_report_full_three_layers(self) -> None:
        payload = {
            "text": "NASA confirms water found on Mars",
            "model_key": "distilbert_kaggle",
            "layers": {
                "style_classifier": {
                    "label": "REAL",
                    "confidence": 0.953,
                    "confidence_pct": 95.3,
                    "top_predictors": [
                        {"token": "confirmed", "impact": 0.42, "direction": "REAL"},
                        {"token": "nasa", "impact": 0.31, "direction": "REAL"},
                        {"token": "shocking", "impact": -0.15, "direction": "FAKE"},
                    ],
                },
                "evidence_retrieval": {
                    "fact_checks": [
                        {
                            "claim_reviewed": "NASA confirms water on Mars",
                            "rating": "Mostly True",
                            "publisher": "PolitiFact",
                            "url": "https://politifact.com/example",
                        },
                        {
                            "claim_reviewed": "Water on Mars",
                            "rating": "True",
                            "publisher": "Snopes",
                            "url": "https://snopes.com/example",
                        },
                    ],
                    "corroborating_articles": [
                        {"title": "Article 1", "source": "Reuters", "url": "https://reuters.com/1"},
                        {"title": "Article 2", "source": "AP News", "url": "https://apnews.com/2"},
                        {"title": "Article 3", "source": "BBC", "url": "https://bbc.com/3"},
                    ],
                    "similar_past_claims": [
                        {"claim": "Mars has liquid water", "verdict": "VERIFIED REAL", "similarity": 0.88}
                    ],
                    "source_count": 3,
                    "has_existing_factcheck": True,
                    "retrieval_time_ms": 210.4,
                },
                "llm_judge": {
                    "final_verdict": "VERIFIED REAL",
                    "confidence": 0.94,
                    "credibility_grade": "A",
                    "verdict_reasoning": "Multiple fact-checkers and 3 reputable news sources confirm this claim.",
                    "recommendation": "Trust with normal caution.",
                },
            },
            "final_verdict": "VERIFIED REAL",
            "final_confidence": 0.94,
            "credibility_grade": "A",
            "recommendation": "Trust with normal caution.",
            "total_elapsed_ms": 512.7,
        }

        report = telegram_bot.format_verify_report(payload)
        self.assertIn("🔍 FraudSpotter Deep Verification", report)
        self.assertIn("BERT Verdict: ✅ REAL (95.3%)", report)
        self.assertIn('"confirmed", "nasa" (trust), "shocking" (red flag)', report)
        self.assertIn("📋 Fact-checks found: 2", report)
        self.assertIn('PolitiFact: "Mostly True"', report)
        self.assertIn("📰 News sources reporting: 3 (Reuters, AP News, BBC)", report)
        self.assertIn("🗂️ Similar past claims: 1 (top match: VERIFIED REAL, 88% similarity)", report)
        self.assertIn("✅ VERIFIED REAL (Grade: A, 94%)", report)
        self.assertIn("📌 Recommendation: Trust with normal caution.", report)
        self.assertIn("⏱️ Completed in 512.7ms", report)

    def test_format_verify_report_handles_null_layers_gracefully(self) -> None:
        payload = {
            "text": "Unverified breaking headline circulating online",
            "model_key": "distilbert_kaggle",
            "layers": {
                "style_classifier": None,
                "evidence_retrieval": None,
                "llm_judge": None,
            },
            "final_verdict": "UNVERIFIABLE",
            "final_confidence": 0.5,
            "credibility_grade": "C",
            "recommendation": "Verify before sharing.",
            "total_elapsed_ms": 18.0,
        }

        report = telegram_bot.format_verify_report(payload)
        self.assertIn("⏭️ Style Analysis: Skipped (service unavailable)", report)
        self.assertIn("⏭️ Evidence Retrieval: Skipped (service unavailable)", report)
        self.assertIn("⏭️ AI Judge Verdict: Skipped (service unavailable)", report)
        self.assertIn("⚠️ Fallback Verdict: UNVERIFIABLE (Grade: C, 50%)", report)
        self.assertIn("📌 Recommendation: Verify before sharing.", report)

    def test_split_telegram_message_respects_max_length(self) -> None:
        paragraph = "Sentence one. " * 25
        long_text = "\n\n".join([paragraph.strip() for _ in range(20)])
        self.assertGreater(len(long_text), 4096)

        chunks = telegram_bot.split_telegram_message(long_text, max_length=4096)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 4096)
            self.assertGreater(len(chunk), 0)

        # Unbroken long token also splits safely
        unbroken = "X" * 9000
        hard_chunks = telegram_bot.split_telegram_message(unbroken, max_length=4096)
        self.assertEqual([len(c) for c in hard_chunks], [4096, 4096, 808])


class TestAsyncHttpClient(unittest.IsolatedAsyncioTestCase):
    """Tests for aiohttp wrapper post_api_json."""

    async def test_post_api_json_success(self) -> None:
        mock_response = MagicMock()
        mock_response.status = 200
        mock_response.json = AsyncMock(return_value={"label": "REAL", "confidence": 0.91})

        post_ctx = MagicMock()
        post_ctx.__aenter__ = AsyncMock(return_value=mock_response)
        post_ctx.__aexit__ = AsyncMock(return_value=False)

        mock_session = MagicMock()
        mock_session.post = MagicMock(return_value=post_ctx)

        session_ctx = MagicMock()
        session_ctx.__aenter__ = AsyncMock(return_value=mock_session)
        session_ctx.__aexit__ = AsyncMock(return_value=False)

        with patch("bots.telegram_bot.aiohttp.ClientSession", return_value=session_ctx):
            result = await telegram_bot.post_api_json(
                "/api/predict",
                {"text": "Test headline here", "model_key": "distilbert_kaggle"},
                timeout_seconds=5.0,
                api_base_url="http://localhost:7860",
            )

        self.assertEqual(result["label"], "REAL")
        mock_session.post.assert_called_once_with(
            "http://localhost:7860/api/predict",
            json={"text": "Test headline here", "model_key": "distilbert_kaggle"},
        )

    async def test_post_api_json_connection_error(self) -> None:
        session_ctx = MagicMock()
        session_ctx.__aenter__ = AsyncMock(side_effect=aiohttp.ClientError("Connection refused"))
        session_ctx.__aexit__ = AsyncMock(return_value=False)

        with patch("bots.telegram_bot.aiohttp.ClientSession", return_value=session_ctx):
            with self.assertRaises(telegram_bot.ApiConnectionError):
                await telegram_bot.post_api_json(
                    "/api/verify", {"text": "Test headline here"}, timeout_seconds=5.0
                )

    async def test_post_api_json_timeout_error(self) -> None:
        session_ctx = MagicMock()
        session_ctx.__aenter__ = AsyncMock(side_effect=asyncio.TimeoutError())
        session_ctx.__aexit__ = AsyncMock(return_value=False)

        with patch("bots.telegram_bot.aiohttp.ClientSession", return_value=session_ctx):
            with self.assertRaises(telegram_bot.ApiConnectionError):
                await telegram_bot.post_api_json(
                    "/api/verify", {"text": "Test headline here"}, timeout_seconds=5.0
                )

    async def test_post_api_json_http_error(self) -> None:
        mock_response = MagicMock()
        mock_response.status = 500
        mock_response.json = AsyncMock(return_value={"detail": "Internal error"})

        post_ctx = MagicMock()
        post_ctx.__aenter__ = AsyncMock(return_value=mock_response)
        post_ctx.__aexit__ = AsyncMock(return_value=False)

        mock_session = MagicMock()
        mock_session.post = MagicMock(return_value=post_ctx)

        session_ctx = MagicMock()
        session_ctx.__aenter__ = AsyncMock(return_value=mock_session)
        session_ctx.__aexit__ = AsyncMock(return_value=False)

        with patch("bots.telegram_bot.aiohttp.ClientSession", return_value=session_ctx):
            with self.assertRaises(telegram_bot.ApiHttpError) as ctx:
                await telegram_bot.post_api_json(
                    "/api/verify", {"text": "Test headline here"}, timeout_seconds=5.0
                )
        self.assertEqual(ctx.exception.status, 500)
        self.assertIn("Internal error", ctx.exception.detail)


class TestTelegramHandlers(unittest.IsolatedAsyncioTestCase):
    """Tests for Telegram bot command and message handlers."""

    async def test_start_and_help_commands(self) -> None:
        update = _make_update("/start")
        context = _make_context()

        await telegram_bot.start_command(update, context)
        update.message.reply_text.assert_awaited_once_with(telegram_bot.WELCOME_MESSAGE)

        update_help = _make_update("/help")
        await telegram_bot.help_command(update_help, context)
        update_help.message.reply_text.assert_awaited_once_with(telegram_bot.HELP_MESSAGE)

    async def test_verify_command_missing_and_short_headline(self) -> None:
        update_missing = _make_update("/verify")
        await telegram_bot.verify_command(update_missing, _make_context())
        reply_missing = update_missing.message.reply_text.await_args.args[0]
        self.assertIn("Please provide a headline after /verify", reply_missing)

        update_short = _make_update("/verify hi there")
        await telegram_bot.verify_command(update_short, _make_context(["hi", "there"]))
        reply_short = update_short.message.reply_text.await_args.args[0]
        self.assertIn("at least 10 characters", reply_short)

    async def test_verify_command_success_and_bot_mention(self) -> None:
        update = _make_update("/verify@FraudSpotterBot NASA confirms water found on Mars")
        context = _make_context(["NASA", "confirms", "water", "found", "on", "Mars"])
        api_response = {
            "text": "NASA confirms water found on Mars",
            "model_key": "distilbert_kaggle",
            "layers": {
                "style_classifier": {"label": "REAL", "confidence_pct": 94.0, "top_predictors": []},
                "evidence_retrieval": None,
                "llm_judge": None,
            },
            "final_verdict": "LIKELY REAL",
            "final_confidence": 0.94,
            "credibility_grade": "B",
            "recommendation": "Trust with caution.",
            "total_elapsed_ms": 42.0,
        }

        with patch("bots.telegram_bot.post_api_json", new=AsyncMock(return_value=api_response)) as mock_post:
            await telegram_bot.verify_command(update, context)

        mock_post.assert_awaited_once_with(
            "/api/verify",
            {"text": "NASA confirms water found on Mars", "model_key": "distilbert_kaggle"},
            timeout_seconds=telegram_bot.VERIFY_TIMEOUT_SECONDS,
        )
        sent_text = update.message.reply_text.await_args.args[0]
        self.assertIn("FraudSpotter Deep Verification", sent_text)
        self.assertIn("LIKELY REAL", sent_text)

    async def test_verify_command_splits_oversized_report(self) -> None:
        update = _make_update("/verify Central bank announces updated interest rate policy")
        long_reasoning = "Detailed evidence note. " * 250  # > 4096 chars
        api_response = {
            "text": "Central bank announces updated interest rate policy",
            "model_key": "distilbert_kaggle",
            "layers": {
                "style_classifier": {"label": "REAL", "confidence_pct": 92.0, "top_predictors": []},
                "evidence_retrieval": {
                    "fact_checks": [],
                    "corroborating_articles": [],
                    "similar_past_claims": [],
                    "source_count": 0,
                },
                "llm_judge": {
                    "final_verdict": "VERIFIED REAL",
                    "confidence": 0.91,
                    "credibility_grade": "A",
                    "verdict_reasoning": long_reasoning,
                    "recommendation": "Reliable.",
                },
            },
            "final_verdict": "VERIFIED REAL",
            "final_confidence": 0.91,
            "credibility_grade": "A",
            "recommendation": "Reliable.",
        }

        with patch("bots.telegram_bot.post_api_json", new=AsyncMock(return_value=api_response)):
            await telegram_bot.verify_command(update, _make_context())

        self.assertGreater(update.message.reply_text.await_count, 1)
        for call in update.message.reply_text.await_args_list:
            self.assertLessEqual(len(call.args[0]), 4096)

    async def test_plain_text_quick_scan_and_short_text(self) -> None:
        update_short = _make_update("too short")
        await telegram_bot.handle_text_message(update_short, _make_context())
        self.assertIn("at least 10 characters", update_short.message.reply_text.await_args.args[0])

        update = _make_update("Federal Reserve holds interest rates steady at meeting")
        predict_response = {
            "text": "Federal Reserve holds interest rates steady at meeting",
            "model_key": "distilbert_kaggle",
            "label": "REAL",
            "confidence": 0.971,
            "confidence_pct": 97.1,
            "elapsed_ms": 3.9,
        }
        with patch("bots.telegram_bot.post_api_json", new=AsyncMock(return_value=predict_response)) as mock_post:
            await telegram_bot.handle_text_message(update, _make_context())

        mock_post.assert_awaited_once_with(
            "/api/predict",
            {
                "text": "Federal Reserve holds interest rates steady at meeting",
                "model_key": "distilbert_kaggle",
            },
            timeout_seconds=telegram_bot.PREDICT_TIMEOUT_SECONDS,
        )
        sent = update.message.reply_text.await_args.args[0]
        self.assertIn("Quick Scan Result", sent)
        self.assertIn("✅ REAL (97.1%)", sent)

    async def test_api_offline_and_http_error_handling(self) -> None:
        update_offline = _make_update("Breaking news headline that is long enough")
        with patch(
            "bots.telegram_bot.post_api_json",
            new=AsyncMock(side_effect=telegram_bot.ApiConnectionError("offline")),
        ):
            await telegram_bot.handle_text_message(update_offline, _make_context())
        self.assertEqual(
            update_offline.message.reply_text.await_args.args[0],
            "⚠️ FraudSpotter server is offline. Please try again later.",
        )

        update_http = _make_update("/verify Breaking news headline that is long enough")
        with patch(
            "bots.telegram_bot.post_api_json",
            new=AsyncMock(side_effect=telegram_bot.ApiHttpError(503, "Service unavailable")),
        ):
            await telegram_bot.verify_command(update_http, _make_context())
        self.assertIn("HTTP 503", update_http.message.reply_text.await_args.args[0])


class TestMainAndAppBuilder(unittest.TestCase):
    """Tests for entrypoint validation and Application wiring."""

    def test_main_exits_clearly_when_token_missing(self) -> None:
        with patch.object(telegram_bot, "_TELEGRAM_AVAILABLE", True), patch.dict(
            os.environ, {"TELEGRAM_BOT_TOKEN": ""}, clear=False
        ):
            with self.assertRaises(SystemExit) as ctx:
                telegram_bot.main()
            self.assertEqual(ctx.exception.code, 1)

    def test_main_builds_and_polls_with_mocked_ptb(self) -> None:
        mock_app = MagicMock()
        mock_builder = MagicMock()
        mock_builder.token.return_value = mock_builder
        mock_builder.build.return_value = mock_app

        mock_application_cls = MagicMock()
        mock_application_cls.builder.return_value = mock_builder

        mock_filters = SimpleNamespace(TEXT=1, COMMAND=2)
        # Ensure `filters.TEXT & ~filters.COMMAND` works cleanly in build_application
        mock_filter_obj = MagicMock()
        mock_filter_obj.__and__ = MagicMock(return_value="TEXT_NON_CMD")
        mock_cmd_filter = MagicMock()
        mock_cmd_filter.__invert__ = MagicMock(return_value=mock_cmd_filter)
        mock_filters = SimpleNamespace(TEXT=mock_filter_obj, COMMAND=mock_cmd_filter)

        with (
            patch.object(telegram_bot, "_TELEGRAM_AVAILABLE", True),
            patch.object(telegram_bot, "Application", mock_application_cls),
            patch.object(telegram_bot, "CommandHandler", side_effect=lambda name, fn: ("cmd", name, fn)),
            patch.object(telegram_bot, "MessageHandler", side_effect=lambda flt, fn: ("msg", flt, fn)),
            patch.object(telegram_bot, "filters", mock_filters),
            patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "12345:fake-token"}, clear=False),
        ):
            telegram_bot.main()

        mock_builder.token.assert_called_once_with("12345:fake-token")
        self.assertEqual(mock_app.add_handler.call_count, 4)
        mock_app.run_polling.assert_called_once()


if __name__ == "__main__":
    unittest.main()
