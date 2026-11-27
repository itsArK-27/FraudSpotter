"""Integration tests for FraudSpotter's 3-layer /api/verify and WhatsApp endpoints."""

import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import app.demo as demo
from app.api_server import app
from src.evidence_service import EvidencePacket, FactCheck, NewsCorroboration


class TestVerifyAndWhatsAppIntegration(unittest.TestCase):
    """End-to-end FastAPI TestClient checks with mocked ML/external dependencies."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_health_includes_evidence_and_judge_fields(self) -> None:
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "online")
        self.assertIn("evidence_sources", data)
        self.assertIn("claim_similarity", data["evidence_sources"])
        self.assertIn("llm_judge_available", data)

    def test_predict_and_verify_full_pipeline_mocked(self) -> None:
        fake_packet = EvidencePacket(
            query="NASA confirms water molecules on sunlit lunar surface",
            fact_checks=[
                FactCheck(
                    claim_reviewed="NASA found water on the Moon",
                    rating="True",
                    publisher="PolitiFact",
                    url="https://example.com/factcheck",
                )
            ],
            corroborating_articles=[
                NewsCorroboration(
                    title="NASA confirms lunar water",
                    source="Reuters",
                    url="https://example.com/reuters",
                    published_at="2026-11-26T00:00:00Z",
                )
            ],
            source_count=1,
            has_existing_factcheck=True,
            retrieval_time_ms=12.5,
        )
        fake_judge = {
            "final_verdict": "VERIFIED REAL",
            "confidence": 0.96,
            "verdict_reasoning": "Corroborated by Reuters and PolitiFact.",
            "evidence_summary": {
                "factchecks_found": 1,
                "factcheck_consensus": "True",
                "news_sources_reporting": 1,
                "notable_sources": ["Reuters"],
                "similar_past_claims": "None found",
            },
            "style_analysis": {
                "bert_style_score": "REAL (94.0%)",
                "language_tone": "FORMAL",
                "manipulation_techniques": [],
                "key_red_flags": [],
                "key_trust_signals": ["NASA", "confirms"],
            },
            "recommendation": "Trust with normal caution.",
            "credibility_grade": "A",
        }

        with patch.object(
            demo,
            "run_prediction",
            return_value=("REAL", 0.94, {"REAL": 0.94, "FAKE": 0.06}, 4.2),
        ), patch.object(
            demo,
            "fast_heuristic_salience",
            return_value=(["NASA", "confirms", "water"], [0.4, 0.3, 0.2]),
        ), patch(
            "app.api_server.retrieve_evidence",
            return_value=fake_packet,
        ), patch(
            "app.api_server.is_judge_available",
            return_value=True,
        ), patch(
            "app.api_server.judge_headline",
            return_value=fake_judge,
        ):
            predict_resp = self.client.post(
                "/api/predict",
                json={"text": "NASA confirms water molecules on sunlit lunar surface"},
            )
            self.assertEqual(predict_resp.status_code, 200)
            self.assertEqual(predict_resp.json()["label"], "REAL")

            verify_resp = self.client.post(
                "/api/verify",
                json={"text": "NASA confirms water molecules on sunlit lunar surface"},
            )
            self.assertEqual(verify_resp.status_code, 200)
            body = verify_resp.json()
            self.assertEqual(body["final_verdict"], "VERIFIED REAL")
            self.assertEqual(body["credibility_grade"], "A")
            self.assertEqual(body["layers"]["style_classifier"]["label"], "REAL")
            self.assertEqual(body["layers"]["evidence_retrieval"]["source_count"], 1)
            self.assertEqual(body["layers"]["llm_judge"]["credibility_grade"], "A")

    def test_whatsapp_status_and_webhook(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TWILIO_AUTH_TOKEN", None)
            status_resp = self.client.get("/api/whatsapp/status")
            self.assertEqual(status_resp.status_code, 200)
            self.assertEqual(status_resp.json()["provider"], "twilio")

            with patch.object(
                demo,
                "run_prediction",
                return_value=("FAKE", 0.88, {"REAL": 0.12, "FAKE": 0.88}, 3.5),
            ), patch.object(
                demo,
                "fast_heuristic_salience",
                return_value=(["SHOCKING", "claim"], [-0.5, -0.2]),
            ):
                webhook_resp = self.client.post(
                    "/api/whatsapp/webhook",
                    data={"Body": "SHOCKING secret cure suppressed by doctors worldwide", "From": "whatsapp:+1000"},
                )
                self.assertEqual(webhook_resp.status_code, 200)
                self.assertIn("application/xml", webhook_resp.headers["content-type"])
                self.assertIn("FAKE", webhook_resp.text)


if __name__ == "__main__":
    unittest.main()

