"""Unit and integration tests for FraudSpotter 2.0 Dual-Track Architecture."""

from __future__ import annotations

import asyncio
import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app.demo as demo
from app.api_server import app
from src.bridging_service import (
    BiasedMatrixFactorization,
    BridgingConsensusResult,
    BridgingService,
    evaluate_x_tsv_sample,
)
from src.evidence_service import ClaimVectorStore, EvidencePacket, get_sentence_transformer
from src.web_scraper_service import (
    LiveWebScraperService,
    ScrapedPassage,
    WebEvidenceResult,
    chunk_text_passages,
    extract_clean_text,
    extract_search_query,
)


class _DeterministicDummyEncoder:
    """Lightweight deterministic encoder for unit tests without external downloads."""

    def encode(self, texts):
        def _vec(s: str) -> np.ndarray:
            s_low = (s or "").lower()
            # 4 semantic dimensions: [lunar/water/nasa, climate/ocean, hoax/fake, generic]
            v = np.array(
                [
                    1.0 if any(k in s_low for k in ("nasa", "lunar", "moon", "water", "sofia")) else 0.05,
                    1.0 if any(k in s_low for k in ("confirmed", "true", "official", "reuters")) else 0.05,
                    1.0 if any(k in s_low for k in ("fake", "hoax", "debunked", "misinformation")) else 0.05,
                    0.1,
                ],
                dtype=np.float32,
            )
            return v

        if isinstance(texts, str):
            return _vec(texts)
        return np.stack([_vec(t) for t in texts], axis=0)


class TestBridgingAndAntiBot(unittest.TestCase):
    """Tests for PyTorch Biased Matrix Factorization bridging consensus & X TSV replay."""

    def test_echo_chamber_100_bots_vs_20_cross_partisan(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store_path = Path(tmpdir) / "interaction_store.json"
            with patch("src.bridging_service._load_bridging_config", return_value={
                "min_interactions": 15,
                "latent_dim": 1,
                "lambda_intercept": 0.15,
                "lambda_factor": 0.03,
                "helpful_threshold": 0.40,
                "epochs": 300,
                "lr": 0.05,
                "interaction_store_path": str(store_path),
                "similarity_model": "all-MiniLM-L6-v2",
                "reddit_timeout_sec": 3.0,
            }):
                service = BridgingService()
                service.encoder = _DeterministicDummyEncoder()

                # 1. Adversarial Echo-Chamber Brigade: 100 same-faction bots upvoting a claim
                bot_interactions = []
                for k in range(1, 7):
                    sign = 1.0 if k % 2 == 1 else -1.0
                    for b in range(100):
                        bot_interactions.append(
                            {
                                "user_id": f"brigade_bot_{b}",
                                "claim_id": f"seed_polarized_{k}",
                                "rating": sign,
                            }
                        )
                for b in range(100):
                    bot_interactions.append({"user_id": f"brigade_bot_{b}", "rating": 1.0})

                bot_res = service.evaluate_claim(
                    "Coordinated partisan brigade test claim",
                    external_interactions=bot_interactions,
                    persist=False,
                )
                self.assertEqual(bot_res.interaction_count, 100)
                self.assertLess(abs(bot_res.bridging_score), 0.25)
                self.assertFalse(bot_res.cross_partisan_agreement)
                self.assertEqual(bot_res.consensus_status, "POLARIZED_NO_CONSENSUS")

                # 2. Cross-Partisan Agreement: 10 Faction-A + 10 Faction-B users agreeing
                cp_interactions = [
                    {"user_id": f"faction_a_{i}", "rating": 1.0} for i in range(1, 11)
                ] + [
                    {"user_id": f"faction_b_{i}", "rating": 1.0} for i in range(1, 11)
                ]
                cp_res = service.evaluate_claim(
                    "Cross-partisan consensus verified claim",
                    external_interactions=cp_interactions,
                    persist=False,
                )
                self.assertEqual(cp_res.interaction_count, 20)
                self.assertGreaterEqual(abs(cp_res.bridging_score), 0.40)
                self.assertTrue(cp_res.cross_partisan_agreement)
                self.assertEqual(cp_res.consensus_status, "BRIDGING_CONSENSUS_REAL")

    def test_evaluate_x_tsv_sample_replay(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ratings_path = Path(tmpdir) / "ratings.tsv"
            status_path = Path(tmpdir) / "noteStatusHistory.tsv"

            with status_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f, delimiter="\t")
                writer.writerow(["noteId", "currentStatus"])
                for k in range(1, 7):
                    writer.writerow([f"pol_{k}", "CURRENTLY_RATED_NOT_HELPFUL"])
                writer.writerow(["helpful_note", "CURRENTLY_RATED_HELPFUL"])
                writer.writerow(["brigade_note", "CURRENTLY_RATED_NOT_HELPFUL"])

            with ratings_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f, delimiter="\t")
                writer.writerow(["noteId", "raterParticipantId", "helpfulnessLevel"])
                for k in range(1, 7):
                    a_help = "HELPFUL" if k % 2 == 1 else "NOT_HELPFUL"
                    b_help = "NOT_HELPFUL" if k % 2 == 1 else "HELPFUL"
                    for u in range(8):
                        writer.writerow([f"pol_{k}", f"A_{u}", a_help])
                        writer.writerow([f"pol_{k}", f"B_{u}", b_help])
                for u in range(8):
                    writer.writerow(["helpful_note", f"A_{u}", "HELPFUL"])
                    writer.writerow(["helpful_note", f"B_{u}", "HELPFUL"])
                    writer.writerow(["brigade_note", f"A_{u}", "HELPFUL"])

            metrics = evaluate_x_tsv_sample(ratings_path, status_path)
            self.assertEqual(metrics["notes_evaluated"], 8)
            self.assertGreaterEqual(metrics["precision"], 0.99)
            self.assertGreaterEqual(metrics["agreement"], 0.99)


class TestLiveWebScraperService(unittest.TestCase):
    """Unit tests for query extraction, HTML stripping, timeouts, ranking, and domain caps."""

    def test_extract_query_and_html_chunking(self) -> None:
        cleaned = extract_search_query("BREAKING: SHOCKING!!! NASA confirms lunar water discovery!!!")
        self.assertNotIn("BREAKING", cleaned)
        self.assertNotIn("SHOCKING", cleaned)
        self.assertIn("NASA", cleaned)

        html = (
            "<html><head><script>bad()</script></head><body>"
            "<nav>Navigation menu links</nav>"
            "<article><p>NASA scientists confirmed water molecules on the sunlit lunar surface using SOFIA. "
            "Observations detected spectral signatures across Clavius crater in the southern hemisphere. "
            "Independent researchers reviewed the peer-reviewed astronomy findings this week.</p></article>"
            "</body></html>"
        )
        text = extract_clean_text(html)
        self.assertIn("NASA scientists confirmed water molecules", text)
        self.assertNotIn("bad()", text)

        chunks = chunk_text_passages(text, min_chars=60, max_chars=500)
        self.assertGreaterEqual(len(chunks), 1)
        for ch in chunks:
            self.assertGreaterEqual(len(ch), 60)
            self.assertLessEqual(len(ch), 500)

    def test_timeout_skipping_ranking_and_domain_diversity_cap(self) -> None:
        scraper = LiveWebScraperService()
        scraper.encoder = _DeterministicDummyEncoder()

        candidates = [
            {"url": "https://reuters.com/science/moon", "domain": "reuters.com", "title": "Reuters", "search_snippet": ""},
            {"url": "https://nasa.gov/lunar-water", "domain": "nasa.gov", "title": "NASA", "search_snippet": ""},
            {"url": "https://bbc.com/news/moon", "domain": "bbc.com", "title": "BBC", "search_snippet": ""},
            {"url": "https://slow-site.example/hang", "domain": "slow-site.example", "title": "Slow", "search_snippet": ""},
            {"url": "https://spam-blog.example/copy", "domain": "spam-blog.example", "title": "Spam", "search_snippet": ""},
        ]

        pages = {
            "https://reuters.com/science/moon": (
                "<html><body><p>NASA confirmed water molecules on the sunlit lunar surface via SOFIA telescope. "
                "The discovery expands our understanding of lunar hydration across non-polar regions.</p></body></html>"
            ),
            "https://nasa.gov/lunar-water": (
                "<html><body><p>NASA SOFIA mission detected water molecules on the sunlit Moon surface. "
                "Scientists published the lunar findings in Nature Astronomy with spectroscopic data.</p></body></html>"
            ),
            "https://bbc.com/news/moon": (
                "<html><body><p>Astronomers using NASA SOFIA confirmed lunar water on sunlit areas of the Moon. "
                "Future Artemis missions could evaluate the accessibility of these water traces.</p></body></html>"
            ),
            "https://spam-blog.example/copy": (
                "<html><body>"
                + "".join(
                    f"<p>NASA lunar water discovery paragraph {i} confirming Moon water traces via SOFIA. "
                    f"Second sentence repeating lunar water discovery details for paragraph {i}.</p>"
                    for i in range(6)
                )
                + "</body></html>"
            ),
        }

        async def fake_fetch_single(session, cand):
            if cand["domain"] == "slow-site.example":
                # Simulate strict timeout skip returning None silently
                return None
            return cand, pages[cand["url"]]

        with patch.object(scraper, "_search_ddg_sync", return_value=candidates), patch.object(
            scraper, "_fetch_single_url", side_effect=fake_fetch_single
        ):
            res = scraper.scrape_claim("NASA confirms water molecules on sunlit lunar surface")

        self.assertTrue(res.sufficient)
        self.assertGreaterEqual(res.distinct_domains_count, 3)
        self.assertLessEqual(len(res.passages), 5)

        # Verify domain-diversity cap (<= 2 chunks per domain)
        domain_counts = {}
        for p in res.passages:
            domain_counts[p.domain] = domain_counts.get(p.domain, 0) + 1
            self.assertLessEqual(domain_counts[p.domain], 2)
        self.assertNotIn("slow-site.example", domain_counts)

    def test_shared_sentence_transformer_singleton(self) -> None:
        sentinel = object()
        with patch("sentence_transformers.SentenceTransformer", return_value=sentinel) as mock_st:
            from src import evidence_service

            evidence_service._SHARED_ENCODERS.clear()
            evidence_service._SHARED_ENCODER_FAILED.clear()

            enc1 = get_sentence_transformer("dummy-shared-model")
            enc2 = get_sentence_transformer("dummy-shared-model")
            self.assertIs(enc1, sentinel)
            self.assertIs(enc2, sentinel)
            self.assertEqual(mock_st.call_count, 1)

            store = ClaimVectorStore(store_path="data/nonexistent_test_store.json", model_name="dummy-shared-model")
            self.assertIs(store.model, sentinel)
            self.assertEqual(mock_st.call_count, 1)


class TestDualTrackApiRouting(unittest.TestCase):
    """Integration tests for POST /api/verify Dual-Track Router."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_routes_to_primary_track_when_sufficient(self) -> None:
        fake_web = WebEvidenceResult(
            query="NASA confirms lunar water",
            passages=[
                ScrapedPassage(
                    url="https://reuters.com/1",
                    domain="reuters.com",
                    title="Reuters",
                    snippet="NASA confirmed water molecules on the sunlit lunar surface.",
                    similarity=0.88,
                ),
                ScrapedPassage(
                    url="https://nasa.gov/2",
                    domain="nasa.gov",
                    title="NASA",
                    snippet="SOFIA detected lunar water molecules on the Moon.",
                    similarity=0.84,
                ),
                ScrapedPassage(
                    url="https://bbc.com/3",
                    domain="bbc.com",
                    title="BBC",
                    snippet="Lunar water confirmed by astronomy researchers.",
                    similarity=0.81,
                ),
            ],
            distinct_domains_count=3,
            sufficient=True,
            scrape_latency_ms=42.0,
            candidate_urls_count=5,
        )
        fake_bridging = BridgingConsensusResult(
            claim_id="claim_test",
            interaction_count=20,
            unique_users=20,
            bridging_score=0.76,
            polarity_factor=0.01,
            consensus_status="BRIDGING_CONSENSUS_REAL",
            cross_partisan_agreement=True,
            sufficient=True,
            latency_ms=35.0,
        )
        fake_packet = EvidencePacket(query="NASA confirms lunar water", source_count=1)
        fake_judge = {
            "final_verdict": "VERIFIED REAL",
            "confidence": 0.97,
            "verdict_reasoning": "Grounded in Reuters, NASA, BBC, and cross-partisan BMF consensus.",
            "evidence_summary": {
                "factchecks_found": 0,
                "factcheck_consensus": "None found",
                "news_sources_reporting": 3,
                "notable_sources": ["Reuters", "NASA", "BBC"],
                "similar_past_claims": "None found",
            },
            "style_analysis": {
                "bert_style_score": "REAL (95.0%)",
                "language_tone": "FORMAL",
                "manipulation_techniques": [],
                "key_red_flags": [],
                "key_trust_signals": ["NASA", "confirms"],
            },
            "community_note": {
                "shown": True,
                "title": "Readers added context they thought people might want to know",
                "body": "Multiple primary sources including NASA and Reuters confirm lunar water detection.",
                "citations": [{"domain": "nasa.gov", "url": "https://nasa.gov/2"}],
                "status": "BRIDGING_CONSENSUS",
            },
            "recommendation": "Trust with normal caution.",
            "credibility_grade": "A",
        }

        class _MockScraper:
            async def async_scrape_claim(self, text):
                return fake_web

        class _MockBridging:
            async def async_evaluate_claim(self, text, external_interactions=None):
                return fake_bridging

        with patch.object(
            demo, "run_prediction", return_value=("REAL", 0.95, {"REAL": 0.95, "FAKE": 0.05}, 3.8)
        ), patch.object(
            demo, "fast_heuristic_salience", return_value=(["NASA", "lunar"], [0.4, 0.3])
        ), patch(
            "app.api_server.get_web_scraper_service", return_value=_MockScraper()
        ), patch(
            "app.api_server.get_bridging_service", return_value=_MockBridging()
        ), patch(
            "app.api_server.retrieve_evidence", return_value=fake_packet
        ), patch(
            "app.api_server.is_judge_available", return_value=True
        ), patch(
            "app.api_server.judge_headline", return_value=fake_judge
        ):
            resp = self.client.post(
                "/api/verify",
                json={"text": "NASA confirms water molecules on sunlit lunar surface"},
            )

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["track_used"], "primary_web_bridging")
        self.assertIn("Primary Track", body["routing_reason"])
        self.assertEqual(body["web_grounding"]["distinct_domains_count"], 3)
        self.assertEqual(body["bridging_consensus"]["consensus_status"], "BRIDGING_CONSENSUS_REAL")
        self.assertTrue(body["community_note"]["shown"])
        self.assertEqual(body["final_verdict"], "VERIFIED REAL")
        # Legacy fields preserved
        self.assertIn("layers", body)
        self.assertEqual(body["layers"]["style_classifier"]["label"], "REAL")
        self.assertEqual(body["credibility_grade"], "A")

    def test_routes_to_cold_start_when_insufficient_or_forced(self) -> None:
        insufficient_web = WebEvidenceResult(query="obscure claim", distinct_domains_count=1, sufficient=False)
        insufficient_bridging = BridgingConsensusResult(
            claim_id="claim_obs",
            interaction_count=2,
            unique_users=2,
            consensus_status="INSUFFICIENT_INTERACTIONS",
            sufficient=False,
        )
        fake_packet = EvidencePacket(query="obscure claim", source_count=0)

        class _LowScraper:
            async def async_scrape_claim(self, text):
                return insufficient_web

        class _LowBridging:
            async def async_evaluate_claim(self, text, external_interactions=None):
                return insufficient_bridging

        with patch.object(
            demo, "run_prediction", return_value=("FAKE", 0.91, {"REAL": 0.09, "FAKE": 0.91}, 4.1)
        ), patch.object(
            demo, "fast_heuristic_salience", return_value=(["SHOCKING"], [-0.6])
        ), patch(
            "app.api_server.get_web_scraper_service", return_value=_LowScraper()
        ), patch(
            "app.api_server.get_bridging_service", return_value=_LowBridging()
        ), patch(
            "app.api_server.retrieve_evidence", return_value=fake_packet
        ), patch(
            "app.api_server.is_judge_available", return_value=False
        ):
            resp_auto = self.client.post(
                "/api/verify",
                json={"text": "SHOCKING obscure rumor with zero web coverage"},
            )
            self.assertEqual(resp_auto.status_code, 200)
            body_auto = resp_auto.json()
            self.assertEqual(body_auto["track_used"], "cold_start_backup")
            self.assertEqual(body_auto["final_verdict"], "LIKELY FAKE")
            self.assertEqual(body_auto["community_note"]["status"], "COLD_START_ADVISORY")

            # Also verify force_backup=True overrides Track 1 unconditionally
            resp_forced = self.client.post(
                "/api/verify",
                json={
                    "text": "NASA confirms water molecules on sunlit lunar surface",
                    "force_backup": True,
                },
            )
            self.assertEqual(resp_forced.status_code, 200)
            body_forced = resp_forced.json()
            self.assertEqual(body_forced["track_used"], "cold_start_backup")
            self.assertIn("force_backup=True", body_forced["routing_reason"])

    def test_judge_error_preserves_fallback_confidence_and_model_resolution(self) -> None:
        from app.api_server import _resolve_model_key

        with patch.dict(
            demo.AVAILABLE_MODELS,
            {
                "distilbert_kaggle": False,
                "bert_kaggle": True,
                "distilbert_liar": False,
                "bert_liar": False,
            },
            clear=True,
        ):
            self.assertEqual(_resolve_model_key("distilbert_kaggle"), "bert_kaggle")
            self.assertEqual(_resolve_model_key("bert_kaggle"), "bert_kaggle")

        errored_judge = {
            "final_verdict": "UNVERIFIABLE",
            "confidence": 0.0,
            "verdict_reasoning": "Judge evaluation encountered an error",
            "recommendation": "Manual review recommended.",
            "credibility_grade": "D",
            "_meta": {"error": "rate limit"},
        }
        with patch.object(
            demo, "run_prediction", return_value=("FAKE", 0.93, {"REAL": 0.07, "FAKE": 0.93}, 3.5)
        ), patch.object(
            demo, "fast_heuristic_salience", return_value=(["SHOCKING"], [-0.5])
        ), patch(
            "app.api_server.retrieve_evidence", return_value=EvidencePacket(query="test")
        ), patch(
            "app.api_server.is_judge_available", return_value=True
        ), patch(
            "app.api_server.judge_headline", return_value=errored_judge
        ):
            resp = self.client.post(
                "/api/verify",
                json={"text": "SHOCKING claim with judge error", "force_backup": True},
            )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["final_verdict"], "LIKELY FAKE")
        self.assertAlmostEqual(body["final_confidence"], 0.93, places=4)
        self.assertEqual(body["credibility_grade"], "F")


if __name__ == "__main__":
    unittest.main()

