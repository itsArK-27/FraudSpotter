"""
FraudSpotter — Evidence Retrieval Service
==========================================
Searches external sources for a headline/claim and returns
structured evidence for the LLM judge to reason over.

Three evidence sources:
  1. Google Fact Check Tools API (free, no billing required)
  2. News API (newsapi.org — free tier: 100 req/day)
  3. Local vector store of previously checked claims (Sentence-BERT embeddings)
"""

import json
import logging
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import requests
import yaml

logger = logging.getLogger("fraudspotter.evidence")

DEFAULT_EVIDENCE_CONFIG: Dict[str, Any] = {
    "google_factcheck_enabled": True,
    "newsapi_enabled": True,
    "newsapi_days_back": 7,
    "newsapi_max_results": 5,
    "claim_store_path": "data/claim_store.json",
    "similarity_threshold": 0.7,
    "similarity_model": "all-MiniLM-L6-v2",
}


def _load_evidence_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Load the `evidence` section from config.yaml with safe defaults."""
    cfg = dict(DEFAULT_EVIDENCE_CONFIG)
    candidates = [
        Path(config_path),
        Path(__file__).resolve().parent.parent / config_path,
    ]
    for path in candidates:
        if path.is_file():
            try:
                with path.open("r", encoding="utf-8") as f:
                    parsed = yaml.safe_load(f) or {}
                evidence_cfg = parsed.get("evidence")
                if isinstance(evidence_cfg, dict):
                    cfg.update(evidence_cfg)
            except Exception as exc:
                logger.warning("Failed to read evidence config from %s: %s", path, exc)
            break
    return cfg


# ─── Data Classes ────────────────────────────────────────────────────────────

@dataclass
class FactCheck:
    """A single fact-check result from an external database."""
    claim_reviewed: str
    rating: str               # e.g. "False", "Mostly True", "Pants on Fire"
    publisher: str            # e.g. "Snopes", "PolitiFact"
    url: str
    review_date: str = ""


@dataclass
class NewsCorroboration:
    """A news article that may corroborate or contradict the claim."""
    title: str
    source: str
    url: str
    published_at: str
    snippet: str = ""


@dataclass
class EvidencePacket:
    """Complete evidence bundle for a single claim."""
    query: str
    fact_checks: List[FactCheck] = field(default_factory=list)
    corroborating_articles: List[NewsCorroboration] = field(default_factory=list)
    similar_past_claims: List[Dict[str, Any]] = field(default_factory=list)
    source_count: int = 0           # How many reputable sources report this
    has_existing_factcheck: bool = False
    retrieval_time_ms: float = 0.0
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Serialize the evidence packet to a plain dictionary."""
        return asdict(self)

    def to_llm_context(self) -> str:
        """Format evidence as plain text for the LLM judge prompt."""
        lines = [f'Claim Query: "{self.query}"']

        if self.fact_checks:
            lines.append(f"\nExisting Fact-Checks ({len(self.fact_checks)} found):")
            for idx, fc in enumerate(self.fact_checks, start=1):
                date_part = f" on {fc.review_date}" if fc.review_date else ""
                lines.append(
                    f"  {idx}. [{fc.publisher}{date_part}] Rating: {fc.rating} | "
                    f'Claim: "{fc.claim_reviewed}" | URL: {fc.url}'
                )
        else:
            lines.append("\nExisting Fact-Checks: None found.")

        if self.corroborating_articles:
            lines.append(
                f"\nCorroborating News Articles ({len(self.corroborating_articles)} articles "
                f"across {self.source_count} unique source(s)):"
            )
            for idx, art in enumerate(self.corroborating_articles, start=1):
                snippet_part = f" — {art.snippet}" if art.snippet else ""
                lines.append(
                    f"  {idx}. [{art.source} | {art.published_at}] {art.title}{snippet_part} "
                    f"(URL: {art.url})"
                )
        else:
            lines.append("\nCorroborating News Articles: None found.")

        if self.similar_past_claims:
            lines.append(f"\nSimilar Previously Checked Claims ({len(self.similar_past_claims)} found):")
            for idx, item in enumerate(self.similar_past_claims, start=1):
                sim_pct = f"{float(item.get('similarity', 0.0)) * 100:.1f}%"
                date_str = item.get("date", "")
                date_part = f", checked {date_str}" if date_str else ""
                lines.append(
                    f'  {idx}. "{item.get("claim", "")}" -> Verdict: {item.get("verdict", "UNKNOWN")} '
                    f"(similarity: {sim_pct}{date_part})"
                )
        else:
            lines.append("\nSimilar Previously Checked Claims: None found.")

        if self.errors:
            lines.append(f"\nRetrieval Notes/Errors: {'; '.join(self.errors)}")

        return "\n".join(lines)


# ─── Google Fact Check Tools API ─────────────────────────────────────────────

GOOGLE_FACTCHECK_URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"


def search_factchecks(query: str, api_key: str, language: str = "en") -> List[FactCheck]:
    """
    Query the Google Fact Check Tools API.

    API docs: https://developers.google.com/fact-check/tools/api/reference/rest/v1alpha1/claims/search

    Args:
        query: The claim/headline to search for.
        api_key: Google Cloud API key with Fact Check Tools API enabled.
        language: Language code (default "en").

    Returns:
        List of FactCheck objects.
    """
    if not query or not query.strip() or not api_key:
        return []

    params = {
        "query": query.strip(),
        "key": api_key,
        "languageCode": language,
    }

    try:
        response = requests.get(GOOGLE_FACTCHECK_URL, params=params, timeout=10)
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        logger.warning("Google Fact Check API request failed: %s", exc)
        return []

    results: List[FactCheck] = []
    for claim in payload.get("claims", []) or []:
        claim_text = claim.get("text", "")
        for review in claim.get("claimReview", []) or []:
            publisher_info = review.get("publisher") or {}
            publisher_name = (
                publisher_info.get("name", "Unknown")
                if isinstance(publisher_info, dict)
                else str(publisher_info)
            )
            results.append(
                FactCheck(
                    claim_reviewed=claim_text,
                    rating=review.get("textualRating", "Unknown"),
                    publisher=publisher_name,
                    url=review.get("url", ""),
                    review_date=review.get("reviewDate", ""),
                )
            )

    return results


# ─── News API (newsapi.org) ──────────────────────────────────────────────────

NEWSAPI_URL = "https://newsapi.org/v2/everything"


def search_news_articles(
    query: str,
    api_key: str,
    days_back: int = 7,
    max_results: int = 5,
) -> List[NewsCorroboration]:
    """
    Search recent news articles for corroboration.

    API docs: https://newsapi.org/docs/endpoints/everything

    Args:
        query: The claim/headline to search for.
        api_key: NewsAPI.org API key.
        days_back: How far back to search (default 7 days).
        max_results: Max articles to return (default 5).

    Returns:
        List of NewsCorroboration objects.
    """
    if not query or not query.strip() or not api_key:
        return []

    from_date = (datetime.now(timezone.utc) - timedelta(days=days_back)).strftime("%Y-%m-%d")
    params = {
        "q": query.strip()[:100],
        "from": from_date,
        "sortBy": "relevancy",
        "pageSize": max_results,
        "language": "en",
        "apiKey": api_key,
    }

    try:
        response = requests.get(NEWSAPI_URL, params=params, timeout=10)
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        logger.warning("NewsAPI request failed: %s", exc)
        return []

    if payload.get("status") == "error":
        logger.warning("NewsAPI returned error status: %s", payload.get("message", "unknown error"))
        return []

    results: List[NewsCorroboration] = []
    for article in (payload.get("articles", []) or [])[:max_results]:
        source_info = article.get("source") or {}
        source_name = (
            source_info.get("name", "Unknown")
            if isinstance(source_info, dict)
            else str(source_info)
        )
        results.append(
            NewsCorroboration(
                title=article.get("title") or "",
                source=source_name,
                url=article.get("url") or "",
                published_at=article.get("publishedAt") or "",
                snippet=article.get("description") or "",
            )
        )

    return results


# ─── Shared Sentence-Transformer Singleton ───────────────────────────────────

_SHARED_ENCODERS: Dict[str, Any] = {}
_SHARED_ENCODER_FAILED: Dict[str, bool] = {}
_ENCODER_LOCK = threading.Lock()


def get_sentence_transformer(model_name: str = "all-MiniLM-L6-v2"):
    """
    Return a process-wide singleton SentenceTransformer for `model_name`.

    Thread-safe and lazily initialized so `all-MiniLM-L6-v2` is only loaded
    once across EvidenceService, LiveWebScraperService, and BridgingService.
    Returns None if sentence-transformers is unavailable or loading fails.
    """
    if model_name in _SHARED_ENCODERS:
        return _SHARED_ENCODERS[model_name]
    if _SHARED_ENCODER_FAILED.get(model_name):
        return None

    with _ENCODER_LOCK:
        if model_name in _SHARED_ENCODERS:
            return _SHARED_ENCODERS[model_name]
        if _SHARED_ENCODER_FAILED.get(model_name):
            return None

        try:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading shared sentence-transformers model '%s'...", model_name)
            encoder = SentenceTransformer(model_name)
            _SHARED_ENCODERS[model_name] = encoder
            return encoder
        except ImportError:
            logger.warning("sentence-transformers not installed. Semantic similarity disabled.")
            _SHARED_ENCODER_FAILED[model_name] = True
            return None
        except Exception as exc:
            logger.warning("Failed to load sentence-transformers model '%s': %s", model_name, exc)
            _SHARED_ENCODER_FAILED[model_name] = True
            return None


# ─── Local Vector Store (Sentence Similarity) ───────────────────────────────

class ClaimVectorStore:
    """
    Simple local vector store using sentence-transformers embeddings.
    Stores previously checked claims and their verdicts.
    Backed by a JSON file for persistence (no external DB needed).
    """

    def __init__(
        self,
        store_path: str = "data/claim_store.json",
        model_name: str = "all-MiniLM-L6-v2",
    ):
        self.store_path = Path(store_path)
        self.model_name = model_name
        self._model = None
        self._model_unavailable = False
        self.claims: List[Dict[str, Any]] = []
        self._embeddings_matrix: Optional[np.ndarray] = None
        self._load_store()

    @property
    def model(self):
        """Lazily load and return the SentenceTransformer model (or None if unavailable)."""
        if self._model is None and not self._model_unavailable:
            self._model = self._load_model()
        return self._model

    @model.setter
    def model(self, value) -> None:
        self._model = value
        self._model_unavailable = value is None

    def _load_model(self):
        """Return the shared singleton SentenceTransformer model on first use."""
        encoder = get_sentence_transformer(self.model_name)
        if encoder is None:
            self._model_unavailable = True
        return encoder

    def _load_store(self) -> None:
        """Load persisted claims from JSON if present."""
        if not self.store_path.exists():
            self.claims = []
            self._embeddings_matrix = None
            return

        try:
            with self.store_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                self.claims = [
                    item for item in data
                    if isinstance(item, dict) and "claim" in item and "embedding" in item
                ]
            else:
                logger.warning("Unexpected format in %s; initializing empty claim store.", self.store_path)
                self.claims = []
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Failed to load claim store from %s: %s", self.store_path, exc)
            self.claims = []

        self._rebuild_matrix()

    def _rebuild_matrix(self) -> None:
        """Pre-compute numpy matrix of stored claim embeddings for fast cosine similarity."""
        if not self.claims:
            self._embeddings_matrix = None
            return
        try:
            self._embeddings_matrix = np.asarray(
                [item["embedding"] for item in self.claims],
                dtype=np.float32,
            )
        except (KeyError, TypeError, ValueError) as exc:
            logger.warning("Failed to build embeddings matrix: %s", exc)
            self._embeddings_matrix = None

    def _save_store(self) -> None:
        """Persist claims list to disk as JSON."""
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        with self.store_path.open("w", encoding="utf-8") as f:
            json.dump(self.claims, f, indent=2)

    def add_claim(self, claim: str, verdict: str) -> bool:
        """
        Encode and persist a verified claim with its verdict.

        Returns:
            True if the claim was saved, False if the embedding model is unavailable.
        """
        encoder = self.model
        if encoder is None:
            logger.warning("Cannot add claim to vector store: embedding model unavailable.")
            return False

        raw_emb = encoder.encode(claim)
        embedding = raw_emb.tolist() if hasattr(raw_emb, "tolist") else list(raw_emb)

        self.claims.append(
            {
                "claim": claim,
                "verdict": verdict,
                "date": datetime.now(timezone.utc).date().isoformat(),
                "embedding": embedding,
            }
        )
        self._rebuild_matrix()
        self._save_store()
        return True

    def find_similar(
        self,
        query: str,
        top_k: int = 3,
        threshold: float = 0.7,
    ) -> List[Dict[str, Any]]:
        """
        Find stored claims with cosine similarity >= threshold.

        Returns:
            List of dicts with keys: claim, verdict, similarity, date.
        """
        if not self.claims or self._embeddings_matrix is None or len(self._embeddings_matrix) == 0:
            return []

        encoder = self.model
        if encoder is None:
            return []

        query_emb = np.asarray(encoder.encode(query), dtype=np.float32).reshape(-1)
        query_norm = float(np.linalg.norm(query_emb))
        if query_norm == 0.0:
            return []

        matrix = self._embeddings_matrix
        matrix_norms = np.linalg.norm(matrix, axis=1)
        safe_norms = np.where(matrix_norms == 0.0, 1.0, matrix_norms)
        similarities = (matrix @ query_emb) / (safe_norms * query_norm)
        similarities = np.where(matrix_norms == 0.0, 0.0, similarities)

        matches: List[Dict[str, Any]] = []
        for idx, sim in enumerate(similarities):
            sim_val = float(sim)
            if sim_val >= threshold:
                item = self.claims[idx]
                matches.append(
                    {
                        "claim": item["claim"],
                        "verdict": item.get("verdict", "UNKNOWN"),
                        "similarity": round(sim_val, 4),
                        "date": item.get("date", ""),
                    }
                )

        matches.sort(key=lambda x: x["similarity"], reverse=True)
        return matches[:top_k]


# ─── Main Retrieval Function ────────────────────────────────────────────────

_claim_store: Optional[ClaimVectorStore] = None


def _get_claim_store() -> Optional[ClaimVectorStore]:
    """Return the singleton ClaimVectorStore initialized from config.yaml defaults."""
    global _claim_store
    if _claim_store is None:
        cfg = _load_evidence_config()
        try:
            _claim_store = ClaimVectorStore(
                store_path=str(cfg["claim_store_path"]),
                model_name=str(cfg["similarity_model"]),
            )
        except ImportError:
            logger.warning("sentence-transformers not installed. Claim similarity search disabled.")
            return None
    return _claim_store


def retrieve_evidence(headline: str) -> EvidencePacket:
    """
    Main entry point. Retrieves evidence from all available sources.

    Reads config defaults from config.yaml (if present) and API keys from
    environment variables:
      - GOOGLE_FACTCHECK_API_KEY
      - NEWSAPI_KEY

    Missing API keys skip their corresponding external source without raising errors.
    """
    t0 = time.perf_counter()
    packet = EvidencePacket(query=headline)
    cfg = _load_evidence_config()

    if cfg.get("google_factcheck_enabled", True):
        factcheck_key = os.environ.get("GOOGLE_FACTCHECK_API_KEY", "").strip()
        if factcheck_key:
            try:
                fact_checks = search_factchecks(headline, factcheck_key)
                packet.fact_checks = fact_checks
                packet.has_existing_factcheck = len(fact_checks) > 0
            except Exception as exc:
                logger.warning("Fact-check retrieval failed: %s", exc)
                packet.errors.append(f"factcheck: {exc}")

    if cfg.get("newsapi_enabled", True):
        newsapi_key = os.environ.get("NEWSAPI_KEY", "").strip()
        if newsapi_key:
            try:
                articles = search_news_articles(
                    headline,
                    newsapi_key,
                    days_back=int(cfg.get("newsapi_days_back", 7)),
                    max_results=int(cfg.get("newsapi_max_results", 5)),
                )
                packet.corroborating_articles = articles
                packet.source_count = len({a.source for a in articles if a.source})
            except Exception as exc:
                logger.warning("NewsAPI retrieval failed: %s", exc)
                packet.errors.append(f"newsapi: {exc}")

    try:
        store = _get_claim_store()
        if store is not None:
            packet.similar_past_claims = store.find_similar(
                headline,
                threshold=float(cfg.get("similarity_threshold", 0.7)),
            )
    except Exception as exc:
        logger.warning("Claim similarity lookup failed: %s", exc)
        packet.errors.append(f"claim_store: {exc}")

    packet.retrieval_time_ms = round((time.perf_counter() - t0) * 1000, 2)
    return packet
