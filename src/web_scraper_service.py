"""
FraudSpotter 2.0 — Live Web Scraping & Semantic Grounding Service
==================================================================
API-key-free live web retrieval and dense semantic grounding using:
  1. Clickbait-stripped entity/query extraction
  2. DuckDuckGo text + news search (via `ddgs`)
  3. Concurrent `aiohttp` page fetching with strict 3.0s per-URL timeout
  4. `trafilatura` HTML boilerplate stripping (with `BeautifulSoup4` `<p>` fallback)
  5. Shared `all-MiniLM-L6-v2` cosine similarity ranking + domain-diversity capping
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import aiohttp
import numpy as np
import yaml

from src.evidence_service import get_sentence_transformer

logger = logging.getLogger("fraudspotter.web_scraper")

DEFAULT_SCRAPER_CONFIG: Dict[str, Any] = {
    "max_search_results": 10,
    "url_timeout_sec": 3.0,
    "min_similarity": 0.45,
    "min_distinct_domains": 2,
    "top_k_passages": 5,
    "max_chunks_per_domain": 2,
    "similarity_model": "all-MiniLM-L6-v2",
}

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36 FraudSpotter/2.0"
)

_CLICKBAIT_PREFIX_RE = re.compile(
    r"^\s*(?:breaking(?:\s+news)?|urgent|shocking|bombshell|exclusive|alert|"
    r"watch|must\s+read|exposed|leaked|confirmed|update)\s*[:\-–—|!]+\s*",
    flags=re.IGNORECASE,
)
_NOISE_PHRASES_RE = re.compile(
    r"\b(?:you\s+won't\s+believe|what\s+happens\s+next|share\s+before\s+deleted|"
    r"mainstream\s+media\s+won't\s+tell\s+you|they\s+don't\s+want\s+you\s+to\s+know|"
    r"click\s+here|read\s+more)\b",
    flags=re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def _load_scraper_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Load `v2_pipeline.scraper` settings from config.yaml with safe defaults."""
    cfg = dict(DEFAULT_SCRAPER_CONFIG)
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
                if isinstance(evidence_cfg, dict) and evidence_cfg.get("similarity_model"):
                    cfg["similarity_model"] = str(evidence_cfg["similarity_model"])
                v2_cfg = parsed.get("v2_pipeline")
                if isinstance(v2_cfg, dict) and isinstance(v2_cfg.get("scraper"), dict):
                    cfg.update(v2_cfg["scraper"])
            except Exception as exc:
                logger.warning("Failed to read v2 scraper config from %s: %s", path, exc)
            break
    return cfg


@dataclass
class ScrapedPassage:
    """A single semantically ranked passage extracted from a live web page."""

    url: str
    domain: str
    title: str
    snippet: str
    similarity: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class WebEvidenceResult:
    """Structured output of the live web scraping and semantic grounding stage."""

    query: str
    passages: List[ScrapedPassage] = field(default_factory=list)
    distinct_domains_count: int = 0
    sufficient: bool = False
    scrape_latency_ms: float = 0.0
    candidate_urls_count: int = 0
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "passages": [p.to_dict() for p in self.passages],
            "distinct_domains_count": self.distinct_domains_count,
            "sufficient": self.sufficient,
            "scrape_latency_ms": self.scrape_latency_ms,
            "candidate_urls_count": self.candidate_urls_count,
            "errors": list(self.errors),
        }

    def to_llm_context(self) -> str:
        """Format top scraped passages for the LLM judge prompt."""
        if not self.passages:
            return f'Live Web Grounding Query: "{self.query}"\nNo high-similarity live web passages retrieved.'

        lines = [
            f'Live Web Grounding Query: "{self.query}" '
            f"(distinct_domains>={self.distinct_domains_count}, sufficient={self.sufficient}):"
        ]
        for idx, p in enumerate(self.passages, start=1):
            lines.append(
                f"  {idx}. [{p.domain} | sim={p.similarity:.3f}] {p.title}\n"
                f'     Excerpt: "{p.snippet}"\n'
                f"     URL: {p.url}"
            )
        return "\n".join(lines)


def _extract_domain(url: str) -> str:
    """Normalize a URL to its lowercase root host (stripping leading `www.`)."""
    try:
        netloc = urlparse(url).netloc.lower().strip()
    except Exception:
        return ""
    if ":" in netloc:
        netloc = netloc.split(":", 1)[0]
    if netloc.startswith("www."):
        netloc = netloc[4:]
    return netloc


def extract_search_query(headline: str) -> str:
    """
    Strip clickbait prefixes, URLs, excessive punctuation, and sensational noise
    to produce a clean factual search query.
    """
    if not headline or not isinstance(headline, str):
        return ""

    cleaned = headline.strip()
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", cleaned)
    # Strip repeated clickbait prefixes (e.g. "BREAKING: SHOCKING: ...")
    for _ in range(3):
        updated = _CLICKBAIT_PREFIX_RE.sub("", cleaned)
        if updated == cleaned:
            break
        cleaned = updated

    cleaned = _NOISE_PHRASES_RE.sub(" ", cleaned)
    cleaned = re.sub(r"[#@|*~^]+", " ", cleaned)
    cleaned = re.sub(r"[!?]{2,}", " ", cleaned)
    cleaned = re.sub(r"[\"“”‘’()\[\]{}]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .,:;-!?")

    # Lowercase strictly ALL-CAPS words >= 4 chars (unless known acronym <= 5 like NASA/WHO)
    tokens = cleaned.split()
    normalized_tokens: List[str] = []
    for tok in tokens:
        if tok.isupper() and len(tok) > 5:
            normalized_tokens.append(tok.lower())
        else:
            normalized_tokens.append(tok)

    result = " ".join(normalized_tokens[:16]).strip()
    return result or headline.strip()[:120]


def extract_clean_text(html: str) -> str:
    """
    Strip HTML boilerplate using `trafilatura.extract()`, falling back to
    `BeautifulSoup4` paragraph extraction if `trafilatura` returns empty.
    """
    if not html or not html.strip():
        return ""

    extracted = ""
    try:
        import trafilatura

        extracted = trafilatura.extract(
            html,
            include_comments=False,
            include_tables=False,
            no_fallback=False,
        ) or ""
    except Exception as exc:
        logger.debug("trafilatura extraction failed, falling back to BS4: %s", exc)

    if len(extracted.strip()) >= 60:
        return extracted.strip()

    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside"]):
            tag.decompose()
        paragraphs = [
            re.sub(r"\s+", " ", p.get_text(" ", strip=True)).strip()
            for p in soup.find_all("p")
        ]
        joined = " ".join(p for p in paragraphs if len(p) >= 20)
        if joined:
            return joined.strip()
        body = soup.get_text(" ", strip=True)
        return re.sub(r"\s+", " ", body).strip()
    except Exception as exc:
        logger.debug("BeautifulSoup fallback extraction failed: %s", exc)
        return extracted.strip()


def chunk_text_passages(
    text: str,
    min_chars: int = 60,
    max_chars: int = 500,
) -> List[str]:
    """
    Split clean body text into 2-3 sentence chunks within [min_chars, max_chars].
    """
    if not text or not text.strip():
        return []

    normalized = re.sub(r"\s+", " ", text).strip()
    raw_sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(normalized) if s.strip()]
    if not raw_sentences:
        raw_sentences = [normalized]

    # Break any over-long sentence cleanly at word boundaries
    sentences: List[str] = []
    for sent in raw_sentences:
        if len(sent) <= max_chars:
            sentences.append(sent)
        else:
            words = sent.split()
            buf: List[str] = []
            cur_len = 0
            for w in words:
                add_len = len(w) + (1 if buf else 0)
                if cur_len + add_len > max_chars and buf:
                    sentences.append(" ".join(buf))
                    buf = [w]
                    cur_len = len(w)
                else:
                    buf.append(w)
                    cur_len += add_len
            if buf:
                sentences.append(" ".join(buf))

    chunks: List[str] = []
    idx = 0
    n = len(sentences)
    while idx < n:
        # Target 2-3 sentences per chunk without exceeding max_chars
        selected: List[str] = []
        cur_len = 0
        count = 0
        while idx + count < n and count < 3:
            cand = sentences[idx + count]
            add_len = len(cand) + (1 if selected else 0)
            if selected and cur_len + add_len > max_chars:
                break
            selected.append(cand)
            cur_len += add_len
            count += 1
            if count >= 2 and cur_len >= min_chars:
                # Check if adding a 3rd sentence fits comfortably
                if idx + count < n:
                    next_s = sentences[idx + count]
                    if cur_len + 1 + len(next_s) <= max_chars:
                        continue
                break

        chunk = " ".join(selected).strip()
        if len(chunk) >= min_chars:
            chunks.append(chunk[:max_chars])
        elif chunks and len(chunks[-1]) + 1 + len(chunk) <= max_chars:
            chunks[-1] = f"{chunks[-1]} {chunk}".strip()

        idx += max(1, count)

    return chunks


class LiveWebScraperService:
    """
    Concurrent DuckDuckGo + aiohttp live web scraper with shared MiniLM ranking
    and domain-diversity filtering.
    """

    def __init__(self, config_path: str = "config.yaml") -> None:
        cfg = _load_scraper_config(config_path)
        self.max_search_results: int = int(cfg.get("max_search_results", 10))
        self.url_timeout_sec: float = float(cfg.get("url_timeout_sec", 3.0))
        self.min_similarity: float = float(cfg.get("min_similarity", 0.65))
        self.min_distinct_domains: int = int(cfg.get("min_distinct_domains", 3))
        self.top_k_passages: int = int(cfg.get("top_k_passages", 5))
        self.max_chunks_per_domain: int = int(cfg.get("max_chunks_per_domain", 2))
        self.model_name: str = str(cfg.get("similarity_model", "all-MiniLM-L6-v2"))
        self._encoder = None

    @property
    def encoder(self):
        """Lazily fetch the process-wide shared all-MiniLM-L6-v2 model."""
        if self._encoder is None:
            self._encoder = get_sentence_transformer(self.model_name)
        return self._encoder

    @encoder.setter
    def encoder(self, value) -> None:
        self._encoder = value

    def _search_ddg_sync(self, query: str) -> List[Dict[str, str]]:
        """Query DuckDuckGo text and news endpoints synchronously (called via threadpool)."""
        if not query:
            return []

        ddgs_cls = None
        try:
            from ddgs import DDGS

            ddgs_cls = DDGS
        except ImportError:
            try:
                from duckduckgo_search import DDGS

                ddgs_cls = DDGS
            except ImportError:
                logger.warning("Neither ddgs nor duckduckgo_search is installed.")
                return []

        raw_results: List[Dict[str, Any]] = []
        try:
            client = ddgs_cls(timeout=max(2, int(self.url_timeout_sec) + 2))
        except TypeError:
            client = ddgs_cls()

        for method_name in ("news", "text"):
            try:
                method = getattr(client, method_name, None)
                if method is None:
                    continue
                items = method(query, max_results=self.max_search_results) or []
                if isinstance(items, list):
                    raw_results.extend(items)
            except Exception as exc:
                logger.debug("DuckDuckGo %s search failed for '%s': %s", method_name, query, exc)

        deduped: List[Dict[str, str]] = []
        seen_urls = set()
        seen_domains: Dict[str, int] = {}

        for item in raw_results:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url") or item.get("href") or "").strip()
            if not url or not url.startswith(("http://", "https://")) or url in seen_urls:
                continue
            domain = _extract_domain(url)
            if not domain:
                continue
            # Keep candidate pool diverse across domains (at most 2 URLs per domain)
            if seen_domains.get(domain, 0) >= 2:
                continue

            seen_urls.add(url)
            seen_domains[domain] = seen_domains.get(domain, 0) + 1
            deduped.append(
                {
                    "url": url,
                    "domain": domain,
                    "title": str(item.get("title") or domain).strip(),
                    "search_snippet": str(item.get("body") or item.get("snippet") or "").strip(),
                }
            )
            if len(deduped) >= self.max_search_results:
                break

        return deduped

    async def _fetch_single_url(
        self,
        session: aiohttp.ClientSession,
        candidate: Dict[str, str],
    ) -> Optional[Tuple[Dict[str, str], str]]:
        """Fetch a single URL with strict per-URL timeout, skipping failures silently."""
        url = candidate["url"]
        timeout = aiohttp.ClientTimeout(total=self.url_timeout_sec)
        try:
            async with session.get(url, timeout=timeout, allow_redirects=True) as resp:
                if resp.status >= 400:
                    return None
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if ctype and "html" not in ctype and "text/" not in ctype:
                    return None
                raw_bytes = await resp.content.read(512 * 1024)
                encoding = resp.charset or "utf-8"
                html = raw_bytes.decode(encoding, errors="replace")
                return candidate, html
        except (asyncio.TimeoutError, aiohttp.ClientError, Exception) as exc:
            logger.debug("Skipping URL %s (%s)", url, type(exc).__name__)
            return None

    async def _fetch_all_candidates(
        self,
        candidates: List[Dict[str, str]],
    ) -> List[Tuple[Dict[str, str], str]]:
        """Fetch all candidate URLs concurrently via aiohttp."""
        if not candidates:
            return []

        headers = {
            "User-Agent": DEFAULT_USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }
        connector = aiohttp.TCPConnector(limit=10, ssl=False)
        async with aiohttp.ClientSession(headers=headers, connector=connector) as session:
            tasks = [self._fetch_single_url(session, c) for c in candidates]
            results = await asyncio.gather(*tasks, return_exceptions=True)

        fetched: List[Tuple[Dict[str, str], str]] = []
        for res in results:
            if isinstance(res, tuple) and res[1]:
                fetched.append(res)
        return fetched

    def _compute_similarities(self, query: str, snippets: List[str]) -> List[float]:
        """Compute vectorized cosine similarity between `query` and candidate `snippets`."""
        if not snippets:
            return []

        encoder = self.encoder
        if encoder is not None:
            try:
                q_vec = np.asarray(encoder.encode(query), dtype=np.float32).reshape(-1)
                d_mat = np.asarray(encoder.encode(snippets), dtype=np.float32)
                if d_mat.ndim == 1:
                    d_mat = d_mat.reshape(1, -1)

                q_norm = float(np.linalg.norm(q_vec))
                if q_norm == 0.0:
                    return [0.0] * len(snippets)

                d_norms = np.linalg.norm(d_mat, axis=1)
                safe_d_norms = np.where(d_norms == 0.0, 1.0, d_norms)
                sims = (d_mat @ q_vec) / (safe_d_norms * q_norm)
                sims = np.where(d_norms == 0.0, 0.0, sims)
                return [round(float(max(0.0, min(1.0, s))), 4) for s in sims]
            except Exception as exc:
                logger.warning("Encoder similarity failed; using lexical fallback: %s", exc)

        # Lightweight lexical Jaccard fallback if sentence-transformers is unavailable
        q_tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
        if not q_tokens:
            return [0.0] * len(snippets)
        scores: List[float] = []
        for snip in snippets:
            s_tokens = set(re.findall(r"[a-z0-9]+", snip.lower()))
            if not s_tokens:
                scores.append(0.0)
            else:
                scores.append(round(len(q_tokens & s_tokens) / len(q_tokens | s_tokens), 4))
        return scores

    def _rank_and_filter_passages(
        self,
        query: str,
        raw_passages: List[Dict[str, str]],
    ) -> Tuple[List[ScrapedPassage], int]:
        """
        Score all candidate passages, count distinct domains above `min_similarity`,
        and apply per-domain cap while picking Top-K passages.
        """
        if not raw_passages:
            return [], 0

        snippets = [p["snippet"] for p in raw_passages]
        sims = self._compute_similarities(query, snippets)

        scored: List[ScrapedPassage] = []
        for meta, sim in zip(raw_passages, sims):
            scored.append(
                ScrapedPassage(
                    url=meta["url"],
                    domain=meta["domain"],
                    title=meta["title"],
                    snippet=meta["snippet"],
                    similarity=sim,
                )
            )

        scored.sort(key=lambda p: p.similarity, reverse=True)

        qualified_domains = {
            p.domain for p in scored if p.domain and p.similarity >= self.min_similarity
        }

        min_relevant_floor = max(0.30, self.min_similarity * 0.70)
        selected: List[ScrapedPassage] = []
        domain_counts: Dict[str, int] = {}
        seen_snippets = set()
        for passage in scored:
            if passage.similarity < min_relevant_floor:
                continue
            if passage.snippet in seen_snippets:
                continue
            count = domain_counts.get(passage.domain, 0)
            if count >= self.max_chunks_per_domain:
                continue
            seen_snippets.add(passage.snippet)
            domain_counts[passage.domain] = count + 1
            selected.append(passage)
            if len(selected) >= self.top_k_passages:
                break

        return selected, len(qualified_domains)

    async def async_scrape_claim(self, headline: str) -> WebEvidenceResult:
        """Asynchronously search, fetch, strip, chunk, and rank live web passages."""
        t0 = time.perf_counter()
        query = extract_search_query(headline)
        result = WebEvidenceResult(query=query)

        if not query:
            result.scrape_latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            return result

        try:
            candidates = await asyncio.to_thread(self._search_ddg_sync, query)
        except Exception as exc:
            logger.warning("Web search failed for '%s': %s", query, exc)
            result.errors.append(f"search: {exc}")
            result.scrape_latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            return result

        result.candidate_urls_count = len(candidates)
        if not candidates:
            result.scrape_latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            return result

        try:
            fetched_pages = await self._fetch_all_candidates(candidates)
        except Exception as exc:
            logger.warning("Concurrent URL fetch failed: %s", exc)
            result.errors.append(f"fetch: {exc}")
            fetched_pages = []

        raw_passages: List[Dict[str, str]] = []
        for candidate, html in fetched_pages:
            body_text = extract_clean_text(html)
            chunks = chunk_text_passages(body_text)
            # Fall back to search snippet only if page text yielded no chunks and snippet is substantial
            if not chunks and len(candidate.get("search_snippet", "")) >= 60:
                chunks = [candidate["search_snippet"][:500]]
            for chunk in chunks:
                raw_passages.append(
                    {
                        "url": candidate["url"],
                        "domain": candidate["domain"],
                        "title": candidate["title"],
                        "snippet": chunk,
                    }
                )

        if raw_passages:
            top_passages, distinct_domains = self._rank_and_filter_passages(
                query, raw_passages
            )
            result.passages = top_passages
            result.distinct_domains_count = distinct_domains
            result.sufficient = distinct_domains >= self.min_distinct_domains

        result.scrape_latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return result

    def scrape_claim(self, headline: str) -> WebEvidenceResult:
        """Synchronous convenience wrapper around `async_scrape_claim`."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.async_scrape_claim(headline))

        # If called inside an active event loop, execute in a worker thread.
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, self.async_scrape_claim(headline)).result()


_web_scraper_service: Optional[LiveWebScraperService] = None


def get_web_scraper_service() -> LiveWebScraperService:
    """Return singleton LiveWebScraperService."""
    global _web_scraper_service
    if _web_scraper_service is None:
        _web_scraper_service = LiveWebScraperService()
    return _web_scraper_service
