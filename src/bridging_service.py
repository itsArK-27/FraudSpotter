"""
FraudSpotter 2.0 — Automated X-Style Bridging Consensus Service
=================================================================
Implements:
  A. Public Interaction Collector & Stance Classifier (`collect_public_interactions`)
     - Fetches public discussion threads via Reddit JSON search + comments (3s timeout)
       or accepts injected `external_interactions` for replay / live demos.
     - Maps unique users' replies to r_{u,n} in {-1, 0, +1} via lexical cues +
       shared `all-MiniLM-L6-v2` prototype cosine similarity.
     - Persists historical (user_id, claim_id, rating) graph in `data/interaction_store.json`.
  B. PyTorch Biased Matrix Factorization (BMF) Bridging Solver (`BiasedMatrixFactorization`)
     - Exact X Community Notes formulation:
         r_hat_{u,n} = mu + i_u + i_n + f_u . f_n
         L = sum (r - r_hat)^2 + lambda_i (i_u^2 + i_n^2) + lambda_f (||f_u||^2 + ||f_n||^2)
       with lambda_i = 5 * lambda_f (0.15 vs 0.03) so partisan brigades are absorbed
       by f_u . f_n while genuine cross-partisan agreement elevates i_n.
  C. Offline X Community Notes TSV Replay Helper (`evaluate_x_tsv_sample`).
"""

from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import quote_plus

import aiohttp
import numpy as np
import torch
import yaml

from src.evidence_service import get_sentence_transformer
from src.web_scraper_service import extract_search_query

logger = logging.getLogger("fraudspotter.bridging")

DEFAULT_BRIDGING_CONFIG: Dict[str, Any] = {
    "min_interactions": 15,
    "latent_dim": 1,
    "lambda_intercept": 0.15,
    "lambda_factor": 0.03,
    "helpful_threshold": 0.40,
    "epochs": 300,
    "lr": 0.05,
    "interaction_store_path": "data/interaction_store.json",
    "similarity_model": "all-MiniLM-L6-v2",
    "reddit_timeout_sec": 3.0,
}

REDDIT_USER_AGENT = "FraudSpotterBot/2.0 (Academic Verification Research; CSE472)"

_CORROBORATE_ANCHORS = [
    "This is true and confirmed by official reports and credible news sources.",
    "Verified accurate, corroborated by multiple independent investigations.",
    "Yes, this actually happened and the primary source confirms it.",
]

_REFUTE_ANCHORS = [
    "This is fake news, misinformation, and has been debunked by fact-checkers.",
    "False claim, fabricated headline with no credible source or evidence.",
    "Completely untrue, misleading hoax that contradicts official records.",
]

_CORROBORATE_CUE_RE = re.compile(
    r"\b(?:confirmed|verified|true|accurate|corroborated|legit|factual|official\s+report|"
    r"reuters|associated\s+press|apnews|bbc|nasa\.gov|who\.int)\b",
    flags=re.IGNORECASE,
)
_REFUTE_CUE_RE = re.compile(
    r"\b(?:fake|false|hoax|debunked|misinformation|disinformation|fabricated|satire|"
    r"clickbait|untrue|bs|scam|snopes|politifact|factcheck|not\s+true|never\s+happened)\b",
    flags=re.IGNORECASE,
)


def _load_bridging_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Load `v2_pipeline.bridging` settings from config.yaml with safe defaults."""
    cfg = dict(DEFAULT_BRIDGING_CONFIG)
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
                if isinstance(v2_cfg, dict) and isinstance(v2_cfg.get("bridging"), dict):
                    cfg.update(v2_cfg["bridging"])
            except Exception as exc:
                logger.warning("Failed to read v2 bridging config from %s: %s", path, exc)
            break
    return cfg


def _claim_id_for_text(headline: str) -> str:
    """Create a deterministic short ID for a claim string."""
    norm = re.sub(r"\s+", " ", (headline or "").strip().lower())
    digest = hashlib.sha1(norm.encode("utf-8")).hexdigest()[:12]
    return f"claim_{digest}"


def _build_seed_interaction_graph() -> List[Dict[str, Any]]:
    """
    Build a balanced multi-user 2-faction baseline interaction graph so latent
    user factors f_u can be estimated immediately on first boot.
    """
    records: List[Dict[str, Any]] = []
    # 12 Faction-A users, 12 Faction-B users across 6 polarized baseline claims
    for claim_idx in range(1, 7):
        claim_id = f"seed_polarized_{claim_idx}"
        sign = 1.0 if claim_idx % 2 == 1 else -1.0
        for u in range(1, 13):
            records.append({"user_id": f"faction_a_{u}", "claim_id": claim_id, "rating": sign})
            records.append({"user_id": f"faction_b_{u}", "claim_id": claim_id, "rating": -sign})

    # 2 cross-partisan factual consensus claims where both factions agree
    for u in range(1, 13):
        records.append({"user_id": f"faction_a_{u}", "claim_id": "seed_consensus_real", "rating": 1.0})
        records.append({"user_id": f"faction_b_{u}", "claim_id": "seed_consensus_real", "rating": 1.0})
        records.append({"user_id": f"faction_a_{u}", "claim_id": "seed_consensus_fake", "rating": -1.0})
        records.append({"user_id": f"faction_b_{u}", "claim_id": "seed_consensus_fake", "rating": -1.0})

    return records


@dataclass
class BridgingConsensusResult:
    """Structured output from the Biased Matrix Factorization bridging solver."""

    claim_id: str
    interaction_count: int = 0
    unique_users: int = 0
    bridging_score: float = 0.0
    polarity_factor: float = 0.0
    consensus_status: str = "INSUFFICIENT_INTERACTIONS"
    cross_partisan_agreement: bool = False
    sufficient: bool = False
    latency_ms: float = 0.0
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_llm_context(self) -> str:
        """Format bridging consensus metrics for the LLM judge prompt."""
        return (
            f"X-Style Biased Matrix Factorization (BMF) Bridging Consensus:\n"
            f"  - Interactions: {self.interaction_count} (unique users: {self.unique_users})\n"
            f"  - Bridging Intercept (i_n): {self.bridging_score:+.4f}\n"
            f"  - Polarity Factor (f_n): {self.polarity_factor:+.4f}\n"
            f"  - Cross-Partisan Agreement: {self.cross_partisan_agreement}\n"
            f"  - Consensus Status: {self.consensus_status}"
        )


class BiasedMatrixFactorization:
    """
    Pure PyTorch implementation of X Community Notes Biased Matrix Factorization:
        r_hat_{u,n} = mu + i_u + i_n + f_u . f_n
    """

    def __init__(
        self,
        latent_dim: int = 1,
        lambda_intercept: float = 0.15,
        lambda_factor: float = 0.03,
        epochs: int = 300,
        lr: float = 0.05,
        seed: int = 42,
    ) -> None:
        self.latent_dim = int(latent_dim)
        self.lambda_intercept = float(lambda_intercept)
        self.lambda_factor = float(lambda_factor)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.seed = int(seed)

    def fit(
        self,
        interactions: Sequence[Tuple[str, str, float]],
    ) -> Dict[str, Any]:
        """
        Fit mu, i_u, i_n, f_u, f_n on (user_id, claim_id, rating) tuples.

        Uses deterministic SVD initialization and claim-balanced weighting followed
        by unit-RMS factor normalization so lambda_i = 5 * lambda_f reliably
        absorbs partisan brigades into f_u . f_n regardless of cohort size.
        """
        if not interactions:
            return {
                "mu": 0.0,
                "user_intercepts": {},
                "claim_intercepts": {},
                "user_factors": {},
                "claim_factors": {},
            }

        torch.manual_seed(self.seed)

        users = sorted({str(u) for u, _, _ in interactions})
        claims = sorted({str(c) for _, c, _ in interactions})
        u2i = {u: idx for idx, u in enumerate(users)}
        c2i = {c: idx for idx, c in enumerate(claims)}

        u_idx = torch.tensor([u2i[str(u)] for u, _, _ in interactions], dtype=torch.long)
        c_idx = torch.tensor([c2i[str(c)] for _, c, _ in interactions], dtype=torch.long)
        r_val = torch.tensor([float(r) for _, _, r in interactions], dtype=torch.float32)

        # Deterministic SVD initialization of latent user factors
        mat = torch.zeros((len(users), len(claims)), dtype=torch.float32)
        mat[u_idx, c_idx] = r_val
        rank = min(self.latent_dim, len(users), len(claims))
        f_u_init = torch.randn((len(users), self.latent_dim), dtype=torch.float32) * 0.1
        if rank >= 1:
            u_svd, s_svd, _ = torch.linalg.svd(mat, full_matrices=False)
            f_u_init[:, :rank] = u_svd[:, :rank] * torch.sqrt(s_svd[:rank].clamp(min=1e-4))
            rms = torch.sqrt((f_u_init ** 2).mean()).clamp(min=1e-4)
            f_u_init = f_u_init / rms

        mu = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))
        i_u = torch.nn.Parameter(torch.zeros(len(users), dtype=torch.float32))
        i_n = torch.nn.Parameter(torch.zeros(len(claims), dtype=torch.float32))
        f_u = torch.nn.Parameter(f_u_init.clone())
        f_n = torch.nn.Parameter(torch.zeros((len(claims), self.latent_dim), dtype=torch.float32))

        counts_per_claim = torch.bincount(c_idx, minlength=len(claims)).float().clamp(min=1.0)
        obs_weights = 1.0 / counts_per_claim[c_idx]

        li = self.lambda_intercept
        lf = self.lambda_factor

        phase1_epochs = max(50, self.epochs // 2)
        phase2_epochs = max(1, self.epochs - phase1_epochs)

        opt1 = torch.optim.Adam([mu, i_u, i_n, f_u, f_n], lr=self.lr)
        for _ in range(phase1_epochs):
            opt1.zero_grad()
            pred = mu + i_u[u_idx] + i_n[c_idx] + (f_u[u_idx] * f_n[c_idx]).sum(dim=-1)
            mse = (obs_weights * ((r_val - pred) ** 2)).sum()
            reg = li * ((mu ** 2).sum() + (i_u ** 2).sum() + (i_n ** 2).sum()) + lf * (
                (f_u ** 2).sum() + (f_n ** 2).sum()
            )
            (mse + reg).backward()
            opt1.step()

        with torch.no_grad():
            f_rms = torch.sqrt((f_u ** 2).mean()).clamp(min=1e-4)
            f_u.div_(f_rms)
            f_n.mul_(f_rms)

        opt2 = torch.optim.Adam([i_n, f_n], lr=self.lr)
        for _ in range(phase2_epochs):
            opt2.zero_grad()
            pred = (
                mu.detach()
                + i_u.detach()[u_idx]
                + i_n[c_idx]
                + (f_u.detach()[u_idx] * f_n[c_idx]).sum(dim=-1)
            )
            mse = (obs_weights * ((r_val - pred) ** 2)).sum()
            reg = li * (i_n ** 2).sum() + lf * (f_n ** 2).sum()
            (mse + reg).backward()
            opt2.step()

        i_u_vals = i_u.detach().cpu().numpy()
        i_n_vals = i_n.detach().cpu().numpy()
        f_u_vals = f_u.detach().cpu().numpy()
        f_n_vals = f_n.detach().cpu().numpy()

        return {
            "mu": round(float(mu.detach().item()), 4),
            "user_intercepts": {u: float(i_u_vals[idx]) for u, idx in u2i.items()},
            "claim_intercepts": {c: float(i_n_vals[idx]) for c, idx in c2i.items()},
            "user_factors": {
                u: (float(f_u_vals[idx, 0]) if self.latent_dim == 1 else f_u_vals[idx].tolist())
                for u, idx in u2i.items()
            },
            "claim_factors": {
                c: (float(f_n_vals[idx, 0]) if self.latent_dim == 1 else f_n_vals[idx].tolist())
                for c, idx in c2i.items()
            },
        }


class BridgingService:
    """
    Collects public stance interactions (Reddit JSON or injected interactions),
    persists historical ratings, and runs PyTorch BMF to estimate cross-partisan consensus.
    """

    def __init__(self, config_path: str = "config.yaml") -> None:
        cfg = _load_bridging_config(config_path)
        self.min_interactions: int = int(cfg.get("min_interactions", 15))
        self.latent_dim: int = int(cfg.get("latent_dim", 1))
        self.lambda_intercept: float = float(cfg.get("lambda_intercept", 0.15))
        self.lambda_factor: float = float(cfg.get("lambda_factor", 0.03))
        self.helpful_threshold: float = float(cfg.get("helpful_threshold", 0.40))
        self.epochs: int = int(cfg.get("epochs", 300))
        self.lr: float = float(cfg.get("lr", 0.05))
        self.store_path: Path = Path(str(cfg.get("interaction_store_path", "data/interaction_store.json")))
        self.model_name: str = str(cfg.get("similarity_model", "all-MiniLM-L6-v2"))
        self.reddit_timeout_sec: float = float(cfg.get("reddit_timeout_sec", 3.0))

        self._encoder = None
        self._anchor_vecs: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._history: List[Dict[str, Any]] = []
        self._load_or_seed_store()

    @property
    def encoder(self):
        """Lazily fetch the shared all-MiniLM-L6-v2 model."""
        if self._encoder is None:
            self._encoder = get_sentence_transformer(self.model_name)
        return self._encoder

    @encoder.setter
    def encoder(self, value) -> None:
        self._encoder = value
        self._anchor_vecs = None

    def _load_or_seed_store(self) -> None:
        """Load persisted interaction history, or seed baseline 2-faction graph if absent."""
        if self.store_path.exists():
            try:
                with self.store_path.open("r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list) and data:
                    self._history = [
                        {
                            "user_id": str(item["user_id"]),
                            "claim_id": str(item["claim_id"]),
                            "rating": float(item["rating"]),
                        }
                        for item in data
                        if isinstance(item, dict)
                        and "user_id" in item
                        and "claim_id" in item
                        and "rating" in item
                    ]
                    if self._history:
                        return
            except Exception as exc:
                logger.warning("Failed to read interaction store %s: %s", self.store_path, exc)

        self._history = _build_seed_interaction_graph()
        self._save_store()

    def _save_store(self) -> None:
        """Persist interaction tuples to disk."""
        try:
            self.store_path.parent.mkdir(parents=True, exist_ok=True)
            with self.store_path.open("w", encoding="utf-8") as f:
                json.dump(self._history, f, indent=2)
        except OSError as exc:
            logger.warning("Failed to save interaction store %s: %s", self.store_path, exc)

    def _get_anchor_embeddings(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Encode corroboration and refutation anchor prototypes once using shared encoder."""
        if self._anchor_vecs is not None:
            return self._anchor_vecs
        encoder = self.encoder
        if encoder is None:
            return None
        try:
            pos = np.asarray(encoder.encode(_CORROBORATE_ANCHORS), dtype=np.float32)
            neg = np.asarray(encoder.encode(_REFUTE_ANCHORS), dtype=np.float32)
            pos_mean = pos.mean(axis=0)
            neg_mean = neg.mean(axis=0)
            pos_norm = float(np.linalg.norm(pos_mean))
            neg_norm = float(np.linalg.norm(neg_mean))
            if pos_norm == 0.0 or neg_norm == 0.0:
                return None
            self._anchor_vecs = (pos_mean / pos_norm, neg_mean / neg_norm)
            return self._anchor_vecs
        except Exception as exc:
            logger.debug("Anchor embedding initialization failed: %s", exc)
            return None

    def classify_stance(self, comment_text: str) -> int:
        """
        Map a public comment/reply to r_{u,n} in {-1, 0, +1}.
        Combines lexical corroboration/refutation cues with shared MiniLM prototype
        cosine similarity. Neutral/off-topic replies return 0.
        """
        text = (comment_text or "").strip()
        if len(text) < 4:
            return 0

        pos_hits = len(_CORROBORATE_CUE_RE.findall(text))
        neg_hits = len(_REFUTE_CUE_RE.findall(text))
        lexical_score = float(pos_hits - neg_hits)

        emb_score = 0.0
        anchors = self._get_anchor_embeddings()
        encoder = self.encoder
        if anchors is not None and encoder is not None:
            try:
                vec = np.asarray(encoder.encode(text[:500]), dtype=np.float32).reshape(-1)
                norm = float(np.linalg.norm(vec))
                if norm > 0.0:
                    vec = vec / norm
                    pos_anchor, neg_anchor = anchors
                    emb_score = float(np.dot(vec, pos_anchor) - np.dot(vec, neg_anchor))
            except Exception:
                emb_score = 0.0

        combined = 0.35 * lexical_score + 1.5 * emb_score
        if combined >= 0.12:
            return 1
        if combined <= -0.12:
            return -1
        return 0

    async def _fetch_reddit_comments(self, query: str) -> List[Dict[str, Any]]:
        """Query Reddit's public JSON search and thread comments with a strict timeout."""
        if not query:
            return []

        headers = {"User-Agent": REDDIT_USER_AGENT}
        timeout = aiohttp.ClientTimeout(total=self.reddit_timeout_sec)
        search_url = f"https://www.reddit.com/search.json?q={quote_plus(query)}&limit=4&sort=relevance"

        collected: List[Dict[str, Any]] = []
        seen_users = set()

        try:
            async with aiohttp.ClientSession(headers=headers, timeout=timeout) as session:
                async with session.get(search_url) as resp:
                    if resp.status != 200:
                        return []
                    search_data = await resp.json(content_type=None)

                children = (search_data.get("data") or {}).get("children") or []
                permalinks: List[str] = []
                for child in children[:4]:
                    post = (child or {}).get("data") or {}
                    author = str(post.get("author") or "").strip()
                    title = str(post.get("title") or "").strip()
                    selftext = str(post.get("selftext") or "").strip()
                    if author and author not in {"[deleted]", "AutoModerator"} and author not in seen_users:
                        seen_users.add(author)
                        collected.append(
                            {
                                "user_id": f"reddit_{author}",
                                "text": f"{title} {selftext[:300]}".strip(),
                            }
                        )
                    permalink = str(post.get("permalink") or "").strip()
                    if permalink:
                        permalinks.append(permalink)

                async def _get_thread(permalink: str) -> List[Dict[str, Any]]:
                    thread_url = f"https://www.reddit.com{permalink}.json?limit=25"
                    try:
                        async with session.get(thread_url) as tresp:
                            if tresp.status != 200:
                                return []
                            payload = await tresp.json(content_type=None)
                        if not isinstance(payload, list) or len(payload) < 2:
                            return []
                        comments = ((payload[1] or {}).get("data") or {}).get("children") or []
                        out: List[Dict[str, Any]] = []
                        for c in comments:
                            cdata = (c or {}).get("data") or {}
                            c_author = str(cdata.get("author") or "").strip()
                            c_body = str(cdata.get("body") or "").strip()
                            if c_author and c_body and c_author not in {"[deleted]", "AutoModerator"}:
                                out.append({"user_id": f"reddit_{c_author}", "text": c_body})
                        return out
                    except Exception:
                        return []

                if permalinks:
                    thread_lists = await asyncio.gather(
                        *[_get_thread(p) for p in permalinks[:3]],
                        return_exceptions=True,
                    )
                    for tlist in thread_lists:
                        if isinstance(tlist, list):
                            for item in tlist:
                                uid = item["user_id"]
                                if uid not in seen_users:
                                    seen_users.add(uid)
                                    collected.append(item)
        except (asyncio.TimeoutError, aiohttp.ClientError, Exception) as exc:
            logger.debug("Reddit public JSON lookup skipped/failed: %s", type(exc).__name__)
            return []

        return collected

    async def collect_public_interactions(
        self,
        headline: str,
        external_interactions: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[str, List[Tuple[str, str, float]], List[Tuple[str, str, float]]]:
        """
        Collect stance interactions for `headline`.

        Returns:
            (target_claim_id, target_interactions, extra_history_interactions)
        """
        target_claim_id = _claim_id_for_text(headline)
        target_interactions: List[Tuple[str, str, float]] = []
        extra_history: List[Tuple[str, str, float]] = []
        seen_target_users = set()

        if external_interactions is not None:
            for idx, item in enumerate(external_interactions):
                if not isinstance(item, dict):
                    continue
                user_id = str(item.get("user_id") or item.get("author") or f"ext_user_{idx}").strip()
                claim_id = str(item.get("claim_id") or target_claim_id).strip()

                raw_rating = item.get("rating")
                if raw_rating is None:
                    raw_rating = item.get("stance")
                if raw_rating is not None:
                    try:
                        val = float(raw_rating)
                    except (TypeError, ValueError):
                        val = 0.0
                    rating = 1.0 if val > 0 else (-1.0 if val < 0 else 0.0)
                else:
                    text_body = str(item.get("text") or item.get("comment") or item.get("body") or "")
                    rating = float(self.classify_stance(text_body))

                if rating == 0.0:
                    continue

                if claim_id == target_claim_id:
                    if user_id not in seen_target_users:
                        seen_target_users.add(user_id)
                        target_interactions.append((user_id, target_claim_id, rating))
                else:
                    extra_history.append((user_id, claim_id, rating))

            return target_claim_id, target_interactions, extra_history

        query = extract_search_query(headline)
        raw_comments = await self._fetch_reddit_comments(query)
        for item in raw_comments:
            uid = item["user_id"]
            if uid in seen_target_users:
                continue
            stance = self.classify_stance(item["text"])
            if stance == 0:
                continue
            seen_target_users.add(uid)
            target_interactions.append((uid, target_claim_id, float(stance)))

        return target_claim_id, target_interactions, extra_history

    async def async_evaluate_claim(
        self,
        headline: str,
        external_interactions: Optional[List[Dict[str, Any]]] = None,
        persist: bool = True,
    ) -> BridgingConsensusResult:
        """
        Collect interactions for `headline`, solve PyTorch BMF over the interaction
        graph, and return a structured `BridgingConsensusResult`.
        """
        t0 = time.perf_counter()
        target_claim_id = _claim_id_for_text(headline)
        result = BridgingConsensusResult(claim_id=target_claim_id)

        try:
            target_claim_id, target_interactions, extra_history = await self.collect_public_interactions(
                headline,
                external_interactions=external_interactions,
            )
            result.claim_id = target_claim_id
        except Exception as exc:
            logger.warning("Public interaction collection failed: %s", exc)
            result.errors.append(f"collection: {exc}")
            result.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            return result

        interaction_count = len(target_interactions)
        unique_users = len({u for u, _, _ in target_interactions})
        result.interaction_count = interaction_count
        result.unique_users = unique_users
        result.sufficient = interaction_count >= self.min_interactions

        if interaction_count == 0:
            result.consensus_status = "INSUFFICIENT_INTERACTIONS"
            result.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            return result

        # Merge persistent baseline history (minus stale ratings for target claim) + new interactions
        combined_map: Dict[Tuple[str, str], float] = {}
        if not extra_history:
            for item in self._history:
                key = (str(item["user_id"]), str(item["claim_id"]))
                if key[1] != target_claim_id:
                    combined_map[key] = float(item["rating"])
        else:
            # When caller supplies full graph history alongside target interactions, include baseline too
            for item in self._history:
                key = (str(item["user_id"]), str(item["claim_id"]))
                if key[1] != target_claim_id:
                    combined_map[key] = float(item["rating"])
            for u, c, r in extra_history:
                combined_map[(u, c)] = r

        for u, c, r in target_interactions:
            combined_map[(u, c)] = r

        all_tuples = [(u, c, r) for (u, c), r in combined_map.items()]

        solver = BiasedMatrixFactorization(
            latent_dim=self.latent_dim,
            lambda_intercept=self.lambda_intercept,
            lambda_factor=self.lambda_factor,
            epochs=self.epochs,
            lr=self.lr,
            seed=42,
        )
        fitted = await asyncio.to_thread(solver.fit, all_tuples)

        i_n = float(fitted["claim_intercepts"].get(target_claim_id, 0.0))
        raw_f_n = fitted["claim_factors"].get(target_claim_id, 0.0)
        f_n = float(raw_f_n[0] if isinstance(raw_f_n, list) else raw_f_n)

        result.bridging_score = round(i_n, 4)
        result.polarity_factor = round(f_n, 4)

        # Check cross-partisan span of user latent factors among raters of this claim
        user_factors = fitted["user_factors"]
        rater_factors: List[float] = []
        for u, _, _ in target_interactions:
            fu = user_factors.get(u, 0.0)
            fu_val = float(fu[0] if isinstance(fu, list) else fu)
            rater_factors.append(fu_val)

        has_neg_faction = any(v < -0.05 for v in rater_factors)
        has_pos_faction = any(v > 0.05 for v in rater_factors)
        cross_partisan = (
            abs(result.bridging_score) >= self.helpful_threshold
            and has_neg_faction
            and has_pos_faction
        )
        result.cross_partisan_agreement = cross_partisan

        if interaction_count < self.min_interactions:
            result.consensus_status = "INSUFFICIENT_INTERACTIONS"
        elif cross_partisan and result.bridging_score >= self.helpful_threshold:
            result.consensus_status = "BRIDGING_CONSENSUS_REAL"
        elif cross_partisan and result.bridging_score <= -self.helpful_threshold:
            result.consensus_status = "BRIDGING_CONSENSUS_FAKE"
        else:
            result.consensus_status = "POLARIZED_NO_CONSENSUS"

        if persist and external_interactions is None and target_interactions:
            for u, c, r in target_interactions:
                combined_map[(u, c)] = r
            self._history = [
                {"user_id": u, "claim_id": c, "rating": r}
                for (u, c), r in list(combined_map.items())[-5000:]
            ]
            self._save_store()

        result.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return result

    def evaluate_claim(
        self,
        headline: str,
        external_interactions: Optional[List[Dict[str, Any]]] = None,
        persist: bool = True,
    ) -> BridgingConsensusResult:
        """Synchronous convenience wrapper around `async_evaluate_claim`."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(
                self.async_evaluate_claim(
                    headline,
                    external_interactions=external_interactions,
                    persist=persist,
                )
            )

        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(
                asyncio.run,
                self.async_evaluate_claim(
                    headline,
                    external_interactions=external_interactions,
                    persist=persist,
                ),
            ).result()


# ─── Offline X Community Notes TSV Replay Helper ─────────────────────────────

def _parse_x_rating_value(row: Dict[str, str]) -> Optional[float]:
    """Map X Community Notes TSV rating columns to {-1, +1}."""
    level = (row.get("helpfulnessLevel") or "").strip().upper()
    if level == "HELPFUL":
        return 1.0
    if level == "NOT_HELPFUL":
        return -1.0
    if level == "SOMEWHAT_HELPFUL":
        return 0.5

    helpful_num = (row.get("helpfulNum") or row.get("helpful") or "").strip()
    if helpful_num != "":
        try:
            val = float(helpful_num)
            return 1.0 if val >= 0.5 else -1.0
        except ValueError:
            return None
    return None


def evaluate_x_tsv_sample(
    ratings_tsv_path: str | Path,
    note_status_history_tsv_path: str | Path,
    helpful_threshold: float = 0.40,
    max_notes: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Replay an X Community Notes open-source TSV sample (`ratings.tsv` +
    `noteStatusHistory.tsv`) and measure precision/agreement of our learned
    BMF bridging intercept i_n against ground-truth `CURRENTLY_RATED_HELPFUL` labels.
    """
    ratings_path = Path(ratings_tsv_path)
    status_path = Path(note_status_history_tsv_path)

    if not ratings_path.is_file() or not status_path.is_file():
        raise FileNotFoundError(
            f"X Community Notes TSV files not found: {ratings_path}, {status_path}"
        )

    ground_truth: Dict[str, bool] = {}
    with status_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            note_id = (row.get("noteId") or "").strip()
            status = (row.get("currentStatus") or "").strip().upper()
            if not note_id:
                continue
            if status in {"CURRENTLY_RATED_HELPFUL", "CURRENTLY_RATED_NOT_HELPFUL"}:
                ground_truth[note_id] = status == "CURRENTLY_RATED_HELPFUL"
                if max_notes is not None and len(ground_truth) >= max_notes:
                    break

    interactions: List[Tuple[str, str, float]] = []
    with ratings_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            note_id = (row.get("noteId") or "").strip()
            if note_id not in ground_truth:
                continue
            rater_id = (row.get("raterParticipantId") or "").strip()
            rating = _parse_x_rating_value(row)
            if not rater_id or rating is None:
                continue
            interactions.append((rater_id, note_id, rating))

    solver = BiasedMatrixFactorization(
        latent_dim=1,
        lambda_intercept=0.15,
        lambda_factor=0.03,
        epochs=300,
        lr=0.05,
        seed=42,
    )
    fitted = solver.fit(interactions)
    intercepts = fitted["claim_intercepts"]

    evaluated_notes = [nid for nid in ground_truth if nid in intercepts]
    tp = fp = tn = fn = 0
    for nid in evaluated_notes:
        pred_helpful = intercepts[nid] >= helpful_threshold
        actual_helpful = ground_truth[nid]
        if pred_helpful and actual_helpful:
            tp += 1
        elif pred_helpful and not actual_helpful:
            fp += 1
        elif not pred_helpful and not actual_helpful:
            tn += 1
        else:
            fn += 1

    total = len(evaluated_notes)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    agreement = (tp + tn) / total if total > 0 else 0.0

    return {
        "notes_evaluated": total,
        "ratings_processed": len(interactions),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "agreement": round(agreement, 4),
    }


_bridging_service: Optional[BridgingService] = None


def get_bridging_service() -> BridgingService:
    """Return singleton BridgingService."""
    global _bridging_service
    if _bridging_service is None:
        _bridging_service = BridgingService()
    return _bridging_service
