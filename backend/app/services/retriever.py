"""Hybrid retriever combining dense semantic search (ChromaDB) and BM25 lexical search.

Key engineering features:
- Reciprocal Rank Fusion (RRF) cleanly combines dense cosine rankings with BM25 rankings
  without scale mismatch.
- Soft category detection boosts matching-category chunks only when unambiguous — never
  dropping potentially relevant cross-product chunks blindly.
- Dual abstention safeguard checks BOTH best dense similarity and hybrid relevance score
  so out-of-scope queries (e.g., "30-year home loan") are flagged insufficient immediately.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from app.config import CATEGORY_KEYWORDS, settings
from app.services.bm25 import BM25Index
from app.services.vector_store import VectorStoreService

logger = logging.getLogger(__name__)


# Out-of-scope topics clearly not offered in FinBase's 6 knowledge-base documents
_KNOWN_UNSUPPORTED_TERMS = (
    "home loan",
    "housing loan",
    "mortgage loan",
    "car loan",
    "auto loan",
    "vehicle loan",
    "education loan",
    "student loan",
    "business loan",
    "gold loan",
    "travel insurance",
    "health insurance",
    "life insurance",
    "term insurance",
    "motor insurance",
    "demat account",
    "ppf",
    "public provident fund",
    "epf",
    "nps",
    "salary account",
    "current account",
    "nri account",
    "foreign exchange card",
    "forex card",
    "recurring deposit",
    "rd interest",
    "rd rate",
)


@dataclass
class RetrievedChunk:
    """A single retrieved chunk with full provenance and scoring breakdown."""

    chunk_id: str
    text: str
    metadata: Dict[str, object]
    dense_score: float
    bm25_score: float
    hybrid_score: float
    rank: int

    def to_source_dict(self) -> Dict[str, object]:
        """Serialize source citation strictly from real retrieved metadata."""
        return {
            "document": self.metadata.get("source", ""),
            "document_title": self.metadata.get("document_title", ""),
            "document_code": self.metadata.get("document_code", ""),
            "effective_date": self.metadata.get("effective_date", ""),
            "category": self.metadata.get("category_label", self.metadata.get("category", "")),
            "section": self.metadata.get("section", ""),
            "page": int(self.metadata.get("page", 1)),
            "policy_ref": self.metadata.get("policy_ref", ""),
            "relevance_score": round(self.hybrid_score, 3),
            "dense_similarity": round(self.dense_score, 3),
            "snippet": self._clean_snippet(),
        }

    def _clean_snippet(self, max_len: int = 240) -> str:
        body = self.text.split("\n", 1)[-1] if self.text.startswith("Document:") else self.text
        body = re.sub(r"\s+", " ", body).strip()
        return body[:max_len] + ("..." if len(body) > max_len else "")


@dataclass
class RetrievalResult:
    """Complete retrieval outcome including abstention decision."""

    query: str
    chunks: List[RetrievedChunk] = field(default_factory=list)
    sufficient_context: bool = False
    max_dense_score: float = 0.0
    max_hybrid_score: float = 0.0
    detected_categories: List[str] = field(default_factory=list)
    retrieval_mode: str = "hybrid"
    abstention_reason: str = ""


def detect_categories(query: str) -> List[str]:
    """Identify matching product categories for soft metadata boosting."""
    q_low = f" {query.lower()} "
    scores: List[Tuple[str, int]] = []
    for cat, keywords in CATEGORY_KEYWORDS.items():
        hits = sum(1 for kw in keywords if kw in q_low)
        if hits > 0:
            scores.append((cat, hits))
    scores.sort(key=lambda pair: pair[1], reverse=True)
    return [cat for cat, _ in scores[:2]]


def _is_unsupported_product_query(query: str, chunks: List[RetrievedChunk]) -> bool:
    """Safeguard: catch queries asking specifically about unsupported products not in corpus."""
    q_low = query.lower()
    for term in _KNOWN_UNSUPPORTED_TERMS:
        if term in q_low:
            # Verify whether the term actually appears in any retrieved chunk body
            term_found = any(term in c.text.lower() for c in chunks[:3])
            if not term_found:
                return True
    return False


class HybridRetriever:
    """Combines ChromaDB dense vector search and BM25Okapi via Reciprocal Rank Fusion."""

    def __init__(self, vector_store: VectorStoreService) -> None:
        self.vector_store = vector_store
        self.bm25 = BM25Index()
        self._chunk_cache: Dict[str, Dict[str, object]] = {}
        self.refresh_bm25()

    def refresh_bm25(self) -> int:
        """Synchronize BM25 index and chunk lookup cache from ChromaDB."""
        data = self.vector_store.get_all_documents()
        ids = data.get("ids", [])
        docs = data.get("documents", [])
        metas = data.get("metadatas", [])
        self._chunk_cache = {
            cid: {"chunk_id": cid, "text": doc, "metadata": meta}
            for cid, doc, meta in zip(ids, docs, metas)
        }
        self.bm25.build(ids, docs)
        logger.info("BM25 index synchronized with %d chunks.", len(ids))
        return len(ids)

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        mode: str | None = None,
        category_filter: Optional[str] = None,
        min_dense_similarity: float | None = None,
    ) -> RetrievalResult:
        """Execute dense, BM25, or hybrid retrieval with RRF and relevance gating."""
        k = top_k if top_k is not None else settings.RETRIEVAL_TOP_K
        retrieval_mode = (mode or settings.RETRIEVAL_MODE).lower()
        cand_k = max(settings.RETRIEVAL_CANDIDATE_K, k * 3)
        dense_gate = (
            min_dense_similarity
            if min_dense_similarity is not None
            else settings.MIN_DENSE_SIMILARITY
        )

        cleaned_query = re.sub(r"\s+", " ", (query or "")).strip()
        if not cleaned_query:
            return RetrievalResult(
                query="",
                sufficient_context=False,
                retrieval_mode=retrieval_mode,
                abstention_reason="Empty query.",
            )

        detected_cats = detect_categories(cleaned_query)

        # 1. Dense retrieval
        dense_hits = self.vector_store.query_dense(
            cleaned_query,
            top_k=cand_k,
            category_filter=category_filter,
        )
        dense_map: Dict[str, float] = {h["chunk_id"]: float(h["dense_score"]) for h in dense_hits}
        dense_rank: Dict[str, int] = {h["chunk_id"]: idx + 1 for idx, h in enumerate(dense_hits)}

        # Ensure cache entries exist for every dense hit
        for h in dense_hits:
            if h["chunk_id"] not in self._chunk_cache:
                self._chunk_cache[h["chunk_id"]] = h

        # 2. BM25 sparse retrieval
        bm25_hits: List[Tuple[str, float]] = []
        if retrieval_mode in ("hybrid", "bm25"):
            raw_bm25 = self.bm25.search(cleaned_query, top_k=cand_k * 2)
            for cid, score in raw_bm25:
                if category_filter:
                    meta = self._chunk_cache.get(cid, {}).get("metadata", {})
                    if meta.get("category") != category_filter:
                        continue
                bm25_hits.append((cid, score))
                if len(bm25_hits) >= cand_k:
                    break

        max_bm25 = max((s for _, s in bm25_hits), default=0.0)
        bm25_norm_map: Dict[str, float] = {
            cid: (score / max_bm25 if max_bm25 > 0 else 0.0) for cid, score in bm25_hits
        }
        bm25_rank: Dict[str, int] = {cid: idx + 1 for idx, (cid, _) in enumerate(bm25_hits)}

        # 3. Combine candidate IDs and compute fused score
        if retrieval_mode == "dense":
            candidates = list(dense_rank.keys())
        elif retrieval_mode == "bm25":
            candidates = list(bm25_rank.keys())
        else:
            candidates = list(dict.fromkeys(list(dense_rank.keys()) + list(bm25_rank.keys())))

        if not candidates:
            return RetrievalResult(
                query=cleaned_query,
                sufficient_context=False,
                detected_categories=detected_cats,
                retrieval_mode=retrieval_mode,
                abstention_reason="No matching documents found in knowledge base.",
            )

        rrf_k = settings.RRF_K
        w_dense = settings.DENSE_WEIGHT
        w_bm25 = settings.BM25_WEIGHT

        scored_items: List[Tuple[str, float, float, float]] = []
        for cid in candidates:
            d_sim = dense_map.get(cid, 0.0)
            b_norm = bm25_norm_map.get(cid, 0.0)

            if retrieval_mode == "dense":
                fused = d_sim
            elif retrieval_mode == "bm25":
                fused = b_norm
            else:
                rrf_dense = (1.0 / (rrf_k + dense_rank[cid])) if cid in dense_rank else 0.0
                rrf_bm25 = (1.0 / (rrf_k + bm25_rank[cid])) if cid in bm25_rank else 0.0
                # Normalize RRF to ~0-1 scale, blended with absolute dense cosine similarity
                max_possible = (w_dense + w_bm25) / (rrf_k + 1.0)
                rrf_norm = ((w_dense * rrf_dense) + (w_bm25 * rrf_bm25)) / max_possible
                fused = 0.60 * rrf_norm + 0.40 * d_sim

                # Mild boost (max +0.05) for primary policy sections & detected category alignment
                meta = self._chunk_cache.get(cid, {}).get("metadata", {})
                if detected_cats and meta.get("category") == detected_cats[0]:
                    fused += 0.04
                if meta.get("chunk_type") == "policy_section":
                    fused += 0.015

            scored_items.append((cid, d_sim, b_norm, min(1.0, fused)))

        scored_items.sort(key=lambda item: item[3], reverse=True)

        # Diversity filter: avoid filling Top-K slots with near-identical cyclic FAQ clones
        # that differ only by backend audit codes (e.g., Q003 vs Q013 vs Q023).
        top_items: List[Tuple[str, float, float, float]] = []
        seen_signatures: set[str] = set()
        for item in scored_items:
            cid = item[0]
            cached = self._chunk_cache.get(cid, {})
            raw_text = str(cached.get("text", ""))
            body = raw_text.split("\n", 1)[-1] if raw_text.startswith("Document:") else raw_text
            sig = re.sub(r"\bQ\d{3}\s*:\s*", "", body)
            sig = re.sub(r"\([A-Za-z ]+\s+\d+\)", "", sig)
            sig = re.sub(r"\s+", " ", sig).strip().lower()[:110]
            if sig and sig in seen_signatures:
                continue
            seen_signatures.add(sig)
            top_items.append(item)
            if len(top_items) >= k:
                break

        chunks: List[RetrievedChunk] = []
        for rank_idx, (cid, d_sim, b_norm, fused) in enumerate(top_items, start=1):
            cached = self._chunk_cache.get(cid, {})
            chunks.append(
                RetrievedChunk(
                    chunk_id=cid,
                    text=str(cached.get("text", "")),
                    metadata=dict(cached.get("metadata", {})),
                    dense_score=d_sim,
                    bm25_score=b_norm,
                    hybrid_score=fused,
                    rank=rank_idx,
                )
            )

        max_dense = max((c.dense_score for c in chunks), default=0.0)
        max_hybrid = max((c.hybrid_score for c in chunks), default=0.0)

        # Dual abstention safeguard
        sufficient = True
        reason = ""
        if _is_unsupported_product_query(cleaned_query, chunks):
            sufficient = False
            reason = "Query references a financial product not covered in the FinBase knowledge base."
        elif retrieval_mode == "bm25":
            if max_hybrid < 0.2:
                sufficient = False
                reason = "Low keyword overlap with FinBase knowledge base."
        else:
            if max_dense < dense_gate:
                sufficient = False
                reason = (
                    f"Best semantic similarity ({max_dense:.3f}) is below threshold ({dense_gate:.3f})."
                )
            elif max_hybrid < settings.MIN_RELEVANCE_SCORE:
                sufficient = False
                reason = (
                    f"Best relevance score ({max_hybrid:.3f}) is below threshold ({settings.MIN_RELEVANCE_SCORE:.3f})."
                )

        return RetrievalResult(
            query=cleaned_query,
            chunks=chunks,
            sufficient_context=sufficient,
            max_dense_score=max_dense,
            max_hybrid_score=max_hybrid,
            detected_categories=detected_cats,
            retrieval_mode=retrieval_mode,
            abstention_reason=reason,
        )
