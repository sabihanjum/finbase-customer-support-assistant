"""FastAPI routes for chat, source inspection, knowledge-base status, and health."""

from __future__ import annotations

import logging
import time
import uuid
from typing import List

from fastapi import APIRouter, HTTPException, Request

from app.config import DOCUMENT_CATEGORIES, settings
from app.schemas.chat_schema import (
    ChatRequest,
    ChatResponse,
    HistoryResponse,
    HistoryTurn,
    SourceCitation,
    SuggestedQuestion,
)
from app.services.memory import conversation_memory

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["FinBase Support"])

SUGGESTED_QUESTIONS: List[SuggestedQuestion] = [
    SuggestedQuestion(
        category="fixed_deposits_wealth",
        label="Fixed Deposits",
        question="What is the FD interest rate for senior citizens on a 1-year deposit?",
    ),
    SuggestedQuestion(
        category="payments_upi",
        label="UPI & Refunds",
        question="What happens when a UPI payment fails after the amount is debited?",
    ),
    SuggestedQuestion(
        category="credit_cards",
        label="Credit Cards",
        question="What are the annual fees and cashback benefits of the FinBase Neo and Luxe cards?",
    ),
    SuggestedQuestion(
        category="savings_banking",
        label="Savings Accounts",
        question="Is the FinBase digital savings account zero balance and what is its interest rate?",
    ),
    SuggestedQuestion(
        category="personal_loans",
        label="Personal Loans",
        question="What is the foreclosure charge if I close my personal loan within 18 months?",
    ),
    SuggestedQuestion(
        category="kyc_security",
        label="KYC & Security",
        question="What documents are required for Video KYC verification?",
    ),
    SuggestedQuestion(
        category="unsupported",
        label="Out of Scope Test",
        question="Does FinBase offer a home loan with a 30-year tenure?",
    ),
]


def _get_services(request: Request):
    state = request.app.state
    if not getattr(state, "ready", False):
        raise HTTPException(status_code=503, detail="Knowledge base is still initializing. Please retry.")
    return state.vector_store, state.retriever, state.llm_service


@router.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    """Process a customer question through query rewriting, hybrid RAG, and grounded generation."""
    question = (payload.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    if payload.category_filter:
        valid_cats = {v["category"] for v in DOCUMENT_CATEGORIES.values()}
        if payload.category_filter not in valid_cats:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid category_filter. Expected one of: {sorted(valid_cats)}",
            )

    _, retriever, llm_service = _get_services(request)
    start = time.perf_counter()

    conv_id = payload.conversation_id or str(uuid.uuid4())
    history = conversation_memory.get_history(conv_id)

    try:
        # Step 1: Resolve follow-ups into a standalone query (history never supplies facts)
        rewritten = llm_service.rewrite_query(question, history)
        search_query = rewritten if rewritten else question

        # Step 2: Hybrid retrieval (ChromaDB dense + BM25Okapi via RRF)
        retrieval = retriever.retrieve(
            query=search_query,
            top_k=payload.top_k,
            category_filter=payload.category_filter,
        )

        # Step 3: Grounded generation with dual abstention safeguard
        gen = llm_service.generate(question=question, retrieval=retrieval, history=history)

        # Step 4: Construct citations strictly from real retrieved metadata
        sources: List[SourceCitation] = []
        if gen.grounded and not gen.abstained:
            sources = [SourceCitation(**c.to_source_dict()) for c in retrieval.chunks]

        # Step 5: Persist turn in session memory
        conversation_memory.append(conv_id, question, gen.answer)

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        notice = gen.error
        if gen.provider == "extractive_fallback" and not notice:
            notice = "Running in grounded extractive mode (no LLM API key configured). Set GEMINI_API_KEY in backend/.env for full generative synthesis."

        logger.info(
            "chat conv=%s mode=%s grounded=%s abstained=%s max_dense=%.3f max_hybrid=%.3f latency=%.1fms",
            conv_id[:8],
            retrieval.retrieval_mode,
            gen.grounded,
            gen.abstained,
            retrieval.max_dense_score,
            retrieval.max_hybrid_score,
            latency_ms,
        )

        return ChatResponse(
            answer=gen.answer,
            sources=sources,
            grounded=gen.grounded,
            abstained=gen.abstained,
            confidence=round(retrieval.max_hybrid_score, 3),
            retrieval_mode=retrieval.retrieval_mode,
            rewritten_query=rewritten if rewritten.strip().lower() != question.lower() else None,
            conversation_id=conv_id,
            provider=gen.provider,
            model=gen.model,
            latency_ms=latency_ms,
            notice=notice,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Error processing chat query: %s", exc)
        raise HTTPException(status_code=500, detail="An error occurred while processing your question.")


@router.get("/chat/{conversation_id}/history", response_model=HistoryResponse)
def get_history(conversation_id: str) -> HistoryResponse:
    turns = conversation_memory.get_history(conversation_id)
    return HistoryResponse(
        conversation_id=conversation_id,
        messages=[HistoryTurn(role=t.role, content=t.content, timestamp=t.timestamp) for t in turns],
    )


@router.delete("/chat/{conversation_id}")
def clear_history(conversation_id: str) -> dict:
    cleared = conversation_memory.clear(conversation_id)
    return {"conversation_id": conversation_id, "cleared": cleared}


@router.get("/suggestions", response_model=List[SuggestedQuestion])
def get_suggestions() -> List[SuggestedQuestion]:
    return SUGGESTED_QUESTIONS


@router.get("/kb/stats")
def kb_stats(request: Request) -> dict:
    vector_store, _, llm_service = _get_services(request)
    status = vector_store.get_status()
    status["categories"] = [
        {"file": fname, **info} for fname, info in DOCUMENT_CATEGORIES.items()
    ]
    status["retrieval"] = {
        "mode": settings.RETRIEVAL_MODE,
        "top_k": settings.RETRIEVAL_TOP_K,
        "dense_weight": settings.DENSE_WEIGHT,
        "bm25_weight": settings.BM25_WEIGHT,
        "min_dense_similarity": settings.MIN_DENSE_SIMILARITY,
        "min_relevance_score": settings.MIN_RELEVANCE_SCORE,
    }
    status["llm"] = {
        "provider": llm_service.active_provider,
        "model": llm_service.active_model,
    }
    return status


@router.post("/kb/reindex")
def reindex(request: Request, force: bool = False) -> dict:
    vector_store, retriever, _ = _get_services(request)
    try:
        result = vector_store.ensure_indexed(force=force)
        retriever.refresh_bm25()
        return result
    except Exception as exc:
        logger.exception("Reindexing failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Reindexing failed: {exc}")


@router.get("/health")
def health(request: Request) -> dict:
    state = request.app.state
    ready = bool(getattr(state, "ready", False))
    chunks = state.vector_store.count() if ready else 0
    provider = state.llm_service.active_provider if ready else "initializing"
    return {
        "status": "ok" if ready else "starting",
        "ready": ready,
        "chunks_indexed": chunks,
        "llm_provider": provider,
        "active_sessions": conversation_memory.active_sessions(),
    }
