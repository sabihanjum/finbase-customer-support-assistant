"""Unit and integration tests for the FinBase RAG pipeline and FastAPI API."""

from __future__ import annotations

import sys
from pathlib import Path

from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app.config import settings
from app.main import app
from app.services.bm25 import BM25Index, tokenize_financial
from app.services.chunking import chunk_sections
from app.services.document_loader import _fix_span_text
from app.services.embeddings import get_embedding_service
from app.services.memory import ConversationMemory, heuristic_rewrite, is_likely_followup
from app.services.preprocessing import clean_line
from app.services.retriever import HybridRetriever, detect_categories
from app.services.vector_store import VectorStoreService


# ---------------------------------------------------------------------------
# Unit tests: cleaning, rupee repair, BM25, memory, embeddings
# ---------------------------------------------------------------------------

def test_rupee_span_repair():
    assert _fix_span_text("ZapfDingbats", "I") == "₹"
    assert _fix_span_text("Helvetica", "I") == "I"
    assert _fix_span_text("Helvetica", "1,00,000") == "1,00,000"


def test_clean_line_preserves_financial_values():
    raw = "  The  fee is **₹1,00,000** with 18% GST and Two-Factor Authenticationmandatory.  "
    cleaned = clean_line(raw)
    assert "₹1,00,000" in cleaned
    assert "18% GST" in cleaned
    assert "**" not in cleaned
    assert "Authentication mandatory" in cleaned


def test_financial_tokenizer_preserves_codes_and_amounts():
    toks = tokenize_financial("Limit ₹1,00,000 within T+2 business days, 18% GST, code U69")
    assert "₹100000" in toks
    assert "t+2" in toks
    assert "18%" in toks
    assert "u69" in toks


def test_bm25_ranks_exact_match_first():
    idx = BM25Index()
    idx.build(
        ["d1", "d2", "d3"],
        [
            "Fixed deposit minimum amount is ₹1,000 with 8.00% senior rate.",
            "UPI response code U69 indicates expired collect request.",
            "Personal loan foreclosure charge is 3% before 24 months.",
        ],
    )
    hits = idx.search("U69 UPI error", top_k=2)
    assert hits[0][0] == "d2"


def test_category_detection():
    assert "personal_loans" in detect_categories("What is the personal loan foreclosure charge?")
    assert "payments_upi" in detect_categories("When is a failed UPI transaction reversed?")
    assert "kyc_security" in detect_categories("Which documents are accepted for Video KYC?")


def test_memory_and_followup_rewriting():
    mem = ConversationMemory(max_sessions=5, max_turns=3)
    mem.append("s1", "What is the interest rate for a 1-year fixed deposit?", "7.50% p.a. for regular customers.")
    hist = mem.get_history("s1")
    assert len(hist) == 2
    assert is_likely_followup("What about senior citizens?")
    rewritten = heuristic_rewrite("What about senior citizens?", hist)
    assert "fixed deposit" in rewritten.lower()
    assert "senior citizens" in rewritten.lower()
    assert mem.clear("s1") is True
    assert mem.get_history("s1") == []


def test_embedding_service_normalized_384d():
    emb = get_embedding_service()
    vecs = emb.embed_texts(["Personal loan foreclosure charge", "Fixed deposit interest rate"])
    assert len(vecs) == 2
    assert len(vecs[0]) == 384
    norm = float(np.linalg.norm(vecs[0]))
    assert abs(norm - 1.0) < 1e-4


# ---------------------------------------------------------------------------
# Integration tests: persisted ChromaDB + HybridRetriever
# ---------------------------------------------------------------------------

def test_vector_store_and_hybrid_retrieval_all_six_pdfs():
    store = VectorStoreService()
    assert store.count() > 50, "Expected indexed chunks in ChromaDB"
    retriever = HybridRetriever(store)

    expectations = [
        ("What is the minimum fixed deposit amount?", "sample_1.pdf"),
        ("How long does failed UPI auto-reversal take?", "sample_2.pdf"),
        ("What is the FinBase Neo credit card cashback?", "sample_3.pdf"),
        ("Is the FinBase digital savings account zero balance?", "sample_4.pdf"),
        ("What is the personal loan foreclosure charge before 24 months?", "sample_5.pdf"),
        ("Which documents are accepted for KYC?", "sample_6.pdf"),
    ]
    for q, expected_pdf in expectations:
        res = retriever.retrieve(q, top_k=4)
        assert res.sufficient_context is True, f"Should be sufficient for: {q}"
        sources = [c.metadata["source"] for c in res.chunks]
        assert expected_pdf in sources, f"Expected {expected_pdf} in {sources} for '{q}'"


def test_retriever_abstains_on_unsupported_queries():
    store = VectorStoreService()
    retriever = HybridRetriever(store)
    for q in [
        "Does FinBase offer a 30-year home loan?",
        "What is the premium for FinBase travel insurance?",
        "What is the capital of Mars?",
    ]:
        res = retriever.retrieve(q, top_k=4)
        assert res.sufficient_context is False, f"Expected abstention for: {q}"


# ---------------------------------------------------------------------------
# API integration tests
# ---------------------------------------------------------------------------

def test_api_route_handlers_directly():
    """Verify every FastAPI route handler, citation mapping, memory, and 400 validation."""
    from app.routes import chat as chat_routes
    from app.schemas.chat_schema import ChatRequest
    from app.services.llm_service import LLMService

    store = VectorStoreService()
    store.ensure_indexed()
    retriever = HybridRetriever(store)
    llm_service = LLMService()

    app.state.vector_store = store
    app.state.retriever = retriever
    app.state.llm_service = llm_service
    app.state.ready = True
    req = SimpleNamespace(app=app)

    # Health & KB stats & suggestions
    h = chat_routes.health(req)
    assert h["ready"] is True
    assert h["chunks_indexed"] > 50

    kb = chat_routes.kb_stats(req)
    assert kb["documents_indexed"] == 6

    sug = chat_routes.get_suggestions()
    assert len(sug) >= 6

    # Valid grounded chat query
    res = chat_routes.chat(
        ChatRequest(
            question="What is the foreclosure charge if I close my personal loan within 18 months?",
            conversation_id="pytest_session_1",
        ),
        req,
    )
    assert res.grounded is True
    assert res.abstained is False
    assert "3%" in res.answer
    assert any(s.document == "sample_5.pdf" for s in res.sources)

    # Follow-up question using session memory
    fu = chat_routes.chat(
        ChatRequest(
            question="And what about after 24 months?",
            conversation_id="pytest_session_1",
        ),
        req,
    )
    assert fu.rewritten_query is not None

    # History & clear
    hist = chat_routes.get_history("pytest_session_1")
    assert len(hist.messages) == 4
    clr = chat_routes.clear_history("pytest_session_1")
    assert clr["cleared"] is True

    # Unsupported query abstains cleanly
    ub = chat_routes.chat(
        ChatRequest(question="Does FinBase offer a home loan with a 30-year tenure?"),
        req,
    )
    assert ub.abstained is True
    assert ub.grounded is False
    assert ub.sources == []

    # Empty/whitespace question rejected with 400
    with pytest.raises(HTTPException) as exc:
        chat_routes.chat(ChatRequest(question="   "), req)
    assert exc.value.status_code == 400


def test_fastapi_endpoints_end_to_end():
    """Full ASGI TestClient test (uses loopback socketpair; run outside restricted sandboxes)."""
    with TestClient(app) as client:
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/kb/stats").json()["documents_indexed"] == 6
        assert client.post("/api/chat", json={"question": "   "}).status_code == 400
        r = client.post(
            "/api/chat",
            json={"question": "What is the minimum fixed deposit amount?"},
        )
        assert r.status_code == 200
        assert r.json()["grounded"] is True
        assert any(s["document"] == "sample_1.pdf" for s in r.json()["sources"])
