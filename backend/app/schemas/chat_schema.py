"""Pydantic v2 request and response schemas for the FinBase RAG API."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1500, description="Customer question")
    conversation_id: Optional[str] = Field(
        default=None,
        max_length=128,
        description="Session identifier for multi-turn follow-up resolution",
    )
    category_filter: Optional[str] = Field(
        default=None,
        description="Optional metadata category filter (e.g. personal_loans)",
    )
    top_k: Optional[int] = Field(default=None, ge=1, le=10)


class SourceCitation(BaseModel):
    document: str
    document_title: str = ""
    document_code: str = ""
    effective_date: str = ""
    category: str = ""
    section: str = ""
    page: int = 1
    policy_ref: str = ""
    relevance_score: float = 0.0
    dense_similarity: float = 0.0
    snippet: str = ""


class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceCitation] = Field(default_factory=list)
    grounded: bool
    abstained: bool = False
    confidence: float = 0.0
    retrieval_mode: str = "hybrid"
    rewritten_query: Optional[str] = None
    conversation_id: Optional[str] = None
    provider: str = ""
    model: str = ""
    latency_ms: float = 0.0
    notice: Optional[str] = None


class HistoryTurn(BaseModel):
    role: str
    content: str
    timestamp: float


class HistoryResponse(BaseModel):
    conversation_id: str
    messages: List[HistoryTurn]


class SuggestedQuestion(BaseModel):
    category: str
    label: str
    question: str
