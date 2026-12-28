"""FastAPI application entrypoint for the FinBase AI Customer Support Assistant."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.routes.chat import router as chat_router
from app.services.llm_service import LLMService
from app.services.retriever import HybridRetriever
from app.services.vector_store import VectorStoreService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize ChromaDB, embeddings, BM25 index, and LLM client once at startup."""
    app.state.ready = False
    logger.info("Starting %s v%s...", settings.APP_TITLE, settings.APP_VERSION)
    vector_store = VectorStoreService()
    ingest_summary = vector_store.ensure_indexed()
    logger.info("Knowledge base ready: %s (%s chunks)", ingest_summary["status"], ingest_summary["chunks_indexed"])

    retriever = HybridRetriever(vector_store)
    llm_service = LLMService()
    logger.info("LLM provider active: %s (%s)", llm_service.active_provider, llm_service.active_model)

    app.state.vector_store = vector_store
    app.state.retriever = retriever
    app.state.llm_service = llm_service
    app.state.ready = True
    yield
    logger.info("Shutting down %s.", settings.APP_TITLE)


app = FastAPI(
    title=settings.APP_TITLE,
    version=settings.APP_VERSION,
    description=(
        "Production-grade RAG Customer Support Assistant for FinBase's six financial "
        "knowledge-base PDFs. Features hybrid retrieval (ChromaDB + BM25 RRF), span-level "
        "PDF cleaning, strict source citations, dual abstention safeguards, and session memory."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

app.include_router(chat_router)


@app.get("/")
def root() -> dict:
    return {
        "name": settings.APP_TITLE,
        "version": settings.APP_VERSION,
        "docs": "/docs",
        "health": "/api/health",
    }
