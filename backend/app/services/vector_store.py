"""Persistent ChromaDB vector store with hash-based idempotent indexing."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import settings
from app.services.chunking import DocumentChunk, chunk_sections
from app.services.document_loader import DocumentRecord, load_all_pdfs
from app.services.embeddings import EmbeddingService, get_embedding_service
from app.services.preprocessing import preprocess_all_documents

logger = logging.getLogger(__name__)


class VectorStoreService:
    """Manages ChromaDB persistence, idempotent PDF indexing, and cosine search."""

    def __init__(
        self,
        persist_dir: Path | str | None = None,
        collection_name: str | None = None,
        embedding_service: Optional[EmbeddingService] = None,
    ) -> None:
        self.persist_dir = Path(persist_dir or settings.VECTOR_DB_PATH)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name or settings.COLLECTION_NAME
        self.manifest_path = self.persist_dir / f"{self.collection_name}_manifest.json"
        self.embeddings = embedding_service or get_embedding_service()

        self._client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def _load_manifest(self) -> Dict[str, object]:
        if self.manifest_path.exists():
            try:
                return json.loads(self.manifest_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _save_manifest(self, manifest: Dict[str, object]) -> None:
        self.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def count(self) -> int:
        return self._collection.count()

    def index_chunks(self, chunks: List[DocumentChunk], batch_size: int = 64) -> int:
        """Insert DocumentChunks with precomputed normalized embeddings."""
        if not chunks:
            return 0
        texts = [c.text for c in chunks]
        vectors = self.embeddings.embed_texts(texts)

        for start in range(0, len(chunks), batch_size):
            end = start + batch_size
            batch = chunks[start:end]
            self._collection.upsert(
                ids=[c.chunk_id for c in batch],
                documents=[c.text for c in batch],
                embeddings=vectors[start:end],
                metadatas=[c.metadata for c in batch],
            )
        return len(chunks)

    def reset_collection(self) -> None:
        """Drop and recreate the collection cleanly."""
        try:
            self._client.delete_collection(self.collection_name)
        except Exception:
            pass
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def ensure_indexed(
        self,
        data_dir: Path | str | None = None,
        force: bool = False,
        dedup: bool | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> Dict[str, object]:
        """Idempotently index all PDFs only when missing or when files/config changed."""
        target_dir = Path(data_dir or settings.DATA_DIR)
        use_dedup = settings.ENABLE_DEDUP if dedup is None else dedup
        c_size = settings.CHUNK_SIZE if chunk_size is None else chunk_size
        c_overlap = settings.CHUNK_OVERLAP if chunk_overlap is None else chunk_overlap

        # Compute current file hashes quickly before heavy pdfplumber parsing
        from app.services.document_loader import compute_file_hash

        pdf_files = sorted(target_dir.glob("*.pdf"))
        if not pdf_files:
            raise FileNotFoundError(f"No PDF files found in {target_dir}")
        current_hashes = {p.name: compute_file_hash(p) for p in pdf_files}

        desired_cfg = {
            "embedding_model": self.embeddings.model_name,
            "chunk_size": c_size,
            "chunk_overlap": c_overlap,
            "dedup": use_dedup,
            "files": current_hashes,
        }
        prev = self._load_manifest()

        if not force and self.count() > 0 and prev.get("config") == desired_cfg:
            logger.info("Vector store already up to date (%d chunks); skipping re-index.", self.count())
            return {
                "status": "cached",
                "chunks_indexed": self.count(),
                "documents": len(current_hashes),
                "preprocessing_stats": prev.get("preprocessing_stats", []),
            }

        logger.info("Indexing %d PDFs (dedup=%s, chunk_size=%d, overlap=%d)...", len(pdf_files), use_dedup, c_size, c_overlap)
        docs: List[DocumentRecord] = load_all_pdfs(target_dir)
        sections, stats = preprocess_all_documents(docs, dedup=use_dedup)
        chunks = chunk_sections(sections, chunk_size=c_size, chunk_overlap=c_overlap)

        self.reset_collection()
        total = self.index_chunks(chunks)
        stats_dicts = [s.to_dict() for s in stats]

        manifest = {
            "config": desired_cfg,
            "chunks_indexed": total,
            "documents": len(docs),
            "preprocessing_stats": stats_dicts,
        }
        self._save_manifest(manifest)

        return {
            "status": "reindexed",
            "chunks_indexed": total,
            "documents": len(docs),
            "preprocessing_stats": stats_dicts,
        }

    def get_all_documents(self) -> Dict[str, List]:
        """Fetch all stored ids, documents, and metadatas (used to build BM25 index)."""
        if self.count() == 0:
            return {"ids": [], "documents": [], "metadatas": []}
        return self._collection.get(include=["documents", "metadatas"])

    def query_dense(
        self,
        query: str,
        top_k: int = 12,
        category_filter: Optional[str] = None,
    ) -> List[Dict[str, object]]:
        """Query ChromaDB by cosine similarity and return normalized similarity scores (0-1)."""
        if self.count() == 0:
            return []
        q_vec = self.embeddings.embed_query(query)
        where = {"category": category_filter} if category_filter else None
        results = self._collection.query(
            query_embeddings=[q_vec],
            n_results=min(top_k, self.count()),
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        hits: List[Dict[str, object]] = []
        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        for cid, doc_text, meta, dist in zip(ids, docs, metas, dists):
            # ChromaDB cosine space returns distance = 1 - cosine_similarity
            cosine_sim = max(0.0, min(1.0, 1.0 - float(dist)))
            hits.append(
                {
                    "chunk_id": cid,
                    "text": doc_text,
                    "metadata": meta,
                    "dense_score": round(cosine_sim, 4),
                    "distance": round(float(dist), 4),
                }
            )
        return hits

    def get_status(self) -> Dict[str, object]:
        manifest = self._load_manifest()
        return {
            "collection_name": self.collection_name,
            "persist_dir": str(self.persist_dir),
            "total_chunks": self.count(),
            "documents_indexed": manifest.get("documents", 0),
            "embedding": self.embeddings.info,
            "preprocessing_stats": manifest.get("preprocessing_stats", []),
        }
