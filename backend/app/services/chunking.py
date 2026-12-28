"""Document-aware hierarchical chunking with contextual headers and rich metadata.

Design choices:
- FAQ entries are kept atomic (question + answer + clause code stay together).
- Short policy sections stay whole to avoid severing rules from their conditions.
- Longer sections use RecursiveCharacterTextSplitter with configurable chunk_size
  and chunk_overlap, preserving the section heading as a contextual header prefix
  on every emitted chunk.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Dict, List

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter  # type: ignore
except ImportError:  # pragma: no cover - lightweight built-in fallback
    RecursiveCharacterTextSplitter = None  # type: ignore

from app.config import settings
from app.services.preprocessing import StructuredSection


class _FallbackRecursiveSplitter:
    """Zero-dependency recursive text splitter matching LangChain semantics."""

    def __init__(
        self,
        chunk_size: int,
        chunk_overlap: int,
        separators: List[str],
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators

    def split_text(self, text: str) -> List[str]:
        return self._split(text, self.separators)

    def _split(self, text: str, seps: List[str]) -> List[str]:
        if len(text) <= self.chunk_size or not seps:
            return [text] if text.strip() else []
        sep = seps[0]
        if sep and sep in text:
            parts = text.split(sep)
            chunks: List[str] = []
            current = ""
            for i, part in enumerate(parts):
                piece = part if i == 0 else sep + part
                if len(current) + len(piece) <= self.chunk_size:
                    current += piece
                else:
                    if current.strip():
                        chunks.append(current.strip())
                    if len(piece) > self.chunk_size:
                        chunks.extend(self._split(piece, seps[1:]))
                        current = ""
                    else:
                        overlap_prefix = current[-self.chunk_overlap :] if self.chunk_overlap > 0 else ""
                        current = (overlap_prefix + piece) if len(overlap_prefix) + len(piece) <= self.chunk_size else piece
            if current.strip():
                chunks.append(current.strip())
            return chunks
        return self._split(text, seps[1:])


@dataclass
class DocumentChunk:
    """A single indexable chunk with full traceable source metadata."""

    chunk_id: str
    text: str
    metadata: Dict[str, object]


def _safe_slug(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()[:40]


def _build_context_header(sec: StructuredSection) -> str:
    """Prefix each chunk with concise provenance so embeddings know document & section."""
    parts = [f"Document: {sec.document_title}", f"Category: {sec.category_label}", f"Section: {sec.section_heading}"]
    if sec.policy_ref:
        parts.append(f"Ref: {sec.policy_ref}")
    return " | ".join(parts)


def chunk_sections(
    sections: List[StructuredSection],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> List[DocumentChunk]:
    """Split preprocessed StructuredSections into retrieval-ready DocumentChunks."""
    size = chunk_size if chunk_size is not None else settings.CHUNK_SIZE
    overlap = chunk_overlap if chunk_overlap is not None else settings.CHUNK_OVERLAP

    separators = ["\n\n", "\n[Structured Table]\n", "\n• ", "\n", ". ", " ", ""]
    if RecursiveCharacterTextSplitter is not None:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=size,
            chunk_overlap=overlap,
            separators=separators,
            keep_separator=True,
        )
    else:
        splitter = _FallbackRecursiveSplitter(
            chunk_size=size,
            chunk_overlap=overlap,
            separators=separators,
        )

    chunks: List[DocumentChunk] = []
    seen_ids: set[str] = set()

    for sec_idx, sec in enumerate(sections):
        header = _build_context_header(sec)
        source_stem = sec.source.replace(".pdf", "")

        # Keep FAQs, concise policy sections, and medium table-bearing sections intact
        # so conditions, table intros, and all rows remain together in a single chunk.
        keep_whole_limit = size + 650 if "[Structured Table]" in sec.text else size + 250
        if sec.block_type == "faq" or len(sec.text) <= keep_whole_limit:
            pieces = [sec.text.strip()]
        else:
            pieces = [p.strip() for p in splitter.split_text(sec.text) if p.strip()]

        for piece_idx, piece in enumerate(pieces):
            enriched_text = f"{header}\n{piece}"
            raw_id = f"{source_stem}_{sec.block_type[:3]}_{sec_idx:03d}_{piece_idx:02d}"
            # Guarantee uniqueness even across repeated invocations
            chunk_id = raw_id
            if chunk_id in seen_ids:
                chunk_id = f"{raw_id}_{hashlib.md5(enriched_text.encode('utf-8')).hexdigest()[:6]}"
            seen_ids.add(chunk_id)

            content_hash = hashlib.sha256(enriched_text.encode("utf-8")).hexdigest()[:16]
            metadata: Dict[str, object] = {
                "source": sec.source,
                "document_title": sec.document_title,
                "document_code": sec.document_code,
                "effective_date": sec.effective_date,
                "category": sec.category,
                "category_label": sec.category_label,
                "page": int(sec.page),
                "end_page": int(sec.end_page),
                "section": sec.section_heading,
                "chunk_type": sec.block_type,
                "policy_ref": sec.policy_ref or "",
                "merged_refs": sec.merged_refs or "",
                "duplicate_count": int(sec.duplicate_count),
                "content_hash": content_hash,
            }
            chunks.append(DocumentChunk(chunk_id=chunk_id, text=enriched_text, metadata=metadata))

    return chunks
