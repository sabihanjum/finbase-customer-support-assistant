"""Embedding service using all-MiniLM-L6-v2 (384-dim dense vectors).

Supports two backends:
1. ONNX Runtime + HuggingFace tokenizers (default; lightweight ~90 MB RAM, ideal for
   production hosting like Render free tier and offline execution from HF cache).
2. Sentence Transformers (optional when EMBEDDING_BACKEND=sentence_transformers).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import List, Optional

import numpy as np

from app.config import settings

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Singleton-style embedding generator guaranteeing identical index & query vectors."""

    MODEL_DIM: int = 384

    def __init__(
        self,
        model_name: str | None = None,
        backend: str | None = None,
        max_length: int | None = None,
    ) -> None:
        self.model_name = model_name or settings.EMBEDDING_MODEL
        self.backend = (backend or settings.EMBEDDING_BACKEND).lower()
        self.max_length = max_length or settings.EMBEDDING_MAX_LENGTH
        self._mode: Optional[str] = None
        self._session = None
        self._tokenizer = None
        self._st_model = None
        self._input_names: List[str] = []

    def _find_cached_onnx_dir(self) -> Optional[Path]:
        """Locate a locally cached ONNX snapshot without requiring network access."""
        hf_home = Path(os.getenv("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
        hub_dir = hf_home / "hub"
        repo_slug = "models--" + self.model_name.replace("/", "--")
        candidates = [
            hub_dir / repo_slug / "snapshots",
            hub_dir / "models--Qdrant--all-MiniLM-L6-v2-onnx" / "snapshots",
            hub_dir / "models--Xenova--all-MiniLM-L6-v2" / "snapshots",
        ]
        for snap_root in candidates:
            if not snap_root.exists():
                continue
            for snap in sorted(snap_root.iterdir(), reverse=True):
                if not snap.is_dir():
                    continue
                tok = snap / "tokenizer.json"
                if not tok.exists():
                    continue
                for onnx_name in ("model.onnx", "model_quantized.onnx"):
                    onnx_path = snap / onnx_name
                    if onnx_path.exists():
                        return snap
        return None

    def _init_onnx(self) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_dir = self._find_cached_onnx_dir()
        if model_dir is None:
            from huggingface_hub import hf_hub_download

            onnx_path = Path(hf_hub_download(repo_id=self.model_name, filename="model.onnx"))
            tok_path = Path(hf_hub_download(repo_id=self.model_name, filename="tokenizer.json"))
        else:
            onnx_path = (
                model_dir / "model.onnx"
                if (model_dir / "model.onnx").exists()
                else model_dir / "model_quantized.onnx"
            )
            tok_path = model_dir / "tokenizer.json"

        logger.info("Loading ONNX embedding model from %s", onnx_path)
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        self._input_names = [inp.name for inp in self._session.get_inputs()]

        self._tokenizer = Tokenizer.from_file(str(tok_path))
        if hasattr(self._tokenizer, "enable_truncation"):
            self._tokenizer.enable_truncation(max_length=self.max_length)
        if hasattr(self._tokenizer, "enable_padding"):
            self._tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        self._mode = "onnx"

    def _init_sentence_transformers(self) -> None:
        from sentence_transformers import SentenceTransformer  # type: ignore

        st_name = self.model_name.replace("-onnx", "").replace("Qdrant/", "sentence-transformers/")
        logger.info("Loading SentenceTransformer model: %s", st_name)
        self._st_model = SentenceTransformer(st_name)
        self._mode = "sentence_transformers"

    def _ensure_loaded(self) -> None:
        if self._mode is not None:
            return
        if self.backend == "sentence_transformers":
            self._init_sentence_transformers()
        elif self.backend == "onnx":
            self._init_onnx()
        else:
            try:
                self._init_onnx()
            except Exception as exc:
                logger.warning("ONNX embedding backend unavailable (%s); trying sentence_transformers", exc)
                self._init_sentence_transformers()

    def _encode_onnx(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        all_vecs: List[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encodings = self._tokenizer.encode_batch(batch)
            # Manual truncate + pad fallback guarantees compatibility across all tokenizers versions
            ids_list: List[List[int]] = []
            mask_list: List[List[int]] = []
            type_list: List[List[int]] = []
            for e in encodings:
                ids = list(e.ids)
                mask = list(e.attention_mask)
                tids = list(e.type_ids) if getattr(e, "type_ids", None) else [0] * len(ids)
                if len(ids) > self.max_length:
                    sep_id = ids[-1]
                    ids = ids[: self.max_length - 1] + [sep_id]
                    mask = mask[: self.max_length]
                    tids = tids[: self.max_length]
                ids_list.append(ids)
                mask_list.append(mask)
                type_list.append(tids)

            max_seq = max(len(x) for x in ids_list) if ids_list else 1
            for i in range(len(ids_list)):
                pad_len = max_seq - len(ids_list[i])
                if pad_len > 0:
                    ids_list[i].extend([0] * pad_len)
                    mask_list[i].extend([0] * pad_len)
                    type_list[i].extend([0] * pad_len)

            input_ids = np.array(ids_list, dtype=np.int64)
            attention_mask = np.array(mask_list, dtype=np.int64)
            token_type_ids = np.array(type_list, dtype=np.int64)

            feeds = {"input_ids": input_ids, "attention_mask": attention_mask}
            if "token_type_ids" in self._input_names:
                feeds["token_type_ids"] = token_type_ids

            outputs = self._session.run(None, feeds)
            token_embeddings = outputs[0]  # (batch, seq_len, hidden)

            # Mean pooling with attention mask
            mask_expanded = np.expand_dims(attention_mask, axis=-1).astype(np.float32)
            sum_embeddings = np.sum(token_embeddings * mask_expanded, axis=1)
            sum_mask = np.clip(np.sum(mask_expanded, axis=1), a_min=1e-9, a_max=None)
            pooled = sum_embeddings / sum_mask

            # L2 normalize for exact cosine similarity
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            normalized = pooled / np.clip(norms, a_min=1e-12, a_max=None)
            all_vecs.append(normalized.astype(np.float32))

        return np.vstack(all_vecs) if all_vecs else np.zeros((0, self.MODEL_DIM), dtype=np.float32)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Encode a batch of document texts into normalized 384-dim vectors."""
        if not texts:
            return []
        self._ensure_loaded()
        if self._mode == "onnx":
            return self._encode_onnx(texts).tolist()
        vecs = self._st_model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32).tolist()

    def embed_query(self, query: str) -> List[float]:
        """Encode a single customer query into a normalized 384-dim vector."""
        return self.embed_texts([query])[0]

    @property
    def info(self) -> dict:
        self._ensure_loaded()
        return {
            "model_name": self.model_name,
            "backend": self._mode,
            "dimensions": self.MODEL_DIM,
            "max_length": self.max_length,
        }


_embedding_singleton: Optional[EmbeddingService] = None


def get_embedding_service() -> EmbeddingService:
    """Return process-wide cached EmbeddingService so the model loads only once."""
    global _embedding_singleton
    if _embedding_singleton is None:
        _embedding_singleton = EmbeddingService()
    return _embedding_singleton
