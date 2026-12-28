"""Standalone CLI script to ingest all six FinBase PDFs into ChromaDB."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.services.vector_store import VectorStoreService


def main() -> None:
    parser = argparse.ArgumentParser(description="Index FinBase PDF knowledge base into ChromaDB.")
    parser.add_argument("--force", action="store_true", help="Force full re-indexing even if hashes match.")
    parser.add_argument("--no-dedup", action="store_true", help="Disable template deduplication.")
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--chunk-overlap", type=int, default=None)
    args = parser.parse_args()

    store = VectorStoreService()
    result = store.ensure_indexed(
        force=args.force,
        dedup=False if args.no_dedup else None,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
