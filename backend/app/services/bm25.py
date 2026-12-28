"""Zero-dependency BM25Okapi sparse retriever tuned for financial terminology."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Tuple


_STOPWORDS = {
    "the", "is", "are", "was", "were", "a", "an", "of", "to", "in", "on", "at",
    "for", "and", "or", "by", "be", "with", "as", "that", "this", "it", "from",
    "my", "your", "i", "me", "we", "our", "do", "does", "did", "can", "could",
    "would", "should", "what", "when", "where", "which", "who", "how", "will",
    "have", "has", "had", "if", "any", "all", "about", "there", "their", "them",
    "finbase",
}

# Keep rupee figures, percentages, T+2, clause codes, response codes intact
_TOKEN_RE = re.compile(r"₹[\d,]+(?:\.\d+)?|\d+(?:\.\d+)?%|[a-z]+[\+\-][a-z0-9]+|[a-z0-9]+", re.I)


def tokenize_financial(text: str) -> List[str]:
    """Tokenize text while preserving financial amounts, percentages, and codes."""
    raw = _TOKEN_RE.findall(text.lower())
    tokens: List[str] = []
    for tok in raw:
        if tok in _STOPWORDS:
            continue
        # Also emit comma-stripped variant for rupee figures so ₹100000 matches ₹1,00,000
        if tok.startswith("₹"):
            tokens.append(tok.replace(",", ""))
        else:
            tokens.append(tok)
    return tokens


class BM25Index:
    """Standard Okapi BM25 index over chunk texts and IDs."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_ids: List[str] = []
        self.doc_freqs: List[Counter[str]] = []
        self.doc_lens: List[int] = []
        self.avg_doc_len: float = 0.0
        self.idf: Dict[str, float] = {}

    def build(self, doc_ids: List[str], texts: List[str]) -> None:
        """Build inverted statistics from indexed chunk texts."""
        self.doc_ids = list(doc_ids)
        self.doc_freqs = []
        self.doc_lens = []
        df: Counter[str] = Counter()

        for txt in texts:
            toks = tokenize_financial(txt)
            tf = Counter(toks)
            self.doc_freqs.append(tf)
            self.doc_lens.append(len(toks))
            for term in tf.keys():
                df[term] += 1

        n_docs = len(doc_ids)
        self.avg_doc_len = (sum(self.doc_lens) / n_docs) if n_docs > 0 else 1.0
        self.idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def search(self, query: str, top_k: int = 12) -> List[Tuple[str, float]]:
        """Return top-k (doc_id, bm25_score) pairs sorted descending."""
        if not self.doc_ids:
            return []
        q_tokens = tokenize_financial(query)
        if not q_tokens:
            return []

        scores: List[Tuple[str, float]] = []
        for idx, tf in enumerate(self.doc_freqs):
            dl = self.doc_lens[idx]
            denom_base = self.k1 * (1.0 - self.b + self.b * (dl / self.avg_doc_len))
            score = 0.0
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                score += idf * (freq * (self.k1 + 1.0)) / (freq + denom_base)
            if score > 0.0:
                scores.append((self.doc_ids[idx], score))

        scores.sort(key=lambda pair: pair[1], reverse=True)
        return scores[:top_k]
