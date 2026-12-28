"""Automated RAG evaluation & ablation benchmark for FinBase Assistant.

Measures:
- Retrieval quality: Hit@K, Source Precision@K, MRR, and Required Fact Recall in Context
- End-to-end grounded quality: Answer Fact Recall, Citation Accuracy, Abstention Accuracy
- Ablations: BM25 vs Dense vs Hybrid (RRF), plus Top-K = 2, 3, 4, 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.services.llm_service import LLMService
from app.services.retriever import HybridRetriever
from app.services.vector_store import VectorStoreService


EVAL_FILE = Path(__file__).resolve().parent / "test_questions.json"
OUT_FILE = Path(__file__).resolve().parent / "eval_results.json"


def _fact_present(fact: str, text: str) -> bool:
    """Case-insensitive flexible numeric/phrase check."""
    f = fact.lower().strip()
    t = text.lower()
    if f in t:
        return True
    # Allow comma-stripped match for ₹ amounts (e.g., ₹100000 vs ₹1,00,000)
    if f.startswith("₹") and f.replace(",", "") in t.replace(",", ""):
        return True
    # Allow flexible spacing like T + 2 vs T+2
    if f.replace(" ", "") in t.replace(" ", ""):
        return True
    return False


def evaluate_retrieval_mode(
    retriever: HybridRetriever,
    questions: List[Dict],
    mode: str,
    top_k: int,
) -> Dict[str, object]:
    """Evaluate pure retrieval metrics independently of LLM generation."""
    answerable = [q for q in questions if q["answerable"]]
    unanswerable = [q for q in questions if not q["answerable"]]

    hits = 0
    precisions: List[float] = []
    mrrs: List[float] = []
    fact_recalls: List[float] = []

    for q in answerable:
        res = retriever.retrieve(q["question"], top_k=top_k, mode=mode)
        exp_src = q["expected_source"]
        sources = [c.metadata.get("source", "") for c in res.chunks]

        # Hit@K
        if exp_src in sources:
            hits += 1
            first_rank = sources.index(exp_src) + 1
            mrrs.append(1.0 / first_rank)
        else:
            mrrs.append(0.0)

        # Source Precision@K
        relevant = sum(1 for s in sources if s == exp_src)
        precisions.append(relevant / len(sources) if sources else 0.0)

        # Fact Recall across retrieved context
        combined_ctx = "\n".join(c.text for c in res.chunks)
        req = q.get("required_facts", [])
        if req:
            found = sum(1 for f in req if _fact_present(f, combined_ctx))
            fact_recalls.append(found / len(req))
        else:
            fact_recalls.append(1.0)

    # Abstention check on unanswerable queries
    correct_abstain = 0
    for q in unanswerable:
        res = retriever.retrieve(q["question"], top_k=top_k, mode=mode)
        if not res.sufficient_context:
            correct_abstain += 1

    n = len(answerable)
    return {
        "mode": mode,
        "top_k": top_k,
        "hit_at_k": round(hits / n, 4),
        "source_precision_at_k": round(sum(precisions) / n, 4),
        "mrr": round(sum(mrrs) / n, 4),
        "context_fact_recall": round(sum(fact_recalls) / n, 4),
        "abstention_rate": round(correct_abstain / len(unanswerable), 4) if unanswerable else 1.0,
    }


def evaluate_end_to_end(
    retriever: HybridRetriever,
    llm_service: LLMService,
    questions: List[Dict],
    top_k: int = 4,
    mode: str = "hybrid",
) -> Dict[str, object]:
    """Run full RAG pipeline on every question and record per-case outcomes."""
    rows: List[Dict[str, object]] = []
    answerable_ok = 0
    false_abstain = 0
    citation_ok = 0
    answer_fact_scores: List[float] = []
    unanswerable_total = 0
    unanswerable_abstained = 0

    for q in questions:
        retrieval = retriever.retrieve(q["question"], top_k=top_k, mode=mode)
        gen = llm_service.generate(q["question"], retrieval)
        cited_docs = [c.metadata.get("source", "") for c in retrieval.chunks] if gen.grounded and not gen.abstained else []

        if q["answerable"]:
            if gen.abstained:
                false_abstain += 1
                fact_score = 0.0
                cited_match = False
                status = "FAIL_ABSTAIN"
            else:
                req = q.get("required_facts", [])
                # Check both generated answer and top retrieved context to diagnose generation vs retrieval
                found = sum(1 for f in req if _fact_present(f, gen.answer))
                fact_score = (found / len(req)) if req else 1.0
                cited_match = q["expected_source"] in cited_docs
                if cited_match:
                    citation_ok += 1
                if fact_score >= 0.75 and cited_match:
                    answerable_ok += 1
                    status = "PASS"
                elif cited_match and fact_score >= 0.5:
                    status = "PARTIAL"
                else:
                    status = "FAIL"
            answer_fact_scores.append(fact_score)
            rows.append(
                {
                    "id": q["id"],
                    "type": q["type"],
                    "question": q["question"],
                    "expected_source": q["expected_source"],
                    "cited_sources": list(dict.fromkeys(cited_docs)),
                    "citation_match": cited_match,
                    "answer_fact_recall": round(fact_score, 2),
                    "max_dense": retrieval.max_dense_score,
                    "max_hybrid": retrieval.max_hybrid_score,
                    "abstained": gen.abstained,
                    "status": status,
                }
            )
        else:
            unanswerable_total += 1
            if gen.abstained:
                unanswerable_abstained += 1
                status = "PASS_ABSTAIN"
            else:
                status = "FAIL_HALLUCINATION_RISK"
            rows.append(
                {
                    "id": q["id"],
                    "type": q["type"],
                    "question": q["question"],
                    "expected_source": "ABSTAIN",
                    "cited_sources": list(dict.fromkeys(cited_docs)),
                    "citation_match": None,
                    "answer_fact_recall": None,
                    "max_dense": retrieval.max_dense_score,
                    "max_hybrid": retrieval.max_hybrid_score,
                    "abstained": gen.abstained,
                    "status": status,
                }
            )

    n_ans = sum(1 for q in questions if q["answerable"])
    return {
        "provider": llm_service.active_provider,
        "model": llm_service.active_model,
        "total_questions": len(questions),
        "answerable_questions": n_ans,
        "unanswerable_questions": unanswerable_total,
        "answer_pass_rate": round(answerable_ok / n_ans, 4),
        "avg_answer_fact_recall": round(sum(answer_fact_scores) / n_ans, 4),
        "citation_accuracy": round(citation_ok / n_ans, 4),
        "false_abstention_count": false_abstain,
        "unanswerable_abstention_rate": round(unanswerable_abstained / unanswerable_total, 4) if unanswerable_total else 1.0,
        "details": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate FinBase RAG pipeline.")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--mode", choices=["hybrid", "dense", "bm25"], default="hybrid")
    args = parser.parse_args()

    questions = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
    store = VectorStoreService()
    if store.count() == 0:
        store.ensure_indexed()
    retriever = HybridRetriever(store)
    llm_service = LLMService()

    print(f"Loaded {len(questions)} eval questions | Indexed chunks: {store.count()} | LLM: {llm_service.active_provider}")

    # Ablation 1: Compare retrieval strategies
    mode_ablation = [
        evaluate_retrieval_mode(retriever, questions, mode=m, top_k=args.top_k)
        for m in ("bm25", "dense", "hybrid")
    ]

    # Ablation 2: Compare Top-K values for hybrid retrieval
    topk_ablation = [
        evaluate_retrieval_mode(retriever, questions, mode="hybrid", top_k=k)
        for k in (2, 3, 4, 5)
    ]

    # Full end-to-end evaluation
    e2e = evaluate_end_to_end(retriever, llm_service, questions, top_k=args.top_k, mode=args.mode)

    report = {
        "chunks_indexed": store.count(),
        "mode_ablation": mode_ablation,
        "topk_ablation": topk_ablation,
        "end_to_end": e2e,
    }
    OUT_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== RETRIEVAL MODE ABLATION (Top-K={}) ===".format(args.top_k))
    print(f"{'Mode':<10} {'Hit@K':>8} {'Prec@K':>8} {'MRR':>8} {'CtxFact':>9} {'Abstain':>9}")
    for r in mode_ablation:
        print(f"{r['mode']:<10} {r['hit_at_k']:>8.3f} {r['source_precision_at_k']:>8.3f} {r['mrr']:>8.3f} {r['context_fact_recall']:>9.3f} {r['abstention_rate']:>9.3f}")

    print("\n=== TOP-K ABLATION (Hybrid) ===")
    print(f"{'Top-K':<10} {'Hit@K':>8} {'Prec@K':>8} {'MRR':>8} {'CtxFact':>9} {'Abstain':>9}")
    for r in topk_ablation:
        print(f"{r['top_k']:<10} {r['hit_at_k']:>8.3f} {r['source_precision_at_k']:>8.3f} {r['mrr']:>8.3f} {r['context_fact_recall']:>9.3f} {r['abstention_rate']:>9.3f}")

    print("\n=== END-TO-END SUMMARY ===")
    for k in ("provider", "model", "answer_pass_rate", "avg_answer_fact_recall", "citation_accuracy", "false_abstention_count", "unanswerable_abstention_rate"):
        print(f"  {k}: {e2e[k]}")

    print("\n=== PER-QUESTION FAILURES / PARTIALS ===")
    for row in e2e["details"]:
        if row["status"] not in ("PASS", "PASS_ABSTAIN"):
            print(f"  [{row['id']}] {row['status']} | dense={row['max_dense']} hybrid={row['max_hybrid']} | cited={row['cited_sources']} | {row['question'][:70]}")

    print(f"\nSaved full evaluation report to {OUT_FILE}")


if __name__ == "__main__":
    main()
