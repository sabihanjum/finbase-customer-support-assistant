# 5-Minute Explanation Video Script — FinBase AI Customer Support Assistant

> Target duration: **4:45 – 5:00** (strict maximum: 5 minutes).
> Keep the running app, architecture diagram, and `eval_results.json` open before recording.

---

## 0:00 – 0:30 | Problem Understanding
- FinBase has **six official policy PDFs** (~152 pages total): Fixed Deposits & Wealth (`sample_1.pdf`), Payments/UPI & Refunds (`sample_2.pdf`), Credit Cards (`sample_3.pdf`), Digital Savings Accounts (`sample_4.pdf`), Personal Loans (`sample_5.pdf`), and KYC & Security (`sample_6.pdf`).
- A generic LLM guesses rates and fees from pretraining. This project uses **Retrieval-Augmented Generation (RAG)** so every response is grounded in the exact FinBase policy PDF, shows verified citations, and abstains cleanly when information is missing.

## 0:30 – 1:15 | System Architecture
- Walk through the two distinct flows using the architecture diagram in `README.md`:
  - **Offline Ingestion Pipeline** (run once or when PDF hashes change): PDFs → Span-level Rupee Repair & Table Extraction → Cleaning & Metadata-Preserving Deduplication → Hierarchical Chunking → `all-MiniLM-L6-v2` 384-d Embeddings (ONNX) → Persistent ChromaDB + SHA-256 Manifest.
  - **Online Query Pipeline**: Customer Question → Session Memory & Follow-up Query Rewriting → Hybrid Retrieval (ChromaDB Cosine + BM25Okapi via RRF + Diversity Filter) → Dual Abstention Gate → Grounded LLM (`gemini-2.5-flash`) → Verified Citations from Metadata → React UI.

## 1:15 – 2:00 | Real Data Engineering Findings
- Highlight **three concrete discoveries** from inspecting the six actual PDFs:
  1. **Corrupted Rupee Glyph (`₹`)**: PyMuPDF extracted `₹` as `('ZapfDingbats', 'I')` (`I50,000`), and `pdfplumber` extracted it as `n` (`n1,000`). Span-level font-aware repair restored **233 exact `₹` symbols** with zero suspect tokens remaining.
  2. **Tables & Reading Order**: Used `pdfplumber` table detection combined with PyMuPDF span extraction inside cell bounding boxes (**105 tables** converted into explicit `Header: Value` sentences) and kept medium table sections whole so headers never split from rows.
  3. **Massive Template Duplication**: Each PDF had 12–14 repeated boilerplate sections and 100 cyclic FAQs (only 10–60 unique after preserving differing audit codes). Template deduplication + retrieval-time diversity filtering prevented cyclic clones from crowding out primary policy sections.

## 2:00 – 2:40 | Retrieval, Embeddings & Grounding Decisions
- **Embeddings**: `all-MiniLM-L6-v2` via **ONNX Runtime** (384-dim, L2-normalized, ~90 MB RAM vs ~2 GB for PyTorch — ideal for free-tier deployment).
- **Hybrid Search (RRF)**: Combines semantic similarity with a financial-aware `BM25Okapi` tokenizer that preserves `₹1,00,000`, `18%`, `T+2`, and error codes like `U69`.
- **Anti-Hallucination Safeguards**: Dual abstention threshold + unsupported product check + prompt-injection-safe `<retrieved_context>` delimiters + backend-constructed citations (LLM never invents filenames or pages).

## 2:40 – 3:20 | Evaluation Methodology & Results
- Show the **30-question evaluation benchmark** (`backend/app/evaluation/test_questions.json`) spanning direct factual, numerical, conditional, comparison, multi-condition, paraphrased, exclusion policy, and 4 unanswerable questions.
- Present the ablation table comparing BM25 vs Dense vs Hybrid RRF and Top-K (`2, 3, 4, 5`) — justify choosing **Hybrid RRF with Top-K = 4**.

## 3:20 – 4:30 | Live Demo
Ask these 5 questions in order:
1. *"What is the minimum and maximum deposit amount for a FinBase Fixed Deposit?"* → Show `sample_1.pdf` citation & expand snippet.
2. *"What happens when a UPI payment fails after the amount is debited?"* → Show `T+2 business days` & `₹100/day` compensation (`sample_2.pdf`).
3. *"What is the foreclosure charge if I close my personal loan within 18 months?"* → Follow up with *"And what about after 24 months?"* to demonstrate **follow-up query rewriting**.
4. *"What documents are required for Video KYC verification?"* → Show `sample_6.pdf` citation.
5. *"Does FinBase offer a home loan with a 30-year tenure?"* → Demonstrate **safe abstention** (`Not in Knowledge Base`, zero citations).
- Click **Knowledge Base** in the header to show live ChromaDB + preprocessing telemetry.

## 4:30 – 5:00 | Trade-offs & Future Improvements
- **Trade-offs**: ONNX MiniLM trades tiny accuracy vs larger embedding models for fast CPU inference and low memory; in-memory sessions keep architecture simple for single-instance deployment.
- **Future work**: Cross-encoder reranking, Redis-backed distributed conversation memory, automated LLM-as-a-judge CI evaluation, SSE token streaming, and incremental PDF upload UI.
