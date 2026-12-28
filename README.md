# FinBase AI Customer Support Assistant (RAG)

An end-to-end, production-ready **Retrieval-Augmented Generation (RAG)** FinTech Customer Support Assistant built for the **ARTH Python Full Stack Developer / AI-ML Assignment**.

It indexes all **six official FinBase policy PDFs** (152 pages total), answers customer questions strictly from retrieved policy content with **verified document/section/page citations**, resolves **multi-turn follow-up questions**, and safely **abstains** when a question is outside the knowledge base.

---

## 1. Problem Statement

Generic LLM chatbots hallucinate financial rates, fees, GST applicability, and eligibility rules from pretraining data. FinBase requires a grounded customer support assistant that:

- Retrieves accurate policy clauses across six FinBase financial knowledge-base PDFs.
- Preserves exact financial figures (`₹1,00,000`, `8.00% p.a.`, `3% + 18% GST`, `T+2 business days`).
- Attaches verifiable citations built strictly from retrieved metadata (never LLM-invented).
- Explicitly abstains when supporting information does not exist in the knowledge base.
- Handles follow-up questions conversationally while grounding every answer in fresh retrieval.

## 2. Key Features

- **Span-level PDF Cleaning & Rupee Repair**: Restores corrupted `₹` symbols emitted as `('ZapfDingbats', 'I')` by PyMuPDF and `n` by `pdfplumber` across all 6 PDFs (**233 `₹` symbols restored, 0 suspect tokens left**).
- **Structured Table Extraction**: Detects **105 tables** via `pdfplumber` + PyMuPDF cell-bbox extraction and converts each row into explicit `Header: Value` statements so column alignment is preserved.
- **Metadata-Preserving Deduplication**: Collapses repeated boilerplate sections and cyclic FAQ clones only when normalized bodies match exactly, recording merged section ranges and policy codes in metadata.
- **Hybrid Retrieval (Dense + BM25 RRF)**: Combines 384-dim `all-MiniLM-L6-v2` semantic cosine search (ChromaDB) with a financial-domain-aware `BM25Okapi` index via **Reciprocal Rank Fusion (RRF)** and retrieval-time FAQ diversity filtering.
- **Multi-Layer Hallucination Prevention**: Dual relevance gating (dense cosine + fused RRF score), unsupported-product detection, strict grounding system prompt with prompt-injection-safe `<retrieved_context>` delimiters, and backend-constructed citations.
- **Session Memory & Follow-Up Query Rewriting**: Resolves elliptical queries (e.g., *"What about after 24 months?"*) into standalone retrieval queries while never treating chat history as a source of financial facts.
- **Automated Evaluation & Ablations**: 30-question benchmark (`backend/app/evaluation/test_questions.json`) with ablation tables comparing BM25 vs Dense vs Hybrid and Top-K (`2, 3, 4, 5`).
- **Lightweight Production Footprint**: Runs `all-MiniLM-L6-v2` via **ONNX Runtime** (~90 MB RAM vs ~2 GB for PyTorch), making it easy to deploy on free-tier container hosts like Render.
- **Docker & Cloud Ready**: Includes `backend/Dockerfile`, `docker-compose.yml`, `render.yaml`, and `frontend/vercel.json`.

---

## 3. System Architecture

```mermaid
flowchart TD
    subgraph Ingestion["A. Offline / Startup Document Ingestion (Hash-Idempotent)"]
        PDF["6 FinBase PDFs (152 pages)"] --> Loader["document_loader.py\nPyMuPDF span ₹ repair + pdfplumber tables"]
        Loader --> Prep["preprocessing.py\nTOC removal, typo fix, template dedup"]
        Prep --> Chunk["chunking.py\nHierarchical section/FAQ chunking + headers"]
        Chunk --> Emb["embeddings.py\nall-MiniLM-L6-v2 ONNX (384-d, L2 norm)"]
        Emb --> VDB[("ChromaDB Persistent Store\n+ SHA-256 Manifest")]
    end

    subgraph Query["B. Real-Time Customer Query Pipeline"]
        U["Customer Question (React UI)"] --> API["FastAPI POST /api/chat"]
        API --> Mem["memory.py\nFollow-up query rewriting"]
        Mem --> Ret["retriever.py\nChromaDB Dense + BM25Okapi RRF\n+ Diversity filter + Dual abstention gate"]
        VDB -.-> Ret
        Ret --> Check{"Sufficient Context?"}
        Check -- "No" --> Abstain["Safe Abstention Response\n(Zero fabricated citations)"]
        Check -- "Yes" --> LLM["llm_service.py\nGemini (google-genai) / OpenAI / Extractive"]
        LLM --> Cite["Backend Citation Builder\n(Strict retrieved metadata)"]
        Cite --> UI["Answer + Confidence + Expandable Sources"]
        Abstain --> UI
    end
```

---

## 4. Dataset Description (All 6 FinBase PDFs)

| File | Document Code | Category | Pages | Sections (Kept/Raw) | FAQs (Kept/Raw) | `₹` Restored | Tables Extracted |
| --- | --- | --- | ---: | :---: | :---: | ---: | ---: |
| `sample_1.pdf` | `FB-POL-FDW-2026-V3` | Fixed Deposits & Wealth | 25 | 9 / 22 | 21 / 100 | 25 | 16 |
| `sample_2.pdf` | `FB-SOP-PAY-2026-V4` | Payments, UPI & Refunds | 25 | 8 / 22 | 10 / 100 | 13 | 19 |
| `sample_3.pdf` | `FB-POL-CC-2026-V5` | Credit Cards | 26 | 13 / 27 | 10 / 100 | 53 | 19 |
| `sample_4.pdf` | `FB-POL-SAV-2026-V3` | Savings Accounts & Banking | 25 | 8 / 22 | 30 / 100 | 71 | 20 |
| `sample_5.pdf` | `FB-POL-PL-2026-V4` | Personal Loans | 26 | 16 / 29 | 60 / 100 | 55 | 16 |
| `sample_6.pdf` | `FB-POL-KYC-SEC-2026-V5` | KYC, Compliance & Security | 25 | 9 / 21 | 31 / 100 | 16 | 15 |
| **Total** | *Effective Oct 1, 2026* | **6 Domains** | **152** | **63 / 143** | **162 / 600** | **233** | **105** |

Result after preprocessing & chunking: **251 high-signal, traceable vector chunks**.

> **Why keep 60 FAQs in `sample_5.pdf`?** Our deduplicator intentionally preserves any FAQ whose policy details differ (e.g., `PL-02` vs `PL-04` tier codes or `Risk Level 1/2/3` escalation approvals) and pairs that with **retrieval-time diversity filtering** so cyclic clones never crowd out primary policy sections inside Top-K.

---

## 5. Technology Stack

| Layer | Technology | Rationale |
| --- | --- | --- |
| Language | Python 3.11+ / 3.13 | Mature AI/RAG ecosystem |
| Backend API | FastAPI + Pydantic v2 | Async-ready REST API with automatic OpenAPI docs (`/docs`) |
| PDF Parsing | PyMuPDF (`fitz`) + `pdfplumber` | Span-level glyph inspection (`₹` repair) + accurate table grid detection |
| Chunking | Hierarchical splitter (`langchain-text-splitters` compatible) | Keeps FAQs atomic and table sections whole with contextual provenance headers |
| Embeddings | `all-MiniLM-L6-v2` (ONNX Runtime, 384-d) | Lightweight (~90 MB RAM), fast CPU inference, no paid embedding API required |
| Vector DB | ChromaDB (persistent local SQLite/HNSW) | Cosine similarity, metadata filtering, zero external service required |
| Sparse Retrieval | Custom `BM25Okapi` (`bm25.py`) | Zero-dependency lexical index preserving `₹`, `%`, `T+2`, `15G`, and `U69` |
| LLM | Gemini API (`google-genai`, `gemini-2.5-flash`) | Configurable support for Gemini, OpenAI-compatible APIs, or local extractive fallback |
| Frontend | React 19 + Vite | Clean FinTech chat interface with expandable source cards & KB inspector modal |
| Testing | Pytest + FastAPI `TestClient` | Unit, retrieval, abstention, memory, and API integration coverage |
| Deployment | Docker, Render (backend), Vercel (frontend) | Reproducible container build with pre-indexed vector store |

---

## 6. RAG Pipeline Details

1. **Preprocessing (`backend/app/services/preprocessing.py`)**:
   - Strips Table of Contents anchor links (`[Section X...](#section-x)`).
   - Removes leaked markdown `**` markers.
   - Fixes missing-space extraction artifacts (`Authenticationmandatory` → `Authentication mandatory`).
   - Rejoins hard-wrapped prose lines without merging headings, bullets, or table rows.
   - Performs conservative template deduplication preserving merged ranges in `merged_refs`.
2. **Chunking (`backend/app/services/chunking.py`)**:
   - `chunk_size=700`, `chunk_overlap=100` for long prose sections.
   - FAQs stay intact as atomic chunks; table-bearing sections stay whole up to 1,350 chars so intro lines and all rows stay coupled.
   - Every chunk begins with a contextual header: `Document: ... | Category: ... | Section: ... | Ref: ...`.
3. **Embeddings & Storage (`embeddings.py`, `vector_store.py`)**:
   - L2-normalized 384-dim vectors stored in ChromaDB (`hnsw:space: cosine`).
   - SHA-256 manifest tracks file hashes + chunking config so restarts never duplicate records.
4. **Hybrid Retrieval (`retriever.py`)**:
   - Dense top-12 + BM25 top-12 fused via RRF (`dense_weight=0.65`, `bm25_weight=0.35`, `RRF_K=60`).
   - Soft category boost (`+0.04`) only when keywords match unambiguously — never drops valid cross-product clauses.
   - Retrieval-time FAQ diversity filter ensures every Top-K slot adds distinct information.
   - Dual abstention gate: rejects queries with best dense similarity `< 0.32`, fused relevance `< 0.34`, or explicitly unsupported products not present in the corpus.
5. **Grounded Generation & Citations (`llm_service.py`)**:
   - Strict system instructions treating `<retrieved_context>` and `<customer_question>` as untrusted data.
   - Citations are assembled exclusively by the backend from retrieved metadata (`source`, `page`, `section`, `policy_ref`, `effective_date`, `document_code`).
   - If no API key is configured, runs in a clearly labeled **grounded extractive mode** so the full pipeline remains runnable and verifiable offline.

---

## 7. Evaluation Methodology & Actual Results

Run the automated benchmark yourself:

```bash
python backend/app/evaluation/evaluate.py --top-k 4 --mode hybrid
```

**Benchmark**: `backend/app/evaluation/test_questions.json` — **30 curated questions** verified directly against the 6 PDFs:
- 26 answerable questions across all 6 PDFs (direct factual, numerical, conditional, comparison, multi-condition, paraphrased, and explicit exclusion policy)
- 4 unanswerable out-of-scope questions (30-year home loan, travel insurance, car loan, PPF account)

### Retrieval Mode Ablation (Top-K = 4, 251 chunks)

| Mode | Hit@4 | Source Precision@4 | MRR | Context Fact Recall | Abstention Rate |
| --- | :---: | :---: | :---: | :---: | :---: |
| BM25 only | 1.000 | 0.894 | 1.000 | 1.000 | 1.000 |
| Dense only (`MiniLM`) | 1.000 | 0.856 | 0.981 | 1.000 | 1.000 |
| **Hybrid RRF (Selected)** | **1.000** | **0.904** | **1.000** | **1.000** | **1.000** |

### Top-K Ablation (Hybrid RRF)

| Top-K | Hit@K | Source Precision@K | MRR | Context Fact Recall | Abstention Rate |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 2 | 1.000 | 0.962 | 1.000 | 0.962 | 1.000 |
| 3 | 1.000 | 0.910 | 1.000 | 0.981 | 1.000 |
| **4 (Selected)** | **1.000** | **0.904** | **1.000** | **1.000** | **1.000** |
| 5 | 1.000 | 0.862 | 1.000 | 1.000 | 1.000 |

### End-to-End Evaluation Summary (`eval_results.json`)

| Metric | Measured Result |
| --- | :---: |
| Answerable Pass Rate | **100.0%** (26 / 26) |
| Average Answer Fact Recall | **100.0%** |
| Source Citation Accuracy | **100.0%** |
| False Abstentions | **0** |
| Unanswerable Abstention Rate | **100.0%** (4 / 4) |

> Measured with the deterministic grounded extractive mode (so numbers are 100% reproducible without API variance). Adding `GEMINI_API_KEY` enables natural-language synthesis over the exact same 100%-recall retrieved context.

### Iterative Improvement Recorded
Before adding retrieval-time FAQ diversity filtering, `sample_1`/`sample_4`/`sample_5`/`sample_6` cyclic FAQ clones occupied multiple Top-4 slots, yielding **80.8% end-to-end pass rate** and **89.7% answer fact recall** (5 partials/failures). Adding normalized signature deduplication inside `HybridRetriever.retrieve()` and extractive line ranking raised end-to-end pass rate to **100.0%** and Context Fact Recall from **0.981 → 1.000**.

---

## 8. API Documentation

Interactive Swagger UI is served at `http://127.0.0.1:8000/docs`.

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Readiness, chunk count, active LLM provider & session count |
| `GET` | `/api/kb/stats` | Full document inventory, preprocessing metrics, retrieval config |
| `GET` | `/api/suggestions` | Sample customer queries covering all 6 PDFs + out-of-scope test |
| `POST` | `/api/chat` | Run RAG pipeline (`question`, optional `conversation_id`, `category_filter`, `top_k`) |
| `GET` | `/api/chat/{id}/history` | Retrieve conversation history for a session |
| `DELETE` | `/api/chat/{id}` | Reset a conversation session |
| `POST` | `/api/kb/reindex` | Trigger hash-checked re-indexing (`?force=true` to rebuild) |

Example `POST /api/chat` request:
```json
{
  "question": "What is the foreclosure charge if I close my personal loan within 18 months?",
  "conversation_id": "session_001"
}
```

Example response shape:
```json
{
  "answer": "...",
  "sources": [
    {
      "document": "sample_5.pdf",
      "document_title": "FinBase Personal Loans Master Policy & Operational Manual",
      "document_code": "FB-POL-PL-2026-V4",
      "effective_date": "October 1, 2026",
      "category": "Personal Loans",
      "section": "Section 6.2: Foreclosure Charges & Rules",
      "page": 2,
      "policy_ref": "",
      "relevance_score": 0.941,
      "dense_similarity": 0.728,
      "snippet": "..."
    }
  ],
  "grounded": true,
  "abstained": false,
  "confidence": 0.941,
  "retrieval_mode": "hybrid",
  "rewritten_query": null,
  "conversation_id": "session_001",
  "provider": "gemini",
  "model": "gemini-2.5-flash",
  "latency_ms": 412.5
}
```

---

## 9. Local Setup & Running

### Prerequisites
- Python 3.11+
- Node.js 18+ (LTS)
- Optional: a Gemini API key from Google AI Studio (`GEMINI_API_KEY`)

### 1. Backend
```bash
cd finbase-customer-support-assistant/backend
python -m venv venv
# Windows: venv\Scripts\activate   |   Mac/Linux: source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Edit .env and set GEMINI_API_KEY=<your-key> (optional; extractive mode works offline)

# Build the persistent ChromaDB index once
python scripts/ingest.py

# Start FastAPI server
uvicorn app.main:app --reload --port 8000
```

### 2. Frontend
```bash
cd finbase-customer-support-assistant/frontend
npm install
npm run dev
```
Open `http://localhost:5173`. Vite proxies `/api` requests automatically to `http://127.0.0.1:8000`.

### 3. Run Tests & Evaluation
```bash
python -m pytest tests/test_rag_pipeline.py -v
python backend/app/evaluation/evaluate.py --top-k 4 --mode hybrid
```

---

## 10. Environment Variables

See `backend/.env.example` and `frontend/.env.example`:

- `LLM_PROVIDER`: `auto` | `gemini` | `openai` | `extractive`
- `GEMINI_API_KEY`: Gemini API key (`google-genai` SDK)
- `LLM_MODEL`: default `gemini-2.5-flash`
- `OPENAI_API_KEY` / `OPENAI_BASE_URL`: optional OpenAI-compatible provider
- `EMBEDDING_MODEL`: default `Qdrant/all-MiniLM-L6-v2-onnx`
- `VECTOR_DB_PATH`: default `./vector_store`
- `CHUNK_SIZE` / `CHUNK_OVERLAP`: defaults `700` / `100`
- `RETRIEVAL_MODE` / `RETRIEVAL_TOP_K`: defaults `hybrid` / `4`
- `MIN_DENSE_SIMILARITY` / `MIN_RELEVANCE_SCORE`: defaults `0.32` / `0.34`
- `CORS_ORIGINS` / `FRONTEND_URL`: set to your deployed frontend origin in production
- `VITE_API_BASE_URL` (frontend): deployed FastAPI backend URL

---

## 11. Deployment Guide (Public URL)

### Backend on Render (Docker)
1. Push this repository to GitHub.
2. Create a **New Web Service** on Render pointing to `render.yaml` (or root dir `backend/`, runtime `Docker`).
   - `backend/Dockerfile` downloads the ONNX model and builds the ChromaDB index **at image build time**, so restarts never lose the vector database even on ephemeral disks.
3. Set environment variables in Render dashboard: `GEMINI_API_KEY`, `FRONTEND_URL`, `CORS_ORIGINS`.
4. Verify `https://<your-backend>.onrender.com/api/health`.

### Frontend on Vercel
1. Import the repo into Vercel with root directory `frontend`.
2. Set `VITE_API_BASE_URL=https://<your-backend>.onrender.com`.
3. Deploy and verify in an incognito browser across all 6 categories, follow-ups, and the unsupported home-loan query.

### Docker Compose (Local Full Stack)
```bash
docker compose up --build
```

---

## 12. Limitations & Future Improvements

- **In-memory session store**: Suitable for single-instance deployment; replace with Redis/Postgres for multi-worker horizontal scaling.
- **Minor policy wording variance across sections vs FAQs**: For example, `sample_5.pdf` Section 6.2 states `3%` foreclosure before 24 months while FAQ Q001 adds `plus 18% GST`. Hybrid retrieval intentionally surfaces both chunks together so the LLM reports complete terms.
- **Future improvements**:
  - Cross-encoder reranker (`bge-reranker-base`) on top-12 candidates.
  - Server-Sent Events (SSE) token streaming for lower perceived latency.
  - Automated LLM-as-a-judge CI evaluation for faithfulness and hallucination rate on Gemini outputs.
  - Admin PDF upload UI for live incremental re-indexing.

---

## 13. Submission Deliverables

- **5-Minute Video Script**: See [`docs/video_script.md`](docs/video_script.md)
- **Evaluation Report**: [`backend/app/evaluation/eval_results.json`](backend/app/evaluation/eval_results.json)
- **GitHub Repository**: *(add your repo URL after pushing)*
- **Live Deployed URL**: *(add your Vercel/Render URL after deploying)*
- **Video Explanation URL**: *(add your 5-minute video link)*
