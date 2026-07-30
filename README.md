# Academic Paper Q&A — RAG System

[![CI](https://github.com/mohammed-benghanem/academic-paper-qa-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/mohammed-benghanem/academic-paper-qa-rag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)

A Retrieval-Augmented Generation (RAG) application for querying academic PDF papers in natural language. Upload research papers, ask questions, and get answers grounded in the source text with citations — powered by a pluggable LLM backend (local via [Ollama](https://ollama.com) by default, or OpenAI/Anthropic), so you choose whether your data ever leaves your machine.

## Why this project

Reading through dozens of PDFs to answer a single question ("what dataset did they use?", "what were the limitations?") doesn't scale. This system indexes papers into a vector database and retrieves the most relevant passages for a question, then asks a local LLM to synthesize an answer strictly from that retrieved context — reducing hallucination and keeping the whole pipeline private and free to run.

## Architecture

```mermaid
flowchart LR
    subgraph Client
        UI[React SPA]
    end

    subgraph API["FastAPI Backend"]
        Upload["/upload"]
        Query["/query"]
        Docs["/documents"]
    end

    subgraph Pipeline["RAG Pipeline"]
        Extract[PDF Text Extraction]
        Chunk[Sentence-aware Chunking]
        Embed[Sentence-Transformers\nEmbeddings]
        Store[(ChromaDB\nVector Store)]
        Vector[Vector Search\nwide candidate pool]
        BM25[BM25\nLexical Search]
        Fuse[Reciprocal Rank\nFusion]
        Rerank[Cross-Encoder\nRe-rank]
        Generate[Pluggable LLM\nOllama / OpenAI / Anthropic]
    end

    UI -->|PDF upload| Upload --> Extract --> Chunk --> Embed --> Store
    UI -->|question| Query --> Vector --> Store
    Query --> BM25 --> Store
    Vector --> Fuse
    BM25 --> Fuse
    Fuse --> Rerank --> Generate --> UI
    UI --> Docs --> Store
```

**Flow:** PDF → text extraction → sentence-aware chunking → embedding (`all-MiniLM-L6-v2`) → ChromaDB → hybrid retrieval (bi-encoder vector search + BM25 lexical search over a wide candidate pool, fused via Reciprocal Rank Fusion) → cross-encoder re-ranking (`ms-marco-MiniLM-L-6-v2`) down to the final top-k → context-grounded LLM answer, streamed token-by-token, with source attribution and a confidence score.

Retrieval is three-stage. First, two independent recall passes run over the same candidate pool: a bi-encoder vector search (semantic similarity — good at paraphrase, weak on exact terms) and BM25 lexical search (exact keyword/acronym/number matches — the classic complement to embeddings). Reciprocal Rank Fusion combines their rankings into one candidate list without needing to reconcile their different score scales. Finally, a cross-encoder re-scores each fused candidate against the full question text (slower per-pair, but far better at judging actual relevance) before the top-k are handed to the LLM. Both hybrid search (`use_hybrid`) and re-ranking (`use_reranker`) are toggleable per-request so the before/after difference — in source order, per-source scores, and answer confidence — is directly observable in the UI.

Answers stream to the browser as they're generated rather than waiting for the full response: `POST /query/stream` returns Server-Sent Events (`metadata` → `token`* → `done`), and the React client renders each token as it arrives via `fetch` + a `ReadableStream` reader (SSE's native `EventSource` can't POST a JSON body, so this is the same pattern OpenAI/Anthropic-style chat UIs use). Source attribution and confidence are sent in the first `metadata` event, before generation even starts, since they only depend on retrieval.

## Features

- **PDF ingestion** with text extraction and overlapping, sentence-aware chunking
- **Hybrid retrieval** — bi-encoder vector search + BM25 lexical search fused via Reciprocal Rank Fusion, then cross-encoder re-ranking for precision; both stages toggleable per query
- **Streaming answers** — token-by-token via Server-Sent Events, so the UI renders the response as it's generated instead of blocking on the full answer
- **Pluggable LLM backend** — Ollama (local, default), OpenAI, or Anthropic, selected with one `LLM_PROVIDER` setting; generation code is written once against a common provider interface
- **Grounded answers** with a deterministic extractive fallback when no LLM is available or configured
- **Source attribution** — every answer lists which uploaded papers it drew from, with vector similarity, BM25, and re-ranked relevance scores wherever each applies
- **Similarity/relevance-based confidence score**, not a placeholder heuristic
- **Document management** — upload, list, and delete indexed papers, with drag-and-drop in the UI
- **Type-safe frontend** — a React + TypeScript SPA with interfaces mirroring the backend's Pydantic schemas
- **Config via environment variables** (`.env`), no hardcoded paths or hosts
- **Optional API-key auth and per-route rate limiting** — off by default for local use, one `API_KEY` setting away from requiring a shared secret on every request
- **Retrieval quality is measured, not assumed** — a Recall@1/MRR benchmark against an adversarial golden set (near-duplicate documents differing only in one numeric code) shows plain vector search at 35% recall vs. 100% for the full hybrid+re-rank pipeline
- **Dockerized** — one command brings up backend, frontend, and Ollama together
- **Tested** — pytest (backend) and Vitest + React Testing Library (frontend), both mocking external services so CI needs no GPU, model downloads, or a running Ollama

## Tech stack

| Layer | Technology |
|---|---|
| Frontend | React 19, TypeScript, Vite, Tailwind CSS |
| Backend API | FastAPI, Pydantic, Uvicorn |
| Vector store | ChromaDB (persistent, cosine similarity) |
| Embeddings | Sentence-Transformers (`all-MiniLM-L6-v2`) |
| Lexical search | BM25 (`rank-bm25`), fused with vector search via Reciprocal Rank Fusion |
| Re-ranking | Cross-Encoder (`ms-marco-MiniLM-L-6-v2`) |
| LLM | Ollama / OpenAI / Anthropic (pluggable via `LLM_PROVIDER`) |
| PDF parsing | pypdf |
| Testing | Pytest + FastAPI `TestClient` (backend), Vitest + React Testing Library (frontend) |
| Tooling | Docker Compose, Ruff, oxlint, Prettier, GitHub Actions |

## Quick start

### Option A — Docker Compose (recommended)

Requires only Docker.

```bash
docker compose up --build
```

This starts Ollama, the FastAPI backend (`localhost:8000`), and the React frontend (`localhost:3000`). Pull a model into the running Ollama container before asking questions:

```bash
docker compose exec ollama ollama pull llama3
```

### Option B — Manual setup

Requires Python 3.11 and Node.js 22. The default `LLM_PROVIDER=ollama` also needs [Ollama](https://ollama.com) installed locally; set `LLM_PROVIDER=openai` or `anthropic` with the matching API key instead if you'd rather not run a local model.

```bash
# 1. Start Ollama and pull a model (skip if using OpenAI/Anthropic instead)
ollama serve
ollama pull llama3

# 2. Backend
cd backend
python -m venv .venv && source .venv/bin/activate  # .venv\Scripts\activate on Windows
pip install -r requirements.txt
cp .env.example .env   # optional: customize chunk size, model, ports, etc.
python run.py

# 3. Frontend (new terminal)
cd frontend
npm install
cp .env.example .env.local   # optional: point at a non-default backend URL
npm run dev
```

Open `http://localhost:5173`, upload a PDF, and start asking questions.

## Configuration

All settings live in [`backend/app/config.py`](backend/app/config.py) and can be overridden via environment variables or a `backend/.env` file (see [`.env.example`](backend/.env.example)):

| Variable | Default | Description |
|---|---|---|
| `CHROMA_PERSIST_DIR` | `./chroma_db` | Vector store location |
| `EMBEDDING_MODEL_NAME` | `all-MiniLM-L6-v2` | Sentence-Transformers model |
| `CHUNK_SIZE_WORDS` | `512` | Target chunk size |
| `CHUNK_OVERLAP_SENTENCES` | `2` | Sentences carried over between chunks |
| `LLM_PROVIDER` | `ollama` | Active generation backend: `ollama`, `openai`, or `anthropic` |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_DEFAULT_MODEL` | *(auto: first available)* | Pin a specific pulled model |
| `OPENAI_API_KEY` / `OPENAI_MODEL` | *(none)* / `gpt-4o-mini` | Used when `LLM_PROVIDER=openai` |
| `ANTHROPIC_API_KEY` / `ANTHROPIC_MODEL` | *(none)* / `claude-3-5-haiku-20241022` | Used when `LLM_PROVIDER=anthropic` |
| `RERANKER_MODEL_NAME` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder re-ranking model |
| `RERANK_CANDIDATE_MULTIPLIER` | `4` | Candidates fetched per requested result before re-ranking |
| `RERANK_MAX_CANDIDATES` | `50` | Hard cap on candidates fetched for re-ranking |
| `MAX_UPLOAD_SIZE_MB` | `25` | Upload size limit |
| `API_KEY` | *(none)* | If set, every endpoint except `/` requires a matching `X-API-Key` header |
| `RATE_LIMIT_ENABLED` | `true` | Toggle rate limiting on `/query`, `/query/stream`, `/upload` |
| `RATE_LIMIT_QUERY` / `RATE_LIMIT_UPLOAD` | `20/minute` / `10/minute` | Per-client-IP rate limits on those endpoints |

The frontend has two build-time variables (see [`frontend/.env.example`](frontend/.env.example)): `VITE_API_URL` (defaults to `http://localhost:8000`) and `VITE_API_KEY` (only needed if the backend has `API_KEY` set — must match exactly). Vite bakes both in at build time, so `VITE_API_URL` must be a URL reachable from the *browser* — not from inside a Docker network.

### Securing a deployment

By default there's no auth and generous rate limits — fine for local/single-user use. To require a key: set `API_KEY` on the backend and the identical `VITE_API_KEY` on the frontend, then rebuild the frontend (Vite bakes env vars in at build time). Requests without a matching `X-API-Key` header get a 401; the health check (`/`) is always open so the UI can still show "backend offline" correctly even when misconfigured. This is a single shared secret, not per-user accounts — appropriate for one operator running their own instance, not a multi-tenant deployment.

## API reference

Interactive docs are auto-generated at `http://localhost:8000/docs` (Swagger UI). Summary:

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Health check — subsystem status, active LLM provider/model, chunk count |
| `POST` | `/upload` | Upload a PDF; extracts, chunks, and indexes it |
| `POST` | `/query` | Ask a question (`use_llm`, `use_reranker`, `use_hybrid` flags); returns answer, per-source similarity/BM25/re-rank scores, and confidence |
| `POST` | `/query/stream` | Same request body as `/query`; streams the answer as Server-Sent Events (`metadata`, `token`*, `done`/`error`) |
| `GET` | `/documents` | List indexed source documents with chunk counts |
| `DELETE` | `/documents/{source}` | Remove a document and its chunks from the index |
| `GET` | `/documents/count` | Total indexed chunk count |

## Testing

```bash
# Backend
cd backend
pip install -r requirements-dev.txt
pytest -v          # unit + API tests (mocked RAG layer, no external services needed)
ruff check .        # lint

# Frontend
cd frontend
npm install
npm test            # Vitest + React Testing Library
npm run lint         # oxlint
npm run format:check # Prettier
```

For a real end-to-end check against a running backend + Ollama instance (assumes `LLM_PROVIDER=ollama`):

```bash
python backend/scripts/smoke_test.py
```

To measure retrieval quality itself — Recall@1 and MRR for vector-only, vector+re-rank, hybrid, and hybrid+re-rank against a golden question set with known correct sources (needs the real embedding and cross-encoder models, but no LLM/Ollama):

```bash
cd backend && python scripts/evaluate_retrieval.py
```

The golden set is deliberately adversarial, not just a handful of clearly-distinct papers: 20 near-duplicate "equipment log" documents share one long boilerplate paragraph and differ only in a short numeric serial number, plus a handful of clearly-distinct baseline documents. This specifically targets vector search's real weak point — a pooled embedding over a long, mostly-shared chunk has little left to key on besides the one distinguishing token, and short numeric serials carry much weaker distinguishing signal in embedding space than alphanumeric codes (verified empirically while building this: alphanumeric codes like `ZY-771` were already handled correctly by vector search alone, even under heavy boilerplate dilution — it took purely numeric, closely-spaced serials across 20 near-duplicates to actually break it). BM25 is unaffected by any of this, since exact-term matching only cares whether a token is rare across the corpus, not how distinctive it looks to an embedding model.

Current result on this golden set (26 documents, 26 questions, Recall@1):

| Mode | Recall@1 | MRR |
|---|---|---|
| Vector only | 35% | 0.346 |
| Vector + Re-rank | 58% | 0.577 |
| Hybrid (BM25 + Vector) | 54% | 0.538 |
| **Hybrid + Re-rank (default pipeline)** | **100%** | **1.000** |

Plain vector search alone genuinely struggles on this adversarial set; each added stage recovers real ground, and the full default pipeline (hybrid retrieval + re-ranking) resolves every question. This took two rounds of iteration to find — an easier golden set (near-duplicate pairs, or families with alphanumeric identifiers) let vector search tie with every other mode, which wasn't a bug, just not hard enough to expose the gap. Numbers above are real output from running the script, not hand-written.

## Project structure

```
backend/
  app/
    main.py          # FastAPI routes
    rag.py           # RAG pipeline: extraction, chunking, embedding, retrieval, generation
    llm_providers.py # Pluggable LLM backends: Ollama, OpenAI, Anthropic
    models.py        # Pydantic request/response schemas
    config.py        # Environment-driven settings
  tests/          # pytest suite (mocked RAG system)
  scripts/        # manual smoke test + retrieval evaluation harness against a live stack
  Dockerfile
frontend/
  src/
    api/          # typed API client + interfaces mirroring the backend schemas
    components/   # Header, DocumentPanel, QueryPanel, AnswerCard, ...
    hooks/        # useHealth, useDocuments, useTheme
    App.tsx
  Dockerfile      # multi-stage: Vite build -> nginx
docker-compose.yml
```

## Known limitations / roadmap

- The BM25 index is rebuilt from the full corpus on every query — fine at this project's demo scale (dozens of papers), but would need caching or an incremental index at production scale
- Auth is a single shared API key, not per-user accounts
- No multi-tenant document isolation (all uploads share one collection)

## License

[MIT](LICENSE)
