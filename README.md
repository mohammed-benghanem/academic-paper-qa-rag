# Academic Paper Q&A — RAG System

[![CI](https://github.com/mohammed-benghanem/academic-paper-qa-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/mohammed-benghanem/academic-paper-qa-rag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)

A Retrieval-Augmented Generation (RAG) application for querying academic PDF papers in natural language. Upload research papers, ask questions, and get answers grounded in the source text with citations — powered by a local LLM (via [Ollama](https://ollama.com)), so no data leaves your machine.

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
        Retrieve[Cosine Similarity\nRetrieval - wide candidate pool]
        Rerank[Cross-Encoder\nRe-rank]
        Generate[Ollama LLM\nAnswer Generation]
    end

    UI -->|PDF upload| Upload --> Extract --> Chunk --> Embed --> Store
    UI -->|question| Query --> Retrieve --> Store
    Retrieve --> Rerank --> Generate --> UI
    UI --> Docs --> Store
```

**Flow:** PDF → text extraction → sentence-aware chunking → embedding (`all-MiniLM-L6-v2`) → ChromaDB → cosine-similarity retrieval over a wide candidate pool → cross-encoder re-ranking (`ms-marco-MiniLM-L-6-v2`) down to the final top-k → context-grounded LLM answer with source attribution and a confidence score.

Retrieval is two-stage: a fast bi-encoder pass casts a wide net over the vector store (high recall, imprecise ranking), then a cross-encoder re-scores each candidate against the full question text (slower per-pair, but far better at judging actual relevance) before the top-k are handed to the LLM. Re-ranking is toggleable per-request (`use_reranker`) so the before/after difference — in source order, per-source scores, and answer confidence — is directly observable in the UI.

## Features

- **PDF ingestion** with text extraction and overlapping, sentence-aware chunking
- **Two-stage retrieval** — bi-encoder vector search over a wide candidate pool, then cross-encoder re-ranking for precision, toggleable per query
- **Grounded answers** from a local LLM (Ollama), with a deterministic extractive fallback when no LLM is available
- **Source attribution** — every answer lists which uploaded papers it drew from, with both the vector similarity and re-ranked relevance score
- **Similarity/relevance-based confidence score**, not a placeholder heuristic
- **Document management** — upload, list, and delete indexed papers, with drag-and-drop in the UI
- **Type-safe frontend** — a React + TypeScript SPA with interfaces mirroring the backend's Pydantic schemas
- **Config via environment variables** (`.env`), no hardcoded paths or hosts
- **Dockerized** — one command brings up backend, frontend, and Ollama together
- **Tested** — pytest (backend) and Vitest + React Testing Library (frontend), both mocking external services so CI needs no GPU, model downloads, or a running Ollama

## Tech stack

| Layer | Technology |
|---|---|
| Frontend | React 19, TypeScript, Vite, Tailwind CSS |
| Backend API | FastAPI, Pydantic, Uvicorn |
| Vector store | ChromaDB (persistent, cosine similarity) |
| Embeddings | Sentence-Transformers (`all-MiniLM-L6-v2`) |
| Re-ranking | Cross-Encoder (`ms-marco-MiniLM-L-6-v2`) |
| LLM | Ollama (local, pluggable model) |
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

Requires Python 3.11, Node.js 22, and [Ollama](https://ollama.com) installed locally.

```bash
# 1. Start Ollama and pull a model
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
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_DEFAULT_MODEL` | *(auto: first available)* | Pin a specific pulled model |
| `RERANKER_MODEL_NAME` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder re-ranking model |
| `RERANK_CANDIDATE_MULTIPLIER` | `4` | Candidates fetched per requested result before re-ranking |
| `RERANK_MAX_CANDIDATES` | `50` | Hard cap on candidates fetched for re-ranking |
| `MAX_UPLOAD_SIZE_MB` | `25` | Upload size limit |

The frontend has a single build-time variable, `VITE_API_URL` (see [`frontend/.env.example`](frontend/.env.example)), defaulting to `http://localhost:8000`. Vite bakes this in at build time, so it must be a URL reachable from the *browser* — not from inside a Docker network.

## API reference

Interactive docs are auto-generated at `http://localhost:8000/docs` (Swagger UI). Summary:

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Health check — subsystem status, available models, chunk count |
| `POST` | `/upload` | Upload a PDF; extracts, chunks, and indexes it |
| `POST` | `/query` | Ask a question (`use_llm`, `use_reranker` flags); returns answer, per-source similarity/re-rank scores, and confidence |
| `GET` | `/documents` | List indexed source documents with chunk counts |
| `DELETE` | `/documents/{source}` | Remove a document and its chunks from the index |
| `GET` | `/documents/count` | Total indexed chunk count |
| `GET` | `/models` | List Ollama models available to the server |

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

For a real end-to-end check against a running backend + Ollama instance:

```bash
python backend/scripts/smoke_test.py
```

## Project structure

```
backend/
  app/
    main.py       # FastAPI routes
    rag.py        # RAG pipeline: extraction, chunking, embedding, retrieval, generation
    models.py     # Pydantic request/response schemas
    config.py     # Environment-driven settings
  tests/          # pytest suite (mocked RAG system)
  scripts/        # manual smoke test against a live stack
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

- Retrieval is vector search + cross-encoder re-ranking; no hybrid lexical (BM25) search yet
- No authentication — intended for local/single-user use
- No streaming responses from the LLM (answers return in one shot)
- No multi-tenant document isolation (all uploads share one collection)

## License

[MIT](LICENSE)
