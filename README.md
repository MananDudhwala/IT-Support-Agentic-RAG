# IT Support Agentic RAG

A Corrective-RAG pipeline built with Python, LangChain, LangGraph, Qdrant, OpenAI, Tavily, and FastAPI (SSE).

## Architecture

```text
User Query
   │
   ▼
[retrieve]    ──► Qdrant vector search (normalized [0, 1] scores)
   │
   ▼
[grade]       ──► Concurrent LLM relevance grader (structured scores 0.0–1.0)
   │
   ├── passing chunks >= min_relevant_chunks ──► [generate] (Qdrant chunks)
   │
   └── below threshold / empty               ──► [web_search] (Tavily replaces weak chunks) ──► [generate]
```

## Project Structure

- `ingestion/`
  - `config.py` — `IngestionSettings` (`pydantic-settings` loaded from `.env`)
  - `loader.py` — PDF loading (`PyPDFLoader`), blank-page & NUL sanitization, SHA-256 `doc_hash`, `tenacity` retries
  - `chunker.py` — `RecursiveCharacterTextSplitter` with deterministic UUIDv5 chunk IDs and optional `namespace`
  - `vector_store.py` — Qdrant collection setup, `KEYWORD` payload indexes, unchanged-source skipping (`doc_hash`), stale-chunk cleanup, and read-only store helper
  - `retriever.py` — Filtered Qdrant retrieval (`similarity`, `mmr`, `similarity_score_threshold`) and `collection_exists` guard
  - `pipeline.py` — Fault-isolated ingestion CLI
- `agent/`
  - `grader.py` — Concurrent structured-output LLM chunk grader (`ChatOpenAI` + `ChunkGrade`)
  - `web_search.py` — Retried Tavily fallback returning normalized `Document` objects
  - `graph.py` — Compiled LangGraph `StateGraph` (`retrieve` → `grade` → `web_search` / `generate`)
- `api/`
  - `main.py` — FastAPI service exposing `/health`, `/ingest`, and `/chat/stream` (SSE)
- `docker-compose.yml` — Persistent Qdrant container (`qdrant_storage` volume, REST `6333`, gRPC `6334`)

## Setup

1. **Start Qdrant:**
   ```bash
   docker compose up -d
   ```

2. **Install dependencies:**
   ```bash
   python -m venv venv
   ./venv/bin/pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   Fill in `OPENAI_API_KEY` and `TAVILY_API_KEY` in `.env`.

## Usage

### 1. Ingest a PDF
```bash
./venv/bin/python -m ingestion.pipeline "https://www.anuragkapur.com/assets/blog/programming/node/PDF-Guide-Node-Andrew-Mead-v3.pdf"
```

### 2. Run CLI Checks
```bash
# Direct Qdrant retrieval
./venv/bin/python -m ingestion.retriever "How does the Node.js event loop work?"

# LLM relevance grader
./venv/bin/python -m agent.grader "How does the Node.js event loop work?"

# Tavily fallback standalone
./venv/bin/python -m agent.web_search "What is the latest stable version of Next.js?"

# Full Corrective-RAG graph
./venv/bin/python -m agent.graph "How does the Node.js event loop work?"
```

### 3. Start the FastAPI SSE Server
```bash
./venv/bin/uvicorn api.main:app --reload --port 8000
```

Stream a response via SSE:
```bash
curl -N -X POST http://localhost:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"query": "How does the Node.js event loop work?"}'
```
