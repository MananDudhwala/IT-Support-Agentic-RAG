import json
import logging
import os
import tempfile
from collections.abc import AsyncIterator
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from agent.graph import build_graph
from ingestion.config import IngestionSettings
from ingestion.pipeline import ingest_source, ingest_sources
from ingestion.vector_store import (
    build_qdrant_client,
    delete_indexed_source,
    list_indexed_sources,
)

logger = logging.getLogger(__name__)
settings = IngestionSettings()
graph = build_graph(settings)

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB
SAMPLE_POLICY_PATH = Path(__file__).resolve().parent.parent / "examples" / "Sample_IT_Security_Policy.pdf"

app = FastAPI(title="IT Support Agentic RAG API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1)
    namespace: str | None = None
    source: str | None = None


class IngestRequest(BaseModel):
    sources: list[str] = Field(..., min_length=1)
    namespace: str | None = None


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.get("/health")
def health() -> dict[str, str | bool]:
    """Check service and Qdrant collection readiness."""
    client = build_qdrant_client(settings)
    collection_ready = client.collection_exists(settings.qdrant_collection_name)
    return {
        "status": "ok",
        "collection": settings.qdrant_collection_name,
        "collection_ready": collection_ready,
    }


@app.get("/documents")
def get_documents(namespace: str | None = Query(None)) -> dict:
    """List uploaded/indexed IT policy documents stored in Qdrant."""
    docs = list_indexed_sources(settings, namespace=namespace)
    return {"documents": docs}


@app.delete("/documents")
def remove_documents(
    source: str | None = Query(None),
    namespace: str | None = Query(None),
) -> dict[str, bool]:
    """Delete indexed chunks for a given source and/or namespace."""
    if not source and not namespace:
        raise HTTPException(
            status_code=400,
            detail="Provide `source` or `namespace` query parameter.",
        )
    deleted = delete_indexed_source(settings, source=source, namespace=namespace)
    return {"deleted": deleted}


@app.post("/ingest")
def ingest(req: IngestRequest) -> dict:
    """Ingest one or more PDF paths or URLs into Qdrant."""
    result = ingest_sources(req.sources, settings, namespace=req.namespace)
    if result["failed_sources"] and result["total_chunks"] == 0:
        raise HTTPException(status_code=500, detail=result)
    return result


@app.post("/ingest/sample")
def ingest_sample_policy(namespace: str | None = Query(None)) -> dict:
    """Ingest the bundled sample IT Security Policy PDF for quick demos."""
    if not SAMPLE_POLICY_PATH.exists():
        raise HTTPException(status_code=404, detail="Sample IT policy PDF not found.")
    count = ingest_source(
        SAMPLE_POLICY_PATH,
        settings,
        namespace=namespace,
        source_name=SAMPLE_POLICY_PATH.name,
    )
    return {
        "filename": SAMPLE_POLICY_PATH.name,
        "namespace": namespace,
        "chunks_indexed": count,
        "skipped": count == 0,
    }


@app.post("/ingest/upload")
async def upload_policy(
    file: UploadFile = File(...),
    namespace: str | None = Form(None),
    force_reingest: bool = Form(False),
) -> dict:
    """Upload an IT policy PDF from the browser and index it into Qdrant."""
    clean_name = Path(file.filename or "policy.pdf").name
    if not clean_name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="PDF exceeds 25 MB upload limit.")
    if not raw_bytes.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="File does not appear to be a valid PDF.")

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name

        count = ingest_source(
            tmp_path,
            settings,
            namespace=namespace,
            source_name=clean_name,
            force_reingest=force_reingest,
        )
        return {
            "filename": clean_name,
            "namespace": namespace,
            "chunks_indexed": count,
            "skipped": count == 0,
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Failed to ingest uploaded PDF: %s", clean_name)
        raise HTTPException(status_code=500, detail=f"Failed to process PDF: {exc}") from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest) -> StreamingResponse:
    """Stream agent stage updates, answer tokens, and citations via SSE."""

    async def event_generator() -> AsyncIterator[str]:
        graph_input = {
            "query": req.query,
            "namespace": req.namespace,
            "source": req.source,
        }
        used_web_search = False
        max_score = 0.0
        citations: list[str] = []
        streamed_tokens = False

        try:
            async for event in graph.astream_events(graph_input, version="v2"):
                kind = event.get("event")
                name = event.get("name")
                node = event.get("metadata", {}).get("langgraph_node")
                data = event.get("data") or {}

                if kind == "on_chain_start" and name == "retrieve":
                    yield _sse("stage", {"stage": "retrieving", "label": "Searching IT policy..."})

                elif kind == "on_chain_start" and name == "grade":
                    yield _sse("stage", {"stage": "grading", "label": "Grading policy relevance..."})

                elif kind == "on_chain_end" and name == "grade":
                    output = data.get("output")
                    if isinstance(output, dict):
                        max_score = float(output.get("max_score", 0.0))

                elif kind == "on_chain_start" and name == "web_search":
                    yield _sse("stage", {"stage": "web_search", "label": "Low policy match — searching web via Tavily..."})

                elif kind == "on_chain_end" and name == "web_search":
                    used_web_search = True

                elif kind == "on_chain_start" and name == "generate":
                    yield _sse("stage", {"stage": "generating", "label": "Generating grounded answer..."})

                elif kind == "on_chat_model_stream" and node == "generate":
                    chunk = data.get("chunk")
                    if chunk and getattr(chunk, "content", None):
                        streamed_tokens = True
                        yield _sse("token", {"text": chunk.content})

                elif kind == "on_chain_end" and name == "generate":
                    output = data.get("output")
                    if isinstance(output, dict):
                        citations = output.get("citations", [])
                        if not streamed_tokens and output.get("answer"):
                            streamed_tokens = True
                            yield _sse("token", {"text": output["answer"]})

            yield _sse(
                "metadata",
                {
                    "used_web_search": used_web_search,
                    "max_score": max_score,
                    "citations": citations,
                },
            )
            yield _sse("done", {"status": "completed"})
        except Exception as exc:
            logger.exception("Error while streaming response")
            yield _sse("error", {"detail": str(exc)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
