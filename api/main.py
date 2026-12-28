import json
import logging
from collections.abc import AsyncIterator

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from agent.graph import build_graph
from ingestion.config import IngestionSettings
from ingestion.pipeline import ingest_sources
from ingestion.vector_store import build_qdrant_client

logger = logging.getLogger(__name__)
settings = IngestionSettings()
graph = build_graph(settings)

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


@app.post("/ingest")
def ingest(req: IngestRequest) -> dict:
    """Ingest one or more PDF paths or URLs into Qdrant."""
    result = ingest_sources(req.sources, settings, namespace=req.namespace)
    if result["failed_sources"] and result["total_chunks"] == 0:
        raise HTTPException(status_code=500, detail=result)
    return result


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest) -> StreamingResponse:
    """Stream answer tokens and retrieval metadata via Server-Sent Events (SSE)."""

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

                if kind == "on_chain_end" and name == "grade":
                    output = data.get("output")
                    if isinstance(output, dict):
                        max_score = float(output.get("max_score", 0.0))

                elif kind == "on_chain_end" and name == "web_search":
                    used_web_search = True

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
