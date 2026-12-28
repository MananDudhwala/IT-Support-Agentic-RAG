import logging
from typing import Any, Literal

import typer
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever
from qdrant_client.http import models

from ingestion.config import IngestionSettings
from ingestion.vector_store import build_qdrant_client, get_retriever_store

logger = logging.getLogger(__name__)

SearchType = Literal["similarity", "mmr", "similarity_score_threshold"]

app = typer.Typer(help="Query the Qdrant vector store.")


def build_qdrant_filter(
    namespace: str | None = None,
    source: str | None = None,
) -> models.Filter | None:
    """Build a Qdrant payload filter for optional namespace and source scoping."""
    conditions: list[models.Condition] = []
    if namespace:
        conditions.append(
            models.FieldCondition(
                key="metadata.namespace",
                match=models.MatchValue(value=namespace),
            )
        )
    if source:
        conditions.append(
            models.FieldCondition(
                key="metadata.source",
                match=models.MatchValue(value=source),
            )
        )
    return models.Filter(must=conditions) if conditions else None


def get_retriever(
    settings: IngestionSettings | None = None,
    *,
    k: int | None = None,
    search_type: SearchType | None = None,
    score_threshold: float | None = None,
    fetch_k: int = 20,
    lambda_mult: float = 0.5,
    namespace: str | None = None,
    source: str | None = None,
) -> VectorStoreRetriever:
    """Build a LangChain VectorStoreRetriever backed by the existing Qdrant collection."""
    cfg = settings or IngestionSettings()
    resolved_search_type = search_type or cfg.retrieval_search_type
    resolved_k = k if k is not None else cfg.retrieval_k
    resolved_threshold = (
        score_threshold if score_threshold is not None else cfg.retrieval_score_threshold
    )

    search_kwargs: dict[str, Any] = {"k": resolved_k}
    qdrant_filter = build_qdrant_filter(namespace=namespace, source=source)
    if qdrant_filter is not None:
        search_kwargs["filter"] = qdrant_filter

    if resolved_search_type == "mmr":
        search_kwargs["fetch_k"] = fetch_k
        search_kwargs["lambda_mult"] = lambda_mult
    elif resolved_search_type == "similarity_score_threshold":
        if resolved_threshold is None:
            raise ValueError(
                "score_threshold (float in 0..1) is required when "
                "search_type='similarity_score_threshold'."
            )
        search_kwargs["score_threshold"] = float(resolved_threshold)

    store = get_retriever_store(cfg)
    return store.as_retriever(
        search_type=resolved_search_type,
        search_kwargs=search_kwargs,
    )


def retrieve_with_scores(
    query: str,
    settings: IngestionSettings | None = None,
    *,
    k: int | None = None,
    score_threshold: float | None = None,
    namespace: str | None = None,
    source: str | None = None,
    apply_threshold: bool = False,
) -> list[tuple[Document, float]]:
    """Retrieve top-k chunks with normalized [0, 1] relevance scores attached to metadata."""
    cfg = settings or IngestionSettings()
    resolved_k = k if k is not None else cfg.retrieval_k
    resolved_threshold = (
        score_threshold if score_threshold is not None else cfg.retrieval_score_threshold
    )
    qdrant_filter = build_qdrant_filter(namespace=namespace, source=source)

    client = build_qdrant_client(cfg)
    if not client.collection_exists(cfg.qdrant_collection_name):
        logger.warning(
            "Qdrant collection '%s' does not exist yet; returning empty results.",
            cfg.qdrant_collection_name,
        )
        return []

    store = get_retriever_store(cfg)
    results = store.similarity_search_with_relevance_scores(
        query=query,
        k=resolved_k,
        filter=qdrant_filter,
        score_threshold=resolved_threshold if apply_threshold else None,
    )

    scored_results: list[tuple[Document, float]] = []
    for doc, score in results:
        doc.metadata["retrieval_score"] = round(float(score), 4)
        doc.metadata.setdefault("origin", "qdrant")
        scored_results.append((doc, float(score)))

    top_score = max((score for _, score in scored_results), default=0.0)
    logger.info(
        "Retrieved %d chunks from Qdrant (top_score=%.4f, namespace=%s, source=%s)",
        len(scored_results),
        top_score,
        namespace,
        source,
    )
    return scored_results


def retrieve_documents(
    query: str,
    settings: IngestionSettings | None = None,
    *,
    k: int | None = None,
    namespace: str | None = None,
    source: str | None = None,
) -> list[Document]:
    """Return top-k Qdrant Documents with retrieval_score and origin metadata populated."""
    scored = retrieve_with_scores(
        query=query,
        settings=settings,
        k=k,
        namespace=namespace,
        source=source,
        apply_threshold=False,
    )
    return [doc for doc, _ in scored]


@app.command()
def main(
    query: str = typer.Argument(..., help="Query text to search in Qdrant."),
    k: int = typer.Option(4, help="Number of chunks to return."),
    namespace: str | None = typer.Option(None, help="Filter by metadata.namespace."),
    source: str | None = typer.Option(None, help="Filter by metadata.source."),
    score_threshold: float | None = typer.Option(None, help="Minimum relevance score (0..1)."),
) -> None:
    settings = IngestionSettings()
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    results = retrieve_with_scores(
        query=query,
        settings=settings,
        k=k,
        score_threshold=score_threshold,
        namespace=namespace,
        source=source,
        apply_threshold=score_threshold is not None,
    )
    if not results:
        typer.echo("No matching documents found.")
        return

    for idx, (doc, score) in enumerate(results, start=1):
        src = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        typer.echo(f"\n[{idx}] score={score:.4f} source={src} page={page}")
        typer.echo(doc.page_content[:400])


if __name__ == "__main__":
    app()
