import logging
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http import models
from tenacity import retry, stop_after_attempt, wait_exponential

from ingestion.config import IngestionSettings

logger = logging.getLogger(__name__)


def build_embeddings(settings: IngestionSettings) -> OpenAIEmbeddings:
    kwargs: dict = {
        "model": settings.embedding_model,
        "api_key": settings.openai_api_key.get_secret_value(),
        "chunk_size": settings.embedding_batch_size,
        "max_retries": settings.embedding_max_retries,
        "request_timeout": settings.embedding_timeout_seconds,
        "skip_empty": True,
    }
    if settings.embedding_dimensions is not None:
        kwargs["dimensions"] = settings.embedding_dimensions
    return OpenAIEmbeddings(**kwargs)


def build_qdrant_client(settings: IngestionSettings) -> QdrantClient:
    api_key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
    return QdrantClient(
        url=settings.qdrant_url,
        api_key=api_key or None,
        prefer_grpc=settings.qdrant_prefer_grpc,
    )


def ensure_collection(
    client: QdrantClient,
    collection_name: str,
    vector_size: int,
) -> None:
    """Create the collection and payload indexes if they do not already exist."""
    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            ),
        )
        logger.info("Created Qdrant collection '%s' (dim=%d)", collection_name, vector_size)

    for field in ("metadata.source", "metadata.namespace", "metadata.doc_hash"):
        client.create_payload_index(
            collection_name=collection_name,
            field_name=field,
            field_schema=models.PayloadSchemaType.KEYWORD,
        )


def delete_source_points(client: QdrantClient, collection_name: str, source: str) -> None:
    """Remove old chunks for a source before re-ingesting an updated version."""
    client.delete(
        collection_name=collection_name,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="metadata.source",
                        match=models.MatchValue(value=source),
                    )
                ]
            )
        ),
    )


def source_hash_exists(
    client: QdrantClient,
    collection_name: str,
    source: str,
    doc_hash: str,
) -> bool:
    """Return True if chunks for this exact (source, doc_hash) are already indexed."""
    result = client.count(
        collection_name=collection_name,
        count_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="metadata.source",
                    match=models.MatchValue(value=source),
                ),
                models.FieldCondition(
                    key="metadata.doc_hash",
                    match=models.MatchValue(value=doc_hash),
                ),
            ]
        ),
        exact=False,
    )
    return result.count > 0


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True,
)
def upsert_chunks(
    settings: IngestionSettings,
    chunks: list[Document],
    replace_existing_source: bool = True,
    force_reingest: bool = False,
) -> int:
    if not chunks:
        return 0

    embeddings = build_embeddings(settings)
    client = build_qdrant_client(settings)

    # Probe embedding dimension once (or look up known dim) when creating a new collection
    vector_size = settings.embedding_dimensions or len(embeddings.embed_query("dimension probe"))
    ensure_collection(client, settings.qdrant_collection_name, vector_size)

    chunks_to_upsert = chunks
    if not force_reingest:
        unchanged_sources: set[str] = set()
        seen_pairs = {
            (str(c.metadata["source"]), str(c.metadata["doc_hash"]))
            for c in chunks
            if "source" in c.metadata and "doc_hash" in c.metadata
        }
        for source, doc_hash in seen_pairs:
            if source_hash_exists(client, settings.qdrant_collection_name, source, doc_hash):
                unchanged_sources.add(source)

        if unchanged_sources:
            logger.info(
                "Skipping %d unchanged source(s): %s",
                len(unchanged_sources),
                sorted(unchanged_sources),
            )
            chunks_to_upsert = [
                c for c in chunks if str(c.metadata.get("source")) not in unchanged_sources
            ]

    if not chunks_to_upsert:
        return 0

    if replace_existing_source:
        sources = {str(c.metadata["source"]) for c in chunks_to_upsert if "source" in c.metadata}
        for source in sources:
            delete_source_points(client, settings.qdrant_collection_name, source)

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=settings.qdrant_collection_name,
        embedding=embeddings,
    )
    ids = [c.id for c in chunks_to_upsert]
    vector_store.add_documents(
        documents=chunks_to_upsert,
        ids=ids,
        batch_size=settings.qdrant_upsert_batch_size,
    )
    logger.info("Upserted %d chunks into '%s'", len(chunks_to_upsert), settings.qdrant_collection_name)
    return len(chunks_to_upsert)


def get_retriever_store(settings: IngestionSettings) -> QdrantVectorStore:
    """Read-only connection helper for your RAG/agent retrieval layer."""
    return QdrantVectorStore.from_existing_collection(
        collection_name=settings.qdrant_collection_name,
        embedding=build_embeddings(settings),
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None,
        prefer_grpc=settings.qdrant_prefer_grpc,
    )