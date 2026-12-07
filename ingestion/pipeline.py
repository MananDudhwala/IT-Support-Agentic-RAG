from ingestion.vector_store import upsert_chunks
from ingestion.chunker import split_documents
from ingestion.loader import load_pdf
from ingestion.config import IngestionSettings
import logging
import time
import typer



app = typer.Typer(help="Production ingestion CLI for Qdrant")


def ingest_sources(
    sources: list[str],
    settings: IngestionSettings,
    namespace: str | None = None
) -> dict[str, int | list[str]]:
    logger = logging.getLogger(__name__)
    total_chunks = 0
    failed_sources: list[str] = []

    for source in sources:
        started = time.perf_counter()
        try:
            docs = load_pdf(source, user_agent=settings.request_user_agent)
            chunks = split_documents(
                docs,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
                namespace=namespace,
            )
            count = upsert_chunks(settings, chunks, replace_existing_source=True)
            total_chunks += count
            logger.info(
                "Completed %s (%d chunks in %.2fs)",
                source,
                count,
                time.perf_counter() - started,
            )

        except Exception:
            logger.exception("Failed to ingest source: %s", source)
            failed_sources.append(source)

    return {"total_chunks": total_chunks, "failed_sources": failed_sources}

@app.command()
def main(
    sources: list[str] = typer.Argument(..., help="One or more PDF Paths or URLs"),
    namespace: str | None = typer.Option(None, help="Optional tenant / namespace tag. ")
) -> None:
    settings =IngestionSettings()
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s"
    )
    result = ingest_sources(sources, settings, namespace=namespace)
    if result['failed_sources']:
        raise typer.Exit(code=1)

if __name__ == "__main__":
    app()