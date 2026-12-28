import logging
from typing import Any

from langchain_core.documents import Document
from tavily import TavilyClient
from tenacity import retry, stop_after_attempt, wait_exponential

from ingestion.config import IngestionSettings

logger = logging.getLogger(__name__)

def build_tavily_client(settings: IngestionSettings) -> TavilyClient:
    """Instantiate a TavilyClient using TAVILY_API_KEY from settings."""
    if not settings.tavily_api_key:
        raise ValueError("TAVILY_API_KEY must be set in the environment")
    return TavilyClient(api_key=settings.tavily_api_key.get_secret_value())

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True,
)
def _execute_tavily_search(
    client: TavilyClient,
    query: str,
    max_results: int,
    search_depth: str,
) -> dict[str, Any]:
    """ Call Tavily search endpoint with retry logic"""
    return client.search(
        query=query,
        search_depth=search_depth,
        max_results=max_results,
        timeout=30.0
    )

def search_web(
    query: str,
    settings: IngestionSettings | None = None,
    *,
    max_results: int | None = None,
) -> list[Document]:
    """Fetch web results via Tavily and normalize them into LangChain Documents."""
    cfg = settings or IngestionSettings()
    client = build_tavily_client(cfg)
    limit = max_results if max_results is not None else cfg.tavily_max_results

    response = _execute_tavily_search(
        client=client,
        query=query,
        max_results=limit,
        search_depth=cfg.tavily_search_depth,
    )

    docs: list[Document] = []
    for item in response.get("results", []):
        content = (item.get("content") or "").strip()
        if not content:
            continue

        score = float(item.get("score") or 0.0)
        docs.append(
            Document(
                page_content=content,
                metadata={
                    "source": item.get("url") or "tavily_web",
                    "title": item.get("title") or "",
                    "retrieval_score": round(score, 4),
                    "origin": "tavily_web",
                },
            )
        )

    top_score = max((d.metadata["retrieval_score"] for d in docs), default=0.0)
    logger.info(
        "Tavily returned %d web results (top_score=%.4f) for query=%r",
        len(docs),
        top_score,
        query,
    )
    return docs


if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level="INFO",
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    test_query = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "What is the latest stable version of Next.js?"
    )
    results = search_web(test_query)
    for idx, doc in enumerate(results, start=1):
        print(
            f"\n[{idx}] score={doc.metadata['retrieval_score']} "
            f"title={doc.metadata['title']!r}\n"
            f"    url={doc.metadata['source']}\n"
            f"    {doc.page_content[:250]}"
        )

