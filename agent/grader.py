import logging
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from ingestion.config import IngestionSettings

logger = logging.getLogger(__name__)

class ChunkGrade(BaseModel):
    """ Structured relevance score for a single retrieved chunk
    """

    score: float = Field(description="Relevance score from 0.0 (completely irrelevant) to 1.0 (perfectly answers).")
    reason: str = Field(description="Brief justification for this score.")

@dataclass
class GradingResult:
    """Outcome of grading retrieved Qdrant chunks against a query."""

    passing_docs: list[Document]
    rejected_docs: list[Document]
    max_score: float
    needs_web_search: bool

GRADER_SYSTEM_PROMPT = """You are a strict relevance grader for an IT support RAG system.
Given a user query and a retrieved document chunk, score how useful the chunk is for answering the query.

Scoring rubric:
- 0.8 to 1.0: Directly answers the question or provides key factual/troubleshooting steps needed.
- 0.5 to 0.79: Partially relevant context, but incomplete on its own.
- 0.0 to 0.49: Off-topic, generic, or only shares superficial keywords without answering the query.

Be conservative: keyword overlap alone is not enough for a high score."""


GRADER_PROMPT = ChatPromptTemplate.from_messages(
    [
        ('system', GRADER_SYSTEM_PROMPT),
        ("human", "User Query: {query}\n\nRetrieved Chunk {idx}\n\n{chunk}")

    ]
)


def build_grader_chain(settings: IngestionSettings):
    """ Build a structured-output LLM chain that scores one chunk at a time. """
    llm = ChatOpenAI(
        model=settings.grader_model,
        api_key=settings.openai_api_key.get_secret_value(),
        temperature=0.0,
        max_retries=settings.embedding_max_retries,
        timeout=settings.embedding_timeout_seconds
    )
    return GRADER_PROMPT | llm.with_structured_output(ChunkGrade)


def grade_documents(
    query: str,
    docs: list[Document],
    settings: IngestionSettings | None = None,
) -> GradingResult:
    """Grade retrieved chunks with an LLM and decide if Tavily fallback is required."""
    cfg = settings or IngestionSettings()
    threshold = cfg.grader_score_threshold
    min_needed = cfg.min_relevant_chunks

    if not docs:
        logger.info("No Qdrant chunks retrieved; triggering web search fallback.")
        return GradingResult(
            passing_docs=[],
            rejected_docs=[],
            max_score=0.0,
            needs_web_search=True,
        )

    grader_chain = build_grader_chain(cfg)
    passing_docs: list[Document] = []
    rejected_docs: list[Document] = []
    scores: list[float] = []

    inputs = [
        {"query": query, "idx": idx, "chunk": doc.page_content}
        for idx, doc in enumerate(docs, start=1)
    ]
    grades: list[ChunkGrade] = grader_chain.batch(
        inputs,
        config={"max_concurrency": 4},
    )

    for doc, grade in zip(docs, grades, strict=True):
        score = max(0.0, min(1.0, float(grade.score)))
        scores.append(score)

        doc.metadata["grader_score"] = round(score, 4)
        doc.metadata["grader_reason"] = grade.reason

        if score >= threshold:
            passing_docs.append(doc)
        else:
            rejected_docs.append(doc)

    max_score = max(scores, default=0.0)
    needs_web_search = len(passing_docs) < min_needed

    if needs_web_search:
        logger.info(
            "Grader fallback triggered (passing=%d < min=%d, max_score=%.4f < threshold=%.2f).",
            len(passing_docs),
            min_needed,
            max_score,
            threshold,
        )
        # Replace low-scoring/insufficient Qdrant chunks when falling back to Tavily
        rejected_docs = docs
        passing_docs = []
    else:
        logger.info(
            "Grader passed (passing=%d, rejected=%d, max_score=%.4f).",
            len(passing_docs),
            len(rejected_docs),
            max_score,
        )

    return GradingResult(
        passing_docs=passing_docs,
        rejected_docs=rejected_docs,
        max_score=round(max_score, 4),
        needs_web_search=needs_web_search,
    )


if __name__ == "__main__":
    import sys
    from ingestion.retriever import retrieve_documents

    logging.basicConfig(
        level="INFO",
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    test_query = sys.argv[1] if len(sys.argv) > 1 else "How does the Node.js event loop work?"
    cfg = IngestionSettings()
    retrieved = retrieve_documents(test_query, cfg)
    result = grade_documents(test_query, retrieved, cfg)
    print(f"needs_web_search={result.needs_web_search} max_score={result.max_score}")
    for d in result.passing_docs or result.rejected_docs:
        print(
            f"  vec={d.metadata.get('retrieval_score')} "
            f"llm={d.metadata.get('grader_score')} "
            f"reason={d.metadata.get('grader_reason')}"
        )