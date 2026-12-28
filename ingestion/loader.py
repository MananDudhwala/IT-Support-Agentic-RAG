import hashlib
import logging
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from tenacity import retry, stop_after_attempt, wait_exponential


logger = logging.getLogger(__name__)

def compute_text_hash(docs: list[Document]) -> str:
    joined = "\n".join(d.page_content for d in docs)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True
)
def load_pdf(
    source: str | Path,
    user_agent: str,
    source_name: str | None = None,
) -> list[Document]:
    """Load a PDF from a local path or URL, skipping blank pages."""

    source_str = str(source)
    display_source = source_name or source_str
    headers = {"user-agent": user_agent} if source_str.startswith(("http://","https://")) else None

    loader = PyPDFLoader(
        file_path=source_str,
        headers=headers
    )
    raw_docs = loader.load()

    valid_docs: list[Document] = []

    for doc in raw_docs:
        cleaned = doc.page_content.replace("\x00", "").strip()
        if not cleaned:
            continue
        doc.page_content = cleaned
        doc.metadata["source"] = display_source
        valid_docs.append(doc)

    if not valid_docs:
        logger.warning("No extractable text found in the pdf: %s", display_source)
        return []

    doc_hash = compute_text_hash(valid_docs)
    for doc in valid_docs:
        doc.metadata["doc_hash"] = doc_hash

    logger.info("Loaded %d non-empty pages from %s", len(valid_docs), display_source)

    return valid_docs
