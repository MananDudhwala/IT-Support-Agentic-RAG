import logging
import uuid
from datetime import datetime, timezone
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

def make_chunk_id(source: str, page: int|str, start_index: int|str, chunk_index:int) -> str:
    """Generate a deterministic chunk id using uuidv5 so re-ingestion upserts instead of duplication"""
    key= f"{source}::page={page}::start={start_index}::idx={chunk_index}"
    return str(uuid.uuid5(uuid.NAMESPACE_DNS,key))

def split_documents(
    docs: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int=150,
    namespace: str | None=None
) -> list[Document]:
    if not docs:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
       
    )

    chunks = splitter.split_documents(docs)
    ingested_at = datetime.now(timezone.utc).isoformat()

    cleaned_chunks: list[Document] = []
    for idx, chunk in enumerate(chunks):
        text = chunk.page_content.strip()
        if not text:
            continue
        source = str(chunk.metadata.get("source","unknown"))
        page = chunk.metadata.get("page", 0)
        start_index = chunk.metadata.get("start_index", 0)

        chunk_id = make_chunk_id(source, page, start_index, idx)
        chunk.metadata["chunk_index"] = chunk_id
        chunk.metadata["ingested_at"] = ingested_at

        if not namespace:
            chunk.metadata["namespace"] = namespace
        cleaned_chunks.append(chunk)

        logger.info(""" split %d pages into %d chunks """, len(docs), len(cleaned_chunks))

        return cleaned_chunks

    
