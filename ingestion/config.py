from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

class IngestionSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    #OPENAI
    openai_api_key: SecretStr
    embedding_model: str = "text-embedding-3-large"
    embedding_dimensions: int | None = None
    embedding_batch_size: int = 500
    embedding_max_retries: int = 3
    embedding_timeout_seconds: float = 30.0

    #Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_collection_name: str = "agentic_rag"
    qdrant_prefer_grpc: bool = False
    qdrant_upsert_batch_size: int = 64


    #Chunking and loader
    chunk_size: int = 1000
    chunk_overlap: int = 200
    request_user_agent: str = "IT-Support-RAG-Ingestor/1.0"
    log_level: str = "INFO"

    #Retrieval
    retrieval_k: int = 4
    retrieval_search_type: Literal["similarity", "mmr", "similarity_score_threshold"] = "similarity"
    retrieval_score_threshold: float | None = None

    #LLM Grading & Answer Generation
    grader_model: str = "gpt-4o-mini"
    answer_model: str = "gpt-4o-mini"
    grader_score_threshold: float = 0.6
    min_relevant_chunks: int = 1

    #Tavily Web Fallback
    tavily_api_key: SecretStr | None = None
    tavily_max_results: int = 5
    tavily_search_depth: Literal["basic", "advanced"] = "basic"


