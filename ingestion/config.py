from jinja2.nodes import Node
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
    embedding_max_retrires: int = 3
    embedding_timeout_seconds: int = 30.0

    #Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = "agentic_rag"
    qdrant_prefer_grpc: bool = False
    qdrant_upsert_batch_size: int = 64


    #Chunking and loader
    chunk_size: int = 1000
    chunk_overlap: int = 200
    request_user_agent: str = "IT-Support-RAG-Ingestor/1.0"
    log_level: str = "INFO"


