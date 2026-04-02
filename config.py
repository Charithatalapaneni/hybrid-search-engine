"""App config from env vars."""

from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    # weaviate
    weaviate_url: str = Field(default="http://localhost:8080")
    weaviate_api_key: str = Field(default="")
    weaviate_collection: str = Field(default="Documents")

    # embeddings
    embedding_provider: str = Field(default="huggingface")  # huggingface or openai
    embedding_model: str = Field(default="sentence-transformers/all-MiniLM-L6-v2")
    openai_api_key: str = Field(default="")
    embedding_dimension: int = Field(default=384)  # 384 for MiniLM, 1536 for OpenAI

    # chunking
    chunk_size: int = Field(default=500)
    chunk_overlap: int = Field(default=50)

    # search
    hybrid_alpha: float = Field(default=0.5)  # 0=keyword, 1=semantic
    search_limit: int = Field(default=10)

    # server
    upload_dir: str = Field(default="./uploaded_docs")
    cors_origins: list[str] = Field(default=["*"])

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}


settings = Settings()
