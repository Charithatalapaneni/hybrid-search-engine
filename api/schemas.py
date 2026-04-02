"""Request/response models."""

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=5000)
    mode: str = Field(default="hybrid")  # hybrid, semantic, keyword
    alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    limit: int = Field(default=10, ge=1, le=100)


class SearchResult(BaseModel):
    content: str
    source: str = ""
    chunk_index: int = 0
    doc_id: str = ""
    score: float = 0.0
    search_type: str = ""
    semantic_score: float = 0.0
    keyword_score: float = 0.0


class SearchResponse(BaseModel):
    query: str
    mode: str
    alpha: float
    results: list[SearchResult]
    total: int
    latency_ms: float = 0.0


class IngestResponse(BaseModel):
    doc_id: str
    filename: str = ""
    chunks: int
    indexed: int
    latency_ms: float = 0.0


class IngestTextRequest(BaseModel):
    text: str = Field(..., min_length=1)
    source: str = Field(default="paste")


class HealthResponse(BaseModel):
    status: str
    weaviate_connected: bool = False
    embedding_model: str = ""
    documents_indexed: int = 0
