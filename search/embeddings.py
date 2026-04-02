"""
Multi-model embedding support. Switches between HuggingFace
sentence-transformers and OpenAI based on config.
"""

import logging
from typing import Optional

from config import settings

logger = logging.getLogger(__name__)

_embedder = None


def get_embedder():
    """Get or create the embedding model based on config."""
    global _embedder
    if _embedder is not None:
        return _embedder

    if settings.embedding_provider == "openai":
        from langchain_openai import OpenAIEmbeddings
        _embedder = OpenAIEmbeddings(
            model=settings.embedding_model,
            openai_api_key=settings.openai_api_key,
        )
        logger.info("Using OpenAI embeddings: %s", settings.embedding_model)
    else:
        from langchain_huggingface import HuggingFaceEmbeddings
        _embedder = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        logger.info("Using HuggingFace embeddings: %s", settings.embedding_model)

    return _embedder


def embed_texts(texts: list[str]) -> list[list[float]]:
    return get_embedder().embed_documents(texts)


def embed_query(query: str) -> list[float]:
    return get_embedder().embed_query(query)


def switch_model(provider: str, model_name: str, dimension: int = 384):
    """Hot-swap the embedding model at runtime."""
    global _embedder
    _embedder = None
    settings.embedding_provider = provider
    settings.embedding_model = model_name
    settings.embedding_dimension = dimension
    logger.info("Switched to %s/%s (dim=%d)", provider, model_name, dimension)
    return get_embedder()
