"""
Weaviate vector store — schema management, document CRUD,
and search (semantic, keyword, hybrid).
"""

import logging
import uuid
from typing import Optional

import weaviate
from weaviate.classes.config import Configure, Property, DataType, VectorDistances
from weaviate.classes.query import MetadataQuery, Filter

from config import settings

logger = logging.getLogger(__name__)

_client: Optional[weaviate.WeaviateClient] = None


def get_client() -> weaviate.WeaviateClient:
    global _client
    if _client is None or not _client.is_connected():
        if settings.weaviate_api_key:
            _client = weaviate.connect_to_custom(
                http_host=settings.weaviate_url.replace("http://", "").split(":")[0],
                http_port=int(settings.weaviate_url.split(":")[-1]),
                http_secure=settings.weaviate_url.startswith("https"),
                grpc_host=settings.weaviate_url.replace("http://", "").split(":")[0],
                grpc_port=50051,
                grpc_secure=False,
                auth_credentials=weaviate.auth.AuthApiKey(settings.weaviate_api_key),
            )
        else:
            _client = weaviate.connect_to_local(
                host=settings.weaviate_url.replace("http://", "").split(":")[0],
                port=int(settings.weaviate_url.split(":")[-1]) if ":" in settings.weaviate_url.split("//")[-1] else 8080,
            )
        logger.info("Connected to Weaviate at %s", settings.weaviate_url)
    return _client


def ensure_collection():
    """Create the document collection if it doesn't exist."""
    client = get_client()
    name = settings.weaviate_collection

    if client.collections.exists(name):
        logger.info("Collection '%s' exists", name)
        return

    client.collections.create(
        name=name,
        properties=[
            Property(name="content", data_type=DataType.TEXT),
            Property(name="source", data_type=DataType.TEXT),
            Property(name="chunk_index", data_type=DataType.INT),
            Property(name="file_type", data_type=DataType.TEXT),
            Property(name="doc_id", data_type=DataType.TEXT),
        ],
        vectorizer_config=Configure.Vectorizer.none(),
        vector_index_config=Configure.VectorIndex.hnsw(
            distance_metric=VectorDistances.COSINE,
        ),
    )
    logger.info("Created collection '%s'", name)


def insert_documents(docs: list[dict], vectors: list[list[float]]) -> int:
    """
    Insert documents with pre-computed vectors.
    Each doc should have: content, source, chunk_index, file_type, doc_id
    """
    client = get_client()
    collection = client.collections.get(settings.weaviate_collection)

    with collection.batch.dynamic() as batch:
        for doc, vector in zip(docs, vectors):
            batch.add_object(
                properties=doc,
                vector=vector,
                uuid=str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{doc.get('doc_id', '')}_{doc.get('chunk_index', 0)}")),
            )

    logger.info("Inserted %d documents", len(docs))
    return len(docs)


def semantic_search(query_vector: list[float], limit: int = 10) -> list[dict]:
    """Pure vector similarity search."""
    client = get_client()
    collection = client.collections.get(settings.weaviate_collection)

    results = collection.query.near_vector(
        near_vector=query_vector,
        limit=limit,
        return_metadata=MetadataQuery(distance=True, score=True),
    )

    return [
        {
            "content": obj.properties.get("content", ""),
            "source": obj.properties.get("source", ""),
            "chunk_index": obj.properties.get("chunk_index", 0),
            "file_type": obj.properties.get("file_type", ""),
            "doc_id": obj.properties.get("doc_id", ""),
            "score": 1.0 - (obj.metadata.distance or 0.0),  # convert distance to similarity
            "search_type": "semantic",
        }
        for obj in results.objects
    ]


def keyword_search(query: str, limit: int = 10) -> list[dict]:
    """BM25 keyword search via Weaviate."""
    client = get_client()
    collection = client.collections.get(settings.weaviate_collection)

    results = collection.query.bm25(
        query=query,
        limit=limit,
        return_metadata=MetadataQuery(score=True),
    )

    return [
        {
            "content": obj.properties.get("content", ""),
            "source": obj.properties.get("source", ""),
            "chunk_index": obj.properties.get("chunk_index", 0),
            "file_type": obj.properties.get("file_type", ""),
            "doc_id": obj.properties.get("doc_id", ""),
            "score": obj.metadata.score or 0.0,
            "search_type": "keyword",
        }
        for obj in results.objects
    ]


def hybrid_search_weaviate(
    query: str,
    query_vector: list[float],
    alpha: float = 0.5,
    limit: int = 10,
) -> list[dict]:
    """Weaviate's built-in hybrid search (vector + BM25)."""
    client = get_client()
    collection = client.collections.get(settings.weaviate_collection)

    results = collection.query.hybrid(
        query=query,
        vector=query_vector,
        alpha=alpha,
        limit=limit,
        return_metadata=MetadataQuery(score=True, distance=True),
    )

    return [
        {
            "content": obj.properties.get("content", ""),
            "source": obj.properties.get("source", ""),
            "chunk_index": obj.properties.get("chunk_index", 0),
            "file_type": obj.properties.get("file_type", ""),
            "doc_id": obj.properties.get("doc_id", ""),
            "score": obj.metadata.score or 0.0,
            "search_type": "hybrid",
        }
        for obj in results.objects
    ]


def delete_by_doc_id(doc_id: str) -> int:
    """Delete all chunks for a given document ID."""
    client = get_client()
    collection = client.collections.get(settings.weaviate_collection)
    result = collection.data.delete_many(
        where=Filter.by_property("doc_id").equal(doc_id),
    )
    count = result.successful
    logger.info("Deleted %d chunks for doc_id=%s", count, doc_id)
    return count


def get_collection_stats() -> dict:
    """Return basic stats about the collection."""
    try:
        client = get_client()
        collection = client.collections.get(settings.weaviate_collection)
        agg = collection.aggregate.over_all(total_count=True)
        return {
            "collection": settings.weaviate_collection,
            "total_objects": agg.total_count,
        }
    except Exception as e:
        return {"collection": settings.weaviate_collection, "error": str(e)}


def close():
    global _client
    if _client:
        _client.close()
        _client = None
