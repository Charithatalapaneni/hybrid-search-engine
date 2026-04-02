"""
Hybrid ranker — fuses semantic and keyword scores using weighted combination.
Alpha controls the blend: 0 = keyword only, 1 = semantic only, 0.5 = even mix.
"""

import logging
from typing import Optional

from search.embeddings import embed_query
from search import bm25 as bm25_local

logger = logging.getLogger(__name__)

# try to use weaviate, fall back to local
_use_weaviate = True


def _normalize_scores(results: list[dict]) -> list[dict]:
    """Min-max normalize scores to [0, 1]."""
    if not results:
        return results

    scores = [r["score"] for r in results]
    min_s, max_s = min(scores), max(scores)
    spread = max_s - min_s

    if spread == 0:
        for r in results:
            r["normalized_score"] = 1.0
    else:
        for r in results:
            r["normalized_score"] = (r["score"] - min_s) / spread

    return results


def hybrid_search(
    query: str,
    alpha: float = 0.5,
    limit: int = 10,
    use_weaviate_hybrid: bool = True,
) -> list[dict]:
    """
    Run hybrid search combining semantic + keyword results.

    alpha: weight for semantic score (1-alpha goes to keyword).
           0.0 = pure keyword, 1.0 = pure semantic, 0.5 = balanced.
    """
    global _use_weaviate

    # try weaviate's built-in hybrid first
    if use_weaviate_hybrid and _use_weaviate:
        try:
            from search.weaviate_store import hybrid_search_weaviate
            query_vector = embed_query(query)
            results = hybrid_search_weaviate(query, query_vector, alpha=alpha, limit=limit)
            if results:
                return results
        except Exception as e:
            logger.warning("Weaviate hybrid failed, using manual fusion: %s", e)
            _use_weaviate = False

    # manual fusion: run both searches separately and merge
    return _manual_fusion(query, alpha=alpha, limit=limit)


def _manual_fusion(
    query: str,
    alpha: float = 0.5,
    limit: int = 10,
) -> list[dict]:
    """
    Manual score fusion — runs semantic and keyword searches separately,
    normalizes scores, and combines with weighted sum.
    """
    semantic_results = []
    keyword_results = []

    # semantic search
    if alpha > 0:
        try:
            from search.weaviate_store import semantic_search
            query_vector = embed_query(query)
            semantic_results = semantic_search(query_vector, limit=limit * 2)
        except Exception as e:
            logger.warning("Semantic search failed: %s", e)

    # keyword search
    if alpha < 1:
        try:
            from search.weaviate_store import keyword_search
            keyword_results = keyword_search(query, limit=limit * 2)
        except Exception:
            # fall back to local bm25
            keyword_results = bm25_local.search(query, limit=limit * 2)

    # normalize
    semantic_results = _normalize_scores(semantic_results)
    keyword_results = _normalize_scores(keyword_results)

    # merge by content key
    merged: dict[str, dict] = {}

    for r in semantic_results:
        key = f"{r.get('doc_id', '')}_{r.get('chunk_index', 0)}"
        merged[key] = {
            **r,
            "semantic_score": r.get("normalized_score", 0),
            "keyword_score": 0.0,
        }

    for r in keyword_results:
        key = f"{r.get('doc_id', '')}_{r.get('chunk_index', 0)}"
        if key in merged:
            merged[key]["keyword_score"] = r.get("normalized_score", 0)
        else:
            merged[key] = {
                **r,
                "semantic_score": 0.0,
                "keyword_score": r.get("normalized_score", 0),
            }

    # compute fused score
    for item in merged.values():
        item["score"] = round(
            alpha * item["semantic_score"] + (1 - alpha) * item["keyword_score"],
            4,
        )
        item["search_type"] = "hybrid"

    # sort by fused score
    ranked = sorted(merged.values(), key=lambda x: x["score"], reverse=True)
    return ranked[:limit]


def semantic_only(query: str, limit: int = 10) -> list[dict]:
    """Pure semantic search."""
    return hybrid_search(query, alpha=1.0, limit=limit, use_weaviate_hybrid=False)


def keyword_only(query: str, limit: int = 10) -> list[dict]:
    """Pure keyword search."""
    return hybrid_search(query, alpha=0.0, limit=limit, use_weaviate_hybrid=False)
