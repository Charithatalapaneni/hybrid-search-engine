"""
Local BM25 fallback for when Weaviate isn't available.
Uses rank-bm25 for keyword scoring.
"""

import logging
import re
from typing import Optional

from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)

_index: Optional[BM25Okapi] = None
_corpus: list[dict] = []
_tokenized: list[list[str]] = []


def tokenize(text: str) -> list[str]:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return [w for w in text.split() if len(w) > 1]


def build_index(documents: list[dict]):
    """Build a BM25 index from documents (each must have 'content')."""
    global _index, _corpus, _tokenized

    _corpus = documents
    _tokenized = [tokenize(doc.get("content", "")) for doc in documents]
    _index = BM25Okapi(_tokenized)
    logger.info("BM25 index built (%d documents)", len(documents))


def search(query: str, limit: int = 10) -> list[dict]:
    """Search the local BM25 index."""
    if _index is None or not _corpus:
        return []

    query_tokens = tokenize(query)
    scores = _index.get_scores(query_tokens)

    scored_docs = sorted(
        zip(scores, _corpus),
        key=lambda x: x[0],
        reverse=True,
    )

    results = []
    for score, doc in scored_docs[:limit]:
        if score <= 0:
            break
        results.append({
            **doc,
            "score": round(float(score), 4),
            "search_type": "bm25_local",
        })

    return results


def is_indexed() -> bool:
    return _index is not None and len(_corpus) > 0
