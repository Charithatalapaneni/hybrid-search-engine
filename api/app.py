"""
FastAPI app — search, document ingestion, and index management.
"""

import logging
import time
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from api.schemas import (
    HealthResponse,
    IngestResponse,
    IngestTextRequest,
    SearchRequest,
    SearchResponse,
    SearchResult,
)
from config import settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Hybrid Search Engine", version="1.0.0", docs_url="/docs")
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/api/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    start = time.perf_counter()
    try:
        from search.hybrid import hybrid_search, semantic_only, keyword_only

        if request.mode == "semantic":
            results = semantic_only(request.query, limit=request.limit)
        elif request.mode == "keyword":
            results = keyword_only(request.query, limit=request.limit)
        else:
            results = hybrid_search(
                request.query, alpha=request.alpha, limit=request.limit
            )

        latency = (time.perf_counter() - start) * 1000
        return SearchResponse(
            query=request.query,
            mode=request.mode,
            alpha=request.alpha,
            results=[SearchResult(**r) for r in results],
            total=len(results),
            latency_ms=round(latency, 2),
        )
    except Exception as e:
        logger.exception("Search failed")
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/api/documents/upload", response_model=IngestResponse)
async def upload_document(file: UploadFile = File(...)):
    start = time.perf_counter()
    try:
        suffix = Path(file.filename or "unknown").suffix.lower()
        if suffix not in {".pdf", ".txt", ".md", ".docx", ".doc"}:
            raise HTTPException(status_code=400, detail=f"Unsupported: {suffix}")

        upload_dir = Path(settings.upload_dir)
        upload_dir.mkdir(parents=True, exist_ok=True)
        file_path = upload_dir / (file.filename or "unknown")

        content = await file.read()
        file_path.write_bytes(content)

        from search.ingestion import ingest_file
        result = ingest_file(file_path)

        latency = (time.perf_counter() - start) * 1000
        return IngestResponse(
            doc_id=result["doc_id"],
            filename=result.get("filename", file.filename or ""),
            chunks=result["chunks"],
            indexed=result["indexed"],
            latency_ms=round(latency, 2),
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Upload failed")
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.post("/api/documents/text", response_model=IngestResponse)
async def ingest_text(request: IngestTextRequest):
    start = time.perf_counter()
    try:
        from search.ingestion import ingest_text as do_ingest
        result = do_ingest(request.text, source=request.source)

        latency = (time.perf_counter() - start) * 1000
        return IngestResponse(
            doc_id=result["doc_id"],
            source=request.source,
            chunks=result["chunks"],
            indexed=result["indexed"],
            latency_ms=round(latency, 2),
        )
    except Exception as e:
        logger.exception("Text ingest failed")
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/api/config")
async def get_config():
    return {
        "embedding_provider": settings.embedding_provider,
        "embedding_model": settings.embedding_model,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "hybrid_alpha": settings.hybrid_alpha,
        "search_limit": settings.search_limit,
    }


@app.get("/health", response_model=HealthResponse)
async def health():
    weaviate_ok = False
    doc_count = 0
    try:
        from search.weaviate_store import get_client, get_collection_stats
        client = get_client()
        weaviate_ok = client.is_connected()
        if weaviate_ok:
            stats = get_collection_stats()
            doc_count = stats.get("total_objects", 0)
    except Exception:
        pass

    return HealthResponse(
        status="healthy" if weaviate_ok else "degraded",
        weaviate_connected=weaviate_ok,
        embedding_model=settings.embedding_model,
        documents_indexed=doc_count,
    )


# mount static files (search UI)
static_dir = Path(__file__).parent.parent / "static"
if static_dir.exists():
    app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")
