"""
Document ingestion — load files, chunk, embed, and index into the store.
"""

import logging
import uuid
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from config import settings
from search.embeddings import embed_texts

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx", ".doc"}


def load_file(path: Path) -> str:
    """Read file content as text."""
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    elif suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="ignore")
    elif suffix in {".docx", ".doc"}:
        import docx2txt
        return docx2txt.process(str(path))
    else:
        raise ValueError(f"Unsupported file type: {suffix}")


def chunk_text(text: str, source: str = "", doc_id: str = "") -> list[dict]:
    """Split text into chunks with metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_text(text)
    doc_id = doc_id or str(uuid.uuid4())[:8]

    return [
        {
            "content": chunk,
            "source": source,
            "chunk_index": i,
            "file_type": Path(source).suffix if source else "",
            "doc_id": doc_id,
        }
        for i, chunk in enumerate(chunks)
    ]


def ingest_file(file_path: Path) -> dict:
    """Full pipeline: load → chunk → embed → index."""
    if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported: {file_path.suffix}")

    doc_id = str(uuid.uuid4())[:8]
    text = load_file(file_path)
    chunks = chunk_text(text, source=file_path.name, doc_id=doc_id)

    if not chunks:
        return {"doc_id": doc_id, "chunks": 0, "indexed": 0}

    # embed all chunks
    texts = [c["content"] for c in chunks]
    vectors = embed_texts(texts)

    # try weaviate, fall back to local bm25
    indexed = 0
    try:
        from search.weaviate_store import insert_documents, ensure_collection
        ensure_collection()
        indexed = insert_documents(chunks, vectors)
    except Exception as e:
        logger.warning("Weaviate insert failed, indexing locally: %s", e)
        from search import bm25
        bm25.build_index(chunks)
        indexed = len(chunks)

    logger.info("Ingested %s: %d chunks, %d indexed", file_path.name, len(chunks), indexed)
    return {
        "doc_id": doc_id,
        "filename": file_path.name,
        "chunks": len(chunks),
        "indexed": indexed,
    }


def ingest_text(text: str, source: str = "paste", doc_id: str = "") -> dict:
    """Ingest raw text directly."""
    doc_id = doc_id or str(uuid.uuid4())[:8]
    chunks = chunk_text(text, source=source, doc_id=doc_id)

    if not chunks:
        return {"doc_id": doc_id, "chunks": 0, "indexed": 0}

    texts = [c["content"] for c in chunks]
    vectors = embed_texts(texts)

    indexed = 0
    try:
        from search.weaviate_store import insert_documents, ensure_collection
        ensure_collection()
        indexed = insert_documents(chunks, vectors)
    except Exception:
        from search import bm25
        bm25.build_index(chunks)
        indexed = len(chunks)

    return {"doc_id": doc_id, "source": source, "chunks": len(chunks), "indexed": indexed}
