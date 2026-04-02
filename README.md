# hybrid-search-engine

Semantic search engine that combines dense vector embeddings with BM25 keyword retrieval using Weaviate and LangChain. Uses weighted score fusion for hybrid ranking — tunable via an alpha parameter.

## What's in here

- **search/** — Weaviate integration (CRUD, semantic/keyword/hybrid queries), multi-model embeddings (HuggingFace, OpenAI), BM25 local fallback, hybrid ranker with weighted fusion, document ingestion pipeline
- **api/** — FastAPI with search, document upload, text ingestion, config, and health endpoints
- **static/** — Dark-themed search UI with mode toggle, alpha slider, file upload, and result highlighting
- **Dockerfile + docker-compose** — Runs the app alongside Weaviate

## Quick start

### With Docker (recommended)

```bash
docker compose up --build
# app at http://localhost:8000
# weaviate at http://localhost:8080
```

### Local dev (without Weaviate)

The engine falls back to local BM25 when Weaviate isn't available.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m uvicorn api.app:app --port 8000
```

Then open http://localhost:8000 for the search UI, or http://localhost:8000/docs for Swagger.

### Local dev (with Weaviate)

```bash
# start just weaviate
docker compose up weaviate -d

# run the app locally
cp .env.example .env
python -m uvicorn api.app:app --port 8000
```

## How it works

### Hybrid search

Combines two retrieval strategies:

1. **Semantic search** — embeds the query and finds similar vectors via cosine distance in Weaviate
2. **Keyword search** — BM25 scoring via Weaviate's built-in keyword index

The alpha parameter controls the blend:
- `alpha=0.0` → pure keyword (BM25)
- `alpha=0.5` → balanced mix
- `alpha=1.0` → pure semantic (vector)

The ranker normalizes scores from both strategies and computes `score = alpha * semantic + (1-alpha) * keyword`.

### Embedding models

Supports swapping embedding models at runtime:

- **HuggingFace** (default) — `sentence-transformers/all-MiniLM-L6-v2` (384 dims, runs locally)
- **OpenAI** — `text-embedding-3-small` (1536 dims, requires API key)

Set via `EMBEDDING_PROVIDER` and `EMBEDDING_MODEL` in `.env`.

### Document ingestion

Upload files (PDF, TXT, DOCX, MD) through the UI or API. The pipeline:
1. Extracts text from the file
2. Splits into chunks (configurable size/overlap)
3. Embeds each chunk
4. Indexes into Weaviate (or local BM25 fallback)

## API

```bash
# search
curl -X POST localhost:8000/api/search \
  -H "Content-Type: application/json" \
  -d '{"query": "machine learning", "mode": "hybrid", "alpha": 0.5}'

# upload a document
curl -X POST localhost:8000/api/documents/upload -F "file=@paper.pdf"

# ingest raw text
curl -X POST localhost:8000/api/documents/text \
  -H "Content-Type: application/json" \
  -d '{"text": "some content to index", "source": "notes"}'

# health
curl localhost:8000/health
```

## Project structure

```
search/
├── weaviate_store.py     # weaviate client, schema, queries
├── embeddings.py         # multi-model embedding (HF, OpenAI)
├── bm25.py              # local BM25 fallback
├── hybrid.py            # weighted score fusion
└── ingestion.py         # load → chunk → embed → index

api/
├── app.py               # FastAPI endpoints
└── schemas.py           # request/response models

static/
├── index.html           # search UI
├── style.css            # dark theme
└── app.js              # frontend logic

docker-compose.yml       # app + weaviate
Dockerfile
config.py               # env-based settings
```

## Config

Set in `.env` (see `.env.example`):

| Variable | Default | Description |
|----------|---------|-------------|
| `WEAVIATE_URL` | `http://localhost:8080` | Weaviate endpoint |
| `EMBEDDING_PROVIDER` | `huggingface` | `huggingface` or `openai` |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Model name |
| `OPENAI_API_KEY` | - | Required if using OpenAI embeddings |
| `CHUNK_SIZE` | `500` | Characters per chunk |
| `CHUNK_OVERLAP` | `50` | Overlap between chunks |
| `HYBRID_ALPHA` | `0.5` | Default alpha for hybrid search |
