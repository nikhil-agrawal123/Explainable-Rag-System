# Explainable RAG System (DataForge Pipeline)

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![ChromaDB](https://img.shields.io/badge/Vector%20DB-ChromaDB-111111)](https://www.trychroma.com/)
[![Ollama](https://img.shields.io/badge/Local%20LLM-Ollama-000000)](https://ollama.ai/)
[![LangSmith](https://img.shields.io/badge/Tracing-LangSmith-1C3C3C)](https://smith.langchain.com/)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](#license)

An **explainable Retrieval-Augmented Generation (RAG)** pipeline designed to move from _"trust the model"_ to _"here's the exact evidence and reasoning trace."_

---

## Features

- **Local Embeddings** — Ollama + Qwen3-embedding for high-quality embeddings (no external API calls)
- **Domain Classification** — Local LLM automatically classifies chunks by knowledge domain
- **Entity & Relation Extraction** — Local LLM extracts entities and knowledge triples
- **Query Decomposition** — Complex queries broken into sub-queries for targeted retrieval
- **Vector & Hybrid Retrieval** — Vector search, with optional BM25 keyword search alongside it
- **Reranking** — A local cross-encoder (`BAAI/bge-reranker-v2-m3`) keeps the chunks most relevant to the question
- **Knowledge Graph** — Builds an evidence graph from retrieved chunks with provenance tracking
- **Trust Scoring** — Checks each citation against the retrieved chunks and reports how much each document contributed
- **Vector Store** — ChromaDB persistent storage for embeddings
- **Observability** — Optional LangSmith tracing across the pipeline
- **Per-User Isolation** — Uploads, vector data, and visualizations scoped to each authenticated user

---

## How It Works

**Ingestion:** a PDF is split into chunks of up to 1,000 characters (100 overlap). If the first chunk is only a title, it is joined to the start of the next one. For each chunk, the LLM extracts entities, relations and a domain, and the chunk is embedded and stored in ChromaDB. A document is rejected if no entities or relations could be extracted from any of its chunks. Audio is transcribed with Whisper and stored by segment, with timestamps.

**Answering a question** (`/full_pipeline/`):

1. **Decompose** — the LLM splits the question into up to five sub-queries; the original question is searched too.
2. **Retrieve** — vector search returns up to 5 chunks per query, and duplicates are removed.
3. **Rerank** — the cross-encoder scores every chunk against the original question and keeps the best 10.
4. **Build the graph** — relations stored with those chunks become a graph, each linked to its source chunk.
5. **Generate** — the LLM answers from the chunks and the graph, and is told to cite chunk IDs such as `[Report_CH5]`.

`/score_trust/` then checks a finished answer. A citation counts as hallucinated if its ID is not among the retrieved chunks. This shows that the cited chunk exists, not that it supports the claim.

> Hybrid (vector + BM25) retrieval is currently used only by `/visualize_graph/`. The other endpoints use vector search.

---

## Quickstart

### 1) Prerequisites

- Python 3.12+
- [Ollama](https://ollama.ai/download) running locally with the required models
- A [Supabase](https://supabase.com/) project (used for signup and login)
- [FFmpeg](https://ffmpeg.org/download.html) on your `PATH`, only for audio ingestion

```bash
ollama pull qwen3.5:4b
ollama pull qwen3-embedding:0.6b
```

The reranker is downloaded from Hugging Face the first time the app starts, then loaded from the local cache. It uses a CUDA GPU if PyTorch finds one, otherwise the CPU.

### 2) Create environment and install dependencies

```bash
python -m venv .venv
source .venv/bin/activate      # Linux/Mac
# .venv\Scripts\activate       # Windows

pip install -U pip
pip install -r requirements.txt
```

### 3) Configure environment

```bash
cp .env.example .env
# Edit .env with your Supabase credentials, JWT secret, and Ollama host
```

`.env.example` selects larger models. To use the ones pulled above, set:

```bash
OLLAMA_DOMAIN_MODEL=qwen3.5:4b
OLLAMA_EMBEDDING_MODEL=qwen3-embedding:0.6b
```

> Choose the embedding model before ingesting. Changing it later means clearing `data/chroma_storage/` and ingesting your documents again.

### 4) Run the API

```bash
uvicorn app.main:app --reload
```

Access the interactive docs at `http://localhost:8000/docs`

### 5) Run the web page

Needs [Node.js](https://nodejs.org/) 22.18 or newer. With the API running, in a second terminal:

```bash
cd frontend
npm install      # first time only
npm run dev
```

Open `http://localhost:5173`. See [Frontend](#frontend) for more.

---

## Frontend

`frontend/` is a separate Vite, React and TypeScript project. Python does not serve it, and the Docker image does not include it.

- **Documents:** upload PDFs and see the ones already stored.
- **Ask:** the answer has numbered citations. Click one to see its source text and the relations found in it. Clicking a line in the graph does the same.
- **Citation check:** shows whether each citation points to retrieved text, not whether that text supports the claim.

The sign-in is kept in the browser tab only and ends when the tab is closed.

| Command (in `frontend/`) | What it does |
|--------------------------|--------------|
| `npm run dev` | Start the page on port 5173 and pass API calls on to `http://127.0.0.1:8000` |
| `npm run build` | Check the types and build the page into `frontend/dist/` |
| `npm run preview` | Serve that build on port 5173 |
| `npm test` | Test the citation parsing |

**API on another domain:** set `VITE_API_URL` when building, for example `https://api.example.com`. Locally, copy `frontend/.env.example` to `frontend/.env.local` and set it there. It is empty by default, which means the same address as the page. The value is part of the public page, so it must not be a secret. The API must also allow the page's address in `allow_origins` in `app/main.py`; today it allows only `http://localhost:8000` and `http://localhost:5173`.

---

## Docker

Docker Compose starts the app and Ollama together. Create `.env` first (step 3 above), and set both Ollama model variables in it.

```bash
docker compose up --build
```

On startup, the container waits for Ollama and pulls the models. The first start therefore takes a while.

- ChromaDB data, uploads and graphs are kept in the `dataforge_data` volume, and Ollama models in `ollama_data`.
- The reranker is not in a volume, so it is downloaded again whenever the container is recreated.
- No GPU is passed through, so models run on the CPU.
- The image does not include FFmpeg, so audio ingestion does not work in Docker.

To run only the app, with Ollama already on your machine (Docker Desktop):

```bash
docker build -t dataforge .
docker run -p 8000:8000 --env-file .env -e OLLAMA_HOST=http://host.docker.internal:11434 -v dataforge_data:/app/data dataforge
```

---

## Authentication

DataForge uses **JWT tokens** (HS256) issued after Supabase credential verification.

| Step | Description |
|------|-------------|
| **Signup** | `POST /api/v3/signup` — creates user in Supabase |
| **Login** | `POST /api/v3/login/` — returns `access_token` (JWT) |
| **Authenticate** | Send `Authorization: Bearer <token>` on protected routes |
| **User info** | `GET /api/v3/me/` — returns the authenticated user's email |

Tokens expire after `JWT_EXPIRY_MINUTES` (default 60). The client is responsible for storing the token (e.g., `localStorage`) and discarding it on logout.

---

## API Endpoints

Signup and login take a **JSON body**. Other inputs, such as `query` and `text`, are **query parameters**. File uploads use multipart form data. Ingestion, LLM Tools and RAG endpoints all need a token.

### Auth
| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/v3/signup` | Create a new account |
| POST | `/api/v3/login/` | Log in and receive a JWT |
| POST | `/api/v3/logout/` | Sign out (client discards token) |
| GET | `/api/v3/me/` | Return authenticated user info |

### Ingestion
| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/v3/ingest_pdf/` | Upload and process one or more PDFs (form field `files`) |
| POST | `/api/v3/ingest_audio/` | Transcribe and process one audio file: mp3, wav, m4a or flac (form field `file`) |
| GET | `/api/v3/documents/` | List your stored documents and their number of chunks |

### LLM Tools
| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/v3/extract_entities/` | Extract named entities from text |
| POST | `/api/v3/extract_relations/` | Extract subject-predicate-object triples |
| POST | `/api/v3/query_decomposition/` | Break a query into sub-queries |

### RAG Pipeline
| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/v3/query/` | Decompose → retrieve → rerank, and return the chunks |
| POST | `/api/v3/visualize_graph/` | Build the knowledge graph (hybrid retrieval) and save it as HTML |
| POST | `/api/v3/full_pipeline/` | Decompose → retrieve → rerank → graph → generate, with a citation check (`trust_report`) |
| POST | `/api/v3/score_trust/` | Score the citations in an answer (`query` and `final_answer`) |

### Health
| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Liveness check (server is running) |
| GET | `/health/ready` | Readiness check (ChromaDB, Ollama, directories) |

---

## Project Structure

```
.
├── app/
│   ├── api/
│   │   ├── auth.py              # JWT creation & validation
│   │   ├── endpoints.py         # Router composition
│   │   └── routes/
│   │       ├── auth.py          # Signup, login, logout, me
│   │       ├── ingestion.py     # PDF & audio upload
│   │       ├── llm_tools.py     # Entity/relation extraction
│   │       └── rag.py           # Query, graph, generation, scoring
│   ├── core/
│   │   └── config.py            # Settings from environment
│   ├── db/
│   │   └── chroma_client.py     # ChromaDB singleton + embedding function
│   ├── models/
│   │   └── schemas.py           # Pydantic request/response models
│   ├── pipeline/
│   │   ├── query_pipeline.py       # Shared query steps: decompose, retrieve, rerank, graph
│   │   ├── stage_1_ingestion.py    # PDF & audio ingestion
│   │   ├── stage_2_decomposition.py# Query decomposition
│   │   ├── stage_3_retrieval.py    # Vector, BM25 & hybrid retrieval
│   │   ├── reranker.py             # Cross-encoder reranking
│   │   ├── stage_4_local_graph.py  # Knowledge graph construction
│   │   ├── stage_5_generation.py   # Answer generation
│   │   ├── stage_6_scoring.py      # Trust scoring
│   │   ├── chuncking.py            # Text splitting
│   │   └── metadata.py             # Entity/relation/domain extraction
│   ├── utils/
│   │   ├── llm.py               # LLM setup & extraction (domain, entities, relations)
│   │   └── visualizer.py        # PyVis & Plotly graph HTML output
│   └── main.py                  # FastAPI entry point
├── frontend/                    # Web page (Vite, React, TypeScript)
│   ├── src/
│   │   ├── components/          # Screens and their parts
│   │   └── utils/               # API calls, citation parsing, formatting
│   ├── test/
│   └── .env.example
├── data/
│   ├── chroma_storage/          # Persistent vector DB (per-user scoped)
│   ├── uploads/                 # Uploaded files (per-user subdirectories)
│   └── viz/                     # Generated graph HTMLs (per-user subdirectories)
├── compose.yaml                 # App + Ollama
├── dockerfile
├── entrypoint.sh                # Waits for Ollama, pulls models, starts the app
├── .dockerignore
├── .env.example
├── requirements.txt
└── test/
```

---

## Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `SUPABASE_URL` | Yes | — | Supabase project URL |
| `SUPABASE_KEY` | Yes | — | Supabase anon/public key |
| `JWT_SECRET` | Yes | — | HS256 signing key (generate with `secrets.token_hex(32)`) |
| `OLLAMA_HOST` | Yes | — | Ollama server URL |
| `OLLAMA_DOMAIN_MODEL` | No | `qwen3.5:4b` | LLM for generation, decomposition, extraction (runs with thinking off) |
| `OLLAMA_EMBEDDING_MODEL` | No | `qwen3-embedding:0.6b` | Model for vector embeddings |
| `RERANKER_MODEL` | No | `BAAI/bge-reranker-v2-m3` | Hugging Face cross-encoder for reranking |
| `CHROMA_PERSIST_DIR` | No | `./data/chroma_storage` | Where ChromaDB stores its data |
| `JWT_EXPIRY_MINUTES` | No | `60` | Token lifetime in minutes |
| `LOG_LEVEL` | No | `INFO` | Logging verbosity (DEBUG, INFO, WARNING, ERROR) |
| `LANGSMITH_TRACING` | No | — | Set to `true` to send traces to LangSmith |
| `LANGSMITH_API_KEY` | No | — | LangSmith key, needed when tracing is on |

> With tracing on, questions, document text and answers are sent to LangSmith.

---

## Tests

```bash
python -m pytest
```

Most tests replace the LLM, embeddings and reranker with stand-ins, so they need no models. The app still needs the Supabase variables to be set. `test_llm_online.py` checks the server in `OLLAMA_HOST` and is skipped if that is not set.

For the frontend, run `npm test` in `frontend/`.

---

## Troubleshooting

### Ollama Connection Errors
```bash
curl http://localhost:8000/health/ready  # Check ChromaDB, Ollama and the data folders
ollama list                              # Check that both models in your .env are listed
```

### "Metadata extraction produced nothing"
The LLM returned no entities or relations, so the document was not saved. Check that Ollama is running and that the model in `OLLAMA_DOMAIN_MODEL` is pulled.

### Token / Auth Issues
```bash
# Get a new token
curl -X POST http://localhost:8000/api/v3/login/ \
  -H "Content-Type: application/json" \
  -d '{"email": "user@example.com", "password": "yourpass"}'

# Use it on protected routes
curl -X POST http://localhost:8000/api/v3/query/ -G \
  -H "Authorization: Bearer <token>" \
  --data-urlencode "query=How do stars form?"
```

---

## License

[MIT](LICENSE)
