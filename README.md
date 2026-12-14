# RAG Chatbot (runs entirely on your machine)

Ask questions about your own documents (PDF, TXT, Markdown, CSV, DOCX). The app finds the
most relevant passages, gives them to an LLM, and answers with the sources it used.

- **UI:** Streamlit (chat, upload, settings pages)
- **Backend:** FastAPI
- **Vector store:** ChromaDB, stored in `data/chroma/` (no server, no account)
- **Document list and original files:** SQLite + `data/uploads/`
- **Embeddings:** local `all-MiniLM-L6-v2` by default (free, no key)
- **Answers:** OpenAI `gpt-5.4-nano`, or a local model through Ollama (fully offline)

```
Streamlit UI  --HTTP-->  FastAPI  -->  RAG pipeline  -->  Chroma (vectors) + SQLite/files
                                            |
                                            +--> LLM (OpenAI or local Ollama)
```

## Quick start

Requires Python 3.11.

```bash
cd rag-chatbot
python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements-local.txt   # large: includes PyTorch

cp .env.example .env                 # Windows: copy .env.example .env
# edit .env and set OPENAI_API_KEY (or see "Fully offline" below)

python -m scripts.ingest_documents   # optional: index the 6 sample policy files
python -m scripts.run_all            # starts the API and the UI
```

### Which requirements file?

| File | Use it for |
| --- | --- |
| `requirements-local.txt` | Running the app on your machine: API, Streamlit UI, local models (default) |
| `requirements-dev.txt` | The above plus pytest and pip-audit |
| `requirements.txt` | The small production API that gets deployed (no PyTorch, no ChromaDB, no UI); includes the Postgres driver |
| `requirements-course.txt` | The full course-notebook environment plus the app (the original file) |
| `requirements.lock` | Exact, hashed versions from the last tested resolution of `requirements.txt` |

Open **http://localhost:8501**. API docs are at http://localhost:8000/docs. Press Ctrl+C to stop both.

The first question (or upload) downloads the embedding model (about 90 MB) and loads it, so it
takes a little longer. After that it is cached on disk.

Try with the sample files: *"How many days of annual leave do employees get?"*,
*"Can I work from home?"*, *"What is the learning budget?"*, or something that is not in the
documents (*"Which health insurance provider do we use?"*) to see it say it doesn't know.

## Postgres backend (optional, for the Vercel and Supabase deployment)

The default backend needs nothing. A second backend keeps documents and vectors in Postgres
with pgvector, with one owner per row and row level security. It is what the hosted version
will use; here you can run it against any Postgres on your machine.

What it needs: a Postgres 15+ with the `vector` extension, an admin connection to apply the
migrations, and the limited `rag_api` role for the app.

```bash
pip install -r requirements-local.txt          # includes the Postgres driver
export RAG_API_PASSWORD='choose-a-password'    # Windows PowerShell: $env:RAG_API_PASSWORD='...'
python -m scripts.db_migrate --url postgresql://postgres:<admin-password>@localhost:5432/rag \
    --local-stubs --api-password-env RAG_API_PASSWORD
# in .env:  STORAGE_BACKEND=postgres
#           DATABASE_URL=postgresql://rag_api:<password>@localhost:5432/rag
#           EMBEDDING_PROVIDER=openai   EMBEDDING_MODEL=text-embedding-3-small
```

- `--local-stubs` creates stand-ins for Supabase's `auth` schema. Use it on plain Postgres only,
  never on Supabase.
- The migration runner refuses a database that is not on your machine unless you pass
  `--allow-remote`. `--dry-run` lists what would be applied. Applied files are checksummed, so
  an edited migration is refused.
- Vectors are 1536-dimensional (OpenAI `text-embedding-3-small`). The local MiniLM model
  (384 dimensions) cannot be used with this backend.
- Every request acts for one signed-in user. Until sign-in is added (Phase 2) the API answers
  401 with this backend; the tests and scripts set the user directly.

Run the Postgres tests by giving the test suite an admin connection (it creates and drops its
own databases):

```bash
TEST_ADMIN_DATABASE_URL=postgresql://postgres:<password>@localhost:5432/postgres python -m pytest -q
```

Without it those tests are skipped and everything else runs as before.

### Sign-in, limits and logs (everything except the local backend)

With `STORAGE_BACKEND=postgres` the API is for signed-in users only:

- **Sign-in.** Every route except `/health/live` and `/health/ready` needs an
  `Authorization: Bearer <token>` header holding a Supabase access token. The API checks the
  signature against your project's published keys (`SUPABASE_URL`), the audience, issuer and expiry.
  Anything wrong gets the same `401 Sign in required.` Each user only ever sees their own
  documents, including admins.
- **Rate limits per user:** 20 questions a minute and 300 a day, 30 uploads an hour, 120 other
  requests a minute (change them with `RATE_LIMIT_*`). Over the limit gives `429` with a
  `Retry-After` header. Set `REDIS_URL` (Upstash) so the counts are shared by all server instances;
  without it each instance counts alone, which is only enough for a single server.
- **Errors.** Outside `APP_ENV=development` the API returns short generic messages plus a
  `request_id`; the details are in the server log under that id. The `X-Request-ID` header is
  on every response.
- **Logs** are one JSON object per line (plain text in development) with the request id and user
  id. Tokens, API keys, passwords and connection strings are replaced before anything is written.
- **Production check.** With `APP_ENV=production` the API refuses to start unless sign-in,
  rate limits, `REDIS_URL`, `SUPABASE_URL` and https-only `CORS_ORIGINS` are set, and it hides
  `/docs`.
- The local backend is unchanged: no sign-in, no limits, the Streamlit UI works as before. The
  Streamlit UI cannot sign in, so it is for the local backend only; the Next.js app (Phase 4) is
  the UI for the hosted version.

Answers are cleaned before they are returned: links, images, HTML and bare URLs are removed,
so a hostile document cannot make an answer send data to another site. Retrieved text is also
fenced in `<context>` tags and the model is told to treat it as data (a mitigation, not a guarantee).

## Fully offline (no OpenAI)

Install [Ollama](https://ollama.com), then:

```bash
ollama pull llama3.2
```

In `.env`, leave `OPENAI_API_KEY` empty and set:

```
LLM_BASE_URL=http://localhost:11434/v1
CHAT_MODEL=llama3.2
```

Embeddings already run locally, so no data leaves your machine.

## Configuration (`.env`)

| Setting | Default | Meaning |
| --- | --- | --- |
| `OPENAI_API_KEY` | empty | Key for OpenAI answers (and OpenAI embeddings if chosen) |
| `LLM_BASE_URL` | empty | OpenAI-compatible local server, e.g. Ollama |
| `CHAT_MODEL` | `gpt-5.4-nano` | Model that writes the answer |
| `EMBEDDING_PROVIDER` | `huggingface` | `huggingface` (local) or `openai` |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `500` / `50` | Characters per chunk and overlap |
| `TOP_K` | `3` | Chunks sent to the LLM |
| `SIMILARITY_THRESHOLD` | `0.0` | Minimum cosine similarity (0 to 1) |
| `APP_ENV` | `development` | `development`, `preview` or `production` (used by the cloud deployment) |
| `STORAGE_BACKEND` | `local` | `local` = SQLite + files + ChromaDB. `postgres` = Postgres + pgvector (see above). `supabase` (database plus Supabase Storage) comes in Phase 3 |
| `DATABASE_URL` | empty | Postgres backend only: connection string of the `rag_api` role |
| `DB_POOL_MAX` | `4` | Postgres backend only: connections per process |
| `AUTH_MODE` | `auto` | `auto` = sign-in off for `local`, on otherwise. `on` forces it |
| `SUPABASE_URL` | empty | `https://<project-ref>.supabase.co`; where token keys are fetched |
| `RATE_LIMIT_MODE` | `auto` | `auto` = on whenever sign-in is on |
| `RATE_LIMIT_CHAT_PER_MIN` / `_PER_DAY` | `20` / `300` | Questions per user |
| `RATE_LIMIT_UPLOAD_PER_HOUR` / `RATE_LIMIT_READ_PER_MIN` | `30` / `120` | Uploads and other requests per user |
| `REDIS_URL` | empty | Shared rate-limit counters (Upstash `rediss://...`) |
| `CORS_ORIGINS` | the local UI | Comma-separated sites allowed to call the API; https only in production |
| `LOG_FORMAT` / `LOG_LEVEL` | `auto` / `INFO` | `auto` = text in development, JSON elsewhere |
| `DATA_DIR` | `./data` | Where the index, database and uploads live |
| `MAX_UPLOAD_MB` | `20` | Upload size limit |

Top-K, threshold and chunking can also be changed live on the **RAG Settings** page. Don't pick a
threshold by guessing: check scores on real questions from your own documents first.

## Changing the embedding model

Vectors made by one model can't be searched with another. If you change `EMBEDDING_PROVIDER` or
`EMBEDDING_MODEL`, the API answers with a clear error until you rebuild the index from the
files you uploaded:

```bash
python -m scripts.create_embeddings
```

## Project layout

```
app/
  config.py                 settings from .env
  rag/                      one file per RAG concept (notebooks 01-05)
    document_loader.py        02  loading and light cleaning
    chunk_config.py           03  chunk size / overlap
    chunking.py               03  recursive splitting, chunk ids
    embeddings.py             04  document and query embeddings
    vector_search.py          05  index chunks, vector search
    similarity_search.py      05  Top-K, threshold, Hit Rate@K
    context_injection.py      01  retrieved chunks -> prompt
    rag_pipeline.py           01  indexing flow + question-answering flow
  database/                 chroma_client, vector_store, repositories (SQLite + files)
  llm/                      client.py (models), prompts.py
  services/                 ingestion_service, chat_service
  models/                   Pydantic request/response models
  api/                      FastAPI app and routes (chat, documents, health)
ui/                         Streamlit app, pages/, components/, api_client.py
scripts/                    ingest_documents, create_embeddings, run_all
data/sample/                six small policy files for trying it out
tests/                      pytest suite
```

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Status, counts, active models, default settings |
| POST | `/documents/upload` | Upload and index a file (optional `chunk_size`, `chunk_overlap`) |
| GET | `/documents` | List indexed documents |
| DELETE | `/documents/{id}` | Delete a document, its chunks and its stored file |
| POST | `/chat` | `{"question": ..., "top_k": ..., "threshold": ..., "filter": {...}}` |

`filter` matches chunk metadata, for example `{"source": "leave_policy.txt"}`.

## Tests

```bash
python -m pytest -v
```

The tests use a small fake embedding model and a fake LLM, so they run in seconds without a
download or an API key. They check loading, chunking, storage, retrieval, deletion, the model-change
guard and every API endpoint. They do not measure answer quality with the real model. To check
that the real embedding model ranks related sentences correctly:

```bash
RAG_TEST_REAL_EMBEDDINGS=1 python -m pytest tests/test_embeddings.py -v
```

## Docker (optional)

```bash
docker compose up --build
```

UI on http://localhost:8501, API on http://localhost:8000. The index and uploads persist in a Docker
volume. Make sure `.env` exists first.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| "Backend offline" in the sidebar | Start it: `python -m scripts.run_all` (or `uvicorn app.api.main:app --port 8000`) |
| 503 "No LLM configured" | Set `OPENAI_API_KEY` or `LLM_BASE_URL` in `.env`, then restart |
| 503 "Could not load embedding model" | The first run needs internet to download it once; check the `sentence-transformers` install |
| 502 "API key was rejected" / "Could not reach the LLM server" / "Rate limit" | The key in `.env` is wrong, has no credit, or Ollama isn't running. Fix `.env`, then restart `run_all` |
| 409 "index was built with ..." | You changed the embedding model; run `python -m scripts.create_embeddings` |
| `TypeError: get_logger() takes 1 positional argument` | OpenTelemetry 1.46 with FastAPI 0.165; `requirements-local.txt` pins it below 1.46 |
| `ImportError: pyarrow requires NumPy 2.0 or newer, found 1.26.4` | Run `pip install "pyarrow<26"` (already pinned in `requirements-local.txt`) |
| PDF uploads with "No extractable text" | Scanned PDF; run OCR first (e.g. `ocrmypdf`) |
| Every answer is "I don't know" | Lower the threshold on RAG Settings; check the document actually contains the answer |
| `NameError: name 'nn' is not defined` or missing `sentence_transformers` | Use a fresh venv; don't mix global packages. Don't install TensorFlow or Keras |

## Notes

- Everything is stored under `data/`. Delete `data/chroma`, `data/uploads` and `data/app.db` to start fresh.
- The API only accepts browser requests from the local UI. If you expose it beyond your own
  machine, add authentication first; there is none.
