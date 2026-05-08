# Smart Document Q&A System

FastAPI service for uploading PDFs/DOCX files, indexing their content asynchronously, and asking grounded natural-language questions over the uploaded document.

## Live Demo

Deployment link: add your hosted API URL here after publishing, for example `https://your-service.example.com`.

I could not create a public deployment from this local workspace because hosting credentials and a GitHub remote are not available here.

## What It Does

- Accepts PDF and DOCX uploads at `POST /documents`
- Reads normal PDFs with embedded text and can use OpenAI vision OCR for scanned/image-only PDF pages
- Processes uploads in Celery so large documents do not block API requests
- Extracts text, chunks it with overlap, embeds chunks with Sentence Transformers, and stores a FAISS index per document
- Stores document metadata, chunk text, conversations, and messages in PostgreSQL via SQLAlchemy
- Answers questions with retrieved chunks and an OpenAI model
- Handles follow-up questions through `conversation_id`
- Returns progress, source chunks, and clear errors for corrupt documents, unprocessed documents, missing answers, and LLM outages

## Quick Start

Create an `.env` file if you want live LLM answers:

```bash
cp .env.example .env
# set OPENAI_API_KEY in .env or export it in your shell
```

Start everything:

```bash
docker compose up --build
```

The API is available at:

- API: `http://localhost:8000`
- Docs: `http://localhost:8000/docs`
- Health: `http://localhost:8000/health`

The stack starts PostgreSQL, Redis, the FastAPI app, and a Celery worker. Alembic migrations run automatically when the API container starts.

## Sample Documents

Three DOCX files are included in `sample_documents/`:

- `employee_handbook.docx`
- `vendor_contract_summary.docx`
- `product_requirements.docx`

## Sample API Calls

Upload a document:

```bash
curl -X POST http://localhost:8000/documents \
  -F "file=@sample_documents/employee_handbook.docx"
```

Check processing status:

```bash
curl http://localhost:8000/documents/<document_id>/status
```

Ask a question after the document is `completed`:

```bash
curl -X POST http://localhost:8000/documents/<document_id>/questions \
  -H "Content-Type: application/json" \
  -d '{"question":"How many vacation days do full-time employees get?"}'
```

Ask a follow-up in the same conversation:

```bash
curl -X POST http://localhost:8000/documents/<document_id>/questions \
  -H "Content-Type: application/json" \
  -d '{"conversation_id":"<conversation_id>","question":"What about sick days?"}'
```

List documents:

```bash
curl http://localhost:8000/documents
```

## API Shape

- `POST /documents` returns `202 Accepted` with document metadata and a Celery task id
- `GET /documents` lists uploaded documents
- `GET /documents/{document_id}` returns metadata
- `GET /documents/{document_id}/status` returns progress and failures
- `POST /documents/{document_id}/questions` returns an answer, `conversation_id`, and retrieved source chunks

## Design Decisions

**Async processing:** Uploads only persist the file and enqueue Celery work. Extraction, chunking, embedding, and FAISS index creation happen in the worker so the request path remains quick.

**Chunking:** Documents are split into roughly 360-word chunks with 70-word overlap. This keeps each chunk large enough to preserve meaning while overlap protects answers that cross boundaries.

**Retrieval:** Sentence Transformers generate normalized embeddings. FAISS uses inner product search, which is cosine similarity for normalized vectors. Source chunks are returned with scores so clients can inspect grounding.

**Grounded LLM prompt:** The prompt tells the model to answer only from retrieved context and to say `I don't know based on this document.` when the evidence is missing. The API also short-circuits to that response when retrieval scores are too weak.

**Conversation handling:** Conversation messages are stored in PostgreSQL. Recent user turns are folded into the retrieval query so follow-up questions like "what about sick days?" can resolve against prior context.

**Failure handling:** Corrupt or textless documents are marked `failed` with an error message. Questions against queued or failed documents return `409`. Missing API keys or OpenAI failures return `503` without fabricating an answer.

**Storage:** PostgreSQL stores durable metadata and chunk text. FAISS indexes are persisted to `data/faiss`, while uploaded originals live in `data/uploads`; both are mounted as Docker volumes.

## Environment Variables

See `.env.example` for the full list. The most important values are:

- `OPENAI_API_KEY`
- `OPENAI_MODEL`
- `PDF_VISION_OCR_ENABLED`
- `PDF_VISION_OCR_MODEL`
- `PDF_VISION_OCR_MIN_TEXT_CHARS`
- `PDF_VISION_OCR_MAX_OUTPUT_TOKENS`
- `DATABASE_URL`
- `CELERY_BROKER_URL`
- `CELERY_RESULT_BACKEND`
- `SENTENCE_TRANSFORMER_MODEL`

## Notes For Deployment

For a hosted demo, deploy the same Compose services or split them into managed components:

- FastAPI container
- Celery worker container
- Managed PostgreSQL
- Managed Redis
- Persistent volume or object storage for uploaded files and FAISS indexes

Set `OPENAI_API_KEY` in the host environment. Keep `data/uploads` and `data/faiss` persistent, or replace those paths with object storage plus an index artifact store.
