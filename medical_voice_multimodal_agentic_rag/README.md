# Medical Voice + Multimodal Agentic RAG

This project is a starter folder for a medical-domain system that combines:

- Medical speech recognition
- Medical speech-to-English translation
- Multimodal medical chatbot
- Agentic RAG over clinical documents
- Evidence-grounded answers with citations
- Safety guardrails for medical risk

The intended design borrows the user flow from `jrwest_web` while using an
agentic RAG backend style inspired by `agentic-rag-for-dummies` and the
service layout of `starter-code-template`.

## Scope

The assistant is designed for clinical knowledge support, patient education,
document search, and workflow assistance. It must not present itself as a
doctor, produce definitive diagnoses, or replace emergency care.

## Main Capabilities

- Audio input: transcribe clinician or patient speech.
- Translation: return an English transcript alongside the source-language transcript.
- Text chat: answer questions from uploaded medical references.
- Image input: accept medical images or document screenshots for analysis.
- Document ingestion: index PDFs, guidelines, discharge instructions, and FAQs.
- Agentic retrieval: rewrite query, clarify unclear requests, search child
  chunks, retrieve parent context, verify groundedness, and aggregate answers.
- Safety routing: detect emergency symptoms, diagnosis-seeking requests,
  medication risk, and protected health information.

## Suggested Run Flow

Local development now runs as a complete JR West-style product:

- Frontend routes:
  - `/` product home
  - `/speech` Speech to Text
  - `/rag` Agentic RAG
  - `/documents` source management
- Backend API: the full surface is listed in [API Reference](#api-reference).
  Core liveness and readiness probes are `GET /health`, `GET /api/v1/health`,
  and `GET /api/v1/health/ready`.

This project is now configured for external API services only. Keep
`REQUIRE_API_SERVICES=true` and provide the required provider credentials
before using chat, STT, multimodal, or indexing endpoints.

In this product profile, model-backed techniques are API-key-only:
LLM orchestration/answering, STT, translation, vision, dense embeddings,
Qdrant hybrid retrieval, neural reranking, visual embeddings, and grounding
verification must all be backed by configured provider credentials. Safety
moderation, PHI redaction, and OCR/document-AI are also provider-backed in
product mode through OpenAI Moderation and AWS health/document services. The backend
reports missing keys through `GET /api/v1/status` and returns HTTP 503 for
runtime endpoints instead of silently falling back to local model placeholders.
Keep `USE_LLM_GROUNDING_VERIFIER=true`, `USE_NLI_GROUNDING_VERIFIER=false`, and
`LOCAL_RERANKER_ENABLED=false` for this mode.

```powershell
cd medical_voice_multimodal_agentic_rag
.\scripts\dev.ps1
```

On this machine, `scripts\dev.ps1` and `scripts\setup_backend.ps1` prefer the
project conda environment at
`C:\Users\Admin\miniconda3\envs\medical-agentic-rag\python.exe` when it exists,
instead of accidentally using the global Python in PATH.

If your shell runs the backend with Miniconda, install dependencies into that
exact interpreter first:

```powershell
cd medical_voice_multimodal_agentic_rag
.\scripts\setup_backend.ps1 -PythonExe C:\Users\Admin\miniconda3\python.exe
.\scripts\dev.ps1 -PythonExe C:\Users\Admin\miniconda3\python.exe
```

If Miniconda is not configured yet, use the Python where dependencies were
installed:

```powershell
.\scripts\dev.ps1 -PythonExe python
```

Or run services manually:

```bash
cd medical_voice_multimodal_agentic_rag/backend
conda activate medical-agentic-rag
uvicorn app.main:app --reload --port 8090
```

Production/API-service mode expects:

```env
REQUIRE_API_SERVICES=true
OPENAI_API_KEY=...
SAFETY_PROVIDER=openai_moderation
SAFETY_MODERATION_MODEL=omni-moderation-latest
PHI_PROVIDER=azure_ai_language
PHI_CONFIDENCE_THRESHOLD=0.75
PHI_LANGUAGE=vi
AZURE_LANGUAGE_ENDPOINT=https://YOUR_LANGUAGE_RESOURCE.cognitiveservices.azure.com
AZURE_LANGUAGE_API_KEY=...
AZURE_LANGUAGE_API_VERSION=2025-11-01
DOCUMENT_AI_PROVIDER=azure_document_intelligence
AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT=https://YOUR_DOCUMENT_RESOURCE.cognitiveservices.azure.com
AZURE_DOCUMENT_INTELLIGENCE_API_KEY=...
AZURE_DOCUMENT_INTELLIGENCE_API_VERSION=2024-11-30
AZURE_DOCUMENT_INTELLIGENCE_MODEL=prebuilt-read
CHAT_MODEL=gpt-5.6
OPENAI_REASONING_EFFORT=high
STT_MODEL=gpt-4o-transcribe
TRANSLATION_MODEL=gpt-5.6
VISION_MODEL=gpt-5.6
DEFAULT_STT_LANGUAGE=vi
USE_LLM_TOOL_CALLING=true
USE_LLM_GROUNDING_VERIFIER=true
USE_NLI_GROUNDING_VERIFIER=false
NLI_MODEL=MoritzLaurer/deberta-v3-base-zeroshot-v1.1-all-33
EMBEDDING_PROVIDER=openai
OPENAI_EMBEDDING_MODEL=text-embedding-3-large
RETRIEVAL_BACKEND=qdrant_hybrid
DENSE_WEIGHT=0.65
SPARSE_WEIGHT=0.35
USE_MMR_RERANKING=true
RERANK_CANDIDATE_MULTIPLIER=6
MMR_LAMBDA=0.72
NEURAL_RERANKING_ENABLED=true
RERANKER_PROVIDER=cohere
RERANKER_MODEL=rerank-v4.0-pro
VOYAGE_RERANK_MODEL=rerank-2.5
OPENAI_RERANK_MODEL=gpt-5.6
LOCAL_RERANKER_ENABLED=false
LOCAL_RERANKER_MODEL=BAAI/bge-reranker-v2-m3
RERANKER_MAX_CANDIDATES=40
RERANKER_WEIGHT=0.72
COHERE_API_KEY=... # required for Cohere Rerank v4.0 Pro
VOYAGE_API_KEY=... # required for Voyage multimodal image embeddings
QDRANT_URL=https://YOUR_CLUSTER.qdrant.io
QDRANT_API_KEY=...
QDRANT_COLLECTION=medical_child_chunks
ADMIN_TOKEN=replace-this-before-deploy
MAX_DOCUMENT_UPLOAD_MB=25
MAX_AUDIO_UPLOAD_MB=50
MAX_IMAGE_UPLOAD_MB=10
VISUAL_SEARCH_ENABLED=true
VISUAL_INDEX_PATH=./storage/visual_index
VISUAL_EMBEDDING_PROVIDER=voyage
VISUAL_EMBEDDING_MODEL=voyage-multimodal-3.5
VISUAL_EMBEDDING_TIMEOUT_SECONDS=45
VISUAL_LATE_INTERACTION_GRID=3
VISUAL_TOP_K=4
VISUAL_MIN_SCORE=0.18
```

This follows the `agentic-rag-for-dummies` production stack: Qdrant hybrid
dense+sparse retrieval, parent-child chunks, LangChain tools, and LangGraph
ToolNode orchestration backed by managed external services.

The retrieval stack now uses a multi-stage SOTA pattern: first-stage Qdrant
hybrid dense+sparse search, medical lexical scoring, Cohere neural reranking,
then MMR diversification before parent-context retrieval. Voyage is dedicated
to multimodal image embeddings in the default profile. Do not
send PHI-bearing snippets to external rerank providers unless your deployment
has the appropriate data-use approval.

Document ingest now has two external API gates before indexing:
`DOCUMENT_AI_PROVIDER=azure_document_intelligence` uses the `prebuilt-read`
model for scanned/image-like Vietnamese documents when local parsing finds no
embedded text, and `PHI_PROVIDER=azure_ai_language` detects Vietnamese PII
before the content is embedded or reranked. Vietnamese regex rules remain a
secondary guard for medical identifiers such as CCCD/CMND, BHYT, patient ID,
date of birth, phone, and email. Chunking, lexical/BM25-style scoring,
MMR diversification, cache, and audit writing remain internal deterministic
infrastructure unless you replace their storage/observability backend.

STT, machine translation, and multimodal vision also run through API services:

- STT: `POST /api/v1/stt/transcribe` uses `STT_MODEL`.
- Machine translation: transcript-to-English uses `TRANSLATION_MODEL`.
- Multimodal: `POST /api/v1/chat/multimodal` uses `VISION_MODEL` to extract safe image observations before RAG retrieval.
- Multimodal upload: `POST /api/v1/chat/multimodal/upload` accepts an image as multipart form data, extracts safe visual observations, then runs the same evidence-grounded RAG flow.
- Native visual retrieval: admin users can index approved visual assets with `POST /api/v1/visual/index`; uploaded images can then search that API-backed multimodal embedding index before the normal medical RAG flow.
- If required provider credentials are missing, these endpoints return HTTP 503 instead of placeholder or local fallback output.

```bash
cd medical_voice_multimodal_agentic_rag/frontend
npm.cmd install
npm.cmd run dev
```

Docker:

```bash
cd medical_voice_multimodal_agentic_rag
docker compose up --build
```

Docker Compose reads `backend/.env`, runs the backend on port `8090`, and serves
the production frontend build through Nginx on port `5174`. For non-local API
URLs, pass `VITE_MEDICAL_API_BASE_URL` as a Docker build argument.

For heavier local retrieval or ASR experiments:

```bash
pip install -r requirements-ml.txt
```

## API Reference

All application endpoints are served under the `/api/v1` prefix, except the
top-level `GET /health` liveness probe. Endpoints marked `(admin)` require an
admin token.

Health and status:

- `GET /health`
- `GET /api/v1/health`
- `GET /api/v1/health/ready`
- `GET /api/v1/status`

Documents and indexing:

- `GET /api/v1/documents`
- `GET /api/v1/documents/index`
- `GET /api/v1/documents/{document_id}`
- `GET /api/v1/documents/{document_id}/chunks`
- `DELETE /api/v1/documents/{document_id}` (admin)
- `POST /api/v1/documents/ingest` (admin)
- `POST /api/v1/documents/rebuild_index` (admin)
- `POST /api/v1/session/documents/ingest`
- `POST /api/v1/session/end`

Speech, chat, and safety:

- `POST /api/v1/stt/transcribe`
- `POST /api/v1/chat`
- `POST /api/v1/chat/multimodal`
- `POST /api/v1/chat/multimodal/upload`
- `POST /api/v1/safety/triage`

Visual retrieval (admin):

- `GET /api/v1/visual/index` (admin)
- `POST /api/v1/visual/index` (admin)
- `POST /api/v1/visual/search/upload` (admin)

Semantic cache:

- `GET /api/v1/cache` (admin)
- `POST /api/v1/cache/feedback`
- `POST /api/v1/cache/edit` (admin)

JR West compatibility aliases:

- `GET /api/v1/ask`
- `GET /api/v1/pdfs`
- `POST /api/v1/upload_pdf` (admin)

Admin APIs accept `X-Admin-Token: <ADMIN_TOKEN>` or `Authorization: Bearer
<ADMIN_TOKEN>`. The legacy `admin_token` form/query parameter is kept for
compatibility, but production clients should use headers.

## Folder Layout

```text
medical_voice_multimodal_agentic_rag/
  backend/
    app/
      agents/            # LangGraph graph, nodes, tools, guardrails, state
      api/               # FastAPI routes
      services/          # retrieval, reranking, STT, translation, multimodal,
                         # visual search, ingest, cache, audit, PHI filter
      main.py
      schemas.py
      config.py
    scripts/             # dataset fetch helpers
    requirements.txt
    requirements-ml.txt  # heavier local retrieval / ASR extras
    environment.yml
    Dockerfile
    .env.example
  frontend/
    src/                 # React + Vite single-page app
    package.json
    Dockerfile
    nginx.conf
    README.md
  data/                  # downloaded datasets, manifests, and notes
  docs/
    architecture.md
    datasets.md
    medical_safety.md
    source_template_mapping.md
    technical_design.md
  report/                # LaTeX thesis report
  scripts/               # dev.ps1, setup_backend.ps1, dataset downloads
  docker-compose.yml
```

## Current Implementation Status

- FastAPI + LangGraph medical agent scaffold is wired.
- Agent flow includes safety triage, query rewrite, clarification, child-chunk search, parent-chunk retrieval, context compression, answer generation, and groundedness verification.
- Core Agentic RAG tools follow `agentic-rag-for-dummies`: `search_child_chunks` and `retrieve_parent_chunks`.
- Medical tools add domain behavior: `check_drug_info`, `summarize_patient_context`, `grounded_answer_verifier`, plus compatibility aliases `search_guidelines` and `retrieve_section`.
- Retrieval builds medical-structure-aware parent-child chunks and indexes child chunks into Qdrant hybrid dense+sparse search. It preserves PDF page markers, clinical headings, drug-safety sections, dosage/table rows, and chunk metadata such as `section_type`, `clinical_tags`, `has_dosage`, and `chunk_role`. In production it uses OpenAI embeddings and Qdrant Cloud API services, then applies neural reranking plus medical MMR before answer generation.
- Multimodal search now has two paths: `VISION_MODEL` extracts safe observations for text RAG, and the optional Voyage multimodal embedding API stores full-image plus tiled vectors for native image-vector search with late-interaction MaxSim. User chat images are searched against approved indexed assets but are not automatically stored.
- Frontend is a JRWest-style three-panel workspace with sources, chat, citations, safety trace, upload, feedback, and STT-to-English input.
- Product hardening includes admin-token protected document management, upload size/type limits, readiness checks, request IDs, security headers, external safety/PHI/OCR gates, and inspect/delete flows for indexed documents.
- Docker packaging now uses API-service `.env` config for the backend and a static Nginx frontend image for product-style serving.
- Conda environment `medical-agentic-rag` and frontend npm dependencies have been installed on this machine.

## Product Readiness Gates

At this point the project is a product-ready MVP, not a regulated clinical
device. Before a real deployment, complete these gates:

1. Put real secrets in `backend/.env`, especially `OPENAI_API_KEY`,
   `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `QDRANT_URL`,
   `QDRANT_API_KEY`, and a strong `ADMIN_TOKEN`.
2. Ingest the approved medical corpus and confirm `/api/v1/health/ready`
   returns `ready`.
3. Run evaluation for groundedness, citation accuracy, medical-term STT errors,
   dosage/unit extraction, and safety-routing cases.
4. Add organization auth, rate limits, audit retention, monitoring, backup, and
   privacy review for any PHI-bearing workflow.

See `docs/datasets.md` for recommended STT, RAG, and multimodal medical datasets.
See `data/downloaded_datasets.md` for datasets already downloaded locally.
See `docs/deployment.md` for the Railway + Vercel deployment guide.

Trusted clinical/drug corpus workflow (run from the project root):

```powershell
# Inspect the whitelist without network or disk writes.
.\scripts\download_trusted_medical_sources.ps1 -Scope All -DryRun

# Crawl conservatively; Vietnam sources remain primary and international
# sources are tagged as secondary evidence.
.\scripts\download_trusted_medical_sources.ps1 -Scope All -IncludeHtmlPages

# Deduplicate, create the review queue, and report coverage/bias warnings.
.\scripts\curate_trusted_medical_sources.ps1
.\scripts\audit_dataset_coverage.ps1
```

Review `curation_manifest.csv`, fill publication/effective dates, check whether
documents were superseded, and set `review_status` to `approved` only after
clinical review. The ingest script skips pending rows by default.
