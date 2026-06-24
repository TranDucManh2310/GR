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
- Backend API:
  - `GET /health`
  - `GET /api/v1/health`
  - `GET /api/v1/status`
  - `GET /api/v1/documents`
  - `POST /api/v1/stt/transcribe`
  - `POST /api/v1/chat`
  - `POST /api/v1/upload_pdf`

For a no-key local demo, keep `REQUIRE_API_SERVICES=false`. The backend uses
the local lexical RAG fallback and returns a clearly marked STT placeholder if
no speech provider is configured. For production, set `REQUIRE_API_SERVICES=true`
and provide API keys.

```powershell
cd medical_voice_multimodal_agentic_rag
.\scripts\dev.ps1
```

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
CHAT_MODEL=gpt-4o-mini
STT_MODEL=gpt-4o-transcribe
TRANSLATION_MODEL=gpt-4o-mini
VISION_MODEL=gpt-4o-mini
DEFAULT_STT_LANGUAGE=vi
USE_LLM_TOOL_CALLING=true
USE_LLM_GROUNDING_VERIFIER=true
EMBEDDING_PROVIDER=openai
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
RETRIEVAL_BACKEND=qdrant_hybrid
QDRANT_URL=https://YOUR_CLUSTER.qdrant.io
QDRANT_API_KEY=...
QDRANT_COLLECTION=medical_child_chunks
```

This follows the `agentic-rag-for-dummies` production stack: Qdrant hybrid
dense+sparse retrieval, parent-child chunks, LangChain tools, and LangGraph
ToolNode orchestration. Local FAISS/BM25 is only a development fallback when
`REQUIRE_API_SERVICES=false`.

STT, machine translation, and multimodal vision also run through API services:

- STT: `POST /api/v1/stt/transcribe` uses `STT_MODEL`.
- Machine translation: transcript-to-English uses `TRANSLATION_MODEL`.
- Multimodal: `POST /api/v1/chat/multimodal` uses `VISION_MODEL` to extract safe image observations before RAG retrieval.
- If `OPENAI_API_KEY` is missing while `REQUIRE_API_SERVICES=true`, these endpoints return HTTP 503 instead of placeholder output.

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

For heavier local retrieval or ASR experiments:

```bash
pip install -r requirements-ml.txt
```

## API Sketch

- `GET /health`
- `POST /api/v1/stt/transcribe`
- `POST /api/v1/chat`
- `POST /api/v1/chat/multimodal`
- `POST /api/v1/documents/ingest`
- `GET /api/v1/ask`
- `POST /api/v1/upload_pdf`

## Folder Layout

```text
medical_voice_multimodal_agentic_rag/
  backend/
    app/
      agents/
      services/
      main.py
      schemas.py
      config.py
    requirements.txt
    .env.example
  docs/
    architecture.md
    datasets.md
    medical_safety.md
    source_template_mapping.md
  frontend/
    README.md
```

## Current Implementation Status

- FastAPI + LangGraph medical agent scaffold is wired.
- Agent flow includes safety triage, query rewrite, clarification, child-chunk search, parent-chunk retrieval, context compression, answer generation, and groundedness verification.
- Core Agentic RAG tools follow `agentic-rag-for-dummies`: `search_child_chunks` and `retrieve_parent_chunks`.
- Medical tools add domain behavior: `check_drug_info`, `summarize_patient_context`, `grounded_answer_verifier`, plus compatibility aliases `search_guidelines` and `retrieve_section`.
- Retrieval builds parent-child chunks and indexes child chunks into Qdrant hybrid dense+sparse search. In production it uses OpenAI embeddings and Qdrant Cloud API services.
- Frontend is a JRWest-style three-panel workspace with sources, chat, citations, safety trace, upload, feedback, and STT-to-English input.
- Conda environment `medical-agentic-rag` and frontend npm dependencies have been installed on this machine.

## Next Implementation Steps

1. Replace placeholder STT logic with Whisper, Faster-Whisper, or a VietMed/MultiMed model.
2. Replace lightweight token retrieval with Qdrant or FAISS plus parent-child chunking.
3. Replace heuristic groundedness with LLM/NLI claim verification.
4. Add evaluation with groundedness, citation accuracy, STT medical-term error rate, and safety-routing tests.
5. Add credentialed/private datasets only after data-use review.

See `docs/datasets.md` for recommended STT, RAG, and multimodal medical datasets.
See `data/downloaded_datasets.md` for datasets already downloaded locally.
