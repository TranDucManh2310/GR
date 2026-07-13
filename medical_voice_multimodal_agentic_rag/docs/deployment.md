# Deployment Guide

Recommended production layout:

- Backend: Railway
- Frontend: Vercel
- Vector database: Qdrant Cloud
- LLM/STT/Vision/Embedding: OpenAI or configured provider

## 1. Prepare Secrets

Create these values before deployment:

```env
OPENAI_API_KEY=...
QDRANT_URL=...
QDRANT_API_KEY=...
ADMIN_TOKEN=replace-with-a-long-random-secret
```

For a simple production setup, use OpenAI embeddings:

```env
EMBEDDING_PROVIDER=openai
OPENAI_EMBEDDING_MODEL=text-embedding-3-large
```

## 2. Deploy Backend On Railway

Create a new Railway project from the GitHub repository.

Set the service root directory:

```text
backend
```

Railway will use:

```text
backend/Dockerfile
```

Set Railway variables:

```env
REQUIRE_API_SERVICES=true
OPENAI_API_KEY=...
LLM_PROVIDER=openai
CHAT_MODEL=gpt-5.6
OPENAI_REASONING_EFFORT=high
STT_PROVIDER=openai
STT_MODEL=gpt-4o-transcribe
TRANSLATION_PROVIDER=openai
TRANSLATION_MODEL=gpt-5.6
VISION_PROVIDER=openai
VISION_MODEL=gpt-5.6
EMBEDDING_PROVIDER=openai
OPENAI_EMBEDDING_MODEL=text-embedding-3-large
RETRIEVAL_BACKEND=qdrant_hybrid
QDRANT_URL=...
QDRANT_API_KEY=...
QDRANT_COLLECTION=medical_child_chunks
RERANKER_PROVIDER=cohere
RERANKER_MODEL=rerank-v4.0-pro
COHERE_API_KEY=...
VISUAL_SEARCH_ENABLED=true
VISUAL_EMBEDDING_PROVIDER=voyage
VISUAL_EMBEDDING_MODEL=voyage-multimodal-3.5
VOYAGE_API_KEY=...
PHI_PROVIDER=azure_ai_language
PHI_LANGUAGE=vi
AZURE_LANGUAGE_ENDPOINT=...
AZURE_LANGUAGE_API_KEY=...
DOCUMENT_AI_PROVIDER=azure_document_intelligence
AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT=...
AZURE_DOCUMENT_INTELLIGENCE_API_KEY=...
AZURE_DOCUMENT_INTELLIGENCE_MODEL=prebuilt-read
ADMIN_TOKEN=...
CORS_ORIGINS=https://your-frontend.vercel.app
```

If the frontend URL is not known yet, temporarily set:

```env
CORS_ORIGINS=*
```

After deploy, generate a Railway public domain and test:

```text
https://your-backend.up.railway.app/health
https://your-backend.up.railway.app/api/v1/status
```

## 3. Deploy Frontend On Vercel

Import the same GitHub repository in Vercel.

Set root directory:

```text
frontend
```

Set build settings:

```text
Build Command: npm run build
Output Directory: dist
```

Set Vercel environment variable:

```env
VITE_MEDICAL_API_BASE_URL=https://your-backend.up.railway.app/api/v1
```

Deploy, then copy the Vercel URL.

## 4. Lock CORS

Go back to Railway and replace temporary CORS with the actual frontend URL:

```env
CORS_ORIGINS=https://your-frontend.vercel.app
```

Redeploy the backend.

## 5. Ingest Vietnam Official Corpus

After the backend is live, ingest the curated official Vietnam corpus:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\ingest_curated_vietnam_official_sources.ps1 `
  -ApiBaseUrl https://your-backend.up.railway.app/api/v1 `
  -AdminToken <ADMIN_TOKEN>
```

Check the report:

```text
data/processed/vietnam_official_curated/ingest_report.csv
```

Then test readiness:

```text
https://your-backend.up.railway.app/api/v1/health/ready
```

## Notes

- Do not commit `backend/.env`.
- Keep Qdrant Cloud as the persistent vector database.
- Railway filesystem is not the long-term source of truth. Keep raw/processed data in the repository workspace or a backup location, and use Qdrant for deployed retrieval.
- Review `data/processed/vietnam_official_curated/curation_manifest.csv` before production ingestion.
