# Source Template Mapping

This project should be built by combining the strongest parts of the local
reference projects.

## From `jrwest_web`

Use for user-facing workflow:

- `frontend/src/pages/SearchPage.tsx`: three-column search/chat/document-preview layout.
- `backend/multimodal chatbot/app/api_server.py`: API shape for `/ask`, `/pdfs`, upload, cache, feedback, websocket collaboration.
- `backend/multimodal chatbot/app/backend_rag.py`: multimodal image reference flow, semantic cache, hybrid retrieval pattern.

Do not copy the JRWest domain prompts directly. Replace railway-specific logic
with medical safety routing, clinical evidence retrieval, and citation-first
answering.

## From `agentic-rag-for-dummies`

Use for true agentic RAG:

- `project/rag_agent/graph.py`: LangGraph subgraph with tool loop.
- `project/rag_agent/nodes.py`: query rewrite, orchestrator, compression, fallback, aggregation.
- `project/rag_agent/tools.py`: `search_child_chunks` and `retrieve_parent_chunks` pattern.
- `project/core/rag_system.py`: initialization pattern for vector DB, tools, LLM, and graph.

This is the main backend architecture to follow.

## From `starter-code-template`

Use for service hygiene:

- `src/main.py`: FastAPI application setup.
- `src/api/routes.py`: clean route layer.
- `src/models/schemas.py`: Pydantic request/response schemas.
- `src/agents/graph.py`: minimal LangGraph compile pattern.
- `tests/`: use the testing layout as the base for safety and API tests.

## Medical Domain Additions

Add modules that are not present in the sample projects:

- `safety_triage`: emergency, diagnosis, medication, PHI, unclear.
- `medical_grounding_verifier`: claim-by-claim support check.
- `citation_builder`: normalized citation metadata.
- `medical_asr_normalizer`: medication, dosage, symptom, and abbreviation normalization.
- `clinical_audit_logger`: trace safety route, retrieved sources, and generated claims.
