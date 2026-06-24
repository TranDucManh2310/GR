# Architecture

## Target Flow

```text
User audio/image/text
  -> API gateway
  -> input normalization
  -> safety triage
  -> query rewrite or clarification
  -> retrieval tools
  -> answer generation
  -> groundedness verification
  -> final answer with citations and safety notes
```

## Source Template Strategy

Use the local sample projects as follows:

- `jrwest_web/frontend`: adapt the search/chat page flow for a medical workspace.
- `jrwest_web/backend/multimodal chatbot`: reuse the multimodal document-preview idea, semantic cache concept, upload flow, and feedback loop.
- `agentic-rag-for-dummies/project/rag_agent`: use the actual agentic RAG pattern: query rewrite, tool-calling retrieval, parent context retrieval, context compression, fallback, aggregation.
- `starter-code-template/src`: use the clean FastAPI + LangGraph service skeleton and testing layout.

The JRWest backend is useful as a RAG/multimodal reference, but the medical
backend should use the LangGraph tool loop from `agentic-rag-for-dummies`
rather than a fixed retrieve-once pipeline.

## Core Modules

### Speech Recognition

The STT service converts audio to text and returns confidence metadata. For
medical use, keep timestamps and uncertainty because misrecognized medication
names, dosages, and symptoms can be high risk.

### Multimodal Chat

The multimodal service accepts text plus optional images. Images can include:

- Clinical document screenshots
- Lab report images
- Medication labels
- Non-diagnostic patient-provided images

For real clinical image interpretation, route to a specialist model and require
strict disclaimers, provenance, and human review.

### Agentic RAG

The agent graph should contain:

- `safety_triage`: classify emergency, diagnosis, medication, PHI, or normal.
- `rewrite_query`: make the user query self-contained.
- `request_clarification`: pause when the query is unsafe or ambiguous.
- `orchestrator`: decide which retrieval tools to call.
- `tools`: search child chunks and retrieve parent chunks.
- `verify_grounding`: check that claims are supported by retrieved context.
- `finalize`: produce the final answer with citations.

Recommended graph:

```text
safety_triage
  -> summarize_history
  -> rewrite_query
  -> route:
       unclear/high-risk -> request_clarification_or_safety_response
       clear             -> agent_subgraph

agent_subgraph:
  orchestrator
    -> tools(search_medical_chunks, retrieve_medical_context)
    -> should_compress_context
    -> orchestrator
    -> collect_answer

aggregate_answers
  -> verify_grounding
  -> finalize_with_citations
```

### Retrieval

Recommended retrieval stack:

- Parent-child chunking for long medical documents.
- Hybrid search with dense embeddings and sparse BM25.
- Metadata filters by source, specialty, document type, date, and language.
- Reranking for precision.

### Frontend

Use the JRWest web flow as the interaction template:

- Left panel: source selector, upload, filters, admin tools.
- Center panel: chat conversation.
- Right panel: evidence, image preview, citations, safety trace.

For the medical version, replace railway-specific labels with clinical terms and
add clear triage states.
