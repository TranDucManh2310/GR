# Technical Design For Medical Domain

## Design Goal

The system is a medical information assistant, not an autonomous clinician. The
core technical principle is evidence-first answering: every clinical claim must
be grounded in retrieved sources or explicitly marked as unsupported.

## Backend Architecture

```text
FastAPI
  /health/ready
    -> dependency/config readiness
    -> retrieval index readiness

  /stt/transcribe
    -> medical ASR
    -> medical text normalization
    -> medical transcript translation to English
    -> English medical text normalization
    -> clinical entity extraction

  /chat
    -> safety triage
    -> clinical intent classification
    -> query rewrite
    -> agentic retrieval
    -> grounded answer generation
    -> claim/evidence verification
    -> citation response

  /chat/multimodal
    -> image intake
    -> vision observations
    -> API multimodal-embedding late-interaction search over approved indexed assets
    -> same medical agent graph

  /documents/ingest
    -> source type detection
    -> PHI/de-identification checks
    -> chunking
    -> embedding/indexing

  /documents/{document_id}
    -> inspect indexed document metadata

  /documents/{document_id}/chunks
    -> inspect child chunks/snippets

  /visual/index
    -> admin-protected visual asset indexing and inspection

  /visual/search/upload
    -> admin-protected image-to-image/text-to-image visual retrieval test

  DELETE /documents/{document_id}
    -> admin-protected removal from retrieval index
```

Production-facing admin operations require `X-Admin-Token` or bearer auth. Upload
routes enforce configurable file size and extension limits before parsing.

## Agent Graph

Current implementation, aligned with the `agentic-rag-for-dummies` pattern:

```text
safety_triage
  -> safety_response       when emergency, PHI, unclear
  -> summarize_history
  -> rewrite_query
  -> route_after_rewrite
      -> request_clarification
      -> agent_subgraph

agent_subgraph:
  orchestrator
    -> tools(search_child_chunks, retrieve_parent_chunks, summarize_patient_context, check_drug_info)
    -> compress_context
    -> orchestrator
    -> collect_answer

aggregate_answers
  -> generate_answer
  -> verify_grounding
  -> finalize
```

Production target:

```text
safety_triage
  -> summarize_history
  -> rewrite_query
  -> route_after_rewrite
      -> request_clarification
      -> agent_subgraph

agent_subgraph:
  orchestrator
    -> tools
        - search_child_chunks
        - retrieve_parent_chunks
        - search_guidelines
        - retrieve_section
        - check_drug_info
        - summarize_patient_context
        - grounded_answer_verifier
    -> context_compression
    -> orchestrator
    -> collect_answer

aggregate_answers
  -> verify_grounding
  -> finalize
```

## Medical Safety Routing

Safety categories:

- `emergency`: no RAG answer first; show urgent care guidance.
- `phi`: stop and ask user to remove identifiers.
- `unclear`: ask clarifying questions.
- `medication`: retrieve allowed, but answer must include clinician/pharmacist confirmation.
- `diagnosis`: retrieve allowed, but no definitive diagnosis.
- `normal`: normal evidence-grounded answer.

In `REQUIRE_API_SERVICES=true` product mode, safety routing keeps the local
medical rule set as a deterministic first pass, then calls
`SAFETY_PROVIDER=openai_moderation` through `OPENAI_API_KEY`. External
moderation flags such as self-harm escalate the request to a safety response and
disable retrieval. If the moderation provider is missing or fails in product
mode, chat and `/safety/triage` return a service configuration error instead of
silently using only local rules.

## Medical STT

Production mode uses API-backed STT:

- `STT_MODEL`, default `gpt-4o-transcribe`.
- `OPENAI_API_KEY` is required when `REQUIRE_API_SERVICES=true`.
- Medical prompting preserves drug names, dosage units, symptoms, tests, and mixed Vietnamese-English terms.
- The transcript is normalized, clinical entities are extracted, then the text is translated to English when requested.

Post-processing must normalize:

- Medication names.
- Dosages and units.
- Symptoms.
- Body parts.
- Vietnamese-English code-switching.

The STT endpoint should return both source-language and English fields:

- `text`: raw transcript.
- `normalized_text`: source-language transcript with medical normalization.
- `english_text`: translated English transcript.
- `normalized_english_text`: English transcript with medical glossary normalization.
- `clinical_entities`: extracted entities from the source transcript.

Translation options:

- Production path: API-backed medical translation through `TRANSLATION_MODEL`.
- The translation prompt preserves medications, dose units, labs, abbreviations, numbers, and source meaning.
- Local glossary placeholder is no longer used when `REQUIRE_API_SERVICES=true`.

Evaluate with:

- WER/CER.
- BLEU/COMET or expert review for translation.
- Medication term error rate.
- Dosage/unit error rate.
- Symptom/entity F1.

## Retrieval Index

Current prototype:

- Loads two demo medical references.
- Lazily reads PubMedQA abstracts/questions from `data/raw/pubmedqa`.
- Lazily reads VietMed XML transcript segments from `data/raw/multimed`.
- Builds a persisted parent-child lexical index at `storage/indexes/medical_lexical_index.json`.
- Uses medical-structure-aware parent chunks, child chunks for precise search, and parent chunks for answer context.
- Preserves PDF page markers, clinical section headings, bullets, table-like rows, and dosage lines before fallback word-window splitting.
- Production mode uses Qdrant Cloud hybrid dense+sparse retrieval, OpenAI embeddings, child chunks for search, and parent chunks for answer context.
- Retrieval fetches more candidates than the final top-k, applies medical lexical scoring, optionally applies neural reranking, then applies MMR diversification before answer generation.
- Upload/ingest extracts text locally first, calls external Document AI/OCR when local extraction is empty, redacts PHI through an external provider, then writes documents into the same index so the agent can cite them immediately.

API-service production settings:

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
DOCUMENT_AI_PROVIDER=azure_document_intelligence
AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT=https://YOUR_DOCUMENT_RESOURCE.cognitiveservices.azure.com
AZURE_DOCUMENT_INTELLIGENCE_API_KEY=...
AZURE_DOCUMENT_INTELLIGENCE_MODEL=prebuilt-read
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
COHERE_API_KEY=...
VOYAGE_API_KEY=...
QDRANT_URL=https://YOUR_CLUSTER.qdrant.io
QDRANT_API_KEY=...
VISUAL_SEARCH_ENABLED=true
VISUAL_INDEX_PATH=./storage/visual_index
VISUAL_EMBEDDING_PROVIDER=voyage
VISUAL_EMBEDDING_MODEL=voyage-multimodal-3.5
VISUAL_EMBEDDING_TIMEOUT_SECONDS=45
VISUAL_LATE_INTERACTION_GRID=3
VISUAL_TOP_K=4
VISUAL_MIN_SCORE=0.18
```

When these keys are absent, `/api/v1/documents/index` returns
`configuration_required` and does not silently fall back to local retrieval.

Ingest-specific API services:

- `PHI_PROVIDER=azure_ai_language` calls Azure AI Language PII recognition with
  document language `vi` before embedding or reranking newly uploaded content.
- `DOCUMENT_AI_PROVIDER=azure_document_intelligence` calls the Azure
  `prebuilt-read` model when local PDF/text parsing cannot extract text.
- Regex redaction remains a secondary deterministic guard for Vietnamese
  identifiers (CCCD/CMND, BHYT, patient ID, date of birth, phone, and email).
- AWS Comprehend Medical and Textract remain supported only as explicit legacy
  provider selections; they are not used by the default Vietnamese profile.

Production target:

Metadata fields:

- `source`
- `source_type`
- `section`
- `page`
- `specialty`
- `publication_date`
- `document_version`
- `jurisdiction`
- `language`
- `access_level`

Chunking:

- Child chunks for search precision.
- Parent chunks for answer context.
- Preserve heading hierarchy and page references.
- Keep tables and medication dosage blocks intact.

Current implementation:

- Guideline/article/patient-education sections target about 420-word parent chunks and 130-word child chunks.
- Clinical notes target about 280-word parent chunks and 90-word child chunks.
- Drug-safety sections such as dosage, contraindications, warnings, adverse reactions, and interactions target about 220-word parent chunks and 75-word child chunks.
- Heading, paragraph, sentence, bullet, dosage, and table-row boundaries are preferred before fixed word windows.
- Chunks carry medical metadata including `section_type`, `clinical_tags`, `has_table`, `has_dosage`, and `chunk_role`.
- In `REQUIRE_API_SERVICES=true` product mode, the default reranker is Cohere `rerank-v4.0-pro`; Voyage `voyage-multimodal-3.5` is dedicated to visual embeddings and OpenAI `gpt-5.6` handles reasoning. Local BGE reranking is reserved for non-product development mode.
- External rerank providers receive query text and candidate snippets, so PHI-bearing deployments require de-identification or a suitable data-use agreement.

## Local Dataset Layout

Downloaded open datasets are placed under:

```text
data/raw/
  pubmedqa/
  medqa/
  medmcqa/
  multimed/
```

Use these roles:

- `pubmedqa`: grounded biomedical QA and citation evaluation.
- `medqa`: medical reasoning and retrieval stress testing.
- `medmcqa`: MCQA benchmark scaffolding; full data may require manual download.
- `multimed`: STT/VietMed code and access pointers for medical ASR.

## Grounding

Every response should include:

- `evidence_status`
- `citations`
- `grounding.supported_claims`
- `grounding.unsupported_claims`
- `trace`

`GroundingService` uses the configured LLM API verifier in
`REQUIRE_API_SERVICES=true` product mode. If the verifier is missing or the
provider request fails, the runtime endpoint reports a service error instead of
silently accepting a local verifier or heuristic result. Local NLI and lexical
heuristics are reserved for non-product development experiments. Serious evaluation should still measure
claim-level support, unsupported claims, citation correctness, and failure cases
with a domain-reviewed test set.

## Multimodal Policy

Production multimodal mode uses `VISION_MODEL` through API service plus an
optional native visual retrieval index:

- Extract safe, objective image/document observations.
- Perform OCR-like text extraction when visible.
- Search approved indexed visual assets with API-backed multimodal embeddings over full-image and tiled vectors.
- Use late-interaction MaxSim so query regions can match relevant image regions.
- Feed the observation into the medical agentic RAG graph.
- Retrieve/cite medical evidence before answering.

The implemented multimodal search path now has two layers:

1. Vision-to-text-to-RAG: the image is converted into safe observations first,
   then those observations are fused with the user question and searched against
   the medical text index.
2. Native image-vector search: admin-approved visual assets are embedded through
   an API service. Each asset stores one full-image vector plus grid-tile vectors;
   uploaded query images are embedded through the same API and ranked with
   late-interaction MaxSim before answer generation. User chat images are not
   automatically stored.

Safe prototype tasks:

- Explain uploaded medical documents.
- Extract observations from a label/report screenshot.
- Explain a radiology report using retrieved evidence.
- Benchmark medical VQA on SLAKE/VinDr-CXR.

Avoid:

- Direct diagnosis from patient images.
- Treatment decisions from images alone.
- Claims without retrieved evidence.
